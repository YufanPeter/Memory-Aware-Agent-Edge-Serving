"""Gate check for answer-level branching (self-consistency over forked KV), before building it.

Question: when an agent gives its final answer, do N sampled answers from the same context, combined
by majority vote, answer more questions correctly than the single greedy answer? If not, forking
branches at the answer step cannot raise goodput and the idea stops here.

Three steps, only `sample` needs the GPU:

  prepare  Rebuild each task's final-step prompt from an earlier run, offline. A replay LLM feeds the
           agent the recorded outputs while the real tools run, so the prompt is built by the same
           code as in the run; every step's prompt length is checked against the run's req_start
           events. Supports runs without selective KV and runs with text deletion (`--selective
           text`, deterministic offline); runs with in-place KV deletion are refused because their
           prompts depend on token boundaries.
  sample   Send every final prompt N times to llama-server with temperature > 0 (one slot per worker,
           so samples after the first reuse the cached prompt). Resumable.
  report   Majority vote over {greedy answer} + the first N-1 samples, for N in 1, 3, 5, 8: EM / F1,
           pass@N (any of the N answers correct: the ceiling for voting), paired dEM vs greedy with a
           bootstrap CI over questions, abstentions, and the KV a branch would hold with and without
           a forked context.

Decision rule (fixed before any sample is drawn):
  GO      majority@5 paired dEM vs greedy has a 95% CI lower bound > 0 on the trimmed-context source.
  NO-GO   otherwise. If pass@8 - greedy EM < 0.05 as well, the answer step has no headroom at all.

    uv run python -m bench.sc_gate prepare results/p3_cap16k/text_r1.75/rep0 results/sc_gate/trimmed
    uv run python -m bench.sc_gate sample results/sc_gate/trimmed --n 8 --k 8
    uv run python -m bench.sc_gate report results/sc_gate/trimmed
"""
from __future__ import annotations

import argparse
import asyncio
import json
import random
import statistics
import sys
from collections import Counter
from pathlib import Path
from typing import Any

from edgeserve.agent import Agent, parse_action
from edgeserve.data import HotpotItem, load_split
from edgeserve.eval import exact_match, f1_score, normalize_answer
from edgeserve.events import EventLog
from edgeserve.llm import LLMResult
from edgeserve.profiles import Profile, load_profiles

NS = (1, 3, 5, 8)
GATE_N = 5


# ---------------------------------------------------------------- prepare (offline)

class ReplayLLM:
    """Answers the agent's requests with one task's recorded outputs, in order, and keeps each prompt."""

    def __init__(self, steps: list[dict[str, Any]]) -> None:
        self.steps = steps
        self.calls: list[dict[str, Any]] = []

    async def generate(self, prompt: str, n_predict: int, stop: list[str], slot: int = -1,
                       ignore_eos: bool = False) -> LLMResult:
        i = len(self.calls)
        if i >= len(self.steps):
            raise RuntimeError(f"replay asked for step {i + 1}, the run recorded {len(self.steps)}")
        rec = self.steps[i]
        self.calls.append({"prompt": prompt, "n_predict": n_predict, "stop": list(stop), "kind": rec["kind"]})
        ok = bool(rec["llm"].get("ok"))
        return LLMResult(ok=ok, text=rec.get("output", ""), error=None if ok else "recorded failure", slot=slot)


def _final_step(steps: list[dict[str, Any]]) -> int | None:
    """Index of the step that produced the answer: a react step with finish, or the forced finish."""
    for i in range(len(steps) - 1, -1, -1):
        s = steps[i]
        if s["kind"] == "forced_finish" or (s["kind"] == "react" and s.get("action") == "finish"):
            return i
    return None


async def replay_task(row: dict[str, Any], item: HotpotItem, profile: Profile, corpus: Any,
                      selective: dict[str, Any] | None, prompt_chars: dict[int, int]) -> dict[str, Any]:
    """Rebuild one task's final-step prompt. Returns a prompt record, or {"skip": reason}."""
    steps = row["trace"]["steps"]
    if profile.mode != "react" or profile.explain_tokens > 0:
        return {"skip": "not a plain react profile"}
    final = _final_step(steps)
    if final is None or not row.get("prediction"):
        return {"skip": f"no answer (status {row['status']})"}
    llm = ReplayLLM(steps)
    sel = None
    if selective:
        from edgeserve.kvtrim import SelectiveKV
        sel = SelectiveKV(None, "text", selective["scorer"], selective["keep"], selective["keep_last"],
                          selective["trigger"])
    agent = Agent(llm, corpus, EventLog(), seed=0, delay_scale=0.0, kvm=None, selective=sel)
    trace = await agent.run(row["task_id"], item, profile, slot=-1)
    # The replay must retrace the run: same steps, same prompt lengths, same answer.
    if len(llm.calls) != len(steps):
        return {"skip": f"replay made {len(llm.calls)} requests, the run {len(steps)}"}
    for n, call in enumerate(llm.calls, start=1):
        want = prompt_chars.get(n)
        if want is not None and want != len(call["prompt"]):
            return {"skip": f"step {n}: replayed prompt has {len(call['prompt'])} chars, the run {want}"}
    if trace.prediction != row["prediction"]:
        return {"skip": "replayed answer differs from the recorded one"}
    call, rec = llm.calls[final], steps[final]
    gold = row["gold"]
    return {
        "task_id": row["task_id"], "qid": row["qid"], "profile": row["profile"], "status": row["status"],
        "kind": rec["kind"], "prompt": call["prompt"], "n_predict": call["n_predict"], "stop": call["stop"],
        "gold": gold, "greedy": row["prediction"], "greedy_em": exact_match(row["prediction"], gold),
        "greedy_f1": f1_score(row["prediction"], gold),
        "ctx_tokens": int(rec["llm"].get("prompt_n", 0)) + int(rec["llm"].get("cache_n", 0)),
        "greedy_predicted_n": int(rec["llm"].get("predicted_n", 0)),
    }


async def prepare_rows(rows: list[dict[str, Any]], items: dict[str, HotpotItem], profiles: dict[str, Profile],
                       corpus: Any, selective: dict[str, Any] | None,
                       chars: dict[tuple[str, int], int]) -> tuple[list[dict[str, Any]], Counter]:
    out, skipped = [], Counter()
    for row in rows:
        per_step = {s: c for (t, s), c in chars.items() if t == row["task_id"]}
        r = await replay_task(row, items[row["qid"]], profiles[row["profile"]], corpus, selective, per_step)
        if "skip" in r:
            skipped[r["skip"].split(":")[0]] += 1
        else:
            out.append(r)
    return out, skipped


def cmd_prepare(args: argparse.Namespace) -> None:
    from edgeserve.corpus import Corpus

    run, out = Path(args.run), Path(args.out)
    meta = json.loads((run / "meta.json").read_text(encoding="utf-8"))
    selective = meta.get("selective")
    if selective and selective.get("mechanism") != "text":
        sys.exit(f"{run}: selective mechanism {selective.get('mechanism')!r} cannot be replayed exactly; "
                 "use a run without selective KV or with --selective text")
    rows = [json.loads(line) for line in (run / "tasks.jsonl").read_text(encoding="utf-8").splitlines() if line]
    chars: dict[tuple[str, int], int] = {}
    with open(run / "events.jsonl", encoding="utf-8") as f:
        for line in f:
            if '"req_start"' in line:
                e = json.loads(line)
                chars[(e["task_id"], e["step"])] = e["prompt_chars"]
    items = {it.id: it for split in args.splits for it in load_split(split)}
    corpus = Corpus.load(with_bm25=True)
    records, skipped = asyncio.run(prepare_rows(rows, items, load_profiles(), corpus, selective, chars))
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "prompts.jsonl", "w", encoding="utf-8", newline="\n") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    info = {"source_run": str(run), "selective": selective, "tasks": len(rows), "prompts": len(records),
            "skipped": dict(skipped)}
    (out / "prepare.json").write_text(json.dumps(info, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(info, indent=1))


# ---------------------------------------------------------------- sample (GPU)

async def _sample_task(client: Any, rec: dict[str, Any], slot: int, n: int, temperature: float,
                       seed0: int) -> dict[str, Any]:
    samples = []
    for i in range(n):
        body = {"prompt": rec["prompt"], "n_predict": rec["n_predict"], "stop": rec["stop"], "stream": False,
                "cache_prompt": True, "id_slot": slot, "temperature": temperature, "seed": seed0 + i}
        r = await client.post("/completion", json=body)
        r.raise_for_status()
        msg = r.json()
        t = msg.get("timings", {})
        samples.append({"seed": seed0 + i, "text": msg.get("content", ""),
                        "prompt_n": int(t.get("prompt_n", 0)), "cache_n": int(t.get("cache_n", 0)),
                        "predicted_n": int(t.get("predicted_n", 0)),
                        "predicted_ms": float(t.get("predicted_ms", 0.0))})
    return {"task_id": rec["task_id"], "temperature": temperature, "samples": samples}


async def _sample_all(args: argparse.Namespace) -> None:
    import httpx

    out = Path(args.dir)
    prompts = [json.loads(line) for line in (out / "prompts.jsonl").read_text(encoding="utf-8").splitlines() if line]
    path = out / "samples.jsonl"
    done = set()
    if path.exists():
        done = {json.loads(line)["task_id"] for line in path.read_text(encoding="utf-8").splitlines() if line}
    todo = [p for p in prompts if p["task_id"] not in done]
    queue: asyncio.Queue = asyncio.Queue()
    for p in todo:
        queue.put_nowait(p)
    async with httpx.AsyncClient(base_url=args.url, timeout=300.0) as client:
        props = (await client.get("/props")).json()
        (out / "sample_meta.json").write_text(json.dumps({
            "url": args.url, "n": args.n, "temperature": args.temperature, "seed0": args.seed0, "k": args.k,
            "server": {k: props.get(k) for k in ("build_info", "model_path", "total_slots",
                                                 "default_generation_settings")},
        }, indent=1) + "\n", encoding="utf-8")
        f = open(path, "a", encoding="utf-8", newline="\n")
        finished = 0

        async def worker(slot: int) -> None:
            nonlocal finished
            while not queue.empty():
                rec = queue.get_nowait()
                res = await _sample_task(client, rec, slot, args.n, args.temperature, args.seed0)
                f.write(json.dumps(res, ensure_ascii=False) + "\n")
                f.flush()
                finished += 1
                if finished % 20 == 0:
                    print(f"{finished}/{len(todo)} tasks sampled", flush=True)

        try:
            await asyncio.gather(*(worker(s) for s in range(args.k)))
        finally:
            f.close()
    print(f"done: {len(done) + finished}/{len(prompts)} tasks in {path}")


def cmd_sample(args: argparse.Namespace) -> None:
    asyncio.run(_sample_all(args))


# ---------------------------------------------------------------- report (offline)

def sample_answer(kind: str, text: str) -> str | None:
    """The answer a branch gives, or None if it did not answer (e.g. it chose to search again)."""
    if kind == "forced_finish":
        return text.strip() or None
    parsed = parse_action(text)
    return parsed[1] if parsed and parsed[0] == "finish" else None


def vote(answers: list[str | None]) -> str:
    """Majority over normalized answers; answers[0] is the greedy one and wins ties it is part of.
    Abstentions (None) do not vote; if every branch abstains, the greedy answer stands."""
    greedy = answers[0] or ""
    votes = Counter(normalize_answer(a) for a in answers if a)
    if not votes:
        return greedy
    top = max(votes.values())
    tied = {a for a, c in votes.items() if c == top}
    if normalize_answer(greedy) in tied:
        return greedy
    return next(a for a in answers if a and normalize_answer(a) in tied)


def bootstrap_ci(diffs: list[float], reps: int = 5000, seed: int = 0) -> tuple[float, float]:
    rng = random.Random(seed)
    n = len(diffs)
    means = sorted(sum(rng.choice(diffs) for _ in range(n)) / n for _ in range(reps))
    return means[int(0.025 * reps)], means[int(0.975 * reps) - 1]


def evaluate(prompts: list[dict[str, Any]], samples: dict[str, dict[str, Any]],
             ns: tuple[int, ...] = NS) -> dict[str, Any]:
    rows = []
    for p in prompts:
        s = samples.get(p["task_id"])
        if s is None:
            continue
        answers = [p["greedy"]] + [sample_answer(p["kind"], x["text"]) for x in s["samples"]]
        rows.append((p, s, answers))
    n_max = 1 + min((len(s["samples"]) for _, s, _ in rows), default=0)
    out: dict[str, Any] = {"tasks": len(rows), "n_max": n_max, "by_n": {}}
    for n in ns:
        if n > n_max:
            continue
        em, f1, d_em, d_f1, pass_n = [], [], [], [], []
        for p, _, answers in rows:
            pred = vote(answers[:n])
            e, f = exact_match(pred, p["gold"]), f1_score(pred, p["gold"])
            em.append(e)
            f1.append(f)
            d_em.append(e - p["greedy_em"])
            d_f1.append(f - p["greedy_f1"])
            pass_n.append(float(any(a and exact_match(a, p["gold"]) for a in answers[:n])))
        lo, hi = bootstrap_ci(d_em)
        out["by_n"][n] = {"em": statistics.mean(em), "f1": statistics.mean(f1), "pass": statistics.mean(pass_n),
                          "d_em": statistics.mean(d_em), "d_em_ci": [lo, hi], "d_f1": statistics.mean(d_f1),
                          "changed": sum(x != 0 for x in d_em)}
    sampled = [(p, a) for p, _, answers in rows for a in answers[1:]]
    out["abstain"] = sum(a is None for _, a in sampled) / len(sampled) if sampled else 0.0
    out["agree_with_greedy"] = (sum(bool(a) and normalize_answer(a) == normalize_answer(p["greedy"])
                                    for p, a in sampled) / len(sampled)) if sampled else 0.0
    # KV one extra branch holds: its own generated tokens if the context is forked, else context + them.
    ctx = [p["ctx_tokens"] for p, _, _ in rows]
    gen = [x["predicted_n"] for _, s, _ in rows for x in s["samples"]]
    if ctx and gen:
        out["kv_per_branch"] = {"context_tokens": statistics.mean(ctx), "branch_tokens": statistics.mean(gen),
                                "forked": statistics.mean(gen), "copied": statistics.mean(ctx) + statistics.mean(gen)}
    return out


def cmd_report(args: argparse.Namespace) -> None:
    d = Path(args.dir)
    prompts = [json.loads(line) for line in (d / "prompts.jsonl").read_text(encoding="utf-8").splitlines() if line]
    samples = {}
    for line in (d / "samples.jsonl").read_text(encoding="utf-8").splitlines():
        if line:
            s = json.loads(line)
            samples[s["task_id"]] = s
    groups = {"all": prompts,
              "answered (ok)": [p for p in prompts if p["status"] == "ok"],
              "forced / parse_fail": [p for p in prompts if p["status"] != "ok"],
              "react_long": [p for p in prompts if p["profile"] == "react_long"],
              "react_short": [p for p in prompts if p["profile"] == "react_short"]}
    report = {name: evaluate(ps, samples) for name, ps in groups.items()}
    a = report["all"]
    gate = a["by_n"].get(GATE_N)
    greedy, top = a["by_n"].get(1), a["by_n"].get(max(a["by_n"]))
    verdict = None
    if gate:
        verdict = {"rule": f"majority@{GATE_N} paired dEM 95% CI lower bound > 0",
                   "d_em": gate["d_em"], "ci": gate["d_em_ci"], "go": gate["d_em_ci"][0] > 0,
                   "headroom_pass_minus_greedy": top["pass"] - greedy["em"] if top and greedy else None}
    report["verdict"] = verdict
    (d / "report.json").write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")

    print(f"{d}: {a['tasks']} tasks, up to N={a['n_max']}, abstain {a['abstain']:.1%}, "
          f"samples agreeing with greedy {a['agree_with_greedy']:.1%}")
    print(f"{'group':22} {'N':>2} {'EM':>6} {'F1':>6} {'pass@N':>7} {'dEM':>7} {'95% CI':>17} {'changed':>7}")
    for name, r in report.items():
        if name == "verdict":
            continue
        for n, m in r["by_n"].items():
            print(f"{name:22} {n:>2} {m['em']:6.3f} {m['f1']:6.3f} {m['pass']:7.3f} {m['d_em']:+7.3f} "
                  f"[{m['d_em_ci'][0]:+.3f}, {m['d_em_ci'][1]:+.3f}] {m['changed']:>7}")
    if kv := a.get("kv_per_branch"):
        print(f"KV per extra branch: forked {kv['forked']:.0f} tokens vs copied context {kv['copied']:.0f} "
              f"({kv['forked'] / kv['copied']:.1%})")
    if verdict:
        print(f"verdict: {'GO' if verdict['go'] else 'NO-GO'} ({verdict['rule']}: {verdict['d_em']:+.3f} "
              f"[{verdict['ci'][0]:+.3f}, {verdict['ci'][1]:+.3f}]); "
              f"headroom pass@{max(a['by_n'])} - greedy = {verdict['headroom_pass_minus_greedy']:+.3f}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prepare", help="rebuild final-step prompts from a run (offline)")
    p.add_argument("run")
    p.add_argument("out")
    p.add_argument("--splits", nargs="+", default=["dev"])
    p.set_defaults(fn=cmd_prepare)
    s = sub.add_parser("sample", help="draw N answers per prompt from llama-server")
    s.add_argument("dir")
    s.add_argument("--url", default="http://127.0.0.1:8080")
    s.add_argument("--n", type=int, default=8, help="samples per task (the greedy answer is an extra vote)")
    s.add_argument("--temperature", type=float, default=0.7)
    s.add_argument("--seed0", type=int, default=1)
    s.add_argument("--k", type=int, default=8, help="concurrent workers = slots used")
    s.set_defaults(fn=cmd_sample)
    r = sub.add_parser("report", help="vote, compare with greedy, apply the decision rule (offline)")
    r.add_argument("dir")
    r.set_defaults(fn=cmd_report)
    args = ap.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
