"""Measure what agents answer when forced to finish early (value-based KV allocation, idea C).

analysis/value_alloc.py bounds the loss of capping steps at k by assuming every cut task that was
correct becomes wrong. This replaces that worst case with a measurement: for each task still without an
answer after k steps, rebuild the forced-finish prompt the agent would send at step k+1 (the agent's own
code, max_steps = k, replaying the run's recorded outputs; step prompt lengths are checked against the
run), decode it greedily as the agent does, and score the answer.

  prepare  offline: build the step-(k+1) forced-finish prompts  -> <out>/prompts.jsonl
  sample   one greedy request per prompt (temperature 0, like the run) -> <out>/answers.jsonl
  report   per k: recovered / lost / gained answers and the goodput bound with measured losses

    uv run python -m bench.value_cut_check prepare results/value_cut/text results/p3_cap16k/text_r1.75/rep0 ...
    uv run python -m bench.value_cut_check sample results/value_cut/text
    uv run python -m bench.value_cut_check report results/value_cut/text
"""
from __future__ import annotations

import argparse
import asyncio
import json
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any

from analysis.value_alloc import analyze
from bench.sc_gate import ReplayLLM
from edgeserve.agent import Agent
from edgeserve.data import load_split
from edgeserve.eval import exact_match, f1_score
from edgeserve.events import EventLog
from edgeserve.llm import LLMResult

CAPS = (3, 4, 5)


class CutReplayLLM(ReplayLLM):
    """Replays the first k recorded steps, then records the agent's next request (the forced finish)."""

    def __init__(self, steps: list[dict[str, Any]], k: int) -> None:
        super().__init__(steps)
        self.k = k
        self.cut: dict[str, Any] | None = None

    async def generate(self, prompt: str, n_predict: int, stop: list[str], slot: int = -1,
                       ignore_eos: bool = False) -> LLMResult:
        if len(self.calls) == self.k:
            self.cut = {"prompt": prompt, "n_predict": n_predict, "stop": list(stop)}
            self.calls.append({"prompt": prompt, "kind": "cut"})
            return LLMResult(ok=True, text="", slot=slot)
        return await super().generate(prompt, n_predict, stop, slot, ignore_eos)


async def build(run: Path, k: int, rows: list[dict[str, Any]], items: dict, profiles: dict, corpus: Any,
                selective: dict[str, Any] | None, chars: dict[tuple[str, int], int]) -> tuple[list, dict]:
    out, skipped = [], {}
    for row in rows:
        steps = row["trace"]["steps"]
        answer = next((s["step"] for s in steps if s["kind"] == "forced_finish"
                       or (s["kind"] == "react" and s.get("action") == "finish")), None)
        if answer is None or answer <= k:
            continue
        profile = replace(profiles[row["profile"]], max_steps=k)
        llm = CutReplayLLM(steps, k)
        sel = None
        if selective:
            from edgeserve.kvtrim import SelectiveKV
            sel = SelectiveKV(None, "text", selective["scorer"], selective["keep"], selective["keep_last"],
                              selective["trigger"])
        agent = Agent(llm, corpus, EventLog(), seed=0, delay_scale=0.0, kvm=None, selective=sel)
        await agent.run(row["task_id"], items[row["qid"]], profile, slot=-1)
        bad = next((n for n, c in enumerate(llm.calls[:k], start=1)
                    if chars.get((row["task_id"], n)) not in (None, len(c["prompt"]))), None)
        if llm.cut is None or bad is not None:
            reason = "no forced finish at k+1" if llm.cut is None else f"prompt length differs at step {bad}"
            skipped[reason] = skipped.get(reason, 0) + 1
            continue
        out.append({"run": str(run), "task_id": row["task_id"], "k": k, "gold": row["gold"],
                    "orig_pred": row["prediction"], "orig_em": row["em"], "orig_f1": row["f1"], **llm.cut})
    return out, skipped


def cmd_prepare(args: argparse.Namespace) -> None:
    from edgeserve.corpus import Corpus
    from edgeserve.profiles import load_profiles

    items = {it.id: it for it in load_split("dev")}
    profiles, corpus = load_profiles(), Corpus.load(with_bm25=True)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    records, info = [], {"runs": args.runs, "skipped": {}}
    for r in args.runs:
        run = Path(r)
        meta = json.loads((run / "meta.json").read_text(encoding="utf-8"))
        selective = meta.get("selective")
        if selective and selective.get("mechanism") != "text":
            sys.exit(f"{run}: in-place KV deletion cannot be replayed exactly; use a text-deletion or base run")
        rows = [json.loads(x) for x in (run / "tasks.jsonl").read_text(encoding="utf-8").splitlines() if x]
        chars = {}
        for line in (run / "events.jsonl").read_text(encoding="utf-8").splitlines():
            if '"req_start"' in line:
                e = json.loads(line)
                chars[(e["task_id"], e["step"])] = e["prompt_chars"]
        for k in CAPS:
            recs, skipped = asyncio.run(build(run, k, rows, items, profiles, corpus, selective, chars))
            records += recs
            for reason, n in skipped.items():
                info["skipped"][f"{run.name}/k{k}: {reason}"] = n
    with open(out / "prompts.jsonl", "w", encoding="utf-8", newline="\n") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    info["prompts"] = len(records)
    (out / "prepare.json").write_text(json.dumps(info, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(info, indent=1))


async def _sample(args: argparse.Namespace) -> None:
    import httpx

    d = Path(args.dir)
    prompts = [json.loads(x) for x in (d / "prompts.jsonl").read_text(encoding="utf-8").splitlines() if x]
    queue: asyncio.Queue = asyncio.Queue()
    for i, p in enumerate(prompts):
        queue.put_nowait((i, p))
    results: list[dict[str, Any] | None] = [None] * len(prompts)
    async with httpx.AsyncClient(base_url=args.url, timeout=300.0) as client:
        async def worker(slot: int) -> None:
            while not queue.empty():
                i, p = queue.get_nowait()
                r = await client.post("/completion", json={
                    "prompt": p["prompt"], "n_predict": p["n_predict"], "stop": p["stop"], "stream": False,
                    "cache_prompt": True, "id_slot": slot, "temperature": 0.0, "seed": 0})
                r.raise_for_status()
                msg = r.json()
                results[i] = {"task_id": p["task_id"], "run": p["run"], "k": p["k"], "text": msg.get("content", ""),
                              "predicted_n": msg.get("timings", {}).get("predicted_n")}
        await asyncio.gather(*(worker(s) for s in range(args.k)))
    with open(d / "answers.jsonl", "w", encoding="utf-8", newline="\n") as f:
        for r in results:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"{sum(r is not None for r in results)}/{len(prompts)} answers in {d / 'answers.jsonl'}")


def cmd_sample(args: argparse.Namespace) -> None:
    asyncio.run(_sample(args))


def cmd_report(args: argparse.Namespace) -> None:
    d = Path(args.dir)
    prompts = [json.loads(x) for x in (d / "prompts.jsonl").read_text(encoding="utf-8").splitlines() if x]
    answers = [json.loads(x) for x in (d / "answers.jsonl").read_text(encoding="utf-8").splitlines() if x]
    runs = sorted({p["run"] for p in prompts})
    bound = analyze([Path(r) for r in runs], caps=CAPS)
    correct = bound["correct"]
    report: dict[str, Any] = {"runs": runs, "tasks": bound["tasks"], "accuracy": bound["accuracy"], "caps": {}}
    print(f"{bound['tasks']} tasks from {len(runs)} runs, EM {bound['accuracy']:.3f}")
    print(f"{'k':>2} {'cut':>5} {'orig right':>10} {'still right':>11} {'gained':>6} {'net lost':>8} "
          f"{'worst lost':>10} {'KV·t saved':>10} {'bound worst':>11} {'bound measured':>14} {'F1 cut':>9}")
    for k in CAPS:
        ps = [(p, a) for p, a in zip(prompts, answers) if p["k"] == k]
        new_em = [exact_match(a["text"].strip(), p["gold"]) for p, a in ps]
        new_f1 = [f1_score(a["text"].strip(), p["gold"]) for p, a in ps]
        orig = sum(p["orig_em"] for p, _ in ps)
        kept = sum(e for (p, _), e in zip(ps, new_em) if p["orig_em"])
        gained = sum(e for (p, _), e in zip(ps, new_em) if not p["orig_em"])
        net_lost = orig - kept - gained
        saved = bound["caps"][k]["cut all"]["kv_saved_share"]
        row = {"cut": len(ps), "orig_correct": orig, "still_correct": kept, "gained": gained, "net_lost": net_lost,
               "net_lost_share": net_lost / correct, "worst_lost_share": bound["caps"][k]["cut all"]["lost_share"],
               "kv_saved_share": saved, "bound_worst": bound["caps"][k]["cut all"]["goodput_bound"],
               "bound_measured": (correct - net_lost) / correct / (1 - saved),
               "f1_cut_orig": sum(p["orig_f1"] for p, _ in ps) / max(1, len(ps)),
               "f1_cut_new": sum(new_f1) / max(1, len(ps))}
        report["caps"][k] = row
        print(f"{k:>2} {len(ps):>5} {orig:>10.0f} {kept:>11.0f} {gained:>6.0f} {row['net_lost_share']:8.1%} "
              f"{row['worst_lost_share']:10.1%} {saved:10.1%} {row['bound_worst']:11.3f} {row['bound_measured']:14.3f} "
              f"{row['f1_cut_orig']:.2f}->{row['f1_cut_new']:.2f}")
    (d / "report.json").write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prepare")
    p.add_argument("out")
    p.add_argument("runs", nargs="+")
    p.set_defaults(fn=cmd_prepare)
    s = sub.add_parser("sample")
    s.add_argument("dir")
    s.add_argument("--url", default="http://127.0.0.1:8080")
    s.add_argument("--k", type=int, default=8)
    s.set_defaults(fn=cmd_sample)
    r = sub.add_parser("report")
    r.add_argument("dir")
    r.set_defaults(fn=cmd_report)
    args = ap.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
