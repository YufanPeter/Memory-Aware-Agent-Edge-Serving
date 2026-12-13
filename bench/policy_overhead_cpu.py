"""Client CPU cost of the policy, which the run logs do not record (analysis/policy_overhead.py covers the rest).

The client is one asyncio event loop, so any CPU work of the policy pauses every agent for that long.

  bm25  Replays one recorded run's tasks through the real Agent (recorded model outputs, real tools, no server)
        with selective KV in text mode (the same selection as --selective kv, minus the tokenize/server calls,
        which the logs time) and times each trim: BM25 sentence scoring (selection.select_drop) and the whole
        client-side trim.
  kvm   Reads a cProfile of a MockLLM run with the KV manager (same policy, pool, rho and selective KV as the
        16k capacity runs) and reports CPU time inside edgeserve/kvm.py per LLM request. cProfile counts a
        coroutine's time only while it runs, not while it awaits, so waits for admission or room do not count.

    uv run python -m bench.policy_overhead_cpu bm25 --run results/p3_main16k/r1_l110_kv/rep0 --splits test
    uv run python -m cProfile -o results/overhead/kvm_mock.prof -m edgeserve.runner --workload \\
        experiments/workloads/p3_long_dev200.json --mock --policy base_fork --pool-tokens 16384 --slots 8 --k 8 \\
        --overcommit 1.75 --selective kv --sel-scorer bm25 --sel-keep 0.3 --sel-keep-last 0 --out results/overhead/kvm_mock
    uv run python -m bench.policy_overhead_cpu kvm --prof results/overhead/kvm_mock.prof --run results/overhead/kvm_mock
"""
from __future__ import annotations

import argparse
import asyncio
import json
import pstats
import statistics as st
import time
from pathlib import Path
from typing import Any

from edgeserve import selection
from edgeserve.agent import Agent
from edgeserve.data import load_split
from edgeserve.events import EventLog
from edgeserve.llm import LLMResult
from edgeserve.profiles import load_profiles


class ReplayLLM:
    """Answers the agent's requests with one task's recorded outputs, in order (no server)."""

    def __init__(self, steps: list[dict[str, Any]]) -> None:
        self.steps, self.n = steps, 0

    async def generate(self, prompt: str, n_predict: int, stop: list[str], slot: int = -1,
                       ignore_eos: bool = False) -> LLMResult:
        if self.n >= len(self.steps):
            raise RuntimeError(f"replay asked for step {self.n + 1}, the run recorded {len(self.steps)}")
        rec = self.steps[self.n]
        self.n += 1
        ok = bool(rec["llm"].get("ok"))
        return LLMResult(ok=ok, text=rec.get("output", ""), error=None if ok else "recorded failure", slot=slot)


def _pct(xs: list[float], q: float) -> float:
    xs = sorted(xs)
    return xs[int(q * (len(xs) - 1))]


def cmd_bm25(args: argparse.Namespace) -> dict[str, Any]:
    from edgeserve.corpus import Corpus
    from edgeserve.kvtrim import SelectiveKV

    run = Path(args.run)
    rows = [json.loads(x) for x in (run / "tasks.jsonl").read_text(encoding="utf-8").splitlines() if x]
    items = {it.id: it for s in args.splits for it in load_split(s)}
    profiles, corpus = load_profiles(), Corpus.load(with_bm25=True)
    select_ms: list[float] = []
    orig = selection.select_drop

    def timed(*a: Any, **k: Any) -> Any:
        t0 = time.perf_counter()
        out = orig(*a, **k)
        if out[1]:
            select_ms.append((time.perf_counter() - t0) * 1000)
        return out

    selection.select_drop = timed   # kvtrim imports it at call time, so the patch is seen
    trim_ms: list[float] = []

    async def go() -> None:
        for row in rows:
            prof = profiles[row["profile"]]
            if prof.mode != "react":
                continue
            sel = SelectiveKV(None, "text", "bm25", 0.3, 0, "always")
            orig_trim = sel.trim

            async def trim(slot: int, p: Any, _t=orig_trim) -> Any:
                t0 = time.perf_counter()
                r = await _t(slot, p)
                if r is not None:
                    trim_ms.append((time.perf_counter() - t0) * 1000)
                return r

            sel.trim = trim
            agent = Agent(ReplayLLM(row["trace"]["steps"]), corpus, EventLog(), delay_scale=0.0, selective=sel)
            try:
                await agent.run(row["task_id"], items[row["qid"]], prof, slot=-1)
            except RuntimeError:
                pass   # replay ran past the recorded steps (prompt diverged after a trim): timings so far count

    asyncio.run(go())
    selection.select_drop = orig
    out = {"trims": len(trim_ms), "select_ms_p50": _pct(select_ms, .5), "select_ms_p95": _pct(select_ms, .95),
           "select_ms_mean": st.mean(select_ms), "trim_ms_p50": _pct(trim_ms, .5), "trim_ms_p95": _pct(trim_ms, .95),
           "trim_ms_mean": st.mean(trim_ms)}
    print(f"BM25 selection over {len(select_ms)} trims: p50 {out['select_ms_p50']:.2f} ms, p95 "
          f"{out['select_ms_p95']:.2f} ms, mean {out['select_ms_mean']:.2f} ms")
    print(f"whole client-side trim (selection + spans, no tokenize/server): p50 {out['trim_ms_p50']:.2f} ms, "
          f"p95 {out['trim_ms_p95']:.2f} ms")
    return out


def cmd_kvm(args: argparse.Namespace) -> dict[str, Any]:
    stats = pstats.Stats(args.prof)
    by_file: dict[str, float] = {}
    for (fname, _line, _fn), (_cc, _nc, tt, _ct, _callers) in stats.stats.items():
        for key in ("edgeserve/kvm.py", "edgeserve/selection.py", "edgeserve/kvtrim.py", "edgeserve/agent.py"):
            if fname.endswith(key):
                by_file[key] = by_file.get(key, 0.0) + tt
    n_req = sum('"req_start"' in line for line in open(Path(args.run) / "events.jsonl", encoding="utf-8"))
    out = {"requests": n_req, **{f"{k}_ms_per_req": v * 1000 / n_req for k, v in by_file.items()}}
    print(f"{n_req} LLM requests in the mock run; own CPU time per request:")
    for k, v in sorted(by_file.items()):
        print(f"  {k:26} {v * 1000 / n_req:.3f} ms  (total {v:.2f} s)")
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("bm25")
    b.add_argument("--run", required=True)
    b.add_argument("--splits", nargs="+", default=["test"])
    k = sub.add_parser("kvm")
    k.add_argument("--prof", required=True)
    k.add_argument("--run", required=True)
    ap.add_argument("--json", type=Path)
    args = ap.parse_args()
    out = cmd_bm25(args) if args.cmd == "bm25" else cmd_kvm(args)
    if args.json:
        args.json.write_text(json.dumps(out, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
