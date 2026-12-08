"""Does idle KV in other slots slow down decoding in the shared pool?

Fills `--idle-slots` slots with prompts of about `--idle-tokens` tokens each and
leaves them idle. Then A active streams (small prompts, on other slots) each generate
`--gen` tokens, and the server-reported decode time per token is recorded. One more
row puts the same number of tokens into the active stream's *own* context, to tell
"own context" apart from "other slots' context".

This decides the compute-optimal concurrency K* used to size a KV-pressure scenario
(README: Scenario S4). Re-run it on every new model / machine.

    uv run python scripts/bench_idle_kv.py                       # 96k pool, 8 slots
    uv run python scripts/bench_idle_kv.py --ctx 131072 --idle-levels 0 2 4 6
"""
from __future__ import annotations

import argparse
import asyncio
import json
import random
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from agentserve.core import registry  # noqa: E402
from agentserve.core.config import load_config  # noqa: E402
from agentserve.core.events import Clock  # noqa: E402
from agentserve.core.types import GenerationRequest  # noqa: E402

WORDS = ("memory cache token agent tool search file edit test run server slot queue budget "
         "context prefix admit evict swap restore decode prefill pool layer head model").split()


def filler(seed: str, n_words: int) -> str:
    rng = random.Random(seed)
    return " ".join(rng.choice(WORDS) + str(rng.randrange(1000)) for _ in range(n_words))


async def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=str(ROOT / "configs/experiments/_base.yaml"),
                    help="experiment config that supplies `model` and `backend`")
    ap.add_argument("--ctx", type=int, default=98304, help="KV pool in tokens")
    ap.add_argument("--parallel", type=int, default=8, help="server slots")
    ap.add_argument("--idle-tokens", type=int, default=16000, help="tokens per idle slot")
    ap.add_argument("--idle-levels", type=int, nargs="+", default=[0, 1, 2, 4], help="numbers of idle slots to test")
    ap.add_argument("--active", type=int, nargs="+", default=[1, 4], help="numbers of active streams to test")
    ap.add_argument("--active-tokens", type=int, default=1500, help="prompt tokens of each active stream")
    ap.add_argument("--gen", type=int, default=200, help="tokens generated per measurement")
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--out", default=str(ROOT / "results/bench_idle_kv.json"))
    args = ap.parse_args()

    n_active, n_idle = max(args.active), max(args.idle_levels)
    if n_active + n_idle > args.parallel:
        ap.error("need parallel >= max(active) + max(idle-levels)")
    need = n_idle * args.idle_tokens + n_active * (args.active_tokens + args.gen)
    if need > args.ctx:
        ap.error(f"the test needs {need} tokens, the pool has {args.ctx}")

    cfg = load_config(args.config)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    bcfg = {**cfg["backend"], "parallel": args.parallel, "ctx_size": args.ctx,
            "log_path": str(out_path.with_suffix(".server.log"))}
    backend = registry.build("backend", bcfg, model=cfg.get("model", {}), clock=Clock())

    seq = iter(range(10**9))

    async def gen(slot: int, text: str, max_tokens: int):
        res = await backend.generate(GenerationRequest(
            request_id=f"bench:{next(seq)}", task_id=f"bench:slot{slot}", step=0,
            messages=[{"role": "user", "content": text}], max_tokens=max_tokens,
            ignore_eos=True, slot=slot))
        if not res.ok:
            raise RuntimeError(f"slot {slot}: {res.status}: {res.error}")
        return res

    async def measure(texts: list[str]) -> dict[str, float]:
        """Median over repeats of the mean decode ms/token across the active streams."""
        per_tok, prompt = [], 0
        for _ in range(args.repeats + 1):  # the first pass prefills the prompts and is dropped
            rs = await asyncio.gather(*(gen(s, t, args.gen) for s, t in enumerate(texts)))
            per_tok.append(statistics.mean(r.decode_ms / r.completion_tokens for r in rs))
            prompt = rs[0].prompt_tokens
        ms = statistics.median(per_tok[1:])
        return {"ms_per_token": ms, "stream_tok_s": 1e3 / ms, "total_tok_s": len(texts) * 1e3 / ms,
                "prompt_tokens": prompt}

    rows: list[dict] = []
    await backend.start()
    try:
        # tokens per filler word, measured once on a short prompt
        cal = await gen(0, filler("cal", 400), 1)
        tpw = cal.prompt_tokens / 400
        await backend.slot_erase(0)
        small = [filler(f"active{s}", int(args.active_tokens / tpw)) for s in range(n_active)]
        big = filler("own", int(args.idle_tokens / tpw))

        own = await measure([big])
        rows.append({"case": "own context", "active": 1, "idle_slots": 0, "idle_tokens": 0, **own})
        await backend.slot_erase(0)

        idle_tokens, filled = 0, 0
        for level in sorted(args.idle_levels):
            while filled < level:
                slot = n_active + filled
                r = await gen(slot, filler(f"idle{slot}", int(args.idle_tokens / tpw)), 1)
                idle_tokens += r.prompt_tokens
                filled += 1
            for a in sorted(args.active):
                m = await measure(small[:a])
                rows.append({"case": "idle in other slots", "active": a, "idle_slots": level,
                             "idle_tokens": idle_tokens, **m})
                print(f"  idle {idle_tokens:>6} tok in {level} slot(s), {a} active: "
                      f"{m['ms_per_token']:.2f} ms/token", flush=True)

        # the idle KV must still be resident, or the numbers above mean nothing
        resident = []
        for i in range(filled):
            slot = n_active + i
            r = await gen(slot, filler(f"idle{slot}", int(args.idle_tokens / tpw)), 1)
            resident.append(r.cached_tokens / max(1, r.prompt_tokens))
    finally:
        meta = backend.meta()
        await backend.stop()

    base = {r["active"]: r["ms_per_token"] for r in rows if r["case"] != "own context" and r["idle_slots"] == 0}
    print(f"\n{'case':22s} {'active':>6s} {'idle tok':>9s} {'ms/token':>9s} {'vs no idle':>10s} {'total tok/s':>12s}")
    for r in rows:
        ref = base.get(r["active"])
        r["slowdown"] = r["ms_per_token"] / ref if ref else None
        rel = f"{r['slowdown']:.2f}x" if ref else "-"
        own_note = f" (own {r['prompt_tokens']} tok)" if r["case"] == "own context" else ""
        print(f"{r['case']:22s} {r['active']:>6d} {r['idle_tokens']:>9d} {r['ms_per_token']:>9.2f} "
              f"{rel:>10s} {r['total_tok_s']:>12.1f}{own_note}")
    if resident:
        print(f"idle KV still resident after the test: {min(resident):.0%} (minimum over idle slots)")
    out_path.write_text(json.dumps({"args": vars(args), "tokens_per_word": tpw, "rows": rows,
                                    "idle_resident_min": min(resident) if resident else None,
                                    "backend": meta}, indent=2, default=str))
    print(f"-> {out_path}")


if __name__ == "__main__":
    asyncio.run(main())
