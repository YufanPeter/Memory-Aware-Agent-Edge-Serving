"""Interleaved A/B of two sweep variants with a raw-speed calibration around every run.

    uv run python experiments/ab_interleaved.py configs/experiments/headroom_ab.yaml

For a config with two scheduler variants and seeds s0, s1, ...: seed s0 runs A B B A, s1 runs
B A A B, and so on, so a drift of the machine's speed hits both variants alike. Before each
run and after the last, a fresh server decodes a fixed batch (4 requests at once, about 1000
prompt tokens and 128 output tokens each); its tokens/s goes to calibration.jsonl. Runs go to
results/<name>/<k>_<point_id>/ (k = position in the sequence).
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from agentserve.core.config import expand_sweep, load_config  # noqa: E402
from agentserve.core import registry  # noqa: E402
from agentserve.core.types import GenerationRequest  # noqa: E402
from agentserve.runner import run_point  # noqa: E402

FILLER = "The committee reviewed item {i} of the report and noted that the figures for region {j} were revised. "


async def calibrate(point: dict) -> dict:
    registry.load_plugins(point.get("plugins"))
    backend = registry.build("backend", dict(point["backend"]), model=point.get("model", {}))
    await backend.start()
    try:
        reqs = [GenerationRequest(f"cal{k}", f"cal{k}", 0,
                                  [{"role": "user", "content": "".join(FILLER.format(i=i, j=k) for i in range(48))}],
                                  max_tokens=128, ignore_eos=True) for k in range(4)]
        t0 = time.perf_counter()
        res = await asyncio.gather(*(backend.generate(r) for r in reqs))
        wall = time.perf_counter() - t0
        assert all(r.ok for r in res), [r.error for r in res]
        return {"t": time.time(), "wall_s": wall,
                "prompt_tokens": sum(r.prompt_tokens for r in res),
                "out_tokens": sum(r.completion_tokens for r in res),
                "decode_tok_s": sum(r.completion_tokens for r in res) / (max(r.decode_ms for r in res) / 1e3),
                "prefill_tok_s": sum(r.prompt_tokens for r in res) / (max(r.prefill_ms for r in res) / 1e3)}
    finally:
        await backend.stop()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--out", default=str(ROOT / "results"))
    args = ap.parse_args()
    cfg = load_config(Path(args.config).resolve())
    os.chdir(ROOT)
    points = dict(expand_sweep(cfg))
    seeds = cfg["seeds"]
    variants = sorted({pid.rsplit("__seed=", 1)[0] for pid in points})
    assert len(variants) == 2, variants
    a, b = variants
    order = []
    for n, seed in enumerate(seeds):
        order += [f"{v}__seed={seed}" for v in ((a, b, b, a) if n % 2 == 0 else (b, a, a, b))]
    root = Path(args.out).resolve() / cfg["name"]
    root.mkdir(parents=True, exist_ok=True)
    cal_path = root / "calibration.jsonl"
    print(f"[{cfg['name']}] order: {order}", flush=True)

    def cal(k: int) -> None:
        c = {"before_run": k, **asyncio.run(calibrate(points[order[0]]))}
        with cal_path.open("a") as f:
            f.write(json.dumps(c) + "\n")
        print(f"  calibration {k}: decode {c['decode_tok_s']:.1f} tok/s, prefill {c['prefill_tok_s']:.0f} tok/s", flush=True)

    for k, pid in enumerate(order):
        out = root / f"{k}_{pid}"
        if (out / "summary.json").exists():
            print(f"  {k} {pid}: done, skipping")
            continue
        cal(k)
        s = asyncio.run(run_point(points[pid], out))
        print(f"  {k} {pid}: {s['n_finished']} ok, {s['n_failed']} failed, "
              f"{s['throughput_tasks_per_min']:.2f} tasks/min, p95 {s['task_latency_p95']:.1f}s", flush=True)
    cal(len(order))


if __name__ == "__main__":
    main()
