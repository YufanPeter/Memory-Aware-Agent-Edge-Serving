"""Edge-compute probe: how prefill and decode slow down when the A10G's SM clock is locked low.

Why: on the A10G, in-place KV deletion and text deletion + re-prefill tie on goodput, because a
re-prefill is cheap there (docs/phase2_ideas.md 4.6-4.7). An edge GPU has far less compute. Locking
the graphics clock (`nvidia-smi -lgc`) lowers compute while memory bandwidth stays (the memory clock is
fixed on this card), so prefill (compute-bound) should slow more than decode (bandwidth-bound).
What matters for deletion is that ratio: re-prefill time per token over decode time per token.

Decision rule (fixed before running): if at some clock the ratio
    prefill ms per token / decode ms per token (8 slots decoding together)
is >= 2x its value at the default clock, the capacity comparison kv vs text is worth re-running at
that clock; otherwise stop.

Needs passwordless sudo for nvidia-smi. Starts its own server (scripts/start_server.sh) on PORT, and
always resets the clocks (`nvidia-smi -rgc`) on exit.

    uv run python -m bench.edge_clock_probe --clocks 1710 1200 900 600 420 300
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import statistics
import subprocess
import time
from pathlib import Path
from typing import Any

import httpx

PORT = 8091
URL = f"http://127.0.0.1:{PORT}"
OUT = Path("results/edge_clock")


def ids(n: int, seed: int) -> list[int]:
    """Token ids well inside Qwen2.5's vocab; different seeds share no prefix (no cache reuse)."""
    return [1000 + (seed * 7919 + i * 104729) % 50000 for i in range(n)]


def smi(*args: str) -> str:
    return subprocess.run(["sudo", "-n", "nvidia-smi", *args], check=True, capture_output=True, text=True).stdout


def sm_clock() -> int:
    out = subprocess.run(["nvidia-smi", "--query-gpu=clocks.sm", "--format=csv,noheader,nounits"],
                         check=True, capture_output=True, text=True).stdout
    return int(out.strip().splitlines()[0])


async def complete(c: httpx.AsyncClient, slot: int, prompt: list[int], n_predict: int) -> dict[str, Any]:
    r = await c.post("/completion", json={"prompt": prompt, "n_predict": n_predict, "id_slot": slot,
                                          "cache_prompt": False, "temperature": 0.0, "ignore_eos": True})
    r.raise_for_status()
    return r.json()["timings"]


async def measure(c: httpx.AsyncClient, clock: int, seed: int, reps: int) -> dict[str, Any]:
    res: dict[str, Any] = {"clock_set": clock}
    for n in (2048, 8192):
        ms = []
        for r in range(reps):
            t = await complete(c, 0, ids(n, seed + 100 * r + n), 1)
            ms.append(t["prompt_ms"])
        res[f"prefill_{n}_ms"] = statistics.median(ms)
        res[f"prefill_{n}_ms_per_token"] = statistics.median(ms) / n
    # 8 slots decoding together, each on its own 2k context (closer to serving than one slot alone)
    tpot = []
    for r in range(reps):
        ts = await asyncio.gather(*(complete(c, s, ids(2048, seed + 1000 * r + s), 128) for s in range(8)))
        tpot.append(statistics.median(t["predicted_ms"] / t["predicted_n"] for t in ts))
    res["decode8_ms_per_token"] = statistics.median(tpot)
    single = await complete(c, 0, ids(2048, seed + 9999), 128)
    res["decode1_ms_per_token"] = single["predicted_ms"] / single["predicted_n"]
    res["clock_measured"] = sm_clock()
    res["ratio"] = res["prefill_2048_ms_per_token"] / res["decode8_ms_per_token"]
    return res


async def run(clocks: list[int], reps: int) -> list[dict[str, Any]]:
    rows = []
    async with httpx.AsyncClient(base_url=URL, timeout=600.0) as c:
        await complete(c, 0, ids(512, 7), 8)   # warm-up
        for i, clock in enumerate(clocks):
            smi("-lgc", f"{clock},{clock}")
            time.sleep(1.0)
            row = await measure(c, clock, seed=10_000 * (i + 1), reps=reps)
            rows.append(row)
            print(json.dumps(row), flush=True)
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--clocks", type=int, nargs="+", default=[1710, 1200, 900, 600, 420, 300])
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--ctx", type=int, default=32768)
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "CTX": str(args.ctx), "PARALLEL": "8", "PORT": str(PORT),
           "CMD_OUT": str(OUT / "server_cmd.txt")}
    env.setdefault("LLAMA_SERVER", str(Path.home() / "llama.cpp/build/bin/llama-server"))
    log = open(OUT / "server.log", "w", encoding="utf-8")
    server = subprocess.Popen(["scripts/start_server.sh"], env=env, stdout=log, stderr=subprocess.STDOUT)
    try:
        for _ in range(120):
            try:
                if httpx.get(f"{URL}/health", timeout=2.0).status_code == 200:
                    break
            except httpx.HTTPError:
                pass
            time.sleep(1.0)
        else:
            raise RuntimeError("server did not become healthy")
        rows = asyncio.run(run(args.clocks, args.reps))
    finally:
        try:
            smi("-rgc")
        finally:
            server.terminate()
            server.wait(timeout=60)
            log.close()
    base = rows[0]["ratio"]
    for r in rows:
        r["ratio_vs_default"] = r["ratio"] / base
    (OUT / "probe.json").write_text(json.dumps(rows, indent=1) + "\n", encoding="utf-8")
    print(f"{'clock':>6} {'meas':>5} {'pf2k ms':>8} {'pf8k ms':>8} {'pf ms/tok':>9} {'dec8 ms':>8} "
          f"{'dec1 ms':>8} {'ratio':>6} {'vs dflt':>7}")
    for r in rows:
        print(f"{r['clock_set']:>6} {r['clock_measured']:>5} {r['prefill_2048_ms']:8.0f} {r['prefill_8192_ms']:8.0f} "
              f"{r['prefill_2048_ms_per_token']:9.3f} {r['decode8_ms_per_token']:8.1f} {r['decode1_ms_per_token']:8.1f} "
              f"{r['ratio']:6.3f} {r['ratio_vs_default']:7.2f}x")
    best = max(rows, key=lambda r: r["ratio_vs_default"])
    go = best["ratio_vs_default"] >= 2.0
    print(f"verdict: {'GO' if go else 'NO-GO'} (best {best['ratio_vs_default']:.2f}x at {best['clock_set']} MHz; "
          "rule: >= 2x the default prefill/decode ratio)")


if __name__ == "__main__":
    main()
