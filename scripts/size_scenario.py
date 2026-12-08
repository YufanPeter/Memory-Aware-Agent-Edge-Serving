"""How much KV pressure does an experiment's workload put on the pool? (No model needed.)

Reads an experiment config, builds the same tasks, mix and tool delays the run will
use, and prints the offered load of every distinct workload in its sweep
(agentserve/workloads/sizing.py). The rates are yours to supply: measure them on the
target model and machine (scripts/bench_idle_kv.py), at about K* active streams.

    uv run python scripts/size_scenario.py configs/experiments/s4_fleet.yaml \
        --prefill-tok-s 4000 --decode-tok-s 35 --kstar 8
    uv run python scripts/size_scenario.py configs/experiments/s4_fleet.yaml --pool 131072
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from agentserve.core.config import expand_sweep, load_config, resolve, set_dotted  # noqa: E402
from agentserve.workloads.sizing import offered_load  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("config")
    ap.add_argument("--set", action="append", default=[], metavar="key=value")
    ap.add_argument("--prefill-tok-s", type=float, default=4000.0, help="prefill rate per stream at about K* streams")
    ap.add_argument("--decode-tok-s", type=float, default=35.0, help="decode rate per stream at about K* streams")
    ap.add_argument("--kstar", type=int, default=8, help="compute-optimal number of active streams")
    ap.add_argument("--pool", type=int, help="KV pool in tokens (default: the experiment's backend.ctx_size)")
    ap.add_argument("--chars-per-token", type=float, default=3.6)
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()

    path = Path(args.config).resolve()
    cfg = load_config(path)
    for kv in args.set:
        k, _, v = kv.partition("=")
        set_dotted(cfg, k, resolve(yaml.safe_load(v), path.parent))

    seen, rows = set(), []
    for point_id, point in expand_sweep(cfg):
        key = json.dumps([point["tasks"], point.get("agent"), point["workload"], point.get("seed")],
                         sort_keys=True, default=str)
        if key in seen:  # the scheduler does not change the offered load
            continue
        seen.add(key)
        o = offered_load(point, args.prefill_tok_s, args.decode_tok_s, args.kstar, args.pool, args.chars_per_token)
        rows.append({"point": point_id, **o.to_dict()})

    if args.json:
        print(json.dumps(rows, indent=2))
        return
    print(f"[{cfg['name']}] assumed rates: prefill {args.prefill_tok_s:.0f} tok/s, decode {args.decode_tok_s:.0f} tok/s "
          f"per stream, K* = {args.kstar}")
    for r in rows:
        k = lambda x: f"{x / 1e3:.1f}k"  # noqa: E731
        print(f"\n{r['point']}")
        if r["n_unscripted"]:
            print(f"  ({r['n_unscripted']} live tasks have no script and are not counted: this is the load of the "
                  f"{r['n_tasks']} scripted ones)")
        print(f"  {r['n_tasks']} tasks, {r['steps_p50']:.0f} steps (p50); peak context p50 / p90 / max = "
              f"{k(r['peak_tokens_p50'])} / {k(r['peak_tokens_p90'])} / {k(r['peak_tokens_max'])}")
        print(f"  per task: LLM {r['llm_s']:.0f} s + tools {r['tool_s']:.0f} s (idle share {r['idle_share']:.0%}); "
              f"mean context while alive {k(r['ctx_alive'])}; alive/active r = {r['alive_per_active']:.2f}")
        print(f"  at K* = {r['kstar']}: {r['saturation_rate'] * 60:.1f} tasks/min, {r['alive_agents']:.1f} agents alive, "
              f"resident KV demand {k(r['demand_tokens'])}")
        if r["pool_tokens"]:
            print(f"  pool {k(r['pool_tokens'])}: kappa = {r['kappa']:.2f}"
                  + ("  (KV binds before compute)" if r["kappa"] > 1 else "  (compute binds first)"))
        if r["rate"]:
            load = f", {r['load_at_rate']:.2f}x the pool" if r["load_at_rate"] is not None else ""
            print(f"  at their configured rate {r['rate'] * 60:.1f} tasks/min: {r['active_at_rate']:.1f} active streams, "
                  f"resident KV {k(r['resident_at_rate'])}{load}")


if __name__ == "__main__":
    main()
