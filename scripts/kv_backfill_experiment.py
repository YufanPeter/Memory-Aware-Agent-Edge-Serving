"""Run the smoke, dev selection, and paired 16k KV backfill experiments."""
from __future__ import annotations

import argparse
import hashlib
import json
import random
from pathlib import Path
from statistics import mean
from typing import Any

from analysis.check_kvm import check
from edgeserve.workload import make_workload, save_workload
from scripts.sweep import DEFAULTS, run_point

CAPACITY = 53.5
POOL = 16384
POLICIES = {
    "a": "base_fork",
    "b": "base_fork_backfill",
    "c": "base_fork_backfill_reserved",
}
RHOS = (1.5, 1.75, 2.0)
DEV_SEEDS = (101, 102)
TEST_SEEDS = range(3, 9)
BATCH_SEEDS = range(3, 6)
SMOKE = Path("workloads/p3_smoke16k.json")
DEFAULT_OUT = Path("results/kv_backfill")
MODEL = "models/qwen2.5-7b-instruct-q4_k_m-00001-of-00002.gguf"


def load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def workload(root: Path, split: str, load: int | None, seed: int, dry: bool) -> Path:
    name = f"{split}_{load if load is not None else 'batch'}_s{seed}"
    path = root / "workloads" / f"{name}.json"
    arrival: dict[str, Any] = {"type": "batch"}
    if load is not None:
        on = CAPACITY * load / 100 / 60 / 0.6
        arrival = {"type": "bursty", "rate_on": round(on, 4), "rate_off": round(0.2 * on, 4),
                   "mean_on_s": 60, "mean_off_s": 60, "fixed_periods": True}
    spec = {"name": name, "split": split, "n_tasks": 200 if split == "dev" else 500, "seed": seed,
            "mix": {"react_long": 0.7, "react_short": 0.3}, "arrival": arrival}
    if dry:
        return path
    if path.exists():
        if load_json(path)["meta"] != spec:
            raise SystemExit(f"Frozen workload at {path} differs from the experiment config")
    else:
        save_workload(make_workload(spec), path)
    return path


def point(root: Path, stage: str, arm: str, rho: float, path: Path, defaults: dict[str, Any],
          dry: bool) -> Path:
    name = f"{path.stem}_{arm}_r{rho:.2f}"
    out = root / stage / name / "rep0"
    params = {**defaults, "policy": POLICIES[arm], "overcommit": rho, "workload": str(path)}
    if not dry and not (out / "summary.json").exists():
        out.mkdir(parents=True, exist_ok=True)
        (out / "implementation.sha256").write_text(defaults["implementation"] + "\n", encoding="utf-8")
    if dry or not (out / "summary.json").exists():
        run_point(name, params, 0, out, dry)
    if not dry:
        artifacts = ("meta.json", "summary.json", "tasks.jsonl", "events.jsonl", "server.log",
                     "implementation.sha256")
        if not all((out / file).is_file() for file in artifacts):
            raise SystemExit(f"Incomplete run at {out}. Inspect its runner and server logs before resuming.")
        meta = load_json(out / "meta.json")
        digest = hashlib.sha256(path.read_bytes()).hexdigest()[:16]
        if (meta["workload_sha"] != digest or meta["policy"]["name"] != POLICIES[arm]
                or meta["policy"]["overcommit"] != rho or meta["pool_tokens"] != POOL or meta["mock"]
                or (out / "implementation.sha256").read_text(encoding="utf-8").strip()
                != defaults["implementation"]):
            raise SystemExit(f"Run at {out} does not match the experiment configuration or serving code")
    return out


def safe(run: Path) -> bool:
    s = load_json(run / "summary.json")
    kvm = s["kvm"]
    server = check(run)
    return (not s["failed"] and not kvm["refused"] and not server["server_overflows"]
            and not server["server_purges"]
            and kvm["peak_resident_tokens"] <= int((1 - kvm["policy"]["margin"]) * POOL))


def smoke(root: Path, defaults: dict[str, Any], dry: bool) -> None:
    out = point(root, "smoke", "c", 1.75, SMOKE, defaults, dry)
    if dry:
        return
    actions = load_json(out / "summary.json")["kvm"]["backfill"]
    if not safe(out) or not actions.get("grant") or not actions.get("dispatch") or not actions.get("settle"):
        raise SystemExit(f"Smoke failed safety or did not exercise the full backfill lifecycle at {out}")
    print("GPU smoke passed", flush=True)


def tune(root: Path, defaults: dict[str, Any], dry: bool) -> float:
    rows: dict[str, list[dict[str, Any]]] = {arm: [] for arm in ("a", "c")}
    for rho in RHOS:
        for seed in DEV_SEEDS:
            path = workload(root, "dev", 80, seed, dry)
            arms = ("a", "c") if seed == DEV_SEEDS[0] else ("c", "a")
            for arm in arms:
                out = point(root, "dev", arm, rho, path, defaults, dry)
                if not dry:
                    summary = load_json(out / "summary.json")
                    rows[arm].append({"rho": rho, "seed": seed, "safe": safe(out),
                                      "p95_s": summary["latency_p95_s"], "run": str(out)})
    if dry:
        return 1.75
    eligible = [rho for rho in RHOS if all(r["safe"] for r in rows["a"] if r["rho"] == rho)]
    if not eligible:
        write_json(root / "dev.json", {"rho": None, "runs": rows})
        raise SystemExit("No baseline rho passed safety on both dev seeds")
    rho = min(eligible, key=lambda r: (mean(p["p95_s"] for p in rows["a"] if p["rho"] == r), r))
    passed = all(p["safe"] for p in rows["c"] if p["rho"] == rho)
    write_json(root / "dev.json", {"rho": rho, "passed": passed, "runs": rows,
                                   "implementation": defaults["implementation"]})
    if not passed:
        raise SystemExit(f"Protected backfill failed dev safety at the shared rho {rho}")
    print(f"Selected shared rho {rho} on dev", flush=True)
    return rho


def formal(root: Path, rho: float, defaults: dict[str, Any], dry: bool) -> None:
    rng = random.Random(711)
    runs = []
    for load, seeds, group in ((80, TEST_SEEDS, "ac"), (110, TEST_SEEDS, "abc"),
                               (None, BATCH_SEEDS, "ac")):
        for seed in seeds:
            path = workload(root, "test", load, seed, dry)
            arms = list(group)
            rng.shuffle(arms)
            for arm in arms:
                name = f"{path.stem}_{arm}_r{rho:.2f}"
                stage = "batch" if load is None else f"l{load}"
                runs.append({"stage": stage, "seed": seed, "arm": arm,
                             "workload": str(path), "run": str(root / stage / name / "rep0")})
    if not dry:
        write_json(root / "formal.json", {"rho": rho, "runs": runs, "implementation": defaults["implementation"]})
    for run in runs:
        point(root, run["stage"], run["arm"], rho, Path(run["workload"]), defaults, dry)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--stage", choices=("smoke", "dev", "formal", "all"), default="all")
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--llama-server", default="~/llama.cpp/build/bin/llama-server")
    ap.add_argument("--port", type=int, default=8094)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    digest = hashlib.sha256()
    for path in sorted(Path("edgeserve").glob("*.py")):
        digest.update(path.read_bytes())
    defaults = {**DEFAULTS, "ctx": POOL, "parallel": 64, "k": 8, "port": args.port,
                "llama_server": args.llama_server, "model": MODEL, "private_slots": True,
                "selective": "kv", "sel_scorer": "bm25", "sel_keep": 0.3, "sel_keep_last": 0,
                "sel_trigger": "always", "implementation": digest.hexdigest()}
    if args.stage in ("smoke", "all"):
        smoke(args.out, defaults, args.dry_run)
    if args.stage in ("dev", "all"):
        rho = tune(args.out, defaults, args.dry_run)
    if args.stage in ("formal", "all"):
        if args.stage == "formal":
            if args.dry_run:
                rho = 1.75
            else:
                dev = load_json(args.out / "dev.json")
                if not dev["passed"] or dev["implementation"] != defaults["implementation"]:
                    raise SystemExit("Run dev selection first with the current serving code")
                rho = dev["rho"]
        formal(args.out, rho, defaults, args.dry_run)


if __name__ == "__main__":
    main()
