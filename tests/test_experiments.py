"""Validate the replay catalog without model weights or the HotpotQA corpus."""
import json
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
EXP = ROOT / "experiments"


def test_frozen_workloads_match_specs():
    specs = {p.stem: p for p in (EXP / "specs").glob("*.yaml")}
    frozen = {p.stem: p for p in (EXP / "workloads").glob("*.json")}
    assert specs and specs.keys() == frozen.keys()
    for name, path in specs.items():
        spec = yaml.safe_load(path.read_text(encoding="utf-8"))
        data = json.loads(frozen[name].read_text(encoding="utf-8"))
        assert name == spec["name"]
        assert spec == data["meta"], name
        assert len(data["tasks"]) == spec["n_tasks"], name


def test_sweep_inputs_exist():
    for group in ("baseline", "selective_kv", "ablation"):
        paths = list((EXP / group).glob("*.yaml"))
        assert paths, group
        for path in paths:
            sweep = yaml.safe_load(path.read_text(encoding="utf-8"))
            assert sweep["points"], path
            for point in sweep["points"]:
                params = {**sweep.get("defaults", {}), **point}
                assert (ROOT / params["workload"]).is_file(), (path, point["name"])
