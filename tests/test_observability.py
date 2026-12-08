"""Observability layer: event -> span / metric conversion, SLOs, generated rules and
dashboards. Fake backend only; no Prometheus/Jaeger needed."""
from __future__ import annotations

import importlib.util
import json
import re
from collections import Counter
from pathlib import Path

import pytest

from agentserve.observability.base import ExportContext
from agentserve.observability.metrics import CATALOG, MetricStore
from agentserve.observability.slo import evaluate, load_slo, store_from_events
from agentserve.runner import run_point

from tests.test_layers import read_events, toy_config

ROOT = Path(__file__).resolve().parents[1]


def pressured_config(tmp_path: Path, **over) -> dict:
    """Chunked, slot-managed run in a tight KV pool: preemptions, evictions, restores."""
    cfg = toy_config(
        scheduler={"type": "mem_aware", "order": "rr", "quantum": 8, "retention": {"type": "lru", "mode": "swap"}},
        monitors=[{"type": "scheduler_state", "interval": 0.01}, {"type": "occupancy", "interval": 0.01}],
        exporters=[{"type": "openmetrics_file", "path": str(tmp_path / "live.om"), "step": 0.05}],
        name="obs_test", **over)
    cfg["backend"].update(max_concurrency=3, kv_budget_tokens=500, completion_tokens=24)
    return cfg


@pytest.fixture(scope="module")
def run_dir(tmp_path_factory):
    import asyncio
    d = tmp_path_factory.mktemp("obs")
    summary = asyncio.run(run_point(pressured_config(d), d / "run"))
    return d / "run", summary


def ctx_for(run: Path) -> ExportContext:
    return ExportContext(run_id=f"obs_test/{run.name}", experiment="obs_test", wall_t0=1.7e9, policy="test",
                         caps={"kv_budget_tokens": 500}, slo=load_slo())


def test_run_exercises_pressure(run_dir):
    run, s = run_dir
    kinds = Counter(e["kind"] for e in read_events(run / "events.jsonl"))
    assert s["n_finished"] == 10
    assert kinds["chunk_done"] > kinds["request_done"]          # chunked
    assert kinds["slot_evict"] > 0 and kinds["run_start"] == 1
    assert json.loads((run / "meta.json").read_text())["wall_t0"] is not None


def test_span_tree(run_dir):
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
    from experiments.replay import replay
    from agentserve.observability.otel import OtelTraceExporter

    run, _ = run_dir
    mem = InMemorySpanExporter()
    ctx = ctx_for(run)
    replay(run, [OtelTraceExporter(span_exporter=mem)], ctx)
    spans = mem.get_finished_spans()
    events = read_events(run / "events.jsonl")
    by_id = {s.context.span_id: s for s in spans}
    roots = [s for s in spans if s.name == "agent.task"]
    assert len(roots) == 10 and all(s.parent is None for s in roots)
    for root in roots:
        tid = root.attributes["task.id"]
        assert f"{root.context.trace_id:032x}" == ctx.trace_id(tid)
        mine = [s for s in spans if s.context.trace_id == root.context.trace_id]
        reqs = [e for e in events if e["kind"] == "request_done" and e["task_id"] == tid]
        assert sum(s.name == "llm.request" for s in mine) == len(reqs)
        assert sum(s.name == "llm.chunk" for s in mine) == sum(r["n_chunks"] for r in reqs)
        assert sum(s.name.startswith("tool.") for s in mine) == sum(
            e["kind"] == "tool_end" and e["task_id"] == tid for e in events)
        for s in mine:  # children are inside their parent
            if s.parent is not None:
                p = by_id[s.parent.span_id]
                assert p.start_time <= s.start_time + 1000 and s.end_time <= p.end_time + 1000, s.name
        evicted = sum(e["kind"] == "slot_evict" and e.get("owner") == tid for e in events)
        assert sum(ev.name == "kv.evict" for ev in root.events) == evicted
        assert root.attributes["task.score.em"] == 1.0


@pytest.mark.parametrize("mode", ["swap", "erase"])
def test_task_done_during_eviction(mode):
    """A task finishing while its idle slot is being saved/erased must not get a
    slot_evict after task_done (its root span is closed) nor leak the swap image."""
    import asyncio
    from types import SimpleNamespace
    from agentserve.schedulers.retention import LRURetention
    from agentserve.schedulers.slots import SlotManager

    class Backend:
        def __init__(self):
            self.gate, self.discarded = asyncio.Event(), []

        async def slot_save(self, slot, name):
            await self.gate.wait()
            return {"tokens": 100}

        async def slot_erase(self, slot):
            await self.gate.wait()

        async def slot_discard(self, name):
            self.discarded.append(name)

    class Events:
        def __init__(self):
            self.log = []

        def emit(self, kind, **f):
            self.log.append((kind, f))

    async def scenario():
        be, ev = Backend(), Events()
        sm = SlotManager(be, 1, 1000, LRURetention(mode=mode), ev, SimpleNamespace(clock=SimpleNamespace(now=lambda: 0.0)))
        sm.slots[0].owner, sm.slots[0].tokens, sm.owner_slot["a"] = "a", 100, 0
        acq = asyncio.create_task(sm.acquire("b", 50))  # evicts a's idle slot
        await asyncio.sleep(0)
        sm.task_done("a")
        be.gate.set()
        await acq
        await asyncio.sleep(0)
        return sm, be, ev

    sm, be, ev = asyncio.run(scenario())
    evicts = [f for k, f in ev.log if k == "slot_evict"]
    assert len(evicts) == 1 and evicts[0]["owner"] is None and evicts[0]["mode"] == "stale"
    assert sm.swapped == {} and sm.owner_slot == {"b": 0} and sm.n_evictions == {"erase": 0, "swap": 0, "stale": 1}
    assert be.discarded == (["a"] if mode == "swap" else [])


def test_metrics_agree_with_summary(run_dir):
    run, s = run_dir
    store = store_from_events(run / "events.jsonl", load_slo())
    assert store.get("agentserve_tasks_finished_total", outcome="finished") == s["n_finished"]
    assert store.get("agentserve_tasks_arrived_total") == s["n_tasks"]
    assert store.get("agentserve_prompt_tokens_total") == s["prompt_tokens_total"]
    assert store.get("agentserve_prefill_tokens_total") == s["prefill_tokens_total"]
    assert store.get("agentserve_preemptions_total") == s["preemptions_total"]
    assert store.get("agentserve_kv_evictions_total", mode="swap") == s["evictions_swap"]
    assert store.get("agentserve_tasks_in_state", state="done") == 10
    assert store.get("agentserve_slot_state") >= 0 and store.data["agentserve_slot_state"]  # occupancy seen
    owners = {k: v for k, v in store.data["agentserve_slot_owner"].items()}
    current = Counter(k[0] for k, v in owners.items() if v == 1)
    assert all(n == 1 for n in current.values())  # at most one current owner per slot
    assert s["slo_task_success_attainment"] == 1.0 and s["slo_task_success_met"] == 1.0


def test_openmetrics_files(run_dir, tmp_path):
    from prometheus_client.openmetrics.parser import text_string_to_metric_families
    from experiments.replay import replay
    from agentserve.observability.openmetrics import OpenMetricsFileExporter

    run, _ = run_dir
    live = (run.parent / "live.om").read_text()      # written by the exporter attached to the live run
    assert 'run="obs_test/run"' in live and live.endswith("# EOF\n")
    # Syntax: one snapshot at the end (the python parser drops repeated histogram series,
    # promtool does not -- multi-timestamp files are checked below and by backfill.sh).
    one = tmp_path / "one.om"
    replay(run, [OpenMetricsFileExporter(path=str(one), step=1e9)], ctx_for(run))
    fams = {f.name for f in text_string_to_metric_families(one.read_text())}
    assert {"agentserve_task_latency_seconds", "agentserve_tasks_finished", "agentserve_task_state",
            "agentserve_scheduler_state_queue_len", "agentserve_slot_kv_tokens"} <= fams
    # Every series is contiguous and its timestamps strictly increase.
    last: dict = {}
    done: set = set()
    prev = None
    for line in live.splitlines():
        if line.startswith("#"):
            continue
        name_labels, _, rest = line.rpartition("} ")
        key = re.sub(r',?le="[^"]*"', "", re.sub(r"_(bucket|count|sum)\{", "{", name_labels))
        ts = float(rest.split()[-1])
        if key != prev:
            assert key not in done, key
            if prev:
                done.add(prev)
        assert ts >= last.get(key, 0)
        last[key], prev = ts, key


def test_slo_evaluate():
    slo = {"objectives": [
        {"name": "lat", "histogram": "agentserve_request_ttft_seconds", "threshold": 3, "target": 0.6},
        {"name": "ok", "bad": {"metric": "agentserve_ctx_overflows_total"},
         "total": {"metric": "agentserve_requests_total"}, "target": 0.9}]}
    st = MetricStore({}, {"agentserve_request_ttft_seconds": [3]})
    for v in (1, 3, 10):
        st.observe("agentserve_request_ttft_seconds", v)
    st.inc("agentserve_requests", 4, status="ok")
    st.inc("agentserve_ctx_overflows", 1)
    r = evaluate(st, slo)
    assert r["lat"]["attainment"] == pytest.approx(2 / 3) and r["lat"]["met"] == 1.0
    assert r["ok"]["attainment"] == pytest.approx(0.75) and r["ok"]["met"] == 0.0


def _gen():
    spec = importlib.util.spec_from_file_location("obs_gen", ROOT / "deploy" / "observability" / "gen.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_generated_rules_and_dashboards_reference_real_series():
    gen, slo = _gen(), load_slo()
    exprs = [r["expr"] for g in gen.rules(slo)["groups"] for r in g["rules"]]
    dashboards = [gen.slo_dashboard(slo), gen.kv_dashboard(), gen.sched_dashboard("http://jaeger")]
    exprs += [t["expr"] for d in dashboards for p in d["panels"] for t in p.get("targets", []) if "expr" in t]
    dynamic = ("agentserve_scheduler_state_", "agentserve_backend_probe_", "agentserve_process_mem_",
               "agentserve_nvidia_smi_")
    for name in set(re.findall(r"\bagentserve_[a-z0-9_]+", " ".join(exprs))):
        base = re.sub(r"_(total|bucket|count|sum)$", "", name)
        assert base in CATALOG or name.startswith(dynamic), name
    for o in slo["objectives"]:  # every latency threshold is an exact bucket boundary
        if "histogram" in o:
            bounds = MetricStore({}, {o["histogram"]: [o["threshold"]]}).meta[o["histogram"]][3]
            assert float(o["threshold"]) in bounds
    for d in dashboards:
        ids = [p["id"] for p in d["panels"]]
        assert len(ids) == len(set(ids)) and json.dumps(d)
