"""Generate Prometheus SLO rules and Grafana dashboards from configs/observability/slo.yaml.

    uv run python deploy/observability/gen.py [--slo PATH] [--jaeger-ui http://localhost:16686]

Writes prometheus/rules/slo.rules.yml and grafana/dashboards/*.json next to this
file, then asks a running Prometheus to reload (Grafana polls the folder).
Dashboards are code: edit this file, not the JSON.
"""
from __future__ import annotations

import argparse
import json
import sys
import urllib.request
from pathlib import Path
from typing import Any

import yaml

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))

from agentserve.observability.metrics import SLOT_STATES, TASK_STATES  # noqa: E402
from agentserve.observability.slo import DEFAULT_SLO, load_slo, objectives, sli_expr  # noqa: E402

PROM = {"type": "prometheus", "uid": "prometheus"}
JAEGER = {"type": "jaeger", "uid": "jaeger"}
R = 'run=~"$run"'
RULE_BY = "run, experiment, policy"
LEGEND_BY = "run, policy"   # legends read "{{policy}} · {{run}}" so truncation keeps the policy


# -- Prometheus rules ------------------------------------------------------------------

def _windows(slo: dict[str, Any]) -> list[str]:
    ws: list[str] = []
    for a in slo.get("burn_alerts") or []:
        for w in (a["short"], a["long"]):
            if w not in ws:
                ws.append(w)
    return ws


def rules(slo: dict[str, Any]) -> dict[str, Any]:
    rec, alerts = [], []
    for o in objectives(slo):
        for w in _windows(slo):
            rec.append({"record": f"agentserve:slo_sli:ratio_rate{w}", "expr": sli_expr(o, "rate", w, RULE_BY),
                        "labels": {"slo": o["name"]}})
        budget = 1 - float(o["target"])
        for a in slo.get("burn_alerts") or []:
            def burn(w: str) -> str:
                return f'(1 - agentserve:slo_sli:ratio_rate{w}{{slo="{o["name"]}"}}) / {budget:g}'
            alerts.append({
                "alert": f"SLOBurnRate_{o['name']}_{a['severity']}",
                "expr": f"{burn(a['long'])} > {a['factor']} and {burn(a['short'])} > {a['factor']}",
                "labels": {"severity": a["severity"], "slo": o["name"]},
                "annotations": {
                    "summary": f"{o['name']}: error budget burning > {a['factor']}x ({a['long']}/{a['short']} windows)",
                    "description": f"{o.get('description', o['name'])}; target {o['target']}. Run {{{{ $labels.run }}}}.",
                },
            })
    return {"groups": [{"name": "agentserve-slo-sli", "rules": rec},
                       {"name": "agentserve-slo-alerts", "rules": alerts}]}


# -- Grafana building blocks -------------------------------------------------------------

class Layout:
    """Places panels left to right on Grafana's 24-column grid."""

    def __init__(self) -> None:
        self.x = self.y = self.row_h = 0
        self.next_id = 1
        self.panels: list[dict[str, Any]] = []

    def add(self, p: dict[str, Any], w: int, h: int) -> dict[str, Any]:
        if self.x + w > 24:
            self.x, self.y, self.row_h = 0, self.y + self.row_h, 0
        p["id"] = self.next_id
        p["gridPos"] = {"x": self.x, "y": self.y, "w": w, "h": h}
        self.next_id += 1
        self.x += w
        self.row_h = max(self.row_h, h)
        self.panels.append(p)
        return p

    def row(self, title: str) -> None:
        if self.x:
            self.x, self.y, self.row_h = 0, self.y + self.row_h, 0
        self.panels.append({"type": "row", "title": title, "id": self.next_id, "collapsed": False,
                            "gridPos": {"x": 0, "y": self.y, "w": 24, "h": 1}, "panels": []})
        self.next_id += 1
        self.y += 1


def tgt(expr: str, legend: str = "", ref: str = "A", instant: bool = False, table: bool = False,
        exemplar: bool = False) -> dict[str, Any]:
    t = {"datasource": PROM, "refId": ref, "expr": expr, "legendFormat": legend or "__auto",
         "range": not instant, "instant": instant, "exemplar": exemplar}
    if table:
        t["format"] = "table"
    return t


def thresholds(steps: list[tuple[float | None, str]]) -> dict[str, Any]:
    return {"mode": "absolute", "steps": [{"color": c, "value": v} for v, c in steps]}


def timeseries(title: str, targets: list[dict[str, Any]], unit: str = "short", desc: str = "",
               stack: bool = False, overrides: list | None = None, bars: bool = False,
               thr: dict | None = None, min_: float | None = None) -> dict[str, Any]:
    custom = {"drawStyle": "bars" if bars else "line", "lineWidth": 1, "fillOpacity": 25 if stack or bars else 8,
              "showPoints": "never", "spanNulls": False, "stacking": {"mode": "normal" if stack else "none"}}
    if thr:
        custom["thresholdsStyle"] = {"mode": "dashed"}
    defaults: dict[str, Any] = {"unit": unit, "custom": custom}
    if thr:
        defaults["thresholds"] = thr
    if min_ is not None:
        defaults["min"] = min_
    return {"type": "timeseries", "title": title, "description": desc, "datasource": PROM, "targets": targets,
            "fieldConfig": {"defaults": defaults, "overrides": overrides or []},
            "options": {"legend": {"displayMode": "list", "placement": "bottom"},
                        "tooltip": {"mode": "multi", "sort": "desc"}}}


def bargauge(title: str, targets: list[dict[str, Any]], unit: str, thr: dict, desc: str = "",
             min_: float | None = None, max_: float | None = None, decimals: int | None = None) -> dict[str, Any]:
    d: dict[str, Any] = {"unit": unit, "thresholds": thr, "color": {"mode": "thresholds"}}
    if min_ is not None:
        d["min"] = min_
    if max_ is not None:
        d["max"] = max_
    if decimals is not None:
        d["decimals"] = decimals
    return {"type": "bargauge", "title": title, "description": desc, "datasource": PROM, "targets": targets,
            "fieldConfig": {"defaults": d, "overrides": []},
            "options": {"orientation": "horizontal", "displayMode": "basic", "showUnfilled": True,
                        "valueMode": "color", "namePlacement": "left",
                        "reduceOptions": {"calcs": ["lastNotNull"], "fields": "", "values": False}}}


def value_mappings(states: dict[str, int], colors: dict[str, str]) -> list[dict[str, Any]]:
    return [{"type": "value", "options": {str(v): {"text": k, "color": colors[k], "index": i}
                                          for i, (k, v) in enumerate(states.items())}}]


TASK_COLORS = {"admission": "purple", "queued": "orange", "running": "green", "paused": "red",
               "tool": "blue", "thinking": "yellow", "done": "transparent"}
SLOT_COLORS = {"free": "transparent", "stale": "dark-red", "retained": "blue", "active": "green"}


def state_timeline(title: str, targets: list[dict[str, Any]], states: dict[str, int], colors: dict[str, str],
                   desc: str = "") -> dict[str, Any]:
    return {"type": "state-timeline", "title": title, "description": desc, "datasource": PROM, "targets": targets,
            "fieldConfig": {"defaults": {"mappings": value_mappings(states, colors), "color": {"mode": "fixed"},
                                         "custom": {"fillOpacity": 85, "lineWidth": 0}},
                            "overrides": []},
            "options": {"showValue": "never", "mergeValues": True, "alignValue": "left", "rowHeight": 0.85,
                        "legend": {"showLegend": True, "displayMode": "list", "placement": "bottom"},
                        "tooltip": {"mode": "single"}}}


def table(title: str, targets: list[dict[str, Any]], transformations: list[dict[str, Any]],
          overrides: list[dict[str, Any]], desc: str = "") -> dict[str, Any]:
    return {"type": "table", "title": title, "description": desc, "datasource": PROM, "targets": targets,
            "transformations": transformations,
            "fieldConfig": {"defaults": {"custom": {"align": "auto", "cellOptions": {"type": "auto"}}},
                            "overrides": overrides},
            "options": {"showHeader": True, "cellHeight": "sm", "footer": {"show": False}}}


def trace_link(jaeger_ui: str) -> list[dict[str, Any]]:
    return [{"title": "Open trace in Jaeger", "targetBlank": True,
             "url": f"{jaeger_ui}/trace/${{__data.fields.trace_id}}"}]


def variables(multi_run: bool) -> dict[str, Any]:
    def var(name: str, query: str, multi: bool, label: str) -> dict[str, Any]:
        return {"name": name, "label": label, "type": "query", "datasource": PROM,
                "query": {"query": query, "refId": f"{name}-var"}, "definition": query,
                "refresh": 2, "sort": 2 if name == "run" else 1, "multi": multi, "includeAll": multi,
                "allValue": ".*" if multi else None,
                "current": {"text": "All", "value": "$__all"} if multi else {}}
    return {"list": [
        var("experiment", "label_values(agentserve_run_start_timestamp_seconds, experiment)", True, "Experiment"),
        var("run", 'label_values(agentserve_run_start_timestamp_seconds{experiment=~"$experiment"}, run)',
            multi_run, "Run"),
    ]}


def dashboard(uid: str, title: str, lay: Layout, multi_run: bool, desc: str) -> dict[str, Any]:
    return {
        "uid": uid, "title": title, "description": desc, "tags": ["agentserve"], "editable": True,
        "schemaVersion": 39, "version": 1, "refresh": "5s", "time": {"from": "now-30m", "to": "now"},
        "timepicker": {}, "timezone": "browser", "graphTooltip": 1, "templating": variables(multi_run),
        "annotations": {"list": []},
        "links": [{"title": "agentserve", "type": "dashboards", "tags": ["agentserve"], "asDropdown": False,
                   "includeVars": True, "keepTime": True}],
        "panels": lay.panels,
    }


def by_run(expr: str) -> str:
    return f"sum by (run, policy) ({expr})"


# -- dashboards ---------------------------------------------------------------------------

def slo_dashboard(slo: dict[str, Any]) -> dict[str, Any]:
    lay = Layout()
    md = ["| SLO | objective | target |", "|---|---|---|"]
    md += [f"| `{o['name']}` | {o.get('description', '')} | {o['target']} |" for o in objectives(slo)]
    md += ["", "Attainment and budget are **run-level** (cumulative over the run, as of the end of the time range). "
           "Burn rate = error rate / error budget over sliding windows; > 1 means the budget would be exhausted. "
           "Edit `configs/observability/slo.yaml`, then run `deploy/observability/gen.py`."]
    lay.add({"type": "text", "title": "Service level objectives", "options": {"mode": "markdown",
             "content": "\n".join(md)}}, 14, 8)
    lay.add(table("Firing SLO alerts", [tgt('ALERTS{alertstate="firing", slo!=""}', instant=True, table=True)],
                  [{"id": "organize", "options": {"excludeByName": {"Time": True, "Value": True, "__name__": True,
                                                                    "alertstate": True}}}], [],
                  "Multi-window burn-rate alerts from Prometheus rules (live runs only)."), 10, 8)
    for o in objectives(slo):
        tgt_v = float(o["target"])
        lay.row(f"{o['name']} — {o.get('description', '')}")
        lay.add(bargauge("Attainment (run)", [tgt(sli_expr(o, "last_over_time", "$__range", LEGEND_BY, extra=R), "{{policy}} · {{run}}",
                                                  instant=True)],
                         "percentunit", thresholds([(None, "red"), (tgt_v, "green")]),
                         f"Share of good events in the run; target {tgt_v:g}.", min_=max(0.0, 2 * tgt_v - 1), max_=1,
                         decimals=2), 8, 7)
        budget = f"(1 - (1 - {sli_expr(o, 'last_over_time', '$__range', LEGEND_BY, extra=R)}) / {1 - tgt_v:g})"
        lay.add(bargauge("Error budget remaining (run)", [tgt(budget, "{{policy}} · {{run}}", instant=True)], "percentunit",
                         thresholds([(None, "red"), (0, "orange"), (0.5, "green")]),
                         "1 - consumed error budget. Negative = SLO violated.", max_=1, decimals=1), 6, 7)
        burn = [tgt(f"(1 - {sli_expr(o, 'rate', w, LEGEND_BY, extra=R)}) / {1 - tgt_v:g}", f"{{{{policy}} · {{run}}}} {w}", ref=chr(65 + i))
                for i, w in enumerate(_windows(slo))]
        factors = sorted({float(a["factor"]) for a in slo.get("burn_alerts") or []})
        lay.add(timeseries("Burn rate", burn, "x", "Error rate relative to budget; dashed lines = alert factors.",
                           thr=thresholds([(None, "green"), *[(f, "red") for f in factors]]), min_=0), 10, 7)
    return dashboard("agentserve-slo", "agentserve · SLO", lay, True, "SLO attainment, error budgets and burn rates")


def kv_dashboard() -> dict[str, Any]:
    lay = Layout()
    rate = "[$__rate_interval]"
    lay.row("KV pool")
    lay.add(timeseries("KV pool: scheduler account vs budget", [
        tgt(f"agentserve_scheduler_state_kv_used_est{{{R}}}", "{{policy}} · {{run}} retained+active (slots)", "A"),
        tgt(f"agentserve_scheduler_state_kv_active_proj{{{R}}}", "{{policy}} · {{run}} active (projected)", "B"),
        tgt(f"agentserve_backend_probe_kv_tokens_used{{{R}}}", "{{policy}} · {{run}} backend used", "C"),
        tgt(f"agentserve_kv_admission_limit_tokens{{{R}}}", "{{policy}} · {{run}} admission limit", "D"),
        tgt(f"agentserve_kv_budget_tokens{{{R}}}", "{{policy}} · {{run}} budget", "E"),
    ], "short", "Tokens of KV. kv_used_est needs slot-managed retention; active_proj = KV of running chunks.",
        overrides=[{"matcher": {"id": "byRegexp", "options": ".*(budget|limit)"},
                    "properties": [{"id": "custom.lineStyle", "value": {"fill": "dash", "dash": [10, 10]}},
                                   {"id": "custom.fillOpacity", "value": 0}]}]), 16, 8)
    lay.add(bargauge("Peak KV use / budget (run)", [tgt(
        f"max by (run, policy) (max_over_time(agentserve_scheduler_state_kv_active_proj{{{R}}}[$__range])) / "
        f"max by (run, policy) (last_over_time(agentserve_kv_budget_tokens{{{R}}}[$__range]))", "{{policy}} · {{run}}", instant=True)],
        "percentunit", thresholds([(None, "green"), (0.8, "orange"), (1.0, "red")]),
        "Peak projected active KV relative to the pool. > 100% = overflow (llama.cpp fails all in-flight requests).",
        min_=0, max_=1.2), 8, 8)
    lay.add(timeseries("KV per slot", [tgt(f"agentserve_slot_kv_tokens{{{R}}}", "{{policy}} · {{run}} slot {{slot}}")], "short",
                       "Scheduler KV account per backend slot (occupancy monitor, slot-managed retention).",
                       stack=True), 12, 8)
    lay.add(timeseries("Swapped-out KV", [
        tgt(f"agentserve_swapped_kv_tokens{{{R}}}", "{{policy}} · {{run}} tokens saved to disk", "A"),
        tgt(f"agentserve_scheduler_state_swapped{{{R}}}", "{{policy}} · {{run}} agents swapped out", "B")], "short",
        "swap retention: KV images saved by /slots?action=save, restored when the agent returns."), 12, 8)

    lay.row("Prefix cache & token flow")
    hit = (f"sum by (run, policy) (rate(agentserve_cached_tokens_total{{{R}}}{rate})) / "
           f"sum by (run, policy) (rate(agentserve_prompt_tokens_total{{{R}}}{rate}))")
    lay.add(timeseries("Prefix-cache hit ratio", [tgt(hit, "{{policy}} · {{run}}")], "percentunit",
                       "cached / prompt tokens of completed requests.", min_=0), 8, 8)
    lay.add(bargauge("Prefix-cache hit ratio (run)", [tgt(
        f"sum by (run, policy) (last_over_time(agentserve_cached_tokens_total{{{R}}}[$__range])) / "
        f"sum by (run, policy) (last_over_time(agentserve_prompt_tokens_total{{{R}}}[$__range]))", "{{policy}} · {{run}}", instant=True)],
        "percentunit", thresholds([(None, "red"), (0.3, "orange"), (0.6, "green")]), min_=0, max_=1), 6, 8)
    lay.add(timeseries("Token flow", [
        tgt(by_run(f"rate(agentserve_prefill_tokens_total{{{R}}}{rate})"), "{{policy}} · {{run}} prefilled", "A"),
        tgt(by_run(f"rate(agentserve_recompute_tokens_total{{{R}}}{rate})"), "{{policy}} · {{run}} recomputed (preempted)", "B"),
        tgt(by_run(f"rate(agentserve_reuse_miss_tokens_total{{{R}}}{rate})"), "{{policy}} · {{run}} reuse miss (between steps)", "C"),
        tgt(by_run(f"rate(agentserve_completion_tokens_total{{{R}}}{rate})"), "{{policy}} · {{run}} decoded", "D"),
    ], "short", "tokens/s. Recompute + reuse-miss = prefill wasted because KV was lost."), 10, 8)

    lay.row("Eviction & retention")
    lay.add(timeseries("Evictions", [tgt(f"sum by (run, policy, mode) (increase(agentserve_kv_evictions_total{{{R}}}{rate}))",
                                         "{{policy}} · {{run}} {{mode}}")], "short",
                       "KV evictions per interval by mode (erase = recompute later, swap = save/restore, "
                       "stale = orphaned KV).", bars=True), 8, 8)
    lay.add(timeseries("Restores & slot-op errors", [
        tgt(f"sum by (run, policy, ok) (increase(agentserve_kv_restores_total{{{R}}}{rate}))", "{{policy}} · {{run}} restore ok={{ok}}", "A"),
        tgt(f"sum by (run, policy, op) (increase(agentserve_slot_op_errors_total{{{R}}}{rate}))", "{{policy}} · {{run}} error {{op}}", "B"),
    ], "short", bars=True), 8, 8)
    lay.add(timeseries("Time in slot operations", [tgt(
        f"sum by (run, policy, op) (rate(agentserve_slot_op_seconds_total{{{R}}}{rate}))", "{{policy}} · {{run}} {{op}}")], "percentunit",
        "Share of wall time spent in slot save / erase / restore."), 8, 8)
    lay.add(bargauge("Wasted prefill (run)", [tgt(
        f"sum by (run, policy) (last_over_time(agentserve_recompute_tokens_total{{{R}}}[$__range]) + "
        f"last_over_time(agentserve_reuse_miss_tokens_total{{{R}}}[$__range]))", "{{policy}} · {{run}}", instant=True)],
        "short", thresholds([(None, "green"), (10000, "orange"), (50000, "red")]),
        "recompute + reuse-miss tokens over the run."), 12, 7)
    lay.add(bargauge("Context overflows (run)", [tgt(
        f"sum by (run, policy) (last_over_time(agentserve_ctx_overflows_total{{{R}}}[$__range]))", "{{policy}} · {{run}}", instant=True)],
        "short", thresholds([(None, "green"), (1, "red")])), 12, 7)

    lay.row("Process & device memory")
    lay.add(timeseries("Backend process memory", [
        tgt(f"agentserve_process_mem_phys_footprint_bytes{{{R}}}", "{{policy}} · {{run}} phys_footprint", "A"),
        tgt(f"agentserve_process_mem_rss_bytes{{{R}}}", "{{policy}} · {{run}} rss", "B"),
        tgt(f"agentserve_nvidia_smi_gpu_mem_used_bytes{{{R}}}", "{{policy}} · {{run}} GPU used", "C"),
    ], "bytes", "macOS: phys_footprint includes Metal buffers; RSS also counts the mmap'd model."), 12, 8)
    lay.add(timeseries("llama.cpp server", [
        tgt(f"agentserve_backend_probe_requests_processing{{{R}}}", "{{policy}} · {{run}} processing", "A"),
        tgt(f"agentserve_backend_probe_requests_deferred{{{R}}}", "{{policy}} · {{run}} deferred", "B"),
        tgt(f"agentserve_backend_probe_slots_busy{{{R}}}", "{{policy}} · {{run}} slots busy", "C"),
    ], "short", "From llama-server /metrics and /slots (backend_probe monitor)."), 12, 8)
    return dashboard("agentserve-kv", "agentserve · KV cache & memory", lay, True,
                     "KV pool, prefix cache, eviction/swap and memory")


def sched_dashboard(jaeger_ui: str) -> dict[str, Any]:
    lay = Layout()
    rate = "[$__rate_interval]"
    lay.row("Live occupancy")
    active = f"(agentserve_task_state{{{R}}} < 7)"
    lay.add(table("Active agents", [
        tgt(f"max by (run, policy, task_id, trace_id, mix) {active}", ref="A", instant=True, table=True),
        tgt(f"max by (run, policy, task_id, trace_id, mix) (agentserve_task_step{{{R}}} * on (run, task_id) "
            f"group_left (trace_id, mix) ({active} * 0 + 1))", ref="B", instant=True, table=True),
    ], [{"id": "merge", "options": {}},
        {"id": "organize", "options": {"excludeByName": {"Time": True, "run": True},
                                       "renameByName": {"Value #A": "state", "Value #B": "step"},
                                       "indexByName": {"task_id": 0, "Value #A": 1, "Value #B": 2, "mix": 3,
                                                       "trace_id": 4}}},
        {"id": "sortBy", "options": {"sort": [{"field": "task_id"}]}}],
        [{"matcher": {"id": "byName", "options": "state"},
          "properties": [{"id": "mappings", "value": value_mappings(TASK_STATES, TASK_COLORS)},
                         {"id": "custom.cellOptions", "value": {"type": "color-background"}}]},
         {"matcher": {"id": "byName", "options": "task_id"},
          "properties": [{"id": "links", "value": trace_link(jaeger_ui)}]}],
        "Every agent task not yet done and what it is doing now. Click a task to open its trace."), 12, 10)
    lay.add(table("Slot → agent (KV owner)", [
        tgt(f"max by (run, policy, slot, task_id, trace_id) (agentserve_slot_kv_tokens{{{R}}} * on (run, slot) "
            f"group_left (task_id, trace_id) (agentserve_slot_owner{{{R}}} == 1))", ref="A", instant=True, table=True),
        tgt(f"max by (run, policy, slot, task_id, trace_id) (agentserve_slot_state{{{R}}} * on (run, slot) "
            f"group_left (task_id, trace_id) (agentserve_slot_owner{{{R}}} == 1))", ref="B", instant=True, table=True),
    ], [{"id": "merge", "options": {}},
        {"id": "organize", "options": {"excludeByName": {"Time": True, "run": True},
                                       "renameByName": {"Value #A": "KV tokens", "Value #B": "slot state"},
                                       "indexByName": {"slot": 0, "task_id": 1, "Value #B": 2, "Value #A": 3,
                                                       "trace_id": 4}}},
        {"id": "sortBy", "options": {"sort": [{"field": "slot"}]}}],
        [{"matcher": {"id": "byName", "options": "slot state"},
          "properties": [{"id": "mappings", "value": value_mappings(SLOT_STATES, SLOT_COLORS)},
                         {"id": "custom.cellOptions", "value": {"type": "color-background"}}]},
         {"matcher": {"id": "byName", "options": "KV tokens"},
          "properties": [{"id": "custom.cellOptions", "value": {"type": "gauge", "mode": "basic"}},
                         {"id": "max", "value": 4096}]},
         {"matcher": {"id": "byName", "options": "task_id"},
          "properties": [{"id": "links", "value": trace_link(jaeger_ui)}]}],
        "Which agent's KV each backend slot holds (slot-managed retention only)."), 12, 10)
    lay.add(state_timeline("Agent schedule (Gantt)", [tgt(f"max by (task_id) (agentserve_task_state{{{R}}})", "{{task_id}}")],
                           TASK_STATES, TASK_COLORS,
                           "One row per agent task: admission wait, queued, running on the backend, paused at a "
                           "chunk boundary (preempted), in a tool call, or thinking (agent-side)."), 24, 16)
    lay.add(state_timeline("Slot state", [tgt(f"max by (slot) (agentserve_slot_state{{{R}}})", "slot {{slot}}")], SLOT_STATES,
                           SLOT_COLORS, "free / stale KV / retained for an idle agent / active."), 24, 6)

    lay.row("Queues & concurrency")
    lay.add(timeseries("Agents by state", [tgt(f"sum by (state) (agentserve_tasks_in_state{{{R}}})", "{{state}}")],
                       "short", stack=True,
                       overrides=[{"matcher": {"id": "byName", "options": s},
                                   "properties": [{"id": "color", "value": {"mode": "fixed", "fixedColor": c}}]}
                                  for s, c in TASK_COLORS.items() if s != "done"]
                       + [{"matcher": {"id": "byName", "options": "done"},
                           "properties": [{"id": "custom.hideFrom",
                                           "value": {"viz": True, "legend": True, "tooltip": True}}]}]), 12, 8)
    lay.add(timeseries("Scheduler queue", [
        tgt(f"agentserve_scheduler_state_queue_len{{{R}}}", "{{policy}} · {{run}} queued", "A"),
        tgt(f"agentserve_scheduler_state_inflight{{{R}}}", "{{policy}} · {{run}} in-flight", "B"),
        tgt(f"agentserve_scheduler_state_paused{{{R}}}", "{{policy}} · {{run}} paused", "C"),
        tgt(f"agentserve_scheduler_state_in_tool{{{R}}}", "{{policy}} · {{run}} in tool", "D"),
        tgt(f"agentserve_scheduler_state_active_tasks{{{R}}}", "{{policy}} · {{run}} active tasks", "E"),
    ], "short"), 12, 8)

    lay.row("Latency (click an exemplar dot to open the trace)")
    for title, hist in (("Task latency", "agentserve_task_latency_seconds"),
                        ("LLM request latency", "agentserve_request_latency_seconds"),
                        ("Queue wait", "agentserve_request_queue_wait_seconds"),
                        ("TTFT", "agentserve_request_ttft_seconds")):
        lay.add(timeseries(title, [
            tgt(f"histogram_quantile({q}, sum by (le, run, policy) (rate({hist}_bucket{{{R}}}{rate})))",
                f"{{{{policy}} · {{run}}}} p{int(q * 100)}", chr(65 + i), exemplar=(q == 0.99))
            for i, q in enumerate((0.5, 0.95, 0.99))], "s"), 12, 8)

    lay.row("Preemption & tools")
    lay.add(timeseries("Preemptions", [
        tgt(by_run(f"rate(agentserve_preemptions_total{{{R}}}{rate})"), "{{policy}} · {{run}} preemptions/s", "A"),
        tgt(f"histogram_quantile(0.95, sum by (le, run, policy) (rate(agentserve_preempt_wait_seconds_bucket{{{R}}}{rate})))",
            "{{policy}} · {{run}} preempt wait p95 (s)", "B")], "short"), 12, 8)
    lay.add(timeseries("Tool calls", [
        tgt(f"sum by (run, policy, tool) (rate(agentserve_tool_calls_total{{{R}}}{rate}))", "{{policy}} · {{run}} {{tool}} calls/s", "A"),
        tgt(f"histogram_quantile(0.95, sum by (le, run, policy, tool) "
            f"(rate(agentserve_tool_duration_seconds_bucket{{{R}}}{rate})))", "{{policy}} · {{run}} {{tool}} p95 (s)", "B")],
        "short"), 12, 8)

    lay.row("Traces")
    lay.add({"type": "table", "title": "Agent traces of this run (Jaeger)", "datasource": JAEGER,
             "targets": [{"datasource": JAEGER, "refId": "A", "queryType": "search", "service": "agentserve",
                          "operation": "agent.task", "tags": 'run.id="$run"', "limit": 200}],
             "fieldConfig": {"defaults": {}, "overrides": []}, "options": {"showHeader": True}}, 24, 10)
    return dashboard("agentserve-sched", "agentserve · Scheduling & occupancy", lay, False,
                     "Agent Gantt, slot ownership, queues, latency with trace exemplars")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--slo", default=str(DEFAULT_SLO))
    ap.add_argument("--jaeger-ui", default="http://localhost:16686", help="Jaeger UI as reachable from the browser")
    ap.add_argument("--prometheus", default="http://localhost:9090", help="reloaded after writing rules")
    args = ap.parse_args()
    slo = load_slo(args.slo)

    rules_path = HERE / "prometheus" / "rules" / "slo.rules.yml"
    rules_path.write_text("# GENERATED by deploy/observability/gen.py from configs/observability/slo.yaml\n"
                          + yaml.safe_dump(rules(slo), sort_keys=False, width=200))
    dash_dir = HERE / "grafana" / "dashboards"
    for name, d in (("agentserve-slo", slo_dashboard(slo)), ("agentserve-kv", kv_dashboard()),
                    ("agentserve-sched", sched_dashboard(args.jaeger_ui))):
        (dash_dir / f"{name}.json").write_text(json.dumps(d, indent=1) + "\n")
    print(f"wrote {rules_path.relative_to(ROOT)} and {len(list(dash_dir.glob('*.json')))} dashboards")
    try:
        urllib.request.urlopen(urllib.request.Request(f"{args.prometheus}/-/reload", method="POST"), timeout=2)
        print("prometheus reloaded")
    except Exception:
        print("prometheus not reachable; rules load on next start")


if __name__ == "__main__":
    main()
