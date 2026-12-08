"""Exporter interface and the context shared by every exporter of a run."""
from __future__ import annotations

import hashlib
import sys
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

from agentserve.core.events import EventLog


@dataclass
class ExportContext:
    run_id: str                       # "<experiment>/<point dir>", unique per run
    experiment: str
    wall_t0: float                    # unix seconds at event time t=0
    policy: str                       # human-readable scheduler label (see policy_label)
    caps: dict[str, Any] = field(default_factory=dict)       # backend capabilities
    scheduler: dict[str, Any] = field(default_factory=dict)  # resolved scheduler config
    slo: dict[str, Any] | None = None

    def wall(self, t: float) -> float:
        return self.wall_t0 + t

    def trace_id(self, task_id: str) -> str:
        return trace_id_for(self.run_id, self.wall_t0, task_id)


class Exporter(ABC):
    """Receives every event of a run, in order, with its run-relative time `t`.
    Used both live (subscribed to the EventLog) and by experiments/replay.py."""
    registry_name: str = "?"

    def __init__(self, **params: Any) -> None:
        self.params = params

    def start(self, ctx: ExportContext) -> None:
        self.ctx = ctx

    @abstractmethod
    def on_event(self, t: float, kind: str, f: dict[str, Any]) -> None: ...

    def stop(self, t: float) -> None:
        pass


def attach(exporters: list[Exporter], events: EventLog) -> None:
    """Subscribe exporters to a live EventLog. An exporter error is reported once
    and the exporter is dropped; it never affects the run being observed."""
    live = list(exporters)

    def fan_out(kind: str, f: dict[str, Any]) -> None:
        t = events.clock.now()
        for e in list(live):
            try:
                e.on_event(t, kind, f)
            except Exception as ex:  # noqa: BLE001
                print(f"[observability] exporter {e.registry_name} disabled: {ex!r}", file=sys.stderr)
                live.remove(e)

    events.subscribe(fan_out)


def trace_id_for(run_id: str, wall_t0: float, task_id: str) -> str:
    """Deterministic 128-bit trace id (hex) for one agent task, so metrics, tables
    and replays can link to the trace without sharing state. wall_t0 tells apart
    re-runs of the same point (--force); a replay of a run reproduces its ids."""
    return hashlib.sha256(f"{run_id}|{wall_t0:.3f}|{task_id}".encode()).hexdigest()[:32]


def policy_label(sched_cfg: dict[str, Any]) -> str:
    t = str(sched_cfg.get("type", "?"))
    if t == "mem_aware":
        t = f"mem_aware[{sched_cfg.get('order', 'fcfs')}]"
    ret = sched_cfg.get("retention") or {}
    if ret.get("type", "server") != "server":
        t += f"+{ret['type']}-{ret.get('mode', 'erase')}"
    if sched_cfg.get("max_concurrency"):
        t += f" K={sched_cfg['max_concurrency']}"
    return t
