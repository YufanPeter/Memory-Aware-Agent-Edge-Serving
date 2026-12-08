"""Slot / KV ownership over time, from Scheduler.occupancy() (nested fields:
`slots` = [{slot, owner, tokens, active}], `swapped_tokens`; without slot-managed
retention `running_requests` = [{task_id, kv_proj}]). Field names must not clash
with other monitors': all monitor samples share one table in metrics/system.py."""
from __future__ import annotations

from typing import Any

from agentserve.core.registry import register
from agentserve.monitors.base import Monitor, MonitorContext


@register("monitor", "occupancy")
class OccupancyMonitor(Monitor):
    def __init__(self, interval: float = 0.5, **params: Any) -> None:
        super().__init__(interval, **params)

    def available(self, ctx: MonitorContext) -> bool:
        return hasattr(ctx.scheduler, "occupancy")

    async def sample(self, ctx: MonitorContext) -> dict[str, Any] | None:
        return ctx.scheduler.occupancy()
