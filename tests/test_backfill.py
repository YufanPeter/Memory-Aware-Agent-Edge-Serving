"""Backfill reservations across admission, concurrent returns, and cancellation."""
import asyncio

import pytest

from edgeserve.events import EventLog
from edgeserve.kvm import FirstTurn, KVManager
from edgeserve.llm import MockLLM
from edgeserve.policies import get_policy

PREFIX = "sys " * 100
TURN = FirstTurn(PREFIX + " next question?", PREFIX, 32)


async def manager(mode: str, peak: int) -> KVManager:
    pool = 2000
    llm = MockLLM(lambda _: "done", pool_tokens=pool)
    policy = get_policy(mode, overcommit=1.0, lifecycle="retain")
    kvm = KVManager(llm, EventLog(), policy, pool, 8)
    kvm.projected_peak = lambda _: peak
    assert await kvm._golden_slot(PREFIX)
    return kvm


async def generate(kvm: KVManager, slot: int) -> None:
    await kvm.before_generate(slot, len(TURN.prompt), TURN.n_predict, PREFIX, prompt=TURN.prompt)
    response = await kvm.llm.generate(TURN.prompt, TURN.n_predict, [], slot)
    assert response.ok
    await kvm.after_generate(slot, len(TURN.prompt), response)


@pytest.mark.parametrize("reserve", [False, True])
async def test_tool_forecast_controls_backfill(reserve):
    policy = "base_fork_backfill_reserved" if reserve else "base_fork_backfill"
    kvm = await manager(policy, peak=1500)
    a = await kvm.admit("old", "react_long")
    await generate(kvm, a)
    await kvm.on_tool_start(a, 0.1, tool="search")
    # The first request and p90 both fit next to the short resident history. A larger
    # history makes the forecast bind even though the current KV leaves ample room.
    async with kvm.cond:
        kvm.recs[a].ctx_tokens += 400
        kvm._set(kvm.recs[a], "idle", tokens=kvm.recs[a].tokens + 400)
    head = asyncio.create_task(kvm.admit("new", "react_short", first=TURN))
    await asyncio.sleep(0)
    if reserve:
        assert not head.done()
        await kvm.on_tool_end(a)
        await generate(kvm, a)
    b = await asyncio.wait_for(head, 1)
    assert kvm.recs[b].borrowed and kvm.recs[b].first_booking > 0
    await generate(kvm, b)
    assert kvm.recs[b].first_booking == 0
    assert kvm.stats.backfill == {"grant": 1, "dispatch": 1}
    await kvm.release(a)
    await kvm.release(b)
    assert kvm.stats.peak_resident <= kvm.limit
    assert not kvm.llm.overflows and not kvm.llm.purges


async def test_overrun_revokes_booking_and_continuations_run_first():
    kvm = await manager("base_fork_backfill_reserved", peak=900)
    old = [await kvm.admit(task, "react_short") for task in ("a", "b")]
    for slot in old:
        await generate(kvm, slot)
        await kvm.on_tool_start(slot, 0.1, tool="lookup")
    extra = await kvm.admit("extra", "react_short", first=TURN)
    assert kvm.recs[extra].first_booking > 0
    order = []
    release_first = asyncio.Event()

    async def resume(slot):
        await kvm.on_tool_end(slot)
        await kvm.before_generate(slot, len(TURN.prompt), 1825, PREFIX, prompt=TURN.prompt)
        order.append(slot)
        if slot == old[0]:
            await release_first.wait()
        response = await kvm.llm.generate(TURN.prompt, 1825, [], slot)
        await kvm.after_generate(slot, len(TURN.prompt), response)

    one, two = [asyncio.create_task(resume(slot)) for slot in old]
    await asyncio.sleep(0)
    assert order == [old[0]]
    assert kvm.waiters and kvm.recs[extra].first_booking == 0
    borrowed = asyncio.create_task(generate(kvm, extra))
    await asyncio.sleep(0)
    assert not borrowed.done()
    release_first.set()
    await asyncio.wait_for(asyncio.gather(one, two, borrowed), 1)
    assert order == old and kvm.stats.backfill["revoke"] == 1
    for slot in (*old, extra):
        await kvm.release(slot)
    assert kvm.stats.peak_resident <= kvm.limit
    assert not kvm.llm.overflows and not kvm.llm.purges


async def test_cancelled_admission_and_first_turn_release_all_bookings():
    kvm = await manager("base_fork_backfill", peak=1500)
    a = await kvm.admit("old", "react_short")
    await generate(kvm, a)
    b = await kvm.admit("extra", "react_short", first=TURN)
    blocked = asyncio.create_task(kvm.admit("cancelled", "react_short", first=TURN))
    await asyncio.sleep(0)
    assert not blocked.done()
    blocked.cancel()
    with pytest.raises(asyncio.CancelledError):
        await blocked
    await kvm.release(b)
    assert not kvm.admit_q and kvm.resident() == kvm.llm.resident_tokens()
    c = await asyncio.wait_for(kvm.admit("next", "react_short", first=TURN), 1)
    assert kvm.recs[c].borrowed and kvm.stats.backfill["grant"] == 2
    await kvm.release(c)
    await kvm.release(a)
    assert not kvm._borrower() and kvm.resident() == kvm.llm.resident_tokens()
