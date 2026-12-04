"""KV manager (edgeserve/kvm.py) against MockLLM's shared pool."""
import asyncio
from dataclasses import replace

import pytest

from edgeserve.agent import Agent
from edgeserve.events import EventLog
from edgeserve.kvm import KVBudgetExceeded, KVManager
from edgeserve.llm import MockLLM
from edgeserve.policies import get_policy
from edgeserve.profiles import Profile

DELAY = {"type": "fixed", "seconds": 0.05}


def two_searches(prompt: str) -> str:
    """Search twice, then finish (each completion is ~15 mock tokens)."""
    if prompt.endswith("finish["):
        return "x]"
    n = prompt.rsplit("Question: ", 1)[-1].count("\nObservation ")
    if n == 0:
        return " First Scott Derrickson.\nAction 1: search[Scott Derrickson]"
    if n == 1:
        return " Now Ed Wood.\nAction 2: search[Ed Wood]"
    return " Both are American.\nAction 3: finish[yes]"


async def run_agents(corpus, item, n_agents: int, pool: int, policy: str | None):
    """n_agents run concurrently, worker k on slot k, like the runner's fixed-K mode."""
    llm = MockLLM(two_searches, decode_s_per_token=2e-4, pool_tokens=pool)
    events = EventLog()
    kvm = KVManager(llm, events, get_policy(policy), pool, n_agents) if policy else None
    agent = Agent(llm, corpus, events, kvm=kvm)
    profile = Profile(name="react_short", few_shot=2, delay=DELAY)

    async def one(k: int):
        if kvm:
            await kvm.admit(f"t{k}", profile.name, k)
        try:
            return await agent.run(f"t{k}", item, profile, slot=k)
        finally:
            if kvm:
                await kvm.release(k)

    traces = await asyncio.gather(*(one(k) for k in range(n_agents)))
    return traces, llm, kvm


async def footprint(corpus, item) -> int:
    """Tokens one agent holds at its peak, measured alone."""
    traces, llm, _ = await run_agents(corpus, item, 1, 0, None)
    return max(s.llm["prompt_n"] + s.llm["cache_n"] + s.llm["predicted_n"] for s in traces[0].steps)


async def test_fixed_k_overflows_where_the_gate_does_not(corpus, item):
    peak = await footprint(corpus, item)
    pool = int(peak * 2.5)                      # room for two agents, not four
    traces, llm, _ = await run_agents(corpus, item, 4, pool, None)
    assert llm.overflows > 0 and any(t.status == "ctx_overflow" for t in traces)

    traces, llm, kvm = await run_agents(corpus, item, 4, pool, "ttl_fixed_k")
    assert llm.overflows == 0
    assert all(t.status == "ok" and t.prediction == "yes" for t in traces)
    assert kvm.stats.peak_resident <= pool
    assert sum(kvm.stats.give_ups.values()) > 0          # it had to take KV from idle agents


async def test_admission_is_fifo_and_bounded(corpus, item):
    peak = await footprint(corpus, item)
    pool = int(peak * 2.5)
    llm = MockLLM(two_searches, decode_s_per_token=2e-4, pool_tokens=pool)
    events = EventLog()
    pol = get_policy("admit_only")
    kvm = KVManager(llm, events, pol, pool, 6)
    kvm_peak = {"react_short": peak + 50}
    import edgeserve.kvm as kvm_mod
    old = dict(kvm_mod.PEAK_P95)
    kvm_mod.PEAK_P95.update(kvm_peak)
    agent = Agent(llm, corpus, events, kvm=kvm)
    profile = Profile(name="react_short", few_shot=2, delay=DELAY)
    order: list[str] = []
    running = {"now": 0, "max": 0}

    async def one(k: int):
        await kvm.admit(f"t{k}", profile.name, k)
        order.append(f"t{k}")
        running["now"] += 1
        running["max"] = max(running["max"], running["now"])
        try:
            return await agent.run(f"t{k}", item, profile, slot=k)
        finally:
            running["now"] -= 1
            await kvm.release(k)

    try:
        traces = await asyncio.gather(*(one(k) for k in range(6)))
    finally:
        kvm_mod.PEAK_P95.clear()
        kvm_mod.PEAK_P95.update(old)
    assert order == [f"t{k}" for k in range(6)]
    assert running["max"] == 2                            # 2 x (peak + 50) fits in 2.5 x peak, 3 do not
    assert llm.overflows == 0 and all(t.status == "ok" for t in traces)


@pytest.mark.parametrize("oversize", [False, True])
async def test_fifo_head_above_peak_budget_makes_progress(corpus, item, oversize):
    pool = 4096
    llm = MockLLM(two_searches, pool_tokens=pool)
    events = EventLog()
    kvm = KVManager(llm, events, get_policy("base_fork"), pool, 8)
    agent = Agent(llm, corpus, events, delay_scale=0, kvm=kvm)
    long_profile = Profile(name="react_long", few_shot=2, delay=DELAY)
    short_profile = Profile(name="react_short", few_shot=2, delay=DELAY)
    long_item = replace(item, question=item.question + " word" * pool) if oversize else item

    first = await asyncio.wait_for(kvm.admit("long", long_profile.name), timeout=1)
    following = asyncio.create_task(kvm.admit("short", short_profile.name))
    try:
        await asyncio.sleep(0)
        assert not following.done()
        trace = await asyncio.wait_for(agent.run("long", long_item, long_profile, first), timeout=1)
        assert trace.status == ("ctx_overflow" if oversize else "ok")
        assert bool(llm.calls) is not oversize
    finally:
        await kvm.release(first)

    second = await asyncio.wait_for(following, timeout=1)
    try:
        trace = await asyncio.wait_for(agent.run("short", item, short_profile, second), timeout=1)
        assert trace.status == "ok"
    finally:
        await kvm.release(second)
    assert not kvm.admit_q and not kvm.waiters
    assert kvm.stats.refused == int(oversize)
    assert [e["task_id"] for e in events.events if e["type"] == "kv_admit_solo"] == ["long"]
    assert not llm.overflows and not llm.purges


async def test_solo_gate_uses_the_full_budget_with_an_existing_golden_slot():
    pool = 4096
    llm = MockLLM(lambda _: "done", pool_tokens=pool)
    kvm = KVManager(llm, EventLog(), get_policy("base_fork"), pool, 8)
    prefix = "system. " * 50
    initial_prompt = prefix + "Short question. "
    short = await kvm.admit("short", "react_short")
    await kvm.before_generate(short, initial_prompt, 1, prefix)
    res = await llm.generate(initial_prompt, 1, [], short)
    await kvm.after_generate(short, res)
    await kvm.release(short)
    assert kvm.recs[short].shared and kvm.golden

    long = await asyncio.wait_for(kvm.admit("long", "react_long"), timeout=1)
    assert long == short
    # Exact tokenization fits at the gate limit; the character estimate would overshoot it.
    prompt = prefix + "word" * (kvm.limit - 1 - llm.tokens(prefix))
    await asyncio.wait_for(kvm.before_generate(long, prompt, 1, prefix), timeout=1)
    assert kvm.resident() == kvm.limit and not kvm.recs[long].shared and not kvm.golden
    res = await llm.generate(prompt, 1, [], long)
    assert res.ok
    await kvm.after_generate(long, res)
    await kvm.release(long)
    assert kvm.resident() == llm.resident_tokens()


async def test_gate_reserves_concurrent_turns_before_dispatch():
    pool = 8192
    llm = MockLLM(lambda _: "done", pool_tokens=pool)
    kvm = KVManager(llm, EventLog(), get_policy("base"), pool, 2)
    first = await kvm.admit("first", "react_short")
    second = await kvm.admit("second", "react_short")
    prompt = "word" * 4100
    await kvm.before_generate(first, prompt, 1)
    pending = asyncio.create_task(kvm.before_generate(second, prompt, 1))
    await asyncio.sleep(0)
    assert list(kvm.waiters) == [second]
    assert kvm.resident() == 4101
    res = await llm.generate(prompt, 1, [], first)
    assert res.ok
    await kvm.after_generate(first, res)
    await kvm.release(first)
    await asyncio.wait_for(pending, 1)
    res = await llm.generate(prompt, 1, [], second)
    assert res.ok
    await kvm.after_generate(second, res)
    await kvm.release(second)
    assert not llm.overflows and not llm.purges


async def test_shorter_turn_keeps_old_kv_booked_until_server_updates_it():
    pool = 8192
    llm = MockLLM(lambda _: "done", pool_tokens=pool)
    kvm = KVManager(llm, EventLog(), get_policy("base"), pool, 2)
    first = await kvm.admit("first", "react_short")
    second = await kvm.admit("second", "react_short")
    long_prompt = "word" * 6000
    await kvm.before_generate(first, long_prompt, 1)
    await kvm.after_generate(first, await llm.generate(long_prompt, 1, [], first))

    shorter = "word" * 1000
    await kvm.before_generate(first, shorter, 1)
    pending = asyncio.create_task(kvm.before_generate(second, "word" * 2500, 1))
    await asyncio.sleep(0)
    assert list(kvm.waiters) == [second] and kvm.resident() == 6001
    await kvm.after_generate(first, await llm.generate(shorter, 1, [], first))
    await asyncio.wait_for(pending, 1)
    await kvm.release(first)
    await kvm.release(second)


async def test_dense_prompt_and_prefix_are_checked_before_generation(monkeypatch):
    pool = 8192
    llm = MockLLM(lambda _: "done", pool_tokens=pool)
    kvm = KVManager(llm, EventLog(), get_policy("base_fork"), pool, 4)
    dense = "0,1,2,3,4,5,6,7,8,9," * 402

    async def tokenize(text):
        return tuple(map(ord, text))

    monkeypatch.setattr(llm, "prompt_token_ids", tokenize)
    slot = await kvm.admit("dense", "react_short")
    with pytest.raises(KVBudgetExceeded, match="needs 8041 tokens"):
        await kvm.before_generate(slot, dense, 1, dense)
    assert not llm.calls and not kvm.golden and kvm.resident() == 0
    await kvm.release(slot)


async def test_fork_only_shares_tokens_that_match_at_the_prompt_boundary(monkeypatch):
    pool = 8192
    llm = MockLLM(lambda _: "done", pool_tokens=pool)
    kvm = KVManager(llm, EventLog(), get_policy("base_fork"), pool, 4)
    prefix = "sys " * 100
    prompt = prefix + "Question"
    tokenize = llm.prompt_token_ids

    async def tokenize_with_boundary(text):
        ids = await tokenize(text)
        return ids[:-1] + (ids[-1] + 1,) if text == prefix else ids

    monkeypatch.setattr(llm, "prompt_token_ids", tokenize_with_boundary)
    slot = await kvm.admit("question", "react_short")
    await kvm.before_generate(slot, prompt, 1, prefix)
    shared = llm.tokens(prefix) - 1
    assert kvm.recs[slot].shared == shared
    assert kvm.resident() == llm.tokens(prefix) + 1 + llm.tokens(prompt) + 1 - shared
    res = await llm.generate(prompt, 1, [], slot)
    await kvm.after_generate(slot, res)
    await kvm.release(slot)
    assert kvm.resident() == llm.resident_tokens()


async def test_cancelled_turn_keeps_reservation_until_server_erases_it(monkeypatch):
    pool = 8192
    llm = MockLLM(lambda _: "done", pool_tokens=pool)
    kvm = KVManager(llm, EventLog(), get_policy("base"), pool, 2)
    first = await kvm.admit("first", "react_short")
    second = await kvm.admit("second", "react_short")
    prompt = "word" * 4100
    await kvm.before_generate(first, prompt, 1)
    await llm.generate(prompt, 1, [], first)

    started = asyncio.Event()
    confirm = asyncio.Event()
    erase = llm.slot_erase

    async def delayed_erase(slot):
        started.set()
        await confirm.wait()
        return await erase(slot)

    monkeypatch.setattr(llm, "slot_erase", delayed_erase)
    pending = asyncio.create_task(kvm.before_generate(second, prompt, 1))
    cleanup = asyncio.create_task(kvm.release(first))
    await asyncio.wait_for(started.wait(), 1)
    assert not pending.done() and kvm.resident() == 4101
    confirm.set()
    await asyncio.wait_for(asyncio.gather(cleanup, pending), 1)
    assert first not in llm.slots
    await kvm.release(second)


async def test_offload_restores_the_cache(corpus, item):
    llm = MockLLM(two_searches, decode_s_per_token=2e-4, pool_tokens=100_000)
    events = EventLog()
    kvm = KVManager(llm, events, get_policy("always_offload"), 100_000, 1)
    agent = Agent(llm, corpus, events, kvm=kvm)
    await kvm.admit("t0", "react_short", 0)
    trace = await agent.run("t0", item, Profile(name="react_short", few_shot=2, delay=DELAY), slot=0)
    await kvm.release(0)
    assert trace.status == "ok"
    assert kvm.stats.slot_ops.get("save") == 2 and kvm.stats.slot_ops.get("restore") == 2
    # Each step after a tool call reuses the restored KV instead of re-prefilling it.
    for prev, step in zip(trace.steps, trace.steps[1:]):
        assert step.llm["cache_n"] >= prev.llm["prompt_n"] + prev.llm["cache_n"]


async def test_admission_reuses_a_stale_slot_of_the_same_family(corpus, item):
    llm = MockLLM(two_searches, decode_s_per_token=2e-4, pool_tokens=100_000)
    events = EventLog()
    kvm = KVManager(llm, events, get_policy("admit_only"), 100_000, 8)
    agent = Agent(llm, corpus, events, kvm=kvm)
    profile = Profile(name="react_short", few_shot=2, delay=DELAY)
    s1 = await kvm.admit("a", "react_short")
    await agent.run("a", item, profile, slot=s1)
    await kvm.release(s1)
    s_one = await kvm.admit("b", "oneshot_long")          # another family: does not take a's slot
    s2 = await kvm.admit("c", "react_short")              # same family: takes a's stale slot
    assert s2 == s1 and s_one != s1
    trace = await agent.run("c", item, profile, slot=s2)
    assert trace.steps[0].llm["cache_n"] > 0              # the shared prefix was reused


async def test_fork_prefix_shares_the_system_prompt(corpus, item):
    llm = MockLLM(two_searches, decode_s_per_token=2e-4, pool_tokens=100_000)
    events = EventLog()
    kvm = KVManager(llm, events, get_policy("base_fork"), 100_000, 8)
    agent = Agent(llm, corpus, events, kvm=kvm)
    profile = Profile(name="react_short", few_shot=2, delay=DELAY)
    slots = [await kvm.admit(t, "react_short") for t in ("a", "b")]
    assert not set(slots) & {5, 6, 7}                     # the top 3 slots are reserved for golden prefixes
    traces = await asyncio.gather(*(agent.run(t, item, profile, slot=s) for t, s in zip("ab", slots)))
    prefix_tokens = len(traces[0].segments[0][1]) // 4
    for t in traces:
        assert t.status == "ok"
        assert t.steps[0].llm["cache_n"] >= prefix_tokens - 1   # first request reuses the forked prefix
    assert kvm.stats.forks == 2 and len(kvm.golden) == 1
    # The manager's accounting matches the pool (both count the shared prefix once).
    assert kvm.resident() == llm.resident_tokens()


async def test_fork_keeps_a_tight_pool_safe(corpus, item):
    peak = await footprint(corpus, item)
    pool = int(peak * 2.5)
    llm = MockLLM(two_searches, decode_s_per_token=2e-4, pool_tokens=pool)
    events = EventLog()
    kvm = KVManager(llm, events, get_policy("base_fork", overcommit=3.0), pool, 9)
    agent = Agent(llm, corpus, events, kvm=kvm)
    profile = Profile(name="react_short", few_shot=2, delay=DELAY)

    async def one(t):
        s = await kvm.admit(t, "react_short")
        try:
            return await agent.run(t, item, profile, slot=s)
        finally:
            await kvm.release(s)

    traces = await asyncio.gather(*(one(f"t{k}") for k in range(6)))
    assert llm.overflows == 0 and not llm.purges
    assert all(t.status == "ok" for t in traces)


async def test_a_request_that_can_never_fit_is_refused_without_blocking_others(corpus, item):
    """An agent whose context outgrows the pool fails alone (ctx_overflow); it must not sit at the
    head of the gate queue and block the agent behind it (the base_r1.0 timeout of 2026-11-23)."""
    peak = await footprint(corpus, item)
    pool = int(peak * 0.9)                         # the agent's last request cannot fit at all
    llm = MockLLM(two_searches, decode_s_per_token=2e-4, pool_tokens=pool)
    events = EventLog()
    kvm = KVManager(llm, events, get_policy("ttl_fixed_k"), pool, 2)
    agent = Agent(llm, corpus, events, kvm=kvm)
    profile = Profile(name="react_short", few_shot=2, delay=DELAY)

    async def one(k: int):
        await kvm.admit(f"t{k}", profile.name, k)
        try:
            return await asyncio.wait_for(agent.run(f"t{k}", item, profile, slot=k), timeout=10)
        finally:
            await kvm.release(k)

    traces = await asyncio.gather(*(one(k) for k in range(2)))
    assert all(t.status == "ctx_overflow" for t in traces)     # each fails on its own, nothing hangs
    assert kvm.stats.refused == 2 and not kvm.waiters
    assert llm.overflows == 0                                    # the server never saw an oversize request


async def test_unused_golden_slot_is_evicted_when_a_request_needs_room(corpus, item):
    """The request fits the pool on its own but not next to every golden slot (the 2026-11-23
    deadlock, then 11 oneshot_long failures at 8k). A golden slot nobody shares is a cache: the gate
    erases it, and the prompt is primed again when it is next needed."""
    from edgeserve.prompt import CHATML, react_system
    peak = await footprint(corpus, item)                        # react agent alone, no fork
    explain_prefix = CHATML["system"].format(content=react_system(2, True)) + CHATML["user_open"]
    p_explain = MockLLM.tokens(explain_prefix)
    pool = int((peak + p_explain // 2) / 0.97)                  # fits alone; not with the explain golden too
    llm = MockLLM(two_searches, decode_s_per_token=2e-4, pool_tokens=pool)
    events = EventLog()
    kvm = KVManager(llm, events, get_policy("base_fork", overcommit=100.0), pool, 8)
    agent = Agent(llm, corpus, events, kvm=kvm)
    explain_profile = Profile(name="react_explain", few_shot=2, explain_tokens=4, delay=DELAY)

    async def one(task: str, profile: Profile):
        s = await kvm.admit(task, profile.name)
        try:
            return await asyncio.wait_for(agent.run(task, item, profile, slot=s), timeout=10)
        finally:
            await kvm.release(s)

    explain = await one("e", explain_profile)
    assert explain.status == "ok" and len(kvm.golden) == 1      # its golden slot stays as a cache
    react = await one("r", Profile(name="react_short", few_shot=2, delay=DELAY))
    assert react.status == "ok" and kvm.stats.refused == 0 and not kvm.waiters
    assert kvm.stats.give_ups.get("gate:golden") == 1           # the explain golden made room
    assert llm.overflows == 0 and kvm.resident() <= pool
    again = await one("e2", explain_profile)                    # needed again: primed again
    assert again.status == "ok" and llm.overflows == 0


async def test_golden_slot_stays_until_a_fork_is_accounted_for():
    """The fork/evict race behind books above the pool at rho >= 2 (2026-11-24): the server call
    returned, the fork stopped protecting the golden slot, and the gate, holding the lock, evicted it
    before the fork's accounting ran. The golden slot must stay unevictable until then."""
    pool = 100_000
    llm = MockLLM(two_searches, decode_s_per_token=2e-4, pool_tokens=pool)
    kvm = KVManager(llm, EventLog(), get_policy("base_fork"), pool, 8)
    prefix = "<|im_start|>system\n" + "Solve the task step by step. " * 40
    assert await kvm._golden_slot(prefix) is not None          # primed beforehand, as in a run
    a = kvm.recs[await kvm.admit("a", "react_short")]
    b = kvm.recs[await kvm.admit("b", "react_short")]
    async with kvm.cond:                                        # the gate holds the lock meanwhile
        fork = asyncio.create_task(kvm._fork_prefix(a, prefix))
        await asyncio.sleep(0.01)                              # server call done, books not yet
        assert kvm._evictable_golden(b) is None
    await fork
    assert a.shared and kvm._evictable_golden(b) is None       # now protected because `a` shares it
    assert kvm.resident() == llm.resident_tokens()


def test_waiting_for_admission_is_not_memory_pressure():
    """Admission is bounded by reservations, so a backlog alone must not make idle agents give up KV
    (all 103 drops of base_r1.0 at 8k were of this kind)."""
    pool = 10_000
    kvm = KVManager(MockLLM(two_searches, pool_tokens=pool), EventLog(), get_policy("base_fork"), pool, 4)
    kvm.admit_q.append("t9")
    assert not kvm.under_pressure()
    kvm.waiters.append(0)
    assert kvm.under_pressure()


async def test_a_dropped_agent_never_evicts_its_own_golden_slot():
    """An agent whose KV was dropped no longer shares the golden slot, but forks it again before its request
    goes out, so the gate must not evict that slot for it (2026-11-24 bursty smoke run: the golden slot was
    gone half the time and half the agents carried their own copy of the prefix). Another family may still
    evict it: pinning it for dropped agents could block the gate for good."""
    pool = 100_000
    llm = MockLLM(two_searches, decode_s_per_token=2e-4, pool_tokens=pool)
    kvm = KVManager(llm, EventLog(), get_policy("base_fork"), pool, 8)
    prefix = "<|im_start|>system\n" + "Solve the task step by step. " * 40
    a = kvm.recs[await kvm.admit("a", "react_long")]
    await kvm._fork_prefix(a, prefix)
    b = kvm.recs[await kvm.admit("b", "oneshot_long")]
    async with kvm.cond:
        await kvm._give_up(a, "gate")
        assert a.state == "dropped" and not a.shared and a.task_id == "a"
        assert kvm._evictable_golden(a) is None                 # a relies on it
        assert kvm._evictable_golden(b) is not None             # no resident slot shares it


async def test_a_request_dropped_at_the_gate_is_sized_without_the_prefix():
    """Review of 2026-11-24: an agent dropped while it waited was sized with its own copy of the prefix next to
    the golden slot it relies on, counting the prefix twice; a large request then waited forever."""
    pool = 8000
    llm = MockLLM(two_searches, decode_s_per_token=2e-4, pool_tokens=pool)
    kvm = KVManager(llm, EventLog(), get_policy("base_fork"), pool, 8)
    prefix = "<|im_start|>system\n" + "Solve the task step by step. " * 200
    a = kvm.recs[await kvm.admit("a", "react_long")]
    await kvm._fork_prefix(a, prefix)
    n = a.shared
    g_tokens = kvm.recs[kvm.golden[a.prefix_key][0]].tokens
    need = int(0.97 * pool - g_tokens + n // 2)     # fits once the prefix is forked again, not if counted twice
    async with kvm.cond:
        await kvm._give_up(a, "gate")
        await asyncio.wait_for(kvm._make_room(a, need), timeout=2)
        await kvm._refork_locked(a, prefix)
    assert a.shared == n and kvm.stats.refused == 0


async def test_another_familys_golden_slot_makes_room_although_that_family_has_dropped_agents():
    """Review of 2026-11-24: pinning a golden slot for every in-flight task of its family could block the
    gate for good when the request at its head can only fit once another family's golden slot goes."""
    pool = 8000
    llm = MockLLM(two_searches, decode_s_per_token=2e-4, pool_tokens=pool)
    kvm = KVManager(llm, EventLog(), get_policy("base_fork"), pool, 8)
    a = kvm.recs[await kvm.admit("a", "react_long")]
    await kvm._fork_prefix(a, "<|im_start|>system\nReact. " + "Think and act. " * 300)
    e = kvm.recs[await kvm.admit("e", "react_explain")]
    await kvm._fork_prefix(e, "<|im_start|>system\nExplain. " + "Explain each step. " * 250)
    gr = kvm.recs[kvm.golden[a.prefix_key][0]].tokens
    ge = kvm.recs[kvm.golden[e.prefix_key][0]].tokens
    need = int(0.97 * pool - gr + a.shared - ge // 2)   # fits next to a's golden slot, not next to both
    async with kvm.cond:
        await kvm._give_up(e, "gate")                     # e is dropped but still in flight
        await asyncio.wait_for(kvm._make_room(a, need), timeout=2)
    assert kvm.stats.give_ups.get("gate:golden") == 1 and kvm.stats.refused == 0
    assert kvm.resident() == llm.resident_tokens()


async def test_an_agent_dropped_at_the_gate_takes_the_shared_prefix_again(corpus, item):
    """KV given up while a request waits at the gate (a victim for the agent ahead of it): the request must
    fork the system prompt again instead of prefilling it, or the agent keeps its own copy of the prefix
    while admission credits it as shared (2026-11-24 bursty smoke run: a drop loop, ~470 drops)."""
    pool = 100_000
    llm = MockLLM(two_searches, decode_s_per_token=2e-4, pool_tokens=pool)
    kvm = KVManager(llm, EventLog(), get_policy("base_fork"), pool, 8)
    prefix = "<|im_start|>system\n" + "Solve the task step by step. " * 40
    a = kvm.recs[await kvm.admit("a", "react_long")]
    await kvm.before_generate(a.slot, prefix + "word" * 50, 16, prefix)
    assert a.shared and a.state == "active"
    async with kvm.cond:                       # what the gate does to a waiting victim
        kvm.decoding -= 1
        kvm._set(a, "waiting")
        await kvm._give_up(a, "gate")
        assert a.state == "dropped" and not a.shared
        await kvm._refork_locked(a, prefix)
    assert a.shared and a.state == "ready"
    assert kvm.resident() == llm.resident_tokens()
