"""Admission and the slot pool (docs/phase2_spec.md §2.3, §5, test 9)."""
import asyncio
from dataclasses import dataclass

import pytest

from edgeserve.admission import AdaptiveAdmission, DutyAdmission, FixedK, KVAdmission, SlotPool
from edgeserve.events import EventLog
from edgeserve.kvm import KVManager
from edgeserve.mockpool import MockPoolLLM
from edgeserve.policies import load_policy
from tests.test_kvm import Spec, assert_clean, make_specs, run_tasks


@dataclass
class A:
    R_hat: int
    profile: str = "p"


def test_fixed_k_counts_agents_and_the_gate_queue():
    adm = FixedK(k=2, cap=1000)
    assert adm.can_admit([], 10, waiters=0)
    assert not adm.can_admit([A(1), A(1)], 10, waiters=0) and adm.blocked == "kmax"
    assert not adm.can_admit([A(1)], 10, waiters=1) and adm.blocked == "gate"
    assert not adm.can_admit([A(1)], 10, waiters=0, not_started=1) and adm.blocked == "gate"
    assert FixedK(k=2, cap=1000, gated=False).can_admit([A(1)], 10, waiters=3, not_started=1)   # observe


def test_kv_admission_projects_peaks_with_overcommit():
    adm = KVAdmission(k=8, cap=1000, omega=1.0)
    assert adm.limit() == 2000
    assert adm.can_admit([A(900), A(900)], 200, waiters=0)
    assert not adm.can_admit([A(900), A(900)], 201, waiters=0) and adm.blocked == "kv"
    assert adm.can_admit([], 5000, waiters=0)          # nothing admitted: (c) is waived, the gate keeps it safe


def test_duty_admission_weights_peaks_by_duty_cycle():
    duty = {"short": 0.25, "long": 1.0}
    adm = DutyAdmission(k=8, cap=1000, theta=0.8, duty=duty.__getitem__)
    assert adm.limit() == 800
    assert adm.can_admit([A(1000, "short"), A(1200, "short")], 250, waiters=0)   # 250 + 300 + 250
    assert not adm.can_admit([A(400, "long")], 401, waiters=0)


def test_slot_pool_prefers_same_family_stale_then_free_then_any():
    pool = SlotPool(range(4))
    sizes = {0: 0, 1: 0, 2: 0, 3: 0}
    assert [pool.take("f") for _ in range(4)] == [0, 1, 2, 3]
    with pytest.raises(RuntimeError):
        pool.take("f")
    pool.give(2, stale=True, family="g")
    pool.give(3, stale=True, family="f")
    pool.give(1, stale=True, family="f")
    pool.give(0, stale=False)
    sizes.update({1: 900, 3: 400})
    assert pool.take("f", size=sizes.__getitem__) == 3     # same family, least to free
    assert pool.take("f", size=sizes.__getitem__) == 1
    assert pool.take("f") == 0                             # then a FREE slot
    assert pool.take("f") == 2                             # then any STALE one
    pool.give(2, stale=True, family="g")
    pool.give(1, stale=True, family="g")
    assert pool.take("g", busy=lambda k: k == 1) == 2      # avoid a slot with an op in flight
    pool.erased(1)
    assert 1 in pool.free and 1 not in pool.stale


async def test_admission_is_fifo_and_waits_for_first_acquire(tmp_path):
    # 9. A 50 ms /tokenize must not let a burst through: each admission waits until the previous
    # task's first request has entered (and left) the gate queue.
    specs = make_specs(4, 10, delay=(0.01, 0.03))
    r = await run_tasks("ours", specs, capacity=4096, k=6, tmp=tmp_path, mock={"tokenize_delay_s": 0.05})
    assert_clean(r, tmp_path)
    adm = r.ev("kv_admit")
    assert [e["ticket"] for e in adm] == list(range(10))
    assert all(e["gate_q"] == 0 and e["not_started"] == 0 for e in adm)
    assert max(e["n_agents"] for e in adm) <= 6 and r.kvm.max_agents <= 6
    gaps = [b["t"] - a["t"] for a, b in zip(adm, adm[1:])]
    assert min(gaps) >= 0.045


async def test_head_of_line_blocking_has_no_bypass(tmp_path):
    pool = MockPoolLLM(lambda p: "", capacity=4096, n_slots=8, slot_dir=tmp_path)
    priors = {"big": {"P0": 100, "G": {"0.9": [3900]}}, "small": {"P0": 100, "G": {"0.9": [100]}}}
    kvm = KVManager(pool, EventLog(), load_policy("ours", {"ctx": 4096, "omega": 0.0, "slot_dir": str(tmp_path)}),
                    pool, profiles={}, priors=priors, families=({"big": None, "small": None}, {}))
    await kvm.start()
    await kvm.admit("a", "big", 0)
    kvm.agents["a"].started = True
    kvm.n_not_started = 0
    big = asyncio.create_task(kvm.admit("b", "big", 1))     # (c) fails: 4000 + 4000 > 3968
    small = asyncio.create_task(kvm.admit("c", "small", 2))  # would fit, but must not pass ticket 1
    await asyncio.sleep(0.05)
    assert not big.done() and not small.done() and kvm.adm.blocked == "kv"
    await kvm.release("a", "ok")
    await asyncio.wait_for(big, 1)
    assert not small.done()                                   # b is admitted but has not started yet
    kvm.agents["b"].started = True
    kvm.n_not_started = 0
    kvm._bump()
    await asyncio.sleep(0.01)
    assert not small.done()                                   # 4000 + 200 > 3968: still blocked by (c)
    await kvm.release("b", "ok")
    await asyncio.wait_for(small, 1)
    await kvm.close()


async def test_k_max_caps_admission_under_ample_memory(tmp_path):
    specs = [Spec(i, 2, [10], [0.05], ["search"]) for i in range(12)]
    r = await run_tasks("ours", specs, capacity=65536, k=12, tmp=tmp_path, overrides={"k": 3})
    assert_clean(r, tmp_path)
    assert r.kvm.max_agents == 3 and max(e["n_agents"] for e in r.ev("kv_admit")) == 3


# --- adaptive admission (nod X41): no knob, the limit L climbs by measured throughput --------

def closed_loop(adm: AdaptiveAdmission, clock: list[float], slowdown, n_tasks: int, start_tokens: int = 100,
                work=lambda i: 0.7 + 0.6 * ((i * 0.618) % 1)) -> None:
    """A backlogged queue against a pool where every task advances at 1 / slowdown(n) while n
    tasks are in it (so throughput is n / slowdown(n) tasks per unit of work)."""
    left: dict[str, float] = {}
    i = 0
    while i < n_tasks or left:
        while i < n_tasks and adm.can_admit(list(left), 0, waiters=0):
            tid = f"t{i}"
            left[tid] = work(i)
            adm.on_admit(tid)
            if i == 0:
                adm.on_start_size(start_tokens)
            i += 1
        tid = min(left, key=left.get)
        step = left[tid]
        clock[0] += step * slowdown(len(left))
        left = {t: w - step for t, w in left.items() if t != tid}
        adm.on_release(tid, True)


def peak_at_6(n: int) -> float:
    return 1.0 if n <= 6 else 1.0 + 0.5 * (n - 6)      # n / slowdown: 5, 6, 4.7, 4, 3.6 at n = 5..9


def test_adaptive_starts_at_what_fits_at_the_starting_size():
    adm = AdaptiveAdmission(k=16, cap=1000)
    assert adm.limit() == 1 and adm.can_admit([], 0, waiters=0)
    assert not adm.can_admit(["a"], 0, waiters=0) and adm.blocked == "adaptive"
    adm.on_admit("a")
    adm.on_start_size(300)
    assert adm.L == 3 and adm.history[0]["start_size"] == 300
    adm.on_start_size(10)                                # only the first task sets the start
    assert adm.L == 3
    assert AdaptiveAdmission(k=4, cap=1000).n_limit() == 1
    small = AdaptiveAdmission(k=4, cap=1000)
    small.on_start_size(10)
    assert small.L == 4                                  # never above the hard cap k
    big = AdaptiveAdmission(k=4, cap=1000)
    big.on_start_size(5000)
    assert big.L == 1                                    # never below one


def test_adaptive_still_waits_for_the_gate_queue_and_the_first_acquire():
    adm = AdaptiveAdmission(k=8, cap=1000)
    adm.on_start_size(100)
    assert not adm.can_admit(["a"], 0, waiters=1) and adm.blocked == "gate"
    assert not adm.can_admit(["a"], 0, waiters=0, not_started=1) and adm.blocked == "gate"
    assert adm.can_admit(["a"], 0, waiters=0)
    assert not adm.can_admit(list("abcdefgh"), 0, waiters=0) and adm.blocked == "kmax"


def test_adaptive_follows_the_rule_and_climbs_to_the_peak():
    clock = [0.0]
    adm = AdaptiveAdmission(k=16, cap=1000, clock=lambda: clock[0])
    closed_loop(adm, clock, peak_at_6, n_tasks=600)
    h = adm.history
    assert h[0]["L"] == 10 and h[0]["x_per_min"] is None            # 1000 // 100, nothing measured yet
    for a, b in zip(h[1:], h[2:]):                                    # the rule, step by step
        kept = b["x_per_min"] >= a["x_per_min"]
        assert b["direction"] == (a["direction"] if kept else -a["direction"])
        assert b["L"] == b["L_old"] + b["direction"] and b["L_old"] == a["L"]
    tail = [r["L"] for r in h[len(h) // 2:]]
    assert set(tail) <= {5, 6, 7} and max(set(tail), key=tail.count) == 6


def test_adaptive_climbs_up_from_a_start_that_is_too_low():
    clock = [0.0]
    adm = AdaptiveAdmission(k=16, cap=1000, clock=lambda: clock[0])
    closed_loop(adm, clock, peak_at_6, n_tasks=600, start_tokens=500)   # starts at L = 2
    tail = [r["L"] for r in adm.history[len(adm.history) // 2:]]
    assert adm.history[0]["L"] == 2 and set(tail) <= {5, 6, 7}


def test_adaptive_turns_around_at_the_bounds():
    clock = [0.0]
    adm = AdaptiveAdmission(k=3, cap=1000, clock=lambda: clock[0])
    closed_loop(adm, clock, lambda n: 1.0, n_tasks=200)                 # more is always better: sits at k
    ls = [r["L"] for r in adm.history]
    assert set(ls) <= {1, 2, 3} and ls.count(3) >= len(ls) // 3


async def test_adaptive_admission_on_the_mock_pool_is_clean(tmp_path):
    specs = make_specs(11, 60, delay=(0.01, 0.03))
    r = await run_tasks("ours_auto", specs, capacity=8192, k=12, tmp=tmp_path)
    assert_clean(r, tmp_path)
    steps = r.ev("kv_adapt")
    assert steps and steps[0]["L_old"] is None and steps[0]["start_size"] > 0
    assert all(1 <= e["L"] <= 12 for e in steps) and len(steps) >= 3
    st = r.kvm.summary()["adaptive"]
    assert st["L_final"] == steps[-1]["L"] and st["steps"] == len(steps) - 1
    assert r.kvm.max_agents <= max(e["L"] for e in steps)
