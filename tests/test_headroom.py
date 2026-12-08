"""mem_aware `headroom: auto` and the incremental prompt estimate, on a fake backend whose
tasks tokenize at different densities (`token_skew`), so that estimates are really wrong."""
from __future__ import annotations

from collections import deque
from types import SimpleNamespace

import pytest

from agentserve.core.types import GenerationRequest

from tests.test_policies import make, req, run_reqs

MEM = {"type": "mem_aware", "order": "fcfs", "retention": {"type": "lru"}}


def _item(kind: str):
    return SimpleNamespace(est_kind=kind)


def test_margin_is_the_warmup_share_then_the_observed_error():
    _, _, s = make({**MEM, "headroom": "auto", "min_samples": 3, "warmup": 0.2}, kv_budget_tokens=1000)
    first, later = _item("chars"), _item("incremental")
    assert s.margin(first) == pytest.approx(200)     # nothing observed yet
    s.under["chars"] = deque([0, 7])
    assert s.margin(first) == pytest.approx(200)     # still below min_samples
    s.under["chars"].append(40)
    assert s.margin(first) == 40                     # largest excess of its kind, nothing in flight
    s.inflight["x"] = s.inflight["y"] = first
    assert s.margin(first) == 120
    # a kind with no history yet keeps the warm-up share as a floor; once known, each
    # request is charged the error of its own kind
    assert s.margin(later) == pytest.approx(200)
    s.under["incremental"] = deque([3, 0, 5])
    assert s.margin(later) == 40 + 40 + 5


def test_fixed_headroom_is_unchanged():
    _, _, s = make({**MEM, "headroom": 0.25}, kv_budget_tokens=1000)
    s.under["chars"] = deque([500] * 100)
    assert s.margin(_item("chars")) == pytest.approx(250)
    with pytest.raises(ValueError):
        make({**MEM, "headroom": "automatic"}, kv_budget_tokens=1000)


async def _burst(headroom, n=48):
    reqs = [req(f"r{i}", f"T{i}", 16, chars=1600) for i in range(n)]   # ~400 prompt tokens, +-15 %
    _, _, s = make({**MEM, "headroom": headroom}, kv_budget_tokens=1300, token_skew=0.15)
    res = await run_reqs(s, reqs, delays=[0.002 * i for i in range(n)])
    return s, res


async def test_auto_headroom_absorbs_projection_error():
    s, res = await _burst(0.0)
    assert any(r.status == "ctx_overflow" for r in res)   # projections alone overflow the pool
    assert s.under_max > 0
    s, res = await _burst("auto")
    assert all(r.ok for r in res)
    assert 0 < s.stats()["headroom_mean"] < 0.5


async def _two_steps(prompt_est: str, task: str, others: list[str]):
    """Other tasks set the learned chars-per-token; then one agent runs two steps, the second
    prompt extending the first. Returns (estimate, actual) of its step 2."""
    _, ev, s = make({"type": "fcfs", "max_concurrency": 1, "prompt_est": prompt_est}, token_skew=0.3)
    await s.start()
    for t in others:
        await s.generate(req(f"{t}:0", t, 16, chars=2000))
    msgs = [{"role": "user", "content": f"{task}:" + "x" * 2000}]
    r0 = await s.generate(GenerationRequest(f"{task}:0", task, 0, list(msgs), max_tokens=16))
    msgs += [{"role": "assistant", "content": r0.text}, {"role": "user", "content": "y" * 200}]
    r1 = await s.generate(GenerationRequest(f"{task}:1", task, 1, list(msgs), max_tokens=16))
    await s.stop()
    return ev.kinds("request_enqueue")[-1]["prompt_est"], r1.prompt_tokens


async def test_incremental_estimate_only_guesses_the_new_part():
    skew = make({"type": "fcfs"}, token_skew=0.3)[0]._skew
    by_density = sorted((f"T{i}" for i in range(60)), key=skew)
    dense, sparse = by_density[0], by_density[-12:]   # the agent's text is far denser than the rest
    assert skew(dense) < 0.8 and skew(sparse[0]) > 1.1
    est_c, actual = await _two_steps("chars", dense, sparse)
    est_i, actual_i = await _two_steps("incremental", dense, sparse)
    assert actual == actual_i
    assert abs(est_c - actual) > 100                  # the whole prompt is misjudged
    assert abs(est_i - actual) < 40                   # only the ~80 appended tokens are


async def test_exact_count_needs_no_headroom():
    """With the prompt counted by the backend, the projection is never short, so the burst
    that overflows under `chars` fits with no margin at all."""
    reqs = [req(f"r{i}", f"T{i}", 16, chars=1600) for i in range(48)]
    _, ev, s = make({**MEM, "headroom": 0.0, "prompt_est": "exact"}, kv_budget_tokens=1300, token_skew=0.15)
    res = await run_reqs(s, reqs, delays=[0.002 * i for i in range(48)])
    assert all(r.ok for r in res)
    assert s.under_max == 0
    assert [e["prompt_est"] for e in ev.kinds("request_enqueue")] == [r.prompt_tokens for r in res]


async def test_exact_falls_back_when_the_backend_cannot_count():
    b, ev, s = make({"type": "fcfs", "max_concurrency": 1, "prompt_est": "exact"})

    async def broken(_req):
        raise RuntimeError("tokenize endpoint down")
    b.count_prompt_tokens = broken
    await s.start()
    r = await s.generate(req("r0", "T0", 16, chars=800))
    await s.stop()
    assert r.ok and ev.kinds("request_enqueue")[0]["prompt_est"] > 0
