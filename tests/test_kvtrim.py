"""X24: Yufan's selective KV (in-place trim on the patched server) inside Jiawei's KV manager.

The mock pool's "word" tokenizer is BPE-like (a space joins the next word, a newline is its own
token), so sentence spans map onto token ranges as they do with the real tokenizer.
"""
import asyncio
import itertools

import pytest

from edgeserve.agent import Agent
from edgeserve.events import EventLog
from edgeserve.kvm import IDLE, KVManager, ManagedLLM
from edgeserve.kvtrim import plan_trim
from edgeserve.mockpool import MockPoolLLM
from edgeserve.policies import load_policy
from edgeserve.profiles import Profile
from edgeserve.runner import kv_status
from edgeserve.trim import TrimContext, parse_mode


def script(prompt: str) -> str:
    """Search both pages, then answer."""
    n = prompt.count("\nObservation ")
    if n == 0:
        return " I need Scott Derrickson.\nAction 1: search[Scott Derrickson]"
    if n == 1:
        return " He is American. Now Ed Wood.\nAction 2: search[Ed Wood]"
    return " Both are American.\nAction 3: finish[yes]"


async def test_mock_trim_frees_cells_and_shifts_tokens():
    pool = MockPoolLLM(lambda p: " done", capacity=1000, n_slots=2, tokenizer="word")
    text = "alpha beta gamma delta epsilon zeta"
    res = await pool.generate(text, 4, [], slot=0)
    assert res.ok
    toks = list(pool.tokens_of(0))
    used = pool.used
    r = await pool.slot_trim(0, [(1, 3), (4, 5)])
    assert r.ok and r.tokens == 3 and r.left == len(toks) - 3
    assert pool.tokens_of(0) == [toks[0], toks[3]] + toks[5:]
    assert pool.used == used - 3
    bad = await pool.slot_trim(0, [(2, 1)])
    assert not bad.ok and pool.tokens_of(0) == [toks[0], toks[3]] + toks[5:]


async def test_word_pieces_spell_the_text_and_sentences_align():
    pool = MockPoolLLM(lambda p: "", tokenizer="word")
    text = "Observation 1: [Ed Wood] Edward Wood was a filmmaker. He was born in New York.\n[X] Y."
    toks = await pool.tokenize_pieces(text)
    assert b"".join(p for _, p in toks) == text.encode()
    s = text.index(" He was")
    plan = plan_trim(text, [(s, text.index("\n"))], toks)
    assert plan.n_skipped == 0 and plan.new_text == text[:s] + text[text.index("\n"):]


def test_share_selector():
    mode = parse_mode("share:0.3")
    assert str(mode) == "share:0.3" and mode.needs_idf
    pieces = [("obs_meta", "[T] "), ("obs_other", "Paris is big."), ("obs_sf", " Wood was American."),
              ("obs_other", " Rain fell."), ("obs_other", " Cats sleep.")]
    kept = mode.kept(pieces, TrimContext(question="Was Wood American?"))
    assert kept == {1, 2}           # ceil(0.3 * 4) = 2: the match, then the earliest zero score
    with pytest.raises(ValueError):
        parse_mode("share:0")


async def _run(corpus, item, tmp_path, trim: str, mech: str, policy: str = "ours"):
    pool = MockPoolLLM(script, capacity=4000, n_slots=4, slot_dir=tmp_path, t_prefill=0.0, t_decode=0.0,
                       op_fixed_s=0.0, tokenizer="word")
    events = EventLog()
    cfg = load_policy(policy, {"ctx": 4000, "k": 2, "slot_dir": str(tmp_path)})
    kvm = KVManager(pool, events, cfg, pool, profiles={"p": Profile(name="p")}, priors={})
    events.listeners.append(kvm.on_event)
    agent = Agent(ManagedLLM(pool, kvm), corpus, events, trim=trim, trim_eager=mech == "text", trim_mech=mech)
    await kvm.start()
    tickets = itertools.count()
    traces = {}

    async def one(tid: str) -> None:
        slot = await kvm.admit(tid, "p", next(tickets), worker=int(tid[1:]))
        trace = None
        try:
            trace = await agent.run(tid, item, Profile(name="p", few_shot=0), slot)
        finally:
            await asyncio.shield(kvm.release(tid, trace.status if trace else "error"))
        trace.status = kv_status(trace.status, trace.error)
        traces[tid] = trace
    await asyncio.gather(one("t0"), one("t1"))
    await kvm.close()
    return pool, kvm, events, traces


async def test_kv_trim_deletes_in_place_with_no_recompute(corpus, item, tmp_path):
    pool, kvm, events, traces = await _run(corpus, item, tmp_path, "oracle", "kv")
    assert {tr.status for tr in traces.values()} == {"ok"}
    assert not kvm.violations and pool.overflows == 0 and pool.purges == 0
    trims = [e for e in events.events if e["type"] == "kv_trim"]
    assert trims and all(e["error"] is None for e in trims)
    assert kvm.trimmed_tokens > 0 and kvm.trimmed_tokens == sum(e["tokens"] for e in trims)
    assert kvm.recompute_tokens == 0
    assert not [e for e in events.events if e["type"] == "kv_recon"]
    for tr in traces.values():
        assert tr.trim["requests"] == 0 and tr.trim["kv_ops"] >= 1 and tr.trim["sf_dropped"] == 0
        assert all(s.kind != "trim" for s in tr.steps)
        # the dropped sentence is gone from what the model saw next, the kept fact is not
        last = [c for c in pool.calls if c["slot"] == tr.slot][-1]["prompt"]
        assert "He lives in Los Angeles" not in last and "is an American director" in last
    # every request after a trim reused the slot up to the end of the previous output
    for e in events.events:
        if e["type"] == "req_end" and e["step"] >= 2:
            assert e["cache_n"] > 0


async def test_text_and_kv_trim_send_the_same_kept_sentences(corpus, item, tmp_path):
    _, _, _, kv = await _run(corpus, item, tmp_path / "kv", "oracle", "kv")
    _, kvm_t, _, txt = await _run(corpus, item, tmp_path / "text", "oracle", "text")
    for tid in kv:
        a = {t for k, t in kv[tid].segments if k in ("obs_sf", "obs_other")}
        b = {t for k, t in txt[tid].segments if k in ("obs_sf", "obs_other")}
        assert {s.strip() for s in a} == {s.strip() for s in b}
    assert kvm_t.recompute_tokens > 0                   # the text mechanism re-prefills


async def test_trim_refused_when_slot_not_resident(tmp_path):
    pool = MockPoolLLM(lambda p: "", capacity=1000, n_slots=2, tokenizer="word", slot_dir=tmp_path)
    events = EventLog()
    kvm = KVManager(pool, events, load_policy("ours", {"ctx": 1000, "k": 1, "slot_dir": str(tmp_path)}), pool,
                    profiles={}, priors={})
    await kvm.start()
    slot = await kvm.admit("a", "p", 0, worker=0)
    assert kvm.slots[slot].state != IDLE or kvm.slots[slot].s == 0
    assert await kvm.trim(slot, [(0, 1)]) is None and kvm.trim_refused == 1
    await kvm.release("a", "ok")
    await kvm.close()
