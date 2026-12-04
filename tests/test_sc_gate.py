from bench.sc_gate import evaluate, prepare_rows, sample_answer, vote
from edgeserve.agent import Agent
from edgeserve.events import EventLog
from edgeserve.kvtrim import SelectiveKV
from edgeserve.llm import MockLLM
from edgeserve.profiles import Profile

PROFILE = Profile(name="p", few_shot=2, search_sentences=0)


def scripted(replies):
    it = iter(replies)
    return lambda prompt: next(it)


async def _run(corpus, item, replies, profile=PROFILE, selective=None):
    """Run the real agent on the mock and return what a run directory would hold."""
    llm = MockLLM(scripted(replies))
    events = EventLog()
    sel = SelectiveKV(llm, "text", **selective) if selective else None
    trace = await Agent(llm, corpus, events, selective=sel).run("t0", item, profile, slot=0)
    row = {"task_id": "t0", "qid": item.id, "profile": profile.name, "status": trace.status,
           "prediction": trace.prediction, "gold": item.answer, "trace": trace.to_dict()}
    chars = {(e["task_id"], e["step"]): e["prompt_chars"] for e in events.events if e["type"] == "req_start"}
    return llm, row, chars


REPLIES = [" Find Derrickson.\nAction 1: search[Scott Derrickson]",
           " American. Now Ed Wood.\nAction 2: search[Ed Wood]",
           " Both American.\nAction 3: finish[yes]"]


async def test_replay_rebuilds_the_final_prompt(corpus, item):
    llm, row, chars = await _run(corpus, item, REPLIES)
    recs, skipped = await prepare_rows([row], {item.id: item}, {"p": PROFILE}, corpus, None, chars)
    assert not skipped and len(recs) == 1
    r = recs[0]
    assert r["kind"] == "react" and r["prompt"] == llm.calls[-1]["prompt"]
    assert r["greedy"] == "yes" and r["greedy_em"] == 1.0


async def test_replay_with_text_deletion(corpus, item):
    sel = {"scorer": "bm25", "keep": 0.3, "keep_last": 0, "trigger": "always"}
    llm, row, chars = await _run(corpus, item, REPLIES, selective=sel)
    assert any(s["trim"] for s in row["trace"]["steps"])          # something was deleted
    recs, skipped = await prepare_rows([row], {item.id: item}, {"p": PROFILE}, corpus, sel, chars)
    assert not skipped and recs[0]["prompt"] == llm.calls[-1]["prompt"]
    # Replaying without the deletion does not match the run: the length check catches it.
    _, skipped = await prepare_rows([row], {item.id: item}, {"p": PROFILE}, corpus, None, chars)
    assert sum(skipped.values()) == 1


async def test_replay_forced_finish(corpus, item):
    profile = Profile(name="p", few_shot=2, max_steps=2)
    llm, row, chars = await _run(corpus, item, [REPLIES[0], REPLIES[1], " yes"], profile=profile)
    assert row["status"] == "forced"
    recs, _ = await prepare_rows([row], {item.id: item}, {"p": profile}, corpus, None, chars)
    assert recs[0]["kind"] == "forced_finish" and recs[0]["prompt"].endswith("finish[")
    assert recs[0]["stop"][0] == "]"


def test_sample_answer_and_vote():
    assert sample_answer("react", " So.\nAction 4: finish[Paris]") == "Paris"
    assert sample_answer("react", " More.\nAction 4: search[Paris]") is None
    assert sample_answer("forced_finish", " Paris ") == "Paris"
    assert vote(["A", "b", "B", None]) == "b"                    # normalized majority
    assert vote(["A", "B", None]) == "A"                         # tie: greedy wins
    assert vote(["A", None, None]) == "A"
    assert vote(["A", "B", "C", "C", "B"]) == "B"                # tie without greedy: earliest


def test_evaluate_counts_votes_and_ceiling():
    prompts = [{"task_id": "a", "kind": "forced_finish", "greedy": "x", "gold": "y", "greedy_em": 0.0,
                "greedy_f1": 0.0, "ctx_tokens": 3000},
               {"task_id": "b", "kind": "forced_finish", "greedy": "y", "gold": "y", "greedy_em": 1.0,
                "greedy_f1": 1.0, "ctx_tokens": 2000}]
    samples = {"a": {"samples": [{"text": t, "predicted_n": 10} for t in ("y", "y", "x", "z")]},
               "b": {"samples": [{"text": t, "predicted_n": 10} for t in ("y", "z", "z", "z")]}}
    r = evaluate(prompts, samples, ns=(1, 3, 5))
    assert r["by_n"][1]["em"] == 0.5 and r["by_n"][1]["d_em"] == 0.0
    assert r["by_n"][3]["em"] == 1.0 and r["by_n"][3]["pass"] == 1.0   # a: x,y,y -> y; b: y,y,z -> y
    # a: x,y,y,x,z ties x/y -> greedy x; b: y,y,z,z,z -> z. Voting can also lose answers.
    assert r["by_n"][5]["em"] == 0.0 and r["by_n"][5]["d_em"] == -0.5 and r["by_n"][5]["pass"] == 1.0
    assert r["kv_per_branch"]["forked"] == 10 and r["kv_per_branch"]["copied"] == 2510
