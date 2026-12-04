from edgeserve.agent import Agent
from edgeserve.events import EventLog
from edgeserve.llm import MockLLM
from edgeserve.profiles import Profile

PROFILE = Profile(name="p", few_shot=2, max_steps=4)
REPLIES = [" A.\nAction 1: search[Scott Derrickson]",
           " B.\nAction 2: search[Ed Wood]",
           " C.\nAction 3: search[Ed Wood (film)]",
           " D.\nAction 4: finish[yes]"]


class StubKVM:
    """Just enough of the KV manager for the agent: a resident-pressure switch and an admission-queue switch."""

    def __init__(self, pressure: bool, backlog: bool = False) -> None:
        self.pressure, self.backlog = pressure, backlog

    def under_pressure(self) -> bool:
        return self.pressure

    def admission_backlog(self) -> bool:
        return self.backlog

    async def _noop(self, *args, **kwargs) -> None:
        return None

    before_generate = after_generate = on_tool_start = on_tool_end = on_trim = _noop


def scripted(replies):
    it = iter(replies)
    return lambda prompt: next(it)


async def _run(corpus, item, *, cap, pressure, replies=REPLIES):
    llm = MockLLM(scripted(list(replies)))
    events = EventLog()
    agent = Agent(llm, corpus, events, kvm=StubKVM(pressure), step_cap=cap)
    trace = await agent.run("t0", item, PROFILE, slot=0)
    return llm, events, trace


async def test_cap_under_pressure_forces_the_answer_after_k_steps(corpus, item):
    llm, events, trace = await _run(corpus, item, cap=2, pressure=True, replies=REPLIES[:2] + [" yes"])
    assert trace.status == "forced" and trace.prediction == "yes"
    assert [s.kind for s in trace.steps] == ["react", "react", "forced_finish"]
    assert llm.calls[-1]["prompt"].endswith("\nThought 3: I must give my final answer now.\nAction 3: finish[")
    assert [e["step"] for e in events.events if e["type"] == "step_cap"] == [2]


async def test_no_pressure_or_cap_off_leaves_the_agent_unchanged(corpus, item):
    ref_llm, _, ref = await _run(corpus, item, cap=0, pressure=True)
    for cap, pressure in ((2, False), (0, False)):
        llm, events, trace = await _run(corpus, item, cap=cap, pressure=pressure)
        assert trace.status == "ok" and trace.prediction == "yes"
        assert [c["prompt"] for c in llm.calls] == [c["prompt"] for c in ref_llm.calls]
        assert not [e for e in events.events if e["type"] == "step_cap"]


async def test_queue_trigger_follows_the_admission_queue_not_resident_kv(corpus, item):
    cases = {(True, False): True, (False, True): False, (False, False): False}   # (backlog, pressure) -> cut
    for (backlog, pressure), cut in cases.items():
        llm = MockLLM(scripted(REPLIES[:2] + ([" yes"] if cut else REPLIES[2:])))
        events = EventLog()
        agent = Agent(llm, corpus, events, kvm=StubKVM(pressure, backlog), step_cap=2, step_cap_trigger="queue")
        trace = await agent.run("t0", item, PROFILE, slot=0)
        caps = [e for e in events.events if e["type"] == "step_cap"]
        assert bool(caps) == cut and trace.prediction == "yes"
        assert not caps or caps[0]["trigger"] == "queue"


async def test_admission_backlog_is_the_waiting_queue():
    from edgeserve.kvm import KVManager
    from edgeserve.policies import get_policy

    kvm = KVManager(MockLLM(lambda p: ""), EventLog(), get_policy("base_fork"), 16384, 4)
    assert not kvm.admission_backlog()
    kvm.admit_q.append("t9")
    assert kvm.admission_backlog()


async def test_cap_never_shortens_the_last_step(corpus, item):
    # cap >= max_steps: the normal out-of-steps forced finish, no step_cap event
    llm, events, trace = await _run(corpus, item, cap=4, pressure=True, replies=REPLIES[:3] + [
        " E.\nAction 4: search[Doctor Strange (2016 film)]", " yes"])
    assert trace.status == "forced" and len(trace.steps) == 5
    assert not [e for e in events.events if e["type"] == "step_cap"]
