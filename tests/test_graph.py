import json
from pathlib import Path

from langchain_core.language_models.fake_chat_models import FakeListChatModel
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from grounded_tailor.graph import MAX_DRAFTS, build_graph
from grounded_tailor.grounding import bullet_issues
from grounded_tailor.stub import AdversarialStub

ROOT = Path(__file__).resolve().parents[1]
RESUME = (ROOT / "examples" / "resume.md").read_text(encoding="utf-8")
JOB = (ROOT / "examples" / "job.md").read_text(encoding="utf-8")
AUTO = {"configurable": {"auto_approve": True}}


def run_auto(llm):
    return build_graph(llm).invoke({"resume": RESUME, "job": JOB}, AUTO)


def test_guard_catches_hallucinated_first_draft_and_redrafts():
    out = run_auto(AdversarialStub())
    assert "LangGraph" in out["gaps"] and "Python" in out["supported"]
    assert out["first_draft_issue_count"] == 1  # the stub's invented bullet
    assert out["drafts"] == 2
    assert all(not bullet_issues(b, RESUME, out["gaps"]) for b in out["bullets"])
    assert "LangGraph" in out["final"]  # listed honestly under Gaps, not claimed


def test_persistent_fabricator_is_stripped_after_retry_budget():
    extract = json.dumps({"skills": ["Python", "Kubernetes"]})
    bad = json.dumps({"bullets": ["Built Python APIs for 14 warehouse teams", "Ran Kubernetes for 99 clusters"]})
    llm = FakeListChatModel(responses=[extract] + [bad] * MAX_DRAFTS)
    out = run_auto(llm)
    assert out["drafts"] == MAX_DRAFTS
    assert out["bullets"] == ["Built Python APIs for 14 warehouse teams"]
    assert out["dropped"] == ["Ran Kubernetes for 99 clusters"]
    assert "Kubernetes for 99" not in out["final"]


def test_human_review_interrupt_then_approve():
    graph = build_graph(AdversarialStub(), checkpointer=InMemorySaver())
    cfg = {"configurable": {"thread_id": "t-approve"}}
    paused = graph.invoke({"resume": RESUME, "job": JOB}, cfg)
    payload = paused["__interrupt__"][0].value
    assert payload["bullets"] and "LangGraph" in payload["gaps"]
    assert "final" not in paused
    done = graph.invoke(Command(resume={"approved": True}), cfg)
    assert done["final"].startswith("## Tailored bullets")


def test_human_rejection_sends_feedback_back_to_draft():
    graph = build_graph(AdversarialStub(), checkpointer=InMemorySaver())
    cfg = {"configurable": {"thread_id": "t-reject"}}
    graph.invoke({"resume": RESUME, "job": JOB}, cfg)
    again = graph.invoke(Command(resume={"approved": False, "feedback": "lead with on-call work"}), cfg)
    assert "__interrupt__" in again  # redrafted and paused for review again
    state = graph.get_state(cfg).values
    assert state["feedback"] == "lead with on-call work"
    assert state["drafts"] == 1  # retry budget reset after rejection
