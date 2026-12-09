r"""LangGraph workflow: extract job skills -> draft -> grounding check -> human review -> finalize.

    START -> extract -> draft -> check --(issues, retries left)--> draft
                                     \--(clean or out of retries)--> review
    review --(approved)--> finalize -> END
    review --(rejected + feedback)--> draft

The review node strips any bullet that still fails the grounding check before a
human sees it, so the graph cannot emit an ungrounded bullet whatever the model does.
"""

from __future__ import annotations

import json
from typing import Literal, TypedDict

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.runnables import RunnableConfig
from langgraph.graph import END, START, StateGraph
from langgraph.types import interrupt

from .grounding import bullet_issues, coverage, parse_json_object, split_skills

MAX_DRAFTS = 3

EXTRACT_SYSTEM = (
    "You read job postings. List the concrete skills, tools and technologies the job asks for, "
    "using the posting's own wording, at most 12. Reply with JSON only: {\"skills\": [\"...\"]}"
)

DRAFT_SYSTEM = (
    "You rewrite resume bullets so they target a job. Hard rules: use only facts stated in RESUME; "
    "never claim a skill listed under GAP SKILLS; never introduce a number that is not in RESUME. "
    "Prefer bullets that use TARGET SKILLS. Reply with JSON only: {\"bullets\": [\"...\"]} with 3 to 6 bullets."
)


class TailorState(TypedDict, total=False):
    resume: str
    job: str
    skills: list[str]
    supported: list[str]
    gaps: list[str]
    bullets: list[str]
    issues: list[dict]  # [{"bullet": str, "issues": [str]}] for bullets that failed the check
    first_draft_issue_count: int
    drafts: int
    dropped: list[str]
    feedback: str
    approved: bool
    final: str


def build_graph(llm: BaseChatModel, checkpointer=None):
    """Compile the workflow around any LangChain chat model."""

    def extract(state: TailorState) -> TailorState:
        reply = llm.invoke(
            [SystemMessage(EXTRACT_SYSTEM), HumanMessage(f"JOB DESCRIPTION:\n{state['job']}")]
        )
        skills = list(dict.fromkeys(s.strip() for s in parse_json_object(reply.content).get("skills", []) if s.strip()))
        supported, gaps = split_skills(skills, state["resume"])
        return {"skills": skills, "supported": supported, "gaps": gaps, "drafts": 0, "feedback": ""}

    def draft(state: TailorState) -> TailorState:
        parts = [
            f"RESUME:\n{state['resume']}",
            f"TARGET SKILLS (in resume): {json.dumps(state['supported'])}",
            f"GAP SKILLS (not in resume, never claim): {json.dumps(state['gaps'])}",
        ]
        if state.get("issues"):
            problems = "\n".join(f"- {i['bullet']!r}: {'; '.join(i['issues'])}" for i in state["issues"])
            parts.append(f"PREVIOUS DRAFT PROBLEMS (fix every one):\n{problems}")
        if state.get("feedback"):
            parts.append(f"REVIEWER FEEDBACK: {state['feedback']}")
        reply = llm.invoke([SystemMessage(DRAFT_SYSTEM), HumanMessage("\n\n".join(parts))])
        bullets = [b.strip() for b in parse_json_object(reply.content).get("bullets", []) if b.strip()]
        return {"bullets": bullets, "drafts": state.get("drafts", 0) + 1}

    def check(state: TailorState) -> TailorState:
        issues = []
        for b in state["bullets"]:
            found = bullet_issues(b, state["resume"], state["gaps"])
            if found:
                issues.append({"bullet": b, "issues": found})
        update: TailorState = {"issues": issues}
        if state["drafts"] == 1 and "first_draft_issue_count" not in state:
            update["first_draft_issue_count"] = len(issues)
        return update

    def after_check(state: TailorState) -> Literal["draft", "review"]:
        return "draft" if state["issues"] and state["drafts"] < MAX_DRAFTS else "review"

    def review(state: TailorState, config: RunnableConfig) -> TailorState:
        bad = {i["bullet"] for i in state["issues"]}
        kept = [b for b in state["bullets"] if b not in bad]
        if (config.get("configurable") or {}).get("auto_approve"):
            decision = {"approved": True}
        else:
            decision = interrupt(
                {
                    "bullets": kept,
                    "dropped_as_ungrounded": sorted(bad),
                    "gaps": state["gaps"],
                    "coverage": round(coverage(kept, state["supported"]), 2),
                    "resume_with": {"approved": "bool", "feedback": "str (used when approved is false)"},
                }
            )
        approved = bool(decision.get("approved"))
        return {
            "bullets": kept,
            "dropped": sorted(bad),
            "issues": [],
            "approved": approved,
            "feedback": "" if approved else str(decision.get("feedback", "")),
            # A rejected draft gets a fresh retry budget.
            **({} if approved else {"drafts": 0}),
        }

    def after_review(state: TailorState) -> Literal["finalize", "draft"]:
        return "finalize" if state["approved"] else "draft"

    def finalize(state: TailorState) -> TailorState:
        lines = ["## Tailored bullets", *[f"- {b}" for b in state["bullets"]]]
        if state["gaps"]:
            lines += ["", "## Gaps (the job asks for these; the resume does not show them)", *[f"- {g}" for g in state["gaps"]]]
        return {"final": "\n".join(lines)}

    g = StateGraph(TailorState)
    g.add_node("extract", extract)
    g.add_node("draft", draft)
    g.add_node("check", check)
    g.add_node("review", review)
    g.add_node("finalize", finalize)
    g.add_edge(START, "extract")
    g.add_edge("extract", "draft")
    g.add_edge("draft", "check")
    g.add_conditional_edges("check", after_check)
    g.add_conditional_edges("review", after_review)
    g.add_edge("finalize", END)
    return g.compile(checkpointer=checkpointer)
