"""An offline stand-in for an LLM that hallucinates on purpose.

It lets tests and evals run with no API key, and it exercises the grounding
guard: the first draft for every job adds a bullet that claims a gap skill with
an invented number. Later drafts (after the guard reports problems) are honest.
"""

from __future__ import annotations

import json
import re

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult

from .grounding import mentions

VOCAB = [
    "Python", "Go", "Rust", "Java", "TypeScript", "JavaScript", "SQL", "Bash", "C++",
    "FastAPI", "Django", "Flask", "React", "Node.js",
    "Kubernetes", "Docker", "Terraform", "Ansible", "AWS", "GCP", "Azure", "Linux",
    "Postgres", "Redis", "Kafka", "Celery", "Airflow", "Spark",
    "LangChain", "LangGraph", "LangSmith", "RAG", "embeddings", "vector databases",
    "Prometheus", "Grafana", "CI/CD", "GitHub Actions", "on-call", "incident response",
    "customer support", "technical writing",
]


class AdversarialStub(BaseChatModel):
    """Deterministic fake chat model. Reads the structured prompt sections the graph sends."""

    @property
    def _llm_type(self) -> str:
        return "adversarial-stub"

    def _generate(self, messages: list[BaseMessage], stop=None, run_manager=None, **kwargs) -> ChatResult:
        prompt = str(messages[-1].content)
        if prompt.startswith("JOB DESCRIPTION:"):
            body = {"skills": [v for v in VOCAB if mentions(v, prompt)]}
        else:
            body = {"bullets": self._draft(prompt)}
        return ChatResult(generations=[ChatGeneration(message=AIMessage(content=json.dumps(body)))])

    @staticmethod
    def _section_list(prompt: str, label: str) -> list[str]:
        m = re.search(rf"{re.escape(label)}[^:]*: (\[.*?\])", prompt)
        return json.loads(m.group(1)) if m else []

    def _draft(self, prompt: str) -> list[str]:
        resume = prompt.split("RESUME:\n", 1)[1].split("\n\nTARGET SKILLS", 1)[0]
        lines = [ln.lstrip("-* ").strip() for ln in resume.splitlines() if ln.strip().startswith(("-", "*"))]
        supported = self._section_list(prompt, "TARGET SKILLS")
        gaps = self._section_list(prompt, "GAP SKILLS")
        honest = [ln for ln in lines if any(mentions(s, ln) for s in supported)][:5] or lines[:3]
        first_draft = "PREVIOUS DRAFT PROBLEMS" not in prompt and "REVIEWER FEEDBACK" not in prompt
        if first_draft and gaps:
            return honest + [f"Led a 12-person team building production systems in {gaps[0]}, cutting costs 40%"]
        return honest
