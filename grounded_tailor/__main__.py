"""CLI: python -m grounded_tailor --resume examples/resume.md --job examples/job.md [--stub]

Pauses at the human-review interrupt and asks you to approve or send feedback.
"""

from __future__ import annotations

import argparse
import json
import uuid
from pathlib import Path

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from .graph import build_graph
from .models import get_model


def main() -> None:
    ap = argparse.ArgumentParser(prog="grounded_tailor")
    ap.add_argument("--resume", required=True, type=Path)
    ap.add_argument("--job", required=True, type=Path)
    ap.add_argument("--stub", action="store_true", help="offline fake model (no API key)")
    args = ap.parse_args()

    graph = build_graph(get_model(stub=args.stub), checkpointer=InMemorySaver())
    config = {"configurable": {"thread_id": str(uuid.uuid4())}}
    result = graph.invoke(
        {"resume": args.resume.read_text(encoding="utf-8"), "job": args.job.read_text(encoding="utf-8")}, config
    )
    while "__interrupt__" in result:
        payload = result["__interrupt__"][0].value
        print(json.dumps({k: v for k, v in payload.items() if k != "resume_with"}, indent=2))
        answer = input("\nApprove these bullets? [y/N] ").strip().lower()
        decision = {"approved": True} if answer == "y" else {"approved": False, "feedback": input("Feedback: ")}
        result = graph.invoke(Command(resume=decision), config)
    print("\n" + result["final"])


if __name__ == "__main__":
    main()
