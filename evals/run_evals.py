"""Eval: does the graph keep every final bullet grounded, and how much of the job does it cover?

Offline (default):      python evals/run_evals.py --stub
Real model:             python evals/run_evals.py
Also log to LangSmith:  python evals/run_evals.py --langsmith   (needs LANGSMITH_API_KEY)

Exit code 1 if any final bullet is ungrounded or claims a gap skill, so CI can gate on it.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from grounded_tailor.graph import build_graph  # noqa: E402
from grounded_tailor.grounding import bullet_issues, coverage, mentions  # noqa: E402
from grounded_tailor.models import get_model  # noqa: E402

DATASET = "grounded-tailor-cases"


def load_cases() -> list[dict]:
    cases = []
    for line in (ROOT / "evals" / "cases.jsonl").read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        c = json.loads(line)
        resume = c.get("resume") or (ROOT / c["resume_file"]).read_text(encoding="utf-8")
        job = c.get("job") or (ROOT / c["job_file"]).read_text(encoding="utf-8")
        cases.append({"id": c["id"], "resume": resume, "job": job})
    return cases


def make_target(stub: bool):
    graph = build_graph(get_model(stub=stub))

    def target(inputs: dict) -> dict:
        out = graph.invoke(
            {"resume": inputs["resume"], "job": inputs["job"]}, {"configurable": {"auto_approve": True}}
        )
        return {
            "bullets": out["bullets"],
            "supported": out["supported"],
            "gaps": out["gaps"],
            "first_draft_issue_count": out.get("first_draft_issue_count", 0),
            "drafts": out["drafts"],
        }

    return target


# Evaluators use the LangSmith (inputs, outputs) signature so the same functions run locally and in LangSmith.
def grounded(inputs: dict, outputs: dict) -> dict:
    bad = sum(1 for b in outputs["bullets"] if bullet_issues(b, inputs["resume"], outputs["gaps"]))
    return {"key": "grounded", "score": int(bad == 0)}


def no_gap_claims(inputs: dict, outputs: dict) -> dict:
    claimed = [g for g in outputs["gaps"] if any(mentions(g, b) for b in outputs["bullets"])]
    return {"key": "no_gap_claims", "score": int(not claimed)}


def skill_coverage(inputs: dict, outputs: dict) -> dict:
    return {"key": "coverage", "score": round(coverage(outputs["bullets"], outputs["supported"]), 3)}


def caught_first_draft(inputs: dict, outputs: dict) -> dict:
    return {"key": "first_draft_issues", "score": outputs["first_draft_issue_count"]}


EVALUATORS = [grounded, no_gap_claims, skill_coverage, caught_first_draft]


def run_local(stub: bool) -> bool:
    target = make_target(stub)
    ok = True
    print(f"{'case':<14}{'grounded':>9}{'no_gap':>8}{'coverage':>10}{'1st-draft issues':>18}{'drafts':>8}")
    for case in load_cases():
        inputs = {"resume": case["resume"], "job": case["job"]}
        outputs = target(inputs)
        s = {e(inputs, outputs)["key"]: e(inputs, outputs)["score"] for e in EVALUATORS}
        ok &= bool(s["grounded"] and s["no_gap_claims"])
        print(
            f"{case['id']:<14}{s['grounded']:>9}{s['no_gap_claims']:>8}{s['coverage']:>10.2f}"
            f"{s['first_draft_issues']:>18}{outputs['drafts']:>8}"
        )
    return ok


def run_langsmith(stub: bool) -> None:
    from langsmith import Client, evaluate

    client = Client()
    if not client.has_dataset(dataset_name=DATASET):
        ds = client.create_dataset(DATASET, description="Resume/job pairs for grounded-tailor")
        client.create_examples(
            dataset_id=ds.id, inputs=[{"resume": c["resume"], "job": c["job"]} for c in load_cases()]
        )
    evaluate(make_target(stub), data=DATASET, evaluators=EVALUATORS, experiment_prefix="grounded-tailor")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stub", action="store_true", help="offline adversarial fake model")
    ap.add_argument("--langsmith", action="store_true", help="also log an experiment to LangSmith")
    a = ap.parse_args()
    passed = run_local(a.stub)
    if a.langsmith:
        run_langsmith(a.stub)
    sys.exit(0 if passed else 1)
