# grounded-tailor

A LangGraph agent that rewrites resume bullets to target a job posting, and **blocks invented numbers and claimed gap skills** before anything reaches the output. A deterministic grounding guard checks every draft, a human-review `interrupt()` pauses before anything is final, and an eval suite (local or LangSmith) proves the guarantee holds.

![grounded-tailor architecture: CLI, LangGraph StateGraph, grounding guard, chat model, evals](docs/diagrams/architecture.svg)

## Why

LLMs asked to "tailor" a resume pad it: they claim the job's skills and invent metrics. Prompting against that helps, but a prompt is not a guarantee. Here the guarantee lives in plain code:

- **Numbers:** every number in a bullet must appear in the source resume (`12-person team`, `40%` → rejected).
- **Skills:** the job's skills are split into *supported* (found in the resume) and *gaps*. A bullet that mentions a gap is rejected.
- **Loop, then strip:** rejected drafts go back to the model with the exact problems listed (up to 3 drafts). Anything still ungrounded is removed before the human sees it. Gaps are reported honestly in the output instead of being claimed.

## What it shows

| LangGraph / LangSmith feature | Where |
|---|---|
| `StateGraph` with conditional edges and a retry loop | [`grounded_tailor/graph.py`](grounded_tailor/graph.py) |
| Human-in-the-loop `interrupt()` + `Command(resume=...)` with a checkpointer | `review` node, [`__main__.py`](grounded_tailor/__main__.py) |
| Model-agnostic: any LangChain chat model / OpenAI-compatible endpoint | [`models.py`](grounded_tailor/models.py) |
| Evaluators with the LangSmith `(inputs, outputs)` signature, run locally or via `langsmith.evaluate` | [`evals/run_evals.py`](evals/run_evals.py) |
| An adversarial offline model that hallucinates on purpose, so tests and CI need no API key | [`stub.py`](grounded_tailor/stub.py) |

## Architecture

![The graph: extract, draft, check, review with interrupt, finalize; the guard loops flagged drafts back and a rejected review redrafts](docs/diagrams/graph.svg)

```
START → extract ─→ draft ─→ check ──(issues, retries left)──→ draft
                              └──(clean / out of retries)──→ review ⏸ interrupt()
                                         review ──(approved)──→ finalize → END
                                         review ──(rejected + feedback)──→ draft
```

| Piece | Role |
|---|---|
| `extract` / `draft` | The only model calls: list the job's skills, then write bullets |
| `check` | The deterministic guard from [`grounding.py`](grounded_tailor/grounding.py); no model call |
| `review` | Drops flagged bullets, then pauses on `interrupt()` until you approve or reject |
| Checkpointer | Keeps the paused run so `Command(resume=...)` continues it |

## Quick start

```bash
python -m venv .venv && . .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -e ".[dev]"

# Offline, no API key: the stub model fabricates a bullet on its first draft and the guard catches it
python -m grounded_tailor --resume examples/resume.md --job examples/job.md --stub

# Real model (any OpenAI-compatible endpoint, e.g. Ollama at http://localhost:11434/v1)
export OPENAI_API_KEY=...            # optional: OPENAI_BASE_URL, TAILOR_MODEL
python -m grounded_tailor --resume examples/resume.md --job examples/job.md
```

The CLI pauses at the review interrupt. Approve, or reject with feedback and the graph redrafts.

## Configuration

| Variable | Purpose |
|---|---|
| `OPENAI_API_KEY` | Key for the model endpoint (not needed with `--stub`) |
| `OPENAI_BASE_URL` | Any OpenAI-compatible endpoint, e.g. Ollama at `http://localhost:11434/v1` |
| `TAILOR_MODEL` | Model name (default `gpt-4o-mini`) |
| `LANGSMITH_TRACING`, `LANGSMITH_API_KEY` | Optional: trace runs and run evals in LangSmith |

Copy `.env.example` to `.env` or export the variables; `.env` stays out of git.

## Evals

```bash
pytest -q                              # unit + graph tests (interrupt/resume, rejection loop, retry budget)
python evals/run_evals.py --stub       # offline eval, exits 1 if any final bullet is ungrounded
python evals/run_evals.py --langsmith  # real model + LangSmith experiment (needs LANGSMITH_API_KEY)
```

Offline result (adversarial stub, 4 cases):

| case | grounded | no gap claims | coverage | first-draft issues caught | drafts |
|---|---|---|---|---|---|
| platform-eng | 1 | 1 | 1.00 | 1 | 2 |
| data-eng | 1 | 1 | 1.00 | 1 | 2 |
| sre | 1 | 1 | 1.00 | 1 | 2 |
| frontend | 1 | 1 | 1.00 | 1 | 2 |

With the guard disabled, the same eval scores `grounded = 0` on every case and exits 1, so the green row above is earned, not vacuous. Coverage is 1.00 because the stub reuses resume lines verbatim; with a real model it measures how much of the job's supported skills the rewrite actually uses.

Set `LANGSMITH_TRACING=true` and `LANGSMITH_API_KEY` to trace every node of a CLI run in LangSmith.

## Limits

The guard is lexical. It catches invented numbers and claimed gap skills, which are the common failure; it does not judge paraphrase ("led" vs. "helped"). An LLM-as-judge evaluator would be the next layer, scored against the deterministic one.

All example resumes and jobs are fictional.

## Security

Report vulnerabilities privately, see [`SECURITY.md`](SECURITY.md).

## License

[MIT](LICENSE)
