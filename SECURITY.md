# Security policy

## Reporting a vulnerability

Please report security issues privately through GitHub: open the repository's **Security** tab and choose **Report a vulnerability**. Do not open a public issue for a vulnerability.

You can expect an acknowledgement within a few days. Fixes land on `main`; there are no maintained release branches.

## What is in scope

- The grounding guard (`grounded_tailor/grounding.py`) letting an ungrounded number or a gap skill through to the final output.
- Anything that sends resume or job text somewhere other than the model endpoint you configured.

## Handling your data

- API keys are read from the environment only. Keep them in `.env`, which is git-ignored, or in your shell.
- Resume and job text go only to the endpoint in `OPENAI_BASE_URL` (or OpenAI's default). Use `--stub` or a local endpoint such as Ollama to keep everything on your machine.
- The example resumes and job postings in `examples/` are fictional.
