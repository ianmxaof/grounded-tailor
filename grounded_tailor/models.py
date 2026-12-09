"""Model selection. Any OpenAI-compatible endpoint works (OpenAI, Ollama, vLLM, LM Studio)."""

from __future__ import annotations

import os

from langchain_core.language_models import BaseChatModel


def get_model(stub: bool = False) -> BaseChatModel:
    if stub:
        from .stub import AdversarialStub

        return AdversarialStub()
    from langchain_openai import ChatOpenAI

    return ChatOpenAI(
        model=os.environ.get("TAILOR_MODEL", "gpt-4o-mini"),
        base_url=os.environ.get("OPENAI_BASE_URL") or None,
        temperature=0,
    )
