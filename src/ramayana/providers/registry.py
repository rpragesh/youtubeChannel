"""Build providers from settings. Add new vendors here."""

from __future__ import annotations

from ..config import Settings
from .base import LLMProvider, ProviderError


def get_llm(settings: Settings, provider: str | None = None, model: str | None = None) -> LLMProvider:
    provider = provider or settings.llm_provider
    model = model or settings.llm_model
    if provider == "anthropic":
        from .anthropic_llm import AnthropicLLM

        return AnthropicLLM(model=model, effort=settings.llm_effort)
    if provider == "openai_compat":
        from .openai_compat_llm import OpenAICompatLLM

        return OpenAICompatLLM(model=model, base_url=settings.openai_compat_base_url, api_key=settings.openai_compat_api_key)
    if provider == "mock":
        from .mock_llm import MockLLM

        return MockLLM()
    raise ProviderError(f"Unknown LLM provider '{provider}'. Use anthropic, openai_compat or mock.")
