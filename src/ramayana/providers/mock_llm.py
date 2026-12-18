"""Offline provider for tests and dry runs: returns the caller's example."""

from __future__ import annotations

from .base import LLMProvider, LLMUsage, ProviderError, T


class MockLLM(LLMProvider):
    name = "mock"

    def __init__(self, model: str = "mock"):
        self.model = model
        self.calls: list[dict] = []

    def generate_json(self, *, system, prompt, schema: type[T], example=None) -> tuple[T, LLMUsage]:
        self.calls.append({"system": system, "prompt": prompt})
        if example is None:
            raise ProviderError("MockLLM needs an `example` to return")
        usage = LLMUsage(self.name, self.model, input_tokens=len(system + prompt) // 4, output_tokens=0)
        return schema.model_validate(example), usage
