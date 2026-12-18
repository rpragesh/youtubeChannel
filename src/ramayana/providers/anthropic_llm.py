"""Claude via the official Anthropic SDK, with structured (Pydantic) output."""

from __future__ import annotations

from .base import LLMProvider, LLMUsage, ProviderError, T


class AnthropicLLM(LLMProvider):
    name = "anthropic"

    def __init__(self, model: str, effort: str = "high"):
        try:
            import anthropic
        except ImportError as e:  # pragma: no cover
            raise ProviderError("pip install anthropic") from e
        self._anthropic = anthropic
        # Reads ANTHROPIC_API_KEY, or an `ant auth login` profile.
        self.client = anthropic.Anthropic()
        self.model = model
        self.effort = effort

    def generate_json(self, *, system, prompt, schema: type[T], example=None) -> tuple[T, LLMUsage]:
        a = self._anthropic
        try:
            # Streaming avoids HTTP timeouts on long scripts. `fallbacks`
            # re-runs a request on another model server-side if the safety
            # classifier declines (battle scenes can occasionally trip it).
            with self.client.beta.messages.stream(
                model=self.model,
                max_tokens=64000,
                system=system,
                messages=[{"role": "user", "content": prompt}],
                output_format=schema,
                output_config={"effort": self.effort},
                betas=["server-side-fallback-2026-07-01"],
                fallbacks="default",
            ) as stream:
                message = stream.get_final_message()
        except a.AuthenticationError as e:
            raise ProviderError("Claude API key missing or invalid (set ANTHROPIC_API_KEY or run `ant auth login`)") from e
        except a.RateLimitError as e:
            raise ProviderError(f"Rate limited by Claude API: {e}") from e
        except a.APIStatusError as e:
            raise ProviderError(f"Claude API error {e.status_code}: {e.message}") from e
        except a.APIConnectionError as e:
            raise ProviderError(f"Could not reach the Claude API: {e}") from e

        usage = LLMUsage(
            provider=self.name,
            model=self.model,
            input_tokens=message.usage.input_tokens,
            output_tokens=message.usage.output_tokens,
        )
        if message.stop_reason == "refusal":
            raise ProviderError("Claude declined this request (refusal). Rephrase the episode beat and retry.")
        if message.stop_reason == "max_tokens":
            raise ProviderError("Output hit max_tokens before the script was complete.")
        parsed = getattr(message, "parsed_output", None)
        if parsed is None:
            for block in message.content:
                if getattr(block, "type", None) == "text" and getattr(block, "parsed_output", None) is not None:
                    parsed = block.parsed_output
        if parsed is None:
            raise ProviderError("Claude returned no parseable JSON.")
        return parsed, usage
