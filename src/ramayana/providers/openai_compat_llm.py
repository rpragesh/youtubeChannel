"""Any OpenAI-compatible chat endpoint: Gemini (free tier), Groq, Ollama, OpenAI.

Free tiers change often and often use your prompts for training; check the
vendor's terms before relying on one.
"""

from __future__ import annotations

import json
import re

import requests
from pydantic import ValidationError

from .base import LLMProvider, LLMUsage, ProviderError, T


class OpenAICompatLLM(LLMProvider):
    name = "openai_compat"

    def __init__(self, model: str, base_url: str, api_key: str = "", timeout: int = 600):
        if not base_url:
            raise ProviderError("Set OPENAI_COMPAT_BASE_URL in .env")
        self.model = model
        self.url = base_url.rstrip("/") + "/chat/completions"
        self.api_key = api_key
        self.timeout = timeout

    def _call(self, messages: list[dict]) -> tuple[str, dict]:
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        body = {"model": self.model, "messages": messages, "response_format": {"type": "json_object"}}
        r = requests.post(self.url, headers=headers, json=body, timeout=self.timeout)
        if r.status_code >= 400:
            raise ProviderError(f"{self.url} returned {r.status_code}: {r.text[:500]}")
        data = r.json()
        return data["choices"][0]["message"]["content"] or "", data.get("usage") or {}

    def generate_json(self, *, system, prompt, schema: type[T], example=None) -> tuple[T, LLMUsage]:
        schema_json = json.dumps(schema.model_json_schema(), ensure_ascii=False)
        messages = [
            {"role": "system", "content": system + "\n\nReply with ONE JSON object matching this JSON Schema, and nothing else:\n" + schema_json},
            {"role": "user", "content": prompt},
        ]
        usage = LLMUsage(provider=self.name, model=self.model)
        last_err = ""
        for _ in range(2):  # one repair attempt
            text, u = self._call(messages)
            usage.input_tokens += int(u.get("prompt_tokens", 0))
            usage.output_tokens += int(u.get("completion_tokens", 0))
            try:
                return schema.model_validate_json(_extract_json(text)), usage
            except (ValidationError, ValueError) as e:
                last_err = str(e)[:2000]
                messages += [
                    {"role": "assistant", "content": text},
                    {"role": "user", "content": f"That JSON was invalid: {last_err}\nReturn the corrected JSON object only."},
                ]
        raise ProviderError(f"Model did not return valid JSON after a repair attempt: {last_err}")


def _extract_json(text: str) -> str:
    text = text.strip()
    m = re.search(r"```(?:json)?\s*(.*?)```", text, re.S)
    if m:
        text = m.group(1).strip()
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end == -1:
        raise ValueError("no JSON object found")
    return text[start : end + 1]
