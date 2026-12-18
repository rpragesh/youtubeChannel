import json

import pytest

from ramayana.providers import ProviderError
from ramayana.providers import openai_compat_llm as oc
from ramayana.script.models import ScriptDraft
from ramayana.script.writer import ScriptWriter, mock_draft
from ramayana.providers.mock_llm import MockLLM


class FakeResp:
    def __init__(self, content):
        self.status_code = 200
        self._content = content

    def json(self):
        return {"choices": [{"message": {"content": self._content}}], "usage": {"prompt_tokens": 100, "completion_tokens": 50}}


def test_openai_compat_repairs_bad_json(settings, monkeypatch):
    ep = ScriptWriter(settings, MockLLM()).episodes[0]
    good = json.dumps(mock_draft(ep, "en", 8))
    replies = iter(["not json at all", "```json\n" + good + "\n```"])
    monkeypatch.setattr(oc.requests, "post", lambda *a, **k: FakeResp(next(replies)))
    llm = oc.OpenAICompatLLM(model="m", base_url="http://x/v1")
    draft, usage = llm.generate_json(system="s", prompt="p", schema=ScriptDraft)
    assert len(draft.scenes) == 16
    assert usage.input_tokens == 200 and usage.output_tokens == 100


def test_openai_compat_gives_up_after_one_repair(monkeypatch):
    monkeypatch.setattr(oc.requests, "post", lambda *a, **k: FakeResp("{}"))
    llm = oc.OpenAICompatLLM(model="m", base_url="http://x/v1")
    with pytest.raises(ProviderError):
        llm.generate_json(system="s", prompt="p", schema=ScriptDraft)
