import dataclasses

import pytest

from ramayana.config import Settings


@pytest.fixture
def settings(tmp_path, monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "mock")
    s = Settings.from_env()
    return dataclasses.replace(s, output_dir=tmp_path / "output", llm_provider="mock")
