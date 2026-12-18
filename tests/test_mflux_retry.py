"""MfluxZImage: xet is disabled for the subprocess and a failed download is retried once."""

import subprocess
import types

import pytest

from ramayana.providers import image as image_mod
from ramayana.providers.base import ProviderError


def _provider(monkeypatch):
    monkeypatch.setattr(image_mod.shutil, "which", lambda _: "/usr/bin/mflux-generate-z-image-turbo")
    return image_mod.MfluxZImage()


def test_retries_download_error_with_xet_disabled(monkeypatch, tmp_path):
    monkeypatch.delenv("HF_HUB_DISABLE_XET", raising=False)
    calls = []

    def fake_run(cmd, **kw):
        calls.append(kw["env"]["HF_HUB_DISABLE_XET"])
        if len(calls) == 1:
            return types.SimpleNamespace(returncode=1, stdout="", stderr="RuntimeError: CAS Client Error: error decoding response body")
        (tmp_path / "a.png").write_bytes(b"png")
        return types.SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(subprocess, "run", fake_run)
    _provider(monkeypatch).generate(prompt="p", negative_prompt="", out_path=tmp_path / "a.png", width=64, height=64)
    assert calls == ["1", "1"]


def test_gives_clear_message_after_second_download_failure(monkeypatch, tmp_path):
    fail = types.SimpleNamespace(returncode=1, stdout="", stderr="File reconstruction error")
    monkeypatch.setattr(subprocess, "run", lambda cmd, **kw: fail)
    with pytest.raises(ProviderError, match="could not download"):
        _provider(monkeypatch).generate(prompt="p", negative_prompt="", out_path=tmp_path / "a.png", width=64, height=64)


def test_other_errors_are_not_retried(monkeypatch, tmp_path):
    calls = []

    def fake_run(cmd, **kw):
        calls.append(1)
        return types.SimpleNamespace(returncode=1, stdout="", stderr="out of memory")

    monkeypatch.setattr(subprocess, "run", fake_run)
    with pytest.raises(ProviderError, match="mflux failed"):
        _provider(monkeypatch).generate(prompt="p", negative_prompt="", out_path=tmp_path / "a.png", width=64, height=64)
    assert calls == [1]


def test_user_can_keep_xet(monkeypatch):
    monkeypatch.setenv("HF_HUB_DISABLE_XET", "0")
    assert image_mod._hf_env()["HF_HUB_DISABLE_XET"] == "0"
