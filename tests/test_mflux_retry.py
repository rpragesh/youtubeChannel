"""MfluxZImage: xet is disabled for the subprocess and a failed download is retried once."""

import os
import sys
from pathlib import Path

import pytest

from ramayana.providers import image as image_mod
from ramayana.providers.base import ProviderError


def _provider(monkeypatch):
    monkeypatch.setattr(image_mod.shutil, "which", lambda _: "/usr/bin/mflux-generate-z-image-turbo")
    return image_mod.MfluxZImage()


def _fake(results):
    """Stand-in for _run_live: results is a list of (returncode, output, make_file)."""
    calls = []

    def run(cmd, env, echo=True):
        calls.append(env["HF_HUB_DISABLE_XET"])
        code, out, make = results[min(len(calls) - 1, len(results) - 1)]
        if make:
            Path(cmd[cmd.index("--output") + 1]).write_bytes(b"png")
        return code, out

    return run, calls


def test_retries_download_error_with_xet_disabled(monkeypatch, tmp_path):
    monkeypatch.delenv("HF_HUB_DISABLE_XET", raising=False)
    run, calls = _fake([(1, "RuntimeError: CAS Client Error: error decoding response body", False), (0, "", True)])
    monkeypatch.setattr(image_mod, "_run_live", run)
    _provider(monkeypatch).generate(prompt="p", negative_prompt="", out_path=tmp_path / "a.png", width=64, height=64)
    assert calls == ["1", "1"]


def test_gives_clear_message_after_second_download_failure(monkeypatch, tmp_path):
    run, calls = _fake([(1, "File reconstruction error", False)])
    monkeypatch.setattr(image_mod, "_run_live", run)
    with pytest.raises(ProviderError, match="could not download"):
        _provider(monkeypatch).generate(prompt="p", negative_prompt="", out_path=tmp_path / "a.png", width=64, height=64)
    assert len(calls) == 2


def test_other_errors_are_not_retried(monkeypatch, tmp_path):
    run, calls = _fake([(1, "out of memory", False)])
    monkeypatch.setattr(image_mod, "_run_live", run)
    with pytest.raises(ProviderError, match="mflux failed"):
        _provider(monkeypatch).generate(prompt="p", negative_prompt="", out_path=tmp_path / "a.png", width=64, height=64)
    assert len(calls) == 1


def test_run_live_echoes_and_keeps_output(capfd):
    code, out = image_mod._run_live([sys.executable, "-c", "import sys; print('hi'); sys.stderr.write('err'); sys.exit(3)"], dict(os.environ))
    assert code == 3 and "hi" in out and "err" in out
    assert "hi" in capfd.readouterr().out


def test_user_can_keep_xet(monkeypatch):
    monkeypatch.setenv("HF_HUB_DISABLE_XET", "0")
    assert image_mod._hf_env()["HF_HUB_DISABLE_XET"] == "0"
