"""Image engines behind the ImageProvider interface.

  mflux_zimage  Z-Image Turbo via mflux (Apple Silicon, free, Apache 2.0).
                Install once: brew install uv && uv tool install mflux
  mock          Flat-colour placeholder PNGs, for tests and dry runs.
"""

from __future__ import annotations

import hashlib
import os
import shutil
import struct
import subprocess
import sys
import zlib
from pathlib import Path

from .base import ImageProvider, MediaUsage, ProviderError

# Signs that the Hugging Face model download (not the image itself) failed.
_DOWNLOAD_ERRORS = (
    "CAS Client Error", "File reconstruction error", "error decoding response body",
    "ConnectionError", "ConnectTimeout", "ReadTimeout", "IncompleteRead",
    "Connection reset", "HTTPSConnectionPool", "LocalEntryNotFoundError",
)


def _hf_env() -> dict:
    """Environment for the mflux subprocess.

    hf_xet (Hugging Face's newer chunked downloader) sometimes fails on large
    model files with "CAS Client Error ... error decoding response body".
    The classic HTTP downloader is slower to start but reliable, so we use it
    unless the user set HF_HUB_DISABLE_XET themselves (e.g. to 0 in .env).
    """
    env = dict(os.environ)
    env.setdefault("HF_HUB_DISABLE_XET", "1")
    return env


def _is_download_error(text: str) -> bool:
    return any(sig in text for sig in _DOWNLOAD_ERRORS)


def _run_live(cmd: list[str], env: dict, echo: bool = True) -> tuple[int, str]:
    """Run a command, showing its output live (download and step progress
    bars) while also keeping it, so errors can be reported afterwards."""
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=env)
    chunks: list[bytes] = []
    assert proc.stdout is not None
    while True:
        chunk = proc.stdout.read1(4096) if hasattr(proc.stdout, "read1") else proc.stdout.read(4096)
        if not chunk:
            break
        chunks.append(chunk)
        if echo:
            sys.stdout.buffer.write(chunk)
            sys.stdout.buffer.flush()
    proc.wait()
    return proc.returncode, b"".join(chunks).decode("utf-8", "replace")


class MfluxZImage(ImageProvider):
    name = "mflux_zimage"
    model = "z-image-turbo"
    command = "mflux-generate-z-image-turbo"

    retries = 1  # extra attempts after a failed model download
    show_progress = True  # print mflux's own progress (first-run download, steps)

    def __init__(self, quantize: str = "4", steps: int = 8, low_ram: bool = False, extra_args: str = ""):
        exe = shutil.which(self.command)
        if not exe:
            raise ProviderError(
                f"'{self.command}' not found. Install mflux once with:\n"
                "  brew install uv && uv tool install mflux\n"
                "then open a new Terminal window."
            )
        self.exe = exe
        self.quantize = str(quantize)
        self.steps = steps
        self.low_ram = low_ram
        self.extra_args = extra_args.split()

    def generate(self, *, prompt, negative_prompt, out_path: Path, width: int, height: int, seed: int = 0) -> MediaUsage:
        # Z-Image Turbo ignores negative prompts (no CFG); the style prompt already says "no text".
        out_path.parent.mkdir(parents=True, exist_ok=True)
        cmd = [
            self.exe, "--prompt", prompt, "--width", str(width), "--height", str(height),
            "--seed", str(seed), "--steps", str(self.steps), "-q", self.quantize, "--output", str(out_path),
        ]
        if self.low_ram:
            cmd.append("--low-ram")
        cmd += self.extra_args
        for attempt in range(self.retries + 1):
            returncode, output = _run_live(cmd, _hf_env(), echo=self.show_progress)
            if returncode == 0 and out_path.exists():
                break
            tail = "\n".join(output.strip().splitlines()[-8:])
            if not _is_download_error(output):
                raise ProviderError(f"mflux failed for {out_path.name}:\n{tail}")
            if attempt < self.retries:
                print("    model download was interrupted; retrying once (finished parts are kept) ...", flush=True)
                continue
            raise ProviderError(
                f"mflux could not download the Z-Image model from Hugging Face for {out_path.name}.\n"
                "This is a network/download problem, not a problem with your setup.\n"
                "Check your internet connection and run the same command again: the parts\n"
                "already downloaded are kept, so it picks up where it stopped.\n"
                f"Last error:\n{tail}"
            )
        return MediaUsage(self.name, self.model, units=1, unit_name="images")


class MockImage(ImageProvider):
    name = "mock"
    model = "mock"

    def generate(self, *, prompt, negative_prompt, out_path: Path, width: int, height: int, seed: int = 0) -> MediaUsage:
        h = hashlib.sha1(f"{prompt}{seed}".encode()).digest()
        write_png(out_path, width, height, (h[0], h[1], h[2]))
        return MediaUsage(self.name, self.model, units=1, unit_name="images")


def write_png(path: Path, width: int, height: int, rgb: tuple[int, int, int]) -> None:
    """Minimal solid-colour PNG writer (stdlib only)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    row = b"\x00" + bytes(rgb) * width
    raw = zlib.compress(row * height, 9)

    def chunk(tag: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    path.write_bytes(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", raw) + chunk(b"IEND", b""))
