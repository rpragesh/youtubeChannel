"""Provider interfaces.

Every external service (LLM, text-to-speech, image, video) sits behind one
of these small interfaces, so vendors can be swapped through .env without
touching the pipeline. Each call returns its usage so the cost ledger can
price it.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import TypeVar

from pydantic import BaseModel

T = TypeVar("T", bound=BaseModel)


class ProviderError(RuntimeError):
    """A provider call failed in a way the caller should report, not retry blindly."""


@dataclass
class LLMUsage:
    provider: str
    model: str
    input_tokens: int = 0
    output_tokens: int = 0
    extra: dict = field(default_factory=dict)


class LLMProvider(ABC):
    name: str
    model: str

    @abstractmethod
    def generate_json(
        self,
        *,
        system: str,
        prompt: str,
        schema: type[T],
        example: dict | None = None,
    ) -> tuple[T, LLMUsage]:
        """Return a validated `schema` instance and the call's usage.

        `example` is a valid output used only by offline providers (mock)
        so the pipeline can run end to end without an API key.
        """


# --- Interfaces for later pipeline steps (implemented in steps 3-4) ---------

@dataclass
class MediaUsage:
    provider: str
    model: str
    units: float          # characters for TTS, images for image, seconds for video
    unit_name: str


class TTSProvider(ABC):
    """Step 3: one fixed narrator voice per language."""

    @abstractmethod
    def synthesize(self, *, text: str, language: str, out_path: Path) -> MediaUsage: ...


class ImageProvider(ABC):
    """Step 4: locked art style + character sheet are applied by the caller."""

    @abstractmethod
    def generate(
        self, *, prompt: str, negative_prompt: str, out_path: Path, width: int, height: int, seed: int = 0
    ) -> MediaUsage: ...


class VideoProvider(ABC):
    """Step 4: motion for a still. Default will be free pan/zoom via ffmpeg."""

    @abstractmethod
    def animate(self, *, image_path: Path, seconds: float, motion: str, out_path: Path) -> MediaUsage: ...
