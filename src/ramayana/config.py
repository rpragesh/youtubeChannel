"""Settings loaded from .env and the YAML files in config/."""

from __future__ import annotations

import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml
from dotenv import load_dotenv

# Repo root: src/ramayana/config.py -> parents[2]. Override with RAMAYANA_HOME.
PROJECT_ROOT = Path(os.environ.get("RAMAYANA_HOME", Path(__file__).resolve().parents[2]))

SUPPORTED_LANGUAGES = ("en", "hi")
LANGUAGE_NAMES = {"en": "English", "hi": "Hindi"}

# (provider, voice) per language. For indic_parler the "voice" is a speaker
# description; naming one of its trained speakers (Divya, Rohit...) keeps it steady.
DEFAULT_TTS = {
    "en": ("kokoro", "af_heart"),
    "hi": (
        "indic_parler",
        "Divya speaks with a warm, mature and expressive voice at a slightly slow, storytelling pace. "
        "The recording is very clear and close-up, with no background noise.",
    ),
}


@dataclass(frozen=True)
class Settings:
    llm_provider: str
    llm_model: str
    llm_effort: str
    openai_compat_base_url: str
    openai_compat_api_key: str
    output_dir: Path
    config_dir: Path
    data_dir: Path
    tts_speed: float = 0.95
    image_provider: str = "mflux_zimage"
    image_quantize: str = "4"
    image_steps: int = 8
    image_low_ram: bool = True
    image_extra_args: str = ""

    def tts_provider(self, language: str) -> str:
        return os.getenv(f"TTS_PROVIDER_{language.upper()}", DEFAULT_TTS[language][0])

    def tts_voice(self, language: str) -> str:
        return os.getenv(f"TTS_VOICE_{language.upper()}", DEFAULT_TTS[language][1])

    @classmethod
    def from_env(cls) -> "Settings":
        load_dotenv(PROJECT_ROOT / ".env")
        output = Path(os.getenv("OUTPUT_DIR", "output"))
        if not output.is_absolute():
            output = PROJECT_ROOT / output
        return cls(
            llm_provider=os.getenv("LLM_PROVIDER", "anthropic"),
            llm_model=os.getenv("LLM_MODEL", "claude-opus-5-5"),
            llm_effort=os.getenv("LLM_EFFORT", "high"),
            openai_compat_base_url=os.getenv("OPENAI_COMPAT_BASE_URL", ""),
            openai_compat_api_key=os.getenv("OPENAI_COMPAT_API_KEY", ""),
            output_dir=output,
            config_dir=PROJECT_ROOT / "config",
            data_dir=PROJECT_ROOT / "data",
            tts_speed=float(os.getenv("TTS_SPEED", "0.95")),
            image_provider=os.getenv("IMAGE_PROVIDER", "mflux_zimage"),
            image_quantize=os.getenv("IMAGE_QUANTIZE", "4"),
            image_steps=int(os.getenv("IMAGE_STEPS", "8")),
            image_low_ram=os.getenv("IMAGE_LOW_RAM", "true").lower() in ("1", "true", "yes"),
            image_extra_args=os.getenv("IMAGE_EXTRA_ARGS", ""),
        )

    def episode_dir(self, number: int, language: str) -> Path:
        return self.output_dir / f"ep{number:03d}_{language}"


def load_yaml(path: Path) -> Any:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


@lru_cache
def load_bible(config_dir: Path) -> dict:
    return load_yaml(config_dir / "series_bible.yaml")


@lru_cache
def load_characters(config_dir: Path) -> dict[str, dict]:
    raw = load_yaml(config_dir / "characters.yaml")
    chars: dict[str, dict] = {}
    for tier in ("main", "minor"):
        for cid, info in (raw.get(tier) or {}).items():
            chars[cid] = {**info, "tier": tier}
    return chars


@lru_cache
def load_pricing(config_dir: Path) -> dict:
    return load_yaml(config_dir / "pricing.yaml")
