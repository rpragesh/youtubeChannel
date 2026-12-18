"""Text-to-speech engines behind the TTSProvider interface.

All are free and run locally:
  kokoro        English (Apache 2.0). Best quality for English.
  indic_parler  Hindi (Apache 2.0, AI4Bharat). Natural Hindi, slower.
  mock          Silent audio of the estimated length, for tests and dry runs.
Model weights download from huggingface.co on first use.
"""

from __future__ import annotations

import array
import re
from pathlib import Path

from ..audio import write_float_wav, write_wav
from .base import MediaUsage, ProviderError, TTSProvider

# Split long text into sentence-sized chunks: both models degrade on long input.
_SENTENCE_END = re.compile(r"(?<=[.!?।])\s+")


def split_sentences(text: str, max_chars: int = 300) -> list[str]:
    parts: list[str] = []
    for sent in _SENTENCE_END.split(text.strip()):
        sent = sent.strip()
        while len(sent) > max_chars:  # very long sentence: break at a comma
            cut = sent.rfind(",", 0, max_chars)
            cut = cut if cut > 40 else max_chars
            parts.append(sent[: cut + 1].strip())
            sent = sent[cut + 1 :].strip()
        if sent:
            parts.append(sent)
    return parts


class KokoroTTS(TTSProvider):
    name = "kokoro"
    sample_rate = 24000
    LANG_CODES = {"en": "b", "en-us": "a", "hi": "h"}  # b = British English

    def __init__(self, voice: str = "af_heart", language: str = "en", speed: float = 0.95):
        try:
            from kokoro import KPipeline
        except ImportError as e:
            raise ProviderError('Kokoro is not installed: pip install -e ".[voice]" and brew install espeak-ng') from e
        # Voice prefix decides the accent: a* American, b* British, h* Hindi.
        lang_code = voice[0] if voice[:1] in ("a", "b", "h") else self.LANG_CODES.get(language, "a")
        import os

        import torch

        device = None
        if torch.backends.mps.is_available():  # Apple Silicon GPU
            os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
            device = "mps"
        self.pipeline = KPipeline(lang_code=lang_code, repo_id="hexgrad/Kokoro-82M", device=device)
        self.voice = voice
        self.speed = speed
        self.model = f"Kokoro-82M/{voice}"

    def synthesize(self, *, text: str, language: str, out_path: Path) -> MediaUsage:
        audio: list[float] = []
        pause = [0.0] * int(0.25 * self.sample_rate)  # short breath between sentences
        for chunk in split_sentences(text):
            for result in self.pipeline(chunk, voice=self.voice, speed=self.speed):
                if result.audio is not None:
                    audio.extend(result.audio.cpu().tolist())
            audio.extend(pause)
        write_float_wav(out_path, audio, self.sample_rate)
        return MediaUsage(self.name, self.model, units=len(text), unit_name="characters")


class IndicParlerTTS(TTSProvider):
    name = "indic_parler"
    REPO = "ai4bharat/indic-parler-tts"

    def __init__(self, description: str, seed: int = 7):
        try:
            import torch
            from parler_tts import ParlerTTSForConditionalGeneration
            from transformers import AutoTokenizer
        except ImportError as e:
            raise ProviderError('Indic Parler-TTS is not installed: pip install -e ".[hindi]"') from e
        self.torch = torch
        self.device = "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"
        self.model_obj = ParlerTTSForConditionalGeneration.from_pretrained(self.REPO).to(self.device)
        self.tokenizer = AutoTokenizer.from_pretrained(self.REPO)
        self.desc_tokenizer = AutoTokenizer.from_pretrained(self.model_obj.config.text_encoder._name_or_path)
        self.sample_rate = self.model_obj.config.sampling_rate
        self.description = " ".join(description.split())
        self.seed = seed
        self.model = self.REPO

    def synthesize(self, *, text: str, language: str, out_path: Path) -> MediaUsage:
        t = self.torch
        desc = self.desc_tokenizer(self.description, return_tensors="pt").to(self.device)
        audio: list[float] = []
        for chunk in split_sentences(text, max_chars=200):
            t.manual_seed(self.seed)  # same seed + same speaker description = steadier voice
            prompt = self.tokenizer(chunk, return_tensors="pt").to(self.device)
            gen = self.model_obj.generate(
                input_ids=desc.input_ids,
                attention_mask=desc.attention_mask,
                prompt_input_ids=prompt.input_ids,
                prompt_attention_mask=prompt.attention_mask,
            )
            audio.extend(gen.cpu().numpy().squeeze().tolist())
            audio.extend([0.0] * int(0.25 * self.sample_rate))
        write_float_wav(out_path, audio, self.sample_rate)
        return MediaUsage(self.name, self.model, units=len(text), unit_name="characters")


class MockTTS(TTSProvider):
    """Writes silence of roughly the spoken length. No downloads."""

    name = "mock"
    model = "mock"
    sample_rate = 24000
    WPS = {"en": 2.4, "hi": 2.2}

    def synthesize(self, *, text: str, language: str, out_path: Path) -> MediaUsage:
        seconds = max(0.5, len(text.split()) / self.WPS.get(language, 2.4))
        write_wav(out_path, array.array("h", [0]) * int(seconds * self.sample_rate), self.sample_rate)
        return MediaUsage(self.name, self.model, units=len(text), unit_name="characters")
