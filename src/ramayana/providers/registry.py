"""Build providers from settings. Add new vendors here."""

from __future__ import annotations

from ..config import Settings
from .base import ImageProvider, LLMProvider, ProviderError, TTSProvider


def get_llm(settings: Settings, provider: str | None = None, model: str | None = None) -> LLMProvider:
    provider = provider or settings.llm_provider
    model = model or settings.llm_model
    if provider == "anthropic":
        from .anthropic_llm import AnthropicLLM

        return AnthropicLLM(model=model, effort=settings.llm_effort)
    if provider == "openai_compat":
        from .openai_compat_llm import OpenAICompatLLM

        return OpenAICompatLLM(model=model, base_url=settings.openai_compat_base_url, api_key=settings.openai_compat_api_key)
    if provider == "mock":
        from .mock_llm import MockLLM

        return MockLLM()
    raise ProviderError(f"Unknown LLM provider '{provider}'. Use anthropic, openai_compat or mock.")


def get_tts(settings: Settings, language: str, provider: str | None = None, voice: str | None = None) -> TTSProvider:
    """One fixed narrator per language, chosen in .env (TTS_PROVIDER_EN / TTS_VOICE_EN etc.)."""
    from .tts import IndicParlerTTS, KokoroTTS, MockTTS

    provider = provider or settings.tts_provider(language)
    if provider == "kokoro":
        return KokoroTTS(voice=voice or settings.tts_voice(language), language=language, speed=settings.tts_speed)
    if provider == "indic_parler":
        return IndicParlerTTS(description=voice or settings.tts_voice(language))
    if provider == "mock":
        return MockTTS()
    raise ProviderError(f"Unknown TTS provider '{provider}'. Use kokoro, indic_parler or mock.")


def get_image(settings: Settings, provider: str | None = None) -> ImageProvider:
    from .image import MfluxZImage, MockImage

    provider = provider or settings.image_provider
    if provider == "mflux_zimage":
        return MfluxZImage(quantize=settings.image_quantize, steps=settings.image_steps,
                           low_ram=settings.image_low_ram, extra_args=settings.image_extra_args)
    if provider == "mock":
        return MockImage()
    raise ProviderError(f"Unknown image provider '{provider}'. Use mflux_zimage or mock.")
