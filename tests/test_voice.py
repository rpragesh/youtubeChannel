from ramayana.audio import wav_info
from ramayana.costs import CostLedger
from ramayana.providers.mock_llm import MockLLM
from ramayana.providers.tts import MockTTS, split_sentences
from ramayana.script.writer import ScriptWriter
from ramayana.voice import apply_pronunciations, narrate


class CountingTTS(MockTTS):
    def __init__(self):
        self.texts = []

    def synthesize(self, *, text, language, out_path):
        self.texts.append(text)
        return super().synthesize(text=text, language=language, out_path=out_path)


def _import_ep1(settings):
    draft = settings.data_dir.parent / "drafts" / "ep001_en.json"
    ScriptWriter(settings, MockLLM()).import_draft(1, "en", draft)


def test_narrate_writes_audio_and_real_timings(settings):
    _import_ep1(settings)
    tts = CountingTTS()
    script, wav = narrate(settings, tts, 1, "en")
    rate, total = wav_info(wav)
    assert rate == 24000
    assert abs(total - script.total_sec) < 0.2
    title = next(s for s in script.segments if s.kind == "title_card")
    assert title.duration_sec == 3.0 and title.audio_file.endswith(".wav")
    for a, b in zip(script.segments, script.segments[1:]):
        assert abs(a.start_sec + a.duration_sec - b.start_sec) < 0.05
    # Pronunciations reach the TTS text only.
    assert any("Vaal-meeki" in t for t in tts.texts)
    assert any("Valmiki" in s.narration for s in script.segments)
    ledger = CostLedger.load(wav.parent / "costs.json", 1, "en")
    assert ledger.by_step()["voice"] == 0


def test_rerun_reuses_unchanged_segments(settings):
    _import_ep1(settings)
    narrate(settings, CountingTTS(), 1, "en")
    tts = CountingTTS()
    narrate(settings, tts, 1, "en")
    assert tts.texts == []
    tts = CountingTTS()
    narrate(settings, tts, 1, "en", force=True)
    assert len(tts.texts) > 15


def test_pronunciation_is_whole_word():
    table = {"Rama": "Raama"}
    assert apply_pronunciations("Rama and Ramayana", table) == "Raama and Ramayana"


def test_split_sentences_handles_hindi_and_long_text():
    assert split_sentences("एक। दो। तीन।") == ["एक।", "दो।", "तीन।"]
    long = "word, " * 100
    assert all(len(p) <= 300 for p in split_sentences(long))
