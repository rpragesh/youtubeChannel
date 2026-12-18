import json
import shutil
import subprocess

import pytest

from ramayana.captions import Word, align_words, group_phrases, make_captions
from ramayana.providers.image import MockImage
from ramayana.providers.mock_llm import MockLLM
from ramayana.providers.tts import MockTTS
from ramayana.script.writer import ScriptWriter
from ramayana.voice import narrate


def test_align_uses_whisper_times_and_fills_gaps():
    script = "Valmiki saw the krauncha birds.".split()
    heard = [("Valmeeki", 0.0, 0.5), ("saw", 0.6, 0.8), ("the", 0.8, 0.9), ("crouncha", 0.9, 1.4), ("birds.", 1.5, 2.0)]
    words = align_words(script, heard, 2.2)
    assert [w.text for w in words] == script          # script spelling wins
    assert words[1].start == 0.6 and words[4].end == 2.0
    assert 0.9 <= words[3].start < words[3].end <= 1.5  # misheard word interpolated between neighbours


def test_phrases_are_short_and_balanced():
    words = [Word(w, i * 0.3, i * 0.3 + 0.25) for i, w in enumerate(
        "And the sage who saw it spoke words that the world would repeat for thousands of years.".split())]
    phrases = group_phrases(words)
    assert all(len(p.text) <= 42 for p in phrases)
    assert min(len(p.text.split()) for p in phrases) >= 3   # no orphan "of years."


@pytest.fixture
def ep1(settings):
    draft = settings.data_dir.parent / "drafts" / "ep001_en.json"
    ScriptWriter(settings, MockLLM()).import_draft(1, "en", draft)
    narrate(settings, MockTTS(), 1, "en")
    return settings


def test_captions_file_has_cards_and_no_captions_during_lesson(ep1):
    ass = make_captions(ep1, 1, "en", aligner=None, progress=lambda *_: None).read_text()
    assert "Episode 1" in ass and "The Question That Began an Epic" in ass
    assert "The Katha Vachak" in ass and "Next: The King Without an Heir" in ass
    data = json.loads((ep1.episode_dir(1, "en") / "captions.json").read_text())
    assert data["words"][0]["text"] == "A" and data["phrases"]


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="ffmpeg not installed")
def test_assemble_final_video(ep1, tmp_path):
    from ramayana.assemble import assemble
    from ramayana.visuals import make_clips, make_images

    script = make_images(ep1, MockImage(), 1, "en", progress=lambda *_: None)
    script.segments = script.segments[:4]
    script.total_sec = round(sum(s.duration_sec for s in script.segments), 1)
    (ep1.episode_dir(1, "en") / "script.json").write_text(script.model_dump_json())
    make_captions(ep1, 1, "en", aligner=None, progress=lambda *_: None)
    make_clips(ep1, 1, "en", size=(320, 180), fps=10, progress=lambda *_: None)
    music = tmp_path / "tone.wav"
    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-f", "lavfi", "-i", "sine=f=220:d=5", str(music)], check=True)
    out = assemble(ep1, 1, "en", music=str(music), progress=lambda *_: None)
    probe = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "json", str(out)],
                           capture_output=True, text=True)
    assert abs(float(json.loads(probe.stdout)["format"]["duration"]) - script.total_sec) < 0.5
    assert "Music: tone.wav" in (out.parent / "credits.txt").read_text()
