import json
import shutil
import subprocess

import pytest

from ramayana.providers.image import MockImage
from ramayana.providers.mock_llm import MockLLM
from ramayana.providers.tts import MockTTS
from ramayana.script.writer import ScriptWriter
from ramayana.visuals import make_clips, make_images, make_preview, zoompan_filter
from ramayana.voice import narrate


class CountingImage(MockImage):
    def __init__(self):
        self.calls = []

    def generate(self, **kw):
        self.calls.append(kw)
        return super().generate(**kw)


@pytest.fixture
def ep1(settings):
    draft = settings.data_dir.parent / "drafts" / "ep001_en.json"
    ScriptWriter(settings, MockLLM()).import_draft(1, "en", draft)
    narrate(settings, MockTTS(), 1, "en")
    return settings


def test_images_share_identical_prompts_and_cache(ep1):
    img = CountingImage()
    script = make_images(ep1, img, 1, "en", progress=lambda *_: None)
    # intro + title card share one image
    intro = next(s for s in script.segments if s.kind == "intro")
    title = next(s for s in script.segments if s.kind == "title_card")
    assert intro.image_file == title.image_file
    assert len(img.calls) == len({s.image_file for s in script.segments}) < len(script.segments)
    assert all(c["width"] == 1280 and c["height"] == 720 for c in img.calls)
    # second run: nothing regenerated
    img2 = CountingImage()
    make_images(ep1, img2, 1, "en", progress=lambda *_: None)
    assert img2.calls == []
    # redo one segment: new seed, one call
    before = script.segments[5].image_seed
    img3 = CountingImage()
    s3 = make_images(ep1, img3, 1, "en", redo={5}, progress=lambda *_: None)
    assert len(img3.calls) == 1 and s3.segments[5].image_seed != before


def test_zoompan_filter_moves():
    for cam in ["slow_zoom_in", "slow_zoom_out", "pan_left", "pan_right", "pan_up", "pan_down", "static"]:
        f = zoompan_filter(cam, 90)
        assert "zoompan=" in f and "d=90" in f and "s=1920x1080" in f


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="ffmpeg not installed")
def test_clips_and_preview_match_narration(ep1):
    script = make_images(ep1, MockImage(), 1, "en", progress=lambda *_: None)
    # Keep the test fast: only the first 4 segments, tiny frames.
    script.segments = script.segments[:4]
    path = ep1.episode_dir(1, "en") / "script.json"
    path.write_text(script.model_dump_json())
    make_clips(ep1, 1, "en", size=(320, 180), fps=10, progress=lambda *_: None)
    out = make_preview(ep1, 1, "en")
    probe = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "json", str(out)],
                           capture_output=True, text=True)
    dur = float(json.loads(probe.stdout)["format"]["duration"])
    expected = sum(s.duration_sec for s in script.segments)
    assert abs(dur - expected) < 0.5
