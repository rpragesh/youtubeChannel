import json

import pytest

from ramayana.costs import CostLedger
from ramayana.providers.mock_llm import MockLLM
from ramayana.script.models import ScriptDraft
from ramayana.script.writer import ScriptWriter, mock_draft


@pytest.mark.parametrize("lang", ["en", "hi"])
def test_writes_script_and_costs(settings, lang):
    llm = MockLLM()
    script, path = ScriptWriter(settings, llm).write(10, lang)
    assert path.exists() and (path.parent / "costs.json").exists()
    data = json.loads(path.read_text(encoding="utf-8"))
    kinds = [s["kind"] for s in data["segments"]]
    # Cold open first, then the fixed intro and title card; lesson and outro last.
    assert kinds[:3] == ["hook", "intro", "title_card"]
    assert kinds[-2:] == ["lesson", "outro"]
    assert 360 <= script.total_sec <= 600
    assert len(script.shorts) == 2
    # Times are continuous.
    for a, b in zip(script.segments, script.segments[1:]):
        assert abs(a.start_sec + a.duration_sec - b.start_sec) < 0.05
    # Locked style and character looks are appended to every image prompt.
    seg = script.segments[0]
    assert "Indian miniature painting" in seg.full_image_prompt
    assert "Rama:" in seg.full_image_prompt
    assert "diya" in seg.full_image_prompt
    # Fixed signature line is in the requested language.
    intro = script.segments[1].narration
    assert ("रामायण" in intro) if lang == "hi" else ("Ramayana" in intro)
    ledger = CostLedger.load(path.parent / "costs.json", 10, lang)
    assert ledger.entries[0].step == "script"
    # Episode/neighbour context reached the prompt.
    assert "Shiva's bow" in llm.calls[0]["prompt"] or "bow" in llm.calls[0]["prompt"]
    assert "Four Weddings" in llm.calls[0]["prompt"]


def test_too_short_draft_triggers_one_revision(settings):
    class ShortThenOk(MockLLM):
        def generate_json(self, *, system, prompt, schema, example=None):
            if not self.calls:
                bad = dict(example)
                bad["scenes"] = example["scenes"][:3]
                example = bad
            return super().generate_json(system=system, prompt=prompt, schema=schema, example=example)

    llm = ShortThenOk()
    script, _ = ScriptWriter(settings, llm).write(5, "en")
    assert len(llm.calls) == 2
    assert "Revise it" in llm.calls[1]["prompt"]
    assert 360 <= script.total_sec <= 600


def test_flags_unknown_characters_and_bad_shorts(settings):
    w = ScriptWriter(settings, MockLLM())
    ep = w.episodes[0]
    d = mock_draft(ep, "en", 8)
    d["scenes"][3]["characters"] = ["not_a_character"]
    d["shorts"] = [{"kind": "hook", "scene_numbers": [99], "why": "x"}]
    script = w.assemble(ep, "en", ScriptDraft.model_validate(d))
    text = " ".join(script.review_flags)
    assert "not_a_character" in text
    assert "missing scenes" in text


def test_cost_ledger_prices_claude(settings):
    from ramayana.config import load_pricing
    from ramayana.costs import llm_cost

    usd, note = llm_cost(load_pricing(settings.config_dir), "anthropic", "claude-opus-5-5", 10_000, 8_000)
    assert usd == pytest.approx(0.04 + 0.16)
    assert note == ""
    usd, note = llm_cost(load_pricing(settings.config_dir), "anthropic", "unknown-model", 1, 1)
    assert usd == 0 and "no price" in note


def test_import_hand_written_draft(settings):
    w = ScriptWriter(settings, MockLLM())
    draft = settings.data_dir.parent / "drafts" / "ep001_en.json"
    script, path = w.import_draft(1, "en", draft, author="test")
    assert 360 <= script.total_sec <= 600
    assert script.review_flags == []
    assert len(script.shorts) == 3
    ledger = CostLedger.load(path.parent / "costs.json", 1, "en")
    assert ledger.total_usd == 0 and ledger.entries[0].provider == "manual"


def test_build_prompts_for_free_path(settings):
    system, user = ScriptWriter(settings, MockLLM()).build_prompts(1, "hi")
    assert "series bible" in system and "Hindi" in user and "Ratnakara" in user
