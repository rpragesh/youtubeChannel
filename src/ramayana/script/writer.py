"""Pipeline step 2: write one episode as a scene-by-scene script.json."""

from __future__ import annotations

import json
from pathlib import Path

from ..config import Settings, load_bible, load_characters, load_pricing
from ..costs import CostEntry, CostLedger, llm_cost
from ..planner.episodes import Episode, get_episode, load_episodes
from ..providers.base import LLMProvider, LLMUsage
from .models import EpisodeScript, ScriptDraft, Segment, Short
from .prompt import WORDS_PER_SECOND, revision_prompt, system_prompt, user_prompt

MIN_SEC, MAX_SEC = 6 * 60, 10 * 60
SCENE_PAUSE_SEC = 0.8        # breath between scenes
MIN_SEGMENT_SEC = 3.0


def spoken_seconds(text: str, language: str) -> float:
    return len(text.split()) / WORDS_PER_SECOND[language]


class ScriptWriter:
    def __init__(self, settings: Settings, llm: LLMProvider):
        self.s = settings
        self.llm = llm
        self.bible = load_bible(settings.config_dir)
        self.characters = load_characters(settings.config_dir)
        self.pricing = load_pricing(settings.config_dir)
        self.episodes = load_episodes(settings.data_dir)

    # ------------------------------------------------------------------ API
    def write(self, number: int, language: str = "en", target_minutes: float | None = None) -> tuple[EpisodeScript, Path]:
        if language not in WORDS_PER_SECOND:
            raise ValueError(f"Unsupported language '{language}'. Use: {', '.join(WORDS_PER_SECOND)}")
        target_minutes = target_minutes or self.bible["structure"]["target_minutes"]
        ep = get_episode(self.episodes, number)
        prev_ep = next((e for e in self.episodes if e.number == number - 1), None)
        next_ep = next((e for e in self.episodes if e.number == number + 1), None)

        out_dir = self.s.episode_dir(number, language)
        ledger_path = out_dir / "costs.json"
        ledger = CostLedger.load(ledger_path, number, language)

        system = system_prompt(self.bible)
        prompt = user_prompt(ep, language, self.characters, prev_ep, next_ep, target_minutes)
        example = mock_draft(ep, language, target_minutes)

        draft, usage = self.llm.generate_json(system=system, prompt=prompt, schema=ScriptDraft, example=example)
        self._record(ledger, usage, "first draft")
        script = self.assemble(ep, language, draft)

        if not MIN_SEC <= script.total_sec <= MAX_SEC:
            fix = prompt + "\n\n" + revision_prompt(draft.model_dump_json(), script.total_sec, language, target_minutes)
            draft, usage = self.llm.generate_json(system=system, prompt=fix, schema=ScriptDraft, example=example)
            self._record(ledger, usage, "length revision")
            script = self.assemble(ep, language, draft)

        script.generated_by = {
            "provider": self.llm.name,
            "model": self.llm.model,
            "cost_usd_so_far": ledger.total_usd,
        }
        out_dir.mkdir(parents=True, exist_ok=True)
        path = out_dir / "script.json"
        path.write_text(script.model_dump_json(indent=2), encoding="utf-8")
        ledger.save(ledger_path)
        return script, path

    # --------------------------------------------------- free / manual path
    def build_prompts(self, number: int, language: str = "en", target_minutes: float | None = None) -> tuple[str, str]:
        """The exact system and user prompts the API path would send.

        Paste them into any chat assistant (free) and save its JSON reply as
        drafts/epNNN_xx.json, then run `ramayana import`.
        """
        target_minutes = target_minutes or self.bible["structure"]["target_minutes"]
        ep = get_episode(self.episodes, number)
        prev_ep = next((e for e in self.episodes if e.number == number - 1), None)
        next_ep = next((e for e in self.episodes if e.number == number + 1), None)
        return system_prompt(self.bible), user_prompt(ep, language, self.characters, prev_ep, next_ep, target_minutes)

    def import_draft(self, number: int, language: str, draft_path: Path, author: str = "manual") -> tuple[EpisodeScript, Path]:
        """Turn a hand-written (or chat-written) ScriptDraft JSON into script.json at no API cost."""
        if language not in WORDS_PER_SECOND:
            raise ValueError(f"Unsupported language '{language}'. Use: {', '.join(WORDS_PER_SECOND)}")
        ep = get_episode(self.episodes, number)
        draft = ScriptDraft.model_validate_json(draft_path.read_text(encoding="utf-8"))
        script = self.assemble(ep, language, draft)
        out_dir = self.s.episode_dir(number, language)
        ledger_path = out_dir / "costs.json"
        ledger = CostLedger.load(ledger_path, number, language)
        ledger.entries.append(
            CostEntry(step="script", kind="llm", provider="manual", model=author, usage={}, cost_usd=0.0, note=f"imported {draft_path.name}")
        )
        script.generated_by = {"provider": "manual", "model": author, "draft": str(draft_path.name), "cost_usd_so_far": ledger.total_usd}
        out_dir.mkdir(parents=True, exist_ok=True)
        path = out_dir / "script.json"
        path.write_text(script.model_dump_json(indent=2), encoding="utf-8")
        ledger.save(ledger_path)
        return script, path

    # ------------------------------------------------------------ internals
    def _record(self, ledger: CostLedger, usage: LLMUsage, note: str) -> None:
        usd, warn = llm_cost(self.pricing, usage.provider, usage.model, usage.input_tokens, usage.output_tokens)
        ledger.entries.append(
            CostEntry(
                step="script",
                kind="llm",
                provider=usage.provider,
                model=usage.model,
                usage={"input_tokens": usage.input_tokens, "output_tokens": usage.output_tokens},
                cost_usd=usd,
                note="; ".join(x for x in (note, warn) if x),
            )
        )

    def compose_image_prompt(self, scene_prompt: str, character_ids: list[str], motif: bool = False) -> str:
        vs = self.bible["visual_style"]
        parts = [scene_prompt.strip().rstrip(".") + "."]
        looks = [f"{self.characters[c]['name']}: {self.characters[c]['look'].strip()}" for c in character_ids if c in self.characters]
        if looks:
            parts.append("Characters: " + " | ".join(looks) + ".")
        if motif:
            parts.append(vs["motif"].strip())
        parts.append("Style: " + " ".join(vs["style_prompt"].split()))
        return " ".join(parts)

    def assemble(self, ep: Episode, language: str, draft: ScriptDraft) -> EpisodeScript:
        """Turn the LLM draft into the timeline, inserting the fixed signature segments."""
        st, vs = self.bible["structure"], self.bible["visual_style"]
        neg = " ".join(vs["negative_prompt"].split())
        flags: list[str] = []
        if ep.review:
            flags.append(f"Episode note: {ep.review.strip()}")

        rows: list[dict] = []  # built in order, then timed

        def add(kind, narration, image_prompt, chars=(), mood="reflective", camera="slow_zoom_in", beat="", scene_number=None, on_screen="", motif=False):
            rows.append(
                dict(
                    kind=kind, narration=narration.strip(), image_prompt=image_prompt.strip(),
                    full_image_prompt=self.compose_image_prompt(image_prompt, list(chars), motif),
                    negative_prompt=neg, characters=list(chars), mood=mood, camera=camera,
                    beat=beat or kind, scene_number=scene_number, on_screen_text=on_screen,
                )
            )

        scenes = draft.scenes
        if len(scenes) < 3:
            flags.append(f"Only {len(scenes)} scenes; expected 14-22")
        for i, sc in enumerate(scenes, start=1):
            unknown = [c for c in sc.characters if c not in self.characters]
            if unknown:
                flags.append(f"Scene {i}: unknown character ids {unknown} (no fixed look; image may drift)")
            kind = "hook" if i == 1 else "closing" if i == len(scenes) else "story"
            if kind == "closing" and draft.retelling_note.strip():
                # The "popular retellings say..." aside goes just before the ending.
                add("story", draft.retelling_note, sc.image_prompt, sc.characters, "reflective", "slow_zoom_out", "Retelling note")
            add(kind, sc.narration, sc.image_prompt, sc.characters, sc.mood, sc.camera, sc.beat, i, motif=(i == 1 or kind == "closing"))
            if i == 1:
                # Signature intro and title card right after the cold open.
                add("intro", st["intro_line"][language], vs["intro_image"], beat="Intro line", camera="slow_zoom_in")
                title = st["title_card"][language].format(number=ep.number, title=draft.title)
                add("title_card", "", vs["intro_image"], beat="Title card", on_screen=title, camera="static")

        lesson_line = f"{st['lesson_intro'][language]} {draft.lesson.strip()}"
        add("lesson", lesson_line, vs["lesson_image"], beat="Lesson", on_screen=draft.lesson.strip(), camera="slow_zoom_in")
        add("outro", st["outro_line"][language], vs["outro_image"], beat="Outro", camera="slow_zoom_out")

        # Timing
        segments: list[Segment] = []
        t = 0.0
        words = 0
        scene_to_segment: dict[int, int] = {}
        for idx, r in enumerate(rows):
            if r["kind"] == "title_card":
                dur = 3.0
            else:
                dur = max(MIN_SEGMENT_SEC, spoken_seconds(r["narration"], language) + SCENE_PAUSE_SEC)
            words += len(r["narration"].split())
            lo, hi = self.bible["structure"]["scene_seconds"]
            if r["kind"] in ("hook", "story", "closing") and r["beat"] != "Retelling note":
                if dur > hi + 5:
                    flags.append(f"Scene {r['scene_number']} runs {dur:.0f}s on one image; consider splitting")
                if r["kind"] == "hook" and dur > 20:
                    flags.append(f"Hook runs {dur:.0f}s; aim for under 15s")
            seg = Segment(index=idx, duration_sec=round(dur, 2), start_sec=round(t, 2), **r)
            if seg.scene_number:
                scene_to_segment[seg.scene_number] = idx
            segments.append(seg)
            t += dur
        total = round(t, 1)
        if not MIN_SEC <= total <= MAX_SEC:
            flags.append(f"Runtime {total / 60:.1f} min is outside 6-10 min")

        # Shorts
        shorts: list[Short] = []
        for sp in draft.shorts:
            idxs = [scene_to_segment[n] for n in sp.scene_numbers if n in scene_to_segment]
            if not idxs or len(idxs) != len(sp.scene_numbers):
                flags.append(f"Short '{sp.kind}' refers to missing scenes {sp.scene_numbers}; skipped")
                continue
            nums = sp.scene_numbers
            if nums != list(range(nums[0], nums[0] + len(nums))):
                flags.append(f"Short '{sp.kind}' scenes {sp.scene_numbers} are not consecutive")
            dur = round(sum(segments[i].duration_sec for i in idxs), 1)
            if not 30 <= dur <= 60:
                flags.append(f"Short '{sp.kind}' runs {dur:.0f}s; Shorts should be 30-60s (the cutter will trim or extend)")
            shorts.append(Short(kind=sp.kind, segment_indexes=idxs, start_sec=segments[idxs[0]].start_sec, duration_sec=dur, why=sp.why))
        if not 2 <= len(shorts) <= 3:
            flags.append(f"{len(shorts)} usable Shorts picked; expected 2-3")

        return EpisodeScript(
            episode=ep.number, kanda=ep.kanda, language=language, title=draft.title.strip(),
            source_beat=ep.beat.strip(), segments=segments, lesson=draft.lesson.strip(), shorts=shorts,
            total_sec=total, word_count=words, review_flags=flags, generated_by={},
        )


def mock_draft(ep: Episode, language: str, target_minutes: float) -> dict:
    """A structurally valid placeholder draft used by the offline mock provider."""
    n_scenes = 16
    per_scene_words = int((target_minutes * 60 - 25) * WORDS_PER_SECOND[language] / n_scenes)
    filler = "कथा " if language == "hi" else "story "
    scenes = []
    for i in range(1, n_scenes + 1):
        text = f"[MOCK {i}] " + (filler * per_scene_words).strip()
        scenes.append(
            {
                "beat": f"Mock scene {i}",
                "narration": text,
                "image_prompt": f"Placeholder scene {i} for episode {ep.number}: {ep.title}",
                "characters": ep.characters[:2],
                "mood": "serene",
                "camera": "slow_zoom_in",
            }
        )
    return {
        "title": ep.title_for(language),
        "scenes": scenes,
        "lesson": "[MOCK] lesson",
        "shorts": [
            {"kind": "hook", "scene_numbers": [1, 2], "why": "mock"},
            {"kind": "cliffhanger", "scene_numbers": [n_scenes - 1, n_scenes], "why": "mock"},
        ],
        "retelling_note": "",
    }


def load_script(path: Path) -> EpisodeScript:
    return EpisodeScript.model_validate(json.loads(path.read_text(encoding="utf-8")))
