"""Script data models.

ScriptDraft is what the LLM writes. EpisodeScript is the finished file
(script.json) that later steps read: a timeline of segments, each with the
narration, a full image prompt, mood, camera motion and duration.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

Mood = Literal[
    "serene", "joyful", "tender", "mysterious", "ominous", "tense",
    "sorrowful", "heroic", "furious", "awe", "triumphant", "reflective",
]
Camera = Literal["slow_zoom_in", "slow_zoom_out", "pan_left", "pan_right", "pan_up", "pan_down", "static"]


# --- What the LLM returns (keep it simple: no numeric constraints, the API's
# structured-output schema support is limited; we validate in code instead).

class SceneDraft(BaseModel):
    beat: str = Field(description="3-8 word English label for what happens, e.g. 'Rama strings the bow'")
    narration: str = Field(description="Spoken narration in the target language for this one image")
    image_prompt: str = Field(description="English. What the single still image shows: subjects, action, setting, lighting, framing. No art-style words, no text in image.")
    characters: list[str] = Field(description="Character ids visible in the image, from the provided sheet")
    mood: Mood
    camera: Camera = Field(description="Slow camera motion over the still image")


class ShortPick(BaseModel):
    kind: Literal["hook", "dialogue", "cliffhanger"]
    scene_numbers: list[int] = Field(description="1-based, consecutive scene numbers from `scenes`, totalling 30-60 seconds")
    why: str


class ScriptDraft(BaseModel):
    title: str = Field(description="Episode title in the target language")
    scenes: list[SceneDraft] = Field(description="Scene 1 is the cold-open hook; the last scene is the cliffhanger or reflection")
    lesson: str = Field(description="One sentence, the lesson from this episode, in the target language")
    shorts: list[ShortPick] = Field(description="2-3 moments for vertical Shorts")
    retelling_note: str = Field(description="One spoken sentence on how popular retellings differ, if the episode notes call for it; else empty string")


# --- The finished script file ----------------------------------------------

SegmentKind = Literal["hook", "intro", "title_card", "story", "closing", "lesson", "outro"]


class Segment(BaseModel):
    index: int
    kind: SegmentKind
    scene_number: int | None = None   # 1-based index into the LLM's scenes
    beat: str
    narration: str
    on_screen_text: str = ""
    image_prompt: str                 # scene description only
    full_image_prompt: str            # with locked style + character looks
    negative_prompt: str
    characters: list[str] = []
    mood: Mood
    camera: Camera
    duration_sec: float
    start_sec: float
    audio_file: str = ""              # set by the voice step (relative to the episode folder)
    image_file: str = ""              # set by the images step
    image_seed: int = 0
    clip_file: str = ""               # set by the motion step


class Short(BaseModel):
    kind: str
    segment_indexes: list[int]
    start_sec: float
    duration_sec: float
    why: str


class EpisodeScript(BaseModel):
    episode: int
    kanda: str
    language: str
    title: str
    source_beat: str
    segments: list[Segment]
    lesson: str
    shorts: list[Short]
    total_sec: float
    word_count: int
    review_flags: list[str]
    generated_by: dict
    status: Literal["draft", "approved"] = "draft"
