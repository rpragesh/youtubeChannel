"""Builds the system and user prompts for the script writer."""

from __future__ import annotations

import yaml

from ..config import LANGUAGE_NAMES
from ..planner.episodes import Episode

# Speaking rate of a calm storyteller, used to size the script.
WORDS_PER_SECOND = {"en": 2.4, "hi": 2.2}
FIXED_SEGMENT_SECONDS = 25  # intro line + title card + lesson + outro, roughly


def words_for(seconds: float, language: str) -> int:
    return int(seconds * WORDS_PER_SECOND[language])


def system_prompt(bible: dict) -> str:
    """Stable across episodes (good for prompt caching)."""
    return (
        "You are the head writer of a premium, faceless YouTube series that retells the "
        "Valmiki Ramayana episode by episode. You write narration scripts that a single "
        "narrator voice will read over painted still images with slow camera motion.\n\n"
        "Follow this series bible exactly:\n\n"
        + yaml.safe_dump(bible, allow_unicode=True, sort_keys=False, width=100)
        + "\n\nWriting rules:\n"
        "- Every scene is ONE still image and 2-5 sentences of narration (about 12-40 seconds spoken).\n"
        "- Scene 1 is a cold-open hook: drop the viewer into the most gripping moment or question in "
        "under 15 seconds. Do not start with 'In this episode' or a summary.\n"
        "- Do not write the intro line, title card, lesson heading or outro: the system adds those.\n"
        "- The last scene delivers the episode's ending (cliffhanger or reflection) as narration.\n"
        "- Cover exactly the episode's beat: do not jump ahead into the next episode's events, "
        "and do not invent events, characters or dialogue that change meaning. Short quoted lines "
        "of dialogue are welcome when faithful to the text.\n"
        "- Image prompts are in English, describe one frozen moment (subjects, pose, action, setting, "
        "time of day, lighting, camera framing), never include text or captions, never name an art "
        "style (the system adds the locked style), and never show gore or nudity.\n"
        "- List in `characters` only ids from the provided character sheet who are visible.\n"
        "- Vary moods and camera moves so the video breathes. Use 'static' rarely.\n"
        "- Pick 2-3 Shorts: one hook moment, one key dialogue, one cliffhanger, each 30-60 seconds "
        "of consecutive scenes that make sense without the rest of the episode.\n"
    )


def language_rules(language: str) -> str:
    if language == "hi":
        return (
            "Write ALL narration, the title and the lesson in Hindi (Devanagari script). Use warm, "
            "natural spoken Hindi of a great storyteller: dignified, with tatsama words where they add "
            "reverence, but never stiff or bookish. Write it natively, not as a translation from English. "
            "Use Hindi forms of names (राम, सीता, लक्ष्मण, हनुमान, रावण). Image prompts stay in English."
        )
    return (
        "Write all narration, the title and the lesson in English. Use the original Sanskrit names "
        "(Rama, Sita, Lakshmana, Hanuman, Ravana, dharma) without italics or explanations unless the "
        "audience needs one."
    )


def user_prompt(
    episode: Episode,
    language: str,
    characters: dict[str, dict],
    prev_ep: Episode | None,
    next_ep: Episode | None,
    target_minutes: float,
) -> str:
    story_seconds = target_minutes * 60 - FIXED_SEGMENT_SECONDS
    target_words = words_for(story_seconds, language)
    cast = "\n".join(f"- {cid}: {characters[cid]['name']}: {characters[cid]['look'].strip()}" for cid in episode.characters if cid in characters)
    parts = [
        f"Write episode {episode.number} ({episode.kanda_name}).",
        f"Working title: {episode.title_for(language)}",
        f"Beat to cover:\n{episode.beat.strip()}",
        f"Suggested hook: {episode.hook}",
        f"Ending type: {episode.ending}",
    ]
    if episode.notes:
        parts.append(f"Retelling notes (use for `retelling_note`, and keep the narration to Valmiki's version):\n{episode.notes.strip()}")
    if episode.review:
        parts.append(f"Handle with care: {episode.review.strip()}")
    if prev_ep:
        parts.append(f"Previous episode ({prev_ep.number}, already told; at most one line of recap, woven in naturally): {prev_ep.beat.strip()}")
    if next_ep:
        parts.append(f"Next episode ({next_ep.number}, do NOT tell it; the ending may point toward it): {next_ep.title}")
    parts.append(f"Character sheet for this episode (ids and fixed looks):\n{cast}")
    parts.append(
        f"Length: about {target_words} words of narration in total across all scenes "
        f"(about {target_minutes:g} minutes spoken), in roughly 14-22 scenes."
    )
    parts.append(language_rules(language))
    parts.append(f"Target language: {LANGUAGE_NAMES[language]}.")
    return "\n\n".join(parts)


def revision_prompt(previous_json: str, total_sec: float, language: str, target_minutes: float) -> str:
    story_seconds = target_minutes * 60 - FIXED_SEGMENT_SECONDS
    return (
        f"Here is your draft:\n{previous_json}\n\n"
        f"Spoken, it runs about {total_sec / 60:.1f} minutes, but the episode must run "
        f"{target_minutes:g} minutes (6-10 allowed). Revise it to about "
        f"{words_for(story_seconds, language)} words of narration by "
        f"{'adding vivid detail and scenes from the same beat' if total_sec < target_minutes * 60 else 'tightening and merging scenes'}"
        ". Keep everything else that works. Return the full revised script."
    )
