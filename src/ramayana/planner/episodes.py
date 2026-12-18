"""Pipeline step 1: the master episode list (data/episodes.yaml)."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import BaseModel

from ..config import load_characters, load_yaml

KANDAS = ("bala", "ayodhya", "aranya", "kishkindha", "sundara", "yuddha", "uttara")
KANDA_NAMES = {
    "bala": ("Bala Kanda", "बाल कांड"),
    "ayodhya": ("Ayodhya Kanda", "अयोध्या कांड"),
    "aranya": ("Aranya Kanda", "अरण्य कांड"),
    "kishkindha": ("Kishkindha Kanda", "किष्किंधा कांड"),
    "sundara": ("Sundara Kanda", "सुंदर कांड"),
    "yuddha": ("Yuddha Kanda", "युद्ध कांड"),
    "uttara": ("Uttara Kanda", "उत्तर कांड"),
}


class Episode(BaseModel):
    number: int
    kanda: Literal["bala", "ayodhya", "aranya", "kishkindha", "sundara", "yuddha", "uttara"]
    title: str
    title_hi: str
    beat: str
    characters: list[str]
    hook: str
    ending: Literal["cliffhanger", "reflection"]
    notes: str = ""
    review: str = ""

    def title_for(self, language: str) -> str:
        return self.title_hi if language == "hi" else self.title

    @property
    def kanda_name(self) -> str:
        return KANDA_NAMES[self.kanda][0]


def load_episodes(data_dir: Path) -> list[Episode]:
    raw = load_yaml(data_dir / "episodes.yaml")["episodes"]
    return [Episode.model_validate(e) for e in raw]


def get_episode(episodes: list[Episode], number: int) -> Episode:
    for e in episodes:
        if e.number == number:
            return e
    raise KeyError(f"No episode {number}. Valid: 1-{len(episodes)}")


def validate_episodes(episodes: list[Episode], config_dir: Path) -> list[str]:
    """Return a list of problems (empty means the list is consistent)."""
    problems: list[str] = []
    chars = load_characters(config_dir)
    numbers = [e.number for e in episodes]
    if numbers != list(range(1, len(episodes) + 1)):
        problems.append("Episode numbers must run 1..N in order with no gaps")
    order = [KANDAS.index(e.kanda) for e in episodes]
    if order != sorted(order):
        problems.append("Kandas are out of order")
    for e in episodes:
        for c in e.characters:
            if c not in chars:
                problems.append(f"Episode {e.number}: unknown character id '{c}' (add it to config/characters.yaml)")
        if len(e.beat.split()) < 25:
            problems.append(f"Episode {e.number}: beat is too thin to write 6-10 minutes from")
    return problems
