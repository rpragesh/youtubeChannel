"""Per-episode cost ledger.

Every paid API call is recorded in <episode dir>/costs.json with its usage
and computed USD cost, so each episode's total spend is always known.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

from pydantic import BaseModel, Field


class CostEntry(BaseModel):
    step: str                 # e.g. "script", "voice", "images"
    kind: str                 # llm | tts | image | video
    provider: str
    model: str
    usage: dict[str, float]   # e.g. {"input_tokens": 1200, "output_tokens": 3400}
    cost_usd: float
    note: str = ""
    at: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat(timespec="seconds"))


class CostLedger(BaseModel):
    episode: int
    language: str
    entries: list[CostEntry] = []

    @property
    def total_usd(self) -> float:
        return round(sum(e.cost_usd for e in self.entries), 6)

    def by_step(self) -> dict[str, float]:
        out: dict[str, float] = {}
        for e in self.entries:
            out[e.step] = round(out.get(e.step, 0.0) + e.cost_usd, 6)
        return out

    # --- persistence -------------------------------------------------------
    @classmethod
    def load(cls, path: Path, episode: int, language: str) -> "CostLedger":
        if path.exists():
            data = json.loads(path.read_text(encoding="utf-8"))
            data.pop("total_usd", None)
            data.pop("by_step", None)
            return cls.model_validate(data)
        return cls(episode=episode, language=language)

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        data = self.model_dump()
        data["total_usd"] = self.total_usd
        data["by_step"] = self.by_step()
        path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")


def llm_cost(pricing: dict, provider: str, model: str, input_tokens: int, output_tokens: int) -> tuple[float, str]:
    """Return (usd, note). Prices are per 1M tokens from config/pricing.yaml."""
    table = (pricing.get("llm") or {}).get(provider) or {}
    price = table.get(model) or table.get("default")
    if price is None:
        return 0.0, f"no price for {provider}/{model} in pricing.yaml; recorded as $0"
    usd = (input_tokens * price["input"] + output_tokens * price["output"]) / 1_000_000
    return round(usd, 6), ""
