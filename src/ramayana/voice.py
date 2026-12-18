"""Pipeline step 3: narrate a script.json with one fixed voice per language.

Writes output/epNNN_xx/audio/seg_NN.wav for each segment and narration.wav
for the whole episode, then replaces the estimated timings in script.json
with the real measured ones (later steps cut images and Shorts to these).
Segments whose text hasn't changed are reused, so fixing one line is fast.
"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

from .audio import concat_wavs, wav_info, write_wav
from .config import Settings, load_pricing, load_yaml
from .costs import CostEntry, CostLedger
from .providers.base import TTSProvider
from .script.models import EpisodeScript

SEGMENT_PAUSE_SEC = 0.8     # silence after each spoken segment
TITLE_CARD_SEC = 3.0


def load_pronunciations(config_dir: Path, language: str) -> dict[str, str]:
    path = config_dir / "pronunciation.yaml"
    if not path.exists():
        return {}
    return (load_yaml(path) or {}).get(language) or {}


def apply_pronunciations(text: str, table: dict[str, str]) -> str:
    """Whole-word respellings, applied only to the text sent to TTS (captions keep the real spelling)."""
    for word in sorted(table, key=len, reverse=True):
        text = re.sub(rf"(?<!\w){re.escape(word)}(?!\w)", table[word], text)
    return text


def _hash(*parts: str) -> str:
    return hashlib.sha1("\x1f".join(parts).encode("utf-8")).hexdigest()[:16]


def narrate(settings: Settings, tts: TTSProvider, number: int, language: str, force: bool = False) -> tuple[EpisodeScript, Path]:
    ep_dir = settings.episode_dir(number, language)
    script_path = ep_dir / "script.json"
    if not script_path.exists():
        raise FileNotFoundError(f"{script_path} not found. Run `ramayana import {number}` or `ramayana script {number}` first.")
    script = EpisodeScript.model_validate_json(script_path.read_text(encoding="utf-8"))
    audio_dir = ep_dir / "audio"
    audio_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = audio_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() and not force else {}
    table = load_pronunciations(settings.config_dir, language)
    voice_id = f"{getattr(tts, 'name', '?')}:{getattr(tts, 'model', '?')}"

    chars = 0
    files: list[Path] = []
    gaps: list[float] = []
    silent: list[Path] = []
    for seg in script.segments:
        wav = audio_dir / f"seg_{seg.index:02d}.wav"
        files.append(wav)
        if not seg.narration.strip():
            silent.append(wav)  # title card: written below at the voice's sample rate
            gaps.append(0.0)
            continue
        gaps.append(SEGMENT_PAUSE_SEC)
        spoken = apply_pronunciations(seg.narration, table)
        key = _hash(voice_id, spoken)
        if manifest.get(wav.name) != key or not wav.exists():
            tts.synthesize(text=spoken, language=language, out_path=wav)
            chars += len(spoken)
            manifest[wav.name] = key
    spoken_files = [f for f in files if f not in silent]
    rate = wav_info(spoken_files[0])[0] if spoken_files else 24000
    for wav in silent:
        write_wav(wav, b"\x00\x00" * int(TITLE_CARD_SEC * rate), rate)

    # Real timings
    t = 0.0
    for seg, wav, gap in zip(script.segments, files, gaps):
        _, dur = wav_info(wav)
        seg.duration_sec = round(dur + gap, 2)
        seg.start_sec = round(t, 2)
        seg_audio = wav.relative_to(ep_dir).as_posix()
        seg.audio_file = seg_audio
        t += seg.duration_sec
    script.total_sec = round(t, 1)
    by_index = {s.index: s for s in script.segments}
    for short in script.shorts:
        short.start_sec = by_index[short.segment_indexes[0]].start_sec
        short.duration_sec = round(sum(by_index[i].duration_sec for i in short.segment_indexes), 1)
    script.review_flags = [f for f in script.review_flags if not f.startswith(("Runtime", "Short '"))]
    if not 360 <= script.total_sec <= 600:
        script.review_flags.append(f"Runtime {script.total_sec / 60:.1f} min (measured) is outside 6-10 min")
    for short in script.shorts:
        if not 30 <= short.duration_sec <= 60:
            script.review_flags.append(f"Short '{short.kind}' runs {short.duration_sec:.0f}s (measured); Shorts should be 30-60s")
    script.generated_by["voice"] = voice_id

    narration = ep_dir / "narration.wav"
    concat_wavs(files, narration, gaps)
    manifest_path.write_text(json.dumps(manifest, indent=1))
    script_path.write_text(script.model_dump_json(indent=2), encoding="utf-8")

    ledger_path = ep_dir / "costs.json"
    ledger = CostLedger.load(ledger_path, number, language)
    if chars:
        price = (((load_pricing(settings.config_dir).get("tts") or {}).get(getattr(tts, "name", "")) or {}).get("per_million_chars", 0.0))
        ledger.entries.append(
            CostEntry(step="voice", kind="tts", provider=getattr(tts, "name", "?"), model=getattr(tts, "model", "?"),
                      usage={"characters": chars}, cost_usd=round(chars * price / 1_000_000, 6), note="local, free" if not price else "")
        )
        ledger.save(ledger_path)
    return script, narration

