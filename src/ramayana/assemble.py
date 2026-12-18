"""Pipeline step 6: the finished episode, output/epNNN_xx/final.mp4.

Video: the pan/zoom clips in order, with captions and cards burned in.
Audio: narration + background music that ducks under the voice, faded in
and out, normalised to YouTube's loudness target (-14 LUFS).

Music comes from music/tracks.yaml (files stay on your Mac; the folder is
git-ignored so licensed audio never lands in the public repo).
"""

from __future__ import annotations

from collections import Counter
from pathlib import Path

from .config import PROJECT_ROOT, load_yaml
from .script.models import EpisodeScript
from .visuals import _ffmpeg, _load

MUSIC_DIR = PROJECT_ROOT / "music"
MUSIC_DB = -18.0   # music level before ducking; raise toward -14 for more presence


def load_tracks() -> list[dict]:
    path = MUSIC_DIR / "tracks.yaml"
    if not path.exists():
        return []
    tracks = (load_yaml(path) or {}).get("tracks") or []
    for t in tracks:
        t["path"] = (PROJECT_ROOT / t["file"]).resolve()
    return [t for t in tracks if t["path"].exists()]


def pick_track(script: EpisodeScript, tracks: list[dict]) -> dict | None:
    """The track whose moods best match the episode's scene moods (weighted by time)."""
    if not tracks:
        return None
    moods: Counter = Counter()
    for s in script.segments:
        moods[s.mood] += s.duration_sec
    return max(tracks, key=lambda t: sum(moods.get(m, 0) for m in t.get("moods", [])))


def _filter_path(p: Path) -> str:
    # Escape for use inside an ffmpeg filter argument.
    return str(p).replace("\\", "/").replace(":", "\\:").replace("'", "\\'")


def assemble(settings, number: int, language: str, music: str | None = None, progress=print) -> Path:
    """music: None = pick from music/tracks.yaml, "none" = no music, or a file path."""
    ep_dir, _, script = _load(settings, number, language)
    narration = ep_dir / "narration.wav"
    ass = ep_dir / "captions.ass"
    for need, step in ((narration, "voice"), (ass, "captions")):
        if not need.exists():
            raise FileNotFoundError(f"{need.name} not found. Run `ramayana {step} {number}` first.")
    if not all(s.clip_file for s in script.segments):
        raise ValueError(f"Some segments have no clip. Run `ramayana motion {number}` first.")

    track = None
    if music and music != "none":
        track = {"path": Path(music).expanduser().resolve(), "title": Path(music).name, "attribution": ""}
        if not track["path"].exists():
            raise FileNotFoundError(f"Music file not found: {track['path']}")
    elif music is None:
        track = pick_track(script, load_tracks())
    progress(f"  music: {track['title'] if track else 'none'}")

    listing = ep_dir / "clips" / "concat.txt"
    listing.write_text("".join(f"file '{(ep_dir / s.clip_file).resolve()}'\n" for s in script.segments))
    total = script.total_sec
    args = ["-f", "concat", "-safe", "0", "-i", str(listing), "-i", str(narration)]
    if track:
        args += ["-stream_loop", "-1", "-i", str(track["path"])]
        audio = (
            f"[1:a]aresample=48000,aformat=channel_layouts=stereo,asplit=2[n1][n2];"
            f"[2:a]aresample=48000,aformat=channel_layouts=stereo,atrim=0:{total:.2f},volume={MUSIC_DB}dB,"
            f"afade=t=in:d=3,afade=t=out:st={max(0, total - 5):.2f}:d=5[m];"
            f"[m][n1]sidechaincompress=threshold=0.02:ratio=6:attack=30:release=600[md];"
            f"[md][n2]amix=inputs=2:duration=first:normalize=0,loudnorm=I=-14:TP=-1.5:LRA=11[a]"
        )
    else:
        audio = "[1:a]aresample=48000,aformat=channel_layouts=stereo,loudnorm=I=-14:TP=-1.5:LRA=11[a]"
    graph = f"[0:v]ass='{_filter_path(ass)}',format=yuv420p[v];{audio}"
    out = ep_dir / "final.mp4"
    progress("  encoding final.mp4 (a few minutes) ...")
    _ffmpeg(args + ["-filter_complex", graph, "-map", "[v]", "-map", "[a]",
                    "-c:v", "libx264", "-preset", "medium", "-crf", "18", "-r", "30",
                    "-c:a", "aac", "-b:a", "192k", "-ar", "48000",
                    "-t", f"{total:.2f}", "-movflags", "+faststart", str(out)])

    credits = ep_dir / "credits.txt"
    lines = []
    if track:
        lines.append(f"Music: {track.get('title', '')}" + (f" by {track['artist']}" if track.get("artist") else ""))
        if track.get("attribution"):
            lines.append(track["attribution"].strip())
        if track.get("license"):
            lines.append(f"Licence: {track['license']}")
    credits.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    return out
