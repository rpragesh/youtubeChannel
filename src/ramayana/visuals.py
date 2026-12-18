"""Pipeline step 4: one still image per segment, then free pan/zoom motion.

  ramayana images N    -> output/epNNN_xx/images/seg_NN.png   (image model)
  ramayana motion N    -> output/epNNN_xx/clips/seg_NN.mp4    (ffmpeg pan/zoom)
  ramayana preview N   -> output/epNNN_xx/preview.mp4          (clips + narration)

Segments with an identical prompt (intro, title card, retelling note) share
one image. Re-runs reuse finished images and clips; `--redo 5,7` re-rolls
the images of those segments with a new seed.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
from pathlib import Path

from .config import Settings
from .costs import CostEntry, CostLedger
from .providers.base import ImageProvider
from .script.models import EpisodeScript

IMAGE_W, IMAGE_H = 1280, 720      # generated still (16:9, multiples of 16)
VIDEO_W, VIDEO_H, FPS = 1920, 1080, 30
MAX_ZOOM = 1.15


def _h(*parts) -> str:
    return hashlib.sha1("\x1f".join(map(str, parts)).encode("utf-8")).hexdigest()[:16]


def _load(settings: Settings, number: int, language: str) -> tuple[Path, Path, EpisodeScript]:
    ep_dir = settings.episode_dir(number, language)
    path = ep_dir / "script.json"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Run `ramayana import {number}` first.")
    return ep_dir, path, EpisodeScript.model_validate_json(path.read_text(encoding="utf-8"))


def _save(path: Path, script: EpisodeScript) -> None:
    path.write_text(script.model_dump_json(indent=2), encoding="utf-8")


def default_seed(number: int, index: int) -> int:
    return int(_h(number, index), 16) % 1_000_000_000


# --------------------------------------------------------------------- images
def make_images(
    settings: Settings, provider: ImageProvider, number: int, language: str,
    redo: set[int] | None = None, progress=print,
) -> EpisodeScript:
    ep_dir, script_path, script = _load(settings, number, language)
    img_dir = ep_dir / "images"
    img_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = img_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
    redo = redo or set()

    by_prompt: dict[str, str] = {}   # prompt hash -> image file, for sharing
    made = 0
    for seg in script.segments:
        name = f"seg_{seg.index:02d}.png"
        key = _h(seg.full_image_prompt)
        if key in by_prompt and seg.index not in redo:
            seg.image_file = by_prompt[key]
            seg.image_seed = manifest.get(Path(by_prompt[key]).name, {}).get("seed", 0)
            continue
        entry = manifest.get(name, {})
        seed = entry.get("seed", seg.image_seed or default_seed(number, seg.index))
        if seg.index in redo:
            seed = (seed + 7919) % 1_000_000_000  # new roll
        out = img_dir / name
        if seg.index in redo or entry.get("prompt") != key or entry.get("seed") != seed or not out.exists():
            progress(f"  image {seg.index:2d}/{len(script.segments) - 1} ({seg.beat}) seed {seed} ...")
            provider.generate(prompt=seg.full_image_prompt, negative_prompt=seg.negative_prompt,
                              out_path=out, width=IMAGE_W, height=IMAGE_H, seed=seed)
            manifest[name] = {"prompt": key, "seed": seed, "provider": f"{provider.name}:{provider.model}"}
            manifest_path.write_text(json.dumps(manifest, indent=1))
            made += 1
        seg.image_file = f"images/{name}"
        seg.image_seed = seed
        by_prompt[key] = seg.image_file
    _save(script_path, script)

    if made:
        ledger_path = ep_dir / "costs.json"
        ledger = CostLedger.load(ledger_path, number, language)
        ledger.entries.append(CostEntry(step="images", kind="image", provider=provider.name, model=provider.model,
                                        usage={"images": made}, cost_usd=0.0, note="local, free"))
        ledger.save(ledger_path)
    return script


# --------------------------------------------------------------------- motion
def zoompan_filter(camera: str, frames: int, w: int = VIDEO_W, h: int = VIDEO_H, fps: int = FPS) -> str:
    """ffmpeg filter for one slow, eased camera move over a still image."""
    e = f"(3-2*min(on/{frames},1))*pow(min(on/{frames},1),2)"   # smoothstep 0..1
    cx, cy = "iw/2-(iw/zoom/2)", "ih/2-(ih/zoom/2)"
    dz = MAX_ZOOM - 1
    moves = {
        "slow_zoom_in": (f"1+{dz}*{e}", cx, cy),
        "slow_zoom_out": (f"{MAX_ZOOM}-{dz}*{e}", cx, cy),
        "pan_left": ("1.12", f"(iw-iw/zoom)*(1-{e})", cy),
        "pan_right": ("1.12", f"(iw-iw/zoom)*{e}", cy),
        "pan_up": ("1.12", cx, f"(ih-ih/zoom)*(1-{e})"),
        "pan_down": ("1.12", cx, f"(ih-ih/zoom)*{e}"),
        "static": (f"1+0.03*{e}", cx, cy),
    }
    z, x, y = moves.get(camera, moves["slow_zoom_in"])
    # Upscale first so sub-pixel camera steps don't jitter.
    return (f"scale={w * 4}:{h * 4}:flags=lanczos,"
            f"zoompan=z='{z}':x='{x}':y='{y}':d={frames}:s={w}x{h}:fps={fps},"
            f"format=yuv420p")


def _ffmpeg(args: list[str]) -> None:
    if not shutil.which("ffmpeg"):
        raise FileNotFoundError("ffmpeg not found. Install it once with: brew install ffmpeg")
    proc = subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", *args], capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError("ffmpeg failed:\n" + proc.stderr[-1500:])


def make_clips(settings: Settings, number: int, language: str, size: tuple[int, int] = (VIDEO_W, VIDEO_H),
               fps: int = FPS, progress=print) -> EpisodeScript:
    ep_dir, script_path, script = _load(settings, number, language)
    clip_dir = ep_dir / "clips"
    clip_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = clip_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
    for seg in script.segments:
        if not seg.image_file:
            raise ValueError(f"Segment {seg.index} has no image yet. Run `ramayana images {number}` first.")
        img = ep_dir / seg.image_file
        frames = max(1, round(seg.duration_sec * fps))
        name = f"seg_{seg.index:02d}.mp4"
        key = _h(img.stat().st_mtime_ns, img.stat().st_size, seg.camera, frames, size, fps)
        out = clip_dir / name
        if manifest.get(name) != key or not out.exists():
            progress(f"  clip {seg.index:2d}/{len(script.segments) - 1} {seg.camera} {seg.duration_sec:.1f}s ...")
            _ffmpeg(["-i", str(img), "-vf", zoompan_filter(seg.camera, frames, *size, fps), "-frames:v", str(frames),
                     "-c:v", "libx264", "-preset", "veryfast", "-crf", "18", "-r", str(fps), str(out)])
            manifest[name] = key
            manifest_path.write_text(json.dumps(manifest, indent=1))
        seg.clip_file = f"clips/{name}"
    _save(script_path, script)
    return script


def make_preview(settings: Settings, number: int, language: str) -> Path:
    """Rough cut: all clips in order + narration.wav. No captions/music yet (steps 5-6)."""
    ep_dir, _, script = _load(settings, number, language)
    narration = ep_dir / "narration.wav"
    if not narration.exists():
        raise FileNotFoundError(f"{narration} not found. Run `ramayana voice {number}` first.")
    missing = [s.index for s in script.segments if not s.clip_file]
    if missing:
        raise ValueError(f"Segments {missing} have no clip. Run `ramayana motion {number}` first.")
    listing = ep_dir / "clips" / "concat.txt"
    listing.write_text("".join(f"file '{(ep_dir / s.clip_file).resolve()}'\n" for s in script.segments))
    out = ep_dir / "preview.mp4"
    _ffmpeg(["-f", "concat", "-safe", "0", "-i", str(listing), "-i", str(narration),
             "-map", "0:v", "-map", "1:a", "-c:v", "copy", "-c:a", "aac", "-b:a", "192k",
             "-shortest", "-movflags", "+faststart", str(out)])
    return out
