"""Command line: `ramayana --help`."""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

from .config import Settings
from .costs import CostLedger
from .planner.episodes import KANDA_NAMES, get_episode, load_episodes, validate_episodes
from .providers import ProviderError, get_llm


def cmd_episodes(args, s: Settings) -> int:
    eps = load_episodes(s.data_dir)
    if args.kanda:
        eps = [e for e in eps if e.kanda == args.kanda]
    current = None
    for e in eps:
        if e.kanda != current:
            current = e.kanda
            en, hi = KANDA_NAMES[e.kanda]
            print(f"\n{en} / {hi}")
        flag = "  [review]" if e.review else ""
        title = e.title_hi if args.lang == "hi" else e.title
        print(f"  {e.number:3d}. {title}{flag}")
    return 0


def cmd_show(args, s: Settings) -> int:
    e = get_episode(load_episodes(s.data_dir), args.number)
    print(f"Episode {e.number}: {e.title} / {e.title_hi}  ({e.kanda_name})")
    print(f"\nBeat: {' '.join(e.beat.split())}")
    print(f"\nHook: {e.hook}\nEnding: {e.ending}\nCharacters: {', '.join(e.characters)}")
    if e.notes:
        print(f"\nRetelling notes: {' '.join(e.notes.split())}")
    if e.review:
        print(f"\nReview: {' '.join(e.review.split())}")
    return 0


def cmd_validate(args, s: Settings) -> int:
    problems = validate_episodes(load_episodes(s.data_dir), s.config_dir)
    for p in problems:
        print("-", p)
    print("OK" if not problems else f"{len(problems)} problem(s)")
    return 1 if problems else 0


def cmd_script(args, s: Settings) -> int:
    from .script.writer import ScriptWriter

    llm = get_llm(s, provider=args.provider, model=args.model)
    writer = ScriptWriter(s, llm)
    print(f"Writing episode {args.number} ({args.lang}) with {llm.name}/{llm.model} ...")
    script, path = writer.write(args.number, args.lang, args.minutes)
    _print_script_summary(script, path, s, args.number, args.lang)
    return 0


def _print_script_summary(script, path, s: Settings, number: int, lang: str) -> None:
    print(f"Saved {path}")
    print(f"  {script.title}: {len(script.segments)} segments, {script.total_sec / 60:.1f} min, {script.word_count} words, {len(script.shorts)} Shorts")
    ledger = CostLedger.load(path.parent / "costs.json", number, lang)
    print(f"  Cost so far for this episode: ${ledger.total_usd:.4f}")
    if script.review_flags:
        print("  Review flags:")
        for f in script.review_flags:
            print(f"   - {f}")


def cmd_prompt(args, s: Settings) -> int:
    from .providers.mock_llm import MockLLM
    from .script.models import ScriptDraft
    from .script.writer import ScriptWriter

    system, user = ScriptWriter(s, MockLLM()).build_prompts(args.number, args.lang, args.minutes)
    schema = json.dumps(ScriptDraft.model_json_schema(), indent=1, ensure_ascii=False)
    print(system)
    print("\nReply with ONE JSON object matching this JSON Schema, and nothing else:\n" + schema)
    print("\n" + "=" * 70 + "\n")
    print(user)
    return 0


def cmd_import(args, s: Settings) -> int:
    from .providers.mock_llm import MockLLM
    from .script.writer import ScriptWriter

    draft = Path(args.draft) if args.draft else s.data_dir.parent / "drafts" / f"ep{args.number:03d}_{args.lang}.json"
    script, path = ScriptWriter(s, MockLLM()).import_draft(args.number, args.lang, draft, args.author)
    _print_script_summary(script, path, s, args.number, args.lang)
    return 0


def cmd_voice(args, s: Settings) -> int:
    from .providers import get_tts
    from .voice import narrate

    tts = get_tts(s, args.lang, provider=args.provider, voice=args.voice)
    print(f"Narrating episode {args.number} ({args.lang}) with {tts.name}/{tts.model} ...")
    script, wav = narrate(s, tts, args.number, args.lang, force=args.force)
    print(f"Saved {wav}  ({script.total_sec / 60:.1f} min measured)")
    for sh in script.shorts:
        print(f"  Short {sh.kind}: {sh.duration_sec:.0f}s from {sh.start_sec:.0f}s")
    for f in script.review_flags:
        print(f"  - {f}")
    return 0


SAMPLE_TEXT = {
    "en": "Valmiki's heart broke at the sound. Pity and anger rose in him together, and before he could think, "
    "the words poured out: \"O hunter, may you never find rest for endless years, for you have killed one of this loving pair.\"",
    "hi": "वाल्मीकि का हृदय उस करुण पुकार से टूट गया। करुणा और क्रोध एक साथ उमड़ पड़े, और बिना सोचे, उनके मुख से शब्द फूट पड़े: "
    "\"हे निषाद, तुम्हें अनंत वर्षों तक कभी शांति न मिले, क्योंकि तुमने प्रेम में डूबे इस जोड़े में से एक को मार डाला।\"",
}


def cmd_voice_samples(args, s: Settings) -> int:
    from .providers import get_tts
    from .voice import apply_pronunciations, load_pronunciations

    text = apply_pronunciations(SAMPLE_TEXT[args.lang], load_pronunciations(s.config_dir, args.lang))
    out_dir = s.output_dir / "voice_samples"
    for voice in args.voices.split(","):
        voice = voice.strip()
        tts = get_tts(s, args.lang, provider=args.provider, voice=voice)
        safe = re.sub(r"[^A-Za-z0-9_-]+", "_", voice)[:40]
        path = out_dir / f"{args.lang}_{safe}.wav"
        tts.synthesize(text=text, language=args.lang, out_path=path)
        print(f"  {voice}: {path}")
    return 0


def _parse_redo(text: str | None) -> set[int]:
    return {int(x) for x in text.replace(" ", "").split(",") if x} if text else set()


def cmd_images(args, s: Settings) -> int:
    from .providers import get_image
    from .visuals import make_images

    provider = get_image(s, args.provider)
    print(f"Images for episode {args.number} ({args.lang}) with {provider.name}/{provider.model} ...")
    script = make_images(s, provider, args.number, args.lang, redo=_parse_redo(args.redo))
    print(f"Done: {len({x.image_file for x in script.segments})} images in {s.episode_dir(args.number, args.lang) / 'images'}")
    return 0


def cmd_motion(args, s: Settings) -> int:
    from .visuals import make_clips

    print(f"Pan/zoom clips for episode {args.number} ({args.lang}) ...")
    make_clips(s, args.number, args.lang)
    print(f"Done: {s.episode_dir(args.number, args.lang) / 'clips'}")
    return 0


def cmd_preview(args, s: Settings) -> int:
    from .visuals import make_preview

    out = make_preview(s, args.number, args.lang)
    print(f"Preview: {out}")
    return 0


def cmd_captions(args, s: Settings) -> int:
    from .captions import make_captions

    out = make_captions(s, args.number, args.lang, aligner=None if args.rough else "auto")
    print(f"Captions: {out}")
    return 0


def cmd_assemble(args, s: Settings) -> int:
    from .assemble import assemble

    out = assemble(s, args.number, args.lang, music=args.music)
    print(f"Final video: {out}")
    return 0


def cmd_make(args, s: Settings) -> int:
    """Everything after the script, in order: voice, captions, images, motion, final video."""
    from .assemble import assemble
    from .captions import make_captions
    from .providers import get_image, get_tts
    from .visuals import make_clips, make_images
    from .voice import narrate

    n, lang = args.number, args.lang
    print("[1/5] Voice ...")
    narrate(s, get_tts(s, lang), n, lang)
    print("[2/5] Captions ...")
    make_captions(s, n, lang)
    print("[3/5] Images (the slow part) ...")
    make_images(s, get_image(s), n, lang, redo=_parse_redo(args.redo))
    print("[4/5] Pan/zoom clips ...")
    make_clips(s, n, lang)
    print("[5/5] Final video ...")
    out = assemble(s, n, lang, music=args.music)
    print(f"Done! Watch: {out}")
    return 0


def cmd_costs(args, s: Settings) -> int:
    path = s.episode_dir(args.number, args.lang) / "costs.json"
    if not path.exists():
        print(f"No costs recorded yet at {path}")
        return 1
    ledger = CostLedger.load(path, args.number, args.lang)
    for e in ledger.entries:
        print(f"{e.at}  {e.step:8s} {e.provider}/{e.model}  ${e.cost_usd:.4f}  {e.usage}  {e.note}")
    print(f"By step: {ledger.by_step()}")
    print(f"Total: ${ledger.total_usd:.4f}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="ramayana", description="Ramayana channel pipeline")
    sub = p.add_subparsers(dest="cmd", required=True)

    e = sub.add_parser("episodes", help="List the master episode plan")
    e.add_argument("--kanda", choices=list(KANDA_NAMES))
    e.add_argument("--lang", choices=["en", "hi"], default="en")
    e.set_defaults(func=cmd_episodes)

    sh = sub.add_parser("show", help="Show one episode's plan")
    sh.add_argument("number", type=int)
    sh.set_defaults(func=cmd_show)

    v = sub.add_parser("validate", help="Check the episode list against the character sheet")
    v.set_defaults(func=cmd_validate)

    sc = sub.add_parser("script", help="Write the scene-by-scene script for one episode")
    sc.add_argument("number", type=int)
    sc.add_argument("--lang", choices=["en", "hi"], default="en")
    sc.add_argument("--minutes", type=float, help="Target runtime (default from the series bible)")
    sc.add_argument("--provider", help="Override LLM_PROVIDER (anthropic | openai_compat | mock)")
    sc.add_argument("--model", help="Override LLM_MODEL")
    sc.set_defaults(func=cmd_script)

    pr = sub.add_parser("prompt", help="Print the script-writing prompt to paste into any chat assistant (free)")
    pr.add_argument("number", type=int)
    pr.add_argument("--lang", choices=["en", "hi"], default="en")
    pr.add_argument("--minutes", type=float)
    pr.set_defaults(func=cmd_prompt)

    im = sub.add_parser("import", help="Build script.json from a hand-written draft (no API cost)")
    im.add_argument("number", type=int)
    im.add_argument("--lang", choices=["en", "hi"], default="en")
    im.add_argument("--draft", help="Path to the draft JSON (default: drafts/epNNN_xx.json)")
    im.add_argument("--author", default="manual", help="Who wrote it, recorded in the ledger")
    im.set_defaults(func=cmd_import)

    vo = sub.add_parser("voice", help="Narrate an episode's script.json (free, local TTS)")
    vo.add_argument("number", type=int)
    vo.add_argument("--lang", choices=["en", "hi"], default="en")
    vo.add_argument("--provider", help="Override TTS_PROVIDER_<LANG> (kokoro | indic_parler | mock)")
    vo.add_argument("--voice", help="Override TTS_VOICE_<LANG>")
    vo.add_argument("--force", action="store_true", help="Re-record every segment")
    vo.set_defaults(func=cmd_voice)

    vs = sub.add_parser("voice-samples", help="Render the same paragraph in several voices to pick one by ear")
    vs.add_argument("--lang", choices=["en", "hi"], default="en")
    vs.add_argument("--provider", help="TTS engine (default from .env)")
    vs.add_argument("--voices", default="af_heart,af_bella,bf_emma,am_michael,am_fenrir,bm_george,bm_fable",
                    help="Comma-separated voices (for indic_parler: speaker descriptions)")
    vs.set_defaults(func=cmd_voice_samples)

    im2 = sub.add_parser("images", help="Generate one still image per segment (free, local)")
    im2.add_argument("number", type=int)
    im2.add_argument("--lang", choices=["en", "hi"], default="en")
    im2.add_argument("--provider", help="Override IMAGE_PROVIDER (mflux_zimage | mock)")
    im2.add_argument("--redo", help="Re-roll these segment numbers with a new seed, e.g. --redo 5,7")
    im2.set_defaults(func=cmd_images)

    mo = sub.add_parser("motion", help="Turn each image into a pan/zoom clip (ffmpeg)")
    mo.add_argument("number", type=int)
    mo.add_argument("--lang", choices=["en", "hi"], default="en")
    mo.set_defaults(func=cmd_motion)

    pv = sub.add_parser("preview", help="Join clips + narration into a rough-cut preview.mp4")
    pv.add_argument("number", type=int)
    pv.add_argument("--lang", choices=["en", "hi"], default="en")
    pv.set_defaults(func=cmd_preview)

    ca = sub.add_parser("captions", help="Word-timed captions + title/lesson/outro cards (captions.ass)")
    ca.add_argument("number", type=int)
    ca.add_argument("--lang", choices=["en", "hi"], default="en")
    ca.add_argument("--rough", action="store_true", help="Skip Whisper; spread words evenly")
    ca.set_defaults(func=cmd_captions)

    asm = sub.add_parser("assemble", help="Build final.mp4: clips + captions + narration + ducked music")
    asm.add_argument("number", type=int)
    asm.add_argument("--lang", choices=["en", "hi"], default="en")
    asm.add_argument("--music", help="'none', or a music file (default: pick from music/tracks.yaml)")
    asm.set_defaults(func=cmd_assemble)

    mk = sub.add_parser("make", help="Voice + captions + images + motion + final video in one go")
    mk.add_argument("number", type=int)
    mk.add_argument("--lang", choices=["en", "hi"], default="en")
    mk.add_argument("--redo", help="Re-roll these segment images, e.g. --redo 5,7")
    mk.add_argument("--music", help="'none', or a music file (default: pick from music/tracks.yaml)")
    mk.set_defaults(func=cmd_make)

    c = sub.add_parser("costs", help="Show the cost ledger for an episode")
    c.add_argument("number", type=int)
    c.add_argument("--lang", choices=["en", "hi"], default="en")
    c.set_defaults(func=cmd_costs)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return args.func(args, Settings.from_env())
    except (ProviderError, KeyError, ValueError, FileNotFoundError, RuntimeError) as e:
        print(f"Error: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
