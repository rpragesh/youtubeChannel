"""Pipeline step 5: word-timed captions and on-screen cards.

Word times come from Whisper (mlx-whisper on Apple Silicon) run on each
narrated segment, then lined up with the real script words, so names are
always spelled as in the script. Without Whisper, words are spread over
each segment's audio by length (rougher, but usable).

Writes output/epNNN_xx/captions.json (words + phrases) and captions.ass
(captions, title card, lesson and outro text), which assembly burns in.
"""

from __future__ import annotations

import difflib
import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path

from .audio import wav_info
from .config import Settings, load_bible
from .planner.episodes import load_episodes
from .script.models import EpisodeScript
from .voice import SEGMENT_PAUSE_SEC

MAX_PHRASE_CHARS = 42
MAX_PHRASE_WORDS = 8
FONTS = {"en": "Palatino", "hi": "Kohinoor Devanagari"}   # both ship with macOS


@dataclass
class Word:
    text: str
    start: float
    end: float


# ------------------------------------------------------------------ timing
class Aligner:
    """Returns [(word, start, end)] for one audio file, times relative to the file."""

    name = "base"

    def words(self, wav: Path, language: str) -> list[tuple[str, float, float]]:
        raise NotImplementedError


class WhisperAligner(Aligner):
    name = "mlx-whisper"
    REPO = "mlx-community/whisper-large-v3-turbo"

    def __init__(self):
        import mlx_whisper  # noqa: F401  (raises ImportError if missing)

        self.mlx_whisper = mlx_whisper

    def words(self, wav, language):
        out = self.mlx_whisper.transcribe(str(wav), path_or_hf_repo=self.REPO, word_timestamps=True,
                                          language=language, verbose=None)
        return [(w["word"].strip(), float(w["start"]), float(w["end"]))
                for s in out.get("segments", []) for w in s.get("words", [])]


def get_aligner() -> Aligner | None:
    try:
        return WhisperAligner()
    except ImportError:
        return None


def _norm(w: str) -> str:
    return re.sub(r"[^\w]", "", w.lower())


def align_words(script_words: list[str], heard: list[tuple[str, float, float]], speech_sec: float) -> list[Word]:
    """Give every script word a time, using Whisper's words where they match."""
    n = len(script_words)
    starts: list[float | None] = [None] * n
    ends: list[float | None] = [None] * n
    sm = difflib.SequenceMatcher(a=[_norm(w) for w in script_words], b=[_norm(w[0]) for w in heard], autojunk=False)
    for a, b, size in sm.get_matching_blocks():
        for k in range(size):
            starts[a + k], ends[a + k] = heard[b + k][1], heard[b + k][2]
    # Fill gaps (names Whisper misheard, respelled words) by interpolation, weighted by length.
    i = 0
    while i < n:
        if starts[i] is not None:
            i += 1
            continue
        j = i
        while j < n and starts[j] is None:
            j += 1
        t0 = ends[i - 1] if i > 0 and ends[i - 1] is not None else 0.0
        t1 = starts[j] if j < n and starts[j] is not None else speech_sec
        weights = [max(1, len(w)) for w in script_words[i:j]]
        total = sum(weights)
        t = t0
        for k, wgt in zip(range(i, j), weights):
            d = (t1 - t0) * wgt / total
            starts[k], ends[k] = t, t + d
            t += d
        i = j
    return [Word(w, round(s, 3), round(max(e, s + 0.05), 3)) for w, s, e in zip(script_words, starts, ends)]


def group_phrases(words: list[Word]) -> list[Word]:
    """Short, balanced caption phrases that break at punctuation where possible."""
    clauses: list[list[Word]] = []
    cur: list[Word] = []
    for w in words:
        cur.append(w)
        if re.search(r"[.!?;:।\"”]$", w.text) or (w.text.endswith(",") and len(cur) >= 4):
            clauses.append(cur)
            cur = []
    if cur:
        clauses.append(cur)

    phrases: list[Word] = []
    for clause in clauses:
        text_len = len(" ".join(w.text for w in clause))
        k = max(-(-text_len // MAX_PHRASE_CHARS), -(-len(clause) // MAX_PHRASE_WORDS))
        target = text_len / k
        chunk: list[Word] = []
        for w in clause:
            chunk.append(w)
            if len(phrases_text := " ".join(x.text for x in chunk)) >= target and k > 1:
                phrases.append(Word(phrases_text, chunk[0].start, chunk[-1].end))
                chunk, k = [], k - 1
        if chunk:
            phrases.append(Word(" ".join(x.text for x in chunk), chunk[0].start, chunk[-1].end))
    # Hold each phrase until the next starts (no flicker), but not more than 0.6s past its last word.
    for a, b in zip(phrases, phrases[1:]):
        a.end = round(min(b.start, a.end + 0.6), 3)
    return phrases


# --------------------------------------------------------------------- ASS
def _ass_time(t: float) -> str:
    cs = int(round(t * 100))
    h, cs = divmod(cs, 360000)
    m, cs = divmod(cs, 6000)
    s, cs = divmod(cs, 100)
    return f"{h}:{m:02d}:{s:02d}.{cs:02d}"


def _ass_text(t: str) -> str:
    return t.replace("\\", "/").replace("{", "(").replace("}", ")").replace("\n", "\\N")


def build_ass(language: str, phrases: list[Word], cards: list[tuple[float, float, str, str]]) -> str:
    font = FONTS.get(language, "Palatino")
    gold, white, black = "&H006AC4E8", "&H00FFFFFF", "&H00000000"
    head = f"""[Script Info]
ScriptType: v4.00+
PlayResX: 1920
PlayResY: 1080
WrapStyle: 0
ScaledBorderAndShadow: yes

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Caption,{font},64,{white},{white},{black},&H80000000,1,0,0,0,100,100,0,0,1,3.5,1.5,2,160,160,70,1
Style: Kicker,{font},50,{gold},{gold},{black},&H80000000,0,0,0,0,100,100,4,0,1,3,1,5,160,160,0,1
Style: Title,{font},96,{gold},{gold},{black},&H80000000,1,0,0,0,100,100,0,0,1,4,2,5,160,160,0,1
Style: Lesson,{font},64,{white},{white},{black},&H80000000,0,1,0,0,100,100,0,0,1,3.5,1.5,5,220,220,0,1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""
    lines = []
    fade = "{\\fad(600,600)}"
    for start, end, style, text in cards:
        lines.append(f"Dialogue: 1,{_ass_time(start)},{_ass_time(end)},{style},,0,0,0,,{fade}{_ass_text(text)}")
    for p in phrases:
        lines.append(f"Dialogue: 0,{_ass_time(p.start)},{_ass_time(p.end)},Caption,,0,0,0,,{_ass_text(p.text)}")
    return head + "\n".join(lines) + "\n"


# ------------------------------------------------------------------- driver
def make_captions(settings: Settings, number: int, language: str, aligner: Aligner | None = "auto", progress=print) -> Path:
    ep_dir = settings.episode_dir(number, language)
    script = EpisodeScript.model_validate_json((ep_dir / "script.json").read_text(encoding="utf-8"))
    if not all(s.audio_file for s in script.segments):
        raise FileNotFoundError(f"No narration yet. Run `ramayana voice {number}` first.")
    if aligner == "auto":
        aligner = get_aligner()
    method = aligner.name if aligner else "proportional (install mlx-whisper for exact timing)"
    progress(f"  timing words with {method}")
    bible = load_bible(settings.config_dir)
    episodes = {e.number: e for e in load_episodes(settings.data_dir)}

    all_words: list[Word] = []
    phrases: list[Word] = []
    cards: list[tuple[float, float, str, str]] = []
    for seg in script.segments:
        start, end = seg.start_sec, seg.start_sec + seg.duration_sec
        if seg.kind == "title_card":
            kicker = bible["structure"]["title_card"][language].split(":")[0].format(number=number)
            cards += [(start, end, "Kicker", kicker + "\n\n\n\n"), (start, end, "Title", script.title)]
            continue
        if seg.kind == "lesson":
            cards.append((start + 1.0, end, "Lesson", seg.on_screen_text))
            continue  # the lesson card replaces captions here
        if seg.kind == "outro":
            nxt = episodes.get(number + 1)
            channel = bible.get("channel", {}).get("name", "")
            cards.append((start, end, "Title", channel))
            if nxt:
                label = "अगला भाग" if language == "hi" else "Next"
                cards.append((start, end, "Kicker", f"\n\n\n\n{label}: {nxt.title_for(language)}"))
            continue
        wav = ep_dir / seg.audio_file
        _, audio_sec = wav_info(wav)
        speech = max(0.1, min(audio_sec, seg.duration_sec - SEGMENT_PAUSE_SEC))
        script_words = seg.narration.split()
        heard = aligner.words(wav, language) if aligner else []
        words = align_words(script_words, heard, speech)
        for w in words:
            w.start, w.end = round(w.start + start, 3), round(w.end + start, 3)
        all_words += words
        phrases += group_phrases(words)

    data = {"method": method, "words": [asdict(w) for w in all_words], "phrases": [asdict(p) for p in phrases]}
    (ep_dir / "captions.json").write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
    ass = ep_dir / "captions.ass"
    ass.write_text(build_ass(language, phrases, cards), encoding="utf-8")
    return ass
