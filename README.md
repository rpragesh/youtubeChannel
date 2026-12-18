# The Katha Vachak: Ramayana pipeline

A mostly automated pipeline for a faceless YouTube series that retells the
Valmiki Ramayana, one episode at a time, in English and Hindi. A human
reviews every episode before it goes public.

## Status

| Step | What | State |
|---|---|---|
| 1 | Episode planner: master list across all 7 Kandas | Done: 92 episodes in `data/episodes.yaml` |
| 2 | Script writer: scene-by-scene JSON | Done: `ramayana script N` (API) or `ramayana import N` (free). Episode 1 English draft written |
| 3 | Voice (TTS) | Done: `ramayana voice N` (free, local: Kokoro for English, Indic Parler-TTS for Hindi) |
| 4 | Visuals (images + free pan/zoom) | Done: `ramayana images N`, `motion N`, `preview N` (or `make N` for all) |
| 5 | Captions + on-screen cards | Done: `ramayana captions N` (mlx-whisper word timing) |
| 6 | Assembly: music with ducking, final.mp4 | Done: `ramayana assemble N` |
| 7-10 | Shorts, metadata, upload, scheduler | Not started |

## Setup

Use **Python 3.10 to 3.12** (the voice libraries don't support 3.13 yet).
On a Mac: `brew install python@3.12`, then:

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
cp .env.example .env      # then fill in a key (see below)
pytest                    # runs fully offline
```

Script writing uses Claude by default. Either run `ant auth login` once
(browser sign-in, no key to copy) or put `ANTHROPIC_API_KEY=` in `.env`.
To use a free model instead, set `LLM_PROVIDER=openai_compat` and point
`OPENAI_COMPAT_BASE_URL` at Gemini's free tier, Groq, or a local Ollama.
`LLM_PROVIDER=mock` runs everything with placeholder text and no key.

**This repository is public.** `.env` is git-ignored; never commit keys.

## Free path: no API bill

The Claude API is billed separately from a Claude chat plan. To write
scripts at no extra cost, write them in a chat instead and import them:

```bash
ramayana prompt 1 > prompt.txt        # the exact prompt + JSON schema the API would get
# paste it into Claude (or any chat assistant), save the JSON reply as drafts/ep001_en.json
ramayana import 1                     # validates it and builds output/ep001_en/script.json at $0
```

Drafts in `drafts/` are committed, so each episode's text is reviewed in a
PR like code. `drafts/ep001_en.json` (episode 1, English) was written this way.

## Narrator voice (step 3)

Free and local; model weights download from Hugging Face on first use.

```bash
brew install espeak-ng            # needed by Kokoro
pip install -e ".[voice]"         # English (Kokoro, Apache 2.0)
pip install -e ".[hindi]"         # Hindi (Indic Parler-TTS, Apache 2.0)

ramayana voice-samples            # same paragraph in 7 English voices -> output/voice_samples/
ramayana voice 1                  # narrate episode 1 -> output/ep001_en/narration.wav
```

`ramayana voice` writes one WAV per segment plus `narration.wav`, then puts
the real measured timings back into `script.json`. Unchanged segments are
reused, so after editing one line only that line is re-recorded.
Mispronounced names: add a respelling to `config/pronunciation.yaml`.

If you see `module 'torch.jit' has no attribute 'script'`, your PyTorch is
2.16 or newer. Re-run `pip install -e ".[voice]"`, which installs a
compatible version.

Licences: Kokoro and Indic Parler-TTS are Apache 2.0 (commercial use OK).
Deliberately not used: Coqui XTTS-v2 and Meta MMS (non-commercial
licences), edge-tts and macOS system voices (no clear commercial
permission).

## Visuals (step 4)

Free and local. Images come from **Z-Image Turbo** (Apache 2.0) through
**mflux** on Apple Silicon; motion is ffmpeg pan/zoom. Install once:

```bash
brew install ffmpeg uv
uv tool install mflux          # then open a NEW Terminal window
```

The first image downloads the 4-bit Z-Image model from Hugging Face (a few GB;
about 20-40 minutes on a typical home connection). mflux's own download and
step progress bars are shown, so you can see it moving. The pipeline turns off
Hugging Face's "xet" downloader for mflux (`HF_HUB_DISABLE_XET=1`) because it
can fail with `CAS Client Error ... error decoding response body`, and it
retries a failed download once. If the download still fails, run the same
command again: finished parts are kept.

Make a whole episode after the script (voice, images, motion, preview):

```bash
cd ~/AI/youtube/youtubeChannel && source .venv/bin/activate
ramayana import 1
ramayana make 1                # slow: ~1-2 min per image, ~20 images
open output/ep001_en/preview.mp4
```

Or step by step: `ramayana images 1`, `ramayana motion 1`,
`ramayana preview 1`. Don't like a picture? Look in
`output/ep001_en/images/`, note the number (`seg_05.png` is 5) and re-roll
it with a new seed: `ramayana images 1 --redo 5` (several: `--redo 5,7,12`),
then `ramayana motion 1 && ramayana preview 1`.

The first image run downloads the model (several GB). Defaults suit a 16 GB
Mac (4-bit weights, low-RAM mode); see `.env.example` to change them.
The preview has no captions, music or title text yet (steps 5-6).

## Captions, music and the final video (steps 5-6)

One-time setup:

```bash
cd ~/AI/youtube/youtubeChannel && source .venv/bin/activate
git pull
pip install -e ".[captions]"          # mlx-whisper, for exact word timing
cp music/tracks.example.yaml music/tracks.yaml
```

Music: in YouTube Studio open **Audio library**, filter **Attribution not
required**, download 2-4 tracks (calm/reflective and epic/tense), put the
files in the `music/` folder, and edit `music/tracks.yaml` so each entry's
`file:` matches a file name. Each episode picks the track whose moods fit
its scenes. The `music/` folder never goes to GitHub.

Make the finished episode:

```bash
ramayana make 1                       # voice, captions, images, motion, final video
open output/ep001_en/final.mp4
```

If images already exist they are reused, so this is quick the second time.
`ramayana make 1 --music none` skips music. `output/ep001_en/credits.txt`
holds any music credit to paste into the description.

Music risk: only use tracks you have a clear licence for. Film/TV songs,
bhajan recordings and many "free music" site tracks trigger Content ID
claims that send your ad revenue to someone else.

## Commands

```bash
ramayana episodes                 # the whole plan, by Kanda (--lang hi for Hindi titles)
ramayana show 10                  # one episode's beat, hook, notes, review flags
ramayana validate                 # check the plan against the character sheet
ramayana script 1                 # write episode 1 in English -> output/ep001_en/script.json
ramayana script 1 --lang hi       # Hindi narration (image prompts stay English)
ramayana script 1 --provider mock # dry run, no API call
ramayana prompt 1                 # print the prompt for the free path
ramayana import 1                 # build script.json from drafts/ep001_en.json
ramayana voice 1                  # narrate episode 1 (free, local)
ramayana voice-samples            # compare narrator voices
ramayana images 1 [--redo 5,7]    # one still per segment
ramayana motion 1                 # pan/zoom clips
ramayana preview 1                # rough-cut preview.mp4 (no captions/music)
ramayana captions 1               # word-timed captions + title/lesson/outro cards
ramayana assemble 1               # final.mp4 with captions and ducked music
ramayana make 1                   # voice + captions + images + motion + final.mp4
ramayana costs 1                  # per-episode API spend
```

## What's where

- `config/series_bible.yaml`: tone, structure, signature lines (intro, title
  card, lesson, outro), the locked art style. Edit creative rules here.
- `config/characters.yaml`: fixed look for every character, pasted into
  every image prompt so characters stay consistent.
- `config/pricing.yaml`: API prices for the cost ledger. Prices change;
  update them when you change vendors.
- `data/episodes.yaml`: the master episode list (step 1).
- `src/ramayana/providers/`: swappable LLM / TTS / image / video interfaces.
- `src/ramayana/script/`: the script writer (step 2).
- `output/epNNN_xx/`: generated files per episode and language
  (`script.json`, `costs.json`). Git-ignored.

## The script file

`script.json` is a timeline of segments. The writer inserts the fixed
signature segments so they never drift:

`hook` (cold open) → `intro` line → `title_card` → `story` scenes →
`closing` (cliffhanger or reflection) → `lesson` → `outro`

Each segment has the narration, an English scene description, a
`full_image_prompt` (scene + character looks + locked style + diya motif),
a negative prompt, mood, camera move for pan/zoom, duration and start time
(estimated from speaking rate). `shorts` lists 2-3 moments for 9:16 clips.
`review_flags` lists anything a human should check, and `status` stays
`draft` until you approve it.

If a draft lands outside 6-10 minutes, the writer asks the model for one
revision and records both calls in the cost ledger.

## Policy and risk notes

- **Inauthentic content:** narrated slideshows are exactly what YouTube's
  policy targets. What protects the channel is original, strong writing, a
  consistent original art style, and your real review and edits of each
  script. Don't publish scripts unedited, and don't batch-publish.
- **Sensitive episodes:** entries with `review:` (Ahalya, Shurpanakha,
  Vali, the fire ordeal, and the whole Uttara Kanda, especially Shambuka)
  need your judgement before they go out.
- **Retellings:** narration follows Valmiki. Where viewers expect the TV or
  Ramcharitmanas version (Lakshmana rekha, Ahalya as stone, Shabari's
  berries), the script adds one line saying so.
- **Art style:** prompts never name living artists, studios, TV shows or
  comic brands.
- **Not made for kids**, synthetic-media disclosure on upload, uploads as
  private: handled at the upload step (9).
