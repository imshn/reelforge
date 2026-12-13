# ReelForge

A desktop video editor where **local AI does the whole edit and you verify it**.

Drop in your footage (plus optional b-roll and music), write a brief like
*"45s Reel, punchy, hook in the first 2 seconds"*, and press **Edit with AI**.
Your local models transcribe the footage, pick the best moments, open on a hook,
cut pauses and filler words, add punch-in zooms, captions, b-roll, music with
ducking, reframe 16:9 → 9:16 onto the speaker, set colour and loudness, and build
the timeline. Every choice appears in a **Review** list with the reason behind it:
keep it, reject it, or re-prompt it ("tighten the middle", "more energy"). Then
fine-tune by hand on the timeline and export.

Nothing leaves your machine: speech recognition is whisper.cpp, decisions come
from a model you run in Ollama, and all video/audio maths is Rust.

Built for Reels, YouTube Shorts and long-form YouTube.

## What works today

| Area | Status |
|---|---|
| AI director: brief → edit plan → timeline, with reasons | Working (local LLM via Ollama, or the built-in director when no LLM is running) |
| Review mode: keep / reject / re-prompt each decision, revise the whole edit with a follow-up prompt | Working |
| Word-level transcript (whisper.cpp), captions burned in (Bold Pop, Clean, Karaoke) + `.srt` | Working (needs whisper.cpp + a model, see setup) |
| Jump cuts: pauses and filler words removed, cut on word boundaries | Working |
| Auto-reframe to 9:16 following the subject, smoothed like a camera operator | Working (model-free saliency tracker; see "next") |
| Punch-in zooms, hook title, transitions (dissolve, dip, flash, punch) | Working |
| B-roll placement (vision model describes your clips, director matches them to what's said) | Working (needs a vision model in Ollama for descriptions; falls back to file names) |
| Music bed with automatic ducking under speech, looping, fades | Working |
| Loudness to -14 LUFS (EBU R128) with -1 dBTP true-peak limiting | Working |
| Colour: auto exposure + looks (natural, punchy, warm, cool, cinematic, B&W), manual grade | Working |
| Timeline: split, trim, move (magnetic main track), ripple delete, snapping, undo/redo | Working |
| Preview with synced audio, scrubbing | Working (CPU renderer; see speed below) |
| Export H.264 / HEVC / hardware H.264 (VideoToolbox on Mac, NVENC on NVIDIA) / ProRes with BT.709 tags | Working |
| CLI for scripting and batch jobs | Working |

**Speed, honestly:** export renders on the CPU. On a 4-core cloud VM a 1080×1920 Reel
renders at about 7 fps (a 45 s Reel in about 3 minutes). An M-series Mac is
much faster, and the GPU path is the first item on the roadmap.

**Tested here:** all engine maths, the edit-plan contract, the LLM output mapping
(against a mock Ollama server), an end-to-end render, and the desktop app
(clicked through under a virtual display). **Not tested here:** a real Whisper
model and a real Ollama model (neither runs in the build machine), real audio
output, and macOS/Windows builds (CI builds and tests all three).

## Setup (macOS)

```bash
# 1. Tools
brew install ffmpeg whisper-cpp ollama rustup
rustup-init -y && source ~/.cargo/env

# 2. A Whisper model (large-v3-turbo is the best speed/quality trade-off)
mkdir -p ~/.reelforge/models
curl -L -o ~/.reelforge/models/ggml-large-v3-turbo.bin \
  https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-large-v3-turbo.bin

# 3. Local LLMs (start Ollama first: `ollama serve` or open the Ollama app)
ollama pull qwen2.5:7b      # editing decisions (use qwen2.5:14b with 32 GB RAM)
ollama pull qwen2.5vl:7b    # optional: describes your b-roll

# 4. Build
git clone https://github.com/imshn/reelforge && cd reelforge
cargo build --release
./target/release/reelforge doctor        # checks FFmpeg, Whisper, Ollama
./target/release/reelforge-studio        # the editor
```

Linux: install `ffmpeg libasound2-dev libxkbcommon-dev libxkbcommon-x11-0` and build
whisper.cpp from source.

## Setup (Windows)

Run these in **PowerShell** (winget comes with Windows 10/11):

```powershell
# 1. Tools
winget install Gyan.FFmpeg            # ffmpeg + ffprobe on PATH (includes x264, x265, SoX resampler)
winget install Ollama.Ollama          # local LLM server (starts in the tray)
winget install Rustlang.Rustup
winget install Microsoft.VisualStudio.2022.BuildTools --override "--quiet --wait --add Microsoft.VisualStudio.Workload.VCTools --includeRecommended"
# close and reopen PowerShell so PATH picks these up

# 2. whisper.cpp: download the Windows x64 zip (whisper-bin-x64.zip; the cuBLAS one if you
#    have an NVIDIA GPU) from https://github.com/ggml-org/whisper.cpp/releases,
#    unzip it to C:\tools\whisper, then point ReelForge at it:
setx REELFORGE_WHISPER "C:\tools\whisper\whisper-cli.exe"

# 3. A Whisper model
mkdir "$env:USERPROFILE\.reelforge\models" -Force
Invoke-WebRequest -OutFile "$env:USERPROFILE\.reelforge\models\ggml-large-v3-turbo.bin" `
  -Uri https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-large-v3-turbo.bin

# 4. Local LLMs
ollama pull qwen2.5:7b      # editing decisions (qwen2.5:14b if you have 32 GB RAM)
ollama pull qwen2.5vl:7b    # optional: describes your b-roll

# 5. Build and run (open a new PowerShell so REELFORGE_WHISPER is set)
git clone https://github.com/imshn/reelforge; cd reelforge
cargo build --release
.\target\release\reelforge.exe doctor          # checks FFmpeg, Whisper, Ollama
.\target\release\reelforge-studio.exe          # the editor
```

No Rust toolchain? Every CI run on GitHub builds Windows, macOS and Linux
binaries: open the repo's **Actions** tab, pick the latest green run, and
download `reelforge-windows` from *Artifacts*. You still need FFmpeg, whisper.cpp
and Ollama (steps 1 to 4).

On a laptop with an NVIDIA GPU, pick the **H264Hardware** codec in Export (NVENC)
for much faster encoding; on Apple Silicon it uses VideoToolbox. Exports default
to your Videos folder.


Settings by environment variable (all optional):
`REELFORGE_FFMPEG`, `REELFORGE_WHISPER` (whisper-cli path), `REELFORGE_WHISPER_MODEL`,
`REELFORGE_MODELS` (model folder), `OLLAMA_HOST`, `REELFORGE_LLM` (text model),
`REELFORGE_VLM` (vision model).

## Using the editor

1. Drop footage onto the window (or **+ Footage**, **+ B-roll**, **+ Music**).
2. Write the brief, pick the output (Reels/Shorts 1080×1920, YouTube 1080p/4K, square).
3. **Edit with AI.** The first run analyses each file (transcript, pauses, shot
   changes, where the subject is, loudness, beats).
4. **Review AI edit** tab: click a decision to jump to it; **Keep**, **Reject**
   (the timeline rebuilds instantly, and anything that depended on it goes too),
   or **Re-prompt** it. Use the box at the top for whole-edit changes.
5. Tweak by hand: drag clips, drag edges to trim, `S` split, `Delete` ripple
   delete, `Space` play, arrows step frames, `Cmd/Ctrl+Z` undo, `Ctrl+scroll` zoom.
   The **Inspector** edits the selected clip, captions, colour and loudness.
6. **Export.**

## Command line

```bash
# Footage + brief → finished video, saving the project and plan for review
reelforge auto talk.mp4 --broll city.mp4 food.mp4 --music beat.mp3 \
  --brief "45s Reel about saving money, punchy, hook in the first 2s" --save -o reel.mp4

# Step by step
reelforge analyze talk.mp4 --broll city.mp4 --music beat.mp3 -o talk.reelforge.json
reelforge direct talk.reelforge.json --brief "60s Short, energetic" -o talk.plan.json
reelforge review talk.plan.json --reject cut-3 zoom-2 --approve music
reelforge revise talk.reelforge.json talk.plan.json "tighten the middle, more energy"
reelforge render talk.reelforge.json --plan talk.plan.json -o reel.mp4
reelforge loudness reel.mp4
```

`--no-llm` uses the built-in director; `--model` picks an Ollama model;
`--whisper-json` reuses an existing whisper.cpp transcript.

## How it fits together

```
footage ──► analysis (Whisper words, pauses, energy, shots, subject path, beats, vision tags)
                │
brief ──► AI director (Ollama, JSON-schema constrained) ──► EDIT PLAN (reviewable decisions)
                                                              │ compile (deterministic)
                                                              ▼
                                         timeline ◄── your hand edits / review
                                                              │
                                    renderer (Rust maths) ──► FFmpeg encode ──► .mp4 + .srt
```

The **edit plan** is the contract between AI and engine: plain JSON, one
decision per cut/zoom/b-roll/music/caption/transition/colour/loudness choice,
each with a reason and a review status. See [docs/EDIT_PLAN.md](docs/EDIT_PLAN.md).
The maths is described in [docs/MATHS.md](docs/MATHS.md).

Crates:
- `crates/reelforge`: the engine (time, project, edit ops, plan, DSP, AI, render).
- `crates/reelforge-cli`: the `reelforge` command.
- `crates/reelforge-studio`: the desktop app (egui).

## Roadmap to beat CapCut / Premiere for this use case

1. **GPU renderer** (wgpu compute shaders for Lanczos, grading and compositing) and hardware decode with proxy files, for real-time 4K preview and 5 to 10x faster export.
2. **Edit by transcript**: delete words in the text, and the video cuts (Descript-style), plus speaker labels for podcasts.
3. **Face detection model** (ONNX) for multi-person reframing and two-shot podcasts, with active-speaker switching.
4. **Beat-synced editing**: snap cuts, zooms and b-roll to the music beats the analyser already finds; whoosh/hit SFX on transitions.
5. **Timeline polish**: waveforms, thumbnails, linked audio/video, multi-select, keyframes, J/K/L shuttle.
6. **Voice clean-up**: noise reduction (RNNoise) and voice EQ/compression, and auto colour match between cameras.
7. **More caption templates and animations**, brand kits, Devanagari and other scripts (captions use Inter, which covers Latin/Cyrillic/Greek today).
8. **Speed ramps, stabilisation, masks/chroma key.**
