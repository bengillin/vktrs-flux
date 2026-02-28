# VKTRS-FLUX

Audio-reactive AI music video generation with **FLUX.1** on your own GPU.

Drop in a song, get back a music video. Whisper transcribes lyrics, a local LLM builds the creative direction, and FLUX generates the frames — all running locally or on RunPod.

## Origin Story

This project traces back to a workflow where song lyrics were used to prompt images in Midjourney via Discord, then manually stitched together as clips on a Premiere Pro timeline to create music videos ([original video](https://www.youtube.com/watch?v=WJaxFbdjm8c)).

AI researcher [David Marx](https://github.com/dmarx) automated that concept into [Video Killed The Radio Star](https://github.com/dmarx/video-killed-the-radio-star) — a Python notebook that programmatically generates and sequences AI images to music.

VKTRS-FLUX modernizes that foundation: replacing Stability AI with FLUX.1, adding world elements for visual consistency, camera/cinematography controls, section-aware storyboarding, audio-reactive animation, and multi-platform export.

## Features

- **Whisper transcription** — automatic lyrics + timing extraction
- **Local LLM creative analysis** — auto-generates visual themes, world elements (5Ws), and camera settings from your lyrics (Qwen 3B / Llama 8B, runs then unloads before FLUX)
- **FLUX.1 schnell/dev** — fast 4-step or quality 20+ step image generation
- **World elements** — consistent characters, locations, props across scenes (who/what/when/where/why)
- **Camera & cinematography** — film stock, lens type, depth of field, grain
- **Section-aware storyboarding** — verse/chorus/bridge detection with per-section style overrides
- **Animation modes** — variations, variations + TSP sorting, img2img, static
- **Audio-reactive** — onset strength, RMS, spectral centroid drive visual intensity
- **Stem separation** — isolate drums/bass/vocals for targeted reactivity (via Demucs)
- **Multi-platform export** — YouTube, Instagram Reels, TikTok presets
- **Three ways to run** — Jupyter notebook, CLI, or RunPod serverless

## Quickstart

### Jupyter Notebook (recommended for first run)

```bash
pip install -r requirements.txt
jupyter notebook VKTRS_FLUX.ipynb
```

### CLI

```bash
# Minimal — audio in, video out
python run_interactive.py --audio song.mp3

# Full control
python run_interactive.py \
    --audio song.mp3 \
    --themes "dark fantasy art, moody lighting" "watercolor landscape" \
    --model schnell \
    --fps 12 \
    --animation-mode variations_tsp \
    --audioreactive onset_strength \
    --project my_video
```

### RunPod Serverless

Deploy `handler.py` as a RunPod serverless endpoint. See the handler docstring for the full job input schema.

## Requirements

- Python 3.10+
- CUDA GPU with bf16 support (RTX 3090+, A100, L40, etc.)
- ~12GB VRAM for schnell, ~24GB for dev
- FFmpeg (for video compilation)

## How It Works

1. **Transcribe** — Whisper extracts lyrics with word-level timestamps
2. **Analyze** — Audio structure analysis (tempo, beats, onsets, segments)
3. **Creative context** — Local LLM suggests visual themes, world elements, camera settings
4. **Storyboard** — Scenes created from transcript segments, grouped into sections
5. **Anchor images** — FLUX generates a key frame per scene
6. **Animate** — Variations/img2img produce frame sequences per scene
7. **Compile** — FFmpeg stitches frames to audio with optional captions and platform exports

## Configuration

All settings live in the notebook's config cell or CLI flags. Key options:

| Setting | Default | Description |
|---------|---------|-------------|
| `flux_model` | `schnell` | `schnell` (fast, 4-step) or `dev` (quality, 20+ step) |
| `aspect_ratio` | `16:9` | Also: `9:16`, `4:3`, `1:1`, `21:9`, `3:2` |
| `animation_mode` | `variations_tsp` | `variations`, `variations_tsp`, `img2img`, `static` |
| `fps` | `12` | Frames per second |
| `n_variations` | `5` | Frames generated per scene |
| `image_consistency` | `0.75` | 0 = wild, 1 = nearly identical |
| `llm_model` | `qwen-3b` | `llama-8b`, `qwen-7b`, `qwen-3b`, or `none` |
| `use_camera` | `True` | Film stock, lens, DOF, grain in prompts |

## License

MIT — based on [VKTRS](https://github.com/dmarx/video-killed-the-radio-star) by David Marx.
