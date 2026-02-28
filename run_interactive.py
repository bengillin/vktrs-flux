#!/usr/bin/env python3
"""
VKTRS-FLUX Interactive Runner

Run this on a RunPod GPU pod for an interactive workflow.
Mirrors the original Colab notebook experience but modernized for FLUX + RunPod.

Usage:
    # Minimal — just provide audio and let it rip
    python run_interactive.py --audio audio.mp3

    # Full control
    python run_interactive.py \
        --audio "https://youtube.com/watch?v=..." \
        --themes "dark fantasy art, moody lighting" "watercolor landscape, pastel" \
        --animation-mode img2img \
        --fps 12 \
        --height 768 --width 1360 \
        --whisper-model base \
        --audioreactive onset_strength \
        --project my_video \
        --captions \
        --upscale

    # Resume a previous project
    python run_interactive.py --project my_video --resume
"""

import argparse
import json
import sys
from pathlib import Path

from vktrs_core import (
    run_pipeline,
    load_storyboard,
    save_storyboard,
    DEFAULT_PARAMS,
    logger,
)


def parse_args():
    p = argparse.ArgumentParser(
        description="VKTRS-FLUX: Audio-reactive AI animation with FLUX on RunPod",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    # ── Required ──
    p.add_argument(
        "--audio",
        type=str,
        help="Path to audio file or YouTube URL",
    )

    # ── Project ──
    p.add_argument("--project", type=str, default=None,
                    help="Project name (default: auto-generated)")
    p.add_argument("--output-dir", type=str, default="./projects",
                    help="Root directory for projects (default: ./projects)")
    p.add_argument("--resume", action="store_true",
                    help="Resume from existing storyboard if available")

    # ── Themes ──
    p.add_argument("--themes", nargs="+", type=str, default=[],
                    help="Theme prompts to assign to scenes")

    # ── Generation params ──
    p.add_argument("--model", type=str, default="schnell",
                    choices=["schnell", "dev"],
                    help="FLUX model variant (default: schnell)")
    p.add_argument("--height", type=int, default=DEFAULT_PARAMS["height"])
    p.add_argument("--width", type=int, default=DEFAULT_PARAMS["width"])
    p.add_argument("--steps", type=int, default=DEFAULT_PARAMS["num_inference_steps"],
                    help="Inference steps (default: 4 for schnell)")
    p.add_argument("--guidance", type=float, default=DEFAULT_PARAMS["guidance_scale"],
                    help="Guidance scale (default: 0.0 for schnell)")
    p.add_argument("--cpu-offload", action="store_true",
                    help="Enable CPU offloading to save VRAM")

    # ── Animation ──
    p.add_argument("--animation-mode", type=str, default="variations_tsp",
                    choices=["variations", "variations_tsp", "img2img", "static"],
                    help="Animation mode (default: variations_tsp)")
    p.add_argument("--fps", type=int, default=DEFAULT_PARAMS["fps"])
    p.add_argument("--n-variations", type=int, default=DEFAULT_PARAMS["n_variations"],
                    help="Variations per scene (for variations mode)")
    p.add_argument("--image-consistency", type=float,
                    default=DEFAULT_PARAMS["image_consistency"],
                    help="0=ignore init, 1=identical (default: 0.75)")

    # ── Audio ──
    p.add_argument("--whisper-model", type=str, default="base",
                    choices=["tiny", "base", "small", "medium", "large"],
                    help="Whisper model size for transcription")
    p.add_argument("--audioreactive", type=str, default=None,
                    choices=["onset_strength", "rms", "spectral_centroid", "chroma_energy"],
                    help="Audio-reactive signal type (optional)")
    p.add_argument("--audioreactive-stem", type=str, default=None,
                    help="Path to isolated audio stem for reactivity signal")

    # ── Output ──
    p.add_argument("--captions", action="store_true",
                    help="Overlay transcribed text on frames")
    p.add_argument("--upscale", action="store_true",
                    help="2x Lanczos upscale on output video")
    p.add_argument("--prompt-lag", action="store_true", default=True,
                    help="Use previous scene text in prompts (default: True)")
    p.add_argument("--no-prompt-lag", action="store_false", dest="prompt_lag")
    p.add_argument("--regenerate", action="store_true",
                    help="Regenerate all init images even if they exist")

    # ── Config file ──
    p.add_argument("--config", type=str, default=None,
                    help="Path to JSON config file (overrides all other args)")

    return p.parse_args()


def main():
    args = parse_args()

    # If config file provided, use that directly
    if args.config:
        with open(args.config) as f:
            config = json.load(f)
        output = run_pipeline(config)
        print(f"\nDone! Video saved to: {output}")
        return

    # Validate
    if not args.audio and not args.resume:
        print("Error: --audio is required (unless --resume with --project)")
        sys.exit(1)

    # Build project dir
    project_name = args.project or f"vktrs_{Path(args.audio).stem}" if args.audio else "vktrs_resumed"
    project_dir = Path(args.output_dir) / project_name

    # If resuming, try to find audio from storyboard
    audio_source = args.audio
    if args.resume and not audio_source:
        sb_path = project_dir / "storyboard.yaml"
        if sb_path.exists():
            sb = load_storyboard(str(sb_path))
            audio_source = sb.get("params", {}).get("audio_path")
            if not audio_source:
                print("Error: Cannot resume — no audio path found in storyboard")
                sys.exit(1)
        else:
            print(f"Error: No storyboard found at {sb_path}")
            sys.exit(1)

    # Build config
    config = {
        "audio_source": audio_source,
        "project_dir": str(project_dir),
        "theme_prompts": args.themes,
        "params": {
            "model": args.model,
            "height": args.height,
            "width": args.width,
            "num_inference_steps": args.steps,
            "guidance_scale": args.guidance,
            "fps": args.fps,
            "n_variations": args.n_variations,
            "image_consistency": args.image_consistency,
            "whisper_model": args.whisper_model,
            "cpu_offload": args.cpu_offload,
            "animation_mode": args.animation_mode,
        },
        "prompt_lag": args.prompt_lag,
        "add_captions": args.captions,
        "upscale": args.upscale,
        "animation_mode": args.animation_mode,
        "resume": args.resume,
        "regenerate_init_images": args.regenerate,
    }

    if args.audioreactive:
        config["audioreactive"] = {
            "signal_type": args.audioreactive,
        }
        if args.audioreactive_stem:
            config["audioreactive"]["audio_path"] = args.audioreactive_stem

    # Print summary
    print("=" * 60)
    print("VKTRS-FLUX Pipeline")
    print("=" * 60)
    print(f"  Audio:      {audio_source}")
    print(f"  Project:    {project_dir}")
    print(f"  Model:      FLUX.1 {args.model}")
    print(f"  Resolution: {args.width}x{args.height}")
    print(f"  FPS:        {args.fps}")
    print(f"  Animation:  {args.animation_mode}")
    print(f"  Steps:      {args.steps}")
    if args.themes:
        print(f"  Themes:     {', '.join(args.themes)}")
    if args.audioreactive:
        print(f"  Reactive:   {args.audioreactive}")
    print("=" * 60)
    print()

    # Run
    output = run_pipeline(config)
    print()
    print("=" * 60)
    print(f"Done! Video saved to: {output}")
    print(f"Storyboard:          {project_dir / 'storyboard.yaml'}")
    print("=" * 60)


if __name__ == "__main__":
    main()
