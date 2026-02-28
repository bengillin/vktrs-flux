"""
VKTRS-FLUX RunPod Serverless Handler

Processes jobs submitted to a RunPod serverless endpoint.
Accepts a config dict, runs the VKTRS pipeline, and returns the output video URL.

Deploy with the accompanying Dockerfile.
"""

import json
import os
import shutil
import tempfile
import time
from pathlib import Path

import runpod

from vktrs_core import run_pipeline, load_storyboard

# ─────────────────────────────────────────────
# Pre-warm: Load FLUX model into GPU on cold start
# ─────────────────────────────────────────────

MODEL_CACHE = os.environ.get("MODEL_CACHE", "/runpod-vol/models")
OUTPUT_ROOT = os.environ.get("OUTPUT_ROOT", "/runpod-vol/outputs")


def handler(job: dict) -> dict:
    """
    RunPod serverless handler.

    Expected job["input"] keys:

        audio_source: str
            Path to audio file (on the pod volume) OR a YouTube URL.

        theme_prompts: list[str]
            Style prompts to rotate across scenes.
            Example: ["cinematic dark fantasy", "watercolor dreamscape"]

        params: dict (optional)
            Override any default params. Common overrides:
                fps: int (default 12)
                height: int (default 768)
                width: int (default 1360)
                num_inference_steps: int (default 4)
                whisper_model: str (default "base")
                model: str (default "schnell")
                animation_mode: str (default "variations_tsp")
                    Options: "variations", "variations_tsp", "img2img", "static"
                n_variations: int (default 5, for variations mode)
                image_consistency: float (default 0.75, 0=ignore init, 1=identical)

        prompt_lag: bool (optional, default True)
            Extend each scene's prompt with text from the previous scene.

        add_captions: bool (optional, default False)
            Overlay transcribed text on frames.

        upscale: bool (optional, default False)
            2x Lanczos upscale on final video.

        animation_mode: str (optional, default "variations_tsp")
            Default animation mode for all scenes.

        audioreactive: dict (optional)
            signal_type: str - "onset_strength", "rms", "spectral_centroid", "chroma_energy"
            audio_path: str  - Path to audio/stem to drive reactivity (defaults to main audio)

        resume: bool (optional, default False)
            If True and a storyboard.yaml exists in the project dir, resume from it.

        project_name: str (optional)
            Name for the project folder. Defaults to unix timestamp.

    Returns:
        dict with:
            output_video: str - Path to the output video file
            storyboard: str  - Path to the storyboard YAML
            scenes_count: int
            duration_seconds: float
    """
    job_input = job["input"]
    job_id = job.get("id", str(int(time.time())))

    project_name = job_input.get("project_name", f"vktrs_{job_id}")
    project_dir = Path(OUTPUT_ROOT) / project_name

    # Build pipeline config from job input
    config = {
        "audio_source": job_input["audio_source"],
        "project_dir": str(project_dir),
        "theme_prompts": job_input.get("theme_prompts", []),
        "params": job_input.get("params", {}),
        "prompt_lag": job_input.get("prompt_lag", True),
        "add_captions": job_input.get("add_captions", False),
        "upscale": job_input.get("upscale", False),
        "animation_mode": job_input.get("animation_mode", "variations_tsp"),
        "audioreactive": job_input.get("audioreactive"),
        "resume": job_input.get("resume", False),
        "regenerate_init_images": job_input.get("regenerate_init_images", False),
    }

    try:
        output_path = run_pipeline(config)

        storyboard_path = str(project_dir / "storyboard.yaml")
        storyboard = load_storyboard(storyboard_path)

        return {
            "output_video": output_path,
            "storyboard": storyboard_path,
            "project_dir": str(project_dir),
            "scenes_count": len(storyboard.get("scenes", [])),
            "duration_seconds": storyboard.get("audio_analysis", {}).get("duration", 0),
        }

    except Exception as e:
        return {"error": str(e), "project_dir": str(project_dir)}


# ─────────────────────────────────────────────
# Entry point
# ─────────────────────────────────────────────

if __name__ == "__main__":
    runpod.serverless.start({"handler": handler})
