"""
VKTRS-FLUX: Video Killed The Radio Star — FLUX Edition
Core library for audio-reactive AI animation generation.

Modernized from David Marx's VKTRS notebook (MIT License).
Replaces Stability AI SDK + SD 1.x with FLUX.1 schnell on RunPod.
"""

import copy
import gc
import io
import json
import logging
import os
import re
import subprocess
import time
import warnings
from collections import defaultdict
from itertools import chain, cycle
from pathlib import Path
from typing import Optional, Union

import librosa
import numpy as np
import torch
import yaml
from omegaconf import OmegaConf, DictConfig
from PIL import Image, ImageDraw, ImageFont
from scipy.spatial.distance import pdist, squareform
from tqdm import tqdm

logger = logging.getLogger("vktrs-flux")
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

# ─────────────────────────────────────────────
# Constants
# ─────────────────────────────────────────────

FLUX_MODELS = {
    "schnell": "black-forest-labs/FLUX.1-schnell",
    "dev": "black-forest-labs/FLUX.1-dev",
}

# Aspect-ratio presets — (width, height) at ~1 megapixel
# FLUX works best when both dims are multiples of 16.
ASPECT_RATIOS = {
    "16:9":  (1360, 768),
    "9:16":  (768, 1360),
    "4:3":   (1184, 880),
    "3:4":   (880, 1184),
    "1:1":   (1024, 1024),
    "21:9":  (1536, 656),
    "9:21":  (656, 1536),
    "3:2":   (1248, 832),
    "2:3":   (832, 1248),
}

DEFAULT_PARAMS = {
    "fps": 12,
    "aspect_ratio": "16:9",       # ← key setting; controls ALL image dims
    "num_inference_steps": 4,
    "guidance_scale": 0.0,
    "max_sequence_length": 256,
    "model": "schnell",
    "negative_prompt": "",
    "n_variations": 5,
    "image_consistency": 0.75,
    "whisper_model": "base",
}


# ─────────────────────────────────────────────
# Segment Types  (ported from radiostar)
# ─────────────────────────────────────────────

SEGMENT_TYPES = ["verse", "chorus", "bridge", "intro", "outro", "instrumental", "spoken"]

# Section header patterns for auto-detection
_SECTION_PATTERNS = {
    "intro":   r"(?i)^\[?\s*(intro)\s*\]?$",
    "outro":   r"(?i)^\[?\s*(outro)\s*\]?$",
    "chorus":  r"(?i)^\[?\s*(chorus|hook|refrain)\s*\]?$",
    "bridge":  r"(?i)^\[?\s*(bridge|breakdown|interlude)\s*\]?$",
    "verse":   r"(?i)^\[?\s*(verse\s*\d*)\s*\]?$",
}

SEGMENT_COLORS = {
    "verse":        "#3B82F6",  # blue
    "chorus":       "#8B5CF6",  # purple
    "bridge":       "#F97316",  # orange
    "intro":        "#10B981",  # green
    "outro":        "#EF4444",  # red
    "instrumental": "#6B7280",  # gray
    "spoken":       "#F59E0B",  # amber
}

# Visual hints per segment type — appended to prompts for smarter generation
SEGMENT_VISUAL_HINTS = {
    "verse":        "narrative scene, grounded composition",
    "chorus":       "high energy, vibrant, dynamic movement, bold composition",
    "bridge":       "transitional atmosphere, shifting mood, ethereal",
    "intro":        "establishing shot, wide angle, atmospheric",
    "outro":        "fading, reflective, winding down",
    "instrumental": "abstract visuals, flowing shapes, pure atmosphere",
    "spoken":       "intimate close-up, direct address, cinematic",
}


# ─────────────────────────────────────────────
# Camera Settings  (ported from radiostar)
# ─────────────────────────────────────────────

FILM_STOCKS = {
    "kodak-vision3-500t":  "shot on Kodak Vision3 500T, warm tungsten tones, cinematic grain",
    "kodak-vision3-250d":  "shot on Kodak Vision3 250D, natural daylight color, fine grain",
    "kodak-vision3-50d":   "shot on Kodak Vision3 50D, ultra-fine grain, vivid color",
    "kodak-ektachrome":    "shot on Kodak Ektachrome, saturated colors, slide film look",
    "fuji-eterna-500t":    "shot on Fuji Eterna 500T, cool blue-green tones, subtle grain",
    "fuji-provia":         "shot on Fuji Provia, vivid saturated colors, fine detail",
    "ilford-hp5":          "shot on Ilford HP5 Plus, black and white, classic contrast, visible grain",
    "cinestill-800t":      "shot on CineStill 800T, halation glow on highlights, neon-friendly",
    "none":                "",
}

LENS_TYPES = {
    "wide":         "wide-angle lens, expansive field of view, slight barrel distortion",
    "standard":     "standard 50mm lens, natural perspective",
    "portrait":     "85mm portrait lens, shallow depth of field, soft bokeh background",
    "telephoto":    "telephoto lens, compressed perspective, shallow depth of field",
    "macro":        "macro lens, extreme close-up detail",
    "anamorphic":   "anamorphic lens, horizontal lens flares, cinematic widescreen",
    "none":         "",
}

DEPTH_OF_FIELD = {
    "shallow": "shallow depth of field, soft blurred background",
    "medium":  "medium depth of field",
    "deep":    "deep focus, everything sharp",
    "none":    "",
}

GRAIN_INTENSITY = {
    "none":   "",
    "light":  "subtle film grain",
    "medium": "visible film grain, analog texture",
    "heavy":  "heavy film grain, raw analog aesthetic",
}

DEFAULT_CAMERA = {
    "film_stock": "none",
    "lens_type": "none",
    "depth_of_field": "none",
    "grain_intensity": "none",
}


def build_camera_prompt(camera: dict) -> str:
    """Build a prompt suffix from camera settings."""
    parts = []
    fs = camera.get("film_stock", "none")
    if fs in FILM_STOCKS and FILM_STOCKS[fs]:
        parts.append(FILM_STOCKS[fs])

    lt = camera.get("lens_type", "none")
    if lt in LENS_TYPES and LENS_TYPES[lt]:
        parts.append(LENS_TYPES[lt])

    dof = camera.get("depth_of_field", "none")
    if dof in DEPTH_OF_FIELD and DEPTH_OF_FIELD[dof]:
        parts.append(DEPTH_OF_FIELD[dof])

    gi = camera.get("grain_intensity", "none")
    if gi in GRAIN_INTENSITY and GRAIN_INTENSITY[gi]:
        parts.append(GRAIN_INTENSITY[gi])

    return ", ".join(parts)


# ─────────────────────────────────────────────
# World Elements (5Ws)  (ported from radiostar)
# ─────────────────────────────────────────────

ELEMENT_CATEGORIES = ["who", "what", "when", "where", "why"]


def create_world_element(
    category: str,
    name: str,
    description: str,
    reference_image_path: str = None,
) -> dict:
    """Create a world element dict.

    Args:
        category: One of "who", "what", "when", "where", "why"
        name: Short name (e.g. "Lead Singer", "Neon City", "Sunset")
        description: Detailed visual description for prompt injection
        reference_image_path: Optional path to a reference image
    """
    import uuid
    return {
        "id": str(uuid.uuid4())[:8],
        "category": category,
        "name": name,
        "description": description,
        "reference_image_path": reference_image_path,
    }


def build_world_elements_prompt(elements: list[dict], scene_refs: list[dict] = None) -> str:
    """Build prompt text from world elements.

    If scene_refs are provided, use only those elements (with optional per-scene overrides).
    Otherwise, compose all elements into a prompt.
    """
    if scene_refs:
        # Build from scene-specific element references
        parts = []
        # Create lookup dict
        elem_lookup = {e["id"]: e for e in elements}
        for ref in scene_refs:
            elem = elem_lookup.get(ref.get("element_id"))
            if elem:
                desc = ref.get("override_description") or elem["description"]
                parts.append(desc)
        return ", ".join(parts)
    else:
        # Compose from all elements in category order
        by_cat = defaultdict(list)
        for e in elements:
            by_cat[e["category"]].append(e)

        parts = []
        for cat in ELEMENT_CATEGORIES:
            for elem in by_cat.get(cat, []):
                parts.append(elem["description"])
        return ", ".join(parts)


def print_world_elements(elements: list[dict]):
    """Display all world elements in a formatted dashboard."""
    by_cat = defaultdict(list)
    for e in elements:
        by_cat[e["category"]].append(e)

    print("=" * 60)
    print("  WORLD ELEMENTS")
    print("=" * 60)
    for cat in ELEMENT_CATEGORIES:
        elems = by_cat.get(cat, [])
        label = {"who": "👤 WHO", "what": "🎬 WHAT", "when": "⏰ WHEN", "where": "📍 WHERE", "why": "💭 WHY"}
        print(f"\n  {label.get(cat, cat.upper())} ({len(elems)})")
        for e in elems:
            ref = " 🖼️" if e.get("reference_image_path") else ""
            print(f"    [{e['id']}] {e['name']}: {e['description'][:60]}...{ref}" if len(e['description']) > 60 else f"    [{e['id']}] {e['name']}: {e['description']}{ref}")
    print("=" * 60)


# ─────────────────────────────────────────────
# Platform Export Presets  (ported from radiostar)
# ─────────────────────────────────────────────

PLATFORM_PRESETS = {
    "youtube": {
        "name": "YouTube 1080p",
        "width": 1920, "height": 1080,
        "aspect_ratio": "16:9", "fps": 30, "bitrate": "8M",
        "codec": "libx264", "crf": 20,
    },
    "youtube-4k": {
        "name": "YouTube 4K",
        "width": 3840, "height": 2160,
        "aspect_ratio": "16:9", "fps": 30, "bitrate": "35M",
        "codec": "libx264", "crf": 18,
    },
    "instagram-reels": {
        "name": "Instagram Reels",
        "width": 1080, "height": 1920,
        "aspect_ratio": "9:16", "fps": 30, "bitrate": "5M",
        "max_duration": 90, "codec": "libx264", "crf": 23,
    },
    "instagram-feed": {
        "name": "Instagram Feed",
        "width": 1080, "height": 1080,
        "aspect_ratio": "1:1", "fps": 30, "bitrate": "5M",
        "max_duration": 60, "codec": "libx264", "crf": 23,
    },
    "tiktok": {
        "name": "TikTok",
        "width": 1080, "height": 1920,
        "aspect_ratio": "9:16", "fps": 30, "bitrate": "5M",
        "max_duration": 180, "codec": "libx264", "crf": 23,
    },
    "twitter": {
        "name": "Twitter/X",
        "width": 1280, "height": 720,
        "aspect_ratio": "16:9", "fps": 30, "bitrate": "4M",
        "max_duration": 140, "codec": "libx264", "crf": 23,
    },
}


def print_export_presets():
    """Display all available platform export presets."""
    print("Available export presets:")
    for key, p in PLATFORM_PRESETS.items():
        dur = f", max {p['max_duration']}s" if p.get("max_duration") else ""
        print(f"  {key:20s} → {p['name']:20s} {p['width']}x{p['height']} @ {p['fps']}fps {p['bitrate']}{dur}")


def resolve_dimensions(params: dict) -> tuple[int, int]:
    """Return (width, height) from params, respecting aspect_ratio.

    Priority: explicit width/height  >  aspect_ratio preset  >  default 16:9
    """
    if "width" in params and "height" in params:
        return int(params["width"]), int(params["height"])
    ar = params.get("aspect_ratio", DEFAULT_PARAMS["aspect_ratio"])
    if ar in ASPECT_RATIOS:
        return ASPECT_RATIOS[ar]
    # Try parsing custom "W:H" string
    try:
        w_ratio, h_ratio = [int(x) for x in ar.split(":")]
        # Scale to ~1 megapixel, round to nearest 16
        scale = (1_048_576 / (w_ratio * h_ratio)) ** 0.5
        w = round(w_ratio * scale / 16) * 16
        h = round(h_ratio * scale / 16) * 16
        return w, h
    except Exception:
        logger.warning(f"Unrecognised aspect_ratio '{ar}', falling back to 16:9")
        return ASPECT_RATIOS["16:9"]


# ─────────────────────────────────────────────
# FLUX Pipeline Manager
# ─────────────────────────────────────────────

class FluxPipelineManager:
    """Manages FLUX pipelines for text2img and img2img generation."""

    def __init__(
        self,
        model_name: str = "schnell",
        device: str = "cuda",
        dtype: torch.dtype = torch.bfloat16,
        enable_cpu_offload: bool = False,
    ):
        self.model_id = FLUX_MODELS.get(model_name, model_name)
        self.device = device
        self.dtype = dtype
        self.enable_cpu_offload = enable_cpu_offload
        self._text2img = None
        self._img2img = None

    def _load_text2img(self):
        if self._text2img is None:
            from diffusers import FluxPipeline
            logger.info(f"Loading FLUX text2img pipeline: {self.model_id}")
            self._text2img = FluxPipeline.from_pretrained(
                self.model_id, torch_dtype=self.dtype
            )
            if self.enable_cpu_offload:
                self._text2img.enable_model_cpu_offload()
            else:
                self._text2img = self._text2img.to(self.device)
        return self._text2img

    def _load_img2img(self):
        if self._img2img is None:
            from diffusers import FluxImg2ImgPipeline
            logger.info(f"Loading FLUX img2img pipeline: {self.model_id}")
            self._img2img = FluxImg2ImgPipeline.from_pretrained(
                self.model_id, torch_dtype=self.dtype
            )
            if self.enable_cpu_offload:
                self._img2img.enable_model_cpu_offload()
            else:
                self._img2img = self._img2img.to(self.device)
        return self._img2img

    def text2img(
        self,
        prompt: str,
        width: Optional[int] = None,
        height: Optional[int] = None,
        num_inference_steps: int = 4,
        guidance_scale: float = 0.0,
        seed: Optional[int] = None,
        **kwargs,
    ) -> Image.Image:
        if width is None or height is None:
            width, height = ASPECT_RATIOS["16:9"]
        pipe = self._load_text2img()
        generator = None
        if seed is not None:
            generator = torch.Generator(self.device).manual_seed(seed)
        result = pipe(
            prompt=prompt,
            height=height,
            width=width,
            num_inference_steps=num_inference_steps,
            guidance_scale=guidance_scale,
            max_sequence_length=kwargs.get("max_sequence_length", 256),
            generator=generator,
        )
        return result.images[0]

    def img2img(
        self,
        prompt: str,
        image: Image.Image,
        strength: float = 0.75,
        num_inference_steps: int = 4,
        guidance_scale: float = 0.0,
        seed: Optional[int] = None,
        target_width: Optional[int] = None,
        target_height: Optional[int] = None,
        **kwargs,
    ) -> Image.Image:
        # Ensure the input image matches the target dimensions
        if target_width and target_height:
            if image.size != (target_width, target_height):
                image = image.resize(
                    (target_width, target_height), Image.LANCZOS
                )

        pipe = self._load_img2img()
        generator = None
        if seed is not None:
            generator = torch.Generator(self.device).manual_seed(seed)
        result = pipe(
            prompt=prompt,
            image=image,
            strength=strength,
            num_inference_steps=num_inference_steps,
            guidance_scale=guidance_scale,
            max_sequence_length=kwargs.get("max_sequence_length", 256),
            generator=generator,
        )
        return result.images[0]

    def get_variations(
        self,
        prompt: str,
        init_image: Image.Image,
        n_variations: int = 4,
        image_consistency: float = 0.75,
        target_width: Optional[int] = None,
        target_height: Optional[int] = None,
        **kwargs,
    ) -> list[Image.Image]:
        """Generate N variations of an image using img2img with varying seeds."""
        strength = 1.0 - image_consistency
        variations = []
        for i in range(n_variations):
            img = self.img2img(
                prompt=prompt,
                image=init_image,
                strength=strength,
                seed=kwargs.get("base_seed", 42) + i,
                target_width=target_width,
                target_height=target_height,
                **{k: v for k, v in kwargs.items() if k != "base_seed"},
            )
            variations.append(img)
        return variations

    def unload(self):
        """Free GPU memory."""
        self._text2img = None
        self._img2img = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


# ─────────────────────────────────────────────
# Whisper Transcription
# ─────────────────────────────────────────────

def transcribe_audio(audio_path: str, model_name: str = "base") -> dict:
    """Transcribe audio using OpenAI Whisper. Returns segments with timing."""
    import whisper
    logger.info(f"Transcribing audio with whisper model '{model_name}': {audio_path}")
    model = whisper.load_model(model_name)
    result = model.transcribe(audio_path, word_timestamps=True)

    segments = []
    for seg in result["segments"]:
        segments.append({
            "id": seg["id"],
            "start": seg["start"],
            "end": seg["end"],
            "text": seg["text"].strip(),
            "words": seg.get("words", []),
        })
    return {"text": result["text"], "segments": segments, "language": result["language"]}


# ─────────────────────────────────────────────
# Audio Analysis
# ─────────────────────────────────────────────

def get_audio_duration(audio_path: str) -> float:
    """Get duration of audio file in seconds."""
    y, sr = librosa.load(audio_path, sr=None, duration=0.1)
    return librosa.get_duration(path=audio_path)


def analyze_audio_structure(audio_path: str, n_segments: int = 8) -> dict:
    """Analyze beat structure and segment audio into thematic groups."""
    logger.info("Analyzing audio structure...")
    y, sr = librosa.load(audio_path)

    # Beat detection
    tempo, beat_frames = librosa.beat.beat_track(y=y, sr=sr)
    beat_times = librosa.frames_to_time(beat_frames, sr=sr)

    # Onset detection
    onset_env = librosa.onset.onset_strength(y=y, sr=sr)
    onset_frames = librosa.onset.onset_detect(y=y, sr=sr)
    onset_times = librosa.frames_to_time(onset_frames, sr=sr)

    # Chroma features for structural segmentation
    chroma = librosa.feature.chroma_cqt(y=y, sr=sr)

    # Self-similarity for segment labeling
    rec = librosa.segment.recurrence_matrix(chroma, mode="affinity", sym=True)

    # Laplacian segmentation
    from scipy.ndimage import median_filter
    from sklearn.cluster import KMeans

    rec_filtered = median_filter(rec, size=(9, 9))
    try:
        evecs = librosa.segment.lag_to_recurrence(rec_filtered)
    except Exception:
        evecs = rec_filtered

    # Simple KMeans clustering on chroma features
    chroma_t = chroma.T
    n_clusters = min(n_segments, len(chroma_t))
    if n_clusters > 1:
        km = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
        labels = km.fit_predict(chroma_t)
    else:
        labels = np.zeros(len(chroma_t), dtype=int)

    frame_times = librosa.frames_to_time(np.arange(len(labels)), sr=sr)

    return {
        "tempo": float(np.atleast_1d(tempo)[0]),
        "beat_times": beat_times.tolist(),
        "onset_times": onset_times.tolist(),
        "segment_labels": labels.tolist(),
        "segment_frame_times": frame_times.tolist(),
        "duration": float(librosa.get_duration(y=y, sr=sr)),
        "sr": sr,
    }


def extract_audioreactive_signal(
    audio_path: str,
    signal_type: str = "onset_strength",
    sr: int = 22050,
    hop_length: int = 512,
) -> tuple[np.ndarray, np.ndarray]:
    """Extract an audio-reactive signal for driving animation parameters.

    Returns (signal_values, time_axis) arrays.
    """
    y, sr = librosa.load(audio_path, sr=sr)

    if signal_type == "onset_strength":
        signal = librosa.onset.onset_strength(y=y, sr=sr, hop_length=hop_length)
    elif signal_type == "rms":
        signal = librosa.feature.rms(y=y, hop_length=hop_length)[0]
    elif signal_type == "spectral_centroid":
        signal = librosa.feature.spectral_centroid(y=y, sr=sr, hop_length=hop_length)[0]
    elif signal_type == "chroma_energy":
        chroma = librosa.feature.chroma_cqt(y=y, sr=sr, hop_length=hop_length)
        signal = np.sum(chroma, axis=0)
    else:
        raise ValueError(f"Unknown signal_type: {signal_type}")

    # Normalize to 0-1
    if signal.max() > signal.min():
        signal = (signal - signal.min()) / (signal.max() - signal.min())

    times = librosa.frames_to_time(np.arange(len(signal)), sr=sr, hop_length=hop_length)
    return signal, times


# ─────────────────────────────────────────────
# Storyboard Management
# ─────────────────────────────────────────────

def create_storyboard(
    transcription: dict,
    audio_analysis: dict,
    params: Optional[dict] = None,
) -> dict:
    """Build a storyboard from transcription and audio analysis."""
    p = {**DEFAULT_PARAMS, **(params or {})}

    scenes = []
    for seg in transcription["segments"]:
        duration = seg["end"] - seg["start"]
        n_frames = max(1, int(duration * p["fps"]))
        scenes.append({
            "id": seg["id"],
            "start": seg["start"],
            "end": seg["end"],
            "duration": duration,
            "text": seg["text"],
            "frames": n_frames,
            "prompt": None,         # user can override
            "theme": None,          # assigned later
            "animation_mode": None, # assigned later
            "init_image_path": None,
        })

    storyboard = {
        "params": p,
        "transcription": transcription,
        "audio_analysis": {
            "tempo": audio_analysis["tempo"],
            "duration": audio_analysis["duration"],
        },
        "scenes": scenes,
    }
    return storyboard


def assign_themes(storyboard: dict, theme_prompts: list[str], infer_structure: bool = True):
    """Assign theme prompts to scenes, optionally using audio structure."""
    scenes = storyboard["scenes"]
    n_themes = len(theme_prompts)

    if n_themes == 0:
        return

    if infer_structure and "segment_labels" in storyboard.get("audio_analysis", {}):
        labels = storyboard["audio_analysis"]["segment_labels"]
        frame_times = storyboard["audio_analysis"]["segment_frame_times"]

        for scene in scenes:
            mid_time = (scene["start"] + scene["end"]) / 2
            closest_idx = int(np.argmin(np.abs(np.array(frame_times) - mid_time)))
            label = labels[closest_idx] if closest_idx < len(labels) else 0
            theme_idx = label % n_themes
            scene["theme"] = theme_prompts[theme_idx]
            scene["theme_id"] = int(theme_idx)
    else:
        for i, scene in enumerate(scenes):
            theme_idx = i % n_themes
            scene["theme"] = theme_prompts[theme_idx]
            scene["theme_id"] = int(theme_idx)



# ─────────────────────────────────────────────
# LLM-Powered Creative Analysis
# ─────────────────────────────────────────────

# Model tier → HuggingFace model ID mapping
_LLM_MODELS = {
    "llama-8b": "meta-llama/Meta-Llama-3.1-8B-Instruct",
    "qwen-7b":  "Qwen/Qwen2.5-7B-Instruct",
    "qwen-3b":  "Qwen/Qwen2.5-3B-Instruct",
}

# The system prompt for the creative analysis LLM
_CREATIVE_SYSTEM_PROMPT = """You are a music video creative director. Given song lyrics and audio data, \
you design the visual world of the video.

You MUST respond with valid JSON only — no markdown, no explanation, no text before or after the JSON.

Available film_stock options: kodak-vision3-500t, kodak-vision3-250d, kodak-vision3-50d, kodak-ektachrome, \
fuji-eterna-500t, cinestill-800t, ilford-hp5
Available lens_type options: wide, standard, portrait, telephoto, macro, anamorphic
Available depth_of_field options: shallow, medium, deep
Available grain_intensity options: none, light, medium, heavy
Available categories for world_elements: who, what, where, when, why"""

_CREATIVE_USER_TEMPLATE = """Analyze this song and design its visual world.

LYRICS:
{lyrics}

AUDIO DATA:
- Tempo: {tempo:.0f} BPM
- Duration: {duration:.0f} seconds
- Energy: {energy}
- Themes requested: {n_themes}

Respond with this exact JSON structure:
{{
  "world_elements": [
    {{"category": "who", "name": "<character name>", "description": "<5-10 word visual description for image generation>"}},
    {{"category": "where", "name": "<place name>", "description": "<5-10 word visual description>"}},
    {{"category": "when", "name": "<time/atmosphere>", "description": "<5-10 word visual description>"}},
    {{"category": "what", "name": "<key object/symbol>", "description": "<5-10 word visual description>"}},
    {{"category": "why", "name": "<emotional core>", "description": "<5-10 word visual description>"}}
  ],
  "themes": [
    "<visual style prompt optimized for text-to-image, 10-15 words>",
    "<contrasting or complementary visual style, 10-15 words>"
  ],
  "camera_settings": {{
    "film_stock": "<from available options>",
    "lens_type": "<from available options>",
    "depth_of_field": "<from available options>",
    "grain_intensity": "<from available options>"
  }},
  "per_section_notes": [
    {{"section": "intro/verse 1/chorus/etc", "note": "<brief visual direction for this section>"}}
  ]
}}

Rules:
- Include 5-8 world_elements covering who/where/when/what/why
- Descriptions must be SHORT (5-10 words) — they go into image generation prompts
- Themes should be vivid visual style descriptions, not abstract concepts
- Camera choices should match the song's mood and energy
- per_section_notes should follow the song structure (verse 1, chorus, verse 2, etc.)
- Respond with ONLY the JSON, nothing else"""


class CreativeAnalyzer:
    """LLM-powered creative analysis with tiered model support and VRAM management.

    Loads a local LLM (Llama 3.1 8B, Qwen 7B, or Qwen 3B) with 4-bit quantization
    to analyze song lyrics and suggest visual aesthetics, themes, and camera settings.

    The model loads temporarily and unloads before FLUX loads, so even 24GB GPUs work.

    Usage:
        analyzer = CreativeAnalyzer("qwen-3b")
        analyzer.load()
        result = analyzer.analyze_song(lyrics, tempo=120, duration=240, energy="high")
        analyzer.unload()  # Free VRAM before FLUX
    """

    def __init__(self, model_tier: str = "qwen-3b", device: str = "cuda"):
        if model_tier not in _LLM_MODELS:
            raise ValueError(f"Unknown model tier '{model_tier}'. Options: {list(_LLM_MODELS.keys())}")
        self.model_tier = model_tier
        self.model_id = _LLM_MODELS[model_tier]
        self.device = device
        self._model = None
        self._tokenizer = None

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    def load(self):
        """Load the LLM with 4-bit quantization. Call before analyze_song()."""
        if self.is_loaded:
            logger.info("CreativeAnalyzer: model already loaded")
            return

        # Pre-flight checks
        try:
            import bitsandbytes as bnb
            logger.info(f"bitsandbytes version: {bnb.__version__}")
        except ImportError:
            raise ImportError(
                "bitsandbytes is required for LLM creative analysis. "
                "Install it with: pip install bitsandbytes>=0.43.0\n"
                "Or set llm_model = 'none' to use keyword-based fallback."
            )

        if not torch.cuda.is_available():
            raise RuntimeError(
                "CUDA is required for LLM creative analysis but no GPU found. "
                "Set llm_model = 'none' to use keyword-based fallback."
            )

        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

        logger.info(f"CreativeAnalyzer: loading {self.model_id} (4-bit)...")
        print(f"🧠 Loading creative AI: {self.model_id}...")
        print(f"   Downloading model (first run only)...")

        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
            bnb_4bit_quant_type="nf4",
        )

        self._tokenizer = AutoTokenizer.from_pretrained(
            self.model_id, trust_remote_code=True,
        )
        self._model = AutoModelForCausalLM.from_pretrained(
            self.model_id,
            quantization_config=bnb_config,
            device_map="auto",
            torch_dtype=torch.bfloat16,
            trust_remote_code=True,
        )

        # Report VRAM usage
        if torch.cuda.is_available():
            vram_gb = torch.cuda.memory_allocated() / 1e9
            print(f"🧠 Creative AI loaded. VRAM used: {vram_gb:.1f} GB")
        logger.info("CreativeAnalyzer: model loaded")

    def unload(self):
        """Unload the LLM and free all GPU memory."""
        if not self.is_loaded:
            return

        logger.info("CreativeAnalyzer: unloading model...")
        # Move to CPU first, then delete
        if hasattr(self._model, 'to'):
            try:
                self._model.to('cpu')
            except Exception:
                pass  # Some quantized models can't move to CPU

        del self._model
        del self._tokenizer
        self._model = None
        self._tokenizer = None

        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        if torch.cuda.is_available():
            vram_gb = torch.cuda.memory_allocated() / 1e9
            print(f"🧠 Creative AI unloaded. VRAM remaining: {vram_gb:.1f} GB")
        logger.info("CreativeAnalyzer: model unloaded, VRAM freed")

    def analyze_song(
        self,
        lyrics: str,
        tempo: float = 120.0,
        duration: float = 180.0,
        energy: str = "medium",
        n_themes: int = 2,
        max_retries: int = 2,
    ) -> dict:
        """Analyze lyrics and audio data to generate creative context.

        Args:
            lyrics: Full song lyrics text
            tempo: Song tempo in BPM
            duration: Song duration in seconds
            energy: "low", "medium", or "high"
            n_themes: Number of visual themes to generate
            max_retries: Retries for malformed JSON output

        Returns:
            dict with keys: world_elements, themes, camera_settings, per_section_notes
        """
        if not self.is_loaded:
            raise RuntimeError("Call .load() before .analyze_song()")

        user_prompt = _CREATIVE_USER_TEMPLATE.format(
            lyrics=lyrics[:3000],  # Cap lyrics length for context window
            tempo=tempo,
            duration=duration,
            energy=energy,
            n_themes=n_themes,
        )

        # Build chat messages
        messages = [
            {"role": "system", "content": _CREATIVE_SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ]

        for attempt in range(max_retries + 1):
            try:
                result_text = self._generate(messages)
                parsed = self._parse_json(result_text)
                self._validate_output(parsed)
                logger.info(f"CreativeAnalyzer: analysis complete (attempt {attempt + 1})")
                return parsed
            except (json.JSONDecodeError, ValueError, KeyError) as e:
                logger.warning(f"CreativeAnalyzer: attempt {attempt + 1} failed: {e}")
                if attempt < max_retries:
                    # Add a retry hint
                    messages.append({"role": "assistant", "content": result_text})
                    messages.append({"role": "user", "content":
                        "That was not valid JSON. Please respond with ONLY the JSON object, "
                        "no markdown code fences, no explanation. Start with { and end with }"})
                else:
                    logger.error("CreativeAnalyzer: all retries failed, returning fallback")
                    return self._fallback(lyrics, tempo, energy, n_themes)

    def _generate(self, messages: list[dict]) -> str:
        """Run inference on the loaded model."""
        # Build input_ids from chat template or manual formatting
        if hasattr(self._tokenizer, 'apply_chat_template'):
            # apply_chat_template can return a tensor OR a list of ints
            # depending on tokenizer version — tokenize to text first, then encode
            prompt_text = self._tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
            encoded = self._tokenizer(prompt_text, return_tensors="pt")
            input_ids = encoded.input_ids.to(self._model.device)
            attention_mask = encoded.attention_mask.to(self._model.device)
        else:
            # Fallback: concatenate messages manually
            prompt_text = "\n".join(f"{m['role']}: {m['content']}" for m in messages)
            prompt_text += "\nassistant: "
            encoded = self._tokenizer(prompt_text, return_tensors="pt")
            input_ids = encoded.input_ids.to(self._model.device)
            attention_mask = encoded.attention_mask.to(self._model.device)

        input_len = input_ids.shape[1]

        with torch.no_grad():
            output_ids = self._model.generate(
                input_ids=input_ids,
                attention_mask=attention_mask,
                max_new_tokens=2048,
                temperature=0.7,
                top_p=0.9,
                do_sample=True,
                pad_token_id=self._tokenizer.eos_token_id,
            )

        # Decode only the new tokens
        new_tokens = output_ids[0][input_len:]
        return self._tokenizer.decode(new_tokens, skip_special_tokens=True).strip()

    def _parse_json(self, text: str) -> dict:
        """Extract and parse JSON from LLM output, handling common formatting issues."""
        # Strip markdown code fences if present
        cleaned = text.strip()
        if cleaned.startswith("```"):
            # Remove ```json or ``` prefix and trailing ```
            lines = cleaned.split("\n")
            start = 1 if lines[0].startswith("```") else 0
            end = -1 if lines[-1].strip() == "```" else len(lines)
            cleaned = "\n".join(lines[start:end])

        # Find the JSON object boundaries
        first_brace = cleaned.find("{")
        last_brace = cleaned.rfind("}")
        if first_brace == -1 or last_brace == -1:
            raise json.JSONDecodeError("No JSON object found", cleaned, 0)

        json_str = cleaned[first_brace:last_brace + 1]
        return json.loads(json_str)

    def _validate_output(self, data: dict):
        """Validate the LLM output has the required structure."""
        required = ["world_elements", "themes", "camera_settings"]
        for key in required:
            if key not in data:
                raise KeyError(f"Missing required key: {key}")

        if not isinstance(data["world_elements"], list) or len(data["world_elements"]) < 1:
            raise ValueError("world_elements must be a non-empty list")
        if not isinstance(data["themes"], list) or len(data["themes"]) < 1:
            raise ValueError("themes must be a non-empty list")

        cam = data["camera_settings"]
        for field in ["film_stock", "lens_type", "depth_of_field", "grain_intensity"]:
            if field not in cam:
                raise KeyError(f"camera_settings missing: {field}")

        # Validate camera values are from allowed options
        valid_stocks = set(FILM_STOCKS.keys())
        valid_lens = set(LENS_TYPES.keys())
        valid_dof = set(DEPTH_OF_FIELD.keys())
        valid_grain = set(GRAIN_INTENSITY.keys())

        if cam["film_stock"] not in valid_stocks:
            cam["film_stock"] = "kodak-vision3-500t"
        if cam["lens_type"] not in valid_lens:
            cam["lens_type"] = "standard"
        if cam["depth_of_field"] not in valid_dof:
            cam["depth_of_field"] = "medium"
        if cam["grain_intensity"] not in valid_grain:
            cam["grain_intensity"] = "light"

    def _fallback(self, lyrics: str, tempo: float, energy: str, n_themes: int) -> dict:
        """Generate a minimal fallback result when LLM fails completely."""
        logger.warning("CreativeAnalyzer: using hardcoded fallback")
        print("⚠️  LLM analysis failed — using keyword-based fallback")
        # Use the existing hardcoded functions
        # Build a minimal transcription dict for compatibility
        fake_transcription = {"text": lyrics, "segments": []}
        fake_audio = {"tempo": tempo, "duration": 180, "beat_times": [], "onset_times": []}

        world_elements = auto_generate_world_elements(fake_transcription, fake_audio)
        themes = auto_generate_themes(fake_transcription, fake_audio, n_themes=n_themes)
        camera = auto_suggest_camera(fake_audio, fake_transcription)

        return {
            "world_elements": [{"category": e["category"], "name": e["name"],
                                "description": e["description"]} for e in world_elements],
            "themes": themes,
            "camera_settings": camera,
            "per_section_notes": [],
        }


# ─────────────────────────────────────────────
# Auto-Generation: World Elements, Themes, Camera (hardcoded fallback)
# ─────────────────────────────────────────────

# Keyword banks for world element extraction
_WHO_KEYWORDS = {
    "i", "me", "my", "myself", "you", "your", "we", "us", "she", "he", "him", "her",
    "they", "them", "man", "woman", "boy", "girl", "baby", "mother", "father",
    "brother", "sister", "friend", "lover", "stranger", "angel", "devil", "god",
    "ghost", "king", "queen", "soldier", "singer", "dancer", "preacher",
}

_WHERE_KEYWORDS = {
    "city", "town", "street", "road", "highway", "river", "ocean", "sea", "mountain",
    "forest", "desert", "sky", "heaven", "hell", "home", "house", "room", "door",
    "window", "church", "bar", "club", "stage", "bridge", "garden", "field",
    "beach", "island", "alley", "corner", "rooftop", "basement", "prison",
    "world", "earth", "space", "moon", "sun", "star", "rain", "storm",
}

_WHEN_KEYWORDS = {
    "night", "midnight", "dawn", "dusk", "sunset", "sunrise", "morning", "evening",
    "tonight", "today", "tomorrow", "yesterday", "forever", "never", "always",
    "summer", "winter", "spring", "autumn", "fall",
}

_WHAT_KEYWORDS = {
    "fire", "flame", "smoke", "blood", "tears", "rain", "snow", "ice", "light",
    "dark", "shadow", "mirror", "gun", "knife", "sword", "chain", "crown",
    "ring", "rose", "flower", "car", "train", "plane", "ship", "guitar",
    "drum", "piano", "bell", "clock", "phone", "money", "gold", "diamond",
    "glass", "bottle", "door", "key", "book", "letter", "flag", "mask",
    "cross", "grave", "coffin", "candle", "neon", "tattoo",
}

_MOOD_CLUSTERS = {
    "dark_aggressive": {
        "words": {"fuck", "shit", "kill", "die", "death", "hate", "fight", "break",
                  "destroy", "burn", "blood", "pain", "rage", "anger", "war",
                  "scream", "violent", "hell", "devil", "beast", "chaos", "fury"},
        "themes": [
            "dark cinematic, dramatic chiaroscuro lighting, intense atmosphere, gritty",
            "industrial dystopia, fire and smoke, harsh shadows, visceral energy",
        ],
        "camera": {"film_stock": "cinestill-800t", "lens_type": "wide",
                   "depth_of_field": "deep", "grain_intensity": "heavy"},
    },
    "melancholy_reflective": {
        "words": {"cry", "tears", "alone", "lonely", "lost", "miss", "remember",
                  "forget", "gone", "broken", "empty", "cold", "fade", "whisper",
                  "ghost", "shadow", "sorrow", "regret", "wish", "hope", "dream"},
        "themes": [
            "melancholic atmosphere, soft muted colors, rain-soaked streets, nostalgic",
            "ethereal dreamscape, gentle fog, faded film photography, intimate",
        ],
        "camera": {"film_stock": "kodak-vision3-500t", "lens_type": "portrait",
                   "depth_of_field": "shallow", "grain_intensity": "medium"},
    },
    "romantic_warm": {
        "words": {"love", "heart", "kiss", "touch", "hold", "warm", "sweet",
                  "beautiful", "baby", "honey", "darling", "dance", "smile",
                  "together", "forever", "body", "skin", "lips", "eyes"},
        "themes": [
            "warm romantic cinematography, golden hour lighting, soft focus, intimate",
            "dreamy pastel atmosphere, silk textures, candlelight, sensual composition",
        ],
        "camera": {"film_stock": "kodak-vision3-250d", "lens_type": "portrait",
                   "depth_of_field": "shallow", "grain_intensity": "light"},
    },
    "energetic_party": {
        "words": {"dance", "party", "move", "jump", "shake", "bounce", "club",
                  "bass", "beat", "loud", "wild", "crazy", "fly", "high",
                  "money", "gold", "bling", "drip", "flex", "vibe", "lit"},
        "themes": [
            "vibrant neon nightlife, electric colors, dynamic movement, high energy",
            "futuristic club scene, laser lights, chrome reflections, bold graphic style",
        ],
        "camera": {"film_stock": "cinestill-800t", "lens_type": "wide",
                   "depth_of_field": "deep", "grain_intensity": "light"},
    },
    "nature_spiritual": {
        "words": {"sun", "moon", "star", "sky", "ocean", "river", "mountain",
                  "tree", "forest", "earth", "wind", "rain", "flower", "bird",
                  "god", "heaven", "angel", "spirit", "soul", "pray", "peace"},
        "themes": [
            "vast natural landscape, dramatic sky, epic scale, spiritual atmosphere",
            "mystical forest scene, dappled light, organic textures, transcendent",
        ],
        "camera": {"film_stock": "kodak-vision3-50d", "lens_type": "wide",
                   "depth_of_field": "deep", "grain_intensity": "none"},
    },
    "nostalgic_retro": {
        "words": {"remember", "back", "old", "young", "days", "years", "time",
                  "childhood", "school", "summer", "home", "town", "radio",
                  "record", "vinyl", "tape", "tv", "photograph", "memory"},
        "themes": [
            "vintage film photography, warm analog tones, nostalgic Americana",
            "retro 35mm aesthetic, sun-faded colors, small-town atmosphere, wistful",
        ],
        "camera": {"film_stock": "kodak-ektachrome", "lens_type": "standard",
                   "depth_of_field": "medium", "grain_intensity": "medium"},
    },
}

# Fallback/default
_DEFAULT_MOOD = {
    "themes": [
        "cinematic composition, dramatic lighting, detailed atmosphere",
        "artistic visual interpretation, creative color palette, evocative",
    ],
    "camera": {"film_stock": "kodak-vision3-500t", "lens_type": "standard",
               "depth_of_field": "medium", "grain_intensity": "light"},
}


def _extract_words(text: str) -> set[str]:
    """Extract lowercase words from text."""
    return set(re.findall(r"[a-zA-Z']+", text.lower()))


def _score_mood(words: set[str]) -> list[tuple[str, float]]:
    """Score each mood cluster by word overlap. Returns sorted (mood_name, score) pairs."""
    scores = []
    for mood_name, cluster in _MOOD_CLUSTERS.items():
        overlap = words & cluster["words"]
        score = len(overlap) / max(len(cluster["words"]), 1)
        scores.append((mood_name, score, len(overlap)))
    scores.sort(key=lambda x: -x[1])
    return scores


def auto_generate_world_elements(transcription: dict, audio_analysis: dict = None) -> list[dict]:
    """Auto-generate world elements (5Ws) from lyrics analysis.

    Extracts characters (who), objects (what), time references (when),
    locations (where), and emotional mood (why) from transcribed lyrics.

    Args:
        transcription: Whisper transcription dict with 'text' and 'segments'
        audio_analysis: Optional audio analysis dict with tempo/energy info

    Returns:
        List of world element dicts ready to use in the pipeline
    """
    import uuid

    full_text = transcription.get("text", "")
    words = _extract_words(full_text)

    # Count word frequency for importance ranking
    all_words = re.findall(r"[a-zA-Z']+", full_text.lower())
    word_freq = {}
    for w in all_words:
        word_freq[w] = word_freq.get(w, 0) + 1

    elements = []

    def _add(category, name, description):
        elements.append({
            "id": str(uuid.uuid4())[:8],
            "category": category,
            "name": name,
            "description": description,
            "reference_image_path": None,
        })

    # ── WHO: Extract character references ──
    who_hits = words & _WHO_KEYWORDS
    # Determine protagonist perspective
    first_person = words & {"i", "me", "my", "myself"}
    second_person = words & {"you", "your"}
    if first_person and second_person:
        _add("who", "The Narrator",
             "a passionate figure, expressive face, dramatic gestures, seen from their perspective")
        _add("who", "The Other",
             "a mysterious second figure, partially obscured, emotionally charged presence")
    elif first_person:
        _add("who", "The Narrator",
             "a solitary figure, introspective, seen in profile and silhouette, expressive")
    elif second_person:
        _add("who", "The Subject",
             "a central figure addressed directly, face partially visible, enigmatic presence")
    else:
        named_chars = [w for w in who_hits if w not in
                       {"i", "me", "my", "myself", "you", "your", "we", "us", "they", "them"}]
        if named_chars:
            char = named_chars[0]
            _add("who", char.title(),
                 f"a {char}, dramatic presence, cinematic character portrayal")

    # ── WHERE: Extract location references ──
    where_hits = sorted((words & _WHERE_KEYWORDS), key=lambda w: -word_freq.get(w, 0))
    if where_hits:
        top_places = where_hits[:3]
        place_desc = ", ".join(top_places)
        _add("where", top_places[0].title(),
             f"setting of {place_desc}, atmospheric environment, cinematic establishing shot")
    else:
        # Infer from mood
        mood_scores = _score_mood(words)
        if mood_scores and mood_scores[0][0] == "energetic_party":
            _add("where", "The Club", "neon-lit club interior, pulsing lights, crowded dance floor")
        elif mood_scores and mood_scores[0][0] == "nature_spiritual":
            _add("where", "The Landscape", "vast natural landscape, dramatic sky, open horizon")
        else:
            _add("where", "The Scene", "cinematic environment, atmospheric depth, evocative setting")

    # ── WHEN: Extract time references ──
    when_hits = sorted((words & _WHEN_KEYWORDS), key=lambda w: -word_freq.get(w, 0))
    if when_hits:
        time_ref = when_hits[0]
        time_descs = {
            "night": "nighttime, dark blue sky, artificial lights casting pools of color",
            "midnight": "deep midnight, near-total darkness, moonlight and shadows",
            "dawn": "early dawn light, sky transitioning from dark blue to pink-orange",
            "dusk": "dusk, golden-purple sky, long shadows, magic hour lighting",
            "sunset": "golden sunset, warm orange and pink sky, dramatic silhouettes",
            "sunrise": "sunrise, soft warm light breaking through, fresh atmosphere",
            "morning": "morning light, clean and bright, gentle natural illumination",
            "evening": "evening ambiance, warm indoor lighting, dimming natural light",
            "tonight": "nighttime atmosphere, city lights or moonlight, dramatic shadows",
            "summer": "hot summer day, harsh bright sunlight, heat haze, vivid colors",
            "winter": "cold winter scene, blue-grey light, frost and breath vapor",
        }
        desc = time_descs.get(time_ref, f"{time_ref} atmosphere, evocative lighting")
        _add("when", time_ref.title(), desc)
    else:
        # Default based on energy
        tempo = audio_analysis.get("tempo", 120) if audio_analysis else 120
        if tempo > 140:
            _add("when", "The Moment", "heightened present moment, intense lighting, time standing still")
        else:
            _add("when", "Twilight", "twilight atmosphere, transitional light, moody ambiance")

    # ── WHAT: Extract key objects/symbols ──
    what_hits = sorted((words & _WHAT_KEYWORDS), key=lambda w: -word_freq.get(w, 0))
    if what_hits:
        top_objects = what_hits[:3]
        for obj in top_objects[:2]:
            obj_descs = {
                "fire": "roaring flames, ember particles, warm orange glow",
                "blood": "deep crimson splatter, visceral detail, dramatic contrast",
                "rain": "heavy rainfall, water droplets, reflective wet surfaces",
                "smoke": "curling smoke wisps, hazy atmosphere, diffused light",
                "mirror": "reflective surface, doubled imagery, distorted self-image",
                "chain": "heavy metal chains, industrial texture, constraint imagery",
                "neon": "vibrant neon glow, electric colors bleeding into darkness",
                "rose": "deep red rose, delicate petals, thorned stem",
                "gun": "dark metallic weapon, harsh lines, dangerous energy",
                "knife": "gleaming blade edge, sharp reflections, tension",
            }
            desc = obj_descs.get(obj, f"{obj}, detailed texture, symbolic presence in scene")
            _add("what", obj.title(), desc)
    else:
        _add("what", "The Energy", "abstract visual energy, dynamic light and movement")

    # ── WHY: Extract emotional core / mood ──
    mood_scores = _score_mood(words)
    if mood_scores and mood_scores[0][2] > 0:  # At least 1 word match
        top_mood = mood_scores[0][0]
        mood_descs = {
            "dark_aggressive": "raw aggressive energy, confrontational mood, visceral tension",
            "melancholy_reflective": "deep melancholy, introspective sadness, emotional weight",
            "romantic_warm": "warm romantic longing, tender emotional connection, intimacy",
            "energetic_party": "euphoric celebration energy, uninhibited joy, kinetic excitement",
            "nature_spiritual": "transcendent spiritual yearning, connection to something larger",
            "nostalgic_retro": "bittersweet nostalgia, longing for the past, wistful memory",
        }
        _add("why", top_mood.replace("_", " ").title(),
             mood_descs.get(top_mood, "emotional core of the scene, mood-driven atmosphere"))
    else:
        _add("why", "Expression", "raw emotional expression, authentic feeling, cinematic mood")

    logger.info(f"Auto-generated {len(elements)} world elements from lyrics")
    return elements


def auto_generate_themes(transcription: dict, audio_analysis: dict = None,
                         n_themes: int = 2) -> list[str]:
    """Auto-generate visual theme prompts from lyrics and audio analysis.

    Analyzes lyrical content mood and audio characteristics to suggest
    complementary visual styles.

    Args:
        transcription: Whisper transcription dict
        audio_analysis: Audio analysis dict with tempo, duration, etc.
        n_themes: Number of themes to generate (default 2)

    Returns:
        List of theme prompt strings
    """
    full_text = transcription.get("text", "")
    words = _extract_words(full_text)
    mood_scores = _score_mood(words)

    themes = []

    # Primary theme from top mood
    if mood_scores and mood_scores[0][2] > 0:
        top_mood = mood_scores[0][0]
        cluster_themes = _MOOD_CLUSTERS[top_mood]["themes"]
        themes.append(cluster_themes[0])

        # Secondary theme: either from second mood or contrast style
        if n_themes >= 2:
            if len(mood_scores) > 1 and mood_scores[1][2] > 0:
                second_mood = mood_scores[1][0]
                themes.append(_MOOD_CLUSTERS[second_mood]["themes"][1])
            else:
                themes.append(cluster_themes[1] if len(cluster_themes) > 1
                              else cluster_themes[0])
    else:
        themes = list(_DEFAULT_MOOD["themes"][:n_themes])

    # Add tempo-based modifier
    if audio_analysis:
        tempo = audio_analysis.get("tempo", 120)
        if tempo > 160:
            themes = [t + ", fast-paced, high frame rate feel" for t in themes]
        elif tempo < 80:
            themes = [t + ", slow and deliberate, contemplative pacing" for t in themes]

    # Pad if needed
    while len(themes) < n_themes:
        themes.append(_DEFAULT_MOOD["themes"][0])

    logger.info(f"Auto-generated {len(themes)} themes from lyrics analysis")
    for i, t in enumerate(themes):
        logger.info(f"  Theme {i}: {t[:80]}...")

    return themes[:n_themes]


def auto_suggest_camera(audio_analysis: dict = None, transcription: dict = None) -> dict:
    """Auto-suggest camera settings based on audio characteristics and lyrics mood.

    Fast tempo + aggressive → handheld feel (wide, heavy grain, deep DOF)
    Slow tempo + emotional → cinematic (portrait, shallow DOF, fine grain)
    Party/club → neon-friendly (CineStill 800T, wide)
    Nature/spiritual → clean & epic (fine grain, wide, deep focus)

    Args:
        audio_analysis: Audio analysis dict
        transcription: Optional transcription for mood analysis

    Returns:
        Camera settings dict
    """
    # Start with mood-based suggestion
    if transcription:
        words = _extract_words(transcription.get("text", ""))
        mood_scores = _score_mood(words)
        if mood_scores and mood_scores[0][2] > 0:
            top_mood = mood_scores[0][0]
            camera = dict(_MOOD_CLUSTERS[top_mood]["camera"])
        else:
            camera = dict(_DEFAULT_MOOD["camera"])
    else:
        camera = dict(_DEFAULT_MOOD["camera"])

    # Override based on tempo/energy
    if audio_analysis:
        tempo = audio_analysis.get("tempo", 120)
        duration = audio_analysis.get("duration", 180)
        n_onsets = len(audio_analysis.get("onset_times", []))
        onset_density = n_onsets / max(duration, 1)  # onsets per second

        # Very fast and dense → aggressive look
        if tempo > 160 and onset_density > 3:
            camera["grain_intensity"] = "heavy"
            camera["depth_of_field"] = "deep"

        # Very slow → intimate look
        elif tempo < 90:
            camera["lens_type"] = "portrait"
            camera["depth_of_field"] = "shallow"
            camera["grain_intensity"] = "light"

        # Medium tempo, moderate density → balanced cinematic
        elif 90 <= tempo <= 130:
            if camera["film_stock"] == "none":
                camera["film_stock"] = "kodak-vision3-500t"
            if camera["lens_type"] == "none":
                camera["lens_type"] = "standard"

    logger.info(f"Auto-suggested camera: {camera}")
    return camera


def auto_build_storyboard_context(storyboard: dict, transcription: dict,
                                   audio_analysis: dict = None,
                                   n_themes: int = 2,
                                   llm_model: str = "none") -> dict:
    """One-call auto-generation: builds world elements, themes, camera, and classifies segments.

    This is the main entry point for automatic creative analysis.
    Call it after create_storyboard() to populate everything.

    When llm_model is set to a valid tier ("llama-8b", "qwen-7b", "qwen-3b"),
    uses a local LLM for intelligent analysis. Falls back to hardcoded keyword
    banks if llm_model="none" or if the LLM fails.

    Args:
        storyboard: The storyboard dict from create_storyboard()
        transcription: Whisper transcription dict
        audio_analysis: Audio analysis dict
        n_themes: Number of visual themes to generate
        llm_model: LLM tier to use ("llama-8b", "qwen-7b", "qwen-3b", or "none")

    Returns:
        dict with keys: world_elements, themes, camera_settings, per_section_notes
    """
    print("=" * 60)
    print("  AUTO-GENERATING CREATIVE CONTEXT")
    print("=" * 60)

    # 1. Classify segments (always — this uses timing data, not LLM)
    print("\n🏷️  Classifying segments...")
    classify_all_segments(storyboard)

    per_section_notes = []

    # ── LLM path ─────────────────────────────────────────────
    if llm_model != "none" and llm_model in _LLM_MODELS:
        print(f"\n🤖 Using LLM creative analysis ({llm_model})...")
        try:
            analyzer = CreativeAnalyzer(model_tier=llm_model)
            analyzer.load()

            lyrics = transcription.get("text", "")
            tempo = audio_analysis.get("tempo", 120) if audio_analysis else 120
            duration = audio_analysis.get("duration", 180) if audio_analysis else 180
            energy = "high" if tempo > 130 else "medium" if tempo > 90 else "low"

            llm_result = analyzer.analyze_song(
                lyrics=lyrics, tempo=tempo, duration=duration,
                energy=energy, n_themes=n_themes,
            )
            analyzer.unload()  # Free VRAM before FLUX loads

            # Convert LLM world elements to internal format
            world_elements = []
            for e in llm_result.get("world_elements", []):
                we = create_world_element(e["category"], e["name"], e["description"])
                world_elements.append(we)

            themes = llm_result.get("themes", [])
            camera_settings = llm_result.get("camera_settings", {})
            per_section_notes = llm_result.get("per_section_notes", [])

            # Validate camera values against known presets
            if camera_settings.get("film_stock") not in FILM_STOCKS:
                camera_settings["film_stock"] = "kodak-vision3-500t"
            if camera_settings.get("lens_type") not in LENS_TYPES:
                camera_settings["lens_type"] = "standard"
            if camera_settings.get("depth_of_field") not in DEPTH_OF_FIELD:
                camera_settings["depth_of_field"] = "deep"
            if camera_settings.get("grain_intensity") not in GRAIN_INTENSITY:
                camera_settings["grain_intensity"] = "medium"

            print(f"  ✅ LLM generated {len(world_elements)} world elements, "
                  f"{len(themes)} themes, camera preset, "
                  f"{len(per_section_notes)} section notes")

        except Exception as exc:
            import traceback
            tb = traceback.format_exc()
            logger.warning(f"LLM analysis failed: {exc}.\n{tb}\nFalling back to hardcoded.")
            print(f"\n⚠️  LLM analysis failed: {type(exc).__name__}: {exc}")
            print(f"   Traceback:\n{tb}")
            print("  Falling back to keyword-based analysis...")
            llm_model = "none"  # Fall through to hardcoded path

    # ── Hardcoded path (fallback) ────────────────────────────
    if llm_model == "none" or llm_model not in _LLM_MODELS:
        # 2. Generate world elements from lyrics
        print("\n🌍 Extracting world elements from lyrics...")
        world_elements = auto_generate_world_elements(transcription, audio_analysis)
        print_world_elements(world_elements)

        # 3. Generate themes
        print("\n🎨 Generating visual themes...")
        themes = auto_generate_themes(transcription, audio_analysis, n_themes=n_themes)
        for i, t in enumerate(themes):
            print(f"  Theme {i}: {t[:80]}...")

        # 4. Suggest camera
        print("\n📷 Suggesting camera settings...")
        camera_settings = auto_suggest_camera(audio_analysis, transcription)

    # ── Common: apply results to storyboard ──────────────────
    storyboard["world_elements"] = world_elements
    storyboard["camera_settings"] = camera_settings

    # Apply themes
    if audio_analysis:
        full_analysis = audio_analysis
        if "segment_labels" not in full_analysis:
            full_analysis = analyze_audio_structure(
                storyboard["params"].get("audio_path", ""), n_segments=n_themes
            )
        storyboard["audio_analysis"]["segment_labels"] = full_analysis.get("segment_labels", [])
        storyboard["audio_analysis"]["segment_frame_times"] = full_analysis.get("segment_frame_times", [])

    assign_themes(storyboard, themes, infer_structure=bool(audio_analysis))

    # Print camera summary
    cam_prompt = build_camera_prompt(camera_settings)
    print(f"\n📷 Camera settings:")
    print(f"  Film stock:    {camera_settings.get('film_stock', 'none')}")
    print(f"  Lens:          {camera_settings.get('lens_type', 'standard')}")
    print(f"  Depth of field: {camera_settings.get('depth_of_field', 'deep')}")
    print(f"  Grain:         {camera_settings.get('grain_intensity', 'medium')}")
    print(f"  Prompt text:   {cam_prompt}")

    if per_section_notes:
        print(f"\n📝 Per-section notes:")
        for note in per_section_notes:
            print(f"  {note.get('section', '?')}: {note.get('note', '')[:80]}...")

    # ── Build sections from classified scenes ────────────────
    sections = group_scenes_into_sections(storyboard)
    storyboard["sections"] = sections
    print(f"\n📑 Grouped into {len(sections)} sections:")
    for sec in sections:
        print(f"  {sec['label']:20s} ({len(sec['child_scene_indices']):3d} scenes, "
              f"{sec['start']:.1f}s – {sec['end']:.1f}s)")

    print("\n" + "=" * 60)
    print("  AUTO-GENERATION COMPLETE")
    print("  Review above and tweak in the cells below if needed.")
    print("=" * 60)

    return {
        "world_elements": world_elements,
        "themes": themes,
        "camera_settings": camera_settings,
        "per_section_notes": per_section_notes,
        "sections": sections,
    }


def generate_single_init_image(
    scene_idx: int,
    storyboard: dict,
    pipeline_manager: "FluxPipelineManager",
    output_root: Union[str, Path],
    prompt_lag: bool = True,
    world_elements: list = None,
    camera_settings: dict = None,
) -> str:
    """Generate a single scene's anchor image. Returns the saved file path.

    Extracts per-scene logic from AnimationEngine.generate_init_images()
    so the interactive table can generate/regenerate individual scenes
    without needing the full AnimationEngine instance.
    """
    output_root = Path(output_root)
    frames_root = output_root / "frames"
    frames_root.mkdir(parents=True, exist_ok=True)

    scenes = storyboard["scenes"]
    params = storyboard["params"]
    scene = scenes[scene_idx]

    w_elems = world_elements or storyboard.get("world_elements")
    cam = camera_settings or storyboard.get("camera_settings")

    prev_scene = scenes[scene_idx - 1] if scene_idx > 0 else None
    prompt = resolve_scene_prompt(
        scene, prev_scene, prompt_lag,
        world_elements=w_elems,
        camera_settings=cam,
    )
    scene["_resolved_prompt"] = prompt

    width, height = resolve_dimensions(params)
    logger.info(f"Scene {scene_idx}: generating anchor ({width}x{height}) for: {prompt[:80]}...")

    image = pipeline_manager.text2img(
        prompt=prompt,
        width=width,
        height=height,
        num_inference_steps=params.get("num_inference_steps", 4),
        guidance_scale=params.get("guidance_scale", 0.0),
    )

    fpath = save_frame(image, scene_idx, frames_root, name="anchor")
    scene["init_image_path"] = fpath
    logger.info(f"Scene {scene_idx}: saved anchor to {fpath}")
    return fpath


def build_scene_table_data(
    storyboard: dict,
    world_elements: list = None,
    camera_settings: dict = None,
) -> list[dict]:
    """Build display data for the interactive song structure table.

    Returns a list of dicts (one per scene) with:
        id, start, end, segment_type, text, theme, aesthetics_summary,
        resolved_prompt, init_image_path
    """
    scenes = storyboard["scenes"]
    w_elems = world_elements or storyboard.get("world_elements", [])
    cam = camera_settings or storyboard.get("camera_settings", {})

    rows = []
    for idx, scene in enumerate(scenes):
        prev_scene = scenes[idx - 1] if idx > 0 else None
        resolved = resolve_scene_prompt(
            scene, prev_scene, prompt_lag=True,
            world_elements=w_elems, camera_settings=cam,
        )

        # Build aesthetics summary from theme + world elements + camera
        parts = []
        theme = scene.get("theme", "")
        if theme:
            parts.append(f"Theme: {theme}")
        seg_type = scene.get("segment_type", "")
        if seg_type:
            parts.append(f"Section: {seg_type}")
        if w_elems:
            elem_names = [e["name"] for e in w_elems]
            parts.append(f"Elements: {', '.join(elem_names)}")
        if cam:
            cam_prompt = build_camera_prompt(cam)
            if cam_prompt:
                parts.append(f"Camera: {cam_prompt[:60]}")
        aesthetics = "\n".join(parts) if parts else "No aesthetics configured"

        rows.append({
            "id": scene.get("id", idx),
            "start": scene.get("start", 0),
            "end": scene.get("end", 0),
            "segment_type": seg_type or "verse",
            "text": scene.get("text", ""),
            "theme": theme,
            "aesthetics_summary": aesthetics,
            "resolved_prompt": resolved,
            "init_image_path": scene.get("init_image_path"),
        })

    return rows


def resolve_scene_prompt(
    scene: dict,
    prev_scene: Optional[dict] = None,
    prompt_lag: bool = True,
    world_elements: list[dict] = None,
    camera_settings: dict = None,
    use_segment_hints: bool = True,
) -> str:
    """Build the full prompt for a scene, composing all available systems.

    Composition order:
        [camera] + [style_prefix] + [world_elements] + [lyrics w/ lag] + [theme] + [segment_hint] + [style_suffix]

    Full override: if scene["prompt"] is set, it's used as-is (skips composition).

    Systems integrated:
        - World Elements (5Ws): global reusable visual elements composed per-scene
        - Camera Settings: film stock, lens, DOF, grain → appended as prompt modifiers
        - Segment Type Hints: verse/chorus/bridge → visual energy hints
        - Style prefix/suffix: per-scene bookends
        - Themes: global style from assign_themes()
        - Prompt lag: previous scene's text for continuity

    CLIP token limit: The final prompt is capped at ~73 tokens (words) to avoid
    CLIP truncation warnings. T5 still receives the full prompt via max_sequence_length.
    Priority order for the budget: lyrics > theme > camera > style > world elements > hints.
    """
    # Full override — use exactly as given
    if scene.get("prompt"):
        return _cap_prompt(scene["prompt"])

    # ── Collect prompt parts with priority (lower = kept first) ──
    # We assemble in priority order so the most important content
    # survives truncation to fit CLIP's 77-token window.

    parts = []

    # 1. (HIGH) Style prefix — user intent
    prefix = scene.get("style_prefix", "").strip()
    if prefix:
        parts.append(prefix)

    # 2. (HIGH) Lyrics — the actual scene content
    text = scene.get("text", "")
    if prompt_lag and prev_scene:
        prev_text = prev_scene.get("text", "")
        if prev_text and text:
            lyrics = f"{prev_text} {text}"
        elif text:
            lyrics = text
        else:
            lyrics = prev_text
    else:
        lyrics = text
    if lyrics:
        parts.append(lyrics)

    # 3. (MEDIUM) Theme — visual style
    theme = scene.get("theme", "")
    if theme:
        parts.append(theme)

    # 4. (MEDIUM) Camera settings — condensed
    cam = scene.get("camera_overrides") or camera_settings or {}
    cam_prompt = _build_camera_prompt_short(cam)
    if cam_prompt:
        parts.append(cam_prompt)

    # 5. (LOW) World elements — condensed to names only
    if world_elements:
        scene_refs = scene.get("element_refs")
        elem_prompt = _build_world_elements_short(world_elements, scene_refs)
        if elem_prompt:
            parts.append(elem_prompt)

    # 6. (LOW) Segment type visual hint
    if use_segment_hints:
        seg_type = scene.get("segment_type", "")
        hint = SEGMENT_VISUAL_HINTS.get(seg_type, "")
        if hint:
            parts.append(hint)

    # 7. (LOW) Style suffix
    suffix = scene.get("style_suffix", "").strip()
    if suffix:
        parts.append(suffix)

    full = ", ".join(p for p in parts if p).strip()
    return _cap_prompt(full)


def _cap_prompt(prompt: str, max_tokens: int = 73) -> str:
    """Cap a prompt to approximately max_tokens words (CLIP token proxy).

    CLIP uses ~1 token per word. We keep 73 words to stay safely under
    the 77-token hard limit (leaving room for BOS/EOS tokens).
    T5 still receives the full prompt via max_sequence_length=256.
    """
    words = prompt.split()
    if len(words) <= max_tokens:
        return prompt
    return " ".join(words[:max_tokens])


def _build_camera_prompt_short(camera: dict) -> str:
    """Build a SHORT camera prompt — just the key descriptors, no verbose phrases."""
    parts = []
    fs = camera.get("film_stock", "none")
    # Use just the stock name, not the full description
    _SHORT_STOCKS = {
        "kodak-vision3-500t": "Kodak 500T film",
        "kodak-vision3-250d": "Kodak 250D film",
        "kodak-vision3-50d": "Kodak 50D film",
        "kodak-ektachrome": "Ektachrome film",
        "fuji-eterna-500t": "Fuji Eterna film",
        "cinestill-800t": "CineStill 800T",
        "ilford-hp5": "Ilford HP5 black and white",
    }
    if fs in _SHORT_STOCKS:
        parts.append(_SHORT_STOCKS[fs])

    lt = camera.get("lens_type", "none")
    _SHORT_LENS = {
        "wide": "wide-angle", "standard": "50mm",
        "portrait": "85mm portrait", "telephoto": "telephoto",
        "macro": "macro", "anamorphic": "anamorphic",
    }
    if lt in _SHORT_LENS:
        parts.append(_SHORT_LENS[lt])

    dof = camera.get("depth_of_field", "none")
    _SHORT_DOF = {"shallow": "shallow DOF", "medium": "", "deep": "deep focus"}
    dof_text = _SHORT_DOF.get(dof, "")
    if dof_text:
        parts.append(dof_text)

    gi = camera.get("grain_intensity", "none")
    _SHORT_GRAIN = {"light": "subtle grain", "medium": "film grain", "heavy": "heavy grain"}
    grain_text = _SHORT_GRAIN.get(gi, "")
    if grain_text:
        parts.append(grain_text)

    return ", ".join(parts)


def _build_world_elements_short(elements: list[dict], scene_refs: list = None) -> str:
    """Build a SHORT world elements prompt — names/keywords only, no verbose descriptions."""
    if scene_refs:
        elem_lookup = {e["id"]: e for e in elements}
        names = []
        for ref in scene_refs:
            elem = elem_lookup.get(ref.get("element_id"))
            if elem:
                names.append(elem["name"])
        return ", ".join(names) if names else ""
    else:
        names = [e["name"] for e in elements]
        return ", ".join(names) if names else ""


def detect_segment_type(text: str, start: float, end: float, duration: float,
                        prev_text: str = "", all_texts: list = None) -> str:
    """Detect the segment type (verse, chorus, bridge, etc.) from lyrics.

    Uses heuristics:
    - Section markers: [Chorus], [Verse 1], etc.
    - Repetition: lines that appear 3+ times are likely chorus
    - Position: first 10% = intro, last 5% = outro
    - No text = instrumental
    - Short + early/late = intro/outro
    """
    import re
    stripped = text.strip()

    # Empty text = instrumental
    if not stripped:
        return "instrumental"

    # Check for explicit section markers
    for stype, pattern in _SECTION_PATTERNS.items():
        if re.match(pattern, stripped):
            return stype

    # Position-based heuristics
    relative_pos = start / max(duration, 1)
    segment_dur = end - start

    if relative_pos < 0.05 and segment_dur < 5:
        return "intro"
    if relative_pos > 0.92 and segment_dur < 5:
        return "outro"

    # Repetition detection (chorus heuristic)
    if all_texts:
        count = sum(1 for t in all_texts if t.strip().lower() == stripped.lower())
        if count >= 3:
            return "chorus"
        if count == 2:
            return "chorus"

    # Default to verse
    return "verse"


def classify_all_segments(storyboard: dict):
    """Auto-classify segment types for all scenes in the storyboard."""
    scenes = storyboard["scenes"]
    duration = storyboard.get("audio_analysis", {}).get("duration", 0)
    if duration == 0 and scenes:
        duration = scenes[-1]["end"]

    all_texts = [s.get("text", "") for s in scenes]

    for scene in scenes:
        if not scene.get("segment_type"):
            scene["segment_type"] = detect_segment_type(
                scene.get("text", ""),
                scene["start"],
                scene["end"],
                duration,
                all_texts=all_texts,
            )

    logger.info(f"Classified {len(scenes)} scenes by segment type")

    # Print summary
    from collections import Counter
    counts = Counter(s.get("segment_type", "unknown") for s in scenes)
    for stype, count in sorted(counts.items()):
        print(f"  {stype:15s}: {count} scenes")


# ─────────────────────────────────────────────
# Section Grouping (for section-level table UI)
# ─────────────────────────────────────────────

def group_scenes_into_sections(storyboard: dict) -> list[dict]:
    """Group consecutive scenes with the same segment_type into sections.

    Returns a list of section dicts, each containing:
        id, label, segment_type, start, end, child_scene_indices,
        representative_idx, theme, aesthetics_override, init_image_path
    """
    scenes = storyboard["scenes"]
    if not scenes:
        return []

    sections = []
    type_counts = {}  # Track counts for labeling: "Verse 1", "Verse 2", etc.

    current_type = scenes[0].get("segment_type", "verse")
    current_indices = [0]

    for idx in range(1, len(scenes)):
        seg_type = scenes[idx].get("segment_type", "verse")
        if seg_type == current_type:
            current_indices.append(idx)
        else:
            # Close current section
            sections.append(_make_section(scenes, current_type, current_indices, type_counts))
            current_type = seg_type
            current_indices = [idx]

    # Close final section
    if current_indices:
        sections.append(_make_section(scenes, current_type, current_indices, type_counts))

    # Assign sequential IDs
    for i, sec in enumerate(sections):
        sec["id"] = i

    logger.info(f"Grouped {len(scenes)} scenes into {len(sections)} sections")
    return sections


def _make_section(scenes: list, seg_type: str, indices: list, type_counts: dict) -> dict:
    """Helper: create a section dict from a group of scene indices."""
    type_counts[seg_type] = type_counts.get(seg_type, 0) + 1
    count = type_counts[seg_type]

    # Label: "Verse 1", "Chorus 2", etc.  Single-occurrence types get no number.
    label = f"{seg_type.capitalize()} {count}"

    first = scenes[indices[0]]
    last = scenes[indices[-1]]
    mid_idx = indices[len(indices) // 2]

    # Inherit theme from representative scene
    rep_scene = scenes[mid_idx]

    return {
        "id": 0,  # Will be reassigned
        "label": label,
        "segment_type": seg_type,
        "start": first.get("start", 0),
        "end": last.get("end", 0),
        "child_scene_indices": list(indices),
        "representative_idx": mid_idx,
        "theme": rep_scene.get("theme", ""),
        "aesthetics_override": "",
        "init_image_path": None,
    }


def build_section_table_data(
    storyboard: dict,
    sections: list[dict],
    world_elements: list = None,
    camera_settings: dict = None,
) -> list[dict]:
    """Build display data for the section-level song structure table.

    Returns a list of dicts (one per section) with:
        id, label, segment_type, start, end, child_count,
        combined_lyrics, theme, aesthetics_summary,
        init_image_path, representative_idx
    """
    scenes = storyboard["scenes"]
    w_elems = world_elements or storyboard.get("world_elements", [])
    cam = camera_settings or storyboard.get("camera_settings", {})

    rows = []
    for sec in sections:
        child_indices = sec["child_scene_indices"]

        # Combine lyrics from all child scenes
        lyrics_parts = []
        for ci in child_indices:
            txt = scenes[ci].get("text", "").strip()
            if txt and txt not in lyrics_parts:
                lyrics_parts.append(txt)
        combined_lyrics = "\n".join(lyrics_parts)

        # Theme from representative scene
        rep_scene = scenes[sec["representative_idx"]]
        theme = sec.get("theme") or rep_scene.get("theme", "")

        # Aesthetics summary
        parts = []
        if theme:
            parts.append(f"Theme: {theme}")
        if w_elems:
            elem_names = [e["name"] for e in w_elems]
            parts.append(f"Elements: {', '.join(elem_names)}")
        if cam:
            cam_prompt = build_camera_prompt(cam)
            if cam_prompt:
                parts.append(f"Camera: {cam_prompt[:60]}")
        aesthetics = "\n".join(parts) if parts else "No aesthetics configured"

        rows.append({
            "id": sec["id"],
            "label": sec["label"],
            "segment_type": sec["segment_type"],
            "start": sec["start"],
            "end": sec["end"],
            "child_count": len(child_indices),
            "child_scene_indices": child_indices,
            "combined_lyrics": combined_lyrics,
            "theme": theme,
            "aesthetics_summary": aesthetics,
            "init_image_path": sec.get("init_image_path"),
            "representative_idx": sec["representative_idx"],
        })

    return rows


def propagate_section_edits(storyboard: dict, sections: list[dict]) -> None:
    """Push section-level edits down to all child scenes.

    Call this on approve — before save_storyboard().
    Propagates: segment_type, style_prefix (from aesthetics_override), theme.
    """
    scenes = storyboard["scenes"]
    for sec in sections:
        for ci in sec["child_scene_indices"]:
            scene = scenes[ci]
            scene["segment_type"] = sec["segment_type"]
            if sec.get("aesthetics_override", "").strip():
                scene["style_prefix"] = sec["aesthetics_override"].strip()
            if sec.get("theme"):
                scene["theme"] = sec["theme"]

    logger.info(f"Propagated edits from {len(sections)} sections to {len(scenes)} scenes")


def save_storyboard(storyboard: dict, path: str):
    """Save storyboard to YAML."""
    with open(path, "w") as f:
        yaml.dump(storyboard, f, default_flow_style=False, allow_unicode=True)
    logger.info(f"Storyboard saved to {path}")


def load_storyboard(path: str) -> dict:
    """Load storyboard from YAML."""
    with open(path) as f:
        return yaml.safe_load(f)


# ─────────────────────────────────────────────
# Scene Editor Helpers
# ─────────────────────────────────────────────

def _fmt_time(s: float) -> str:
    """Seconds -> M:SS.s"""
    m, sec = divmod(s, 60)
    return f"{int(m)}:{sec:04.1f}"


def print_scene_dashboard(
    storyboard: dict,
    show_resolved: bool = True,
    prompt_lag: bool = True,
    world_elements: list[dict] = None,
    camera_settings: dict = None,
):
    """Print a visual dashboard of all scenes with their settings.

    Displays: index, time range, segment type, lyrics, theme, overrides, and resolved prompt.
    """
    scenes = storyboard["scenes"]
    params = storyboard["params"]
    width, height = resolve_dimensions(params)

    print("=" * 80)
    print(f"  STORYBOARD: {len(scenes)} scenes | "
          f"{params.get('aspect_ratio', '?')} ({width}x{height}) | "
          f"{params.get('fps', 12)} fps | "
          f"mode: {params.get('animation_mode', '?')}")

    # Show camera settings if present
    cam = camera_settings or storyboard.get("camera_settings", {})
    if cam and any(v != "none" for v in cam.values()):
        cam_str = build_camera_prompt(cam)
        if cam_str:
            print(f"  Camera : {cam_str[:75]}")

    # Show world elements summary
    elems = world_elements or storyboard.get("world_elements", [])
    if elems:
        by_cat = defaultdict(int)
        for e in elems:
            by_cat[e["category"]] += 1
        elem_str = "  ".join(f"{c}:{n}" for c, n in by_cat.items())
        print(f"  World  : {len(elems)} elements ({elem_str})")

    print("=" * 80)

    for i, scene in enumerate(scenes):
        t0 = _fmt_time(scene["start"])
        t1 = _fmt_time(scene["end"])
        dur = scene["duration"]
        frames = scene["frames"]
        seg_type = scene.get("segment_type", "")
        seg_color = SEGMENT_COLORS.get(seg_type, "")
        seg_label = f" [{seg_type.upper()}]" if seg_type else ""

        print(f"\n{'─' * 80}")
        print(f"  Scene {i:3d}  │  {t0} → {t1}  ({dur:.1f}s, {frames} frames){seg_label}")
        print(f"{'─' * 80}")
        print(f"  Lyrics : {scene.get('text', '(none)')[:70]}")
        print(f"  Theme  : {scene.get('theme', '(none)')[:70]}")

        # Show element refs if any
        refs = scene.get("element_refs", [])
        if refs and elems:
            elem_lookup = {e["id"]: e for e in elems}
            ref_names = [elem_lookup.get(r.get("element_id"), {}).get("name", r.get("element_id", "?")) for r in refs]
            print(f"  Elements: {', '.join(ref_names)}")

        # Show overrides
        overrides = []
        if scene.get("prompt"):
            overrides.append(f"prompt = \"{scene['prompt'][:50]}...\"" if len(scene.get("prompt", "")) > 50 else f"prompt = \"{scene['prompt']}\"")
        if scene.get("style_prefix"):
            overrides.append(f"style_prefix = \"{scene['style_prefix']}\"")
        if scene.get("style_suffix"):
            overrides.append(f"style_suffix = \"{scene['style_suffix']}\"")
        if scene.get("animation_mode"):
            overrides.append(f"animation_mode = {scene['animation_mode']}")
        if scene.get("n_variations"):
            overrides.append(f"n_variations = {scene['n_variations']}")
        if scene.get("image_consistency") is not None:
            overrides.append(f"image_consistency = {scene['image_consistency']}")
        if scene.get("negative_prompt"):
            overrides.append(f"negative_prompt = \"{scene['negative_prompt'][:40]}\"")
        if scene.get("camera_overrides"):
            cam_over = build_camera_prompt(scene["camera_overrides"])
            if cam_over:
                overrides.append(f"camera = {cam_over[:40]}")

        if overrides:
            print(f"  Override: {' | '.join(overrides)}")
        else:
            print(f"  Override: (none)")

        if show_resolved:
            prev = scenes[i - 1] if i > 0 else None
            resolved = resolve_scene_prompt(
                scene, prev, prompt_lag,
                world_elements=elems or None,
                camera_settings=cam or None,
            )
            if len(resolved) > 100:
                resolved = resolved[:97] + "..."
            print(f"  Prompt → {resolved}")

    print(f"\n{'=' * 80}")
    total_frames = sum(s["frames"] for s in scenes)
    total_dur = sum(s["duration"] for s in scenes)
    print(f"  Total: {total_frames} frames | {total_dur:.1f}s")
    print("=" * 80)


def apply_scene_overrides(storyboard: dict, overrides: dict):
    """Apply batch overrides to scenes.

    Args:
        storyboard: The storyboard dict
        overrides: dict mapping scene_index (int) -> dict of field overrides
            e.g. {
                0: {"style_prefix": "neon cyberpunk"},
                3: {"prompt": "full custom prompt", "n_variations": 8},
                "all": {"style_suffix": "8k, masterpiece"},  # applied to all scenes
            }
    """
    scenes = storyboard["scenes"]

    # Apply "all" overrides first
    if "all" in overrides:
        for scene in scenes:
            for k, v in overrides["all"].items():
                scene[k] = v
        logger.info(f"Applied global override to all {len(scenes)} scenes: {list(overrides['all'].keys())}")

    # Apply per-scene overrides (these take priority over "all")
    for idx, fields in overrides.items():
        if idx == "all":
            continue
        idx = int(idx)
        if 0 <= idx < len(scenes):
            for k, v in fields.items():
                scenes[idx][k] = v
            logger.info(f"Scene {idx}: applied overrides {list(fields.keys())}")
        else:
            logger.warning(f"Scene index {idx} out of range (0-{len(scenes)-1})")


def apply_range_override(storyboard: dict, start: int, end: int, **fields):
    """Apply the same override to a range of scenes [start, end] inclusive."""
    scenes = storyboard["scenes"]
    for i in range(max(0, start), min(end + 1, len(scenes))):
        for k, v in fields.items():
            scenes[i][k] = v
    logger.info(f"Scenes {start}-{end}: applied {list(fields.keys())}")


# ─────────────────────────────────────────────
# Scene Subdivision
# ─────────────────────────────────────────────

def subdivide_long_scenes(storyboard: dict, max_duration_sigma: float = 1.5) -> dict:
    """Split unusually long scenes into smaller chunks."""
    scenes = storyboard["scenes"]
    if len(scenes) < 3:
        return storyboard

    durations = [s["duration"] for s in scenes]
    mean_dur = np.mean(durations)
    std_dur = np.std(durations)
    threshold = mean_dur + max_duration_sigma * std_dur

    new_scenes = []
    for scene in scenes:
        if scene["duration"] > threshold and scene["duration"] > mean_dur * 1.5:
            n_splits = max(2, int(np.ceil(scene["duration"] / mean_dur)))
            split_dur = scene["duration"] / n_splits
            for j in range(n_splits):
                sub = copy.deepcopy(scene)
                sub["start"] = scene["start"] + j * split_dur
                sub["end"] = scene["start"] + (j + 1) * split_dur
                sub["duration"] = split_dur
                sub["frames"] = max(1, int(split_dur * storyboard["params"]["fps"]))
                sub["id"] = len(new_scenes)
                sub["_parent_scene"] = scene["id"]
                new_scenes.append(sub)
        else:
            scene["id"] = len(new_scenes)
            new_scenes.append(scene)

    storyboard["scenes"] = new_scenes
    return storyboard


# ─────────────────────────────────────────────
# Frame Utilities
# ─────────────────────────────────────────────

def save_frame(image: Image.Image, scene_idx: int, root_path: Path, name: str = "frame") -> str:
    """Save a frame image and return the file path."""
    scene_dir = root_path / f"scene_{scene_idx:04d}"
    scene_dir.mkdir(parents=True, exist_ok=True)

    existing = list(scene_dir.glob(f"{name}_*.png"))
    frame_num = len(existing)
    fpath = scene_dir / f"{name}_{frame_num:06d}.png"
    image.save(fpath)
    return str(fpath)


def get_scene_frames(scene_idx: int, root_path: Path) -> list[str]:
    """Get sorted list of frame paths for a scene."""
    scene_dir = root_path / f"scene_{scene_idx:04d}"
    if not scene_dir.exists():
        return []
    frames = sorted(scene_dir.glob("*.png"), key=lambda p: p.stat().st_mtime)
    return [str(f) for f in frames]


def add_caption_to_image(
    image: Image.Image,
    text: str,
    font_size: int = 20,
    position: str = "bottom",
) -> Image.Image:
    """Overlay text caption on an image."""
    if not text:
        return image
    img = image.copy()
    draw = ImageDraw.Draw(img)
    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", font_size)
    except (OSError, IOError):
        font = ImageFont.load_default()

    bbox = draw.textbbox((0, 0), text, font=font)
    text_w = bbox[2] - bbox[0]
    text_h = bbox[3] - bbox[1]

    img_w, img_h = img.size
    x = (img_w - text_w) // 2
    if position == "bottom":
        y = img_h - text_h - 20
    else:
        y = 10

    # Draw background rectangle
    padding = 6
    draw.rectangle(
        [x - padding, y - padding, x + text_w + padding, y + text_h + padding],
        fill=(0, 0, 0, 180),
    )
    draw.text((x, y), text, fill="white", font=font)
    return img


# ─────────────────────────────────────────────
# TSP Frame Sorting (for variations mode)
# ─────────────────────────────────────────────

def tsp_sort_frames(images: list[Image.Image]) -> list[int]:
    """Reorder frames using TSP for smoother transitions.

    Falls back to sequential if too many frames or solver unavailable.
    """
    n = len(images)
    if n <= 2:
        return list(range(n))

    # For large sets, fall back to simple approach
    if n > 15:
        logger.warning(f"TSP sort with {n} frames too expensive, using sequential order")
        return list(range(n))

    try:
        from python_tsp.exact import solve_tsp_dynamic_programming

        # Build distance matrix from pixel differences
        flat = [np.array(img.resize((64, 64))).flatten().astype(float) for img in images]
        dists = squareform(pdist(flat, metric="euclidean"))
        permutation, _ = solve_tsp_dynamic_programming(dists)
        return permutation
    except Exception as e:
        logger.warning(f"TSP sort failed: {e}, using sequential order")
        return list(range(n))


# ─────────────────────────────────────────────
# Audio Download
# ─────────────────────────────────────────────

def _ensure_deno_installed() -> str:
    """Install deno JS runtime if not present. Returns path to deno binary."""
    deno_path = Path.home() / ".deno" / "bin" / "deno"

    # Also add to PATH immediately for this process
    deno_bin_dir = str(Path.home() / ".deno" / "bin")
    if deno_bin_dir not in os.environ.get("PATH", ""):
        os.environ["PATH"] = f"{deno_bin_dir}:{os.environ.get('PATH', '')}"

    if deno_path.exists():
        return str(deno_path)

    logger.info("Installing deno (required by yt-dlp for YouTube)...")
    result = subprocess.run(
        ["sh", "-c", "curl -fsSL https://deno.land/install.sh | sh"],
        capture_output=True, text=True,
    )
    if result.returncode != 0:
        logger.warning(f"Deno install output: {result.stderr[-500:]}")

    if deno_path.exists():
        logger.info(f"Deno installed at: {deno_path}")
        return str(deno_path)

    # Fallback: check if deno is anywhere on the system
    which_result = subprocess.run(["which", "deno"], capture_output=True, text=True)
    if which_result.returncode == 0:
        found = which_result.stdout.strip()
        logger.info(f"Deno found at: {found}")
        return found

    logger.warning("Deno installation could not be verified")
    return ""


def download_audio_from_youtube(url: str, output_dir: str) -> str:
    """Download audio from YouTube using yt-dlp."""
    Path(output_dir).mkdir(parents=True, exist_ok=True)

    # Ensure JS runtime is available (yt-dlp needs it for YouTube)
    deno_path = _ensure_deno_installed()

    # Update yt-dlp first (YouTube constantly changes)
    logger.info("Updating yt-dlp...")
    subprocess.run(
        ["pip", "install", "-q", "--upgrade", "yt-dlp"],
        capture_output=True, text=True,
    )

    output_template = str(Path(output_dir) / "audio.%(ext)s")
    cmd = [
        "yt-dlp",
        "-x",
        "--audio-format", "mp3",
        "--audio-quality", "0",
        "-o", output_template,
        "--no-playlist",
        "--force-overwrites",
        "--remote-components", "ejs:github",
    ]

    # Explicitly tell yt-dlp where deno is
    if deno_path:
        cmd.extend(["--js-runtimes", f"deno:{deno_path}"])

    # Use cookies file if available (needed for datacenter IPs blocked by YouTube)
    cookies_file = Path(output_dir).parent / "cookies.txt"
    if not cookies_file.exists():
        cookies_file = Path.home() / "cookies.txt"
    if not cookies_file.exists():
        cookies_file = Path("cookies.txt")
    if cookies_file.exists():
        cmd.extend(["--cookies", str(cookies_file)])
        logger.info(f"Using cookies from: {cookies_file}")

    cmd.append(url)

    logger.info(f"Downloading audio from: {url}")
    env = os.environ.copy()
    result = subprocess.run(cmd, capture_output=True, text=True, env=env)

    if result.returncode != 0:
        logger.error(f"yt-dlp stderr:\n{result.stderr}")
        logger.error(f"yt-dlp stdout:\n{result.stdout}")

        hint = ""
        if "403" in result.stderr:
            hint = (
                "\n\n--- YouTube is blocking this server's IP. Two fixes: ---\n"
                "1. Download the audio on your own machine and upload the mp3.\n"
                "2. Export YouTube cookies from your browser and place cookies.txt\n"
                "   in the project folder, home dir, or working dir.\n"
                "   Install the 'Get cookies.txt LOCALLY' browser extension,\n"
                "   go to youtube.com while logged in, export, and upload the file.\n"
            )

        raise RuntimeError(
            f"yt-dlp failed (exit {result.returncode}).\n"
            f"stderr: {result.stderr[-300:]}"
            f"{hint}"
        )

    # yt-dlp may produce the file with different extension handling
    for ext in ["mp3", "m4a", "wav", "opus", "webm"]:
        candidate = Path(output_dir) / f"audio.{ext}"
        if candidate.exists():
            if ext != "mp3":
                # Convert to mp3 via ffmpeg
                mp3_path = Path(output_dir) / "audio.mp3"
                subprocess.run(
                    ["ffmpeg", "-y", "-i", str(candidate), "-acodec", "libmp3lame", "-q:a", "0", str(mp3_path)],
                    check=True, capture_output=True,
                )
                candidate.unlink()
                return str(mp3_path)
            return str(candidate)

    # Check if any audio-like file was downloaded
    for f in Path(output_dir).glob("audio*"):
        logger.info(f"Found: {f}")

    raise FileNotFoundError(
        "yt-dlp did not produce an audio file. "
        "Check the URL or try downloading manually."
    )


# ─────────────────────────────────────────────
# Source Separation (Demucs)
# ─────────────────────────────────────────────

def separate_stems(audio_path: str, output_dir: str) -> dict[str, str]:
    """Separate audio into stems using demucs. Returns dict of stem_name -> path."""
    # Check if demucs is available
    try:
        import demucs  # noqa: F401
    except ImportError:
        logger.warning("demucs is not installed — skipping stem separation. "
                       "Install with: pip install demucs")
        print("⚠️  demucs not installed — skipping stem separation.")
        print("   Install with: pip install demucs")
        return {}

    logger.info("Separating audio stems with demucs...")
    cmd = ["python", "-m", "demucs", "-o", output_dir, audio_path]
    try:
        subprocess.run(cmd, check=True, capture_output=True, text=True)
    except subprocess.CalledProcessError as e:
        logger.warning(f"demucs failed: {e.stderr[:200] if e.stderr else 'unknown error'}")
        print(f"⚠️  Stem separation failed: {e.stderr[:200] if e.stderr else 'unknown error'}")
        return {}

    # Find the output directory demucs created
    demucs_out = Path(output_dir) / "htdemucs"
    audio_name = Path(audio_path).stem
    stems_dir = demucs_out / audio_name

    stems = {}
    if stems_dir.exists():
        for stem_file in stems_dir.glob("*.wav"):
            stems[stem_file.stem] = str(stem_file)

    return stems


# ─────────────────────────────────────────────
# Animation Engine
# ─────────────────────────────────────────────

class AnimationEngine:
    """Generates animation frames for each scene using FLUX."""

    def __init__(self, pipeline_manager: FluxPipelineManager, output_root: Path):
        self.pipe = pipeline_manager
        self.output_root = output_root
        self.frames_root = output_root / "frames"
        self.frames_root.mkdir(parents=True, exist_ok=True)

    def generate_init_images(
        self,
        storyboard: dict,
        prompt_lag: bool = True,
        regenerate: bool = False,
        world_elements: list[dict] = None,
        camera_settings: dict = None,
    ):
        """Generate anchor/init images for each scene."""
        scenes = storyboard["scenes"]
        params = storyboard["params"]
        # Pull from storyboard if not passed explicitly
        w_elems = world_elements or storyboard.get("world_elements")
        cam = camera_settings or storyboard.get("camera_settings")

        for idx, scene in enumerate(scenes):
            if scene.get("init_image_path") and not regenerate:
                if Path(scene["init_image_path"]).exists():
                    logger.info(f"Scene {idx}: init image exists, skipping")
                    continue

            prev_scene = scenes[idx - 1] if idx > 0 else None
            prompt = resolve_scene_prompt(
                scene, prev_scene, prompt_lag,
                world_elements=w_elems,
                camera_settings=cam,
            )
            scene["_resolved_prompt"] = prompt

            width, height = resolve_dimensions(params)
            logger.info(f"Scene {idx}: generating init image ({width}x{height}) for: {prompt[:80]}...")
            image = self.pipe.text2img(
                prompt=prompt,
                width=width,
                height=height,
                num_inference_steps=params.get("num_inference_steps", 4),
                guidance_scale=params.get("guidance_scale", 0.0),
            )

            fpath = save_frame(image, idx, self.frames_root, name="anchor")
            scene["init_image_path"] = fpath
            logger.info(f"Scene {idx}: saved init image to {fpath}")

    def animate_scene_variations(
        self,
        scene: dict,
        scene_idx: int,
        storyboard_params: dict,
    ) -> list[str]:
        """Animate a scene using variations mode (img2img with varying seeds)."""
        init_path = scene.get("init_image_path")
        if not init_path or not Path(init_path).exists():
            logger.warning(f"Scene {scene_idx}: no init image, skipping")
            return []

        existing = get_scene_frames(scene_idx, self.frames_root)
        n_needed = scene.get("n_variations", storyboard_params.get("n_variations", 5))
        n_needed = min(n_needed, scene["frames"])
        n_needed -= len(existing)

        if n_needed <= 0:
            return existing

        init_image = Image.open(init_path)
        prompt = scene.get("_resolved_prompt", scene.get("text", ""))
        consistency = scene.get("image_consistency", storyboard_params.get("image_consistency", 0.75))
        width, height = resolve_dimensions(storyboard_params)

        logger.info(f"Scene {scene_idx}: generating {n_needed} variations ({width}x{height})...")
        variations = self.pipe.get_variations(
            prompt=prompt,
            init_image=init_image,
            n_variations=n_needed,
            image_consistency=consistency,
            target_width=width,
            target_height=height,
            num_inference_steps=storyboard_params.get("num_inference_steps", 4),
        )

        new_paths = []
        for img in variations:
            fpath = save_frame(img, scene_idx, self.frames_root)
            new_paths.append(fpath)

        return existing + new_paths

    def animate_scene_img2img(
        self,
        scene: dict,
        scene_idx: int,
        storyboard_params: dict,
        audioreactive_signal: Optional[np.ndarray] = None,
        signal_times: Optional[np.ndarray] = None,
    ) -> list[str]:
        """Animate a scene using frame-by-frame img2img."""
        init_path = scene.get("init_image_path")
        if not init_path or not Path(init_path).exists():
            logger.warning(f"Scene {scene_idx}: no init image, skipping")
            return []

        existing = get_scene_frames(scene_idx, self.frames_root)
        n_total = scene["frames"]
        n_done = len(existing)

        if n_done >= n_total:
            return existing

        current_image = Image.open(existing[-1] if existing else init_path)
        prompt = scene.get("_resolved_prompt", scene.get("text", ""))
        width, height = resolve_dimensions(storyboard_params)

        # Ensure starting image matches global aspect ratio
        if current_image.size != (width, height):
            current_image = current_image.resize((width, height), Image.LANCZOS)

        # Base strength — how much each frame changes from previous
        base_strength = 1.0 - scene.get(
            "image_consistency",
            storyboard_params.get("image_consistency", 0.75),
        )

        fps = storyboard_params.get("fps", 12)
        scene_start = scene["start"]

        logger.info(f"Scene {scene_idx}: generating {n_total - n_done} img2img frames ({width}x{height})...")
        new_paths = []
        for frame_i in range(n_done, n_total):
            # Optionally modulate strength with audio signal
            strength = base_strength
            if audioreactive_signal is not None and signal_times is not None:
                t = scene_start + frame_i / fps
                sig_idx = int(np.argmin(np.abs(signal_times - t)))
                if sig_idx < len(audioreactive_signal):
                    # Map signal to strength modulation
                    sig_val = audioreactive_signal[sig_idx]
                    strength = base_strength * (0.5 + 0.5 * sig_val)
                    strength = np.clip(strength, 0.05, 0.95)

            img = self.pipe.img2img(
                prompt=prompt,
                image=current_image,
                strength=float(strength),
                num_inference_steps=storyboard_params.get("num_inference_steps", 4),
                guidance_scale=storyboard_params.get("guidance_scale", 0.0),
                target_width=width,
                target_height=height,
            )

            fpath = save_frame(img, scene_idx, self.frames_root)
            new_paths.append(fpath)
            current_image = img

        return existing + new_paths

    def animate_all_scenes(
        self,
        storyboard: dict,
        audioreactive_signal: Optional[np.ndarray] = None,
        signal_times: Optional[np.ndarray] = None,
    ) -> dict:
        """Animate every scene in the storyboard. Returns scene_idx -> frame_paths."""
        params = storyboard["params"]
        default_mode = params.get("animation_mode", "variations_tsp")
        results = {}

        for idx, scene in enumerate(storyboard["scenes"]):
            mode = scene.get("animation_mode") or default_mode
            mode = mode.lower().replace(" ", "_")

            logger.info(f"Scene {idx}: animation mode = {mode}")

            if mode in ("variations", "variations_tsp"):
                paths = self.animate_scene_variations(scene, idx, params)
                if "tsp" in mode and len(paths) > 1:
                    images = [Image.open(p) for p in paths]
                    order = tsp_sort_frames(images)
                    paths = [paths[i] for i in order]
            elif mode == "img2img":
                paths = self.animate_scene_img2img(
                    scene, idx, params, audioreactive_signal, signal_times
                )
            elif mode == "static":
                paths = [scene.get("init_image_path", "")]
            else:
                logger.warning(f"Scene {idx}: unknown mode '{mode}', defaulting to variations")
                paths = self.animate_scene_variations(scene, idx, params)

            results[idx] = paths

        return results


# ─────────────────────────────────────────────
# Video Compilation
# ─────────────────────────────────────────────

def compile_video(
    storyboard: dict,
    scene_frames: dict,
    audio_path: str,
    output_path: str,
    add_captions: bool = False,
    upscale: bool = False,
    export_preset: str = None,
):
    """Compile frames into a video with audio using ffmpeg.

    Args:
        export_preset: Optional platform preset key (e.g. "youtube", "tiktok", "instagram-reels").
            If set, overrides resolution, fps, bitrate, and codec from the preset.
    """
    params = storyboard["params"]
    fps = params["fps"]
    width, height = resolve_dimensions(params)

    # Apply platform export preset if specified
    preset = PLATFORM_PRESETS.get(export_preset) if export_preset else None
    if preset:
        out_w = preset["width"]
        out_h = preset["height"]
        fps = preset["fps"]
        codec = preset.get("codec", "libx264")
        crf = preset.get("crf", 23)
        bitrate = preset.get("bitrate")
        max_dur = preset.get("max_duration")
        logger.info(f"Using export preset '{export_preset}': {preset['name']} {out_w}x{out_h}@{fps}fps")
    else:
        if upscale:
            out_w, out_h = width * 2, height * 2
        else:
            out_w, out_h = width, height
        codec = "libx264"
        crf = 25
        bitrate = None
        max_dur = None

    # Build ffmpeg concat file
    concat_dir = Path(output_path).parent
    concat_file = concat_dir / "scenes.txt"

    lines = []
    for idx, scene in enumerate(storyboard["scenes"]):
        frame_paths = scene_frames.get(idx, [])
        if not frame_paths:
            continue

        frame_cycle = cycle(frame_paths)
        for frame_i in range(scene["frames"]):
            fpath = Path(next(frame_cycle))
            if not fpath.exists():
                continue

            if add_captions and scene.get("text"):
                img = Image.open(fpath)
                captioned = add_caption_to_image(img, scene["text"])
                cap_dir = fpath.parent / "captioned"
                cap_dir.mkdir(exist_ok=True, parents=True)
                cap_path = cap_dir / fpath.name
                captioned.save(cap_path)
                fpath = cap_path

            lines.append(f"file '{fpath.absolute()}'")
            lines.append(f"duration {1/fps}")

    with open(concat_file, "w") as f:
        f.write("\n".join(lines))

    cmd = [
        "ffmpeg", "-y",
        "-f", "concat", "-safe", "0",
        "-i", str(concat_file),
        "-i", audio_path,
        "-r", str(fps),
        "-vf", f"scale={out_w}:{out_h}:flags=lanczos",
        "-c:v", codec,
        "-pix_fmt", "yuv420p",
        "-crf", str(crf),
        "-preset", "veryfast",
        "-shortest",
    ]

    if bitrate:
        cmd.extend(["-b:v", bitrate])

    if max_dur:
        cmd.extend(["-t", str(max_dur)])

    cmd.append(output_path)

    logger.info(f"Compiling video: {output_path} ({out_w}x{out_h}@{fps}fps)")
    subprocess.run(cmd, check=True, capture_output=True, text=True)
    logger.info(f"Video saved to: {output_path}")
    return output_path


def export_for_platforms(
    storyboard: dict,
    scene_frames: dict,
    audio_path: str,
    output_dir: str,
    presets: list[str] = None,
    add_captions: bool = False,
) -> dict[str, str]:
    """Export video for multiple platforms at once.

    Args:
        presets: List of preset keys. Defaults to ["youtube", "instagram-reels", "tiktok"]

    Returns:
        Dict mapping preset_key -> output file path
    """
    if presets is None:
        presets = ["youtube", "instagram-reels", "tiktok"]

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    results = {}

    for preset_key in presets:
        if preset_key not in PLATFORM_PRESETS:
            logger.warning(f"Unknown preset '{preset_key}', skipping")
            continue
        preset = PLATFORM_PRESETS[preset_key]
        fname = f"output_{preset_key}.mp4"
        fpath = str(out_dir / fname)
        logger.info(f"Exporting for {preset['name']}...")
        compile_video(
            storyboard, scene_frames, audio_path, fpath,
            add_captions=add_captions, export_preset=preset_key,
        )
        results[preset_key] = fpath

    return results


# ─────────────────────────────────────────────
# Full Pipeline
# ─────────────────────────────────────────────

def run_pipeline(config: dict) -> str:
    """Execute the full VKTRS-FLUX pipeline.

    Config keys:
        audio_source: str       - Path to audio file or YouTube URL
        project_dir: str        - Output directory for the project
        theme_prompts: list     - List of theme prompt strings
        params: dict            - Override default params
        prompt_lag: bool        - Use previous scene text in prompts (default True)
        add_captions: bool      - Overlay text on frames (default False)
        upscale: bool           - 2x upscale output (default False)
        animation_mode: str     - Default animation mode (default "variations_tsp")
        audioreactive: dict     - Optional audioreactive config
            signal_type: str    - "onset_strength", "rms", etc.
            audio_path: str     - Path to audio (or stem) to use for signal
    """
    project_dir = Path(config["project_dir"])
    project_dir.mkdir(parents=True, exist_ok=True)

    params = {**DEFAULT_PARAMS, **config.get("params", {})}
    if config.get("animation_mode"):
        params["animation_mode"] = config["animation_mode"]

    # Step 1: Get audio
    audio_source = config["audio_source"]
    if audio_source.startswith(("http://", "https://")):
        audio_path = download_audio_from_youtube(audio_source, str(project_dir))
    else:
        audio_path = audio_source

    # Step 2: Transcribe
    storyboard_path = project_dir / "storyboard.yaml"
    if storyboard_path.exists() and config.get("resume", False):
        logger.info("Resuming from existing storyboard")
        storyboard = load_storyboard(str(storyboard_path))
    else:
        transcription = transcribe_audio(audio_path, model_name=params.get("whisper_model", "base"))
        audio_analysis = analyze_audio_structure(audio_path)

        # Step 3: Build storyboard
        storyboard = create_storyboard(transcription, audio_analysis, params)
        storyboard = subdivide_long_scenes(storyboard)

        # Step 4: Assign themes
        theme_prompts = config.get("theme_prompts", [])
        if theme_prompts:
            # Re-analyze with segment labels for theme assignment
            full_analysis = analyze_audio_structure(audio_path, n_segments=len(theme_prompts))
            storyboard["audio_analysis"]["segment_labels"] = full_analysis["segment_labels"]
            storyboard["audio_analysis"]["segment_frame_times"] = full_analysis["segment_frame_times"]
            assign_themes(storyboard, theme_prompts, infer_structure=True)

        storyboard["params"]["audio_path"] = audio_path
        save_storyboard(storyboard, str(storyboard_path))

    # Step 5: Initialize FLUX
    pipe_manager = FluxPipelineManager(
        model_name=params.get("model", "schnell"),
        enable_cpu_offload=params.get("cpu_offload", False),
    )

    engine = AnimationEngine(pipe_manager, project_dir)

    # Step 6: Generate init images
    engine.generate_init_images(
        storyboard,
        prompt_lag=config.get("prompt_lag", True),
        regenerate=config.get("regenerate_init_images", False),
    )
    save_storyboard(storyboard, str(storyboard_path))

    # Step 7: Audioreactive signal (optional)
    ar_signal = None
    ar_times = None
    ar_config = config.get("audioreactive")
    if ar_config:
        ar_audio = ar_config.get("audio_path", audio_path)
        ar_signal, ar_times = extract_audioreactive_signal(
            ar_audio,
            signal_type=ar_config.get("signal_type", "onset_strength"),
        )

    # Step 8: Animate all scenes
    scene_frames = engine.animate_all_scenes(storyboard, ar_signal, ar_times)

    # Step 9: Compile video
    output_path = str(project_dir / "output.mp4")
    compile_video(
        storyboard,
        scene_frames,
        audio_path,
        output_path,
        add_captions=config.get("add_captions", False),
        upscale=config.get("upscale", False),
    )

    # Cleanup GPU memory
    pipe_manager.unload()

    save_storyboard(storyboard, str(storyboard_path))
    return output_path
