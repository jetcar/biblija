#!/usr/bin/env python3
"""Local GPU AI Image-to-Video anime short generator for «Книга Света и Меры».

Runs Lightricks/LTX-Video-0.9.5 (LTXImageToVideoPipeline) on 8 GB VRAM GPUs
(e.g. NVIDIA RTX 3060 Ti + 32 GB RAM) with zero-OOM architecture:
  1. Encodes all scene prompts with T5 on CPU (0 GB VRAM).
  2. Deletes T5 text_encoder completely before GPU diffusion.
  3. Runs transformer + tiled VAE with model_cpu_offload (~5.5-6.5 GB peak VRAM).
  4. Assembles a pure-animation anime short (NO voiceover, NO narration subtitles)
     with uplifting stereo piano & strings OST and crisp 720p H.264/AAC encoding.
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
COMICS_DIR = ROOT_DIR / "comics"
TOOLS_DIR = Path(__file__).resolve().parent
HF_CACHE = TOOLS_DIR / ".hf_cache"
HF_CACHE.mkdir(parents=True, exist_ok=True)

# Keep all HuggingFace weights neatly on E: inside gitignored tools/.hf_cache
os.environ.setdefault("HF_HOME", str(HF_CACHE))
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

import cv2  # noqa: E402
import imageio_ffmpeg  # noqa: E402
import numpy as np  # noqa: E402
import soundfile as sf  # noqa: E402
import torch  # noqa: E402
from diffusers import (  # noqa: E402
    AutoencoderKLLTXVideo,
    BitsAndBytesConfig,
    LTXImageToVideoPipeline,
    LTXVideoTransformer3DModel,
)
from PIL import Image  # noqa: E402

sys.path.insert(0, str(TOOLS_DIR))
import generate_anime as ga_vis  # noqa: E402

MODEL_ID = "Lightricks/LTX-Video-0.9.5"
NEGATIVE_PROMPT = (
    "worst quality, low quality, blurry, jittery, distorted, morphing faces, "
    "deformed hands, text, letters, subtitles, watermark, logo, static image, frozen"
)

# Tailored motion prompts per chapter (image-to-video animation prompts)
CHAPTER_MOTION_PROMPTS: dict[str, list[str]] = {
    "04-book-of-parables/03-gardener-and-algorithm": [
        (
            "Crisp Japanese theatrical anime film animation, Makoto Shinkai cel-shaded style: "
            "the young man sits calmly at his desk with steady features, breathing gently and blinking softly "
            "as the golden holographic rings rotate smoothly in midair, glowing golden butterflies flap their wings "
            "and circle the luminous lotus flowers, soft rain reflections shimmer outside the dark studio windows, "
            "smooth slow camera push-in, sharp anime lineart."
        ),
        (
            "Crisp Japanese theatrical anime film animation, Makoto Shinkai cel-shaded style: "
            "the young man stands calmly with a gentle warm smile and steady hands as the golden geometric "
            "wireframe grid above the desk dissolves smoothly upward into dozens of luminous glowing dandelion seeds "
            "and warm light sparks drifting upward toward the starry night window, subtle hair sway, "
            "smooth gentle camera drift, sharp anime lineart."
        ),
        (
            "Crisp Japanese theatrical anime film animation, Makoto Shinkai cel-shaded style: "
            "the radiant golden-violet wild lotus flower glows brightly and gently opens its petals as streams "
            "of warm golden pollen sparks and luminous petals drift upward through volumetric shafts of starlight, "
            "gentle night breeze softly stirs the hair and coats of the two calm standing figures, "
            "wild glowing foliage sways softly, sharp anime lineart."
        ),
    ],
}


def upscale_anime_frame(frame_rgb: np.ndarray, out_w: int, out_h: int) -> np.ndarray:
    """Upscale AI video frame to 720p with Lanczos + subtle unsharp mask for crisp anime lines."""
    up = cv2.resize(frame_rgb, (out_w, out_h), interpolation=cv2.INTER_LANCZOS4)
    blur = cv2.GaussianBlur(up, (0, 0), sigmaX=1.0)
    sharp = cv2.addWeighted(up, 1.18, blur, -0.18, 0)
    return sharp


def apply_cinema_bars(frame: np.ndarray, bar_px: int = 36) -> np.ndarray:
    out = frame.copy()
    out[:bar_px, :, :] = 6
    out[-bar_px:, :, :] = 6
    out[bar_px : bar_px + 1, :, :] = (64, 52, 34)
    out[-bar_px - 1 : -bar_px, :, :] = (64, 52, 34)
    return out


def generate_ai_anime(
    chapter_id: str,
    width: int = 640,
    height: int = 352,
    num_frames: int = 65,
    steps: int = 30,
    fps: int = 24,
    out_w: int = 1280,
    out_h: int = 720,
) -> Path:
    t0_all = time.time()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required for local LTX-Video generation.")

    gpu_name = torch.cuda.get_device_name(0)
    vram_gb = torch.cuda.get_device_properties(0).total_memory / 1e9
    print(f"[GPU] {gpu_name} ({vram_gb:.2f} GB VRAM) | Model: {MODEL_ID}", flush=True)

    chap_dir = COMICS_DIR.joinpath(*chapter_id.split("/"))
    manifest_path = chap_dir / "comic.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"comic.json not found: {manifest_path}")
    comic = json.loads(manifest_path.read_text(encoding="utf-8"))
    panels_meta = comic.get("panels") or []
    if not panels_meta:
        raise RuntimeError(f"No panels in {manifest_path}")

    prompts = CHAPTER_MOTION_PROMPTS.get(chapter_id)
    if not prompts or len(prompts) < len(panels_meta):
        # Fallback generic motion prompts if run on another chapter
        prompts = [
            (
                "Japanese theatrical anime animation, smooth natural cinematic motion, "
                "gentle wind moving hair and foliage, shimmering volumetric light particles drifting softly, "
                "subtle camera glide, Makoto Shinkai anime film quality."
            )
            for _ in panels_meta
        ]

    # Load source panel images
    src_images: list[Image.Image] = []
    for p in panels_meta:
        p_path = chap_dir / p["image"]
        if not p_path.is_file():
            raise FileNotFoundError(f"Missing panel: {p_path}")
        src_images.append(Image.open(p_path).convert("RGB"))

    # Stage A (Zero-OOM): Load ONLY text_encoder + tokenizer on CPU (0 GB VRAM) to encode all prompts
    print(f"[1/4] Loading T5 text encoder on CPU & encoding {len(panels_meta)} motion prompts (0 GB VRAM)...", flush=True)
    enc_pipe = LTXImageToVideoPipeline.from_pretrained(
        MODEL_ID,
        transformer=None,
        vae=None,
        torch_dtype=torch.bfloat16,
    )
    encoded_prompts = []
    with torch.inference_mode():
        for idx, pr in enumerate(prompts[: len(panels_meta)]):
            t_enc = time.time()
            pe, pam, npe, npam = enc_pipe.encode_prompt(
                prompt=pr,
                negative_prompt=NEGATIVE_PROMPT,
                do_classifier_free_guidance=True,
                device=torch.device("cpu"),
                dtype=torch.bfloat16,
            )
            encoded_prompts.append((pe, pam, npe, npam))
            print(f"      Prompt {idx + 1}/{len(panels_meta)} encoded in {time.time() - t_enc:.1f}s", flush=True)

    # Free 9.5 GB T5 encoder completely before loading GPU weights
    del enc_pipe
    gc.collect()

    # Stage B (Zero-Spill): Load 4-bit NF4 transformer (~1.3 GB) + tiled VAE (~0.8 GB) directly onto CUDA (~2.1 GB total!)
    print(f"[2/4] Loading 4-bit NF4 transformer + tiled VAE onto {gpu_name}...", flush=True)
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    )
    transformer = LTXVideoTransformer3DModel.from_pretrained(
        MODEL_ID,
        subfolder="transformer",
        quantization_config=bnb_config,
        torch_dtype=torch.bfloat16,
    )
    vae = AutoencoderKLLTXVideo.from_pretrained(
        MODEL_ID,
        subfolder="vae",
        torch_dtype=torch.bfloat16,
    ).to("cuda")
    vae.enable_tiling()

    pipe = LTXImageToVideoPipeline.from_pretrained(
        MODEL_ID,
        text_encoder=None,
        tokenizer=None,
        transformer=transformer,
        vae=vae,
        torch_dtype=torch.bfloat16,
    )
    loaded_vram_gb = torch.cuda.memory_allocated() / 1e9
    print(f"      Loaded static GPU weights: {loaded_vram_gb:.2f} GB VRAM (device={pipe._execution_device})", flush=True)

    print(f"[3/4] Generating {len(panels_meta)} AI-animated shots ({width}x{height}, {num_frames}f @ {fps}fps, {steps} steps)...", flush=True)
    animated_shots: list[list[np.ndarray]] = []
    seeds = [1042, 2084, 3126, 4168, 5210]

    for idx, pil_img in enumerate(src_images):
        pe, pam, npe, npam = encoded_prompts[idx]
        cur_w, cur_h, cur_nf = width, height, num_frames
        shot_frames_pil = None

        for attempt in range(2):
            try:
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats()
                resized_in = pil_img.resize((cur_w, cur_h), Image.Resampling.LANCZOS)
                gen = torch.Generator(device="cuda").manual_seed(seeds[idx % len(seeds)])
                t_shot = time.time()
                with torch.inference_mode():
                    result = pipe(
                        image=resized_in,
                        prompt_embeds=pe.to("cuda", dtype=torch.bfloat16),
                        prompt_attention_mask=pam.to("cuda"),
                        negative_prompt_embeds=npe.to("cuda", dtype=torch.bfloat16),
                        negative_prompt_attention_mask=npam.to("cuda"),
                        width=cur_w,
                        height=cur_h,
                        num_frames=cur_nf,
                        num_inference_steps=steps,
                        guidance_scale=3.2,
                        decode_timestep=0.025,
                        decode_noise_scale=0.015,
                        generator=gen,
                    )
                shot_frames_pil = result.frames[0]
                peak_gb = torch.cuda.max_memory_allocated() / 1e9
                print(
                    f"      Shot {idx + 1}/{len(src_images)} done in {time.time() - t_shot:.1f}s "
                    f"({cur_w}x{cur_h}, {len(shot_frames_pil)} frames, peak VRAM {peak_gb:.2f} GB)",
                    flush=True,
                )
                break
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                gc.collect()
                if attempt == 0:
                    cur_w, cur_h, cur_nf = 576, 320, 57
                    print(
                        f"      [WARN] CUDA OOM on Shot {idx + 1} at {width}x{height}/{num_frames}f — "
                        f"retrying at {cur_w}x{cur_h}/{cur_nf}f...",
                        flush=True,
                    )
                else:
                    raise

        assert shot_frames_pil is not None
        # Convert & upscale each animated frame to crisp 1280x720 RGB
        shot_np = [upscale_anime_frame(np.asarray(fr.convert("RGB"), dtype=np.uint8), out_w, out_h) for fr in shot_frames_pil]
        animated_shots.append(shot_np)
        del shot_frames_pil
        torch.cuda.empty_cache()

    # Free GPU completely before final FFmpeg assembly
    del pipe
    gc.collect()
    torch.cuda.empty_cache()

    # --- Assemble Pure-Animation Short (NO voiceover, NO narration subtitles!) ---
    print("[4/4] Assembling pure-animation 720p anime short + uplifting piano OST...", flush=True)
    epigraph = (comic.get("epigraph") or "").strip()
    intro_card = ga_vis.render_title_card_layer(
        out_w,
        out_h,
        kicker="Книга Света и Меры",
        title=comic.get("title") or chapter_id,
        subtitle=epigraph or "Современное Писание о Создателе, душе и законах бытия",
        warm_horizon=False,
    )
    outro_card = ga_vis.render_title_card_layer(
        out_w,
        out_h,
        kicker="Книга Света и Меры",
        title="Свет, разум и мера",
        subtitle="passi.cloud/biblija",
        warm_horizon=True,
    )

    intro_n = int(round(2.6 * fps))
    outro_n = int(round(3.0 * fps))
    xfade_n = int(round(0.5 * fps))
    bar_px = 36

    # Build clip list: [intro, shot1, shot2, ..., outro]
    clips: list[list[np.ndarray]] = []
    # Intro clip with smooth fade-in from black & subtle slow drift
    intro_clip = []
    for i in range(intro_n):
        prog = i / max(1, intro_n - 1)
        fr = ga_vis.ken_burns_frame(intro_card, out_w, out_h, prog, (1.00, 1.04, 0.5, 0.5, 0.5, 0.5))
        if i < int(0.8 * fps):
            fr = (fr.astype(np.float32) * (i / (0.8 * fps))).astype(np.uint8)
        intro_clip.append(fr)
    clips.append(intro_clip)

    for shot in animated_shots:
        clips.append(shot)

    # Outro clip with smooth fade-to-black
    outro_clip = []
    for i in range(outro_n):
        prog = i / max(1, outro_n - 1)
        fr = ga_vis.ken_burns_frame(outro_card, out_w, out_h, prog, (1.00, 1.04, 0.5, 0.5, 0.5, 0.5))
        rem = outro_n - 1 - i
        if rem < int(1.2 * fps):
            fr = (fr.astype(np.float32) * (rem / (1.2 * fps))).astype(np.uint8)
        outro_clip.append(fr)
    clips.append(outro_clip)

    # Crossfade-join all clips into a single continuous frame sequence
    timeline: list[np.ndarray] = list(clips[0])
    scene_starts_sec: list[float] = [0.0]
    for nxt in clips[1:]:
        ov = min(xfade_n, len(timeline) // 3, len(nxt) // 3)
        scene_starts_sec.append((len(timeline) - ov) / fps)
        if ov > 0:
            for k in range(ov):
                a = (k + 1) / (ov + 1)
                a = a * a * (3.0 - 2.0 * a)
                blended = np.clip(
                    timeline[-ov + k].astype(np.float32) * (1.0 - a) + nxt[k].astype(np.float32) * a,
                    0,
                    255,
                ).astype(np.uint8)
                timeline[-ov + k] = blended
            timeline.extend(nxt[ov:])
        else:
            timeline.extend(nxt)

    total_sec = len(timeline) / fps
    # Pure uplifting piano & strings OST (NO voiceover!)
    music = ga_vis.build_ambient_music(total_sec, scene_starts_sec)
    music = np.clip(music * 0.72, -0.95, 0.95).astype(np.float32)

    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tf:
        wav_path = Path(tf.name)
    sf.write(str(wav_path), music, ga_vis.SAMPLE_RATE, subtype="PCM_16")

    out_mp4 = chap_dir / "anime.mp4"
    tmp_mp4 = chap_dir / "anime.ai.tmp.mp4"
    ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
    cmd = [
        ffmpeg_exe,
        "-y",
        "-f", "rawvideo",
        "-vcodec", "rawvideo",
        "-pix_fmt", "rgb24",
        "-s", f"{out_w}x{out_h}",
        "-r", str(fps),
        "-i", "-",
        "-i", str(wav_path),
        "-c:v", "libx264",
        "-preset", "medium",
        "-crf", "19",
        "-pix_fmt", "yuv420p",
        "-c:a", "aac",
        "-b:a", "192k",
        "-movflags", "+faststart",
        "-shortest",
        str(tmp_mp4),
    ]

    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    assert proc.stdin is not None
    try:
        for fr in timeline:
            proc.stdin.write(apply_cinema_bars(fr, bar_px=bar_px).tobytes())
        proc.stdin.close()
        stderr_out = proc.stderr.read().decode("utf-8", errors="replace") if proc.stderr else ""
        ret = proc.wait()
        if ret != 0:
            raise RuntimeError(f"FFmpeg failed (code {ret}):\n{stderr_out[-1200:]}")
        os.replace(tmp_mp4, out_mp4)
    finally:
        if wav_path.is_file():
            try:
                wav_path.unlink()
            except OSError:
                pass
        if tmp_mp4.is_file():
            try:
                tmp_mp4.unlink()
            except OSError:
                pass

    mb = out_mp4.stat().st_size / (1024 * 1024)
    print(f"[DONE] {out_mp4} ({mb:.2f} MB, {total_sec:.1f}s @ {fps}fps, total {time.time() - t0_all:.1f}s)", flush=True)
    return out_mp4


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate a true local GPU AI-animated anime short (no voiceover).")
    parser.add_argument("--chapter", default="04-book-of-parables/03-gardener-and-algorithm")
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=352)
    parser.add_argument("--num-frames", type=int, default=65)
    parser.add_argument("--steps", type=int, default=30)
    parser.add_argument("--fps", type=int, default=24)
    args = parser.parse_args()
    generate_ai_anime(
        args.chapter,
        width=args.width,
        height=args.height,
        num_frames=args.num_frames,
        steps=args.steps,
        fps=args.fps,
    )


if __name__ == "__main__":
    main()
