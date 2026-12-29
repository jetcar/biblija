#!/usr/bin/env python3
"""Assemble the 1008 rendered Blender 5.2 EEVEE frames + synchronized SFX & piano OST
into the final 42-second 3D cel-shaded anime short (ZERO voiceover!).

Audio timeline (42.0s, 48 kHz stereo):
  0.0 - 13.0s (Scenes 1-2): Mechanical metronome ticks + cold minimalist glass-synth + laser snap at 10.0s
 13.0 - 20.0s (Scene 3):    Crisp crystal switch click at 14.0s + shimmering harp/chime shatter cascade
 20.0 - 27.0s (Scene 4):    Stereo falling rain + rushing wind gusts + gentle solo piano notes
 27.0 - 42.0s (Scenes 5-6): Rain fades -> lush uplifting G-Major anime piano & warm strings crescendo -> final Gadd9
"""
from __future__ import annotations

import math
import os
import subprocess
import sys
import tempfile
import textwrap
import time
from pathlib import Path

import imageio_ffmpeg
import numpy as np
import soundfile as sf
from PIL import Image, ImageDraw, ImageFont
from scipy.signal import butter, sosfiltfilt

ROOT_DIR = Path(__file__).resolve().parent.parent
TOOLS_DIR = Path(__file__).resolve().parent
ANIME_DIR = ROOT_DIR / "anime" / "04-book-of-parables" / "03-gardener-and-algorithm"
FRAMES_DIR = ANIME_DIR / "frames"
OUT_MP4 = ROOT_DIR / "comics" / "04-book-of-parables" / "03-gardener-and-algorithm" / "anime.mp4"

sys.path.insert(0, str(TOOLS_DIR))
import generate_anime as ga  # noqa: E402

SR = 48000
FPS = 24
TOTAL_FRAMES = 1008
TOTAL_SEC = TOTAL_FRAMES / FPS  # 42.0s

FONT_SERIF_ITALIC = Path(r"C:\Windows\Fonts\georgiai.ttf")
FONT_SANS = Path(r"C:\Windows\Fonts\segoeui.ttf")


def load_font(path: Path, size: int) -> ImageFont.FreeTypeFont:
    if path.is_file():
        return ImageFont.truetype(str(path), size=size)
    return ImageFont.truetype(str(Path(r"C:\Windows\Fonts\arial.ttf")), size=size)


def add_mono(buf_l: np.ndarray, buf_r: np.ndarray, start_s: float, sig: np.ndarray, pan_l: float = 0.5) -> None:
    i0 = int(round(start_s * SR))
    if i0 >= len(buf_l) or i0 < 0:
        return
    i1 = min(len(buf_l), i0 + len(sig))
    seg = sig[: i1 - i0]
    buf_l[i0:i1] += seg * pan_l
    buf_r[i0:i1] += seg * (1.0 - pan_l)


def build_film_soundtrack() -> np.ndarray:
    """Synthesize synchronized 42.0s stereo SFX + uplifting anime piano OST (ZERO voiceover)."""
    n = int(round(TOTAL_SEC * SR))
    t = np.arange(n, dtype=np.float64) / SR
    rng = np.random.default_rng(2026)

    left = np.zeros(n, dtype=np.float64)
    right = np.zeros(n, dtype=np.float64)

    # --- 1. Scenes 1-2 (0..14.0s): Cold mechanical metronome ticks + crystalline minimal ostinato ---
    for sec in range(0, 14):
        # Crisp mechanical tick every 1.0s (synced with mechanical flower open/close every 24 frames!)
        dt = np.arange(int(0.06 * SR), dtype=np.float64) / SR
        tick = (0.28 * np.sin(2.0 * np.pi * (1420.0 if sec % 2 == 0 else 1180.0) * dt) * np.exp(-dt * 95.0))
        add_mono(left, right, sec + 0.02, tick, pan_l=0.46 if sec % 2 == 0 else 0.54)

    # Cold sterile glass-synth repeating 4-note pattern (0..13.5s)
    cold_notes = [523.25, 659.25, 783.99, 659.25]  # C5, E5, G5, E5
    step_s = 0.5
    cur = 0.25
    k_i = 0
    while cur < 13.6:
        f = cold_notes[k_i % len(cold_notes)]
        note = ga._piano_note(f, 0.55, vel=0.22)
        add_mono(left, right, cur, note, pan_l=0.52 if k_i % 2 == 0 else 0.48)
        cur += step_s
        k_i += 1

    # Sharp electronic laser correction snap at f=242 (~10.08s)
    lt = np.arange(int(1.25 * SR), dtype=np.float64) / SR
    freq_sweep = 1650.0 * np.exp(-lt * 2.8) + 210.0
    phase = 2.0 * np.pi * np.cumsum(freq_sweep) / SR
    laser = (0.36 * np.sin(phase) + 0.14 * np.sin(phase * 2.0)) * np.exp(-lt * 3.8)
    add_mono(left, right, 10.05, laser, pan_l=0.50)

    # --- 2. Scene 3 (14.0..20.0s): Crystal switch release click + shimmering harp shatter cascade ---
    # Tactile crystal release chime at f=340 (~14.15s)
    sw_t = np.arange(int(0.45 * SR), dtype=np.float64) / SR
    sw_click = 0.40 * np.sin(2.0 * np.pi * 880.0 * sw_t) * np.exp(-sw_t * 32.0) + 0.24 * np.sin(2.0 * np.pi * 1760.0 * sw_t) * np.exp(-sw_t * 14.0)
    add_mono(left, right, 14.15, sw_click, pan_l=0.50)

    # Shimmering ascending golden harp arpeggio as wireframe shatters & dandelion seeds rise (14.8..19.8s)
    harp_scale = [392.00, 440.00, 493.88, 587.33, 659.25, 783.99, 880.00, 987.77, 1174.66, 1318.51]
    for h_i in range(26):
        ht = 14.85 + h_i * 0.175
        if ht >= 19.8:
            break
        hf = harp_scale[h_i % len(harp_scale)] * (1.0 if h_i < 16 else 1.5)
        h_note = ga._piano_note(hf, 1.8, vel=0.22 + 0.08 * math.sin(h_i * 0.6))
        add_mono(left, right, ht, h_note, pan_l=0.28 + 0.44 * ((h_i % 5) / 4.0))

    # --- 3. Scene 4 (20.0..29.0s): Stereo falling rain + rushing wind gusts + tender solo piano ---
    # Rain ambiance (bandpassed stereo white noise 900-5200 Hz, fades in at 20.5s, fades out 27.5..29.5s)
    rain_l = rng.standard_normal(n)
    rain_r = rng.standard_normal(n)
    sos_rain = butter(3, [850.0, 4800.0], btype="band", fs=SR, output="sos")
    rain_l = sosfiltfilt(sos_rain, rain_l)
    rain_r = sosfiltfilt(sos_rain, rain_r)
    rain_env = np.clip((t - 20.2) / 1.2, 0.0, 1.0) * np.clip((29.2 - t) / 2.2, 0.0, 1.0)
    left += rain_l * rain_env * 0.085
    right += rain_r * rain_env * 0.085

    # Low wind gusts (bandpassed 140-520 Hz modulated by slow gust LFO)
    wind_l = rng.standard_normal(n)
    wind_r = rng.standard_normal(n)
    sos_wind = butter(3, [140.0, 520.0], btype="band", fs=SR, output="sos")
    wind_l = sosfiltfilt(sos_wind, wind_l)
    wind_r = sosfiltfilt(sos_wind, wind_r)
    gust = 0.45 + 0.55 * np.sin(2.0 * np.pi * 0.35 * (t - 20.0)) ** 2
    wind_env = np.clip((t - 20.5) / 1.5, 0.0, 1.0) * np.clip((28.5 - t) / 2.0, 0.0, 1.0) * gust
    left += wind_l * wind_env * 0.14
    right += wind_r * wind_env * 0.14

    # Soft golden droplet chime when hero seed lands in soil (~22.05s)
    add_mono(left, right, 22.05, ga._piano_note(783.99, 2.4, vel=0.35), pan_l=0.50)
    add_mono(left, right, 22.18, ga._piano_note(1174.66, 2.2, vel=0.22), pan_l=0.42)

    # --- 4. Scenes 5-6 (26.5..42.0s): Lush uplifting G-Major anime grand piano & warm strings crescendo! ---
    ost_dur = TOTAL_SEC - 25.5
    ost = ga.build_ambient_music(ost_dur, [0.0, 2.0, 6.5, 11.5])
    i_ost = int(25.5 * SR)
    ost_len = min(len(ost), n - i_ost)
    # Smooth 2.0s swell-in from Scene 4 storm into Scene 5 radiant bloom
    swell = np.clip(np.linspace(0.0, 1.0, int(2.2 * SR)), 0.0, 1.0)
    ost_env = np.ones(ost_len, dtype=np.float64)
    sw_n = min(ost_len, len(swell))
    ost_env[:sw_n] = swell[:sw_n] ** 1.4
    left[i_ost : i_ost + ost_len] += ost[:ost_len, 0] * ost_env * 0.68
    right[i_ost : i_ost + ost_len] += ost[:ost_len, 1] * ost_env * 0.68

    # Gentle concert-hall tail on SFX layer
    rev_l = left.copy()
    rev_r = right.copy()
    for d_ms, g in [(43, 0.16), (89, 0.10), (149, 0.06)]:
        d = int(d_ms * SR / 1000.0)
        rev_l[d:] += right[:-d] * g
        rev_r[d:] += left[:-d] * g

    # Global 0.6s fade-in and 2.2s fade-out
    fi = int(0.6 * SR)
    fo = int(2.2 * SR)
    rev_l[:fi] *= np.linspace(0.0, 1.0, fi)
    rev_r[:fi] *= np.linspace(0.0, 1.0, fi)
    rev_l[-fo:] *= np.linspace(1.0, 0.0, fo) ** 1.6
    rev_r[-fo:] *= np.linspace(1.0, 0.0, fo) ** 1.6

    mix = np.stack([rev_l, rev_r], axis=1)
    mix = np.tanh(mix * 1.1) / np.tanh(1.1)
    peak = float(np.max(np.abs(mix))) or 1.0
    mix = (mix / peak * 0.84).astype(np.float32)
    return mix


def render_finale_quote_rgba(width: int, height: int) -> np.ndarray:
    """Quiet closing epigraph overlay over Scene 6 starry sky (NO voiceover)."""
    img = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img, "RGBA")
    f_quote = load_font(FONT_SERIF_ITALIC, 28)
    f_brand = load_font(FONT_SANS, 16)

    quote = "«Мир, где автор поправляет каждую травинку рукой, — не сад, а картина на стене.»"
    lines = textwrap.wrap(quote, width=54)
    cx = width // 2
    y = 112

    for ln in lines:
        bb = draw.textbbox((0, 0), ln, font=f_quote)
        w = bb[2] - bb[0]
        h = bb[3] - bb[1]
        draw.text((cx - w // 2 + 2, y + 2), ln, font=f_quote, fill=(0, 0, 0, 195))
        draw.text((cx - w // 2, y), ln, font=f_quote, fill=(250, 244, 232, 248))
        y += h + 12

    draw.line((cx - 95, y + 10, cx + 95, y + 10), fill=(235, 190, 112, 165), width=1)
    brand = "КНИГА СВЕТА И МЕРЫ  ·  passi.cloud/biblija"
    bb = draw.textbbox((0, 0), brand, font=f_brand)
    bw = bb[2] - bb[0]
    draw.text((cx - bw // 2 + 1, y + 24), brand, font=f_brand, fill=(0, 0, 0, 180))
    draw.text((cx - bw // 2, y + 23), brand, font=f_brand, fill=(235, 194, 120, 225))
    return np.asarray(img, dtype=np.uint8)


def main() -> None:
    t0 = time.time()
    frames = sorted(FRAMES_DIR.glob("frame_*.png"))
    if len(frames) < TOTAL_FRAMES:
        raise RuntimeError(f"Expected {TOTAL_FRAMES} frames in {FRAMES_DIR}, found {len(frames)}")

    print(f"[1/3] Synthesizing 42.0s synchronized stereo film SFX + piano OST...", flush=True)
    audio = build_film_soundtrack()
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tf:
        wav_path = Path(tf.name)
    sf.write(str(wav_path), audio, SR, subtype="PCM_16")

    first = np.asarray(Image.open(frames[0]).convert("RGB"), dtype=np.uint8)
    h, w = first.shape[:2]
    quote_rgba = render_finale_quote_rgba(w, h)
    q_alpha_full = quote_rgba[:, :, 3:4].astype(np.float32) / 255.0
    q_rgb = quote_rgba[:, :, :3].astype(np.float32)

    bar_px = 34
    cut_f = 480  # Scene 3 -> Scene 4 crossfade center
    xf_half = 6  # 0.5s total crossfade

    print(f"[2/3] Encoding {TOTAL_FRAMES} frames ({w}x{h} @ {FPS}fps) -> {OUT_MP4}...", flush=True)
    tmp_mp4 = OUT_MP4.with_suffix(".3d.tmp.mp4")
    ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
    cmd = [
        ffmpeg_exe,
        "-y",
        "-f", "rawvideo",
        "-vcodec", "rawvideo",
        "-pix_fmt", "rgb24",
        "-s", f"{w}x{h}",
        "-r", str(FPS),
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
        for idx in range(TOTAL_FRAMES):
            f_num = idx + 1
            fr = np.array(Image.open(frames[idx]).convert("RGB"), dtype=np.uint8, copy=True)

            # Smooth 0.5s crossfade across Set A -> Set B cut (frames 475..486)
            if cut_f - xf_half <= f_num <= cut_f + xf_half and idx + xf_half < TOTAL_FRAMES and idx - xf_half >= 0:
                if f_num <= cut_f:
                    a = (f_num - (cut_f - xf_half)) / (2 * xf_half)
                    other = np.asarray(Image.open(frames[min(TOTAL_FRAMES - 1, cut_f + (f_num - (cut_f - xf_half)))]).convert("RGB"), dtype=np.float32)
                    fr = np.clip(fr.astype(np.float32) * (1.0 - a) + other * a, 0, 255).astype(np.uint8)

            # Fade in from black at start (0..0.7s)
            if f_num <= 18:
                fr = (fr.astype(np.float32) * (f_num / 18.0)).astype(np.uint8)

            # Quiet closing quote over starry sky (frames 906..996)
            if 906 <= f_num <= 998:
                op = 1.0
                if f_num < 928:
                    op = (f_num - 906) / 22.0
                elif f_num > 978:
                    op = (998 - f_num) / 20.0
                op = max(0.0, min(1.0, op))
                a = q_alpha_full * op
                fr = np.clip(fr.astype(np.float32) * (1.0 - a) + q_rgb * a, 0, 255).astype(np.uint8)

            # Smooth fade to black at end (frames 978..1008)
            if f_num >= 978:
                k = max(0.0, (TOTAL_FRAMES - f_num) / 30.0)
                fr = (fr.astype(np.float32) * k).astype(np.uint8)

            # Cinema letterbox bars + golden 1px hairline border
            fr[:bar_px, :, :] = 6
            fr[-bar_px:, :, :] = 6
            fr[bar_px : bar_px + 1, :, :] = (64, 52, 34)
            fr[-bar_px - 1 : -bar_px, :, :] = (64, 52, 34)

            proc.stdin.write(fr.tobytes())

        proc.stdin.close()
        stderr_out = proc.stderr.read().decode("utf-8", errors="replace") if proc.stderr else ""
        ret = proc.wait()
        if ret != 0:
            raise RuntimeError(f"FFmpeg failed (code {ret}):\n{stderr_out[-1200:]}")
        os.replace(tmp_mp4, OUT_MP4)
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

    mb = OUT_MP4.stat().st_size / (1024 * 1024)
    print(f"[3/3] Done! {OUT_MP4} ({mb:.2f} MB, {TOTAL_SEC:.1f}s @ {FPS}fps, muxed in {time.time() - t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
