#!/usr/bin/env python3
"""Theatrical motion-anime episode generator for «Книга Света и Меры».

Combines chapter anime panels (WebP), sentence-timed Silero TTS v5 Russian narration,
procedural stereo cosmic ambient music with auto-ducking, smooth subpixel Ken Burns
camera motion, drifting golden stardust bokeh, cinema letterboxing, crossfades, and
synced film subtitles into a web-streaming-ready H.264/AAC MP4.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import subprocess
import sys
import tempfile
import textwrap
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import imageio_ffmpeg
import numpy as np
import soundfile as sf
import torch
from PIL import Image, ImageDraw, ImageFilter, ImageFont
from scipy.signal import butter, sosfiltfilt

ROOT_DIR = Path(__file__).resolve().parent.parent
COMICS_DIR = ROOT_DIR / "comics"
TOOLS_DIR = Path(__file__).resolve().parent

sys.path.insert(0, str(TOOLS_DIR))
import generate_audio as ga  # noqa: E402

SAMPLE_RATE = 48000

FONT_SERIF_BOLD = Path(r"C:\Windows\Fonts\georgiab.ttf")
FONT_SERIF_ITALIC = Path(r"C:\Windows\Fonts\georgiai.ttf")
FONT_SERIF_REG = Path(r"C:\Windows\Fonts\georgia.ttf")
FONT_SANS = Path(r"C:\Windows\Fonts\segoeui.ttf")
FONT_SANS_BOLD = Path(r"C:\Windows\Fonts\segoeuib.ttf")


def load_font(path: Path, size: int) -> ImageFont.FreeTypeFont:
    if path.is_file():
        return ImageFont.truetype(str(path), size=size)
    return ImageFont.truetype(str(Path(r"C:\Windows\Fonts\arial.ttf")), size=size)


def split_subtitle_segments(text: str, max_chars: int = 92) -> list[str]:
    """Split Russian caption into concise, natural subtitle phrases."""
    text = re.sub(r"\s+", " ", text).strip()
    if not text:
        return []
    raw_sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+", text) if s.strip()]
    segments: list[str] = []
    for sent in raw_sents:
        if len(sent) <= max_chars:
            segments.append(sent)
            continue
        # Split long sentence on em-dash / colon / semicolon / comma near middle
        parts = re.split(r"(?<=[:;—])\s+", sent)
        for part in parts:
            part = part.strip()
            if not part:
                continue
            if len(part) <= max_chars:
                segments.append(part)
            else:
                clauses = re.split(r"(?<=,)\s+", part)
                buf = ""
                for cl in clauses:
                    if buf and len(buf) + len(cl) + 1 > max_chars:
                        segments.append(buf)
                        buf = cl
                    else:
                        buf = f"{buf} {cl}".strip()
                if buf:
                    segments.append(buf)
    return segments


def tts_segment(model: Any, params: set[str], text: str, speaker: str) -> np.ndarray:
    clean = ga.prepare_for_silero(text)
    if not re.search(r"[А-Яа-яЁё]", clean):
        return np.zeros(int(SAMPLE_RATE * 0.4), dtype=np.float32)
    kwargs: dict[str, Any] = {"speaker": speaker, "sample_rate": SAMPLE_RATE}
    for flag in ("put_accent", "put_yo", "put_stress_homo", "put_yo_homo"):
        if flag in params:
            kwargs[flag] = True
    with torch.inference_mode():
        audio = model.apply_tts(text=clean, **kwargs).cpu().numpy().astype(np.float32)
    # Trim tiny leading/trailing silence > 0.05s for crisp timing
    nz = np.where(np.abs(audio) > 0.004)[0]
    if len(nz) > 0:
        start = max(0, int(nz[0]) - int(SAMPLE_RATE * 0.04))
        end = min(len(audio), int(nz[-1]) + int(SAMPLE_RATE * 0.06))
        audio = audio[start:end]
    return audio


@dataclass
class SubtitleCue:
    start: float
    end: float
    text: str
    speaker: str | None = None


@dataclass
class SceneSpec:
    kind: str  # "intro", "panel", "outro"
    start: float
    end: float
    panel_idx: int = -1
    flash_in: bool = False


def _piano_note(freq: float, dur: float, vel: float = 1.0) -> np.ndarray:
    """Synthesize a bright, warm acoustic grand piano note (48 kHz)."""
    n = max(1, int(dur * SAMPLE_RATE))
    t = np.arange(n, dtype=np.float64) / SAMPLE_RATE
    attack = np.minimum(1.0, t / 0.008)
    # Multi-harmonic piano timbre: higher partials decay faster for crisp sparkle -> warm body
    harmonics = [
        (1.0, 1.00, 1.35),
        (2.0, 0.42, 2.20),
        (3.0, 0.19, 3.30),
        (4.0, 0.09, 4.60),
        (5.0, 0.04, 6.20),
    ]
    sig = np.zeros(n, dtype=np.float64)
    for k, amp, rate in harmonics:
        if freq * k < SAMPLE_RATE * 0.42:
            # Slight string inharmonicity gives natural piano sheen
            f_k = freq * k * (1.0 + 0.00018 * k * k)
            sig += amp * np.exp(-t * rate) * np.sin(2.0 * np.pi * f_k * t)
    # Subtle soft hammer transient
    sig += 0.06 * np.exp(-t * 95.0) * np.sin(2.0 * np.pi * freq * 6.5 * t)
    return (sig * attack * vel).astype(np.float64)


def build_ambient_music(total_sec: float, scene_starts: list[float]) -> np.ndarray:
    """Synthesize a bright, lively Makoto-Shinkai / Ghibli-style G-Major piano & strings OST."""
    n_samples = int(math.ceil(total_sec * SAMPLE_RATE))
    t = np.arange(n_samples, dtype=np.float64) / SAMPLE_RATE

    bpm = 104.0
    beat_sec = 60.0 / bpm
    eighth_sec = beat_sec * 0.5
    bar_sec = beat_sec * 4.0  # ~2.3077s per chord bar

    # Uplifting, warm G-Major cinematic progression (8 bars cycling)
    # Each entry: (bass_hz, [arpeggio chord tones low->high], melody_note_1, melody_note_2)
    progression = [
        (196.00, [246.94, 293.66, 392.00, 493.88, 587.33], 783.99, 739.99),  # G
        (185.00, [220.00, 293.66, 369.99, 440.00, 587.33], 659.25, 587.33),  # D/F#
        (164.81, [246.94, 293.66, 392.00, 493.88, 587.33], 783.99, 659.25),  # Em7
        (130.81, [196.00, 246.94, 329.63, 392.00, 493.88], 587.33, 659.25),  # Cmaj9
        (123.47, [196.00, 293.66, 392.00, 493.88, 587.33], 783.99, 880.00),  # G/B
        (130.81, [196.00, 293.66, 329.63, 392.00, 587.33], 659.25, 587.33),  # Cadd9
        (110.00, [196.00, 261.63, 329.63, 392.00, 523.25], 659.25, 783.99),  # Am7
        (146.83, [220.00, 293.66, 369.99, 440.00, 587.33], 739.99, 659.25),  # D
    ]

    left = np.zeros(n_samples, dtype=np.float64)
    right = np.zeros(n_samples, dtype=np.float64)

    def add_stereo_note(start_s: float, note: np.ndarray, pan_l: float) -> None:
        i0 = int(round(start_s * SAMPLE_RATE))
        if i0 >= n_samples or i0 < 0:
            return
        i1 = min(n_samples, i0 + len(note))
        seg = note[: i1 - i0]
        left[i0:i1] += seg * pan_l
        right[i0:i1] += seg * (1.0 - pan_l)

    # 1. Flowing 8th-note grand piano arpeggios + lyrical melody + gentle off-beat pluck
    arp_pattern = [0, 1, 2, 4, 3, 2, 1, 3]
    arp_vel = [0.78, 0.56, 0.64, 0.72, 0.54, 0.60, 0.52, 0.66]

    n_bars = int(math.ceil(max(0.0, total_sec - 2.6) / bar_sec))
    for b_idx in range(n_bars):
        bar_t = b_idx * bar_sec
        bass_f, chord_tones, mel1, mel2 = progression[b_idx % len(progression)]

        # Warm piano left-hand root + fifth foundation
        add_stereo_note(bar_t, _piano_note(bass_f, bar_sec * 1.15, vel=0.58), pan_l=0.62)
        add_stereo_note(bar_t + beat_sec * 2.0, _piano_note(bass_f * 1.5, beat_sec * 2.2, vel=0.38), pan_l=0.58)

        # Flowing 8th-note arpeggios across the bar
        for step in range(8):
            nt_t = bar_t + step * eighth_sec
            if nt_t >= total_sec - 2.2:
                break
            freq = chord_tones[arp_pattern[step] % len(chord_tones)]
            # Subtle stereo spread by pitch (lower slightly left, higher slightly right)
            pan_l = float(np.clip(0.60 - (freq - 200.0) / 1400.0, 0.28, 0.72))
            add_stereo_note(nt_t, _piano_note(freq, eighth_sec * 3.4, vel=arp_vel[step] * 0.44), pan_l=pan_l)

        # Sparkling lyrical top melody on beat 1 and beat 3.5 (every bar alternates density)
        if bar_t + 0.1 < total_sec - 2.4:
            add_stereo_note(bar_t, _piano_note(mel1, beat_sec * 2.6, vel=0.34), pan_l=0.38)
            if b_idx % 2 == 0 and bar_t + beat_sec * 3.5 < total_sec - 2.4:
                add_stereo_note(bar_t + beat_sec * 3.5, _piano_note(mel2, beat_sec * 1.8, vel=0.28), pan_l=0.42)

        # Soft airy string chord swell underneath (bright, gentle, never a muddy drone)
        s0 = int(bar_t * SAMPLE_RATE)
        s1 = min(n_samples, int((bar_t + bar_sec + 0.45) * SAMPLE_RATE))
        if s1 > s0:
            st = t[s0:s1]
            env = np.sin(np.pi * np.linspace(0.0, 1.0, s1 - s0)) ** 0.7
            pad_l = np.zeros(s1 - s0, dtype=np.float64)
            pad_r = np.zeros(s1 - s0, dtype=np.float64)
            for ti, f in enumerate(chord_tones[:4]):
                det = 0.0022 * (1 if ti % 2 == 0 else -1)
                pad_l += 0.055 * np.sin(2.0 * np.pi * f * (1.0 + det) * st)
                pad_r += 0.055 * np.sin(2.0 * np.pi * f * (1.0 - det) * st)
            left[s0:s1] += pad_l * env
            right[s0:s1] += pad_r * env

    # Warm hopeful final Gadd9 cadence chord at the outro
    cad_t = max(0.0, total_sec - 3.6)
    for fi, f in enumerate([196.00, 293.66, 392.00, 493.88, 587.33, 880.00]):
        add_stereo_note(cad_t + fi * 0.045, _piano_note(f, 3.6, vel=0.42 if fi < 2 else 0.30), pan_l=0.58 - fi * 0.05)

    # Gentle high-sparkle accent at each scene transition
    for s_idx, s_time in enumerate(scene_starts[1:]):
        f_chime = [783.99, 880.00, 1174.66, 987.77][s_idx % 4]
        add_stereo_note(s_time, _piano_note(f_chime, 2.2, vel=0.22), pan_l=0.35 if s_idx % 2 == 0 else 0.65)

    # Concert-hall multi-tap stereo reverb (gives the piano lush anime OST space)
    rev_l = left.copy()
    rev_r = right.copy()
    for delay_ms, gain in [(37, 0.24), (71, 0.18), (113, 0.13), (179, 0.09), (263, 0.06)]:
        d = int(delay_ms * SAMPLE_RATE / 1000.0)
        if d < n_samples:
            rev_l[d:] += right[:-d] * gain
            rev_r[d:] += left[:-d] * gain

    # Gentle silky high-cut at 3400 Hz (bright & clear, zero harshness, zero dullness)
    sos = butter(3, 3400.0, btype="low", fs=SAMPLE_RATE, output="sos")
    rev_l = sosfiltfilt(sos, rev_l)
    rev_r = sosfiltfilt(sos, rev_r)

    # Smooth fade-in (1.0s) and fade-out (2.6s)
    fi = min(n_samples, int(1.0 * SAMPLE_RATE))
    fo = min(n_samples, int(2.6 * SAMPLE_RATE))
    rev_l[:fi] *= np.linspace(0.0, 1.0, fi) ** 1.3
    rev_r[:fi] *= np.linspace(0.0, 1.0, fi) ** 1.3
    rev_l[-fo:] *= np.linspace(1.0, 0.0, fo) ** 1.6
    rev_r[-fo:] *= np.linspace(1.0, 0.0, fo) ** 1.6

    stereo = np.stack([rev_l, rev_r], axis=1)
    peak = np.max(np.abs(stereo)) or 1.0
    return (stereo / peak).astype(np.float32)


def mix_voice_and_music(voice: np.ndarray, music: np.ndarray) -> np.ndarray:
    """Mix mono narration with stereo ambient music using smooth RMS auto-ducking."""
    n = len(music)
    v = np.zeros(n, dtype=np.float32)
    v[: min(n, len(voice))] = voice[: min(n, len(voice))]

    # Normalize voice to comfortable broadcast level
    v_peak = float(np.max(np.abs(v))) or 1.0
    v = v / v_peak * 0.82

    # Compute smooth voice activity envelope for ducking (0.4s boxcar twice -> smooth)
    win = int(SAMPLE_RATE * 0.42)
    kernel = np.ones(win, dtype=np.float32) / win
    rms = np.sqrt(np.convolve(v * v, kernel, mode="same") + 1e-9)
    rms = np.convolve(rms, kernel, mode="same")
    # Map rms in [0.008 .. 0.07] -> duck factor [1.0 .. 0.0]
    speech_prob = np.clip((rms - 0.006) / 0.055, 0.0, 1.0)
    music_gain = (0.36 - 0.21 * speech_prob).astype(np.float32)

    mix = np.empty((n, 2), dtype=np.float32)
    mix[:, 0] = v + music[:, 0] * music_gain
    mix[:, 1] = v + music[:, 1] * music_gain

    # Soft limiter & normalize to -1.5 dBFS (~0.84)
    mix = np.tanh(mix * 1.05) / np.tanh(1.05)
    peak = float(np.max(np.abs(mix))) or 1.0
    if peak > 0.86:
        mix = mix * (0.86 / peak)
    return mix


def make_vignette_mask(width: int, height: int) -> np.ndarray:
    """Precompute soft cinematic dark vignette (H, W, 1) float32 in [0.62 .. 1.0]."""
    y = np.linspace(-1.0, 1.0, height, dtype=np.float32)[:, None]
    x = np.linspace(-1.0, 1.0, width, dtype=np.float32)[None, :]
    r2 = (x * x) * 0.85 + (y * y) * 1.15
    mask = np.clip(1.0 - 0.36 * np.power(np.clip(r2, 0.0, 2.0), 1.35), 0.56, 1.0)
    return mask[:, :, None]


def make_cosmic_backdrop(width: int, height: int, warm_horizon: bool = False) -> np.ndarray:
    """Create a rich deep-indigo-and-gold radial backdrop (H, W, 3) uint8 RGB."""
    y = np.linspace(0.0, 1.0, height, dtype=np.float32)[:, None]
    x = np.linspace(0.0, 1.0, width, dtype=np.float32)[None, :]
    # Deep cosmic indigo base
    r = 9.0 + 18.0 * (1.0 - y)
    g = 12.0 + 22.0 * (1.0 - y)
    b = 26.0 + 38.0 * (1.0 - np.abs(y - 0.45))

    # Subtle golden nebula glow in center or horizon
    cx = 0.5
    cy = 0.68 if warm_horizon else 0.46
    dist = np.sqrt(((x - cx) * 1.3) ** 2 + ((y - cy) * 1.7) ** 2)
    glow = np.exp(-dist * dist * (3.6 if warm_horizon else 5.2))
    r = r + glow * (115.0 if warm_horizon else 78.0)
    g = g + glow * (78.0 if warm_horizon else 54.0)
    b = b + glow * (32.0 if warm_horizon else 26.0)

    # Subtle starfield
    rng = np.random.default_rng(108)
    img = np.stack([r, g, b], axis=-1)
    for _ in range(130):
        sx = int(rng.integers(0, width))
        sy = int(rng.integers(45, height - 45))
        bright = float(rng.uniform(90, 220))
        rad = int(rng.choice([1, 1, 1, 2]))
        y0, y1 = max(0, sy - rad), min(height, sy + rad + 1)
        x0, x1 = max(0, sx - rad), min(width, sx + rad + 1)
        img[y0:y1, x0:x1, 0] += bright * 0.95
        img[y0:y1, x0:x1, 1] += bright * 0.92
        img[y0:y1, x0:x1, 2] += bright * 0.85

    return np.clip(img, 0, 255).astype(np.uint8)


def render_title_card_layer(
    width: int,
    height: int,
    kicker: str,
    title: str,
    subtitle: str,
    warm_horizon: bool = False,
) -> np.ndarray:
    """Render an elegant Cyrillic title card on cosmic indigo-gold backdrop."""
    base = Image.fromarray(make_cosmic_backdrop(width, height, warm_horizon=warm_horizon), mode="RGB")
    draw = ImageDraw.Draw(base, "RGBA")

    f_kicker = load_font(FONT_SANS_BOLD, 18)
    f_title = load_font(FONT_SERIF_BOLD, 46)
    f_sub = load_font(FONT_SERIF_ITALIC, 25)

    cx = width // 2

    # Decorative star glyph above kicker
    star_y = height // 2 - 122
    draw.ellipse((cx - 3, star_y - 3, cx + 3, star_y + 3), fill=(242, 200, 125, 240))
    draw.line((cx - 18, star_y, cx + 18, star_y), fill=(242, 200, 125, 160), width=1)
    draw.line((cx, star_y - 18, cx, star_y + 18), fill=(242, 200, 125, 160), width=1)

    # Spaced uppercase kicker
    kicker_spaced = "  ".join(list(kicker.upper()))
    kb = draw.textbbox((0, 0), kicker_spaced, font=f_kicker)
    kw = kb[2] - kb[0]
    draw.text((cx - kw // 2, height // 2 - 86), kicker_spaced, font=f_kicker, fill=(232, 188, 112, 235))

    # Main title (auto-scale down if long chapter title)
    tb = draw.textbbox((0, 0), title, font=f_title)
    if (tb[2] - tb[0]) > (width - 150):
        f_title = load_font(FONT_SERIF_BOLD, 36)
        tb = draw.textbbox((0, 0), title, font=f_title)
    tw = tb[2] - tb[0]
    th = tb[3] - tb[1]
    title_y = height // 2 - 44
    draw.text((cx - tw // 2 + 2, title_y + 2), title, font=f_title, fill=(0, 0, 0, 150))
    draw.text((cx - tw // 2, title_y), title, font=f_title, fill=(248, 243, 234, 255))

    # Golden divider hairline
    line_y = title_y + th + 24
    draw.line((cx - 110, line_y, cx + 110, line_y), fill=(224, 176, 104, 165), width=2)

    # Wrapped epigraph / subtitle
    lines = textwrap.wrap(subtitle, width=56)
    cur_y = line_y + 22
    for ln in lines[:3]:
        sb = draw.textbbox((0, 0), ln, font=f_sub)
        sw = sb[2] - sb[0]
        sh = sb[3] - sb[1]
        draw.text((cx - sw // 2 + 1, cur_y + 2), ln, font=f_sub, fill=(0, 0, 0, 150))
        draw.text((cx - sw // 2, cur_y), ln, font=f_sub, fill=(224, 218, 208, 235))
        cur_y += sh + 10

    return np.asarray(base, dtype=np.uint8)


def ken_burns_frame(
    img_rgb: np.ndarray,
    width: int,
    height: int,
    progress: float,
    traj: tuple[float, float, float, float, float, float],
) -> np.ndarray:
    """Subpixel-smooth Ken Burns warp using cv2.warpAffine."""
    s0, s1, x0, x1, y0, y1 = traj
    # Blend linear + smoothstep for organic cinema camera glide
    p = max(0.0, min(1.0, progress))
    ease = p * p * (3.0 - 2.0 * p)
    u = 0.55 * p + 0.45 * ease

    scale = s0 + (s1 - s0) * u
    cx = x0 + (x1 - x0) * u
    cy = y0 + (y1 - y0) * u

    ih, iw = img_rgb.shape[:2]
    # Base scale so image always covers target frame
    base_scale = max(width / iw, height / ih) * scale
    tx = width * 0.5 - iw * cx * base_scale
    ty = height * 0.5 - ih * cy * base_scale

    # Clamp translation so borders never expose black edges
    min_tx = width - iw * base_scale
    min_ty = height - ih * base_scale
    tx = min(0.0, max(min_tx, tx))
    ty = min(0.0, max(min_ty, ty))

    M = np.array([[base_scale, 0.0, tx], [0.0, base_scale, ty]], dtype=np.float32)
    return cv2.warpAffine(img_rgb, M, (width, height), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)


class StardustOverlay:
    """Lightweight drifting volumetric golden bokeh particles across frames."""

    def __init__(self, width: int, height: int, count: int = 52) -> None:
        self.width = width
        self.height = height
        rng = np.random.default_rng(42)
        self.x0 = rng.uniform(0, width, count)
        self.y0 = rng.uniform(50, height - 50, count)
        self.vx = rng.uniform(-9.0, 14.0, count)
        self.vy = rng.uniform(-16.0, -4.0, count)
        self.radius = rng.uniform(1.6, 4.8, count)
        self.phase = rng.uniform(0, 2 * math.pi, count)
        self.freq = rng.uniform(0.6, 1.8, count)
        self.warm = rng.random(count) > 0.22  # mostly warm gold, few pale starlight

    def apply(self, frame: np.ndarray, t_sec: float, intensity: float = 1.0) -> None:
        if intensity <= 0.02:
            return
        h, w = self.height, self.width
        for i in range(len(self.x0)):
            x = int((self.x0[i] + self.vx[i] * t_sec) % w)
            y = int(48 + ((self.y0[i] - 48 + self.vy[i] * t_sec) % (h - 96)))
            twinkle = 0.45 + 0.55 * math.sin(2.0 * math.pi * self.freq[i] * t_sec + self.phase[i])
            alpha = float(0.18 + 0.28 * twinkle) * intensity
            r = int(round(self.radius[i]))
            y0, y1 = max(44, y - r - 2), min(h - 44, y + r + 3)
            x0, x1 = max(0, x - r - 2), min(w, x + r + 3)
            if y1 <= y0 or x1 <= x0:
                continue
            yy, xx = np.ogrid[y0:y1, x0:x1]
            d2 = (xx - x) ** 2 + (yy - y) ** 2
            sigma2 = (r * 0.95) ** 2 + 0.5
            g = np.exp(-d2 / (2.0 * sigma2)).astype(np.float32) * alpha
            color = np.array([255.0, 214.0, 138.0], dtype=np.float32) if self.warm[i] else np.array([196.0, 224.0, 255.0], dtype=np.float32)
            patch = frame[y0:y1, x0:x1].astype(np.float32)
            patch += g[:, :, None] * color
            frame[y0:y1, x0:x1] = np.clip(patch, 0, 255).astype(np.uint8)


def render_subtitle_rgba(text: str, width: int, bar_h: int = 136, speaker: str | None = None) -> np.ndarray:
    """Pre-render a crisp 1-2 line Russian film subtitle overlay (bar_h, width, 4) uint8."""
    img = Image.new("RGBA", (width, bar_h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img, "RGBA")
    font = load_font(FONT_SANS, 25)
    f_speaker = load_font(FONT_SANS_BOLD, 15)

    display_text = f"«{text}»" if speaker and not text.startswith("«") else text
    lines = textwrap.wrap(display_text, width=62)
    if len(lines) > 2:
        lines = textwrap.wrap(display_text, width=76)[:2]

    line_sizes = [draw.textbbox((0, 0), ln, font=font) for ln in lines]
    heights = [b[3] - b[1] for b in line_sizes]
    widths = [b[2] - b[0] for b in line_sizes]
    speaker_h = 0
    speaker_w = 0
    speaker_label = speaker.upper() if speaker else ""
    if speaker_label:
        sb = draw.textbbox((0, 0), speaker_label, font=f_speaker)
        speaker_w = sb[2] - sb[0]
        speaker_h = (sb[3] - sb[1]) + 7

    total_h = speaker_h + sum(heights) + max(0, len(lines) - 1) * 7
    max_w = max([speaker_w, *widths]) if widths else speaker_w

    pad_x, pad_y = 26, 11
    box_y0 = max(2, (bar_h - total_h) // 2 - pad_y)
    box_y1 = min(bar_h - 2, box_y0 + total_h + pad_y * 2)
    box_x0 = (width - max_w) // 2 - pad_x
    box_x1 = (width + max_w) // 2 + pad_x

    # Soft translucent dark cinema pill behind text
    draw.rounded_rectangle(
        (box_x0, box_y0, box_x1, box_y1),
        radius=12,
        fill=(8, 10, 18, 186),
        outline=(232, 188, 112, 115 if speaker_label else 65),
        width=1,
    )

    cur_y = box_y0 + pad_y - 2
    if speaker_label:
        sx = (width - speaker_w) // 2
        draw.text((sx, cur_y), speaker_label, font=f_speaker, fill=(242, 196, 114, 250))
        cur_y += speaker_h

    for ln, w_ln, h_ln in zip(lines, widths, heights):
        x = (width - w_ln) // 2
        draw.text((x + 1, cur_y + 2), ln, font=font, fill=(0, 0, 0, 215))
        draw.text((x, cur_y), ln, font=font, fill=(252, 248, 240, 255))
        cur_y += h_ln + 7

    return np.asarray(img, dtype=np.uint8)


def composite_rgba_strip(frame: np.ndarray, overlay_rgba: np.ndarray, y_top: int, opacity: float) -> None:
    if opacity <= 0.01:
        return
    h = overlay_rgba.shape[0]
    a = (overlay_rgba[:, :, 3:4].astype(np.float32) / 255.0) * opacity
    bg = frame[y_top : y_top + h].astype(np.float32)
    fg = overlay_rgba[:, :, :3].astype(np.float32)
    frame[y_top : y_top + h] = np.clip(bg * (1.0 - a) + fg * a, 0, 255).astype(np.uint8)


def generate_anime_for_chapter(
    chapter_id: str,
    voice: str = "eugene",
    dialogue_voice: str = "aidar",
    fps: int = 30,
    width: int = 1280,
    height: int = 720,
) -> Path:
    t_start = time.time()
    chap_dir = COMICS_DIR.joinpath(*chapter_id.split("/"))
    manifest_path = chap_dir / "comic.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"comic.json not found: {manifest_path}")

    comic = json.loads(manifest_path.read_text(encoding="utf-8"))
    panels_meta = comic.get("panels") or []
    if not panels_meta:
        raise RuntimeError(f"No panels in {manifest_path}")

    # Load panels as RGB numpy arrays
    panel_images: list[np.ndarray] = []
    for p in panels_meta:
        p_path = chap_dir / p["image"]
        if not p_path.is_file():
            raise FileNotFoundError(f"Panel image missing: {p_path}")
        im = Image.open(p_path).convert("RGB")
        panel_images.append(np.asarray(im, dtype=np.uint8))

    print(f"[1/4] Synthesizing Silero v5 narration ({voice}) for {chapter_id}...", flush=True)
    model, params = ga.load_silero()

    voice_chunks: list[np.ndarray] = []
    subtitles: list[SubtitleCue] = []
    scenes: list[SceneSpec] = []
    cur_t = 0.0

    def append_silence(sec: float) -> None:
        nonlocal cur_t
        if sec <= 0:
            return
        voice_chunks.append(np.zeros(int(round(sec * SAMPLE_RATE)), dtype=np.float32))
        cur_t += sec

    def append_speech(audio: np.ndarray) -> tuple[float, float]:
        nonlocal cur_t
        t0 = cur_t
        voice_chunks.append(audio)
        cur_t += len(audio) / SAMPLE_RATE
        return t0, cur_t

    # --- Intro Title Card ---
    intro_start = cur_t
    append_silence(1.1)
    epigraph = (comic.get("epigraph") or "").strip()
    if epigraph:
        ep_audio = tts_segment(model, params, epigraph, voice)
        append_speech(ep_audio)
        append_silence(1.15)
    else:
        append_silence(3.0)
    scenes.append(SceneSpec(kind="intro", start=intro_start, end=cur_t))

    # --- Panels 1..N ---
    for idx, p in enumerate(panels_meta):
        p_start = cur_t
        append_silence(0.55)
        caption = (p.get("caption") or "").strip()
        speaker = (p.get("speaker") or "").strip() or None
        dialogue = (p.get("dialogue") or "").strip()

        if caption:
            cap_segs = split_subtitle_segments(caption)
            for s_i, seg in enumerate(cap_segs):
                seg_audio = tts_segment(model, params, seg, voice)
                s0, s1 = append_speech(seg_audio)
                subtitles.append(SubtitleCue(start=s0, end=s1 + 0.16, text=seg, speaker=None))
                if s_i + 1 < len(cap_segs):
                    append_silence(0.22)

        if dialogue:
            if caption:
                append_silence(0.55)
            dlg_segs = split_subtitle_segments(dialogue)
            for d_i, seg in enumerate(dlg_segs):
                seg_audio = tts_segment(model, params, seg, dialogue_voice)
                s0, s1 = append_speech(seg_audio)
                subtitles.append(SubtitleCue(start=s0, end=s1 + 0.18, text=seg, speaker=speaker))
                if d_i + 1 < len(dlg_segs):
                    append_silence(0.22)

        append_silence(0.85)
        scenes.append(SceneSpec(kind="panel", start=p_start, end=cur_t, panel_idx=idx, flash_in=(idx == 1)))

    # --- Outro Title Card ---
    outro_start = cur_t
    append_silence(4.2)
    scenes.append(SceneSpec(kind="outro", start=outro_start, end=cur_t))

    total_sec = cur_t
    voice_full = np.concatenate(voice_chunks)
    print(f"      Total timeline: {total_sec:.2f}s ({len(scenes)} scenes, {len(subtitles)} subtitle cues)", flush=True)

    print("[2/4] Synthesizing stereo cosmic ambient soundtrack & mixing...", flush=True)
    music = build_ambient_music(total_sec, [sc.start for sc in scenes])
    mixed = mix_voice_and_music(voice_full, music)

    # Pre-render static title cards & subtitle RGBA strips
    print("[3/4] Rendering 1280x720@30fps theatrical anime frames -> FFmpeg H.264...", flush=True)
    intro_card = render_title_card_layer(
        width,
        height,
        kicker="Книга Света и Меры",
        title=comic.get("title") or chapter_id,
        subtitle=epigraph or "Современное Писание о Создателе, душе и законах бытия",
        warm_horizon=False,
    )
    outro_card = render_title_card_layer(
        width,
        height,
        kicker="Книга Света и Меры",
        title="Свет, разум и мера",
        subtitle="passi.cloud/biblija",
        warm_horizon=True,
    )
    vignette = make_vignette_mask(width, height)
    stardust = StardustOverlay(width, height, count=52)
    subtitle_bar_h = 136
    subtitle_overlays = [render_subtitle_rgba(c.text, width, bar_h=subtitle_bar_h, speaker=c.speaker) for c in subtitles]

    # Distinct smooth Ken Burns camera paths per panel: (scale0, scale1, cx0, cx1, cy0, cy1)
    trajectories = [
        (1.03, 1.15, 0.50, 0.50, 0.50, 0.48),  # Slow majestic zoom-in
        (1.18, 1.04, 0.50, 0.50, 0.47, 0.51),  # Dramatic pull-back reveal
        (1.12, 1.16, 0.45, 0.55, 0.50, 0.49),  # Gentle panoramic drift right
        (1.04, 1.16, 0.51, 0.49, 0.54, 0.46),  # Slow upward tilt & zoom
    ]

    bar_px = 42  # Theatrical letterbox bars top & bottom
    xfade = 0.95  # Crossfade duration (seconds)
    out_mp4 = chap_dir / "anime.mp4"
    tmp_mp4 = chap_dir / "anime.tmp.mp4"

    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tf:
        wav_path = Path(tf.name)
    sf.write(str(wav_path), mixed, SAMPLE_RATE, subtype="PCM_16")

    ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
    cmd = [
        ffmpeg_exe,
        "-y",
        "-f", "rawvideo",
        "-vcodec", "rawvideo",
        "-pix_fmt", "rgb24",
        "-s", f"{width}x{height}",
        "-r", str(fps),
        "-i", "-",
        "-i", str(wav_path),
        "-c:v", "libx264",
        "-preset", "medium",
        "-crf", "21",
        "-pix_fmt", "yuv420p",
        "-c:a", "aac",
        "-b:a", "192k",
        "-movflags", "+faststart",
        "-shortest",
        str(tmp_mp4),
    ]

    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    assert proc.stdin is not None

    total_frames = int(math.ceil(total_sec * fps))

    def render_scene_frame(sc: SceneSpec, t_sec: float) -> np.ndarray:
        dur = max(0.01, sc.end - sc.start)
        prog = (t_sec - sc.start) / dur
        if sc.kind == "intro":
            fr = ken_burns_frame(intro_card, width, height, prog, (1.00, 1.05, 0.5, 0.5, 0.5, 0.5))
            # Smooth fade in from black over first 1.2s
            if t_sec < 1.2:
                fr = (fr.astype(np.float32) * (t_sec / 1.2)).astype(np.uint8)
            return fr
        if sc.kind == "outro":
            fr = ken_burns_frame(outro_card, width, height, prog, (1.00, 1.04, 0.5, 0.5, 0.5, 0.5))
            # Smooth fade to black over last 1.5s
            rem = sc.end - t_sec
            if rem < 1.5:
                fr = (fr.astype(np.float32) * max(0.0, rem / 1.5)).astype(np.uint8)
            return fr
        traj = trajectories[sc.panel_idx % len(trajectories)]
        fr = ken_burns_frame(panel_images[sc.panel_idx], width, height, prog, traj)
        # Subtle warm breathing light pulse
        pulse = 1.0 + 0.025 * math.sin(t_sec * 1.15)
        fr_f = fr.astype(np.float32) * vignette
        fr_f[:, :, 0] *= pulse
        fr_f[:, :, 1] *= (0.5 + 0.5 * pulse)
        # Brief warm golden flare on First Light entrance
        if sc.flash_in and (t_sec - sc.start) < 1.1:
            dt_fl = t_sec - sc.start
            flare = math.sin(min(1.0, dt_fl / 1.1) * math.pi) * 0.24
            fr_f = fr_f * (1.0 - flare) + np.array([255.0, 228.0, 170.0], dtype=np.float32) * flare
        return np.clip(fr_f, 0, 255).astype(np.uint8)

    try:
        for f_idx in range(total_frames):
            t_sec = f_idx / fps
            # Locate active scene
            s_idx = len(scenes) - 1
            for i, sc in enumerate(scenes):
                if t_sec < sc.end:
                    s_idx = i
                    break
            sc = scenes[s_idx]
            frame = render_scene_frame(sc, t_sec)

            # Smooth crossfade with next scene during final xfade window
            if s_idx + 1 < len(scenes) and (sc.end - t_sec) < xfade:
                alpha = 1.0 - (sc.end - t_sec) / xfade
                alpha = alpha * alpha * (3.0 - 2.0 * alpha)
                nxt = render_scene_frame(scenes[s_idx + 1], t_sec)
                frame = np.clip(
                    frame.astype(np.float32) * (1.0 - alpha) + nxt.astype(np.float32) * alpha,
                    0,
                    255,
                ).astype(np.uint8)

            # Drifting volumetric golden stardust motes
            dust_intensity = 0.85 if sc.kind == "panel" else 0.55
            stardust.apply(frame, t_sec, intensity=dust_intensity)

            # Theatrical letterbox bars
            frame[:bar_px, :, :] = 6
            frame[-bar_px:, :, :] = 6
            # Subtle 1px golden accent hairlines on letterbox border
            frame[bar_px : bar_px + 1, :, :] = (64, 52, 34)
            frame[-bar_px - 1 : -bar_px, :, :] = (64, 52, 34)

            # Active synced subtitle with smooth 0.18s fade-in/out
            for c_idx, cue in enumerate(subtitles):
                if cue.start <= t_sec <= cue.end:
                    fade_t = 0.18
                    op = 1.0
                    if t_sec - cue.start < fade_t:
                        op = (t_sec - cue.start) / fade_t
                    elif cue.end - t_sec < fade_t:
                        op = (cue.end - t_sec) / fade_t
                    composite_rgba_strip(frame, subtitle_overlays[c_idx], height - bar_px - subtitle_bar_h - 6, max(0.0, min(1.0, op)))
                    break

            proc.stdin.write(frame.tobytes())
            if (f_idx + 1) % (fps * 10) == 0:
                print(f"      Rendered {f_idx + 1}/{total_frames} frames ({(f_idx + 1)/total_frames*100:.0f}%)", flush=True)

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
    print(f"[4/4] Done! {out_mp4} ({mb:.2f} MB, {total_sec:.1f}s, built in {time.time() - t_start:.1f}s)", flush=True)
    return out_mp4


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate a theatrical motion-anime MP4 for a chapter.")
    parser.add_argument("--chapter", default="01-book-of-origin/01-first-light", help="Chapter ID (e.g. 01-book-of-origin/01-first-light)")
    parser.add_argument("--voice", default="eugene", help="Silero TTS v5 narrator voice (default: eugene)")
    parser.add_argument("--dialogue-voice", default="aidar", help="Silero TTS v5 character dialogue voice (default: aidar)")
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    args = parser.parse_args()
    generate_anime_for_chapter(
        args.chapter,
        voice=args.voice,
        dialogue_voice=args.dialogue_voice,
        fps=args.fps,
        width=args.width,
        height=args.height,
    )


if __name__ == "__main__":
    main()
