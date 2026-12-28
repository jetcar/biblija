#!/usr/bin/env python3
"""Offline MP3 audiobook generator for «Книга Света и Меры» using Silero TTS v5 (48 kHz)."""
from __future__ import annotations

import argparse
import inspect
import os
import re
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
import torch

ROOT_DIR = Path(__file__).resolve().parent.parent
BOOK_DIR = ROOT_DIR / "book"
AUDIO_DIR = ROOT_DIR / "audio"
MODELS_DIR = Path(__file__).resolve().parent / ".models"
MODELS_DIR.mkdir(parents=True, exist_ok=True)

BOOK_ORDER: list[tuple[str, str]] = [
    ("00-preface", "Предисловие"),
    ("01-book-of-origin", "Книга I. Книга Начала"),
    ("02-book-of-soul", "Книга II. Книга Искры"),
    ("03-book-of-limits", "Книга III. Книга Пределов"),
    ("04-book-of-parables", "Книга IV. Книга Притч"),
    ("05-book-of-choice", "Книга V. Книга Выбора"),
    ("06-book-of-silence", "Книга VI. Книга Тишины"),
]

MODEL_URLS = [
    ("v5_ru.pt", "https://models.silero.ai/models/tts/ru/v5_ru.pt"),
    ("v4_ru.pt", "https://models.silero.ai/models/tts/ru/v4_ru.pt"),
]

VALID_VOICES = ("eugene", "aidar", "xenia", "baya", "kseniya")
SAMPLE_RATE = 48000
MAX_CHUNK_CHARS = 650

_LINK_RE = re.compile(r"\[([^\]]+)\]\([^)]+\)")
_VERSE_TEXT_RE = re.compile(r"^\s*\*{0,2}\d+:\d+\*{0,2}\s+", re.MULTILINE)

# --- Russian number-to-words helper ---
_ONES_M = ["", "один", "два", "три", "четыре", "пять", "шесть", "семь", "восемь", "девять"]
_ONES_F = ["", "одна", "две", "три", "четыре", "пять", "шесть", "семь", "восемь", "девять"]
_TEENS = [
    "десять", "одиннадцать", "двенадцать", "тринадцать", "четырнадцать",
    "пятнадцать", "шестнадцать", "семнадцать", "восемнадцать", "девятнадцать",
]
_TENS = [
    "", "", "двадцать", "тридцать", "сорок", "пятьдесят",
    "шестьдесят", "семьдесят", "восемьдесят", "девяносто",
]
_HUNDREDS = [
    "", "сто", "двести", "триста", "четыреста", "пятьсот",
    "шестьсот", "семьсот", "восемьсот", "девятьсот",
]


def _triplet_to_words(n: int, feminine: bool = False) -> str:
    parts: list[str] = []
    h, rem = divmod(n, 100)
    if h:
        parts.append(_HUNDREDS[h])
    if 10 <= rem <= 19:
        parts.append(_TEENS[rem - 10])
    else:
        t, o = divmod(rem, 10)
        if t:
            parts.append(_TENS[t])
        if o:
            parts.append((_ONES_F if feminine else _ONES_M)[o])
    return " ".join(parts)


def _plural_form(n: int, one: str, few: str, many: str) -> str:
    n100 = abs(n) % 100
    n10 = n100 % 10
    if 11 <= n100 <= 19:
        return many
    if n10 == 1:
        return one
    if 2 <= n10 <= 4:
        return few
    return many


def _int_to_russian(n: int, feminine: bool = False) -> str:
    if n == 0:
        return "ноль"
    if n < 0:
        return "минус " + _int_to_russian(-n, feminine=feminine)
    parts: list[str] = []
    millions, rem = divmod(n, 1_000_000)
    thousands, rest = divmod(rem, 1000)
    if millions:
        parts.append(_triplet_to_words(millions, feminine=False))
        parts.append(_plural_form(millions, "миллион", "миллиона", "миллионов"))
    if thousands:
        parts.append(_triplet_to_words(thousands, feminine=True))
        parts.append(_plural_form(thousands, "тысяча", "тысячи", "тысяч"))
    if rest:
        parts.append(_triplet_to_words(rest, feminine=feminine))
    return " ".join(parts)


def _replace_numbers(text: str) -> str:
    def _dec_sub(m: re.Match[str]) -> str:
        whole = int(m.group(1))
        frac_str = m.group(2)
        frac = int(frac_str)
        pct = m.group(3)
        whole_w = _int_to_russian(whole, feminine=True)
        whole_unit = _plural_form(whole, "целая", "целых", "целых")
        frac_w = _int_to_russian(frac, feminine=True)
        frac_unit = (
            _plural_form(frac, "десятая", "десятых", "десятых")
            if len(frac_str) == 1
            else _plural_form(frac, "сотая", "сотых", "сотых")
        )
        res = f"{whole_w} {whole_unit} {frac_w} {frac_unit}"
        return res + " процента" if pct else res

    text = re.sub(r"\b(\d+),(\d+)(%?)", _dec_sub, text)
    text = re.sub(
        r"\b(\d+)%",
        lambda m: f"{_int_to_russian(int(m.group(1)))} {_plural_form(int(m.group(1)), 'процент', 'процента', 'процентов')}",
        text,
    )
    text = re.sub(r"\b(\d+)-е\b", lambda m: _int_to_russian(int(m.group(1))) + " годы", text)
    text = re.sub(
        r"\b(\d+)\s*[–-]\s*(\d+)\b",
        lambda m: f"{_int_to_russian(int(m.group(1)))} тире {_int_to_russian(int(m.group(2)))}",
        text,
    )
    text = re.sub(r"\b(\d{1,7})\b", lambda m: _int_to_russian(int(m.group(1))), text)
    return text


_TERM_REPLACEMENTS: list[tuple[str, str]] = [
    (r"\bCRISPR-Cas9\b", "криспер кас девять"),
    (r"\bHomo sapiens\b", "хомо сапиенс"),
    (r"\bNature Neuroscience\b", "нэйчер нейросайенс"),
    (r"\bAI Alignment\b", "согласование искусственного интеллекта"),
    (r"\bКнига\s+VI\b", "Книга шестая"),
    (r"\bКнига\s+V\b", "Книга пятая"),
    (r"\bКнига\s+IV\b", "Книга четвёртая"),
    (r"\bКнига\s+III\b", "Книга третья"),
    (r"\bКнига\s+II\b", "Книга вторая"),
    (r"\bКнига\s+I\b", "Книга первая"),
    (r"\bXXI\+", "двадцать первого и следующих"),
    (r"\bXXI\b", "двадцать первого"),
    (r"\bXX\b", "двадцатого"),
    (r"\bДНК\b", "дэ эн ка"),
    (r"\bфМРТ\b", "эф эм эр тэ"),
    (r"\bИИ\b", "искусственный интеллект"),
    (r"\bЮНЕСКО\b", "юнеско"),
    (r"\bВОЗ\b", "воз"),
    (r"\bмлрд\.?", "миллиардов"),
    (r"\bмлн\.?", "миллионов"),
    (r"\bтыс\.", "тысяч"),
    (r"\bт\.д\.", "так далее"),
    (r"\bи\s+др\.", "и другие"),
    (r"~", "около "),
]


def clean_markdown(md_text: str) -> str:
    text = re.sub(r"(?m)^\s*---+\s*$", "", md_text)
    text = _VERSE_TEXT_RE.sub("", text)
    text = _LINK_RE.sub(r"\1", text)
    text = re.sub(r"(?m)^\s*#{1,6}\s+", "", text)
    text = re.sub(r"(?m)^\s*>\s*", "", text)
    text = re.sub(r"(?m)^\s*[-*+]\s+", "", text)
    text = text.replace("**", "").replace("__", "").replace("`", "")
    text = re.sub(r"(?<!\w)\*([^*]+)\*(?!\w)", r"\1", text)
    text = re.sub(r"(?m)^(I|II|III)\.\s+(.+)$", r"\2.", text)

    paragraphs: list[str] = []
    cur: list[str] = []
    for line in (ln.strip() for ln in text.splitlines()):
        if not line:
            if cur:
                paragraphs.append(" ".join(cur))
                cur = []
        else:
            cur.append(line)
    if cur:
        paragraphs.append(" ".join(cur))
    return "\n\n".join(paragraphs).strip()


def prepare_for_silero(text: str) -> str:
    text = re.sub(r"\(\s*[A-Za-z0-9\s\-–—',/]+\s*\)", "", text)
    for pattern, repl in _TERM_REPLACEMENTS:
        text = re.sub(pattern, repl, text)
    text = _replace_numbers(text)
    text = re.sub(r"[A-Za-z]+", "", text)
    text = text.replace("«", "").replace("»", "").replace('"', "").replace("…", "...")
    text = re.sub(r"[^А-Яа-яЁё0-9.,!?;:—–\-\n\s]", " ", text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\s+([.,!?;:])", r"\1", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def split_paragraph_chunks(paragraph: str, max_chars: int = MAX_CHUNK_CHARS) -> list[str]:
    paragraph = paragraph.strip()
    if not paragraph:
        return []
    if len(paragraph) <= max_chars:
        return [paragraph]
    sentences = re.split(r"(?<=[.!?])\s+", paragraph)
    chunks: list[str] = []
    buf = ""
    for sent in sentences:
        sent = sent.strip()
        if not sent:
            continue
        if len(sent) > max_chars:
            for cl in re.split(r"(?<=[,;:])\s+", sent):
                if len(buf) + len(cl) + 1 <= max_chars:
                    buf = f"{buf} {cl}".strip()
                else:
                    if buf:
                        chunks.append(buf)
                    buf = cl[:max_chars]
        elif len(buf) + len(sent) + 1 <= max_chars:
            buf = f"{buf} {sent}".strip()
        else:
            if buf:
                chunks.append(buf)
            buf = sent
    if buf:
        chunks.append(buf)
    return chunks


def extract_sections(md_text: str, fallback_title: str) -> dict[str, str]:
    h1 = h2 = epigraph = ""
    for raw_line in md_text.splitlines():
        line = raw_line.strip()
        if not h1 and line.startswith("# "):
            h1 = line[2:].strip()
        elif not h2 and line.startswith("## "):
            h2 = line[3:].strip()
        elif not epigraph and line.startswith("> "):
            epigraph = line[2:].strip().strip("*").strip()
    title = h2 or h1 or fallback_title

    parts = re.split(r"(?m)^###\s+", md_text)
    word_md = ""
    reason_md = ""
    if len(parts) > 1:
        for chunk in parts[1:]:
            first_line, _, rest = chunk.partition("\n")
            heading = first_line.strip().lower()
            if "слово" in heading or "притча" in heading:
                word_md = rest
            elif "опора разума" in heading:
                reason_md = rest
    else:
        word_md = md_text

    full_text = clean_markdown(md_text)
    word_text = clean_markdown(f"{title}.\n\n{epigraph}\n\n{word_md}") if word_md else full_text
    reason_text = clean_markdown(f"{title}. Опора разума.\n\n{reason_md}") if reason_md else ""
    res = {"full": full_text, "word": word_text}
    if reason_text:
        res["reason"] = reason_text
    return res


def load_all_chapters() -> list[tuple[str, dict[str, str]]]:
    items: list[tuple[str, dict[str, str]]] = []
    for book_id, _ in BOOK_ORDER:
        if book_id == "00-preface":
            p = BOOK_DIR / "00-preface.md"
            if p.is_file():
                items.append(("00-preface", extract_sections(p.read_text(encoding="utf-8"), p.stem)))
        else:
            folder = BOOK_DIR / book_id
            if folder.is_dir():
                for md_file in sorted(folder.glob("*.md")):
                    cid = f"{book_id}/{md_file.stem}"
                    items.append((cid, extract_sections(md_file.read_text(encoding="utf-8"), md_file.stem)))
    return items


def load_silero() -> tuple[Any, set[str]]:
    torch.set_num_threads(min(6, os.cpu_count() or 4))
    for filename, url in MODEL_URLS:
        target = MODELS_DIR / filename
        if not target.is_file() or target.stat().st_size < 1_000_000:
            print(f"Downloading {filename} ...", flush=True)
            tmp = MODELS_DIR / f"{filename}.tmp"
            urllib.request.urlretrieve(url, str(tmp))
            os.replace(tmp, target)
        try:
            imp = torch.package.PackageImporter(str(target))
            model = imp.load_pickle("tts_models", "model")
            model.to(torch.device("cpu"))
            params = set(inspect.signature(model.apply_tts).parameters.keys())
            print(f"Loaded Silero model: {filename}", flush=True)
            return model, params
        except Exception as exc:
            print(f"Failed loading {filename}: {exc}", file=sys.stderr)
    raise RuntimeError("Could not load any Silero Russian model")


def synthesize_mp3(model: Any, params: set[str], text: str, speaker: str, out_mp3: Path) -> None:
    clean = prepare_for_silero(text)
    paragraphs = [p.strip() for p in clean.split("\n\n") if p.strip()]

    kwargs: dict[str, Any] = {"speaker": speaker, "sample_rate": SAMPLE_RATE}
    for flag in ("put_accent", "put_yo", "put_stress_homo", "put_yo_homo"):
        if flag in params:
            kwargs[flag] = True

    para_pause = np.zeros(int(SAMPLE_RATE * 0.40), dtype=np.float32)
    chunk_pause = np.zeros(int(SAMPLE_RATE * 0.14), dtype=np.float32)
    parts: list[np.ndarray] = []

    for p_idx, para in enumerate(paragraphs):
        chunks = split_paragraph_chunks(para, MAX_CHUNK_CHARS)
        for c_idx, chunk in enumerate(chunks):
            if not re.search(r"[А-Яа-яЁё]", chunk):
                continue
            with torch.inference_mode():
                tensor = model.apply_tts(text=chunk, **kwargs)
            parts.append(tensor.cpu().numpy().astype(np.float32))
            if c_idx + 1 < len(chunks):
                parts.append(chunk_pause)
        if p_idx + 1 < len(paragraphs) and parts:
            parts.append(para_pause)

    if not parts:
        raise RuntimeError("No speakable text")

    audio = np.concatenate(parts)
    out_mp3.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_mp3.with_suffix(".tmp.mp3")
    try:
        sf.write(str(tmp), audio, SAMPLE_RATE, format="MP3", subtype="MPEG_LAYER_III")
        os.replace(tmp, out_mp3)
    finally:
        if tmp.is_file():
            try:
                tmp.unlink()
            except OSError:
                pass


def main() -> None:
    parser = argparse.ArgumentParser(description="Pre-generate Silero v5 MP3 audiobook files.")
    parser.add_argument("--voices", default="eugene", help="Comma-separated voices: eugene,aidar,xenia,baya")
    parser.add_argument("--sections", default="full", help="Comma-separated sections: full,word,reason")
    parser.add_argument("--chapters", default="", help="Optional comma-separated chapter IDs to generate")
    parser.add_argument("--force", action="store_true", help="Overwrite existing MP3 files")
    args = parser.parse_args()

    voices = [v.strip() for v in args.voices.split(",") if v.strip()]
    for v in voices:
        if v not in VALID_VOICES:
            raise SystemExit(f"Unknown voice '{v}'. Choose from: {', '.join(VALID_VOICES)}")
    sections = [s.strip() for s in args.sections.split(",") if s.strip()]
    only_chapters = {c.strip() for c in args.chapters.split(",") if c.strip()}

    chapters = load_all_chapters()
    if only_chapters:
        chapters = [(cid, secs) for cid, secs in chapters if cid in only_chapters]

    model, params = load_silero()
    total_written = 0
    total_skipped = 0

    for voice in voices:
        for section in sections:
            for cid, secs in chapters:
                text = secs.get(section)
                if not text:
                    continue
                out_path = AUDIO_DIR / voice / section / f"{cid}.mp3"
                if out_path.is_file() and out_path.stat().st_size > 0 and not args.force:
                    total_skipped += 1
                    print(f"[SKIP] {out_path.relative_to(ROOT_DIR)}", flush=True)
                    continue
                t0 = time.time()
                synthesize_mp3(model, params, text, voice, out_path)
                dt = time.time() - t0
                kb = out_path.stat().st_size / 1024
                total_written += 1
                print(f"[OK]   {out_path.relative_to(ROOT_DIR)} ({kb:.0f} KB, {dt:.1f}s)", flush=True)

    print(f"Done. Generated: {total_written}, skipped: {total_skipped}.", flush=True)


if __name__ == "__main__":
    main()
