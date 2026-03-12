#!/usr/bin/env python3
"""
Chatterbox multilingual ONNX - CPU/OpenVINO optimized runner + OpenAI-compatible TTS server (v3)

What this script does:
- CLI synthesis and benchmark modes
- FastAPI server mode with OpenAI-compatible TTS endpoints for Open WebUI
- Hot ONNX sessions, cached reference voice embeddings, lazy model loading
- Chunked long-text synthesis for weak CPUs like Intel i7-4790
- Text sanitization before synthesis
- Optional language-specific normalization for zh/ja/he/ko from the model card
- OpenAI-compatible endpoints:
    GET  /v1/models
    POST /v1/audio/speech
  plus aliases without /v1

Notes:
- The Hugging Face model card documents 23 supported languages, ONNX Runtime inference,
  example defaults like max_new_tokens=256, and optional PerTh watermarking.
- Open WebUI can use OpenAI-compatible TTS backends, and OpenAI's speech endpoint is POST /v1/audio/speech.
- OpenAI's speech API defaults to mp3 output, so ffmpeg is strongly recommended for Open WebUI compatibility.

Suggested install:
  python -m venv .venv
  source .venv/bin/activate
  python -m pip install -U pip wheel setuptools
  pip install fastapi uvicorn onnxruntime huggingface_hub transformers numpy soundfile librosa
  # optional for some language normalizers:
  pip install pkuseg pykakasi dicta-onnx
  # optional watermark extraction/apply support:
  pip install resemble-perth
  # strongly recommended for mp3/aac/opus output:
  sudo apt-get install -y ffmpeg

Examples:
  # One-shot CLI
  python chatterbox_cpu_fast_v3.py \
    --text "Hola. Esta es una prueba larga para un 4790." \
    --language es --provider cpu --lm q4 --chunked --output out.wav

  # Benchmark
  python chatterbox_cpu_fast_v3.py --benchmark --chunked \
    --text "This is a longer benchmark paragraph. It should split into chunks." \
    --language en --max-new-tokens 72

  # Server for Open WebUI
  python chatterbox_cpu_fast_v3.py --serve --host 0.0.0.0 --port 8000

Open WebUI settings:
  Admin Panel -> Settings -> Audio
  Text-to-Speech Engine: OpenAI-compatible
  Base URL: http://YOUR_SERVER:8000/v1
  API Key: <leave blank if not configured here, or set CHATTY_API_KEY>
  Model: chatterbox-multilingual-q4-cpu  (or just tts-1; this script maps it)
  Voice: alloy (mapped to default voice) or an alias from VOICE_MAP_JSON
"""

from __future__ import annotations

import argparse
import asyncio
import io
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import unicodedata
import wave
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import onnxruntime as ort
import soundfile as sf
from huggingface_hub import hf_hub_download
from transformers import AutoTokenizer

try:
    import librosa
except ImportError:
    librosa = None

# Optional FastAPI imports; only required in server mode.
try:
    from fastapi import FastAPI, HTTPException, Request
    from fastapi.responses import JSONResponse, Response
except Exception:  # pragma: no cover - safe fallback for CLI-only usage
    FastAPI = None
    HTTPException = None
    Request = None
    JSONResponse = None
    Response = None


MODEL_ID = "onnx-community/chatterbox-multilingual-ONNX"
S3GEN_SR = 24000
START_SPEECH_TOKEN = 6561
STOP_SPEECH_TOKEN = 6562

SUPPORTED_LANGUAGES = {
    "ar": "Arabic",
    "da": "Danish",
    "de": "German",
    "el": "Greek",
    "en": "English",
    "es": "Spanish",
    "fi": "Finnish",
    "fr": "French",
    "he": "Hebrew",
    "hi": "Hindi",
    "it": "Italian",
    "ja": "Japanese",
    "ko": "Korean",
    "ms": "Malay",
    "nl": "Dutch",
    "no": "Norwegian",
    "pl": "Polish",
    "pt": "Portuguese",
    "ru": "Russian",
    "sv": "Swedish",
    "sw": "Swahili",
    "tr": "Turkish",
    "zh": "Chinese",
}

LM_VARIANTS = {
    "fp32": ("language_model.onnx", "language_model.onnx_data"),
    "fp16": ("language_model_fp16.onnx", "language_model_fp16.onnx_data"),
    "q4": ("language_model_q4.onnx", "language_model_q4.onnx_data"),
    "q4f16": ("language_model_q4f16.onnx", "language_model_q4f16.onnx_data"),
}

OPENAI_MODEL_ALIASES = {
    "tts-1": "chatterbox-multilingual-q4-cpu",
    "tts-1-hd": "chatterbox-multilingual-q4f16-cpu",
    "gpt-4o-mini-tts": "chatterbox-multilingual-q4-cpu",
}

DEFAULT_SERVER_MODEL_ID = os.getenv("DEFAULT_SERVER_MODEL_ID", "chatterbox-multilingual-q4-cpu")
DEFAULT_SERVER_VOICE = os.getenv("DEFAULT_SERVER_VOICE", "alloy")
DEFAULT_CHUNKED = os.getenv("DEFAULT_CHUNKED", "true").lower() in {"1", "true", "yes", "on"}
MAX_CONCURRENT_SYNTH = max(1, int(os.getenv("MAX_CONCURRENT_SYNTH", "1")))
CHATTY_API_KEY = os.getenv("CHATTY_API_KEY", "").strip()
VOICE_MAP_JSON = os.getenv("VOICE_MAP_JSON", "")


def eprint(*args, **kwargs) -> None:
    print(*args, file=sys.stderr, **kwargs)


def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def normalize_whitespace(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t\f\v]+", " ", text)
    text = re.sub(r"\n\s*\n+", "\n", text)
    return text.strip()


def sanitize_text(text: str) -> str:
    """
    Conservative text cleanup for TTS:
    - NFKC normalize
    - remove control/zero-width chars
    - flatten markdown/code fences/URLs a bit
    - normalize punctuation/whitespace
    Keeps bracket tags like [laugh].
    """
    if not isinstance(text, str):
        text = str(text)

    text = unicodedata.normalize("NFKC", text)

    replacements = {
        "“": '"',
        "”": '"',
        "‘": "'",
        "’": "'",
        "‚": ",",
        "—": " - ",
        "–": " - ",
        "…": "...",
        "•": ". ",
        "·": ". ",
        "•": ". ",
        "→": " to ",
        "←": " from ",
        "✅": "",
        "❌": "",
        "⚠️": "",
    }
    for src, dst in replacements.items():
        text = text.replace(src, dst)

    # Markdown links -> label only.
    text = re.sub(r"\[([^\]]+)\]\((https?://[^\)]+)\)", r"\1", text)
    # Bare URLs -> remove to avoid ugly spelling.
    text = re.sub(r"https?://\S+", " ", text)
    # Remove code fences but keep content.
    text = text.replace("```", " ")
    text = text.replace("`", " ")

    # Remove most control/format characters but preserve newline/tab.
    cleaned = []
    for ch in text:
        cat = unicodedata.category(ch)
        if ch in "\n\t":
            cleaned.append(ch)
        elif cat.startswith("C"):  # control / format / surrogate / private use
            continue
        else:
            cleaned.append(ch)
    text = "".join(cleaned)

    # Collapse repeated punctuation without killing expressive tags.
    text = re.sub(r"([!?.,;:])\1{2,}", r"\1\1", text)
    text = re.sub(r"\s+([,.;:!?])", r"\1", text)
    text = re.sub(r"\(\s+", "(", text)
    text = re.sub(r"\s+\)", ")", text)

    # Bullets or list-like lines become sentence separators.
    text = re.sub(r"(^|\n)[\-\*\•]\s+", r"\1", text)

    text = normalize_whitespace(text)
    text = text.replace("\n", " ")
    text = re.sub(r"\s+", " ", text).strip()
    return text


def split_sentences(text: str) -> List[str]:
    text = normalize_whitespace(text)
    if not text:
        return []
    parts = re.split(r"(?<=[\.\!\?\;\:\n])\s+", text)
    return [p.strip() for p in parts if p.strip()]


def split_clauses(text: str) -> List[str]:
    text = normalize_whitespace(text)
    if not text:
        return []
    parts = re.split(r"(?<=[,\-\–\—])\s+|(?<=\))\s+|(?<=\])\s+", text)
    return [p.strip() for p in parts if p.strip()]


def split_long_piece(piece: str, max_chars: int) -> List[str]:
    piece = normalize_whitespace(piece)
    if len(piece) <= max_chars:
        return [piece]

    clauses = split_clauses(piece)
    if len(clauses) <= 1:
        words = piece.split()
        out: List[str] = []
        cur: List[str] = []
        cur_len = 0
        for w in words:
            add = len(w) + (1 if cur else 0)
            if cur and cur_len + add > max_chars:
                out.append(" ".join(cur))
                cur = [w]
                cur_len = len(w)
            else:
                cur.append(w)
                cur_len += add
        if cur:
            out.append(" ".join(cur))
        return out

    out: List[str] = []
    cur = ""
    for clause in clauses:
        candidate = clause if not cur else f"{cur} {clause}"
        if len(candidate) <= max_chars:
            cur = candidate
        else:
            if cur:
                out.append(cur)
            if len(clause) <= max_chars:
                cur = clause
            else:
                out.extend(split_long_piece(clause, max_chars))
                cur = ""
    if cur:
        out.append(cur)
    return out


def chunk_text(text: str, target_chars: int = 120, max_chars: int = 180) -> List[str]:
    text = normalize_whitespace(text)
    if not text:
        return []

    sentences = split_sentences(text)
    if not sentences:
        return []

    packed: List[str] = []
    cur = ""
    for sent in sentences:
        sent = normalize_whitespace(sent)
        if len(sent) > max_chars:
            if cur:
                packed.append(cur)
                cur = ""
            packed.extend(split_long_piece(sent, max_chars))
            continue

        candidate = sent if not cur else f"{cur} {sent}"
        if len(candidate) <= target_chars:
            cur = candidate
        else:
            if cur:
                packed.append(cur)
            cur = sent

    if cur:
        packed.append(cur)

    final: List[str] = []
    for p in packed:
        if len(p) <= max_chars:
            final.append(p)
        else:
            final.extend(split_long_piece(p, max_chars))

    return [x for x in final if x.strip()]


# ---- Optional language-specific normalization from the model card ----
_kakasi = None
_dicta = None
_cangjie_converter = None


class ChineseCangjieConverter:
    """Converts Chinese characters to Cangjie tokens when optional deps are available."""

    def __init__(self) -> None:
        self.word2cj: Dict[str, str] = {}
        self.cj2word: Dict[str, List[str]] = {}
        self.segmenter = None
        self._load_cangjie_mapping()
        self._init_segmenter()

    def _load_cangjie_mapping(self) -> None:
        try:
            cangjie_file = hf_hub_download(repo_id=MODEL_ID, filename="Cangjie5_TC.json")
            with open(cangjie_file, "r", encoding="utf-8") as fp:
                data = json.load(fp)
            for entry in data:
                word, code = entry.split("\t")[:2]
                self.word2cj[word] = code
                self.cj2word.setdefault(code, []).append(word)
        except Exception as exc:
            eprint(f"[warn] Could not load Cangjie mapping: {exc}")

    def _init_segmenter(self) -> None:
        try:
            from pkuseg import pkuseg  # type: ignore
            self.segmenter = pkuseg()
        except Exception:
            self.segmenter = None

    def _cangjie_encode(self, glyph: str) -> Optional[str]:
        code = self.word2cj.get(glyph)
        if code is None:
            return None
        index = self.cj2word[code].index(glyph)
        suffix = str(index) if index > 0 else ""
        return code + suffix

    def __call__(self, text: str) -> str:
        output: List[str] = []
        full_text = text
        if self.segmenter is not None:
            try:
                full_text = " ".join(self.segmenter.cut(text))
            except Exception:
                full_text = text
        for ch in full_text:
            if unicodedata.category(ch) == "Lo":
                cangjie = self._cangjie_encode(ch)
                if cangjie is None:
                    output.append(ch)
                    continue
                tokens = "".join([f"[cj_{c}]" for c in cangjie]) + "[cj_.]"
                output.append(tokens)
            else:
                output.append(ch)
        return "".join(output)


def is_kanji(c: str) -> bool:
    return 19968 <= ord(c) <= 40959


def is_katakana(c: str) -> bool:
    return 12449 <= ord(c) <= 12538


def hiragana_normalize(text: str) -> str:
    global _kakasi
    try:
        if _kakasi is None:
            import pykakasi  # type: ignore
            _kakasi = pykakasi.kakasi()
        result = _kakasi.convert(text)
        out: List[str] = []
        for r in result:
            inp = r["orig"]
            hira = r["hira"]
            if any(is_kanji(c) for c in inp):
                if hira and hira[0] in ["は", "へ"]:
                    hira = " " + hira
                out.append(hira)
            elif all(is_katakana(c) for c in inp) if inp else False:
                out.append(inp)
            else:
                out.append(inp)
        normalized = "".join(out)
        return unicodedata.normalize("NFKD", normalized)
    except Exception:
        return text


def add_hebrew_diacritics(text: str) -> str:
    global _dicta
    try:
        if _dicta is None:
            from dicta_onnx import Dicta  # type: ignore
            _dicta = Dicta()
        return _dicta.add_diacritics(text)
    except Exception:
        return text


def korean_normalize(text: str) -> str:
    def decompose_hangul(char: str) -> str:
        if not ('\uac00' <= char <= '\ud7af'):
            return char
        base = ord(char) - 0xAC00
        initial = chr(0x1100 + base // (21 * 28))
        medial = chr(0x1161 + (base % (21 * 28)) // 28)
        final = chr(0x11A7 + base % 28) if base % 28 > 0 else ''
        return initial + medial + final
    return ''.join(decompose_hangul(ch) for ch in text).strip()


def prepare_language(text: str, language_id: str, sanitize: bool = True) -> str:
    text = sanitize_text(text) if sanitize else normalize_whitespace(text)
    language_id = (language_id or "en").lower().strip()
    if language_id not in SUPPORTED_LANGUAGES:
        raise ValueError(
            f"Unsupported language_id={language_id}. Supported: {', '.join(sorted(SUPPORTED_LANGUAGES))}"
        )

    global _cangjie_converter
    if language_id == "zh":
        if _cangjie_converter is None:
            _cangjie_converter = ChineseCangjieConverter()
        text = _cangjie_converter(text)
    elif language_id == "ja":
        text = hiragana_normalize(text)
    elif language_id == "he":
        text = add_hebrew_diacritics(text)
    elif language_id == "ko":
        text = korean_normalize(text)

    return f"[{language_id}]{text}"


class RepetitionPenaltyLogitsProcessor:
    def __init__(self, penalty: float):
        if not isinstance(penalty, float) or penalty <= 0:
            raise ValueError(f"penalty must be a strictly positive float, got {penalty}")
        self.penalty = penalty

    def __call__(self, input_ids: np.ndarray, scores: np.ndarray) -> np.ndarray:
        score = np.take_along_axis(scores, input_ids, axis=1)
        score = np.where(score < 0, score * self.penalty, score / self.penalty)
        scores_processed = scores.copy()
        np.put_along_axis(scores_processed, input_ids, score, axis=1)
        return scores_processed


@dataclass
class ModelPaths:
    speech_encoder: str
    speech_encoder_data: str
    embed_tokens: str
    embed_tokens_data: str
    conditional_decoder: str
    conditional_decoder_data: str
    language_model: str
    language_model_data: str
    default_voice: str


@dataclass
class ORTProviderSpec:
    providers: List[str]
    provider_options: List[dict]


@dataclass
class SpeechParams:
    text: str
    language_id: str = "en"
    voice_path: Optional[str] = None
    exaggeration: float = 0.5
    max_new_tokens: int = 96
    apply_watermark: bool = False
    chunked: bool = DEFAULT_CHUNKED
    target_chars: int = 120
    max_chars: int = 180
    pause_ms: int = 140
    sanitize: bool = True
    response_format: str = "wav"
    speed: float = 1.0


def load_voice_map() -> Dict[str, str]:
    if not VOICE_MAP_JSON:
        return {}
    try:
        obj = json.loads(VOICE_MAP_JSON)
        if isinstance(obj, dict):
            return {str(k): str(v) for k, v in obj.items()}
    except Exception as exc:
        eprint(f"[warn] Failed to parse VOICE_MAP_JSON: {exc}")
    return {}


VOICE_MAP = load_voice_map()


def download_model_files(cache_dir: str, lm_variant: str) -> ModelPaths:
    if lm_variant not in LM_VARIANTS:
        raise ValueError(f"Unknown lm_variant={lm_variant}. Choose from: {', '.join(LM_VARIANTS)}")

    lm_file, lm_data = LM_VARIANTS[lm_variant]
    ensure_dir(cache_dir)
    ensure_dir(os.path.join(cache_dir, "onnx"))
    ensure_dir(os.path.join(cache_dir, "optimized"))

    def dl(filename: str, subfolder: Optional[str] = None) -> str:
        return hf_hub_download(
            repo_id=MODEL_ID,
            filename=filename,
            subfolder=subfolder,
            local_dir=cache_dir,
        )

    return ModelPaths(
        speech_encoder=dl("speech_encoder.onnx", "onnx"),
        speech_encoder_data=dl("speech_encoder.onnx_data", "onnx"),
        embed_tokens=dl("embed_tokens.onnx", "onnx"),
        embed_tokens_data=dl("embed_tokens.onnx_data", "onnx"),
        conditional_decoder=dl("conditional_decoder.onnx", "onnx"),
        conditional_decoder_data=dl("conditional_decoder.onnx_data", "onnx"),
        language_model=dl(lm_file, "onnx"),
        language_model_data=dl(lm_data, "onnx"),
        default_voice=dl("default_voice.wav"),
    )


def load_audio_mono_24k(path: str) -> np.ndarray:
    if librosa is None:
        data, sr = sf.read(path, dtype="float32", always_2d=False)
        if data.ndim > 1:
            data = data.mean(axis=1)
        if sr != S3GEN_SR:
            raise RuntimeError(
                f"{path} is {sr} Hz. Install librosa for automatic resampling or resample to {S3GEN_SR} Hz manually."
            )
        return data[np.newaxis, :].astype(np.float32)

    data, _sr = librosa.load(path, sr=S3GEN_SR, mono=True)
    return data[np.newaxis, :].astype(np.float32)


def available_providers() -> List[str]:
    try:
        return ort.get_available_providers()
    except Exception:
        return ["CPUExecutionProvider"]


def build_provider_spec(provider: str) -> ORTProviderSpec:
    provider = provider.lower()
    avail = set(available_providers())
    if provider == "cpu":
        return ORTProviderSpec(
            providers=["CPUExecutionProvider"],
            provider_options=[{}],
        )

    if provider == "openvino":
        if "OpenVINOExecutionProvider" not in avail:
            raise RuntimeError(
                "OpenVINOExecutionProvider is not available. Install onnxruntime-openvino."
            )
        config = {
            "CPU": {
                "PERFORMANCE_HINT": "LATENCY",
                "NUM_STREAMS": "1",
            }
        }
        return ORTProviderSpec(
            providers=["OpenVINOExecutionProvider", "CPUExecutionProvider"],
            provider_options=[
                {"device_type": "CPU", "load_config": json.dumps(config)},
                {},
            ],
        )

    raise ValueError("provider must be 'cpu' or 'openvino'")


def make_session(
    model_path: str,
    provider_spec: ORTProviderSpec,
    optimized_dir: str,
    optimized_name: Optional[str] = None,
    intra_threads: int = 0,
    inter_threads: int = 1,
    allow_spinning: bool = True,
) -> ort.InferenceSession:
    so = ort.SessionOptions()
    so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    so.intra_op_num_threads = intra_threads
    so.inter_op_num_threads = inter_threads
    so.enable_cpu_mem_arena = True
    so.enable_mem_pattern = True
    so.add_session_config_entry("session.intra_op.allow_spinning", "1" if allow_spinning else "0")
    if optimized_name:
        ensure_dir(optimized_dir)
        so.optimized_model_filepath = os.path.join(optimized_dir, optimized_name)

    return ort.InferenceSession(
        model_path,
        sess_options=so,
        providers=provider_spec.providers,
        provider_options=provider_spec.provider_options,
    )


def apply_fade(audio: np.ndarray, fade_ms: int = 8) -> np.ndarray:
    if audio.size == 0:
        return audio
    fade_samples = max(1, int(S3GEN_SR * fade_ms / 1000))
    fade_samples = min(fade_samples, audio.shape[0] // 2 if audio.shape[0] >= 2 else 1)
    if fade_samples <= 1:
        return audio
    out = audio.copy()
    fade_in = np.linspace(0.0, 1.0, fade_samples, dtype=np.float32)
    fade_out = np.linspace(1.0, 0.0, fade_samples, dtype=np.float32)
    out[:fade_samples] *= fade_in
    out[-fade_samples:] *= fade_out
    return out


def peak_normalize(audio: np.ndarray, peak: float = 0.98) -> np.ndarray:
    max_abs = float(np.max(np.abs(audio))) if audio.size else 0.0
    if max_abs <= 1e-8:
        return audio.astype(np.float32)
    if max_abs > peak:
        audio = audio * (peak / max_abs)
    return audio.astype(np.float32)


def apply_speed(audio: np.ndarray, speed: float) -> np.ndarray:
    if abs(speed - 1.0) < 1e-6:
        return audio
    if speed <= 0:
        raise ValueError("speed must be > 0")
    if librosa is None:
        raise RuntimeError("speed adjustment requires librosa")
    return np.ascontiguousarray(librosa.effects.time_stretch(audio.astype(np.float32), rate=float(speed)))


def float_audio_to_pcm16(audio: np.ndarray) -> np.ndarray:
    audio = np.clip(audio, -1.0, 1.0)
    return (audio * 32767.0).astype(np.int16)


def ffmpeg_encode(audio: np.ndarray, fmt: str, sample_rate: int = S3GEN_SR, speed: float = 1.0) -> bytes:
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise RuntimeError("ffmpeg not found; install ffmpeg for mp3/aac/opus output")

    with tempfile.TemporaryDirectory(prefix="cb_tts_") as tmpdir:
        in_wav = os.path.join(tmpdir, "in.wav")
        out_file = os.path.join(tmpdir, f"out.{fmt}")
        sf.write(in_wav, audio, sample_rate, format="WAV", subtype="PCM_16")

        cmd = [ffmpeg, "-y", "-loglevel", "error", "-i", in_wav]
        if abs(speed - 1.0) > 1e-6:
            cmd += ["-filter:a", f"atempo={speed}"]

        if fmt == "mp3":
            cmd += ["-c:a", "libmp3lame", "-b:a", "128k", out_file]
        elif fmt == "aac":
            cmd += ["-c:a", "aac", "-b:a", "128k", out_file]
        elif fmt == "opus":
            cmd += ["-c:a", "libopus", "-b:a", "64k", out_file]
        else:
            raise ValueError(f"Unsupported ffmpeg format: {fmt}")

        proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        if proc.returncode != 0:
            raise RuntimeError(f"ffmpeg failed: {proc.stderr.decode('utf-8', 'ignore').strip()}")
        return Path(out_file).read_bytes()


def encode_audio_bytes(audio: np.ndarray, response_format: str = "wav", speed: float = 1.0) -> Tuple[bytes, str, str]:
    fmt = (response_format or "mp3").lower()

    # Native speed transform first when possible so all formats behave consistently.
    if abs(speed - 1.0) > 1e-6 and fmt in {"wav", "flac", "ogg", "pcm"}:
        audio = apply_speed(audio, speed)

    if fmt == "wav":
        buf = io.BytesIO()
        sf.write(buf, audio, S3GEN_SR, format="WAV", subtype="PCM_16")
        return buf.getvalue(), "audio/wav", "wav"
    if fmt == "flac":
        buf = io.BytesIO()
        sf.write(buf, audio, S3GEN_SR, format="FLAC")
        return buf.getvalue(), "audio/flac", "flac"
    if fmt == "ogg":
        buf = io.BytesIO()
        sf.write(buf, audio, S3GEN_SR, format="OGG", subtype="VORBIS")
        return buf.getvalue(), "audio/ogg", "ogg"
    if fmt == "pcm":
        pcm = float_audio_to_pcm16(audio)
        return pcm.tobytes(), "audio/pcm", "pcm"
    if fmt in {"mp3", "aac", "opus"}:
        data = ffmpeg_encode(audio, fmt=fmt, sample_rate=S3GEN_SR, speed=speed)
        media = {"mp3": "audio/mpeg", "aac": "audio/aac", "opus": "audio/opus"}[fmt]
        return data, media, fmt

    raise ValueError("response_format must be one of: mp3, wav, pcm, flac, ogg, aac, opus")


def safe_basename(path: Optional[str]) -> str:
    if not path:
        return "default"
    return os.path.splitext(os.path.basename(path))[0] or "voice"


class FastChatterbox:
    def __init__(
        self,
        cache_dir: str = "./cb_cache",
        provider: str = "cpu",
        lm_variant: str = "q4",
        intra_threads: int = 0,
        inter_threads: int = 1,
        allow_spinning: bool = True,
        voice_path: Optional[str] = None,
        repetition_penalty: float = 1.2,
        verbose: bool = True,
    ):
        self.cache_dir = cache_dir
        self.provider = provider.lower()
        self.lm_variant = lm_variant.lower()
        self.intra_threads = intra_threads
        self.inter_threads = inter_threads
        self.allow_spinning = allow_spinning
        self.verbose = verbose

        if self.lm_variant not in LM_VARIANTS:
            raise ValueError(f"lm_variant must be one of: {', '.join(LM_VARIANTS)}")

        if self.verbose:
            eprint(f"[init] Downloading/checking model files for lm_variant={self.lm_variant}...")
        self.paths = download_model_files(self.cache_dir, self.lm_variant)

        if self.verbose:
            eprint("[init] Loading tokenizer...")
        self.tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)

        provider_spec = build_provider_spec(self.provider)
        optimized_dir = os.path.join(self.cache_dir, "optimized")
        if self.verbose:
            eprint(f"[init] Providers: {provider_spec.providers}")
            eprint(
                f"[init] Threads: intra={self.intra_threads} inter={self.inter_threads} spinning={self.allow_spinning}"
            )

        self.speech_encoder = make_session(
            self.paths.speech_encoder,
            provider_spec=provider_spec,
            optimized_dir=optimized_dir,
            optimized_name="speech_encoder.opt.onnx",
            intra_threads=self.intra_threads,
            inter_threads=self.inter_threads,
            allow_spinning=self.allow_spinning,
        )
        self.embed_tokens = make_session(
            self.paths.embed_tokens,
            provider_spec=provider_spec,
            optimized_dir=optimized_dir,
            optimized_name="embed_tokens.opt.onnx",
            intra_threads=self.intra_threads,
            inter_threads=self.inter_threads,
            allow_spinning=self.allow_spinning,
        )
        self.language_model = make_session(
            self.paths.language_model,
            provider_spec=provider_spec,
            optimized_dir=optimized_dir,
            optimized_name=f"{self.provider}.{self.lm_variant}.language_model.opt.onnx",
            intra_threads=self.intra_threads,
            inter_threads=self.inter_threads,
            allow_spinning=self.allow_spinning,
        )
        self.cond_decoder = make_session(
            self.paths.conditional_decoder,
            provider_spec=provider_spec,
            optimized_dir=optimized_dir,
            optimized_name="conditional_decoder.opt.onnx",
            intra_threads=self.intra_threads,
            inter_threads=self.inter_threads,
            allow_spinning=self.allow_spinning,
        )

        self.num_hidden_layers = 30
        self.num_key_value_heads = 16
        self.head_dim = 64
        self.repetition_penalty_processor = RepetitionPenaltyLogitsProcessor(float(repetition_penalty))

        self.voice_path = voice_path or self.paths.default_voice
        self._voice_cache: Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
        self._infer_lock = threading.Lock()

        if self.verbose:
            eprint(f"[init] Caching reference voice: {self.voice_path}")
        self._voice_cache[self.voice_path] = self._encode_voice_once(self.voice_path)

    def _encode_voice_once(self, voice_path: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        audio_values = load_audio_mono_24k(voice_path)
        cond_emb, prompt_token, ref_x_vector, prompt_feat = self.speech_encoder.run(None, {"audio_values": audio_values})
        return cond_emb, prompt_token, ref_x_vector, prompt_feat

    def _get_cached_voice(self, voice_path: Optional[str]) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        voice_path = voice_path or self.voice_path
        if voice_path not in self._voice_cache:
            if self.verbose:
                eprint(f"[voice] Caching new voice: {voice_path}")
            self._voice_cache[voice_path] = self._encode_voice_once(voice_path)
        return self._voice_cache[voice_path]

    def _prepare_text_ids(self, text: str, language_id: str, sanitize: bool = True) -> np.ndarray:
        prepared = prepare_language(text, language_id=language_id, sanitize=sanitize)
        return self.tokenizer(prepared, return_tensors="np")["input_ids"].astype(np.int64)

    def generate_audio_array(
        self,
        text: str,
        language_id: str = "en",
        voice_path: Optional[str] = None,
        exaggeration: float = 0.5,
        max_new_tokens: int = 96,
        sanitize: bool = True,
    ) -> Tuple[np.ndarray, Dict[str, float]]:
        with self._infer_lock:
            t0 = time.perf_counter()

            input_ids = self._prepare_text_ids(text, language_id=language_id, sanitize=sanitize)
            cond_emb, prompt_token, ref_x_vector, prompt_feat = self._get_cached_voice(voice_path)

            position_ids = np.where(
                input_ids >= START_SPEECH_TOKEN,
                0,
                np.arange(input_ids.shape[1])[np.newaxis, :] - 1,
            ).astype(np.int64)

            ort_embed_tokens_inputs = {
                "input_ids": input_ids,
                "position_ids": position_ids,
                "exaggeration": np.array([exaggeration], dtype=np.float32),
            }

            generate_tokens = np.array([[START_SPEECH_TOKEN]], dtype=np.int64)
            batch_size = 1
            seq_len = int(cond_emb.shape[1] + input_ids.shape[1])

            past_key_values = {
                f"past_key_values.{layer}.{kv}": np.zeros(
                    [batch_size, self.num_key_value_heads, 0, self.head_dim],
                    dtype=np.float32,
                )
                for layer in range(self.num_hidden_layers)
                for kv in ("key", "value")
            }
            attention_mask = np.ones((batch_size, seq_len), dtype=np.int64)

            sampling_start = time.perf_counter()
            for i in range(max_new_tokens):
                inputs_embeds = self.embed_tokens.run(None, ort_embed_tokens_inputs)[0]
                if i == 0:
                    inputs_embeds = np.concatenate((cond_emb, inputs_embeds), axis=1)

                logits, *present_key_values = self.language_model.run(
                    None,
                    {
                        "inputs_embeds": inputs_embeds,
                        "attention_mask": attention_mask,
                        **past_key_values,
                    },
                )
                logits = logits[:, -1, :]
                next_token_logits = self.repetition_penalty_processor(generate_tokens, logits)
                next_token = np.argmax(next_token_logits, axis=-1, keepdims=True).astype(np.int64)
                generate_tokens = np.concatenate((generate_tokens, next_token), axis=-1)

                if (next_token.flatten() == STOP_SPEECH_TOKEN).all():
                    break

                ort_embed_tokens_inputs["input_ids"] = next_token
                ort_embed_tokens_inputs["position_ids"] = np.full((batch_size, 1), i + 1, dtype=np.int64)
                attention_mask = np.concatenate([attention_mask, np.ones((batch_size, 1), dtype=np.int64)], axis=1)
                for j, key in enumerate(past_key_values):
                    past_key_values[key] = present_key_values[j]

            sampling_end = time.perf_counter()

            speech_tokens = generate_tokens[:, 1:-1]
            speech_tokens = np.concatenate([prompt_token, speech_tokens], axis=1)

            wav = self.cond_decoder.run(
                None,
                {
                    "speech_tokens": speech_tokens,
                    "speaker_embeddings": ref_x_vector,
                    "speaker_features": prompt_feat,
                },
            )[0]
            wav = np.squeeze(wav, axis=0).astype(np.float32)

            total_end = time.perf_counter()
            audio_seconds = float(len(wav) / S3GEN_SR)
            total_seconds = total_end - t0
            sampling_seconds = sampling_end - sampling_start
            rtf = total_seconds / audio_seconds if audio_seconds > 0 else float("inf")

            stats = {
                "audio_seconds": audio_seconds,
                "total_seconds": total_seconds,
                "sampling_seconds": sampling_seconds,
                "rtf": rtf,
                "generated_speech_tokens": int(speech_tokens.shape[1]),
            }
            return wav, stats

    def synthesize_chunked_to_array(self, params: SpeechParams) -> Tuple[np.ndarray, Dict[str, float]]:
        all_start = time.perf_counter()
        cleaned_text = sanitize_text(params.text) if params.sanitize else normalize_whitespace(params.text)
        chunks = chunk_text(cleaned_text, target_chars=params.target_chars, max_chars=params.max_chars)
        if not chunks:
            raise ValueError("No text left after chunking.")

        pause = np.zeros(int(S3GEN_SR * params.pause_ms / 1000.0), dtype=np.float32)
        pieces: List[np.ndarray] = []
        per_chunk_stats: List[Dict[str, float]] = []

        for chunk in chunks:
            wav, stats = self.generate_audio_array(
                text=chunk,
                language_id=params.language_id,
                voice_path=params.voice_path,
                exaggeration=params.exaggeration,
                max_new_tokens=params.max_new_tokens,
                sanitize=False,  # already sanitized before chunking
            )
            wav = apply_fade(wav, fade_ms=8)
            pieces.append(wav)
            per_chunk_stats.append(stats)
            if chunk != chunks[-1] and pause.size > 0:
                pieces.append(pause)

        final_wav = np.concatenate(pieces, axis=0).astype(np.float32)
        final_wav = peak_normalize(final_wav)

        if params.apply_watermark:
            try:
                import perth  # type: ignore
                watermarker = perth.PerthImplicitWatermarker()
                final_wav = watermarker.apply_watermark(final_wav, sample_rate=S3GEN_SR)
            except Exception as exc:
                eprint(f"[warn] Watermark requested but failed: {exc}")

        all_end = time.perf_counter()
        final_audio_seconds = float(len(final_wav) / S3GEN_SR)
        total_wall = all_end - all_start
        sum_sampling = float(sum(x["sampling_seconds"] for x in per_chunk_stats))
        sum_model_time = float(sum(x["total_seconds"] for x in per_chunk_stats))
        total_tokens = int(sum(x["generated_speech_tokens"] for x in per_chunk_stats))
        rtf = total_wall / final_audio_seconds if final_audio_seconds > 0 else float("inf")

        return final_wav, {
            "chunks": len(chunks),
            "audio_seconds": final_audio_seconds,
            "total_seconds": total_wall,
            "sampling_seconds": sum_sampling,
            "model_seconds_sum": sum_model_time,
            "rtf": rtf,
            "generated_speech_tokens": total_tokens,
        }

    def synthesize_to_array(self, params: SpeechParams) -> Tuple[np.ndarray, Dict[str, float]]:
        use_chunked = bool(params.chunked) or len(params.text) > params.max_chars
        if use_chunked:
            return self.synthesize_chunked_to_array(params)

        wav, stats = self.generate_audio_array(
            text=params.text,
            language_id=params.language_id,
            voice_path=params.voice_path,
            exaggeration=params.exaggeration,
            max_new_tokens=params.max_new_tokens,
            sanitize=params.sanitize,
        )
        wav = peak_normalize(wav)
        if params.apply_watermark:
            try:
                import perth  # type: ignore
                watermarker = perth.PerthImplicitWatermarker()
                wav = watermarker.apply_watermark(wav, sample_rate=S3GEN_SR)
            except Exception as exc:
                eprint(f"[warn] Watermark requested but failed: {exc}")
        return wav, stats

    def synthesize_to_file(self, params: SpeechParams, output_path: str) -> Dict[str, float]:
        wav, stats = self.synthesize_to_array(params)
        sf.write(output_path, wav, S3GEN_SR)
        out = dict(stats)
        out["output_path"] = output_path
        return out


class EngineRegistry:
    def __init__(self, cache_dir: str = "./cb_cache", intra_threads: int = 0, inter_threads: int = 1, allow_spinning: bool = True, verbose: bool = True):
        self.cache_dir = cache_dir
        self.intra_threads = intra_threads
        self.inter_threads = inter_threads
        self.allow_spinning = allow_spinning
        self.verbose = verbose
        self.engines: Dict[str, FastChatterbox] = {}
        self.lock = threading.Lock()
        self.semaphore = threading.Semaphore(MAX_CONCURRENT_SYNTH)

    @staticmethod
    def list_model_ids() -> List[str]:
        avail = set(available_providers())
        models = [
            "chatterbox-multilingual-q4-cpu",
            "chatterbox-multilingual-q4f16-cpu",
            "chatterbox-multilingual-fp16-cpu",
            "chatterbox-multilingual-fp32-cpu",
        ]
        if "OpenVINOExecutionProvider" in avail:
            models += [
                "chatterbox-multilingual-q4-openvino",
                "chatterbox-multilingual-q4f16-openvino",
                "chatterbox-multilingual-fp16-openvino",
                "chatterbox-multilingual-fp32-openvino",
            ]
        return models

    @staticmethod
    def parse_model_id(model_id: Optional[str]) -> Tuple[str, str]:
        model_id = (model_id or DEFAULT_SERVER_MODEL_ID).strip()
        model_id = OPENAI_MODEL_ALIASES.get(model_id, model_id)
        pattern = r"^chatterbox-multilingual-(q4f16|q4|fp16|fp32)-(cpu|openvino)$"
        m = re.match(pattern, model_id)
        if not m:
            # fall back to default server model if caller used some arbitrary OpenAI model name.
            fallback = OPENAI_MODEL_ALIASES.get(model_id, DEFAULT_SERVER_MODEL_ID)
            m = re.match(pattern, fallback)
            if not m:
                raise ValueError(f"Unsupported model id: {model_id}")
        lm, provider = m.group(1), m.group(2)
        return provider, lm

    def get(self, model_id: Optional[str]) -> Tuple[str, FastChatterbox]:
        provider, lm = self.parse_model_id(model_id)
        key = f"{provider}:{lm}"
        with self.lock:
            if key not in self.engines:
                if self.verbose:
                    eprint(f"[registry] Loading engine {key}...")
                self.engines[key] = FastChatterbox(
                    cache_dir=self.cache_dir,
                    provider=provider,
                    lm_variant=lm,
                    intra_threads=self.intra_threads,
                    inter_threads=self.inter_threads,
                    allow_spinning=self.allow_spinning,
                    verbose=self.verbose,
                )
            return key, self.engines[key]


def resolve_voice_path(voice: Optional[str], explicit_voice_path: Optional[str], engine: FastChatterbox) -> str:
    if explicit_voice_path:
        return explicit_voice_path
    if voice:
        v = str(voice).strip()
        if os.path.isfile(v):
            return v
        if v in VOICE_MAP:
            return VOICE_MAP[v]
        # Map OpenAI-style default voices to model default unless caller defined an alias.
        if v in {"alloy", "ash", "ballad", "coral", "echo", "fable", "nova", "onyx", "sage", "shimmer", "verse", "marin", "cedar"}:
            return engine.voice_path
    return engine.voice_path


def parse_bool(value, default: bool = False) -> bool:
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    return str(value).strip().lower() in {"1", "true", "yes", "on"}


def parse_float(value, default: float) -> float:
    if value is None:
        return default
    return float(value)


def parse_int(value, default: int) -> int:
    if value is None:
        return default
    return int(value)


def maybe_auth_error(request: Request):
    if not CHATTY_API_KEY:
        return None
    auth = request.headers.get("authorization", "")
    expected = f"Bearer {CHATTY_API_KEY}"
    if auth != expected:
        return JSONResponse(status_code=401, content={"error": {"message": "Unauthorized", "type": "invalid_api_key"}})
    return None


def build_app(registry: EngineRegistry) -> FastAPI:
    if FastAPI is None:
        raise RuntimeError("fastapi is not installed. pip install fastapi uvicorn")

    app = FastAPI(title="Chatterbox CPU Fast v3", version="3.0.0")

    @app.get("/")
    async def root():
        return {
            "ok": True,
            "service": "chatterbox-cpu-fast-v3",
            "openai_compatible": True,
            "endpoints": ["/v1/models", "/v1/audio/speech"],
            "available_models": registry.list_model_ids(),
        }

    @app.get("/health")
    async def health():
        return {
            "ok": True,
            "providers": available_providers(),
            "models": registry.list_model_ids(),
            "max_concurrent_synth": MAX_CONCURRENT_SYNTH,
        }

    def _models_payload() -> dict:
        return {
            "object": "list",
            "data": [
                {
                    "id": model_id,
                    "object": "model",
                    "created": 0,
                    "owned_by": "local",
                }
                for model_id in registry.list_model_ids()
            ],
        }

    @app.get("/models")
    @app.get("/v1/models")
    async def list_models(request: Request):
        err = maybe_auth_error(request)
        if err is not None:
            return err
        return JSONResponse(content=_models_payload())

    async def _speak_impl(request: Request):
        err = maybe_auth_error(request)
        if err is not None:
            return err

        try:
            body = await request.json()
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Invalid JSON body: {exc}")

        text = body.get("input") or body.get("text")
        if not text:
            raise HTTPException(status_code=400, detail="Missing 'input' text")

        model_name = body.get("model") or DEFAULT_SERVER_MODEL_ID
        _, engine = registry.get(model_name)
        voice_path = resolve_voice_path(body.get("voice", DEFAULT_SERVER_VOICE), body.get("voice_path"), engine)

        params = SpeechParams(
            text=str(text),
            language_id=str(body.get("language") or body.get("language_id") or "en").lower(),
            voice_path=voice_path,
            exaggeration=parse_float(body.get("exaggeration"), 0.5),
            max_new_tokens=parse_int(body.get("max_new_tokens"), 72),
            apply_watermark=parse_bool(body.get("apply_watermark"), False),
            chunked=parse_bool(body.get("chunked"), DEFAULT_CHUNKED),
            target_chars=parse_int(body.get("target_chars"), 120),
            max_chars=parse_int(body.get("max_chars"), 180),
            pause_ms=parse_int(body.get("pause_ms"), 140),
            sanitize=parse_bool(body.get("sanitize"), True),
            response_format=str(body.get("response_format") or "mp3").lower(),
            speed=parse_float(body.get("speed"), 1.0),
        )

        instructions = body.get("instructions")
        if instructions:
            # Not native to Chatterbox; append lightly so OpenAI-style callers do not error.
            params.text = f"{params.text}"

        def run_sync() -> Tuple[bytes, str, str, dict]:
            with registry.semaphore:
                wav, stats = engine.synthesize_to_array(params)
                audio_bytes, media_type, ext = encode_audio_bytes(
                    wav,
                    response_format=params.response_format,
                    speed=params.speed,
                )
                return audio_bytes, media_type, ext, stats

        try:
            audio_bytes, media_type, ext, stats = await asyncio.to_thread(run_sync)
        except Exception as exc:
            raise HTTPException(status_code=500, detail=str(exc))

        headers = {
            "x-chatterbox-provider": engine.provider,
            "x-chatterbox-lm": engine.lm_variant,
            "x-chatterbox-voice": safe_basename(voice_path),
            "x-chatterbox-language": params.language_id,
            "x-chatterbox-rtf": f"{stats.get('rtf', 0.0):.4f}",
            "x-chatterbox-audio-seconds": f"{stats.get('audio_seconds', 0.0):.4f}",
            "x-chatterbox-total-seconds": f"{stats.get('total_seconds', 0.0):.4f}",
            "Content-Disposition": f'inline; filename="speech.{ext}"',
        }
        return Response(content=audio_bytes, media_type=media_type, headers=headers)

    @app.post("/audio/speech")
    @app.post("/v1/audio/speech")
    async def audio_speech(request: Request):
        return await _speak_impl(request)

    return app


def run_benchmark(
    text: str,
    language: str,
    voice: Optional[str],
    cache_dir: str,
    repeats: int,
    max_new_tokens: int,
    chunked: bool,
    target_chars: int,
    max_chars: int,
    pause_ms: int,
    sanitize: bool,
) -> None:
    combos = [
        ("cpu", "q4"),
        ("cpu", "q4f16"),
    ]
    if "OpenVINOExecutionProvider" in set(available_providers()):
        combos += [
            ("openvino", "q4"),
            ("openvino", "q4f16"),
        ]

    print("\n=== Benchmark ===")
    print(f"text={text!r}")
    print(f"language={language}")
    print(f"repeats={repeats}")
    print(f"max_new_tokens={max_new_tokens}")
    print(f"chunked={chunked}\n")

    results = []
    for provider, lm in combos:
        try:
            model = FastChatterbox(
                cache_dir=cache_dir,
                provider=provider,
                lm_variant=lm,
                intra_threads=0,
                inter_threads=1,
                allow_spinning=True,
                voice_path=voice,
                verbose=False,
            )
            params = SpeechParams(
                text=text,
                language_id=language,
                voice_path=voice,
                max_new_tokens=max_new_tokens,
                chunked=chunked,
                target_chars=target_chars,
                max_chars=max_chars,
                pause_ms=pause_ms,
                sanitize=sanitize,
            )
            # Warmup
            model.synthesize_to_array(params)

            times = []
            rtfs = []
            for _ in range(repeats):
                _, stats = model.synthesize_to_array(params)
                times.append(stats["total_seconds"])
                rtfs.append(stats["rtf"])

            results.append(
                {
                    "provider": provider,
                    "lm": lm,
                    "avg_total_seconds": float(np.mean(times)),
                    "best_total_seconds": float(np.min(times)),
                    "avg_rtf": float(np.mean(rtfs)),
                    "best_rtf": float(np.min(rtfs)),
                }
            )
        except Exception as exc:
            results.append({"provider": provider, "lm": lm, "error": str(exc)})

    for row in results:
        if "error" in row:
            print(f"{row['provider']:9s} {row['lm']:6s} ERROR: {row['error']}")
        else:
            print(
                f"{row['provider']:9s} {row['lm']:6s} "
                f"avg={row['avg_total_seconds']:.2f}s "
                f"best={row['best_total_seconds']:.2f}s "
                f"avg_rtf={row['avg_rtf']:.3f} "
                f"best_rtf={row['best_rtf']:.3f}"
            )

    ok = [r for r in results if "error" not in r]
    if ok:
        best = min(ok, key=lambda x: x["best_total_seconds"])
        print(
            f"\nBest combo: provider={best['provider']} lm={best['lm']} "
            f"best_total_seconds={best['best_total_seconds']:.2f}s "
            f"best_rtf={best['best_rtf']:.3f}"
        )


def read_text_from_args(args: argparse.Namespace) -> str:
    if args.text_file:
        return Path(args.text_file).read_text(encoding="utf-8")
    return args.text


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Chatterbox multilingual ONNX CPU/OpenVINO TTS runner + OpenAI-compatible server")

    parser.add_argument("--text", type=str, default="Hello from Chatterbox on CPU.")
    parser.add_argument("--text-file", type=str, default=None)
    parser.add_argument("--language", type=str, default="en")
    parser.add_argument("--voice", type=str, default=None)
    parser.add_argument("--output", type=str, default="output.wav")

    parser.add_argument("--provider", type=str, default="cpu", choices=["cpu", "openvino"])
    parser.add_argument("--lm", type=str, default="q4", choices=["fp32", "fp16", "q4", "q4f16"])

    parser.add_argument("--cache-dir", type=str, default="./cb_cache")
    parser.add_argument("--max-new-tokens", type=int, default=72)
    parser.add_argument("--exaggeration", type=float, default=0.5)
    parser.add_argument("--intra-threads", type=int, default=0)
    parser.add_argument("--inter-threads", type=int, default=1)
    parser.add_argument("--disable-spinning", action="store_true")
    parser.add_argument("--sanitize", action="store_true")
    parser.add_argument("--no-sanitize", dest="sanitize", action="store_false")
    parser.set_defaults(sanitize=True)

    parser.add_argument("--chunked", action="store_true")
    parser.add_argument("--target-chars", type=int, default=120)
    parser.add_argument("--max-chars", type=int, default=180)
    parser.add_argument("--pause-ms", type=int, default=140)

    parser.add_argument("--watermark", action="store_true")
    parser.add_argument("--response-format", type=str, default="wav", choices=["wav", "mp3", "pcm", "flac", "ogg", "aac", "opus"])
    parser.add_argument("--speed", type=float, default=1.0)
    parser.add_argument("--quiet", action="store_true")

    parser.add_argument("--benchmark", action="store_true")
    parser.add_argument("--benchmark-repeats", type=int, default=3)

    parser.add_argument("--serve", action="store_true")
    parser.add_argument("--host", type=str, default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8000)

    return parser.parse_args()


def main() -> int:
    args = parse_args()

    registry = EngineRegistry(
        cache_dir=args.cache_dir,
        intra_threads=args.intra_threads,
        inter_threads=args.inter_threads,
        allow_spinning=not args.disable_spinning,
        verbose=not args.quiet,
    )

    if args.serve:
        if FastAPI is None:
            raise SystemExit("fastapi/uvicorn not installed. pip install fastapi uvicorn")
        import uvicorn
        app = build_app(registry)
        uvicorn.run(app, host=args.host, port=args.port, log_level="info")
        return 0

    text = read_text_from_args(args)

    if args.benchmark:
        run_benchmark(
            text=text,
            language=args.language.lower(),
            voice=args.voice,
            cache_dir=args.cache_dir,
            repeats=args.benchmark_repeats,
            max_new_tokens=args.max_new_tokens,
            chunked=args.chunked,
            target_chars=args.target_chars,
            max_chars=args.max_chars,
            pause_ms=args.pause_ms,
            sanitize=args.sanitize,
        )
        return 0

    engine = FastChatterbox(
        cache_dir=args.cache_dir,
        provider=args.provider,
        lm_variant=args.lm,
        intra_threads=args.intra_threads,
        inter_threads=args.inter_threads,
        allow_spinning=not args.disable_spinning,
        voice_path=args.voice,
        verbose=not args.quiet,
    )

    params = SpeechParams(
        text=text,
        language_id=args.language.lower(),
        voice_path=args.voice,
        exaggeration=args.exaggeration,
        max_new_tokens=args.max_new_tokens,
        apply_watermark=args.watermark,
        chunked=args.chunked,
        target_chars=args.target_chars,
        max_chars=args.max_chars,
        pause_ms=args.pause_ms,
        sanitize=args.sanitize,
        response_format=args.response_format,
        speed=args.speed,
    )

    if args.response_format == "wav" and abs(args.speed - 1.0) < 1e-6:
        stats = engine.synthesize_to_file(params, args.output)
        print(f"saved: {stats['output_path']}")
    else:
        wav, stats = engine.synthesize_to_array(params)
        audio_bytes, media_type, ext = encode_audio_bytes(wav, response_format=args.response_format, speed=args.speed)
        out_path = args.output
        if not out_path.lower().endswith(f".{ext}"):
            out_path = f"{os.path.splitext(out_path)[0]}.{ext}"
        Path(out_path).write_bytes(audio_bytes)
        stats["output_path"] = out_path
        stats["media_type"] = media_type
        print(f"saved: {out_path}")

    print(f"audio_seconds: {stats['audio_seconds']:.2f}")
    print(f"total_seconds: {stats['total_seconds']:.2f}")
    print(f"sampling_seconds: {stats['sampling_seconds']:.2f}")
    print(f"rtf: {stats['rtf']:.3f}")
    print(f"generated_speech_tokens: {stats['generated_speech_tokens']}")
    if "chunks" in stats:
        print(f"chunks: {stats['chunks']}")
        print(f"model_seconds_sum: {stats['model_seconds_sum']:.2f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
