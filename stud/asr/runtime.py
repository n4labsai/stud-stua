"""Python ctypes wrapper around Telegram's TinyASR C API (`libtinyasr.so`).

Supports both raw `.tzf` / `.onnx` and gzipped `.tzf.gz` / `.onnx.gz` files directly,
plus TinyASR's built-in context biasing (`tinyasr_file_set_context`) for custom entity names.
"""

from __future__ import annotations

import ctypes
import gzip
import json
import os
import time
import wave
from pathlib import Path
from typing import Any

import numpy as np


def _read_maybe_gzip(path: Path) -> bytes:
    raw = path.read_bytes()
    if raw[:2] == b"\x1f\x8b":
        return gzip.decompress(raw)
    return raw


def _load_wav_mono_f32(wav_path: Path) -> tuple[np.ndarray, int]:
    with wave.open(str(wav_path), "rb") as wf:
        sr = wf.getframerate()
        ch = wf.getnchannels()
        sw = wf.getsampwidth()
        raw = wf.readframes(wf.getnframes())
    if sw != 2:
        raise ValueError(f"Expected 16-bit PCM WAV, got {sw * 8}-bit: {wav_path}")
    pcm = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    if ch > 1:
        pcm = pcm.reshape(-1, ch).mean(axis=1)
    if sr != 16000:
        raise ValueError(f"Expected 16 kHz WAV for TinyASR, got {sr} Hz: {wav_path}")
    return np.ascontiguousarray(pcm, dtype=np.float32), sr


class TinyASR:
    """In-process CPU runner for quantized INT4 TinyASR `.tzf.gz` models."""

    def __init__(
        self,
        model_path: str | Path,
        vad_path: str | Path,
        lib_path: str | Path | None = None,
        threads: int = 4,
    ) -> None:
        lib_file = Path(lib_path) if lib_path else Path(os.environ.get("TINYASR_LIB", "work/libtinyasr.so"))
        if not lib_file.exists():
            raise FileNotFoundError(
                f"TinyASR shared library not found at {lib_file}. "
                "Build it first via: bash stud/asr/build_native.sh work/libtinyasr.so"
            )
        self._lib = ctypes.CDLL(str(lib_file))
        self._bind_signatures()

        asr_bytes = _read_maybe_gzip(Path(model_path))
        vad_bytes = _read_maybe_gzip(Path(vad_path))
        err = ctypes.create_string_buffer(512)
        self._models = self._lib.tinyasr_load(
            asr_bytes,
            len(asr_bytes),
            vad_bytes,
            len(vad_bytes),
            err,
            len(err),
        )
        if not self._models:
            raise RuntimeError(f"tinyasr_load failed: {err.value.decode('utf-8', 'replace')}")
        if threads > 1:
            self._lib.tinyasr_set_threads(self._models, int(threads))

    def _bind_signatures(self) -> None:
        L = self._lib
        L.tinyasr_version.restype = ctypes.c_uint32
        L.tinyasr_load.argtypes = [
            ctypes.c_char_p, ctypes.c_size_t,
            ctypes.c_char_p, ctypes.c_size_t,
            ctypes.c_char_p, ctypes.c_size_t,
        ]
        L.tinyasr_load.restype = ctypes.c_void_p
        L.tinyasr_free.argtypes = [ctypes.c_void_p]
        L.tinyasr_set_threads.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
        L.tinyasr_lang_count.argtypes = [ctypes.c_void_p]
        L.tinyasr_lang_count.restype = ctypes.c_uint32
        L.tinyasr_lang.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
        L.tinyasr_lang.restype = ctypes.c_char_p

        L.tinyasr_file_new.argtypes = [
            ctypes.c_void_p, ctypes.c_char_p, ctypes.c_uint32,
            ctypes.c_char_p, ctypes.c_size_t,
        ]
        L.tinyasr_file_new.restype = ctypes.c_void_p
        L.tinyasr_file_set_context.argtypes = [
            ctypes.c_void_p, ctypes.c_char_p, ctypes.c_char_p, ctypes.c_char_p, ctypes.c_float,
        ]
        L.tinyasr_file_push.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_float), ctypes.c_size_t]
        L.tinyasr_file_finish.argtypes = [ctypes.c_void_p]
        L.tinyasr_file_next.argtypes = [ctypes.c_void_p]
        L.tinyasr_file_next.restype = ctypes.c_char_p
        L.tinyasr_file_free.argtypes = [ctypes.c_void_p]

    @property
    def languages(self) -> list[str]:
        n = self._lib.tinyasr_lang_count(self._models)
        return [self._lib.tinyasr_lang(self._models, i).decode("utf-8") for i in range(n)]

    def transcribe_pcm(
        self,
        pcm: np.ndarray,
        lang: str = "en",
        beam: int = 4,
        context_terms: str | None = None,
        context_score: float = 1.5,
    ) -> dict[str, Any]:
        pcm = np.ascontiguousarray(pcm, dtype=np.float32)
        audio_sec = len(pcm) / 16000.0
        err = ctypes.create_string_buffer(512)
        t0 = time.perf_counter()
        fobj = self._lib.tinyasr_file_new(self._models, lang.encode("utf-8"), int(beam), err, len(err))
        if not fobj:
            raise RuntimeError(f"tinyasr_file_new failed: {err.value.decode('utf-8', 'replace')}")

        words: list[dict[str, Any]] = []
        try:
            if context_terms:
                self._lib.tinyasr_file_set_context(
                    fobj, context_terms.encode("utf-8"), None, None, float(context_score)
                )
            chunk = 16000 * 4  # 4s chunks
            for start in range(0, len(pcm), chunk):
                part = pcm[start : start + chunk]
                ptr = part.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
                self._lib.tinyasr_file_push(fobj, ptr, len(part))
                while True:
                    res = self._lib.tinyasr_file_next(fobj)
                    if not res:
                        break
                    words.extend(json.loads(res.decode("utf-8")))
            self._lib.tinyasr_file_finish(fobj)
            while True:
                res = self._lib.tinyasr_file_next(fobj)
                if not res:
                    break
                words.extend(json.loads(res.decode("utf-8")))
        finally:
            self._lib.tinyasr_file_free(fobj)

        elapsed = time.perf_counter() - t0
        parts: list[str] = []
        for w in words:
            tok = w.get("text", "")
            if w.get("join") and parts:
                parts[-1] += tok
            else:
                parts.append(tok)
        text = " ".join(parts).strip()
        return {
            "text": text,
            "words": words,
            "audio_sec": round(audio_sec, 3),
            "elapsed_sec": round(elapsed, 4),
            "rtf": round(elapsed / audio_sec, 5) if audio_sec > 0 else 0.0,
        }

    def transcribe_file(
        self,
        wav_path: str | Path,
        lang: str = "en",
        beam: int = 4,
        context_terms: str | None = None,
    ) -> dict[str, Any]:
        pcm, _ = _load_wav_mono_f32(Path(wav_path))
        return self.transcribe_pcm(pcm, lang=lang, beam=beam, context_terms=context_terms)

    def close(self) -> None:
        if getattr(self, "_models", None):
            self._lib.tinyasr_free(self._models)
            self._models = None

    def __enter__(self) -> "TinyASR":
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()
