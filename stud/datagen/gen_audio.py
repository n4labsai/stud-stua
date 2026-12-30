"""Synthesize 16 kHz mono WAV audio from generated transcripts using Gemini 3.8 TTS.

Uses `google-genai` Interactions API (`v1beta`, `gemini-3.8-flash-lite-tts` by default)
with `speech_metadata` style annotations across 30 studio voices, plus optional acoustic
augmentation (ambient noise, gain jitter, speed perturbation, mic bandpass) for robust
on-device TinyASR fine-tuning.
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import random
import time
import wave
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np

PREBUILT_VOICES = [
    "Zephyr", "Puck", "Charon", "Kore", "Fenrir", "Leda",
    "Orus", "Aoede", "Callirrhoe", "Autonoe", "Enceladus", "Iapetus",
    "Umbriel", "Algieba", "Despina", "Erinome", "Algenib", "Rasalgethi",
    "Laomedeia", "Achernar", "Alnilam", "Schedar", "Gacrux", "Pulcherrima",
    "Achird", "Zubenelgenubi", "Vindemiatrix", "Sadachbia", "Sadaltager", "Sulafat",
]


def read_wav_bytes(wav_bytes: bytes) -> tuple[np.ndarray, int]:
    """Decode PCM16 WAV bytes into float32 mono array in [-1, 1] and sample rate."""
    with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
        sr = wf.getframerate()
        ch = wf.getnchannels()
        sw = wf.getsampwidth()
        raw = wf.readframes(wf.getnframes())
    if sw != 2:
        raise ValueError(f"Unsupported sample width {sw} bytes (expected 16-bit PCM)")
    pcm = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    if ch > 1:
        pcm = pcm.reshape(-1, ch).mean(axis=1)
    return pcm, sr


def write_wav_16k(path: Path, pcm: np.ndarray, sr: int = 16000) -> float:
    """Write mono 16-bit PCM WAV at `sr` Hz. Returns duration in seconds."""
    path.parent.mkdir(parents=True, exist_ok=True)
    pcm = np.clip(pcm, -1.0, 1.0)
    int16 = (pcm * 32767.0).astype(np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(int16.tobytes())
    return len(int16) / float(sr)


def resample_linear(pcm: np.ndarray, src_sr: int, dst_sr: int) -> np.ndarray:
    if src_sr == dst_sr or len(pcm) == 0:
        return pcm
    try:
        from math import gcd
        from scipy.signal import resample_poly

        g = gcd(src_sr, dst_sr)
        return resample_poly(pcm, dst_sr // g, src_sr // g).astype(np.float32)
    except ImportError:
        n_out = max(1, int(round(len(pcm) * dst_sr / src_sr)))
        x_old = np.linspace(0.0, 1.0, len(pcm), endpoint=False)
        x_new = np.linspace(0.0, 1.0, n_out, endpoint=False)
        return np.interp(x_new, x_old, pcm).astype(np.float32)


def augment_audio(pcm: np.ndarray, sr: int, rng: random.Random) -> np.ndarray:
    """Lightweight phone/room augmentation: speed jitter, pink-ish noise, gain jitter."""
    out = pcm.copy()
    # 1. Subtle speed perturbation (0.94x - 1.06x)
    if rng.random() < 0.5:
        factor = rng.uniform(0.94, 1.06)
        n_new = max(1, int(round(len(out) / factor)))
        x_old = np.linspace(0.0, 1.0, len(out), endpoint=False)
        x_new = np.linspace(0.0, 1.0, n_new, endpoint=False)
        out = np.interp(x_new, x_old, out).astype(np.float32)

    # 2. Optional ambient background noise (14 - 30 dB SNR)
    if rng.random() < 0.65 and len(out) > 0:
        rms = float(np.sqrt(np.mean(out**2)) + 1e-8)
        snr_db = rng.uniform(14.0, 30.0)
        noise_rms = rms / (10.0 ** (snr_db / 20.0))
        np_rng = np.random.default_rng(rng.randint(0, 2**31 - 1))
        white = np_rng.standard_normal(len(out)).astype(np.float32)
        # Simple 1-pole lowpass to approximate room rumble / pink noise
        noise = np.convolve(white, np.array([0.25, 0.5, 0.25], dtype=np.float32), mode="same")
        noise *= noise_rms / (float(np.sqrt(np.mean(noise**2))) + 1e-8)
        out = out + noise

    # 3. Gain jitter (-6 dB to +3 dB)
    gain = 10.0 ** (rng.uniform(-6.0, 3.0) / 20.0)
    out = np.clip(out * gain, -0.98, 0.98)

    # 4. Short random leading/trailing silence (50-250 ms)
    lead = np.zeros(int(sr * rng.uniform(0.05, 0.25)), dtype=np.float32)
    trail = np.zeros(int(sr * rng.uniform(0.08, 0.30)), dtype=np.float32)
    return np.concatenate([lead, out, trail])


def synthesize_one(
    client: Any,
    text: str,
    style: str,
    voice: str,
    model: str = "gemini-3.8-flash-lite-tts",
    sample_rate: int = 16000,
) -> tuple[np.ndarray, int]:
    interaction = client.interactions.create(
        model=model,
        input=[
            {
                "type": "user_input",
                "content": [
                    {
                        "type": "text",
                        "text": text,
                        "annotations": [
                            {
                                "type": "speech_metadata",
                                "style": style,
                            }
                        ],
                    }
                ],
            }
        ],
        response_format={
            "type": "audio",
            "mime_type": "audio/wav",
            "sample_rate": sample_rate,
        },
        generation_config={"speech_config": [{"voice": voice}]},
        store=False,
    )
    if not interaction.output_audio or not interaction.output_audio.data:
        raise RuntimeError("Empty audio response from Gemini TTS")
    wav_bytes = base64.b64decode(interaction.output_audio.data)
    pcm, sr = read_wav_bytes(wav_bytes)
    if sr != sample_rate:
        pcm = resample_linear(pcm, sr, sample_rate)
    return pcm, sample_rate


def generate_dummy_tone(text: str, sr: int = 16000) -> np.ndarray:
    """Create a tiny valid 16 kHz mono WAV for offline smoke tests (no API key)."""
    dur = min(3.0, max(0.8, 0.06 * len(text)))
    t = np.linspace(0.0, dur, int(sr * dur), endpoint=False, dtype=np.float32)
    return (0.05 * np.sin(2.0 * np.pi * 220.0 * t)).astype(np.float32)


def run_audio_generation(
    input_jsonl: Path,
    audio_dir: Path,
    out_manifest: Path,
    model: str = "gemini-3.8-flash-lite-tts",
    sample_rate: int = 16000,
    augment: bool = True,
    workers: int = 4,
    limit: int | None = None,
    seed: int = 42,
    dummy: bool = False,
) -> int:
    rows = [json.loads(line) for line in input_jsonl.read_text(encoding="utf-8").splitlines() if line.strip()]
    if limit is not None:
        rows = rows[:limit]
    audio_dir.mkdir(parents=True, exist_ok=True)
    out_manifest.parent.mkdir(parents=True, exist_ok=True)

    client = None
    if not dummy:
        from google import genai

        client = genai.Client(http_options={"api_version": "v1beta"})

    def _process(idx_row: tuple[int, dict[str, Any]]) -> dict[str, Any] | None:
        idx, row = idx_row
        rng = random.Random(seed + idx)
        uid = row["id"]
        wav_path = audio_dir / f"{uid}.wav"
        voice = PREBUILT_VOICES[idx % len(PREBUILT_VOICES)]
        if not wav_path.exists():
            if dummy:
                pcm = generate_dummy_tone(row["transcript"], sample_rate)
            else:
                pcm = None
                for attempt in range(3):
                    try:
                        pcm, _ = synthesize_one(
                            client,
                            text=row["transcript"],
                            style=row.get("style", "natural conversational"),
                            voice=voice,
                            model=model,
                            sample_rate=sample_rate,
                        )
                        break
                    except Exception:
                        if attempt == 2:
                            return None
                        time.sleep(2**attempt)
                if pcm is None:
                    return None
                if augment:
                    pcm = augment_audio(pcm, sample_rate, rng)
            dur = write_wav_16k(wav_path, pcm, sample_rate)
        else:
            with wave.open(str(wav_path), "rb") as wf:
                dur = wf.getnframes() / float(wf.getframerate())
        if dur < 0.5 or dur > 30.0:
            return None
        rel = wav_path.resolve().relative_to(out_manifest.resolve().parent) if wav_path.resolve().is_relative_to(out_manifest.resolve().parent) else wav_path.resolve()
        return {
            "id": uid,
            "audio": str(rel),
            "text": row["transcript"],
            "voice": voice,
            "duration": round(dur, 3),
        }

    manifest_rows: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=1 if dummy else workers) as pool:
        futs = [pool.submit(_process, (i, r)) for i, r in enumerate(rows)]
        for fut in as_completed(futs):
            item = fut.result()
            if item:
                manifest_rows.append(item)

    manifest_rows.sort(key=lambda x: x["id"])
    with out_manifest.open("w", encoding="utf-8") as f:
        for item in manifest_rows:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")
    return len(manifest_rows)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", type=Path, required=True, help="Input JSONL from gen_text.py")
    p.add_argument("--audio-dir", type=Path, required=True)
    p.add_argument("--out-manifest", type=Path, required=True, help="Output TinyASR JSONL {audio, text, id}")
    p.add_argument("--model", default="gemini-3.8-flash-lite-tts")
    p.add_argument("--sample-rate", type=int, default=16000)
    p.add_argument("--no-augment", action="store_true")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--dummy", action="store_true", help="Write tiny dummy WAVs offline for smoke testing.")
    a = p.parse_args()

    n = run_audio_generation(
        input_jsonl=a.input,
        audio_dir=a.audio_dir,
        out_manifest=a.out_manifest,
        model=a.model,
        sample_rate=a.sample_rate,
        augment=not a.no_augment,
        workers=a.workers,
        limit=a.limit,
        seed=a.seed,
        dummy=a.dummy,
    )
    print(f"Prepared {n} WAVs -> {a.out_manifest}")


if __name__ == "__main__":
    main()
