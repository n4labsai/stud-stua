"""Build 16 kHz mono audio for TinyASR from real human SLURP voice commands (zero API key needed).

SLURP (`qmeeus/slurp`) contains real human recordings from 177 speakers speaking
personal-assistant commands (reminders, calendar, alarms, emails, lists, notes, etc.).
Optionally also synthesizes TTS audio for custom STUD/STUA transcripts via `edge-tts`
so TinyASR adapts to both real human microphones and your custom domain vocabulary.
"""

from __future__ import annotations

import argparse
import asyncio
import io
import json
import subprocess
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

from stud.datagen.gen_audio import resample_linear, write_wav_16k

EDGE_VOICES = [
    "en-US-AriaNeural", "en-US-GuyNeural", "en-US-JennyNeural", "en-US-ChristopherNeural",
    "en-GB-SoniaNeural", "en-GB-RyanNeural", "en-AU-NatashaNeural", "en-IN-NeerjaNeural",
    "en-CA-ClaraNeural", "en-US-EricNeural",
]


def export_slurp_audio(
    out_dir: Path,
    split: str = "train",
    max_clips: int = 2500,
    sample_rate: int = 16000,
) -> Path:
    """Stream real human voice commands from `qmeeus/slurp` into 16 kHz mono WAVs + TinyASR JSONL."""
    from datasets import load_dataset

    audio_dir = out_dir / f"slurp_{split}"
    audio_dir.mkdir(parents=True, exist_ok=True)
    manifest = out_dir / f"slurp_{split}_asr.jsonl"

    hf_split = "devel" if split == "val" else split
    ds = load_dataset("qmeeus/slurp", split=hf_split, streaming=True)

    rows: list[dict[str, Any]] = []
    total_sec = 0.0
    for idx, ex in enumerate(ds):
        if len(rows) >= max_clips:
            break
        text = str(ex.get("sentence") or ex.get("text") or "").strip()
        if not text or len(text) < 3:
            continue
        if text[0].islower():
            text = text[0].upper() + text[1:]
        if text[-1] not in ".?!":
            text += "."
        aud = ex["audio"]
        arr = np.asarray(aud["array"], dtype=np.float32)
        sr = int(aud["sampling_rate"])
        if arr.ndim > 1:
            arr = arr.mean(axis=-1)
        if sr != sample_rate:
            arr = resample_linear(arr, sr, sample_rate)
        dur = len(arr) / float(sample_rate)
        if dur < 0.5 or dur > 25.0:
            continue
        cid = f"slurp_{split}_{idx:06d}"
        wav_path = audio_dir / f"{cid}.wav"
        if not wav_path.exists():
            write_wav_16k(wav_path, arr, sample_rate)
        rows.append({"id": cid, "audio": f"slurp_{split}/{cid}.wav", "text": text})
        total_sec += dur

    with manifest.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"Exported {len(rows)} real human SLURP clips ({total_sec/3600:.2f} h) -> {manifest}")
    return manifest


async def _synth_edge_one(text: str, voice: str, out_wav: Path, sample_rate: int = 16000) -> float:
    import edge_tts

    with tempfile.NamedTemporaryFile(suffix=".mp3", delete=True) as tmp:
        comm = edge_tts.Communicate(text, voice)
        await comm.save(tmp.name)
        subprocess.run(
            ["ffmpeg", "-y", "-loglevel", "error", "-i", tmp.name, "-ac", "1", "-ar", str(sample_rate), str(out_wav)],
            check=True,
        )
    import wave

    with wave.open(str(out_wav), "rb") as wf:
        return wf.getnframes() / float(wf.getframerate())


def synthesize_with_edge_tts(
    input_jsonl: Path,
    audio_dir: Path,
    out_manifest: Path,
    limit: int | None = None,
    concurrency: int = 6,
) -> Path:
    """Synthesize free multi-voice 16 kHz mono WAVs for custom STUD/STUA transcripts via edge-tts."""
    rows = [json.loads(l) for l in input_jsonl.read_text(encoding="utf-8").splitlines() if l.strip()]
    if limit:
        rows = rows[:limit]
    audio_dir.mkdir(parents=True, exist_ok=True)
    out_manifest.parent.mkdir(parents=True, exist_ok=True)

    async def _run_all() -> list[dict[str, Any]]:
        sem = asyncio.Semaphore(concurrency)
        out: list[dict[str, Any]] = []

        async def _job(i: int, row: dict[str, Any]) -> None:
            uid = row["id"]
            wav_path = audio_dir / f"{uid}.wav"
            voice = EDGE_VOICES[i % len(EDGE_VOICES)]
            async with sem:
                try:
                    if not wav_path.exists():
                        dur = await _synth_edge_one(row["transcript"], voice, wav_path)
                    else:
                        import wave
                        with wave.open(str(wav_path), "rb") as wf:
                            dur = wf.getnframes() / float(wf.getframerate())
                    if 0.5 <= dur <= 28.0:
                        rel = wav_path.resolve().relative_to(out_manifest.resolve().parent) if wav_path.resolve().is_relative_to(out_manifest.resolve().parent) else wav_path.resolve()
                        out.append({"id": uid, "audio": str(rel), "text": row["transcript"], "voice": voice, "duration": round(dur, 3)})
                except Exception:
                    return

        await asyncio.gather(*(_job(i, r) for i, r in enumerate(rows)))
        return sorted(out, key=lambda x: x["id"])

    manifest_rows = asyncio.run(_run_all())
    with out_manifest.open("w", encoding="utf-8") as f:
        for r in manifest_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"Synthesized {len(manifest_rows)} edge-tts WAVs -> {out_manifest}")
    return out_manifest


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)

    p_s = sub.add_parser("slurp", help="Export real human SLURP voice assistant audio.")
    p_s.add_argument("--out-dir", type=Path, default=Path("data/audio"))
    p_s.add_argument("--split", choices=["train", "val", "test"], default="train")
    p_s.add_argument("--max-clips", type=int, default=2500)

    p_e = sub.add_parser("edge-tts", help="Synthesize 16 kHz mono WAVs via free multi-voice edge-tts.")
    p_e.add_argument("--input", type=Path, required=True)
    p_e.add_argument("--audio-dir", type=Path, required=True)
    p_e.add_argument("--out-manifest", type=Path, required=True)
    p_e.add_argument("--limit", type=int, default=None)

    a = p.parse_args()
    if a.cmd == "slurp":
        export_slurp_audio(a.out_dir, a.split, a.max_clips)
    else:
        synthesize_with_edge_tts(a.input, a.audio_dir, a.out_manifest, a.limit)


if __name__ == "__main__":
    main()
