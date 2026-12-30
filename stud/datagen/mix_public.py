"""Stream public English speech replay (LibriSpeech / FLEURS) and build TinyASR mix.json.

General-domain speech replay prevents TinyASR from forgetting general English vocabulary
while adapting to personal-assistant commands, dates, numbers, and entity names.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from stud.datagen.gen_audio import resample_linear, write_wav_16k


def export_public_replay(
    out_dir: Path,
    dataset_name: str = "openslr/librispeech_asr",
    config_name: str = "clean",
    split: str = "train.100",
    max_hours: float = 10.0,
    max_clips: int | None = None,
    sample_rate: int = 16000,
) -> Path:
    from datasets import load_dataset

    audio_dir = out_dir / "wav"
    audio_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = out_dir / "replay.jsonl"

    ds = load_dataset(dataset_name, config_name, split=split, streaming=True)
    total_sec = 0.0
    max_sec = max_hours * 3600.0
    rows = []

    for idx, ex in enumerate(ds):
        if total_sec >= max_sec or (max_clips is not None and len(rows) >= max_clips):
            break
        text = (ex.get("text") or ex.get("transcription") or ex.get("raw_transcription") or "").strip()
        if not text:
            continue
        # LibriSpeech transcripts are ALL CAPS without punctuation; title/sentence case gently
        if text.isupper():
            text = text.capitalize() + "."
        audio_obj = ex["audio"]
        arr = np.asarray(audio_obj["array"], dtype=np.float32)
        sr = int(audio_obj["sampling_rate"])
        if arr.ndim > 1:
            arr = arr.mean(axis=-1)
        if sr != sample_rate:
            arr = resample_linear(arr, sr, sample_rate)
        dur = len(arr) / float(sample_rate)
        if dur < 0.8 or dur > 28.0:
            continue
        cid = f"replay_{idx:07d}"
        wav_path = audio_dir / f"{cid}.wav"
        write_wav_16k(wav_path, arr, sample_rate)
        rows.append({"id": cid, "audio": f"wav/{cid}.wav", "text": text})
        total_sec += dur

    with manifest_path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"Exported {len(rows)} replay clips ({total_sec/3600:.2f} h) -> {manifest_path}")
    return manifest_path


def write_mix_json(
    domain_cuts: Path,
    out_mix: Path,
    replay_cuts: Path | None = None,
    replay_weight: float = 0.50,
) -> None:
    out_mix.parent.mkdir(parents=True, exist_ok=True)
    if replay_cuts and replay_cuts.exists():
        domain_w = round(1.0 - replay_weight, 4)
        mix = {
            str(domain_cuts.resolve()): domain_w,
            str(replay_cuts.resolve()): round(replay_weight, 4),
        }
    else:
        mix = {str(domain_cuts.resolve()): 1.0}
    out_mix.write_text(json.dumps(mix, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote TinyASR mix -> {out_mix}: {mix}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)

    p_exp = sub.add_parser("export", help="Download a slice of public English speech.")
    p_exp.add_argument("--out-dir", type=Path, default=Path("data/replay"))
    p_exp.add_argument("--dataset", default="openslr/librispeech_asr")
    p_exp.add_argument("--config", default="clean")
    p_exp.add_argument("--split", default="train.100")
    p_exp.add_argument("--max-hours", type=float, default=10.0)
    p_exp.add_argument("--max-clips", type=int, default=None)

    p_mix = sub.add_parser("mix", help="Write a TinyASR Lhotse mixture JSON.")
    p_mix.add_argument("--domain-cuts", type=Path, required=True)
    p_mix.add_argument("--replay-cuts", type=Path, default=None)
    p_mix.add_argument("--replay-weight", type=float, default=0.50)
    p_mix.add_argument("--out-mix", type=Path, required=True)

    a = p.parse_args()
    if a.cmd == "export":
        export_public_replay(
            out_dir=a.out_dir,
            dataset_name=a.dataset,
            config_name=a.config,
            split=a.split,
            max_hours=a.max_hours,
            max_clips=a.max_clips,
        )
    else:
        write_mix_json(a.domain_cuts, a.out_mix, a.replay_cuts, a.replay_weight)


if __name__ == "__main__":
    main()
