"""Transcribe synthetic audio through TinyASR to create realistic ASR-noisy inputs for Stage B.

Training FunctionGemma-270M on *actual* TinyASR transcripts (with its real punctuation,
number formatting, and occasional recognition mistakes) dramatically improves end-to-end
STUD/STUA accuracy compared to training only on clean gold text.

Also provides a deterministic `--simulate` mode for quick text-only noise injection when
audio or the native TinyASR library is not yet built.
"""

from __future__ import annotations

import argparse
import json
import random
import re
from pathlib import Path
from typing import Any

HOMOPHONES = {
    "to": ["two", "too"],
    "for": ["four"],
    "four": ["for"],
    "two": ["to", "too"],
    "there": ["their"],
    "their": ["there"],
    "wait": ["weight"],
    "buy": ["by"],
    "hour": ["our"],
    "write": ["right"],
    "mail": ["male"],
    "meet": ["meat"],
    "won": ["one"],
    "one": ["won"],
    "eight": ["ate"],
}

NUM_WORDS = {
    "0": "zero", "1": "one", "2": "two", "3": "three", "4": "four",
    "5": "five", "6": "six", "7": "seven", "8": "eight", "9": "nine",
    "10": "ten", "12": "twelve", "15": "fifteen", "20": "twenty", "30": "thirty",
}


def simulate_asr_noise(text: str, rng: random.Random) -> str:
    """Inject realistic on-device ASR surface variations into a clean transcript."""
    out = text
    # Occasionally drop trailing punctuation or commas
    if rng.random() < 0.45:
        out = out.rstrip(".?!")
    if rng.random() < 0.35:
        out = out.replace(",", "")
    if rng.random() < 0.25:
        out = out.replace("—", " ").replace("-", " ")

    tokens = out.split()
    noisy: list[str] = []
    for tok in tokens:
        low = tok.lower().strip(".,?!")
        if rng.random() < 0.05 and low in HOMOPHONES:
            rep = rng.choice(HOMOPHONES[low])
            noisy.append(rep)
        elif rng.random() < 0.25 and tok in NUM_WORDS:
            noisy.append(NUM_WORDS[tok])
        elif rng.random() < 0.03 and len(tokens) > 6 and low in ("the", "a", "please", "uh", "um"):
            continue  # occasional function-word deletion
        else:
            noisy.append(tok)
    res = re.sub(r"\s+", " ", " ".join(noisy)).strip()
    if rng.random() < 0.30 and res:
        res = res[0].lower() + res[1:]
    return res or text


def noisify_dataset(
    text_jsonl: Path,
    out_jsonl: Path,
    audio_dir: Path | None = None,
    tinyasr_model: Path | None = None,
    silero_vad: Path | None = None,
    lib_path: Path | None = None,
    lang: str = "en",
    simulate: bool = False,
    seed: int = 42,
) -> int:
    rows = [json.loads(line) for line in text_jsonl.read_text(encoding="utf-8").splitlines() if line.strip()]
    rng = random.Random(seed)

    asr = None
    if not simulate and tinyasr_model and silero_vad:
        from stud.asr.runtime import TinyASR

        asr = TinyASR(model_path=tinyasr_model, vad_path=silero_vad, lib_path=lib_path)

    out_rows: list[dict[str, Any]] = []
    try:
        for row in rows:
            item = dict(row)
            wav_path = (audio_dir / f"{row['id']}.wav") if audio_dir else None
            if asr is not None and wav_path is not None and wav_path.exists():
                res = asr.transcribe_file(wav_path, lang=lang)
                item["asr_transcript"] = res["text"] or row["transcript"]
                item["asr_source"] = "tinyasr"
            else:
                item["asr_transcript"] = simulate_asr_noise(row["transcript"], rng)
                item["asr_source"] = "simulated"
            out_rows.append(item)
    finally:
        if asr is not None:
            asr.close()

    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with out_jsonl.open("w", encoding="utf-8") as f:
        for r in out_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    return len(out_rows)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--audio-dir", type=Path, default=None)
    p.add_argument("--model", type=Path, default=None, help="Path to uncompressed .tzf or .tzf.gz TinyASR model")
    p.add_argument("--vad", type=Path, default=None, help="Path to silero_vad.onnx or .onnx.gz")
    p.add_argument("--lib", type=Path, default=None, help="Path to libtinyasr.so")
    p.add_argument("--lang", default="en")
    p.add_argument("--simulate", action="store_true")
    p.add_argument("--seed", type=int, default=42)
    a = p.parse_args()

    n = noisify_dataset(
        text_jsonl=a.input,
        out_jsonl=a.output,
        audio_dir=a.audio_dir,
        tinyasr_model=a.model,
        silero_vad=a.vad,
        lib_path=a.lib,
        lang=a.lang,
        simulate=a.simulate,
        seed=a.seed,
    )
    print(f"Noisified {n} rows -> {a.output}")


if __name__ == "__main__":
    main()
