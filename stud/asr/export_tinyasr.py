"""Average cooldown checkpoints, run INT4 QAT, and export a TinyASR Zipformer `.tzf.gz` model."""

from __future__ import annotations

import argparse
import gzip
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path


def find_last_k_checkpoints(exp_dir: Path, k: int = 4) -> list[tuple[int, Path]]:
    found: list[tuple[int, Path]] = []
    for p in exp_dir.glob("checkpoint-*.pt"):
        m = re.match(r"checkpoint-(\d+)\.pt$", p.name)
        if m:
            found.append((int(m.group(1)), p))
    found.sort(key=lambda x: x[0])
    if not found:
        raise FileNotFoundError(f"No checkpoint-*.pt files found in {exp_dir}")
    return found[-k:]


def average_checkpoints(tinyasr_dir: Path, ckpts: list[tuple[int, Path]], out_pt: Path) -> int:
    last_step = ckpts[-1][0]
    cmd = [
        sys.executable,
        str(tinyasr_dir / "train" / "checkpoint.py"),
        *[str(p) for _, p in ckpts],
        "--output", str(out_pt),
        "--step", str(last_step),
    ]
    subprocess.run(cmd, check=True)
    return last_step


def run_qat_and_export_zipformer(
    tinyasr_dir: Path,
    float_exp_dir: Path,
    qat_exp_dir: Path,
    mix_json: Path,
    val_cuts: Path,
    out_tzf_gz: Path,
    pack: str = "en-ru-uk",
    langs: str = "en,ru,uk",
    recipe: str = "zipformer_tdt",
    icefall_root: Path | None = None,
    gpus: str = "0",
    soup_last_k: int = 4,
    qat_steps: int = 1200,
    qat_lr_scale: float = 0.105,
    max_duration: int = 600,
    quant_scheme: str = "all=4g64,join=8,dec=8,embed=8",
    skip_qat: bool = False,
) -> Path:
    tok_dir = tinyasr_dir / "checkpoints" / "float32" / pack / "tokenizer"
    ckpts = find_last_k_checkpoints(float_exp_dir, soup_last_k)
    soup_pt = float_exp_dir / "avg_float_soup.pt"
    last_step = average_checkpoints(tinyasr_dir, ckpts, soup_pt)
    print(f"Averaged {len(ckpts)} float checkpoints (up to step {last_step}) -> {soup_pt}")

    export_ckpt = soup_pt
    if not skip_qat:
        end_step = last_step + qat_steps
        cmd = [
            sys.executable,
            str(tinyasr_dir / "train" / "run.py"),
            "--training-root", str(tinyasr_dir / "train" / "support"),
            "--config", str(tinyasr_dir / "train" / "recipes" / f"{recipe}.json"),
            "--exp-dir", str(qat_exp_dir),
            "--init", str(soup_pt),
            "--tok-dir", str(tok_dir),
            "--mix", str(mix_json),
            "--dev", str(val_cuts),
            "--langs", langs,
            "--gpus", gpus,
            "--start-step", str(last_step),
            "--end-step", str(end_step),
            "--cooldown", str(qat_steps),
            "--lr-scale", str(qat_lr_scale),
            "--max-duration", str(max_duration),
            "--save-every", str(max(200, qat_steps // 4)),
            "--qat",
        ]
        if icefall_root:
            cmd.extend(["--icefall-root", str(icefall_root)])
        subprocess.run(cmd, check=True)
        qat_ckpts = find_last_k_checkpoints(qat_exp_dir, min(3, soup_last_k))
        export_ckpt = qat_exp_dir / "avg_qat_soup.pt"
        average_checkpoints(tinyasr_dir, qat_ckpts, export_ckpt)

    out_tzf_gz.parent.mkdir(parents=True, exist_ok=True)
    raw_tzf = out_tzf_gz.with_suffix("") if out_tzf_gz.name.endswith(".gz") else out_tzf_gz
    env = os.environ.copy()
    env["V5_LANGS"] = langs
    env["V5_TOK_DIR"] = str(tok_dir)

    if recipe == "zipformer_tdt":
        export_cmd = [
            sys.executable,
            str(tinyasr_dir / "train" / "support" / "export_tzf2.py"),
            str(export_ckpt),
            str(tok_dir),
            str(raw_tzf),
            quant_scheme,
        ]
    else:
        export_cmd = [
            sys.executable,
            str(tinyasr_dir / "train" / "export_tzf_zapformer.py"),
            str(export_ckpt),
            str(tok_dir),
            str(raw_tzf),
            "--int4", "1",
            "--int8", "0",
        ]
    subprocess.run(export_cmd, env=env, check=True)

    # Deterministic gzip -9 compression
    with raw_tzf.open("rb") as f_in, gzip.GzipFile(filename="", mode="wb", fileobj=out_tzf_gz.open("wb"), compresslevel=9, mtime=0) as f_out:
        shutil.copyfileobj(f_in, f_out)
    size_mb = out_tzf_gz.stat().st_size / (1024 * 1024)
    print(f"Exported quantized TinyASR runtime model -> {out_tzf_gz} ({size_mb:.2f} MiB)")
    return out_tzf_gz


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tinyasr-dir", type=Path, default=Path("work/tinyasr_hf"))
    p.add_argument("--float-exp-dir", type=Path, default=Path("work/exp/asr_float"))
    p.add_argument("--qat-exp-dir", type=Path, default=Path("work/exp/asr_qat"))
    p.add_argument("--mix-json", type=Path, default=Path("work/cuts/mix.json"))
    p.add_argument("--val-cuts", type=Path, default=Path("work/cuts/valid.jsonl.gz"))
    p.add_argument("--out-tzf-gz", type=Path, default=Path("outputs/asr/stud-stua-en.tzf.gz"))
    p.add_argument("--pack", default="en-ru-uk")
    p.add_argument("--langs", default="en,ru,uk")
    p.add_argument("--recipe", default="zipformer_tdt")
    p.add_argument("--icefall-root", type=Path, default=None)
    p.add_argument("--gpus", default="0")
    p.add_argument("--soup-last-k", type=int, default=4)
    p.add_argument("--qat-steps", type=int, default=1200)
    p.add_argument("--qat-lr-scale", type=float, default=0.105)
    p.add_argument("--max-duration", type=int, default=600)
    p.add_argument("--skip-qat", action="store_true")
    a = p.parse_args()

    run_qat_and_export_zipformer(
        tinyasr_dir=a.tinyasr_dir,
        float_exp_dir=a.float_exp_dir,
        qat_exp_dir=a.qat_exp_dir,
        mix_json=a.mix_json,
        val_cuts=a.val_cuts,
        out_tzf_gz=a.out_tzf_gz,
        pack=a.pack,
        langs=a.langs,
        recipe=a.recipe,
        icefall_root=a.icefall_root,
        gpus=a.gpus,
        soup_last_k=a.soup_last_k,
        qat_steps=a.qat_steps,
        qat_lr_scale=a.qat_lr_scale,
        max_duration=a.max_duration,
        skip_qat=a.skip_qat,
    )


if __name__ == "__main__":
    main()
