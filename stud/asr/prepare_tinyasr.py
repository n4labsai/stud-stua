"""Download TelegramMessenger/TinyASR training assets, prepare Lhotse cuts, and launch fine-tuning."""

from __future__ import annotations

import argparse
import json
import shlex
import subprocess
import sys
from pathlib import Path


def download_tinyasr_assets(work_dir: Path, pack: str = "en-ru-uk") -> Path:
    from huggingface_hub import snapshot_download

    target = work_dir / "tinyasr_hf"
    snapshot_download(
        repo_id="TelegramMessenger/TinyASR",
        local_dir=str(target),
        allow_patterns=[
            "train/*",
            "train/**/*",
            f"checkpoints/float32/{pack}/*",
            f"checkpoints/float32/{pack}/**/*",
            f"models/{pack}.tzf.gz",
            "models/silero_vad.onnx.gz",
            "checkpoints/manifest.json",
        ],
    )
    print(f"Downloaded TinyASR assets for `{pack}` -> {target}")
    return target


def prepare_cuts(
    tinyasr_dir: Path,
    train_jsonl: Path,
    val_jsonl: Path,
    cuts_dir: Path,
    replay_jsonl: Path | None = None,
    replay_weight: float = 0.50,
    lang: str = "en",
) -> tuple[Path, Path]:
    cuts_dir.mkdir(parents=True, exist_ok=True)
    prep = tinyasr_dir / "train" / "prepare_cuts.py"

    train_cuts = cuts_dir / "train_domain.jsonl.gz"
    val_cuts = cuts_dir / "valid.jsonl.gz"
    replay_cuts = cuts_dir / "train_replay.jsonl.gz"
    mix_json = cuts_dir / "mix.json"

    for p in (train_cuts, val_cuts, replay_cuts, mix_json):
        if p.exists():
            p.unlink()

    subprocess.run(
        [sys.executable, str(prep), "--input", str(train_jsonl), "--lang", lang, "--out-cuts", str(train_cuts)],
        check=True,
    )
    subprocess.run(
        [sys.executable, str(prep), "--input", str(val_jsonl), "--lang", lang, "--out-cuts", str(val_cuts)],
        check=True,
    )

    mix: dict[str, float]
    if replay_jsonl and replay_jsonl.exists():
        subprocess.run(
            [sys.executable, str(prep), "--input", str(replay_jsonl), "--lang", lang, "--out-cuts", str(replay_cuts)],
            check=True,
        )
        mix = {
            str(train_cuts.resolve()): round(1.0 - replay_weight, 4),
            str(replay_cuts.resolve()): round(replay_weight, 4),
        }
    else:
        mix = {str(train_cuts.resolve()): 1.0}
    mix_json.write_text(json.dumps(mix, indent=2) + "\n", encoding="utf-8")
    print(f"Prepared Lhotse cuts + mix -> {mix_json}")
    return mix_json, val_cuts


def build_finetune_command(
    tinyasr_dir: Path,
    exp_dir: Path,
    mix_json: Path,
    val_cuts: Path,
    pack: str = "en-ru-uk",
    langs: str = "en,ru,uk",
    recipe: str = "zipformer_tdt",
    icefall_root: Path | None = None,
    gpus: str = "0",
    start_step: int = 1000,
    end_step: int = 5000,
    cooldown: int = 1500,
    lr_scale: float = 0.25,
    max_duration: int = 600,
    save_every: int = 500,
    dry_run: bool = False,
) -> list[str]:
    ckpt_dir = tinyasr_dir / "checkpoints" / "float32" / pack
    init_ckpt = ckpt_dir / "model.safetensors"
    partial_init = False
    if not init_ckpt.exists():
        init_ckpt = ckpt_dir / "model.dequantized.safetensors"
        partial_init = True

    cmd = [
        sys.executable,
        str(tinyasr_dir / "train" / "run.py"),
        "--training-root", str(tinyasr_dir / "train" / "support"),
        "--config", str(tinyasr_dir / "train" / "recipes" / f"{recipe}.json"),
        "--exp-dir", str(exp_dir),
        "--init", str(init_ckpt),
        "--tok-dir", str(ckpt_dir / "tokenizer"),
        "--mix", str(mix_json),
        "--dev", str(val_cuts),
        "--langs", langs,
        "--gpus", gpus,
        "--start-step", str(start_step),
        "--end-step", str(end_step),
        "--cooldown", str(cooldown),
        "--lr-scale", str(lr_scale),
        "--max-duration", str(max_duration),
        "--save-every", str(save_every),
    ]
    if icefall_root:
        cmd.extend(["--icefall-root", str(icefall_root)])
    if partial_init:
        cmd.append("--partial-init")
    if dry_run:
        cmd.append("--dry-run")
    return cmd


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)

    p_dl = sub.add_parser("download", help="Download TinyASR training scripts and float32 checkpoint.")
    p_dl.add_argument("--work-dir", type=Path, default=Path("work"))
    p_dl.add_argument("--pack", default="en-ru-uk")

    p_cut = sub.add_parser("cuts", help="Convert JSONL manifests into Lhotse cuts + mix.json.")
    p_cut.add_argument("--tinyasr-dir", type=Path, default=Path("work/tinyasr_hf"))
    p_cut.add_argument("--train-jsonl", type=Path, required=True)
    p_cut.add_argument("--val-jsonl", type=Path, required=True)
    p_cut.add_argument("--replay-jsonl", type=Path, default=None)
    p_cut.add_argument("--replay-weight", type=float, default=0.50)
    p_cut.add_argument("--cuts-dir", type=Path, default=Path("work/cuts"))
    p_cut.add_argument("--lang", default="en")

    p_ft = sub.add_parser("finetune", help="Run (or --dry-run) Zipformer/Zapformer fine-tuning.")
    p_ft.add_argument("--tinyasr-dir", type=Path, default=Path("work/tinyasr_hf"))
    p_ft.add_argument("--exp-dir", type=Path, default=Path("work/exp/asr_float"))
    p_ft.add_argument("--mix-json", type=Path, default=Path("work/cuts/mix.json"))
    p_ft.add_argument("--val-cuts", type=Path, default=Path("work/cuts/valid.jsonl.gz"))
    p_ft.add_argument("--pack", default="en-ru-uk")
    p_ft.add_argument("--langs", default="en,ru,uk")
    p_ft.add_argument("--recipe", default="zipformer_tdt")
    p_ft.add_argument("--icefall-root", type=Path, default=None)
    p_ft.add_argument("--gpus", default="0")
    p_ft.add_argument("--start-step", type=int, default=1000)
    p_ft.add_argument("--end-step", type=int, default=5000)
    p_ft.add_argument("--cooldown", type=int, default=1500)
    p_ft.add_argument("--lr-scale", type=float, default=0.25)
    p_ft.add_argument("--max-duration", type=int, default=600)
    p_ft.add_argument("--save-every", type=int, default=500)
    p_ft.add_argument("--dry-run", action="store_true")

    a = p.parse_args()
    if a.cmd == "download":
        download_tinyasr_assets(a.work_dir, a.pack)
    elif a.cmd == "cuts":
        prepare_cuts(a.tinyasr_dir, a.train_jsonl, a.val_jsonl, a.cuts_dir, a.replay_jsonl, a.replay_weight, a.lang)
    else:
        cmd = build_finetune_command(
            tinyasr_dir=a.tinyasr_dir,
            exp_dir=a.exp_dir,
            mix_json=a.mix_json,
            val_cuts=a.val_cuts,
            pack=a.pack,
            langs=a.langs,
            recipe=a.recipe,
            icefall_root=a.icefall_root,
            gpus=a.gpus,
            start_step=a.start_step,
            end_step=a.end_step,
            cooldown=a.cooldown,
            lr_scale=a.lr_scale,
            max_duration=a.max_duration,
            save_every=a.save_every,
            dry_run=a.dry_run,
        )
        print("Running:", shlex.join(cmd))
        subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()
