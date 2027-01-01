"""End-to-end offline smoke tests for datagen, audio synthesis, SFT dataset, metrics, and notebooks."""

from __future__ import annotations

import ast
import json
from pathlib import Path

from stud.datagen.asr_noisify import noisify_dataset
from stud.datagen.gen_audio import run_audio_generation
from stud.datagen.gen_text import generate_seed_dataset, split_dataset, write_jsonl
from stud.datagen.mix_public import write_mix_json
from stud.eval.evaluate import format_markdown_report
from stud.eval.metrics import compute_wer_cer, score_stud, score_stua
from stud.nlu.dataset import convert_file
from stud.registry import Registry

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_full_offline_pipeline_smoke(tmp_path: Path) -> None:
    reg = Registry.from_dir(REPO_ROOT / "registry")
    rows = generate_seed_dataset(reg)
    assert len(rows) == 24

    train, val, test = split_dataset(rows, val_ratio=0.15, test_ratio=0.15, seed=42)
    assert len(train) + len(val) + len(test) == 24
    assert len(train) >= 12 and len(test) >= 3

    text_dir = tmp_path / "text"
    write_jsonl(text_dir / "train.jsonl", train)
    write_jsonl(text_dir / "val.jsonl", val)
    write_jsonl(text_dir / "test.jsonl", test)

    # Dummy 16 kHz mono WAV generation (mirrors Gemini TTS output contract)
    n_wav = run_audio_generation(
        input_jsonl=text_dir / "train.jsonl",
        audio_dir=tmp_path / "audio/train",
        out_manifest=tmp_path / "audio/train_asr.jsonl",
        dummy=True,
    )
    assert n_wav == len(train)

    # Mix JSON creation
    fake_cuts = tmp_path / "cuts/train.jsonl.gz"
    fake_cuts.parent.mkdir(parents=True)
    fake_cuts.write_bytes(b"")
    write_mix_json(fake_cuts, tmp_path / "cuts/mix.json")
    mix = json.loads((tmp_path / "cuts/mix.json").read_text())
    assert sum(mix.values()) == 1.0

    # ASR noisification (simulated)
    noisy_dir = tmp_path / "text_asr"
    for split in ("train", "val", "test"):
        n = noisify_dataset(text_dir / f"{split}.jsonl", noisy_dir / f"{split}.jsonl", simulate=True)
        assert n > 0

    # SFT dataset conversion (2 examples per utterance: STUD + STUA)
    sft_dir = tmp_path / "sft"
    n_sft = convert_file(noisy_dir / "train.jsonl", sft_dir / "sft_train.jsonl", reg)
    assert n_sft == 2 * len(train)
    sample = json.loads((sft_dir / "sft_train.jsonl").read_text().splitlines()[0])
    assert sample["mode"] in ("stud", "stua")
    assert len(sample["messages"]) == 2
    assert len(sample["tools"]) >= 4


def test_metrics_and_report() -> None:
    wer = compute_wer_cer(["Remind me to call Mom tomorrow."], ["remind me to call mom tomorrow"])
    assert wer["wer"] == 0.0 and wer["cer"] == 0.0

    wer2 = compute_wer_cer(["set a five minute timer"], ["set a 5 minute timer"])
    assert 0.0 < wer2["wer"] <= 0.25

    golds_stud = [
        [{"type": "expense", "data": {"amount": 42, "currency": "USD", "merchant": "Chipotle"}}],
        [],
    ]
    preds_stud = [
        [{"type": "expense", "data": {"amount": 42.0, "currency": "usd", "merchant": "chipotle"}}],
        [],
    ]
    s_stud = score_stud(golds_stud, preds_stud)
    assert s_stud["exact_match"] == 1.0
    assert s_stud["field_f1"] == 1.0
    assert s_stud["no_data_specificity"] == 1.0

    golds_stua = [[{"name": "set_timer", "arguments": {"duration_seconds": 600, "label": "tea"}}], []]
    preds_stua = [[{"name": "set_timer", "arguments": {"duration_seconds": 600}}], []]
    s_stua = score_stua(golds_stua, preds_stua)
    assert s_stua["tool_name_acc"] == 1.0
    assert s_stua["exact_match"] == 0.5
    assert 0.5 < s_stua["arg_f1"] < 1.0

    md = format_markdown_report(
        {
            "asr": {"baseline": {**wer, "realtime_x": 40.0}},
            "nlu": {"clean": {"stud": s_stud, "stua": s_stua}},
        }
    )
    assert "TinyASR" in md and "FunctionGemma-270M" in md


def test_notebooks_are_valid_json_and_python() -> None:
    nb_dir = REPO_ROOT / "notebooks"
    nbs = sorted(nb_dir.glob("*.ipynb"))
    assert len(nbs) == 4
    for nb_path in nbs:
        nb = json.loads(nb_path.read_text(encoding="utf-8"))
        assert nb["nbformat"] == 4
        assert len(nb["cells"]) >= 4
        for cell in nb["cells"]:
            if cell["cell_type"] == "code":
                # Replace Colab `!shell` magic commands (including `\` continuations) while keeping indentation
                py_lines = []
                in_shell_cont = False
                for line in cell["source"]:
                    stripped = line.lstrip()
                    if in_shell_cont:
                        in_shell_cont = line.rstrip().endswith("\\")
                        continue
                    if stripped.startswith("!"):
                        indent = line[: len(line) - len(stripped)]
                        py_lines.append(f"{indent}pass\n")
                        in_shell_cont = line.rstrip().endswith("\\")
                    else:
                        py_lines.append(line)
                ast.parse("".join(py_lines), filename=nb_path.name)


def test_programmatic_generator_produces_valid_diverse_rows() -> None:
    from stud.datagen.gen_programmatic import generate_programmatic_dataset

    reg = Registry.from_dir(REPO_ROOT / "registry")
    rows = generate_programmatic_dataset(reg, count=200, seed=7)
    assert len(rows) == 200
    groups = {r["scenario_group"] for r in rows}
    assert "no_action_chitchat" in groups
    assert "multi_intent" in groups
    assert "self_correction" in groups
    assert any(g.startswith("custom_") for g in groups)

