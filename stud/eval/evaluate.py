"""End-to-end evaluator for TinyASR (STT) and FunctionGemma-270M (STUD + STUA)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from stud.eval.metrics import compute_wer_cer, score_stud, score_stua
from stud.registry import Registry


def evaluate_asr(
    rows: list[dict[str, Any]],
    audio_dir: Path,
    model_path: Path,
    vad_path: Path,
    lib_path: Path | None = None,
    lang: str = "en",
) -> tuple[dict[str, Any], dict[str, str]]:
    from stud.asr.runtime import TinyASR

    refs, hyps, rtfs = [], [], []
    transcripts_by_id: dict[str, str] = {}
    with TinyASR(model_path=model_path, vad_path=vad_path, lib_path=lib_path) as asr:
        for row in rows:
            wav = audio_dir / f"{row['id']}.wav"
            if not wav.exists():
                continue
            res = asr.transcribe_file(wav, lang=lang)
            refs.append(row["transcript"])
            hyps.append(res["text"])
            rtfs.append(res["rtf"])
            transcripts_by_id[row["id"]] = res["text"]
    metrics = compute_wer_cer(refs, hyps)
    metrics["mean_rtf"] = round(sum(rtfs) / max(1, len(rtfs)), 5)
    metrics["realtime_x"] = round(1.0 / metrics["mean_rtf"], 1) if metrics["mean_rtf"] > 0 else 0.0
    return metrics, transcripts_by_id


def evaluate_nlu(
    rows: list[dict[str, Any]],
    registry: Registry,
    model_path: str | Path,
    transcript_overrides: dict[str, str] | None = None,
) -> dict[str, Any]:
    from stud.nlu.infer import StudStuaModel

    engine = StudStuaModel(model_path)
    gold_stud, pred_stud, stud_valid, stud_lat = [], [], [], []
    gold_stua, pred_stua, stua_valid, stua_lat = [], [], [], []

    for row in rows:
        text = (
            transcript_overrides.get(row["id"], row["transcript"])
            if transcript_overrides is not None
            else row["transcript"]
        )
        ref = row["reference_time"]
        c_schemas = row.get("custom_schemas")
        c_tools = row.get("custom_tools")

        r_stud = engine.predict_stud(text, registry, ref, custom_schemas=c_schemas)
        gold_stud.append(row.get("stud_records", []))
        pred_stud.append(r_stud["records"])
        stud_valid.append(1 if r_stud["valid"] else 0)
        stud_lat.append(r_stud["elapsed_sec"])

        r_stua = engine.predict_stua(text, registry, ref, custom_tools=c_tools)
        gold_stua.append(row.get("stua_actions", []))
        pred_stua.append(r_stua["actions"])
        stua_valid.append(1 if r_stua["valid"] else 0)
        stua_lat.append(r_stua["elapsed_sec"])

    s_stud = score_stud(gold_stud, pred_stud)
    s_stud["schema_valid_rate"] = round(sum(stud_valid) / max(1, len(stud_valid)), 4)
    s_stud["mean_latency_sec"] = round(sum(stud_lat) / max(1, len(stud_lat)), 4)

    s_stua = score_stua(gold_stua, pred_stua)
    s_stua["schema_valid_rate"] = round(sum(stua_valid) / max(1, len(stua_valid)), 4)
    s_stua["mean_latency_sec"] = round(sum(stua_lat) / max(1, len(stua_lat)), 4)
    return {"stud": s_stud, "stua": s_stua}


def format_markdown_report(report: dict[str, Any]) -> str:
    lines = ["# STUD / STUA Evaluation Report", ""]
    if "asr" in report:
        lines.append("## Stage A — TinyASR (STT)")
        lines.append("| Model | WER | CER | Speed (x realtime) | Samples |")
        lines.append("|---|---:|---:|---:|---:|")
        for label, m in report["asr"].items():
            lines.append(f"| {label} | {m['wer']*100:.2f}% | {m['cer']*100:.2f}% | {m.get('realtime_x', 0):.1f}x | {m['samples']} |")
        lines.append("")
    if "nlu" in report:
        lines.append("## Stage B — FunctionGemma-270M (STUD & STUA)")
        lines.append("| Run | STUD Exact | STUD Field-F1 | STUA Exact | STUA Tool Acc | STUA Arg-F1 | No-Action Spec |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|")
        for label, m in report["nlu"].items():
            sd, sa = m["stud"], m["stua"]
            lines.append(
                f"| {label} | {sd['exact_match']*100:.1f}% | {sd['field_f1']*100:.1f}% | "
                f"{sa['exact_match']*100:.1f}% | {sa['tool_name_acc']*100:.1f}% | "
                f"{sa['arg_f1']*100:.1f}% | {sa['no_action_specificity']*100:.1f}% |"
            )
        lines.append("")
    return "\n".join(lines)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--test-jsonl", type=Path, required=True)
    p.add_argument("--registry", type=Path, default=Path("registry"))
    p.add_argument("--audio-dir", type=Path, default=None)
    p.add_argument("--asr-baseline", type=Path, default=None)
    p.add_argument("--asr-finetuned", type=Path, default=None)
    p.add_argument("--vad", type=Path, default=None)
    p.add_argument("--lib", type=Path, default=None)
    p.add_argument("--nlu-model", default=None)
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--out-dir", type=Path, default=Path("outputs/eval"))
    a = p.parse_args()

    rows = [json.loads(l) for l in a.test_jsonl.read_text(encoding="utf-8").splitlines() if l.strip()]
    if a.limit:
        rows = rows[: a.limit]
    reg = Registry.from_dir(a.registry)

    report: dict[str, Any] = {}
    ft_transcripts: dict[str, str] | None = None

    if a.audio_dir and a.vad:
        report["asr"] = {}
        if a.asr_baseline and a.asr_baseline.exists():
            m, _ = evaluate_asr(rows, a.audio_dir, a.asr_baseline, a.vad, a.lib)
            report["asr"]["TinyASR baseline (en-ru-uk)"] = m
        if a.asr_finetuned and a.asr_finetuned.exists():
            m, ft_transcripts = evaluate_asr(rows, a.audio_dir, a.asr_finetuned, a.vad, a.lib)
            report["asr"]["TinyASR fine-tuned (STUD/STUA)"] = m

    if a.nlu_model:
        report["nlu"] = {}
        report["nlu"]["Clean text -> NLU"] = evaluate_nlu(rows, reg, a.nlu_model)
        if ft_transcripts:
            report["nlu"]["End-to-end Audio -> TinyASR -> NLU"] = evaluate_nlu(
                rows, reg, a.nlu_model, transcript_overrides=ft_transcripts
            )

    a.out_dir.mkdir(parents=True, exist_ok=True)
    (a.out_dir / "eval_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    md = format_markdown_report(report)
    (a.out_dir / "eval_report.md").write_text(md, encoding="utf-8")
    print(md)


if __name__ == "__main__":
    main()
