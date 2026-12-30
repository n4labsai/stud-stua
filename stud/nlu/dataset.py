"""Build FunctionGemma prompt-completion SFT datasets for unified STUD + STUA training.

Each utterance row yields both:
- a `mode="stud"` example (extract typed JSON records via `extract_*` calls)
- a `mode="stua"` example (emit executable tool calls)

To ensure generalization to user-defined schemas/tools, tool declarations are shuffled
and randomly subsetted (while always retaining required target tools/schemas and any
custom domain declarations attached to the row).
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any

from stud.registry import (
    STUD_PREFIX,
    Registry,
    build_developer_message,
    format_stud_records,
    format_stua_actions,
    schema_to_function_decl,
    tool_to_function_decl,
)


def _select_and_shuffle_decls(
    all_decls: list[dict[str, Any]],
    required_names: set[str],
    extra_decls: list[dict[str, Any]],
    rng: random.Random,
    subset_prob: float = 0.45,
) -> list[dict[str, Any]]:
    by_name: dict[str, dict[str, Any]] = {}
    for d in all_decls:
        by_name[d["function"]["name"]] = d
    for d in extra_decls:
        by_name[d["function"]["name"]] = d

    must_keep = [by_name[n] for n in required_names if n in by_name]
    for d in extra_decls:
        if d["function"]["name"] not in required_names:
            must_keep.append(d)

    must_names = {d["function"]["name"] for d in must_keep}
    distractors = [d for name, d in by_name.items() if name not in must_names]
    rng.shuffle(distractors)

    if rng.random() < subset_prob and len(distractors) > 4:
        k = rng.randint(4, len(distractors))
        distractors = distractors[:k]

    chosen = must_keep + distractors
    rng.shuffle(chosen)
    return chosen


def build_sft_examples(
    rows: list[dict[str, Any]],
    registry: Registry,
    asr_noisy_ratio: float = 0.70,
    shuffle_tools: bool = True,
    seed: int = 42,
) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    all_stud_decls = registry.stud_tool_declarations()
    all_stua_decls = registry.stua_tool_declarations()

    examples: list[dict[str, Any]] = []
    for row in rows:
        use_asr = bool(row.get("asr_transcript")) and (rng.random() < asr_noisy_ratio)
        utterance = row["asr_transcript"] if use_asr else row["transcript"]
        ref_time = row["reference_time"]

        extra_stud = [schema_to_function_decl(s) for s in row.get("custom_schemas", [])]
        extra_stua = [tool_to_function_decl(t) for t in row.get("custom_tools", [])]

        # 1. STUD example
        stud_recs = row.get("stud_records", [])
        stud_req = {
            r["type"] if r["type"].startswith(STUD_PREFIX) else f"{STUD_PREFIX}{r['type']}"
            for r in stud_recs
        }
        stud_tools = (
            _select_and_shuffle_decls(all_stud_decls, stud_req, extra_stud, rng)
            if shuffle_tools
            else (all_stud_decls + extra_stud)
        )
        examples.append(
            {
                "id": f"{row['id']}__stud",
                "utterance_id": row["id"],
                "mode": "stud",
                "input_source": "asr" if use_asr else "clean",
                "reference_time": ref_time,
                "messages": [
                    {"role": "developer", "content": build_developer_message("stud", ref_time)},
                    {"role": "user", "content": utterance},
                ],
                "tools": stud_tools,
                "target": format_stud_records(stud_recs),
                "gold_stud": stud_recs,
            }
        )

        # 2. STUA example
        stua_acts = row.get("stua_actions", [])
        stua_req = {a["name"] for a in stua_acts}
        stua_tools = (
            _select_and_shuffle_decls(all_stua_decls, stua_req, extra_stua, rng)
            if shuffle_tools
            else (all_stua_decls + extra_stua)
        )
        examples.append(
            {
                "id": f"{row['id']}__stua",
                "utterance_id": row["id"],
                "mode": "stua",
                "input_source": "asr" if use_asr else "clean",
                "reference_time": ref_time,
                "messages": [
                    {"role": "developer", "content": build_developer_message("stua", ref_time)},
                    {"role": "user", "content": utterance},
                ],
                "tools": stua_tools,
                "target": format_stua_actions(stua_acts),
                "gold_stua": stua_acts,
            }
        )

    rng.shuffle(examples)
    return examples


def convert_file(
    input_jsonl: Path,
    output_jsonl: Path,
    registry: Registry,
    asr_noisy_ratio: float = 0.70,
    shuffle_tools: bool = True,
    seed: int = 42,
) -> int:
    rows = [json.loads(line) for line in input_jsonl.read_text(encoding="utf-8").splitlines() if line.strip()]
    examples = build_sft_examples(
        rows=rows,
        registry=registry,
        asr_noisy_ratio=asr_noisy_ratio,
        shuffle_tools=shuffle_tools,
        seed=seed,
    )
    output_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with output_jsonl.open("w", encoding="utf-8") as f:
        for ex in examples:
            f.write(json.dumps(ex, ensure_ascii=False) + "\n")
    return len(examples)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--registry", type=Path, default=Path("registry"))
    p.add_argument("--in-dir", type=Path, required=True, help="Directory containing train/val/test JSONL files")
    p.add_argument("--out-dir", type=Path, default=Path("data/sft"))
    p.add_argument("--asr-noisy-ratio", type=float, default=0.70)
    p.add_argument("--seed", type=int, default=42)
    a = p.parse_args()

    reg = Registry.from_dir(a.registry)
    for split, shuffle in (("train", True), ("val", False), ("test", False)):
        src = a.in_dir / f"{split}.jsonl"
        if not src.exists():
            continue
        ratio = a.asr_noisy_ratio if split == "train" else 1.0
        n = convert_file(src, a.out_dir / f"sft_{split}.jsonl", reg, asr_noisy_ratio=ratio, shuffle_tools=shuffle, seed=a.seed)
        print(f"Built {n} SFT examples -> {a.out_dir / f'sft_{split}.jsonl'}")


if __name__ == "__main__":
    main()
