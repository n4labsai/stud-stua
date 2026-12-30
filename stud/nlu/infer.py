"""Inference engine for STUD (Speech to Useful Data) & STUA (Speech to Useful Actions)."""

from __future__ import annotations

import argparse
import json
import time
from datetime import datetime
from pathlib import Path
from typing import Any

from stud.registry import (
    Registry,
    build_developer_message,
    calls_to_stud_records,
    parse_function_calls,
    validate_against_parameters,
    validate_stud_record,
    validate_stua_action,
)


class StudStuaModel:
    """Runs a FunctionGemma-270M checkpoint in STUD or STUA mode."""

    def __init__(self, model_path: str | Path, device: str | None = None) -> None:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.tokenizer = AutoTokenizer.from_pretrained(str(model_path))
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = device
        dtype = torch.bfloat16 if (device == "cuda" and torch.cuda.is_bf16_supported()) else torch.float32
        self.model = AutoModelForCausalLM.from_pretrained(
            str(model_path),
            torch_dtype=dtype,
            attn_implementation="eager",
        ).to(device)
        self.model.eval()

    def generate_raw(
        self,
        transcript: str,
        mode: str,
        tools: list[dict[str, Any]],
        reference_time: str | datetime | None = None,
        max_new_tokens: int = 256,
    ) -> tuple[str, float]:
        import torch

        ref = reference_time or datetime.now().strftime("%Y-%m-%dT%H:%M:%S")
        messages = [
            {"role": "developer", "content": build_developer_message(mode, ref)},
            {"role": "user", "content": transcript},
        ]
        prompt = self.tokenizer.apply_chat_template(
            messages,
            tools=tools,
            tokenize=False,
            add_generation_prompt=True,
        )
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.device)
        t0 = time.perf_counter()
        with torch.no_grad():
            out_ids = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=self.tokenizer.eos_token_id,
            )
        elapsed = time.perf_counter() - t0
        gen_ids = out_ids[0][inputs["input_ids"].shape[-1] :]
        # Keep special tokens so <start_function_call> and <escape> parse deterministically
        raw_text = self.tokenizer.decode(gen_ids, skip_special_tokens=False)
        for stop in ("<end_of_turn>", "<eos>"):
            if stop in raw_text:
                raw_text = raw_text.split(stop, 1)[0]
        return raw_text.strip(), elapsed

    def predict_stud(
        self,
        transcript: str,
        registry: Registry,
        reference_time: str | datetime | None = None,
        custom_schemas: list[dict[str, Any]] | None = None,
        max_new_tokens: int = 256,
    ) -> dict[str, Any]:
        decls = registry.stud_tool_declarations(extra_schemas=custom_schemas)
        raw, elapsed = self.generate_raw(transcript, "stud", decls, reference_time, max_new_tokens)
        calls = parse_function_calls(raw)
        records = calls_to_stud_records(calls)
        custom_map = {s["name"]: s for s in (custom_schemas or [])}
        errors: list[list[str]] = []
        for r in records:
            if r["type"] in custom_map:
                errors.append(validate_against_parameters(r["data"], custom_map[r["type"]]["parameters"]))
            else:
                errors.append(validate_stud_record(r, registry))
        return {
            "mode": "stud",
            "records": records,
            "valid": all(len(e) == 0 for e in errors),
            "validation_errors": errors,
            "raw_output": raw,
            "elapsed_sec": round(elapsed, 4),
        }

    def predict_stua(
        self,
        transcript: str,
        registry: Registry,
        reference_time: str | datetime | None = None,
        custom_tools: list[dict[str, Any]] | None = None,
        max_new_tokens: int = 256,
    ) -> dict[str, Any]:
        decls = registry.stua_tool_declarations(extra_tools=custom_tools)
        raw, elapsed = self.generate_raw(transcript, "stua", decls, reference_time, max_new_tokens)
        actions = parse_function_calls(raw)
        custom_map = {t["name"]: t for t in (custom_tools or [])}
        errors: list[list[str]] = []
        for act in actions:
            if act["name"] in custom_map:
                errors.append(validate_against_parameters(act["arguments"], custom_map[act["name"]]["parameters"]))
            else:
                errors.append(validate_stua_action(act, registry))
        return {
            "mode": "stua",
            "actions": actions,
            "valid": all(len(e) == 0 for e in errors),
            "validation_errors": errors,
            "raw_output": raw,
            "elapsed_sec": round(elapsed, 4),
        }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", required=True)
    p.add_argument("--registry", type=Path, default=Path("registry"))
    p.add_argument("--text", required=True)
    p.add_argument("--mode", choices=["stud", "stua", "both"], default="both")
    p.add_argument("--now", default=None, help="Reference ISO datetime YYYY-MM-DDTHH:MM:SS")
    a = p.parse_args()

    reg = Registry.from_dir(a.registry)
    engine = StudStuaModel(a.model)
    out: dict[str, Any] = {"transcript": a.text}
    if a.mode in ("stud", "both"):
        out["stud"] = engine.predict_stud(a.text, reg, a.now)
    if a.mode in ("stua", "both"):
        out["stua"] = engine.predict_stua(a.text, reg, a.now)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
