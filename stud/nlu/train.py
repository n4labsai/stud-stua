"""Fine-tune `google/functiongemma-270m-it` for unified STUD + STUA using TRL SFTTrainer.

Supports full fine-tuning (recommended for 270M — fits easily on a Colab T4/L4/A100)
and optional LoRA (`--use-lora`). Uses completion-only loss so gradients update strictly
on the emitted STUD/STUA function-call tokens.
"""

from __future__ import annotations

import argparse
import inspect
import json
from pathlib import Path
from typing import Any


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _turn_suffix(tokenizer: Any) -> str:
    vocab = tokenizer.get_vocab() if hasattr(tokenizer, "get_vocab") else {}
    if "<end_of_turn>" in vocab:
        return "<end_of_turn>\n"
    return (tokenizer.eos_token or "") + "\n"


def format_prompt_completion(rows: list[dict[str, Any]], tokenizer: Any) -> list[dict[str, str]]:
    suffix = _turn_suffix(tokenizer)
    formatted: list[dict[str, str]] = []
    for row in rows:
        prompt = tokenizer.apply_chat_template(
            row["messages"],
            tools=row["tools"],
            tokenize=False,
            add_generation_prompt=True,
        )
        completion = f"{row['target']}{suffix}"
        formatted.append({"prompt": prompt, "completion": completion})
    return formatted


def train(
    base_model: str,
    train_file: Path,
    val_file: Path | None,
    output_dir: Path,
    epochs: int = 3,
    lr: float = 5e-5,
    batch_size: int = 4,
    grad_accum: int = 8,
    max_seq_len: int = 1536,
    use_lora: bool = False,
    lora_r: int = 16,
    seed: int = 42,
) -> Path:
    import torch
    from datasets import Dataset
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from trl import SFTConfig, SFTTrainer

    use_bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    use_fp16 = torch.cuda.is_available() and not use_bf16

    tokenizer = AutoTokenizer.from_pretrained(base_model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    # Keep FP32 master weights on T4 (fp16 autocast) to avoid Gemma3 pure-FP16 NaNs; bf16 on L4/A100
    load_dtype = torch.bfloat16 if use_bf16 else torch.float32
    model = AutoModelForCausalLM.from_pretrained(
        base_model,
        torch_dtype=load_dtype,
        attn_implementation="eager",
        device_map="auto" if torch.cuda.is_available() else None,
    )
    model.config.use_cache = False

    if use_lora:
        from peft import LoraConfig, get_peft_model

        lora_cfg = LoraConfig(
            r=lora_r,
            lora_alpha=lora_r * 2,
            lora_dropout=0.05,
            bias="none",
            task_type="CAUSAL_LM",
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        )
        model = get_peft_model(model, lora_cfg)
        model.print_trainable_parameters()

    train_rows = format_prompt_completion(_load_jsonl(train_file), tokenizer)
    train_ds = Dataset.from_list(train_rows)
    eval_ds = None
    if val_file and val_file.exists():
        val_rows = format_prompt_completion(_load_jsonl(val_file), tokenizer)
        if val_rows:
            eval_ds = Dataset.from_list(val_rows)

    output_dir.mkdir(parents=True, exist_ok=True)

    # Build TRL SFTConfig cleanly across TRL 0.16+ versions
    cfg_params = inspect.signature(SFTConfig.__init__).parameters
    cfg_kwargs: dict[str, Any] = {
        "output_dir": str(output_dir / "runs"),
        "num_train_epochs": epochs,
        "per_device_train_batch_size": batch_size,
        "per_device_eval_batch_size": batch_size,
        "gradient_accumulation_steps": grad_accum,
        "learning_rate": lr,
        "lr_scheduler_type": "cosine",
        "warmup_ratio": 0.06,
        "weight_decay": 0.01,
        "bf16": use_bf16,
        "fp16": use_fp16,
        "logging_steps": 10,
        "save_strategy": "epoch",
        "eval_strategy": "epoch" if eval_ds is not None else "no",
        "load_best_model_at_end": eval_ds is not None,
        "metric_for_best_model": "eval_loss",
        "save_total_limit": 2,
        "seed": seed,
        "report_to": "none",
        "packing": False,
    }
    if "completion_only_loss" in cfg_params:
        cfg_kwargs["completion_only_loss"] = True
    if "max_length" in cfg_params:
        cfg_kwargs["max_length"] = max_seq_len
    elif "max_seq_length" in cfg_params:
        cfg_kwargs["max_seq_length"] = max_seq_len

    sft_cfg = SFTConfig(**{k: v for k, v in cfg_kwargs.items() if k in cfg_params})

    trainer_params = inspect.signature(SFTTrainer.__init__).parameters
    trainer_kwargs: dict[str, Any] = {
        "model": model,
        "args": sft_cfg,
        "train_dataset": train_ds,
        "eval_dataset": eval_ds,
    }
    if "processing_class" in trainer_params:
        trainer_kwargs["processing_class"] = tokenizer
    elif "tokenizer" in trainer_params:
        trainer_kwargs["tokenizer"] = tokenizer

    trainer = SFTTrainer(**trainer_kwargs)
    result = trainer.train()

    final_dir = output_dir / "final"
    final_dir.mkdir(parents=True, exist_ok=True)
    if use_lora:
        merged = trainer.model.merge_and_unload()
        merged.save_pretrained(str(final_dir), safe_serialization=True)
    else:
        trainer.model.save_pretrained(str(final_dir), safe_serialization=True)
    tokenizer.save_pretrained(str(final_dir))

    metrics = dict(result.metrics)
    if eval_ds is not None:
        metrics.update(trainer.evaluate())
    (final_dir / "training_metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    print(f"Saved fine-tuned STUD/STUA FunctionGemma -> {final_dir}")
    print(json.dumps(metrics, indent=2))
    return final_dir


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base-model", default="google/functiongemma-270m-it")
    p.add_argument("--train-file", type=Path, required=True)
    p.add_argument("--val-file", type=Path, default=None)
    p.add_argument("--output-dir", type=Path, default=Path("outputs/nlu"))
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--lr", type=float, default=5e-5)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--grad-accum", type=int, default=8)
    p.add_argument("--max-seq-len", type=int, default=1536)
    p.add_argument("--use-lora", action="store_true")
    p.add_argument("--lora-r", type=int, default=16)
    p.add_argument("--seed", type=int, default=42)
    a = p.parse_args()

    train(
        base_model=a.base_model,
        train_file=a.train_file,
        val_file=a.val_file,
        output_dir=a.output_dir,
        epochs=a.epochs,
        lr=a.lr,
        batch_size=a.batch_size,
        grad_accum=a.grad_accum,
        max_seq_len=a.max_seq_len,
        use_lora=a.use_lora,
        lora_r=a.lora_r,
        seed=a.seed,
    )


if __name__ == "__main__":
    main()
