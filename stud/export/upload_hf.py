"""Upload STUD/STUA ASR model, FunctionGemma model, dataset, and static Space demo to Hugging Face.

Auto-detects your Hugging Face username via `HfApi().whoami()` if `--username` is omitted.
"""

from __future__ import annotations

import argparse
import json
import shutil
import tempfile
from pathlib import Path
from typing import Any


ASR_CARD_TEMPLATE = """---
license: apache-2.0
base_model: TelegramMessenger/TinyASR
tags:
  - automatic-speech-recognition
  - tinyasr
  - zipformer
  - int4
  - on-device
  - stud
  - stua
language:
  - en
---

# STUD / STUA — Fine-Tuned TinyASR (English, INT4)

Fine-tuned from [`TelegramMessenger/TinyASR`](https://huggingface.co/TelegramMessenger/TinyASR) (`en-ru-uk` Zipformer+TDT)
for personal-assistant commands, spoken numbers, dates/times, entity names, and custom domain jargon.

- **Stage A (Ears):** ~32 MiB INT4 `.tzf.gz`, runs fully on-device via Rust/C/WebAssembly.
- **Stage B (Brain):** [`{nlu_repo}`](https://huggingface.co/{nlu_repo}) turns transcripts into typed **STUD** JSON records or **STUA** function calls.
- **Code & Colab notebooks:** https://github.com/n4labsai/stud-stua

{eval_section}
"""

NLU_CARD_TEMPLATE = """---
license: gemma
base_model: google/functiongemma-270m-it
tags:
  - function-calling
  - structured-output
  - functiongemma
  - gemma3
  - on-device
  - transformers.js
  - onnx
  - stud
  - stua
language:
  - en
---

# STUD / STUA — Fine-Tuned FunctionGemma-270M

A single 270M parameter model fine-tuned from [`google/functiongemma-270m-it`](https://huggingface.co/google/functiongemma-270m-it)
on ASR-noisified transcripts to serve two distinct voice modes on-device:

- **STUD (Speech to Useful Data):** extracts typed JSON records (`reminder`, `calendar_event`, `todo`, `note`, `contact_info`, `expense`, `metric_log`, `fact`, plus custom schemas dropped into the prompt).
- **STUA (Speech to Useful Actions):** emits validated executable tool calls (`create_reminder`, `create_calendar_event`, `add_todo`, `save_note`, `send_message`, `call_contact`, `set_timer`, `set_alarm`, `log_expense`, `create_contact`, `search_notes`, plus custom tools).

Includes PyTorch `.safetensors` weights and browser-ready `onnx/` exports for `Transformers.js` v4.

- **Paired ASR model:** [`{asr_repo}`](https://huggingface.co/{asr_repo})
- **Live Browser Demo:** [`{space_repo}`](https://huggingface.co/spaces/{space_repo})
- **Code & Colab notebooks:** https://github.com/n4labsai/stud-stua

{eval_section}
"""

DATASET_CARD_TEMPLATE = """---
license: cc-by-4.0
task_categories:
  - automatic-speech-recognition
  - text-generation
language:
  - en
tags:
  - synthetic
  - stud
  - stua
  - function-calling
  - voice-assistant
---

# STUD / STUA Synthetic Voice Dataset (English)

Synthetic personal-assistant and custom-domain spoken utterances generated with Gemini (`gemini-helium` text/labels + `gemini-3.8-flash-lite-tts` 16 kHz mono audio across 30 voices), paired with:
- Gold verbatim transcripts & TinyASR-noisified transcripts
- Gold **STUD** (Speech to Useful Data) typed JSON records
- Gold **STUA** (Speech to Useful Actions) tool calls

Source pipeline: https://github.com/n4labsai/stud-stua
"""


def resolve_username(explicit: str | None) -> str:
    if explicit:
        return explicit
    from huggingface_hub import HfApi

    info = HfApi().whoami()
    return info["name"]


def _load_eval_md(eval_dir: Path | None) -> str:
    if not eval_dir:
        return ""
    md_path = eval_dir / "eval_report.md"
    if md_path.exists():
        return md_path.read_text(encoding="utf-8")
    return ""


def publish_all(
    username: str | None = None,
    asr_dir: Path | None = None,
    nlu_dir: Path | None = None,
    nlu_onnx_dir: Path | None = None,
    dataset_dir: Path | None = None,
    demo_dir: Path | None = None,
    eval_dir: Path | None = None,
    private: bool = False,
) -> dict[str, str]:
    from huggingface_hub import HfApi

    api = HfApi()
    user = resolve_username(username)
    asr_repo = f"{user}/stud-stua-asr-en"
    nlu_repo = f"{user}/stud-stua-functiongemma-270m"
    ds_repo = f"{user}/stud-stua-synth-en"
    space_repo = f"{user}/stud-stua-demo"
    eval_md = _load_eval_md(eval_dir)

    urls: dict[str, str] = {}

    if asr_dir and asr_dir.exists():
        api.create_repo(asr_repo, repo_type="model", private=private, exist_ok=True)
        card = ASR_CARD_TEMPLATE.format(nlu_repo=nlu_repo, eval_section=eval_md)
        (asr_dir / "README.md").write_text(card, encoding="utf-8")
        api.upload_folder(folder_path=str(asr_dir), repo_id=asr_repo, repo_type="model")
        urls["asr_model"] = f"https://huggingface.co/{asr_repo}"
        print("Uploaded ASR model ->", urls["asr_model"])

    if nlu_dir and nlu_dir.exists():
        api.create_repo(nlu_repo, repo_type="model", private=private, exist_ok=True)
        with tempfile.TemporaryDirectory() as tmp:
            stage = Path(tmp) / "nlu"
            shutil.copytree(nlu_dir, stage)
            if nlu_onnx_dir and (nlu_onnx_dir / "onnx").exists():
                shutil.copytree(nlu_onnx_dir / "onnx", stage / "onnx", dirs_exist_ok=True)
            card = NLU_CARD_TEMPLATE.format(asr_repo=asr_repo, space_repo=space_repo, eval_section=eval_md)
            (stage / "README.md").write_text(card, encoding="utf-8")
            api.upload_folder(folder_path=str(stage), repo_id=nlu_repo, repo_type="model")
        urls["nlu_model"] = f"https://huggingface.co/{nlu_repo}"
        print("Uploaded NLU model ->", urls["nlu_model"])

    if dataset_dir and dataset_dir.exists():
        api.create_repo(ds_repo, repo_type="dataset", private=private, exist_ok=True)
        (dataset_dir / "README.md").write_text(DATASET_CARD_TEMPLATE, encoding="utf-8")
        api.upload_folder(folder_path=str(dataset_dir), repo_id=ds_repo, repo_type="dataset")
        urls["dataset"] = f"https://huggingface.co/datasets/{ds_repo}"
        print("Uploaded Dataset ->", urls["dataset"])

    if demo_dir and demo_dir.exists():
        api.create_repo(space_repo, repo_type="space", space_sdk="static", private=private, exist_ok=True)
        with tempfile.TemporaryDirectory() as tmp:
            stage = Path(tmp) / "space"
            shutil.copytree(demo_dir, stage)
            cfg_file = stage / "config.json"
            space_cfg: dict[str, Any] = {
                "asr_model_url": f"https://huggingface.co/{asr_repo}/resolve/main/stud-stua-en.tzf.gz"
                if "asr_model" in urls
                else "https://huggingface.co/TelegramMessenger/TinyASR/resolve/main/models/en-ru-uk.tzf.gz",
                "vad_model_url": "https://huggingface.co/TelegramMessenger/TinyASR/resolve/main/models/silero_vad.onnx.gz",
                "nlu_model_id": nlu_repo if "nlu_model" in urls else "onnx-community/functiongemma-270m-it-ONNX",
            }
            cfg_file.write_text(json.dumps(space_cfg, indent=2) + "\n", encoding="utf-8")
            api.upload_folder(folder_path=str(stage), repo_id=space_repo, repo_type="space")
        urls["space"] = f"https://huggingface.co/spaces/{space_repo}"
        print("Uploaded Browser Demo Space ->", urls["space"])

    return urls


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--username", default=None, help="HF username/org (defaults to authenticated whoami())")
    p.add_argument("--asr-dir", type=Path, default=None)
    p.add_argument("--nlu-dir", type=Path, default=None)
    p.add_argument("--nlu-onnx-dir", type=Path, default=None)
    p.add_argument("--dataset-dir", type=Path, default=None)
    p.add_argument("--demo-dir", type=Path, default=Path("demo"))
    p.add_argument("--eval-dir", type=Path, default=None)
    p.add_argument("--private", action="store_true")
    a = p.parse_args()

    urls = publish_all(
        username=a.username,
        asr_dir=a.asr_dir,
        nlu_dir=a.nlu_dir,
        nlu_onnx_dir=a.nlu_onnx_dir,
        dataset_dir=a.dataset_dir,
        demo_dir=a.demo_dir,
        eval_dir=a.eval_dir,
        private=a.private,
    )
    print(json.dumps(urls, indent=2))


if __name__ == "__main__":
    main()
