# STUD / STUA — On-Device Speech to Useful Data & Useful Actions

General **STT** turns speech into raw text. This project builds and fine-tunes a compact, fully on-device two-stage voice pipeline:

- **STT (Speech to Text):** Telegram's [`TinyASR`](https://huggingface.co/TelegramMessenger/TinyASR) (`en-ru-uk` Zipformer+TDT, **31.9 MiB INT4**, Apache-2.0), fine-tuned on domain speech + general English replay.
- **STUD (Speech to Useful Data):** extracts validated, typed JSON records (`reminder`, `calendar_event`, `todo`, `note`, `contact_info`, `expense`, `metric_log`, `fact`, or your own custom schemas).
- **STUA (Speech to Useful Actions):** emits validated, executable function calls (`create_reminder`, `create_calendar_event`, `add_todo`, `save_note`, `send_message`, `call_contact`, `set_timer`, `set_alarm`, `log_expense`, `create_contact`, `search_notes`, or your own custom tools).

Both STUD and STUA run through a **single fine-tuned [`google/functiongemma-270m-it`](https://huggingface.co/google/functiongemma-270m-it)** checkpoint (~288 MB INT8 / ~590 MB FP16 ONNX), trained on real TinyASR transcripts so it stays accurate even when speech recognition drops punctuation or makes minor word errors.

## Architecture

```text
Audio (16 kHz)
  │
  ▼
Stage A: TinyASR (fine-tuned Zipformer+TDT, ~32 MiB INT4 .tzf.gz, Rust/C/WASM)
  │  transcript + word timestamps
  ▼
Stage B: FunctionGemma-270M (fine-tuned on ASR-noisified text, ONNX / PyTorch)
  ├── mode = STUD ──► Typed JSON records (validated against registry/schemas/*.json)
  └── mode = STUA ──► Executable function calls (validated against registry/tools/*.json)
```

## Run in Google Colab (end-to-end)

Add `GEMINI_API_KEY` (from Google AI Studio) and `HF_TOKEN` (from Hugging Face, with Write access, after accepting the Gemma license at `google/functiongemma-270m-it`) in **Colab Secrets**, then run the 4 notebooks in order:

| Step | Notebook | Runtime | What it does |
|---:|---|---|---|
| 1 | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/n4labsai/stud-stua/blob/main/notebooks/01_generate_data.ipynb) [`01_generate_data.ipynb`](notebooks/01_generate_data.ipynb) | CPU | Generates STUD/STUA transcripts + labels (`gemini-helium`), 16 kHz TTS audio (`gemini-3.8-flash-lite-tts`), and LibriSpeech replay |
| 2 | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/n4labsai/stud-stua/blob/main/notebooks/02_finetune_tinyasr.ipynb) [`02_finetune_tinyasr.ipynb`](notebooks/02_finetune_tinyasr.ipynb) | L4 / A100 | Installs matching `k2` + `icefall`, fine-tunes TinyASR `en-ru-uk`, averages checkpoints, runs INT4 QAT, exports `.tzf.gz`, noisifies transcripts |
| 3 | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/n4labsai/stud-stua/blob/main/notebooks/03_finetune_stud_stua.ipynb) [`03_finetune_stud_stua.ipynb`](notebooks/03_finetune_stud_stua.ipynb) | T4 / L4 / A100 | Fine-tunes `google/functiongemma-270m-it` on clean + ASR-noisified transcripts with completion-only loss |
| 4 | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/n4labsai/stud-stua/blob/main/notebooks/04_eval_export_upload.ipynb) [`04_eval_export_upload.ipynb`](notebooks/04_eval_export_upload.ipynb) | T4 / L4 | Runs end-to-end audio → STUD/STUA eval, exports ONNX (`fp16` + `q8`), publishes models, dataset, and browser Space to your HF account |

## Add your own custom schema or action

1. Drop a JSON file in [`registry/schemas/`](registry/schemas/) (for STUD) or [`registry/tools/`](registry/tools/) (for STUA) — see [`registry/examples/custom_field_service.json`](registry/examples/custom_field_service.json).
2. Re-run Notebook 01 (optional — the model is also trained on synthetic custom schemas so new JSON schemas work zero-shot in the prompt!).
3. Or test new schemas/tools live inside [`demo/index.html`](demo/index.html).

## Local quickstart & tests

```bash
pip install -e ".[dev]"
pytest -v

# Offline smoke run (no API keys needed)
python3 -m stud.datagen.gen_text --seed-only --out-dir data/seed
python3 -m stud.datagen.asr_noisify --input data/seed/train.jsonl --output data/seed_asr/train.jsonl --simulate
python3 -m stud.nlu.dataset --in-dir data/seed_asr --out-dir data/sft
```

## Licenses

- This repository's code: **Apache-2.0**
- Base ASR model (`TelegramMessenger/TinyASR`): **Apache-2.0**
- Base NLU model (`google/functiongemma-270m-it`): **Gemma Terms of Use**
