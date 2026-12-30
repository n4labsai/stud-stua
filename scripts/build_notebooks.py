"""Generate the 4 Google Colab notebooks under notebooks/."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

NB_DIR = Path(__file__).resolve().parents[1] / "notebooks"


def md(text: str) -> dict[str, Any]:
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": [line + "\n" for line in text.strip("\n").splitlines()],
    }


def code(src: str) -> dict[str, Any]:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [line + "\n" for line in src.strip("\n").splitlines()],
    }


def make_nb(cells: list[dict[str, Any]], gpu: bool = False) -> dict[str, Any]:
    meta: dict[str, Any] = {
        "colab": {"provenance": []},
        "kernelspec": {"display_name": "Python 3", "name": "python3"},
        "language_info": {"name": "python"},
    }
    if gpu:
        meta["accelerator"] = "GPU"
    return {"nbformat": 4, "nbformat_minor": 0, "metadata": meta, "cells": cells}


NB_01 = make_nb(
    [
        md(
            """# 01 — Generate STUD / STUA Synthetic Voice Dataset

Generates natural spoken English utterances paired with:
- **STUD** (Speech to Useful Data): validated typed JSON records (`reminder`, `calendar_event`, `todo`, `note`, `contact_info`, `expense`, `metric_log`, `fact`, plus custom pluggable schemas)
- **STUA** (Speech to Useful Actions): validated function calls (`create_reminder`, `create_calendar_event`, `add_todo`, `save_note`, `send_message`, `call_contact`, `set_timer`, `set_alarm`, `log_expense`, `create_contact`, `search_notes`, plus custom tools)
- **16 kHz mono WAV audio** via Gemini 3.8 TTS across 30 voices with phone/room augmentation
- **General English speech replay** (LibriSpeech) so TinyASR keeps strong general English accuracy

**Runtime:** CPU is fine. Add `GEMINI_API_KEY` (required) and `HF_TOKEN` (optional) in Colab Secrets (key icon on the left)."""
        ),
        code(
            """import os
from pathlib import Path

# Mount Google Drive so data survives Colab session restarts
USE_DRIVE = True  #@param {type:"boolean"}
WORK_DIR = Path("/content/drive/MyDrive/stud-stua-work") if USE_DRIVE else Path("/content/stud-stua-work")
if USE_DRIVE:
    from google.colab import drive
    drive.mount("/content/drive")
WORK_DIR.mkdir(parents=True, exist_ok=True)
print("Working directory:", WORK_DIR)"""
        ),
        code(
            """# Clone repo & install datagen dependencies
REPO_DIR = Path("/content/stud-stua")
if not REPO_DIR.exists():
    !git clone https://github.com/n4labsai/stud-stua.git /content/stud-stua
else:
    !git -C /content/stud-stua pull --ff-only
!pip install -q -e "/content/stud-stua[datagen]" """
        ),
        code(
            """# Load API keys (uses Colab Secrets if set, otherwise prompts safely via masked input — great on mobile!)
import getpass

def get_secret(name: str, required: bool = True) -> str:
    try:
        from google.colab import userdata
        val = userdata.get(name)
        if val:
            return val.strip()
    except Exception:
        pass
    if os.environ.get(name):
        return os.environ[name].strip()
    if required:
        return getpass.getpass(f"Paste {name} (input hidden): ").strip()
    return ""

os.environ["GEMINI_API_KEY"] = get_secret("GEMINI_API_KEY", required=True)
hf_tok = get_secret("HF_TOKEN", required=False)
if hf_tok:
    os.environ["HF_TOKEN"] = hf_tok
print("GEMINI_API_KEY loaded:", bool(os.environ.get("GEMINI_API_KEY")))"""
        ),
        md("## Step 1: Generate text + STUD/STUA labels with `gemini-helium`\nStart with `UTTERANCE_COUNT = 500` for a quick ~$0.50 test run, or `10000`–`20000` for full fine-tuning."),
        code(
            """UTTERANCE_COUNT = 1000  #@param {type:"integer"}
TEXT_MODEL = "gemini-helium"  #@param {type:"string"}

!python3 -m stud.datagen.gen_text \\
  --registry /content/stud-stua/registry \\
  --out-dir "{WORK_DIR}/data/text" \\
  --count {UTTERANCE_COUNT} \\
  --model "{TEXT_MODEL}" \\
  --workers 6

!head -n 3 "{WORK_DIR}/data/text/train.jsonl" """
        ),
        md("## Step 2: Synthesize 16 kHz mono audio with `gemini-3.8-flash-lite-tts`"),
        code(
            """TTS_MODEL = "gemini-3.8-flash-lite-tts"  #@param ["gemini-3.8-flash-lite-tts", "gemini-3.8-flash-tts"]

for split in ("train", "val", "test"):
    !python3 -m stud.datagen.gen_audio \\
      --input "{WORK_DIR}/data/text/{split}.jsonl" \\
      --audio-dir "{WORK_DIR}/data/audio/{split}" \\
      --out-manifest "{WORK_DIR}/data/audio/{split}_asr.jsonl" \\
      --model "{TTS_MODEL}" \\
      --workers 6"""
        ),
        md("## Step 3: Export general English replay slice (LibriSpeech)\nMixing ~50% general English replay into TinyASR prevents catastrophic forgetting."),
        code(
            """REPLAY_HOURS = 5.0  #@param {type:"number"}

!python3 -m stud.datagen.mix_public export \\
  --out-dir "{WORK_DIR}/data/replay" \\
  --dataset openslr/librispeech_asr \\
  --config clean \\
  --split train.100 \\
  --max-hours {REPLAY_HOURS}"""
        ),
        code(
            """# Sanity check counts
for p in sorted((WORK_DIR / "data").rglob("*.jsonl")):
    n = sum(1 for _ in p.open())
    print(f"{p.relative_to(WORK_DIR)}: {n} rows")"""
        ),
    ],
    gpu=False,
)

NB_02 = make_nb(
    [
        md(
            """# 02 — Fine-Tune Telegram TinyASR (`en-ru-uk` Zipformer+TDT) & Export INT4 `.tzf.gz`

Fine-tunes `TelegramMessenger/TinyASR` (`en-ru-uk` float32 checkpoint) on our personal-assistant + custom-domain speech mixed with general English replay, averages cooldown checkpoints, runs INT4 QAT, exports `stud-stua-en.tzf.gz` (~32 MiB), and runs the fine-tuned ASR over our training splits to produce **real ASR-noisified transcripts** for Notebook 03 (FunctionGemma).

**Runtime:** Colab **L4** or **A100** GPU (T4 works with smaller `--max-duration 250`)."""
        ),
        code(
            """import os, sys, torch
from pathlib import Path

USE_DRIVE = True  #@param {type:"boolean"}
WORK_DIR = Path("/content/drive/MyDrive/stud-stua-work") if USE_DRIVE else Path("/content/stud-stua-work")
if USE_DRIVE:
    from google.colab import drive
    drive.mount("/content/drive")

print("PyTorch:", torch.__version__, "| CUDA:", torch.version.cuda, "| GPU:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU")"""
        ),
        code(
            """# Clone stud-stua & upstream icefall
REPO_DIR = Path("/content/stud-stua")
if not REPO_DIR.exists():
    !git clone https://github.com/n4labsai/stud-stua.git /content/stud-stua
else:
    !git -C /content/stud-stua pull --ff-only
!pip install -q -e /content/stud-stua huggingface-hub safetensors sentencepiece soundfile lhotse tensorboard

ICEFALL_DIR = Path("/content/icefall")
if not ICEFALL_DIR.exists():
    !git clone --depth 1 https://github.com/k2-fsa/icefall.git /content/icefall
!pip install -q -e /content/icefall --no-deps"""
        ),
        md(
            """## Step 1: Install matching `k2` CUDA wheel
`k2` must match Colab's exact PyTorch + CUDA versions. The cell below auto-detects them and pulls the matching prebuilt wheel from `https://k2-fsa.github.io/k2/cuda.html`."""
        ),
        code(
            """import subprocess, torch

torch_ver = torch.__version__.split("+")[0]
cuda_tag = "cu" + (torch.version.cuda or "").replace(".", "")
print(f"Looking for k2 matching torch=={torch_ver} cuda=={cuda_tag}")

try:
    import k2
    print("k2 already installed:", k2.__version__)
except ImportError:
    cmd = [
        sys.executable, "-m", "pip", "install",
        "-f", "https://k2-fsa.github.io/k2/cuda.html",
        "k2",
    ]
    res = subprocess.run(cmd)
    if res.returncode != 0:
        print("\\n[!] Prebuilt k2 wheel did not match Colab's default PyTorch version.")
        print("Fix: check https://k2-fsa.github.io/k2/cuda.html for the latest supported torch+cuda combo,")
        print("pin torch/torchaudio to that version, restart runtime, and re-run this cell.")
        raise SystemExit(1)
    import k2
    print("Installed k2:", k2.__version__)"""
        ),
        md("## Step 2: Download TinyASR float32 checkpoint (`en-ru-uk`) & build Lhotse cuts"),
        code(
            """TINYASR_DIR = Path("/content/work/tinyasr_hf")
!python3 -m stud.asr.prepare_tinyasr download --work-dir /content/work --pack en-ru-uk

!python3 -m stud.asr.prepare_tinyasr cuts \\
  --tinyasr-dir "{TINYASR_DIR}" \\
  --train-jsonl "{WORK_DIR}/data/audio/train_asr.jsonl" \\
  --val-jsonl "{WORK_DIR}/data/audio/val_asr.jsonl" \\
  --replay-jsonl "{WORK_DIR}/data/replay/replay.jsonl" \\
  --replay-weight 0.50 \\
  --cuts-dir /content/work/cuts \\
  --lang en"""
        ),
        md("## Step 3: Dry-run, then fine-tune Zipformer+TDT"),
        code(
            """START_STEP = 1000  #@param {type:"integer"}
END_STEP = 3500    #@param {type:"integer"}
COOLDOWN = 1000    #@param {type:"integer"}
MAX_DURATION = 400 #@param {type:"integer"}

# 1) Inspect command first
!python3 -m stud.asr.prepare_tinyasr finetune \\
  --tinyasr-dir "{TINYASR_DIR}" \\
  --exp-dir "{WORK_DIR}/exp/asr_float" \\
  --mix-json /content/work/cuts/mix.json \\
  --val-cuts /content/work/cuts/valid.jsonl.gz \\
  --icefall-root /content/icefall \\
  --pack en-ru-uk --langs en,ru,uk --recipe zipformer_tdt \\
  --start-step {START_STEP} --end-step {END_STEP} --cooldown {COOLDOWN} \\
  --max-duration {MAX_DURATION} --dry-run"""
        ),
        code(
            """# 2) Execute fine-tuning (remove old exp dir first if re-running)
!rm -rf "{WORK_DIR}/exp/asr_float"
!python3 -m stud.asr.prepare_tinyasr finetune \\
  --tinyasr-dir "{TINYASR_DIR}" \\
  --exp-dir "{WORK_DIR}/exp/asr_float" \\
  --mix-json /content/work/cuts/mix.json \\
  --val-cuts /content/work/cuts/valid.jsonl.gz \\
  --icefall-root /content/icefall \\
  --pack en-ru-uk --langs en,ru,uk --recipe zipformer_tdt \\
  --start-step {START_STEP} --end-step {END_STEP} --cooldown {COOLDOWN} \\
  --max-duration {MAX_DURATION} --lr-scale 0.25 --save-every 500"""
        ),
        md("## Step 4: Average cooldown checkpoints, run INT4 QAT, export `stud-stua-en.tzf.gz`"),
        code(
            """QAT_STEPS = 800  #@param {type:"integer"}
!rm -rf "{WORK_DIR}/exp/asr_qat"
!python3 -m stud.asr.export_tinyasr \\
  --tinyasr-dir "{TINYASR_DIR}" \\
  --float-exp-dir "{WORK_DIR}/exp/asr_float" \\
  --qat-exp-dir "{WORK_DIR}/exp/asr_qat" \\
  --mix-json /content/work/cuts/mix.json \\
  --val-cuts /content/work/cuts/valid.jsonl.gz \\
  --icefall-root /content/icefall \\
  --pack en-ru-uk --langs en,ru,uk --recipe zipformer_tdt \\
  --qat-steps {QAT_STEPS} \\
  --max-duration {MAX_DURATION} \\
  --out-tzf-gz "{WORK_DIR}/outputs/asr/stud-stua-en.tzf.gz"

!ls -lh "{WORK_DIR}/outputs/asr/stud-stua-en.tzf.gz" """
        ),
        md("## Step 5: Build native `libtinyasr.so` & generate real ASR transcripts for Stage B"),
        code(
            """# Install Rust toolchain if absent, then build libtinyasr.so (~25 seconds)
!which cargo || (curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y)
os.environ["PATH"] = f"{Path.home()}/.cargo/bin:" + os.environ["PATH"]
!bash /content/stud-stua/stud/asr/build_native.sh "{WORK_DIR}/libtinyasr.so" """
        ),
        code(
            """# Transcribe our train/val/test WAVs with our fine-tuned TinyASR for realistic Stage B training
for split in ("train", "val", "test"):
    !python3 -m stud.datagen.asr_noisify \\
      --input "{WORK_DIR}/data/text/{split}.jsonl" \\
      --output "{WORK_DIR}/data/text_asr/{split}.jsonl" \\
      --audio-dir "{WORK_DIR}/data/audio/{split}" \\
      --model "{WORK_DIR}/outputs/asr/stud-stua-en.tzf.gz" \\
      --vad "{TINYASR_DIR}/models/silero_vad.onnx.gz" \\
      --lib "{WORK_DIR}/libtinyasr.so" \\
      --lang en"""
        ),
    ],
    gpu=True,
)

NB_03 = make_nb(
    [
        md(
            """# 03 — Fine-Tune FunctionGemma-270M for Unified STUD + STUA

Fine-tunes [`google/functiongemma-270m-it`](https://huggingface.co/google/functiongemma-270m-it) on clean + ASR-noisified transcripts so a single 270M model handles both:
- **STUD** (Speech to Useful Data) → typed JSON records
- **STUA** (Speech to Useful Actions) → validated function calls
- **Custom pluggable schemas & tools** dropped into the prompt at runtime

**Prerequisites:**
1. Accept the Gemma license at https://huggingface.co/google/functiongemma-270m-it
2. Add your Hugging Face token (`Write` permission) as `HF_TOKEN` in Colab Secrets.
3. Runtime: **T4**, **L4**, or **A100** GPU (~10–25 minutes)."""
        ),
        code(
            """import getpass, os, torch
from pathlib import Path

USE_DRIVE = True  #@param {type:"boolean"}
WORK_DIR = Path("/content/drive/MyDrive/stud-stua-work") if USE_DRIVE else Path("/content/stud-stua-work")
if USE_DRIVE:
    from google.colab import drive
    drive.mount("/content/drive")

def get_secret(name: str) -> str:
    try:
        from google.colab import userdata
        val = userdata.get(name)
        if val:
            return val.strip()
    except Exception:
        pass
    return os.environ.get(name) or getpass.getpass(f"Paste {name} (input hidden): ").strip()

os.environ["HF_TOKEN"] = get_secret("HF_TOKEN")
print("GPU:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU")"""
        ),
        code(
            """REPO_DIR = Path("/content/stud-stua")
if not REPO_DIR.exists():
    !git clone https://github.com/n4labsai/stud-stua.git /content/stud-stua
else:
    !git -C /content/stud-stua pull --ff-only
!pip install -q -e "/content/stud-stua[nlu]"

from huggingface_hub import login
login(token=os.environ["HF_TOKEN"])"""
        ),
        md("## Step 1: Build unified STUD + STUA prompt-completion dataset\nUses real TinyASR transcripts from Notebook 02 if available; otherwise applies simulated ASR noise so you can also train Stage B standalone first!"),
        code(
            """asr_dir = WORK_DIR / "data" / "text_asr"
if not (asr_dir / "train.jsonl").exists():
    print("No TinyASR-noisified files yet -> generating simulated ASR transcripts from data/text...")
    for split in ("train", "val", "test"):
        src = WORK_DIR / "data" / "text" / f"{split}.jsonl"
        if src.exists():
            !python3 -m stud.datagen.asr_noisify --input "{src}" --output "{asr_dir}/{split}.jsonl" --simulate

!python3 -m stud.nlu.dataset \\
  --registry /content/stud-stua/registry \\
  --in-dir "{asr_dir}" \\
  --out-dir "{WORK_DIR}/data/sft" \\
  --asr-noisy-ratio 0.70

!head -n 2 "{WORK_DIR}/data/sft/sft_train.jsonl" """
        ),
        md("## Step 2: Fine-tune `google/functiongemma-270m-it` (completion-only loss)"),
        code(
            """EPOCHS = 3  #@param {type:"integer"}
LR = 5e-5   #@param {type:"number"}
BATCH_SIZE = 4  #@param {type:"integer"}
GRAD_ACCUM = 8  #@param {type:"integer"}

!python3 -m stud.nlu.train \\
  --base-model google/functiongemma-270m-it \\
  --train-file "{WORK_DIR}/data/sft/sft_train.jsonl" \\
  --val-file "{WORK_DIR}/data/sft/sft_val.jsonl" \\
  --output-dir "{WORK_DIR}/outputs/nlu" \\
  --epochs {EPOCHS} \\
  --lr {LR} \\
  --batch-size {BATCH_SIZE} \\
  --grad-accum {GRAD_ACCUM} """
        ),
        md("## Step 3: Interactive smoke test — STT vs STUD vs STUA"),
        code(
            """import json
from stud.nlu.infer import StudStuaModel
from stud.registry import Registry

reg = Registry.from_dir("/content/stud-stua/registry")
engine = StudStuaModel(WORK_DIR / "outputs/nlu/final")

samples = [
    "remind me at four no wait five pm today to pick up the dry cleaning",
    "spent 42 bucks on dinner at chipotle today",
    "set a ten minute tea timer and add lemons to the grocery list",
    "honestly the weather has been so weird all week",
]
for s in samples:
    print("=" * 72)
    print("STT :", s)
    print("STUD:", json.dumps(engine.predict_stud(s, reg, "2026-12-30T10:00:00")["records"]))
    print("STUA:", json.dumps(engine.predict_stua(s, reg, "2026-12-30T10:00:00")["actions"]))"""
        ),
    ],
    gpu=True,
)

NB_04 = make_nb(
    [
        md(
            """# 04 — End-to-End Evaluation, Browser ONNX Export & Hugging Face Upload

1. Evaluates **TinyASR baseline vs fine-tuned** (WER, CER, realtime speed) and **end-to-end audio → STUD & STUA accuracy**.
2. Exports fine-tuned FunctionGemma-270M to **Transformers.js v4 ONNX** (`fp16` for WebGPU/WASM fidelity + `q8` for compact CPU).
3. Uploads everything cleanly under your Hugging Face account (username auto-detected from `HF_TOKEN`):
   - `<you>/stud-stua-asr-en`
   - `<you>/stud-stua-functiongemma-270m`
   - `<you>/stud-stua-synth-en`
   - `<you>/stud-stua-demo` (browser-only static Space)"""
        ),
        code(
            """import getpass, os
from pathlib import Path

USE_DRIVE = True  #@param {type:"boolean"}
WORK_DIR = Path("/content/drive/MyDrive/stud-stua-work") if USE_DRIVE else Path("/content/stud-stua-work")
if USE_DRIVE:
    from google.colab import drive
    drive.mount("/content/drive")

def get_secret(name: str) -> str:
    try:
        from google.colab import userdata
        val = userdata.get(name)
        if val:
            return val.strip()
    except Exception:
        pass
    return os.environ.get(name) or getpass.getpass(f"Paste {name} (input hidden): ").strip()

os.environ["HF_TOKEN"] = get_secret("HF_TOKEN")"""
        ),
        code(
            """REPO_DIR = Path("/content/stud-stua")
if not REPO_DIR.exists():
    !git clone https://github.com/n4labsai/stud-stua.git /content/stud-stua
else:
    !git -C /content/stud-stua pull --ff-only
!pip install -q -e "/content/stud-stua[nlu,export]" onnxconverter-common

from huggingface_hub import HfApi, login
login(token=os.environ["HF_TOKEN"])
HF_USER = HfApi().whoami()["name"]
print("Authenticated Hugging Face user:", HF_USER)"""
        ),
        md("## Step 1: End-to-end evaluation (ASR + STUD + STUA)"),
        code(
            """TINYASR_DIR = Path("/content/work/tinyasr_hf")
if not (TINYASR_DIR / "models/silero_vad.onnx.gz").exists():
    !python3 -m stud.asr.prepare_tinyasr download --work-dir /content/work --pack en-ru-uk

!python3 -m stud.eval.evaluate \\
  --test-jsonl "{WORK_DIR}/data/text/test.jsonl" \\
  --registry /content/stud-stua/registry \\
  --audio-dir "{WORK_DIR}/data/audio/test" \\
  --asr-baseline "{TINYASR_DIR}/models/en-ru-uk.tzf.gz" \\
  --asr-finetuned "{WORK_DIR}/outputs/asr/stud-stua-en.tzf.gz" \\
  --vad "{TINYASR_DIR}/models/silero_vad.onnx.gz" \\
  --lib "{WORK_DIR}/libtinyasr.so" \\
  --nlu-model "{WORK_DIR}/outputs/nlu/final" \\
  --out-dir "{WORK_DIR}/outputs/eval" """
        ),
        md("## Step 2: Export FunctionGemma-270M to ONNX (`fp16` + `q8`) for Transformers.js"),
        code(
            """!python3 -m stud.export.export_onnx \\
  --model-dir "{WORK_DIR}/outputs/nlu/final" \\
  --out-dir "{WORK_DIR}/outputs/nlu_onnx"

!ls -lh "{WORK_DIR}/outputs/nlu_onnx/onnx" """
        ),
        md("## Step 3: Publish models, dataset, and browser Space to Hugging Face"),
        code(
            """PRIVATE_REPOS = False  #@param {type:"boolean"}
UPLOAD_DATASET = True  #@param {type:"boolean"}

flags = ["--private"] if PRIVATE_REPOS else []
ds_arg = f'--dataset-dir "{WORK_DIR}/data/text"' if UPLOAD_DATASET else ""

!python3 -m stud.export.upload_hf \\
  --asr-dir "{WORK_DIR}/outputs/asr" \\
  --nlu-dir "{WORK_DIR}/outputs/nlu/final" \\
  --nlu-onnx-dir "{WORK_DIR}/outputs/nlu_onnx" \\
  {ds_arg} \\
  --demo-dir /content/stud-stua/demo \\
  --eval-dir "{WORK_DIR}/outputs/eval" \\
  {" ".join(flags)}"""
        ),
    ],
    gpu=True,
)


def main() -> None:
    NB_DIR.mkdir(parents=True, exist_ok=True)
    for fname, nb in (
        ("01_generate_data.ipynb", NB_01),
        ("02_finetune_tinyasr.ipynb", NB_02),
        ("03_finetune_stud_stua.ipynb", NB_03),
        ("04_eval_export_upload.ipynb", NB_04),
    ):
        (NB_DIR / fname).write_text(json.dumps(nb, indent=1) + "\n", encoding="utf-8")
        print(f"Wrote {NB_DIR / fname}")


if __name__ == "__main__":
    main()
