"""Generate the 4 Google Colab notebooks under notebooks/."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

NB_DIR = Path(__file__).resolve().parents[1] / "notebooks"

HF_DATASET_DEFAULT = "N4labs/stud-stua-synth-en"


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
            f"""# 01 — (Optional) Generate Extra STUD / STUA Data with Gemini

**Note:** A ready-to-train 2,400-row dataset is already live at [`{HF_DATASET_DEFAULT}`](https://huggingface.co/datasets/{HF_DATASET_DEFAULT})!
You can **skip this notebook** and jump straight to **Notebook 02** (TinyASR) or **Notebook 03** (FunctionGemma STUD/STUA).

Run this notebook only if you want to generate even more utterances with `gemini-helium` + `gemini-3.8-flash-lite-tts` using a Google AI Studio API key (`https://aistudio.google.com/apikey`)."""
        ),
        code(
            """import os
from pathlib import Path

USE_DRIVE = True  #@param {type:"boolean"}
WORK_DIR = Path("/content/drive/MyDrive/stud-stua-work") if USE_DRIVE else Path("/content/stud-stua-work")
if USE_DRIVE:
    from google.colab import drive
    drive.mount("/content/drive")
WORK_DIR.mkdir(parents=True, exist_ok=True)
print("Working directory:", WORK_DIR)"""
        ),
        code(
            """REPO_DIR = Path("/content/stud-stua")
if not REPO_DIR.exists():
    !git clone https://github.com/n4labsai/stud-stua.git /content/stud-stua
else:
    !git -C /content/stud-stua pull --ff-only
!pip install -q -e "/content/stud-stua[datagen]" """
        ),
        code(
            """# Load API keys (uses Colab Secrets if set, otherwise prompts safely via masked input)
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
        md("## Step 1: Generate text + STUD/STUA labels with `gemini-helium`"),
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
    ],
    gpu=False,
)

NB_02 = make_nb(
    [
        md(
            f"""# 02 — Fine-Tune Telegram TinyASR (`en-ru-uk` Zipformer+TDT) & Export INT4 `.tzf.gz`

Fine-tunes `TelegramMessenger/TinyASR` (`en-ru-uk` float32 checkpoint) on:
- **Real human personal-assistant speech** (`qmeeus/slurp`, 177 real speakers)
- **Synthesized multi-voice audio** for our STUD/STUA dataset ([`{HF_DATASET_DEFAULT}`](https://huggingface.co/datasets/{HF_DATASET_DEFAULT})) via free `edge-tts`
- **General English replay** (`openslr/librispeech_asr`) to prevent forgetting

No Gemini API key required!

**Runtime:** Colab **L4** or **A100** GPU (T4 also works with `MAX_DURATION = 250`)."""
        ),
        code(
            """import os, sys, torch
from pathlib import Path

USE_DRIVE = True  #@param {type:"boolean"}
HF_DATASET = "N4labs/stud-stua-synth-en"  #@param {type:"string"}
WORK_DIR = Path("/content/drive/MyDrive/stud-stua-work") if USE_DRIVE else Path("/content/stud-stua-work")
if USE_DRIVE:
    from google.colab import drive
    drive.mount("/content/drive")
WORK_DIR.mkdir(parents=True, exist_ok=True)

print("PyTorch:", torch.__version__, "| CUDA:", torch.version.cuda, "| GPU:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU")
assert torch.cuda.is_available(), "Switch to GPU: tap ▾ next to Connect -> Change runtime type -> L4 or T4 GPU -> Save." """
        ),
        code(
            """# Clone stud-stua & upstream icefall, install audio + ASR deps
REPO_DIR = Path("/content/stud-stua")
if not REPO_DIR.exists():
    !git clone https://github.com/n4labsai/stud-stua.git /content/stud-stua
else:
    !git -C /content/stud-stua pull --ff-only
!pip install -q -e /content/stud-stua huggingface-hub datasets edge-tts safetensors sentencepiece soundfile scipy lhotse tensorboard

ICEFALL_DIR = Path("/content/icefall")
if not ICEFALL_DIR.exists():
    !git clone --depth 1 https://github.com/k2-fsa/icefall.git /content/icefall
!pip install -q -e /content/icefall --no-deps"""
        ),
        md("## Step 1: Pull STUD/STUA text dataset from Hugging Face & build 16 kHz audio (SLURP + edge-tts + LibriSpeech replay)"),
        code(
            """from huggingface_hub import snapshot_download

if not (WORK_DIR / "data/text/train.jsonl").exists():
    snapshot_download(repo_id=HF_DATASET, repo_type="dataset", local_dir=str(WORK_DIR / "data"))
print("Text splits ready:", sorted(p.name for p in (WORK_DIR / "data/text").glob("*.jsonl")))"""
        ),
        code(
            """SLURP_TRAIN_CLIPS = 2000  #@param {type:"integer"}
SLURP_VAL_CLIPS = 250     #@param {type:"integer"}
TTS_TRAIN_LIMIT = 800     #@param {type:"integer"}
REPLAY_HOURS = 3.0        #@param {type:"number"}

# 1) Real human voice-assistant audio (SLURP)
if not (WORK_DIR / "data/audio/slurp_train_asr.jsonl").exists():
    !python3 -m stud.datagen.gen_audio_slurp slurp --out-dir "{WORK_DIR}/data/audio" --split train --max-clips {SLURP_TRAIN_CLIPS}
if not (WORK_DIR / "data/audio/slurp_val_asr.jsonl").exists():
    !python3 -m stud.datagen.gen_audio_slurp slurp --out-dir "{WORK_DIR}/data/audio" --split val --max-clips {SLURP_VAL_CLIPS}

# 2) Multi-voice neural TTS for our custom STUD/STUA transcripts (train + val + test)
for split, lim in (("train", TTS_TRAIN_LIMIT), ("val", 200), ("test", 250)):
    out_m = WORK_DIR / f"data/audio/{split}_tts_asr.jsonl"
    if not out_m.exists():
        !python3 -m stud.datagen.gen_audio_slurp edge-tts \\
          --input "{WORK_DIR}/data/text/{split}.jsonl" \\
          --audio-dir "{WORK_DIR}/data/audio/{split}" \\
          --out-manifest "{out_m}" \\
          --limit {lim}

# 3) Combine SLURP + custom TTS manifests for TinyASR training/validation
for split in ("train", "val"):
    combined = WORK_DIR / f"data/audio/{split}_asr.jsonl"
    with combined.open("w") as out_f:
        for part in (WORK_DIR / f"data/audio/slurp_{split}_asr.jsonl", WORK_DIR / f"data/audio/{split}_tts_asr.jsonl"):
            if part.exists():
                out_f.write(part.read_text())
    print(split, "combined clips:", sum(1 for _ in combined.open()))

# 4) General English replay (LibriSpeech)
if not (WORK_DIR / "data/replay/replay.jsonl").exists():
    !python3 -m stud.datagen.mix_public export --out-dir "{WORK_DIR}/data/replay" --max-hours {REPLAY_HOURS}"""
        ),
        md(
            """## Step 2: Install matching `k2` CUDA wheel
`k2` must match Colab's exact PyTorch + CUDA versions. If Colab recently bumped PyTorch ahead of `k2` wheels, check the diagnostic printout below."""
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
    res = subprocess.run([sys.executable, "-m", "pip", "install", "-f", "https://k2-fsa.github.io/k2/cuda.html", "k2"])
    if res.returncode != 0:
        print("\\n[!] No prebuilt k2 wheel matched this Colab torch+cuda version.")
        print("Paste the 'Looking for k2 matching ...' line above into chat and I'll pin the matching wheel.")
        raise SystemExit(1)
    import k2
    print("Installed k2:", k2.__version__)"""
        ),
        md("## Step 3: Download TinyASR float32 checkpoint (`en-ru-uk`) & build Lhotse cuts"),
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
        md("## Step 4: Fine-tune Zipformer+TDT"),
        code(
            """START_STEP = 1000  #@param {type:"integer"}
END_STEP = 3500    #@param {type:"integer"}
COOLDOWN = 1000    #@param {type:"integer"}
MAX_DURATION = 400 #@param {type:"integer"}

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
        md("## Step 5: Average cooldown checkpoints, run INT4 QAT, export `stud-stua-en.tzf.gz`"),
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
        md("## Step 6: Build native `libtinyasr.so` & generate real TinyASR transcripts for Notebook 03"),
        code(
            """!which cargo || (curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y)
os.environ["PATH"] = f"{Path.home()}/.cargo/bin:" + os.environ["PATH"]
!bash /content/stud-stua/stud/asr/build_native.sh "{WORK_DIR}/libtinyasr.so"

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
            f"""# 03 — Fine-Tune FunctionGemma-270M for Unified STUD + STUA

Fine-tunes [`google/functiongemma-270m-it`](https://huggingface.co/google/functiongemma-270m-it) directly from [`{HF_DATASET_DEFAULT}`](https://huggingface.co/datasets/{HF_DATASET_DEFAULT}) (or your real TinyASR-noisified splits from Notebook 02 if already on Drive) so a single 270M model handles both:
- **STUD** (Speech to Useful Data) → typed JSON records
- **STUA** (Speech to Useful Actions) → validated function calls
- **Custom pluggable schemas & tools** dropped into the prompt at runtime

**You can run this notebook FIRST (~15 min on a T4 or L4 GPU)!**
Only needs your **`HF_TOKEN`** (accept license at https://huggingface.co/google/functiongemma-270m-it)."""
        ),
        code(
            """import getpass, os, torch
from pathlib import Path

USE_DRIVE = True  #@param {type:"boolean"}
HF_DATASET = "N4labs/stud-stua-synth-en"  #@param {type:"string"}
WORK_DIR = Path("/content/drive/MyDrive/stud-stua-work") if USE_DRIVE else Path("/content/stud-stua-work")
if USE_DRIVE:
    from google.colab import drive
    drive.mount("/content/drive")
WORK_DIR.mkdir(parents=True, exist_ok=True)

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
print("GPU:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU")
assert torch.cuda.is_available(), "Switch to GPU: tap ▾ next to Connect -> Change runtime type -> T4 or L4 GPU -> Save." """
        ),
        code(
            """REPO_DIR = Path("/content/stud-stua")
if not REPO_DIR.exists():
    !git clone https://github.com/n4labsai/stud-stua.git /content/stud-stua
else:
    !git -C /content/stud-stua pull --ff-only
!pip install -q -e "/content/stud-stua[nlu]"

from huggingface_hub import login, snapshot_download
login(token=os.environ["HF_TOKEN"])

# Pull pre-generated STUD/STUA dataset from Hugging Face if not already on Drive
if not (WORK_DIR / "data/sft/sft_train.jsonl").exists() and not (WORK_DIR / "data/text_asr/train.jsonl").exists():
    snapshot_download(repo_id=HF_DATASET, repo_type="dataset", local_dir=str(WORK_DIR / "data"))
print("Data ready under:", WORK_DIR / "data")"""
        ),
        md("## Step 1: Prepare unified STUD + STUA SFT splits\nRebuilds SFT splits if real TinyASR transcripts from Notebook 02 exist; otherwise uses the pre-built `sft/` splits downloaded from Hugging Face."),
        code(
            """sft_train = WORK_DIR / "data/sft/sft_train.jsonl"
asr_train = WORK_DIR / "data/text_asr/train.jsonl"
if asr_train.exists() and (not sft_train.exists() or asr_train.stat().st_mtime > sft_train.stat().st_mtime):
    !python3 -m stud.nlu.dataset \\
      --registry /content/stud-stua/registry \\
      --in-dir "{WORK_DIR}/data/text_asr" \\
      --out-dir "{WORK_DIR}/data/sft" \\
      --asr-noisy-ratio 0.70

for split in ("train", "val", "test"):
    p = WORK_DIR / f"data/sft/sft_{split}.jsonl"
    print(f"sft_{split}.jsonl:", sum(1 for _ in p.open()), "examples")"""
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
            f"""# 04 — End-to-End Evaluation, Browser ONNX Export & Hugging Face Upload

1. Evaluates your fine-tuned **FunctionGemma-270M** (STUD + STUA) — plus **TinyASR baseline vs fine-tuned** if Notebook 02 was run.
2. Exports fine-tuned FunctionGemma-270M to **Transformers.js v4 ONNX** (`fp16` + `q8`).
3. Uploads everything cleanly under your Hugging Face account (`N4labs`):
   - `N4labs/stud-stua-functiongemma-270m`
   - `N4labs/stud-stua-asr-en` *(if Notebook 02 finished)*
   - `N4labs/stud-stua-demo` *(live 100% browser Space!)*"""
        ),
        code(
            """import getpass, os
from pathlib import Path

USE_DRIVE = True  #@param {type:"boolean"}
HF_DATASET = "N4labs/stud-stua-synth-en"  #@param {type:"string"}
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

from huggingface_hub import HfApi, login, snapshot_download
login(token=os.environ["HF_TOKEN"])
HF_USER = HfApi().whoami()["name"]
print("Authenticated Hugging Face user:", HF_USER)

if not (WORK_DIR / "data/text/test.jsonl").exists():
    snapshot_download(repo_id=HF_DATASET, repo_type="dataset", local_dir=str(WORK_DIR / "data"))"""
        ),
        md("## Step 1: Evaluate STUD + STUA (and TinyASR if built in Notebook 02)"),
        code(
            """EVAL_LIMIT = 100  #@param {type:"integer"}
asr_args = []
if (WORK_DIR / "outputs/asr/stud-stua-en.tzf.gz").exists() and (WORK_DIR / "libtinyasr.so").exists():
    TINYASR_DIR = Path("/content/work/tinyasr_hf")
    if not (TINYASR_DIR / "models/silero_vad.onnx.gz").exists():
        !python3 -m stud.asr.prepare_tinyasr download --work-dir /content/work --pack en-ru-uk
    asr_args = [
        f'--audio-dir "{WORK_DIR}/data/audio/test"',
        f'--asr-baseline "{TINYASR_DIR}/models/en-ru-uk.tzf.gz"',
        f'--asr-finetuned "{WORK_DIR}/outputs/asr/stud-stua-en.tzf.gz"',
        f'--vad "{TINYASR_DIR}/models/silero_vad.onnx.gz"',
        f'--lib "{WORK_DIR}/libtinyasr.so"',
    ]

extra = " ".join(asr_args)
!python3 -m stud.eval.evaluate \\
  --test-jsonl "{WORK_DIR}/data/text/test.jsonl" \\
  --registry /content/stud-stua/registry \\
  --nlu-model "{WORK_DIR}/outputs/nlu/final" \\
  --limit {EVAL_LIMIT} \\
  --out-dir "{WORK_DIR}/outputs/eval" {extra}"""
        ),
        md("## Step 2: Export FunctionGemma-270M to ONNX (`fp16` + `q8`) for Transformers.js"),
        code(
            """!python3 -m stud.export.export_onnx \\
  --model-dir "{WORK_DIR}/outputs/nlu/final" \\
  --out-dir "{WORK_DIR}/outputs/nlu_onnx"

!ls -lh "{WORK_DIR}/outputs/nlu_onnx/onnx" """
        ),
        md("## Step 3: Publish models & live browser demo Space to Hugging Face"),
        code(
            """PRIVATE_REPOS = False  #@param {type:"boolean"}

flags = ["--private"] if PRIVATE_REPOS else []
asr_arg = f'--asr-dir "{WORK_DIR}/outputs/asr"' if (WORK_DIR / "outputs/asr/stud-stua-en.tzf.gz").exists() else ""

!python3 -m stud.export.upload_hf \\
  {asr_arg} \\
  --nlu-dir "{WORK_DIR}/outputs/nlu/final" \\
  --nlu-onnx-dir "{WORK_DIR}/outputs/nlu_onnx" \\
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
