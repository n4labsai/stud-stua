"""Export fine-tuned FunctionGemma-270M to browser/on-device ONNX (Transformers.js v4 layout).

Produces:
- `onnx/model.onnx` (FP32)
- `onnx/model_fp16.onnx` (recommended for WebGPU & WASM: preserves exact 270M tool syntax)
- `onnx/model_quantized.onnx` (dynamic INT8, ~288 MB for compact CPU deployment)

Copies tokenizer + config files to `out_dir` so Transformers.js can load the folder directly.
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path


def export_to_onnx(model_dir: Path, out_dir: Path, make_fp16: bool = True, make_q8: bool = True) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    onnx_dir = out_dir / "onnx"
    onnx_dir.mkdir(parents=True, exist_ok=True)

    # Use optimum-cli for clean Gemma3 causal LM with KV-cache (`text-generation-with-past`)
    cmd = [
        sys.executable, "-m", "optimum.exporters.onnx",
        "--model", str(model_dir),
        "--task", "text-generation-with-past",
        "--dtype", "fp32",
        str(out_dir),
    ]
    print("Exporting ONNX:", " ".join(cmd))
    subprocess.run(cmd, check=True)

    # Move generated *.onnx / *.onnx_data into onnx/ subfolder expected by Transformers.js
    for f in list(out_dir.glob("*.onnx*")):
        target = onnx_dir / f.name
        if target.exists():
            target.unlink()
        shutil.move(str(f), str(target))

    base_onnx = onnx_dir / "model.onnx"
    if not base_onnx.exists():
        raise FileNotFoundError(f"Expected exported model at {base_onnx}")

    if make_fp16:
        try:
            import onnx
            from onnxconverter_common import float16

            print("Converting ONNX to FP16 (recommended for Transformers.js WebGPU/WASM)...")
            m = onnx.load(str(base_onnx), load_external_data=True)
            m_fp16 = float16.convert_float_to_float16(m, keep_io_types=True)
            fp16_path = onnx_dir / "model_fp16.onnx"
            onnx.save_model(
                m_fp16,
                str(fp16_path),
                save_as_external_data=True,
                all_tensors_to_one_file=True,
                location="model_fp16.onnx_data",
            )
            print(f"Saved {fp16_path}")
        except Exception as exc:
            print(f"[warn] FP16 conversion skipped ({exc}). Install `onnxconverter-common` to enable.")

    if make_q8:
        try:
            from onnxruntime.quantization import QuantType, quantize_dynamic

            q8_path = onnx_dir / "model_quantized.onnx"
            print("Quantizing ONNX to dynamic INT8 (~288 MB)...")
            quantize_dynamic(
                model_input=str(base_onnx),
                model_output=str(q8_path),
                weight_type=QuantType.QUInt8,
                use_external_data_format=True,
            )
            print(f"Saved {q8_path}")
        except Exception as exc:
            print(f"[warn] INT8 quantization skipped ({exc}).")

    # Ensure tokenizer/config files live at out_dir root
    for fname in (
        "config.json",
        "generation_config.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "special_tokens_map.json",
        "chat_template.jinja",
    ):
        src = model_dir / fname
        dst = out_dir / fname
        if src.exists() and not dst.exists():
            shutil.copy2(src, dst)

    print(f"Transformers.js ONNX package ready at {out_dir}")
    return out_dir


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model-dir", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, default=Path("outputs/nlu_onnx"))
    p.add_argument("--no-fp16", action="store_true")
    p.add_argument("--no-q8", action="store_true")
    a = p.parse_args()

    export_to_onnx(a.model_dir, a.out_dir, make_fp16=not a.no_fp16, make_q8=not a.no_q8)


if __name__ == "__main__":
    main()
