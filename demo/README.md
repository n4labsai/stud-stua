---
title: STUD / STUA — On-Device Voice
emoji: 🎙️
colorFrom: blue
colorTo: indigo
sdk: static
pinned: false
license: apache-2.0
---

# STUD / STUA — On-Device Browser Demo

Runs **100% locally in your browser** (no audio or text leaves your device):
- **STT (Stage A):** Telegram `TinyASR` INT4 WebAssembly (~32 MiB)
- **STUD / STUA (Stage B):** Fine-tuned `FunctionGemma-270M` via Transformers.js v4 (WebGPU / WASM)

Edit schemas or tools live in the browser to test pluggable custom domains.
