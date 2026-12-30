#!/usr/bin/env bash
# Build libtinyasr.so from https://github.com/dkaraush/tinyasr without downloading 2.6 GB of LFS model packs.
set -euo pipefail

OUT_SO="${1:-$PWD/work/libtinyasr.so}"
SRC_DIR="${2:-/tmp/tinyasr-src}"

mkdir -p "$(dirname "$OUT_SO")"

if [[ ! -d "$SRC_DIR/.git" ]]; then
  # Skip large model packs — we download only en-ru-uk + silero_vad from Hugging Face
  GIT_LFS_SKIP_SMUDGE=1 git clone --depth 1 --filter=blob:limit=1m \
    https://github.com/dkaraush/tinyasr.git "$SRC_DIR"
fi

pushd "$SRC_DIR" >/dev/null
# Build staticlib with C API + PIC so we can wrap it cleanly into a Python-loadable .so
RUSTFLAGS="-C relocation-model=pic" cargo build --release --features c-api
gcc -shared -o "$OUT_SO" \
  -Wl,--whole-archive target/release/libtinyasr.a -Wl,--no-whole-archive \
  -lm -lpthread -ldl
popd >/dev/null

echo "Built $OUT_SO ($(du -h "$OUT_SO" | cut -f1))"
