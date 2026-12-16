#!/usr/bin/env bash
# scripts/setup.sh — One-command build + model download for pf (OpenAI Privacy Filter + ANE Engram Cascade).
# Works with zero Python dependencies (uses hf CLI if available, else pure curl).
set -euo pipefail

MODEL_DIR="${PF_MODEL:-model}"
HF_BASE_REPO="${PF_BASE_REPO:-openai/privacy-filter}"
HF_ANE_REPO="${PF_ANE_REPO:-ctrltokyo/privacy-filter-ane-engram}"
TIKTOKEN_URL="https://openaipublic.blob.core.windows.net/encodings/o200k_base.tiktoken"
SKIP_BUILD=0
SKIP_ANE=0

for arg in "$@"; do
    case "$arg" in
        --model-dir=*) MODEL_DIR="${arg#*=}" ;;
        --no-build)    SKIP_BUILD=1 ;;
        --no-ane)      SKIP_ANE=1 ;;
        -h|--help)
            cat <<EOF
Usage: $0 [--model-dir=DIR] [--no-build] [--no-ane]

Downloads OpenAI Privacy Filter weights (openai/privacy-filter), o200k_base.tiktoken,
and (on Apple Silicon) the prebuilt ANE Engram Conformal Cascade ($HF_ANE_REPO),
then builds ./pf and runs a smoke test.
EOF
            exit 0
            ;;
    esac
done

download_file() {
    local url="$1" dst="$2"
    if [ -s "$dst" ]; then
        return 0
    fi
    mkdir -p "$(dirname "$dst")"
    echo "  -> Downloading $(basename "$dst")..."
    curl -fL --retry 3 --progress-bar "$url" -o "$dst.tmp"
    mv "$dst.tmp" "$dst"
}

echo "==> [1/4] Checking build..."
if [ "$SKIP_BUILD" -eq 0 ] && [ -f Makefile ]; then
    make -j"$(sysctl -n hw.ncpu 2>/dev/null || nproc 2>/dev/null || echo 4)"
fi

mkdir -p "$MODEL_DIR"

echo "==> [2/4] Fetching base 1.5B MoE weights ($HF_BASE_REPO -> $MODEL_DIR)..."
if [ ! -s "$MODEL_DIR/config.json" ] || [ ! -s "$MODEL_DIR/model.safetensors" ]; then
    if command -v hf >/dev/null 2>&1; then
        hf download "$HF_BASE_REPO" original/config.json original/model.safetensors --local-dir "$MODEL_DIR"
        [ -f "$MODEL_DIR/original/config.json" ] && mv -f "$MODEL_DIR/original/config.json" "$MODEL_DIR/config.json"
        [ -f "$MODEL_DIR/original/model.safetensors" ] && mv -f "$MODEL_DIR/original/model.safetensors" "$MODEL_DIR/model.safetensors"
        rmdir "$MODEL_DIR/original" 2>/dev/null || true
    else
        download_file "https://huggingface.co/$HF_BASE_REPO/resolve/main/original/config.json" "$MODEL_DIR/config.json"
        download_file "https://huggingface.co/$HF_BASE_REPO/resolve/main/original/model.safetensors" "$MODEL_DIR/model.safetensors"
    fi
else
    echo "  -> Base weights already present in $MODEL_DIR"
fi

download_file "$TIKTOKEN_URL" "$MODEL_DIR/o200k_base.tiktoken"

OS="$(uname -s)"
ARCH="$(uname -m)"
if [ "$SKIP_ANE" -eq 0 ] && [ "$OS" = "Darwin" ] && [ "$ARCH" = "arm64" ]; then
    echo "==> [3/4] Fetching Apple Silicon ANE Engram Cascade ($HF_ANE_REPO -> $MODEL_DIR)..."
    if [ ! -s "$MODEL_DIR/pf_screener.json" ] || [ ! -s "$MODEL_DIR/pf_screener_engram.q8" ] || [ ! -d "$MODEL_DIR/pf_screener_b1.mlmodelc" ]; then
        if command -v hf >/dev/null 2>&1; then
            hf download "$HF_ANE_REPO" --local-dir "$MODEL_DIR" --exclude "README.md"
        else
            ANE_FILES=(
                "pf_screener.json"
                "pf_screener_canon.u32"
                "pf_screener_emb.f16"
                "pf_screener_engram.q8"
                "pf_screener_b1.mlmodelc/metadata.json"
                "pf_screener_b1.mlmodelc/model.mil"
                "pf_screener_b1.mlmodelc/coremldata.bin"
                "pf_screener_b1.mlmodelc/analytics/coremldata.bin"
                "pf_screener_b1.mlmodelc/weights/weight.bin"
                "pf_screener_b16.mlmodelc/metadata.json"
                "pf_screener_b16.mlmodelc/model.mil"
                "pf_screener_b16.mlmodelc/coremldata.bin"
                "pf_screener_b16.mlmodelc/analytics/coremldata.bin"
                "pf_screener_b16.mlmodelc/weights/weight.bin"
            )
            for f in "${ANE_FILES[@]}"; do
                download_file "https://huggingface.co/$HF_ANE_REPO/resolve/main/$f" "$MODEL_DIR/$f"
            done
        fi
    else
        echo "  -> ANE Engram Cascade assets already present in $MODEL_DIR"
    fi
else
    echo "==> [3/4] Skipping ANE cascade (non-Apple-Silicon host or --no-ane)"
fi

echo "==> [4/4] Running smoke test..."
PF_BIN="./pf"
if [ ! -x "$PF_BIN" ] && command -v pf >/dev/null 2>&1; then
    PF_BIN="$(command -v pf)"
fi
if [ -x "$PF_BIN" ]; then
    OUT="$("$PF_BIN" --model "$MODEL_DIR" "Call Maya Chen at +1 (415) 555-0124 or maya@example.com")"
    echo "  -> Output: $OUT"
fi

echo ""
echo "Ready! Start the HTTP server / OpenAI & Anthropic reverse proxy:"
echo "  $PF_BIN --model $MODEL_DIR --serve 8080"
