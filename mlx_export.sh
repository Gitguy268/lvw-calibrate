#!/bin/sh
# MLX 4-bit and 8-bit versions of a Hugging Face model, each checked with a short greedy generation.
#
# usage: mlx_export.sh HF_MODEL_DIR_OR_ID OUT_DIR [lm|vlm]      (run inside a venv with mlx-lm / mlx-vlm)
set -eu
src=$1 out=$2 kind=${3:-lm}
py=${PYTHON:-python3}
for bits in 4 8; do
    dest="$out/mlx-${bits}bit"
    if [ ! -f "$dest/config.json" ]; then
        if [ "$kind" = vlm ]; then
            "$py" -m mlx_vlm convert --hf-path "$src" --mlx-path "$dest" -q --q-bits "$bits"
        else
            "$py" -m mlx_lm convert --hf-path "$src" --mlx-path "$dest" -q --q-bits "$bits"
        fi
    fi
    if [ "$kind" = vlm ]; then
        "$py" -m mlx_vlm generate --model "$dest" --prompt "The capital of France is" --max-tokens 16 --temperature 0 > "$dest.smoke.txt" 2>&1
    else
        "$py" -m mlx_lm generate --model "$dest" --prompt "The capital of France is" --max-tokens 16 --temp 0 > "$dest.smoke.txt" 2>&1
    fi
    echo "mlx-${bits}bit: $(tr '\n' ' ' < "$dest.smoke.txt" | cut -c1-200)"
done
