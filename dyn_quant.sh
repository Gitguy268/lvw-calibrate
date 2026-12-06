#!/bin/sh
# Imatrix + per-tensor "dynamic" GGUF quants, each checked against the plain quant of the same name.
#
# usage: dyn_quant.sh MODEL-BF16.gguf CALIB_DIR OUT_DIR [TYPES...]     (default types: Q3_K_M Q4_K_M Q5_K_M)
# CALIB_DIR holds calibration.txt and heldout.txt from calib.py. Needs llama-imatrix, llama-quantize, llama-perplexity.
# A dyn quant is kept only if its KL divergence from BF16 on heldout.txt is lower than the plain quant's.
set -euf  # -f: recipe patterns like attn_.* must not glob
src=$1 cal=$2 out=$3
shift 3
types=${*:-Q3_K_M Q4_K_M Q5_K_M}
name=$(basename "$src" .gguf); name=${name%-BF16}; name=${name%-F16}
mkdir -p "$out/work"
here=$(cd "$(dirname "$0")" && pwd)
ctx=${CTX:-512}
py=${PYTHON:-python3}  # needs the gguf package

# llama-imatrix saves partial files while it runs, so write to a temp name and rename when complete.
[ -f "$out/imatrix.gguf" ] || { llama-imatrix -m "$src" -f "$cal/calibration.txt" -o "$out/imatrix.partial.gguf" -c "$ctx" --chunks "${CHUNKS:-200}" -ngl 99 && mv "$out/imatrix.partial.gguf" "$out/imatrix.gguf"; }
[ -f "$out/work/base.kld" ] || llama-perplexity -m "$src" -f "$cal/heldout.txt" -c "$ctx" -ngl 99 --chunks "${KLD_CHUNKS:-32}" --kl-divergence-base "$out/work/base.kld" > "$out/work/base.log" 2>&1

results="$out/results.json"
echo "{" > "$results.tmp"
first=1
for t in $types; do
    plain="$out/work/$name-$t.gguf"
    dyn="$out/$name-dyn-$t.gguf"
    [ -f "$plain" ] || llama-quantize "$src" "$plain" "$t" > /dev/null 2>&1
    # shellcheck disable=SC2046  # recipe.py prints separate arguments without spaces inside them
    [ -f "$dyn" ] || llama-quantize --imatrix "$out/imatrix.gguf" $("$py" "$here/recipe.py" "$t" "$src") \
        "$src" "$dyn" "$t" > "$out/work/quant-$t.log" 2>&1
    for f in "$plain" "$dyn"; do
        llama-perplexity -m "$f" -c "$ctx" -ngl 99 --chunks "${KLD_CHUNKS:-32}" --kl-divergence-base "$out/work/base.kld" --kl-divergence > "$f.kld.log" 2>&1
    done
    [ $first = 1 ] || echo "," >> "$results.tmp"
    first=0
    "$py" "$here/kld_report.py" "$t" "$plain" "$dyn" >> "$results.tmp"
done
echo "}" >> "$results.tmp"
mv "$results.tmp" "$results"
"$py" "$here/kld_report.py" --keep "$results" "$out"
rm -f "$out/work/base.kld"  # several GB for large vocabularies
cat "$results"
