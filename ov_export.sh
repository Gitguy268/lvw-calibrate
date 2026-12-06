#!/bin/sh
# OpenVINO int4 (data-aware AWQ + scale estimation, NNCF) and int8 versions, each checked with a short generation.
#
# usage: ov_export.sh HF_MODEL_DIR_OR_ID OUT_DIR [TASK]     (run inside a venv with optimum-intel, nncf, openvino)
# int4 calibrates on wikitext2 through NNCF; set OV_DATASET to another optimum-intel dataset name if needed.
set -eu
src=$1 out=$2 task=${3:-text-generation-with-past}
py=${PYTHON:-python3}
here=$(cd "$(dirname "$0")" && pwd)
export_int4() {  # $1 = method name, rest = extra optimum-cli flags
    m=$1; shift
    rm -rf "$out/int4"
    "$py" -m optimum.commands.optimum_cli export openvino -m "$src" --task "$task" --trust-remote-code \
        --weight-format int4 "$@" "$out/int4" > "$out/int4-$m.log" 2>&1 && echo "$m" > "$out/int4-method.txt"
}
mkdir -p "$out"
if [ ! -f "$out/int4/openvino_model.xml" ]; then
    data="--dataset ${OV_DATASET:-wikitext2} --num-samples ${OV_SAMPLES:-64}"
    # NNCF's AWQ fails on some layer shapes; fall back to scale estimation, then to data-free int4.
    # shellcheck disable=SC2086
    export_int4 awq+scale-estimation --awq --scale-estimation $data ||
        export_int4 scale-estimation --scale-estimation $data ||
        export_int4 data-free
fi
if [ ! -f "$out/int8/openvino_model.xml" ]; then
    "$py" -m optimum.commands.optimum_cli export openvino -m "$src" --task "$task" --trust-remote-code --weight-format int8 "$out/int8"
fi
for v in int4 int8; do
    echo "$v: $("$py" "$here/ov_smoke.py" "$out/$v")"
done
