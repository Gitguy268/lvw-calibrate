<div align="center">

# lvw-calibrate

Calibration sets, imatrix "dynamic" GGUF quants, MLX and OpenVINO exports, and a LoRA recipe for small models.

[![CI](https://github.com/Gitguy268/lvw-calibrate/actions/workflows/ci.yml/badge.svg)](https://github.com/Gitguy268/lvw-calibrate/actions/workflows/ci.yml)
[![License](https://img.shields.io/badge/license-MIT-blue)](LICENSE)

</div>

I use these scripts for the models on my [Hugging Face page](https://huggingface.co/Lucasgitguy-co). Each model repo there has a `calibration/` folder with the exact files and commands this toolkit produced for it, and a `training/` folder with the recipe.

| Script | What it does |
|---|---|
| `calib.py` | Builds `calibration.txt` and a separate `heldout.txt` from the model's own training or eval files plus a FineWeb-Edu slice, and records sources, seed and SHA-256 in `manifest.json` |
| `dyn_quant.sh` | Builds an imatrix from `calibration.txt`, makes dynamic Q3_K_M / Q4_K_M / Q5_K_M quants, and compares each with the plain quant of the same name on `heldout.txt` (KL divergence from BF16, perplexity, same top token). A dynamic quant is kept only if its KL divergence is lower |
| `recipe.py` | The per-tensor upgrades for the dynamic quants: embeddings, output, attention V, FFN down and the first and last two blocks get more bits. Falls back to 32-wide block types where a tensor's rows don't fit k-quants |
| `mlx_export.sh` | MLX 4-bit and 8-bit with mlx-lm or mlx-vlm, plus a greedy smoke test |
| `ov_export.sh` | OpenVINO int4 (NNCF data-aware AWQ and scale estimation, with fallbacks) and int8 through optimum-intel, plus a smoke test |
| `training/lora_mlx.sh`, `training/lora_peft.py` | LoRA fine-tuning with mlx-lm on a Mac, or PEFT on a CUDA GPU |

## Install

You need [llama.cpp](https://github.com/ggml-org/llama.cpp) (`brew install llama.cpp`) and Python 3.12. I keep OpenVINO in its own environment, because optimum-intel pins a different transformers version than mlx-vlm.

```sh
python3.12 -m venv ~/.venvs/calib && ~/.venvs/calib/bin/pip install huggingface_hub gguf mlx-lm mlx-vlm
python3.12 -m venv ~/.venvs/ov && ~/.venvs/ov/bin/pip install "optimum-intel[openvino]" nncf
```

## Use

```sh
P=~/.venvs/calib/bin/python
$P calib.py out/calib --own train.jsonl eval.jsonl
PYTHON=$P sh dyn_quant.sh model-BF16.gguf out/calib out/gguf        # BF16 GGUF from llama.cpp's convert_hf_to_gguf.py
PYTHON=$P sh mlx_export.sh path/to/hf-model out/mlx                  # add "vlm" for vision models
PYTHON=~/.venvs/ov/bin/python sh ov_export.sh path/to/hf-model out/ov
```

`CHUNKS` sets the imatrix chunk count (default 200) and `KLD_CHUNKS` the evaluation chunks (default 32). The KL divergence baseline file is deleted at the end, because it reaches several GB for models with large vocabularies.

## Results on wiki-model

[wiki-model](https://huggingface.co/Lucasgitguy-co/wiki-model) (SmolLM2-135M, 576 hidden), 32 held-out chunks of 512 tokens:

| Quant | Size | KL divergence | Same top token | Perplexity |
|---|---:|---:|---:|---:|
| plain Q4_K_M | 100.6 MiB | 0.0509 | 87.8% | 25.98 |
| dynamic Q4_K_M | 106.2 MiB | 0.0154 | 93.2% | 25.35 |
| plain Q5_K_M | 106.9 MiB | 0.0361 | 89.9% | 26.01 |
| dynamic Q5_K_M | 113.1 MiB | 0.0091 | 95.0% | 25.28 |

The dynamic Q4_K_M is smaller than the plain Q5_K_M and closer to F16. Results for bigger models are in each model's `calibration/results.json`.

## Models the converters don't know

mlx-lm and optimum-intel have no `k2_horizon` architecture. `views/` makes a copy they do know, without changing any weight values:

- `views/llama_view.py HF OUT` handles dense K2-Horizon. It changes only `config.json` to Llama and links the weights. It also copies `rope_parameters` to `rope_scaling`, because mlx-lm otherwise drops YaRN without telling you.
- `views/mixtral_view.py HF OUT` handles K2-Horizon MoE (top-k softmax router, no shared experts). It renames tensors to Mixtral's names.
- `views/view_check.py HF OUT` compares logits with the original code. It exits 1 when they differ by 0.01 or more.

| Model | Copy | Max logit difference | Top-1 agreement |
|---|---|---:|---:|
| K2-Horizon-0.9B-System1 | Llama | 0.0 | 1.000 |
| K2-Horizon-4x0.9B-MoE-heretic | Mixtral | 0.00003 | 1.000 |

## How this relates to Unsloth's GGUFs

Unsloth's Dynamic GGUFs use a per-layer recipe and a hand-picked calibration set that are not published, and a finished GGUF can't be turned into one. This is my own open version of the same idea: an imatrix plus per-tensor upgrades with stock llama.cpp, checked against the plain quant every time. It is not affiliated with Unsloth.

## Licence

MIT. The FineWeb-Edu slice in a calibration set is ODC-By 1.0 (HuggingFaceFW/fineweb-edu).
