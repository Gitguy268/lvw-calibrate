"""Make a Llama view of a dense K2-Horizon checkpoint for tools that don't know k2_horizon (optimum-intel).

usage: llama_view.py HF_DIR OUT_DIR     -> exits 2 if the model is not dense k2_horizon
Dense K2-Horizon is Llama tensor for tensor (no q/k norm, YaRN rope), so only config.json changes;
weights and tokenizer are symlinked.
"""
import json
import sys
from pathlib import Path

src, out = Path(sys.argv[1]).resolve(), Path(sys.argv[2])
cfg = json.loads((src / "config.json").read_text())
if cfg.get("model_type") != "k2_horizon" or cfg.get("num_experts", 0) or cfg.get("query_key_norm"):
    sys.exit(2)
out.mkdir(parents=True, exist_ok=True)
for f in src.iterdir():
    if f.is_file() and f.name != "config.json" and not f.name.endswith(".py") and not (out / f.name).exists():
        (out / f.name).symlink_to(f)
cfg.update(model_type="llama", architectures=["LlamaForCausalLM"])
if "rope_parameters" in cfg:  # mlx-lm reads rope_scaling (transformers 4 name); without it YaRN is silently dropped
    cfg["rope_scaling"] = dict(cfg["rope_parameters"])
    cfg.setdefault("rope_theta", cfg["rope_parameters"].get("rope_theta", 10000.0))
cfg.pop("auto_map", None)
(out / "config.json").write_text(json.dumps(cfg, indent=2))
print("llama view:", out)
