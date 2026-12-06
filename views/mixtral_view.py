"""Make a Mixtral copy of a K2-Horizon MoE checkpoint for optimum-intel, which has no k2_horizon exporter.

usage: mixtral_view.py HF_DIR OUT_DIR     -> exits 2 if the model is not a plain K2-Horizon MoE
K2-Horizon MoE (no qk-norm, no shared experts, no MoVA, every layer sparse) is Mixtral math: a softmax
router whose top-k weights are renormalised, over SwiGLU experts. Only tensor names and config change.
"""
import json
import sys
from pathlib import Path

from safetensors.torch import load_file, save_file

src, out = Path(sys.argv[1]).resolve(), Path(sys.argv[2])
cfg = json.loads((src / "config.json").read_text())
plain = (cfg.get("model_type") == "k2_horizon" and cfg.get("num_experts", 0) > 0 and not cfg.get("query_key_norm")
         and not cfg.get("num_shared_experts") and not cfg.get("mova_num_experts") and not cfg.get("mlp_only_layers")
         and cfg.get("decoder_sparse_step", 1) == 1 and cfg.get("norm_topk_prob", True) and not cfg.get("attention_gate_func"))
if not plain:
    sys.exit(2)
out.mkdir(parents=True, exist_ok=True)
NAMES = {".mlp.gate.weight": ".block_sparse_moe.gate.weight", "gate_proj": "w1", "down_proj": "w2", "up_proj": "w3"}


def rename(k):
    if ".mlp.gate.weight" in k:
        return k.replace(".mlp.gate.weight", NAMES[".mlp.gate.weight"])
    if ".mlp.experts." in k:
        k = k.replace(".mlp.experts.", ".block_sparse_moe.experts.")
        for a in ("gate_proj", "down_proj", "up_proj"):
            k = k.replace(a, NAMES[a])
    return k


index = {}
for f in sorted(src.glob("*.safetensors")):
    tensors = {rename(k): v for k, v in load_file(f).items()}
    save_file(tensors, out / f.name, metadata={"format": "pt"})
    index |= {k: f.name for k in tensors}
(out / "model.safetensors.index.json").write_text(json.dumps({"metadata": {}, "weight_map": index}, indent=1))
for f in src.iterdir():
    if f.is_file() and f.suffix not in (".safetensors", ".py") and f.name not in ("config.json", "model.safetensors.index.json") \
            and not (out / f.name).exists():
        (out / f.name).symlink_to(f)
cfg.update(model_type="mixtral", architectures=["MixtralForCausalLM"], num_local_experts=cfg["num_experts"],
           intermediate_size=cfg["moe_intermediate_size"], router_aux_loss_coef=0.0, sliding_window=None)
cfg.pop("auto_map", None)
assert all(".mlp." not in k for k in index), "unrenamed mlp tensor"
(out / "config.json").write_text(json.dumps(cfg, indent=2))
print("mixtral view:", out, len(index), "tensors")
