#!/usr/bin/env python3
"""Print llama-quantize arguments for a dynamic quant: TYPE plus per-tensor upgrades.

usage: recipe.py TYPE MODEL.gguf
The upgrades follow the usual sensitivity order: embeddings and output, attention V, FFN down,
and the first and last two blocks get one or two steps more precision than TYPE gives them.
"""
import re
import sys

import gguf

UP = {  # type: (embedding, output, attn_v, ffn_down, edge blocks)
    "Q3_K_M": ("q5_k", "q6_k", "q5_k", "q4_k", "q5_k"),
    "Q4_K_M": ("q6_k", "q8_0", "q6_k", "q5_k", "q6_k"),
    "Q5_K_M": ("q8_0", "q8_0", "q8_0", "q6_k", "q8_0"),
}


def block_count(path):
    r = gguf.GGUFReader(path)
    arch = bytes(r.fields["general.architecture"].parts[-1]).decode()
    f = r.fields[f"{arch}.block_count"]
    return int(f.parts[-1][0])


# k-quants need rows that are a multiple of 256; these keep about the same bits with 32-wide blocks.
FALLBACK = {"q4_k": "q5_0", "q5_k": "q5_1", "q6_k": "q8_0", "q8_0": "q8_0"}


def fits(path, pattern, qtype):
    """qtype if every tensor matching pattern can hold it, else its 32-block fallback."""
    if not qtype.endswith("_k"):
        return qtype
    rx = re.compile(pattern)
    rows = [int(x.shape[0]) for x in gguf.GGUFReader(path).tensors if rx.search(x.name)]
    return qtype if all(r % 256 == 0 for r in rows) else FALLBACK[qtype]


def args(t, path):
    emb, out, v, down, edge = UP[t]
    n = block_count(path)
    edges = "|".join(str(i) for i in sorted({0, 1, n - 2, n - 1}))
    edge_rx = rf"blk\.({edges})\.(attn_.*|ffn_.*)"
    a = ["--token-embedding-type", fits(path, r"^token_embd\.", emb),
         "--output-tensor-type", fits(path, r"^(output|token_embd)\.weight", out)]
    # Edge blocks first: llama.cpp applies the first pattern that matches a tensor name.
    a += ["--tensor-type", f"{edge_rx}={fits(path, edge_rx, edge)}"]
    a += ["--tensor-type", f"attn_v={fits(path, 'attn_v', v)}", "--tensor-type", f"ffn_down={fits(path, 'ffn_down', down)}"]
    return a


if __name__ == "__main__":
    print(" ".join(args(sys.argv[1], sys.argv[2])))
