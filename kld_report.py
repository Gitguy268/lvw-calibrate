#!/usr/bin/env python3
"""Parse llama-perplexity --kl-divergence logs.

usage: kld_report.py TYPE PLAIN.gguf DYN.gguf      -> one JSON entry for results.json
       kld_report.py --keep results.json OUT_DIR   -> delete dyn quants that did not beat the plain quant
"""
import json
import os
import re
import sys
from pathlib import Path


def stats(gguf_path):
    log = Path(str(gguf_path) + ".kld.log").read_text()
    def num(label):
        m = re.search(label + r"\s*:\s*([-0-9.]+)", log)
        return float(m.group(1)) if m else None
    return {"size_mib": round(os.path.getsize(gguf_path) / 2**20, 1), "ppl": num(r"Mean PPL\(Q\)"),
            "kld": num(r"Mean\s+KLD"), "same_top_p": num(r"Same top p")}


if sys.argv[1] == "--keep":
    results = json.loads(Path(sys.argv[2]).read_text())
    for t, r in results.items():
        if not r["keep"]:
            Path(r["dyn"]["file"]).unlink(missing_ok=True)
    sys.exit(0)

t, plain, dyn = sys.argv[1:4]
p, d = stats(plain), stats(dyn)
d["file"] = dyn
keep = p["kld"] is not None and d["kld"] is not None and d["kld"] < p["kld"]
print(f'"{t}": ' + json.dumps({"plain": p, "dyn": d, "keep": keep}))
