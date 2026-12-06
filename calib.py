#!/usr/bin/env python3
"""Build a calibration set and a separate held-out set for one model.

Mixes text from the model's own training or eval files with a general slice of FineWeb-Edu (ODC-By),
then splits it deterministically. Writes calibration.txt, heldout.txt and manifest.json.

usage: calib.py OUT_DIR [--own FILE ...] [--chars 400000] [--heldout-chars 120000] [--own-share 0.5] [--seed 0]
FILE can be .txt, .json or .jsonl, optionally .gz; every string value of 40+ characters is used.
"""
import argparse
import gzip
import hashlib
import json
import random
import urllib.request
from pathlib import Path

GENERAL = ("HuggingFaceFW/fineweb-edu", "sample-10BT", "train")
ROWS = "https://datasets-server.huggingface.co/rows?dataset={}&config={}&split={}&offset={}&length=100"


def strings(value, out):
    """Collect every string of 40+ characters from nested JSON."""
    if isinstance(value, str):
        if len(value.strip()) >= 40:
            out.append(value.strip())
    elif isinstance(value, dict):
        for v in value.values():
            strings(v, out)
    elif isinstance(value, list):
        for v in value:
            strings(v, out)
    return out


def read_own(path):
    path = Path(path)
    raw = path.read_bytes()
    if path.suffix == ".gz":
        raw, path = gzip.decompress(raw), path.with_suffix("")
    text = raw.decode(errors="replace")
    if path.suffix == ".jsonl":
        out = []
        for line in text.splitlines():
            if line.strip():
                strings(json.loads(line), out)
        return out
    if path.suffix == ".json":
        return strings(json.loads(text), [])
    return [p.strip() for p in text.split("\n\n") if len(p.strip()) >= 40]


def general_rows(offset, count):
    docs = []
    while len(docs) < count:
        url = ROWS.format(*GENERAL, offset)
        with urllib.request.urlopen(url, timeout=60) as r:
            rows = json.load(r)["rows"]
        if not rows:
            break
        docs += [row["row"]["text"] for row in rows]
        offset += 100
    return docs[:count]


def take(docs, chars):
    """Whole documents until the character budget is reached (the last one is cut)."""
    out, used = [], 0
    for d in docs:
        if used >= chars:
            break
        d = d[: chars - used]
        out.append(d)
        used += len(d)
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("--own", nargs="*", default=[])
    p.add_argument("--chars", type=int, default=400_000)
    p.add_argument("--heldout-chars", type=int, default=120_000)
    p.add_argument("--own-share", type=float, default=0.5)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    rng = random.Random(a.seed)

    own = [s for f in a.own for s in read_own(f)]
    own = list(dict.fromkeys(own))  # exact duplicates add nothing
    rng.shuffle(own)
    share = a.own_share if own else 0.0
    total = a.chars + a.heldout_chars

    # The held-out set comes first in both pools, so calibration never sees it.
    n_own_held = int(len(own) * a.heldout_chars / total)
    own_held, own_cal = own[:n_own_held], own[n_own_held:]
    general = general_rows(offset=a.seed * 1000, count=max(50, int(total * (1 - share) / 1500)))
    rng.shuffle(general)
    n_gen_held = int(len(general) * a.heldout_chars / total)
    gen_held, gen_cal = general[:n_gen_held], general[n_gen_held:]

    cal = take(own_cal, int(a.chars * share)) + take(gen_cal, a.chars - int(a.chars * share))
    held = take(own_held, int(a.heldout_chars * share)) + take(gen_held, a.heldout_chars - int(a.heldout_chars * share))
    rng.shuffle(cal)
    rng.shuffle(held)

    a.out.mkdir(parents=True, exist_ok=True)
    files = {"calibration.txt": "\n\n".join(cal), "heldout.txt": "\n\n".join(held)}
    for name, text in files.items():
        (a.out / name).write_text(text)
    manifest = {
        "seed": a.seed,
        "own_sources": [str(Path(f).name) for f in a.own],
        "own_share": share,
        "general_source": {"dataset": GENERAL[0], "config": GENERAL[1], "split": GENERAL[2],
                           "offset": a.seed * 1000, "license": "ODC-By 1.0"},
        "files": {n: {"chars": len(t), "sha256": hashlib.sha256(t.encode()).hexdigest()} for n, t in files.items()},
    }
    (a.out / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(json.dumps(manifest["files"]))


if __name__ == "__main__":
    main()
