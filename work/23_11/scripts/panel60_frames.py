"""Panel60 replication: build (and cache) the validation and test frames for every run the scoring needs.

One (dataset, run) at a time through azt1d.uq_frames.frames, which caches each under data/processed/frames/,
so a rerun skips what is built. Runs: panel60_<Src>_cnn_lstm_rep and panel60_<Src>_temporal_mlp_rep on
"panel60:<Src>"; with --reuse-original also the original panel_<Src>_*_v0 frames on "panel:<Src>" (cached by
the 11ds run). Prints patients per run so the scoring step can be checked against the training summaries.

Run:    python work/23_11/scripts/panel60_frames.py [--reuse-original]
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = next(p for p in Path(__file__).resolve().parents if (p / "pyproject.toml").exists())
sys.path.insert(0, str(ROOT / "src"))

import torch  # noqa: E402

from azt1d import uq_frames  # noqa: E402

torch.set_num_threads(2)
PANEL = ["Loop", "DCLP3", "DCLP5", "PEDAP", "Flair", "IOBP2", "ReplaceBG", "BrisT1D"]
CKPT = ROOT / "data" / "processed" / "checkpoints"


def avail_mb() -> int:
    for line in open("/proc/meminfo"):
        if line.startswith("MemAvailable:"):
            return int(line.split()[1]) // 1024
    return -1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reuse-original", action="store_true")
    a = ap.parse_args()
    t0 = time.time()
    for s in PANEL:
        jobs = [(f"panel60:{s}", f"panel60_{s}_{arch}_rep") for arch in ("cnn_lstm", "temporal_mlp")]
        if a.reuse_original:
            jobs += [(f"panel:{s}", f"panel_{s}_{arch}_v0") for arch in ("cnn_lstm", "temporal_mlp")]
        for name, run in jobs:
            if not (CKPT / run).is_dir() or not any((CKPT / run).glob("subject_*.pt")):
                print(f"{name} {run}: no checkpoints, skipped", flush=True)
                continue
            ts = time.time()
            cached = uq_frames.cache_path(name, run).exists()
            v, t = uq_frames.frames(name, run)
            print(f"{name} {run}: {'cached' if cached else 'built'}, {v.subject_id.nunique()} patients, "
                  f"{len(v)} val / {len(t)} test windows ({time.time() - ts:.0f}s; available memory {avail_mb()} MB; "
                  f"total {time.time() - t0:.0f}s)", flush=True)
            del v, t


if __name__ == "__main__":
    main()
