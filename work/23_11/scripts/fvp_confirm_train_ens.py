"""Forecast vs prediction confirmation (brief 2, step 3): train the 5-member deep ensemble (F5) for H100 on the
280 new panel60 patients.

Exactly as the exploration's ensemble5 (work/12_10/scripts/train_baselines.py, deep-ensemble part): per patient,
5 CNN-LSTMs, each train_subject_model(dfs, epochs=30, seed=seed) with its defaults (architecture cnn_lstm,
batch 64, lr 1e-3, patience 5, plain MSE, best checkpoint by validation RMSE, 64/16/20 chronological split,
z-scoring on the training split only). Members k = 1..5, as ens1..ens5 there.

Seed, one per patient AND member, as pre-registered in work/HYPOTHESES.md (H100, commit 8b6cae4) and as the old
ensemble did it (train_baselines.py: zlib.crc32(f"{name}-ens{k}-{sid}".encode()) % 2**31, name = "azt1d",
"hupa_ucm", "ohiot1dm"):
    seed = zlib.crc32(f"{dataset}-ens{k}-{sid}".encode()) % 2**31,  dataset = "panel60:<Src>"
    e.g. "panel60:Loop-ens1-10014"

Patients: the panel60 patients not in data/processed/metabonet_panel/metadata.csv (7 studies, 40 each; BrisT1D
has none). Order: study, patient, member. Checkpoints: data/processed/checkpoints/panel60_<Src>_cnn_lstm_ens{k}_rep/
subject_<sid>.pt (written atomically), so a crashed run resumes where it stopped (loses at most one member).

Run:    nice -n 10 python work/23_11/scripts/fvp_confirm_train_ens.py
        nice -n 10 python work/23_11/scripts/fvp_confirm_train_ens.py --smoke <scratch_dir>
                (the first new panel60:Loop patient, runs panel60_Loop_cnn_lstm_ens{k}_smoke; delete them after)
Writes: the checkpoints above, work/23_11/results/fvp_confirm/train_ens.log, train_summary_ens.csv
"""
from __future__ import annotations

import argparse
import sys
import time
import zlib
from pathlib import Path

ROOT = next(p for p in Path(__file__).resolve().parents if (p / "pyproject.toml").exists())
WEEK = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

from azt1d import uq_frames  # noqa: E402
from azt1d.glimmer import checkpoint as ckpt  # noqa: E402
from azt1d.glimmer.train import train_subject_model  # noqa: E402

torch.set_num_threads(2)

STUDIES = ["Loop", "DCLP3", "DCLP5", "PEDAP", "Flair", "IOBP2", "ReplaceBG"]  # BrisT1D has no new patients
N_MEMBERS, EPOCHS = 5, 30
CKPT = ROOT / "data" / "processed" / "checkpoints"
RESULTS = WEEK / "results" / "fvp_confirm"
ORIG_META = ROOT / "data" / "processed" / "metabonet_panel" / "metadata.csv"
COLUMNS = ["dataset", "source", "run", "member", "patient", "seed_string", "seed", "n_params", "best_epoch",
           "epochs_run", "val_rmse_mgdl", "seconds"]


def run_name(source: str, k: int, smoke: bool = False) -> str:
    return f"panel60_{source}_cnn_lstm_ens{k}_{'smoke' if smoke else 'rep'}"


def seed_string(dataset: str, k: int, sid) -> str:
    return f"{dataset}-ens{k}-{sid}"


def member_seed(s: str) -> int:
    return zlib.crc32(s.encode()) % 2**31


def avail_mb() -> int:
    for line in open("/proc/meminfo"):
        if line.startswith("MemAvailable:"):
            return int(line.split()[1]) // 1024
    return -1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", type=Path, default=None)
    args = ap.parse_args()
    smoke = args.smoke is not None
    out = args.smoke if smoke else RESULTS
    out.mkdir(parents=True, exist_ok=True)
    log_f = open(out / "train_ens.log", "a", buffering=1)
    summary_path = out / "train_summary_ens.csv"
    done = pd.read_csv(summary_path) if summary_path.exists() else pd.DataFrame(columns=COLUMNS)
    orig = set(pd.read_csv(ORIG_META).subject_id.astype(str))
    t0 = time.time()

    def log(msg):
        line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')} +{time.time() - t0:7.0f}s] {msg}"
        print(line, flush=True)
        log_f.write(line + "\n")

    def save_row(row):
        nonlocal done
        done = pd.concat([done if len(done) else None, pd.DataFrame([row])], ignore_index=True)
        tmp = summary_path.with_suffix(".csv.tmp")
        done.to_csv(tmp, index=False)
        tmp.replace(summary_path)

    def summary_row(dataset, source, run, k, sid, s, res, seconds):
        val_losses = [v for _, v in res.history]
        best = int(np.argmin(val_losses))
        return {"dataset": dataset, "source": source, "run": run, "member": k, "patient": sid, "seed_string": s,
                "seed": member_seed(s), "n_params": res.n_params, "best_epoch": best + 1, "epochs_run": len(val_losses),
                "val_rmse_mgdl": res.val_rmse, "seconds": seconds}

    studies = ["Loop"] if smoke else STUDIES
    log(f"start: {N_MEMBERS} members, epochs {EPOCHS}, torch threads {torch.get_num_threads()}, smoke {smoke}, "
        f"available memory {avail_mb()} MB")
    n_trained = 0
    for source in studies:
        dataset = f"panel60:{source}"
        df = uq_frames.load_dataset(dataset)
        sids = [s for s in df.subject_id.unique() if str(s) not in orig]
        if smoke:
            sids = sids[:1]
        log(f"{dataset}: {len(sids)} new patients x {N_MEMBERS} members")
        for i, sid in enumerate(sids, 1):
            dfs = df[df.subject_id == sid].reset_index(drop=True)
            tp = time.time()
            for k in range(1, N_MEMBERS + 1):
                run = run_name(source, k, smoke)
                run_dir = CKPT / run
                s = seed_string(dataset, k, sid)
                have_row = len(done) and ((done.dataset == dataset) & (done.member.astype(int) == k) &
                                          (done.patient.astype(str) == str(sid))).any()
                cached = ckpt.load_result(run_dir, sid)
                if cached is not None:
                    if not have_row:
                        save_row(summary_row(dataset, source, run, k, sid, s, cached, float("nan")))
                    continue
                t1 = time.time()
                try:
                    res = train_subject_model(dfs, epochs=EPOCHS, seed=member_seed(s))
                except ValueError as exc:  # too little data, as in run_with_checkpoints
                    log(f"{dataset} {sid} ens{k}: skipped ({exc})")
                    continue
                ckpt.save_result(run_dir, res)
                save_row(summary_row(dataset, source, run, k, sid, s, res, round(time.time() - t1, 1)))
                n_trained += 1
            log(f"{dataset} {sid} ({i}/{len(sids)}): 5 members done ({time.time() - tp:.0f}s; seeds '{seed_string(dataset, 1, sid)}' "
                f"to '{seed_string(dataset, N_MEMBERS, sid)}'), available memory {avail_mb()} MB")
        del df
    log(f"finished: {n_trained} members trained in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
