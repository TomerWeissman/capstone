"""Retrain the plain per-patient CNN-LSTM for AZT1D and HUPA-UCM with one seed per patient (brief 2, step 0).

The existing cnn_lstm_v0 (AZT1D, work/14_9 notebook 04) and hupa_ucm_cnn_lstm_v0 (work/5_10/scripts/train_hupa_all_v0.py,
work/28_9/scripts/train_hupa_patient.py) called run_with_checkpoints(df, dir, epochs=30, region_weights=None), which calls
train_subject_model with its default seed=0, so every patient got seed 0. This script repeats exactly those settings
(train_subject_model, architecture "cnn_lstm", 30 epochs, batch, learning rate and patience at their defaults, plain MSE,
region_weights=None) and changes only the seed, which is per patient:
    zlib.crc32(f"{dataset}-{sid}-lstm".encode()) % 2**31     with dataset "azt1d" or "hupa_ucm" (e.g. "azt1d-1-lstm").

Run names: cnn_lstm_v0_pseed (AZT1D) and hupa_ucm_cnn_lstm_v0_pseed (HUPA-UCM). Checkpoints go to
data/processed/checkpoints/<run>/subject_<sid>.pt, where azt1d.uq_frames.frames(name, run) looks for them. A patient with a
checkpoint already there is skipped, so a crashed run resumes.

Run:    python work/23_11/scripts/train_cnn_lstm_pseed.py                  (both datasets)
        python work/23_11/scripts/train_cnn_lstm_pseed.py --smoke          (one AZT1D patient, scratch run name)
Writes: data/processed/checkpoints/<run>/, work/23_11/results/pseed/train_cnn_lstm_pseed.log,
        work/23_11/results/pseed/train_summary_cnn_lstm_pseed.csv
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

ARCH = "cnn_lstm"
DATASETS = ["azt1d", "hupa_ucm"]
RUNS = {"azt1d": "cnn_lstm_v0_pseed", "hupa_ucm": "hupa_ucm_cnn_lstm_v0_pseed"}
EPOCHS = 30  # same as cnn_lstm_v0 and hupa_ucm_cnn_lstm_v0
CKPT = ROOT / "data" / "processed" / "checkpoints"
RESULTS = WEEK / "results" / "pseed"
COLUMNS = ["dataset", "run", "patient", "seed_string", "seed", "n_params", "best_epoch", "epochs_run", "val_loss",
           "val_rmse_mgdl", "test_rmse_mgdl", "seconds"]


def seed_string(dataset: str, sid) -> str:
    return f"{dataset}-{sid}-lstm"


def patient_seed(dataset: str, sid) -> int:
    return zlib.crc32(seed_string(dataset, sid).encode()) % 2**31


def summary_row(dataset, run, sid, seed, res, seconds):
    val_losses = [v for _, v in res.history]
    best = int(np.argmin(val_losses))  # plain MSE: same epoch order as the val RMSE used for selection
    return {"dataset": dataset, "run": run, "patient": sid, "seed_string": seed_string(dataset, sid), "seed": seed,
            "n_params": res.n_params, "best_epoch": best + 1, "epochs_run": len(val_losses), "val_loss": val_losses[best],
            "val_rmse_mgdl": res.val_rmse, "test_rmse_mgdl": res.rmse, "seconds": seconds}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("datasets", nargs="*", default=DATASETS)
    ap.add_argument("--smoke", action="store_true", help="one AZT1D patient into a scratch run")
    ap.add_argument("--smoke-tag", default="_smoke", help="suffix of the scratch run name and log files")
    args = ap.parse_args()

    tag = args.smoke_tag if args.smoke else ""
    datasets = ["azt1d"] if args.smoke else args.datasets
    RESULTS.mkdir(parents=True, exist_ok=True)
    log_f = open(RESULTS / f"train_cnn_lstm_pseed{tag}.log", "a", buffering=1)
    summary_path = RESULTS / f"train_summary_cnn_lstm_pseed{tag}.csv"
    done = pd.read_csv(summary_path) if summary_path.exists() else pd.DataFrame(columns=COLUMNS)
    t0 = time.time()

    def log(msg):
        line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')} +{time.time() - t0:7.0f}s] {msg}"
        print(line, flush=True)
        log_f.write(line + "\n")
        log_f.flush()

    def save_row(row):
        nonlocal done
        done = pd.concat([done, pd.DataFrame([row])], ignore_index=True)
        tmp = summary_path.with_suffix(".csv.tmp")
        done.to_csv(tmp, index=False)
        tmp.replace(summary_path)

    log(f"start: datasets {datasets}, epochs {EPOCHS}, torch threads {torch.get_num_threads()}")
    for dataset in datasets:
        run = RUNS[dataset] + tag
        run_dir = CKPT / run
        df = uq_frames.load_dataset(dataset)
        sids = sorted(df.subject_id.unique())  # run_with_checkpoints order, as in v0
        if args.smoke:
            sids = sids[:1]
        log(f"{dataset}: {len(sids)} patients -> {run_dir.relative_to(ROOT)}")
        for k, sid in enumerate(sids, 1):
            seed = patient_seed(dataset, sid)
            have_row = ((done.dataset == dataset) & (done.patient.astype(str) == str(sid))).any()
            cached = ckpt.load_result(run_dir, sid)
            if cached is not None:
                if not have_row:  # checkpoint written but the crash came before the summary row
                    save_row(summary_row(dataset, run, sid, seed, cached, float("nan")))
                log(f"{dataset} {sid} ({k}/{len(sids)}): checkpoint exists, skipped")
                continue
            t1 = time.time()

            def on_epoch(epoch, train_loss, val_loss, best_val_rmse_z, _sid=sid):
                log(f"{dataset} {_sid} epoch {epoch:2d}: train {train_loss:.4f} val {val_loss:.4f} "
                    f"best val RMSE(z) {best_val_rmse_z:.4f}")

            try:
                res = train_subject_model(df[df.subject_id == sid].reset_index(drop=True), architecture=ARCH,
                                          epochs=EPOCHS, seed=seed, region_weights=None, epoch_callback=on_epoch)
            except ValueError as exc:  # same handling as run_with_checkpoints: too little data
                log(f"{dataset} {sid}: skipped ({exc})")
                continue
            assert res.architecture == ARCH
            ckpt.save_result(run_dir, res)
            row = summary_row(dataset, run, sid, seed, res, round(time.time() - t1, 1))
            save_row(row)
            log(f"{dataset} {sid} ({k}/{len(sids)}): done, seed {seed} ({seed_string(dataset, sid)}), {res.n_params} params, "
                f"best epoch {row['best_epoch']}/{row['epochs_run']}, val RMSE {res.val_rmse:.1f}, "
                f"test RMSE {res.rmse:.1f} mg/dL, {row['seconds']:.0f}s")
    log(f"finished in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
