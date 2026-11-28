"""Train one temporal MLP per patient ("model B" of the 2x2x2 experiment, H87 to H90).

Everything matches the plain CNN-LSTM runs (cnn_lstm_v0, hupa_ucm_cnn_lstm_v0, panel_<Src>_cnn_lstm_v0):
same features, 24-step windows, 60-minute horizon, 64/16/20 chronological split, z-scoring fit on the
training split only, plain MSE, 30 epochs, early stopping on validation RMSE (patience 5). It calls
the same train_subject_model those runs used. Only two things differ: the model class
(architecture="temporal_mlp") and the seed, which is per patient:
zlib.crc32(f"{dataset}-{sid}-mlp") % 2**31.

Checkpoints go to data/processed/checkpoints/<run>/subject_<sid>.pt, where azt1d.uq_frames.frames(name, run)
looks for them. A patient with a checkpoint already there is skipped, so a crashed run resumes.

Run:    python work/23_11/scripts/train_temporal_mlp.py                 (default datasets)
        python work/23_11/scripts/train_temporal_mlp.py ohiot1dm        (any list of dataset names)
        python work/23_11/scripts/train_temporal_mlp.py --smoke         (one AZT1D patient, scratch run)
Writes: data/processed/checkpoints/<run>/, work/23_11/results/train_temporal_mlp.log,
        work/23_11/results/temporal_mlp_train_summary.csv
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

ARCH = "temporal_mlp"
PANEL = ["Loop", "DCLP3", "DCLP5", "PEDAP", "Flair", "IOBP2", "ReplaceBG", "BrisT1D"]
DEFAULT_DATASETS = ["azt1d", "hupa_ucm", *[f"panel:{s}" for s in PANEL]]  # ohiot1dm supported, not default
EPOCHS = 30  # same as every cnn_lstm_v0 run
CKPT = ROOT / "data" / "processed" / "checkpoints"
RESULTS = WEEK / "results"
COLUMNS = ["dataset", "run", "patient", "seed", "n_params", "best_epoch", "epochs_run", "val_loss",
           "val_rmse_mgdl", "test_rmse_mgdl", "seconds"]


def run_name(dataset: str) -> str:
    if dataset == "azt1d":
        return "temporal_mlp_v0"
    if dataset.startswith("panel:"):
        return f"panel_{dataset[6:]}_temporal_mlp_v0"
    if dataset in ("hupa_ucm", "ohiot1dm"):
        return f"{dataset}_temporal_mlp_v0"
    raise ValueError(f"no run name for dataset {dataset!r}")


def patient_seed(dataset: str, sid) -> int:
    return zlib.crc32(f"{dataset}-{sid}-mlp".encode()) % 2**31


def summary_row(dataset, run, sid, seed, res, seconds):
    val_losses = [v for _, v in res.history]
    best = int(np.argmin(val_losses))  # plain MSE: same epoch order as the val RMSE used for selection
    return {"dataset": dataset, "run": run, "patient": sid, "seed": seed, "n_params": res.n_params,
            "best_epoch": best + 1, "epochs_run": len(val_losses), "val_loss": val_losses[best],
            "val_rmse_mgdl": res.val_rmse, "test_rmse_mgdl": res.rmse, "seconds": seconds}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("datasets", nargs="*", default=DEFAULT_DATASETS)
    ap.add_argument("--smoke", action="store_true", help="one AZT1D patient into a scratch run")
    args = ap.parse_args()

    tag = "_smoke" if args.smoke else ""
    datasets = ["azt1d"] if args.smoke else args.datasets
    RESULTS.mkdir(parents=True, exist_ok=True)
    log_f = open(RESULTS / f"train_temporal_mlp{tag}.log", "a", buffering=1)
    summary_path = RESULTS / f"temporal_mlp_train_summary{tag}.csv"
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
        run = run_name(dataset) + tag
        run_dir = CKPT / run
        df = uq_frames.load_dataset(dataset)
        sids = list(df.subject_id.unique())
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
            log(f"{dataset} {sid} ({k}/{len(sids)}): done, seed {seed}, {res.n_params} params, best epoch "
                f"{row['best_epoch']}/{row['epochs_run']}, val RMSE {res.val_rmse:.1f}, "
                f"test RMSE {res.rmse:.1f} mg/dL, {row['seconds']:.0f}s")
    log(f"finished in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
