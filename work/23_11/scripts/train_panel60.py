"""Train the per-patient forecasters for the panel60 replication (H91 to H94), one model family per call.

Same training as the originals: train_subject_model with 30 epochs and its defaults (batch 64, lr 1e-3,
patience 5, plain MSE, best checkpoint by validation RMSE, 64/16/20 chronological split, z-scoring on the
training split only). Only the model class and the seed differ between the two families:
  cnn_lstm      seed zlib.crc32(f"{source}-{sid}".encode()) % 2**31       e.g. "Loop-10444"
                (exactly the formula of work/12_10/scripts/build_metabonet_panel.py for the 153-patient panel)
  temporal_mlp  seed zlib.crc32(f"{dataset}-{sid}-mlp".encode()) % 2**31  with dataset "panel60:<Src>",
                e.g. "panel60:Loop-10444-mlp" (the convention of train_temporal_mlp.py, dataset named as
                azt1d.uq_frames names it)
Patients: --which new (default) trains the panel60 patients not in data/processed/metabonet_panel/metadata.csv;
--which all trains every panel60 patient. Checkpoints: data/processed/checkpoints/panel60_<Src>_<arch>_rep/
subject_<sid>.pt (one file per patient, written atomically), so a crashed run resumes where it stopped.

Run:    python work/23_11/scripts/train_panel60.py cnn_lstm [--which new|all]
        python work/23_11/scripts/train_panel60.py temporal_mlp [--which new|all]
        python work/23_11/scripts/train_panel60.py cnn_lstm --smoke <scratch_dir>   (one panel:Loop patient,
                scratch run panel_Loop_<arch>_smoke, log and summary in <scratch_dir>; delete the run after)
Writes: data/processed/checkpoints/panel60_<Src>_<arch>_rep/, work/23_11/results/panel60/train_<arch>.log,
        work/23_11/results/panel60/train_summary_<arch>.csv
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

PANEL = ["Loop", "DCLP3", "DCLP5", "PEDAP", "Flair", "IOBP2", "ReplaceBG", "BrisT1D"]
EPOCHS = 30
CKPT = ROOT / "data" / "processed" / "checkpoints"
RESULTS = WEEK / "results" / "panel60"
ORIG_META = ROOT / "data" / "processed" / "metabonet_panel" / "metadata.csv"
COLUMNS = ["dataset", "source", "run", "patient", "new_patient", "seed_string", "seed", "n_params", "best_epoch",
           "epochs_run", "val_loss", "val_rmse_mgdl", "test_rmse_mgdl", "seconds"]


def run_name(source: str, arch: str) -> str:
    return f"panel60_{source}_{arch}_rep"


def seed_string(arch: str, dataset: str, source: str, sid) -> str:
    return f"{source}-{sid}" if arch == "cnn_lstm" else f"{dataset}-{sid}-mlp"


def patient_seed(s: str) -> int:
    return zlib.crc32(s.encode()) % 2**31


def avail_mb() -> int:
    for line in open("/proc/meminfo"):
        if line.startswith("MemAvailable:"):
            return int(line.split()[1]) // 1024
    return -1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("arch", choices=["cnn_lstm", "temporal_mlp"])
    ap.add_argument("--which", choices=["new", "all"], default="new")
    ap.add_argument("--smoke", type=Path, default=None, help="scratch dir: one panel:Loop patient into a scratch run")
    args = ap.parse_args()
    arch = args.arch

    out = args.smoke if args.smoke is not None else RESULTS
    out.mkdir(parents=True, exist_ok=True)
    log_f = open(out / f"train_{arch}.log", "a", buffering=1)
    summary_path = out / f"train_summary_{arch}.csv"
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

    def summary_row(dataset, source, run, sid, s, res, seconds):
        val_losses = [v for _, v in res.history]
        best = int(np.argmin(val_losses))
        return {"dataset": dataset, "source": source, "run": run, "patient": sid, "new_patient": str(sid) not in orig,
                "seed_string": s, "seed": patient_seed(s), "n_params": res.n_params, "best_epoch": best + 1,
                "epochs_run": len(val_losses), "val_loss": val_losses[best], "val_rmse_mgdl": res.val_rmse,
                "test_rmse_mgdl": res.rmse, "seconds": seconds}

    if args.smoke is not None:
        jobs = [("panel:Loop", "Loop", f"panel_Loop_{arch}_smoke")]
    else:
        jobs = [(f"panel60:{s}", s, run_name(s, arch)) for s in PANEL]
    log(f"start: arch {arch}, which {args.which}, epochs {EPOCHS}, torch threads {torch.get_num_threads()}, "
        f"available memory {avail_mb()} MB")
    n_trained = 0
    for dataset, source, run in jobs:
        run_dir = CKPT / run
        df = uq_frames.load_dataset(dataset)
        sids = list(df.subject_id.unique())
        if args.smoke is not None:
            sids = sids[:1]
        elif args.which == "new":
            sids = [s for s in sids if str(s) not in orig]
        log(f"{dataset}: {len(sids)} patients to train -> {run_dir.relative_to(ROOT)}")
        for k, sid in enumerate(sids, 1):
            s = seed_string(arch, dataset, source, sid)
            seed = patient_seed(s)
            have_row = len(done) and ((done.dataset == dataset) & (done.patient.astype(str) == str(sid))).any()
            cached = ckpt.load_result(run_dir, sid)
            if cached is not None:
                if not have_row:  # checkpoint written, crash came before the summary row
                    save_row(summary_row(dataset, source, run, sid, s, cached, float("nan")))
                log(f"{dataset} {sid} ({k}/{len(sids)}): checkpoint exists, skipped")
                continue
            t1 = time.time()

            def on_epoch(epoch, train_loss, val_loss, best_val_rmse_z, _sid=sid):
                if arch == "cnn_lstm":  # the MLP is too fast for per-epoch lines to be useful
                    log(f"{dataset} {_sid} epoch {epoch:2d}: train {train_loss:.4f} val {val_loss:.4f} "
                        f"best val RMSE(z) {best_val_rmse_z:.4f}")

            try:
                res = train_subject_model(df[df.subject_id == sid].reset_index(drop=True), architecture=arch,
                                          epochs=EPOCHS, seed=seed, epoch_callback=on_epoch)
            except ValueError as exc:  # too little data, as in run_with_checkpoints
                log(f"{dataset} {sid}: skipped ({exc})")
                continue
            assert res.architecture == arch
            ckpt.save_result(run_dir, res)
            row = summary_row(dataset, source, run, sid, s, res, round(time.time() - t1, 1))
            save_row(row)
            n_trained += 1
            log(f"{dataset} {sid} ({k}/{len(sids)}): done, seed '{s}' = {seed}, {res.n_params} params, best epoch "
                f"{row['best_epoch']}/{row['epochs_run']}, val RMSE {res.val_rmse:.1f}, test RMSE {res.rmse:.1f} mg/dL, "
                f"{row['seconds']:.0f}s, available memory {avail_mb()} MB")
        del df
    log(f"finished: {n_trained} trained in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
