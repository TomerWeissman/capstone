"""Train the multi-seed study runs (brief 3, plan work/23_11/docs/multiseed_plan.md): K = 6 runs per model per patient.

Same training as the v0 runs (cnn_lstm_v0 family and temporal_mlp_v0 family): train_subject_model with 30 epochs,
batch, learning rate and patience at their defaults (64, 1e-3, 5), plain MSE, region_weights=None, 64/16/20
chronological split, z-scoring on the training split only, best checkpoint by validation RMSE. Only the seed differs:
    seed = zlib.crc32(f"{dataset}-{sid}-{model}-s{k}".encode()) % 2**31     k = 1..6
with model "cnn_lstm" or "temporal_mlp" and dataset the azt1d.uq_frames name ("azt1d", "hupa_ucm", "ohiot1dm",
"panel:Loop", ..., later "setc:Loop"), e.g. "panel:Loop-10444-cnn_lstm-s3".

Patient sets:
  E  the 215 exploration patients (11 datasets), read from work/23_11/results/fvp_explore/strata.csv (the frozen
     table of brief 2's exploration, the patients with an F1 CNN-LSTM checkpoint). Counts are checked against
     SET_E_COUNTS before anything runs.
  C  Set C (not built yet). Hook: the builder writes data/processed/metabonet_setc/<Src>.parquet and
     data/processed/metabonet_setc/metadata.csv (columns subject_id, source, ...), the same layout as
     metabonet_panel60; this script then trains datasets "setc:<Src>". azt1d.uq_frames.load_dataset has no
     "setc:" branch yet: before frames("setc:<Src>", run) can score Set C it needs
         elif name.startswith("setc:"):
             df = pd.read_parquet(root / "data" / "processed" / "metabonet_setc" / f"{name[5:]}.parquet")
     (this script reads the same file itself through load_dataset() below, so training does not depend on it).

Checkpoints: data/processed/checkpoints/<run>/subject_<sid>.pt with
    run = f"ms_{dataset.replace(':', '_')}_{model}_s{k}"      e.g. ms_panel_Loop_cnn_lstm_s3, ms_azt1d_temporal_mlp_s1
which is what uq_frames.frames(dataset, run) reads (it takes any run name: checkpoints/<run>/). A checkpoint that
already exists is skipped, so a stopped run resumes. Order: model, then dataset (loaded once), then patient, then
k: each finished patient has all its requested runs, so partial progress is a usable subset of patients.

Run:    nice -n 10 python work/23_11/scripts/train_multiseed.py --set E --model temporal_mlp
        nice -n 10 python work/23_11/scripts/train_multiseed.py --set E --model cnn_lstm [--datasets azt1d panel:Loop] [--runs 1-6]
        python work/23_11/scripts/train_multiseed.py --set E --list           (print the patient counts and exit)
        nice -n 10 python work/23_11/scripts/train_multiseed.py --set E --model cnn_lstm --datasets azt1d --runs 1 --smoke
                (first patient of each dataset, scratch runs ms_smoke_..., separate smoke log and summary;
                 delete data/processed/checkpoints/ms_smoke_* afterwards)
Writes: data/processed/checkpoints/ms_<dataset>_<model>_s<k>/, work/23_11/results/multiseed/train_multiseed.log,
        work/23_11/results/multiseed/train_summary.csv (one row per patient, model and run)
"""
from __future__ import annotations

import argparse
import gc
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

MODELS = ["temporal_mlp", "cnn_lstm"]  # plan order: the MLP first
K = 6
EPOCHS = 30  # same as every v0 run
PANEL = ["Loop", "DCLP3", "DCLP5", "PEDAP", "Flair", "IOBP2", "ReplaceBG", "BrisT1D"]
SET_E_FILE = WEEK / "results" / "fvp_explore" / "strata.csv"
SET_E_COUNTS = {"azt1d": 25, "hupa_ucm": 25, "ohiot1dm": 12, "panel:Loop": 20, "panel:DCLP3": 20, "panel:DCLP5": 20,
                "panel:PEDAP": 20, "panel:Flair": 20, "panel:IOBP2": 20, "panel:ReplaceBG": 20, "panel:BrisT1D": 13}
SETC_DIR = ROOT / "data" / "processed" / "metabonet_setc"  # hook for Set C (not built yet)
CKPT = ROOT / "data" / "processed" / "checkpoints"
RESULTS = WEEK / "results" / "multiseed"
MIN_AVAIL_MB = 1000
COLUMNS = ["set", "dataset", "model", "k", "run", "patient", "seed_string", "seed", "n_params", "best_epoch",
           "epochs_run", "val_loss", "val_rmse_mgdl", "test_rmse_mgdl", "seconds"]


def run_name(dataset: str, model: str, k: int, smoke: bool = False) -> str:
    return f"ms_{'smoke_' if smoke else ''}{dataset.replace(':', '_')}_{model}_s{k}"


def seed_string(dataset: str, sid, model: str, k: int) -> str:
    return f"{dataset}-{sid}-{model}-s{k}"


def run_seed(dataset: str, sid, model: str, k: int) -> int:
    return zlib.crc32(seed_string(dataset, sid, model, k).encode()) % 2**31


def avail_mb() -> int:
    for line in open("/proc/meminfo"):
        if line.startswith("MemAvailable:"):
            return int(line.split()[1]) // 1024
    return -1


def load_dataset(name: str) -> pd.DataFrame:
    if name.startswith("setc:"):  # Set C hook; uq_frames.load_dataset needs the same branch before scoring
        return pd.read_parquet(SETC_DIR / f"{name[5:]}.parquet")
    return uq_frames.load_dataset(name)


def patient_set(which: str) -> dict[str, list[str]]:
    """{dataset: [subject ids as strings]} in the frozen order."""
    if which == "E":
        T = pd.read_csv(SET_E_FILE, dtype={"subject_id": str})
        sets = {d: T[T.dataset == d].subject_id.tolist() for d in SET_E_COUNTS}
        counts = {d: len(v) for d, v in sets.items()}
        assert len(T) == 215 and counts == SET_E_COUNTS, f"Set E is not the 215 exploration patients: {counts}"
        return sets
    meta = SETC_DIR / "metadata.csv"
    if not meta.exists():
        sys.exit(f"Set C is not built yet: {meta.relative_to(ROOT)} is missing")
    M = pd.read_csv(meta, dtype={"subject_id": str})
    return {f"setc:{s}": M[M.source == s].subject_id.tolist() for s in PANEL if (M.source == s).any()}


def parse_runs(s: str) -> list[int]:
    a, _, b = s.partition("-")
    ks = list(range(int(a), int(b or a) + 1))
    assert ks and all(1 <= k <= K for k in ks), f"--runs must be within 1-{K}"
    return ks


def summary_row(set_, dataset, model, k, run, sid, res, seconds):
    val_losses = [v for _, v in res.history]
    best = int(np.argmin(val_losses))  # plain MSE: same epoch order as the val RMSE used for selection
    return {"set": set_, "dataset": dataset, "model": model, "k": k, "run": run, "patient": sid,
            "seed_string": seed_string(dataset, sid, model, k), "seed": run_seed(dataset, sid, model, k),
            "n_params": res.n_params, "best_epoch": best + 1, "epochs_run": len(val_losses), "val_loss": val_losses[best],
            "val_rmse_mgdl": res.val_rmse, "test_rmse_mgdl": res.rmse, "seconds": seconds}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", choices=["E", "C"], default="E")
    ap.add_argument("--model", choices=[*MODELS, "both"], default=None, help="required unless --list")
    ap.add_argument("--datasets", nargs="+", default=None, help="subset of the set's datasets, e.g. azt1d panel:Loop")
    ap.add_argument("--runs", default=f"1-{K}", help="k range, e.g. 1-6, 1-3, 4")
    ap.add_argument("--smoke", action="store_true", help="first patient per dataset, scratch runs ms_smoke_...")
    ap.add_argument("--list", action="store_true", help="print the patient counts and exit")
    args = ap.parse_args()

    sets = patient_set(args.set)
    print(f"Set {args.set}: {sum(map(len, sets.values()))} patients, {len(sets)} datasets")
    for d, v in sets.items():
        print(f"  {d:16s} {len(v)}")
    if args.list:
        return
    if args.model is None:
        ap.error("--model is required")
    models = MODELS if args.model == "both" else [args.model]
    ks = parse_runs(args.runs)
    datasets = args.datasets or list(sets)
    unknown = [d for d in datasets if d not in sets]
    assert not unknown, f"not in Set {args.set}: {unknown}"

    tag = "_smoke" if args.smoke else ""
    RESULTS.mkdir(parents=True, exist_ok=True)
    log_f = open(RESULTS / f"train_multiseed{tag}.log", "a", buffering=1)
    summary_path = RESULTS / f"train_summary{tag}.csv"
    done = pd.read_csv(summary_path, dtype={"patient": str}) if summary_path.exists() else pd.DataFrame(columns=COLUMNS)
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

    def have_row(dataset, model, k, sid):
        return bool(len(done)) and ((done.dataset == dataset) & (done.model == model) & (done.k.astype(int) == k)
                                    & (done.patient.astype(str) == sid)).any()

    log(f"start: set {args.set}, models {models}, datasets {datasets}, runs {ks}, smoke {args.smoke}, epochs {EPOCHS}, "
        f"torch threads {torch.get_num_threads()}, available memory {avail_mb()} MB")
    n_trained = 0
    for model in models:
        for dataset in datasets:
            sids = sets[dataset][:1] if args.smoke else sets[dataset]
            todo = [(sid, k) for sid in sids for k in ks
                    if not ckpt.has_result(CKPT / run_name(dataset, model, k, args.smoke), sid)]
            if not todo:
                log(f"{model} {dataset}: all {len(sids) * len(ks)} checkpoints exist, skipped")
                continue
            if avail_mb() < MIN_AVAIL_MB:
                log(f"STOP: available memory {avail_mb()} MB < {MIN_AVAIL_MB} MB before loading {dataset}")
                sys.exit(3)
            df = load_dataset(dataset)
            df["subject_id"] = df.subject_id.astype(str)
            missing = [s for s in sids if s not in set(df.subject_id)]
            assert not missing, f"{dataset}: patients not in the data: {missing}"
            log(f"{model} {dataset}: {len(sids)} patients x runs {ks}, {len(todo)} fits to do, "
                f"available memory {avail_mb()} MB")
            for i, sid in enumerate(sids, 1):
                dfs = df[df.subject_id == sid].reset_index(drop=True)
                secs = []
                for k in ks:
                    run = run_name(dataset, model, k, args.smoke)
                    run_dir = CKPT / run
                    if ckpt.has_result(run_dir, sid):
                        if not have_row(dataset, model, k, sid):  # checkpoint written, crash came before the row
                            save_row(summary_row(args.set, dataset, model, k, run, sid, ckpt.load_result(run_dir, sid),
                                                 float("nan")))
                        continue
                    seed = run_seed(dataset, sid, model, k)
                    t1 = time.time()
                    try:
                        res = train_subject_model(dfs, architecture=model, epochs=EPOCHS, seed=seed, region_weights=None)
                    except ValueError as exc:  # too little data, as in run_with_checkpoints
                        log(f"{model} {dataset} {sid} s{k}: skipped ({exc})")
                        continue
                    assert res.architecture == model
                    ckpt.save_result(run_dir, res)
                    row = summary_row(args.set, dataset, model, k, run, sid, res, round(time.time() - t1, 1))
                    save_row(row)
                    secs.append(row["seconds"])
                    n_trained += 1
                    log(f"{model} {dataset} {sid} s{k}: seed {seed} ({seed_string(dataset, sid, model, k)}), "
                        f"best epoch {row['best_epoch']}/{row['epochs_run']}, val RMSE {res.val_rmse:.1f}, "
                        f"test RMSE {res.rmse:.1f} mg/dL, {row['seconds']:.1f}s")
                if secs:
                    log(f"{model} {dataset} {sid} ({i}/{len(sids)}): {len(secs)} runs in {sum(secs):.0f}s, "
                        f"available memory {avail_mb()} MB")
            del df
            gc.collect()
    log(f"finished: {n_trained} fits in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
