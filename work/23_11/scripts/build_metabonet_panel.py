"""Build an external-validation panel from MetaboNet: 20 patients from each of 8 sources (memory-safe copy).

Copied from work/12_10/scripts/build_metabonet_panel.py on 2026-11-28. Patient selection and the data
built are the same as the original (same eligibility query, same random order per source, same 45-day
best-stretch rule, same interpolation, ids, metadata and cleaning). What changed:
  - the output directory is an option (--out); the default is unchanged (data/processed/metabonet_panel{TAG})
  - candidates are loaded in chunks of --chunk patients (default 20), only the columns load_source reads
    (id, date, CGM, basal, bolus, carbs), and each chunk is freed (del + gc.collect()) before the next
  - available memory (the "available" column of free -m, from /proc/meminfo) is logged per chunk; the
    script stops cleanly (exit code 3, nothing half-written for that source) if it drops under --min-avail-mb
  - training is off unless --train is given, and --train is only allowed with the default output dir, so
    checkpoints are never trained on a scratch copy of the data

Sources span delivery modality (AID closed loop, pump with sensor), CGM devices, and ages from
young children to adults: Loop, DCLP3, DCLP5, PEDAP, Flair, IOBP2, ReplaceBG, BrisT1D.

Per patient (eligible: at least 45 days of CGM readings):
  - the 45-day stretch with the most CGM readings, on MetaboNet's 5-minute grid
  - gaps of 30 minutes or less filled by linear interpolation; longer gaps left out (rows dropped,
    as in the existing cleaning); patients whose best stretch has under 90% coverage are skipped
  - (with --train) the same plain CNN-LSTM as the other datasets (30 epochs, early stopping), one seed per patient
Patient ids become integers (source index * 10000 + MetaboNet id order); the mapping and patient
metadata (age, sex, modality, CGM device) go to the panel's metadata file. Patients with no basal
recorded at all get basal 0 (flagged basal_recorded = False in the metadata).

Run:    python work/23_11/scripts/build_metabonet_panel.py [PER_SOURCE] [--out DIR] [--train]
        python work/23_11/scripts/build_metabonet_panel.py 60          (panel60, default dir metabonet_panel60)
Writes: <out>/<source>.parquet, <out>/metadata.csv,
        with --train: data/processed/checkpoints/panel{TAG}_<source>_cnn_lstm_v0/
"""
from __future__ import annotations

import argparse
import gc
import sys
import time
import zlib
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

ROOT = next(p for p in Path(__file__).resolve().parents if (p / "pyproject.toml").exists())
sys.path.insert(0, str(ROOT / "src"))

from azt1d import cleaning, metabonet, reference as ref  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("per_source", nargs="?", type=int, default=20, help="patients per study (60 for panel60)")
ap.add_argument("--out", type=Path, default=None, help="output dir (default data/processed/metabonet_panel{TAG})")
ap.add_argument("--parquet", type=Path, default=metabonet.DEFAULT_METABONET_PATH)
ap.add_argument("--chunk", type=int, default=20, help="candidate patients loaded at once")
ap.add_argument("--min-avail-mb", type=int, default=1000, help="stop cleanly below this available memory")
ap.add_argument("--train", action="store_true", help="also train the per-patient CNN-LSTMs (default dir only)")
ARGS = ap.parse_args()

SOURCES = ["Loop", "DCLP3", "DCLP5", "PEDAP", "Flair", "IOBP2", "ReplaceBG", "BrisT1D"]
# PER_SOURCE patients per study; a larger panel ("panel60") is built with: python ... 60
PER_SOURCE = ARGS.per_source
TAG = "" if PER_SOURCE == 20 else str(PER_SOURCE)
DAYS, MIN_COVER, MAX_GAP = 45, 0.90, 6
STEPS = DAYS * 288
DEFAULT_OUT = ROOT / "data" / "processed" / f"metabonet_panel{TAG}"
OUT = ARGS.out if ARGS.out is not None else DEFAULT_OUT
PARQUET = str(ARGS.parquet)
if ARGS.train and OUT.resolve() != DEFAULT_OUT.resolve():
    sys.exit("--train is only allowed with the default output dir")


def avail_mb() -> int:
    """The 'available' column of free -m."""
    for line in open("/proc/meminfo"):
        if line.startswith("MemAvailable:"):
            return int(line.split()[1]) // 1024
    raise RuntimeError("MemAvailable not found in /proc/meminfo")


def check_memory(where: str, t0: float) -> None:
    mb = avail_mb()
    print(f"    [mem] {where}: available {mb} MB ({time.time() - t0:.0f}s)", flush=True)
    if mb < ARGS.min_avail_mb:
        print(f"STOP: available memory {mb} MB < {ARGS.min_avail_mb} MB at {where}. "
              "Sources finished so far are written; this source is not.", flush=True)
        sys.exit(3)


def eligible(source):
    q = f"""select id, count(CGM) n, any_value(age) age, any_value(gender) gender,
                   any_value(insulin_delivery_modality) modality, any_value(cgm_device) cgm_device
            from read_parquet('{PARQUET}') where source_file = '{source}' group by id having count(CGM) >= {STEPS}"""
    return duckdb.sql(q).df().sort_values("id").reset_index(drop=True)


def best_segment(d):
    """d: one patient's raw MetaboNet rows on the 5-minute grid. Returns the best 45-day stretch."""
    d = d.set_index(ref.EVENT_DATETIME).sort_index()
    d = d[~d.index.duplicated()]
    grid = pd.date_range(d.index[0].floor("5min"), d.index[-1].ceil("5min"), freq="5min")
    d = d.reindex(grid, method="nearest", tolerance=pd.Timedelta("2min"))
    have = d[ref.CGM].notna().to_numpy().astype(float)
    if len(have) < STEPS:
        return None, 0.0
    run = np.convolve(have, np.ones(STEPS), "valid")
    start = int(np.argmax(run))
    cover = run[start] / STEPS
    seg = d.iloc[start:start + STEPS].copy()
    seg[ref.CGM] = seg[ref.CGM].interpolate(limit=MAX_GAP, limit_area="inside")
    seg = seg.rename_axis(ref.EVENT_DATETIME).reset_index()
    return seg, cover


def main():
    t0 = time.time()
    print(f"parquet {PARQUET}; out {OUT}; per_source {PER_SOURCE}; chunk {ARGS.chunk}; train {ARGS.train}", flush=True)
    check_memory("start", t0)
    OUT.mkdir(parents=True, exist_ok=True)
    meta_rows = []
    for si, source in enumerate(SOURCES):
        el = eligible(source)
        rng = np.random.default_rng(100 + si)
        order = rng.permutation(len(el))  # random order; take the first PER_SOURCE that pass coverage
        candidates = order[:PER_SOURCE * 3]
        parts, kept, source_meta = [], 0, []
        # Same candidates in the same order as the original; loaded a chunk at a time instead of all at once.
        for c0 in range(0, len(candidates), ARGS.chunk):
            if kept == PER_SOURCE:
                break
            chunk = candidates[c0:c0 + ARGS.chunk]
            check_memory(f"{source} chunk {c0 // ARGS.chunk} before load", t0)
            raw = metabonet.load_source(source, path=Path(PARQUET),
                                        subject_ids=[str(i) for i in el.id[chunk]], clean=False)
            raw["subject_id"] = raw.subject_id.astype(str)
            check_memory(f"{source} chunk {c0 // ARGS.chunk} loaded {len(chunk)} patients, {len(raw)} rows", t0)
            for k in chunk:
                if kept == PER_SOURCE:
                    break
                row = el.iloc[k]
                seg, cover = best_segment(raw[raw.subject_id == str(row.id)].drop(columns="subject_id"))
                if seg is None or cover < MIN_COVER:
                    continue
                sid = (si + 1) * 10000 + int(k)
                seg.insert(0, "subject_id", sid)
                parts.append(seg)
                kept += 1
                source_meta.append({"subject_id": sid, "source": source, "metabonet_id": row.id, "age": row.age,
                                    "gender": row.gender, "modality": row.modality, "cgm_device": row.cgm_device,
                                    "cgm_coverage_45d": round(cover, 3)})
            del raw
            gc.collect()
        df = cleaning.clean_canonical_frame(pd.concat(parts, ignore_index=True)[["subject_id", *ref.CANONICAL_COLUMNS]])
        del parts
        gc.collect()
        no_basal = df.groupby("subject_id")[ref.BASAL].apply(lambda b: b.isna().all())
        for m in source_meta:
            m["basal_recorded"] = not bool(no_basal.get(m["subject_id"], False))
        meta_rows.extend(source_meta)
        df[ref.BASAL] = df[ref.BASAL].fillna(0.0)  # some patients (e.g. PEDAP) have no basal recorded at all
        df.to_parquet(OUT / f"{source}.parquet", index=False)
        print(f"{source}: {kept} patients from {len(el)} eligible ({time.time() - t0:.0f}s)", flush=True)

        if ARGS.train:
            from azt1d.glimmer import checkpoint as ckpt
            from azt1d.glimmer.train import train_subject_model
            run_dir = ROOT / "data" / "processed" / "checkpoints" / f"panel{TAG}_{source}_cnn_lstm_v0"
            for sid in df.subject_id.unique():
                if ckpt.load_result(run_dir, sid) is not None:
                    continue
                seed = zlib.crc32(f"{source}-{sid}".encode()) % 2**31  # one seed per patient
                res = train_subject_model(df[df.subject_id == sid].reset_index(drop=True), epochs=30, seed=seed)
                ckpt.save_result(run_dir, res)
                print(f"  {source} {sid}: RMSE {res.rmse:.1f} ({time.time() - t0:.0f}s)", flush=True)
        pd.DataFrame(meta_rows).to_csv(OUT / "metadata.csv", index=False)
        del df
        gc.collect()
    print(f"runtime {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
