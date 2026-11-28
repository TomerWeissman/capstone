"""Version drift check: MetaboNet v1.2 vs the older copy the existing panel and OhioT1DM frames came from.

Part 1 (panel): compares a panel rebuilt from v1.2 by work/23_11/scripts/build_metabonet_panel.py (in a
scratch dir) with data/processed/metabonet_panel/ (built Oct 17 from the older file): sources, patient ids,
row counts, timestamps, CGM and the other columns, and metadata.csv.
Part 2 (OhioT1DM): loads OhioT1DM from v1.2 with metabonet.load_source and rebuilds the CNN-LSTM
(ohiot1dm_cnn_lstm_v0) validation and test frames from its checkpoints on that data, in memory (the cache
data/processed/frames/ohiot1dm__ohiot1dm_cnn_lstm_v0.parquet is read, never written), then compares
patients, windows, issue times, targets, predictions and GARCH sigma with the cached frames.

Run:    python work/23_11/scripts/metabonet_v12_drift.py --new <scratch panel dir> [--part panel|ohio|both]
Writes: work/23_11/results/metabonet_v12_drift_panel.csv, metabonet_v12_drift_ohio.csv (per-patient tables),
        and prints the summaries used in work/23_11/results/metabonet_v12_drift.md
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = next(p for p in Path(__file__).resolve().parents if (p / "pyproject.toml").exists())
WEEK = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from azt1d import reference as ref  # noqa: E402

SOURCES = ["Loop", "DCLP3", "DCLP5", "PEDAP", "Flair", "IOBP2", "ReplaceBG", "BrisT1D"]
OLD = ROOT / "data" / "processed" / "metabonet_panel"
OUT = WEEK / "results"


def col_diff(a: pd.Series, b: pd.Series):
    """(share of rows differing, max abs diff) for two aligned columns; NaN == NaN counts as equal."""
    if pd.api.types.is_numeric_dtype(a) and pd.api.types.is_numeric_dtype(b):
        x, y = a.to_numpy(float), b.to_numpy(float)
        both_nan = np.isnan(x) & np.isnan(y)
        diff = ~both_nan & ~(x == y)
        d = np.abs(x - y)
        return float(diff.mean()), float(np.nanmax(d)) if np.isfinite(d).any() else 0.0
    eq = (a.astype(str) == b.astype(str)) | (a.isna() & b.isna())
    return float((~eq).mean()), np.nan


def panel(new_dir: Path):
    rows = []
    mo, mn = pd.read_csv(OLD / "metadata.csv"), pd.read_csv(new_dir / "metadata.csv")
    print("metadata.csv identical:", mo.equals(mn), "| shapes", mo.shape, mn.shape)
    if not mo.equals(mn):
        m = mo.merge(mn, on="subject_id", how="outer", suffixes=("_old", "_new"), indicator=True)
        print(m[m._merge != "both"][["subject_id", "_merge"]].to_string())
        for c in [c for c in mo.columns if c != "subject_id"]:
            b = m[m._merge == "both"]
            ne = ~((b[c + "_old"].astype(str) == b[c + "_new"].astype(str)) | (b[c + "_old"].isna() & b[c + "_new"].isna()))
            if ne.any():
                print(f"  metadata column {c}: {int(ne.sum())} patients differ:")
                print(b.loc[ne, ["subject_id", "source_old", c + "_old", c + "_new"]].to_string(index=False))
    for src in SOURCES:
        o, n = pd.read_parquet(OLD / f"{src}.parquet"), pd.read_parquet(new_dir / f"{src}.parquet")
        ids_o, ids_n = set(o.subject_id), set(n.subject_id)
        r = {"source": src, "patients_old": len(ids_o), "patients_new": len(ids_n),
             "same_ids": ids_o == ids_n, "rows_old": len(o), "rows_new": len(n),
             "columns_same": list(o.columns) == list(n.columns), "dtypes_same": (o.dtypes == n.dtypes).all()
             if list(o.columns) == list(n.columns) else False}
        key = ["subject_id", ref.EVENT_DATETIME]
        m = o.merge(n, on=key, how="outer", suffixes=("_old", "_new"), indicator=True)
        r["rows_only_old"] = int((m._merge == "left_only").sum())
        r["rows_only_new"] = int((m._merge == "right_only").sum())
        both = m[m._merge == "both"]
        for c in [c for c in o.columns if c not in key]:
            if c + "_new" not in m:
                continue
            share, mx = col_diff(both[c + "_old"], both[c + "_new"])
            r[f"{c}_share_diff"] = share
            r[f"{c}_max_abs_diff"] = mx
        r["frame_equal"] = o.equals(n)
        r["cgm_max_rel_diff"] = float(np.nanmax(np.abs(both.CGM_old - both.CGM_new) / both.CGM_old.abs()))
        rows.append(r)
    t = pd.DataFrame(rows)
    t.to_csv(OUT / "metabonet_v12_drift_panel.csv", index=False)
    with pd.option_context("display.width", 250, "display.max_columns", 50):
        print(t.T.to_string(float_format=lambda v: f"{v:.3g}"))


def ohio():
    import torch
    from azt1d import metabonet, uq_frames
    from azt1d.glimmer import checkpoint as ckpt
    torch.set_num_threads(2)
    run = "ohiot1dm_cnn_lstm_v0"
    cache = uq_frames.cache_path("ohiot1dm", run)
    old = pd.read_parquet(cache)
    df = metabonet.load_source("OhioT1DM")
    print(f"v1.2 OhioT1DM: {df.subject_id.nunique()} patients, {len(df)} rows after cleaning; "
          f"cached frames: {old.subject_id.nunique()} patients, {len(old)} windows")
    run_dir = ROOT / "data" / "processed" / "checkpoints" / run
    print("checkpoints:", sorted(p.name for p in run_dir.glob("*.pt")))
    rows, parts = [], []
    for sid in df.subject_id.unique():
        dfs = df[df.subject_id == sid].reset_index(drop=True)
        res = ckpt.load_result(run_dir, sid)
        r = {"patient": str(sid), "rows_v12": len(dfs), "first": dfs[ref.EVENT_DATETIME].min(),
             "last": dfs[ref.EVENT_DATETIME].max(), "has_checkpoint": res is not None}
        if res is not None:
            v, t = uq_frames.subject_frames(dfs, res, 12)
            f = pd.concat([v, t], ignore_index=True)
            f["subject_id"] = f.subject_id.astype(str)
            parts.append(f)
        rows.append(r)
    new = pd.concat(parts, ignore_index=True)
    print("patients in cache not in v1.2:", sorted(set(old.subject_id) - set(new.subject_id)),
          "| in v1.2 rebuild not in cache:", sorted(set(new.subject_id) - set(old.subject_id)))
    key = ["subject_id", "split", "issue_time"]
    m = old.merge(new, on=key, how="outer", suffixes=("_old", "_new"), indicator=True)
    per = []
    for (sid, split), g in m.groupby(["subject_id", "split"]):
        b = g[g._merge == "both"]
        r = {"patient": sid, "split": split, "windows_old": int((g._merge != "right_only").sum()),
             "windows_new": int((g._merge != "left_only").sum()), "only_old": int((g._merge == "left_only").sum()),
             "only_new": int((g._merge == "right_only").sum())}
        for c in ["actual", "pred", "sigma", "g_now", "carbs_2h", "bolus_2h", "cell"]:
            share, mx = col_diff(b[c + "_old"], b[c + "_new"])
            r[f"{c}_share_diff"], r[f"{c}_max_abs_diff"] = share, mx
        per.append(r)
    per = pd.DataFrame(per).merge(pd.DataFrame(rows), on="patient", how="outer")
    per.to_csv(OUT / "metabonet_v12_drift_ohio.csv", index=False)
    with pd.option_context("display.width", 250, "display.max_columns", 50):
        print(per.to_string())
    print("all windows: old", int((m._merge != "right_only").sum()), "new", int((m._merge != "left_only").sum()),
          "only_old", int((m._merge == "left_only").sum()), "only_new", int((m._merge == "right_only").sum()))
    b = m[m._merge == "both"]
    for c in ["actual", "pred", "sigma", "resid", "g_now", "carbs_2h", "bolus_2h", "cell"]:
        share, mx = col_diff(b[c + "_old"], b[c + "_new"])
        print(f"  {c}: share differing {share:.6f}, max abs diff {mx}")
    print("cached frame columns equal to rebuild:", list(old.columns) == list(new.columns))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--new", type=Path)
    ap.add_argument("--part", default="both", choices=["panel", "ohio", "both"])
    a = ap.parse_args()
    if a.part in ("panel", "both"):
        panel(a.new)
    if a.part in ("ohio", "both"):
        ohio()
