"""Panel60 replication: may the original 20-per-study models be reused for the full-panel60 check?

Compares, for every patient of the original 153-patient panel (data/processed/metabonet_panel/), that patient's
rows in panel60 (data/processed/metabonet_panel60/) with the original rows: same patients and MetaboNet ids, same
rows (matched on patient and timestamp), same timestamps in the same order, identical basal, bolus, carbs and
other columns, and CGM equal up to floating-point rounding (max abs difference under 1e-9 mg/dL; the v1.2 drift
check found at most 5.7e-14 from interpolation arithmetic). If every check passes the decision is "reuse"
(panel_<Src>_cnn_lstm_v0 and panel_<Src>_temporal_mlp_v0 are used for those patients); otherwise "retrain"
(every panel60 patient is trained under the _rep run names).

Run:    python work/23_11/scripts/panel60_reuse_check.py
Writes: work/23_11/results/panel60/reuse_check.csv (one row per study), reuse_decision.txt ("reuse" or "retrain")
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = next(p for p in Path(__file__).resolve().parents if (p / "pyproject.toml").exists())
WEEK = Path(__file__).resolve().parent.parent

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

PANEL = ["Loop", "DCLP3", "DCLP5", "PEDAP", "Flair", "IOBP2", "ReplaceBG", "BrisT1D"]
OLD = ROOT / "data" / "processed" / "metabonet_panel"
NEW = ROOT / "data" / "processed" / "metabonet_panel60"
OUT = WEEK / "results" / "panel60"
CGM_TOL = 1e-9
META_COLS = ["subject_id", "source", "metabonet_id", "age", "modality", "cgm_device", "cgm_coverage_45d", "basal_recorded"]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    mo, mn = pd.read_csv(OLD / "metadata.csv"), pd.read_csv(NEW / "metadata.csv")
    rows, ok_all = [], True
    for s in PANEL:
        a = pd.read_parquet(OLD / f"{s}.parquet")
        b_all = pd.read_parquet(NEW / f"{s}.parquet")
        ids = set(a.subject_id)
        b = b_all[b_all.subject_id.isin(ids)]
        r = {"source": s, "orig_patients": len(ids), "orig_in_panel60": len(ids & set(b_all.subject_id)),
             "panel60_patients": b_all.subject_id.nunique(), "new_patients": len(set(b_all.subject_id) - ids),
             "rows_orig": len(a), "rows_panel60_same_patients": len(b)}
        moo = mo[mo.source == s][META_COLS].sort_values("subject_id").reset_index(drop=True)
        mnn = mn[mn.subject_id.isin(ids)][META_COLS].sort_values("subject_id").reset_index(drop=True)
        r["metadata_same"] = moo.shape == mnn.shape and bool((moo.fillna("NA").astype(str) == mnn.fillna("NA").astype(str)).all().all())
        same_shape = len(a) == len(b) and list(a.columns) == list(b.columns)
        r["same_columns"] = list(a.columns) == list(b.columns)
        if same_shape:
            a2 = a.sort_values(["subject_id", "EventDateTime"]).reset_index(drop=True)
            b2 = b.sort_values(["subject_id", "EventDateTime"]).reset_index(drop=True)
            r["same_order"] = bool((a.reset_index(drop=True)[["subject_id", "EventDateTime"]]
                                    .equals(b.reset_index(drop=True)[["subject_id", "EventDateTime"]])))
            r["same_keys"] = bool(a2[["subject_id", "EventDateTime"]].equals(b2[["subject_id", "EventDateTime"]]))
            others = [c for c in a.columns if c not in ("subject_id", "EventDateTime", "CGM")]
            r["other_columns_identical"] = bool(a2[others].equals(b2[others]))
            ca, cb = a2.CGM.to_numpy(float), b2.CGM.to_numpy(float)
            r["cgm_nan_same"] = bool((np.isnan(ca) == np.isnan(cb)).all())
            d = np.abs(ca - cb)[np.isfinite(ca) & np.isfinite(cb)]
            r["cgm_rows_differing"] = int((d > 0).sum())
            r["cgm_max_abs_diff"] = float(d.max()) if len(d) else 0.0
        else:
            r.update(same_order=False, same_keys=False, other_columns_identical=False, cgm_nan_same=False,
                     cgm_rows_differing=-1, cgm_max_abs_diff=np.nan)
        r["pass"] = bool(r["orig_in_panel60"] == r["orig_patients"] and r["metadata_same"] and same_shape
                         and r["same_order"] and r["same_keys"] and r["other_columns_identical"] and r["cgm_nan_same"]
                         and r["cgm_max_abs_diff"] < CGM_TOL)
        ok_all &= r["pass"]
        rows.append(r)
        print(r, flush=True)
    pd.DataFrame(rows).to_csv(OUT / "reuse_check.csv", index=False)
    decision = "reuse" if ok_all else "retrain"
    (OUT / "reuse_decision.txt").write_text(decision + "\n")
    print(f"decision: {decision}; new patients per study: " + ", ".join(f"{r['source']} {r['new_patients']}" for r in rows)
          + f"; total new {sum(r['new_patients'] for r in rows)}")


if __name__ == "__main__":
    sys.exit(main())
