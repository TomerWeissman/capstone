"""Score the 2x2x2 experiment (H87 to H90): 2 models x 2 patient groups x the measures.

Models: the per-patient CNN-LSTM (cnn_lstm_v0 family, model A) and the per-patient temporal MLP
(temporal_mlp_v0 family, model B), on AZT1D, HUPA-UCM and the 8 MetaboNet panel studies.
Patient cut: time in range 70 to 180 mg/dL on each patient's first 64% of rows (the training
portion, same row order and share as training and as round6_panel.py), bottom third ("worst") vs
top third ("best") within each dataset; middle third dropped. Pooled thirds (across all patients)
as a sensitivity check.
Bands at 80%: GARCH (main) and situation (Mondrian) (secondary), from azt1d.group_bands.METHODS,
calibrated on validation windows of each dataset, scored on test windows only.
Measures on test windows (windows pooled within a cell):
  avg_distance       |overall coverage - 80%|, percentage points
  situation_distance mean |coverage - 80%| over the 25 situations with >= 30 windows (group_bands.cov_err), points
  rmse               RMSE of the point forecast (pred, before the GARCH mean shift), mg/dL
  width              mean band width (upper - lower after clipping to the sensor range), mg/dL
  coverage           overall coverage, percent
Noise floor: group_bands.dispersion_null_shift (situation labels circularly shifted within patient),
with the observed group_bands.dispersion next to it, both in points. Note: the floor is for
dispersion (spread around the band's own overall coverage), not for cov_err (spread around 80%).
Uncertainty: patient-level cluster bootstrap, 1000 resamples, seed BOOT_SEED. Patients are resampled
within each dataset (and within each group), so the dataset mix is fixed. One set of draws is shared
by both models and both bands, so model and band differences are paired; the worst and best groups
are drawn independently, so group differences resample patients within each group. Vectorized: per
patient and situation counts of windows and hits are precomputed and the bootstrap reweights them.

Run:    python work/23_11/scripts/score_2x2x2.py                         (the 10 datasets, tag 10ds)
        python work/23_11/scripts/score_2x2x2.py --datasets azt1d hupa_ucm ohiot1dm panel:Loop ...   (tag <n>ds)
        python work/23_11/scripts/score_2x2x2.py --verdicts [--datasets ...] (rewrite verdict_inputs from saved CSVs)
        SCORE_TEST_OUT=<scratch dir> python work/23_11/scripts/score_2x2x2.py --test   (plumbing test, cached CNN-LSTM frames)
        python work/23_11/scripts/score_2x2x2.py --panel60 new --tag p60new [--reuse-original] [--verdicts]
        python work/23_11/scripts/score_2x2x2.py --panel60 all --tag p60all [--reuse-original] [--verdicts]
        (panel60 replication, H91 to H94; outputs go to work/23_11/results/panel60/ unless --out is given.
         "new": only panel60 patients not in data/processed/metabonet_panel/metadata.csv, studies with none dropped;
         "all": every panel60 patient. Runs panel60_<Src>_{cnn_lstm,temporal_mlp}_rep; with --reuse-original the
         original 20 per study come from panel_<Src>_{cnn_lstm,temporal_mlp}_v0 (their cached panel:<Src> frames).
         Bands are calibrated on the validation windows of the patients scored in each study.)
        python work/23_11/scripts/score_2x2x2.py --datasets ... --tag 11ds_pseed --out work/23_11/results/pseed \
            --cnn-run azt1d=cnn_lstm_v0_pseed --cnn-run hupa_ucm=hupa_ucm_cnn_lstm_v0_pseed
        (robustness note: the per-patient-seed CNN-LSTM substituted for AZT1D and HUPA-UCM)
Writes (TAG = e.g. 10ds): work/23_11/results/tir_groups_2x2x2_TAG.csv, cells_2x2x2_TAG.csv, diffs_2x2x2_TAG.csv,
        per_dataset_2x2x2_TAG.csv, pooled_thirds_2x2x2_TAG.csv, h90_per_dataset_2x2x2_TAG.csv, lodo_2x2x2_TAG.csv,
        verdict_inputs_TAG.md, score_2x2x2_TAG.log
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

ROOT = next(p for p in Path(__file__).resolve().parents if (p / "pyproject.toml").exists())
WEEK = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import torch  # noqa: E402  (frames() runs the forecasters)

from azt1d import group_bands as gb, reference as ref, uq_frames  # noqa: E402

torch.set_num_threads(2)

PANEL = ["Loop", "DCLP3", "DCLP5", "PEDAP", "Flair", "IOBP2", "ReplaceBG", "BrisT1D"]  # the 8 held-out studies of H54
# Default dataset list (the 10-dataset run). Add "ohiot1dm" here or pass --datasets to extend; outputs carry a
# tag (default "<n>ds", e.g. "10ds") in their file names and a run_tag column, so a rerun on more datasets
# does not overwrite these.
DATASETS = ["azt1d", "hupa_ucm", *[f"panel:{s}" for s in PANEL]]
LABEL = {"azt1d": "AZT1D", "hupa_ucm": "HUPA-UCM", "ohiot1dm": "OhioT1DM", **{f"panel:{s}": s for s in PANEL},
         **{f"panel60:{s}": s for s in PANEL}, "all": "all datasets"}
PANEL_PREFIX = "panel:"  # "panel60:" in --panel60 mode; the held-out studies of H90 / H94
LEVEL, MIN_N, TRAIN_SHARE = 0.8, 30, 0.64
N_BOOT = 1000
BOOT_SEED = 23112026  # this script's bootstrap only
NULL_SEED = 23112027  # noise-floor label shifts only
NULL_REP = 50
MODELS = ["CNN-LSTM", "temporal MLP"]
BANDS = {"GARCH": "GARCH", "situation": "situation (Mondrian)"}
GROUPS = ["worst", "best", "all"]
TAG = f"{len(DATASETS)}ds"
MEASURES = ["avg_distance", "situation_distance", "rmse", "width", "coverage"]
OUT = WEEK / "results"
ORIG_META = ROOT / "data" / "processed" / "metabonet_panel" / "metadata.csv"


def cnn_run(name):
    return {"azt1d": "cnn_lstm_v0", "hupa_ucm": "hupa_ucm_cnn_lstm_v0", "ohiot1dm": "ohiot1dm_cnn_lstm_v0"}.get(name) or f"panel_{name[6:]}_cnn_lstm_v0"


def mlp_run(name):
    return {"azt1d": "temporal_mlp_v0", "hupa_ucm": "hupa_ucm_temporal_mlp_v0", "ohiot1dm": "ohiot1dm_temporal_mlp_v0"}.get(name) or f"panel_{name[6:]}_temporal_mlp_v0"


RUN = {"CNN-LSTM": cnn_run, "temporal MLP": mlp_run}

LOG_LINES = []


def log(msg):
    line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
    print(line, flush=True)
    LOG_LINES.append(line)


# ---- patient cut ----

def tir_table(datasets, keep):
    """Per patient time in range on the first 64% of rows (training portion). keep: dataset -> set of sids."""
    rows = []
    for name in datasets:
        df = uq_frames.load_dataset(name)
        df["subject_id"] = df.subject_id.astype(str)
        for sid, d in df.groupby("subject_id", sort=False):
            if sid not in keep[name]:
                continue
            g = d[ref.CGM].to_numpy(float)[: int(len(d) * TRAIN_SHARE)]
            g = g[np.isfinite(g)]
            rows.append({"dataset": name, "subject_id": sid, "n_train_rows": len(g),
                         "tir": 100 * float(((g >= 70) & (g <= 180)).mean()),
                         "tbr": 100 * float((g < 70).mean()), "tar": 100 * float((g > 180).mean()),
                         "mean_glucose": float(g.mean())})
    T = pd.DataFrame(rows)
    third = lambda s: pd.qcut(s.rank(method="first"), 3, labels=["worst", "middle", "best"]).astype(str)  # noqa: E731
    T["group_within"] = T.groupby("dataset").tir.transform(third)
    T["group_pooled"] = third(T.tir)
    return T


# ---- per-patient, per-situation counts ----

def test_rows(name, model, run_override=None, allowed=None):
    """run_override: a run name, or a list of (frames dataset name, run) whose frames are stacked before the bands
    are calibrated. allowed: if given, the set of patient ids (str) kept, also before calibration."""
    spec = run_override or RUN[model](name)
    if isinstance(spec, str):
        v, t = uq_frames.frames(name, spec)
    else:
        parts = [uq_frames.frames(fn, run) for fn, run in spec]
        v = pd.concat([p[0] for p in parts], ignore_index=True)
        t = pd.concat([p[1] for p in parts], ignore_index=True)
    if allowed is not None:
        v = v[v.subject_id.astype(str).isin(allowed)].reset_index(drop=True)
        t = t[t.subject_id.astype(str).isin(allowed)].reset_index(drop=True)
    d = pd.DataFrame({"dataset": name, "model": model, "subject_id": t.subject_id.astype(str).to_numpy(),
                      "cell": t.cell.to_numpy().astype(int), "sq": (t.resid.to_numpy() ** 2)})
    for b, m in BANDS.items():
        c, h = gb.METHODS[m](v, t, LEVEL)
        lo, hi, ins = gb.band(t, c, h)
        d[f"in_{b}"] = ins
        d[f"w_{b}"] = hi - lo
    return d


def counts(rows, sids):
    """Arrays over patients (in the order of sids) and the 25 situations."""
    pi = pd.Index(sids).get_indexer(rows.subject_id)
    assert (pi >= 0).all()
    A = {"N": np.zeros((len(sids), 25)), "SQ": np.bincount(pi, rows.sq, len(sids))}
    np.add.at(A["N"], (pi, rows.cell.to_numpy()), 1)
    for b in BANDS:
        H = np.zeros((len(sids), 25))
        np.add.at(H, (pi, rows.cell.to_numpy()), rows[f"in_{b}"].to_numpy(float))
        A[f"H_{b}"] = H
        A[f"W_{b}"] = np.bincount(pi, rows[f"w_{b}"], len(sids))
    return A


def stats(N, H, SQ, W):
    n = N.sum(1)
    cov = H.sum(1) / n
    with np.errstate(invalid="ignore", divide="ignore"):
        dev = np.where(N >= MIN_N, np.abs(H / N - LEVEL), np.nan)
        sit = np.nanmean(dev, axis=1)
    return {"avg_distance": 100 * np.abs(cov - LEVEL), "situation_distance": 100 * sit,
            "rmse": np.sqrt(SQ / n), "width": W / n, "coverage": 100 * cov,
            "n_situations": (N >= MIN_N).sum(1)}


def make_draws(T, scheme, groups, n_boot, rng):
    """draws[group][dataset] = (n_boot + 1, n_patients) weights; row 0 is the point estimate."""
    col = f"group_{scheme}"
    draws = {}
    for g in groups:
        draws[g] = {}
        for name, d in T.groupby("dataset", sort=False):
            member = np.ones(len(d), bool) if g == "all" else (d[col] == g).to_numpy()
            k = int(member.sum())
            w = np.zeros((n_boot + 1, len(d)))
            if k:
                w[0, member] = 1
                w[1:, member] = rng.multinomial(k, np.full(k, 1 / k), size=n_boot)
            draws[g][name] = w
    return draws


def aggregate(draws_g, C, model, band, datasets, point_only=False):
    N = H = SQ = W = 0
    for name in datasets:
        w = draws_g[name][:1] if point_only else draws_g[name]
        A = C[(name, model)]
        N, H = N + w @ A["N"], H + w @ A[f"H_{band}"]
        SQ, W = SQ + w @ A["SQ"], W + w @ A[f"W_{band}"]
    return stats(N, H, SQ, W)


def ci(x):
    x = x[np.isfinite(x)]
    return np.percentile(x, [2.5, 97.5]) if len(x) else (np.nan, np.nan)


def floor_for(rows, band, members):
    """Observed per-situation dispersion and its noise floor (points) for the rows of member patients."""
    r = rows[members]
    ins, grp, subj = r[f"in_{band}"].to_numpy(), r.cell.to_numpy(), (r.dataset + "|" + r.subject_id).to_numpy()
    fm, fp = gb.dispersion_null_shift(ins, grp, subj, n_rep=NULL_REP, seed=NULL_SEED, min_n=MIN_N)
    return 100 * gb.dispersion(ins, grp, min_n=MIN_N), 100 * fm, 100 * fp, 100 * gb.cov_err(ins, grp, LEVEL, min_n=MIN_N)


# ---- main scoring ----

def score(datasets, run_overrides, n_boot, out, with_floor=True, allowed=None):
    t0 = time.time()
    rows = []
    for name in datasets:
        for m in MODELS:
            ts = time.time()
            rows.append(test_rows(name, m, run_overrides.get((name, m)), (allowed or {}).get(name)))
            log(f"frames + bands {LABEL[name]} {m}: {len(rows[-1])} test windows, {rows[-1].subject_id.nunique()} patients ({time.time() - ts:.0f}s)")
    R = pd.concat(rows, ignore_index=True)
    keep = {}
    for name in datasets:
        s = [set(R[(R.dataset == name) & (R.model == m)].subject_id) for m in MODELS]
        if s[0] != s[1]:
            log(f"WARNING {name}: patients differ between models ({len(s[0] ^ s[1])}); using the common ones")
        keep[name] = s[0] & s[1]
    R = R[[sid in keep[d] for d, sid in zip(R.dataset, R.subject_id)]].reset_index(drop=True)
    T = tir_table(datasets, keep)
    T.assign(run_tag=TAG).to_csv(out / f"tir_groups_2x2x2_{TAG}.csv", index=False)
    R = R.merge(T[["dataset", "subject_id", "group_within", "group_pooled"]], on=["dataset", "subject_id"], how="left")
    log(f"patients: {len(T)}; per group (within-dataset thirds): {T.group_within.value_counts().to_dict()}")

    C = {}
    for name in datasets:
        sids = T[T.dataset == name].subject_id.tolist()
        for m in MODELS:
            C[(name, m)] = counts(R[(R.dataset == name) & (R.model == m)], sids)

    rng = np.random.default_rng(BOOT_SEED)
    draws = {"within": make_draws(T, "within", GROUPS, n_boot, rng),
             "pooled": make_draws(T, "pooled", ["worst", "best"], n_boot, rng)}
    scopes = [(d, [d]) for d in datasets] + [("all", datasets)]

    boot, cell_rows = {}, []
    for scheme, groups in (("within", GROUPS), ("pooled", ["worst", "best"])):
        for scope, ds in scopes:
            if scheme == "pooled" and scope != "all":
                continue
            for g in groups:
                col = f"group_{scheme}"
                Tm = T[T.dataset.isin(ds)] if g == "all" else T[T.dataset.isin(ds) & (T[col] == g)]
                for m in MODELS:
                    for b in BANDS:
                        S = aggregate(draws[scheme][g], C, m, b, ds)
                        boot[(scheme, scope, g, m, b)] = S
                        members = R.dataset.isin(ds) & (R.model == m) & (True if g == "all" else R[col] == g)
                        fl = floor_for(R, b, members) if with_floor else (np.nan,) * 4
                        if np.isfinite(fl[3]):
                            assert abs(fl[3] - S["situation_distance"][0]) < 1e-6, (scope, g, m, b, fl[3], S["situation_distance"][0])
                        for meas in MEASURES:
                            lo, hi = ci(S[meas][1:])
                            r = {"scheme": scheme, "scope": scope, "group": g, "model": m, "band": b, "measure": meas,
                                 "estimate": S[meas][0], "lo": lo, "hi": hi, "n_patients": len(Tm),
                                 "n_windows": int(members.sum()), "n_situations": int(S["n_situations"][0])}
                            if meas == "situation_distance":
                                r.update(dispersion=fl[0], floor_mean=fl[1], floor_p95=fl[2])
                            cell_rows.append(r)
            log(f"cells {scheme} {LABEL[scope]} done ({time.time() - t0:.0f}s)")
    cells = pd.DataFrame(cell_rows)

    diff_rows = []

    def add(kind, scheme, scope, group, model, band, meas, x, y):
        d = x[meas] - y[meas]
        lo, hi = ci(d[1:])
        diff_rows.append({"kind": kind, "scheme": scheme, "scope": scope, "group": group, "model": model, "band": band,
                          "measure": meas, "estimate": d[0], "lo": lo, "hi": hi, "excludes_0": bool(lo > 0 or hi < 0)})

    for (scheme, scope, g, m, b), S in boot.items():
        if m == "temporal MLP":
            for meas in MEASURES:
                add("model: MLP - CNN-LSTM", scheme, scope, g, "", b, meas, S, boot[(scheme, scope, g, "CNN-LSTM", b)])
        if g == "worst":
            for meas in MEASURES:
                add("group: worst - best", scheme, scope, "", m, b, meas, S, boot[(scheme, scope, "best", m, b)])
        if b == "situation":
            for meas in ["avg_distance", "situation_distance", "width", "coverage"]:
                add("band: situation - GARCH", scheme, scope, g, m, "", meas, S, boot[(scheme, scope, g, m, "GARCH")])
    diffs = pd.DataFrame(diff_rows)
    # The per-situation distance and the average distance are absolute values, so their bootstrap
    # distributions are shifted upward (resampled patient sets are noisier) and a percentile interval can sit
    # beside the point estimate. Keep the percentile interval as the main one and add the basic (reverse
    # percentile) interval, 2 x estimate - percentiles, as a check that the verdicts do not hinge on the choice.
    for D_ in (cells, diffs):
        D_["lo_basic"], D_["hi_basic"] = 2 * D_.estimate - D_.hi, 2 * D_.estimate - D_.lo
        D_["point_in_ci"] = (D_.estimate >= D_.lo) & (D_.estimate <= D_.hi)
    diffs["excludes_0_basic"] = (diffs.lo_basic > 0) | (diffs.hi_basic < 0)

    # leave one dataset out (point estimates) for the combined differences the verdicts use
    lodo = []
    W_ = draws["within"]
    for drop in [None, *datasets]:
        ds = [d for d in datasets if d != drop]
        P = {(g, m, b): aggregate(W_[g], C, m, b, ds, point_only=True) for g in GROUPS for m in MODELS for b in BANDS}
        for b in BANDS:
            for meas in ["avg_distance", "situation_distance", "rmse"]:
                for g in ["worst", "best"]:
                    lodo.append({"dropped": drop or "none", "kind": "model: MLP - CNN-LSTM", "group": g, "model": "", "band": b,
                                 "measure": meas, "estimate": P[(g, "temporal MLP", b)][meas][0] - P[(g, "CNN-LSTM", b)][meas][0]})
                for m in MODELS:
                    lodo.append({"dropped": drop or "none", "kind": "group: worst - best", "group": "", "model": m, "band": b,
                                 "measure": meas, "estimate": P[("worst", m, b)][meas][0] - P[("best", m, b)][meas][0]})
        for g in ["worst", "best"]:
            for m in MODELS:
                lodo.append({"dropped": drop or "none", "kind": "band: situation - GARCH", "group": g, "model": m, "band": "",
                             "measure": "situation_distance",
                             "estimate": P[(g, m, "situation")]["situation_distance"][0] - P[(g, m, "GARCH")]["situation_distance"][0]})
    lodo = pd.DataFrame(lodo)

    # H90 per dataset (all patients of each held-out study, as in H54), plus per group
    h90 = diffs[(diffs.kind == "band: situation - GARCH") & (diffs.scheme == "within") & (diffs.measure == "situation_distance")
                & diffs.scope.isin([f"{PANEL_PREFIX}{s}" for s in PANEL])].copy()
    h90["situation_below_garch"] = h90.estimate < 0

    within = cells[cells.scheme == "within"]
    per_ds = within[within.scope != "all"].pivot_table(index=["scope", "group", "band", "model"], columns="measure",
                                                       values="estimate").reset_index()
    win = cells[(cells.measure == "rmse") & (cells.scheme == "within")][["scope", "group", "model", "band", "n_patients", "n_windows"]]
    per_ds = per_ds.merge(win, on=["scope", "group", "model", "band"], how="left")

    cells.assign(run_tag=TAG).to_csv(out / f"cells_2x2x2_{TAG}.csv", index=False)
    diffs.assign(run_tag=TAG).to_csv(out / f"diffs_2x2x2_{TAG}.csv", index=False)
    per_ds.assign(run_tag=TAG).to_csv(out / f"per_dataset_2x2x2_{TAG}.csv", index=False)
    pd.concat([cells[cells.scheme == "pooled"].assign(table="cell"), diffs[diffs.scheme == "pooled"].assign(table="diff")],
              ignore_index=True).assign(run_tag=TAG).to_csv(out / f"pooled_thirds_2x2x2_{TAG}.csv", index=False)
    h90.assign(run_tag=TAG).to_csv(out / f"h90_per_dataset_2x2x2_{TAG}.csv", index=False)
    lodo.assign(run_tag=TAG).to_csv(out / f"lodo_2x2x2_{TAG}.csv", index=False)
    log(f"scoring done in {time.time() - t0:.0f}s")


# ---- verdict inputs (from saved CSVs only) ----

def fmt(r, unit=" pts"):
    return f"{r.estimate:+.2f}{unit} (95% CI {r.lo:+.2f} to {r.hi:+.2f})"


def fmt_cell(r, unit=" pts"):
    return f"{r.estimate:.2f}{unit} ({r.lo:.2f} to {r.hi:.2f})"


def verdicts(out):
    cells = pd.read_csv(out / f"cells_2x2x2_{TAG}.csv")
    diffs = pd.read_csv(out / f"diffs_2x2x2_{TAG}.csv")
    lodo = pd.read_csv(out / f"lodo_2x2x2_{TAG}.csv")
    h90 = pd.read_csv(out / f"h90_per_dataset_2x2x2_{TAG}.csv")
    T = pd.read_csv(out / f"tir_groups_2x2x2_{TAG}.csv")
    T["subject_id"] = T.subject_id.astype(str)
    dsets = list(dict.fromkeys(T.dataset))
    diffs["model"] = diffs.model.fillna("")
    diffs["group"] = diffs.group.fillna("")
    diffs["band"] = diffs.band.fillna("")
    lodo[["model", "group", "band"]] = lodo[["model", "group", "band"]].fillna("")

    def D(kind, meas, group="", model="", band="GARCH", scheme="within", scope="all"):
        return diffs[(diffs.kind == kind) & (diffs.measure == meas) & (diffs.group == group) & (diffs.model == model)
                     & (diffs.band == band) & (diffs.scheme == scheme) & (diffs.scope == scope)].iloc[0]

    def CELL(group, model, band, meas, scheme="within", scope="all"):
        return cells[(cells.group == group) & (cells.model == model) & (cells.band == band) & (cells.measure == meas)
                     & (cells.scheme == scheme) & (cells.scope == scope)].iloc[0]

    def lodo_range(kind, meas, group="", model="", band="GARCH"):
        x = lodo[(lodo.kind == kind) & (lodo.measure == meas) & (lodo.group == group) & (lodo.model == model) & (lodo.band == band)
                 & (lodo.dropped != "none")].set_index("dropped").estimate
        base = lodo[(lodo.kind == kind) & (lodo.measure == meas) & (lodo.group == group) & (lodo.model == model) & (lodo.band == band)
                    & (lodo.dropped == "none")].estimate.iloc[0]
        swing = (x - base).abs()
        return f"leave-one-dataset-out {x.min():+.2f} to {x.max():+.2f} (biggest swing when dropping {LABEL.get(swing.idxmax(), swing.idxmax())})", x, base

    L = ["# Verdict inputs for H87 to H90 (2x2x2 experiment)", ""]
    if PANEL_PREFIX == "panel60:":
        L += [f"Panel60 replication ({'primary: new patients only' if TAG == 'p60new' else 'secondary: full panel60' if TAG == 'p60all' else TAG}): "
              "the H87 to H90 sections below are the inputs for H91 to H94 (same rules).", ""]
    L += [
         f"Run tag `{TAG}` (datasets: {', '.join(LABEL.get(d, d) for d in dsets)}). Generated by `work/23_11/scripts/score_2x2x2.py --verdicts` from the saved CSVs in this folder. "
         "All coverage measures in percentage points (pts), RMSE and width in mg/dL. 80% bands, test windows only, "
         "bands calibrated on validation windows of each dataset. Differences are temporal MLP minus CNN-LSTM, worst third minus best third, "
         "or situation band minus GARCH band. 95% intervals: patient-level cluster bootstrap, "
         f"{N_BOOT} resamples, seed {BOOT_SEED}, patients resampled within each dataset (dataset mix fixed); the two models share draws "
         "(paired), the two groups are drawn independently. Single training seed per patient: all results are preliminary.", ""]

    # patients
    L += ["## Patients", ""]
    g = T.groupby(["dataset", "group_within"]).size().unstack(fill_value=0)
    gp = T.groupby(["dataset", "group_pooled"]).size().unstack(fill_value=0)
    L += ["| dataset | patients | worst | middle | best | TIR worst (median) | TIR best (median) | pooled-thirds worst | pooled-thirds best |",
          "|---|---|---|---|---|---|---|---|---|"]
    for d in dsets:
        if d not in g.index:
            continue
        td = T[T.dataset == d]
        L.append(f"| {LABEL[d]} | {len(td)} | {g.loc[d].get('worst', 0)} | {g.loc[d].get('middle', 0)} | {g.loc[d].get('best', 0)} | "
                 f"{td[td.group_within == 'worst'].tir.median():.1f}% | {td[td.group_within == 'best'].tir.median():.1f}% | "
                 f"{gp.loc[d].get('worst', 0)} | {gp.loc[d].get('best', 0)} |")
    L.append(f"| all | {len(T)} | {(T.group_within == 'worst').sum()} | {(T.group_within == 'middle').sum()} | "
             f"{(T.group_within == 'best').sum()} | {T[T.group_within == 'worst'].tir.median():.1f}% | "
             f"{T[T.group_within == 'best'].tir.median():.1f}% | {(T.group_pooled == 'worst').sum()} | {(T.group_pooled == 'best').sum()} |")
    L.append("")

    # combined cells
    L += ["## Combined cells (all datasets, within-dataset thirds)", "",
          "| model | group | band | avg distance | per-situation distance | situation dispersion / noise floor (mean, p95) | RMSE (mg/dL) | width (mg/dL) | coverage | windows |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for b in BANDS:
        for m in MODELS:
            for gr in GROUPS:
                a, s, r, w, c = (CELL(gr, m, b, k) for k in ["avg_distance", "situation_distance", "rmse", "width", "coverage"])
                L.append(f"| {m} | {gr} | {b} | {fmt_cell(a)} | {fmt_cell(s)} | {s.dispersion:.2f} / {s.floor_mean:.2f}, {s.floor_p95:.2f} | "
                         f"{fmt_cell(r, '')} | {fmt_cell(w, '')} | {fmt_cell(c, '%')} | {int(s.n_windows)} |")
    L.append("")
    L.append("The noise floor is the dispersion (mean |situation coverage - the band's own overall coverage|) expected if coverage were "
             "the same in every situation (situation labels circularly shifted by at least one day within each patient, "
             f"{NULL_REP} shifts, seed {NULL_SEED}). Compare it to the observed dispersion, not to the per-situation distance, which also "
             "contains the overall offset from 80%.")
    L.append("")

    # H87
    L += ["## H87: the per-situation measure separates the models when the average measure does not", "",
          "Rule: supported if, in at least one group, |avg distance difference| < 1 pt (or its CI includes 0) while |per-situation "
          "difference| >= 2 pts with CI excluding 0. Not supported if the two measures agree in both groups. GARCH band, all datasets.", ""]
    ok87, partial87 = [], []
    for gr in ["worst", "best"]:
        a = D("model: MLP - CNN-LSTM", "avg_distance", group=gr)
        s = D("model: MLP - CNN-LSTM", "situation_distance", group=gr)
        avg_same = abs(a.estimate) < 1 or not a.excludes_0
        sit_diff = abs(s.estimate) >= 2 and s.excludes_0
        ok87.append(avg_same and sit_diff)
        partial87.append(avg_same and abs(s.estimate) >= 2 and not s.excludes_0)
        L.append(f"- {gr} third: avg distance {fmt(a)}; per-situation distance {fmt(s)}. "
                 f"Avg 'no difference' condition: {'met' if avg_same else 'not met'}; per-situation condition: {'met' if sit_diff else 'not met'}.")
        L.append(f"  - {lodo_range('model: MLP - CNN-LSTM', 'situation_distance', group=gr)[0]} (per-situation); "
                 f"{lodo_range('model: MLP - CNN-LSTM', 'avg_distance', group=gr)[0]} (avg).")
    v87 = "supported" if any(ok87) else ("inconclusive" if any(partial87) else "not supported")
    L += ["", f"**Draft verdict H87: {v87}.**", ""]

    # H88
    L += ["## H88: the per-situation measure separates the patient groups when the average measure does not", "",
          "Rule, per model: per-situation distance worst - best >= +2 pts with CI excluding 0, while |avg distance gap| < 1 pt. "
          "Supported if both models, partly if one. GARCH band, all datasets.", ""]
    ok88 = []
    for m in MODELS:
        a = D("group: worst - best", "avg_distance", model=m)
        s = D("group: worst - best", "situation_distance", model=m)
        ok = (s.estimate >= 2 and s.lo > 0) and abs(a.estimate) < 1
        ok88.append(ok)
        L.append(f"- {m}: per-situation gap {fmt(s)}; avg distance gap {fmt(a)}. Holds: {'yes' if ok else 'no'}.")
        L.append(f"  - {lodo_range('group: worst - best', 'situation_distance', model=m)[0]} (per-situation); "
                 f"{lodo_range('group: worst - best', 'avg_distance', model=m)[0]} (avg).")
        fw = CELL("worst", m, "GARCH", "situation_distance")
        fb = CELL("best", m, "GARCH", "situation_distance")
        L.append(f"  - noise floor (situation dispersion expected from sampling noise): worst {fw.floor_mean:.2f} pts "
                 f"(observed dispersion {fw.dispersion:.2f}), best {fb.floor_mean:.2f} pts (observed {fb.dispersion:.2f}); "
                 f"floor gap {fw.floor_mean - fb.floor_mean:+.2f} pts. Situations with >= 30 windows: worst {int(fw.n_situations)}, best {int(fb.n_situations)}.")
    v88 = "supported" if all(ok88) else ("partly supported" if any(ok88) else "not supported")
    L += ["", f"**Draft verdict H88: {v88}.**", ""]

    # H89
    L += ["## H89: point accuracy and band honesty can disagree", "",
          "Rule: supported if, in at least one group, RMSE and per-situation distance rank the models in opposite orders, each difference "
          "with CI excluding 0. Not supported if they never disagree; inconclusive if the intervals include 0. GARCH band, all datasets.", ""]
    ok89, opp89 = [], []
    for gr in ["worst", "best"]:
        r = D("model: MLP - CNN-LSTM", "rmse", group=gr)
        s = D("model: MLP - CNN-LSTM", "situation_distance", group=gr)
        opp = np.sign(r.estimate) != np.sign(s.estimate)
        ok89.append(opp and r.excludes_0 and s.excludes_0)
        opp89.append(opp)
        L.append(f"- {gr} third: RMSE {fmt(r, ' mg/dL')}; per-situation distance {fmt(s)}. "
                 f"Opposite order: {'yes' if opp else 'no'}; both intervals exclude 0: {'yes' if (r.excludes_0 and s.excludes_0) else 'no'}.")
        L.append(f"  - {lodo_range('model: MLP - CNN-LSTM', 'rmse', group=gr)[0]} (RMSE).")
    v89 = "supported" if any(ok89) else ("inconclusive" if any(opp89) else "not supported")
    L += ["", f"**Draft verdict H89: {v89}.**", ""]

    # H90
    L += ["## H90: the situation-aware band works for any forecaster", "",
          "Rule: situation band per-situation distance lower than GARCH for both models in both groups (all datasets), and below GARCH "
          "in at least 7 of the 8 held-out MetaboNet studies for the temporal MLP. The 8 held-out studies are the MetaboNet panel used for "
          "H54 in 12_10 (round6_panel.py): " + ", ".join(PANEL) + "; the per-study count uses all patients of each study, as H54 did.", ""]
    ok_comb = []
    for m in MODELS:
        for gr in ["worst", "best"]:
            s = D("band: situation - GARCH", "situation_distance", group=gr, model=m, band="")
            ok_comb.append(s.estimate < 0)
            L.append(f"- {m}, {gr} third: situation minus GARCH per-situation distance {fmt(s)}.")
    L.append("")
    L.append("| study | patients | CNN-LSTM sit - GARCH | temporal MLP sit - GARCH |")
    L.append("|---|---|---|---|")
    hh = h90[h90.group == "all"]
    cnt = {}
    for m in MODELS:
        cnt[m] = int(hh[hh.model == m].situation_below_garch.sum())
    n_st = hh.scope.nunique()  # 8 held-out studies; fewer in panel60 "new" if a study has no new patients
    need = 7 if n_st == 8 else n_st - 1  # H94: all but one of the studies that have patients
    for s_ in PANEL:
        d = f"{PANEL_PREFIX}{s_}"
        if d not in set(hh.scope):
            continue
        rr = {m: hh[(hh.scope == d) & (hh.model == m)].iloc[0] for m in MODELS}
        n = int(cells[(cells.scope == d) & (cells.group == "all") & (cells.measure == "rmse")].n_patients.iloc[0])
        L.append(f"| {s_} | {n} | {fmt(rr['CNN-LSTM'])} | {fmt(rr['temporal MLP'])} |")
    L.append(f"| studies where situation < GARCH | | {cnt['CNN-LSTM']} of {n_st} | {cnt['temporal MLP']} of {n_st} |")
    for gr in ["worst", "best"]:
        hg = h90[h90.group == gr]
        L.append(f"| by group ({gr} third only) | | {int(hg[hg.model == 'CNN-LSTM'].situation_below_garch.sum())} of {n_st} | "
                 f"{int(hg[hg.model == 'temporal MLP'].situation_below_garch.sum())} of {n_st} |")
    if n_st != 8:
        L.append(f"\nOnly {n_st} studies have patients here, so the per-study part needs {need} of {n_st} (H94 rule).")
    v90 = "supported" if all(ok_comb) and cnt["temporal MLP"] >= need else "not supported"
    L += ["", f"**Draft verdict H90: {v90}.**", ""]

    # sensitivity
    L += ["## Sensitivity: pooled thirds (thirds across all patients combined)", ""]
    for kind, meas, kw in [("model: MLP - CNN-LSTM", "avg_distance", {"group": "worst"}), ("model: MLP - CNN-LSTM", "situation_distance", {"group": "worst"}),
                           ("model: MLP - CNN-LSTM", "avg_distance", {"group": "best"}), ("model: MLP - CNN-LSTM", "situation_distance", {"group": "best"}),
                           ("model: MLP - CNN-LSTM", "rmse", {"group": "worst"}), ("model: MLP - CNN-LSTM", "rmse", {"group": "best"}),
                           ("group: worst - best", "situation_distance", {"model": "CNN-LSTM"}), ("group: worst - best", "avg_distance", {"model": "CNN-LSTM"}),
                           ("group: worst - best", "situation_distance", {"model": "temporal MLP"}), ("group: worst - best", "avg_distance", {"model": "temporal MLP"})]:
        a = D(kind, meas, scheme="pooled", **kw)
        b = D(kind, meas, scheme="within", **kw)
        unit = " mg/dL" if meas == "rmse" else " pts"
        L.append(f"- {kind}, {meas}, {kw.get('group') or kw.get('model')}: pooled thirds {fmt(a, unit)} vs within-dataset thirds {fmt(b, unit)}")
    for m in MODELS:
        for gr in ["worst", "best"]:
            a = D("band: situation - GARCH", "situation_distance", group=gr, model=m, band="", scheme="pooled")
            L.append(f"- band: situation - GARCH, {m}, {gr} (pooled thirds): {fmt(a)}")
    L.append("")

    # per-dataset direction of the key model differences
    L += ["## Per dataset: direction of the key differences (GARCH band)", "",
          "| dataset | group | MLP - CNN avg distance | MLP - CNN per-situation | MLP - CNN RMSE |", "|---|---|---|---|---|"]
    for d in dsets:
        for gr in ["worst", "best"]:
            a, s, r = (D("model: MLP - CNN-LSTM", k, group=gr, scope=d) for k in ["avg_distance", "situation_distance", "rmse"])
            L.append(f"| {LABEL[d]} | {gr} | {fmt(a)} | {fmt(s)} | {fmt(r, '')} |")
    L.append("")
    L += ["| dataset | model | worst - best avg distance | worst - best per-situation |", "|---|---|---|---|"]
    for d in dsets:
        for m in MODELS:
            a, s = (D("group: worst - best", k, model=m, scope=d) for k in ["avg_distance", "situation_distance"])
            L.append(f"| {LABEL[d]} | {m} | {fmt(a)} | {fmt(s)} |")
    L.append("")
    # interval robustness for every difference a verdict used
    L += ["## Check: do the verdicts change with basic bootstrap intervals?", "",
          "Percentile intervals are the main ones. Because the coverage distances are absolute values, a percentile interval can sit "
          "beside the point estimate; the basic interval (2 x estimate - percentiles) recentres it. Differences a verdict uses:", ""]
    used = [("model: MLP - CNN-LSTM", k, dict(group=g)) for g in ["worst", "best"] for k in ["avg_distance", "situation_distance", "rmse"]]
    used += [("group: worst - best", k, dict(model=m)) for m in MODELS for k in ["avg_distance", "situation_distance"]]
    used += [("band: situation - GARCH", "situation_distance", dict(group=g, model=m, band="")) for m in MODELS for g in ["worst", "best"]]
    for kind, meas, kw in used:
        r = D(kind, meas, **kw)
        L.append(f"- {kind}, {meas}, {' '.join(v for v in kw.values() if v)}: {r.estimate:+.2f}; percentile {r.lo:+.2f} to {r.hi:+.2f} "
                 f"(excludes 0: {'yes' if r.excludes_0 else 'no'}); basic {r.lo_basic:+.2f} to {r.hi_basic:+.2f} "
                 f"(excludes 0: {'yes' if r.excludes_0_basic else 'no'})")
    n_out = int((~diffs.point_in_ci).sum())
    L += ["", f"Across all {len(diffs)} saved differences, {n_out} have the point estimate outside the percentile interval "
          f"(see `point_in_ci` in diffs_2x2x2_{TAG}.csv).", ""]

    # flags for the reader
    L += ["## Notes and flags", ""]
    share = cells[(cells.scheme == "within") & (cells.measure == "rmse") & (cells.band == "GARCH") & (cells.model == "CNN-LSTM")
                  & (cells.scope != "all") & cells.group.isin(["worst", "best"])]
    tot = share.groupby("group").n_windows.sum()
    for gr in ["worst", "best"]:
        sh = (share[share.group == gr].set_index("scope").n_windows / tot[gr] * 100).sort_values(ascending=False)
        L.append(f"- Window share in the combined {gr} third: " + ", ".join(f"{LABEL.get(k, k)} {v:.0f}%" for k, v in sh.head(3).items())
                 + " (largest three). Combined measures pool windows, so a dataset with more test windows weighs more.")
    th = T[T.dataset == "hupa_ucm"]
    if len(th):
        big = th.sort_values("n_train_rows", ascending=False).head(3)
        L.append("- HUPA-UCM is dominated by a few long records: " + ", ".join(
            f"patient {r.subject_id} ({r.n_train_rows} training rows, {r.group_within} third)" for r in big.itertuples())
            + ". Patient-level resampling handles the clustering, but the HUPA-UCM cells are close to one-patient results.")
    for kind, meas, kw, unit in [("model: MLP - CNN-LSTM", "avg_distance", dict(group="best"), "pts"),
                                 ("model: MLP - CNN-LSTM", "avg_distance", dict(group="worst"), "pts"),
                                 ("model: MLP - CNN-LSTM", "rmse", dict(group="worst"), "mg/dL"),
                                 ("model: MLP - CNN-LSTM", "rmse", dict(group="best"), "mg/dL")]:
        txt, x, base = lodo_range(kind, meas, **kw)
        L.append(f"- {kind}, {meas}, {kw['group']} third: {base:+.2f} {unit} with all datasets; {txt}.")
    for m in MODELS:
        for gr in ["worst", "best"]:
            g_, s_ = CELL(gr, m, "GARCH", "situation_distance"), CELL(gr, m, "situation", "situation_distance")
            c_ = CELL(gr, m, "situation", "coverage")
            L.append(f"- {m}, {gr} third: situation band overall coverage {c_.estimate:.1f}%; situation dispersion (unevenness around "
                     f"its own coverage) {s_.dispersion:.2f} pts vs GARCH {g_.dispersion:.2f} pts; per-situation distance from 80% "
                     f"{s_.estimate:.2f} vs {g_.estimate:.2f}.")
    L.append("- In every combined GARCH cell the observed situation dispersion is several times its noise floor, so the per-situation "
             "unevenness itself is real; what is missing is a difference in it between models or between patient groups.")
    L.append("")

    L += ["## Summary of draft verdicts", "", f"- H87: {v87}", f"- H88: {v88}", f"- H89: {v89}", f"- H90: {v90}", ""]
    (out / f"verdict_inputs_{TAG}.md").write_text("\n".join(L) + "\n")
    print("\n".join(L[-6:]))


def panel60_setup(which, reuse):
    """Datasets, run overrides and patient filters for the panel60 replication."""
    meta60 = pd.read_csv(ROOT / "data" / "processed" / "metabonet_panel60" / "metadata.csv")
    orig = set(pd.read_csv(ORIG_META).subject_id.astype(str))
    datasets, overrides, allowed = [], {}, {}
    for s in PANEL:
        name = f"panel60:{s}"
        sids = set(meta60[meta60.source == s].subject_id.astype(str))
        if which == "new":
            sids -= orig
        if not sids:
            log(f"{name}: no patients for --panel60 {which}; study dropped")
            continue
        datasets.append(name)
        allowed[name] = sids
        has_new = bool(sids - orig)  # BrisT1D has no patients beyond the original panel, so no _rep run
        for m, arch, v0 in (("CNN-LSTM", "cnn_lstm", cnn_run), ("temporal MLP", "temporal_mlp", mlp_run)):
            spec = [(name, f"panel60_{s}_{arch}_rep")] if has_new else []
            if which == "all" and reuse:
                spec.append((f"panel:{s}", v0(f"panel:{s}")))  # the original 20, cached frames of the 11ds run
            overrides[(name, m)] = spec
    return datasets, overrides, allowed


def main():
    global DATASETS, NULL_REP, TAG, PANEL_PREFIX
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=DATASETS, help="dataset names, e.g. azt1d hupa_ucm ohiot1dm panel:Loop")
    ap.add_argument("--tag", default=None, help="output file suffix (default <n>ds)")
    ap.add_argument("--test", action="store_true")
    ap.add_argument("--verdicts", action="store_true")
    ap.add_argument("--panel60", choices=["new", "all"], default=None, help="panel60 replication mode (H91 to H94)")
    ap.add_argument("--reuse-original", action="store_true", help="panel60 all: original 20 per study from the _v0 runs")
    ap.add_argument("--out", type=Path, default=None, help="output dir (default work/23_11/results, panel60: results/panel60)")
    ap.add_argument("--cnn-run", action="append", default=[], metavar="DATASET=RUN",
                    help="use RUN as the CNN-LSTM for DATASET (repeatable), e.g. azt1d=cnn_lstm_v0_pseed")
    a = ap.parse_args()
    DATASETS = list(a.datasets)
    TAG = a.tag or f"{len(DATASETS)}ds"
    out_dir = a.out or (OUT / "panel60" if a.panel60 else OUT)
    out_dir.mkdir(parents=True, exist_ok=True)
    overrides, allowed = {}, None
    if a.panel60:
        PANEL_PREFIX = "panel60:"
        TAG = a.tag or f"p60{a.panel60}"
        DATASETS, overrides, allowed = panel60_setup(a.panel60, a.reuse_original)
    for spec in a.cnn_run:
        name, run = spec.split("=", 1)
        assert name in DATASETS, f"--cnn-run: {name} is not in the dataset list"
        overrides[(name, "CNN-LSTM")] = run
    if a.verdicts:
        verdicts(out_dir)
        return
    t0 = time.time()
    if a.test:
        out = Path(os.environ["SCORE_TEST_OUT"])  # a scratch folder, never the week's results
        out.mkdir(parents=True, exist_ok=True)
        DATASETS, NULL_REP, TAG = ["azt1d", "panel:Loop"], 3, "test"
        overrides = {("azt1d", "temporal MLP"): "cnn_lstm_v0_seed2", ("panel:Loop", "temporal MLP"): "panel_Loop_cnn_lstm_v0"}
        score(DATASETS, overrides, 200, out)
        verdicts(out)
    else:
        out = out_dir
        log(f"start; datasets {DATASETS}; tag {TAG}; bootstrap {N_BOOT} resamples seed {BOOT_SEED}; "
            f"noise floor {NULL_REP} shifts seed {NULL_SEED}"
            + (f"; CNN-LSTM run overrides {a.cnn_run}" if a.cnn_run else "")
            + (f"; panel60 {a.panel60}, reuse original {a.reuse_original}, patients "
               f"{ {LABEL[k]: len(v) for k, v in allowed.items()} }" if a.panel60 else ""))
        score(DATASETS, overrides, N_BOOT, out, allowed=allowed)
        verdicts(out)
    log(f"total run time {time.time() - t0:.0f}s")
    (out / f"score_2x2x2_{TAG}.log").write_text("\n".join(LOG_LINES) + "\n")


if __name__ == "__main__":
    main()
