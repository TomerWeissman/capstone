"""Benchmark exploration, phase 1 (plan: work/23_11/docs/benchmark_exploration_plan.md, fixed before this ran).

Does the per-situation coverage measure tell probabilistic forecasters (point forecaster + band method)
apart where the average-coverage measure does not? Every comparison of the plan is scored on the 11
development datasets (exploration set). No panel60 file is read here.

Stages:
  --build   cache the frames that do not exist yet: persistence (F7) and linear extrapolation (F8) for all
            11 datasets, from F1's windows; pooled-model (F4) frames for the 8 panel studies, by inference
            with the saved pooled_panel_cnn_lstm model. Writes data/processed/frames/<ds>__{persistence,
            linear30,pooled_panel}.parquet (gitignored, regenerable).
  (default) score every comparison: cluster bootstrap within dataset and stratum, paired across the two
            members of a pair, N_BOOT resamples, seed BOOT_SEED.

Run:    nice -n 10 python work/23_11/scripts/benchmark_explore.py --build
        nice -n 10 python work/23_11/scripts/benchmark_explore.py [--n-boot 200 --tag quick]
Writes: work/23_11/results/benchmark_explore/comparisons[_TAG].csv, strata.csv, exploration_summary[_TAG].md,
        fig_separation_map[_TAG].png, fig_candidates[_TAG].png, benchmark_explore[_TAG].log
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = next(p for p in Path(__file__).resolve().parents if (p / "pyproject.toml").exists())
WEEK = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

from azt1d import group_bands as gb, reference as ref, uq_frames  # noqa: E402
from azt1d.glimmer import uncertainty as unc  # noqa: E402
from score_2x2x2 import PANEL, ci, cnn_run, make_draws, mlp_run  # noqa: E402

torch.set_num_threads(2)

OUT = WEEK / "results" / "benchmark_explore"
BOOT_SEED = 28112026
LEVEL, MIN_N, TRAIN_SHARE = 0.8, 30, 0.64
PANEL_DS = [f"panel:{s}" for s in PANEL]
DATASETS = ["azt1d", "hupa_ucm", "ohiot1dm", *PANEL_DS]
LABEL = {"azt1d": "AZT1D", "hupa_ucm": "HUPA-UCM", "ohiot1dm": "OhioT1DM", **{f"panel:{s}": s for s in PANEL}}
GRIDS = {"5x5": None,  # the frame's own 25 situations
         "3x3": ([70, 180], [-10, 10]),
         "7x7": ([70, 100, 140, 180, 250, 300], [-40, -20, -10, 10, 20, 40])}
NCELL = {"5x5": 25, "3x3": 9, "7x7": 49}

# ---- forecasters ----
FORECASTERS = {
    "F1": ("CNN-LSTM v0", DATASETS),
    "F2": ("temporal MLP v0", DATASETS),
    "F3": ("CNN-Transformer v0", ["azt1d", "ohiot1dm"]),
    "F4": ("pooled CNN-LSTM", DATASETS),  # panel frames built by --build; trimmed to 3 datasets if missing
    "F5": ("ensemble5 mean", ["azt1d", "hupa_ucm"]),
    "F6": ("CNN-LSTM v0 seed2", ["azt1d", "ohiot1dm"]),
    "F7": ("persistence", DATASETS),
    "F8": ("linear extrapolation 30 min", DATASETS),
    "Q": ("quantile CNN-LSTM (CQR)", ["azt1d", "hupa_ucm"]),
}
# CPU hours to produce each forecaster on the 280 confirmation patients (plan, section g; 0 = exists or minutes)
CONFIRM_COST_H = {"F1": 0, "F2": 0, "F4": 0, "F7": 0, "F8": 0, "F3": 1.0, "F5": 2.9, "F6": 0.6, "Q": 0.7}


def run_name(fid, name):
    if fid == "F1":
        return cnn_run(name)
    if fid == "F2":
        return mlp_run(name)
    if fid == "F3":
        return {"azt1d": "cnn_transformer_v0", "ohiot1dm": "ohiot1dm_cnn_transformer_v0"}[name]
    if fid == "F4":
        return "pooled_panel"
    if fid == "F5":
        return "ensemble5"
    if fid == "F6":
        return {"azt1d": "cnn_lstm_v0_seed2", "ohiot1dm": "ohiot1dm_cnn_lstm_v0_seed2"}[name]
    if fid == "F7":
        return "persistence"
    if fid == "F8":
        return "linear30"
    raise ValueError(fid)


LOG_LINES = []


def log(msg):
    line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
    print(line, flush=True)
    LOG_LINES.append(line)


# ---- stage 1: build missing frames ----

def baseline_frames(name, df, kind, src_run=None):
    """Persistence or 30-minute linear extrapolation on F1's validation and test windows (or on the windows of
    src_run, e.g. a panel60 CNN-LSTM _rep run in benchmark_confirm.py)."""
    v1, t1 = uq_frames.frames(name, src_run or cnn_run(name))
    parts = []
    for sid, dfs in df.groupby("subject_id", sort=False):
        sid = str(sid)
        fr = []
        for f in (v1[v1.subject_id == sid], t1[t1.subject_id == sid]):
            g_now, g_prev = f.g_now.to_numpy(float), f.g_prev.to_numpy(float)
            pred = g_now if kind == "persistence" else np.clip(g_now + 2 * (g_now - g_prev), unc.SENSOR_MIN, unc.SENSOR_MAX)
            act = f.actual.to_numpy(float)
            it = pd.to_datetime(f.issue_time).to_numpy()
            fr.append(unc.Frame(actual=act, pred=pred, resid=act - pred, X=None, issue_time=it,
                                target_time=it + np.timedelta64(60, "m")))
        if len(fr[0].actual) == 0:
            continue
        v, t = uq_frames.subject_frames(dfs.reset_index(drop=True), None, forecasts=tuple(fr))
        parts += [v, t]
    f = pd.concat(parts, ignore_index=True)
    f["subject_id"] = f.subject_id.astype(str)
    f.to_parquet(uq_frames.cache_path(name, kind), index=False)
    return f


def pooled_panel_frames(name, df):
    """F4 frames for a panel study: inference with the saved pooled model (train_pooled.py, 12_10)."""
    from azt1d.glimmer import features as feat, sequences as seq
    from azt1d.glimmer.model import CNNLSTM
    ck = torch.load(ROOT / "data" / "processed" / "checkpoints" / "pooled_panel_cnn_lstm" / "model.pt", weights_only=False)
    nf = len(ck["fm"])
    model = CNNLSTM(nf, conv_channels=tuple(ck["conv"]), lstm_hidden=ck["lstm"])
    model.load_state_dict(ck["state"])
    model.eval()
    fm, fs, ym, ys = ck["fm"], ck["fs"], ck["ym"], ck["ys"]

    def predict(X):
        with torch.no_grad():
            out = [model(torch.from_numpy(((X[k:k + 8192] - fm) / fs).astype(np.float32))).numpy() for k in range(0, len(X), 8192)]
        return np.concatenate(out) * ys + ym

    parts = []
    for sid in df.subject_id.unique():
        dfs = df[df.subject_id == sid].reset_index(drop=True)
        enriched = feat.add_engineered_features(dfs)
        X, y = seq.make_windows(enriched, feat.FEATURE_COLUMNS, feat.TARGET_COLUMN, seq.LOOKBACK, seq.HORIZON)
        n = len(X)
        n_test = int(round(n * 0.2))
        n_tv = n - n_test
        n_val = int(round(n_tv * 0.2))
        n_tr = n_tv - n_val
        times = pd.to_datetime(dfs[ref.EVENT_DATETIME]).to_numpy()
        fr = []
        for a, b in ((n_tr, n_tr + n_val), (n_tr + n_val, n)):
            idx = np.arange(a, b)
            p = predict(X[a:b])
            fr.append(unc.Frame(actual=y[a:b].astype(float), pred=p.astype(float), resid=y[a:b].astype(float) - p, X=None,
                                issue_time=times[idx + seq.LOOKBACK - 1], target_time=times[idx + seq.LOOKBACK + seq.HORIZON - 1]))
        v, t = uq_frames.subject_frames(dfs, None, forecasts=tuple(fr))
        parts += [v, t]
    f = pd.concat(parts, ignore_index=True)
    f["subject_id"] = f.subject_id.astype(str)
    f.to_parquet(uq_frames.cache_path(name, "pooled_panel"), index=False)
    return f


def build():
    t0 = time.time()
    for name in DATASETS:
        ts = time.time()
        df = uq_frames.load_dataset(name)
        df["subject_id"] = df.subject_id.astype(str)
        for kind in ("persistence", "linear30"):
            if not uq_frames.cache_path(name, kind).exists():
                baseline_frames(name, df, kind)
        if name.startswith("panel:") and not uq_frames.cache_path(name, "pooled_panel").exists():
            pooled_panel_frames(name, df)
        log(f"build {LABEL[name]} done ({time.time() - ts:.0f}s)")
        del df
    log(f"build total {time.time() - t0:.0f}s")


# ---- strata (training portion only) ----

def strata_table():
    meta = pd.read_csv(ROOT / "data" / "processed" / "metabonet_panel" / "metadata.csv")
    meta["subject_id"] = meta.subject_id.astype(str)
    age = dict(zip(meta.subject_id, meta.age))
    rows = []
    for name in DATASETS:
        keep = set(uq_frames.frames(name, cnn_run(name))[1].subject_id.astype(str))
        df = uq_frames.load_dataset(name)
        df["subject_id"] = df.subject_id.astype(str)
        for sid, d in df.groupby("subject_id", sort=False):
            if sid not in keep:
                continue
            g = d[ref.CGM].to_numpy(float)[: int(len(d) * TRAIN_SHARE)]
            g = g[np.isfinite(g)]
            a = age.get(sid, np.nan) if name.startswith("panel:") else np.nan
            rows.append({"dataset": name, "subject_id": sid, "n_train_rows": len(g),
                         "tir": 100 * float(((g >= 70) & (g <= 180)).mean()), "tbr": 100 * float((g < 70).mean()),
                         "cv": 100 * float(g.std() / g.mean()), "age": a})
        del df
    T = pd.DataFrame(rows)
    third = lambda s: pd.qcut(s.rank(method="first"), 3, labels=["low", "mid", "high"]).astype(str)  # noqa: E731
    for c in ("tir", "tbr", "cv"):
        T[f"group_{c}"] = T.groupby("dataset")[c].transform(third)
    T["group_all"] = "all"
    T["group_age"] = np.where(T.age.isna(), "na", np.where(T.age < 18, "children", "adults"))
    return T


# stratum -> (group column, group value, scoring grid)
STRATA = {
    "all": ("all", "all", "5x5"),
    "tir_worst": ("tir", "low", "5x5"), "tir_best": ("tir", "high", "5x5"),
    "tbr_high": ("tbr", "high", "5x5"), "tbr_low": ("tbr", "low", "5x5"),
    "cv_high": ("cv", "high", "5x5"), "cv_low": ("cv", "low", "5x5"),
    "children": ("age", "children", "5x5"), "adults": ("age", "adults", "5x5"),
    "grid3x3": ("all", "all", "3x3"), "grid7x7": ("all", "all", "7x7"),
}
AGE_STRATA = {"children", "adults"}


# ---- bands ----

def ka_band(mult_fn, name_):
    """GARCH half-width times m(situation) in some situations and times c elsewhere; c (bisection on validation
    windows) keeps validation coverage equal to plain GARCH's. mult_fn(frame) -> (mask, m)."""
    def method(v, t, level):
        cv_, hv = (v.pred + v.mu).to_numpy(), gb.Z[level] * v.sigma.to_numpy()
        target = gb.band(v, cv_, hv)[2].mean()
        mv, m = mult_fn(v)

        def cov(c):
            return gb.band(v, cv_, hv * np.where(mv, m, c))[2].mean()
        lo_, hi_ = 0.3, 1.0
        for _ in range(40):
            mid = (lo_ + hi_) / 2
            lo_, hi_ = (mid, hi_) if cov(mid) < target else (lo_, mid)
        c = (lo_ + hi_) / 2
        mt, _ = mult_fn(t)
        KA_C.setdefault(name_, []).append(c)
        return (t.pred + t.mu).to_numpy(), gb.Z[level] * t.sigma.to_numpy() * np.where(mt, m, c)
    return method


KA_C = {}
KA = {
    "KA1 hypo x1.3": ka_band(lambda f: (f.level.to_numpy() == 0, 1.3), "KA1 hypo x1.3"),
    "KA2 extremes x1.5": ka_band(lambda f: (np.isin(f.level.to_numpy(), [0, 4]), 1.5), "KA2 extremes x1.5"),
    "KA3 uniform x1.15": lambda v, t, level: ((t.pred + t.mu).to_numpy(), 1.15 * gb.Z[level] * t.sigma.to_numpy()),
}


def ens_raw(v, t, level):
    return t.pred.to_numpy(), gb.Z[level] * t.ens_sd.to_numpy()


def ens_normalized(v, t, level):
    eps = 1e-3
    q = gb.conformal_q(np.abs(v.resid) / (v.ens_sd + eps), level)
    return t.pred.to_numpy(), q * (t.ens_sd.to_numpy() + eps)


ENS = {"E1 ensemble mean +/- z SD": ens_raw, "E2 ensemble normalized conformal": ens_normalized}
B = {"B1 pooled conformal": "pooled conformal", "B2 per-patient conformal": "per-patient conformal", "B3 GARCH": "GARCH",
     "B4 situation (Mondrian)": "situation (Mondrian)", "B5 GARCH x situation": "GARCH x situation",
     "B6 patient-scaled situation": "patient-scaled situation", "B7 patient x situation cells": "patient x situation cells"}
GRID_CAL = {"B4 situation (Mondrian)", "B5 GARCH x situation", "B6 patient-scaled situation", "B7 patient x situation cells"}
ALL_B = list(B)


def bands_for(fid):
    if fid in ("F1", "F2"):
        return ALL_B + list(KA)
    if fid == "F7":
        return ALL_B
    if fid == "F5":
        return ["B2 per-patient conformal", "B3 GARCH", "B4 situation (Mondrian)", *ENS]
    if fid == "Q":
        return ["Q CQR"]
    return ["B2 per-patient conformal", "B3 GARCH"]


def band_fn(bid):
    if bid in B:
        return gb.METHODS[B[bid]]
    if bid in KA:
        return KA[bid]
    if bid in ENS:
        return ENS[bid]
    raise ValueError(bid)


def cqr_frames(name):
    """F1 frames with the quantile network's q10/q50/q90 attached; pred replaced by q50 (for RMSE)."""
    Q = pd.read_parquet(WEEK.parent / "12_10" / "results" / "quantile_net_preds.parquet")
    Q = Q[Q.dataset == name].drop(columns="dataset")
    Q["subject_id"] = Q.subject_id.astype(str)
    Q["issue_time"] = pd.to_datetime(Q.issue_time).astype("datetime64[ns]")
    v, t = uq_frames.frames(name, cnn_run(name))
    out = []
    for f, sp in ((v, "val"), (t, "test")):
        f = f.copy()
        f["issue_time"] = pd.to_datetime(f.issue_time).astype("datetime64[ns]")
        f = f.merge(Q[Q.split == sp].drop(columns="split"), on=["subject_id", "issue_time"], how="left")
        out.append(f)
    return out


def cqr_band(v, t, level):
    second = (v.groupby("subject_id").cumcount() >= v.groupby("subject_id").subject_id.transform("size") / 2).to_numpy()
    b = v[second].dropna(subset=["q10"])
    y = b.actual.to_numpy()
    q = gb.conformal_q(np.maximum(b.q10.to_numpy() - y, y - b.q90.to_numpy()), level)
    lo, hi = t.q10.to_numpy() - q, t.q90.to_numpy() + q
    return (lo + hi) / 2, (hi - lo) / 2


def regrid(f, levels, rates):
    return np.digitize(f.g_now.to_numpy(), levels) * (len(rates) + 1) + np.digitize((f.g_now - f.g_prev).to_numpy(), rates)


def load_pf(fid, name):
    """(validation, test) frames of forecaster fid on dataset name."""
    if fid == "Q":
        return cqr_frames(name)
    return uq_frames.frames(name, run_name(fid, name))


def counts_for(fid, name, sids, loader=None):
    """Per patient (rows in the order of sids) and situation: windows and hits for every band of fid, on all grids.
    loader(fid, name) -> (validation, test) frames; default load_pf (benchmark_confirm.py passes its own)."""
    v, t = (loader or load_pf)(fid, name)
    t = t.copy()
    t["subject_id"] = t.subject_id.astype(str)
    v["subject_id"] = v.subject_id.astype(str)
    if fid == "Q":
        miss = t.q10.isna().sum() + v.q10.isna().sum()
        if miss:
            log(f"Q {name}: {miss} windows without quantile predictions dropped")
        v, t = v.dropna(subset=["q10"]).reset_index(drop=True), t.dropna(subset=["q10"]).reset_index(drop=True)
        t["pred"] = t.q50
    got = set(t.subject_id)
    if got != set(sids):
        log(f"WARNING {fid} {name}: patients differ from F1 ({len(got ^ set(sids))}); missing ones get zero windows")
    pi = pd.Index(sids).get_indexer(t.subject_id)
    keep = pi >= 0
    t, pi = t[keep].reset_index(drop=True), pi[keep]
    P = len(sids)
    cells = {"5x5": t.cell.to_numpy().astype(int)}
    for g, spec in GRIDS.items():
        if spec is not None:
            cells[g] = regrid(t, *spec)
    base = {"n": np.bincount(pi, minlength=P).astype(float), "SQ": np.bincount(pi, (t.actual - t.pred).to_numpy() ** 2, P)}
    for g, c in cells.items():
        N = np.zeros((P, NCELL[g]))
        np.add.at(N, (pi, c), 1)
        base[f"N_{g}"] = N
    out = {}
    for bid in bands_for(fid):
        fn = cqr_band if bid == "Q CQR" else band_fn(bid)
        c_, h_ = fn(v, t, LEVEL)
        lo, hi, ins = gb.band(t, c_, h_)
        A = dict(base)
        A["W"] = np.bincount(pi, hi - lo, P)
        for g, c in cells.items():
            H = np.zeros((P, NCELL[g]))
            np.add.at(H, (pi, c), ins.astype(float))
            A[f"H_{g}"] = H
        out[(fid, bid)] = A
    return out


# ---- comparisons (plan, section e) ----

def comparison_list():
    C = []
    fi = ["F1", "F2", "F3", "F4", "F5", "F7", "F8"]
    for a_i in range(len(fi)):
        for b_i in range(a_i + 1, len(fi)):
            for bid in ("B3 GARCH", "B2 per-patient conformal"):
                C.append(("i", (fi[a_i], bid), (fi[b_i], bid)))
    for f in ("F1", "F2", "F7"):
        for a_i in range(len(ALL_B)):
            for b_i in range(a_i + 1, len(ALL_B)):
                C.append(("ii", (f, ALL_B[a_i]), (f, ALL_B[b_i])))
    e1, e2 = list(ENS)
    C.append(("ii", ("F5", e1), ("F5", e2)))
    for e in ENS:
        for bid in ("B2 per-patient conformal", "B3 GARCH", "B4 situation (Mondrian)"):
            C.append(("ii", ("F5", e), ("F5", bid)))
    for bid in ("B2 per-patient conformal", "B3 GARCH", "B4 situation (Mondrian)"):
        C.append(("ii", ("Q", "Q CQR"), ("F1", bid)))
    for f in ("F1", "F2"):
        for k in KA:
            C.append(("iii", (f, k), (f, "B3 GARCH")))
    for bid in ("B3 GARCH", "B2 per-patient conformal"):
        C.append(("iii", ("F6", bid), ("F1", bid)))
    return C


EXPECTED = {"KA1 hypo x1.3": "situation-only", "KA2 extremes x1.5": "situation-only",
            "KA3 uniform x1.15": "average separates (average-only or both)", "F6": "neither"}


def stats_rep(A_agg, grid):
    N, H = A_agg[f"N_{grid}"], A_agg[f"H_{grid}"]
    n = A_agg["n"]
    cov = H.sum(1) / n
    with np.errstate(invalid="ignore", divide="ignore"):
        dev = np.where(N >= MIN_N, np.abs(H / N - LEVEL), np.nan)
        sit = np.nanmean(dev, axis=1) if np.isfinite(dev).any() else np.full(len(n), np.nan)
    return {"avg": 100 * np.abs(cov - LEVEL), "sit": 100 * sit, "rmse": np.sqrt(A_agg["SQ"] / n), "width": A_agg["W"] / n,
            "coverage": 100 * cov, "n_sit": (N >= MIN_N).sum(1)}


def classify(avg_d, avg_lo, avg_hi, sit_d, sit_lo, sit_hi):
    avg_sep = abs(avg_d) >= 1 and (avg_lo > 0 or avg_hi < 0)
    sit_sep = abs(sit_d) >= 2 and (sit_lo > 0 or sit_hi < 0)
    return {(True, False): "situation-only", (False, True): "average-only", (True, True): "both",
            (False, False): "neither"}[(sit_sep, avg_sep)], avg_sep, sit_sep


def score(n_boot, tag):
    t0 = time.time()
    T = strata_table()
    T.to_csv(OUT / "strata.csv", index=False)
    log(f"strata: {len(T)} patients; children {(T.group_age == 'children').sum()}, adults {(T.group_age == 'adults').sum()}")
    sids = {d: T[T.dataset == d].subject_id.tolist() for d in DATASETS}

    # F4 coverage: panel frames exist and match F1's test windows?
    f4 = [d for d in DATASETS if uq_frames.cache_path(d, "pooled_panel").exists()]
    for d in [x for x in f4 if x.startswith("panel:")]:
        n4 = len(uq_frames.frames(d, "pooled_panel")[1])
        n1 = len(uq_frames.frames(d, cnn_run(d))[1])
        if n4 != n1:
            log(f"F4 {d}: {n4} test windows vs F1 {n1}; dropped from F4")
            f4.remove(d)
    FORECASTERS["F4"] = (FORECASTERS["F4"][0], f4)
    log(f"F4 datasets: {[LABEL[d] for d in f4]}")

    C = {}
    for fid, (_, dsets) in FORECASTERS.items():
        for d in dsets:
            ts = time.time()
            for k, A in counts_for(fid, d, sids[d]).items():
                C[(k, d)] = A
            log(f"bands {fid} {LABEL[d]} ({time.time() - ts:.0f}s)")
    for k, cs in KA_C.items():
        log(f"{k}: narrowing factor c outside the widened situations, per dataset and forecaster: "
            f"{min(cs):.3f} to {max(cs):.3f}")

    rng = np.random.default_rng(BOOT_SEED)
    draws = {}
    for col, groups in (("all", ["all"]), ("tir", ["low", "high"]), ("tbr", ["high", "low"]), ("cv", ["high", "low"]),
                        ("age", ["children", "adults"])):
        dr = make_draws(T, col, groups, n_boot, rng)
        for g in groups:
            draws[(col, g)] = dr[g]

    cache = {}

    def agg(pf, stratum, dsets):
        key = (pf, stratum, tuple(dsets))
        if key not in cache:
            col, g, grid = STRATA[stratum]
            S = None
            for d in dsets:
                w = draws[(col, g)][d]
                A = C[(pf, d)]
                part = {"n": w @ A["n"], "SQ": w @ A["SQ"], "W": w @ A["W"], f"N_{grid}": w @ A[f"N_{grid}"], f"H_{grid}": w @ A[f"H_{grid}"]}
                S = part if S is None else {k: S[k] + part[k] for k in S}
            cache[key] = stats_rep(S, grid)
        return cache[key]

    rows = []
    comps = comparison_list()
    for cat, A_, B_ in comps:
        dsets = [d for d in DATASETS if d in FORECASTERS[A_[0]][1] and d in FORECASTERS[B_[0]][1]]
        has_panel = any(d.startswith("panel:") for d in dsets)
        for stratum, (col, g, grid) in STRATA.items():
            if stratum in AGE_STRATA and not has_panel:
                continue
            ds_s = [d for d in dsets if d.startswith("panel:")] if stratum in AGE_STRATA else dsets
            Tm = T[T.dataset.isin(ds_s) & (T[f"group_{col}"] == g)]
            a, b = agg(A_, stratum, ds_s), agg(B_, stratum, ds_s)
            r = {"category": cat, "A": f"{A_[0]} {FORECASTERS[A_[0]][0]} + {A_[1]}", "B": f"{B_[0]} {FORECASTERS[B_[0]][0]} + {B_[1]}",
                 "A_forecaster": A_[0], "A_band": A_[1], "B_forecaster": B_[0], "B_band": B_[1],
                 "pair": f"{A_[0]}+{A_[1].split()[0]} vs {B_[0]}+{B_[1].split()[0]}",
                 "datasets": " ".join(LABEL[d] for d in ds_s), "n_datasets": len(ds_s), "n_patients": len(Tm), "stratum": stratum, "grid": grid,
                 "grid_calibrated": bool({A_[1], B_[1]} & GRID_CAL)}
            for m, lab in (("avg", "avg_dist"), ("sit", "sit_dist"), ("rmse", "rmse"), ("width", "width"), ("coverage", "coverage")):
                dd = a[m] - b[m]
                lo, hi = ci(dd[1:])
                r.update({f"{lab}_A": a[m][0], f"{lab}_B": b[m][0], f"{lab}_diff": dd[0], f"{lab}_lo": lo, f"{lab}_hi": hi})
            r["n_situations_A"], r["n_situations_B"] = int(a["n_sit"][0]), int(b["n_sit"][0])
            r["sep_class"], r["avg_separates"], r["sit_separates"] = classify(r["avg_dist_diff"], r["avg_dist_lo"], r["avg_dist_hi"],
                                                                        r["sit_dist_diff"], r["sit_dist_lo"], r["sit_dist_hi"])
            r["sit_z"] = abs(r["sit_dist_diff"]) / (r["sit_dist_hi"] - r["sit_dist_lo"]) if r["sit_dist_hi"] > r["sit_dist_lo"] else np.nan
            r["sit_point_in_ci"] = r["sit_dist_lo"] <= r["sit_dist_diff"] <= r["sit_dist_hi"]
            r["confirm_cost_h"] = CONFIRM_COST_H[A_[0]] + (CONFIRM_COST_H[B_[0]] if B_[0] != A_[0] else 0)
            rows.append(r)
    R = pd.DataFrame(rows)
    R.insert(0, "run_tag", tag)
    R.to_csv(OUT / f"comparisons{'_' + tag if tag else ''}.csv", index=False)
    log(f"{len(R)} comparisons scored ({(R.category != 'iii').sum()} candidates), {n_boot} resamples, seed {BOOT_SEED} "
        f"({time.time() - t0:.0f}s)")
    return R


# ---- selection rule (plan, section g) ----

def select(R):
    c = R[(R.category != "iii") & (R["sep_class"] == "situation-only")].sort_values("sit_z", ascending=False)
    best = c.drop_duplicates("pair")  # one per pair, its best-ranked stratum
    chosen, budget = [], 4.0

    def ok(r):
        if sum(x.confirm_cost_h for x in chosen) + r.confirm_cost_h > budget:
            return False
        return sum(x.category == r.category for x in chosen) < 2
    top_i = best[best.category == "i"]
    for r in top_i.itertuples():
        if ok(r):
            chosen.append(r)
            break
    for r in best.itertuples():
        if len(chosen) >= 3:
            break
        if r.pair in {x.pair for x in chosen}:
            continue
        if ok(r):
            chosen.append(r)
    return best, pd.DataFrame([x._asdict() for x in chosen]).drop(columns="Index", errors="ignore")


# ---- summary and figures ----

def f2(x):
    return f"{x:+.2f}"


def summary(R, tag, n_boot):
    best, chosen = select(R)
    L = [f"# Benchmark exploration (phase 1): summary{' (' + tag + ')' if tag else ''}", "",
         "**Exploratory.** Every number here comes from the 11 development datasets (215 patients) that were used to choose what "
         "to test, so none of it is a confirmed result. Plan fixed in advance: "
         "[../../docs/benchmark_exploration_plan.md](../../docs/benchmark_exploration_plan.md). Generated by "
         "`work/23_11/scripts/benchmark_explore.py` from `comparisons" + ("_" + tag if tag else "") + ".csv`. "
         f"Cluster bootstrap within dataset and stratum, {n_boot} resamples, seed {BOOT_SEED}, paired across the two members of each pair; "
         "95% percentile intervals. Differences are A minus B in percentage points (RMSE and width in mg/dL). One training seed per patient.", "",
         "Classes: **situation-only** = per-situation distance differs by at least 2 points with its interval excluding 0, while the "
         "average distance does not separate (under 1 point or interval including 0); this is the H87 criterion. **average-only** = "
         "the average distance differs by at least 1 point with its interval excluding 0, while the per-situation distance does not "
         "separate. **both**, **neither**.", ""]
    L += [f"Comparisons: {len(R)} ({(R.category == 'i').sum()} in (i), {(R.category == 'ii').sum()} in (ii), "
          f"{(R.category == 'iii').sum()} known-answer and controls in (iii)).", ""]

    L += ["## Hits out of tries, by category", "", "| category | tries | situation-only | average-only | both | neither |", "|---|---|---|---|---|---|"]
    names = {"i": "(i) different point forecasters, same band", "ii": "(ii) different bands (and CQR)", "iii": "(iii) known-answer and seed control"}
    for cat in ["i", "ii", "iii"]:
        s = R[R.category == cat]["sep_class"].value_counts()
        L.append(f"| {names[cat]} | {(R.category == cat).sum()} | {s.get('situation-only', 0)} | {s.get('average-only', 0)} | "
                 f"{s.get('both', 0)} | {s.get('neither', 0)} |")
    s = R[R.category != "iii"]["sep_class"].value_counts()
    L.append(f"| (i) + (ii), the candidates | {(R.category != 'iii').sum()} | {s.get('situation-only', 0)} | {s.get('average-only', 0)} | "
             f"{s.get('both', 0)} | {s.get('neither', 0)} |")
    sub = R[R.category != "iii"]
    ng = sub[~sub.grid_calibrated]["sep_class"].value_counts()
    L += ["", f"Of the candidates, {(~sub.grid_calibrated).sum()} involve no band calibrated on the 25-situation grid; among those: "
          f"situation-only {ng.get('situation-only', 0)}, average-only {ng.get('average-only', 0)}, both {ng.get('both', 0)}, "
          f"neither {ng.get('neither', 0)}.", ""]

    L += ["## Hits out of tries, by stratum (candidates only)", "", "| stratum | tries | situation-only | average-only | both | neither |",
          "|---|---|---|---|---|---|"]
    for st in STRATA:
        s = sub[sub.stratum == st]["sep_class"].value_counts()
        L.append(f"| {st} | {(sub.stratum == st).sum()} | {s.get('situation-only', 0)} | {s.get('average-only', 0)} | {s.get('both', 0)} | {s.get('neither', 0)} |")
    L.append("")

    L += ["## Category (i) only: different point forecasters, same band, by pair", "",
          "Situation-only hits per pair and band, out of its strata.", "", "| pair | band | strata | situation-only | average-only | both |", "|---|---|---|---|---|---|"]
    ci_ = R[R.category == "i"]
    for (a, b, band), g in ci_.groupby(["A_forecaster", "B_forecaster", "A_band"], sort=False):
        s = g["sep_class"].value_counts()
        L.append(f"| {a} {FORECASTERS[a][0]} vs {b} {FORECASTERS[b][0]} | {band} | {len(g)} | {s.get('situation-only', 0)} | "
                 f"{s.get('average-only', 0)} | {s.get('both', 0)} |")
    L.append("")

    L += ["## Known-answer checks", "", "| comparison | expected | stratum | avg distance diff (95% CI) | per-situation diff (95% CI) | class |",
          "|---|---|---|---|---|---|"]
    kk = R[R.category == "iii"]
    for r in kk[kk.stratum.isin(["all", "tir_worst", "tir_best", "grid3x3", "grid7x7"])].itertuples():
        exp = EXPECTED.get(r.A_band, EXPECTED["F6"] if r.A_forecaster == "F6" else "")
        L.append(f"| {r.A} vs {r.B} | {exp} | {r.stratum} | {f2(r.avg_dist_diff)} ({f2(r.avg_dist_lo)} to {f2(r.avg_dist_hi)}) | "
                 f"{f2(r.sit_dist_diff)} ({f2(r.sit_dist_lo)} to {f2(r.sit_dist_hi)}) | {r.sep_class} |")
    L.append("")
    L.append("Known-answer classes over all their strata:")
    L.append("")
    for (a, band), g in kk.groupby(["A_forecaster", "A_band"], sort=False):
        s = g["sep_class"].value_counts().to_dict()
        L.append(f"- {a} + {band} vs {g.B.iloc[0]}: {len(g)} strata, " + ", ".join(f"{k} {v}" for k, v in s.items()))
    L.append("")

    L += ["## Ranked candidates (situation-only, one row per pair at its best stratum)", "",
          "Rank = |per-situation difference| / (interval upper - lower). `grid` marks a pair where a band is calibrated on the 25-situation "
          "scoring grid (partly by construction). Cost = CPU hours to produce the pair on the 280 confirmation patients (plan estimates).", "",
          "| rank | cat | A | B | stratum | patients | avg diff (CI) | per-situation diff (CI) | z | RMSE diff | width diff | grid | cost h |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for k, r in enumerate(best.head(30).itertuples(), 1):
        L.append(f"| {k} | {r.category} | {r.A} | {r.B} | {r.stratum} | {r.n_patients} | {f2(r.avg_dist_diff)} ({f2(r.avg_dist_lo)} to "
                 f"{f2(r.avg_dist_hi)}) | {f2(r.sit_dist_diff)} ({f2(r.sit_dist_lo)} to {f2(r.sit_dist_hi)}) | {r.sit_z:.2f} | "
                 f"{f2(r.rmse_diff)} | {f2(r.width_diff)} | {'yes' if r.grid_calibrated else ''} | {r.confirm_cost_h:.1f} |")
    L += ["", f"{len(best)} distinct pairs have at least one situation-only stratum.", ""]

    L += ["## Selection rule applied (plan, section g)", ""]
    if len(chosen):
        for r in chosen.itertuples():
            L.append(f"- [{r.category}] {r.A} vs {r.B}, stratum {r.stratum}, {r.n_patients} patients: per-situation {f2(r.sit_dist_diff)} "
                     f"({f2(r.sit_dist_lo)} to {f2(r.sit_dist_hi)}), average {f2(r.avg_dist_diff)} ({f2(r.avg_dist_lo)} to {f2(r.avg_dist_hi)}), "
                     f"z {r.sit_z:.2f}, cost {r.confirm_cost_h:.1f} h.")
    else:
        L.append("- No candidate meets the criterion. Nothing goes forward.")
    L.append("")
    (OUT / f"exploration_summary{'_' + tag if tag else ''}.md").write_text("\n".join(L) + "\n")
    return best, chosen


def figures(R, best, tag):
    import matplotlib.pyplot as plt
    from azt1d import plotting
    plotting.apply_style()
    sfx = f"_{tag}" if tag else ""
    colors = {"i": "#4c78a8", "ii": "#f58518", "iii": "#54a24b"}
    fig, ax = plt.subplots(figsize=(7.5, 5.5))
    for cat, lab in (("ii", "(ii) different bands"), ("i", "(i) different point forecasters"), ("iii", "(iii) known-answer, seed control")):
        d = R[R.category == cat]
        ax.scatter(d.avg_dist_diff, d.sit_dist_diff, s=10, alpha=0.55, color=colors[cat], label=f"{lab} ({len(d)})", lw=0)
    lim = 13
    off = R[(R.avg_dist_diff.abs() > lim) | (R.sit_dist_diff.abs() > lim)]
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.axhspan(2, lim, color="#cccccc", alpha=0.25, lw=0)
    ax.axhspan(-lim, -2, color="#cccccc", alpha=0.25, lw=0)
    if len(off):
        ax.text(0.01, 0.01, f"{len(off)} comparisons off scale (all E1 ensemble mean +/- z SD, coverage about 20%)",
                transform=ax.transAxes, fontsize=7, color="#555555")
    ax.axvline(-1, color="#888888", lw=0.8, ls="--")
    ax.axvline(1, color="#888888", lw=0.8, ls="--")
    ax.axhline(0, color="black", lw=0.6)
    ax.axvline(0, color="black", lw=0.6)
    ax.set_xlabel("average coverage distance, A minus B (points)")
    ax.set_ylabel("per-situation coverage distance, A minus B (points)")
    ax.set_title("Every exploration comparison (shaded: per-situation |diff| >= 2;\ndashed: average |diff| = 1). Exploratory.", loc="left", fontsize=10)
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(OUT / f"fig_separation_map{sfx}.png", dpi=150)
    plt.close(fig)

    top = best.head(15).iloc[::-1]
    kk = R[(R.category == "iii") & (R.stratum == "all")]
    show = pd.concat([kk.iloc[::-1], top], ignore_index=True)
    fig, ax = plt.subplots(figsize=(9, 0.38 * len(show) + 1.5))
    y = np.arange(len(show))
    ax.errorbar(show.sit_dist_diff, y, xerr=[show.sit_dist_diff - show.sit_dist_lo, show.sit_dist_hi - show.sit_dist_diff], fmt="o",
                color="#4c78a8", ms=4, lw=1, label="per-situation distance")
    ax.errorbar(show.avg_dist_diff, y + 0.25, xerr=[show.avg_dist_diff - show.avg_dist_lo, show.avg_dist_hi - show.avg_dist_diff], fmt="s",
                color="#f58518", ms=3, lw=1, label="average distance")
    ax.set_yticks(y + 0.12, [f"{r.pair} [{r.stratum}]" for r in show.itertuples()], fontsize=7)
    ax.axvline(0, color="black", lw=0.6)
    for x in (-2, 2):
        ax.axvline(x, color="#4c78a8", lw=0.6, ls=":")
    ax.axhline(len(kk) - 0.5, color="#888888", lw=0.6)
    ax.set_xlabel("A minus B (points), 95% cluster-bootstrap interval")
    ax.set_title("Top situation-only candidates (above the line) and known-answer checks, all patients (below). Exploratory.", loc="left", fontsize=9)
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / f"fig_candidates{sfx}.png", dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--build", action="store_true")
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    if a.build:
        build()
        name = "build"
    else:
        log(f"start; {a.n_boot} resamples, seed {BOOT_SEED}; tag '{a.tag}'")
        R = score(a.n_boot, a.tag)
        best, _ = summary(R, a.tag, a.n_boot)
        figures(R, best, a.tag)
        name = f"benchmark_explore{'_' + a.tag if a.tag else ''}"
    log(f"total {time.time() - t0:.0f}s")
    (OUT / f"{name}.log").write_text("\n".join(LOG_LINES) + "\n")


if __name__ == "__main__":
    main()
