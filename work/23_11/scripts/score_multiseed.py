"""Score the multi-seed study (brief 3): H102 on Set E, then H103 and H104 on Set C, exactly as fixed in
work/23_11/docs/multiseed_plan.md and the H102 to H104 rows of work/HYPOTHESES.md (pre-registered before any training).

Inputs: checkpoints data/processed/checkpoints/ms_<dataset with ':' -> '_'>_<model>_s<k>/subject_<sid>.pt, model in
{cnn_lstm, temporal_mlp}, k = 1..6 (train_multiseed.py). Patient sets from train_multiseed.patient_set: Set E = the 215
exploration patients (fvp_explore/strata.csv), Set C = data/processed/metabonet_setc/metadata.csv (datasets setc:<Src>).

Stages (each resumable, each can run alone):
  --frames   validation and test frames per (dataset, run), one run at a time, the dataset loaded once for its 12 runs.
             Frames are uq_frames.subject_frames (the code behind uq_frames.frames: forecasts, GARCH on that run's
             validation residuals, situation labels), written to uq_frames.cache_path(name, run), so a later
             uq_frames.frames(name, run) reads the same file. Patients are restricted to the set. A frame file that
             exists is skipped. Time in range on each patient's training portion (first 64% of rows) is written here
             too (the dataset is loaded anyway), to <out>/strata_parts/<dataset>.csv.
  --score    (1) per-patient sufficient statistics per dataset, cached to <out>/stats/<dataset>.npz (recomputed only if a
             frame file is newer): test windows matched across the 12 runs on (subject_id, issue_time), situation labels
             from the cnn_lstm s1 frame; per run, per patient, per situation on the 5x5, 3x3 and 7x7 grids: windows N,
             squared error SQ (point forecast before the GARCH mean shift, as in the exploration), hits H for the GARCH
             band and for the situation (Mondrian) band, each calibrated on that run's own validation frame (set patients
             only). (2) the paired patient-level cluster bootstrap within dataset (1000 resamples; seed 30112026 for
             Set E, 30112027 for Set C; draws as in forecast_vs_prediction_explore: all patients first, then the time
             in range thirds), run-averaged metrics recomputed in each resample from the sufficient statistics.
             (3) the seed-robust rule, the placebo, the overall comparison, the verdict text, the CSVs.
  --figures  the two figures, from the CSVs written by --score.

Measures, per run r: per situation s (situations with at least 30 test windows in the stratum's patients, on the
original data): RMSE_s and abs(c_s - 80) (points). Overall: pooled RMSE, situation-balanced RMSE (mean of RMSE_s over
the situation set), abs(overall coverage - 80), CE (mean of abs(c_s - 80) over the situation set; group_bands.cov_err).
Model value = mean over its 6 runs; gap = temporal MLP mean minus CNN-LSTM mean; seed range = the larger of the two
models' (max - min over runs), point estimates. Seed-robust: 95% percentile interval of the gap excludes 0 and
abs(gap) > seed range. Placebo: within each model, mean of s1..s3 minus mean of s4..s6, seed range the larger of the
two halves' ranges, same rule. Strata: all (verdict), tir_worst, tir_best, grid3x3, grid7x7; bands GARCH (verdict) and
situation (Mondrian).

Run (nice, 1 torch thread by default; --threads to change):
  nice -n 10 python work/23_11/scripts/score_multiseed.py --set E --frames           [--datasets azt1d panel:Loop]
  nice -n 10 python work/23_11/scripts/score_multiseed.py --set E --score --figures
  ... the same with --set C after Set C is trained.
Smoke (scratch only; nothing under data/processed/frames or results/multiseed is written):
  nice -n 19 python work/23_11/scripts/score_multiseed.py --set E --frames --score --figures \\
      --smoke DIR --datasets azt1d --smoke-patients 2
Writes: work/23_11/results/multiseed/set_<E|C>/ verdicts.md, per_situation.csv, overall.csv, placebo.csv,
        per_run_situation.csv, per_run_overall.csv, counts.csv, strata.csv, stats/, strata_parts/,
        fig_gap_heatmaps.png, fig_usual_vs_stratified.png, score_multiseed.log
"""
from __future__ import annotations

import argparse
import sys
import time
import warnings
from pathlib import Path

ROOT = next(p for p in Path(__file__).resolve().parents if (p / "pyproject.toml").exists())
WEEK = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

from azt1d import group_bands as gb, reference as ref, uq_frames  # noqa: E402
from azt1d.glimmer import checkpoint as ckpt  # noqa: E402
import benchmark_explore as be  # noqa: E402  (GRIDS, NCELL, regrid)
import train_multiseed as tm  # noqa: E402  (patient sets, run names, dataset loader with the Set C hook)
from score_2x2x2 import make_draws  # noqa: E402

MODELS = ["cnn_lstm", "temporal_mlp"]
MODEL_LABEL = {"cnn_lstm": "CNN-LSTM", "temporal_mlp": "temporal MLP"}
K = 6
RUNS = [(m, k) for m in MODELS for k in range(1, K + 1)]  # run index r = model index * 6 + (k - 1)
IDX = {m: [i * K + k for k in range(K)] for i, m in enumerate(MODELS)}
LEVEL, MIN_N, TRAIN_SHARE, HORIZON = 0.8, 30, 0.64, 12
N_BOOT = 1000
TIE_TOL = 1e-9  # mg/dL or points
BOOT_SEED = {"E": 30112026, "C": 30112027}
CKPT = ROOT / "data" / "processed" / "checkpoints"
SET_E_STRATA = WEEK / "results" / "fvp_explore" / "strata.csv"
RESULTS = WEEK / "results" / "multiseed"
GRIDS, NCELL = be.GRIDS, be.NCELL
BANDS = {"GARCH": "GARCH", "situation": "situation (Mondrian)"}
STRATA = {  # name -> (group column, group value, grid), as forecast_vs_prediction_explore.STRATA
    "all": ("all", "all", "5x5"),
    "tir_worst": ("tir", "low", "5x5"),
    "tir_best": ("tir", "high", "5x5"),
    "grid3x3": ("all", "all", "3x3"),
    "grid7x7": ("all", "all", "7x7"),
}
FAMILIES = {"point": ("rmse_c", "RMSE_s", "mg/dL"), "coverage": ("cd_c", "abs(c_s - 80)", "points")}
OVERALL = {  # measure -> (family, kind, label)
    "pooled_rmse": ("point", "usual", "pooled RMSE"),
    "balanced_rmse": ("point", "stratified", "situation-balanced RMSE"),
    "cov_dist": ("coverage", "usual", "abs(overall coverage - 80)"),
    "ce": ("coverage", "stratified", "CE (per-situation coverage distance)"),
}
USUAL = {"point": "pooled_rmse", "coverage": "cov_dist"}

LOG_LINES = []


def log(msg):
    line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
    print(line, flush=True)
    LOG_LINES.append(line)


class Cfg:
    set_ = "E"
    out = RESULTS / "set_E"
    frames_dir = None  # None: uq_frames.cache_path (data/processed/frames); smoke: DIR/frames
    smoke = False


CFG = Cfg()


def frame_path(name: str, run: str) -> Path:
    if CFG.frames_dir is None:
        return uq_frames.cache_path(name, run, HORIZON)
    return CFG.frames_dir / f"{name.replace(':', '_')}__{run}.parquet"


def run_of(name: str, model: str, k: int) -> str:
    return tm.run_name(name, model, k)  # the real ms_ checkpoints, also in smoke (smoke only writes elsewhere)


def patient_sets(datasets, n_smoke):
    sets = tm.patient_set(CFG.set_)
    if datasets:
        unknown = [d for d in datasets if d not in sets]
        assert not unknown, f"not in Set {CFG.set_}: {unknown}"
        sets = {d: sets[d] for d in datasets}
    if CFG.smoke:
        sets = {d: v[:n_smoke] for d, v in sets.items()}
    return sets


# ---- stage 1: frames ----

def strata_part(name, df, sids):
    rows = []
    for sid, d in df[df.subject_id.isin(sids)].groupby("subject_id", sort=False):
        g = d[ref.CGM].to_numpy(float)[: int(len(d) * TRAIN_SHARE)]
        g = g[np.isfinite(g)]
        rows.append({"dataset": name, "subject_id": sid, "n_train_rows": len(g),
                     "tir": 100 * float(((g >= 70) & (g <= 180)).mean())})
    return pd.DataFrame(rows)


def build_frames(sets):
    """One dataset load for its 12 runs; one run's frames built and written at a time."""
    (CFG.out / "strata_parts").mkdir(parents=True, exist_ok=True)
    timing = []
    for name, sids in sets.items():
        sp = CFG.out / "strata_parts" / f"{name.replace(':', '_')}.csv"
        todo = [(m, k) for m, k in RUNS if not frame_path(name, run_of(name, m, k)).exists()]
        if not todo and sp.exists():
            log(f"frames {name}: all 12 runs exist, skipped")
            continue
        if tm.avail_mb() < tm.MIN_AVAIL_MB:
            log(f"STOP: available memory {tm.avail_mb()} MB < {tm.MIN_AVAIL_MB} MB before loading {name}")
            sys.exit(3)
        ts = time.time()
        df = tm.load_dataset(name)
        df["subject_id"] = df.subject_id.astype(str)
        keep = set(sids)
        missing = keep - set(df.subject_id)
        assert not missing, f"{name}: patients not in the data: {sorted(missing)}"
        order = [s for s in df.subject_id.unique() if s in keep]  # uq_frames.frames order
        log(f"frames {name}: {len(order)} patients, {len(todo)} runs to build, loaded in {time.time() - ts:.0f}s, "
            f"available memory {tm.avail_mb()} MB")
        if not sp.exists():
            strata_part(name, df, keep).to_csv(sp, index=False)
        for m, k in todo:
            run = run_of(name, m, k)
            t1 = time.time()
            parts, n_miss = [], 0
            for sid in order:
                res = ckpt.load_result(CKPT / run, sid)
                if res is None:
                    n_miss += 1
                    continue
                v, t = uq_frames.subject_frames(df[df.subject_id == sid].reset_index(drop=True), res, HORIZON)
                parts += [v, t]
            if not parts:
                log(f"frames {name} {run}: no checkpoints, nothing written")
                continue
            f = pd.concat(parts, ignore_index=True)
            f["subject_id"] = f.subject_id.astype(str)
            out = frame_path(name, run)
            out.parent.mkdir(parents=True, exist_ok=True)
            tmp = out.with_name(out.name + ".tmp")
            f.to_parquet(tmp, index=False)
            tmp.replace(out)
            dt = time.time() - t1
            n_pat = len(parts) // 2
            timing.append({"dataset": name, "run": run, "patients": n_pat, "seconds": dt})
            log(f"frames {name} {run}: {n_pat} patients{f', {n_miss} without checkpoint' if n_miss else ''}, "
                f"{dt:.1f}s ({dt / max(n_pat, 1):.2f}s per patient-run)")
        del df
    if timing:
        T = pd.DataFrame(timing)
        log(f"frames: {len(T)} runs, {T.patients.sum()} patient-runs in {T.seconds.sum():.0f}s "
            f"({T.seconds.sum() / T.patients.sum():.2f}s per patient-run)")


# ---- stage 2a: per-patient sufficient statistics ----

def keys(f):
    return pd.MultiIndex.from_arrays([f.subject_id.astype(str).to_numpy(), pd.to_datetime(f.issue_time).to_numpy()])


def dataset_stats(name, sids):
    """Sufficient statistics for one dataset, patients in the order of sids. Returns dict of arrays plus a log line."""
    paths = {(m, k): frame_path(name, run_of(name, m, k)) for m, k in RUNS}
    absent = [p.name for p in paths.values() if not p.exists()]
    assert not absent, f"{name}: frames missing (run --frames first): {absent}"
    # patients with a test frame in every run (paired); test windows common to every run
    common, have = None, None
    for p in paths.values():
        t = pd.read_parquet(p, columns=["subject_id", "split", "issue_time"])
        t = t[t.split == "test"]
        k_ = keys(t)
        common = k_ if common is None else common.intersection(k_)
        s_ = set(t.subject_id.astype(str))
        have = s_ if have is None else have & s_
    sids_ok = [s for s in sids if s in have]
    common = common[common.get_level_values(0).isin(sids_ok)]
    P = len(sids_ok)
    R = len(RUNS)
    A = {"sids": np.array(sids_ok, dtype=object), "n": np.zeros(P), "SQ": np.zeros((R, P))}
    for b in BANDS:
        A[f"Hn_{b}"] = np.zeros((R, P))
        A[f"W_{b}"] = np.zeros((R, P))
    for g in GRIDS:
        A[f"N_{g}"] = np.zeros((P, NCELL[g]))
        A[f"SQ_{g}"] = np.zeros((R, P, NCELL[g]))
        for b in BANDS:
            A[f"H_{b}_{g}"] = np.zeros((R, P, NCELL[g]))
    ref_lab = None
    notes = []
    for r, (m, k) in enumerate(RUNS):
        f = pd.read_parquet(paths[(m, k)])
        f["subject_id"] = f.subject_id.astype(str)
        f = f[f.subject_id.isin(sids_ok)]
        v, t = f[f.split == "val"].reset_index(drop=True), f[f.split == "test"].reset_index(drop=True)
        # bands calibrated on this run's own validation frame (set patients only), before restricting test windows
        band_out = {b: gb.band(t, *gb.METHODS[meth](v, t, LEVEL)) for b, meth in BANDS.items()}
        k_ = keys(t)
        keep = k_.isin(common)
        t = t[keep].reset_index(drop=True)
        j = common.get_indexer(k_[keep])
        order = np.argsort(j)  # rows in the order of common
        t = t.iloc[order].reset_index(drop=True)
        assert np.array_equal(j[order], np.arange(len(common))), f"{name} {m} s{k}: test windows do not match"
        if ref_lab is None:  # situation labels from the cnn_lstm s1 frame
            ref_lab = t[["cell", "g_now", "g_prev"]].copy()
            pi = pd.Index(sids_ok).get_indexer(t.subject_id)
            cells = {"5x5": t.cell.to_numpy().astype(int)}
            for g, spec in GRIDS.items():
                if spec is not None:
                    cells[g] = be.regrid(t, *spec)
            A["n"] = np.bincount(pi, minlength=P).astype(float)
            for g, c in cells.items():
                np.add.at(A[f"N_{g}"], (pi, c), 1)
        else:
            relab = int((t.cell.to_numpy() != ref_lab.cell.to_numpy()).sum())
            if relab:
                notes.append(f"{m} s{k}: {relab} windows with a different situation label (s1 labels used)")
        sq = (t.actual - t.pred).to_numpy(float) ** 2
        A["SQ"][r] = np.bincount(pi, sq, P)
        for g, c in cells.items():
            np.add.at(A[f"SQ_{g}"][r], (pi, c), sq)
        for b, (lo, hi, ins) in band_out.items():
            lo, hi, ins = (np.asarray(x)[keep][order] for x in (lo, hi, ins))
            A[f"Hn_{b}"][r] = np.bincount(pi, ins.astype(float), P)
            A[f"W_{b}"][r] = np.bincount(pi, hi - lo, P)
            for g, c in cells.items():
                np.add.at(A[f"H_{b}_{g}"][r], (pi, c), ins.astype(float))
        del f, v, t
    dropped = [s for s in sids if s not in have]
    line = (f"stats {name}: {P} patients{f' (dropped, a run missing: {dropped})' if dropped else ''}, "
            f"{len(common)} matched test windows" + ("; " + "; ".join(notes) if notes else ""))
    return A, line


def load_stats(sets):
    sd = CFG.out / "stats"
    sd.mkdir(parents=True, exist_ok=True)
    S = {}
    for name, sids in sets.items():
        p = sd / f"{name.replace(':', '_')}.npz"
        absent = [run_of(name, m, k) for m, k in RUNS if not frame_path(name, run_of(name, m, k)).exists()]
        assert not absent, f"{name}: frames missing (run --frames first): {absent}"
        newest = max(frame_path(name, run_of(name, m, k)).stat().st_mtime for m, k in RUNS)
        if p.exists() and p.stat().st_mtime > newest:
            z = np.load(p, allow_pickle=True)
            S[name] = {k_: z[k_] for k_ in z.files}
            if list(S[name]["sids"]) == [s for s in sids if s in set(S[name]["sids"])]:
                log(f"stats {name}: cached ({len(S[name]['sids'])} patients)")
                continue
        ts = time.time()
        S[name], line = dataset_stats(name, sids)
        np.savez_compressed(p, **S[name])
        log(f"{line} ({time.time() - ts:.0f}s)")
    return S


def strata_table(S):
    parts = [pd.read_csv(CFG.out / "strata_parts" / f"{d.replace(':', '_')}.csv", dtype={"subject_id": str}) for d in S]
    T = pd.concat(parts, ignore_index=True)
    rows = []
    for d, A in S.items():  # the stats order (= draws order)
        x = T[T.dataset == d].set_index("subject_id").loc[list(A["sids"])].reset_index()
        rows.append(x)
    T = pd.concat(rows, ignore_index=True)
    third = lambda s: pd.qcut(s.rank(method="first"), 3, labels=["low", "mid", "high"]).astype(str)  # noqa: E731
    T["group_tir"] = T.groupby("dataset").tir.transform(third)
    T["group_all"] = "all"
    if CFG.set_ == "E" and not CFG.smoke:
        E = pd.read_csv(SET_E_STRATA, dtype={"subject_id": str})
        m = T.merge(E[["dataset", "subject_id", "tir", "group_tir"]], on=["dataset", "subject_id"], suffixes=("", "_explore"))
        same = len(m) == len(T) and np.allclose(m.tir, m.tir_explore) and (m.group_tir == m.group_tir_explore).all()
        log(f"strata: time in range thirds {'equal to' if same else 'DIFFER from'} fvp_explore/strata.csv "
            f"({len(m)} of {len(T)} patients matched)")
    return T


# ---- stage 2b: bootstrap and the seed-robust rule ----

def aggregate(S, draws, grid, band):
    """Bootstrap-aggregated sufficient statistics over datasets: N (B+1, Kc), n (B+1), per run SQc, Hc (R, B+1, Kc),
    SQ, Hn (R, B+1)."""
    out = None
    for d, A in S.items():
        w = draws[d]
        part = {"N": w @ A[f"N_{grid}"], "n": w @ A["n"],
                "SQc": np.einsum("bp,rpk->rbk", w, A[f"SQ_{grid}"]), "Hc": np.einsum("bp,rpk->rbk", w, A[f"H_{band}_{grid}"]),
                "SQ": A["SQ"] @ w.T, "Hn": A[f"Hn_{band}"] @ w.T, "W": A[f"W_{band}"] @ w.T}
        out = part if out is None else {k: out[k] + part[k] for k in out}
    return out


def metrics(G, sset):
    """Per run and replicate: per-situation RMSE_s and abs(c_s - 80) (NaN outside the situation set or where the
    replicate has no window), and the four overall measures."""
    mask = sset[None, :] & (G["N"] > 0)  # (B+1, Kc)
    with np.errstate(invalid="ignore", divide="ignore"):
        rmse_c = np.sqrt(G["SQc"] / G["N"][None])
        cov_c = G["Hc"] / G["N"][None]
        cd_c = 100 * np.abs(cov_c - LEVEL)
        rmse_c = np.where(mask[None], rmse_c, np.nan)
        cd_c = np.where(mask[None], cd_c, np.nan)
        cov_c = np.where(mask[None], 100 * cov_c, np.nan)
        M = {"rmse_c": rmse_c, "cd_c": cd_c, "cov_c": cov_c,
             "pooled_rmse": np.sqrt(G["SQ"] / G["n"][None]),
             "balanced_rmse": np.nanmean(rmse_c, axis=2),
             "cov_dist": 100 * np.abs(G["Hn"] / G["n"][None] - LEVEL),
             "ce": np.nanmean(cd_c, axis=2),
             "coverage": 100 * G["Hn"] / G["n"][None], "width": G["W"] / G["n"][None]}
    return M


def rule(X, a, b):
    """X (R, B+1, ...): gap = mean over runs a minus mean over runs b; interval from replicates 1..B; seed range = the
    larger of the two groups' (max - min) at the point estimate. Returns a dict of arrays shaped like X[0, 0]."""
    with np.errstate(invalid="ignore"):
        ma, mb = X[a].mean(0), X[b].mean(0)
        gap = ma - mb
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            lo, hi = np.nanpercentile(gap[1:], [2.5, 97.5], axis=0)
        ra = X[a][:, 0].max(0) - X[a][:, 0].min(0)
        rb = X[b][:, 0].max(0) - X[b][:, 0].min(0)
        rng_ = np.maximum(ra, rb)
        excl = (lo > 0) | (hi < 0)
        # strictly larger; TIE_TOL keeps float roundoff from turning an exact tie (common with coverage counts) into a hit
        robust = excl & (np.abs(gap[0]) > rng_ + TIE_TOL) & np.isfinite(gap[0])
    return {"mean_a": ma[0], "mean_b": mb[0], "gap": gap[0], "lo": lo, "hi": hi, "range_a": ra, "range_b": rb,
            "seed_range": rng_, "ci_excludes_0": excl, "robust": robust}


COMPARISONS = {  # name -> (runs a, runs b, label a, label b)
    "architecture": (IDX["temporal_mlp"], IDX["cnn_lstm"], "temporal MLP (6 runs)", "CNN-LSTM (6 runs)"),
    "placebo_cnn_lstm": (IDX["cnn_lstm"][:3], IDX["cnn_lstm"][3:], "CNN-LSTM s1-s3", "CNN-LSTM s4-s6"),
    "placebo_temporal_mlp": (IDX["temporal_mlp"][:3], IDX["temporal_mlp"][3:], "temporal MLP s1-s3", "temporal MLP s4-s6"),
}


def situation_name(grid, c):
    if grid == "5x5":
        return f"{uq_frames.LEVEL_NAMES[c // 5]}, {uq_frames.RATE_NAMES[c % 5]}"
    return f"{grid} cell {c}"


def score(S, n_boot):
    t0 = time.time()
    T = strata_table(S)
    T.to_csv(CFG.out / "strata.csv", index=False)
    log(f"strata: {len(T)} patients, {T.dataset.nunique()} datasets; worst third {(T.group_tir == 'low').sum()}, "
        f"best third {(T.group_tir == 'high').sum()}")
    rng = np.random.default_rng(BOOT_SEED[CFG.set_])
    draws = {("all", "all"): make_draws(T, "all", ["all"], n_boot, rng)["all"]}
    dr = make_draws(T, "tir", ["low", "high"], n_boot, rng)
    draws[("tir", "low")], draws[("tir", "high")] = dr["low"], dr["high"]

    sit_rows, ov_rows, run_sit, run_ov = [], [], [], []
    for stratum, (col, g, grid) in STRATA.items():
        n_pat = int((T[f"group_{col}"] == g).sum())
        for band in BANDS:
            G = aggregate(S, draws[(col, g)], grid, band)
            sset = G["N"][0] >= MIN_N
            M = metrics(G, sset)
            base = {"set": CFG.set_, "stratum": stratum, "grid": grid, "band": band, "n_patients": n_pat,
                    "n_situations": int(sset.sum()), "n_windows": int(G["n"][0])}
            for cmp_, (a, b, la, lb) in COMPARISONS.items():
                for fam, (key, _, unit) in FAMILIES.items():
                    res = rule(M[key], a, b)
                    for c in np.flatnonzero(sset):
                        row = {**base, "comparison": cmp_, "family": fam, "cell": int(c), "situation": situation_name(grid, c),
                               "n_windows_situation": int(G["N"][0, c])}
                        if grid == "5x5":
                            row["level"], row["trend"] = int(c // 5), int(c % 5)
                        row.update({k_: (bool(v[c]) if v.dtype == bool else float(v[c])) for k_, v in res.items()})
                        sit_rows.append(row)
                for meas, (fam, kind, lab) in OVERALL.items():
                    res = rule(M[meas], a, b)
                    ov_rows.append({**base, "comparison": cmp_, "family": fam, "kind": kind, "measure": meas, "label": lab,
                                    **{k_: (bool(v) if isinstance(v, (np.bool_, bool)) else float(v)) for k_, v in res.items()}})
            # per-run point estimates
            for r, (m, k) in enumerate(RUNS):
                for c in np.flatnonzero(sset):
                    run_sit.append({**base, "model": m, "k": k, "cell": int(c), "situation": situation_name(grid, c),
                                    "n_windows_situation": int(G["N"][0, c]), "rmse_s": float(M["rmse_c"][r, 0, c]),
                                    "coverage_s": float(M["cov_c"][r, 0, c]), "cov_dist_s": float(M["cd_c"][r, 0, c])})
                run_ov.append({**base, "model": m, "k": k, **{x: float(M[x][r, 0]) for x in
                                                               ("pooled_rmse", "balanced_rmse", "cov_dist", "ce", "coverage", "width")}})
    P = pd.DataFrame(sit_rows)
    O = pd.DataFrame(ov_rows)
    out = CFG.out
    P[P.comparison == "architecture"].drop(columns="comparison").to_csv(out / "per_situation.csv", index=False)
    O[O.comparison == "architecture"].drop(columns="comparison").to_csv(out / "overall.csv", index=False)
    pl = pd.concat([P[P.comparison != "architecture"].assign(kind="situation"),
                    O[O.comparison != "architecture"]], ignore_index=True)
    pl.insert(list(pl.columns).index("comparison") + 1, "model", pl.comparison.str.replace("placebo_", "", regex=False))
    pl.to_csv(out / "placebo.csv", index=False)
    pd.DataFrame(run_sit).to_csv(out / "per_run_situation.csv", index=False)
    pd.DataFrame(run_ov).to_csv(out / "per_run_overall.csv", index=False)
    C = counts(P)
    C.to_csv(out / "counts.csv", index=False)
    log(f"scored: {n_boot} resamples, seed {BOOT_SEED[CFG.set_]}, {len(P)} situation rows, {len(O)} overall rows "
        f"({time.time() - t0:.0f}s)")
    return T, P, O, C


def counts(P):
    rows = []
    for (stratum, band, fam), q in P.groupby(["stratum", "band", "family"], sort=False):
        r = {"stratum": stratum, "band": band, "family": fam, "n_situations": int(q[q.comparison == "architecture"].shape[0])}
        for cmp_ in COMPARISONS:
            x = q[q.comparison == cmp_]
            r[f"robust_{cmp_}"] = int(x.robust.sum())
            r[f"ci_excl_{cmp_}"] = int(x.ci_excludes_0.sum())
        a = q[(q.comparison == "architecture") & q.robust]
        r["robust_mlp_lower"] = int((a.gap < 0).sum())
        r["robust_mlp_higher"] = int((a.gap > 0).sum())
        rows.append(r)
    return pd.DataFrame(rows)


# ---- verdicts ----

def family_result(C, fam, stratum="all", band="GARCH"):
    r = C[(C.stratum == stratum) & (C.band == band) & (C.family == fam)].iloc[0]
    n, pc, pm = int(r.robust_architecture), int(r.robust_placebo_cnn_lstm), int(r.robust_placebo_temporal_mlp)
    return {"count": n, "placebo_cnn_lstm": pc, "placebo_temporal_mlp": pm, "qualifies": n >= 3 and pc <= 1 and pm <= 1,
            "reaches": n >= 3, "lower": int(r.robust_mlp_lower), "higher": int(r.robust_mlp_higher)}


def separation_verdict(C):
    F = {f: family_result(C, f) for f in FAMILIES}
    if any(x["qualifies"] for x in F.values()):
        v = "supported"
    elif not any(x["reaches"] for x in F.values()):
        v = "not supported"
    else:
        v = "inconclusive"
    return v, F


def added_info_verdict(sep_v, F, O):
    """H104: in a family that qualified, (a) the usual overall measure has no seed-robust difference, or (b) the
    seed-robust situation differences do not all have the same sign."""
    why = []
    if sep_v != "supported":
        return "not supported", [f"H103 is {sep_v}, so H104 is not supported by its rule."]
    ok = False
    for fam, x in F.items():
        if not x["qualifies"]:
            continue
        u = O[(O.comparison == "architecture") & (O.stratum == "all") & (O.band == "GARCH") & (O.measure == USUAL[fam])].iloc[0]
        a = not bool(u.robust)
        b = x["lower"] > 0 and x["higher"] > 0
        why.append(f"{fam} family: (a) usual measure {OVERALL[USUAL[fam]][2]} seed-robust: {'no' if a else 'yes'} "
                   f"(gap {u.gap:+.2f}, 95% CI {u.lo:+.2f} to {u.hi:+.2f}, seed range {u.seed_range:.2f}); "
                   f"(b) seed-robust situations with the MLP lower {x['lower']}, higher {x['higher']}: "
                   f"{'mixed signs' if b else 'one sign'}. Condition {'met' if (a or b) else 'not met'}.")
        ok = ok or a or b
    return ("supported" if ok else "not supported"), why


def f2(x):
    return f"{x:+.2f}"


def write_verdicts(T, P, O, C, n_boot):
    s = CFG.set_
    L = [f"# Multi-seed study, Set {s}: scores and verdict{' (SMOKE TEST, not a result)' if CFG.smoke else ''}", "",
         "Generated by `work/23_11/scripts/score_multiseed.py` from the plan `work/23_11/docs/multiseed_plan.md` and the "
         "pre-registered rows H102 to H104 in `work/HYPOTHESES.md`. Per-patient CNN-LSTM and temporal MLP, 6 training runs "
         "each, 60-minute horizon, test windows, 80% bands calibrated on each run's own validation windows. "
         f"{len(T)} patients on {T.dataset.nunique()} datasets. Paired patient-level cluster bootstrap within dataset, "
         f"{n_boot} resamples, seed {BOOT_SEED[s]}, run-averaged metrics recomputed in each resample. Gap = temporal MLP "
         "mean minus CNN-LSTM mean (negative: the MLP is better). Seed range = the larger of the two models' (max - min "
         "over its runs). Seed-robust: the 95% interval excludes 0 and abs(gap) > seed range. Placebo: within each model, "
         "runs s1-s3 minus runs s4-s6, 3-run means and the larger of the two halves' ranges. Situations: at least 30 test "
         "windows in the stratum's patients. Verdict: all patients, GARCH band, 5x5 grid; everything else is secondary.", ""]
    v, F = separation_verdict(C)
    hyp = "H102" if s == "E" else "H103"
    L += [f"## Verdict {hyp}: {v}", ""]
    for fam, x in F.items():
        L.append(f"- {fam} family ({FAMILIES[fam][1]}): {x['count']} seed-robust situations; placebo CNN-LSTM "
                 f"{x['placebo_cnn_lstm']}, placebo temporal MLP {x['placebo_temporal_mlp']}; "
                 f"{'qualifies (at least 3, placebo at most 1 for both models)' if x['qualifies'] else 'reaches 3 but the placebo exceeds 1' if x['reaches'] else 'fewer than 3'}.")
    L += ["", "Rule: supported if at least 3 in at least one family while the placebo gives at most 1 in that family for "
          "both models; not supported if fewer than 3 in both families; inconclusive if a count reaches 3 but the placebo "
          "exceeds 1 in that family.", ""]
    if s == "C":
        v4, why = added_info_verdict(v, F, O)
        L += [f"## Verdict H104: {v4}", ""] + [f"- {w}" for w in why] + [
            "", "Rule: supported if H103 is supported and, in a family that qualified for H103, either (a) the usual overall "
            "measure of that family has no seed-robust difference, or (b) the seed-robust situation differences do not all "
            "have the same sign; not supported otherwise.", ""]

    L += ["## Per family, all patients, GARCH band", ""]
    A = P[(P.stratum == "all") & (P.band == "GARCH")]
    for fam, (_, lab, unit) in FAMILIES.items():
        q = A[(A.family == fam) & (A.comparison == "architecture")]
        rb = q[q.robust]
        L += [f"### {fam} family: {lab} ({unit})", "",
              f"Seed-robust situations: {len(rb)} of {len(q)} (interval excludes 0 in {int(q.ci_excludes_0.sum())}). "
              f"Placebo: CNN-LSTM {int(A[(A.family == fam) & (A.comparison == 'placebo_cnn_lstm')].robust.sum())}, "
              f"temporal MLP {int(A[(A.family == fam) & (A.comparison == 'placebo_temporal_mlp')].robust.sum())}.", "",
              "| situation | windows | CNN-LSTM mean | MLP mean | gap (95% CI) | seed range (CNN-LSTM, MLP) | robust |",
              "|---|---|---|---|---|---|---|"]
        for r in q.sort_values("cell").itertuples():
            L.append(f"| {r.situation} | {r.n_windows_situation} | {r.mean_b:.2f} | {r.mean_a:.2f} | {f2(r.gap)} "
                     f"({f2(r.lo)} to {f2(r.hi)}) | {r.seed_range:.2f} ({r.range_b:.2f}, {r.range_a:.2f}) | "
                     f"{'yes' if r.robust else ''} |")
        L.append("")
        for cmp_ in ("placebo_cnn_lstm", "placebo_temporal_mlp"):
            x = A[(A.family == fam) & (A.comparison == cmp_) & A.robust]
            if len(x):
                L.append(f"Placebo hits, {cmp_.replace('placebo_', '')}: " + "; ".join(
                    f"{r.situation} {f2(r.gap)} ({f2(r.lo)} to {f2(r.hi)}), range {r.seed_range:.2f}" for r in x.itertuples()) + ".")
        L.append("")

    L += ["## Overall (usual) comparison and the stratified summaries, all patients, GARCH band", "",
          "| measure | comparison | mean A | mean B | gap A minus B (95% CI) | seed range | robust |", "|---|---|---|---|---|---|---|"]
    Oa = O[(O.stratum == "all") & (O.band == "GARCH")]
    for meas in OVERALL:
        for cmp_ in COMPARISONS:
            r = Oa[(Oa.measure == meas) & (Oa.comparison == cmp_)].iloc[0]
            L.append(f"| {OVERALL[meas][2]} | {cmp_} | {r.mean_a:.2f} | {r.mean_b:.2f} | {f2(r.gap)} ({f2(r.lo)} to "
                     f"{f2(r.hi)}) | {r.seed_range:.2f} | {'yes' if r.robust else ''} |")
    L += ["", "A = temporal MLP, B = CNN-LSTM for the architecture rows; A = runs s1-s3, B = runs s4-s6 for the placebo rows.", ""]

    L += ["## Secondary: strata, grids and the situation band (not used for the verdict)", "",
          "| stratum | band | family | situations | robust | MLP lower / higher | placebo CNN-LSTM | placebo MLP | "
          "usual robust | stratified summary robust |", "|---|---|---|---|---|---|---|---|---|---|"]
    for r in C.itertuples():
        u = O[(O.comparison == "architecture") & (O.stratum == r.stratum) & (O.band == r.band) & (O.family == r.family)]
        us = "yes" if bool(u[u.kind == "usual"].robust.iloc[0]) else "no"
        ss = "yes" if bool(u[u.kind == "stratified"].robust.iloc[0]) else "no"
        L.append(f"| {r.stratum} | {r.band} | {r.family} | {r.n_situations} | {r.robust_architecture} | "
                 f"{r.robust_mlp_lower} / {r.robust_mlp_higher} | {r.robust_placebo_cnn_lstm} | {r.robust_placebo_temporal_mlp} "
                 f"| {us} | {ss} |")
    L += ["", "The point-error family does not depend on the band (RMSE is on the point forecast before the GARCH mean "
          "shift), so its rows repeat across bands.", "",
          "Patients per dataset: " + ", ".join(f"{d} {n}" for d, n in T.groupby("dataset", sort=False).size().items()) + ".",
          "", "Six training runs per model and limited patients and datasets: preliminary in that sense.", ""]
    (CFG.out / "verdicts.md").write_text("\n".join(L) + "\n")
    log(f"verdict {hyp}: {v}" + (f"; H104: {added_info_verdict(v, F, O)[0]}" if s == "C" else ""))


# ---- figures ----

LEV = ["<70", "70-120", "120-180", "180-250", ">250"]
TRD = ["< -30", "-30 to -10", "-10 to 10", "10 to 30", "> 30"]


def figures():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    from azt1d import plotting
    plotting.apply_style()
    out = CFG.out
    P = pd.read_csv(out / "per_situation.csv").assign(comparison="architecture")
    PL = pd.read_csv(out / "placebo.csv")
    PL = PL[PL.kind == "situation"]
    O = pd.read_csv(out / "overall.csv").assign(comparison="architecture")
    OP = pd.read_csv(out / "placebo.csv")
    OP = OP[OP.kind != "situation"]
    note = "SMOKE TEST, not a result. " if CFG.smoke else ""
    n_pat = int(P[P.stratum == "all"].n_patients.iloc[0])

    # (1) 5x5 heat maps: architecture gap and the two placebos, one row per family, shared scale per row
    cols = [("architecture", P, "temporal MLP minus CNN-LSTM\n(6-run means)"),
            ("placebo_cnn_lstm", PL, "placebo: CNN-LSTM s1-s3 minus s4-s6"),
            ("placebo_temporal_mlp", PL, "placebo: temporal MLP s1-s3 minus s4-s6")]
    fig, axes = plt.subplots(2, 3, figsize=(14.5, 9.2), squeeze=False)
    for i, (fam, (_, lab, unit)) in enumerate(FAMILIES.items()):
        mats = []
        for cmp_, D, _ in cols:
            q = D[(D.comparison == cmp_) & (D.stratum == "all") & (D.band == "GARCH") & (D.family == fam)]
            M, Rb, Ex = np.full((5, 5), np.nan), np.zeros((5, 5), bool), np.zeros((5, 5), bool)
            for r in q.itertuples():
                M[int(r.level), int(r.trend)] = r.gap
                Rb[int(r.level), int(r.trend)] = bool(r.robust)
                Ex[int(r.level), int(r.trend)] = bool(r.ci_excludes_0)
            mats.append((M, Rb, Ex))
        vmax = np.nanmax([np.nanmax(np.abs(M)) for M, _, _ in mats if np.isfinite(M).any()] or [1.0])
        for j, ((cmp_, _, title), (M, Rb, Ex)) in enumerate(zip(cols, mats)):
            ax = axes[i][j]
            im = ax.imshow(M, cmap="RdBu_r", vmin=-vmax, vmax=vmax, origin="lower")
            for a_ in range(5):
                for b_ in range(5):
                    if np.isfinite(M[a_, b_]):
                        ax.text(b_, a_, f"{M[a_, b_]:+.1f}{'*' if Rb[a_, b_] else ''}", ha="center", va="center", fontsize=7,
                                color="white" if abs(M[a_, b_]) > 0.6 * vmax else plotting.INK_PRIMARY,
                                fontweight="bold" if Rb[a_, b_] else "normal")
                        if Rb[a_, b_]:
                            ax.add_patch(Rectangle((b_ - 0.5, a_ - 0.5), 1, 1, fill=False, lw=2, ec=plotting.INK_PRIMARY))
            ax.set_xticks(range(5), TRD, rotation=45, fontsize=7)
            ax.set_yticks(range(5), LEV, fontsize=7)
            ax.grid(False)
            ax.set_xlabel("30-min change (mg/dL)", fontsize=8)
            if j == 0:
                ax.set_ylabel("glucose now (mg/dL)", fontsize=8)
            n_r = int(np.nansum(Rb))
            ax.set_title(f"{fam} family, {lab}\n{title}: {n_r} seed-robust", fontsize=8, loc="left")
            fig.colorbar(im, ax=ax, shrink=0.75, label=f"gap ({unit})")
    fig.suptitle(f"Set {CFG.set_}, all {n_pat} patients, GARCH band, test windows, 60-min horizon. Gap per situation; "
                 "outlined and * = seed-robust (95% interval excludes 0 and |gap| > seed range); blank: < 30 windows; "
                 f"one colour scale per row. {note}", fontsize=8, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(out / "fig_gap_heatmaps.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # (2) usual measures vs stratified summaries: gap with 95% CI and the seed range as a band around 0
    comp_lab = {"architecture": "MLP minus CNN-LSTM", "placebo_cnn_lstm": "placebo CNN-LSTM",
                "placebo_temporal_mlp": "placebo temporal MLP"}
    colour = {"architecture": plotting.CATEGORICAL[0], "placebo_cnn_lstm": plotting.INK_MUTED,
              "placebo_temporal_mlp": plotting.INK_MUTED}
    allo = pd.concat([O, OP], ignore_index=True)
    allo = allo[(allo.stratum == "all") & (allo.band == "GARCH")]
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2))
    for ax, fam in zip(axes, FAMILIES):
        rows = [(m, c) for m in OVERALL if OVERALL[m][0] == fam for c in COMPARISONS]
        rows = rows[::-1]
        lim = 0
        for y, (m, c) in enumerate(rows):
            r = allo[(allo.measure == m) & (allo.comparison == c)].iloc[0]
            ax.add_patch(Rectangle((-r.seed_range, y - 0.3), 2 * r.seed_range, 0.6, color=plotting.GRIDLINE, lw=0, zorder=0))
            ax.errorbar(r.gap, y, xerr=[[max(r.gap - r.lo, 0)], [max(r.hi - r.gap, 0)]], fmt="o", color=colour[c], ms=6,
                        lw=1.4, capsize=3, mfc=colour[c] if r.robust else plotting.SURFACE, mew=1.4, zorder=3)
            lim = max(lim, abs(r.lo), abs(r.hi), r.seed_range)
        ax.axvline(0, color=plotting.INK_PRIMARY, lw=0.7)
        ax.set_xlim(-1.15 * lim, 1.15 * lim)
        ax.set_ylim(-0.6, len(rows) - 0.4)
        ax.set_yticks(range(len(rows)), [f"{OVERALL[m][2]}\n{comp_lab[c]}" for m, c in rows], fontsize=7)
        for y0 in range(3, len(rows), 3):
            ax.axhline(y0 - 0.5, color=plotting.BASELINE, lw=0.6)
        ax.set_xlabel(f"gap ({FAMILIES[fam][2]}), 95% cluster-bootstrap interval")
        ax.set_title(f"{fam} family: usual measure vs stratified summary", fontsize=9, loc="left")
    fig.suptitle(f"Set {CFG.set_}, all {n_pat} patients, GARCH band. Grey bar: +/- seed range; filled marker: seed-robust. "
                 f"{note}", fontsize=8, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(out / "fig_usual_vs_stratified.png", dpi=150)
    plt.close(fig)
    log("wrote fig_gap_heatmaps.png, fig_usual_vs_stratified.png")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--set", choices=["E", "C"], required=True)
    ap.add_argument("--frames", action="store_true", help="build missing frames (one run at a time)")
    ap.add_argument("--score", action="store_true", help="sufficient statistics, bootstrap, verdicts, CSVs")
    ap.add_argument("--figures", action="store_true", help="figures from the CSVs of --score")
    ap.add_argument("--datasets", nargs="+", default=None,
                    help="subset of the set's datasets (--frames, --smoke); --score on the full study needs all of them")
    ap.add_argument("--n-boot", type=int, default=N_BOOT)
    ap.add_argument("--threads", type=int, default=1, help="torch threads for --frames")
    ap.add_argument("--smoke", type=Path, default=None, metavar="DIR",
                    help="scratch run: frames to DIR/frames, outputs to DIR/set_<set>; first --smoke-patients per dataset")
    ap.add_argument("--smoke-patients", type=int, default=2)
    a = ap.parse_args()
    if not (a.frames or a.score or a.figures):
        ap.error("give at least one of --frames, --score, --figures")
    torch.set_num_threads(a.threads)
    CFG.set_ = a.set
    if a.smoke:
        CFG.smoke = True
        CFG.frames_dir = a.smoke / "frames"
        CFG.out = a.smoke / f"set_{a.set}"
    else:
        CFG.out = RESULTS / f"set_{a.set}"
        if a.score and a.datasets:
            ap.error("--score on the study uses every dataset of the set; --datasets is for --frames or --smoke")
    CFG.out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    log(f"start: set {a.set}, frames {a.frames}, score {a.score}, figures {a.figures}, smoke {a.smoke}, "
        f"torch threads {torch.get_num_threads()}, available memory {tm.avail_mb()} MB")
    try:
        if a.frames or a.score:
            sets = patient_sets(a.datasets, a.smoke_patients)
            log(f"Set {a.set}: {sum(map(len, sets.values()))} patients on {len(sets)} datasets")
        if a.frames:
            build_frames(sets)
        if a.score:
            S = load_stats(sets)
            T, P, O, C = score(S, a.n_boot)
            write_verdicts(T, P, O, C, a.n_boot)
        if a.figures:
            figures()
    finally:
        log(f"total {time.time() - t0:.0f}s")
        with open(CFG.out / "score_multiseed.log", "a") as fh:
            fh.write("\n".join(LOG_LINES) + "\n")


if __name__ == "__main__":
    main()
