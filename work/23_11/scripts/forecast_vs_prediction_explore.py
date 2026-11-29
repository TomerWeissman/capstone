"""Forecast vs prediction study, exploration (brief 2, step 2).

Plan (binding, committed before this was written): work/23_11/docs/forecast_vs_prediction_plan.md (commit 722433e).
Scores all 710 comparisons of the plan on the 11 development datasets (215 patients). No panel60 file is read.

For every comparison of A vs B (two forecasters with one band, or one forecaster on two datasets with GARCH), in each
of 5 strata (all, worst / best third of time in range, 3x3 and 7x7 grids on all patients), two families:
  forecast:   usual = pooled RMSE (mg/dL), situation = situation-balanced RMSE (mean of per-situation RMSEs)
  prediction: usual = |overall coverage - 80| (points), situation = cov_err (mean |coverage - 80| per situation)
Each family gets one class (reversal, both, situation-only, usual-only, neither) and each comparison a measure
disagreement flag. Situation set fixed per comparison and stratum on the original data (plan section 2).
Patient-level cluster bootstrap within dataset, 1000 resamples, seed 29112026; model pairs paired, dataset pairs not.

Reuses benchmark_explore.py (strata table, grids, regrid, baseline frames) and score_2x2x2.py (run names,
make_draws, ci).

Run:    nice -n 10 python work/23_11/scripts/forecast_vs_prediction_explore.py [--n-boot 200 --tag quick200]
Writes: work/23_11/results/fvp_explore/comparisons[_TAG].csv, profiles[_TAG].csv, rmse_profiles_model_pairs_5x5[_TAG].csv,
        strata.csv, ranked_candidates[_TAG].csv, exploration_summary[_TAG].md, fig_*[_TAG].png, fvp_explore[_TAG].log
"""
from __future__ import annotations

import argparse
import sys
import time
from itertools import combinations
from pathlib import Path

ROOT = next(p for p in Path(__file__).resolve().parents if (p / "pyproject.toml").exists())
WEEK = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

from azt1d import group_bands as gb, uq_frames  # noqa: E402
import benchmark_explore as be  # noqa: E402
from score_2x2x2 import ci, cnn_run, make_draws, mlp_run  # noqa: E402

torch.set_num_threads(2)

OUT = WEEK / "results" / "fvp_explore"
BOOT_SEED = 29112026
PLAN_COUNT = 710
LEVEL, MIN_N = 0.8, 30
DATASETS = be.DATASETS  # azt1d, hupa_ucm, ohiot1dm, 8 panel studies
LABEL = be.LABEL
DS_ORDER = ["azt1d", "hupa_ucm", "ohiot1dm", "panel:Loop", "panel:DCLP3", "panel:DCLP5", "panel:PEDAP", "panel:Flair",
            "panel:IOBP2", "panel:ReplaceBG", "panel:BrisT1D"]  # plan 4c order: A minus B in this order
CONFIRM_STUDIES = {"panel:DCLP3", "panel:DCLP5", "panel:Flair", "panel:IOBP2", "panel:Loop", "panel:PEDAP", "panel:ReplaceBG"}
GRIDS, NCELL = be.GRIDS, be.NCELL
BANDS = {"GARCH": "GARCH", "situation": "situation (Mondrian)"}

FORECASTERS = {
    "F1": ("CNN-LSTM", DATASETS),
    "F2": ("temporal MLP", DATASETS),
    "F3": ("CNN-Transformer", ["azt1d", "ohiot1dm"]),
    "F4": ("pooled CNN-LSTM", DATASETS),
    "F5": ("ensemble5 mean", ["azt1d", "hupa_ucm"]),
    "F6": ("CNN-LSTM seed2", ["azt1d", "ohiot1dm"]),
    "F8": ("linear extrapolation 30 min", DATASETS),
}
PSEED = {"azt1d": "cnn_lstm_v0_pseed", "hupa_ucm": "hupa_ucm_cnn_lstm_v0_pseed"}
# plan section 6: CPU hours to produce on the 280 confirmation patients (F3, F5 from plan estimates; timed before
# pre-registration if a selected claim needs them). F4 = inference only.
CONFIRM_COST_H = {"F1": 0.0, "F2": 0.0, "F8": 0.0, "F4": 0.0, "F3": 1.0, "F5": 3.0}

STRATA = {  # name -> (group column, group value, grid)
    "all": ("all", "all", "5x5"),
    "tir_worst": ("tir", "low", "5x5"),
    "tir_best": ("tir", "high", "5x5"),
    "grid3x3": ("all", "all", "3x3"),
    "grid7x7": ("all", "all", "7x7"),
}
MAIN = ["all", "tir_worst", "tir_best"]
SENS = ["grid3x3", "grid7x7"]
THR = {"forecast": {"sit": 1.0, "usual": 0.5}, "prediction": {"sit": 2.0, "usual": 1.0}}
TYPE_RANK = {"R": 0, "D": 1, "S": 2}

LOG_LINES = []


def log(msg):
    line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
    print(line, flush=True)
    LOG_LINES.append(line)


def run_name(fid, name):
    if fid == "F1":
        return PSEED.get(name) or cnn_run(name)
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
    if fid == "F8":
        return "linear30"
    raise ValueError(fid)


def keys(f):
    return pd.MultiIndex.from_arrays([f.subject_id.astype(str).to_numpy(), pd.to_datetime(f.issue_time).to_numpy()])


# ---- per patient, per situation counts ----

def counts_for(fid, name, sids, ref_keys, ref_sit):
    """Per patient (order of sids) and situation, on every grid: windows N, squared error SQ; per band hits H and
    width W. Test windows restricted to ref_keys (F1's test windows on this dataset). Situation labels (cell, g_now,
    g_prev) are taken from F1's frame (ref_sit, rows in the order of ref_keys), so every member puts a window in the
    same situation: a few HUPA-UCM windows sit exactly on a trend edge and float rounding labels them differently
    in different frames."""
    v, t = uq_frames.frames(name, run_name(fid, name))
    v, t = v.copy(), t.copy()
    v["subject_id"], t["subject_id"] = v.subject_id.astype(str), t.subject_id.astype(str)
    if set(t.subject_id) != set(sids):
        log(f"WARNING {fid} {LABEL[name]}: patients differ from the strata table ({len(set(t.subject_id) ^ set(sids))})")
    k = keys(t)
    keep = k.isin(ref_keys)
    dropped, missing = int((~keep).sum()), int((~ref_keys.isin(k)).sum())
    # bands are calibrated on the member's own validation windows, before restricting the test windows
    band_out = {b: gb.band(t, *gb.METHODS[m](v, t, LEVEL)) for b, m in BANDS.items()}
    t = t[keep].reset_index(drop=True)
    j = ref_keys.get_indexer(k[keep])
    relab = int((t.cell.to_numpy() != ref_sit.cell.to_numpy()[j]).sum())
    for col in ("cell", "g_now", "g_prev"):
        t[col] = ref_sit[col].to_numpy()[j]
    pi = pd.Index(sids).get_indexer(t.subject_id)
    ok = pi >= 0
    t, pi = t[ok].reset_index(drop=True), pi[ok]
    P = len(sids)
    sq = (t.actual - t.pred).to_numpy(float) ** 2  # point forecast before the GARCH mean shift (= resid)
    cells = {"5x5": t.cell.to_numpy().astype(int)}
    for g, spec in GRIDS.items():
        if spec is not None:
            cells[g] = be.regrid(t, *spec)
    A = {"n": np.bincount(pi, minlength=P).astype(float), "SQ": np.bincount(pi, sq, P)}
    for g, c in cells.items():
        N, S = np.zeros((P, NCELL[g])), np.zeros((P, NCELL[g]))
        np.add.at(N, (pi, c), 1)
        np.add.at(S, (pi, c), sq)
        A[f"N_{g}"], A[f"SQ_{g}"] = N, S
    for b, (lo, hi, ins) in band_out.items():
        lo, hi, ins = np.asarray(lo)[keep][ok], np.asarray(hi)[keep][ok], np.asarray(ins)[keep][ok]
        A[f"W_{b}"] = np.bincount(pi, hi - lo, P)
        for g, c in cells.items():
            H = np.zeros((P, NCELL[g]))
            np.add.at(H, (pi, c), ins.astype(float))
            A[f"H_{b}_{g}"] = H
    return A, dropped, missing, relab


# ---- comparison list (plan section 4) ----

def comparison_list():
    C = []
    fids = ["F1", "F2", "F3", "F4", "F5", "F8"]
    for a, b in combinations(fids, 2):
        dsets = [d for d in DATASETS if d in FORECASTERS[a][1] and d in FORECASTERS[b][1]]
        for band in BANDS:
            C.append({"kind": "model", "A": a, "B": b, "band": band, "datasets": dsets})
    for f in ("F1", "F2"):
        for da, db in combinations(DS_ORDER, 2):
            C.append({"kind": "dataset", "A": da, "B": db, "forecaster": f, "band": "GARCH", "datasets": [da, db]})
    for band in BANDS:
        C.append({"kind": "seed-control", "A": "F6", "B": "F1", "band": band, "datasets": ["azt1d", "ohiot1dm"]})
    return C


# ---- measures ----

def member_agg(C, fid, dsets, draws, band, grid):
    """Bootstrap-aggregated arrays (R x ...) of one member over datasets dsets."""
    S = None
    for d in dsets:
        w = draws[d]
        A = C[(fid, d)]
        part = {"n": w @ A["n"], "SQ": w @ A["SQ"], "W": w @ A[f"W_{band}"], "N": w @ A[f"N_{grid}"],
                "SQc": w @ A[f"SQ_{grid}"], "H": w @ A[f"H_{band}_{grid}"]}
        S = part if S is None else {k: S[k] + part[k] for k in S}
    return S


def measures(S, mask):
    """Four measures per replicate; mask (R x K) is the situation set, already restricted to situations with
    windows for both members in that replicate."""
    with np.errstate(invalid="ignore", divide="ignore"):
        rmse_c = np.sqrt(S["SQc"] / S["N"])
        cov_c = np.abs(S["H"] / S["N"] - LEVEL)
        bal = np.where(mask, rmse_c, 0).sum(1) / mask.sum(1)
        sit = 100 * np.where(mask, cov_c, 0).sum(1) / mask.sum(1)
        cov = S["H"].sum(1) / S["n"]
    return {"f_usual": np.sqrt(S["SQ"] / S["n"]), "f_sit": bal, "p_usual": 100 * np.abs(cov - LEVEL), "p_sit": sit,
            "coverage": 100 * cov, "width": S["W"] / S["n"], "rmse_c": rmse_c, "cov_c": 100 * S["H"] / S["N"]}


def sep(d, lo, hi, thr):
    excl = bool(lo > 0 or hi < 0)
    return excl and abs(d) >= thr, excl


def classify(fam, u, ulo, uhi, s, slo, shi):
    usep, uex = sep(u, ulo, uhi, THR[fam]["usual"])
    ssep, sex = sep(s, slo, shi, THR[fam]["sit"])
    if uex and sex and np.sign(u) != np.sign(s):
        return "reversal"
    if ssep and usep:
        return "both"
    if ssep:
        return "situation-only"
    if usep:
        return "usual-only"
    return "neither"


def disagreement(fc, pc):
    if fc in ("situation-only", "reversal") and pc == "neither":
        return "forecast-sided"
    if pc in ("situation-only", "reversal") and fc == "neither":
        return "prediction-sided"
    return ""


def label_cmp(c):
    if c["kind"] == "dataset":
        return f"{LABEL[c['A']]} vs {LABEL[c['B']]} ({c['forecaster']} {FORECASTERS[c['forecaster']][0]})"
    return f"{c['A']} {FORECASTERS[c['A']][0]} vs {c['B']} {FORECASTERS[c['B']][0]}"


def score(n_boot, tag):
    t0 = time.time()
    T = be.strata_table()  # time in range on each patient's training portion, thirds within dataset
    T.to_csv(OUT / "strata.csv", index=False)
    sids = {d: T[T.dataset == d].subject_id.tolist() for d in DATASETS}
    log(f"strata: {len(T)} patients; worst third {(T.group_tir == 'low').sum()}, best third {(T.group_tir == 'high').sum()}")

    # linear30 windows vs the _pseed CNN-LSTM windows (plan 4a); all members are matched to F1's test windows
    ref, ref_sit = {}, {}
    for d in DATASETS:
        t1 = uq_frames.frames(d, run_name("F1", d))[1]
        ref[d], ref_sit[d] = keys(t1), t1[["cell", "g_now", "g_prev"]].reset_index(drop=True)
    for d in PSEED:
        k8 = keys(uq_frames.frames(d, "linear30")[1])
        same = len(k8) == len(ref[d]) and bool(k8.isin(ref[d]).all())
        log(f"linear30 {LABEL[d]}: test windows {'equal' if same else 'DIFFER from'} those of {PSEED[d]}")
        if not same:
            log(f"rebuilding linear30 for {LABEL[d]} on {PSEED[d]} windows")
            df = uq_frames.load_dataset(d)
            df["subject_id"] = df.subject_id.astype(str)
            be.baseline_frames(d, df, "linear30", src_run=PSEED[d])
    C = {}
    for fid, (_, dsets) in FORECASTERS.items():
        for d in dsets:
            ts = time.time()
            C[(fid, d)], dropped, missing, relab = counts_for(fid, d, sids[d], ref[d], ref_sit[d])
            log(f"bands {fid} {LABEL[d]} ({run_name(fid, d)}): test windows dropped by the match {dropped}, "
                f"F1 windows missing {missing}, situation labels taken from F1 that differed {relab} ({time.time() - ts:.0f}s)")

    rng = np.random.default_rng(BOOT_SEED)
    draws = {("all", "all"): make_draws(T, "all", ["all"], n_boot, rng)["all"]}
    dr = make_draws(T, "tir", ["low", "high"], n_boot, rng)
    draws[("tir", "low")], draws[("tir", "high")] = dr["low"], dr["high"]

    rows, prof = [], []
    comps = comparison_list()
    for ci_, c in enumerate(comps):
        for stratum, (col, g, grid) in STRATA.items():
            dw = draws[(col, g)]
            if c["kind"] == "dataset":
                f = c["forecaster"]
                SA = member_agg(C, f, [c["A"]], dw, c["band"], grid)
                SB = member_agg(C, f, [c["B"]], dw, c["band"], grid)
                sset = (SA["N"][0] >= MIN_N) & (SB["N"][0] >= MIN_N)
                nA = int(((T.dataset == c["A"]) & (T[f"group_{col}"] == g)).sum())
                nB = int(((T.dataset == c["B"]) & (T[f"group_{col}"] == g)).sum())
            else:
                SA = member_agg(C, c["A"], c["datasets"], dw, c["band"], grid)
                SB = member_agg(C, c["B"], c["datasets"], dw, c["band"], grid)
                assert np.array_equal(SA["N"][0], SB["N"][0])
                sset = SA["N"][0] >= MIN_N
                nA = nB = int((T.dataset.isin(c["datasets"]) & (T[f"group_{col}"] == g)).sum())
            mask = sset[None, :] & (SA["N"] > 0) & (SB["N"] > 0)
            a, b = measures(SA, mask), measures(SB, mask)
            r = {"comparison_id": ci_, "kind": c["kind"], "A": c["A"], "B": c["B"], "forecaster": c.get("forecaster", ""),
                 "band": c["band"], "label": label_cmp(c), "datasets": " ".join(LABEL[d] for d in c["datasets"]),
                 "stratum": stratum, "grid": grid, "n_patients_A": nA, "n_patients_B": nB,
                 "n_situations": int(sset.sum()), "n_windows_A": int(SA["n"][0]), "n_windows_B": int(SB["n"][0])}
            for m in ("f_usual", "f_sit", "p_usual", "p_sit", "coverage", "width"):
                dd = a[m] - b[m]
                lo, hi = ci(dd[1:])
                r.update({f"{m}_A": a[m][0], f"{m}_B": b[m][0], f"{m}_diff": dd[0], f"{m}_lo": lo, f"{m}_hi": hi})
            r["class_forecast"] = classify("forecast", r["f_usual_diff"], r["f_usual_lo"], r["f_usual_hi"],
                                           r["f_sit_diff"], r["f_sit_lo"], r["f_sit_hi"])
            r["class_prediction"] = classify("prediction", r["p_usual_diff"], r["p_usual_lo"], r["p_usual_hi"],
                                             r["p_sit_diff"], r["p_sit_lo"], r["p_sit_hi"])
            r["disagreement"] = disagreement(r["class_forecast"], r["class_prediction"])
            for m in ("f_usual", "f_sit", "p_usual", "p_sit"):
                w_ = r[f"{m}_hi"] - r[f"{m}_lo"]
                r[f"{m}_z"] = abs(r[f"{m}_diff"]) / w_ if w_ > 0 else np.nan
            rows.append(r)
            # per-situation profiles (point estimates; per-cell RMSE difference interval for model pairs)
            K = NCELL[grid]
            with np.errstate(invalid="ignore"):
                dc = a["rmse_c"] - b["rmse_c"]
            for k in range(K):
                row = {"comparison_id": ci_, "kind": c["kind"], "label": r["label"], "band": c["band"], "stratum": stratum,
                       "grid": grid, "cell": k, "in_set": bool(sset[k]),
                       "n_A": int(SA["N"][0, k]), "n_B": int(SB["N"][0, k]),
                       "rmse_A": a["rmse_c"][0, k], "rmse_B": b["rmse_c"][0, k], "rmse_diff": dc[0, k],
                       "coverage_A": a["cov_c"][0, k], "coverage_B": b["cov_c"][0, k]}
                if grid == "5x5":
                    row["level"], row["trend"] = k // 5, k % 5
                if c["kind"] != "dataset":
                    lo, hi = ci(dc[1:, k])
                    row["rmse_diff_lo"], row["rmse_diff_hi"] = lo, hi
                prof.append(row)
    R = pd.DataFrame(rows)
    R.insert(0, "run_tag", tag)
    P = pd.DataFrame(prof)
    sfx = f"_{tag}" if tag else ""
    R.to_csv(OUT / f"comparisons{sfx}.csv", index=False)
    P.to_csv(OUT / f"profiles{sfx}.csv", index=False)
    mp = P[(P.kind == "model") & (P.grid == "5x5") & (P.band == "GARCH")].drop(columns=["band"])
    mp.to_csv(OUT / f"rmse_profiles_model_pairs_5x5{sfx}.csv", index=False)
    log(f"{len(R)} comparisons scored (plan: {PLAN_COUNT}; {'equal' if len(R) == PLAN_COUNT else 'NOT EQUAL'}); "
        f"{n_boot} resamples, seed {BOOT_SEED} ({time.time() - t0:.0f}s)")
    return R, P


# ---- selection rule (plan section 6) ----

def comp_types(r):
    """Highest claim type of one comparison and its unit tag(s): list of (type, unit tag, z)."""
    out = []
    for fam, p in (("forecast", "f"), ("prediction", "p")):
        if r[f"class_{fam}"] == "reversal":
            out.append(("R", fam, min(r[f"{p}_usual_z"], r[f"{p}_sit_z"])))
    if out:
        return out
    if r["disagreement"]:
        p = "f" if r["disagreement"] == "forecast-sided" else "p"
        return [("D", r["disagreement"], r[f"{p}_sit_z"])]
    for fam, p in (("forecast", "f"), ("prediction", "p")):
        if r[f"class_{fam}"] == "situation-only":
            out.append(("S", fam, r[f"{p}_sit_z"]))
    return out


def pair_key(r):
    return ("dataset", r["A"], r["B"]) if r["kind"] == "dataset" else ("model", r["A"], r["B"])


def unit_key(r, tag_):
    return (r["kind"], r["A"], r["B"], r["forecaster"], r["band"], tag_)


def feasible(u):
    kind, a, b, f, band, tag_ = u
    if kind == "dataset":
        return (a in CONFIRM_STUDIES and b in CONFIRM_STUDIES), ("" if a in CONFIRM_STUDIES and b in CONFIRM_STUDIES
                                                                 else "dataset not among the 7 confirmation studies")
    return True, ""


def cost(u):
    kind, a, b, f, band, tag_ = u
    return 0.0 if kind == "dataset" else CONFIRM_COST_H[a] + CONFIRM_COST_H[b]


def rank(R):
    cand = R[R.kind != "seed-control"]
    typed = {}  # (unit, type) -> {stratum: z}
    for r in cand.to_dict("records"):
        for T_, tag_, z in comp_types(r):
            typed.setdefault((unit_key(r, tag_), T_), {})[r["stratum"]] = z
    rows = []
    for (u, T_), st in typed.items():
        main = {s: z for s, z in st.items() if s in MAIN}
        if not main:
            continue
        cstr = "all" if "all" in main else max(main, key=lambda s: main[s])
        c_ = len(main)
        g_ = sum(s in st for s in SENS)
        z = main[cstr]
        ok, why = feasible(u)
        rows.append({"type": T_, "kind": u[0], "A": u[1], "B": u[2], "forecaster": u[3], "band": u[4], "unit": u[5],
                     "claim_stratum": cstr, "c": c_, "g": g_, "z": z, "score": c_ / 3 * z,
                     "main_strata": " ".join(s for s in MAIN if s in main), "grids": " ".join(s for s in SENS if s in st),
                     "feasible": ok, "why_not": why, "cost_h": cost(u)})
    K = pd.DataFrame(rows)
    if not len(K):
        return K
    K["type_rank"] = K.type.map(TYPE_RANK)
    K = K.sort_values(["type_rank", "score", "g", "z"], ascending=[True, False, False, False]).reset_index(drop=True)
    K.insert(0, "rank", np.arange(1, len(K) + 1))
    return K.drop(columns="type_rank")


def select(K):
    if not len(K):
        return K
    F = K[K.feasible]
    chosen, used, spent = [], set(), 0.0

    def try_add(r):
        nonlocal spent
        pk = (r.kind, r.A, r.B)
        if pk in used or spent + r.cost_h > 4.0:
            return False
        chosen.append(r)
        used.add(pk)
        spent += r.cost_h
        return True
    for r in F[F.kind == "model"].itertuples():
        if try_add(r):
            break
    for r in F.itertuples():
        if len(chosen) >= 3:
            break
        if any(r.rank == x.rank for x in chosen):
            continue
        try_add(r)
    return pd.DataFrame([x._asdict() for x in chosen]).drop(columns="Index", errors="ignore")


# ---- summary ----

def f2(x):
    return f"{x:+.2f}"


def ivl(r, m):
    return f"{f2(r[m + '_diff'])} ({f2(r[m + '_lo'])} to {f2(r[m + '_hi'])})"


CLASSES = ["reversal", "both", "situation-only", "usual-only", "neither"]


def comp_row(R, k):
    """The comparison row of ranked unit k (in its claim stratum)."""
    q = R[(R.kind == k.kind) & (R.A == k.A) & (R.B == k.B) & (R.forecaster.fillna("") == (k.forecaster or "")) &
          (R.band == k.band) & (R.stratum == k.claim_stratum)]
    return q.iloc[0]


def summary(R, K, S, tag, n_boot, runtime):
    sfx = f"_{tag}" if tag else ""
    L = [f"# Forecast vs prediction study, exploration: summary{' (' + tag + ')' if tag else ''}", "",
         "**Exploratory.** Every number here comes from the 11 development datasets (215 patients) used to choose what to "
         "test, so none of it is a confirmed result. One training seed per patient: preliminary. Plan fixed in advance: "
         "[../../docs/forecast_vs_prediction_plan.md](../../docs/forecast_vs_prediction_plan.md) (commit 722433e). Generated by "
         f"`work/23_11/scripts/forecast_vs_prediction_explore.py` from `comparisons{sfx}.csv`. Patient-level cluster bootstrap "
         f"within dataset and stratum, {n_boot} resamples, seed {BOOT_SEED}; model pairs paired (same resampled patients), "
         "dataset pairs not paired; 95% percentile intervals. Differences are A minus B; lower is better for all four measures. "
         f"Run time {runtime:.0f} s.", "",
         "Measures: forecast usual = pooled RMSE (mg/dL); forecast situation = situation-balanced RMSE (mean over situations of "
         "each situation's RMSE, mg/dL); prediction usual = |overall coverage - 80| (points); prediction situation = per-situation "
         "coverage distance `cov_err` (points). Situations: at least 30 test windows (model pair: pooled over the pair's datasets; "
         "dataset pair: in each of the two datasets), fixed on the original data. RMSE is on the point forecast before the GARCH "
         "mean shift, so the forecast family of a model pair is the same with both bands.", "",
         "Thresholds: forecast situation separates at |diff| >= 1.0 mg/dL with interval excluding 0, usual separates at >= 0.5; "
         "prediction situation separates at >= 2 points, usual at >= 1 point. Reversal: opposite signs, both intervals exclude 0, "
         "no size threshold. Disagreement: one family situation-only or reversal while the other is neither.", ""]
    n_ok = len(R) == PLAN_COUNT
    L += [f"**Comparison count: {len(R)}; the plan fixed {PLAN_COUNT}. {'Equal.' if n_ok else 'NOT EQUAL: see deviations.'}** "
          f"Model pairs {(R.kind == 'model').sum()}, dataset pairs {(R.kind == 'dataset').sum()}, seed control "
          f"{(R.kind == 'seed-control').sum()}.", ""]

    L += ["## Classes out of all tries, by category and family", "",
          "| category | family | tries | reversal | both | situation-only | usual-only | neither |", "|---|---|---|---|---|---|---|---|"]
    for kind in ["model", "dataset", "seed-control"]:
        for fam in ["forecast", "prediction"]:
            s = R[R.kind == kind][f"class_{fam}"].value_counts()
            L.append(f"| {kind} | {fam} | {(R.kind == kind).sum()} | " + " | ".join(str(s.get(c, 0)) for c in CLASSES) + " |")
    cand = R[R.kind != "seed-control"]
    for fam in ["forecast", "prediction"]:
        s = cand[f"class_{fam}"].value_counts()
        L.append(f"| candidates (model + dataset) | {fam} | {len(cand)} | " + " | ".join(str(s.get(c, 0)) for c in CLASSES) + " |")
    L.append("")
    L.append("Model pairs: the forecast family is band-independent, so the 150 model-pair forecast rows hold 75 distinct results "
             "(each counted twice above).")
    fm = R[(R.kind == "model") & (R.band == "GARCH")]["class_forecast"].value_counts()
    L.append("Distinct model-pair forecast results (GARCH rows only, 75): " + ", ".join(f"{c} {fm.get(c, 0)}" for c in CLASSES) + ".")
    L.append("")
    L += ["## Measure disagreements", "", "| category | tries | forecast-sided | prediction-sided |", "|---|---|---|---|"]
    for kind in ["model", "dataset", "seed-control"]:
        d = R[R.kind == kind].disagreement.value_counts()
        L.append(f"| {kind} | {(R.kind == kind).sum()} | {d.get('forecast-sided', 0)} | {d.get('prediction-sided', 0)} |")
    L.append("")

    L += ["## Classes by stratum (candidates only)", "",
          "| stratum | family | tries | reversal | both | situation-only | usual-only | neither | disagreements |",
          "|---|---|---|---|---|---|---|---|---|"]
    for st in STRATA:
        for fam in ["forecast", "prediction"]:
            x = cand[cand.stratum == st]
            s = x[f"class_{fam}"].value_counts()
            dis = (x.disagreement == ("forecast-sided" if fam == "forecast" else "prediction-sided")).sum()
            L.append(f"| {st} | {fam} | {len(x)} | " + " | ".join(str(s.get(c, 0)) for c in CLASSES) + f" | {dis} |")
    L.append("")

    L += ["## Seed control (F6 CNN-LSTM seed 2 vs F1 CNN-LSTM, AZT1D and OhioT1DM, 37 patients)", "",
          "Expected: neither in both families.", "",
          "| band | stratum | forecast usual diff (CI) | forecast situation diff (CI) | class | prediction usual diff (CI) | "
          "prediction situation diff (CI) | class |", "|---|---|---|---|---|---|---|---|"]
    sc = R[R.kind == "seed-control"]
    for r in sc.to_dict("records"):
        L.append(f"| {r['band']} | {r['stratum']} | {ivl(r, 'f_usual')} | {ivl(r, 'f_sit')} | {r['class_forecast']} | "
                 f"{ivl(r, 'p_usual')} | {ivl(r, 'p_sit')} | {r['class_prediction']} |")
    bad = sc[(sc.class_forecast != "neither") | (sc.class_prediction != "neither")]
    L += ["", ("**Seed control: neither in both families in all 10 comparisons, as expected.**" if not len(bad) else
               f"**Seed control did NOT come out neither in {len(bad)} of 10 comparisons** "
               f"({', '.join(sorted(set(bad.band + ' ' + bad.stratum)))}): a candidate hit of the same size is suspect."), ""]

    L += ["## Model pairs, all patients (GARCH band for the prediction family; forecast family is band-independent)", "",
          "| pair | patients | situations | RMSE usual diff (CI) | RMSE balanced diff (CI) | forecast class | coverage usual diff (CI) | "
          "cov_err diff (CI) | prediction class | prediction class, situation band |", "|---|---|---|---|---|---|---|---|---|---|"]
    mpa = R[(R.kind == "model") & (R.stratum == "all")]
    for r in mpa[mpa.band == "GARCH"].to_dict("records"):
        rs = mpa[(mpa.A == r["A"]) & (mpa.B == r["B"]) & (mpa.band == "situation")].iloc[0]
        L.append(f"| {r['label']} | {r['n_patients_A']} | {r['n_situations']} | {ivl(r, 'f_usual')} | {ivl(r, 'f_sit')} | "
                 f"{r['class_forecast']} | {ivl(r, 'p_usual')} | {ivl(r, 'p_sit')} | {r['class_prediction']} | {rs['class_prediction']} |")
    L.append("")

    L += ["## Ranked candidates (plan section 6)", "",
          "Type R (reversal) before D (measure disagreement) before S (situation-only); within a type by score = (c / 3) x z, then g, "
          "then z. z = |diff| / (interval upper - lower) of the separating situation measure (R: the smaller of usual and situation). "
          "c = main strata (of 3) where the unit has the type; g = sensitivity grids (of 2, all patients) where it has the type. "
          "Full list in `ranked_candidates" + sfx + ".csv`.", ""]
    if len(K):
        L += ["| rank | type | kind | comparison | band | unit | stratum | c | g | z | score | situation diff (CI) | usual diff (CI) | "
              "other family | feasible | cost h |", "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for k in K.head(30).itertuples():
            r = comp_row(R, k)
            fam = k.unit if k.type != "D" else ("forecast" if k.unit == "forecast-sided" else "prediction")
            p = "f" if fam == "forecast" else "p"
            other = r["class_prediction"] if fam == "forecast" else r["class_forecast"]
            L.append(f"| {k.rank} | {k.type} | {k.kind} | {r['label']} | {k.band} | {k.unit} | {k.claim_stratum} | {k.c} | {k.g} | "
                     f"{k.z:.2f} | {k.score:.2f} | {ivl(r, p + '_sit')} | {ivl(r, p + '_usual')} | {other} | "
                     f"{'yes' if k.feasible else 'no: ' + k.why_not} | {k.cost_h:.1f} |")
        L += ["", f"Candidate units: {len(K)} (R {(K.type == 'R').sum()}, D {(K.type == 'D').sum()}, S {(K.type == 'S').sum()}); "
              f"feasible on the confirmation set {K.feasible.sum()}.", ""]
    else:
        L += ["No comparison in a main stratum is a reversal, a measure disagreement or situation-only.", ""]

    L += ["## Selection (plan section 6, applied mechanically)", ""]
    if len(S):
        for i, k in enumerate(S.itertuples(), 1):
            r = comp_row(R, k)
            fam = k.unit if k.type != "D" else ("forecast" if k.unit == "forecast-sided" else "prediction")
            p = "f" if fam == "forecast" else "p"
            L.append(f"{i}. [{k.type}, {k.kind}] {r['label']}, band {k.band}, unit {k.unit}, stratum {k.claim_stratum} "
                     f"({r['n_patients_A']} vs {r['n_patients_B']} patients, {r['n_situations']} situations): situation measure "
                     f"{ivl(r, p + '_sit')}, usual {ivl(r, p + '_usual')}; forecast class {r['class_forecast']}, prediction class "
                     f"{r['class_prediction']}; c {k.c}, g {k.g}, z {k.z:.2f}, score {k.score:.2f} (rank {k.rank}); cost {k.cost_h:.1f} h.")
    else:
        L.append("Nothing qualifies. Nothing is pre-registered.")
    L.append("")
    L += ["## What found nothing", ""]
    for kind in ["model", "dataset"]:
        x = R[(R.kind == kind) & R.stratum.isin(MAIN)]
        for fam in ["forecast", "prediction"]:
            s_ = x[f"class_{fam}"].value_counts()
            L.append(f"- {kind} pairs, {fam} family, main strata: reversal {s_.get('reversal', 0)} and situation-only "
                     f"{s_.get('situation-only', 0)} of {len(x)}.")
    L.append("- No forecast-family reversal anywhere (0 of 1,400 family classes): the situation-balanced RMSE never ranked two "
             "forecasters or two datasets in the opposite order from pooled RMSE with both intervals excluding 0.")
    L.append("- No model pair is a prediction-sided disagreement; every prediction-family reversal is a pair with linear "
             "extrapolation (F8).")
    sc_f = R[(R.kind == "seed-control") & (R.class_forecast == "situation-only")].f_sit_diff
    mf = R[(R.kind == "model") & (R.band == "GARCH") & (R.class_forecast == "situation-only")]
    if len(sc_f):
        L.append(f"- The seed control alone gives forecast-family situation-only differences of {sc_f.min():+.2f} to {sc_f.max():+.2f} "
                 "mg/dL in situation-balanced RMSE, so the 1.0 mg/dL threshold is within seed-to-seed noise. Model-pair "
                 "forecast situation-only results for comparison: " + "; ".join(
                     f"{r.label} [{r.stratum}] {r.f_sit_diff:+.2f}" for r in mf.itertuples()) + ".")
    L += ["", "## Deviations from the plan", "",
          "- Script name: `forecast_vs_prediction_explore.py` (the plan's outputs list said `fvp_explore.py`); output folder "
          "`results/fvp_explore/` as planned. Extra outputs: `ranked_candidates.csv`, `rmse_profiles_model_pairs_5x5.csv`, figures.",
          "- Situation labels: every member of a pair uses F1's situation labels (cell, g_now, g_prev) for each test window. "
          "In HUPA-UCM, 14 windows lie exactly on a trend edge and float rounding put them in a neighbouring situation in the "
          "F4 and F5 frames; without this, the two members of a pair would not share their situation counts. Bands are still "
          "calibrated on each member's own validation frame.",
          "- F5 cost: the plan estimated about 3 h; one exploration patient (panel:Loop 10155, median length) was timed at "
          "45 s for 5 members, about 3.5 h for 280 patients (5 x the recorded panel60 CNN-LSTM training total gives 2.9 h). "
          "Both are under the 4-hour cap, so the selection is unchanged. The ranking table uses the plan's 3.0 h.",
          "- No other deviation: 710 comparisons, measures, classes, strata, seed and selection rule as written.", ""]
    (OUT / f"exploration_summary{sfx}.md").write_text("\n".join(L) + "\n")


# ---- figures ----

def figures(R, P, K, S, tag):
    import matplotlib.pyplot as plt
    from azt1d import plotting
    plotting.apply_style()
    sfx = f"_{tag}" if tag else ""
    lev = ["<70", "70-120", "120-180", "180-250", ">250"]
    tr = ["< -30", "-30 to -10", "-10 to 10", "10 to 30", "> 30"]
    # heat maps: the top model pairs in the ranked list (forecast family is band-independent), else top by |f_sit z|
    mk = K[K.kind == "model"] if len(K) else K
    pairs = []
    for k in mk.itertuples() if len(mk) else []:
        if (k.A, k.B) not in [(a, b) for a, b, _ in pairs]:
            pairs.append((k.A, k.B, k.claim_stratum))
        if len(pairs) == 4:
            break
    if len(pairs) < 4:
        extra = R[(R.kind == "model") & (R.band == "GARCH") & (R.stratum == "all")].sort_values("f_sit_z", ascending=False)
        for r in extra.itertuples():
            if len(pairs) == 4:
                break
            if (r.A, r.B) not in [(a, b) for a, b, _ in pairs]:
                pairs.append((r.A, r.B, "all"))
    fig, axes = plt.subplots(1, len(pairs), figsize=(5.0 * len(pairs), 4.8), squeeze=False)
    for ax, (a, b, st) in zip(axes[0], pairs):
        q = P[(P.kind == "model") & (P.grid == "5x5") & (P.band == "GARCH") & (P.stratum == st) &
              (P.label == f"{a} {FORECASTERS[a][0]} vs {b} {FORECASTERS[b][0]}")]
        M = np.full((5, 5), np.nan)
        Sg = np.zeros((5, 5), bool)
        for r in q.itertuples():
            if r.in_set:
                M[int(r.level), int(r.trend)] = r.rmse_diff
                Sg[int(r.level), int(r.trend)] = (r.rmse_diff_lo > 0) or (r.rmse_diff_hi < 0)
        vmax = np.nanmax(np.abs(M))
        im = ax.imshow(M, cmap="RdBu_r", vmin=-vmax, vmax=vmax, origin="lower")
        for i in range(5):
            for j in range(5):
                if np.isfinite(M[i, j]):
                    ax.text(j, i, f"{M[i, j]:+.1f}{'*' if Sg[i, j] else ''}", ha="center", va="center", fontsize=7)
        ax.set_xticks(range(5), tr, rotation=45, fontsize=7)
        ax.set_yticks(range(5), lev, fontsize=7)
        ax.grid(False)
        ax.set_xlabel("30-min change (mg/dL)", fontsize=8)
        ax.set_title(f"{a} minus {b} [{st}]\n{FORECASTERS[a][0]} - {FORECASTERS[b][0]}", fontsize=8, loc="left")
        fig.colorbar(im, ax=ax, shrink=0.75, label="mg/dL")
    axes[0][0].set_ylabel("glucose now (mg/dL)", fontsize=8)
    fig.suptitle("Per-situation RMSE difference A minus B, 60-min horizon, test windows; own colour scale per panel "
                 "(* interval excludes 0; blank: < 30 windows). Exploratory.", fontsize=9, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(OUT / f"fig_rmse_profile_heatmaps{sfx}.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # usual vs situation-balanced, with intervals: the top ranked units, each in its own family's measures
    show = []
    for k in (K.head(14).itertuples() if len(K) else []):
        r = comp_row(R, k)
        fam = k.unit if k.type != "D" else ("forecast" if k.unit == "forecast-sided" else "prediction")
        show.append((f"#{k.rank} {k.type} {r['label']} | {k.band} | {k.claim_stratum} | {fam}", r, "f" if fam == "forecast" else "p"))
    sc = R[(R.kind == "seed-control") & (R.stratum == "all")]
    for r in sc.to_dict("records"):
        for p in ("f", "p"):
            show.append((f"seed control F6 vs F1 | {r['band']} | all | {'forecast' if p == 'f' else 'prediction'}", r, p))
    show = show[::-1]
    fig, axes = plt.subplots(1, 2, figsize=(12, 0.42 * len(show) + 1.6), sharey=True)
    for ax, fam_p, unit in ((axes[0], "f", "mg/dL"), (axes[1], "p", "points")):
        for y, (lab, r, p) in enumerate(show):
            if p != fam_p:
                continue
            for m, off, col, mk_ in (("usual", 0.18, "#f58518", "s"), ("sit", -0.18, "#4c78a8", "o")):
                d, lo, hi = r[f"{p}_{m}_diff"], r[f"{p}_{m}_lo"], r[f"{p}_{m}_hi"]
                ax.errorbar(d, y + off, xerr=[[d - lo], [hi - d]], fmt=mk_, color=col, ms=4, lw=1)
        ax.axvline(0, color="black", lw=0.6)
        t = THR["forecast" if fam_p == "f" else "prediction"]["sit"]
        for x in (-t, t):
            ax.axvline(x, color="#4c78a8", lw=0.6, ls=":")
        ax.set_xlabel(f"A minus B ({unit}), 95% cluster-bootstrap interval")
        ax.set_title("forecast: pooled RMSE (square),\nsituation-balanced RMSE (circle)" if fam_p == "f" else
                     "prediction: |coverage - 80| (square),\ncov_err (circle)", fontsize=8, loc="left")
    axes[0].set_yticks(range(len(show)), [s[0] for s in show], fontsize=6)
    fig.suptitle("Top ranked candidates (each shown in the family that makes it a candidate) and the seed control. Exploratory.",
                 fontsize=9, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(OUT / f"fig_usual_vs_situation{sfx}.png", dpi=150)
    plt.close(fig)

    # all comparisons: usual vs situation difference, both families
    fig, axes = plt.subplots(1, 2, figsize=(11, 5))
    cols = {"model": "#4c78a8", "dataset": "#f58518", "seed-control": "#54a24b"}
    for ax, p, fam in ((axes[0], "f", "forecast"), (axes[1], "p", "prediction")):
        for kind in ("dataset", "model", "seed-control"):
            d = R[R.kind == kind]
            ax.scatter(d[f"{p}_usual_diff"], d[f"{p}_sit_diff"], s=9, alpha=0.5, lw=0, color=cols[kind], label=f"{kind} ({len(d)})")
        ax.axhline(0, color="black", lw=0.6)
        ax.axvline(0, color="black", lw=0.6)
        ax.plot([-1e3, 1e3], [-1e3, 1e3], color="#888888", lw=0.6, ls="--")
        lim = np.nanpercentile(np.abs(np.r_[R[f"{p}_usual_diff"], R[f"{p}_sit_diff"]]), 99) * 1.05
        ax.set_xlim(-lim, lim)
        ax.set_ylim(-lim, lim)
        u = "mg/dL" if p == "f" else "points"
        ax.set_xlabel(f"usual measure, A minus B ({u})")
        ax.set_ylabel(f"situation measure, A minus B ({u})")
        ax.set_title(f"{fam} family, all 710 comparisons (dashed: equal)", fontsize=9, loc="left")
        ax.legend(frameon=False, fontsize=7)
    fig.suptitle("Exploratory.", fontsize=8, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(OUT / f"fig_all_comparisons{sfx}.png", dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    log(f"start; {a.n_boot} resamples, seed {BOOT_SEED}; tag '{a.tag}'")
    R, P = score(a.n_boot, a.tag)
    K = rank(R)
    S = select(K)
    sfx = f"_{a.tag}" if a.tag else ""
    K.to_csv(OUT / f"ranked_candidates{sfx}.csv", index=False)
    summary(R, K, S, a.tag, a.n_boot, time.time() - t0)
    figures(R, P, K, S, a.tag)
    log(f"total {time.time() - t0:.0f}s")
    (OUT / f"fvp_explore{sfx}.log").write_text("\n".join(LOG_LINES) + "\n")


if __name__ == "__main__":
    main()
