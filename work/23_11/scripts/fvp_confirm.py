"""Forecast vs prediction study, confirmation (brief 2, step 3): test H99, H100, H101 once, exactly as pre-registered
(work/HYPOTHESES.md, commit 8b6cae4; plan work/23_11/docs/forecast_vs_prediction_plan.md, commit 722433e).

Confirmation set: the 280 panel60 patients not in the original 153-patient panel (data/processed/metabonet_panel60
minus data/processed/metabonet_panel/metadata.csv; 7 studies, 40 each). Test windows, 60-minute horizon, situations
with at least 30 test windows re-derived on these patients, strata (thirds of time in range on each patient's
training portion, within study) recomputed on them, 80% bands calibrated on their validation windows, patient-level
cluster bootstrap within study, 1000 resamples, seed 29112027. One set of draws (all patients, then the thirds, as in
the exploration), shared by every forecaster and band; H99 / H101 (stage A) and H100 (stage D) regenerate the same
draws from the seed, and each claim is scored once.

Claims (A minus B, as in the exploration):
  H99   F4 pooled CNN-LSTM vs F8 linear extrapolation 30 min, GARCH, all patients, prediction family: reversal
  H100  F4 pooled CNN-LSTM vs F5 ensemble5 mean, GARCH, best third: forecast situation-only AND prediction neither
  H101  Loop vs DCLP3 (F1 per-patient CNN-LSTM), GARCH, best third: forecast situation-only AND prediction neither

Forecasters on this set (frames under data/processed/frames/, gitignored, regenerable):
  F1  panel60_<Src>_cnn_lstm_rep (existing)          F8  linear30 (existing, built on F1's windows)
  F4  pooled_panel: inference with checkpoints/pooled_panel_cnn_lstm/model.pt, as benchmark_explore.pooled_panel_frames
  F5  ensemble5: mean of panel60_<Src>_cnn_lstm_ens{1..5}_rep (fvp_confirm_train_ens.py), as round18_baselines.ensemble_frames
Every member of a model pair is matched to F1's test windows on (subject_id, issue_time) and uses F1's situation
labels (exploration convention). Measures, classes, thresholds and the situation set: reused from
forecast_vs_prediction_explore.py (counts_for, member_agg, measures, classify, disagreement).

Run (each step is a stage of fvp_confirm_pipeline.sh):
  python fvp_confirm.py pooled-frames
  python fvp_confirm.py score --claims H99,H101 ; python fvp_confirm.py verdicts --claims H99,H101
  python fvp_confirm.py ens-frames
  python fvp_confirm.py score --claims H100     ; python fvp_confirm.py verdicts --claims H99,H100,H101   (+ figures)
Smoke options: --smoke DIR --studies Loop,DCLP3 --patients 3 [--members-run panel60_{src}_cnn_lstm_rep]
  (outputs to DIR, frame caches under run names with suffix _smoke; delete after)
  python fvp_confirm.py figures --stand-in DIR  (draws the figures from exploration rows only, to check the layout)
Writes: work/23_11/results/fvp_confirm/ comparisons_<set>.csv, per_study_<set>.csv, profiles_<set>.csv, strata.csv,
        verdicts_h99_h101.md, verdicts.md, fig_confirm_*.png, fvp_confirm_<step>.log
"""
from __future__ import annotations

import argparse
import shutil
import sys
import time
import types
from pathlib import Path

ROOT = next(p for p in Path(__file__).resolve().parents if (p / "pyproject.toml").exists())
WEEK = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

from azt1d import reference as ref, uq_frames  # noqa: E402
from azt1d.glimmer import checkpoint as ckpt, uncertainty as unc  # noqa: E402
import benchmark_explore as be  # noqa: E402
import forecast_vs_prediction_explore as fx  # noqa: E402
from score_2x2x2 import ci, make_draws  # noqa: E402

torch.set_num_threads(2)

OUT = WEEK / "results" / "fvp_confirm"
EXPLORE = WEEK / "results" / "fvp_explore"
BOOT_SEED, N_BOOT = 29112027, 1000
STUDIES = ["Loop", "DCLP3", "DCLP5", "PEDAP", "Flair", "IOBP2", "ReplaceBG"]  # exploration order (plan 4c)
ORIG_META = ROOT / "data" / "processed" / "metabonet_panel" / "metadata.csv"
META60 = ROOT / "data" / "processed" / "metabonet_panel60" / "metadata.csv"
CK = ROOT / "data" / "processed" / "checkpoints"
LEVEL, MIN_N, TRAIN_SHARE = 0.8, 30, 0.64
NAMES = {"F1": "per-patient CNN-LSTM", "F4": "pooled CNN-LSTM", "F5": "ensemble5 mean", "F8": "linear extrapolation 30 min"}

CLAIMS = {
    "H99": {"kind": "model", "A": "F4", "B": "F8", "band": "GARCH", "stratum": "all", "expect": {"prediction": "reversal"},
            "explore": {"kind": "model", "A": "F4", "B": "F8", "band": "GARCH"},
            "statement": "With the GARCH band, the pooled CNN-LSTM (F4) and the 30-minute linear extrapolation forecaster (F8) "
                         "are ranked in opposite orders by the usual coverage distance |coverage - 80| and by the per-situation "
                         "coverage distance `cov_err`, both 95% intervals excluding 0 (class reversal), all patients, "
                         "25-situation grid.",
            "rule": "Supported if the confirmation class in the prediction family, GARCH band, all patients is reversal (the "
                    "exploration direction, F4 worse on |coverage - 80| and better on `cov_err`, is reported next to it); not "
                    "supported otherwise."},
    "H100": {"kind": "model", "A": "F4", "B": "F5", "band": "GARCH", "stratum": "tir_best",
             "expect": {"forecast": "situation-only", "prediction": "neither"},
             "explore": {"kind": "model", "A": "F4", "B": "F5", "band": "GARCH"},
             "statement": "In the best-controlled third of patients (top third of time in range), the pooled CNN-LSTM (F4) and "
                          "the 5-member deep ensemble mean (F5) are told apart by the situation-balanced RMSE but not by pooled "
                          "RMSE (forecast class situation-only), while the prediction family with the GARCH band does not tell "
                          "them apart (class neither).",
             "rule": "Supported if both families reproduce: forecast situation-only and prediction (GARCH) neither, best third; "
                     "not supported otherwise."},
    "H101": {"kind": "dataset", "A": "panel60:Loop", "B": "panel60:DCLP3", "forecaster": "F1", "band": "GARCH",
             "stratum": "tir_best", "expect": {"forecast": "situation-only", "prediction": "neither"},
             "explore": {"kind": "dataset", "A": "panel:Loop", "B": "panel:DCLP3", "forecaster": "F1", "band": "GARCH"},
             "statement": "For the per-patient CNN-LSTM (F1) with the GARCH band, in the best-controlled third of each study's "
                          "patients, Loop and DCLP3 differ in situation-balanced RMSE but not in pooled RMSE (forecast class "
                          "situation-only), while the prediction family does not tell them apart (class neither).",
             "rule": "Supported if both families reproduce: forecast situation-only and prediction neither, best third, Loop vs "
                     "DCLP3; not supported otherwise."},
}
STRATA = fx.STRATA  # all, tir_worst, tir_best (main); grid3x3, grid7x7 (secondary readouts)
SEED_CONTROL_TEXT = ("CNN-LSTM seed 2 vs CNN-LSTM (F6 vs F1, AZT1D and OhioT1DM, 37 patients; same architecture, other "
                     "training seed)")

LOG_LINES = []
CFG = types.SimpleNamespace(tag="", out=OUT, studies=STUDIES, patients=None, members_run="panel60_{src}_cnn_lstm_ens{k}_rep")


def log(msg):
    line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
    print(line, flush=True)
    LOG_LINES.append(line)


def dsets():
    return [f"panel60:{s}" for s in CFG.studies]


def src(name):
    return name.split(":", 1)[1]


def run_name(fid, name):
    if fid == "F1":
        return f"panel60_{src(name)}_cnn_lstm_rep"
    if fid == "F4":
        return "pooled_panel" + CFG.tag
    if fid == "F5":
        return "ensemble5" + CFG.tag
    if fid == "F8":
        return "linear30"
    raise ValueError(fid)


def new_patients():
    """dataset -> list of new patient ids (str), in the order of the study's parquet; --patients keeps the first N."""
    orig = set(pd.read_csv(ORIG_META).subject_id.astype(str))
    meta = pd.read_csv(META60)
    meta["subject_id"] = meta.subject_id.astype(str)
    out = {}
    for name in dsets():
        new = set(meta[meta.source == src(name)].subject_id) - orig
        f1 = uq_frames.frames(name, run_name("F1", name))[1]
        order = [s for s in dict.fromkeys(f1.subject_id.astype(str)) if s in new]
        assert set(order) == new, (name, len(order), len(new))
        out[name] = order[: CFG.patients] if CFG.patients else order
    return out


ALLOWED = {}


def frames_allowed(name, run):
    """Cached frames of (name, run), restricted to the confirmation patients (before any band calibration)."""
    path = uq_frames.cache_path(name, run)
    assert path.exists(), f"missing frames {path}"
    v, t = uq_frames.frames(name, run)
    keep = set(ALLOWED[name])
    v, t = v[v.subject_id.astype(str).isin(keep)], t[t.subject_id.astype(str).isin(keep)]
    return v.reset_index(drop=True), t.reset_index(drop=True)


# the exploration's counts_for, unchanged, reading confirmation frames and run names
fx.run_name = run_name
fx.uq_frames = types.SimpleNamespace(frames=frames_allowed)


# ---- frames ----

def pooled_frames():
    new = new_patients()
    for name in dsets():
        out = uq_frames.cache_path(name, run_name("F4", name))
        if out.exists():
            log(f"pooled frames {src(name)}: exist, skipped")
            continue
        ts = time.time()
        df = uq_frames.load_dataset(name)
        df["subject_id"] = df.subject_id.astype(str)
        df = df[df.subject_id.isin(new[name])]
        tmp_name = f"{name}_fvpbuild"  # be.pooled_panel_frames writes cache_path(name, "pooled_panel"); build under a temp name
        be.pooled_panel_frames(tmp_name, df)
        shutil.move(uq_frames.cache_path(tmp_name, "pooled_panel"), out)
        log(f"pooled frames {src(name)}: {df.subject_id.nunique()} patients -> {out.name} ({time.time() - ts:.0f}s)")
        del df


def ens_frames():
    """As round18_baselines.ensemble_frames: forecast = mean of the 5 members, plus ens_sd; GARCH on the mean's
    validation residuals (uq_frames.subject_frames)."""
    new = new_patients()
    for name in dsets():
        out = uq_frames.cache_path(name, run_name("F5", name))
        if out.exists():
            log(f"ensemble frames {src(name)}: exist, skipped")
            continue
        ts = time.time()
        df = uq_frames.load_dataset(name)
        df["subject_id"] = df.subject_id.astype(str)
        parts = []
        for sid in new[name]:
            dfs = df[df.subject_id == sid].reset_index(drop=True)
            runs = [CFG.members_run.format(src=src(name), k=k) for k in range(1, 6)]
            res = [ckpt.load_result(CK / r, sid) for r in runs]
            if any(r is None for r in res):
                raise RuntimeError(f"{name} {sid}: missing member checkpoint(s) {[r for r, x in zip(runs, res) if x is None]}")
            members = [unc.forecast_frames(r, dfs) for r in res]
            fr, sds = [], []
            for j in range(2):
                P = np.stack([m[j].pred for m in members])
                base = members[0][j]
                for m in members[1:]:
                    assert np.array_equal(m[j].issue_time, base.issue_time)
                mean = P.mean(0)
                fr.append(unc.Frame(actual=base.actual, pred=mean, resid=base.actual - mean, X=None,
                                    issue_time=base.issue_time, target_time=base.target_time))
                sds.append(pd.DataFrame({"issue_time": pd.to_datetime(base.issue_time), "ens_sd": P.std(0)}))
            v, t = uq_frames.subject_frames(dfs, None, forecasts=tuple(fr))
            parts += [v.merge(sds[0], on="issue_time", how="left"), t.merge(sds[1], on="issue_time", how="left")]
        f = pd.concat(parts, ignore_index=True)
        f["subject_id"] = f.subject_id.astype(str)
        f.to_parquet(out, index=False)
        log(f"ensemble frames {src(name)}: {len(new[name])} patients -> {out.name} ({time.time() - ts:.0f}s)")
        del df


# ---- strata ----

def strata_table(new):
    """Time in range on each patient's training portion (first 64% of rows), thirds within study by rank(first),
    labels low / mid / high (as benchmark_explore.strata_table)."""
    rows = []
    for name in dsets():
        df = uq_frames.load_dataset(name)
        df["subject_id"] = df.subject_id.astype(str)
        keep = set(new[name])
        for sid, d in df.groupby("subject_id", sort=False):
            if sid not in keep:
                continue
            g = d[ref.CGM].to_numpy(float)[: int(len(d) * TRAIN_SHARE)]
            g = g[np.isfinite(g)]
            rows.append({"dataset": name, "subject_id": sid, "n_train_rows": len(g),
                         "tir": 100 * float(((g >= 70) & (g <= 180)).mean())})
        del df
    T = pd.DataFrame(rows)
    third = lambda s: pd.qcut(s.rank(method="first"), 3, labels=["low", "mid", "high"]).astype(str)  # noqa: E731
    T["group_tir"] = T.groupby("dataset").tir.transform(third)
    T["group_all"] = "all"
    return T


# ---- scoring ----

def compare(c, SA, SB, paired):
    """One comparison row from two members' aggregated arrays (exploration logic, plan sections 2 and 3)."""
    sset = SA["N"][0] >= MIN_N if paired else (SA["N"][0] >= MIN_N) & (SB["N"][0] >= MIN_N)
    if paired:
        assert np.array_equal(SA["N"][0], SB["N"][0])
    mask = sset[None, :] & (SA["N"] > 0) & (SB["N"] > 0)
    a, b = fx.measures(SA, mask), fx.measures(SB, mask)
    r = {"n_situations": int(sset.sum()), "n_windows_A": int(SA["n"][0]), "n_windows_B": int(SB["n"][0])}
    for m in ("f_usual", "f_sit", "p_usual", "p_sit", "coverage", "width"):
        dd = a[m] - b[m]
        lo, hi = ci(dd[1:])
        r.update({f"{m}_A": a[m][0], f"{m}_B": b[m][0], f"{m}_diff": dd[0], f"{m}_lo": lo, f"{m}_hi": hi})
        for x, s_ in ((a, "A"), (b, "B")):
            lo_, hi_ = ci(x[m][1:])
            r.update({f"{m}_{s_}_lo": lo_, f"{m}_{s_}_hi": hi_})
    r["class_forecast"] = fx.classify("forecast", r["f_usual_diff"], r["f_usual_lo"], r["f_usual_hi"],
                                      r["f_sit_diff"], r["f_sit_lo"], r["f_sit_hi"])
    r["class_prediction"] = fx.classify("prediction", r["p_usual_diff"], r["p_usual_lo"], r["p_usual_hi"],
                                        r["p_sit_diff"], r["p_sit_lo"], r["p_sit_hi"])
    r["disagreement"] = fx.disagreement(r["class_forecast"], r["class_prediction"])
    dc = a["rmse_c"] - b["rmse_c"]
    prof = []
    for k in range(SA["N"].shape[1]):
        lo, hi = ci(dc[1:, k])
        prof.append({"cell": k, "in_set": bool(sset[k]), "n_A": int(SA["N"][0, k]), "n_B": int(SB["N"][0, k]),
                     "rmse_A": a["rmse_c"][0, k], "rmse_B": b["rmse_c"][0, k], "rmse_diff": dc[0, k],
                     "rmse_diff_lo": lo, "rmse_diff_hi": hi, "coverage_A": a["cov_c"][0, k], "coverage_B": b["cov_c"][0, k]})
    return r, prof


def score(claims, set_name):
    t0 = time.time()
    new = new_patients()
    ALLOWED.update(new)
    log(f"confirmation patients: { {src(k): len(v) for k, v in new.items()} } (total {sum(map(len, new.values()))})")
    T = strata_table(new)
    T.to_csv(CFG.out / "strata.csv", index=False)
    sids = {d: T[T.dataset == d].subject_id.tolist() for d in dsets()}
    log(f"strata: {len(T)} patients; worst third {(T.group_tir == 'low').sum()}, best third {(T.group_tir == 'high').sum()}")

    ref_k, ref_s = {}, {}
    for d in dsets():
        t1 = frames_allowed(d, run_name("F1", d))[1]
        ref_k[d], ref_s[d] = fx.keys(t1), t1[["cell", "g_now", "g_prev"]].reset_index(drop=True)
    need = set()
    for h in claims:
        c = CLAIMS[h]
        if c["kind"] == "model":
            need |= {(c["A"], d) for d in dsets()} | {(c["B"], d) for d in dsets()}
        else:
            need |= {(c["forecaster"], d) for d in (c["A"], c["B"]) if d in dsets()}
    C, match = {}, []
    for fid, d in sorted(need):
        ts = time.time()
        C[(fid, d)], dropped, missing, relab = fx.counts_for(fid, d, sids[d], ref_k[d], ref_s[d])
        match.append({"forecaster": fid, "dataset": d, "run": run_name(fid, d), "test_windows_dropped": dropped,
                      "f1_windows_missing": missing, "labels_from_f1_differed": relab})
        log(f"bands {fid} {src(d)} ({run_name(fid, d)}): test windows dropped by the match {dropped}, F1 windows missing "
            f"{missing}, situation labels taken from F1 that differed {relab} ({time.time() - ts:.0f}s)")
    pd.DataFrame(match).to_csv(CFG.out / f"window_match_{set_name}.csv", index=False)

    rng = np.random.default_rng(BOOT_SEED)  # same order as the exploration: all patients, then the thirds
    draws = {("all", "all"): make_draws(T, "all", ["all"], N_BOOT, rng)["all"]}
    dr = make_draws(T, "tir", ["low", "high"], N_BOOT, rng)
    draws[("tir", "low")], draws[("tir", "high")] = dr["low"], dr["high"]

    rows, per, prof = [], [], []
    for h in claims:
        c = CLAIMS[h]
        for stratum, (col, g, grid) in STRATA.items():
            dw = draws[(col, g)]
            scopes = [("all studies", dsets())]
            if c["kind"] == "model" and stratum == c["stratum"]:
                scopes += [(src(d), [d]) for d in dsets()]
            for scope, ds in scopes:
                if c["kind"] == "dataset":
                    if not (c["A"] in ds and c["B"] in ds):
                        continue
                    SA = fx.member_agg(C, c["forecaster"], [c["A"]], dw, c["band"], grid)
                    SB = fx.member_agg(C, c["forecaster"], [c["B"]], dw, c["band"], grid)
                    nA = int(((T.dataset == c["A"]) & (T[f"group_{col}"] == g)).sum())
                    nB = int(((T.dataset == c["B"]) & (T[f"group_{col}"] == g)).sum())
                    paired = False
                else:
                    SA = fx.member_agg(C, c["A"], ds, dw, c["band"], grid)
                    SB = fx.member_agg(C, c["B"], ds, dw, c["band"], grid)
                    nA = nB = int((T.dataset.isin(ds) & (T[f"group_{col}"] == g)).sum())
                    paired = True
                r, pr = compare(c, SA, SB, paired)
                base = {"hypothesis": h, "scope": scope, "kind": c["kind"], "A": c["A"], "B": c["B"],
                        "forecaster": c.get("forecaster", ""), "band": c["band"], "stratum": stratum, "grid": grid,
                        "is_verdict_row": scope == "all studies" and stratum == c["stratum"],
                        "n_patients_A": nA, "n_patients_B": nB}
                (rows if scope == "all studies" else per).append({**base, **r})
                if scope == "all studies":
                    for p in pr:
                        q = {"hypothesis": h, "stratum": stratum, "grid": grid, **p}
                        if grid == "5x5":
                            q["level"], q["trend"] = p["cell"] // 5, p["cell"] % 5
                        prof.append(q)
    R, PS, P = pd.DataFrame(rows), pd.DataFrame(per), pd.DataFrame(prof)
    for X in (R, PS):
        if len(X):
            X.insert(0, "run_tag", "confirm" + CFG.tag)
    R.to_csv(CFG.out / f"comparisons_{set_name}.csv", index=False)
    PS.to_csv(CFG.out / f"per_study_{set_name}.csv", index=False)
    P.to_csv(CFG.out / f"profiles_{set_name}.csv", index=False)
    log(f"{len(R)} comparison rows ({R.is_verdict_row.sum()} verdict rows), {len(PS)} per-study rows; {N_BOOT} resamples, "
        f"seed {BOOT_SEED} ({time.time() - t0:.0f}s)")


# ---- verdicts ----

def f2(x):
    return f"{x:+.2f}"


def ivl(r, m):
    return f"{f2(r[m + '_diff'])} ({f2(r[m + '_lo'])} to {f2(r[m + '_hi'])})"


def val(r, m, s_):
    return f"{r[f'{m}_{s_}']:.2f}"


MEAS = [("f_usual", "forecast, usual: pooled RMSE (mg/dL)"), ("f_sit", "forecast, situation-balanced RMSE (mg/dL)"),
        ("p_usual", "prediction, usual: |coverage - 80| (points)"), ("p_sit", "prediction, situation: `cov_err` (points)")]


def explore_rows():
    E = pd.read_csv(EXPLORE / "comparisons.csv")
    E["forecaster"] = E.forecaster.fillna("")
    out = {}
    for h, c in CLAIMS.items():
        e = c["explore"]
        q = E[(E.kind == e["kind"]) & (E.A == e["A"]) & (E.B == e["B"]) & (E.band == e["band"]) &
              (E.forecaster == e.get("forecaster", ""))]
        out[h] = q.set_index("stratum")
    sc = E[(E.kind == "seed-control") & (E.band == "GARCH")].set_index("stratum")
    return out, sc


def verdict_of(h, r):
    c = CLAIMS[h]
    got = {fam: r[f"class_{fam}"] for fam in c["expect"]}
    return ("supported" if all(got[f] == c["expect"][f] for f in got) else "not supported"), got


def load_conf(claims):
    parts, per, prof = [], [], []
    for set_name in ("h99_h101", "h100"):
        p = CFG.out / f"comparisons_{set_name}.csv"
        if p.exists():
            parts.append(pd.read_csv(p))
            per.append(pd.read_csv(CFG.out / f"per_study_{set_name}.csv"))
            prof.append(pd.read_csv(CFG.out / f"profiles_{set_name}.csv"))
    R = pd.concat(parts, ignore_index=True)
    PS = pd.concat([x for x in per if len(x)], ignore_index=True) if any(len(x) for x in per) else pd.DataFrame()
    P = pd.concat(prof, ignore_index=True)
    missing = [h for h in claims if h not in set(R.hypothesis)]
    assert not missing, f"not scored yet: {missing}"
    return R, PS, P


def write_verdicts(claims, out_md):
    R, PS, P = load_conf(claims)
    E, SC = explore_rows()
    sc_all = SC[["f_sit_diff", "f_sit_lo", "f_sit_hi", "class_forecast"]]
    sc_max = float(sc_all.f_sit_diff.abs().max())
    sc_min = float(sc_all.f_sit_diff.abs().min())
    E_all = pd.read_csv(EXPLORE / "comparisons.csv")
    n_sc_sit = int(((E_all.kind == "seed-control") & (E_all.class_forecast == "situation-only")).sum())
    T = pd.read_csv(CFG.out / "strata.csv")
    L = ["# Forecast vs prediction study, confirmation: verdicts" + (" for " + ", ".join(claims)), "",
         f"Each claim tested once, exactly as pre-registered in `work/HYPOTHESES.md` (commit 8b6cae4; plan "
         f"[../../docs/forecast_vs_prediction_plan.md](../../docs/forecast_vs_prediction_plan.md), commit 722433e). "
         f"Confirmation set: the {len(T)} new panel60 patients (data/processed/metabonet_panel60 minus the 153 of "
         f"data/processed/metabonet_panel/metadata.csv; {T.dataset.nunique()} studies: "
         + ", ".join(f"{src(d)} {n}" for d, n in T.groupby('dataset', sort=False).size().items()) +
         f"). Test windows, 60-minute horizon, 25-situation grid, situations with at least {MIN_N} test windows re-derived on "
         f"this set, thirds of time in range recomputed on each patient's training portion within study, 80% bands "
         f"calibrated on these patients' validation windows. Patient-level cluster bootstrap within study, {N_BOOT} resamples, "
         f"seed {BOOT_SEED}, 95% percentile intervals; model pairs paired, the dataset pair not paired. Differences are A "
         "minus B; lower is better for all four measures. Generated by `work/23_11/scripts/fvp_confirm.py` from the "
         "`comparisons_*.csv` files here. **One training seed per patient (and per ensemble member): preliminary.**", "",
         "Exploration numbers are from the 11 development datasets (215 patients, seed 29112026), the data used to choose "
         "these claims; they are not evidence.", ""]
    L += ["## Summary", "", "| claim | comparison | stratum | patients (A / B) | pre-registered class | confirmation class | verdict |",
          "|---|---|---|---|---|---|---|"]
    vrows = {}
    for h in claims:
        r = R[(R.hypothesis == h) & R.is_verdict_row].iloc[0]
        vrows[h] = r
        v, got = verdict_of(h, r)
        exp = "; ".join(f"{f} {c}" for f, c in CLAIMS[h]["expect"].items())
        L.append(f"| {h} | {label(h)} | {r.stratum} | {r.n_patients_A} / {r.n_patients_B} | {exp} | "
                 + "; ".join(f"{f} {c}" for f, c in got.items()) + f" | **{v}** |")
    L.append("")
    for h in claims:
        c, r, e = CLAIMS[h], vrows[h], E[h]
        er = e.loc[c["stratum"]]
        v, got = verdict_of(h, r)
        L += [f"## {h}: {label(h)}", "", f"Claim: {c['statement']}", "", f"Pre-registered rule (quoted): \"{c['rule']}\"", "",
              f"Band {c['band']}, stratum {c['stratum']} ({'all patients' if c['stratum'] == 'all' else 'top third of time in range within each study'}), "
              f"{r.n_patients_A} vs {r.n_patients_B} patients, {r.n_situations} situations (exploration {er.n_situations}), "
              f"{r.n_windows_A:,} vs {r.n_windows_B:,} test windows.", "",
              "| measure | exploration A minus B (95% CI) | confirmation A minus B (95% CI) | confirmation A | confirmation B |",
              "|---|---|---|---|---|"]
        for m, lab in MEAS:
            L.append(f"| {lab} | {ivl(er, m)} | {ivl(r, m)} | {val(r, m, 'A')} | {val(r, m, 'B')} |")
        L.append(f"| context: overall coverage (%) | {ivl(er, 'coverage')} | {ivl(r, 'coverage')} | {val(r, 'coverage', 'A')} | "
                 f"{val(r, 'coverage', 'B')} |")
        L.append(f"| context: mean band width (mg/dL) | {ivl(er, 'width')} | {ivl(r, 'width')} | {val(r, 'width', 'A')} | "
                 f"{val(r, 'width', 'B')} |")
        L += ["", f"Classes: exploration forecast {er.class_forecast}, prediction {er.class_prediction}; confirmation forecast "
              f"**{r.class_forecast}**, prediction **{r.class_prediction}** (disagreement flag: {r.disagreement if isinstance(r.disagreement, str) and r.disagreement else 'none'}).", "",
              f"**Verdict by the rule: {v.upper()}.** Required " + "; ".join(f"{f} {x}" for f, x in c["expect"].items())
              + ", got " + "; ".join(f"{f} {x}" for f, x in got.items()) + "."]
        if h == "H99":
            same_dir = (r.p_usual_diff > 0) and (r.p_sit_diff < 0)
            L += ["", f"Direction: exploration F4 worse on |coverage - 80| ({f2(er.p_usual_diff)}) and better on `cov_err` "
                  f"({f2(er.p_sit_diff)}); confirmation {f2(r.p_usual_diff)} and {f2(r.p_sit_diff)}, "
                  f"{'the same direction' if same_dir else 'not the exploration direction'} (the rule does not depend on it)."]
        # seed control context, forecast family
        scr = SC.loc[c["stratum"]]
        fs = abs(r.f_sit_diff)
        lo_abs = min(abs(r.f_sit_lo), abs(r.f_sit_hi)) if (r.f_sit_lo > 0 or r.f_sit_hi < 0) else 0.0
        L += ["", "Context, not part of the verdict (forecast family vs the exploration's seed control, " + SEED_CONTROL_TEXT + "): "
              f"the seed control alone gave situation-balanced RMSE differences of {sc_min:+.2f} to {sc_max:+.2f} mg/dL over its 5 "
              f"strata, forecast class situation-only in {n_sc_sit} of 10 comparisons; in this claim's stratum ({c['stratum']}) "
              f"{ivl(scr, 'f_sit')}, class {scr.class_forecast}. The confirmed situation-balanced RMSE difference here is "
              f"{ivl(r, 'f_sit')} (forecast class {r.class_forecast}). Its size {fs:.2f} "
              f"{'exceeds' if fs > sc_max else 'does not exceed'} the largest seed-control size ({sc_max:.2f}). It "
              f"{'exceeds' if fs > abs(scr.f_sit_diff) else 'does not exceed'} the same-stratum seed-control size "
              f"({abs(scr.f_sit_diff):.2f}). The end of its interval nearest 0 is {lo_abs:.2f} (0 if the interval includes 0), "
              f"{'above' if lo_abs > sc_max else 'not above'} {sc_max:.2f}."]
        if h == "H99":
            L += ["", "Caveats (stated at pre-registration): linear extrapolation (F8) is far worse in RMSE (confirmation pooled RMSE "
                  f"{ivl(r, 'f_usual')} mg/dL, F4 {r.f_usual_A:.1f} vs F8 {r.f_usual_B:.1f}), so this says how GARCH bands on a "
                  "poor forecaster spread their errors across situations, not that the two measures disagree on comparable "
                  "forecasters. The pooled model (F4) never saw these 280 patients (it was trained on the original panel "
                  "patients' training windows), whereas in the exploration it was in-patient on the 8 panel studies."]
        if h == "H100":
            L += ["", "Caveats: the exploration hit came from AZT1D and HUPA-UCM (16 patients) and held in 1 of 3 main strata; F5 "
                  "here is a new ensemble trained on these patients (one seed per patient and member); F4 is out-of-patient in "
                  "both sets."]
        if h == "H101":
            L += ["", "Caveats: about 13 patients per study in the best third, so intervals are wide; the studies differ in "
                  "devices, populations and protocols, so this says where they differ, not why."]
        # secondary readouts
        L += ["", "Secondary readouts (not part of the verdict): the same comparison in every stratum of the plan.", "",
              "| stratum | patients A / B | situations | pooled RMSE | balanced RMSE | forecast class | |coverage - 80| | `cov_err` | "
              "prediction class | exploration classes (forecast / prediction) |", "|---|---|---|---|---|---|---|---|---|---|"]
        for st in STRATA:
            q = R[(R.hypothesis == h) & (R.stratum == st)].iloc[0]
            ex = e.loc[st]
            L.append(f"| {st}{' (verdict)' if st == c['stratum'] else ''} | {q.n_patients_A} / {q.n_patients_B} | {q.n_situations} | "
                     f"{ivl(q, 'f_usual')} | {ivl(q, 'f_sit')} | {q.class_forecast} | {ivl(q, 'p_usual')} | {ivl(q, 'p_sit')} | "
                     f"{q.class_prediction} | {ex.class_forecast} / {ex.class_prediction} |")
        # per-study breakdown
        L += ["", f"Per-study breakdown, stratum {c['stratum']} (context; each study alone, own situation set):", ""]
        if c["kind"] == "model":
            L += ["| study | patients | situations | pooled RMSE | balanced RMSE | forecast class | |coverage - 80| | `cov_err` | "
                  "prediction class |", "|---|---|---|---|---|---|---|---|---|"]
            for q in PS[PS.hypothesis == h].itertuples():
                q = q._asdict()
                L.append(f"| {q['scope']} | {q['n_patients_A']} | {q['n_situations']} | {ivl(q, 'f_usual')} | {ivl(q, 'f_sit')} | "
                         f"{q['class_forecast']} | {ivl(q, 'p_usual')} | {ivl(q, 'p_sit')} | {q['class_prediction']} |")
        else:
            L += ["| study | patients | pooled RMSE (CI) | balanced RMSE (CI) | |coverage - 80| (CI) | `cov_err` (CI) |",
                  "|---|---|---|---|---|---|"]
            for s_, n_ in (("A", r.n_patients_A), ("B", r.n_patients_B)):
                L.append(f"| {src(r[s_])} | {n_} | " + " | ".join(
                    f"{r[f'{m}_{s_}']:.2f} ({r[f'{m}_{s_}_lo']:.2f} to {r[f'{m}_{s_}_hi']:.2f})" for m, _ in MEAS) + " |")
            L.append("")
            L.append("The balanced RMSE of both studies uses the shared situation set (situations with at least 30 test "
                     "windows in each study's best third).")
        L.append("")
    wm = sorted(CFG.out.glob("window_match_*.csv"))
    if wm:
        W = pd.concat([pd.read_csv(p) for p in wm]).drop_duplicates()
        L += ["## Window matching", "", "Every member is matched to F1's test windows on (subject_id, issue_time) and takes F1's "
              "situation labels (exploration convention). Totals over the 7 studies:", "",
              "| forecaster | test windows dropped by the match | F1 windows missing | labels taken from F1 that differed |",
              "|---|---|---|---|"]
        for fid, g in W.groupby("forecaster"):
            L.append(f"| {fid} {NAMES[fid]} | {g.test_windows_dropped.sum()} | {g.f1_windows_missing.sum()} | "
                     f"{g.labels_from_f1_differed.sum()} |")
        L.append("")
    L += ["Nothing was re-run or re-selected after the confirmation was seen.", ""]
    (CFG.out / out_md).write_text("\n".join(L) + "\n")
    log(f"wrote {out_md}")


def label(h):
    c = CLAIMS[h]
    if c["kind"] == "dataset":
        return f"{src(c['A'])} vs {src(c['B'])} ({c['forecaster']} {NAMES[c['forecaster']]})"
    return f"{c['A']} {NAMES[c['A']]} vs {c['B']} {NAMES[c['B']]}"


# ---- figures ----

LEV = ["<70", "70-120", "120-180", "180-250", ">250"]
TRD = ["< -30", "-30 to -10", "-10 to 10", "10 to 30", "> 30"]


def explore_profile(h):
    c = CLAIMS[h]
    P = pd.read_csv(EXPLORE / "profiles.csv")
    lab = (f"{fx.LABEL[c['explore']['A']]} vs {fx.LABEL[c['explore']['B']]} ({c['forecaster']} {fx.FORECASTERS[c['forecaster']][0]})"
           if c["kind"] == "dataset" else
           f"{c['A']} {fx.FORECASTERS[c['A']][0]} vs {c['B']} {fx.FORECASTERS[c['B']][0]}")
    return P[(P.label == lab) & (P.band == c["band"]) & (P.stratum == c["stratum"]) & (P.grid == "5x5")]


def figures(conf_rows, conf_prof, out_dir, note):
    import matplotlib.pyplot as plt
    from azt1d import plotting
    plotting.apply_style()
    E, SC = explore_rows()
    hs = [h for h in ("H100", "H101") if h in conf_rows]
    if hs:
        fig, axes = plt.subplots(len(hs), 2, figsize=(10, 4.6 * len(hs)), squeeze=False)
        for i, h in enumerate(hs):
            for j, (src_lab, q) in enumerate((("exploration", explore_profile(h)),
                                              ("confirmation", conf_prof[(conf_prof.hypothesis == h) & (conf_prof.grid == "5x5") &
                                                                         (conf_prof.stratum == CLAIMS[h]["stratum"])]))):
                ax = axes[i][j]
                M, S = np.full((5, 5), np.nan), np.zeros((5, 5), bool)
                for r in q.itertuples():
                    if r.in_set:
                        M[int(r.level), int(r.trend)] = r.rmse_diff
                        lo, hi = getattr(r, "rmse_diff_lo", np.nan), getattr(r, "rmse_diff_hi", np.nan)
                        S[int(r.level), int(r.trend)] = bool((lo > 0) or (hi < 0))
                vmax = np.nanmax(np.abs(M)) if np.isfinite(M).any() else 1.0
                im = ax.imshow(M, cmap="RdBu_r", vmin=-vmax, vmax=vmax, origin="lower")
                for a_ in range(5):
                    for b_ in range(5):
                        if np.isfinite(M[a_, b_]):
                            ax.text(b_, a_, f"{M[a_, b_]:+.1f}{'*' if S[a_, b_] else ''}", ha="center", va="center", fontsize=7)
                ax.set_xticks(range(5), TRD, rotation=45, fontsize=7)
                ax.set_yticks(range(5), LEV, fontsize=7)
                ax.grid(False)
                ax.set_xlabel("30-min change (mg/dL)", fontsize=8)
                ax.set_ylabel("glucose now (mg/dL)", fontsize=8)
                c = CLAIMS[h]
                n_ = E[h].loc[c["stratum"]] if j == 0 else conf_rows[h]
                ax.set_title(f"{h} {src_lab}: {label(h)}\nA minus B, {c['stratum']}, {int(n_['n_patients_A'])} vs "
                             f"{int(n_['n_patients_B'])} patients", fontsize=8, loc="left")
                fig.colorbar(im, ax=ax, shrink=0.75, label="RMSE difference (mg/dL)")
        fig.suptitle("Per-situation RMSE difference A minus B, 60-min horizon, test windows; own colour scale per panel "
                     f"(* 95% interval excludes 0; blank: < 30 windows). {note}", fontsize=8, x=0.01, ha="left")
        fig.tight_layout(rect=(0, 0, 1, 0.96))
        fig.savefig(out_dir / "fig_confirm_rmse_heatmaps.png", dpi=150, bbox_inches="tight")
        plt.close(fig)

    # usual vs situation-balanced with intervals, both families, exploration vs confirmation
    show = []
    for h in [h for h in ("H99", "H100", "H101") if h in conf_rows]:
        c = CLAIMS[h]
        show.append((f"{h} exploration [{c['stratum']}]", E[h].loc[c["stratum"]], "#9aa5b1"))
        show.append((f"{h} confirmation [{c['stratum']}]", conf_rows[h], "#2f6db3"))
    for st in sorted({CLAIMS[h]["stratum"] for h in conf_rows}):
        show.append((f"seed control F6 vs F1, exploration [{st}]", SC.loc[st], "#54a24b"))
    show = show[::-1]
    fig, axes = plt.subplots(1, 2, figsize=(12, 0.5 * len(show) + 1.8), sharey=True)
    for ax, p, unit, fam in ((axes[0], "f", "mg/dL", "forecast"), (axes[1], "p", "points", "prediction")):
        # H99's forecast family (linear extrapolation, about 23 mg/dL worse) would squash the other rows: rows outside
        # the axis limit are drawn as an arrow at the edge with their numbers written next to it
        inner = [r[f"{p}_{m}_{e}"] for lab, r, _ in show if not (p == "f" and lab.startswith("H99"))
                 for m in ("usual", "sit") for e in ("lo", "hi")]
        lim = 1.1 * max(np.nanmax(np.abs(inner)), fx.THR[fam]["sit"] * 1.5)
        for y, (lab, r, col) in enumerate(show):
            for m, off, mk_ in (("usual", 0.17, "s"), ("sit", -0.17, "o")):
                d, lo, hi = r[f"{p}_{m}_diff"], r[f"{p}_{m}_lo"], r[f"{p}_{m}_hi"]
                if abs(d) > lim:
                    x = np.sign(d) * lim * 0.97
                    ax.plot(x, y + off, marker="<" if d < 0 else ">", color=col, ms=6)
                    ax.text(x + (lim * 0.05 if d < 0 else -lim * 0.05), y + off, f"{'pooled' if m == 'usual' else 'balanced'} "
                            f"{d:+.1f} ({lo:+.1f} to {hi:+.1f}), off scale", fontsize=6, va="center",
                            ha="left" if d < 0 else "right", color=col)
                    continue
                ax.errorbar(d, y + off, xerr=[[d - lo], [hi - d]], fmt=mk_, color=col, ms=4, lw=1.2, capsize=2,
                            mfc=col if m == "sit" else "white")
        ax.set_xlim(-lim, lim)
        ax.axvline(0, color="black", lw=0.6)
        t = fx.THR[fam]
        for x in (-t["sit"], t["sit"]):
            ax.axvline(x, color="#4c78a8", lw=0.6, ls=":")
        ax.set_xlabel(f"A minus B ({unit}), 95% cluster-bootstrap interval")
        ax.set_title(f"{fam}: {'pooled RMSE' if p == 'f' else '|coverage - 80|'} (open square), "
                     f"{'situation-balanced RMSE' if p == 'f' else 'cov_err'} (filled circle);\ndotted: +/-{t['sit']:g} "
                     "situation threshold", fontsize=8, loc="left")
    axes[0].set_yticks(range(len(show)), [s[0] for s in show], fontsize=7)
    fig.suptitle("H99 to H101: usual vs situation measure, exploration (grey, 215 patients) vs confirmation (blue, 280 new "
                 f"panel60 patients),\nwith the exploration seed control (green). {note}", fontsize=8, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(out_dir / "fig_confirm_usual_vs_situation.png", dpi=150)
    plt.close(fig)


def make_figures(claims):
    R, _, P = load_conf(claims)
    rows = {h: R[(R.hypothesis == h) & R.is_verdict_row].iloc[0] for h in claims}
    figures(rows, P, CFG.out, "One training seed per patient: preliminary.")
    log("wrote figures")


def stand_in_figures(out_dir):
    """Layout check only: the confirmation slots are filled with the exploration's own rows and profiles."""
    E, _ = explore_rows()
    rows, prof = {}, []
    for h, c in CLAIMS.items():
        r = E[h].loc[c["stratum"]].copy()
        rows[h] = r
        q = explore_profile(h).copy()
        q["hypothesis"] = h
        prof.append(q)
    figures(rows, pd.concat(prof, ignore_index=True), out_dir, "STAND-IN: exploration rows in the confirmation slots.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["pooled-frames", "ens-frames", "score", "verdicts", "figures"])
    ap.add_argument("--claims", default="H99,H100,H101")
    ap.add_argument("--smoke", type=Path, default=None, help="scratch output dir; frame caches get the suffix _smoke")
    ap.add_argument("--studies", default=None)
    ap.add_argument("--patients", type=int, default=None)
    ap.add_argument("--members-run", default=None, help="ensemble member run template, e.g. panel60_{src}_cnn_lstm_rep")
    ap.add_argument("--stand-in", type=Path, default=None)
    a = ap.parse_args()
    if a.smoke is not None:
        CFG.tag, CFG.out = "_smoke", a.smoke
    if a.studies:
        CFG.studies = a.studies.split(",")
    if a.patients:
        CFG.patients = a.patients
    if a.members_run:
        CFG.members_run = a.members_run
    CFG.out.mkdir(parents=True, exist_ok=True)
    claims = [h.strip() for h in a.claims.split(",")]
    set_name = "_".join(h.lower() for h in claims)
    t0 = time.time()
    log(f"start {a.step}; claims {claims}; studies {CFG.studies}; patients {CFG.patients or 'all new'}; tag '{CFG.tag}'")
    if a.step == "pooled-frames":
        pooled_frames()
    elif a.step == "ens-frames":
        ens_frames()
    elif a.step == "score":
        score(claims, set_name)
    elif a.step == "verdicts":
        write_verdicts(claims, "verdicts.md" if len(claims) == 3 else f"verdicts_{set_name}.md")
        if len(claims) == 3:
            make_figures(claims)
    elif a.step == "figures":
        if a.stand_in is not None:
            a.stand_in.mkdir(parents=True, exist_ok=True)
            stand_in_figures(a.stand_in)
        else:
            make_figures(claims)
    log(f"done {a.step} ({time.time() - t0:.0f}s)")
    step = a.step + (f"_{set_name}" if a.step in ("score", "verdicts") else "")
    with open(CFG.out / f"fvp_confirm_{step}.log", "a") as f:
        f.write("\n".join(LOG_LINES + fx.LOG_LINES) + "\n")


if __name__ == "__main__":
    main()
