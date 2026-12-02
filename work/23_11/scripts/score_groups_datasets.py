"""Score patient groups (H105 to H107), datasets (exploratory) and the 2x2x2 table on the 6-run models (brief 4),
exactly as fixed in work/23_11/docs/groups_datasets_plan.md and the H105 to H107 rows of work/HYPOTHESES.md.

Scoring only, no training. Inputs are the brief 3 per-patient sufficient statistics written by score_multiseed.py
(work/23_11/results/multiseed/set_<E|C>/stats/<dataset>.npz: per run, per patient, per situation windows N, squared
error SQ, band hits H for the GARCH and situation bands) and the brief 3 time in range thirds
(work/23_11/results/multiseed/set_<E|C>/strata.csv, group_tir low = worst third, high = best third). Nothing under
results/multiseed is written. The metric code (aggregate, metrics, TIE_TOL, IDX) is imported from score_multiseed.py.

Parts:
  --part A --set E|C   patient groups. Per model (CNN-LSTM, temporal MLP): gap per situation = worst-third 6-run mean
                       minus best-third 6-run mean; seed range = max minus min over k of (worst_k minus best_k);
                       unpaired patient-cluster bootstrap (patients resampled within dataset within group, 1000
                       resamples, seed 2122026 Set E, 2122027 Set C), run-averaged metrics recomputed per resample.
                       Seed-robust: 95% percentile interval excludes 0 and abs(gap) > seed range (+ TIE_TOL). Situations:
                       at least 30 test windows in each group. Placebo: 20 random splits of the worst plus best patients
                       into pseudo-groups of the same sizes within dataset (split i seeded crc32("placebo-<set>-<i>")),
                       same rule, situation set recomputed for the pseudo-groups, each split with its own bootstrap
                       (drawn from the same generator, after the real comparison's draws). Verdict H105 (E) or H106 and
                       H107 (C). Refuses to run again once verdicts.md exists (no re-scoring after a verdict).
  --part B --set C|E   datasets, EXPLORATORY. Set C: Loop, DCLP3, DCLP5, IOBP2, ReplaceBG; Set E (optional): AZT1D,
                       HUPA-UCM and the 8 panel studies. All pairs, gap = study X minus study Y, same unpaired rule
                       (bootstrap within study, seed 2122028). Placebo: 20 random equal-size splits of each study (split i
                       seeded crc32("placebo-dataset-<set>-<study>-<i>")), median count.
  --part C             the 2x2x2 table, Set E and Set C: model x group (worst, best, all) x the four overall measures,
                       6-run mean, seed range, 95% bootstrap interval (seed 2122029). Situations with at least 30 test
                       windows in that cell's patients. Checks the 'all' (and worst, best) rows against brief 3's
                       per_run_overall.csv.

Run:  nice -n 10 python work/23_11/scripts/score_groups_datasets.py --part A --set E
      nice -n 10 python work/23_11/scripts/score_groups_datasets.py --part A --set C
      nice -n 10 python work/23_11/scripts/score_groups_datasets.py --part B --set C   (and --set E)
      nice -n 10 python work/23_11/scripts/score_groups_datasets.py --part C
Smoke (scratch only): add --smoke DIR [--datasets setc:Loop setc:DCLP3] [--n-boot 100]
Writes: work/23_11/results/groups_datasets/{set_E, set_C, datasets_C, datasets_E, table_2x2x2}/
"""
from __future__ import annotations

import argparse
import itertools
import sys
import time
import warnings
import zlib
from pathlib import Path

ROOT = next(p for p in Path(__file__).resolve().parents if (p / "pyproject.toml").exists())
WEEK = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import score_multiseed as sm  # noqa: E402  (aggregate, metrics, IDX, TIE_TOL, situation_name)

MODELS = sm.MODELS
MODEL_LABEL = sm.MODEL_LABEL
K = sm.K
MIN_N, N_BOOT, N_PLACEBO = 30, 1000, 20
TIE_TOL = sm.TIE_TOL
GRID = "5x5"
BANDS = ["GARCH", "situation"]
SEED_A = {"E": 2122026, "C": 2122027}
SEED_B = 2122028
SEED_C = 2122029
MS = WEEK / "results" / "multiseed"
OUT = WEEK / "results" / "groups_datasets"
FAMILIES = {"point": ("rmse_c", "RMSE_s", "mg/dL"), "coverage": ("cd_c", "abs(c_s - 80)", "points")}
OVERALL = sm.OVERALL
USUAL = sm.USUAL
B_STUDIES = {"C": ["setc:Loop", "setc:DCLP3", "setc:DCLP5", "setc:IOBP2", "setc:ReplaceBG"],
             "E": ["azt1d", "hupa_ucm", "panel:BrisT1D", "panel:DCLP3", "panel:DCLP5", "panel:Flair", "panel:IOBP2",
                   "panel:Loop", "panel:PEDAP", "panel:ReplaceBG"]}
GROUPS = {"worst": "low", "best": "high"}

LOG_LINES = []


def log(msg):
    line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
    print(line, flush=True)
    LOG_LINES.append(line)


def short(d):
    return d.split(":")[-1]


# ---- inputs ----

def load_set(set_, datasets=None, n_smoke=None):
    """Brief 3 sufficient statistics and strata, patients in the stats order. Returns S (dataset -> arrays), T."""
    T = pd.read_csv(MS / f"set_{set_}" / "strata.csv", dtype={"subject_id": str})
    names = list(dict.fromkeys(T.dataset)) if datasets is None else datasets
    S, parts = {}, []
    for d in names:
        z = np.load(MS / f"set_{set_}" / "stats" / f"{d.replace(':', '_')}.npz", allow_pickle=True)
        A = {k: z[k] for k in z.files}
        sids = [str(s) for s in A["sids"]]
        x = T[T.dataset == d].set_index("subject_id").loc[sids].reset_index()
        assert len(x) == len(sids), f"{d}: strata and stats disagree"
        if n_smoke:  # smoke: a few patients from each third
            keep = np.zeros(len(x), bool)
            for g in ("low", "mid", "high"):
                keep[np.flatnonzero(x.group_tir.to_numpy() == g)[:n_smoke]] = True
            A = {k: (v[keep] if (k in ("sids", "n") or k.startswith("N_")) else v[:, keep]) for k, v in A.items()}
            x = x[keep].reset_index(drop=True)
        S[d] = A
        parts.append(x)
    return S, pd.concat(parts, ignore_index=True)


def member_masks(S, T, pred):
    """dataset -> bool array over that dataset's patients (stats order)."""
    return {d: pred(T[T.dataset == d]).to_numpy() for d in S}


def draws_for(S, mem, rng, n_boot):
    """Weights (n_boot + 1, P) per dataset; row 0 the point estimate; patients resampled within dataset within the
    member set (as score_2x2x2.make_draws). Datasets with no member get zero weights."""
    out = {}
    for d, A in S.items():
        P = len(A["sids"])
        m = mem.get(d, np.zeros(P, bool))
        k = int(m.sum())
        w = np.zeros((n_boot + 1, P))
        if k:
            w[0, m] = 1
            w[1:, m] = rng.multinomial(k, np.full(k, 1 / k), size=n_boot)
        out[d] = w
    return out


# ---- the unpaired gap rule ----

def gap_rule(Xa, Xb):
    """Xa, Xb (K runs, B+1, ...): gap = run-mean a minus run-mean b; 95% percentile interval over replicates 1..B; seed
    range = max minus min over k of the per-run gap (a_k minus b_k) at the point estimate."""
    with np.errstate(invalid="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        ma, mb = Xa.mean(0), Xb.mean(0)
        gap = ma - mb
        lo, hi = np.nanpercentile(gap[1:], [2.5, 97.5], axis=0)
        per_run = Xa[:, 0] - Xb[:, 0]
        rmin, rmax = per_run.min(0), per_run.max(0)
        rng_ = rmax - rmin
        excl = (lo > 0) | (hi < 0)
        robust = excl & (np.abs(gap[0]) > rng_ + TIE_TOL) & np.isfinite(gap[0])
    return {"mean_a": ma[0], "mean_b": mb[0], "gap": gap[0], "lo": lo, "hi": hi, "run_gap_min": rmin,
            "run_gap_max": rmax, "seed_range": rng_, "ci_excludes_0": excl, "robust": robust}


def compare(S, mem_a, mem_b, rng, n_boot):
    """One unpaired comparison (a minus b), both bands, both models. Returns situation rows, overall rows."""
    da, db = draws_for(S, mem_a, rng, n_boot), draws_for(S, mem_b, rng, n_boot)
    sit, ov = [], []
    for band in BANDS:
        Ga, Gb = sm.aggregate(S, da, GRID, band), sm.aggregate(S, db, GRID, band)
        sset = (Ga["N"][0] >= MIN_N) & (Gb["N"][0] >= MIN_N)
        Ma, Mb = sm.metrics(Ga, sset), sm.metrics(Gb, sset)
        base = {"band": band, "n_situations": int(sset.sum()), "n_windows_a": int(Ga["n"][0]), "n_windows_b": int(Gb["n"][0])}
        for model in MODELS:
            idx = sm.IDX[model]
            for fam, (key, _, _) in FAMILIES.items():
                res = gap_rule(Ma[key][idx], Mb[key][idx])
                for c in np.flatnonzero(sset):
                    row = {**base, "model": model, "family": fam, "cell": int(c), "level": int(c // 5), "trend": int(c % 5),
                           "situation": sm.situation_name(GRID, c), "n_windows_sit_a": int(Ga["N"][0, c]),
                           "n_windows_sit_b": int(Gb["N"][0, c])}
                    row.update({k: (bool(v[c]) if v.dtype == bool else float(v[c])) for k, v in res.items()})
                    sit.append(row)
            for meas, (fam, kind, lab) in OVERALL.items():
                res = gap_rule(Ma[meas][idx], Mb[meas][idx])
                ov.append({**base, "model": model, "family": fam, "kind": kind, "measure": meas, "label": lab,
                           **{k: (bool(v) if isinstance(v, (np.bool_, bool)) else float(v)) for k, v in res.items()}})
    return pd.DataFrame(sit), pd.DataFrame(ov)


def count_table(P, O, keys):
    rows = []
    for k, q in P.groupby(keys + ["band", "model", "family"], sort=False):
        k = k if isinstance(k, tuple) else (k,)
        rb = q[q.robust]
        u = O.set_index(keys + ["band", "model", "measure"]).loc[tuple(k[:-1]) + (USUAL[k[-1]],)]
        rows.append({**dict(zip(keys + ["band", "model", "family"], k)), "n_situations": len(q),
                     "ci_excl": int(q.ci_excludes_0.sum()), "robust": len(rb), "robust_a_higher": int((rb.gap > 0).sum()),
                     "robust_a_lower": int((rb.gap < 0).sum()), "usual_robust": bool(u.robust)})
    return pd.DataFrame(rows)


def placebo_split(S, T, pool_pred, n_first, seed_str):
    """Random split of the pooled patients of each dataset: the first n_first[d] of a permutation vs the rest."""
    prng = np.random.default_rng(zlib.crc32(seed_str.encode()))
    ma, mb = {}, {}
    for d in S:
        pool = np.flatnonzero(pool_pred(T[T.dataset == d]).to_numpy())
        perm = prng.permutation(pool)
        a = np.zeros(len(S[d]["sids"]), bool)
        b = np.zeros(len(S[d]["sids"]), bool)
        a[perm[:n_first[d]]] = True
        b[perm[n_first[d]:]] = True
        ma[d], mb[d] = a, b
    return ma, mb


# ---- part A: patient groups ----

def part_a(set_, S, T, out, n_boot, smoke):
    t0 = time.time()
    rng = np.random.default_rng(SEED_A[set_])
    is_w = lambda x: x.group_tir == "low"  # noqa: E731
    is_b = lambda x: x.group_tir == "high"  # noqa: E731
    mw, mb = member_masks(S, T, is_w), member_masks(S, T, is_b)
    n_w = {d: int(v.sum()) for d, v in mw.items()}
    P, O = compare(S, mw, mb, rng, n_boot)
    C = count_table(P, O, [])
    log(f"A set {set_}: real comparison done ({time.time() - t0:.0f}s); worst {sum(n_w.values())}, "
        f"best {sum(int(v.sum()) for v in mb.values())} patients")
    pl_counts, pl_cells, pl_ov = [], [], []
    for i in range(N_PLACEBO):
        a, b = placebo_split(S, T, lambda x: x.group_tir.isin(["low", "high"]), n_w, f"placebo-{set_}-{i}")
        Pp, Op = compare(S, a, b, rng, n_boot)
        Cp = count_table(Pp, Op, [])
        pl_counts.append(Cp.assign(split=i))
        pl_cells.append(Pp[Pp.robust][["band", "model", "family", "cell"]].assign(split=i))
        pl_ov.append(Op.assign(split=i))
    PC = pd.concat(pl_counts, ignore_index=True)
    PCell = pd.concat(pl_cells, ignore_index=True)
    PO = pd.concat(pl_ov, ignore_index=True)
    summ = PC.groupby(["band", "model", "family"], sort=False).robust.agg(["median", "max", "mean"]).reset_index()
    summ.columns = ["band", "model", "family", "placebo_median", "placebo_max", "placebo_mean"]
    C = C.merge(summ, on=["band", "model", "family"])
    flag = PCell.groupby(["band", "model", "family", "cell"]).size().rename("placebo_splits_flagging").reset_index()
    P = P.merge(flag, on=["band", "model", "family", "cell"], how="left").fillna({"placebo_splits_flagging": 0})
    P["placebo_splits_flagging"] = P.placebo_splits_flagging.astype(int)
    pou = PO.groupby(["band", "model", "measure"], sort=False).robust.sum().rename("placebo_splits_robust").reset_index()
    O = O.merge(pou, on=["band", "model", "measure"])
    log(f"A set {set_}: {N_PLACEBO} placebo splits done ({time.time() - t0:.0f}s)")
    ren = {c: c[:-2] + ("_worst" if c.endswith("_a") else "_best") for c in set(P.columns) | set(O.columns)
           if c.endswith(("_a", "_b"))}
    P, O = P.rename(columns=ren), O.rename(columns=ren)
    P.to_csv(out / "per_situation.csv", index=False)
    O.to_csv(out / "overall.csv", index=False)
    C.rename(columns={"robust_a_higher": "robust_worst_higher", "robust_a_lower": "robust_worst_lower"}).to_csv(
        out / "counts.csv", index=False)
    PC.to_csv(out / "placebo_counts.csv", index=False)
    PO.to_csv(out / "placebo_overall.csv", index=False)
    T.to_csv(out / "strata_used.csv", index=False)
    write_verdicts_a(set_, T, P, O, C, PC, out, n_boot, smoke)
    figure_a(set_, P, C, out, smoke, len(T[T.group_tir.isin(["low", "high"])]))
    log(f"A set {set_}: written to {out} ({time.time() - t0:.0f}s)")


def separation(C, band="GARCH"):
    F = {}
    for fam in FAMILIES:
        x = {m: C[(C.band == band) & (C.model == m) & (C.family == fam)].iloc[0] for m in MODELS}
        F[fam] = {"rows": x,
                  "reach": all(int(r.robust) >= 3 for r in x.values()),
                  "qualifies": all(int(r.robust) >= 3 and r.placebo_median <= 1 for r in x.values())}
    if any(f["qualifies"] for f in F.values()):
        v = "supported"
    elif not any(f["reach"] for f in F.values()):
        v = "not supported"
    else:
        v = "inconclusive"
    # the other reading of "fewer than 3 for either model in both families": some model below 3 in both families
    alt_not = any(all(int(F[f]["rows"][m].robust) < 3 for f in FAMILIES) for m in MODELS)
    return v, F, alt_not


def added_info(v, F, O, band="GARCH"):
    if v != "supported":
        return "not supported", [f"H106 is {v}, so H107 is not supported by its rule."]
    ok, why = False, []
    for fam, f in F.items():
        if not f["qualifies"]:
            continue
        for m in MODELS:
            u = O[(O.band == band) & (O.model == m) & (O.measure == USUAL[fam])].iloc[0]
            r = f["rows"][m]
            a = not bool(u.robust)
            b = int(r.robust_a_higher) > 0 and int(r.robust_a_lower) > 0
            why.append(f"{fam} family, {MODEL_LABEL[m]}: (a) usual measure {OVERALL[USUAL[fam]][2]} seed-robust: "
                       f"{'no' if a else 'yes'} (gap {u.gap:+.2f}, 95% CI {u.lo:+.2f} to {u.hi:+.2f}, seed range "
                       f"{u.seed_range:.2f}); (b) seed-robust situations with the worst third higher {int(r.robust_a_higher)}, "
                       f"lower {int(r.robust_a_lower)}: {'mixed signs' if b else 'one sign'}. "
                       f"Condition {'met' if (a or b) else 'not met'}.")
            ok = ok or a or b
    return ("supported" if ok else "not supported"), why


def f2(x):
    return f"{x:+.2f}"


def write_verdicts_a(set_, T, P, O, C, PC, out, n_boot, smoke):
    pts = T[T.group_tir.isin(["low", "high"])]
    nw, nb = int((T.group_tir == "low").sum()), int((T.group_tir == "high").sum())
    hyp = "H105" if set_ == "E" else "H106"
    L = [f"# Patient groups, Set {set_}: worst vs best third of time in range{' (SMOKE TEST, not a result)' if smoke else ''}",
         "", "Generated by `work/23_11/scripts/score_groups_datasets.py --part A --set " + set_ + "` from the plan "
         "`work/23_11/docs/groups_datasets_plan.md` and the pre-registered rows H105 to H107 in `work/HYPOTHESES.md`. "
         "Brief 3 checkpoints and sufficient statistics (per-patient CNN-LSTM and temporal MLP, 6 training runs each, "
         "60-minute horizon, test windows, 80% bands calibrated on each run's own validation windows). Groups: brief 3 "
         f"time in range thirds within dataset (`work/23_11/results/multiseed/set_{set_}/strata.csv`): worst third {nw} "
         f"patients, best third {nb} patients, on {pts.dataset.nunique()} datasets ({len(T)} patients in the set). "
         "Gap per situation = worst-third 6-run mean minus best-third 6-run mean, per model (positive: the worst third "
         "has the larger error or coverage distance). Seed range = max minus min over k = 1..6 of the per-run gap "
         f"(worst_k minus best_k). Unpaired patient-cluster bootstrap within dataset within group, {n_boot} resamples, "
         f"seed {SEED_A[set_]}, run-averaged metrics recomputed per resample. Seed-robust: 95% interval excludes 0 and "
         "abs(gap) > seed range. Situations: at least 30 test windows in each group. Placebo: 20 random splits of the "
         "worst plus best patients into two pseudo-groups of the same sizes within dataset (split i seeded "
         f"crc32(\"placebo-{set_}-i\")), same rule, its own bootstrap and situation set. Verdict: GARCH band; the "
         "situation band is secondary.", ""]
    v, F, alt_not = separation(C)
    L += [f"## Verdict {hyp}: {v}", ""]
    for fam, f in F.items():
        parts = [f"{MODEL_LABEL[m]} {int(r.robust)} seed-robust of {int(r.n_situations)} (placebo median {r.placebo_median:g}, "
                 f"max {int(r.placebo_max)})" for m, r in f["rows"].items()]
        st = ("qualifies (at least 3 for both models, placebo median at most 1 for both)" if f["qualifies"] else
              "reaches 3 for both models but a placebo median exceeds 1" if f["reach"] else "fewer than 3 for at least one model")
        L.append(f"- {fam} family ({FAMILIES[fam][1]}): " + "; ".join(parts) + f". {st}.")
    L += ["", "Rule: supported if, for both models, a family has at least 3 seed-robust situations and the placebo median "
          "is at most 1 in that family; not supported if fewer than 3 for either model in both families; inconclusive "
          "otherwise. Reading used: a family counts only if both models reach 3 in it; 'not supported' means no family "
          "reaches 3 for both models."]
    if (v == "not supported") != alt_not and v != "supported":
        L.append(f"Note: the other reading of the 'not supported' clause (some model below 3 in both families) would "
                 f"give {'not supported' if alt_not else 'inconclusive'}.")
    L.append("")
    if set_ == "C":
        v7, why = added_info(v, F, O)
        L += [f"## Verdict H107: {v7}", ""] + [f"- {w}" for w in why] + [
            "", "Rule: supported if H106 is supported and, in a family that qualified for H106 (both models), for at least "
            "one model (both reported) either (a) the usual overall measure of that family (pooled RMSE, or abs(overall "
            "coverage - 80)) has no seed-robust group difference, or (b) the seed-robust situation differences do not all "
            "have the same sign; not supported otherwise. Pooled RMSE is expected to differ between groups simply because "
            "the worst third spends more time in hard situations; that is why the per-situation comparison matters.", ""]

    for band in BANDS:
        L += [f"## Per family and model, {band} band{' (verdict)' if band == 'GARCH' else ' (secondary, not used for the verdict)'}", ""]
        for fam, (_, lab, unit) in FAMILIES.items():
            if band != "GARCH" and fam == "point":
                L += ["The point family does not depend on the band (RMSE on the point forecast), so it is the same as "
                      "under GARCH.", ""]
                continue
            for m in MODELS:
                q = P[(P.band == band) & (P.family == fam) & (P.model == m)].sort_values("cell")
                c = C[(C.band == band) & (C.family == fam) & (C.model == m)].iloc[0]
                L += [f"### {fam} family, {lab} ({unit}), {MODEL_LABEL[m]}", "",
                      f"Seed-robust situations: {int(c.robust)} of {len(q)} (worst third higher {int(c.robust_a_higher)}, "
                      f"lower {int(c.robust_a_lower)}; interval excludes 0 in {int(c.ci_excl)}). Placebo over 20 splits: "
                      f"median {c.placebo_median:g}, max {int(c.placebo_max)}.", "",
                      "| situation | windows worst / best | worst mean | best mean | gap (95% CI) | per-run gap min to max | "
                      "seed range | robust | placebo splits flagging |", "|---|---|---|---|---|---|---|---|---|"]
                for r in q.itertuples():
                    L.append(f"| {r.situation} | {r.n_windows_sit_worst} / {r.n_windows_sit_best} | {r.mean_worst:.2f} | "
                             f"{r.mean_best:.2f} | {f2(r.gap)} ({f2(r.lo)} to {f2(r.hi)}) | {f2(r.run_gap_min)} to "
                             f"{f2(r.run_gap_max)} | {r.seed_range:.2f} | {'yes' if r.robust else ''} | "
                             f"{r.placebo_splits_flagging} |")
                L.append("")
        L += [f"### Usual measures and stratified summaries, {band} band", "",
              "| model | measure | worst mean | best mean | gap (95% CI) | seed range | robust | placebo splits robust |",
              "|---|---|---|---|---|---|---|---|"]
        for m in MODELS:
            for meas in OVERALL:
                r = O[(O.band == band) & (O.model == m) & (O.measure == meas)].iloc[0]
                L.append(f"| {MODEL_LABEL[m]} | {OVERALL[meas][2]} | {r.mean_worst:.2f} | {r.mean_best:.2f} | {f2(r.gap)} "
                         f"({f2(r.lo)} to {f2(r.hi)}) | {r.seed_range:.2f} | {'yes' if r.robust else ''} | "
                         f"{int(r.placebo_splits_robust)} of 20 |")
        L.append("")
    L += ["Placebo counts per split: `placebo_counts.csv`; per-situation flags: column placebo_splits_flagging of "
          "`per_situation.csv`.", "",
          "Patients per dataset (worst / best): " + ", ".join(
              f"{d} {int((x.group_tir == 'low').sum())} / {int((x.group_tir == 'high').sum())}"
              for d, x in T.groupby("dataset", sort=False)) + ".", "",
          "Six training runs per model, one patient set per verdict, and some datasets with few patients per third: "
          "preliminary in that sense.", ""]
    (out / "verdicts.md").write_text("\n".join(L) + "\n")
    log(f"A set {set_}: verdict {hyp} {v}" + (f"; H107 {added_info(v, F, O)[0]}" if set_ == "C" else ""))


LEV = sm.LEV
TRD = sm.TRD


def figure_a(set_, P, C, out, smoke, n_pat):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    from azt1d import plotting
    plotting.apply_style()
    band = "GARCH"
    fig, axes = plt.subplots(4, 2, figsize=(10.5, 17), squeeze=False)
    for i, (fam, m) in enumerate(itertools.product(FAMILIES, MODELS)):
        q = P[(P.band == band) & (P.family == fam) & (P.model == m)]
        G, Rb, PL = np.full((5, 5), np.nan), np.zeros((5, 5), bool), np.full((5, 5), np.nan)
        for r in q.itertuples():
            G[r.level, r.trend], Rb[r.level, r.trend], PL[r.level, r.trend] = r.gap, r.robust, r.placebo_splits_flagging
        vmax = np.nanmax(np.abs(P[(P.band == band) & (P.family == fam)].gap)) if len(q) else 1.0
        c = C[(C.band == band) & (C.family == fam) & (C.model == m)].iloc[0]
        ax = axes[i][0]
        im = ax.imshow(G, cmap="RdBu_r", vmin=-vmax, vmax=vmax, origin="lower")
        for a_ in range(5):
            for b_ in range(5):
                if np.isfinite(G[a_, b_]):
                    ax.text(b_, a_, f"{G[a_, b_]:+.1f}{'*' if Rb[a_, b_] else ''}", ha="center", va="center", fontsize=7,
                            color="white" if abs(G[a_, b_]) > 0.6 * vmax else plotting.INK_PRIMARY,
                            fontweight="bold" if Rb[a_, b_] else "normal")
                    if Rb[a_, b_]:
                        ax.add_patch(Rectangle((b_ - 0.5, a_ - 0.5), 1, 1, fill=False, lw=2, ec=plotting.INK_PRIMARY))
        fig.colorbar(im, ax=ax, shrink=0.8, label=f"worst minus best ({FAMILIES[fam][2]})")
        ax.set_title(f"{MODEL_LABEL[m]}, {FAMILIES[fam][1]}: group gap\n{int(c.robust)} seed-robust "
                     f"(worst higher {int(c.robust_a_higher)}, lower {int(c.robust_a_lower)})", fontsize=8, loc="left")
        ax2 = axes[i][1]
        im2 = ax2.imshow(PL, cmap="Greys", vmin=0, vmax=20, origin="lower")
        for a_ in range(5):
            for b_ in range(5):
                if np.isfinite(PL[a_, b_]):
                    ax2.text(b_, a_, f"{int(PL[a_, b_])}", ha="center", va="center", fontsize=7,
                             color="white" if PL[a_, b_] > 12 else plotting.INK_PRIMARY)
        fig.colorbar(im2, ax=ax2, shrink=0.8, label="placebo splits flagging (of 20)")
        ax2.set_title(f"placebo: splits (of 20) where this cell is seed-robust\nper-split count median "
                      f"{c.placebo_median:g}, max {int(c.placebo_max)}", fontsize=8, loc="left")
        for a in (ax, ax2):
            a.set_xticks(range(5), TRD, rotation=45, fontsize=7)
            a.set_yticks(range(5), LEV, fontsize=7)
            a.grid(False)
            a.set_xlabel("30-min change (mg/dL)", fontsize=8)
            a.set_ylabel("glucose now (mg/dL)", fontsize=8)
    fig.suptitle(f"Set {set_}, worst vs best third of time in range ({n_pat} patients), GARCH band, 6-run means. "
                 "Outlined and * = seed-robust (95% interval excludes 0 and |gap| > seed range); blank: < 30 windows in a "
                 f"group. One colour scale per family.{' SMOKE TEST, not a result.' if smoke else ''}",
                 fontsize=8, x=0.01, ha="left", wrap=True)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(out / "fig_group_gap_heatmaps.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    log("wrote fig_group_gap_heatmaps.png")


# ---- part B: datasets (exploratory) ----

def part_b(set_, S, T, out, n_boot, smoke):
    t0 = time.time()
    studies = [d for d in B_STUDIES[set_] if d in S]
    rng = np.random.default_rng(SEED_B)
    Ps, Os = [], []
    for x, y in itertools.combinations(studies, 2):
        ma = {x: np.ones(len(S[x]["sids"]), bool)}
        mb = {y: np.ones(len(S[y]["sids"]), bool)}
        Sxy = {x: S[x], y: S[y]}
        P, O = compare(Sxy, ma, mb, rng, n_boot)
        pair = {"study_x": short(x), "study_y": short(y), "n_patients_x": len(S[x]["sids"]), "n_patients_y": len(S[y]["sids"])}
        Ps.append(P.assign(**pair))
        Os.append(O.assign(**pair))
    P, O = pd.concat(Ps, ignore_index=True), pd.concat(Os, ignore_index=True)
    C = count_table(P, O, ["study_x", "study_y"])
    log(f"B set {set_}: {len(Ps)} pairs ({time.time() - t0:.0f}s)")
    pcs = []
    for d in studies:
        Sd = {d: S[d]}
        n = len(S[d]["sids"])
        Td = T[T.dataset == d]
        for i in range(N_PLACEBO):
            a, b = placebo_split(Sd, Td, lambda z: pd.Series(True, index=z.index), {d: n // 2},
                                 f"placebo-dataset-{set_}-{short(d)}-{i}")
            Pp, Op = compare(Sd, a, b, rng, n_boot)
            pcs.append(count_table(Pp, Op, []).assign(study=short(d), split=i))
    PC = pd.concat(pcs, ignore_index=True)
    PS = PC.groupby(["study", "band", "model", "family"], sort=False).robust.agg(["median", "max"]).reset_index()
    PS.columns = ["study", "band", "model", "family", "placebo_median", "placebo_max"]
    log(f"B set {set_}: placebo done ({time.time() - t0:.0f}s)")
    lab = "EXPLORATORY"
    P.assign(label=lab).to_csv(out / "per_situation.csv", index=False)
    O.assign(label=lab).to_csv(out / "overall.csv", index=False)
    C.assign(label=lab).to_csv(out / "counts.csv", index=False)
    PC.assign(label=lab).to_csv(out / "placebo_counts.csv", index=False)
    PS.assign(label=lab).to_csv(out / "placebo_summary.csv", index=False)
    L = [f"# Datasets, Set {set_}: EXPLORATORY (no verdict){' (SMOKE TEST, not a result)' if smoke else ''}", "",
         f"EXPLORATORY. Generated by `work/23_11/scripts/score_groups_datasets.py --part B --set {set_}` from "
         "`work/23_11/docs/groups_datasets_plan.md` part B. Studies: " + ", ".join(
             f"{short(d)} ({len(S[d]['sids'])} patients)" for d in studies) + ". For each pair and model: gap per "
         "situation = study X 6-run mean minus study Y 6-run mean; seed range = max minus min over k of the per-run gap; "
         f"unpaired patient-cluster bootstrap within study, {n_boot} resamples, seed {SEED_B}; seed-robust = 95% interval "
         "excludes 0 and abs(gap) > seed range; situations with at least 30 test windows in each study. Placebo: 20 random "
         f"equal-size splits of each study (split i seeded crc32(\"placebo-dataset-{set_}-<study>-i\")), same rule. "
         "Tables are for the GARCH band; the situation band is in the CSVs.", "",
         "## Pairs, GARCH band (EXPLORATORY)", "",
         "| X | Y | model | situations | point robust (X higher / lower) | coverage robust (X higher / lower) | "
         "pooled RMSE gap (CI), robust | cov distance gap (CI), robust |", "|---|---|---|---|---|---|---|---|"]
    Cg, Og = C[C.band == "GARCH"], O[O.band == "GARCH"]
    for (x, y, m), q in Cg.groupby(["study_x", "study_y", "model"], sort=False):
        p, c = q[q.family == "point"].iloc[0], q[q.family == "coverage"].iloc[0]
        o = Og[(Og.study_x == x) & (Og.study_y == y) & (Og.model == m)].set_index("measure")
        u1, u2 = o.loc["pooled_rmse"], o.loc["cov_dist"]
        L.append(f"| {x} | {y} | {MODEL_LABEL[m]} | {int(p.n_situations)} | {int(p.robust)} ({int(p.robust_a_higher)} / "
                 f"{int(p.robust_a_lower)}) | {int(c.robust)} ({int(c.robust_a_higher)} / {int(c.robust_a_lower)}) | "
                 f"{f2(u1.gap)} ({f2(u1.lo)} to {f2(u1.hi)}), {'yes' if u1.robust else 'no'} | {f2(u2.gap)} ({f2(u2.lo)} "
                 f"to {f2(u2.hi)}), {'yes' if u2.robust else 'no'} |")
    L += ["", "## Placebo, GARCH band: seed-robust situations per split, median (max) over 20 splits (EXPLORATORY)", "",
          "| study | model | point | coverage |", "|---|---|---|---|"]
    PSg = PS[PS.band == "GARCH"]
    for (st, m), q in PSg.groupby(["study", "model"], sort=False):
        p, c = q[q.family == "point"].iloc[0], q[q.family == "coverage"].iloc[0]
        L.append(f"| {st} | {MODEL_LABEL[m]} | {p.placebo_median:g} ({int(p.placebo_max)}) | {c.placebo_median:g} "
                 f"({int(c.placebo_max)}) |")
    tot = Cg.groupby(["model", "family"]).robust.agg(["sum", "min", "max"]).reset_index()
    L += ["", "## Totals over pairs, GARCH band (EXPLORATORY)", ""] + [
        f"- {MODEL_LABEL[r.model]}, {r.family}: {int(r['sum'])} seed-robust situations over {Cg.groupby(['study_x', 'study_y']).ngroups} "
        f"pairs (per pair {int(r['min'])} to {int(r['max'])})" for _, r in tot.iterrows()]
    L += ["", "Exploratory, no pre-registered verdict. Studies differ in patients, devices and protocols, so a gap is "
          "not attributable to any one of these. Six runs per model; preliminary.", ""]
    (out / "summary.md").write_text("\n".join(L) + "\n")
    log(f"B set {set_}: written to {out} ({time.time() - t0:.0f}s)")


# ---- part C: the 2x2x2 table ----

def part_c(sets, out, n_boot, smoke):
    t0 = time.time()
    rows, checks = [], []
    for set_, (S, T) in sets.items():
        rng = np.random.default_rng(SEED_C)
        groups = {"all": lambda x: pd.Series(True, index=x.index), "worst": lambda x: x.group_tir == "low",
                  "best": lambda x: x.group_tir == "high"}
        for g, pred in groups.items():
            w = draws_for(S, member_masks(S, T, pred), rng, n_boot)
            npat = int(sum(int(v.sum()) for v in member_masks(S, T, pred).values()))
            for band in BANDS:
                G = sm.aggregate(S, w, GRID, band)
                sset = G["N"][0] >= MIN_N
                M = sm.metrics(G, sset)
                for m in MODELS:
                    for meas, (fam, kind, lab) in OVERALL.items():
                        X = M[meas][sm.IDX[m]]  # (6, B+1)
                        mean6 = X.mean(0)
                        lo, hi = np.nanpercentile(mean6[1:], [2.5, 97.5])
                        rows.append({"set": set_, "band": band, "model": m, "group": g, "n_patients": npat,
                                     "n_situations": int(sset.sum()), "n_windows": int(G["n"][0]), "measure": meas,
                                     "family": fam, "kind": kind, "label": lab, "mean": float(mean6[0]),
                                     "run_min": float(X[:, 0].min()), "run_max": float(X[:, 0].max()),
                                     "seed_range": float(X[:, 0].max() - X[:, 0].min()), "lo": float(lo), "hi": float(hi)})
        log(f"C set {set_}: done ({time.time() - t0:.0f}s)")
    R = pd.DataFrame(rows)
    # consistency with brief 3's per_run_overall.csv (stratum all, tir_worst, tir_best)
    stratum = {"all": "all", "worst": "tir_worst", "best": "tir_best"}
    if not smoke:
        for set_ in sets:
            B3 = pd.read_csv(MS / f"set_{set_}" / "per_run_overall.csv")
            for r in R[R.set == set_].itertuples():
                q = B3[(B3.stratum == stratum[r.group]) & (B3.band == r.band) & (B3.model == r.model)]
                ref_ = float(q[r.measure].mean())
                checks.append({"set": set_, "band": r.band, "model": r.model, "group": r.group, "measure": r.measure,
                               "this": r.mean, "brief3": ref_, "abs_diff": abs(r.mean - ref_)})
    K_ = pd.DataFrame(checks)
    R.to_csv(out / "table_2x2x2.csv", index=False)
    if len(K_):
        K_.to_csv(out / "consistency_brief3.csv", index=False)
    L = [f"# The 2x2x2 table on the 6-run models (descriptive){' (SMOKE TEST, not a result)' if smoke else ''}", "",
         "Generated by `work/23_11/scripts/score_groups_datasets.py --part C`. Per-patient CNN-LSTM and temporal MLP, 6 "
         "training runs each, 60-minute horizon, test windows. Each cell: 6-run mean, [95% patient-cluster bootstrap "
         f"interval of the 6-run mean, {n_boot} resamples within dataset within group, seed {SEED_C}], seed range (max "
         "minus min over runs). Situation-balanced RMSE and CE use the situations with at least 30 test windows in that "
         "cell's patients. Groups: brief 3 time in range thirds within dataset.", ""]
    for band in BANDS:
        for set_ in sets:
            q = R[(R.set == set_) & (R.band == band)]
            L += [f"## Set {set_}, {band} band", "",
                  "| model | group | patients | situations | pooled RMSE | situation-balanced RMSE | abs(overall coverage - 80) | CE |",
                  "|---|---|---|---|---|---|---|---|"]
            for m in MODELS:
                for g in ("worst", "best", "all"):
                    x = q[(q.model == m) & (q.group == g)].set_index("measure")
                    cells = [f"{x.loc[me, 'mean']:.2f} [{x.loc[me, 'lo']:.2f}, {x.loc[me, 'hi']:.2f}] ({x.loc[me, 'seed_range']:.2f})"
                             for me in OVERALL]
                    L.append(f"| {MODEL_LABEL[m]} | {g} | {int(x.n_patients.iloc[0])} | {int(x.n_situations.iloc[0])} | "
                             + " | ".join(cells) + " |")
            L.append("")
    if len(K_):
        mx = K_.groupby(["set", "group"]).abs_diff.max()
        L += ["## Consistency with brief 3", "",
              "Largest absolute difference between the 6-run means here and the means of brief 3's "
              "`work/23_11/results/multiseed/set_*/per_run_overall.csv` (strata all, tir_worst, tir_best; both bands; all "
              "four measures): " + "; ".join(f"Set {s} {g} {v:.2e}" for (s, g), v in mx.items()) + ". "
              + ("They match." if K_.abs_diff.max() < 1e-9 else "They do NOT all match; see consistency_brief3.csv."), ""]
    L += ["Six runs per model; preliminary.", ""]
    (out / "table_2x2x2.md").write_text("\n".join(L) + "\n")
    figure_c(R, out, smoke)
    log(f"C: written to {out} ({time.time() - t0:.0f}s)" + (f"; max diff vs brief 3 {K_.abs_diff.max():.2e}" if len(K_) else ""))


def figure_c(R, out, smoke):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from azt1d import plotting
    plotting.apply_style()
    R = R[R.band == "GARCH"]
    sets = list(dict.fromkeys(R.set))
    gcol = {"worst": plotting.CATEGORICAL[1], "best": plotting.CATEGORICAL[0], "all": plotting.INK_SECONDARY}
    fig, axes = plt.subplots(len(sets), 4, figsize=(14, 3.6 * len(sets)), squeeze=False)
    for i, s in enumerate(sets):
        for j, meas in enumerate(["pooled_rmse", "balanced_rmse", "cov_dist", "ce"]):
            ax = axes[i][j]
            x = 0
            ticks, labs = [], []
            for m in MODELS:
                for g in ("worst", "best", "all"):
                    r = R[(R.set == s) & (R.model == m) & (R.group == g) & (R.measure == meas)].iloc[0]
                    ax.errorbar(x, r["mean"], yerr=[[r["mean"] - r.run_min], [r.run_max - r["mean"]]], fmt="o", ms=5,
                                color=gcol[g], lw=2.5, capsize=0)
                    ax.plot([x + 0.18] * 2, [r.lo, r.hi], color=gcol[g], lw=0.8, alpha=0.6)
                    ticks.append(x)
                    labs.append(g)
                    x += 1
                x += 0.6
            ax.set_xticks(ticks, labs, fontsize=7)
            ax.text(1, -0.16, "CNN-LSTM", transform=ax.get_xaxis_transform(), ha="center", fontsize=8)
            ax.text(4.6, -0.16, "temporal MLP", transform=ax.get_xaxis_transform(), ha="center", fontsize=8)
            kind = OVERALL[meas][1]
            ax.set_title(f"Set {s}: {OVERALL[meas][2]}\n({kind})", fontsize=8, loc="left")
            ax.set_ylabel("mg/dL" if OVERALL[meas][0] == "point" else "points", fontsize=8)
    fig.suptitle("2x2x2 on the 6-run models, GARCH band. Dot: 6-run mean; thick bar: seed range (min to max over runs); "
                 "thin bar beside it: 95% bootstrap interval. Point family: usual (pooled RMSE) vs stratified (balanced "
                 f"RMSE); coverage family: usual (abs(overall coverage - 80)) vs stratified (CE).{' SMOKE TEST.' if smoke else ''}",
                 fontsize=8, x=0.01, ha="left", wrap=True)
    fig.tight_layout(rect=(0, 0.02, 1, 0.94))
    fig.savefig(out / "fig_2x2x2.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    log("wrote fig_2x2x2.png")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--part", choices=["A", "B", "C"], required=True)
    ap.add_argument("--set", choices=["E", "C"], default=None, help="required for parts A and B")
    ap.add_argument("--n-boot", type=int, default=N_BOOT)
    ap.add_argument("--smoke", type=Path, default=None, metavar="DIR", help="scratch output directory")
    ap.add_argument("--datasets", nargs="+", default=None, help="smoke only: subset of datasets")
    ap.add_argument("--smoke-patients", type=int, default=None, help="smoke only: patients per third per dataset")
    a = ap.parse_args()
    if a.part in "AB" and a.set is None:
        ap.error("--set is required for parts A and B")
    if not a.smoke and (a.datasets or a.smoke_patients or a.n_boot != N_BOOT):
        ap.error("--datasets, --smoke-patients and --n-boot are for --smoke runs only")
    base = a.smoke if a.smoke else OUT
    sub = {"A": f"set_{a.set}", "B": f"datasets_{a.set}", "C": "table_2x2x2"}[a.part]
    out = base / sub
    if a.part == "A" and not a.smoke and (out / "verdicts.md").exists():
        sys.exit(f"{out / 'verdicts.md'} exists: part A on Set {a.set} has already produced its verdict; not re-scoring.")
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    log(f"start: part {a.part}, set {a.set}, n_boot {a.n_boot}, smoke {a.smoke}, datasets {a.datasets}")
    try:
        if a.part == "C":
            sets = {}
            for s in ("E", "C"):
                ds = None
                if a.datasets:
                    have = set(pd.read_csv(MS / f"set_{s}" / "strata.csv").dataset)
                    ds = [d for d in a.datasets if d in have]
                    if not ds:
                        continue
                sets[s] = load_set(s, ds, a.smoke_patients)
            part_c(sets, out, a.n_boot, bool(a.smoke))
        else:
            S, T = load_set(a.set, a.datasets, a.smoke_patients)
            log(f"Set {a.set}: {len(T)} patients on {len(S)} datasets")
            (part_a if a.part == "A" else part_b)(a.set, S, T, out, a.n_boot, bool(a.smoke))
    finally:
        log(f"total {time.time() - t0:.0f}s")
        with open(out / "score_groups_datasets.log", "a") as fh:
            fh.write("\n".join(LOG_LINES) + "\n")


if __name__ == "__main__":
    main()
