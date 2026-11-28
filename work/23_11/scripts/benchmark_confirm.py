"""Benchmark confirmation, phase 2: test H95 to H98 once, exactly as pre-registered (work/HYPOTHESES.md, commit 6ddfe49).

Confirmation set: the 280 panel60 patients not in the original 153-patient panel
(data/processed/metabonet_panel60 minus data/processed/metabonet_panel/metadata.csv; 7 studies, 40 each;
BrisT1D has none). All patients, standard 25-situation grid; the 3x3 and 7x7 grids are secondary readouts.
80% bands calibrated on validation windows of each study's new patients, scored on their test windows only.
Patient-level cluster bootstrap within study, 1000 resamples, seed 28112027, one set of draws shared by every
forecaster and band (paired).

Comparisons (A minus B, as in the exploration):
  H95  F2 temporal MLP + B2 per-patient conformal   vs  F8 linear extrapolation 30 min + B2 per-patient conformal
  H96  F2 temporal MLP + B2 per-patient conformal   vs  F2 temporal MLP + B6 patient-scaled situation
  H97  F2 temporal MLP + B1 pooled conformal        vs  F2 temporal MLP + B4 situation (Mondrian)
  H98  F2 temporal MLP + KA2 extremes x1.5          vs  F2 temporal MLP + B3 GARCH   (known-answer check)
Rule (all four): supported if the per-situation distance differs by at least 2 points with its 95% interval
excluding 0 while the average distance does not separate (under 1 point or interval including 0); not supported
otherwise (benchmark_explore.classify == "situation-only").

Forecasters: temporal MLP = panel60_<Src>_temporal_mlp_rep (cached frames); linear extrapolation built here, as in
benchmark_explore.py --build, on the windows of panel60_<Src>_cnn_lstm_rep (the F1 of this set; same windows as the
MLP, checked), cached as data/processed/frames/panel60_<Src>__linear30.parquet (gitignored, regenerable).
Reuses benchmark_explore.py (bands, counts, classification); the exploration itself is unchanged.

Run:    nice -n 10 python work/23_11/scripts/benchmark_confirm.py
Writes: work/23_11/results/benchmark_confirm/comparisons.csv, per_study.csv, verdicts.md,
        fig_explore_vs_confirm.png, benchmark_confirm.log
"""
from __future__ import annotations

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

from azt1d import uq_frames  # noqa: E402
import benchmark_explore as be  # noqa: E402
from score_2x2x2 import ci, make_draws  # noqa: E402

torch.set_num_threads(2)

OUT = WEEK / "results" / "benchmark_confirm"
EXPLORE = WEEK / "results" / "benchmark_explore" / "comparisons.csv"
BOOT_SEED, N_BOOT = 28112027, 1000
STUDIES = ["Loop", "DCLP3", "DCLP5", "PEDAP", "Flair", "IOBP2", "ReplaceBG"]  # BrisT1D has no new patients
DATASETS = [f"panel60:{s}" for s in STUDIES]
STRATA = {"all": "5x5", "grid3x3": "3x3", "grid7x7": "7x7"}  # "all" is the verdict; the grids are secondary

HYP = {
    "H95": (("F2", "B2 per-patient conformal"), ("F8", "B2 per-patient conformal")),
    "H96": (("F2", "B2 per-patient conformal"), ("F2", "B6 patient-scaled situation")),
    "H97": (("F2", "B1 pooled conformal"), ("F2", "B4 situation (Mondrian)")),
    "H98": (("F2", "KA2 extremes x1.5"), ("F2", "B3 GARCH")),
}
NAME = {"F2": "temporal MLP", "F8": "linear extrapolation 30 min"}

LOG_LINES = []


def log(msg):
    line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
    print(line, flush=True)
    LOG_LINES.append(line)


def study(name):
    return name.split(":", 1)[1]


def loader(fid, name):
    if fid == "F2":
        return uq_frames.frames(name, f"panel60_{study(name)}_temporal_mlp_rep")
    if fid == "F8":
        return uq_frames.frames(name, "linear30")
    raise ValueError(fid)


def new_patients():
    orig = set(pd.read_csv(ROOT / "data" / "processed" / "metabonet_panel" / "metadata.csv").subject_id.astype(str))
    meta = pd.read_csv(ROOT / "data" / "processed" / "metabonet_panel60" / "metadata.csv")
    meta["subject_id"] = meta.subject_id.astype(str)
    return {f"panel60:{s}": set(meta[(meta.source == s)].subject_id) - orig for s in STUDIES}


def build_linear(new):
    for name in DATASETS:
        if uq_frames.cache_path(name, "linear30").exists():
            continue
        ts = time.time()
        df = uq_frames.load_dataset(name)
        df["subject_id"] = df.subject_id.astype(str)
        df = df[df.subject_id.isin(new[name])]
        be.baseline_frames(name, df, "linear30", src_run=f"panel60_{study(name)}_cnn_lstm_rep")
        log(f"build linear30 {study(name)} ({time.time() - ts:.0f}s)")


def check_windows(name):
    """Linear extrapolation must sit on the MLP's windows (same patients, issue times and targets)."""
    for (a, b), sp in zip(zip(loader("F2", name), loader("F8", name)), ("val", "test")):
        ka = a[["subject_id", "issue_time", "actual"]].astype({"subject_id": str}).reset_index(drop=True)
        kb = b[["subject_id", "issue_time", "actual"]].astype({"subject_id": str}).reset_index(drop=True)
        same = len(ka) == len(kb) and ka.equals(kb)
        if not same:
            log(f"WARNING {study(name)} {sp}: MLP and linear extrapolation windows differ ({len(ka)} vs {len(kb)})")
        else:
            log(f"windows {study(name)} {sp}: MLP and linear extrapolation identical ({len(ka)})")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    log(f"start; {N_BOOT} resamples, seed {BOOT_SEED}; studies {STUDIES}")
    new = new_patients()
    log(f"new panel60 patients: { {study(k): len(v) for k, v in new.items()} } (total {sum(map(len, new.values()))})")
    build_linear(new)

    sids, C = {}, {}
    for name in DATASETS:
        check_windows(name)
        t = loader("F2", name)[1]
        got = list(dict.fromkeys(t.subject_id.astype(str)))
        assert set(got) == new[name], (name, len(got), len(new[name]))
        sids[name] = got
        for fid in ("F2", "F8"):
            ts = time.time()
            for k, A in be.counts_for(fid, name, got, loader=loader).items():
                C[(k, name)] = A
            log(f"bands {fid} {study(name)} ({time.time() - ts:.0f}s)")
    for k, cs in be.KA_C.items():
        log(f"{k}: narrowing factor c outside the widened situations, per study: {min(cs):.3f} to {max(cs):.3f}")

    T = pd.DataFrame([{"dataset": d, "subject_id": s, "group_all": "all"} for d in DATASETS for s in sids[d]])
    rng = np.random.default_rng(BOOT_SEED)
    draws = make_draws(T, "all", ["all"], N_BOOT, rng)["all"]

    def agg(pf, grid, dsets):
        S = None
        for d in dsets:
            w, A = draws[d], C[(pf, d)]
            part = {"n": w @ A["n"], "SQ": w @ A["SQ"], "W": w @ A["W"], f"N_{grid}": w @ A[f"N_{grid}"], f"H_{grid}": w @ A[f"H_{grid}"]}
            S = part if S is None else {k: S[k] + part[k] for k in S}
        return be.stats_rep(S, grid)

    rows = []
    for h, (A_, B_) in HYP.items():
        for scope, dsets in [("all studies", DATASETS), *[(study(d), [d]) for d in DATASETS]]:
            for stratum, grid in STRATA.items():
                if scope != "all studies" and stratum != "all":
                    continue
                a, b = agg(A_, grid, dsets), agg(B_, grid, dsets)
                r = {"hypothesis": h, "scope": scope, "stratum": stratum, "grid": grid,
                     "A": f"{A_[0]} {NAME[A_[0]]} + {A_[1]}", "B": f"{B_[0]} {NAME[B_[0]]} + {B_[1]}",
                     "n_studies": len(dsets), "n_patients": int(sum(len(sids[d]) for d in dsets)),
                     "n_test_windows": int(sum(C[(A_, d)]["n"].sum() for d in dsets)),
                     "grid_calibrated": bool({A_[1], B_[1]} & be.GRID_CAL)}
                for m, lab in (("avg", "avg_dist"), ("sit", "sit_dist"), ("rmse", "rmse"), ("width", "width"), ("coverage", "coverage")):
                    dd = a[m] - b[m]
                    lo, hi = ci(dd[1:])
                    r.update({f"{lab}_A": a[m][0], f"{lab}_B": b[m][0], f"{lab}_diff": dd[0], f"{lab}_lo": lo, f"{lab}_hi": hi})
                r["n_situations_A"], r["n_situations_B"] = int(a["n_sit"][0]), int(b["n_sit"][0])
                r["sep_class"], r["avg_separates"], r["sit_separates"] = be.classify(
                    r["avg_dist_diff"], r["avg_dist_lo"], r["avg_dist_hi"], r["sit_dist_diff"], r["sit_dist_lo"], r["sit_dist_hi"])
                r["sit_point_in_ci"] = r["sit_dist_lo"] <= r["sit_dist_diff"] <= r["sit_dist_hi"]
                rows.append(r)
    R = pd.DataFrame(rows)
    R.insert(0, "run_tag", "confirm")
    R[R.scope == "all studies"].to_csv(OUT / "comparisons.csv", index=False)
    R[R.scope != "all studies"].to_csv(OUT / "per_study.csv", index=False)
    for r in R[(R.scope == "all studies")].itertuples():
        log(f"{r.hypothesis} {r.stratum}: avg {r.avg_dist_diff:+.2f} ({r.avg_dist_lo:+.2f} to {r.avg_dist_hi:+.2f}), per-situation "
            f"{r.sit_dist_diff:+.2f} ({r.sit_dist_lo:+.2f} to {r.sit_dist_hi:+.2f}), RMSE {r.rmse_diff:+.2f}, class {r.sep_class}")
    figure(R)
    log(f"total {time.time() - t0:.0f}s")
    (OUT / "benchmark_confirm.log").write_text("\n".join(LOG_LINES) + "\n")


def explore_rows():
    E = pd.read_csv(EXPLORE)
    out = {}
    for h, (A_, B_) in HYP.items():
        e = E[(E.A_forecaster == A_[0]) & (E.A_band == A_[1]) & (E.B_forecaster == B_[0]) & (E.B_band == B_[1])]
        out[h] = e.set_index("stratum")
    return out


def figure(R):
    import matplotlib.pyplot as plt
    from azt1d import plotting
    plotting.apply_style()
    E = explore_rows()
    Cf = R[(R.scope == "all studies") & (R.stratum == "all")].set_index("hypothesis")
    hs = list(HYP)
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
    cols = {"exploration (215 patients, 11 datasets)": "#9aa5b1", "confirmation (280 new panel60 patients)": "#2f6db3"}
    for ax, (m, lab, thr) in zip(axes, (("sit_dist", "per-situation distance", 2), ("avg_dist", "average distance", 1))):
        for k, (src, c) in enumerate(cols.items()):
            for i, h in enumerate(hs):
                r = E[h].loc["all"] if k == 0 else Cf.loc[h]
                y = i + (0.15 if k == 0 else -0.15)
                ax.errorbar(r[f"{m}_diff"], y, xerr=[[r[f"{m}_diff"] - r[f"{m}_lo"]], [r[f"{m}_hi"] - r[f"{m}_diff"]]],
                            fmt="o", color=c, ms=5, lw=1.4, capsize=2, label=src if i == 0 else None)
        ax.axvline(0, color="black", lw=0.6)
        for x in (-thr, thr):
            ax.axvline(x, color="#888888", lw=0.7, ls="--")
        ax.set_xlabel(f"{lab}, A minus B (points)")
        ax.set_title(f"{lab} (dashed: +/-{thr} point threshold)", loc="left", fontsize=9)
    axes[0].set_yticks(range(len(hs)), [f"{h}: {HYP[h][0][1].split(' ', 1)[1]} ({NAME[HYP[h][0][0]]})\nvs {HYP[h][1][1].split(' ', 1)[1]} "
                                        f"({NAME[HYP[h][1][0]]})" for h in hs], fontsize=7)
    axes[0].invert_yaxis()
    h_, l_ = axes[0].get_legend_handles_labels()
    fig.legend(h_, l_, frameon=False, fontsize=8, loc="lower center", ncol=2)
    fig.suptitle("Benchmark claims H95 to H98: exploration vs confirmation, all patients, 25-situation grid, 95% cluster-bootstrap intervals",
                 fontsize=9, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(OUT / "fig_explore_vs_confirm.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
