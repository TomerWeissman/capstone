"""Figures for the 2x2x2 experiment (H87 to H90). Reads only the result CSVs written by score_2x2x2.py.

Run:    python work/23_11/scripts/figures_2x2x2.py [--tag 10ds] [--results <dir>] [--figures <dir>]
Writes: work/23_11/figures/
  fig_2x2x2_cells_<tag>.png        each measure for each model x group, both bands, 95% intervals
  fig_2x2x2_disagree_<tag>.png     where the measures disagree: model and group differences with intervals and thresholds
  fig_2x2x2_per_dataset_<tag>.png  per-dataset model differences and the H90 band difference
  fig_2x2x2_noise_floor_<tag>.png  observed situation dispersion vs its noise floor, per cell
The datasets shown are whatever the CSVs contain.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = next(p for p in Path(__file__).resolve().parents if (p / "pyproject.toml").exists())
WEEK = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from azt1d import plotting  # noqa: E402

C = {"CNN-LSTM": plotting.CATEGORICAL[0], "temporal MLP": plotting.CATEGORICAL[1]}
MODELS = ["CNN-LSTM", "temporal MLP"]
GROUPS = ["worst", "best"]
GLAB = {"worst": "worst-controlled third", "best": "best-controlled third"}
LABEL = {"azt1d": "AZT1D", "hupa_ucm": "HUPA-UCM", "ohiot1dm": "OhioT1DM", "all": "all datasets"}
MEAS = {"avg_distance": ("Average coverage distance", "points from 80%"),
        "situation_distance": ("Per-situation coverage distance", "points from 80% (mean over situations)"),
        "rmse": ("Point forecast RMSE", "mg/dL"), "width": ("Mean band width", "mg/dL"),
        "coverage": ("Overall coverage", "%")}


def lab(d):
    return LABEL.get(d, d.replace("panel60:", "").replace("panel:", ""))


def err(est, lo, hi):
    """Error-bar lengths, clipped at 0: for a folded measure (an absolute distance) the bootstrap percentile
    interval can sit beside the point estimate, so the bar shows the interval and the point is drawn as is."""
    est, lo, hi = (np.asarray(v, float) for v in (est, lo, hi))
    return [np.maximum(est - lo, 0), np.maximum(hi - est, 0)]


def errbar(ax, x, r, color, marker="o", filled=True, label=None):
    ax.vlines(x, r.lo, r.hi, color=color, lw=1.6)
    ax.plot([x], [r.estimate], marker, ms=7, color=color, mfc=color if filled else plotting.SURFACE, mew=1.6, label=label)


def fig_cells(cells, out, tag, n_ds):
    c = cells[(cells.scheme == "within") & (cells.scope == "all")]
    fig, axes = plt.subplots(2, 4, figsize=(16, 7.6), sharex=True)
    for i, band in enumerate(["GARCH", "situation"]):
        meas = ["avg_distance", "situation_distance", "rmse" if band == "GARCH" else "coverage", "width"]
        for j, m in enumerate(meas):
            ax = axes[i, j]
            for k, mod in enumerate(MODELS):
                for gi, g in enumerate(GROUPS):
                    r = c[(c.model == mod) & (c.group == g) & (c.band == band) & (c.measure == m)].iloc[0]
                    errbar(ax, gi + (k - 0.5) * 0.22, r, C[mod], label=mod if (gi == 0 and i == 0 and j == 0) else None)
            ax.set_xticks([0, 1], [GLAB[g].replace(" third", "\nthird") for g in GROUPS])
            ax.set_xlim(-0.5, 1.5)
            band_name = "GARCH band (main)" if band == "GARCH" else "situation-aware band (secondary)"
            ax.set_title(f"{MEAS[m][0]}\n{band_name}", loc="left", fontsize=10)
            ax.set_ylabel(MEAS[m][1], fontsize=9)
            if m in ("avg_distance", "situation_distance"):
                ax.set_ylim(bottom=0)
            if m == "coverage":
                ax.axhline(80, color=plotting.INK_MUTED, lw=1, ls="--")
    axes[0, 0].legend(frameon=False, fontsize=9, loc="upper left")
    fig.suptitle(f"2x2x2: two forecasters x two patient groups, every measure (test windows, {n_ds} datasets combined, "
                 "80% bands, 95% patient-bootstrap intervals; one training seed, preliminary)", x=0.01, ha="left", fontsize=11)
    fig.text(0.01, 0.005, "Groups: time in range 70 to 180 mg/dL on each patient's training portion, bottom vs top third within each dataset. "
             "RMSE (top) is the same for both bands; the bottom row shows overall coverage instead (dashed line: 80% target).", fontsize=8, color=plotting.INK_SECONDARY)
    fig.tight_layout(rect=(0, 0.02, 1, 0.97))
    fig.savefig(out / f"fig_2x2x2_cells_{tag}.png", dpi=150)
    plt.close(fig)


def fig_disagree(diffs, out, tag, n_ds):
    d = diffs[(diffs.scheme == "within") & (diffs.scope == "all")].fillna({"group": "", "model": "", "band": ""})
    fig, axes = plt.subplots(1, 3, figsize=(17, 5.6), gridspec_kw={"width_ratios": [1.3, 0.8, 1.3]})

    def row(kind, meas, group="", model="", band="GARCH"):
        return d[(d.kind == kind) & (d.measure == meas) & (d.group == group) & (d.model == model) & (d.band == band)].iloc[0]

    # (a) model differences, avg vs per-situation, by group
    ax = axes[0]
    labels = []
    y = 0
    for g in GROUPS:
        for m, col, thr in [("avg_distance", plotting.INK_MUTED, 1), ("situation_distance", plotting.CATEGORICAL[2], 2)]:
            r = row("model: MLP - CNN-LSTM", m, group=g)
            ax.errorbar([r.estimate], [y], xerr=err([r.estimate], [r.lo], [r.hi]), fmt="o", color=col, ms=7, capsize=3, elinewidth=1.6)
            labels.append(f"{GLAB[g]}\n{MEAS[m][0].lower()}")
            y += 1
        y += 0.5
    yt = [0, 1, 2.5, 3.5]
    ax.set_yticks(yt, labels, fontsize=8.5)
    ax.invert_yaxis()
    ax.axvline(0, color=plotting.BASELINE, lw=1.2)
    for v, ls in [(1, ":"), (-1, ":"), (2, "--"), (-2, "--")]:
        ax.axvline(v, color=plotting.INK_MUTED, lw=0.9, ls=ls)
    ax.set_xlabel("temporal MLP minus CNN-LSTM (points)")
    ax.set_title("H87: model difference, average vs per-situation\n(dotted: 1-point line for average, dashed: 2-point line for per-situation)",
                 loc="left", fontsize=10)

    # (b) model differences in RMSE by group (own axis: mg/dL)
    ax = axes[1]
    for i, g in enumerate(GROUPS):
        r = row("model: MLP - CNN-LSTM", "rmse", group=g)
        ax.errorbar([r.estimate], [i], xerr=err([r.estimate], [r.lo], [r.hi]), fmt="s", color=plotting.CATEGORICAL[6], ms=7, capsize=3, elinewidth=1.6)
    ax.set_yticks([0, 1], [GLAB[g] for g in GROUPS], fontsize=8.5)
    ax.set_ylim(-0.6, 1.6)
    ax.invert_yaxis()
    ax.axvline(0, color=plotting.BASELINE, lw=1.2)
    ax.set_xlabel("temporal MLP minus CNN-LSTM RMSE (mg/dL)")
    ax.set_title("H89: RMSE difference\n(compare its sign with the\nper-situation difference at left)", loc="left", fontsize=10)

    # (c) group gaps per model
    ax = axes[2]
    labels, y = [], 0
    for mod in MODELS:
        for m, col in [("avg_distance", plotting.INK_MUTED), ("situation_distance", plotting.CATEGORICAL[2])]:
            r = row("group: worst - best", m, model=mod)
            ax.errorbar([r.estimate], [y], xerr=err([r.estimate], [r.lo], [r.hi]), fmt="o", color=col, ms=7, capsize=3, elinewidth=1.6)
            labels.append(f"{mod}\n{MEAS[m][0].lower()}")
            y += 1
        y += 0.5
    ax.set_yticks(yt, labels, fontsize=8.5)
    ax.invert_yaxis()
    ax.axvline(0, color=plotting.BASELINE, lw=1.2)
    for v, ls in [(1, ":"), (-1, ":"), (2, "--")]:
        ax.axvline(v, color=plotting.INK_MUTED, lw=0.9, ls=ls)
    ax.set_xlabel("worst-controlled minus best-controlled third (points)")
    ax.set_title("H88: patient-group gap, average vs per-situation\n(dotted: 1-point line, dashed: +2-point line)", loc="left", fontsize=10)

    fig.suptitle(f"Where the measures disagree (GARCH band, {n_ds} datasets combined, 95% paired patient-bootstrap intervals; preliminary)",
                 x=0.01, ha="left", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(out / f"fig_2x2x2_disagree_{tag}.png", dpi=150)
    plt.close(fig)


def fig_per_dataset(diffs, out, tag):
    d = diffs[diffs.scheme == "within"].fillna({"group": "", "model": "", "band": ""})
    scopes = [s for s in dict.fromkeys(d.scope) if s != "all"] + ["all"]
    fig, axes = plt.subplots(1, 3, figsize=(18, 6.4), sharey=True)
    ys = np.arange(len(scopes))
    panels = [("model: MLP - CNN-LSTM", "situation_distance", "Per-situation distance,\ntemporal MLP minus CNN-LSTM (points)", "group"),
              ("model: MLP - CNN-LSTM", "rmse", "RMSE,\ntemporal MLP minus CNN-LSTM (mg/dL)", "group"),
              ("band: situation - GARCH", "situation_distance", "H90: per-situation distance,\nsituation band minus GARCH (points), all patients", "model")]
    for ax, (kind, meas, title, by) in zip(axes, panels):
        if by == "group":
            series = [(g, dict(group=g, band="GARCH"), [plotting.CATEGORICAL[3], plotting.CATEGORICAL[4]][i], GLAB[g]) for i, g in enumerate(GROUPS)]
        else:
            series = [(m, dict(group="all", model=m), C[m], m) for m in MODELS]
        for k, (_, sel, col, lbl) in enumerate(series):
            q = d[(d.kind == kind) & (d.measure == meas)]
            for key, val in sel.items():
                q = q[q[key] == val]
            q = q.set_index("scope").reindex(scopes)
            off = (k - 0.5) * 0.3
            ax.errorbar(q.estimate, ys + off, xerr=err(q.estimate, q.lo, q.hi), fmt="o", color=col, ms=6,
                        capsize=2.5, elinewidth=1.4, label=lbl)
        ax.axvline(0, color=plotting.BASELINE, lw=1.2)
        ax.axhline(len(scopes) - 1.5, color=plotting.GRIDLINE, lw=1)
        ax.set_title(title, loc="left", fontsize=10)
        ax.legend(frameon=False, fontsize=8.5, loc="lower right")
    axes[0].set_yticks(ys, [lab(s) for s in scopes])
    axes[0].invert_yaxis()
    fig.suptitle("Per dataset: is a combined result carried by one dataset? (GARCH band unless stated; 95% patient-bootstrap intervals; about 7 patients per group per dataset)",
                 x=0.01, ha="left", fontsize=11)
    n_out = int((~diffs.point_in_ci).sum()) if "point_in_ci" in diffs else 0
    fig.text(0.01, 0.005, "Coverage distances are absolute values, so a percentile bootstrap interval can sit just beside its point "
             f"({n_out} of {len(diffs)} saved differences; see point_in_ci in the diffs CSV).", fontsize=8, color=plotting.INK_SECONDARY)
    fig.tight_layout(rect=(0, 0.025, 1, 0.95))
    fig.savefig(out / f"fig_2x2x2_per_dataset_{tag}.png", dpi=150)
    plt.close(fig)


def fig_floor(cells, out, tag, n_ds):
    c = cells[(cells.scheme == "within") & (cells.scope == "all") & (cells.measure == "situation_distance") & cells.group.isin(GROUPS)]
    fig, ax = plt.subplots(figsize=(10, 5))
    rows = [(b, m, g) for b in ["GARCH", "situation"] for m in MODELS for g in GROUPS]
    for i, (b, m, g) in enumerate(rows):
        r = c[(c.band == b) & (c.model == m) & (c.group == g)].iloc[0]
        ax.plot([i, i], [r.floor_mean, r.dispersion], color=C[m], lw=2)
        ax.plot(i, r.dispersion, "o", color=C[m], ms=8, label="observed dispersion" if i == 0 else None)
        ax.plot(i, r.floor_mean, "_", color=plotting.INK_PRIMARY, ms=16, mew=2, label="noise floor (mean of shifts)" if i == 0 else None)
        ax.plot(i, r.estimate, "x", color=plotting.INK_MUTED, ms=7, mew=1.5, label="per-situation distance from 80%" if i == 0 else None)
    ax.set_xticks(range(len(rows)), [f"{'GARCH' if b == 'GARCH' else 'situation'}\n{m}\n{g}" for b, m, g in rows], fontsize=7.5)
    ax.set_ylim(bottom=0)
    ax.set_ylabel("points")
    ax.set_title(f"Per-situation unevenness vs what sampling noise alone gives ({n_ds} datasets combined; line colour = model)", loc="left", fontsize=10)
    ax.legend(frameon=False, fontsize=8.5)
    fig.tight_layout()
    fig.savefig(out / f"fig_2x2x2_noise_floor_{tag}.png", dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="10ds")
    ap.add_argument("--results", default=str(WEEK / "results"))
    ap.add_argument("--figures", default=str(WEEK / "figures"))
    a = ap.parse_args()
    res, out = Path(a.results), Path(a.figures)
    out.mkdir(parents=True, exist_ok=True)
    plotting.apply_style()
    cells = pd.read_csv(res / f"cells_2x2x2_{a.tag}.csv")
    diffs = pd.read_csv(res / f"diffs_2x2x2_{a.tag}.csv")
    n_ds = cells[cells.scope != "all"].scope.nunique()
    fig_cells(cells, out, a.tag, n_ds)
    fig_disagree(diffs, out, a.tag, n_ds)
    fig_per_dataset(diffs, out, a.tag)
    fig_floor(cells, out, a.tag, n_ds)
    print("figures written to", out)


if __name__ == "__main__":
    main()
