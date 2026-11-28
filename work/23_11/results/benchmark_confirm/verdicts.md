# Benchmark confirmation (phase 2): verdicts on H95 to H98

Run once on 2026-11-28 with `work/23_11/scripts/benchmark_confirm.py` (28 s including the linear-extrapolation frame build). The script was then rerun once only to fix the figure legend; the saved [benchmark_confirm.log](benchmark_confirm.log) is from that rerun (7 s, frames already cached) and its CSV was byte-identical. Hypotheses and rules as pre-registered in `work/HYPOTHESES.md` (commit 6ddfe49); plan in [../../docs/benchmark_exploration_plan.md](../../docs/benchmark_exploration_plan.md). Numbers come from [comparisons.csv](comparisons.csv) (combined) and [per_study.csv](per_study.csv); exploration numbers from [../benchmark_explore/comparisons.csv](../benchmark_explore/comparisons.csv).

**Confirmation set:** the 280 panel60 patients not in the original 153-patient panel: Loop, DCLP3, DCLP5, PEDAP, Flair, IOBP2, ReplaceBG, 40 each (BrisT1D has none). All patients, standard 25-situation grid (24 of 25 situations have at least 30 test windows). 709,917 test windows. 80% bands calibrated on the validation windows of each study's new patients, scored on test windows only. Patient-level cluster bootstrap within study, 1000 resamples, seed 28112027, one set of draws shared by every forecaster and band (paired). 95% percentile intervals. Differences are A minus B, in percentage points of coverage (RMSE and width in mg/dL). **One training seed per patient (temporal MLP `panel60_<Src>_temporal_mlp_rep`), so these results are preliminary.**

**Rule (the same for all four, quoted from the register):** "Supported if the per-situation distance differs by at least 2 points with a 95% interval excluding 0 while the average distance does not separate (difference under 1 point or interval including 0); not supported otherwise." For H98: "Supported (the check passes) if situation-only by the H95 rule."

## Summary

| | pair (A vs B) | exploration, per-situation / average (215 patients) | confirmation, per-situation (95% CI) | confirmation, average (95% CI) | class | verdict |
|---|---|---|---|---|---|---|
| H95 | temporal MLP vs linear extrapolation 30 min, both per-patient conformal | -7.82 (-8.58 to -6.92) / +0.28 (-0.73 to +1.18) | -6.70 (-7.43 to -6.04) | +1.25 (+0.23 to +1.70) | both | **not supported** |
| H96 | per-patient conformal vs patient-scaled situation, temporal MLP | +5.61 (+5.07 to +5.89) / -0.22 (-0.50 to +0.10) | +5.47 (+5.12 to +5.73) | +0.00 (-0.23 to +0.25) | situation-only | **supported** (partly by construction) |
| H97 | pooled conformal vs situation (Mondrian), temporal MLP | +7.25 (+6.34 to +7.46) / -0.29 (-0.46 to +0.56) | +7.25 (+6.75 to +7.50) | -0.11 (-0.33 to +0.15) | situation-only | **supported** (partly by construction; one side not unseen) |
| H98 | GARCH x1.5 at both extremes vs plain GARCH, temporal MLP (known-answer check) | +2.34 (+1.90 to +2.85) / +0.00 (-0.10 to +0.13) | +2.76 (+2.40 to +3.13) | +0.01 (-0.10 to +0.12) | situation-only | **supported** (check passes) |

Figure: [fig_explore_vs_confirm.png](fig_explore_vs_confirm.png) (both measures, exploration vs confirmation, with intervals and the 2-point and 1-point thresholds).

## H95: temporal MLP vs 30-minute linear extrapolation (per-patient conformal)

- Rule: supported if per-situation |diff| >= 2 with CI excluding 0 and average |diff| < 1 or CI including 0.
- Exploration (all patients, 215): per-situation -7.82 (-8.58 to -6.92), average +0.28 (-0.73 to +1.18); situation-only in 11 of 11 strata.
- Confirmation (280 patients): per-situation **-6.70 (-7.43 to -6.04)**, average **+1.25 (+0.23 to +1.70)**. The per-situation part holds, but the average distance also separates (difference over 1 point, interval excluding 0), so the class is "both".
- **Verdict: not supported.** The MLP's per-patient conformal band under-covers on these patients (overall coverage 78.70%, average distance 1.30) while the linear extrapolation's band is on target (80.05%, distance 0.05); in the exploration the two were 79.39% and 80.33%. The point estimate (+1.25) is close to the 1-point threshold, but the rule is strict.
- RMSE difference (MLP minus linear extrapolation): **-22.31 mg/dL (95% CI -23.12 to -21.42)**; 41.74 vs 64.05 mg/dL (exploration -21.11, CI -22.33 to -19.87). Point accuracy separates the pair by a wide margin, so even a pass would not have shown something the usual point measure misses. Width difference -37.11 mg/dL (-38.64 to -35.52).
- Per study (each study alone, its own bootstrap): situation-only in 7 of 7. The combined average separates although no single study does: each study's average difference has an interval including 0, and pooling 280 patients narrows the interval.

| study | n | avg diff (95% CI) | per-situation diff (95% CI) | RMSE diff | class |
|---|---|---|---|---|---|
| Loop | 40 | +0.66 (-0.67 to +1.99) | -6.71 (-8.39 to -5.05) | -20.82 | situation-only |
| DCLP3 | 40 | +0.84 (-0.86 to +1.88) | -7.13 (-9.18 to -5.35) | -19.95 | situation-only |
| DCLP5 | 40 | -1.21 (-1.96 to +1.02) | -6.13 (-7.38 to -4.58) | -23.79 | situation-only |
| PEDAP | 40 | +0.09 (-1.21 to +1.35) | -6.65 (-7.72 to -5.46) | -28.35 | situation-only |
| Flair | 40 | +1.90 (-0.41 to +2.94) | -5.74 (-7.92 to -3.64) | -23.33 | situation-only |
| IOBP2 | 40 | +1.81 (-0.13 to +3.22) | -6.67 (-8.95 to -4.98) | -23.40 | situation-only |
| ReplaceBG | 40 | -0.13 (-2.08 to +2.27) | -8.33 (-10.09 to -6.35) | -14.76 | situation-only |

## H96: per-patient conformal vs patient-scaled situation band (temporal MLP)

- Exploration: per-situation +5.61 (+5.07 to +5.89), average -0.22 (-0.50 to +0.10); situation-only in 9 of 11 strata.
- Confirmation: per-situation **+5.47 (+5.12 to +5.73)**, average **+0.00 (-0.23 to +0.25)**. Per-situation distance 7.37 (per-patient conformal) vs 1.90 (patient-scaled situation); both bands at 78.70% overall coverage. Width difference +0.06 mg/dL (-0.56 to +0.64).
- **Verdict: supported.** Caveat from the register: the patient-scaled situation band is calibrated on the same 25-situation grid the measure scores, so this separation is partly built in.
- Per study: situation-only in 7 of 7.

| study | n | avg diff (95% CI) | per-situation diff (95% CI) | class |
|---|---|---|---|---|
| Loop | 40 | +0.42 (-0.37 to +1.18) | +6.72 (+5.25 to +7.12) | situation-only |
| DCLP3 | 40 | +0.13 (-0.60 to +0.76) | +6.38 (+5.25 to +6.94) | situation-only |
| DCLP5 | 40 | -0.36 (-0.81 to +0.68) | +4.82 (+3.75 to +5.14) | situation-only |
| PEDAP | 40 | -0.33 (-0.83 to +0.46) | +4.88 (+3.68 to +5.03) | situation-only |
| Flair | 40 | +0.41 (-0.27 to +1.20) | +5.82 (+4.06 to +6.35) | situation-only |
| IOBP2 | 40 | -0.03 (-0.63 to +0.51) | +5.03 (+3.83 to +5.86) | situation-only |
| ReplaceBG | 40 | -0.23 (-0.79 to +0.41) | +3.85 (+2.48 to +4.75) | situation-only |

## H97: pooled conformal vs situation (Mondrian) band (temporal MLP)

- Exploration: per-situation +7.25 (+6.34 to +7.46), average -0.29 (-0.46 to +0.56); situation-only in 7 of 11 strata.
- Confirmation: per-situation **+7.25 (+6.75 to +7.50)**, average **-0.11 (-0.33 to +0.15)**. Per-situation distance 8.70 (pooled conformal) vs 1.44 (situation band); overall coverage 78.97% vs 78.86%. Width difference +0.71 mg/dL (+0.06 to +1.32).
- **Verdict: supported.** Caveats from the register: (1) the situation band is calibrated on the scoring grid, so the separation is partly built in; (2) the situation band's side is not unseen: it was scored on these same 280 patients for H94, and its numbers here match H94's exactly (per-situation distance 1.44, average distance 1.14, coverage 78.86%, 709,917 windows). Pooled conformal was not scored on them before.
- Per study: situation-only in 7 of 7.

| study | n | avg diff (95% CI) | per-situation diff (95% CI) | class |
|---|---|---|---|---|
| Loop | 40 | +0.65 (-0.64 to +1.26) | +9.96 (+7.28 to +10.26) | situation-only |
| DCLP3 | 40 | +0.12 (-0.35 to +0.80) | +7.83 (+6.23 to +8.43) | situation-only |
| DCLP5 | 40 | +0.06 (-0.99 to +1.37) | +5.41 (+4.35 to +5.76) | situation-only |
| PEDAP | 40 | -0.32 (-0.70 to +0.91) | +6.05 (+4.53 to +6.62) | situation-only |
| Flair | 40 | +0.27 (-0.25 to +0.76) | +6.46 (+4.68 to +7.00) | situation-only |
| IOBP2 | 40 | -0.03 (-0.65 to +0.81) | +7.39 (+5.56 to +8.23) | situation-only |
| ReplaceBG | 40 | -0.65 (-1.07 to +0.88) | +5.48 (+3.62 to +6.32) | situation-only |

## H98: known-answer check (GARCH x1.5 at both glucose extremes vs plain GARCH, temporal MLP)

- Exploration: per-situation +2.34 (+1.90 to +2.85), average +0.00 (-0.10 to +0.13); situation-only in 8 of 11 strata.
- Confirmation: per-situation **+2.76 (+2.40 to +3.13)**, average **+0.01 (-0.10 to +0.12)**. Narrowing factor outside the widened situations, fitted on validation windows: 0.956 to 0.978 across studies. Overall coverage 80.57% vs 80.56%; width difference +3.43 mg/dL (+2.98 to +3.90).
- **Verdict: supported (the check passes).** The measure has the power, on these patients, to see a planted 1.5x mis-scaling at both glucose extremes that leaves overall coverage unchanged. The register's other known-answer result still applies: a milder 1.3x mis-scaling in the hypo situations only was not seen in the exploration.
- Per study: situation-only in 6 of 7; DCLP3 falls just under the 2-point threshold (+1.76, CI +1.13 to +2.76, class "neither").

| study | n | avg diff (95% CI) | per-situation diff (95% CI) | class |
|---|---|---|---|---|
| Loop | 40 | -0.01 (-0.17 to +0.20) | +2.36 (+1.55 to +3.29) | situation-only |
| DCLP3 | 40 | +0.18 (-0.25 to +0.40) | +1.76 (+1.13 to +2.76) | neither |
| DCLP5 | 40 | +0.15 (-0.21 to +0.57) | +2.60 (+1.48 to +3.20) | situation-only |
| PEDAP | 40 | -0.15 (-0.33 to +0.17) | +2.57 (+1.89 to +3.05) | situation-only |
| Flair | 40 | +0.09 (-0.26 to +0.29) | +3.13 (+1.87 to +3.76) | situation-only |
| IOBP2 | 40 | -0.05 (-0.31 to +0.26) | +2.41 (+1.31 to +3.16) | situation-only |
| ReplaceBG | 40 | -0.14 (-0.49 to +0.40) | +2.78 (+1.91 to +3.60) | situation-only |

## Secondary: 3x3 and 7x7 scoring grids (not part of any verdict)

Same bands, only the measure's situations change (3x3: levels <70, 70 to 180, >180, change -10 / +10; 7x7: the H83 grid). The average distance does not depend on the grid.

| | 3x3 per-situation, exploration | 3x3 per-situation, confirmation (95% CI) | class | 7x7 per-situation, exploration | 7x7 per-situation, confirmation (95% CI) | class |
|---|---|---|---|---|---|---|
| H95 | -5.10 | -4.35 (-5.49 to -3.28) | both | -7.49 | -6.13 (-7.08 to -5.40) | both |
| H96 | +3.46 | +3.95 (+3.44 to +4.29) | situation-only | +5.50 | +5.43 (+5.01 to +5.71) | situation-only |
| H97 | +4.61 | +5.10 (+4.63 to +5.48) | situation-only | +6.99 | +7.08 (+6.60 to +7.46) | situation-only |
| H98 | +1.90 | +2.54 (+1.68 to +3.26) | situation-only | +1.84 | +2.58 (+2.17 to +3.01) | situation-only |

The grid-calibrated pairs (H96, H97) keep a separation of 4 to 7 points on grids their bands were not calibrated on, smaller on the coarse 3x3 grid. So the separation is not only an artifact of scoring on the calibration grid, though the 3x3 and 7x7 grids overlap the 25-situation grid heavily (same kind of level and trend cuts), so this check is partial.

## Notes

- The linear-extrapolation frames were built as in the exploration (`benchmark_explore.baseline_frames`, on the windows of the CNN-LSTM `panel60_<Src>_cnn_lstm_rep` run, with GARCH refitted per patient on its own validation residuals). Test windows are identical to the MLP's in every study. Validation windows are 12 fewer per patient (480 per study) because rebuilding the frames drops each patient's first 12 validation windows again (the GARCH information lag); the exploration's linear-extrapolation frames have the same 12-per-patient drop. This touches calibration only, not scoring.
- `benchmark_explore.py` got two behaviour-preserving arguments (`src_run` in `baseline_frames`, `loader` in `counts_for`). Rerunning its scoring after the change reproduced `comparisons.csv` exactly (all 1,285 rows and 48 columns equal).
- Each hypothesis was tested once on the confirmation set; nothing that affects a number was changed after the run. The 'WARNING ... windows differ' lines in the log are the 12-per-patient validation-window difference described above.
- One training seed per patient for the temporal MLP; linear extrapolation and all bands are deterministic. Preliminary.
