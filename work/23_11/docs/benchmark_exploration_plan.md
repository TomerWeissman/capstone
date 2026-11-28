# Benchmark exploration plan (phase 1)

Written 2026-11-28, before any new scoring. Committed before `benchmark_explore.py` is run, so every comparison, threshold and the selection rule below are fixed in advance.

## Question

Does the per-situation coverage measure tell genuinely different probabilistic forecasters apart in cases where the usual average-coverage measure does not? H87 and H91 tested this for two near-identical models (CNN-LSTM vs temporal MLP of the same size) and were not supported. Those verdicts stand. This study widens the set of forecasters and bands, explores on one set of patients, and confirms on another set that no new model in this phase has touched.

A probabilistic forecaster here is a point forecaster plus a band method. All bands are 80%, calibrated on the validation windows of each dataset, scored on test windows only.

## Two sets of patients

- **Exploration set:** the 11 development and panel datasets already scored in the 2x2x2 run: AZT1D (25 patients), HUPA-UCM (25), OhioT1DM (12), and the 8 MetaboNet panel studies Loop, DCLP3, DCLP5, PEDAP, Flair, IOBP2, ReplaceBG (20 each) and BrisT1D (13). 215 patients. Only cached frames and checkpoints are used, plus two baselines computed without training and the pooled model's inference on the panel (below).
- **Confirmation set:** the 280 panel60 patients not in the original 153-patient panel (`data/processed/metabonet_panel60`, 40 in each of DCLP3, DCLP5, Flair, IOBP2, Loop, PEDAP, ReplaceBG). In this phase no new forecaster, band or stratification is computed on them and no panel60 file is opened by `benchmark_explore.py`. (The CNN-LSTM and temporal MLP for these patients were trained and scored for H91 to H94 earlier today, with the GARCH and situation bands only.)

## The separation criterion (from H87)

For a pair (A, B), with differences A minus B, on test windows of the pair's datasets combined, in one stratum:

- **average separates**: the average coverage distance |overall coverage - 80%| differs by at least 1 point and its 95% interval excludes 0.
- **per-situation separates**: the per-situation coverage distance (mean |coverage - 80%| over the situations with at least 30 test windows, as `group_bands.cov_err`) differs by at least 2 points and its 95% interval excludes 0.

Each comparison falls in exactly one class:

- **situation-only** (the H87 criterion, a "hit"): per-situation separates and average does not (|avg diff| under 1 point, or its interval includes 0).
- **average-only** (the reverse): average separates and per-situation does not.
- **both**, and **neither**.

Also recorded for every comparison, for context: RMSE difference (point forecast, before the GARCH mean shift) and mean band width difference, each with its interval.

Intervals: patient-level cluster bootstrap, 1000 resamples, seed 28112026 (this script only). Patients are resampled within each dataset and within each stratum, so the dataset mix is fixed. One set of draws is shared by every forecaster and band, so each pair is paired. Percentile intervals. A first quick pass with 200 resamples may be run to check the plumbing; the selection uses only the 1000-resample run.

## a. Point forecasters

From what is on disk (`data/processed/frames`, `data/processed/checkpoints`):

| Id | Forecaster | Source | Datasets (patients) |
|---|---|---|---|
| F1 | per-patient CNN-LSTM v0 | cached frames `cnn_lstm_v0` family | all 11 (215) |
| F2 | per-patient temporal MLP v0 | cached frames `temporal_mlp_v0` family | all 11 (215) |
| F3 | per-patient CNN-Transformer v0 | cached frames `cnn_transformer_v0` | AZT1D, OhioT1DM (37) |
| F4 | pooled CNN-LSTM (one model trained on the 8 panel studies, `pooled_panel_cnn_lstm`, 12_10) | cached frames for AZT1D, HUPA-UCM, OhioT1DM; panel frames built by inference with the saved model (no training) | all 11 (215) if the panel build works and its windows match F1's; otherwise AZT1D, HUPA-UCM, OhioT1DM (62) |
| F5 | 5-member deep ensemble mean (`ensemble5`, 12_10) | cached frames | AZT1D, HUPA-UCM (50) |
| F6 | CNN-LSTM v0 seed 2 (same model, other training seed) | cached frames `cnn_lstm_v0_seed2` | AZT1D, OhioT1DM (37) |
| F7 | persistence: last glucose carried forward, pred = glucose at issue time | computed from F1's windows | all 11 (215) |
| F8 | linear extrapolation of the last 30 minutes, pred = g_now + 2 (g_now - g_30min_ago), clipped to 40 to 400 | computed from F1's windows | all 11 (215) |
| Q | conformalized quantile CNN-LSTM (CQR, 10/50/90% heads, 12_10 `quantile_net_preds.parquet`); a forecaster and band in one | cached predictions | AZT1D, HUPA-UCM (50) |

F7 and F8 use exactly F1's validation and test windows (same issue times and targets); their GARCH scale is fitted on their own validation residuals per patient with `uq_frames.subject_frames`, as for every other forecaster. Notes: F4 is not trained on AZT1D, HUPA-UCM or OhioT1DM patients; on the panel studies it was trained on the same patients' training windows (test windows unseen). AZT1D and HUPA-UCM F1 models used seed 0 for every patient (known, see the week README).

## b. Band methods

All 7 methods in `src/azt1d/group_bands.py` METHODS: B1 pooled conformal, B2 per-patient conformal, B3 GARCH, B4 situation (Mondrian), B5 GARCH x situation, B6 patient-scaled situation, B7 patient x situation cells. Plus, on F5 only, the two round18 ensemble bands: E1 ensemble mean +/- z SD and E2 ensemble normalized conformal. Plus Q (CQR) as its own band.

B4 to B7 are calibrated on the same 25 situations the standard per-situation measure scores. A separation involving them is partly by construction; such comparisons are flagged `grid_calibrated` in the CSV. The 3x3 and 7x7 scoring grids (section d) are the check against this.

## c. Known-answer checks

- **KA1, hypo widened:** GARCH half-width times 1.3 in the hypo situations (level under 70 mg/dL, 5 of 25 situations) and times c elsewhere, with c < 1 chosen per dataset on validation windows (bisection) so that validation coverage equals plain GARCH's. Compared with plain GARCH. Expected: situation-only.
- **KA2, extremes widened:** the same with times 1.5 in the under-70 and 250-and-over situations (10 of 25). Expected: situation-only.
- **KA3, uniform widening (reverse check):** GARCH half-width times 1.15 everywhere. Expected: average separates (average-only or both).
- **Seed control:** F6 vs F1 (same model, other seed), with GARCH and with per-patient conformal. Expected: neither.

KA1 to KA3 are run on F1 and on F2.

If KA1 and KA2 do not come out situation-only, the measure lacks the power to see a mis-scaling of that size on these datasets, and the summary says so. If the seed control separates, any hit of the same size is suspect.

## d. Stratifications (all on each patient's training portion, the first 64% of rows)

Patient strata, thirds taken within each dataset (`rank(method="first")`, as in `score_2x2x2.tir_table`):

1. `all` patients
2. `tir_worst`, 3. `tir_best`: time in range 70 to 180, bottom and top thirds (as H87)
4. `tbr_high`, 5. `tbr_low`: time below 70, top and bottom thirds
6. `cv_high`, 7. `cv_low`: glucose coefficient of variation (SD / mean), top and bottom thirds
8. `children` (age under 18), 9. `adults` (18 and over): panel studies only (age from `data/processed/metabonet_panel/metadata.csv`); for pairs without panel datasets these two strata are not run

Scoring grid variants, `all` patients only (the bands themselves are unchanged; only the measure's situations change):

10. `grid3x3`: levels <70, 70 to 180, >180; 30-minute change < -10, -10 to 10, > 10 (H83)
11. `grid7x7`: levels 70, 100, 140, 180, 250, 300; changes -40, -20, -10, 10, 20, 40 (H83)

Strata 1 to 9 use the standard 25-situation grid.

## e. Pairs

Each pair is scored on the datasets where both members exist; n patients recorded per comparison.

**(i) Different point forecasters, same band.** All 21 pairs among F1, F2, F3, F4, F5, F7, F8, with band B3 GARCH and with band B2 per-patient conformal: 42 pair-bands.

**(ii) Different band methods.**
- All 21 pairs of B1 to B7 on F1, on F2 and on F7: 63.
- On F5: E1 vs E2, and each of E1, E2 vs B2, B3, B4: 7.
- Q (CQR) vs F1 with B2, B3, B4: 3.
- 73 pair-bands.

**(iii) Known-answer.** KA1, KA2, KA3 vs GARCH on F1 and F2 (6); seed control F6 vs F1 with B3 and B2 (2). 8 pair-bands.

## f. Multiplicity

Number of comparisons (pair-band x stratum), if F4 covers all 11 datasets:

- (i): 20 pair-bands with panel datasets (pairs among F1, F2, F4, F7, F8) x 11 strata = 220; 22 pair-bands involving F3 or F5 (no panel data) x 9 strata = 198. Total 418.
- (ii): 63 x 11 = 693; 7 x 9 = 63; 3 x 9 = 27. Total 783.
- (iii): 6 x 11 = 66; 2 x 9 = 18. Total 84.
- **All: 1,285 comparisons**, of which 1,201 are candidates (categories i and ii).

If F4 stays on 3 datasets, 8 of the (i) pair-bands lose the 2 age strata: 1,269 in all. The script prints the realised count. Every exploration result is labelled exploratory and reported as hits out of tries, per category and per stratum. With this many tries some hits are expected by chance, which is why only the confirmation run can support a claim.

## g. Selection rule (fixed now)

At most 3 claims go forward to confirmation:

1. Candidates: category (i) and (ii) comparisons that are situation-only at 1000 resamples. Known-answer and seed-control comparisons are never claims.
2. Rank by |per-situation difference| / (interval upper - lower).
3. Prefer pairs of genuinely different forecasters (different point model and/or different band method) that can be computed or trained on the confirmation set within about 4 hours of CPU in total for all chosen claims. Concretely: a pair counts once (its best-ranked stratum); the top-ranked category (i) candidate is included if one exists and is feasible; the remaining slots go to the next-ranked feasible candidates, at most 2 from one category. A flagged `grid_calibrated` pair is allowed, and if chosen its confirmation also reports the 3x3 and 7x7 grids as secondary readouts (not part of its verdict).

Feasibility on the confirmation set (estimates; the chosen ones get a timed single patient before pre-registration): F1 and F2 exist; F7, F8 and all bands are computed in minutes; F4 is inference only; F3 needs 280 trainings; F5 needs 5 x 280 CNN-LSTM trainings (about 3 hours from the 2,090 s the CNN-LSTM took for 280 patients); F6 and Q need 280 trainings each (about 35 to 40 minutes each).

Correction (2026-11-28, after phase 2): the note above that the CNN-Transformer (F3) "needs 280 trainings" was wrong as a pending item. None of the selected claims (H95 to H98) uses the CNN-Transformer, so it was not needed, was never trained on the confirmation set, and is unused in phase 2.

The confirmation threshold will be the same situation-only criterion, in the same stratum, on the 280 new panel60 patients (7 studies combined, cluster bootstrap within study, 1000 resamples). If no candidate passes, nothing is pre-registered.

## Outputs

`work/23_11/scripts/benchmark_explore.py`; `work/23_11/results/benchmark_explore/`: `comparisons.csv` (one row per comparison), `exploration_summary.md`, 1 or 2 figures, the run log.
