# Forecast vs prediction study: exploration plan (brief 2, step 1)

Written 2026-11-29, before any scoring of the new measures. Committed before the exploration script is written or run, so every measure, class, comparison, stratum, count and the selection rule below are fixed in advance. Template: [benchmark_exploration_plan.md](benchmark_exploration_plan.md) (H95 to H98). The measures and classes in sections 2 and 3 are copied from the brief Tomer approved (`capstone_brief2.md`, kept outside the repo); where this plan adds detail the brief leaves open, it says so in section 9.

## 1. Why

Prof. Watson's design, read literally, has three factors: "a forecast v. prediction measure, a model A v. model B condition, and an interest cut of the data". So far only the prediction side (the 80% band, scored by coverage) has been run (H87 to H98). This study adds the forecast side: the point forecast, scored by RMSE, once pooled in the usual way and once balanced over glucose situations. It does not replace the prediction side; the two are run on the same pairs so they can be set side by side.

Questions:

- Do forecasters (and datasets) differ in where their point forecasts fail, even when their bands are equally honest?
- Does a situation-balanced view change rankings that the usual pooled numbers give?
- Do the forecast family and the prediction family ever disagree about whether two forecasters (or two datasets) differ? That disagreement is the core of the 2x2x2 design.

Protocol as in the benchmark study: explore on the 215 main-run patients (11 datasets), pre-register at most 3 claims by the rule in section 6, confirm once on the 280 new panel60 patients.

## 2. Measures (fixed by the brief)

Common to all four: test windows only, 60-minute horizon (12 steps), the standard 25-situation grid (5 glucose levels x 5 30-minute trends, the frame's `cell` column), 80% bands calibrated on each dataset's validation windows.

**Compared units and the situation set.** A situation measure averages over a set of situations. That set is fixed once per comparison and stratum, from the original (not resampled) data, and is the same for both members of the pair:

- **Model pair** (two forecasters, same band, same patients): the situations with at least 30 test windows for the pair's patients in that stratum, test windows pooled over the pair's datasets. Both members are scored on the same test windows (section 4a), so the count is the same for both.
- **Dataset pair** (one forecaster, two datasets): the situations with at least 30 test windows in each of the two datasets, in that stratum (for example, in the worst-third stratum, at least 30 in dataset A's worst third and at least 30 in dataset B's worst third).

Bootstrap replicates use the same set. If a situation in the set has no windows in a replicate for either member, it is left out of that replicate's mean for both members. The H87 to H98 code instead re-applied the 30-window rule inside each replicate; for model pairs on identical windows the two conventions differ only for situations near 30 windows.

The four measures, for one member (one forecaster on one set of patients):

1. **Forecast, usual: pooled RMSE** (mg/dL). The square root of the mean squared error `(actual - pred)^2` over all test windows of the member's patients in the stratum (pooled over datasets for a model pair). Situations count in proportion to how often they occur.
2. **Forecast, situation-balanced RMSE** (mg/dL). For each situation in the set, the RMSE over that situation's test windows; then the unweighted mean of those per-situation RMSEs, every situation weighted equally. The full per-situation RMSE profile (one value per situation in the set, plus the window counts) is saved for every member and stratum.
3. **Prediction, usual: coverage distance** (points). |overall coverage - 80| of the 80% band over all test windows, in percentage points.
4. **Prediction, situation: per-situation coverage distance** (`cov_err`, points). The mean over the situation set of |coverage in that situation - 80|, as `group_bands.cov_err` and as in H87 to H98 (with the fixed situation set above).

**Bands:** GARCH (main; `group_bands.METHODS["GARCH"]`) and the situation-aware band (secondary; `METHODS["situation (Mondrian)"]`, calibrated per situation on validation windows, at least 100 windows per situation, else the pooled quantile).

**RMSE and the GARCH mean shift.** The GARCH band is centred on `pred + mu` (`group_bands.garch`: centre `t.pred + t.mu`), the situation band on `pred`. RMSE is computed on the point forecast before the shift, `actual - pred` (the frame's `resid`), as in `score_2x2x2.py` (docstring: "RMSE of the point forecast (pred, before the GARCH mean shift)"; code: `sq = resid ** 2`) and in `benchmark_explore.py` (`(t.actual - t.pred) ** 2`). So the two forecast measures do not depend on the band: for a model pair, the forecast-family result is the same with GARCH and with the situation band. Only the prediction family, and so the measure-disagreement flag, changes with the band.

## 3. Classes for a comparison of A vs B (fixed by the brief)

Differences are A minus B. Lower is better for all four measures. Each comparison is classed twice, once per family. For the forecast family "usual" is pooled RMSE and "situation" is situation-balanced RMSE; for the prediction family "usual" is the coverage distance and "situation" is `cov_err`.

Thresholds:

| family | situation measure separates | usual measure does not separate | usual measure separates |
|---|---|---|---|
| forecast | \|diff\| >= 1.0 mg/dL and 95% interval excludes 0 | \|diff\| < 0.5 mg/dL or interval includes 0 | \|diff\| >= 0.5 mg/dL and interval excludes 0 |
| prediction | \|diff\| >= 2 points and interval excludes 0 | \|diff\| < 1 point or interval includes 0 | \|diff\| >= 1 point and interval excludes 0 |

Classes, checked in this order, so each comparison gets exactly one class per family:

1. **reversal**: the usual and the situation measure rank A and B in opposite orders (the two differences have opposite signs) and both intervals exclude 0. No size threshold (as in the brief). The strongest class.
2. **both**: the situation measure separates and the usual measure separates, in the same order.
3. **situation-only**: the situation measure separates and the usual measure does not.
4. **usual-only**: the usual measure separates and the situation measure does not.
5. **neither**: neither separates.

"Separates" for the situation measure means the left column; "does not separate" is its complement.

**Measure disagreement (the 2x2x2 core)**, a flag per comparison (pair, band, stratum): the forecast family separates A and B in the situation sense (class situation-only or reversal) while the prediction family is neither, or the prediction family is situation-only or reversal while the forecast family is neither. Recorded with its direction (forecast-sided or prediction-sided).

Also saved for every comparison, as context only: mean band width difference, overall coverage of each member, the per-situation RMSE and coverage profiles, and the number of situations in the set.

## 4. Comparisons, enumerated and counted in advance

### 4a. Forecasters on the 11 exploration datasets

Checked on 2026-11-29 from the file listing of `data/processed/frames` and the column names of the frames (not their values) and the benchmark exploration log (`results/benchmark_explore/benchmark_explore.log`, line "F4 datasets: [all 11]").

| Id | Forecaster | Run (frames) | Datasets (patients) |
|---|---|---|---|
| F1 | per-patient CNN-LSTM | `cnn_lstm_v0_pseed` (AZT1D) and `hupa_ucm_cnn_lstm_v0_pseed` (HUPA-UCM), from step 0, one seed per patient; `ohiot1dm_cnn_lstm_v0` and `panel_<Src>_cnn_lstm_v0` elsewhere | all 11 (215) |
| F2 | per-patient temporal MLP v0 | `temporal_mlp_v0` family | all 11 (215) |
| F3 | per-patient CNN-Transformer v0 | `cnn_transformer_v0`, `ohiot1dm_cnn_transformer_v0` | AZT1D, OhioT1DM (37) |
| F4 | pooled CNN-LSTM (`pooled_panel_cnn_lstm`, trained on the 8 panel studies' original patients) | `pooled_panel` | all 11 (215) |
| F5 | 5-member deep ensemble mean | `ensemble5` | AZT1D, HUPA-UCM (50) |
| F8 | linear extrapolation of the last 30 minutes, `pred = g_now + 2 (g_now - g_30min_ago)`, clipped to 40 to 400, GARCH fitted on its own validation residuals per patient | `linear30`, built in the benchmark exploration by `benchmark_explore.baseline_frames` on F1's windows | all 11 (215) |

Ids follow the benchmark study. Not used: persistence (F7; not in the brief) and the CQR quantile model (a band method, not a forecaster with a separate band). F6 (CNN-LSTM v0 seed 2, AZT1D and OhioT1DM) is used only as a seed control (section 4e).

Step 0 dependency: scoring starts only after the step 0 `_pseed` frames for AZT1D and HUPA-UCM exist. The `linear30` frames for these two datasets were built on the v0 CNN-LSTM's windows; the script checks that their test windows (subject_id, issue_time) equal those of the `_pseed` frames and rebuilds them on the `_pseed` windows if not.

Same windows for a model pair: both members are scored on the test windows they share, matched on (subject_id, issue_time). Bands are still calibrated on each member's own validation windows. The script logs, per pair and dataset, how many test windows were dropped by the match (expected 0 for frames from the same windowing, as the exploration's F4 check found for the panel).

### 4b. Model pairs

All pairs among F1, F2, F3, F4, F5, F8: 15 pairs, each scored on the datasets where both members exist.

| pairs | datasets (patients) | count |
|---|---|---|
| F1-F2, F1-F4, F1-F8, F2-F4, F2-F8, F4-F8 | all 11 (215) | 6 |
| F3 with F1, F2, F4, F8 | AZT1D, OhioT1DM (37) | 4 |
| F5 with F1, F2, F4, F8 | AZT1D, HUPA-UCM (50) | 4 |
| F3-F5 | AZT1D (25) | 1 |

Each pair with the GARCH band and with the situation band: 30 pair-bands.

### 4c. Dataset pairs

All 55 pairs of the 11 datasets (AZT1D, HUPA-UCM, OhioT1DM, Loop, DCLP3, DCLP5, PEDAP, Flair, IOBP2, ReplaceBG, BrisT1D), for F1 (CNN-LSTM) and F2 (temporal MLP), each with the GARCH band: 110 pair-models. A minus B in the order of the list above. Here the situation-balanced RMSE is in effect a case-mix adjustment: a dataset can look accurate only because its patients spend more time in easy situations.

### 4d. Strata

Patient strata use each patient's training portion (the first 64% of rows), thirds within each dataset by `rank(method="first")`, as in `score_2x2x2.tir_table` and the benchmark study.

| stratum | patients | grid | role |
|---|---|---|---|
| `all` | all | 25-situation | main |
| `tir_worst` | bottom third of time in range 70 to 180 | 25-situation | main |
| `tir_best` | top third of time in range | 25-situation | main |
| `grid3x3` | all | 3x3: levels <70, 70 to 180, >180; 30-minute change < -10, -10 to 10, > 10 (H83) | sensitivity |
| `grid7x7` | all | 7x7: levels 70, 100, 140, 180, 250, 300; changes -40, -20, -10, 10, 20, 40 (H83) | sensitivity |

The grid strata change only the situations used by the two situation measures (bands unchanged; the situation band stays calibrated on the 25-situation grid). Only the main strata can be selected (section 6); the sensitivity strata enter the ranking as a tie-break and are reported next to any claim.

For a dataset pair, the worst third of A is compared with the worst third of B (each third taken within its own dataset), and likewise for the best third.

### 4e. Seed control (not a candidate)

F6 (CNN-LSTM v0 seed 2) vs F1 on AZT1D and OhioT1DM (37), GARCH and situation band. Same architecture, other training seed: expected neither in both families. If it separates, a candidate hit of the same size is suspect. Never a claim. (On AZT1D F1 is now the `_pseed` run, so F1 and F6 differ in seed for every patient.)

### 4f. Counts

| category | units | strata | comparisons | of which main strata |
|---|---|---|---|---|
| (i) model pairs | 30 pair-bands (15 pairs x 2 bands) | 5 | 150 | 90 |
| (ii) dataset pairs | 110 pair-models (55 pairs x 2 forecasters, GARCH) | 5 | 550 | 330 |
| candidates, (i) + (ii) | | | **700** | 420 |
| (iii) seed control | 2 pair-bands | 5 | 10 | 6 |
| **all** | | | **710** | 426 |

Each comparison yields two family classes and one disagreement flag, so the candidates give 1,400 family classes. For model pairs the forecast-family class is band-independent (section 2), so (i) has 75 distinct forecast-family results (15 pairs x 5 strata) and 150 prediction-family results. The script prints the realised counts. Every exploration result is labelled exploratory and reported as hits out of tries, per category, family, class and stratum. With 700 tries some hits are expected by chance; only the confirmation can support a claim.

## 5. Uncertainty

Patient-level cluster bootstrap within dataset (and within stratum), 1000 resamples, 95% percentile intervals, multinomial patient weights as `score_2x2x2.make_draws`. Exploration seed **29112026**; confirmation seed **29112027** (neither used before in the repo). One set of draws per stratum, shared by every forecaster and band, so:

- **Model pairs are paired:** both members use the same resampled patients.
- **Dataset pairs are not paired:** the two datasets have different patients, so each dataset's patients are resampled independently (replicate b of A against replicate b of B, drawn independently), and the interval of the difference reflects both datasets' sampling noise.

A quick pass with 200 resamples may be run to check the plumbing; classes and the selection use only the 1000-resample run.

## 6. Selection rule (fixed now)

At most 3 claims go to confirmation; at least one is a model claim if any model claim qualifies. If no candidate in a main stratum is situation-only, reversal or a measure disagreement, nothing is pre-registered and the summary says so.

**Step 1, claim types.** For each candidate comparison in a main stratum (pair or pair-model, band, stratum), its claim type is the highest that applies:

1. **R, reversal**: either family is reversal.
2. **D, measure disagreement**: the disagreement flag is set.
3. **S, situation-only**: either family is situation-only.

A unit is (pair, band, family) for R and S, and (pair, band, direction) for D. Comparisons with none of these are not candidates. A reversal that is also a disagreement is typed R; its register entry also states the other family's class.

**Step 2, score.** For a unit with type T:

- z in a stratum = |difference| / (interval upper - lower) of the separating situation measure; for R, the smaller of the two z values (usual and situation measure); for D, the z of the separating family's measure as above.
- c = number of the 3 main strata in which the same unit has type T (1 to 3).
- g = number of the 2 sensitivity grids in which the same unit has type T on all patients (0 to 2).
- The claim's stratum is `all` if the unit has type T there, else the main stratum with the largest z.
- **Score = (c / 3) x z**, z taken in the claim's stratum. Ranking: type R before D before S; within a type, by score, then g, then z.

**Step 3, feasibility on the confirmation set** (280 new panel60 patients, 7 studies: DCLP3, DCLP5, Flair, IOBP2, Loop, PEDAP, ReplaceBG, 40 each; BrisT1D has none).

- Model claims: F1, F2 (`panel60_<Src>_{cnn_lstm,temporal_mlp}_rep`) and F8 (`linear30`) exist. F4 needs inference only, on patients it was never trained on (in the exploration its panel patients were its own training patients), and the register entry says so. F3 needs 280 trainings, one seed per patient (estimated about 1 hour in the benchmark plan, "a few hours" at most); F5 needs 5 x 280 CNN-LSTM trainings, one seed per patient and member (about 3 hours). The chosen claims together may need at most about 4 hours of training; a claim that would push past that is skipped for the next one. A timed single patient is run before pre-registration for any forecaster that needs training.
- Dataset claims: only between two of the 7 panel studies (21 of the 55 pairs), for F1 or F2, on the two studies' 40 new patients each. Pairs with AZT1D, HUPA-UCM, OhioT1DM or BrisT1D cannot be confirmed and are not eligible.
- Controls and sensitivity strata are never claims.

**Step 4, pick.** One claim per pair: a model pair (A, B) or a dataset pair (whatever the forecaster) contributes only its top-ranked unit. Slot 1: the top-ranked feasible model claim, if one exists. Slots 2 and 3: the next-ranked feasible claims of either kind. A claim whose prediction family uses the situation band is allowed but flagged as partly built in (section 7); a forecast-family claim involving F8 is allowed but flagged (section 7).

**Confirmation** uses the same measures, classes and thresholds, the claim's family, band and stratum, once, on the 280 new panel60 patients (model claims: 7 studies combined; dataset claims: the two studies' new patients), with strata recomputed on those patients' training portions within study, bands calibrated on their validation windows, the situation set re-derived on the confirmation data by section 2, cluster bootstrap within study, 1000 resamples, seed 29112027. A claim is supported if its pre-registered class (for D: both families' classes) is reproduced; otherwise not supported. The 3x3 and 7x7 grids are reported as secondary readouts, not part of the verdict. Nothing is re-run or re-selected after the confirmation is seen.

## 7. Known limits, stated in advance

- **One training seed per patient** for every learned forecaster (F1 now included, after step 0). All results are preliminary, the confirmation included.
- **The situation band is calibrated on the scoring grid.** Its per-situation coverage is partly built in, so any prediction-family claim with the situation band is partly by construction, and a measure disagreement with that band is easier to get on the prediction side. The 3x3 and 7x7 grids are only a partial check (they overlap the 25-situation grid). The forecast family has no such issue: no forecaster is fitted per situation.
- **Linear extrapolation is much worse in RMSE** (about 21 to 22 mg/dL worse than the temporal MLP in the benchmark study, H95). Its forecast-family comparisons are expected to separate on the usual measure (both or usual-only), so a forecast-family hit against it says little about situation-balanced views.
- **OhioT1DM groups are small** (12 patients, 4 per third), as are BrisT1D's (13, 4 per third). Their thirds and the F3 pairs (37 patients) and F3-F5 (25 patients, AZT1D only) have wide intervals.
- **Dataset pairs mix many differences** (devices, populations, protocols, data quality), so a dataset claim says where the datasets differ, not why. HUPA-UCM has straight-line filler (about 8% of pooled readings) and one patient (27) holds 53% of its rows, so its pooled RMSE is mostly that patient's.
- **Reversal has no size threshold** (as in the brief): a reversal can have a small usual difference with a tight interval. Sizes are always reported next to the class.
- **The pooled model (F4)** was trained on the panel studies' original patients' training windows, so on those datasets in the exploration it is in-patient, while on AZT1D, HUPA-UCM, OhioT1DM and on the panel60 new patients it is out-of-patient.
- **Multiplicity:** 700 candidate comparisons; exploration hits are counted, not claimed.

## 8. Numbering

The hypotheses this study pre-registers are numbered H99 onward in `work/HYPOTHESES.md`.

## 9. Judgment calls beyond the brief

- Situation set fixed per comparison on the original data and shared by both members and all replicates (section 2), so a member's balanced RMSE and `cov_err` always average the same situations as its partner's.
- Model pairs scored on their shared test windows (section 4a).
- Persistence and CQR left out (not in the brief's list); F6 kept as a seed control, never a claim.
- Order of the class checks (reversal first), the "usual separates" thresholds for both and usual-only (the complement of the brief's "does not separate"), and the disagreement direction flag (section 3).
- The score (c / 3) x z, tie-breaks, the one-claim-per-pair rule, the 4-hour training cap and the F4 feasibility note (section 6).
- Grid sensitivity strata on all patients only, as in the benchmark study.

## Outputs (planned)

Exploration: `work/23_11/scripts/fvp_explore.py`; `work/23_11/results/fvp_explore/`: `comparisons.csv` (one row per comparison, both families), `profiles.csv` (per-situation RMSE and coverage per member and stratum), `exploration_summary.md`, the run log. Confirmation: `work/23_11/scripts/fvp_confirm.py`, `work/23_11/results/fvp_confirm/`.
