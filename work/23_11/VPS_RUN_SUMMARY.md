# VPS run summary: the 2x2x2 experiment (H87 to H90)

Run on Tomer's VPS on 2026-11-28 from the brief in `~/capstone_brief.md`, branch `vps-2x2x2` (local, not pushed). Main result: the 11-dataset run (`11ds`: AZT1D, HUPA-UCM, OhioT1DM and the 8 MetaboNet panel studies Loop, DCLP3, DCLP5, PEDAP, Flair, IOBP2, ReplaceBG, BrisT1D; 215 patients). The 10-dataset run without OhioT1DM (`10ds`, 203 patients) is a sensitivity check. **One training seed per patient, so every result here is preliminary.**

Full numbers: [results/verdict_inputs_11ds.md](results/verdict_inputs_11ds.md) and [results/verdict_inputs_10ds.md](results/verdict_inputs_10ds.md). Week summary and all judgment calls: [README.md](README.md).

## What ran

| Step | What | When (UTC) and how long | Commit |
|---|---|---|---|
| 0, 1 | Week 23_11 set up; H87 to H90 pre-registered before any run | committed 10:04 | 26695df |
| 2 | MetaboNet re-download: stopped (login and terms needed), run continued on 10 datasets | | e90899d (README) |
| 3, 4 | `TemporalMLP` added to `src/azt1d/glimmer/model.py` (4,274 parameters vs 4,265 for the CNN-LSTM); trained one per patient, 203 patients on 10 datasets | 10:10:15 to 10:16:39, 384 s | e90899d |
| 5, 6 | 2x2x2 scoring on 10 datasets (1000-resample patient bootstrap, noise floor) and 4 figures | 10:25:17 to 10:27:13, 115 s | e90899d |
| | H91 to H94 (panel60 replication) pre-registered on Tomer's instruction | committed 10:38 | 2c57f03 |
| 2 (resumed) | Tomer signed in and downloaded MetaboNet v1.2 himself; catalog updated; drift check vs the older copy (panel rebuilt into a scratch dir in 42 s, OhioT1DM frames rebuilt in memory): no material drift | | 7cce986 |
| 4 | OhioT1DM temporal MLP, 12 patients | 10:41:56 to 10:42:13, 18 s | 7cce986 |
| 5, 6 | 2x2x2 scoring on 11 datasets (main run) and 4 figures | 10:42:35 to 10:44:36, 121 s | 7cce986 |
| 7, 8, 10 | Verdicts in `work/HYPOTHESES.md` and the README, `docs/reframing_notes.md`, this summary | | uncommitted |

Total computation (from the logs): about 11 minutes (384 + 18 s training, 115 + 121 s scoring, 42 s panel rebuild). The run from the first commit to the 11-dataset commit took about 42 minutes.

## Verdicts (main run, 11 datasets)

Differences are temporal MLP minus CNN-LSTM, worst minus best third, or situation band minus GARCH band, in percentage points of coverage (RMSE in mg/dL). GARCH band, all datasets combined, 95% patient-bootstrap intervals.

**H87: not supported.** The per-situation measure does not separate the models either.

| Group | Average distance | Per-situation distance |
|---|---|---|
| worst third | -0.31 (-1.16 to +0.64) | -0.13 (-0.54 to +0.48) |
| best third | -0.87 (-2.01 to +0.37) | -0.12 (-0.99 to +0.37) |

**H88: not supported (neither model).**

| Model | Per-situation gap (worst - best) | Average distance gap |
|---|---|---|
| CNN-LSTM | -0.31 (-1.58 to +0.70) | +0.20 (-1.44 to +1.92) |
| temporal MLP | -0.32 (-1.32 to +0.97) | +0.76 (-0.62 to +2.22) |

The per-situation unevenness is real in every cell (observed dispersion 5.70 and 6.10 for the CNN-LSTM, 5.67 and 6.16 for the MLP, against noise floors of 0.97 to 1.12), but about the same in both groups.

**H89: inconclusive.** The signs are opposite in both groups, but only the RMSE difference has an interval excluding 0, and only in the worst third.

| Group | RMSE | Per-situation distance |
|---|---|---|
| worst third | +0.70 (+0.13 to +1.38) | -0.13 (-0.54 to +0.48) |
| best third | +0.29 (-0.04 to +0.61) | -0.12 (-0.99 to +0.37) |

**H90: supported (weak), by the letter of the rule, but fragile.** All four point estimates are below 0, and the situation band beats GARCH in 8 of 8 held-out MetaboNet panel studies for both models (the same 8 studies as H54 in 12_10; per-study count over all patients of each study).

| Model | Worst third | Best third |
|---|---|---|
| CNN-LSTM | -0.45 (-1.86 to +1.11) | -2.88 (-4.18 to -1.46) |
| temporal MLP | -0.21 (-1.73 to +1.13) | -2.90 (-4.00 to -1.46) |

Why fragile: the worst-third intervals include 0; on 10 datasets the worst-third estimates were +0.17 (CNN-LSTM) and +0.30 (MLP) and the verdict was not supported; adding OhioT1DM (4 patients per group) flipped the sign. The robust part is the best third and the per-study count (8 of 8 for both models; by group, 5 of 8 in the worst third for both models, 8 of 8 and 6 of 8 in the best third).

**10-dataset sensitivity run:** H87 not supported, H88 not supported, H89 inconclusive, H90 not supported.

## Other results worth keeping

- With the GARCH band, the average distance from 80% is 0.43 to 1.51 points in every cell, while the per-situation distance is 5.88 to 6.32. The average hides the unevenness for both forecasters and both groups.
- All patients combined, GARCH band: per-situation distance 5.73 (CNN-LSTM) and 5.60 (MLP); RMSE 37.66 and 38.27 mg/dL. Situation minus GARCH on all patients: -4.65 (-4.91 to -3.09) and -4.40 (-4.65 to -2.94).
- Exploratory, not pre-registered: with the situation band, the worst third is more uneven than the best (+2.12, CI +0.28 to +3.93, CNN-LSTM; +2.37, +0.45 to +4.04, MLP). The situation band, calibrated on all of a dataset's patients, under-covers the worst third (75.8%, 75.9%) and over-covers the best (82.5%, 82.6%). Pooled over all patients those offsets cancel, so its per-situation distance is 1.08 and 1.20 on all patients against 3.30 to 5.67 within the groups.
- In the worst third the situation band is about 19 mg/dL narrower than GARCH (-18.95 CNN-LSTM, -19.82 MLP), but with under-coverage, so this is not a like-for-like gain.
- MetaboNet v1.2 vs the older copy: same patients, rows, timestamps and inputs for the 8 panel studies and OhioT1DM; differences only in floating-point rounding (at most 5.7e-14 mg/dL) and one relabeled gender category ([results/metabonet_v12_drift.md](results/metabonet_v12_drift.md)).

## Judgment calls

The full list is in the README. The main ones:

- 11 datasets is the main run, because Tomer asked for OhioT1DM in the main experiment and the brief said to include it if the file was obtained. The 10-dataset results were seen first and are reported as a sensitivity check.
- H90 is recorded as "Supported (weak)" (label confirmed by Tomer; H94 on panel60 is the real test) by the letter of the pre-registered rule (point estimates, not intervals), with the fragility stated in the register.
- Model A (CNN-LSTM) was used as is, although its AZT1D and HUPA-UCM runs used seed 0 for every patient. The temporal MLP uses one seed per patient, `crc32(f"{dataset}-{sid}-mlp") % 2**31`.
- Patient groups: time in range on each patient's first 64% of rows, thirds within each dataset; pooled thirds as a sensitivity check (no verdict changes).
- Bootstrap: patients resampled within each dataset and group, 1000 resamples, seed 23112026; paired across models and bands, independent across groups. Percentile intervals are the main ones; basic intervals change no verdict. 1 of 944 differences has its point estimate outside the percentile interval (ReplaceBG, CNN-LSTM, situation minus GARCH, -4.51 vs -4.36 to -1.81); it does not change the H90 count.
- Per-situation distance uses situations with at least 30 test windows (24 of 25 in the combined cells). The noise floor (50 within-patient label shifts, seed 23112027) is compared with the dispersion, not with the distance from 80%.
- RMSE is of the point forecast before the GARCH mean shift, the same for both bands.
- OhioT1DM CNN-LSTM frames are the cached ones from the older MetaboNet copy; the drift check showed they match v1.2, so they were not rebuilt. The 153-patient panel was not overwritten.
- Leftover `panel60_<Src>_cnn_lstm_v0` checkpoints from October were not reused or overwritten.

## Skipped or blocked

- **MetaboNet download (step 2), blocked and then resolved.** metabo-net.org needs a sign-in (Auth0) and a click-through Terms of Use (non-commercial research use, indemnify Replica Health and JAEB, New York law); the presigned link returns 401 without a login. Per the brief no account was made and nothing was accepted, and the run went ahead on 10 datasets. Tomer then signed in and downloaded v1.2 himself; OhioT1DM was added and the 11-dataset run became the main one.
- **Panel60** was out of scope in the brief. Tomer brought it in as a replication (H91 to H94); see below.
- **No second training seed.** Every verdict is single-seed.
- `capstone/paper/` was not edited; proposed changes are in [docs/reframing_notes.md](docs/reframing_notes.md).

## Panel60 replication (H91 to H94)

Pre-registered 2026-11-28 (commit 2c57f03), after the 10-dataset results were seen and before panel60 was built or trained. Same design and thresholds as H87 to H90. Primary: the 280 panel60 patients not in the original 153-patient panel (40 in each of 7 studies; BrisT1D has no new patients), tag `p60new`, [results/panel60/verdict_inputs_p60new.md](results/panel60/verdict_inputs_p60new.md). Secondary: the full panel60 (433 patients, 8 studies), tag `p60all`, [verdict_inputs_p60all.md](results/panel60/verdict_inputs_p60all.md). Figures in `results/panel60/figures/`. One training seed per patient, so preliminary.

### What ran and how long

From `results/panel60/pipeline.log` (one detached pipeline, `scripts/panel60_pipeline.sh`, `nice 10`, 2 threads):

| Stage | What | Time |
|---|---|---|
| 1 | Build panel60 from MetaboNet v1.2 into `data/processed/metabonet_panel60/` (60 per study, BrisT1D 13 of 18 eligible) | 110 s |
| 1b | Reuse check: the original 20 per study are identical in panel60 (all 8 studies pass), decision "reuse" | 2 s |
| 2 | Temporal MLP for the 280 new patients | 475 s |
| 3 | CNN-LSTM for the same 280 patients | 2,090 s |
| 4a | Validation and test frames | 70 s |
| 4b | Scoring p60new | 43 s |
| 4c | Scoring p60all: crashed after 5 s, fixed, resumed | 61 s |
| 4d, 4e | Verdicts, figures | 7 s, 7 s |

Wall clock 10:51:41 to 11:43:50 UTC (about 52 minutes, including a planned stop after stage 1b and the stop at the 4c crash). Lowest available memory logged: 5,240 MB.

### Verdicts (primary, p60new)

**H91: not supported** (replicates H87). GARCH band, MLP minus CNN-LSTM.

| Group | Average distance | Per-situation distance |
|---|---|---|
| worst third | -0.55 (-1.09 to +0.26) | -0.34 (-0.88 to +0.14) |
| best third | -0.41 (-0.96 to +0.13) | +0.29 (-0.34 to +0.84) |

**H92: not supported, neither model** (replicates H88). Worst minus best third.

| Model | Per-situation gap | Average distance gap |
|---|---|---|
| CNN-LSTM | +0.02 (-0.90 to +0.89) | -0.49 (-1.45 to +0.54) |
| temporal MLP | -0.61 (-1.39 to +0.13) | -0.62 (-1.30 to +0.34) |

Observed dispersion 5.42 and 5.41 (CNN-LSTM), 5.17 and 5.81 (MLP), against noise floors of 0.84 to 0.97.

**H93: inconclusive** (replicates H89).

| Group | RMSE | Per-situation distance |
|---|---|---|
| worst third | +0.91 (+0.50 to +1.33) | -0.34 (-0.88 to +0.14) |
| best third | +0.48 (+0.10 to +0.99) | +0.29 (-0.34 to +0.84) |

Opposite order only in the worst third, and there the per-situation interval includes 0.

**H94: supported (weak)** (same pattern as H90). Situation band minus GARCH, per-situation distance.

| Model | Worst third | Best third | Studies below GARCH |
|---|---|---|---|
| CNN-LSTM | -0.24 (-1.73 to +1.08) | -1.74 (-2.93 to -0.19) | 7 of 7 |
| temporal MLP | -0.64 (-1.88 to +0.76) | -2.58 (-3.54 to -1.04) | 7 of 7 |

The rule needs 6 of 7 studies, because BrisT1D has no new patients. OhioT1DM is not in this run, so the pass by the letter does not depend on it, as H90's did; and the weak part, the worst third within noise, replicates too. By group: 5 of 7 (CNN-LSTM) and 6 of 7 (MLP) studies in the worst third, 6 of 7 for both in the best third.

### Secondary check (p60all, full panel60, 433 patients)

Same four verdicts. H91: per-situation -0.35 (-0.75 to +0.00) worst, +0.01 (-0.51 to +0.50) best. H92: -0.09 (-0.81 to +0.59) CNN-LSTM, -0.45 (-1.05 to +0.21) MLP. H93: worst-third RMSE +0.64 (+0.30 to +0.97) vs per-situation -0.35 (-0.75 to +0.00). H94: best -2.04 (-3.25 to -0.85) and -2.77 (-3.66 to -1.50), worst -0.81 (-2.02 to +0.29) and -0.99 (-2.09 to +0.14), 8 of 8 studies for both models. This check reuses the original 20 per study, so it overlaps the main run.

### Exploratory (not pre-registered), p60new

- The situation band again under-covers the worst third (75.1% CNN-LSTM, 75.0% MLP) and over-covers the best (82.9%, 82.7%).
- Pooling again hides this: per-situation distance 1.84 and 1.44 on all new patients, against 5.30 and 4.55 in the worst third and 3.78 and 3.23 in the best.
- The worst-minus-best per-situation gap with the situation band is in the same direction as in the main run but smaller, with intervals including 0: +1.52 (-0.26 to +2.82) CNN-LSTM, +1.32 (-0.36 to +2.82) MLP. Here it comes from the coverage offset; the situation band's dispersion is lower in the worst third than in the best (2.80 vs 3.32, 2.20 vs 2.64).

### Judgment calls

- Original 20 per study reused after the reuse check passed; only the 280 new patients were trained.
- Seeds: CNN-LSTM `crc32(f"{source}-{sid}")`, as the original panel; temporal MLP `crc32(f"panel60:{source}-{sid}-mlp")`. 280 distinct seeds per model.
- New runs named `panel60_<Src>_{cnn_lstm,temporal_mlp}_rep`; the old partial `panel60_<Src>_cnn_lstm_v0` folders from October were left untouched.
- H94's per-study part judged as 6 of 7, per its pre-registered clause for studies with no new patients.
- Stage 4c crash: the full-panel60 scoring asked for a BrisT1D `_rep` run that does not exist. `panel60_setup` in `score_2x2x2.py` now skips the `_rep` run for a study with no new patients; the pipeline resumed from 4c.
- H94 labelled "Supported (weak)", matching H90.
- `data/processed/metabonet_panel60/` is local data, gitignored. The `_rep` checkpoints are not gitignored.

## Benchmark study (H95 to H98)

Question: does the per-situation coverage measure tell genuinely different probabilistic forecasters (point forecaster plus band method) apart where the average-coverage measure does not? Two phases, with the plan fixed before any scoring ([docs/benchmark_exploration_plan.md](docs/benchmark_exploration_plan.md), commit 5fab72f). One training seed per patient, so everything here is preliminary.

### Phase 1: exploration (11 development datasets, 215 patients; commit 6ddfe49)

`scripts/benchmark_explore.py`: built persistence and 30-minute linear-extrapolation frames for the 11 datasets and pooled-model frames for the 8 panel studies (140 s), then scored 1,285 comparisons (9 forecasters, 7 band methods plus ensemble and CQR bands, 11 strata; 101 s at 1000 resamples, seed 28112026). Exploratory, not evidence ([summary](results/benchmark_explore/exploration_summary.md)):

- Of 1,201 candidate comparisons, 487 situation-only, 86 average-only, 250 both, 378 neither. Many hits are by construction: 4 of 7 band methods are calibrated on the 25-situation scoring grid.
- Near-identical deep forecasters (CNN-LSTM, temporal MLP, CNN-Transformer, ensemble mean) were never separated situation-only: 0 of 112 comparisons.
- Linear extrapolation and persistence were separated from learned models, but their RMSE is also much worse.
- Per-patient models vs the pooled CNN-LSTM with the GARCH band: average-only in 11 of 11 strata (the reverse of the hoped-for pattern).
- Known-answer checks: x1.5 at both glucose extremes situation-only in 8 of 11 strata; x1.3 in hypo only never seen; uniform x1.15 average-only in 11 of 11; seed control 'neither' in 17 of 18.
- The fixed selection rule chose H95, H96, H97, plus the known-answer check H98, pre-registered in `work/HYPOTHESES.md`.

### Phase 2: confirmation (280 new panel60 patients, 7 studies)

`scripts/benchmark_confirm.py` (28 s, no training): linear-extrapolation frames built as in the exploration; all four comparisons scored once on all patients, 25-situation grid, cluster bootstrap within study, 1000 resamples, seed 28112027. Full write-up: [results/benchmark_confirm/verdicts.md](results/benchmark_confirm/verdicts.md); figure [fig_explore_vs_confirm.png](results/benchmark_confirm/fig_explore_vs_confirm.png).

| | pair | exploration per-situation / average | confirmation per-situation (95% CI) | confirmation average (95% CI) | verdict |
|---|---|---|---|---|---|
| H95 | temporal MLP vs linear extrapolation, per-patient conformal | -7.82 / +0.28 | -6.70 (-7.43 to -6.04) | +1.25 (+0.23 to +1.70) | not supported ('both') |
| H96 | per-patient conformal vs patient-scaled situation, MLP | +5.61 / -0.22 | +5.47 (+5.12 to +5.73) | +0.00 (-0.23 to +0.25) | supported |
| H97 | pooled conformal vs situation band, MLP | +7.25 / -0.29 | +7.25 (+6.75 to +7.50) | -0.11 (-0.33 to +0.15) | supported |
| H98 | GARCH x1.5 at extremes vs GARCH, MLP (known answer) | +2.34 / +0.00 | +2.76 (+2.40 to +3.13) | +0.01 (-0.10 to +0.12) | supported (check passes) |

- H95: the average distance also separates on these patients (the MLP's per-patient conformal band covers 78.70% vs 80.05%), so the pair is 'both'. RMSE difference -22.31 mg/dL (-23.12 to -21.42). Per study, situation-only in 7 of 7; only the combined 280 patients separate the average.
- H96 and H97 are partly built in: one band in each pair is calibrated on the scoring grid. H97's situation-band side was already scored on these patients for H94 (same numbers). Per study, both are situation-only in 7 of 7.
- H98 per study: 6 of 7 (DCLP3 +1.76).
- Secondary grids (not verdicts): H96 +3.95 (3x3) and +5.43 (7x7); H97 +5.10 and +7.08; H98 +2.54 and +2.58, all situation-only; H95 'both' on both grids.

### Judgment calls

- `benchmark_explore.py` got two optional arguments (`src_run`, `loader`) so the confirmation script could reuse its functions; rerunning the exploration scoring afterwards reproduced `comparisons.csv` exactly.
- Linear extrapolation built on the windows of `panel60_<Src>_cnn_lstm_rep`, the F1 of this set, as the exploration used F1's windows. Test windows match the MLP's exactly; validation windows are 12 fewer per patient (GARCH information lag applied again on rebuild), the same as in the exploration.
- H95 judged strictly by the rule ('both' is not situation-only), although the average difference (+1.25) is close to the 1-point threshold.
- Plan corrected: the CNN-Transformer "needs training" note was wrong; no selected claim uses it.

## Forecast vs prediction study (brief 2, H99 to H101)

Question: do forecasters (and datasets) differ in where their point forecasts fail, even when their bands are equally honest, and does a situation-balanced view change rankings that the usual pooled numbers give? This is the forecast half of Prof. Watson's 2x2x2, set next to the band (prediction) measures. Run on 2026-11-29 from `~/capstone_brief2.md`, branch `vps-2x2x2` (local, not pushed). Same protocol as the benchmark study: plan fixed before scoring ([docs/forecast_vs_prediction_plan.md](docs/forecast_vs_prediction_plan.md), commit 722433e), explore on the 11 development datasets (215 patients), pre-register at most 3 claims, confirm once on the 280 new panel60 patients. One training seed per patient (and per ensemble member), so everything here is preliminary.

Measures: forecast usual = pooled RMSE; forecast situation = situation-balanced RMSE (mean of each situation's RMSE, every situation weighted equally), both in mg/dL; prediction usual = |coverage - 80|; prediction situation = `cov_err`, both in points. Situation-only needs |diff| >= 1.0 mg/dL (forecast) or >= 2 points (prediction) with the interval excluding 0, while the usual measure does not separate; reversal needs opposite orders with both intervals excluding 0.

### What ran and how long

| Step | What | When (UTC) and how long | Commit |
|---|---|---|---|
| 1 | Plan: measures, classes, 710 comparisons, strata, seeds, selection rule | committed 06:26 | 722433e |
| 0 | AZT1D and HUPA-UCM CNN-LSTM retrained with one seed per patient (`*_pseed`); 11-dataset 2x2x2 rescored; robustness note | training 459 s, rescoring 121 s; committed 06:41 | 4b71fe7 |
| 2, 3 | Exploration (710 comparisons, 1000 resamples, seed 29112026) and pre-registration of H99 to H101 | 99 s; committed 07:00 | 8b6cae4 |
| 3 | Confirmation pipeline `scripts/fvp_confirm_pipeline.sh`: pooled-model frames (69 s), score H99 and H101 (10 s), interim verdicts (3 s), 5-member ensemble trained for 280 patients (1,400 models, 10,015 s), ensemble-mean frames (132 s), score H100 (10 s), verdicts and figures (6 s) | 07:10 to 10:01 | pending |
| 5 | Verdicts in `work/HYPOTHESES.md`, README, `work/WORK_LOG.md`, this summary, `docs/reframing_notes.md` | | pending |

### Step 0: per-patient seeds (robustness note only)

From [results/pseed/robustness_note.md](results/pseed/robustness_note.md): seed `crc32(f"{dataset}-{sid}-lstm") % 2**31`, otherwise v0 settings, same test windows. Mean test RMSE change +0.19 mg/dL (AZT1D) and +0.83 (HUPA-UCM); in HUPA-UCM the seed alone moved single patients by up to 14.15 mg/dL. No H87 to H90 draft verdict changes (not supported, not supported, inconclusive, supported (weak)). The registered verdicts were not changed.

### Exploration (11 development datasets, 215 patients; commit 8b6cae4)

Exploratory, not evidence ([summary](results/fvp_explore/exploration_summary.md)). 710 comparisons, equal to the plan's count: 150 model pairs, 550 dataset pairs, 10 seed control.

| family (700 candidates) | reversal | both | situation-only | usual-only | neither |
|---|---|---|---|---|---|
| forecast | 0 | 170 | 33 | 101 | 396 |
| prediction | 5 | 19 | 63 | 54 | 559 |

- No forecast-family reversal anywhere: the situation-balanced RMSE never ranked two forecasters or datasets in the opposite order from pooled RMSE.
- All 5 prediction-family reversals are the pooled CNN-LSTM vs linear extrapolation pair.
- **Seed control did not come out neither.** CNN-LSTM seed 2 vs CNN-LSTM (same architecture, AZT1D and OhioT1DM, 37 patients) was forecast situation-only in 8 of 10 comparisons, at +1.13 to +1.57 mg/dL balanced RMSE. So the 1.0 mg/dL forecast threshold is inside training-seed noise. The prediction family was neither in 9 of 10.
- The selection rule chose H99 (rank 1), H100 (rank 8, top feasible model claim after H99) and H101 (rank 10). Ranks 2 to 7 were dataset pairs with HUPA-UCM, AZT1D or OhioT1DM, which cannot be confirmed on panel60.

### Confirmation (280 new panel60 patients, 7 studies, seed 29112027)

Full write-up: [results/fvp_confirm/verdicts.md](results/fvp_confirm/verdicts.md). Figures: [fig_confirm_rmse_heatmaps.png](results/fvp_confirm/fig_confirm_rmse_heatmaps.png), [fig_confirm_usual_vs_situation.png](results/fvp_confirm/fig_confirm_usual_vs_situation.png). A minus B, 95% cluster-bootstrap intervals.

| | comparison, stratum (patients) | required | balanced RMSE | pooled RMSE | `cov_err` | |coverage - 80| | got | verdict |
|---|---|---|---|---|---|---|---|---|
| H99 | F4 pooled CNN-LSTM vs F8 linear extrapolation, all (280 / 280) | prediction reversal | -25.39 (-26.10 to -24.64) | -25.04 (-25.81 to -24.25) | -4.85 (-5.50 to -4.28) | +0.63 (+0.23 to +1.06) | forecast both, prediction reversal | supported |
| H100 | F4 pooled CNN-LSTM vs F5 ensemble mean, best third (91 / 91) | forecast situation-only, prediction neither | -2.16 (-3.33 to -1.04) | -0.96 (-1.56 to -0.45) | -0.74 (-1.47 to +0.09) | +3.70 (+3.06 to +4.28) | forecast both, prediction usual-only | not supported |
| H101 | Loop vs DCLP3 (F1), best third (13 / 13) | forecast situation-only, prediction neither | +3.30 (-2.03 to +8.12) | -0.75 (-6.29 to +4.26) | +2.27 (-0.33 to +3.70) | -0.66 (-3.01 to +2.03) | forecast neither, prediction neither | not supported |

- H99: same direction as the exploration (+1.88 / -4.82). Caveats: F8 is about 25 mg/dL worse in pooled RMSE (39.02 vs 64.05), so this shows how GARCH bands on a poor forecaster spread errors over situations, not a disagreement between comparable forecasters; F4 never saw these 280 patients (in the exploration it was in-patient on the 8 panel studies). Reversal on the 3x3 and 7x7 grids too; situation-only in the two thirds; per study reversal in 2 of 7, situation-only in 5.
- H100: the forecast direction flipped from the exploration (+2.87 balanced, +1.94 pooled): on the new patients the pooled model is more accurate than the ensemble on both measures. No stratum was forecast situation-only; the prediction family was usual-only in all 5 strata.
- H101: balanced RMSE in the exploration direction (+6.75 there) but about half the size, interval including 0. On the 3x3 grid it was situation-only with the opposite sign (-4.78, -8.54 to -0.94).
- Window matching: every forecaster matched F1's test windows, with 0 windows dropped, 0 missing and 0 labels changed.

### Judgment calls

- Ensemble (F5) trained exactly as pre-registered: 5 CNN-LSTMs per patient, v0 settings, seed `crc32(f"panel60:{src}-ens{k}-{sid}") % 2**31` per patient and member. Checkpoints `data/processed/checkpoints/panel60_<Src>_cnn_lstm_ens{1..5}_rep/` (35 folders, 1,400 models, about 66 MB), not yet committed.
- The pipeline wrote interim verdicts for H99 and H101 (`verdicts_h99_h101.md`) before the ensemble was trained; `verdicts.md` supersedes it with the same H99 and H101 numbers. Nothing was re-run or re-selected after any confirmation result was seen.
- The seed-control comparison is printed next to each forecast-family verdict as context, not as part of the rule.
- Per the brief, no further search after the confirmation; a new claim needs a new pre-registered plan.

### What it means

The one claim that held (H99) is a prediction-family claim on a lopsided pair. Both forecast-family claims (H100, H101) failed on new patients. Their exploration differences were of the same order as the seed control's, and the patient bootstrap does not include training-seed variance. Forecast-side situation claims need several training seeds per patient, and a threshold above seed-to-seed spread, before they can be made.

## Multi-seed study (brief 3, H102 to H104)

Question (Tomer): is the situation-stratified evaluation a way to compare models overall? Every earlier architecture comparison used one training run per patient, so architecture could not be told from training luck. Run on 2026-11-30 and 2026-12-01 from `~/capstone_brief3.md`, branch `vps-2x2x2` (local, not pushed). Plan fixed before any training ([docs/multiseed_plan.md](docs/multiseed_plan.md), commit 968984b).

Design: per-patient CNN-LSTM vs per-patient temporal MLP, 6 training runs per model per patient (seed `crc32(f"{dataset}-{sid}-{model}-s{k}") % 2**31`), GARCH band per run, 60-minute horizon, 25-situation grid. A situation counts as a seed-robust difference if the gap (MLP mean minus CNN-LSTM mean over the runs) has a 95% patient-level cluster-bootstrap interval excluding 0 and is larger than the seed range (largest difference between two runs of the same model). Placebo: runs s1 to s3 vs s4 to s6 within each model, same rule. Two families, counted separately: point error RMSE_s (mg/dL) and coverage distance abs(c_s - 80) (points). Supported if at least 3 seed-robust situations in a family while the placebo gives at most 1 in that family for both models.

### What ran and how long

| Step | What | When (UTC) and how long | Commit |
|---|---|---|---|
| 0 | Plan and pre-registration of H102 to H104 | committed 2026-11-30 12:00 | 968984b |
| 1 | Timing and smoke runs (one patient per model) | 12:03 to 12:09, about 6 min | 7ebff69 |
| 2 | Set E temporal MLP, 215 patients x 6 runs (1,290 fits) | 12:10 to 12:48, 2,282 s | 0441224 |
| 2 | Set E CNN-LSTM, 1,290 fits | 12:48 to 21:26, 31,050 s (8.6 h) | 0441224 |
| 2 | Set C build: 212 fresh MetaboNet v1.2 patients | 21:28 to 21:35, 412 s | 7ebff69 |
| 2 | Set C temporal MLP, 1,272 fits | 21:36 to 01:10, 12,863 s (includes a pause of about 10 min) | pending |
| 3 | Set E frames (2,967 s) and scoring, verdict, figures (176 s); H102 recorded | 23:44 to 00:38 | 0441224 |
| 2 | Set C CNN-LSTM, 1,272 fits | 2026-12-01 01:10 to 13:31, 44,420 s (12.3 h) | pending |
| 3 | Set C frames (565 s) and scoring, verdicts, figures (40 s), once | 13:33 to 13:43 | pending |
| 4 | Recording: `work/HYPOTHESES.md`, README, `work/WORK_LOG.md`, this summary, `docs/reframing_notes.md` | | pending |

Training was slower than the one-patient timing because other jobs shared the VPS. Only one training process ran at a time; the Set E frames and scoring (inference only) ran while the Set C temporal MLP trained.

Set C counts ([setc_counts.csv](results/multiseed/setc_counts.csv)): Loop 40, DCLP3 40, DCLP5 39 (40 tried), PEDAP 3 (only 3 eligible left), Flair 10 (16 tried), IOBP2 40 (49 tried), ReplaceBG 40 (41 tried). Zero overlap with the 153-patient panel and panel60.

### Verdicts (all patients, GARCH band, 24 situations)

Full write-ups: [Set E verdicts](results/multiseed/set_E/verdicts.md), [Set C verdicts](results/multiseed/set_C/verdicts.md).

| | set (patients) | point family: robust / placebo CNN-LSTM / placebo MLP | coverage family: robust / placebo CNN-LSTM / placebo MLP | verdict |
|---|---|---|---|---|
| H102 | Set E (215, 11 datasets) | 13 (all MLP worse) / 0 / 0 | 3 (MLP better 2, worse 1) / 0 / 0 | supported |
| H103 | Set C (212, 7 studies) | 9 (all MLP worse) / 0 / 1 | 5 (MLP better 2, worse 3) / 1 / 1 | supported |
| H104 | Set C | (a) no: pooled RMSE robust; (b) no: one sign | (a) no: overall abs(coverage - 80) robust; (b) yes: mixed signs | supported, via (b) in the coverage family |

Usual measures and stratified summaries, gap MLP minus CNN-LSTM (95% interval), seed range:

| measure | Set E | Set C |
|---|---|---|
| pooled RMSE (mg/dL) | +0.72 (+0.36 to +1.24), 0.36, robust | +0.36 (+0.12 to +0.64), 0.21, robust |
| situation-balanced RMSE (mg/dL) | +1.01 (+0.57 to +1.55), 0.39, robust | +0.60 (+0.24 to +1.05), 0.24, robust |
| overall abs(coverage - 80) (points) | -0.61 (-1.14 to -0.16), 0.39, robust | -0.36 (-0.65 to -0.09), 0.31, robust |
| CE, per-situation coverage distance (points) | +0.06 (-0.20 to +0.29), 0.30, not robust | -0.05 (-0.27 to +0.21), 0.30, not robust |

- Point family: the MLP is worse in every seed-robust situation in both sets, and pooled RMSE says the same. The situation view adds where the gap is largest, not a different ranking.
- Coverage family: a trade-off the average hides. Replicated in both sets with the same sign: under 70, fast fall, MLP better (-1.46 E, -1.51 C); 120 to 180, slow rise, MLP worse (+1.01 E, +0.75 C). Overall coverage distance favours the MLP and CE shows no difference.
- Seed-robust gaps are small: 0.5 to 3.6 mg/dL and 0.7 to 2.0 points.
- Secondary (not in the verdicts): with the situation-aware band the coverage family has 0 (E) and 1 (C) seed-robust situations; the TIR thirds and the 3x3 and 7x7 grids are in the verdicts files.
- Figures: gap heat maps with seed-robust cells and the placebo ([Set E](results/multiseed/set_E/fig_gap_heatmaps.png), [Set C](results/multiseed/set_C/fig_gap_heatmaps.png)); usual measure vs stratified summaries with seed ranges ([Set E](results/multiseed/set_E/fig_usual_vs_stratified.png), [Set C](results/multiseed/set_C/fig_usual_vs_stratified.png)).

### Judgment calls

- Kept in week `23_11` rather than starting `30_11`, so the study sits with the 2x2x2 work it continues.
- Seed-robust uses a strict `>` (a gap equal to the seed range does not count).
- Set C patient `setc:Loop 1010123` has a nearly flat CGM trace (RMSE about 7 mg/dL in every run). It met the eligibility rules and the plan has no exclusion rule, so it stayed in.
- Set E was scored and H102 recorded (0441224) before Set C training finished. The rules were fixed in advance; Set C was scored once with no changes.
- An unrelated process paused the Set C training (SIGSTOP) around 23:32 UTC on 2026-11-30, during the temporal MLP. The manager resumed it at 23:42; the run continued where it stopped, with no fit skipped or redone.
- The optional CNN-Transformer was not run: at these speeds it needs about 13 h or more of training. Left open for Tomer to decide.

### Caveats

- The Set C coverage-family placebo is exactly at the allowed limit (1 for each model), so that half of H103 has a thin margin. The point family has more room (placebo 0 and 1).
- Set C has only 3 PEDAP and 10 Flair patients.
- Six runs per model, two architectures, limited patients and datasets: preliminary.

### What it means

Yes: with several training runs per model and a placebo split, the situation-stratified evaluation compares models beyond training luck. The placebo found 0 to 1 "differences" per family, the architecture comparison 3 to 13. On the point side it agrees with pooled RMSE (the MLP is slightly worse). On the band side it shows something one average hides: the MLP's band is better in falling low glucose and worse in rising mid-range glucose, and this replicated on 212 fresh patients. Brief 2's forecast claims failed because each model was trained once; that was a design problem, and this study shows how to fix it.

## Patient groups, datasets and 2x2x2 table (brief 4, H105 to H107)

From `~/capstone_brief4.md`. Scoring only on the brief 3 models (per-patient CNN-LSTM and temporal MLP, 6 runs each); no training. Plan and pre-registration: [docs/groups_datasets_plan.md](docs/groups_datasets_plan.md) (2ead46b); scoring 9424faa.

### What ran and how long

| part | set | what | time |
|---|---|---|---|
| A | Set E (worst 76, best 73 patients) | patient groups, H105, 20 placebo splits | 12 s |
| A | Set C (worst 74, best 69 patients) | patient groups, H106, H107, 20 placebo splits | 12 s |
| B | Set C (5 studies, 10 pairs) | datasets, EXPLORATORY | 19 s |
| B | Set E (10 studies, 45 pairs) | datasets, EXPLORATORY | 31 s |
| C | both | 2x2x2 table and figure | 4 s |

### Verdicts (GARCH band, 24 situations, worst third minus best third)

| | set | point family: robust (worst higher / lower), placebo median (max) CNN-LSTM; MLP | coverage family: same | verdict |
|---|---|---|---|---|
| H105 | Set E | 18 (18/0), 1.5 (9); 19 (19/0), 1 (15) | 8 (3/5), 1 (4); 7 (3/4), 1 (3) | supported (coverage family) |
| H106 | Set C | 19 (16/3), 1 (6); 16 (16/0), 1 (7) | 8 (4/4), 1 (6); 8 (4/4), 1 (3) | supported (both families) |
| H107 | Set C | (a) no: pooled RMSE +9.73 and +10.34 robust; (b) CNN-LSTM yes, MLP no | (a) yes for both: abs(overall coverage - 80) -0.18 and -0.42, not robust; (b) yes for both | supported |

- Patient groups separate beyond training randomness in the situation view. On the band side the differences go both ways (the worst third's band is further from 80% in some situations, closer in others) and cancel in abs(overall coverage - 80), which shows no seed-robust difference for either model in either set. Same sign for both models in both sets: 120 to 180, fast rise, worst further (+4.42 to +5.01 points); 180 to 250, fast rise, worst closer (-4.45 to -7.30).
- Point side: the worst third has higher error almost everywhere and pooled RMSE shows it too (about +10 mg/dL), as expected.
- Datasets (EXPLORATORY): Set C, 10 pairs, point 100 and 93 and coverage 21 and 26 seed-robust situations summed over pairs, per-study placebo medians 1 to 2 and 1; pooled RMSE robust in 7 of 10 pairs per model, abs(overall coverage - 80) in 1 and 0. [Set C](results/groups_datasets/datasets_C/summary.md), [Set E](results/groups_datasets/datasets_E/summary.md).
- 2x2x2 table on the 6-run models: [table_2x2x2.md](results/groups_datasets/table_2x2x2/table_2x2x2.md), [figure](results/groups_datasets/table_2x2x2/fig_2x2x2.png); matches brief 3 to within 1.78e-15.
- Figures: group gap heat maps with seed-robust cells and placebo ([Set E](results/groups_datasets/set_E/fig_group_gap_heatmaps.png), [Set C](results/groups_datasets/set_C/fig_group_gap_heatmaps.png)).
- Every number with its source: [docs/paper_numbers.md](docs/paper_numbers.md) section 8.

### Judgment calls

- H107 read per model within a qualifying family, supported if at least one model meets it (written into the plan before scoring). Both models meet it in the coverage family, so the reading does not change the verdict.
- Set E and Set C part A ran back to back within minutes; H105 was not written into HYPOTHESES.md before Set C was scored. The rule was fixed in 2ead46b and not changed; the script refuses to re-run a set once its verdicts exist.
- A smoke test on partial Set C (2 studies, 100 resamples) ran before the real Set E run.
- Part B was also run on Set E (optional), exploratory.

### Caveats

- Placebo maxima are high (up to 15 of 24 in the Set E point family, up to 7 in Set C), so single random splits can show many "differences". The rule uses the median.
- Dataset gaps mix patients, devices and protocols; exploratory only.
- Six runs per model, two architectures, limited patients: preliminary.

### What it means

With 6 runs per model, the situation-stratified evaluation separates the worst- and best-controlled thirds beyond training randomness, on both sets. The band-side result is the useful one for the paper: the usual overall coverage measure says the two groups' bands are equally good, while the situation view shows group differences in both directions. Together with brief 3 (models) and the measure comparison, all three 2x2x2 factors now have seed-robust evidence. Datasets also differ, but only exploratorily.
