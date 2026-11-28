# Week 23_11: Nov 23 to Nov 29, 2026

Started Nov 28. Week-start questions not asked; Tomer asked for this to run unattended (on the VPS, from the brief in `~/capstone_brief.md`).

## Hypotheses this week

Pre-registered on 2026-11-28, before any training or scoring. Differences are temporal MLP minus CNN-LSTM, in percentage points of coverage, with the GARCH band, on test windows of all datasets combined, unless stated. All measures are also reported per dataset, so a combined result driven by one dataset is visible.

Verdicts are from the main run on 11 datasets (AZT1D, HUPA-UCM, OhioT1DM and the 8 MetaboNet panel studies; 215 patients), tag `11ds`, in [results/verdict_inputs_11ds.md](results/verdict_inputs_11ds.md). The 10-dataset run without OhioT1DM ([results/verdict_inputs_10ds.md](results/verdict_inputs_10ds.md)) is a sensitivity check. One training seed per patient, so every verdict is preliminary.

- **H87, not supported**: the per-situation measure separates the two models when the usual average measure does not. Supported if, in at least one patient group, the average coverage distance differs between the models by under 1 point (or its 95% interval includes 0), while the per-situation coverage distance differs by at least 2 points with a 95% interval excluding 0. Not supported if the two measures agree in both groups. Result: neither measure separates the models. Per-situation difference -0.13 (95% CI -0.54 to +0.48) in the worst third and -0.12 (-0.99 to +0.37) in the best; average difference -0.31 (-1.16 to +0.64) and -0.87 (-2.01 to +0.37). Same on 10 datasets.
- **H88, not supported (neither model)**: the per-situation measure separates the patient groups when the usual average measure does not. For each model: supported if the per-situation distance is at least 2 points larger for the worst-controlled third than for the best-controlled third (95% interval excluding 0), while the average coverage distance gap is under 1 point. Supported overall if it holds for both models; partly supported if it holds for one. Result: worst minus best per-situation distance -0.31 (-1.58 to +0.70) for the CNN-LSTM and -0.32 (-1.32 to +0.97) for the MLP. Same on 10 datasets.
- **H89, inconclusive**: point accuracy and band honesty can disagree. Supported if, in at least one patient group, RMSE and per-situation coverage distance rank the two models in opposite orders, each difference with a 95% interval excluding 0. Not supported if they never disagree; inconclusive if the intervals include 0. Result: opposite signs in both groups, but only RMSE has an interval excluding 0 (worst third RMSE +0.70 mg/dL, +0.13 to +1.38; per-situation -0.13, -0.54 to +0.48). Also inconclusive on 10 datasets.
- **H90, supported, weak (preliminary, fragile)**: the situation-aware band works for any forecaster. Supported if the situation-aware band's per-situation distance is lower than GARCH's for both models in both patient groups, and below GARCH in at least 7 of the 8 held-out datasets for the temporal MLP (it was 8 of 8 for the CNN-LSTM). Result: meets the rule by the letter. All four point estimates are below 0 and 8 of 8 panel studies for both models. But the worst-third differences (-0.45, CI -1.86 to +1.11, CNN-LSTM; -0.21, -1.73 to +1.13, MLP) have intervals including 0, the 10-dataset run gave +0.17 and +0.30 (not supported), and the flip comes from adding OhioT1DM (4 patients per group). The robust part is the best third (-2.88 and -2.90, intervals excluding 0) and the per-study count.
- **H91, testing**: replication of H87 on the panel60 patients not in the original 153-patient panel, same thresholds. Pre-registered after the 10-dataset results were seen.
- **H92, testing**: replication of H88 on the same new panel60 patients.
- **H93, testing**: replication of H89 on the same new panel60 patients.
- **H94, testing**: replication of H90 on the same new panel60 patients.

## Findings
- Prof. Watson's midterm feedback: the paper's real contribution is a new way to evaluate forecasts, checking that a band is honest in each glucose situation and not just on average, and that idea applies to any forecaster. He asked for a 2x2x2 design: a measure factor, model A vs model B, and a patient cut (most severe vs best managed).
- The per-situation measure finds a large, real problem that the average hides, and finds it the same way for both forecasters and both patient groups. With the GARCH band the average distance from 80% is 0.4 to 1.5 points in every cell, while the per-situation distance is 5.9 to 6.3 points. The observed unevenness across situations (5.7 to 6.2 points) is about 5 to 6 times what sampling noise alone gives (0.97 to 1.12 points).
- What the measure does not do here is separate the two forecasters or the two patient groups. A temporal MLP and the CNN-LSTM, at nearly the same size (4,274 vs 4,265 parameters), have nearly the same per-situation unevenness. So H87 and H88 failed: the hoped-for separation is not there.
- The temporal MLP is slightly less accurate than the CNN-LSTM (RMSE +0.70 mg/dL in the worst third, interval excluding 0) and slightly more even across situations, but the second difference is within noise. Accuracy and band honesty point in opposite directions without either being shown to matter (H89 inconclusive).
- The situation-aware band's gain over GARCH carries over to a second forecaster in well-controlled patients and in every held-out study, but not clearly in the worst-controlled third.
- Exploratory, not a pre-registered test: with the situation-aware band, the worst third is more uneven across situations than the best (worst minus best per-situation distance +2.12, CI +0.28 to +3.93, CNN-LSTM; +2.37, +0.45 to +4.04, MLP). The situation band is calibrated on all of a dataset's patients, so it under-covers the worst third (75.8% and 75.9% overall coverage) and over-covers the best (82.5% and 82.6%).
- Because of those opposite offsets, the situation band looks much better on all patients pooled than in either group: per-situation distance 1.08 (CNN-LSTM) and 1.20 (MLP) on all patients, against 5.56 and 5.67 in the worst third and 3.44 and 3.30 in the best. On all patients its unevenness (1.04 and 1.06) is at or below the noise floor (1.35 and 1.42). Pooling over patient groups lets the group offsets cancel.
- MetaboNet v1.2 matches the older copy the project used: same patients, rows, timestamps and inputs; only floating-point rounding differences (at most 5.7e-14 mg/dL in CGM) and one relabeled gender category.

## Outcomes
- Temporal MLP trained for 215 patients on 11 datasets (one seed per patient), 4,274 parameters each.
- 11-dataset 2x2x2 scoring: H87 not supported, H88 not supported, H89 inconclusive, H90 supported (fragile). 10-dataset sensitivity run: same, except H90 not supported.
- GARCH band, all patients combined: per-situation distance 5.73 (CNN-LSTM) and 5.60 (MLP) points; average distance 1.44 and 0.88; RMSE 37.66 and 38.27 mg/dL.
- Situation band minus GARCH, per-situation distance, all patients: -4.65 (CI -4.91 to -3.09) CNN-LSTM, -4.40 (-4.65 to -2.94) MLP. Best third: -2.88 and -2.90. Worst third: -0.45 and -0.21, intervals including 0.
- Situation band minus GARCH, mean width, worst third: -18.95 mg/dL (CNN-LSTM) and -19.82 (MLP), at the cost of under-coverage (average distance +2.75 and +2.89 points).
- MetaboNet v1.2 drift check: no material drift for the 8 panel studies or OhioT1DM ([results/metabonet_v12_drift.md](results/metabonet_v12_drift.md)).

## Work done
- 2026-11-28: week set up (folders, README, overview paragraph, index row) and H87 to H90 pre-registered in `work/HYPOTHESES.md` before any run (see the commit on branch `vps-2x2x2`) (26695df)
- 2026-11-28: MetaboNet re-download tried and stopped: metabo-net.org needs a sign-in and click-through terms, so nothing was downloaded and the run went ahead on 10 datasets (judgment call below) (e90899d)
- 2026-11-28: `TemporalMLP` added to `src/azt1d/glimmer/model.py` as `"temporal_mlp"`, optional `epoch_callback` added to `src/azt1d/glimmer/train.py`; temporal MLP trained for 203 patients on 10 datasets in 384 s (e90899d)
- 2026-11-28: 2x2x2 scoring on 10 datasets (115 s) and figures, verdicts held until OhioT1DM was in (e90899d)
- 2026-11-28: H91 to H94 (panel60 replication) pre-registered on Tomer's instruction (2c57f03)
- 2026-11-28: Tomer signed in at metabo-net.org and downloaded MetaboNet v1.2 himself; catalog entry updated in `datasets/`; drift check against the older copy (panel rebuilt into a scratch dir in 42 s; OhioT1DM frames rebuilt in memory): no material drift (7cce986)
- 2026-11-28: OhioT1DM temporal MLP trained for 12 patients (18 s); 2x2x2 scoring on 11 datasets (121 s), the main run, and its figures (7cce986)
- 2026-11-28: verdicts written into this README and `work/HYPOTHESES.md`; paper reframing notes (`docs/reframing_notes.md`) and run summary (`VPS_RUN_SUMMARY.md`) written (uncommitted)

## Files
| File | What it is | Status |
|---|---|---|
| README.md | this week's summary | current |
| [VPS_RUN_SUMMARY.md](VPS_RUN_SUMMARY.md) | what the unattended VPS run did, how long it took, every verdict with its numbers, judgment calls, what was blocked | current |
| [docs/reframing_notes.md](docs/reframing_notes.md) | proposed paper title, 5-sentence abstract and where each result of this experiment would go in the paper | current |
| [scripts/train_temporal_mlp.py](scripts/train_temporal_mlp.py) | trains one temporal MLP per patient with its own seed, resumable from checkpoints; writes the train log and summary | current |
| [scripts/score_2x2x2.py](scripts/score_2x2x2.py) | scores the 2x2x2 cells (GARCH and situation bands, 4 measures, noise floor, patient bootstrap) per dataset and combined, and writes the verdict inputs | current |
| [scripts/figures_2x2x2.py](scripts/figures_2x2x2.py) | the four 2x2x2 figures, from the result CSVs only | current |
| [scripts/build_metabonet_panel.py](scripts/build_metabonet_panel.py) | memory-safe copy of the 12_10 panel builder (loads candidates 20 at a time), used only to rebuild the panel into a scratch dir for the drift check | current |
| [scripts/metabonet_v12_drift.py](scripts/metabonet_v12_drift.py) | compares MetaboNet v1.2 with what was built from the older copy (panel and OhioT1DM frames) | current |
| [results/verdict_inputs_11ds.md](results/verdict_inputs_11ds.md) | main run: every number the H87 to H90 verdicts use, with per-dataset, pooled-thirds and basic-interval checks | current |
| [results/verdict_inputs_10ds.md](results/verdict_inputs_10ds.md) | the same for the 10-dataset run (no OhioT1DM), the sensitivity check | current |
| [results/cells_2x2x2_11ds.csv](results/cells_2x2x2_11ds.csv) | every cell (scope x group x model x band x measure) with interval, dispersion and noise floor, 11 datasets | current |
| [results/cells_2x2x2_10ds.csv](results/cells_2x2x2_10ds.csv) | same, 10 datasets | current |
| [results/diffs_2x2x2_11ds.csv](results/diffs_2x2x2_11ds.csv) | model, group and band differences with percentile and basic intervals, 11 datasets | current |
| [results/diffs_2x2x2_10ds.csv](results/diffs_2x2x2_10ds.csv) | same, 10 datasets | current |
| [results/per_dataset_2x2x2_11ds.csv](results/per_dataset_2x2x2_11ds.csv) | key differences per dataset, 11 datasets | current |
| [results/per_dataset_2x2x2_10ds.csv](results/per_dataset_2x2x2_10ds.csv) | same, 10 datasets | current |
| [results/h90_per_dataset_2x2x2_11ds.csv](results/h90_per_dataset_2x2x2_11ds.csv) | situation minus GARCH per study (the H90 count), 11-dataset run | current |
| [results/h90_per_dataset_2x2x2_10ds.csv](results/h90_per_dataset_2x2x2_10ds.csv) | same, 10-dataset run | current |
| [results/lodo_2x2x2_11ds.csv](results/lodo_2x2x2_11ds.csv) | leave-one-dataset-out estimates, 11 datasets | current |
| [results/lodo_2x2x2_10ds.csv](results/lodo_2x2x2_10ds.csv) | same, 10 datasets | current |
| [results/pooled_thirds_2x2x2_11ds.csv](results/pooled_thirds_2x2x2_11ds.csv) | sensitivity check with thirds taken across all patients, 11 datasets | current |
| [results/pooled_thirds_2x2x2_10ds.csv](results/pooled_thirds_2x2x2_10ds.csv) | same, 10 datasets | current |
| [results/tir_groups_2x2x2_11ds.csv](results/tir_groups_2x2x2_11ds.csv) | per-patient training-period time in range and group (within-dataset and pooled thirds), 215 patients | current |
| [results/tir_groups_2x2x2_10ds.csv](results/tir_groups_2x2x2_10ds.csv) | same, 203 patients | current |
| [results/score_2x2x2_11ds.log](results/score_2x2x2_11ds.log), [.nohup](results/score_2x2x2_11ds.nohup) | scoring log of the 11-dataset run (121 s) | current |
| [results/score_2x2x2_10ds.log](results/score_2x2x2_10ds.log), [.nohup](results/score_2x2x2_10ds.nohup) | scoring log of the 10-dataset run (115 s) | current |
| [results/temporal_mlp_train_summary.csv](results/temporal_mlp_train_summary.csv) | one row per patient: seed, parameters, best epoch, validation and test RMSE, seconds (215 patients) | current |
| [results/train_temporal_mlp.log](results/train_temporal_mlp.log) | per-epoch training log, both training runs appended (10 datasets, then OhioT1DM) | current |
| [results/train_temporal_mlp.nohup](results/train_temporal_mlp.nohup), [train_temporal_mlp_ohiot1dm.nohup](results/train_temporal_mlp_ohiot1dm.nohup) | console output of the two training runs | current |
| [results/metabonet_v12_drift.md](results/metabonet_v12_drift.md) | MetaboNet v1.2 vs the older copy: no material drift | current |
| [results/metabonet_v12_drift_panel.csv](results/metabonet_v12_drift_panel.csv), [metabonet_v12_drift_ohio.csv](results/metabonet_v12_drift_ohio.csv) | per-source and per-patient drift tables | current |
| [figures/fig_2x2x2_cells_11ds.png](figures/fig_2x2x2_cells_11ds.png) | every measure for each model x group, both bands, 95% intervals (main run) | current |
| [figures/fig_2x2x2_disagree_11ds.png](figures/fig_2x2x2_disagree_11ds.png) | where the measures disagree: H87, H88 and H89 differences against their thresholds (main run) | current |
| [figures/fig_2x2x2_noise_floor_11ds.png](figures/fig_2x2x2_noise_floor_11ds.png) | observed per-situation unevenness vs its noise floor, per cell (main run) | current |
| [figures/fig_2x2x2_per_dataset_11ds.png](figures/fig_2x2x2_per_dataset_11ds.png) | per-dataset model differences and the H90 band difference (main run) | current |
| [figures/fig_2x2x2_cells_10ds.png](figures/fig_2x2x2_cells_10ds.png), [disagree](figures/fig_2x2x2_disagree_10ds.png), [noise_floor](figures/fig_2x2x2_noise_floor_10ds.png), [per_dataset](figures/fig_2x2x2_per_dataset_10ds.png) | the same four figures for the 10-dataset run | superseded by 11ds (kept as the sensitivity check) |

Outside this folder: `src/azt1d/glimmer/model.py` (`TemporalMLP`), `src/azt1d/glimmer/train.py` (`epoch_callback`), checkpoints in `data/processed/checkpoints/{temporal_mlp_v0, hupa_ucm_temporal_mlp_v0, ohiot1dm_temporal_mlp_v0, panel_<Src>_temporal_mlp_v0}`, `datasets/README.md` and `datasets/sources.csv` (MetaboNet v1.2). No files were carried forward from earlier weeks; `build_metabonet_panel.py` is an edited copy of the 12_10 builder, whose original stays in `work/12_10/scripts/`. Panel60 scripts and results (H91 to H94) will be listed when that run finishes.

## Judgment calls
- Week-start questions were not asked and Notion was not read, because the run is unattended. The goals and the finding come from the brief.
- No week folders exist for 19_10 through 16_11. They were not backfilled: that time went to the midterm paper, slides and process documentation, which live in `capstone/`, not in `work/`. The overview paragraph says so.
- The overview was updated by adding one paragraph rather than rewriting the 12_10 paragraph, so the 12_10 state stays readable. The date line was updated.
- The `last_read` dates in `.claude/notion_manifest.md` were not changed, since Notion was not read.
- H87 to H90 were added as rows at the end of the register table (after H86) and as a bullet under "Testing now", matching the existing layout.
- Work was committed on a new local branch `vps-2x2x2` and not pushed, as the brief asks, instead of the skill's usual commit and push.
- **MetaboNet parquet not downloaded; OhioT1DM left out of the experiment.** The paper (arXiv:2601.11505, Section 4 "How to Access MetaboNet") points to https://metabo-net.org/. Downloading needs an account (Auth0 login) and accepting a click-through Terms of Use (non-commercial research use, indemnify Replica Health and JAEB, New York law). The presigned download link (`.../prod/presign`) returns 401 without a login. That is not a plain public download, so per the brief no account was made and nothing was accepted. To get it: sign in at metabo-net.org, accept the Terms of Use, and pick "Full Dataset" (`metabonet_public.parquet`) under "Consolidated Downloads". The site is at release v1.2 (2026-10-06), so a fresh download may not match the file used earlier. There is no single license for the combined file: the binding terms are the click-through terms, and per-source licenses are listed on the site (several CC BY 4.0, SIESTA CC BY-NC-SA 2.5 AR). The catalog entries in `datasets/` were not changed, because nothing was imported. (Correction, later the same day: Tomer signed in and downloaded v1.2 himself; see the bullets below.)
- **Model A's seeds (found, not changed).** The existing AZT1D `cnn_lstm_v0` (work/14_9 notebook 04) and HUPA-UCM `hupa_ucm_cnn_lstm_v0` (work/5_10, work/28_9 scripts) never passed a seed to `train_subject_model`, whose default is `seed=0`, so every patient in those two datasets used seed 0. Only the panel CNN-LSTMs had one seed per patient (`crc32(f"{source}-{sid}")`). Each model is trained on a different patient's data, so the models differ, but this is the shared-seed pattern CLAUDE.md warns about. Model A was used as is, because the brief compares against the existing `cnn_lstm_v0` family, and retraining it would change the baseline. The temporal MLP uses `crc32(f"{dataset}-{sid}-mlp") % 2**31` for every patient.
- **Temporal MLP size.** Hidden sizes (25, 24) give 4,274 parameters, against 4,265 for the CNN-LSTM (6 features, 24-step window). Training settings are the same as `cnn_lstm_v0` (`train_subject_model`: 30 epochs, batch 64, learning rate 1e-3, patience 5, plain MSE, best checkpoint by validation RMSE). The only differences are `architecture="temporal_mlp"` and the seed.
- `train_subject_model` and `train_prepared_model` got an optional `epoch_callback=None` so the script can log every epoch. It defaults to None, so existing callers are unchanged.
- The 8 panel sources, AZT1D and HUPA-UCM do not need the parquet (`data/processed/metabonet_panel/` and the cached CNN-LSTM frames are on disk), so the experiment runs on 10 datasets. (Later: OhioT1DM was added once Tomer downloaded the file, giving the 11-dataset main run.)

- **Panel60 replication (H91 to H94), added on Tomer's instruction from the Mac session.** The brief had panel60 out of scope; Tomer changed that after the MetaboNet file arrived. The replication is scored on the panel60 patients who are not in the original 153-patient panel, so it uses patients the first run never saw. The full panel60 is a secondary check. The thresholds are copied from H87 to H90 unchanged. It was pre-registered after the 10-dataset results were seen, which is stated in the register.
- **Leftover panel60 checkpoints set aside.** Untracked folders `data/processed/checkpoints/panel60_<Src>_cnn_lstm_v0/` (dated 2026-10-19, 20 patients per source, 13 for BrisT1D) sit on the VPS with no `metabonet_panel60` data. They look like a partial run from the H84 attempt (pre-registered Oct 18). They are not reused or overwritten: the replication trains under new run names.
- **The 11-dataset run is the main result.** Tomer asked for OhioT1DM to be added to the main experiment, and the brief already said to include it if the file was obtained. The 10-dataset run came first and its results were seen before OhioT1DM was added; it is kept and reported as a sensitivity check. The only verdict that differs is H90 (not supported on 10 datasets, supported on 11), and the H90 entry says so.
- **H90 written as supported by the letter of the rule.** The pre-registered rule asks for point estimates below 0 in all four cells and the per-study count; it does not ask for intervals excluding 0. All four estimates are below 0 on 11 datasets, so the status is "Supported", with the fragility stated in the register: the worst-third intervals include 0, the 10-dataset estimates were positive, and OhioT1DM (4 patients per group) decides the sign.
- **H90 label confirmed by Tomer (2026-11-28, relayed from the Mac session).** Keep the pre-registered verdict, Supported, labelled weak, with the fragility note as written. Do not change it to inconclusive after seeing the data. H94 on panel60 is the real test of whether it holds.
- **The 8 held-out datasets for H90** are the MetaboNet panel studies used for H54 in 12_10 (Loop, DCLP3, DCLP5, PEDAP, Flair, IOBP2, ReplaceBG, BrisT1D). The per-study count uses all patients of each study, as H54 did, not each third separately.
- **Patient groups.** Time in range 70 to 180 mg/dL on each patient's first 64% of rows (the training portion, same row order as training). Bottom and top thirds within each dataset; the middle third is dropped from the group cells but kept in the "all patients" cells. Pooled thirds (across all patients) are a sensitivity check; they do not change any verdict.
- **Bootstrap design.** Patient-level cluster bootstrap, 1000 resamples, seed 23112026 (this script only). Patients are resampled within each dataset and group, so the dataset mix is fixed. One set of draws is shared by both models and both bands, so model and band differences are paired; the worst and best thirds are drawn independently. Percentile intervals are the main ones; basic intervals were computed as a check and change no verdict. In 1 of 944 saved differences the point estimate falls outside its percentile interval (coverage distances are absolute values, so this can happen); it is the ReplaceBG CNN-LSTM situation minus GARCH difference (-4.51, CI -4.36 to -1.81), which does not affect the H90 count.
- **Per-situation distance** is the mean |coverage - 80%| over the situations with at least 30 test windows (`group_bands.cov_err`). In the combined cells 24 of the 25 situations qualify.
- **Noise floor.** `group_bands.dispersion_null_shift`: situation labels circularly shifted by at least one day within each patient, 50 shifts, seed 23112027. It is a floor for dispersion (spread around the band's own overall coverage), not for the per-situation distance (spread around 80%), so it is compared with the observed dispersion.
- **RMSE** is of the point forecast before the GARCH mean shift, so it is the same for both bands.
- **Combined measures pool windows**, so datasets with more test windows weigh more (largest shares: AZT1D 11% of the worst third, HUPA-UCM 20% of the best third). HUPA-UCM cells are close to one-patient results (patient 27 has 105,795 training rows).
- **OhioT1DM CNN-LSTM frames** are the cached ones built from the older MetaboNet copy; the temporal MLP was trained on v1.2. The drift check showed the same patients, windows, targets and inputs, so the two are comparable. The 153-patient panel was not rebuilt or overwritten.
- **Panel rebuild for the drift check** used a copy of the 12_10 builder that loads candidates 20 at a time to stay within memory (lowest available memory 6,108 MB). The current builder loads 3x candidates where the Oct 17 build loaded 2x; no source needed more than its first 40, and the rebuild matched patient for patient.

## Remember
- Single-seed results are preliminary. Say so in every verdict.
- Each patient gets its own seed for the temporal MLP, never one shared seed.
- Test data stays out of fitting, calibration and early stopping.
- Pooled results can be dominated by one dataset (or, in HUPA-UCM, one patient). Report per dataset.
- The worst-controlled third spends more time in rare situations, so compare per-situation differences against the noise floor (`dispersion_null_shift`).
- Do not touch `capstone/paper/` this week; paper changes go into `docs/reframing_notes.md` only.
- H90 is supported only by the letter of the rule. Do not cite it as "works in every patient group": the worst-third gain is not shown and flipped sign between the 10- and 11-dataset runs.
- The situation band looks best when all patients are pooled, because the worst third's under-coverage and the best third's over-coverage cancel. Report it per group too.
- The situation band's narrower width in the worst third (about 19 mg/dL) comes with under-coverage (about 76%), so it is not a free gain. Compare at matched coverage before claiming one.
- The per-situation unevenness (about 6 points vs a noise floor of about 1) is the robust finding of this experiment, and it is the same for both forecasters and both groups.

## Open
Goals for the week (the 2x2x2 experiment from the brief):
- **Measure factor, two readings:** (a) the usual average coverage distance vs the per-situation coverage distance; (b) the point-forecast measure (RMSE) vs the band measure (per-situation coverage distance).
- **Model factor:** model A, the existing per-patient CNN-LSTM (`cnn_lstm_v0` family), vs model B, a new temporal MLP with a similar parameter count.
- **Patient cut:** time in range (70 to 180 mg/dL) computed on each patient's first 64% of data chronologically (the training portion only), bottom third vs top third taken within each dataset, with pooled thirds as a sensitivity check.
- Then: train the temporal MLP per patient, score the 8 cells with cluster-bootstrap intervals, make 2 to 4 figures, give verdicts on H87 to H90, and write paper reframing notes. (Done; see Outcomes.)
- MetaboNet parquet re-download: blocked, because metabo-net.org needs a login and acceptance of its terms (see Judgment calls). Tomer decides whether to sign in and accept. If the file is added later, run `train_temporal_mlp.py ohiot1dm` and rescore. (Resolved: Tomer downloaded v1.2; OhioT1DM trained and scored.)
- Panel60 replication (H91 to H94) is running (set up by a separate agent; scripts `scripts/panel60_*`, results `results/panel60/`). Verdicts and file list to be added when it finishes.
- Model A's seeds: the AZT1D and HUPA-UCM CNN-LSTMs used seed 0 for every patient, while the temporal MLP has one seed per patient. Decide whether to retrain model A with per-patient seeds before the comparison goes in the paper.
- A second training seed for both models, so the verdicts are no longer single-seed.
- `datasets/metabonet` points at the Mac path (`/Users/tomerweissman/Downloads/metabonet_public.parquet`) and dangles on the VPS. Fine for the Mac; leave as is unless the VPS copy becomes the main one.
- MetaboNet v1.2 has 15 sources; SIESTA is not in the loader's `KNOWN_SOURCES` (14). Add it if SIESTA is ever used.
- Tomer to review this branch and push from the Mac.
