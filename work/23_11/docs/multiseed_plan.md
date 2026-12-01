# Multi-seed study plan (brief 3): comparing models with training randomness accounted for

Fixed on 2026-11-30, before any training for this study. Pre-registered hypotheses: H102, H103, H104 in `work/HYPOTHESES.md` (same commit as this file). Source: `~/capstone_brief3.md` from the Mac session, approved by Tomer. Kept in week `23_11` (the path the brief names) rather than starting `30_11`, so the study sits with the 2x2x2 work it continues.

## Question

Is the situation-stratified evaluation a way to compare models overall? Every architecture comparison so far used one training run per patient, and in the brief 2 exploration the same CNN-LSTM retrained with another seed differed from itself about as often as the CNN-LSTM differed from the temporal MLP. This study trains each model 6 times per patient and asks, situation by situation, whether the gap between architectures is larger than the spread between runs of the same architecture. No other comparisons are searched.

## Models and runs

- Per-patient CNN-LSTM (`cnn_lstm`) and per-patient temporal MLP (`temporal_mlp`), same inputs, 64/16/20 chronological split, scaling, loss (MSE), 30 epochs, batch 64, lr 1e-3, early stopping on validation (patience 5), as the v0 runs.
- K = 6 runs per model per patient. Seed for run k (k = 1..6): `zlib.crc32(f"{dataset}-{sid}-{model}-s{k}") % 2**31`, where `model` is `cnn_lstm` or `temporal_mlp` and `dataset` is the frames dataset name (for example `azt1d`, `hupa_ucm`, `ohiot1dm`, `panel:Loop`, `setc:Loop`).
- Fresh runs on both sets; the old single-seed checkpoints are not reused.
- Optional, secondary, only if time remains after everything else: per-patient CNN-Transformer, same K.
- Checkpoints resumable per (model, dataset, run k): `data/processed/checkpoints/ms_<dataset>_<model>_s<k>`.

## Bands

GARCH (main), fitted per run on that run's validation residuals, as before. Situation-aware band (Mondrian) as secondary. 80% nominal coverage. Test windows only for scoring; test data stays out of fitting, calibration and early stopping.

## Patient sets

- **Set E (first test):** the 215 exploration patients on 11 datasets (AZT1D, HUPA-UCM, OhioT1DM, the 8 original panel studies).
- **Set C (confirmation):** fresh MetaboNet v1.2 patients never used before (not in the 153-patient panel, not in panel60), same eligibility as the panels (at least 45 days, best 45-day stretch, at least 90% of readings present), continuing past panel60's patients in the same candidate order, up to 40 new patients per study from the 7 panel studies (Loop, DCLP3, DCLP5, PEDAP, Flair, IOBP2, ReplaceBG); fewer where not enough are eligible, counts reported. Built with the panel memory rules: candidates loaded in chunks of about 20, memory checked, stop below 1 GB available, never while training.

## Measures

25-situation grid (glucose now x 30-minute change), 60-minute horizon, situations with at least 30 test windows in the compared set of patients.

Per run r, per situation s:
- point error `RMSE_s` (mg/dL)
- band coverage distance `abs(c_s - 80)` (points)

Per run, overall:
- pooled RMSE; situation-balanced RMSE (mean over situations of `RMSE_s`)
- overall `abs(coverage - 80)`; per-situation coverage distance CE (`cov_err`)

Aggregation:
- **Model value** in a situation: mean over its 6 runs.
- **Architecture gap:** temporal MLP mean minus CNN-LSTM mean.
- **Seed range** in a situation: the largest absolute difference between any two runs of the same model, the larger of the two models' ranges.
- **Seed-robust difference:** the gap's 95% patient-level cluster-bootstrap interval excludes 0 (paired, patients resampled within dataset, 1000 resamples, run-averaged metrics recomputed in each resample) **and** `abs(gap)` is larger than the seed range in that situation.
- **Placebo:** within each model, runs s1..s3 vs s4..s6, same rule with 3-run means and 3-run seed ranges (the larger of the two halves' ranges). Counted per model and per family.
- **Overall (usual) comparison:** the same seed-robust rule on pooled RMSE, overall `abs(coverage - 80)`, situation-balanced RMSE and CE.

Bootstrap seeds: 30112026 for Set E, 30112027 for Set C.

## Strata

All patients (main, the only stratum the verdicts use); worst and best thirds of time in range within dataset, computed on each patient's training portion (secondary); 3x3 and 7x7 grids (sensitivity).

## Pre-registered claims

- **H102 (Set E) and H103 (Set C, confirmation):** the situation-stratified evaluation separates the two architectures beyond training randomness. Supported if, all patients, GARCH band, the number of situations with a seed-robust difference is at least 3 in at least one family (point error or coverage distance, counted separately, both reported), while the placebo gives at most 1 in that family for both models. Not supported if fewer than 3 in both families. Inconclusive if a count reaches 3 but the placebo exceeds 1 in that family.
- **H104 (Set C):** the stratified view adds information beyond the usual measure. Supported if H103 is supported and, in a family that qualified for H103, either (a) the usual overall measure of that family (pooled RMSE, or overall `abs(coverage - 80)`) has no seed-robust difference, or (b) the seed-robust situation differences do not all have the same sign. Not supported otherwise.
- Always reported, per family: the count, which situations, sign and size of each gap, the seed ranges, the placebo counts.

## Order of work

1. Time one patient per model, extrapolate, report the expected total.
2. Set E temporal MLP, Set E CNN-LSTM, build Set C, Set C temporal MLP, Set C CNN-LSTM (one training process at a time, `nice -n 10`, 2 threads).
3. Score Set E, record H102. Then score Set C once, record H103 and H104. No rule changes after seeing Set E.
4. Figures: 5x5 heat map of the gap with seed-robust cells marked next to the placebo; usual measure vs stratified summaries with seed ranges.
5. CNN-Transformer last, only if time remains, secondary.

One training seed set per patient and model (6 runs); results remain preliminary in the sense that patients and datasets are limited.
