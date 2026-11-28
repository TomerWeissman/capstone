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
