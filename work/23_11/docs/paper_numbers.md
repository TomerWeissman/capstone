# Paper numbers: H87 to H107, with sources

Purpose: one line per number the paper is likely to cite, so the write-up can be checked against saved result files. Every number below is copied from a saved file named in its line; nothing here was recomputed. Written 2026-12-02 on branch `vps-2x2x2` (brief 4, part D).

How to read a line: number (unit, 95% interval) | what it is | hypothesis and verdict | source (file, then the table/section or the CSV key columns that identify the row).

Conventions used by the sources:
- Coverage measures in percentage points (pts); RMSE and width in mg/dL.
- "avg distance" = abs(overall coverage - 80), the usual measure. "per-situation distance" = CE = mean over situations of abs(c_s - 80), the stratified measure. Situations with at least 30 test windows (24 of 25 in all combined cells).
- Differences: temporal MLP minus CNN-LSTM ("model"), worst third minus best third ("group"), situation band minus GARCH ("band"), or A minus B as stated.
- H87 to H101: one training run per patient, so preliminary. H102 to H104: 6 runs per model, still preliminary (limited patients).
- Paths are relative to the repo root. CSV keys for the 2x2x2 files: `kind, scheme, scope, group, model, band, measure` (diffs) and `scheme, scope, group, model, band, measure` (cells); scheme is always `within` (within-dataset thirds) unless stated, scope `all` means all datasets combined.

Short names for the most used files:
- VI11 = `work/23_11/results/verdict_inputs_11ds.md`
- VI10 = `work/23_11/results/verdict_inputs_10ds.md`
- D11 = `work/23_11/results/diffs_2x2x2_11ds.csv`
- C11 = `work/23_11/results/cells_2x2x2_11ds.csv`
- VP60N = `work/23_11/results/panel60/verdict_inputs_p60new.md`
- VP60A = `work/23_11/results/panel60/verdict_inputs_p60all.md`
- DP60N = `work/23_11/results/panel60/diffs_2x2x2_p60new.csv`
- BC = `work/23_11/results/benchmark_confirm/verdicts.md`
- BE = `work/23_11/results/benchmark_explore/exploration_summary.md`
- FC = `work/23_11/results/fvp_confirm/verdicts.md`
- FE = `work/23_11/results/fvp_explore/exploration_summary.md`
- MSE = `work/23_11/results/multiseed/set_E/verdicts.md`
- MSC = `work/23_11/results/multiseed/set_C/verdicts.md`
- HYP = `work/HYPOTHESES.md`
- VPS = `work/23_11/VPS_RUN_SUMMARY.md`

## 1. Datasets and patient counts

| Number | What | Hypothesis / verdict | Source |
|---|---|---|---|
| 25 patients | AZT1D (development) | all | `datasets/README.md`, table row azt1d; VI11 "Patients" row AZT1D |
| 25 patients | HUPA-UCM (development) | all | `datasets/README.md`, row hupa_ucm; VI11 "Patients" row HUPA-UCM |
| 12 patients | OhioT1DM, taken from MetaboNet v1.2 | all | `datasets/README.md`, "Not on disk: OhioT1DM"; VI11 "Patients" row OhioT1DM |
| 153 patients (20 per study, BrisT1D 13) | Original MetaboNet held-out panel, 8 studies | H87 to H90, H102 | `datasets/README.md`, "Derived from MetaboNet: MetaboNet panel" |
| 215 patients, 11 datasets | Exploration set / Set E (AZT1D 25, HUPA-UCM 25, OhioT1DM 12, Loop 20, DCLP3 20, DCLP5 20, PEDAP 20, Flair 20, IOBP2 20, ReplaceBG 20, BrisT1D 13) | H87 to H90, H95 to H102 explorations | VI11 "Patients" row all; MSE last section "Patients per dataset" |
| 76 / 66 / 73 patients | Exploration set worst / middle / best third of time in range (within dataset) | H87 to H90 | VI11 "Patients" row all |
| 59.2% / 80.6% | Median time in range, worst / best third, exploration set | H87 to H90 | VI11 "Patients" row all, columns TIR worst / TIR best |
| 543,814 test windows | Exploration set, all patients | H87 to H90, H102 | VI11 "Combined cells" column windows (row CNN-LSTM all GARCH); `work/23_11/results/multiseed/set_E/overall.csv` n_windows, stratum all |
| 181,810 / 208,663 test windows | Exploration set worst / best third | H87 to H90 | VI11 "Combined cells" column windows |
| 203 patients, 10 datasets | 10-dataset sensitivity run without OhioT1DM | H87 to H90 sensitivity | VI10 "Patients" row all; VPS opening paragraph |
| 280 patients, 7 studies, 40 each | Confirmation set: panel60 patients not in the 153 panel (Loop, DCLP3, DCLP5, PEDAP, Flair, IOBP2, ReplaceBG; BrisT1D has none) | H91 to H101 | VP60N "Patients" row all; BC "Confirmation set" paragraph; FC header paragraph |
| 98 / 91 / 91 patients | Confirmation set worst / middle / best third | H91 to H94, H99 to H101 | VP60N "Patients" row all |
| 58.3% / 79.6% | Median time in range, worst / best third, confirmation set | H91 to H94 | VP60N "Patients" row all |
| 709,917 test windows | Confirmation set, all patients | H91 to H99 | VP60N "Combined cells" windows column (all rows); BC "Confirmation set" paragraph; FC H99 section |
| 247,241 / 231,646 test windows | Confirmation set worst / best third | H91 to H94, H100 | VP60N "Combined cells" windows column; FC H100 section |
| 433 patients, 8 studies (60 per study, BrisT1D 13) | Full panel60 (secondary check) | H91 to H94 secondary | VP60A "Patients" row all |
| 145 / 144 / 144 patients | Full panel60 worst / middle / best third | H91 to H94 secondary | VP60A "Patients" row all |
| BrisT1D 13 of 18 eligible | Panel60 build: BrisT1D patients available | H91 to H94 | VPS "Panel60 replication, What ran", stage 1 row |
| 212 patients, 7 studies | Set C (fresh MetaboNet v1.2 patients, zero overlap with the 153 panel and panel60) | H103, H104 | MSC header paragraph; VPS "Multi-seed study", Set C counts paragraph |
| Loop 40, DCLP3 40, DCLP5 39, PEDAP 3, Flair 10, IOBP2 40, ReplaceBG 40 | Set C patients per study | H103, H104 | `work/23_11/results/multiseed/setc_counts.csv` column passed; MSC last section "Patients per dataset" |
| Loop 835 / DCLP3 112 / DCLP5 100 / PEDAP 63 / Flair 113 / IOBP2 314 / ReplaceBG 208 | Set C: eligible patients per study in MetaboNet v1.2 | H103 | `work/23_11/results/multiseed/setc_counts.csv` column eligible |
| tried 40 / 40 / 40 / 3 / 16 / 49 / 41 | Set C: patients tried per study (Loop, DCLP3, DCLP5, PEDAP, Flair, IOBP2, ReplaceBG) | H103 | `work/23_11/results/multiseed/setc_counts.csv` column tried |
| 538,692 test windows | Set C, all patients | H103, H104 | `work/23_11/results/multiseed/set_C/overall.csv` n_windows, stratum all |
| 74 / 69 patients | Set C worst / best third (within study) | brief 4 (H105 to H107) uses these | `work/23_11/results/multiseed/set_C/overall.csv`, stratum tir_worst / tir_best, column n_patients |
| 187,478 / 175,689 test windows | Set C worst / best third | brief 4 | same file, stratum tir_worst / tir_best, column n_windows |
| 76 / 73 patients | Set E worst / best third | brief 4 | `work/23_11/results/multiseed/set_E/overall.csv`, stratum tir_worst / tir_best |
| 24 of 25 situations | Situations with at least 30 test windows (5x5 grid) in every main stratum of every set | all | VI11 H88 section "Situations with >= 30 windows: worst 24, best 24"; MSE and MSC tables "of 24"; BC "Confirmation set" paragraph |
| 9 / 48 situations | Situations used on the 3x3 / 7x7 grids (Set E, Set C, confirmation) | secondary | MSE / MSC secondary tables; FC H99 secondary table rows grid3x3 / grid7x7 |

## 2. Main 2x2x2 on the exploration set (H87 to H90, 215 patients, 11 datasets)

Bootstrap: patient-level cluster bootstrap within dataset, 1000 resamples, seed 23112026; noise floor 50 within-patient label shifts, seed 23112027 (VI11 header and noise-floor note).

### 2a. Combined cells, GARCH band

| Number | What | Hypothesis / verdict | Source |
|---|---|---|---|
| 1.51 pts (0.62 to 2.37) | Avg distance, CNN-LSTM, worst third | context for H87 to H89 | VI11 "Combined cells" row CNN-LSTM worst GARCH; C11 within, all, worst, CNN-LSTM, GARCH, avg_distance |
| 1.30 pts (0.06 to 2.77) | Avg distance, CNN-LSTM, best third | context | VI11 "Combined cells" row CNN-LSTM best GARCH |
| 1.19 pts (0.08 to 2.55) | Avg distance, temporal MLP, worst third | context | VI11 "Combined cells" row temporal MLP worst GARCH |
| 0.43 pts (0.02 to 1.14) | Avg distance, temporal MLP, best third | context | VI11 "Combined cells" row temporal MLP best GARCH |
| 6.01 pts (5.32 to 6.79) | Per-situation distance, CNN-LSTM, worst | context | VI11 "Combined cells" row CNN-LSTM worst GARCH; C11 ..., situation_distance |
| 6.32 pts (5.63 to 7.29) | Per-situation distance, CNN-LSTM, best | context | VI11 "Combined cells" row CNN-LSTM best GARCH |
| 5.88 pts (5.22 to 6.73) | Per-situation distance, temporal MLP, worst | context | VI11 "Combined cells" row temporal MLP worst GARCH |
| 6.20 pts (5.29 to 6.98) | Per-situation distance, temporal MLP, best | context | VI11 "Combined cells" row temporal MLP best GARCH |
| 5.73 / 5.60 pts | Per-situation distance, all patients, CNN-LSTM / MLP | context | VI11 "Combined cells" rows all GARCH |
| 5.70 / 6.10 pts (floor 0.97 / 1.12) | Observed dispersion (noise floor mean), CNN-LSTM worst / best | H88 context | VI11 "Combined cells" dispersion column; C11 situation_distance rows, columns dispersion, floor_mean |
| 5.67 / 6.16 pts (floor 0.97 / 1.11) | Observed dispersion (noise floor mean), MLP worst / best | H88 context | VI11 "Combined cells" dispersion column |
| 42.66 (41.00 to 44.24) / 32.40 (30.18 to 34.74) mg/dL | RMSE, CNN-LSTM, worst / best third | context | VI11 "Combined cells" RMSE column |
| 43.36 (41.83 to 44.83) / 32.70 (30.53 to 34.98) mg/dL | RMSE, MLP, worst / best third | context | VI11 "Combined cells" RMSE column |
| 37.66 / 38.27 mg/dL | RMSE, all patients, CNN-LSTM / MLP | context | VI11 "Combined cells" rows all GARCH |
| 81.51% / 81.30% / 81.19% / 80.43% | GARCH overall coverage, CNN-LSTM worst / best, MLP worst / best | context | VI11 "Combined cells" coverage column |

### 2b. Verdict inputs

| Number | What | Hypothesis / verdict | Source |
|---|---|---|---|
| -0.31 pts (-1.16 to +0.64) | Model diff, avg distance, worst third | H87 not supported | VI11 section H87; D11 kind "model: MLP - CNN-LSTM", all, worst, GARCH, avg_distance |
| -0.13 pts (-0.54 to +0.48) | Model diff, per-situation distance, worst third | H87 not supported (needs >= 2 pts) | VI11 section H87; D11 model, all, worst, GARCH, situation_distance |
| -0.87 pts (-2.01 to +0.37) | Model diff, avg distance, best third | H87 not supported | VI11 section H87; D11 model, all, best, GARCH, avg_distance |
| -0.12 pts (-0.99 to +0.37) | Model diff, per-situation distance, best third | H87 not supported | VI11 section H87; D11 model, all, best, GARCH, situation_distance |
| -0.31 pts (-1.58 to +0.70) | Group gap (worst - best), per-situation, CNN-LSTM | H88 not supported | VI11 section H88; D11 kind "group: worst - best", all, CNN-LSTM, GARCH, situation_distance |
| +0.20 pts (-1.44 to +1.92) | Group gap, avg distance, CNN-LSTM | H88 not supported | VI11 section H88; D11 group, CNN-LSTM, GARCH, avg_distance |
| -0.32 pts (-1.32 to +0.97) | Group gap, per-situation, MLP | H88 not supported | VI11 section H88; D11 group, temporal MLP, GARCH, situation_distance |
| +0.76 pts (-0.62 to +2.22) | Group gap, avg distance, MLP | H88 not supported | VI11 section H88; D11 group, temporal MLP, GARCH, avg_distance |
| +2.12 pts (+0.28 to +3.93) / +2.37 (+0.45 to +4.04) | Group gap, per-situation, situation band, CNN-LSTM / MLP (exploratory, not a verdict) | H88 note | HYP row H88; D11 group, CNN-LSTM / temporal MLP, situation, situation_distance |
| +0.70 mg/dL (+0.13 to +1.38) | Model diff, RMSE, worst third | H89 inconclusive | VI11 section H89; D11 model, all, worst, GARCH, rmse |
| +0.29 mg/dL (-0.04 to +0.61) | Model diff, RMSE, best third | H89 inconclusive | VI11 section H89; D11 model, all, best, GARCH, rmse |
| -0.45 pts (-1.86 to +1.11) | Band diff (situation - GARCH), per-situation, CNN-LSTM, worst | H90 supported (weak) | VI11 section H90; D11 kind "band: situation - GARCH", all, worst, CNN-LSTM, situation_distance |
| -2.88 pts (-4.18 to -1.46) | Band diff, per-situation, CNN-LSTM, best | H90 supported (weak) | VI11 section H90; D11 band, all, best, CNN-LSTM, situation_distance |
| -0.21 pts (-1.73 to +1.13) | Band diff, per-situation, MLP, worst | H90 supported (weak) | VI11 section H90; D11 band, all, worst, temporal MLP, situation_distance |
| -2.90 pts (-4.00 to -1.46) | Band diff, per-situation, MLP, best | H90 supported (weak) | VI11 section H90; D11 band, all, best, temporal MLP, situation_distance |
| 8 of 8 / 8 of 8 | Held-out studies where situation band < GARCH, CNN-LSTM / MLP (rule needs 7 of 8 for MLP) | H90 supported (weak) | VI11 section H90, table row "studies where situation < GARCH"; `work/23_11/results/h90_per_dataset_2x2x2_11ds.csv` column situation_below_garch |
| 5 of 8 (both) / 8 of 8 and 6 of 8 | By group: worst third (both models) / best third (CNN-LSTM, MLP) | H90 context | VI11 section H90 table rows "by group" |
| +0.17 (-1.25 to +1.76) / +0.30 (-1.30 to +1.70) pts | Band diff, worst third, CNN-LSTM / MLP, 10-dataset run (without OhioT1DM) | H90 fragility; 10-dataset verdict not supported | VI10 section H90 |
| -2.93 (-4.17 to -1.54) / -2.84 (-3.92 to -1.48) pts | Band diff, best third, CNN-LSTM / MLP, 10-dataset run | H90 sensitivity | VI10 section H90 |
| -4.65 (-4.91 to -3.09) / -4.40 (-4.65 to -2.94) pts | Band diff, per-situation, all patients, CNN-LSTM / MLP | context | VPS "Other results worth keeping", second bullet; D11 band, all, group all |
| 1 of 944 | Saved differences with point estimate outside the percentile interval (ReplaceBG, CNN-LSTM, situation - GARCH, -4.51 vs -4.36 to -1.81) | check | VI11 end of "basic bootstrap" section; VPS judgment calls |

### 2c. Situation band offsets by patient group (exploratory)

| Number | What | Hypothesis / verdict | Source |
|---|---|---|---|
| 75.75% / 75.91% | Situation band overall coverage, worst third, CNN-LSTM / MLP | exploratory | VI11 "Combined cells" rows worst situation, coverage column |
| 82.54% / 82.60% | Situation band overall coverage, best third, CNN-LSTM / MLP | exploratory | VI11 "Combined cells" rows best situation |
| 1.08 / 1.20 pts | Situation band per-situation distance, all patients, CNN-LSTM / MLP | exploratory | VI11 "Combined cells" rows all situation |
| 5.56 / 5.67 pts | Situation band per-situation distance, worst third, CNN-LSTM / MLP | exploratory | VI11 "Combined cells" rows worst situation |
| 3.44 / 3.30 pts | Situation band per-situation distance, best third, CNN-LSTM / MLP | exploratory | VI11 "Combined cells" rows best situation |
| -18.95 / -19.82 mg/dL | Band width diff (situation - GARCH), worst third, CNN-LSTM / MLP | exploratory | VPS "Other results worth keeping"; D11 band, all, worst, width |

### 2d. Per-patient-seed robustness check (AZT1D and HUPA-UCM CNN-LSTM retrained)

| Number | What | Hypothesis / verdict | Source |
|---|---|---|---|
| 50 seeds, 459 s | Retraining AZT1D + HUPA-UCM CNN-LSTM with one seed per patient | robustness, no verdict change | `work/23_11/results/pseed/robustness_note.md` "What changed" |
| +0.19 / +0.83 mg/dL | Mean test RMSE change v0 to pseed, AZT1D / HUPA-UCM | robustness | same note, "Per-patient test RMSE" table |
| -13.03 to +14.15 mg/dL | Range of per-patient RMSE change, HUPA-UCM | robustness | same note, same table |
| +0.01 (-0.45 to +0.44) / -0.10 (-0.94 to +0.48) pts | H87 per-situation model diff with pseed, worst / best | H87 still not supported | same note, H87 table |
| -0.43 (-1.69 to +0.79) pts | H88 per-situation group gap, CNN-LSTM, pseed | H88 still not supported | same note, H88 table |
| -0.49 (-2.04 to +1.06) / -2.73 (-3.91 to -1.49) pts | H90 band diff, CNN-LSTM worst / best, pseed | H90 still supported (weak) | same note, H90 table |

## 3. Panel60 replication (H91 to H94, 280 new patients)

Same rules and bootstrap as H87 to H90 (seed 23112026), primary run p60new.

| Number | What | Hypothesis / verdict | Source |
|---|---|---|---|
| 0.68 / 1.17 / 0.14 / 0.76 pts | GARCH avg distance, CNN-LSTM worst / best, MLP worst / best | context | VP60N "Combined cells" GARCH rows |
| 5.54 / 5.52 / 5.20 / 5.81 pts | GARCH per-situation distance, same four cells | context | VP60N "Combined cells" GARCH rows |
| 5.42 / 5.41 / 5.17 / 5.81 pts | Observed dispersion, same four cells | H92 context | VP60N "Combined cells" dispersion column |
| 0.85 / 0.95 / 0.84 / 0.97 pts | Noise floor mean, same four cells | H92 context | VP60N "Combined cells" dispersion column |
| 45.92 / 36.02 / 46.82 / 36.50 mg/dL | RMSE, CNN-LSTM worst / best, MLP worst / best | context | VP60N "Combined cells" RMSE column |
| -0.55 pts (-1.09 to +0.26) | Model diff, avg distance, worst | H91 not supported | VP60N section H87; DP60N model, all, worst, GARCH, avg_distance |
| -0.34 pts (-0.88 to +0.14) | Model diff, per-situation, worst | H91 not supported | VP60N section H87 |
| -0.41 pts (-0.96 to +0.13) | Model diff, avg distance, best | H91 not supported | VP60N section H87 |
| +0.29 pts (-0.34 to +0.84) | Model diff, per-situation, best | H91 not supported | VP60N section H87 |
| +0.02 pts (-0.90 to +0.89) | Group gap, per-situation, CNN-LSTM | H92 not supported | VP60N section H88 |
| -0.49 pts (-1.45 to +0.54) | Group gap, avg distance, CNN-LSTM | H92 not supported | VP60N section H88 |
| -0.61 pts (-1.39 to +0.13) | Group gap, per-situation, MLP | H92 not supported | VP60N section H88 |
| -0.62 pts (-1.30 to +0.34) | Group gap, avg distance, MLP | H92 not supported | VP60N section H88 |
| +0.91 mg/dL (+0.50 to +1.33) | Model diff, RMSE, worst | H93 inconclusive | VP60N section H89 |
| +0.48 mg/dL (+0.10 to +0.99) | Model diff, RMSE, best | H93 inconclusive | VP60N section H89 |
| -0.24 pts (-1.73 to +1.08) | Band diff, per-situation, CNN-LSTM, worst | H94 supported (weak) | VP60N section H90; DP60N band, all, worst, CNN-LSTM, situation_distance |
| -1.74 pts (-2.93 to -0.19) | Band diff, CNN-LSTM, best | H94 supported (weak) | VP60N section H90; DP60N band, all, best, CNN-LSTM |
| -0.64 pts (-1.88 to +0.76) | Band diff, MLP, worst | H94 supported (weak) | VP60N section H90 |
| -2.58 pts (-3.54 to -1.04) | Band diff, MLP, best | H94 supported (weak) | VP60N section H90 |
| 7 of 7 / 7 of 7 | Studies where situation band < GARCH, CNN-LSTM / MLP (rule needs 6 of 7) | H94 supported (weak) | VP60N section H90 table |
| 75.10% / 75.02% | Situation band coverage, worst third, CNN-LSTM / MLP (exploratory) | exploratory | VP60N "Combined cells" rows worst situation |
| 82.85% / 82.73% | Situation band coverage, best third, CNN-LSTM / MLP (exploratory) | exploratory | VP60N "Combined cells" rows best situation |
| 1.84 / 1.44 pts | Situation band per-situation distance, all new patients, CNN-LSTM / MLP | exploratory | VP60N "Combined cells" rows all situation |
| +1.52 (-0.26 to +2.82) / +1.32 (-0.36 to +2.82) pts | Group gap, per-situation, situation band, CNN-LSTM / MLP (exploratory) | exploratory | DP60N group, CNN-LSTM / temporal MLP, situation, situation_distance; VPS panel60 "Exploratory" |
| -0.35 (-0.75 to +0.00) / +0.01 (-0.51 to +0.50) pts | Full panel60 model diff, per-situation, worst / best | H91 secondary, agrees | VP60A section H87 |
| -0.09 (-0.81 to +0.59) / -0.45 (-1.05 to +0.21) pts | Full panel60 group gap, per-situation, CNN-LSTM / MLP | H92 secondary, agrees | VP60A section H88 |
| +0.64 mg/dL (+0.30 to +0.97) | Full panel60 model diff, RMSE, worst | H93 secondary, agrees | VP60A section H89 |
| -2.04 (-3.25 to -0.85) / -2.77 (-3.66 to -1.50) pts | Full panel60 band diff, best, CNN-LSTM / MLP | H94 secondary, agrees | VP60A section H90 |
| -0.81 (-2.02 to +0.29) / -0.99 (-2.09 to +0.14) pts | Full panel60 band diff, worst, CNN-LSTM / MLP | H94 secondary | VP60A section H90 |
| 8 of 8 / 8 of 8 | Full panel60 studies below GARCH | H94 secondary | VP60A section H90 table |

## 4. Benchmark (H95 to H98)

Exploration on 215 patients (seed 28112026), confirmation once on the 280 new panel60 patients (seed 28112027), temporal MLP `panel60_<Src>_temporal_mlp_rep`, all patients, 25-situation grid.

| Number | What | Hypothesis / verdict | Source |
|---|---|---|---|
| 1,285 comparisons (418 / 783 / 84) | Exploration comparisons: (i) forecasters, (ii) bands, (iii) known-answer and controls | selection for H95 to H98 | BE "Hits out of tries, by category" |
| 1,201 candidates: 487 situation-only, 86 average-only, 250 both, 378 neither | Exploration candidate classes | exploratory | BE "Hits out of tries, by category" row (i)+(ii) |
| 199 of 580 | Situation-only among candidates with no grid-calibrated band | exploratory | BE text under the category table |
| 0 of 22 / 0 of 90 | CNN-LSTM vs MLP comparisons separated in any way / other pairs among CNN-LSTM, MLP, CNN-Transformer, ensemble that were situation-only (112 in all) | exploratory | BE "Reading", second bullet; VPS benchmark phase 1 "0 of 112" |
| -6.70 pts (-7.43 to -6.04) | MLP minus linear extrapolation, per-patient conformal, per-situation distance | H95 not supported | BC "Summary" row H95 |
| +1.25 pts (+0.23 to +1.70) | Same pair, avg distance (separates too, class both) | H95 not supported | BC "Summary" row H95 |
| 78.70% vs 80.05% | Overall coverage, MLP per-patient conformal vs linear extrapolation | H95 | BC section H95, verdict bullet |
| -22.31 mg/dL (-23.12 to -21.42); 41.74 vs 64.05 | RMSE difference and RMSE values, MLP vs linear extrapolation | H95 context | BC section H95, RMSE bullet |
| -7.82 (-8.58 to -6.92) / +0.28 (-0.73 to +1.18) pts | H95 exploration per-situation / avg | exploratory | BC "Summary" row H95 |
| 7 of 7 | Studies situation-only, H95 | H95 context | BC section H95 per-study table |
| +5.47 pts (+5.12 to +5.73) | Per-patient conformal minus patient-scaled situation band, per-situation (MLP) | H96 supported (partly by construction) | BC "Summary" row H96 |
| +0.00 pts (-0.23 to +0.25) | Same pair, avg distance | H96 supported | BC "Summary" row H96 |
| 7.37 vs 1.90 pts | Per-situation distance of the two H96 bands | H96 | BC section H96 |
| +5.61 (+5.07 to +5.89) / -0.22 (-0.50 to +0.10) pts | H96 exploration | exploratory | BC "Summary" row H96 |
| +3.95 (+3.44 to +4.29) / +5.43 (+5.01 to +5.71) pts | H96 on 3x3 / 7x7 grid | secondary | BC "Secondary" table row H96 |
| +7.25 pts (+6.75 to +7.50) | Pooled conformal minus situation band, per-situation (MLP) | H97 supported (partly by construction) | BC "Summary" row H97 |
| -0.11 pts (-0.33 to +0.15) | Same pair, avg distance | H97 supported | BC "Summary" row H97 |
| 8.70 vs 1.44 pts; 78.97% vs 78.86% | Per-situation distance and coverage of the two H97 bands | H97 | BC section H97 |
| +7.25 (+6.34 to +7.46) / -0.29 (-0.46 to +0.56) pts | H97 exploration | exploratory | BC "Summary" row H97 |
| +5.10 (+4.63 to +5.48) / +7.08 (+6.60 to +7.46) pts | H97 on 3x3 / 7x7 grid | secondary | BC "Secondary" table row H97 |
| +2.76 pts (+2.40 to +3.13) | GARCH x1.5 at both extremes minus plain GARCH, per-situation | H98 supported (check passes) | BC "Summary" row H98 |
| +0.01 pts (-0.10 to +0.12) | Same pair, avg distance | H98 supported | BC "Summary" row H98 |
| 0.956 to 0.978 | Narrowing factor outside the widened situations | H98 | BC section H98 |
| 6 of 7 (DCLP3 +1.76, +1.13 to +2.76) | Studies situation-only, H98 | H98 context | BC section H98 |
| +2.34 (+1.90 to +2.85) / +0.00 (-0.10 to +0.13) pts | H98 exploration | exploratory | BC "Summary" row H98 |
| +0.52 pts (+0.24 to +0.98), 0 of 11 strata | Milder planted error x1.3 in hypo only (KA1), exploration | H98 pre-registration note | HYP row H98, pre-registration text |
| 17 of 18 | Seed control (CNN-LSTM seed 2 vs seed 1) "neither" in the benchmark exploration | exploratory | BE "Reading", known-answer bullet |

## 5. Forecast vs prediction (H99 to H101)

Exploration on 215 patients (seed 29112026), confirmation once on the 280 new panel60 patients (seed 29112027).

| Number | What | Hypothesis / verdict | Source |
|---|---|---|---|
| 710 comparisons (150 model pairs, 550 dataset pairs, 10 seed control) | Exploration size | selection for H99 to H101 | FE "Comparison count" line |
| 0 of 1,400 family classes | Forecast-family reversals in the exploration (balanced RMSE never reverses pooled RMSE) | exploratory | FE line "No forecast-family reversal anywhere" |
| forecast 0 / 170 / 33 / 101 / 396; prediction 5 / 19 / 63 / 54 / 559 | Classes of the 700 candidates (reversal / both / situation-only / usual-only / neither) | exploratory | FE candidates table; VPS forecast vs prediction exploration table |
| +1.13 to +1.57 mg/dL; 8 of 10 | Seed control balanced RMSE differences; forecast class situation-only in 8 of 10 | context for H99 to H101 | FE "Seed control" table; FC H99 context paragraph |
| prediction neither in 9 of 10 | Seed control, prediction family | context | FE "Seed control" table (one usual-only: GARCH tir_worst); VPS line "The prediction family was neither in 9 of 10" |
| +0.63 pts (+0.23 to +1.06) | F4 pooled CNN-LSTM minus F8 linear extrapolation, abs(coverage - 80), GARCH, all | H99 supported (reversal) | FC H99 table row "prediction, usual" |
| -4.85 pts (-5.50 to -4.28) | Same pair, `cov_err` | H99 supported | FC H99 table row "prediction, situation" |
| 3.54 vs 2.91 pts; 83.54% vs 82.91% | abs(coverage - 80) and coverage, F4 vs F8 | H99 | FC H99 table, confirmation A / B columns |
| 5.63 vs 10.48 pts | `cov_err`, F4 vs F8 | H99 | FC H99 table |
| -25.04 mg/dL (-25.81 to -24.25); 39.02 vs 64.05 | Pooled RMSE diff and values, F4 vs F8 | H99 context (forecast class both) | FC H99 table row "forecast, usual" |
| -25.39 mg/dL (-26.10 to -24.64); 43.34 vs 68.72 | Situation-balanced RMSE diff and values, F4 vs F8 | H99 context | FC H99 table row "forecast, situation-balanced" |
| +1.88 (+0.35 to +3.82) / -4.82 (-5.56 to -4.04) pts | H99 exploration, usual / `cov_err` | exploratory | FC H99 table, exploration column |
| 2 of 7 reversal, 5 of 7 situation-only | H99 per study | secondary | FC H99 per-study table |
| -2.16 mg/dL (-3.33 to -1.04); 40.19 vs 42.35 | F4 minus F5 ensemble mean, balanced RMSE, best third (91 / 91) | H100 not supported (class both) | FC H100 table |
| -0.96 mg/dL (-1.56 to -0.45); 34.32 vs 35.28 | Same, pooled RMSE | H100 not supported | FC H100 table |
| +3.70 pts (+3.06 to +4.28); 84.22% vs 80.52% | Same, abs(coverage - 80) and coverage | H100 (prediction usual-only) | FC H100 table |
| -0.74 pts (-1.47 to +0.09) | Same, `cov_err` | H100 | FC H100 table |
| +2.87 (+1.25 to +5.17) / +1.94 (-0.65 to +3.09) mg/dL | H100 exploration balanced / pooled RMSE (16 patients, AZT1D and HUPA-UCM) | exploratory | FC H100 table, exploration column |
| 1,400 models, 10,004 s | F5 ensemble: 5 members x 280 patients, training time | H100 | HYP row H100; `work/23_11/results/fvp_confirm/train_ens.log` last line |
| +3.30 mg/dL (-2.03 to +8.12); 42.53 vs 39.23 | Loop minus DCLP3 (F1), balanced RMSE, best third (13 / 13) | H101 not supported (class neither) | FC H101 table |
| -0.75 mg/dL (-6.29 to +4.26); 31.19 vs 31.94 | Same, pooled RMSE | H101 not supported | FC H101 table |
| -0.66 (-3.01 to +2.03) / +2.27 (-0.33 to +3.70) pts | Same, abs(coverage - 80) / `cov_err` | H101 (prediction neither) | FC H101 table |
| +6.75 (+2.03 to +11.33) mg/dL | H101 exploration balanced RMSE (7 vs 7 patients) | exploratory | FC H101 table, exploration column |
| -4.78 mg/dL (-8.54 to -0.94) | H101 on 3x3 grid, all patients, situation-only with opposite sign | secondary | FC H101 secondary table row grid3x3 |

## 6. Multi-seed study (H102 to H104)

Per-patient CNN-LSTM vs temporal MLP, 6 runs per model per patient (seed `crc32(f"{dataset}-{sid}-{model}-s{k}") % 2**31`), GARCH band, all patients, 24 situations. Paired cluster bootstrap within dataset, 1000 resamples; Set E seed 30112026, Set C seed 30112027. Seed-robust = 95% interval excludes 0 and abs(gap) > seed range. Placebo = runs s1-s3 vs s4-s6 within each model.

### 6a. Set E (215 patients, 11 datasets)

| Number | What | Hypothesis / verdict | Source |
|---|---|---|---|
| 6 runs per model; 1,290 fits per model | Training per model on Set E | H102 | MSE header; VPS multi-seed "What ran" |
| 2,282 s / 31,050 s (8.6 h) | Set E training time, MLP / CNN-LSTM | context | VPS multi-seed "What ran" table |
| 13 of 24 (interval excludes 0 in 15) | Point family (RMSE_s) seed-robust situations, all with MLP worse | H102 supported | MSE "Verdict H102" and point family section; `work/23_11/results/multiseed/set_E/counts.csv` row all, GARCH, point |
| placebo 0 / 0 | Point family placebo, CNN-LSTM / MLP | H102 supported | MSE "Verdict H102" |
| 3 of 24 (interval excludes 0 in 6) | Coverage family seed-robust situations (MLP better 2, worse 1) | H102 supported | MSE "Verdict H102"; set_E/counts.csv row all, GARCH, coverage |
| placebo 0 / 0 | Coverage family placebo | H102 supported | MSE "Verdict H102" |
| +0.52 to +3.57 mg/dL | Range of seed-robust point gaps | H102 | HYP row H102; MSE point table (robust rows) |
| +3.57 mg/dL (+1.30 to +6.38), seed range 2.91 | Largest point gap: 250 and over, fast fall | H102 | MSE point table row "250 and over, fast fall" |
| -1.46 pts (-2.34 to -0.66), seed range 0.97 | Coverage gap, under 70, fast fall (MLP better) | H102 | MSE coverage table row "under 70, fast fall" |
| -0.76 pts (-1.50 to -0.15), seed range 0.50 | Coverage gap, 120 to 180, flat (MLP better) | H102 | MSE coverage table row "120 to 180, flat" |
| +1.01 pts (+0.53 to +1.52), seed range 0.74 | Coverage gap, 120 to 180, slow rise (MLP worse) | H102 | MSE coverage table row "120 to 180, slow rise" |
| +0.72 mg/dL (+0.36 to +1.24), seed range 0.36, robust | Pooled RMSE gap; 38.42 vs 37.69 | H102 usual measure | MSE "Overall" table row pooled RMSE architecture |
| +1.01 mg/dL (+0.57 to +1.55), seed range 0.39, robust | Situation-balanced RMSE gap; 43.89 vs 42.88 | H102 | MSE "Overall" table |
| -0.61 pts (-1.14 to -0.16), seed range 0.39, robust | abs(overall coverage - 80) gap; 0.76 vs 1.37 | H102 | MSE "Overall" table |
| +0.06 pts (-0.20 to +0.29), seed range 0.30, not robust | CE gap; 5.65 vs 5.58 | H102 | MSE "Overall" table |
| 0 | Coverage family seed-robust situations with the situation band, all patients | secondary | MSE "Secondary" table row all, situation, coverage |
| 9 / 1 (point / coverage) | Seed-robust situations in the worst third, GARCH | secondary | MSE "Secondary" table rows tir_worst GARCH |
| 2 / 0 (point / coverage) | Seed-robust situations in the best third, GARCH | secondary | MSE "Secondary" table rows tir_best GARCH |
| 22 of 48 / 9 of 48 | 7x7 grid seed-robust, point / coverage (placebo MLP 1 in coverage) | secondary | MSE "Secondary" table rows grid7x7 GARCH |

### 6b. Set C (212 new patients, 7 studies)

| Number | What | Hypothesis / verdict | Source |
|---|---|---|---|
| 1,272 fits per model | Set C training per model | H103 | VPS multi-seed "What ran" |
| 12,863 s / 44,420 s (12.3 h) | Set C training time, MLP / CNN-LSTM | context | VPS multi-seed "What ran" table |
| 9 of 24 (interval excludes 0 in 13) | Point family seed-robust situations, all MLP worse | H103 supported | MSC "Verdict H103"; `work/23_11/results/multiseed/set_C/counts.csv` row all, GARCH, point |
| placebo 0 / 1 | Point family placebo, CNN-LSTM / MLP (MLP hit: 180 to 250, slow rise, +0.23) | H103 supported | MSC "Verdict H103" and "Placebo hits" line |
| 5 of 24 (interval excludes 0 in 6) | Coverage family seed-robust situations (MLP better 2, worse 3) | H103 supported (placebo at the limit) | MSC "Verdict H103"; set_C/counts.csv row all, GARCH, coverage |
| placebo 1 / 1 | Coverage family placebo, CNN-LSTM / MLP | H103 supported, thin margin | MSC "Verdict H103" and "Placebo hits" lines |
| +0.52 to +3.18 mg/dL | Range of seed-robust point gaps | H103 | HYP row H103; MSC point table |
| +3.18 mg/dL (+1.89 to +4.81), seed range 0.69 | Largest point gap: under 70, fast fall | H103 | MSC point table row "under 70, fast fall" |
| -1.51 pts (-2.55 to -0.48), seed range 1.29 | Coverage gap, under 70, fast fall (MLP better; replicates Set E -1.46) | H103 | MSC coverage table row "under 70, fast fall" |
| -0.71 pts (-1.18 to -0.22), seed range 0.54 | Coverage gap, 70 to 120, fast fall (MLP better) | H103 | MSC coverage table row "70 to 120, fast fall" |
| +0.75 pts (+0.33 to +1.23), seed range 0.50 | Coverage gap, 120 to 180, slow rise (MLP worse; replicates Set E +1.01) | H103 | MSC coverage table row "120 to 180, slow rise" |
| +1.49 pts (+0.80 to +2.13), seed range 0.86 | Coverage gap, 120 to 180, fast rise (MLP worse) | H103 | MSC coverage table row "120 to 180, fast rise" |
| +2.03 pts (+0.94 to +3.20), seed range 1.72 | Coverage gap, 250 and over, slow fall (MLP worse) | H103 | MSC coverage table row "250 and over, slow fall" |
| +0.36 mg/dL (+0.12 to +0.64), seed range 0.21, robust | Pooled RMSE gap; 40.85 vs 40.48 | H104: point family condition (a) not met | MSC "Verdict H104" and "Overall" table |
| +0.60 mg/dL (+0.24 to +1.05), seed range 0.24, robust | Situation-balanced RMSE gap; 45.69 vs 45.10 | context | MSC "Overall" table |
| -0.36 pts (-0.65 to -0.09), seed range 0.31, robust | abs(overall coverage - 80) gap; 0.63 vs 0.99 | H104: coverage condition (a) not met | MSC "Verdict H104" and "Overall" table |
| -0.05 pts (-0.27 to +0.21), seed range 0.30, not robust | CE gap; 4.92 vs 4.97 | H104 context | MSC "Overall" table |
| 2 lower / 3 higher (mixed signs) | Seed-robust coverage situations by sign | H104 supported via (b) | MSC "Verdict H104" coverage bullet |
| 0 lower / 9 higher (one sign) | Seed-robust point situations by sign | H104 point family: (b) not met | MSC "Verdict H104" point bullet |
| 1 | Coverage family seed-robust situations with the situation band, all patients | secondary | MSC "Secondary" table row all, situation, coverage |
| 5 / 0 (point / coverage) | Seed-robust situations in the worst third, GARCH (placebo MLP 2 in point) | secondary | MSC "Secondary" table rows tir_worst GARCH |
| 7 / 2 (point / coverage) | Seed-robust situations in the best third, GARCH | secondary | MSC "Secondary" table rows tir_best GARCH |
| 0.5 to 3.6 mg/dL; 0.7 to 2.0 pts | Size of seed-robust gaps across both sets | H102, H103 summary | VPS multi-seed "Verdicts" bullets |

## 7. Other numbers in the current draft (outside H87 to H104)

These appear in `capstone/paper/body.tex` and come from earlier weeks. Listed so the morning check knows where they live.

| Number | What | Source |
|---|---|---|
| 2.25 to 4.19 vs 5.48 to 6.76 pts | H54 external validation: situation band vs GARCH per-situation distance, 8 panel studies (paper: "2.3 to 4.2 ... 5.5 to 6.8") | HYP row H54; `work/12_10/results/verdict_h54_h56_h60.txt`, column err_situation, rows "situation (Mondrian)" and "GARCH" |
| 78.49% to 81.20% | H54 situation band overall coverage across the 8 studies (paper: "78.5% to 81.2%") | `work/12_10/results/verdict_h54_h56_h60.txt`, column coverage, rows "situation (Mondrian)" |
| 69 children | Panel patients under 18 (paper: "69 of them under 18") | HYP row H67 |
| 62% to 91% / 72% to 82% | GARCH and situation band coverage range across situations, pooled (paper Figure 1) | Only found in earlier drafts: `work/12_10/docs/paper_draft.md` line 15 and 101, `work/12_10/docs/paper_manuscript.md` line 16. Not traced to a saved result file in this check. |

## 8. Brief 4 (H105 to H107, datasets, 2x2x2 table on 6-run models)

Brief 3 checkpoints (per-patient CNN-LSTM and temporal MLP, 6 runs each), no new training. Group gap = worst third minus best third of time in range (within dataset, brief 3 strata), 6-run means; seed range = max minus min over runs of the per-run gap; unpaired patient-cluster bootstrap within dataset within group, 1000 resamples; seed-robust = 95% interval excludes 0 and abs(gap) > seed range. Placebo = 20 random same-size splits of the worst plus best patients within dataset; the rule uses the median count over the 20 splits. GARCH band unless stated, 24 situations in every comparison. Six runs per model: preliminary.

Short names: GE = `work/23_11/results/groups_datasets/set_E/verdicts.md`, GC = `work/23_11/results/groups_datasets/set_C/verdicts.md`, CE_ = `work/23_11/results/groups_datasets/set_E/counts.csv`, CC_ = `work/23_11/results/groups_datasets/set_C/counts.csv` (key columns `band, model, family`), T3 = `work/23_11/results/groups_datasets/table_2x2x2/table_2x2x2.md` (CSV: `table_2x2x2.csv` in the same folder), DSC = `work/23_11/results/groups_datasets/datasets_C/summary.md`, DSE = `work/23_11/results/groups_datasets/datasets_E/summary.md`.

### 8a. H105, Set E (215 patients, 11 datasets, bootstrap seed 2122026)

| Number | What | Hypothesis / verdict | Source |
|---|---|---|---|
| 76 / 73 | Patients in the worst / best third | H105 | GE header; CE_ |
| 8 of 24 (3 worst higher, 5 lower) | Coverage family seed-robust situations, CNN-LSTM | H105 supported (coverage family qualifies) | GE "Verdict H105"; CE_ row GARCH, cnn_lstm, coverage |
| 7 of 24 (3 higher, 4 lower) | Coverage family seed-robust situations, temporal MLP | H105 supported | GE "Verdict H105"; CE_ row GARCH, temporal_mlp, coverage |
| median 1, max 4 / median 1, max 3 | Coverage family placebo, CNN-LSTM / MLP (mean 1.1 / 1.1) | H105 supported | GE "Verdict H105"; CE_ coverage rows, columns placebo_median, placebo_max, placebo_mean |
| 18 of 24 (all worst higher) | Point family seed-robust situations, CNN-LSTM | point family does not qualify (placebo median 1.5) | GE "Verdict H105"; CE_ row GARCH, cnn_lstm, point |
| 19 of 24 (all worst higher) | Point family seed-robust situations, temporal MLP | point family does not qualify | GE "Verdict H105"; CE_ row GARCH, temporal_mlp, point |
| median 1.5, max 9 / median 1, max 15 | Point family placebo, CNN-LSTM / MLP (mean 2.2 / 1.65) | reason the point family does not qualify | GE "Verdict H105"; CE_ point rows |
| +10.23 mg/dL (+7.24 to +13.01), seed range 0.42, robust; 42.62 vs 32.39 | Pooled RMSE group gap, CNN-LSTM (placebo splits robust 2 of 20) | usual measure | GE "Usual measures and stratified summaries, GARCH band" |
| +11.15 mg/dL (+8.13 to +13.84), seed range 0.88, robust; 43.82 vs 32.67 | Pooled RMSE group gap, MLP (1 of 20) | usual measure | GE same table |
| +7.47 mg/dL (+3.97 to +10.34), seed range 0.67, robust | Situation-balanced RMSE group gap, CNN-LSTM | context | GE same table |
| +8.74 mg/dL (+5.14 to +11.74), seed range 0.72, robust | Situation-balanced RMSE group gap, MLP | context | GE same table |
| -0.27 pts (-1.99 to +1.52), seed range 1.49, not robust | abs(overall coverage - 80) group gap, CNN-LSTM | usual measure | GE same table |
| +0.16 pts (-0.78 to +1.44), seed range 0.80, not robust | abs(overall coverage - 80) group gap, MLP | usual measure | GE same table |
| -0.19 pts (-1.14 to +0.77), 0.70 / -0.71 (-1.69 to +0.52), 0.60, not robust | CE group gap, CNN-LSTM / MLP | context | GE same table |
| +5.01 pts (+1.77 to +8.01), seed range 1.94 / +4.42 (+1.38 to +7.38), 0.70 | Coverage gap, 120 to 180, fast rise, CNN-LSTM / MLP (worst third further from 80%) | H105 | GE coverage tables, row "120 to 180, fast rise" |
| -4.45 pts (-6.82 to -2.18), 1.63 / -5.98 (-8.26 to -3.67), 2.18 | Coverage gap, 180 to 250, fast rise, CNN-LSTM / MLP (worst third closer to 80%) | H105 | GE coverage tables, row "180 to 250, fast rise" |
| 7 / 6 (all worst higher), placebo median 0 / 0 | Coverage family seed-robust situations with the situation band, CNN-LSTM / MLP | secondary | CE_ rows situation, coverage |

### 8b. H106 and H107, Set C (212 patients, 7 studies, bootstrap seed 2122027)

| Number | What | Hypothesis / verdict | Source |
|---|---|---|---|
| 74 / 69 | Patients in the worst / best third | H106 | GC header; CC_ |
| 19 of 24 (16 worst higher, 3 lower) | Point family seed-robust situations, CNN-LSTM | H106 supported; H107 (b) met for CNN-LSTM | GC "Verdict H106", "Verdict H107"; CC_ row GARCH, cnn_lstm, point |
| 16 of 24 (16 higher, 0 lower) | Point family seed-robust situations, MLP | H106 supported; H107 (b) not met for MLP | GC same; CC_ row GARCH, temporal_mlp, point |
| median 1, max 6 / median 1, max 7 | Point family placebo, CNN-LSTM / MLP (mean 1.6 / 1.95) | H106 supported | GC "Verdict H106"; CC_ point rows |
| 8 of 24 (4 higher, 4 lower) | Coverage family seed-robust situations, CNN-LSTM (interval excludes 0 in 9) | H106 supported; H107 (b) met | GC "Verdict H106", "Verdict H107"; CC_ row GARCH, cnn_lstm, coverage |
| 8 of 24 (4 higher, 4 lower) | Coverage family seed-robust situations, MLP | H106 supported; H107 (b) met | GC same; CC_ row GARCH, temporal_mlp, coverage |
| median 1, max 6 / median 1, max 3 | Coverage family placebo, CNN-LSTM / MLP (mean 1.0 / 1.0) | H106 supported | GC "Verdict H106"; CC_ coverage rows |
| +9.73 mg/dL (+7.73 to +11.60), seed range 0.35, robust; 45.27 vs 35.54 | Pooled RMSE group gap, CNN-LSTM (placebo splits robust 3 of 20) | H107 point (a) not met, as expected | GC "Verdict H107"; GC "Usual measures and stratified summaries, GARCH band" |
| +10.34 mg/dL (+8.30 to +12.44), seed range 0.31, robust; 45.81 vs 35.46 | Pooled RMSE group gap, MLP (1 of 20) | H107 point (a) not met | GC same |
| +4.20 mg/dL (+2.01 to +6.43), 0.21 / +5.43 (+3.30 to +7.70), 0.59, robust | Situation-balanced RMSE group gap, CNN-LSTM / MLP | context | GC usual measures table |
| -0.18 pts (-1.08 to +0.84), seed range 1.14, not robust; 0.83 vs 1.01 | abs(overall coverage - 80) group gap, CNN-LSTM | H107 coverage (a) met | GC "Verdict H107"; usual measures table |
| -0.42 pts (-1.23 to +0.51), seed range 0.67, not robust; 0.41 vs 0.84 | abs(overall coverage - 80) group gap, MLP | H107 coverage (a) met | GC same |
| -0.15 pts (-0.90 to +0.67), 0.72 / -0.20 (-0.98 to +0.74), 0.46, not robust | CE group gap, CNN-LSTM / MLP | context | GC usual measures table |
| +4.81 pts (+2.37 to +7.01), 1.67 / +4.84 (+2.46 to +7.04), 1.80 | Coverage gap, 120 to 180, fast rise, CNN-LSTM / MLP (same sign as Set E) | H106 | GC coverage tables, row "120 to 180, fast rise" |
| -6.45 pts (-8.13 to -4.63), 2.18 / -7.30 (-8.72 to -5.40), 2.08 | Coverage gap, 180 to 250, fast rise, CNN-LSTM / MLP (same sign as Set E) | H106 | GC coverage tables, row "180 to 250, fast rise" |
| 7 (5 higher, 2 lower) / 6 (6 higher, 0 lower); usual abs(overall coverage - 80) robust with this band (+2.86, +2.44) | Situation band, coverage family, CNN-LSTM / MLP | secondary | CC_ rows situation, coverage; GC "Usual measures and stratified summaries, situation band" |

### 8c. The 2x2x2 table on the 6-run models (descriptive)

Each cell: 6-run mean [95% bootstrap interval, 1000 resamples, seed 2122029] (seed range). Pooled and situation-balanced RMSE in mg/dL, abs(overall coverage - 80) and CE in points. Means match brief 3 to within 1.78e-15 (`work/23_11/results/groups_datasets/table_2x2x2/consistency_brief3.csv`).

| Number | What | Source |
|---|---|---|
| 42.62 [41.00, 44.16] (0.42) | Set E, CNN-LSTM, worst (76), pooled RMSE | T3 "Set E, GARCH band" |
| 46.19 [44.46, 47.86] (0.45) | Set E, CNN-LSTM, worst, situation-balanced RMSE | T3 same |
| 1.15 [0.45, 2.24] (0.90) | Set E, CNN-LSTM, worst, abs(overall coverage - 80) | T3 same |
| 5.88 [5.32, 6.65] (0.35) | Set E, CNN-LSTM, worst, CE | T3 same |
| 32.39 [30.03, 34.62] (0.35) | Set E, CNN-LSTM, best (73), pooled RMSE | T3 same |
| 38.72 [36.44, 41.49] (0.47) | Set E, CNN-LSTM, best, situation-balanced RMSE | T3 same |
| 1.42 [0.30, 3.07] (0.73) | Set E, CNN-LSTM, best, abs(overall coverage - 80) | T3 same |
| 6.07 [5.59, 6.80] (0.57) | Set E, CNN-LSTM, best, CE | T3 same |
| 37.69 [36.04, 39.27] (0.22) | Set E, CNN-LSTM, all (215), pooled RMSE | T3 same |
| 42.88 [41.31, 44.50] (0.33) | Set E, CNN-LSTM, all, situation-balanced RMSE | T3 same |
| 1.37 [0.56, 2.18] (0.39) | Set E, CNN-LSTM, all, abs(overall coverage - 80) | T3 same |
| 5.58 [5.20, 5.97] (0.22) | Set E, CNN-LSTM, all, CE | T3 same |
| 43.82 [42.19, 45.40] (0.85) | Set E, MLP, worst, pooled RMSE | T3 same |
| 47.65 [45.76, 49.34] (0.69) | Set E, MLP, worst, situation-balanced RMSE | T3 same |
| 0.72 [0.27, 1.98] (0.97) | Set E, MLP, worst, abs(overall coverage - 80) | T3 same |
| 5.72 [5.21, 6.54] (0.63) | Set E, MLP, worst, CE | T3 same |
| 32.67 [30.35, 34.89] (0.13) | Set E, MLP, best, pooled RMSE | T3 same |
| 38.91 [36.65, 41.70] (0.30) | Set E, MLP, best, situation-balanced RMSE | T3 same |
| 0.55 [0.18, 1.32] (0.68) | Set E, MLP, best, abs(overall coverage - 80) | T3 same |
| 6.43 [5.59, 7.27] (0.54) | Set E, MLP, best, CE | T3 same |
| 38.42 [36.68, 39.91] (0.36) | Set E, MLP, all, pooled RMSE | T3 same |
| 43.89 [42.19, 45.52] (0.39) | Set E, MLP, all, situation-balanced RMSE | T3 same |
| 0.76 [0.18, 1.32] (0.38) | Set E, MLP, all, abs(overall coverage - 80) | T3 same |
| 5.65 [5.19, 6.07] (0.30) | Set E, MLP, all, CE | T3 same |
| 45.27 [43.79, 46.66] (0.36) | Set C, CNN-LSTM, worst (74), pooled RMSE | T3 "Set C, GARCH band" |
| 47.87 [46.27, 49.37] (0.33) | Set C, CNN-LSTM, worst, situation-balanced RMSE | T3 same |
| 0.83 [0.32, 1.58] (0.71) | Set C, CNN-LSTM, worst, abs(overall coverage - 80) | T3 same |
| 5.13 [4.87, 5.96] (0.56) | Set C, CNN-LSTM, worst, CE | T3 same |
| 35.54 [34.14, 36.98] (0.11) | Set C, CNN-LSTM, best (69), pooled RMSE | T3 same |
| 43.68 [41.93, 45.17] (0.34) | Set C, CNN-LSTM, best, situation-balanced RMSE | T3 same |
| 1.01 [0.34, 1.78] (0.72) | Set C, CNN-LSTM, best, abs(overall coverage - 80) | T3 same |
| 5.28 [4.96, 6.04] (0.29) | Set C, CNN-LSTM, best, CE | T3 same |
| 40.48 [39.51, 41.59] (0.20) | Set C, CNN-LSTM, all (212), pooled RMSE | T3 same |
| 45.10 [44.13, 46.11] (0.24) | Set C, CNN-LSTM, all, situation-balanced RMSE | T3 same |
| 0.99 [0.52, 1.43] (0.31) | Set C, CNN-LSTM, all, abs(overall coverage - 80) | T3 same |
| 4.97 [4.66, 5.49] (0.30) | Set C, CNN-LSTM, all, CE | T3 same |
| 45.81 [44.18, 47.38] (0.41) | Set C, MLP, worst, pooled RMSE | T3 same |
| 48.54 [46.87, 50.17] (0.36) | Set C, MLP, worst, situation-balanced RMSE | T3 same |
| 0.41 [0.20, 1.02] (0.59) | Set C, MLP, worst, abs(overall coverage - 80) | T3 same |
| 5.16 [4.83, 6.05] (0.35) | Set C, MLP, worst, CE | T3 same |
| 35.46 [34.04, 36.83] (0.18) | Set C, MLP, best, pooled RMSE | T3 same |
| 43.11 [41.56, 44.51] (0.53) | Set C, MLP, best, situation-balanced RMSE | T3 same |
| 0.84 [0.20, 1.66] (0.45) | Set C, MLP, best, abs(overall coverage - 80) | T3 same |
| 5.36 [4.91, 6.17] (0.35) | Set C, MLP, best, CE | T3 same |
| 40.85 [39.78, 42.03] (0.21) | Set C, MLP, all, pooled RMSE | T3 same |
| 45.69 [44.60, 46.76] (0.22) | Set C, MLP, all, situation-balanced RMSE | T3 same |
| 0.63 [0.21, 1.06] (0.31) | Set C, MLP, all, abs(overall coverage - 80) | T3 same |
| 4.92 [4.61, 5.42] (0.16) | Set C, MLP, all, CE | T3 same |

The same table with the situation band is in T3 sections "Set E, situation band" and "Set C, situation band" (RMSE cells identical; coverage cells differ).

### 8d. Datasets (EXPLORATORY, no verdict)

Same unpaired rule, gap = study X minus study Y, bootstrap within study, seed 2122028; placebo = 20 random equal-size splits of each study. Studies differ in patients, devices and protocols, so a gap is not attributable to any one of these.

| Number | What | Hypothesis / verdict | Source |
|---|---|---|---|
| 5 studies, 10 pairs (Loop 40, DCLP3 40, DCLP5 39, IOBP2 40, ReplaceBG 40) | Set C dataset comparison | exploratory | DSC header |
| 100 (per pair 2 to 16) / 93 (2 to 17) | Point family seed-robust situations summed over 10 pairs, CNN-LSTM / MLP | exploratory | DSC "Totals over pairs" |
| 21 (per pair 0 to 5) / 26 (0 to 6) | Coverage family seed-robust situations summed over 10 pairs, CNN-LSTM / MLP | exploratory | DSC "Totals over pairs" |
| point 1 to 2, coverage 1 | Placebo median per study (max up to 10 point, 5 coverage) | exploratory | DSC "Placebo" table |
| 7 of 10 / 7 of 10 pairs | Pairs whose pooled RMSE gap is robust, CNN-LSTM / MLP | exploratory | DSC "Pairs" table, column pooled RMSE gap |
| 1 of 10 / 0 of 10 pairs | Pairs whose abs(overall coverage - 80) gap is robust (Loop vs ReplaceBG, -1.53, -2.11 to -0.15, CNN-LSTM) | exploratory | DSC "Pairs" table, column cov distance gap |
| 10 studies, 45 pairs (AZT1D 25, HUPA-UCM 25, BrisT1D 13, other 7 panel studies 20 each) | Set E dataset comparison | exploratory | DSE header |
| 160 (per pair 0 to 13) / 158 (0 to 15) | Point family seed-robust situations over 45 pairs, CNN-LSTM / MLP | exploratory | DSE "Totals over pairs" |
| 90 (per pair 0 to 7) / 126 (0 to 7) | Coverage family seed-robust situations over 45 pairs, CNN-LSTM / MLP | exploratory | DSE "Totals over pairs" |
| point 1 to 2, coverage 0 to 1 | Placebo median per study (max up to 12 point, 5 coverage) | exploratory | DSE "Placebo" table |

## 9. Mismatches with the current paper draft

Checked `capstone/paper/abstract.tex` and `capstone/paper/body.tex` against the files above. No numeric value in the draft contradicts a saved file: every number checked (the four-cell GARCH ranges 0.4 to 1.5 and 5.9 to 6.3 pts, dispersion 5.7 to 6.2 vs floor 1.0 to 1.1, the confirmation ranges 0.1 to 1.2, 5.2 to 5.8 and 0.8 to 1.0, the situation-band offsets 75.8 / 75.9 / 82.5 / 82.6 and 75.0 to 75.1 / 82.7 to 82.9, H87 to H101 estimates and intervals, 1,285 / 112 / 710 counts, 0.956 to 0.978, the 10-dataset worst-third sign flip, TIR medians 59.2 / 80.6 and 58.3 / 79.6, 62 / 153 / 280 / 495 patient counts) matches its source after rounding. The items below are where the draft and the saved files disagree in content or are not yet traceable.

| Draft says | Saved file says | Paths |
|---|---|---|
| "All results use one training run per patient and are preliminary" (Results opening; abstract last sentence; Discussion "Every model was trained once per patient") | H102 to H104 use 6 training runs per model per patient (Set E and Set C) | `capstone/paper/body.tex` section Results, first paragraph; `capstone/paper/abstract.tex`; MSE and MSC headers |
| "it does not separate similar neural forecasters, which turned out to be equally uneven" (Introduction, contributions); "It did not separate similar neural forecasters" (abstract, Discussion) | With 6 runs, the per-situation view separates CNN-LSTM and temporal MLP beyond training randomness: 13 (E) and 9 (C) seed-robust point situations, 3 (E) and 5 (C) coverage situations, placebo 0 to 1. The CE summary alone does not separate them (Set E +0.06, -0.20 to +0.29; Set C -0.05, -0.27 to +0.21; both not robust). The draft statement holds for CE and single-run comparisons, not for the per-situation counts | `capstone/paper/body.tex` Introduction and Discussion; `capstone/paper/abstract.tex`; MSE "Verdict H102" and "Overall" table; MSC "Verdict H103" and "Overall" table |
| "A situation-balanced version of point error confirmed no claim" (abstract); "differences in where similar models make their point errors cannot be told apart from training randomness with one run per patient" (Discussion) | Accurate for H100 and H101. H103 (Set C) confirmed a point-family claim with 6 runs: 9 seed-robust situations, placebo 0 and 1; situation-balanced RMSE gap +0.60 (+0.24 to +1.05), seed range 0.24 | `capstone/paper/abstract.tex`; `capstone/paper/body.tex` Discussion; MSC "Verdict H103", "Overall" table |
| "495 people with type 1 diabetes from 11 public datasets" and "Four experiments were run" | Set C adds 212 further MetaboNet v1.2 patients (Loop 40, DCLP3 40, DCLP5 39, PEDAP 3, Flair 10, IOBP2 40, ReplaceBG 40) and a fifth (multi-seed) experiment; not in the draft or its Table 2 / verdict table | `capstone/paper/body.tex` Introduction, Data, Methods "Experiments", Table tab:verdicts; `work/23_11/results/multiseed/setc_counts.csv`; MSC |
| "its coverage ranged from 62% to 91% across situations ... The situation-aware band stayed between 72% and 82%" (Results, Figure 1) | No saved result file in `work/23_11/results/` holds these ranges; they appear only in the 12_10 drafts, which describe the CNN-LSTM pooled over the 11 studies | `capstone/paper/body.tex` subsection "The Average Hides Real Unevenness"; `work/12_10/docs/paper_draft.md` lines 15 and 101 |
| "bands about 8 to 12 mg/dL narrower" (external validation) | Not a saved number; it is the difference of the width columns (GARCH vs situation, e.g. Loop 97.40 vs 87.34, IOBP2 103.28 vs 91.14, Flair 105.69 vs 97.85). Not recomputed here | `capstone/paper/body.tex` subsection "The Situation-Aware Band Across Forecasters and Datasets"; `work/12_10/results/verdict_h54_h56_h60.txt` column width |
| "five to six times the noise floor" (abstract, Results, Discussion) | Not a saved number; it is the ratio of the saved dispersion (5.67 to 6.16) to the noise floor (0.97 to 1.12). Not recomputed here | `capstone/paper/abstract.tex`; VI11 "Combined cells" |
