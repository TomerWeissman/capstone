# Claude work log: AZT1D Analysis

Machine-readable record of work done with Claude in this repo. For exact commits, files, and numbers, read this file. The weekly READMEs in `work/<week>/` are the short human summaries.

## Format

- Each entry starts with a heading: `## <YYYY-MM-DD> | <week folder> | <title>`
- Then `key: value` lines in this order: `type`, `status`, `files`, `commits`, `runtime` (optional), `outcome`, `notes` (optional)
- `type`: analysis, notebook, script, library, experiment, fix, docs, research, correction
- `status`: done, uncommitted, open
- Entries are chronological. New entries go at the bottom.
- Old entries are never edited. A correction is a new entry with `type: correction` that names the entry it fixes.
- Entries before this log existed were backfilled from git history and session notes. The Sep 15 seed-fix date and the Sep 28 literature-check date are approximate.

---

## 2026-09-13 | 7_9 | Initial AZT1D exploration and GLIMMER v0 baseline
type: notebook
status: done
files: notebooks/01_data_exploration.ipynb, notebooks/02_glimmer_v0_baseline.ipynb, src/azt1d/
commits: 49680f3
outcome: plain CNN-LSTM v0 baseline, one model per patient, 60-minute horizon, no region weighting yet.

## 2026-09-14 | 14_9 | GLIMMER v1: region-aware weighted loss
type: notebook
status: done
files: notebooks/03_glimmer_v1_weighted_loss.ipynb, src/azt1d/glimmer/losses.py
commits: 9738f8e
outcome: weighted loss helps hypo and hyper regions, makes overall RMSE and MAE worse than v0.

## 2026-09-14 | 14_9 | GLIMMER v2: clinical metrics
type: notebook
status: done
files: notebooks/04_glimmer_v2_clinical_metrics.ipynb, src/azt1d/glimmer/clinical.py
commits: 84423b6
outcome: v1 vs v0: event recall 0.507 to 0.722; Clarke zone D 2.37% to 1.33%.

## 2026-09-14 | 14_9 | GLIMMER v3: per-patient genetic algorithm, CNN-LSTM and Transformer
type: notebook
status: done
files: notebooks/05_glimmer_v3_full_replication.ipynb, src/azt1d/glimmer/ga.py, src/azt1d/glimmer/model.py
commits: 69ca208, 05eb0b9
outcome: pre-fix result: personalized CNN-LSTM RMSE 37.44 vs fixed weights 41.18. Invalidated by the seed fix (see the next-but-one entry).

## 2026-09-14 | 14_9 | MetaboNet loader and OhioT1DM replication
type: library
status: done
files: src/azt1d/metabonet.py, notebooks/06_glimmer_ohiot1dm.ipynb, README.md
commits: 810f911, ad769f3, 3475f9f, 3d15a3a
outcome: MetaboNet loader checked row by row against AZT1D (CGM exact on 98.2-100% of readings). OhioT1DM shows the same qualitative pattern as AZT1D.

## 2026-09-15 | 14_9 | Consolidated summary notebook and theories for the paper gap
type: notebook
status: done
files: notebooks/07_summary.ipynb, scripts/build_summary_notebook.py
commits: 4648073, d64ce08, ffcc6b3, 7e47f67, e66421f, 933f425, 02dc834, 2f5b9da
outcome: presentation-style walkthrough built from saved results. Ranked theories for the gap to the paper.

## 2026-09-15 | 14_9 | GA seed bug: every patient started from seed=0; fixed to seed=sid
type: fix
status: uncommitted
files: src/azt1d/glimmer/ga.py, notebooks/05_glimmer_v3_full_replication.ipynb, notebooks/06_glimmer_ohiot1dm.ipynb, notebooks/07_summary.ipynb, notebooks/02_glimmer_v0_baseline.ipynb, data/processed/checkpoints_pre_seedfix_backup_2026-09-15/
commits: none
outcome: after the fix, personalized CNN-LSTM RMSE 41.12 vs fixed 41.18 (no gain). Transformer personalized 39.38 to 44.13. Old numbers are in the backup folder.
notes: README and 07_summary narrative still describe the pre-fix result. The four notebooks are not committed yet.

## 2026-09-17 | 14_9 | Recursive multi-step forecasting
type: notebook
status: done
files: notebooks/08_recursive_forecasting.ipynb, src/azt1d/glimmer/recursive.py, src/azt1d/glimmer/sequences.py, src/azt1d/glimmer/model.py, scripts/build_recursive_notebook.py
commits: d5ff3ef, 897758b, 9a3f435
outcome: predicting every input flattened the curve. A time-of-day feature did not help. Using real meal inputs improved the recursive curve.

## 2026-09-22 | 21_9 | Capstone research paper draft
type: docs
status: done
files: capstone_paper_draft.md, capstone_paper_draft.html
commits: 3c02cea
outcome: draft with section headings, methods, and results. Table 5.2 still has pre-fix personalized numbers.
notes: the untracked capstone_paper_draft.html is not committed.

## 2026-09-26 | 21_9 | Stage 2: uncertainty bands on the fixed-weight model
type: notebook
status: done
files: notebooks_2/01_uncertainty_bands.ipynb, scripts/build_uncertainty_notebook.py, src/azt1d/glimmer/uncertainty.py, requirements.txt
commits: 47546d8, 0e4340a, a7a636e
outcome: 80% and 95% bands falsely trigger on 68-100% of safe readings. Raw forecast alone: 32% false triggers, catches 72.2% of danger. At matched 35% false triggers, conformal, GARCH, and analog catch 74-76.5% of danger. Most false triggers come from the top edge.

## 2026-09-26 | 21_9 | One-patient view: alarm plots and Clarke grid
type: notebook
status: done
files: notebooks_2/02_one_patient_view.ipynb, scripts/build_one_patient_notebook.py
commits: 495c937, 29bb669
outcome: subject 1 Clarke grids and zone trend lines. Growing the GARCH band moves predictions from zone A into B and C.

## 2026-09-28 | 28_9 | HUPA-UCM loader and patient 27 whole-record notebook
type: notebook
status: done
files: src/azt1d/hupa.py, scripts/train_hupa_patient.py, scripts/build_hupa_notebook.py, notebooks_3/01_hupa_ucm_one_patient.ipynb, src/azt1d/glimmer/uncertainty.py
commits: 3c8ffd4, 684a60d
runtime: about 8 min training for patient 27 (two models)
outcome: patient 27 (573 days): plain RMSE 23.2, fixed-weight 30.4. About 8% of pooled readings are straight-line filler (unresolved).

## 2026-09-28 | 28_9 | Literature check and patient 27 vs the HUPA-UCM uncertainty paper
type: research
status: done
files: none
commits: none
outcome: Tan and McBeth (2026) compared. Patient 27 scores below the paper on point metrics (hypo sensitivity 0.18 vs 0.63 pooled). Its GARCH bands are under-confident (coverage 69/86/92% at nominal 55/80/90%).
notes: date is approximate.

## 2026-09-29 | 28_9 | Interval-utility ranking and loader collision fix
type: notebook
status: done
files: notebooks_2/03_interval_utility_ranking.ipynb, scripts/build_interval_utility_notebook.py, src/azt1d/glimmer/uncertainty.py, src/azt1d/hupa.py, .gitignore
commits: c3d0aa1
outcome: plain model has the best interval AUC: 0.797 vs 0.731 and 0.730 (p < 0.0001), best for 22 of 25 patients. Also fixed a bug where HUPA files under data/raw were loaded as AZT1D subjects. The files now live in data/hupa_ucm/.

## 2026-09-29 | 28_9 | Six uncertainty methods and band-width analysis
type: notebook
status: done
files: notebooks_2/04_more_uncertainty_methods.ipynb, scripts/build_method_comparison_notebook.py, src/azt1d/glimmer/uncertainty.py
commits: 5086990, 7c9edff
outcome: alarm curves nearly identical (AUC 0.823-0.833). Widest-to-narrowest band ratio across error bins: EWMA 1.67x, GARCH 1.39x, time-of-day 1.29x, analog 1.20x, normalized conformal 1.21x, conformal 1.10x.

## 2026-09-29 | 28_9 | Fine-tuning uncertainty experiment: deep ensemble vs deep evidential
type: experiment
status: done
files: scripts/run_finetune_uncertainty_experiment.py, results/quick_metrics.csv, figures/quick_results.png
commits: b0c9e53
runtime: 25.1 min
outcome: RMSE flat across 0, 1, 3, and 7 days of adaptation. Evidential epistemic spikes at 1 day in all 5 patients. At 7 days, epistemic is 0.8% of total variance for the ensemble and 57% for evidential.
notes: 5 target patients, 1 seed. Notion journal not yet updated with these results.

## 2026-10-04 | 28_9 | Restructure: code moved into week folders
type: docs
status: done
files: work/7_9/notebooks/, work/14_9/notebooks/, work/14_9/scripts/, work/21_9/notebooks/, work/21_9/scripts/, work/21_9/docs/, work/28_9/notebooks/, work/28_9/scripts/, work/28_9/results/, work/28_9/figures/, README.md
commits: 25763df (the seed-fix notebooks 02, 05, 06, 07 are not in it)
outcome: every notebook and script moved out of notebooks/, notebooks_2/, notebooks_3/, scripts/, results/, figures/. src/azt1d stays shared.
notes: path map. notebooks/01, 02 -> 7_9/notebooks/. notebooks/03, 04, 05, 06, 07, 08 -> 14_9/notebooks/. notebooks_2/01, 02 -> 21_9/notebooks/. notebooks_2/03, 04 and notebooks_3/01 -> 28_9/notebooks/. scripts/build_summary_notebook.py and build_recursive_notebook.py -> 14_9/scripts/. scripts/build_uncertainty_notebook.py and build_one_patient_notebook.py -> 21_9/scripts/. build_interval_utility, build_method_comparison, build_hupa, train_hupa_patient, run_finetune -> 28_9/scripts/. capstone_paper_draft.md/.html -> 21_9/docs/. results/quick_metrics.csv -> 28_9/results/. figures/quick_results.png -> 28_9/figures/. Earlier entries keep their original paths; use this map to find them.
notes: verified. All 13 notebooks resolve the repo root from their new folders. notebooks 01 (7_9) and 03 (28_9) were executed end to end from their new folders with no cell errors. Outputs went to the scratch folder, not the committed notebooks. Uncommitted: 7_9/notebooks/02, 14_9/notebooks/05, 06, 07 (seed-fix changes). The old copies of those four are still in git history at their old paths.

## 2026-10-04 | 5_10 | Week start: goals and carry-forward
type: docs
status: done
files: work/5_10/README.md, work/5_10/results/quick_metrics.csv, work/5_10/figures/quick_results.png, work/HYPOTHESES.md, work/OVERVIEW.md
commits: pending (this week's start commit)
outcome: started week 5_10 a day early at the user's request. Chose the learning-curve and unseen-patient test to find which uncertainty is epistemic. Carried forward the fine-tuning results (copies; originals stay in 28_9). Overview sentence corrected: the teacher-forcing claim was reframed.
notes: teacher forcing does not separate epistemic from aleatoric on its own. It is kept as an optional diagnostic (H21). Test needs approval for run time before the full run.

## 2026-10-04 | 5_10 | Literature review: uncertainty in glucose forecasting, and gaps
type: research
status: done
files: work/5_10/docs/literature_review_uncertainty.md, work/5_10/README.md
commits: pending (this week's commit)
outcome: seven gaps. Not found in the literature: alarms built from bands per patient (G1), confidence over a new patient's data (G2), a glucose method comparison of epistemic labels (G3), a noise ceiling for 60-minute forecasts (G4), conformal 60-minute CGM forecasts (G6). Partly found: width tracking error (G5), sensor error in a ceiling (G7). Position paper (arXiv 2505.23506) supports the method disagreement we found.
notes: most sources read from abstracts and search summaries. Several full texts did not open (ScienceDirect 403, some arXiv PDFs unparsed). Verify before citing. Not yet searched: medical-device alarm standards (ISO 15197) that define acceptable false-alarm rates.

## 2026-10-04 | 5_10 | Cheap tests H23, H24, H25 (look-alike noise bound, band alarms, conformal coverage)
type: experiment
status: done
files: work/5_10/scripts/cheap_tests_h23_h25.py, work/5_10/results/h23_lookalike.txt, work/5_10/results/h24_alarms.csv, work/5_10/results/h25_conformal_coverage.csv, work/5_10/results/verdicts_h23_h25.txt, work/HYPOTHESES.md, work/5_10/README.md
commits: pending (this week's commit)
runtime: 44 s
outcome: H23 inconclusive (look-alike upper bound 106% of model error). H24 not supported (band alarm 10.2 onsets/day vs point 7.7; test sensitivity 0.73 vs 0.67). H25 not supported (16 of 25 patients inside 75% to 85%; median 79.1%).
notes: the first H24 run had a bug (tuned on test-period bands). Fixed before the reported run: thresholds now tuned on validation bands only. Caveat for H24: validation bands are in-sample for their own tuning, so tuned sensitivity is approximate.

## 2026-10-04 | 5_10 | Literature check and predictability map (H26)
type: experiment
status: done
files: work/5_10/scripts/predictability_map.py, work/5_10/results/predictability_map.csv, work/5_10/results/verdict_h26.txt, work/5_10/figures/predictability_map.png, work/HYPOTHESES.md, work/5_10/README.md
commits: pending (this week's commit)
runtime: 41 s
outcome: H26 not supported. Look-alike noise bounds are 78% to 118% of model error across situations, too loose to separate. Error varies strongly by situation (RMSE 26 mg/dL steady, 61 mg/dL fast rise above 250). 80% band coverage varies from 64% to 95% by situation.
notes: literature check found region-based error grids (CG-EGA) and state-switching models, but no per-region noise decomposition. Two key papers did not open (state-switching preprint: title only; CG-EGA: 403). Verify before claiming novelty.

## 2026-10-04 | 5_10 | Situation-specific bands (H27)
type: experiment
status: done
files: work/5_10/scripts/situation_bands.py, work/5_10/results/situation_bands.csv, work/5_10/results/verdict_h27.txt, work/5_10/figures/situation_bands.png, work/HYPOTHESES.md, work/5_10/README.md
commits: pending (this week's commit)
runtime: 40 s
outcome: H27 not supported (narrowly). Situation-specific widths: 18 of 25 situations inside 75% to 85%, rule needed 20. Current GARCH bands: 13 of 25. Coverage spread narrowed from 64% to 95% to 67% to 83%. Two situations used the pooled width.
notes: a first run failed on a column-assignment bug, fixed before the reported run. The remaining misses are high-glucose slow falls and flat readings, consistent with validation-to-test drift.

## 2026-10-04 | 5_10 | H28 (OhioT1DM situation bands) and H29 (drift)
type: experiment
status: done
files: work/5_10/scripts/ohio_situation_bands.py, work/5_10/scripts/drift.py, work/5_10/results/h28_ohio_situations.csv, work/5_10/results/h28_ohio_patients.csv, work/5_10/results/verdict_h28.txt, work/5_10/results/h29_drift.csv, work/5_10/results/verdict_h29.txt, work/5_10/figures/h28_ohio_situation_bands.png, work/5_10/figures/h29_drift.png, work/HYPOTHESES.md, work/5_10/README.md
commits: pending (this week's commit); pre-registration pushed before the runs
runtime: H28 4 s, H29 about 40 s
outcome: H28 supported: OhioT1DM coverage error 6.7 to 3.9 points (41% cut), 9 of 12 patients closer, bands 12% narrower. H29 not supported: median test/validation RMSE 1.03; per-patient changes track glucose variability (r = 0.77).
notes: H28 width gain is partly because GARCH over-covers on Ohio (83.2% overall). H29 corrects earlier wording: validation-to-test changes are patient variability, not systematic decay.

## 2026-10-04 | 5_10 | Learning curve for the noise ceiling (H30)
type: experiment
status: done
files: work/5_10/scripts/learning_curve_ceiling.py, work/5_10/results/learning_curve_runs.csv, work/5_10/results/verdict_h30.txt, work/5_10/figures/learning_curve_ceiling.png, work/HYPOTHESES.md, work/5_10/README.md
commits: pending (this week's commit); pre-registration pushed before the run
runtime: 1978 s (250 trainings: 25 patients x 5 fractions x 2 seeds)
outcome: H30 not supported. Asymptote 1054 vs full-data MSE 1074 (98%); bootstrap 90% interval 93% to 99%. More data of this kind cuts error by about 2%.
notes: the remaining error is noise plus model/input limits; a capacity or input test is needed to split them. Scaling used full-train statistics at every fraction (train-only information).

## 2026-10-04 | 5_10 | GARCH x situation hybrid bands (H31)
type: experiment
status: done
files: work/5_10/scripts/hybrid_bands.py, work/5_10/results/h31_hybrid_ohiot1dm.csv, work/5_10/results/h31_hybrid_azt1d.csv, work/5_10/results/verdict_h31.txt, work/5_10/figures/h31_hybrid_summary.png, work/5_10/figures/example_patient_588_three_bands.png, work/HYPOTHESES.md, work/5_10/README.md
commits: pending (this week's commit); pre-registration pushed before the run
runtime: about 1 min
outcome: H31 supported narrowly. OhioT1DM: hybrid 3.1 vs situation 4.0 vs GARCH 6.7 points from target (21% better than situation), 7 of 12 patients better (the rule's minimum). AZT1D: 3.1 vs 3.8 vs 6.0, 14 of 25 better.
notes: first run had no sensor-range clipping, so bands went below 0. Rerun with clipping to 40-400 mg/dL, as every earlier band; verdict unchanged. OhioT1DM is the same data as H28, so this is not a second fresh dataset.

## 2026-10-04 | 5_10 | Literature check: Mondrian conformal prediction
type: research
status: done
files: work/5_10/docs/literature_review_uncertainty.md
commits: pending (this week's commit)
outcome: situation-only bands are Mondrian conformal prediction; the hybrid is normalized conformal inside Mondrian groups. Neither method is new. No glucose/CGM paper found using group-conditional conformal calibration or measuring band coverage by level and trend. Paper contribution reframed as the application and finding, not the method.
notes: abstracts and summaries only. Paper must cite Mondrian and normalized conformal, and compare against plain conformal and CQR.

## 2026-10-04 | 5_10 | Verification checks H32-H35 for situation-grouped conformal bands
type: experiment
status: done
files: work/5_10/scripts/verification_checks.py, work/5_10/results/verify_h32_alternatives.csv, verify_h33_shuffle.csv, verify_h34_models.csv, verify_h35_bootstrap.csv, verdicts_h32_h35.txt, work/5_10/figures/verify_h32_alternatives_ohiot1dm.png, verify_h32_alternatives_azt1d.png, verify_h33_shuffle.png, verify_h34_models.png, verify_h35_bootstrap.png, work/HYPOTHESES.md, work/5_10/README.md
commits: pending (this week's commit); pre-registration pushed before the run
runtime: 157 s
outcome: H32 not supported (Mondrian vs CQR 18% on OhioT1DM, rule 20%; 52% on AZT1D; hybrid beats CQR on both). H33 supported (real 4.0 vs shuffled 6.6-6.9). H34 supported (23-47% vs GARCH, 4 combos). H35 supported (Mondrian-vs-GARCH 90% CI 0.3 to 3.6; hybrid-vs-Mondrian CI -0.5 to 2.1, not robust).
notes: CQR here uses summary features (forecast, level, trend, GARCH sigma) and half of validation for training. A stronger CQR (full input window) could close the gap further. No seed variation of the forecasting models; bootstrap is over patients only.

## 2026-10-04 | 5_10 | Tuned full-window CQR vs situation bands (H36)
type: experiment
status: done
files: work/5_10/scripts/strong_cqr.py, work/5_10/results/h36_strong_cqr.csv, work/5_10/results/verdict_h36.txt, work/5_10/figures/h36_strong_cqr.png, work/HYPOTHESES.md, work/5_10/README.md
commits: pending (this week's commit); pre-registration pushed before the run
runtime: 144 s
outcome: H36 supported by its rule. OhioT1DM: Mondrian 4.0 vs CQR 4.9 points (19% better, rule 10%), widths 87 vs 94; patient-bootstrap interval for the gap -0.7 to 2.4 (crosses zero). AZT1D: Mondrian 3.8 vs CQR 8.9, interval 2.4 to 6.1.
notes: tuning picked the smallest setting in the grid for both quantiles on both datasets (learning rate 0.05, 15 leaves), so a grid extending smaller could do better. Bootstrap holds the fitted models fixed (not refit per resample). CQR conformalizes on 30% of validation, Mondrian on all of it.

## 2026-10-04 | 5_10 | Level-free coverage-vs-width curves (H37)
type: experiment
status: done
files: work/5_10/scripts/coverage_width_curves.py, work/5_10/results/h37_curves.csv, work/5_10/results/verdict_h37.txt, work/5_10/figures/h37_coverage_width.png, work/HYPOTHESES.md, work/5_10/README.md
commits: pending (this week's commit); pre-registration pushed before the run
runtime: 77 s
outcome: H37 supported by its rule, small effect. At GARCH's widths, situation bands catch +0.1 to +1.8 points (OhioT1DM, 7 of 7) and +0.1 to +1.0 (AZT1D, 6 of 6). Curves nearly overlap. Interval score at 80%: OhioT1DM CQR 130, Mondrian 131, conformal 133, hybrid 135, GARCH 138; AZT1D CQR 111, Mondrian 114. At 95% CQR also best.
notes: changes the paper claim. Situation bands are not more efficient overall; their gain is per-situation calibration. CQR is the overall-efficiency leader on interval score.

## 2026-10-04 | 5_10 | Band width and catch rate by Clarke zone (descriptive)
type: analysis
status: done
files: work/5_10/scripts/bands_by_clarke_zone.py, work/5_10/results/bands_by_clarke_zone.csv, work/5_10/figures/bands_by_clarke_zone.png, work/5_10/README.md
commits: pending (this week's commit)
outcome: situation band width is nearly flat across Clarke zones (OhioT1DM A 87, B 86, D 86 mg/dL) while GARCH widens in B, C, D. Caught in zone D: situation 41% vs GARCH 62% (OhioT1DM), 22% vs 39% (AZT1D). Zone A: 98% vs 96%.
notes: important caveat for the paper. Clarke zone depends on the realised error, which no band can know in advance; GARCH partly tracks it through recent errors.

## 2026-10-04 | 5_10 | Combined band and Clarke zone D (H38)
type: experiment
status: done
files: work/5_10/scripts/hybrid_by_clarke_zone.py, work/5_10/results/h38_zone_catch.csv, work/5_10/results/verdict_h38.txt, work/5_10/figures/h38_zone_catch.png, work/HYPOTHESES.md, work/5_10/README.md
commits: pending (this week's commit); pre-registration pushed before the run
runtime: about 1.5 min
outcome: H38 not supported. Zone D caught: OhioT1DM GARCH 62%, situation 41%, combined 54% (-8 vs GARCH); AZT1D 39%, 22%, 34% (-5, just outside the rule). Combined recovers about 60-70% of the gap. Per-situation error stays 3.1 vs GARCH 6.0-6.7.
notes: clear trade-off. GARCH is best on dangerous misses, situation bands best on per-situation honesty, the combined band sits between on both. Zones C and E omitted (too few points).

## 2026-10-06 | 5_10 | Teacher-forcing encoder-decoder bottleneck PCA (H39)
type: experiment
status: done
files: work/5_10/scripts/teacher_forcing_autoencoder.py, work/5_10/results/autoencoder_pca.csv, work/5_10/results/autoencoder_summary.txt, work/5_10/figures/autoencoder_pca.png, work/HYPOTHESES.md, work/5_10/README.md
commits: pending (this week's commit); pre-registration pushed before the full run (a 1-epoch timing run was seen first, noted in the register)
runtime: 69 s (8 epochs, CPU)
outcome: H39 not supported. Bottleneck is used (decoder error 5.5 vs 11.1 mg/dL with it zeroed) but PC1 is current glucose (Spearman 0.99) and holds 94% of variance; PC2's arc is likely a horseshoe artifact of a curved 1D structure. LOO error predicting patient glucose SD: bottleneck 10.0, mean glucose 7.4 mg/dL.
notes: a separate cluster at PC2 about -1.35 comes mostly from patient 10's windows; not investigated (possible data artifact). Global scaling used so patient differences are kept. One seed.

## 2026-10-06 | 5_10 | HUPA-UCM plain CNN-LSTM for all patients, and teacher-forcing bottleneck (H40)
type: experiment
status: done
files: work/5_10/scripts/train_hupa_all_v0.py, work/5_10/scripts/hupa_autoencoder.py, data/processed/checkpoints/hupa_ucm_cnn_lstm_v0/, work/5_10/results/verdict_h40.txt, work/5_10/results/hupa_autoencoder_patients.csv, work/5_10/figures/hupa_autoencoder_pca.png, work/HYPOTHESES.md, work/5_10/README.md
commits: pending (this week's commit); pre-registration pushed before the run
runtime: training 156 s (24 new patients; 27 reused); encoder 10 s
outcome: HUPA plain CNN-LSTM test RMSE 19.4 to 82.3 mg/dL (patient 6 outlier, 8 days of data). H40 not supported: bottleneck PC1 = mean glucose (0.99), 95% of variance; LOO error predicting patient RMSE: bottleneck 12.8, mean glucose 12.5, glucose SD 9.8 mg/dL.
notes: these HUPA checkpoints also enable the third dataset for the situation-band study. Training windows capped at 3,000 per patient for the encoder. HUPA filler left in.

## 2026-10-06 | 5_10 | Compressibility vs CNN-LSTM error (H41, H42)
type: experiment
status: done
files: work/5_10/scripts/compressibility.py, work/5_10/results/compressibility_patients.csv, work/5_10/results/verdict_h41_h42.txt, work/5_10/figures/compressibility.png, work/HYPOTHESES.md, work/5_10/README.md
commits: pending (this week's commit); pre-registration pushed before the run
runtime: 72 s
outcome: both not supported. LOO error predicting patient test RMSE: glucose SD alone 5.61; SD + sample entropy 5.09 (+9%, rule 15%); SD + bits per step 6.03 (-7%). Glucose SD vs RMSE Spearman +0.64.
notes: measures from the first 80% of each patient, target the last 20%. Bits per step overlaps with SD (Spearman +0.33). Sample entropy is scale-free and partly independent of SD (Spearman -0.57); weak hint only. 25 patients, one seed.

## 2026-10-06 | 5_10 | Decision: close the patient-predictability line
type: docs
status: done
files: work/5_10/README.md
commits: pending (this week's commit)
outcome: user decided to stop the autoencoder and compressibility line (H39-H42), which produced no insight beyond glucose variability. Next steps to be discussed with Volkan (meeting Thursday Oct 8).
notes: situation-aware bands (H27-H38) remain the main result.

## 2026-10-07 | 5_10 | Quick look: t-SNE of the teacher-forcing bottleneck
type: analysis
status: done
files: work/5_10/scripts/tsne_bottleneck.py, work/5_10/figures/tsne_bottleneck.png, work/5_10/README.md
commits: pending (this week's commit)
runtime: 158 s (both encoders retrained with the same settings and seed)
outcome: same picture as PCA. The map is ordered by current glucose (smooth gradient on both datasets). Forecast-error colours are mixed with no error clusters; high-error windows sit at the high-glucose end. AZT1D patients are fully mixed; HUPA-UCM shows strands from consecutive overlapping windows and some low-glucose patients (18, 22) apart.
notes: exploratory, after the predictability line was closed. Patient labels at average t-SNE positions are not meaningful (t-SNE distorts between-group distances).

## 2026-10-07 | 5_10 | Quick look: t-SNE of each patient's average bottleneck
type: analysis
status: done
files: work/5_10/scripts/tsne_patient_average.py, work/5_10/figures/tsne_patient_average.png, work/5_10/README.md
commits: pending (this week's commit)
runtime: 77 s
outcome: patients form one chain, same order in both seeds. Chain position vs mean glucose: AZT1D 0.99, HUPA-UCM 0.97 (absolute Spearman). Vs forecast error about 0.46, no more than mean glucose itself (0.49 AZT1D, 0.39 HUPA-UCM).
notes: exploratory; 25 points per dataset, perplexity 5.

## 2026-10-07 | 5_10 | Quick look: bottleneck t-SNE coloured by situation
type: analysis
status: done
files: work/5_10/scripts/tsne_situation.py, work/5_10/scripts/tsne_bottleneck.py, work/5_10/figures/tsne_situation.png, work/5_10/README.md
commits: pending (this week's commit)
runtime: 141 s
outcome: on both datasets the map splits into regions by current level, and within each region windows are ordered by 30-minute trend (fast rises and fast falls form separate bands). The encoder's structure matches the situation grid.
notes: visual, not quantified. tsne_bottleneck.embed gained an optional return_prev flag (default unchanged).

## 2026-10-07 | 5_10 | Learned-situation bands from the encoder summary (H43)
type: experiment
status: done
files: work/5_10/scripts/learned_situation_bands.py, work/5_10/results/h43_learned_situation.csv, work/5_10/results/verdict_h43.txt, work/5_10/figures/h43_learned_situation.png, work/HYPOTHESES.md, work/5_10/README.md
commits: pending (this week's commit); pre-registration pushed before the run
runtime: 97 s
outcome: H43 not supported. Interval score: AZT1D grid 114, k-means 114, kNN 113; OhioT1DM 131, 132, 132. Zone D caught: AZT1D 22%, 22%, 25%; OhioT1DM 41%, 43%, 36%. Per-situation error: grid 3.9 on both; learned 4.9-6.3.
notes: per-situation error is measured on the hand-drawn situations, which favours the grid; but the learned versions also fail to gain on the two neutral measures. Encoder trained on first 64% per patient; windows checked aligned with the forecaster. One seed.

## 2026-10-07 | 5_10 | Quick look: HUPA t-SNE coloured by each recorded variable
type: analysis
status: done
files: work/5_10/scripts/tsne_hupa_variables.py, work/5_10/scripts/tsne_bottleneck.py, work/5_10/figures/tsne_hupa_variables.png, work/5_10/README.md
commits: pending (this week's commit)
runtime: 41 s
outcome: glucose shows the smooth gradient seen before. Basal insulin shows clear regions (near-zero strand at top, a mid-basal mass, a high-basal strand at bottom); basal is largely set per patient (pump settings, or none recorded), so it acts as a second organizing factor tied to therapy setup. Bolus and carbs (mostly zero) show no clear structure. Heart rate, steps, calories and time of day (not encoder inputs) show no clear structure.
notes: visual only. Raw rows checked aligned with encoded windows (glucose matches). tsne_bottleneck.embed gained an optional return_picks flag (defaults unchanged).

## 2026-10-07 | 5_10 | Quick look: HUPA encoder with all 7 recorded variables as inputs
type: analysis
status: done
files: work/5_10/scripts/tsne_hupa_all_inputs.py, work/5_10/results/hupa_all_inputs_summary.txt, work/5_10/figures/tsne_hupa_all_inputs.png, work/5_10/README.md
commits: pending (this week's commit)
runtime: about 1 min
outcome: with activity inputs, the map has two axes: glucose level (left to right, still the main one) and activity (steps and heart rate high at the top, low at the bottom). Time of day, not an input, follows the activity axis (night hours at the bottom). Basal is less dominant than in the 4-input map. Teacher-forced next-hour decoder error 5.8 (7 inputs) vs 6.1 mg/dL (4 inputs), one seed.
notes: visual; the decoder difference is small and one seed.

## 2026-10-12 | 12_10 | Week start: goals and carry-forward
type: docs
status: done
files: work/12_10/README.md, work/OVERVIEW.md, work/HYPOTHESES.md, work/12_10/scripts/situation_bands.py, work/12_10/scripts/predictability_map.py, work/12_10/scripts/hybrid_bands.py, work/12_10/scripts/verification_checks.py, work/12_10/scripts/presentation_figure.py, work/12_10/figures/presentation_situation_aware.png, work/12_10/docs/literature_review_uncertainty.md
commits: pending (this commit)
outcome: week 12_10 created. Goals: paper structure for the Oct 30 midterm; simulation answer-key test (H44, H45 pre-registered); a second goal still to be named. Overview rewritten as a draft.
notes: the user asked to start and answer the week-start questions later. hybrid_bands.py copied because verification_checks imports it. Gantt shows the Second Reader Meeting on both Oct 8 and Oct 16.

## 2026-10-12 | 12_10 | Simulation answer-key test (H44, H45)
type: experiment
status: done
files: work/12_10/scripts/simulate_patients.py, work/12_10/scripts/sim_answer_key.py, work/12_10/results/verdict_h44_h45.txt, work/12_10/results/h45_noise_recovery.csv, work/12_10/results/sim_realism.csv, work/12_10/results/simulate_log.txt, work/12_10/figures/sim_realism.png, work/12_10/figures/h44_sim_coverage.png, work/12_10/figures/h45_noise_recovery.png, data/processed/checkpoints/sim_clean_cnn_lstm_v0/, data/processed/checkpoints/sim_noisy_cnn_lstm_v0/, work/HYPOTHESES.md, work/12_10/README.md, requirements.txt
commits: pending (this commit); pre-registration in 273da68
runtime: simulation 399 s; training and analysis 243 s
outcome: H44 not supported (coverage error GARCH 4.6, situation 7.0 points). H45 not supported (3 of 5 level bands in 0.5-2). Actual squared error rose 1.1x-3.5x the planted noise variance (noise in the inputs also hurts the model). Post hoc: situation band widening tracks the actual error rise in every level; GARCH does not. Simulated patients too easy (RMSE median 11/16 vs 31/39 real).
notes: design cut from 10 patients x 40 days to 8 x 30 before the run (runtime); the pre-registration row was edited to match before running. One seed per patient. simglucose 0.2.11 needs setuptools<81.

## 2026-10-14 | 12_10 | Notebook: all uncertainty-band figures in one place
type: notebook
status: done
files: work/12_10/notebooks/01_uncertainty_band_figures.ipynb, work/12_10/README.md
commits: pending (this commit)
outcome: 21 saved band figures from 5_10 and 12_10, embedded, one heading each. Executed with no errors.
notes: weeks 21_9 and 28_9 have band plots only inside their notebooks' outputs (no PNG files), so they are not included.

## 2026-10-14 | 12_10 | Notebook: key figures (methods, misses, teacher forcing)
type: notebook
status: done
files: work/12_10/notebooks/02_key_figures.ipynb, work/12_10/README.md
commits: pending (this commit)
outcome: 9 figures in three sections: band method comparison (H32 OhioT1DM, H37), how often bands miss (H28, H27, H38), teacher-forcing encoder (H39 and H40 PCA, situation t-SNE, 7-input HUPA t-SNE). Executed with no errors.

## 2026-10-14 | 12_10 | Key figures: add the situation grid
type: notebook
status: done
files: work/12_10/notebooks/02_key_figures.ipynb, work/12_10/README.md
commits: pending (this commit)
outcome: predictability map (25 situation squares, H26) added as the first section; 10 figures total.

## 2026-10-14 | 12_10 | Key figures: reorder, add pre-situation method comparisons
type: notebook
status: done
files: work/12_10/notebooks/02_key_figures.ipynb, work/12_10/figures/methods_tradeoff_21_9.png, work/12_10/figures/methods_width_vs_error_28_9.png, work/12_10/README.md
commits: pending (this commit)
outcome: order is now: method comparison without situations (21_9 trade-off, 28_9 width vs error, both extracted from notebook outputs), situation grid, teacher-forcing encoder, distance from 80% (H28, H27, H32, H37, H38). 12 figures.

## 2026-10-14 | 12_10 | Key figures: add bands with false triggers marked
type: notebook
status: done
files: work/12_10/notebooks/02_key_figures.ipynb, work/12_10/figures/alarms_three_methods_patient_a_21_9.png, work/12_10/figures/alarms_three_methods_patient_b_21_9.png, work/12_10/figures/alarms_three_methods_patient_c_21_9.png, work/12_10/figures/alarms_garch_35pct_weighted_vs_plain_21_9.png, work/12_10/figures/alarms_garch_80pct_weighted_vs_plain_21_9.png, work/12_10/README.md
commits: pending (this commit)
outcome: new first section with 5 figures extracted from 21_9 notebook outputs (01 section 5, 02 section 6). 17 figures total.

## 2026-10-17 | 12_10 | Encoder leftover after level and trend (H46-H48)
type: experiment
status: done
files: work/12_10/scripts/encoder_leftover.py, work/12_10/results/verdict_h46_h48.txt, work/12_10/results/encoder_leftover_variables.csv, work/12_10/figures/h46_leftover_share.png, work/12_10/figures/h47_leftover_variables.png, work/12_10/figures/h48_leftover_error.png, work/HYPOTHESES.md, work/12_10/README.md
commits: pending (this commit); pre-registration in cc71edc
runtime: 531 s (estimated 2-3 min; the cross-fitted gradient boosting was slower)
outcome: H46 not supported (level and trend explain 87%). H47 supported narrowly (basal 21% of leftover; patient 28% in-sample; all variables 48%). H48 not supported (+1.2%). For new patients, level and trend predict CNN-LSTM error size no better than a constant (20.23 vs 20.13 mg/dL).
notes: HUPA-UCM, 7-input encoder, one seed, 10,000 test windows (9,994 matched to forecasts), 5 folds by patient. The verdict file names "patient" as best variable; the H47 verdict rests on basal, the best cross-fitted recorded variable.

## 2026-10-17 | 12_10 | Research program setup and Round 1 (H49, H50)
type: experiment
status: done
files: work/RESEARCH_PROTOCOL.md, work/FINDINGS.md, src/azt1d/uq_frames.py, src/azt1d/group_bands.py, work/12_10/scripts/round1_patient_vs_situation.py, work/12_10/scripts/build_metabonet_panel.py, work/12_10/results/verdict_h49_h50.txt, work/12_10/results/round1_azt1d.csv, work/12_10/results/round1_ohiot1dm.csv, work/12_10/results/round1_hupa_ucm.csv, work/12_10/results/round1_r2.csv, work/12_10/figures/h49_error_sources.png, work/12_10/figures/h50_patient_scaled_bands.png, work/12_10/docs/literature_log.md, work/HYPOTHESES.md, work/12_10/README.md
commits: pending (this commit); pre-registration in 4c6a3a0
runtime: about 1 min per run (frames cached)
outcome: H49 not supported (patient > situation on 1 of 3; all groupings explain at most 15% of |error|). H50 not supported (+3%, -8%, +28%). Post hoc: GARCH x situation lowest patient-by-situation calibration error on all three datasets, also after removing the overall coverage offset (new dispersion metric).
notes: the user authorized autonomous work (no check-ins, no runtime limit) on Oct 17. GARCH scale predictor was rescaled on validation after a first run showed the raw scale is off by a constant; GARCH x situation predictor uses a ratio of sums after the ratio of means blew up on HUPA-UCM. Both fixes were to unfair or unstable baselines, not to the tested methods.

## 2026-10-17 | 12_10 | Round 2: calibration noise floors (H51-H53)
type: experiment
status: done
files: src/azt1d/group_bands.py, work/12_10/scripts/round2_noise_floor.py, work/12_10/results/verdict_h51_h53.txt, work/12_10/results/round2_noise_floor.csv, work/12_10/figures/h51_noise_floor.png, work/12_10/docs/literature_log.md, work/HYPOTHESES.md, work/FINDINGS.md, work/12_10/README.md
commits: pending (this commit); pre-registration in cb1e9df
runtime: about 3 min
outcome: H51 supported (2 of 3). H52 not supported (0 of 3; patient-by-situation unevenness 80-95% noise). H53 supported (3 of 3; per-patient excess 3.5, 2.3, 9.1 points for situation bands). GARCH-based bands have lower noise floors, which explains most of F10. H57 and H58 pre-registered.

## 2026-10-17 | 12_10 | Round 3: miss streaks and online per-patient correction (H57-H59)
type: experiment
status: done
files: src/azt1d/group_bands.py, work/12_10/scripts/round3_aci_and_streaks.py, work/12_10/results/verdict_h57_h59.txt, work/12_10/results/round3_aci.csv, work/12_10/figures/h57_h59_aci.png, work/HYPOTHESES.md, work/FINDINGS.md, work/12_10/README.md
commits: pending (this commit); H59 pre-registration in the commit before
runtime: about 6 min
outcome: H57 not supported (miss runs 1-12% shorter). H58 not supported (ACI fixes patients, erodes situations on 2 datasets). H59 supported 2 of 3 (scale-adaptive: per-patient excess -0.9, -0.9, +0.4; situation excess 0.9, 2.5, 1.2; interval score better on all three). H60 pre-registered for the panel.
notes: H59 is the second try at the patient-level fix; both tries are reported.

## 2026-10-17 | 12_10 | Round 4: machine-learned error size and learned bands (H61-H64)
type: experiment
status: done
files: work/12_10/scripts/round4_ml_error_size.py, work/12_10/results/verdict_h61_h64.txt, work/12_10/results/round4_ml.csv, work/12_10/results/round4_importance.csv, work/12_10/results/round4_bands.csv, work/12_10/figures/h61_h62_ml_error_size.png, work/HYPOTHESES.md, work/FINDINGS.md, work/12_10/README.md
commits: pending (this commit); pre-registrations in f134bf3 and the H64 commit
runtime: about 5 min per run
outcome: H61 not supported (ML R^2 9.8/3.7/19.9% vs groups 6.9/2.5/14.7%). H62 not supported (top: forecast value, patient scale; latest error weak). H63 not supported (CQR sharpest, uneven). H64 not supported (best interval score everywhere, patient-calibrated, situation excess about 2.1-2.3).
notes: H64 is the third design for a sharp and calibrated band; tuning stopped per protocol.

## 2026-10-17 | 12_10 | H68: zone D safety check of the patient-scale band
type: experiment
status: done
files: work/12_10/scripts/round5_zone_d.py, work/12_10/results/verdict_h68.txt, work/12_10/results/round5_zone_d.csv, work/HYPOTHESES.md, work/FINDINGS.md, work/12_10/README.md, work/12_10/scripts/build_metabonet_panel.py
commits: pending (this commit); pre-registration in 06bab2a
runtime: about 1 min
outcome: H68 supported (3 of 3): zone D caught 29.4/44.2/51.7% vs 22.4/41.4/45.8% for situation bands; GARCH 39.1/62.1/68.9%.
notes: panel build fixed: 10 PEDAP patients had no basal recorded at all (NaN training); basal now filled with 0 and flagged in metadata; their checkpoints were deleted and the job restarted (finished patients reused).

## 2026-10-17 | 12_10 | H69: findings with a second forecaster (CNN-Transformer)
type: experiment
status: done
files: work/12_10/scripts/round7_other_forecaster.py, work/12_10/results/verdict_h69.txt, work/12_10/results/round7_transformer.csv, work/12_10/scripts/round6_panel.py, work/HYPOTHESES.md, work/FINDINGS.md, work/12_10/README.md
commits: pending (this commit)
runtime: about 2 min
outcome: H69 supported: situation excess 0.61, 1.38; patient-scale band per-patient excess 3.50 to -0.84, 2.61 to -0.87; interval score slightly better.

## 2026-10-17 | 12_10 | H70: cold-start band calibration; paper draft
type: experiment
status: done
files: work/12_10/scripts/round8_cold_start.py, work/12_10/results/verdict_h70.txt, work/12_10/results/round8_cold_start.csv, work/12_10/docs/paper_draft.md, work/HYPOTHESES.md, work/FINDINGS.md, work/12_10/README.md
commits: pending (this commit)
runtime: about 3 min
outcome: H70 supported 3 of 3: cold + patient scale per-patient excess -0.87/-0.89/0.49 vs own-data -0.88/-0.91/0.43; without the scale 3.59/2.47/11.45.

## 2026-10-17 | 12_10 | H72: day-to-day coverage evenness
type: experiment
status: done
files: work/12_10/scripts/round10_daily_coverage.py, work/12_10/results/verdict_h72.txt, work/12_10/scripts/train_horizon30.py, work/12_10/scripts/round9_horizon30.py, src/azt1d/uq_frames.py, src/azt1d/glimmer/uncertainty.py, work/HYPOTHESES.md, work/FINDINGS.md, work/12_10/README.md
commits: pending (this commit)
runtime: about 1 min
outcome: H72 supported 3 of 3: daily coverage SD GARCH x situation 7.2/6.3/8.9 vs situation 10.3/9.3/12.4; patient-scale band 5.5/5.9/6.7. Mechanism for the lower noise floors of adaptive bands.
notes: forecast_frames and garch_sigma now take a horizon/lag (defaults unchanged; 60-minute frames verified identical).

## 2026-10-17 | 12_10 | Paper figures 1-2; H73 per-level patient scale
type: experiment
status: done
files: src/azt1d/group_bands.py, work/12_10/scripts/paper_figures.py, work/12_10/figures/paper_fig1_situation_coverage.png, work/12_10/figures/paper_fig2_three_axes.png, work/12_10/results/paper_three_axes.csv, work/12_10/scripts/round11_level_scale.py, work/12_10/results/verdict_h73.txt, work/12_10/results/round11_level_scale.csv, work/HYPOTHESES.md, work/FINDINGS.md, work/12_10/README.md
commits: pending (this commit)
runtime: about 3 min each
outcome: H73 supported 2 of 3 (AZT1D, OhioT1DM meet all criteria; HUPA-UCM per-patient excess 4.72). Situation excess below single scale on all three. Figure 1 shows the single scale over-covers rare extreme situations.
notes: fourth design for the patient-level fix; tuning stopped per protocol.

## 2026-10-17 | 12_10 | H71: 30-minute horizon
type: experiment
status: done
files: work/12_10/scripts/train_horizon30.py, work/12_10/scripts/round9_horizon30.py, work/12_10/results/verdict_h71.txt, work/12_10/results/round9_horizon30.csv, work/12_10/results/train_horizon30_log.txt, data/processed/checkpoints/cnn_lstm_v0_h6/, data/processed/checkpoints/ohiot1dm_cnn_lstm_v0_h6/, work/HYPOTHESES.md, work/FINDINGS.md, work/12_10/README.md
commits: pending (this commit); pre-registration in 5f8436c
runtime: training 777 s (37 patients, one seed each); analysis about 2 min
outcome: H71 not supported narrowly: (a) situation excess 1.56 AZT1D (rule 1.5), 1.25 OhioT1DM; (b) holds on both.

## 2026-10-17 | 12_10 | External validation on the MetaboNet panel (H54-H56, H60, H65-H67, H74)
type: experiment
status: done
files: work/12_10/scripts/build_metabonet_panel.py, work/12_10/scripts/round6_panel.py, work/12_10/scripts/round12_panel_level_scale.py, work/12_10/results/verdict_h54_h56_h60.txt, work/12_10/results/verdict_h65_h67.txt, work/12_10/results/verdict_h74.txt, work/12_10/results/round6_panel_bands.csv, work/12_10/results/round6_patients.csv, work/12_10/results/round12_panel_level_scale.csv, work/12_10/results/metabonet_panel_log.txt, work/12_10/results/metabonet_panel_log2.txt, work/12_10/figures/h54_panel_external.png, work/12_10/figures/h65_patient_difficulty.png, data/processed/checkpoints/panel_*_cnn_lstm_v0/, datasets/README.md, work/HYPOTHESES.md, work/FINDINGS.md, work/12_10/README.md
commits: pending (this commit)
runtime: panel training 1331 s after restart (plus about 25 min before); analysis about 10 min
outcome: H54 confirmed 8/8. H55 supported 7/8. H56 supported 7/8. H60 not supported 2/8 (patient fix 8/8, situation cost 6/8). H74 supported 6/8. H65 not supported (R^2 0.44). H66 not supported (AID +2.4%, CI crosses 0). H67 supported (children +7.5%, CI +3.3 to +12.4).
notes: 153 panel patients (BrisT1D 13 of 19 eligible passed coverage). Pushes now go over HTTPS with the gh credential helper (the SSH agent lost its key).

## 2026-10-17 | 12_10 | H76: 90% bands
type: experiment
status: done
files: work/12_10/scripts/round13_level90.py, work/12_10/results/verdict_h76.txt, work/12_10/results/round13_level90.csv, work/12_10/scripts/train_seed2.py, work/HYPOTHESES.md, work/FINDINGS.md, work/12_10/README.md
commits: pending (this commit)
runtime: about 3 min
outcome: H76 supported 3 of 3 (situation beats GARCH per situation; patient scale removes per-patient excess; single scale within situation rule at 90%).

## 2026-10-17 | 12_10 | H75: second training seed; paper figures over 11 studies
type: experiment
status: done
files: work/12_10/scripts/train_seed2.py, work/12_10/scripts/round14_seed2.py, work/12_10/results/verdict_h75.txt, work/12_10/results/round14_seed2.csv, work/12_10/results/train_seed2_log.txt, data/processed/checkpoints/cnn_lstm_v0_seed2/, data/processed/checkpoints/ohiot1dm_cnn_lstm_v0_seed2/, work/12_10/docs/paper_draft.md, work/HYPOTHESES.md, work/FINDINGS.md, work/12_10/README.md
commits: pending (this commit)
runtime: training 494 s; analysis about 2 min
outcome: H75 not supported on part (a): OhioT1DM situation excess 1.87 (seed 1: 1.62); part (b) holds. RMSE across seeds correlates 0.97/0.94.

## 2026-10-17 | 12_10 | H77/H78: rate-of-change variability explains patient difficulty
type: experiment
status: done
files: work/12_10/scripts/round15_rate_variability.py, work/12_10/results/verdict_h77_h78.txt, work/12_10/results/round15_patients.csv, work/12_10/docs/paper_draft.md, work/HYPOTHESES.md, work/FINDINGS.md, work/12_10/README.md
commits: pending (this commit)
runtime: about 1 min
outcome: H77 supported (child effect +0.4%, CI -4.5% to +5.0% after rate SD). H78 supported (LOSO R^2 0.634 with glucose SD + rate SD; 0.588 rate alone; 0.444 glucose SD alone).

## 2026-10-17 | 12_10 | Wrap-up: supplement register, overview, difficulty figure
type: docs
status: done
files: work/12_10/docs/paper_supplement_register.md, work/12_10/docs/paper_draft.md, work/12_10/scripts/paper_fig_difficulty.py, work/12_10/figures/paper_fig_difficulty.png, work/OVERVIEW.md, work/README.md, work/12_10/README.md
commits: pending (this commit)
outcome: 30 paper hypotheses (H49-H78): 1 confirmed, 15 supported, 14 not supported. Overview rewritten for the new stage (unconfirmed by the user).

## 2026-10-18 | 12_10 | Correction: BrisT1D modality labels (H66, H77)
type: correction
status: done
files: work/12_10/scripts/round15b_modality_labels.py, work/12_10/results/verdict_h66_h77_label_check.txt, work/HYPOTHESES.md, work/FINDINGS.md, work/12_10/docs/paper_draft.md
commits: pending (this commit)
outcome: corrects the 2026-10-17 external validation entry (H66). 12 of 13 BrisT1D panel patients had no MetaboNet modality and were coded non-AID. With BrisT1D excluded or recoded from device, AID patients are 5.6-6.5% harder after glucose SD (intervals exclude zero), so H66 is supported after correction. The AID effect, like the child effect (H77, robust), vanishes after rate-of-change SD.
notes: also found that the MetaboNet public subset contains only the closed-loop arms of DCLP3 (Control-IQ), IOBP2 (bionic pancreas) and Flair (670G/780G).

## 2026-10-18 | 12_10 | Pooled forecaster and full cold start (H79, H81)
type: experiment
status: done
files: work/12_10/scripts/train_pooled.py, work/12_10/scripts/round16_pooled.py, work/12_10/scripts/round16b_pooled_level.py, work/12_10/results/verdict_h79.txt, work/12_10/results/verdict_h81.txt, work/12_10/results/round16_pooled.csv, work/12_10/results/round16b_pooled_level.csv, work/12_10/results/pooled_training_log.txt, data/processed/checkpoints/pooled_panel_cnn_lstm/, src/azt1d/uq_frames.py, work/HYPOTHESES.md, work/FINDINGS.md, work/12_10/docs/paper_draft.md
commits: pending (this commit); H79 commit before
runtime: training 347 s (about 600,000 windows, 14 epochs); analyses about 3 min each
outcome: pooled model matches or beats per-patient models on unseen patients. H79 not supported (part b): patient fix holds everywhere in a full cold start; situation excess 1.46, 3.13, 3.04. H81 not supported: per-level scale does not fix the situation residual with the pooled forecaster. Tuning stopped after five designs.

## 2026-10-18 | 12_10 | H82: sensor floor; literature check for overlapping work
type: analysis
status: done
files: work/12_10/scripts/round17_sensor_floor.py, work/12_10/results/verdict_h82.txt, work/12_10/results/round17_sensor_floor.csv, work/12_10/figures/h82_sensor_floor.png, work/12_10/docs/literature_log.md, work/12_10/docs/paper_draft.md, work/HYPOTHESES.md, work/FINDINGS.md
commits: pending (this commit)
runtime: about 2 min
outcome: H82 supported (29.3% at MARD 10%; 18.7-57.4% across 8-14%). By situation 39-45% flat above 120, 11-15% low or moving fast. Literature: ICU range-stratified coverage (PMC8324237) and horizon control under volatility (MAKE 8:145) must be cited; no prior joint level-by-trend calibration or online per-patient interval correction found.

## 2026-10-18 | 12_10 | Portfolio page: situation-aware uncertainty (rewrite for non-experts)
type: docs
status: done
files: work/12_10/scripts/site_external_figure.py, work/12_10/figures/site_external_validation.png
commits: pending (this commit); site repo TomerWeissman.github.io b668ba6
runtime: under 1 min
outcome: public page at tomerweissman.github.io/projects/situation-aware-uncertainty/ rewritten for lay readers, academics, and hiring managers. Three review rounds (lay reader, academic, hiring manager, fact-check, then two cold reads). Added H54 external validation, replaced the outdated patient-vs-situation claim with F17, reported failed targets (H27, H32, H38, H44, H60, H75a), dropped the width headline (GARCH over-covers; F2).

## 2026-10-18 | 12_10 | H83: situation grid sensitivity
type: experiment
status: done
files: work/12_10/scripts/round19_grid_sensitivity.py, work/12_10/results/verdict_h83.txt, work/HYPOTHESES.md, work/FINDINGS.md, work/12_10/docs/paper_draft.md
commits: pending (this commit)
runtime: under 1 min
outcome: H83 not supported (0 of 3): 3x3 barely helps; 7x7 mixed; 5x5 best on 2 of 3 (evaluation on 5x5 favors it).

## 2026-10-18 | 12_10 | H85: learned patient scale vs glucose dynamics
type: experiment
status: done
files: work/12_10/scripts/round21_scale_vs_dynamics.py, work/12_10/results/verdict_h85.txt, work/12_10/results/round21_scales.csv, work/12_10/figures/h85_scale_vs_dynamics.png, work/12_10/scripts/round20_panel60.py, work/HYPOTHESES.md, work/FINDINGS.md, work/12_10/docs/paper_draft.md
commits: pending (this commit)
runtime: about 5 min
outcome: H85 supported: Spearman 0.44 (0.63 within studies); learned scales 0.79-1.33.
notes: baselines (H80) and the expanded panel (H84) are queued in a background chain.

## 2026-10-18 | 12_10 | H86: rate-informed start for the patient scale
type: experiment
status: done
files: src/azt1d/group_bands.py, work/12_10/scripts/round22_scale_prior.py, work/12_10/results/verdict_h86.txt, work/12_10/results/round22_scale_prior.csv, work/HYPOTHESES.md, work/FINDINGS.md
commits: pending (this commit)
runtime: about 6 min
outcome: H86 not supported (5 of 11 at >= 15%; median gain +13%; 8 of 11 positive).
notes: scale_aci_situation gained an optional theta0 (default unchanged).

## 2026-10-18 | 12_10 | Baseline training interrupted: MetaboNet file missing
type: fix
status: open
files: work/12_10/scripts/train_baselines.py, work/12_10/results/train_baselines_log.txt, work/12_10/results/train_baselines_log2.txt
commits: pending (this commit)
outcome: train_baselines.py stopped after the 25 AZT1D patients when it reached OhioT1DM: ~/Downloads/metabonet_public.parquet no longer exists (the datasets/metabonet symlink is broken; not found by Spotlight). AZT1D ensemble checkpoints survived; quantile-network predictions (saved only at the end) were lost. The script now saves predictions as it goes and skips finished work; restarted for AZT1D and HUPA-UCM. The queued chain (H80 analysis, panel expansion) was stopped.
notes: blocked until the file is restored: OhioT1DM baselines (H80), the expanded panel (H84). The 153-patient panel and all cached frames are unaffected.

## 2026-10-20 | 12_10 | H80: deep ensembles and quantile network baselines (AZT1D, HUPA-UCM)
type: experiment
status: done
files: work/12_10/scripts/train_baselines.py, work/12_10/scripts/round18_baselines.py, work/12_10/results/verdict_h80.txt, work/12_10/results/round18_baselines.csv, work/12_10/results/quantile_net_preds.parquet, work/12_10/results/train_baselines_log2.txt, work/12_10/figures/h80_baselines.png, data/processed/checkpoints/cnn_lstm_ens1-5/, data/processed/checkpoints/hupa_ucm_cnn_lstm_ens1-5/, work/HYPOTHESES.md, work/FINDINGS.md
commits: pending (this commit)
runtime: training 2809 s (50 patients x 5 ensemble members + quantile network)
outcome: H80 supported on both available datasets (rule 2 of 3; OhioT1DM blocked by the missing MetaboNet file). Raw ensemble bands cover 20-22%.

## 2026-10-21 | 12_10 | Quick look: forecast error by glucose level, in mg/dL and percent
type: analysis
status: done
files: work/12_10/scripts/fig_error_by_level.py, work/12_10/figures/error_by_glucose_level.png, work/12_10/results/error_by_glucose_level.csv
commits: pending (this commit)
runtime: under 1 min
outcome: 11 studies, 543,728 test forecasts, binned by actual glucose. Mean absolute error lowest at 120-140 (17.8 mg/dL), 49.0 at 40-60, 104.5 at 380-400. As a percentage: 92% at 40-60, 56% at 60-80, 13.5-14% at 120-180 (close to sensor MARD 9-14%), 15-27% above 180.
notes: binned by the outcome, which exaggerates the extremes (forecasts are pulled toward the middle). Done in 12_10 although week 19_10 has started; week setup still pending.

## 2026-10-25 | 12_10 | Capstone organization map and Midterm structure draft
type: docs
status: done
files: capstone/README.md, capstone/midterm/STRUCTURE.md, work/README.md
commits: pending (this commit)
outcome: read the 2026-27 Capstone Handbook (four parts; Midterm requirements), the General Capstone Cover Sheet template, the Forum Midterm page (25%, due Oct 31 4:00 PM, graded on navigation, outcome analysis, quality deliverables), the Project Brief and its feedback (research suggestions: ApEn and autoencoders), and the HC/LO plan spreadsheet. Wrote an organization map of all work and a barebones Midterm structure (cover sheet, manuscript core, process documentation, HC/LO list) for the user's review.
notes: the user will iterate on the structure before any drafting.

## 2026-10-25 | 12_10 | Process documentation skeleton in the Google Doc
type: docs
status: done
files: Google Doc "Tomer Weissman - Capstone Research Paper Draft", new tab "Process Documentation: Midterm" (t.r5re2ihame7h); capstone/midterm/STRUCTURE.md
commits: pending (this commit)
outcome: added a new tab with the skeleton: Overview; Navigation (6 subsections, Sep 7 to Oct 25, setbacks, timeline, habits); Outcome analysis (success criteria, pre-registration, self-assessment); Modeling professional process; Use of generative AI (roles, checks, annotated examples); Feedback; HCs and LOs; Next steps. Each section has a gray italic note on what goes there and its sources. Existing tabs untouched. Work product left as a placeholder (user's decision).
notes: awaiting the user's approval of the skeleton before writing text.

## 2026-10-25 | 12_10 | Process documentation first draft (APA LaTeX)
type: docs
status: done
files: capstone/process_doc/main.tex, capstone/process_doc/body.tex, capstone/process_doc/abstract.tex, capstone/process_doc/references.bib, capstone/process_doc/main.pdf, capstone/process_doc/figures/, capstone/process_doc/.gitignore, capstone/README.md, datasets/sources.csv, src/azt1d/metabonet.py
commits: pending (this commit)
runtime: drafting workflow 13 min (10 agents: 4 writers, 4 fact-and-voice reviewers, 1 editor, 1 reference verifier); compile under a minute
outcome: 25-page APA 7 student paper (about 4,900 words), in Tomer's voice, following the approved skeleton; 17 visible placeholders for what only Tomer can write; references verified online (6 with notes). Includes the two hand-drawn Oct 4 iPad planning pages (downloaded from Notion with the user's OK) and a plan-versus-actual table.
notes: installed apa7, biblatex-apa and dependencies in user-mode TeX Live and biber via Homebrew (user's OK). The reference check found MetaboNet's authors are Wolff et al., not Khamesian et al.; fixed in datasets/sources.csv and the loader docstring. Volkan's Oct 8 feedback recorded in capstone/README.md.

## 2026-10-25 | 12_10 | Process documentation revision per Tomer's feedback
type: docs
status: done
files: capstone/process_doc/body.tex, capstone/process_doc/abstract.tex, capstone/process_doc/references.bib, capstone/process_doc/main.pdf, capstone/process_doc/figures/ (clarke_explainer, situation_vs_garch, alarm_garch_patient, garch_band_zones, methods_tradeoff_21_9, tsne_level_trend_azt1d), work/12_10/scripts/process_doc_figures.py
commits: pending (this commit)
runtime: revision workflow 8 min (10 agents: 4 rewriters, 4 checklist and fact checkers, 1 editor, 1 reference verifier); compile under a minute
outcome: 30-page draft. Removed: Project Brief mention, external-validation sentence, three-axes figure, Setbacks, Modeling Professional Process, pre-registration/evidence tiers, annotated AI examples, Volkan's feedback, slides paragraph. Added: hypo/hyperglycemia definitions, band-edge warning and Clarke grid explanations with figures, methods-alike figure, situation-aware result as the chosen direction with a heat-map figure, planning progression (Notion checklists, iPad, Gantt), research protocol as the centrepiece of the AI section, longer HC and LO entries (#biasidentification about personal bias), rewritten Outcome Analysis and Next Steps. Clarke 1987 reference added and verified.
notes: 5 placeholders remain for Tomer (rebalancing plan, confirming success criteria, how he reads the AI's code, AAAI direction, Nov 20 goals). Journal quotes taken from Notion should be confirmed by Tomer.

## 2026-10-25 | 12_10 | Process documentation: HCs, LOs and Outcome Analysis aligned with official definitions
type: docs
status: done
files: capstone/process_doc/body.tex, capstone/process_doc/main.pdf
commits: pending (this commit)
runtime: rewrite workflow 7 min (6 agents: 3 writers, 3 definition-alignment critics); definitions read from the HC handbook (myMinerva), Forum outcome index and the Capstone Handbook
outcome: Overview now names catching my own errors and deep understanding as what I am proudest of (protocol only in the AI section); passion sentence simplified; Slack paragraph removed. Outcome Analysis rewritten qualitatively (model deliverables, four own outcomes, experiential assessment, high-level HC/LO reflection). All capstone LOs, major LOs (official Forum wording, #cs156-MLExplaination spelling) and 12 HCs rewritten against handbook definitions and pitfalls; #biasidentification now names my own cognitive biases (sunk cost, confirmation bias, working-code heuristic, planning fallacy) and #biasmitigation added. 36 pages.
notes: placeholders added for proofreading (#professionalism), tailoring the second-reader slides (#audience), and the HC/LO plan reflection (#outcomeanalysis). Tomer to confirm #testability was added when he revisited the plan (repo shows it as a suggested addition).

## 2026-10-25 | 12_10 | Initial paper draft (work product) and combined Midterm PDF
type: docs
status: done
files: capstone/paper/ (main.tex, title.tex, abstract.tex, body.tex, references.bib, main.pdf, figures/situation_vs_garch.png, figures/external_situation_distance.png), capstone/midterm/build.sh, capstone/midterm/Weissman_Midterm_Deliverable.pdf, capstone/process_doc/body.tex, capstone/process_doc/main.pdf
commits: pending (this commit)
runtime: drafting workflow 8 min (10 agents: 4 section writers, 4 fact-checkers, 1 editor, 1 reference verifier)
outcome: 20-page APA initial paper: introduction, related work, full Data section with a study table, core Methods (forecaster, situations, GARCH and situation-aware bands, consistency measures) with remaining methods as planned stubs, short initial Results on consistency across situations (pooled 11 studies; all 8 held-out studies), short Discussion. Combined with the process documentation into one 56-page Midterm PDF (paper first).
notes: corrected the process documentation: the mid-October rescaling was of GARCH used as an error-size predictor, not the GARCH band (WORK_LOG Oct 17; group_bands.garch uses z*sigma as fitted). External figure cropped to its left panel with the hypothesis ID removed from the title. Open: 5 \todo{CITE} placeholders for recent glucose-uncertainty papers, HUPA-UCM filler exclusion check, cover sheet not yet added.

## 2026-10-27 | 12_10 | Paper revised from Tomer's line-by-line feedback
type: docs
status: done
files: capstone/paper/abstract.tex, capstone/paper/body.tex, capstone/paper/references.bib, capstone/paper/main.pdf, capstone/paper/figures/external_situation_distance.png, work/12_10/scripts/paper_external_figure.py, capstone/midterm/Weissman_Midterm_Deliverable.pdf
commits: pending (this commit)
runtime: edits by hand; figure redraw and compile under a minute
outcome: "studies" changed to "datasets" throughout. Draft and status wording and all red PLANNED blocks removed. Only one red note remains: analyses by patient and by day. Abstract now defines a situation and separates the 60-minute horizon from the 30-minute trend. New table of level and trend cutoffs, with the reason for each level edge: 70, 180 and 250 from Battelino 2019; 120 is our own split. Removed: the literature-search gap paragraph, the false OhioT1DM "no reply" sentence, the therapy-label caveat, the noise floor and bootstrap paragraphs (no result in the draft uses them), and the Planned Results section. Added plain explanations: windows and the 64/16/20 split, what is combined each time results are pooled, the region input, and why the band uses z_0.9. HUPA-UCM filler stated as a kept limitation. Seed caveat stated once, with the H75 second-seed agreement. License details moved to a Data Availability section. CITE placeholders replaced with verified Rodriguez-Almeida 2025 and Tan and McBeth 2026; the MAKE, Zhu and Technologies sentences were cut. Figure 2 redrawn without the per-patient bars. Paper is 19 pages; the Midterm PDF is 55.
notes: Removed planned items stay on the plan: robustness forecasters, the 60-per-dataset panel, band extensions (GARCH-normalized, online per-patient scale, cold start, baselines), and further analyses. The MetaboNet-Bench license claim was checked against its Table 3. Week 26_10 has not been started yet.

## 2026-10-27 | 12_10 | Midterm slides reworked: one claim and its evidence per slide
type: docs
status: done
files: slide deck artifact (private, claude.ai), not in the repo
commits: pending (this commit)
runtime: under a minute of computation (per-situation widths and per-patient coverage on AZT1D from cached frames)
outcome: Kept the 8-point structure. Each slide now has a headline that states its claim and one piece of evidence:
- GLIMMER replication: 51% to 72% of events caught; worse RMSE; the per-patient gain was a seed bug (37.4 to 41.1).
- Field focuses on accuracy: GLIMMER, Gluformer, TFT examples.
- Bands decide warnings: 68 to 100% false alarms with ordinary bands.
- Methods alike: 74 to 76.5% caught at matched false alarms.
- One rule is wrong by situation: GARCH grid, 62% vs 90%.
- Situations need different widths: AZT1D full width 56 to 138 mg/dL.
- Outcome: 62 to 91% vs 72 to 82%.
- Next steps: per-patient coverage of situation-aware bands on AZT1D still 55 to 90%.
notes: The new numbers came from this session's run of group_bands on cached AZT1D frames (situation_mondrian half-widths times 2, averaged per situation; coverage per patient). On the same data, per-patient coverage for GARCH is 72.5 to 88.1%.

## 2026-11-28 | 23_11 | Week start and pre-registration of H87 to H90 (2x2x2 evaluation test)
type: docs
status: done
files: work/23_11/README.md, work/23_11/{notebooks,scripts,results,figures,docs}/.gitkeep, work/OVERVIEW.md, work/README.md, work/HYPOTHESES.md, work/WORK_LOG.md
commits: pending (this commit, local branch vps-2x2x2, not pushed)
outcome: Week 23_11 created. Goals: the 2x2x2 test (measure: average vs per-situation coverage distance, and RMSE vs per-situation coverage distance; model: per-patient CNN-LSTM vs temporal MLP; patient group: bottom vs top third of training-period time in range, within each dataset, pooled thirds as a sensitivity check). Finding recorded: Prof. Watson's midterm feedback that the contribution is the situation-stratified evaluation method, which applies to any forecaster. H87 to H90 pre-registered with status testing before any training or scoring.
notes: Week-start questions not asked; Tomer asked for this to run unattended. Notion not read. No files carried forward yet. Weeks 19_10 to 16_11 have no folders (midterm paper, slides and process documentation, in capstone/). Judgment calls are in the week README.

## 2026-11-28 | 23_11 | Temporal MLP (model B) and 2x2x2 scoring on 10 datasets
type: experiment
status: done
files: src/azt1d/glimmer/model.py, src/azt1d/glimmer/train.py, work/23_11/scripts/train_temporal_mlp.py, work/23_11/scripts/score_2x2x2.py, work/23_11/scripts/figures_2x2x2.py, work/23_11/results/ (temporal_mlp_train_summary.csv, train_temporal_mlp.log, train_temporal_mlp.nohup, *_2x2x2_10ds.csv, score_2x2x2_10ds.log, score_2x2x2_10ds.nohup, verdict_inputs_10ds.md), work/23_11/figures/fig_2x2x2_*_10ds.png, data/processed/checkpoints/{temporal_mlp_v0, hupa_ucm_temporal_mlp_v0, panel_<Src>_temporal_mlp_v0}, work/23_11/README.md
commits: e90899d
runtime: training 384 s (203 patients, 10 datasets, 2 threads); scoring 115 s
outcome: TemporalMLP registered as "temporal_mlp", hidden sizes (25, 24), 4,274 parameters vs 4,265 for the CNN-LSTM; one seed per patient, crc32(f"{dataset}-{sid}-mlp"). 10-dataset draft verdicts: H87 not supported, H88 not supported, H89 inconclusive, H90 not supported (worst-third situation minus GARCH +0.17 CNN-LSTM, +0.30 MLP). Verdicts held until OhioT1DM was added.
notes: MetaboNet re-download was stopped because metabo-net.org needs a sign-in and click-through terms (see the 23_11 README judgment calls). Model A's AZT1D and HUPA-UCM CNN-LSTMs used seed 0 for every patient; used as is.

## 2026-11-28 | 23_11 | Pre-registration of H91 to H94 (panel60 replication)
type: docs
status: done
files: work/HYPOTHESES.md, work/23_11/README.md
commits: 2c57f03
outcome: H91 to H94 added with status testing: H87 to H90 repeated with unchanged thresholds on the panel60 patients not in the original 153-patient panel. Pre-registered after the 10-dataset results were seen, before panel60 was built or trained.
notes: Added on Tomer's instruction; the brief had panel60 out of scope.

## 2026-11-28 | 23_11 | MetaboNet v1.2 catalog entry, drift check, OhioT1DM temporal MLP and 11-dataset scoring
type: experiment
status: done
files: datasets/README.md, datasets/sources.csv, work/23_11/scripts/build_metabonet_panel.py, work/23_11/scripts/metabonet_v12_drift.py, work/23_11/results/ (metabonet_v12_drift.md, metabonet_v12_drift_panel.csv, metabonet_v12_drift_ohio.csv, train_temporal_mlp_ohiot1dm.nohup, *_2x2x2_11ds.csv, score_2x2x2_11ds.log, score_2x2x2_11ds.nohup, verdict_inputs_11ds.md), work/23_11/figures/fig_2x2x2_*_11ds.png, data/processed/checkpoints/ohiot1dm_temporal_mlp_v0
commits: 7cce986
runtime: panel rebuild into a scratch dir 42 s; OhioT1DM training 18 s (12 patients); scoring 121 s
outcome: Tomer downloaded MetaboNet v1.2 (2026-10-06 release, 1,493,771,879 bytes) after signing in. Drift vs the older copy: same patients, rows, timestamps and inputs for the 8 panel studies and OhioT1DM; only floating-point rounding (CGM at most 5.7e-14 mg/dL) and one relabeled gender category. 11-dataset draft verdicts (215 patients): H87 not supported, H88 not supported, H89 inconclusive, H90 supported.
notes: The cached OhioT1DM CNN-LSTM frames (older copy) were kept; the 153-patient panel was not overwritten.

## 2026-11-28 | 23_11 | Verdicts on H87 to H90, paper reframing notes and VPS run summary
type: docs
status: uncommitted
files: work/HYPOTHESES.md, work/23_11/README.md, work/23_11/docs/reframing_notes.md, work/23_11/VPS_RUN_SUMMARY.md, work/WORK_LOG.md
commits: none
outcome: Main result is the 11-dataset run; the 10-dataset run is a sensitivity check. H87 not supported (MLP minus CNN-LSTM per-situation -0.13, CI -0.54 to +0.48, worst third; -0.12, -0.99 to +0.37, best). H88 not supported for either model (worst minus best per-situation -0.31 CNN-LSTM, -0.32 MLP, intervals including 0). H89 inconclusive (worst-third RMSE +0.70 mg/dL, CI +0.13 to +1.38, against per-situation -0.13, interval including 0). H90 supported by the letter of the rule but fragile: best third -2.88 and -2.90 (intervals excluding 0), worst third -0.45 and -0.21 (intervals including 0; +0.17 and +0.30 on 10 datasets), 8 of 8 panel studies for both models. Per-situation unevenness with the GARCH band is 5.7 to 6.2 points against a noise floor of 1.0 to 1.1 in every cell, while the average distance is 0.4 to 1.5. One training seed per patient: preliminary.
notes: Exploratory, not pre-registered: with the situation band the worst third is more uneven than the best (+2.12 CNN-LSTM, +2.37 MLP, intervals excluding 0); the situation band under-covers the worst third (75.8%, 75.9%) and over-covers the best (82.5%, 82.6%), so its pooled per-situation distance (1.08, 1.20) is much lower than within either group. H91 to H94 (panel60) still running.

## 2026-11-28 | 23_11 | Panel60 replication of the 2x2x2 test (H91 to H94)
type: experiment
status: uncommitted
files: work/23_11/scripts/panel60_pipeline.sh, work/23_11/scripts/panel60_reuse_check.py, work/23_11/scripts/train_panel60.py, work/23_11/scripts/panel60_frames.py, work/23_11/scripts/score_2x2x2.py, work/23_11/scripts/figures_2x2x2.py, work/23_11/results/panel60/ (verdict_inputs_p60new.md, verdict_inputs_p60all.md, *_2x2x2_p60new.csv, *_2x2x2_p60all.csv, train_summary_*.csv, logs, reuse_check.csv, reuse_decision.txt, figures/), data/processed/checkpoints/panel60_<Src>_{cnn_lstm,temporal_mlp}_rep/, data/processed/metabonet_panel60/ (gitignored)
commits: none
runtime: pipeline 10:51 to 11:44 UTC: build 110 s, reuse check 2 s, temporal MLP 475 s and CNN-LSTM 2,090 s (280 new patients each), frames 70 s, scoring 43 s (p60new) and 61 s (p60all, after a 5 s crash and fix), verdicts 7 s, figures 7 s
outcome: Panel60 built from MetaboNet v1.2 (60 per study, BrisT1D 13). Original 20 per study identical, so reused; 280 new patients in 7 studies trained with both models, one seed per patient. Primary (p60new): H91 not supported (per-situation MLP minus CNN-LSTM -0.34, CI -0.88 to +0.14, worst; +0.29, -0.34 to +0.84, best); H92 not supported (worst minus best +0.02 CNN-LSTM, -0.61 MLP, intervals including 0); H93 inconclusive (worst-third RMSE +0.91 mg/dL, +0.50 to +1.33, vs per-situation -0.34, interval including 0); H94 supported (weak): best third -1.74 (-2.93 to -0.19) CNN-LSTM, -2.58 (-3.54 to -1.04) MLP, worst third -0.24 and -0.64 with intervals including 0, 7 of 7 studies for both models (rule 6 of 7). Full panel60 (p60all, 433 patients): same four verdicts. One training seed per patient: preliminary.
notes: OhioT1DM is not in the replication, so the H94 pass does not depend on it. Stage 4c first crashed because BrisT1D has no new patients and no _rep run; panel60_setup now skips the _rep spec for such a study, and the pipeline was resumed from 4c. Old partial panel60_<Src>_cnn_lstm_v0 folders left untouched. Exploratory: situation band under-covers the worst third (75.1%, 75.0%) and over-covers the best (82.9%, 82.7%) again; its worst-minus-best per-situation gap is +1.52 and +1.32 with intervals including 0 (not replicated at the interval level).

## 2026-11-28 | 23_11 | H91 to H94 verdicts written up
type: docs
status: uncommitted
files: work/HYPOTHESES.md, work/23_11/README.md, work/23_11/VPS_RUN_SUMMARY.md, work/23_11/docs/reframing_notes.md, work/OVERVIEW.md, work/WORK_LOG.md
commits: none
outcome: H91 not supported, H92 not supported, H93 inconclusive, H94 Supported (weak) in the register, with links to results/panel60/verdict_inputs_p60new.md and the figures; H91 to H94 removed from "Testing now"; next-test cells of H87 to H90 updated. README, run summary, reframing notes and the overview paragraph updated with the replication.

## 2026-11-28 | 23_11 | Benchmark exploration plan (phase 1), fixed before scoring
type: docs
status: done
files: work/23_11/docs/benchmark_exploration_plan.md, work/23_11/README.md
commits: 5fab72f
outcome: Plan for a two-phase benchmark of whether the per-situation coverage measure separates probabilistic forecasters (point forecaster plus band) where the average does not: 9 forecasters, 7 band methods plus ensemble and CQR bands, known-answer checks (KA1 hypo x1.3, KA2 extremes x1.5, KA3 uniform x1.15, seed control), 11 strata, 1,285 comparisons, the H87 separation criterion, and a fixed rule selecting at most 3 claims for confirmation on the 280 new panel60 patients. Committed before any new scoring.
notes: Logged after the fact (it was not logged when committed). The plan's note that the CNN-Transformer needs 280 trainings for confirmation was later corrected: no selected claim used it.

## 2026-11-28 | 23_11 | Benchmark exploration (phase 1) and pre-registration of H95 to H98
type: experiment
status: done
files: work/23_11/scripts/benchmark_explore.py, work/23_11/results/benchmark_explore/ (comparisons.csv, comparisons_quick200.csv, exploration_summary.md, exploration_summary_quick200.md, strata.csv, fig_separation_map*.png, fig_candidates*.png, logs, nohup files), work/HYPOTHESES.md, work/23_11/README.md, data/processed/frames/<ds>__{persistence,linear30,pooled_panel}.parquet (gitignored)
commits: 6ddfe49
runtime: build 140 s; scoring 106 s (200 resamples, plumbing pass) and 101 s (1000 resamples, seed 28112026)
outcome: Exploratory, 11 development datasets, 215 patients. Of 1,201 candidate comparisons: 487 situation-only, 86 average-only, 250 both, 378 neither (580 involve no grid-calibrated band; of those 199 situation-only). Near-identical deep forecasters (CNN-LSTM, temporal MLP, CNN-Transformer, ensemble mean) never separated situation-only (0 of 112). Per-patient vs pooled CNN-LSTM with GARCH: average-only in 11 of 11 strata. Known-answer: KA2 situation-only 8 of 11, KA1 never, KA3 average-only 11 of 11, seed control neither 17 of 18. Selection rule picked H95 (MLP vs linear extrapolation, per-patient conformal), H96 (per-patient conformal vs patient-scaled situation), H97 (pooled conformal vs situation band), plus H98 (KA2 on the confirmation set); pre-registered as Testing.
notes: Logged after the fact. No panel60 file was read in this phase. One training seed per patient: preliminary.

## 2026-11-28 | 23_11 | Benchmark confirmation (phase 2): H95 to H98 verdicts
type: experiment
status: done
files: work/23_11/scripts/benchmark_confirm.py, work/23_11/scripts/benchmark_explore.py, work/23_11/results/benchmark_confirm/ (comparisons.csv, per_study.csv, verdicts.md, fig_explore_vs_confirm.png, benchmark_confirm.log, benchmark_confirm.nohup), work/HYPOTHESES.md, work/23_11/README.md, work/23_11/VPS_RUN_SUMMARY.md, work/23_11/docs/reframing_notes.md, work/23_11/docs/benchmark_exploration_plan.md, work/WORK_LOG.md, data/processed/frames/panel60_<Src>__linear30.parquet (gitignored)
commits: none (committed together with this entry on branch vps-2x2x2; see git log)
runtime: 28 s (frames build, bands, 1000-resample bootstrap); exploration reproduction check 96 s
outcome: 280 new panel60 patients, 7 studies, all patients, 25-situation grid, cluster bootstrap within study, 1000 resamples, seed 28112027. H95 not supported: MLP minus linear extrapolation per-situation -6.70 (95% CI -7.43 to -6.04) but average +1.25 (+0.23 to +1.70), class both; RMSE -22.31 mg/dL (-23.12 to -21.42). H96 supported: +5.47 (+5.12 to +5.73), average +0.00 (-0.23 to +0.25). H97 supported: +7.25 (+6.75 to +7.50), average -0.11 (-0.33 to +0.15). H98 supported (known-answer check passes): +2.76 (+2.40 to +3.13), average +0.01 (-0.10 to +0.12). Secondary grids: H96, H97, H98 situation-only on 3x3 and 7x7; H95 both. One training seed per patient: preliminary.
notes: H96 and H97 are partly built in (grid-calibrated band); H97's situation band was scored on these patients for H94 (numbers match). benchmark_explore.py got two optional arguments (src_run, loader); its rerun reproduced comparisons.csv exactly. Plan corrected for the CNN-Transformer training note.

## 2026-11-29 | 23_11 | Forecast vs prediction plan (brief 2, step 1), fixed before scoring
type: docs
status: done
files: work/23_11/docs/forecast_vs_prediction_plan.md, work/23_11/README.md
commits: 722433e
outcome: Plan for the forecast half of the 2x2x2: forecast family (pooled RMSE vs situation-balanced RMSE) and prediction family (|coverage - 80| vs per-situation `cov_err`), classes (situation-only, reversal, both, usual-only, neither, measure disagreement) with thresholds 1.0 / 0.5 mg/dL and 2 / 1 points, 710 comparisons (150 model pairs, 550 dataset pairs, 10 seed control), 5 strata (all, worst and best thirds of time in range, 3x3 and 7x7 grids), bootstrap seeds 29112026 (exploration) and 29112027 (confirmation), and a rule selecting at most 3 claims (H99 onward). Committed before any scoring.
notes: Logged after the fact, together with the confirmation.

## 2026-11-29 | 23_11 | Per-patient seeds for the AZT1D and HUPA-UCM CNN-LSTM (brief 2, step 0)
type: experiment
status: done
files: work/23_11/scripts/train_cnn_lstm_pseed.py, work/23_11/scripts/score_2x2x2.py, work/23_11/results/pseed/ (robustness_note.md, rmse_v0_vs_pseed.csv, *_2x2x2_11ds_pseed.csv, verdict_inputs_11ds_pseed.md, training and scoring logs), data/processed/checkpoints/cnn_lstm_v0_pseed, data/processed/checkpoints/hupa_ucm_cnn_lstm_v0_pseed
commits: 4b71fe7
runtime: training 459 s (50 patients); 11-dataset rescoring 121 s
outcome: Retrained with seed crc32(f"{dataset}-{sid}-lstm") % 2**31, otherwise v0 settings; 50 distinct seeds; same test windows as v0. Mean test RMSE change +0.19 mg/dL (AZT1D) and +0.83 (HUPA-UCM); HUPA-UCM patients moved by up to 14.15 mg/dL from the seed alone. Rescored 2x2x2 with these runs: no H87 to H90 draft verdict changes (H87 not supported, H88 not supported, H89 inconclusive, H90 supported (weak)). Registered verdicts untouched. One training seed per patient: preliminary.
notes: Robustness note only, as the brief asks. score_2x2x2.py got a --cnn-run option; --tag 11ds still reproduces the saved 11ds files byte for byte. Logged after the fact.

## 2026-11-29 | 23_11 | Forecast vs prediction exploration (brief 2, step 2) and pre-registration of H99 to H101
type: experiment
status: done
files: work/23_11/scripts/forecast_vs_prediction_explore.py, work/23_11/results/fvp_explore/ (comparisons.csv, exploration_summary.md, profiles.csv, rmse_profiles_model_pairs_5x5.csv, ranked_candidates.csv, strata.csv, fig_rmse_profile_heatmaps.png, fig_usual_vs_situation.png, fig_all_comparisons.png, *_quick200.*, fvp_explore.log, fvp_explore.nohup), work/HYPOTHESES.md, work/23_11/README.md
commits: 8b6cae4
runtime: 99 s (1000 resamples, seed 29112026)
outcome: Exploratory, 11 development datasets, 215 patients. 710 comparisons, equal to the plan's count. Forecast / prediction family over 700 candidates: reversal 0 / 5, both 170 / 19, situation-only 33 / 63, usual-only 101 / 54, neither 396 / 559. No forecast-family reversal anywhere; all prediction-family reversals are the pooled CNN-LSTM vs linear extrapolation pair. Seed control (CNN-LSTM seed 2 vs CNN-LSTM, AZT1D and OhioT1DM, 37 patients): forecast situation-only in 8 of 10 comparisons at +1.13 to +1.57 mg/dL, so the 1.0 mg/dL forecast threshold is within training-seed noise; prediction neither in 9 of 10. Selection rule applied mechanically: H99 (pooled CNN-LSTM vs linear extrapolation, prediction reversal, all patients), H100 (pooled CNN-LSTM vs ensemble mean, best third, forecast situation-only and prediction neither), H101 (Loop vs DCLP3, CNN-LSTM, best third, same classes). One training seed per patient: preliminary.
notes: Logged after the fact. Every member of a pair uses F1's situation labels (14 HUPA-UCM windows sat on a trend edge). Ensemble cost for H100 timed at about 3.5 h.

## 2026-11-29 | 23_11 | Forecast vs prediction confirmation (brief 2, steps 3 to 5): H99 to H101 verdicts
type: experiment
status: uncommitted
files: work/23_11/scripts/fvp_confirm.py, work/23_11/scripts/fvp_confirm_train_ens.py, work/23_11/scripts/fvp_confirm_pipeline.sh, work/23_11/results/fvp_confirm/ (verdicts.md, verdicts_h99_h101.md, comparisons_h99_h101.csv, comparisons_h100.csv, per_study_*.csv, profiles_*.csv, strata.csv, window_match_*.csv, fig_confirm_rmse_heatmaps.png, fig_confirm_usual_vs_situation.png, train_ens.log, train_summary_ens.csv, pipeline.log, stage logs and markers), data/processed/checkpoints/panel60_<Src>_cnn_lstm_ens{1..5}_rep (1,400 models, about 66 MB), work/HYPOTHESES.md, work/23_11/README.md, work/23_11/VPS_RUN_SUMMARY.md, work/23_11/docs/reframing_notes.md, work/WORK_LOG.md
commits: pending
runtime: pipeline 07:10 to 10:01 UTC: pooled-model frames 69 s, H99 and H101 scoring 10 s, interim verdicts 3 s, ensemble training 10,015 s (1,400 members, 10,004 s), ensemble-mean frames 132 s, H100 scoring 10 s, verdicts and figures 6 s
outcome: 280 new panel60 patients, 7 studies, cluster bootstrap within study, 1000 resamples, seed 29112027, each claim scored once. H99 supported: F4 pooled CNN-LSTM minus F8 linear extrapolation, all patients, |coverage - 80| +0.63 (95% CI +0.23 to +1.06), `cov_err` -4.85 (-5.50 to -4.28), prediction reversal; but pooled RMSE 39.02 vs 64.05 mg/dL, and F4 never saw these patients. H100 not supported: F4 minus F5 ensemble mean, best third (91 vs 91), balanced RMSE -2.16 (-3.33 to -1.04), pooled -0.96 (-1.56 to -0.45), forecast both with the sign flipped from the exploration (+2.87); prediction usual-only (|coverage - 80| +3.70, +3.06 to +4.28; `cov_err` -0.74, -1.47 to +0.09). H101 not supported: Loop minus DCLP3, best third (13 vs 13), balanced RMSE +3.30 (-2.03 to +8.12), pooled -0.75 (-6.29 to +4.26), forecast neither; prediction neither. One training seed per patient (and per ensemble member): preliminary.
notes: Methodological lesson: the exploration's seed control put the 1.0 mg/dL forecast threshold inside training-seed noise, and the patient bootstrap does not capture training-seed variance; both forecast-family claims that relied on it failed on new patients. Ensemble seeds crc32(f"panel60:{src}-ens{k}-{sid}") % 2**31, as pre-registered. Every forecaster matched F1's test windows (0 dropped, 0 missing, 0 relabelled). Commit hash to be filled in by a correction entry once committed.

## 2026-11-29 | 23_11 | Correction: commit hash for the forecast vs prediction confirmation
type: correction
status: done
files: work/WORK_LOG.md
commits: pending (this commit)
outcome: corrects the 2026-11-29 entry "Forecast vs prediction confirmation (brief 2, steps 3 to 5)": it was committed in 9ceab33 (status done, not uncommitted).

## 2026-11-29 | 23_11 | Paper rewrite around the situation-stratified evaluation
type: docs
status: done
files: capstone/paper/title.tex, capstone/paper/abstract.tex, capstone/paper/body.tex, capstone/paper/main.tex, capstone/paper/references.bib, capstone/paper/main.pdf, capstone/paper/figures/noise_floor_2x2x2.png, capstone/paper/figures/cells_2x2x2.png, capstone/paper/figures/benchmark_explore_vs_confirm.png, work/23_11/README.md, work/WORK_LOG.md
commits: f051a2c
outcome: Paper reframed per Prof. Watson's midterm feedback: the contribution is a situation-stratified way to evaluate and compare probabilistic forecasts, with 60-minute glucose forecasting as the case study. Reports H87 to H101 as registered, caveats included (single seed, H96 and H97 partly built in, H99 a lopsided pair, 1.3x planted error missed, seed-to-seed spread above the forecast threshold). Every number checked against work/23_11 result files. Four new references verified on Crossref. PDF 27 pages, no LaTeX or citation errors. No hypothesis status changed.
notes: Also on this date, before the rewrite: branch vps-2x2x2 reviewed and fast-forwarded into master (588454b, then 8db5a87). Overleaf copy and combined Midterm PDF not yet updated.

## 2026-11-30 | 23_11 | Multi-seed study plan (brief 3, step 0) and pre-registration of H102 to H104
type: docs
status: done
files: work/23_11/docs/multiseed_plan.md, work/HYPOTHESES.md
commits: 968984b
outcome: Plan fixed before any training: per-patient CNN-LSTM vs temporal MLP, 6 runs per model per patient (seed crc32(f"{dataset}-{sid}-{model}-s{k}") % 2**31), GARCH band per run, 25-situation grid, seed-robust rule (95% patient cluster-bootstrap interval excludes 0 and abs(gap) larger than the seed range), placebo s1-s3 vs s4-s6, two families (RMSE_s and abs(c_s - 80)), Set E (215 exploration patients) and Set C (fresh MetaboNet v1.2 patients), bootstrap seeds 30112026 and 30112027. H102 (Set E), H103 (Set C) and H104 (Set C, adds information beyond the usual measure) pre-registered with status Testing.
notes: Kept in week 23_11 rather than a new 30_11 folder (the brief allowed either). Logged after the fact.

## 2026-11-30 | 23_11 | Multi-seed tooling, Set E training and Set C build (brief 3, steps 1 and 2)
type: experiment
status: done
files: work/23_11/scripts/train_multiseed.py, work/23_11/scripts/build_metabonet_setc.py, work/23_11/scripts/score_multiseed.py, src/azt1d/uq_frames.py, work/23_11/results/multiseed/ (build_setc.log, setc_counts.csv, train_multiseed_smoke.log, train_summary_smoke.csv)
commits: 7ebff69
runtime: smoke and timing runs about 6 min; Set E temporal MLP 2,282 s; Set E CNN-LSTM 31,050 s (8.6 h, slowed by other jobs on the VPS); Set C build 412 s
outcome: Set E trained: 215 patients x 2 models x 6 runs, 2,580 fits. Set C built from MetaboNet v1.2 with the panel eligibility rules, continuing past panel60: 212 patients (Loop 40, DCLP3 40, DCLP5 39, PEDAP 3, Flair 10, IOBP2 40, ReplaceBG 40), zero overlap with the 153-patient panel and panel60. uq_frames.load_dataset got a "setc:<Src>" branch.
notes: Set E checkpoints and training logs were committed later, with the Set E scores (0441224). data/processed/metabonet_setc/ is gitignored and regenerable. Logged after the fact.

## 2026-12-01 | 23_11 | Multi-seed study, Set E scored once: H102 supported
type: experiment
status: done
files: work/23_11/results/multiseed/set_E/ (verdicts.md, counts.csv, overall.csv, per_situation.csv, placebo.csv, per_run_overall.csv, per_run_situation.csv, strata.csv, strata_parts/, stats/, fig_gap_heatmaps.png, fig_usual_vs_stratified.png, score_multiseed.log), work/23_11/results/multiseed/frames_setE.nohup, score_setE.nohup, train_setE.nohup, data/processed/checkpoints/ms_<dataset>_<model>_s<k> for the 11 Set E datasets (132 folders), work/HYPOTHESES.md
commits: 0441224
runtime: frames 2,967 s; scoring and figures 176 s (1000 resamples, seed 30112026)
outcome: 215 patients, 11 datasets, all patients, GARCH band, 24 situations. Point family 13 seed-robust situations, all with the temporal MLP worse (+0.52 to +3.57 mg/dL); coverage family 3, mixed signs (under 70 fast fall -1.46, 120 to 180 flat -0.76, 120 to 180 slow rise +1.01); placebo 0 and 0 in both families. Usual: pooled RMSE +0.72 (+0.36 to +1.24) robust; overall abs(coverage - 80) -0.61 (-1.14 to -0.16) robust; CE +0.06 (-0.20 to +0.29) not robust. H102 supported. Six runs per model, limited patients: preliminary.
notes: Scored while Set C was still training; the rules were fixed in advance and not changed afterwards. Logged after the fact.

## 2026-12-01 | 23_11 | Multi-seed study, Set C trained and scored once: H103 and H104 supported; recording
type: experiment
status: done
files: work/23_11/results/multiseed/set_C/ (verdicts.md, counts.csv, overall.csv, per_situation.csv, placebo.csv, per_run_overall.csv, per_run_situation.csv, strata.csv, strata_parts/, stats/, fig_gap_heatmaps.png, fig_usual_vs_stratified.png, score_multiseed.log), work/23_11/results/multiseed/ (train_summary.csv, train_multiseed.log, train_setC.nohup, score_setC.nohup), data/processed/checkpoints/ms_setc_<Src>_<model>_s<k> (84 folders, about 120 MB on disk), work/HYPOTHESES.md, work/23_11/README.md, work/23_11/VPS_RUN_SUMMARY.md, work/23_11/docs/reframing_notes.md, work/WORK_LOG.md
commits: 83a1780
runtime: Set C temporal MLP 12,863 s (including an external pause of about 10 minutes); Set C CNN-LSTM 44,420 s (12.3 h, slowed by other jobs on the VPS); frames 565 s; scoring and figures 40 s (1000 resamples, seed 30112027)
outcome: 212 fresh patients, 7 studies, 2,544 fits, all patients, GARCH band, 24 situations. H103 supported: point family 9 seed-robust situations, all with the MLP worse (+0.52 to +3.18 mg/dL), placebo CNN-LSTM 0, MLP 1; coverage family 5, MLP better in 2 and worse in 3, placebo 1 and 1 (exactly at the allowed limit). H104 supported through condition (b) in the coverage family: mixed signs, while overall abs(coverage - 80) favours the MLP (-0.36, -0.65 to -0.09, robust) and CE shows no difference (-0.05, -0.27 to +0.21); the point family meets neither (a) nor (b) (pooled RMSE +0.36, +0.12 to +0.64, robust; all 9 one sign). Replicated across Set E and Set C in the coverage family: under 70 fast fall MLP better (-1.46, -1.51), 120 to 180 slow rise MLP worse (+1.01, +0.75). Six runs per model, limited patients: preliminary.
notes: The Set C training was paused from outside once (SIGSTOP from an unrelated process around 23:32 UTC on 2026-11-30, during the temporal MLP) and resumed by the manager at 23:42; no fit was skipped or redone. Set C patient setc:Loop 1010123 has a nearly flat CGM trace and was kept (no exclusion rule in the plan). Seed-robust uses a strict >. Only 3 PEDAP and 10 Flair patients. The optional CNN-Transformer was not run (about 13 h or more; needs Tomer's OK).

## 2026-12-02 | 23_11 | Patient groups, datasets and 2x2x2 plan (brief 4, step 0) and pre-registration of H105 to H107
type: docs
status: done
files: work/23_11/docs/groups_datasets_plan.md, work/HYPOTHESES.md
commits: 2ead46b
outcome: Plan fixed before any scoring, no new training (brief 3 checkpoints, per-patient CNN-LSTM and temporal MLP, 6 runs each, Set E and Set C). Group gap = worst-third minus best-third 6-run mean per situation and model; seed range from the per-run gaps; unpaired patient-cluster bootstrap within dataset within group, 1000 resamples; seed-robust = interval excludes 0 and abs(gap) > seed range; placebo 20 random same-size splits, median and max. H105 (Set E), H106 (Set C) and H107 (Set C, adds information beyond the usual measure, read per model, at least one model, both reported) pre-registered with status Testing. Datasets part exploratory; 2x2x2 table descriptive.
notes: Logged after the fact.

## 2026-12-02 | 23_11 | Patient groups scored once: H105 (Set E), H106 and H107 (Set C) supported; exploratory dataset pairs; 2x2x2 table on 6-run models; paper numbers file
type: experiment
status: done
files: work/23_11/scripts/score_groups_datasets.py, work/23_11/results/groups_datasets/ (set_E/, set_C/: verdicts.md, counts.csv, overall.csv, per_situation.csv, placebo_counts.csv, placebo_overall.csv, strata_used.csv, fig_group_gap_heatmaps.png, score_groups_datasets.log; datasets_C/, datasets_E/: summary.md, counts.csv, overall.csv, per_situation.csv, placebo_counts.csv, placebo_summary.csv, score_groups_datasets.log; table_2x2x2/: table_2x2x2.md, table_2x2x2.csv, fig_2x2x2.png, consistency_brief3.csv, score_groups_datasets.log), work/23_11/docs/paper_numbers.md
commits: 9424faa
runtime: part A 12 s per set (Set E 08:55:14, Set C 08:55:32 UTC); part B 19 s (Set C), 31 s (Set E); part C 4 s
outcome: GARCH band, 24 situations. H105 supported (Set E, 76 vs 73 patients): coverage family CNN-LSTM 8, MLP 7 seed-robust of 24, placebo median 1 and 1 (max 4 and 3); point family 18 and 19 but CNN-LSTM placebo median 1.5, so it does not qualify. H106 supported (Set C, 74 vs 69): point 19 and 16, coverage 8 and 8, placebo medians 1. H107 supported: coverage family, abs(overall coverage - 80) not seed-robust for either model (-0.18, -1.08 to +0.84; -0.42, -1.23 to +0.51) and robust situation gaps have mixed signs (4 and 4 for both); point family pooled RMSE +9.73 and +10.34 mg/dL robust, as expected; CNN-LSTM mixed signs 16/3, MLP one sign. Datasets (EXPLORATORY): Set C 10 pairs, point 100 and 93, coverage 21 and 26 seed-robust situations summed over pairs, placebo medians 1 to 2; Set E 45 pairs also scored. 2x2x2 table matches brief 3 to within 1.78e-15. Six runs per model: preliminary.
notes: paper_numbers.md first covered H87 to H104 (section 8 left as a placeholder); filled in the recording entry below. Set E and Set C part A were scored back to back; H105 was not written into HYPOTHESES.md before Set C was scored (rule fixed in 2ead46b, unchanged; the script refuses re-runs once verdicts exist). A smoke test on partial Set C (2 studies, 100 resamples) ran before the real Set E run. Placebo maxima are high (up to 15 of 24 in the Set E point family). Logged after the fact.

## 2026-12-02 | 23_11 | Recording brief 4: H105 to H107 supported, paper numbers section 8
type: docs
status: done
files: work/HYPOTHESES.md, work/23_11/docs/paper_numbers.md, work/23_11/README.md, work/23_11/VPS_RUN_SUMMARY.md, work/23_11/docs/reframing_notes.md, work/WORK_LOG.md
commits: pending (this commit)
outcome: H105, H106, H107 set to Supported in HYPOTHESES.md with evidence before the pre-registration text. paper_numbers.md section 8 filled (H105 to H107 counts, placebo median and max, usual measures, replicated coverage situations, every 2x2x2 cell for Set E and Set C, exploratory dataset totals). Week README section "Patient groups, datasets and 2x2x2 table (brief 4)", VPS summary section and a reframing note added. No numbers recomputed; all copied from the saved result files.
notes: Markdown only; capstone/paper/ not touched.
