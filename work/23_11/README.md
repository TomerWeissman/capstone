# Week 23_11: Nov 23 to Nov 29, 2026

Started Nov 28. Week-start questions not asked; Tomer asked for this to run unattended (on the VPS, from the brief in `~/capstone_brief.md`).

## Hypotheses this week

Pre-registered on 2026-11-28, before any training or scoring. Differences are temporal MLP minus CNN-LSTM, in percentage points of coverage, with the GARCH band, on test windows of all datasets combined, unless stated. All measures are also reported per dataset, so a combined result driven by one dataset is visible.

- **H87, testing**: the per-situation measure separates the two models when the usual average measure does not. Supported if, in at least one patient group, the average coverage distance differs between the models by under 1 point (or its 95% interval includes 0), while the per-situation coverage distance differs by at least 2 points with a 95% interval excluding 0. Not supported if the two measures agree in both groups.
- **H88, testing**: the per-situation measure separates the patient groups when the usual average measure does not. For each model: supported if the per-situation distance is at least 2 points larger for the worst-controlled third than for the best-controlled third (95% interval excluding 0), while the average coverage distance gap is under 1 point. Supported overall if it holds for both models; partly supported if it holds for one.
- **H89, testing**: point accuracy and band honesty can disagree. Supported if, in at least one patient group, RMSE and per-situation coverage distance rank the two models in opposite orders, each difference with a 95% interval excluding 0. Not supported if they never disagree; inconclusive if the intervals include 0.
- **H90, testing**: the situation-aware band works for any forecaster. Supported if the situation-aware band's per-situation distance is lower than GARCH's for both models in both patient groups, and below GARCH in at least 7 of the 8 held-out datasets for the temporal MLP (it was 8 of 8 for the CNN-LSTM).

## Findings
- Prof. Watson's midterm feedback: the paper's real contribution is a new way to evaluate forecasts, checking that a band is honest in each glucose situation and not just on average, and that idea applies to any forecaster. He asked for a 2x2x2 design: a measure factor, model A vs model B, and a patient cut (most severe vs best managed).

## Outcomes

## Work done
- 2026-11-28: week set up (folders, README, overview paragraph, index row) and H87 to H90 pre-registered in `work/HYPOTHESES.md` before any run (see the commit on branch `vps-2x2x2`)

## Files
| File | What it is | Status |
|---|---|---|
| README.md | this week's summary | current |

No files carried forward from earlier weeks yet. Later steps will copy in the scripts they reuse (for example from `work/12_10/scripts/`).

## Judgment calls
- Week-start questions were not asked and Notion was not read, because the run is unattended. The goals and the finding come from the brief.
- No week folders exist for 19_10 through 16_11. They were not backfilled: that time went to the midterm paper, slides and process documentation, which live in `capstone/`, not in `work/`. The overview paragraph says so.
- The overview was updated by adding one paragraph rather than rewriting the 12_10 paragraph, so the 12_10 state stays readable. The date line was updated.
- The `last_read` dates in `.claude/notion_manifest.md` were not changed, since Notion was not read.
- H87 to H90 were added as rows at the end of the register table (after H86) and as a bullet under "Testing now", matching the existing layout.
- Work was committed on a new local branch `vps-2x2x2` and not pushed, as the brief asks, instead of the skill's usual commit and push.
- **MetaboNet parquet not downloaded; OhioT1DM left out of the experiment.** The paper (arXiv:2601.11505, Section 4 "How to Access MetaboNet") points to https://metabo-net.org/. Downloading needs an account (Auth0 login) and accepting a click-through Terms of Use (non-commercial research use, indemnify Replica Health and JAEB, New York law). The presigned download link (`.../prod/presign`) returns 401 without a login. That is not a plain public download, so per the brief no account was made and nothing was accepted. To get it: sign in at metabo-net.org, accept the Terms of Use, and pick "Full Dataset" (`metabonet_public.parquet`) under "Consolidated Downloads". The site is at release v1.2 (2026-10-06), so a fresh download may not match the file used earlier. There is no single license for the combined file: the binding terms are the click-through terms, and per-source licenses are listed on the site (several CC BY 4.0, SIESTA CC BY-NC-SA 2.5 AR). The catalog entries in `datasets/` were not changed, because nothing was imported.
- **Model A's seeds (found, not changed).** The existing AZT1D `cnn_lstm_v0` (work/14_9 notebook 04) and HUPA-UCM `hupa_ucm_cnn_lstm_v0` (work/5_10, work/28_9 scripts) never passed a seed to `train_subject_model`, whose default is `seed=0`, so every patient in those two datasets used seed 0. Only the panel CNN-LSTMs had one seed per patient (`crc32(f"{source}-{sid}")`). Each model is trained on a different patient's data, so the models differ, but this is the shared-seed pattern CLAUDE.md warns about. Model A was used as is, because the brief compares against the existing `cnn_lstm_v0` family, and retraining it would change the baseline. The temporal MLP uses `crc32(f"{dataset}-{sid}-mlp") % 2**31` for every patient.
- **Temporal MLP size.** Hidden sizes (25, 24) give 4,274 parameters, against 4,265 for the CNN-LSTM (6 features, 24-step window). Training settings are the same as `cnn_lstm_v0` (`train_subject_model`: 30 epochs, batch 64, learning rate 1e-3, patience 5, plain MSE, best checkpoint by validation RMSE). The only differences are `architecture="temporal_mlp"` and the seed.
- `train_subject_model` and `train_prepared_model` got an optional `epoch_callback=None` so the script can log every epoch. It defaults to None, so existing callers are unchanged.
- The 8 panel sources, AZT1D and HUPA-UCM do not need the parquet (`data/processed/metabonet_panel/` and the cached CNN-LSTM frames are on disk), so the experiment runs on 10 datasets.

- **Panel60 replication (H91 to H94), added on Tomer's instruction from the Mac session.** The brief had panel60 out of scope; Tomer changed that after the MetaboNet file arrived. The replication is scored on the panel60 patients who are not in the original 153-patient panel, so it uses patients the first run never saw. The full panel60 is a secondary check. The thresholds are copied from H87 to H90 unchanged. It was pre-registered after the 10-dataset results were seen, which is stated in the register.
- **Leftover panel60 checkpoints set aside.** Untracked folders `data/processed/checkpoints/panel60_<Src>_cnn_lstm_v0/` (dated 2026-10-19, 20 patients per source, 13 for BrisT1D) sit on the VPS with no `metabonet_panel60` data. They look like a partial run from the H84 attempt (pre-registered Oct 18). They are not reused or overwritten: the replication trains under new run names.

## Remember
- Single-seed results are preliminary. Say so in every verdict.
- Each patient gets its own seed for the temporal MLP, never one shared seed.
- Test data stays out of fitting, calibration and early stopping.
- Pooled results can be dominated by one dataset (or, in HUPA-UCM, one patient). Report per dataset.
- The worst-controlled third spends more time in rare situations, so compare per-situation differences against the noise floor (`dispersion_null_shift`).
- Do not touch `capstone/paper/` this week; paper changes go into `docs/reframing_notes.md` only.

## Open
Goals for the week (the 2x2x2 experiment from the brief):
- **Measure factor, two readings:** (a) the usual average coverage distance vs the per-situation coverage distance; (b) the point-forecast measure (RMSE) vs the band measure (per-situation coverage distance).
- **Model factor:** model A, the existing per-patient CNN-LSTM (`cnn_lstm_v0` family), vs model B, a new temporal MLP with a similar parameter count.
- **Patient cut:** time in range (70 to 180 mg/dL) computed on each patient's first 64% of data chronologically (the training portion only), bottom third vs top third taken within each dataset, with pooled thirds as a sensitivity check.
- Then: train the temporal MLP per patient, score the 8 cells with cluster-bootstrap intervals, make 2 to 4 figures, give verdicts on H87 to H90, and write paper reframing notes.
- MetaboNet parquet re-download: blocked, because metabo-net.org needs a login and acceptance of its terms (see Judgment calls). Tomer decides whether to sign in and accept. If the file is added later, run `train_temporal_mlp.py ohiot1dm` and rescore.
