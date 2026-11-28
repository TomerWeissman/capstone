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
- MetaboNet parquet re-download (optional): only if it is a plain public download from the official host.
