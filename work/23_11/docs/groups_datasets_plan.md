# Patient groups, datasets and the 2x2x2 table on the 6-run models (brief 4): plan

Fixed on 2026-12-02, before any scoring for this study. Pre-registered hypotheses: H105, H106, H107 in `work/HYPOTHESES.md` (same commit as this file). Source: `~/capstone_brief4.md` from the Mac session, approved by Tomer. Scoring only, no new training: it reuses the brief 3 checkpoints and frames (Set E, 215 patients on 11 datasets; Set C, 212 new MetaboNet v1.2 patients on 7 studies; per-patient CNN-LSTM and temporal MLP, 6 training runs each) and the machinery of `work/23_11/scripts/score_multiseed.py`, in a new script whose outputs go to new folders. The brief 3 outputs are not changed.

## Common settings (as brief 3 unless stated)

- 25-situation grid (glucose now x 30-minute change), 60-minute horizon, test windows.
- Situations kept: at least 30 test windows **in each of the two groups being compared**.
- Bands: GARCH (main, the only band used for verdicts), situation (Mondrian) band secondary. 80% nominal.
- Families: point error `RMSE_s` (mg/dL) and coverage distance `abs(c_s - 80)` (points).
- 1000 patient-level cluster-bootstrap resamples, run-averaged metrics recomputed in each resample. Bootstrap seeds 2122026 for Set E and 2122027 for Set C (part A); 2122028 for part B; 2122029 for part C.
- Seed-robust: 95% percentile interval excludes 0 **and** abs(gap) strictly larger than the seed range (as brief 3).

## A. Patient groups (pre-registered, H105 to H107)

- Groups: worst and best third of time in range within dataset, the same `tir_worst` / `tir_best` assignment as brief 3 (`work/23_11/results/multiseed/set_E/strata.csv`, `set_C/strata.csv`). Different patients, so the bootstrap is unpaired: patients resampled within dataset within group.
- For each model separately (CNN-LSTM, temporal MLP): group gap in situation s = worst-third value minus best-third value, each the mean over the 6 runs.
- Seed range of the group gap: the gap computed for each run k = 1..6 (worst_k minus best_k); seed range = max minus min over k.
- Placebo (patient sampling): 20 random splits of the worst plus best patients into two pseudo-groups of the same sizes within dataset, split i seeded with `zlib.crc32(f"placebo-{set}-{i}".encode())`, `set` being `E` or `C`, i = 0..19; same rule; median and maximum count over the 20 splits per family and model.
- **H105 (Set E) and H106 (Set C, confirmation):** supported if, for both models, a family has at least 3 seed-robust situations and the placebo median is at most 1 in that family. Not supported if fewer than 3 for either model in both families. Inconclusive otherwise (for example, count reached but placebo median above 1).
- **H107 (Set C):** supported if H106 is supported and, in a qualifying family, either (a) the usual overall measure of that family (pooled RMSE, or abs(overall coverage - 80)) has no seed-robust group difference for that model, or (b) the seed-robust situation differences do not all have the same sign. Not supported otherwise. A qualifying family is one that met the H106 count and placebo condition for both models; H107 is read per model within that family and is supported if the condition holds for at least one model, with both models reported. Pooled RMSE is expected to differ between groups simply because the worst third spends more time in hard situations, which is why the per-situation comparison matters.
- Order: score Set E once, record H105; then Set C once, record H106 and H107. No rule changes after seeing Set E.

## B. Datasets (exploratory, no verdict)

- Set C, the 5 studies with at least 39 patients (Loop, DCLP3, DCLP5, IOBP2, ReplaceBG): all 10 pairs, each model. Same unpaired rule as A (gap = study X minus study Y, run-averaged; seed range from per-run gaps; bootstrap within study). Placebo: 20 random equal-size splits of each of the 5 studies, median count.
- Per pair: number of seed-robust situations per family, signs, whether the usual measure differs. Labelled exploratory everywhere.
- Optional, if time allows: the same on Set E for AZT1D, HUPA-UCM and the 8 panel studies, also exploratory.

## C. The 2x2x2 table on 6-run models (descriptive)

For Set E and Set C: rows model (CNN-LSTM, temporal MLP) x group (worst, best, all); columns pooled RMSE, situation-balanced RMSE, abs(overall coverage - 80), CE, each as the 6-run mean with seed range (max minus min over runs) and 95% bootstrap interval. CSV and markdown, plus one compact figure (measure x model x group, usual vs stratified side by side, seed ranges as error bars). Situation set for the balanced RMSE and CE: situations with at least 30 test windows in that cell's patients (as brief 3's strata).

## D. Paper numbers file

`work/23_11/docs/paper_numbers.md`: one line per number the paper is likely to cite, H87 to H107 and the descriptive tables, each with its source file path and row, copied from saved result files only.

## Order and fallback

A (Set E, record; Set C, record), commit; B and C plus figures, commit; D and records, commit. If the total would exceed 4 hours, A and C first and B skipped.
