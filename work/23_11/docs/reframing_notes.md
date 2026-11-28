# Paper reframing notes (week 23_11)

Notes only. Nothing in `capstone/paper/` was changed. Every number here comes from [../results/verdict_inputs_11ds.md](../results/verdict_inputs_11ds.md) (main run, 11 datasets, 215 patients), [../results/verdict_inputs_10ds.md](../results/verdict_inputs_10ds.md) (sensitivity run without OhioT1DM) or [../results/cells_2x2x2_11ds.csv](../results/cells_2x2x2_11ds.csv) and [../results/diffs_2x2x2_11ds.csv](../results/diffs_2x2x2_11ds.csv). One training seed per patient, so all of it is preliminary.

## Why reframe

Prof. Watson's midterm feedback: the contribution is a way to evaluate forecasts (is the band honest in each situation, not only on average), and that idea applies to any forecaster. The current paper (title "Honest on Average, Not in Every Situation: Situation-Aware Prediction Intervals for 60-Minute CGM Glucose Forecasts") is framed around a new band. The proposal is to put the evaluation method first and treat the situation-aware band as one thing the method lets you check.

## What the 2x2x2 experiment does and does not show

Be honest about this in the paper.

- **Did not show (H87, H88 not supported):** the per-situation measure did not separate the two forecasters, nor the worst- and best-controlled patients, in cases where the average measure could not. Model differences in per-situation distance were -0.13 (95% CI -0.54 to +0.48) and -0.12 (-0.99 to +0.37) points; group gaps were -0.31 (-1.58 to +0.70) and -0.32 (-1.32 to +0.97). None came near the 2-point threshold. Point accuracy and band honesty pointed in opposite directions (the MLP is 0.70 mg/dL worse in RMSE, CI +0.13 to +1.38, in the worst third, and slightly more even), but the per-situation difference is within noise (H89 inconclusive).
- **Does show:** a large per-situation unevenness that the average hides, the same for both forecasters and both groups. With the GARCH band the average distance from 80% is 0.4 to 1.5 points in every cell, while the per-situation distance is 5.9 to 6.3 points. The observed unevenness (dispersion around the band's own coverage, 5.7 to 6.2 points) is about 5 to 6 times its noise floor (0.97 to 1.12 points, situation labels shifted within patient). Because it does not depend on the forecaster, it is a property of the band rule, which is what an evaluation method should be able to find.
- **Situation-aware band (H90, supported by the letter of the rule, fragile):** lower per-situation distance than GARCH in 8 of 8 held-out studies for both forecasters, and in the best-controlled third by about 2.9 points (-2.88, CI -4.18 to -1.46, CNN-LSTM; -2.90, -4.00 to -1.46, MLP). In the worst-controlled third the gain is not shown: -0.45 (-1.86 to +1.11) and -0.21 (-1.73 to +1.13) on 11 datasets, +0.17 and +0.30 on 10 datasets. The sign there is decided by OhioT1DM (4 patients per group).
- **Pooling hides group offsets.** The situation band is calibrated on all of a dataset's patients, so it under-covers the worst third (75.8% CNN-LSTM, 75.9% MLP) and over-covers the best (82.5%, 82.6%). Pooled over all patients those offsets cancel: per-situation distance 1.08 (CNN-LSTM) and 1.20 (MLP) on all patients, against 5.56 and 5.67 in the worst third and 3.44 and 3.30 in the best. On all patients the situation band's unevenness (1.04, 1.06) is at or below its noise floor (1.35, 1.42). The same effect is much smaller for GARCH (5.73 pooled vs 6.01 and 6.32 by group). This is a point in favour of stratifying: a pooled check made the situation band look nearly perfect, and stratifying by patient group shows where it is not.
- **Exploratory, not pre-registered:** with the situation band, the worst third is more uneven per situation than the best (worst minus best +2.12, CI +0.28 to +3.93, CNN-LSTM; +2.37, +0.45 to +4.04, MLP). This is the kind of group separation H88 looked for, but it appears with the situation band, not the GARCH band H88 named. It should be stated as an observation to test, not as a result.

## Proposed title

**Honest on Average, Uneven by Situation: A Situation-Stratified Evaluation of Probabilistic Forecasts, with Glucose Forecasting as a Case Study**

## Proposed abstract (5 sentences)

Probabilistic forecasts are usually judged by their average coverage, and an average can hide a band that is too narrow in some situations and too wide in others. We propose a situation-stratified evaluation that groups test forecasts by situations known at forecast time, measures each situation's distance from the nominal coverage, and compares the observed unevenness with a noise floor obtained by shifting the situation labels in time within each patient. In 60-minute glucose forecasts for 215 people with type 1 diabetes from 11 public datasets, a standard 80% GARCH band was within 0.4 to 1.5 percentage points of 80% on average but 5.9 to 6.3 points from it per situation, about five to six times the noise floor, for two different forecasters and for both the worst- and best-controlled thirds of patients. The stratified measure did not separate the two forecasters or the two patient groups, which points to the band rule rather than the forecaster as the source of the unevenness. A situation-aware band reduced per-situation miscalibration for both forecasters in all eight held-out datasets and by about 3 points in the best-controlled patients, but not clearly in the worst-controlled patients, where a band calibrated on all patients under-covered; these results use one training seed per patient and are preliminary.

## Where each result goes

Mapped onto the current paper's sections (`capstone/paper/body.tex`, read only).

| Paper section | What changes | Results from this experiment |
|---|---|---|
| Title, Abstract | Lead with the evaluation method; the band becomes the worked example | Title and abstract above |
| 1 Introduction | State the contribution as the evaluation method (stratify by situation, compare with a noise floor), applicable to any forecaster and any band. Glucose is the case study | The headline contrast: average 0.4 to 1.5 vs per-situation 5.9 to 6.3 points |
| 2 Related Work | Add conditional and group-wise calibration of prediction intervals (Mondrian conformal, conditional coverage), so the method is placed against them | none |
| 3 Data (3.1 Development, 3.2 Held-Out) | Add the patient grouping: time in range 70 to 180 mg/dL on each patient's training portion, thirds within each dataset | Patients table from the verdict inputs (215 patients; median time in range 59.2% worst, 80.6% best) |
| 3.4 Caveats | Add: one training seed per patient; model A's AZT1D and HUPA-UCM CNN-LSTMs used seed 0 for every patient; HUPA-UCM cells are close to one-patient results; combined cells weigh datasets by test windows | Window shares and HUPA-UCM patient 27 note from the verdict inputs |
| 4.1 Forecaster | Two forecasters: the CNN-LSTM (4,265 parameters) and a temporal MLP of the same size (4,274), same inputs and training | `temporal_mlp_train_summary.csv` |
| 4.4 Measuring Consistency | Becomes the core of the paper. Add: the average coverage distance as the usual measure; the noise floor (`dispersion_null_shift`, label shifts within patient) and why it is compared with dispersion, not with the distance from 80%; patient-level cluster bootstrap; stratifying by patient group as well as situation | Method only |
| 5 Results, new first subsection: "The average hides per-situation unevenness, for any forecaster" | The robust finding | `fig_2x2x2_cells_11ds.png` (top row) and `fig_2x2x2_noise_floor_11ds.png`; GARCH per-situation 5.9 to 6.3 vs average 0.4 to 1.5; dispersion 5.7 to 6.2 vs floor 0.97 to 1.12 |
| 5 Results, new subsection: "What the measure does not separate" | Report H87, H88 and H89 as pre-registered tests that did not show the hoped-for separation | `fig_2x2x2_disagree_11ds.png`; the H87, H88, H89 numbers above |
| 5.1 Coverage by Situation | Keep, but add per-group results: the situation band's pooled coverage range comes partly from group offsets cancelling | Situation band pooled 1.08 / 1.20 vs worst 5.56 / 5.67 and best 3.44 / 3.30; coverage 75.8% worst, 82.5% best |
| 5.2 External Validation | Extend from one forecaster to two: 8 of 8 studies for both | `fig_2x2x2_per_dataset_11ds.png` (right panel); per-study table from the verdict inputs |
| 6 Discussion | The evaluation finds a band-rule problem the average misses; the situation band fixes it in well-controlled patients and per study but not in the worst-controlled third; a band calibrated on all patients under-covers patients with poor control, which suggests calibrating by situation and patient group. Limits: one seed, model A's shared seed, the worst-third H90 result depending on OhioT1DM | The exploratory worst-vs-best result with the situation band (+2.12, +2.37) as a hypothesis for future work |
| Appendix (new) | Sensitivity checks | 10-dataset run (H90 not supported there), pooled thirds, leave-one-dataset-out, basic bootstrap intervals; per-dataset tables from the verdict inputs |

## Things to settle before writing

- Wait for the panel60 replication (H91 to H94). If it does not reproduce the H90 result, the abstract's last sentence should say only "in well-controlled patients and per dataset".
- The worst-third width saving of the situation band (about 19 mg/dL narrower than GARCH) comes with under-coverage, so it should not be reported as a gain without a matched-coverage comparison.
- Decide whether to retrain model A on AZT1D and HUPA-UCM with per-patient seeds before the two-forecaster comparison goes into the paper.
