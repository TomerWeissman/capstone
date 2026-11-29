# Robustness note: per-patient seeds for the AZT1D and HUPA-UCM CNN-LSTM (H87 to H90)

This is a robustness check, not a re-verdict. The registered verdicts of H87 to H90 stay as they are.

## What changed

The AZT1D `cnn_lstm_v0` and HUPA-UCM `hupa_ucm_cnn_lstm_v0` models used seed 0 for every patient (the default of
`train_subject_model`). They were retrained with one seed per patient and otherwise exactly the v0 settings
(`train_subject_model`, architecture `cnn_lstm`, 30 epochs, batch size, learning rate and patience at their defaults,
plain MSE, `region_weights=None`, patients in sorted order as `run_with_checkpoints` does):

- seed = `zlib.crc32(f"{dataset}-{sid}-lstm".encode()) % 2**31`, with dataset `"azt1d"` or `"hupa_ucm"`
  (seed strings such as `"azt1d-1-lstm"` and `"hupa_ucm-27-lstm"`).
- run names `cnn_lstm_v0_pseed` (AZT1D, 25 patients) and `hupa_ucm_cnn_lstm_v0_pseed` (HUPA-UCM, 25 patients).
- 50 distinct seeds. A smoke test on AZT1D patient 1 run twice with the same seed gave identical weights and
  predictions; its weights differ from the seed-0 v0 model.
- Training took 459 s in total (374 s of it training, the rest loading data). Script:
  `work/23_11/scripts/train_cnn_lstm_pseed.py`; log `train_cnn_lstm_pseed.log`; summary `train_summary_cnn_lstm_pseed.csv`.
- The new frames have exactly the same validation and test windows as v0 (AZT1D 60,009 test windows, HUPA-UCM 61,702).

The 11-dataset 2x2x2 scoring was then rerun with only those two CNN-LSTM runs swapped
(`score_2x2x2.py --tag 11ds_pseed --out work/23_11/results/pseed --cnn-run azt1d=cnn_lstm_v0_pseed --cnn-run hupa_ucm=hupa_ucm_cnn_lstm_v0_pseed`).
Everything else is unchanged: the temporal MLP, the other 9 datasets, the patient groups, and the bootstrap and
noise-floor seeds. Before that, the unchanged command with `--tag 11ds` into a scratch folder reproduced all 7 saved
`*_11ds.csv` files and `verdict_inputs_11ds.md` byte for byte.

## Per-patient test RMSE, v0 (seed 0) vs pseed (mg/dL)

From `rmse_v0_vs_pseed.csv` (checkpoint test RMSE per patient, same test windows):

| dataset | patients | v0 mean | pseed mean | mean change | median change | mean abs. change | changed by more than 1 mg/dL | range of change |
|---|---|---|---|---|---|---|---|---|
| AZT1D | 25 | 31.54 | 31.74 | +0.19 | +0.27 | 0.74 | 5 (3 worse, 2 better) | -2.26 to +2.60 |
| HUPA-UCM | 25 | 40.47 | 41.29 | +0.83 | +0.14 | 3.28 | 17 (9 worse, 8 better) | -13.03 to +14.15 |

AZT1D models are fairly stable across seeds. HUPA-UCM models are not: the seed alone moves several patients by 5 to
14 mg/dL (patient 4 +14.15, patient 18 +9.02, patient 6 -13.03). Patient 27, which holds most HUPA-UCM rows, moved
only +0.14. So single-seed HUPA-UCM results per patient are noisy, and this is one more reason all of this is
preliminary.

## H87 to H90: registered 11ds numbers vs pseed numbers

Differences are temporal MLP minus CNN-LSTM (H87, H89), worst third minus best third (H88), or situation band minus
GARCH (H90); GARCH band unless stated; all 11 datasets combined; 95% patient-bootstrap percentile intervals.
Source: `work/23_11/results/verdict_inputs_11ds.md` and `work/23_11/results/pseed/verdict_inputs_11ds_pseed.md`.

### H87 (rule: in a group, |avg diff| < 1 pt or CI includes 0, while |per-situation diff| >= 2 pts with CI excluding 0)

| group | measure | registered 11ds | pseed |
|---|---|---|---|
| worst | avg distance | -0.31 (-1.16 to +0.64) | +0.08 (-0.41 to +0.68) |
| worst | per-situation distance | -0.13 (-0.54 to +0.48) | +0.01 (-0.45 to +0.44) |
| best | avg distance | -0.87 (-2.01 to +0.37) | -1.04 (-2.39 to +0.40) |
| best | per-situation distance | -0.12 (-0.99 to +0.37) | -0.10 (-0.94 to +0.48) |
| | draft verdict | not supported | not supported |

No change. The per-situation difference stays far below 2 points in both groups.

### H88 (rule, per model: per-situation worst - best >= +2 pts, CI excluding 0, while |avg gap| < 1 pt)

| model | measure | registered 11ds | pseed |
|---|---|---|---|
| CNN-LSTM | per-situation gap | -0.31 (-1.58 to +0.70) | -0.43 (-1.69 to +0.79) |
| CNN-LSTM | avg distance gap | +0.20 (-1.44 to +1.92) | -0.36 (-2.29 to +1.86) |
| temporal MLP | per-situation gap | -0.32 (-1.32 to +0.97) | -0.32 (-1.32 to +0.97) (unchanged model) |
| temporal MLP | avg distance gap | +0.76 (-0.62 to +2.22) | +0.76 (-0.62 to +2.22) |
| | draft verdict | not supported | not supported |

No change.

### H89 (rule: in a group, RMSE and per-situation distance rank the models in opposite orders, both CIs excluding 0; inconclusive if the intervals include 0)

| group | measure | registered 11ds | pseed |
|---|---|---|---|
| worst | RMSE (mg/dL) | +0.70 (+0.13 to +1.38) | +0.66 (+0.07 to +1.39) |
| worst | per-situation distance | -0.13 (-0.54 to +0.48) | +0.01 (-0.45 to +0.44) |
| best | RMSE (mg/dL) | +0.29 (-0.04 to +0.61) | +0.27 (-0.04 to +0.56) |
| best | per-situation distance | -0.12 (-0.99 to +0.37) | -0.10 (-0.94 to +0.48) |
| | draft verdict | inconclusive | inconclusive |

No change in the verdict. One detail moves: in the worst third the point estimates no longer have opposite signs
(per-situation +0.01 instead of -0.13), so the "opposite order" there is gone; the best third still has opposite
signs, with both intervals including 0. In the basic-interval check, the worst-third RMSE interval now includes 0
(-0.07 to +1.24; it was +0.02 to +1.27). Neither affects the verdict, which needs both intervals to exclude 0.

### H90 (rule: situation band below GARCH for both models in both groups, and in at least 7 of the 8 held-out studies for the temporal MLP)

| model | group | registered 11ds | pseed |
|---|---|---|---|
| CNN-LSTM | worst | -0.45 (-1.86 to +1.11) | -0.49 (-2.04 to +1.06) |
| CNN-LSTM | best | -2.88 (-4.18 to -1.46) | -2.73 (-3.91 to -1.49) |
| temporal MLP | worst | -0.21 (-1.73 to +1.13) | -0.21 (-1.73 to +1.13) (unchanged model) |
| temporal MLP | best | -2.90 (-4.00 to -1.46) | -2.90 (-4.00 to -1.46) |
| held-out studies below GARCH, temporal MLP | | 8 of 8 | 8 of 8 (panel studies untouched) |
| | draft verdict | supported (weak) | supported (weak) |

No change. All four estimates stay below 0, and the worst-third intervals still include 0, so the fragility noted in
the register is the same. The per-study count is identical because the 8 panel studies were not retrained.

## Per-dataset view (where the swap acts)

Only the AZT1D and HUPA-UCM rows move. MLP minus CNN-LSTM, GARCH band (registered 11ds -> pseed):

- AZT1D worst: avg distance +2.34 -> +1.68, per-situation +1.10 -> +1.49, RMSE +0.14 -> +0.56.
- AZT1D best: avg distance -1.09 -> -0.14, per-situation -0.83 -> -0.03, RMSE +0.18 -> +0.02.
- HUPA-UCM worst: avg distance +7.10 -> +0.85, per-situation +3.75 -> +1.28, RMSE +6.72 -> +5.54.
- HUPA-UCM best: avg distance -2.88 -> -4.16, per-situation +0.58 -> +0.53, RMSE +0.58 -> +0.51.

HUPA-UCM's worst-third model gap shrinks a lot with the new seeds, again showing how seed-sensitive the small HUPA-UCM
groups are. The combined cells barely move, because HUPA-UCM and AZT1D are 2 of 11 datasets and the bootstrap keeps
the dataset mix fixed.

## Bottom line

Under the same rules, none of the four draft verdicts changes with per-patient seeds: H87 not supported, H88 not
supported, H89 inconclusive, H90 supported (weak). Single training seed per patient, so this is still preliminary.

## Files (all in `work/23_11/results/pseed/`)

- `train_cnn_lstm_pseed.log`, `train_summary_cnn_lstm_pseed.csv`, `train.nohup`: the 50-patient training run.
- `train_cnn_lstm_pseed_smoke*.log`, `train_summary_cnn_lstm_pseed_smoke*.csv`, `smoke*.nohup`: the two smoke runs
  (scratch checkpoints `cnn_lstm_v0_pseed_smoke`, `_smoke2` deleted after the check).
- `rmse_v0_vs_pseed.csv`: per-patient test and validation RMSE, v0 vs pseed, with seeds.
- `frames.log`: frame build and window check for both runs.
- `*_2x2x2_11ds_pseed.csv`, `verdict_inputs_11ds_pseed.md`, `score_2x2x2_11ds_pseed.log`, `score_11ds_pseed.nohup`:
  the rescoring with the pseed CNN-LSTM.
