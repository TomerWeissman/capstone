# MetaboNet v1.2 vs the older copy: version drift check

2026-11-28. The old MetaboNet file (release and download link not recorded, used from 2026-09-14) is gone, so the comparison is against what was built from it: the 153-patient panel in `data/processed/metabonet_panel/` (built Oct 17 by `work/12_10/scripts/build_metabonet_panel.py`) and the cached OhioT1DM CNN-LSTM frames `data/processed/frames/ohiot1dm__ohiot1dm_cnn_lstm_v0.parquet`. The new file is MetaboNet release v1.2 (2026-10-06), `~/Downloads/metabonet_public.parquet`, 1,493,771,879 bytes.

**Verdict: no material drift.** Same patients, rows, timestamps and inputs in every source checked. The only data differences are floating-point rounding in interpolated CGM values (at most 5.7e-14 mg/dL) and one relabeled gender category in the panel metadata. Neither `data/processed/metabonet_panel/` nor the cached frames were overwritten.

Scripts: `work/23_11/scripts/build_metabonet_panel.py` (memory-safe copy of the 12_10 builder, run into a scratch dir), `work/23_11/scripts/metabonet_v12_drift.py` (the comparison). Per-patient tables: `metabonet_v12_drift_panel.csv`, `metabonet_v12_drift_ohio.csv`.

## Panel (8 sources, 20 per source, default settings)

Rebuilt from v1.2 into a scratch dir in 42 s, loading candidates 20 patients at a time; lowest available memory during the build was 6,108 MB. Rows are matched on (patient, timestamp).

| Source | Eligible in v1.2 | Patients old / new | Same ids | Rows old / new | Rows only in one | CGM rows differing | CGM max abs diff (mg/dL) | Other columns |
|---|---|---|---|---|---|---|---|---|
| Loop | 835 | 20 / 20 | yes | 256,198 / 256,198 | 0 | 35 (0.014%) | 5.7e-14 | identical |
| DCLP3 | 112 | 20 / 20 | yes | 255,373 / 255,373 | 0 | 16 (0.006%) | 2.8e-14 | identical |
| DCLP5 | 100 | 20 / 20 | yes | 256,049 / 256,049 | 0 | 25 (0.010%) | 2.8e-14 | identical |
| PEDAP | 63 | 20 / 20 | yes | 257,221 / 257,221 | 0 | 21 (0.008%) | 5.7e-14 | identical |
| Flair | 113 | 20 / 20 | yes | 248,347 / 248,347 | 0 | 47 (0.019%) | 5.7e-14 | identical |
| IOBP2 | 314 | 20 / 20 | yes | 255,754 / 255,754 | 0 | 36 (0.014%) | 5.7e-14 | identical |
| ReplaceBG | 208 | 20 / 20 | yes | 254,587 / 254,587 | 0 | 19 (0.007%) | 5.7e-14 | identical |
| BrisT1D | 18 | 13 / 13 | yes | 166,251 / 166,251 | 0 | 8 (0.005%) | 2.8e-14 | identical |

- Timestamps, basal, bolus, carbs and the empty AZT1D-only columns are exactly equal in every source. Column names and dtypes are the same.
- The CGM differences are one unit in the last place of non-integer (interpolated or averaged) values, relative size at most 2.2e-16. They come from floating-point arithmetic, not from the data.
- `metadata.csv`: same 153 patients, same MetaboNet ids, ages, modalities, CGM devices, 45-day coverage and basal flags. One difference: two BrisT1D patients (80002, 80017) have gender "Non Binary" in the old file and "Non-binary" in v1.2. No analysis uses gender.
- Code note: the panel was built on Oct 17 with the script version that loaded 2x PER_SOURCE candidates; the current script (and the copy) loads 3x. This does not change the default panel: the most candidates any source needed was within the first 40 (Flair, IOBP2 and ReplaceBG went into the second chunk of 20; no source needed a third), and the rebuild matched patient for patient.

## OhioT1DM (accessed through MetaboNet)

`metabonet.load_source("OhioT1DM")` on v1.2 gives 12 patients (540, 544, 552, 559, 563, 567, 570, 575, 584, 588, 591, 596), 166,532 rows after cleaning, the same 12 patients that have `ohiot1dm_cnn_lstm_v0` checkpoints. The CNN-LSTM validation and test frames were rebuilt in memory from those checkpoints on the v1.2 data and compared with the cached frames, matched on (patient, split, issue time).

| Check | Cached (old file) | Rebuilt (v1.2) | Differences |
|---|---|---|---|
| Patients | 12 | 12 | none |
| Windows (val + test) | 59,655 | 59,655 | 0 only in one |
| Target (actual) | | | 0 rows differ |
| Glucose now, carbs 2 h, bolus 2 h, situation cell | | | 0 rows differ |
| CNN-LSTM prediction | | | 41% of rows differ, max 9.2e-5 mg/dL |
| GARCH sigma | | | all rows differ, max 0.030 mg/dL |

Per patient (both splits): window counts are identical for all 12 patients; prediction max abs diff 3.1e-5 to 9.2e-5 mg/dL; sigma max abs diff 9.4e-5 to 0.030 mg/dL.

The tiny prediction and sigma differences are numerical, not data drift: rebuilding 4 BrisT1D panel patients' CNN-LSTM frames on the VPS from the panel file the cache was built from (so the data are certainly the same) shows the same pattern (prediction max diff 6.1e-5 mg/dL, sigma max diff 0.023 mg/dL, targets exact). The cached frames were made on the Mac; float32 inference and the GARCH optimizer give last-digit differences across machines and library versions.

So the OhioT1DM CNN-LSTM (cached frames, old file) and a temporal MLP trained on v1.2 see the same patients, windows, targets and inputs. Training the OhioT1DM temporal MLP went ahead.
