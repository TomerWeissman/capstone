# Datasets

Every dataset this project has imported, with where it came from and where it lives.

- `datasets/<name>` links to the data on disk. These are symlinks, so the files stay where the loaders expect them.
- `sources.csv` has the same catalog in machine-readable form.
- Raw data is not in git. It is gitignored because the dataset files are large and not ours to redistribute.

| Name | What it is | Local location | Source | Imported |
|---|---|---|---|---|
| [azt1d](azt1d) | AZT1D: 25 patients, real-world CGM and insulin records | `data/raw/CGM Records/` | [doi:10.17632/gk9m674wcx.1](https://doi.org/10.17632/gk9m674wcx.1) (Mendeley Data, CC BY 4.0) | 2026-09-13 |
| [hupa_ucm](hupa_ucm) | HUPA-UCM Diabetes Dataset: 25 patients, CGM with insulin, carbs, and heart rate | `data/hupa_ucm/HUPA-UCM Diabetes Dataset/` | [data.mendeley.com/datasets/3hbcscwz44/1](https://data.mendeley.com/datasets/3hbcscwz44/1) | 2026-09-28 |
| [metabonet](metabonet) | MetaboNet release v1.2 (2026-10-06): 15 public T1D datasets in one parquet file, including OhioT1DM | `~/Downloads/metabonet_public.parquet` (1,493,771,879 bytes, outside the repo, not redistributed) | [metabo-net.org](https://metabo-net.org/), linked from [arXiv:2601.11505](https://arxiv.org/abs/2601.11505) Section 4 "How to Access MetaboNet". Sign-in and click-through Terms of Use required (see below). | 2026-11-28 (downloaded by Tomer after sign-in; first copy 2026-09-14) |

MetaboNet terms and version:
- Source: https://metabo-net.org/ (the paper, arXiv:2601.11505, Section 4 "How to Access MetaboNet", points there). The file is "Full Dataset" (`metabonet_public.parquet`) under "Consolidated Downloads", available after signing in.
- Release v1.2 (2026-10-06), downloaded by Tomer on 2026-11-28 after signing in and accepting the Terms of Use; checksum verified on his Mac.
- Binding terms: the site's click-through Terms of Use. Non-commercial research and educational use only, no warranty, users indemnify Replica Health and JAEB, colleagues must accept the same terms before anything is shared with them, New York law.
- Per-source licenses as listed on the site: several are CC BY 4.0; SIESTA is CC BY-NC-SA 2.5 AR. There is no single license for the combined file.
- Not redistributed. The file stays outside the repo in `~/Downloads`; never copy, stage, or commit it.
- The earlier copy (used from 2026-09-14; release and link not recorded) went missing. Drift between it and v1.2, checked against the files built from it: `work/23_11/results/metabonet_v12_drift.md`.
- `datasets/metabonet` is an absolute symlink to `/Users/tomerweissman/Downloads/metabonet_public.parquet`, the path on Tomer's Mac. On the VPS copy of the repo it dangles (the file is at `/home/username/Downloads/`); the loader uses `~/Downloads/metabonet_public.parquet` and does not need the symlink.

Derived from MetaboNet (not a new import):
- **MetaboNet panel** (`data/processed/metabonet_panel/`, regenerable, not in git): 153 patients from Loop, DCLP3, DCLP5, PEDAP, Flair, IOBP2, ReplaceBG, BrisT1D (20 per study; BrisT1D 13), the best 45-day CGM stretch per patient. Built Oct 17, 2026 by `work/12_10/scripts/build_metabonet_panel.py`. MetaboNet's public subset is for non-commercial research; JAEB-hosted studies follow JAEB terms of use, others CC BY 4.0 (MetaboNet-Bench, arXiv:2606.18640).

Not on disk:
- **OhioT1DM**: accessed only through MetaboNet (v1.2 since 2026-11-28, `source_file = OhioT1DM`, 12 patients), under the MetaboNet Terms of Use and the OhioT1DM license listed on metabo-net.org. A direct access request to the dataset owners was sent about Sep 8, and a reply was received (date and terms not recorded here). The data used is still the MetaboNet v1.2 copy.
- **ML-Glucose** ([arXiv:2507.14077](https://arxiv.org/html/2507.14077v1)): considered on Sep 10 and never imported.

## How to add a dataset

1. Put the files under `data/<name>/` (raw files are gitignored).
2. Add a row to this table and to `sources.csv`. Record the source URL, the license, the date imported, and the loader in `src/azt1d/`.
3. Add a symlink in `datasets/`: `ln -s "../data/<name>" datasets/<name>`.
4. Note the import in the week's README and in `work/WORK_LOG.md`.

Where things are: `datasets/` is the catalog and the entry points. `data/` holds the files the loaders read, plus processed outputs and checkpoints.
