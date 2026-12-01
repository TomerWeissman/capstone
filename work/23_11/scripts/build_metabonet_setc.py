"""Build Set C of the multi-seed study (brief 3, plan work/23_11/docs/multiseed_plan.md): fresh MetaboNet v1.2 patients.

Copied from work/23_11/scripts/build_metabonet_panel.py (the script panel60 was built with) on 2026-11-30 and adapted.
Unchanged: the eligibility query (at least 45 days of CGM readings), the per-study random order
(eligible ids sorted, then np.random.default_rng(100 + study index).permutation), the best 45-day stretch, the
90% coverage rule, interpolation of gaps up to 30 minutes, cleaning, basal fill, the parquet and metadata layout,
chunked loading (--chunk patients at a time, only the needed columns) and the memory stop (--min-avail-mb).
What changed:
  - the 7 panel studies only (no BrisT1D), up to PER_SOURCE (default 40) new patients per study
  - candidates continue in the same order right after the last position panel60 kept in each study (the
    panel60 positions are read from data/processed/metabonet_panel60/metadata.csv); the old cap
    order[:PER_SOURCE * 3] is dropped, so every remaining eligible patient may be tried
  - before anything is built, the eligible count per study must equal what panel60 saw (PANEL60_ELIGIBLE, from
    work/23_11/results/panel60/build_panel60.log), and every panel60 id must map back to its MetaboNet id;
    otherwise the order would differ and the script stops
  - patient ids: 1_000_000 + (study index + 1) * 10000 + position in the sorted eligible list. Panel and panel60
    ids are below 100_000, so they cannot collide. Zero overlap with metabonet_panel and metabonet_panel60
    (by subject_id and by MetaboNet id within study) is asserted before writing.
  - no training option (the multi-seed trainer trains Set C)
  - per-study counts (eligible, panel60 last position, eligible remaining, tried, passed) go to --counts

Run:    nice -n 10 python work/23_11/scripts/build_metabonet_setc.py [PER_SOURCE]
Writes: data/processed/metabonet_setc/<source>.parquet, data/processed/metabonet_setc/metadata.csv,
        work/23_11/results/multiseed/setc_counts.csv
"""
from __future__ import annotations

import argparse
import gc
import sys
import time
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

ROOT = next(p for p in Path(__file__).resolve().parents if (p / "pyproject.toml").exists())
WEEK = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from azt1d import cleaning, metabonet, reference as ref  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("per_source", nargs="?", type=int, default=40, help="new patients per study")
ap.add_argument("--out", type=Path, default=ROOT / "data" / "processed" / "metabonet_setc")
ap.add_argument("--counts", type=Path, default=WEEK / "results" / "multiseed" / "setc_counts.csv")
ap.add_argument("--parquet", type=Path, default=metabonet.DEFAULT_METABONET_PATH)
ap.add_argument("--chunk", type=int, default=20, help="candidate patients loaded at once")
ap.add_argument("--min-avail-mb", type=int, default=1000, help="stop cleanly below this available memory")
ARGS = ap.parse_args()

# Index in this list is the study index of build_metabonet_panel.py (seed 100 + index, id prefix index + 1).
PANEL_SOURCES = ["Loop", "DCLP3", "DCLP5", "PEDAP", "Flair", "IOBP2", "ReplaceBG", "BrisT1D"]
SOURCES = PANEL_SOURCES[:7]  # Set C: the 7 panel studies, no BrisT1D
PANEL60_ELIGIBLE = {"Loop": 835, "DCLP3": 112, "DCLP5": 100, "PEDAP": 63, "Flair": 113, "IOBP2": 314,
                    "ReplaceBG": 208}  # work/23_11/results/panel60/build_panel60.log
ID_BASE = 1_000_000
PER_SOURCE = ARGS.per_source
DAYS, MIN_COVER, MAX_GAP = 45, 0.90, 6
STEPS = DAYS * 288
OUT = ARGS.out
PARQUET = str(ARGS.parquet)
PANEL_META = ROOT / "data" / "processed" / "metabonet_panel" / "metadata.csv"
PANEL60_META = ROOT / "data" / "processed" / "metabonet_panel60" / "metadata.csv"


def avail_mb() -> int:
    """The 'available' column of free -m."""
    for line in open("/proc/meminfo"):
        if line.startswith("MemAvailable:"):
            return int(line.split()[1]) // 1024
    raise RuntimeError("MemAvailable not found in /proc/meminfo")


def check_memory(where: str, t0: float) -> None:
    mb = avail_mb()
    print(f"    [mem] {where}: available {mb} MB ({time.time() - t0:.0f}s)", flush=True)
    if mb < ARGS.min_avail_mb:
        print(f"STOP: available memory {mb} MB < {ARGS.min_avail_mb} MB at {where}. "
              "Studies finished so far are written; this study is not.", flush=True)
        sys.exit(3)


def eligible(source):
    q = f"""select id, count(CGM) n, any_value(age) age, any_value(gender) gender,
                   any_value(insulin_delivery_modality) modality, any_value(cgm_device) cgm_device
            from read_parquet('{PARQUET}') where source_file = '{source}' group by id having count(CGM) >= {STEPS}"""
    return duckdb.sql(q).df().sort_values("id").reset_index(drop=True)


def best_segment(d):
    """d: one patient's raw MetaboNet rows on the 5-minute grid. Returns the best 45-day stretch."""
    d = d.set_index(ref.EVENT_DATETIME).sort_index()
    d = d[~d.index.duplicated()]
    grid = pd.date_range(d.index[0].floor("5min"), d.index[-1].ceil("5min"), freq="5min")
    d = d.reindex(grid, method="nearest", tolerance=pd.Timedelta("2min"))
    have = d[ref.CGM].notna().to_numpy().astype(float)
    if len(have) < STEPS:
        return None, 0.0
    run = np.convolve(have, np.ones(STEPS), "valid")
    start = int(np.argmax(run))
    cover = run[start] / STEPS
    seg = d.iloc[start:start + STEPS].copy()
    seg[ref.CGM] = seg[ref.CGM].interpolate(limit=MAX_GAP, limit_area="inside")
    seg = seg.rename_axis(ref.EVENT_DATETIME).reset_index()
    return seg, cover


def main():
    t0 = time.time()
    print(f"parquet {PARQUET}; out {OUT}; per_source {PER_SOURCE}; chunk {ARGS.chunk}", flush=True)
    check_memory("start", t0)
    old = pd.concat([pd.read_csv(PANEL_META), pd.read_csv(PANEL60_META)], ignore_index=True)
    old_ids = set(old.subject_id.astype(int))
    old_mb = {(s, str(i)) for s, i in zip(old.source, old.metabonet_id)}
    p60 = pd.read_csv(PANEL60_META)

    # 1. Eligibility and order, checked against panel60 before anything is built.
    plans = {}
    for source in SOURCES:
        si = PANEL_SOURCES.index(source)
        el = eligible(source)
        if len(el) != PANEL60_ELIGIBLE[source]:
            sys.exit(f"STOP: {source} has {len(el)} eligible, panel60 saw {PANEL60_ELIGIBLE[source]}; order would differ")
        order = np.random.default_rng(100 + si).permutation(len(el))
        pos_of = {int(k): p for p, k in enumerate(order)}
        mine = p60[p60.source == source]
        ks = mine.subject_id.astype(int) - (si + 1) * 10000
        assert (ks >= 0).all() and (ks < len(el)).all(), f"{source}: panel60 ids outside the eligible list"
        assert (el.id.astype(str).to_numpy()[ks.to_numpy()] == mine.metabonet_id.astype(str).to_numpy()).all(), \
            f"{source}: panel60 ids do not map to their MetaboNet ids; order differs"
        last = max(pos_of[int(k)] for k in ks)
        plans[source] = (si, el, order[last + 1:], last)
        print(f"{source}: {len(el)} eligible (panel60 saw {PANEL60_ELIGIBLE[source]}), panel60 kept {len(mine)}, "
              f"last panel60 position {last}, {len(order) - last - 1} remaining", flush=True)
    check_memory("eligibility done", t0)

    # 2. Build.
    OUT.mkdir(parents=True, exist_ok=True)
    ARGS.counts.parent.mkdir(parents=True, exist_ok=True)
    meta_rows, counts = [], []
    for source, (si, el, candidates, last) in plans.items():
        parts, kept, tried, source_meta = [], 0, 0, []
        for c0 in range(0, len(candidates), ARGS.chunk):
            if kept == PER_SOURCE:
                break
            chunk = candidates[c0:c0 + ARGS.chunk]
            check_memory(f"{source} chunk {c0 // ARGS.chunk} before load", t0)
            raw = metabonet.load_source(source, path=Path(PARQUET),
                                        subject_ids=[str(i) for i in el.id[chunk]], clean=False)
            raw["subject_id"] = raw.subject_id.astype(str)
            check_memory(f"{source} chunk {c0 // ARGS.chunk} loaded {len(chunk)} patients, {len(raw)} rows", t0)
            for k in chunk:
                if kept == PER_SOURCE:
                    break
                row = el.iloc[k]
                assert (source, str(row.id)) not in old_mb, f"{source} {row.id} is already in panel/panel60"
                tried += 1
                seg, cover = best_segment(raw[raw.subject_id == str(row.id)].drop(columns="subject_id"))
                if seg is None or cover < MIN_COVER:
                    continue
                sid = ID_BASE + (si + 1) * 10000 + int(k)
                seg.insert(0, "subject_id", sid)
                parts.append(seg)
                kept += 1
                source_meta.append({"subject_id": sid, "source": source, "metabonet_id": row.id, "age": row.age,
                                    "gender": row.gender, "modality": row.modality, "cgm_device": row.cgm_device,
                                    "cgm_coverage_45d": round(cover, 3)})
            del raw
            gc.collect()
        counts.append({"source": source, "eligible": len(el), "panel60_last_position": last,
                       "eligible_remaining": len(candidates), "tried": tried, "passed": kept})
        pd.DataFrame(counts).to_csv(ARGS.counts, index=False)
        if not parts:
            print(f"{source}: 0 patients from {len(candidates)} remaining eligible", flush=True)
            continue
        new_ids = {m["subject_id"] for m in source_meta}
        assert not new_ids & old_ids, f"{source}: id collision with panel/panel60"
        df = cleaning.clean_canonical_frame(pd.concat(parts, ignore_index=True)[["subject_id", *ref.CANONICAL_COLUMNS]])
        del parts
        gc.collect()
        no_basal = df.groupby("subject_id")[ref.BASAL].apply(lambda b: b.isna().all())
        for m in source_meta:
            m["basal_recorded"] = not bool(no_basal.get(m["subject_id"], False))
        meta_rows.extend(source_meta)
        df[ref.BASAL] = df[ref.BASAL].fillna(0.0)  # some patients (e.g. PEDAP) have no basal recorded at all
        df.to_parquet(OUT / f"{source}.parquet", index=False)
        pd.DataFrame(meta_rows).to_csv(OUT / "metadata.csv", index=False)
        print(f"{source}: {kept} patients passed of {tried} tried, {len(candidates)} remaining eligible "
              f"({time.time() - t0:.0f}s)", flush=True)
        del df
        gc.collect()

    M = pd.DataFrame(meta_rows)
    assert not set(M.subject_id.astype(int)) & old_ids
    assert not {(s, str(i)) for s, i in zip(M.source, M.metabonet_id)} & old_mb
    assert M.subject_id.is_unique
    print(f"Set C: {len(M)} patients; zero overlap with metabonet_panel and metabonet_panel60", flush=True)
    print(pd.DataFrame(counts).to_string(index=False), flush=True)
    print(f"runtime {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
