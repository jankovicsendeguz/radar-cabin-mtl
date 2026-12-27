#!/usr/bin/env python3
"""Az eredeti V11 és a clean occupancy modell felvételszintű, páros összehasonlítása."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import occupancy_data as data

KEYS = ("macro_auc", "macro_balanced_accuracy", "exact_seat_match", "count_mae")


def read_predictions(path):
    with Path(path).open() as f:
        rows = list(csv.DictReader(f))
    if not rows or len({r["Recording_ID"] for r in rows}) != len(rows):
        raise ValueError("Nonempty one-row-per-recording OOF file required")
    for r in rows:
        for s in data.SEATS:
            typ = r[f"Type_{s}"]
            if typ not in data.OCCUPANTS or int(r[f"OccTrue_{s}"]) != int(typ != "empty"):
                raise ValueError("Physical occupancy label mismatch")
            p = float(r[f"OccProb_{s}"])
            if not np.isfinite(p) or not 0 <= p <= 1:
                raise ValueError("Invalid probability")
    return rows


def arrays(rows):
    return (
        np.array([[float(r[f"OccProb_{s}"]) for s in data.SEATS] for r in rows]),
        np.array([[int(r[f"OccTrue_{s}"]) for s in data.SEATS] for r in rows]),
    )


def summarize(rows):
    p, y = arrays(rows)
    fold_metrics = {
        str(k): data.evaluate_metrics(*arrays([r for r in rows if str(r["fold"]) == str(k)]), 0.5)
        for k in sorted({r["fold"] for r in rows})
    }
    return {
        "pooled_oof": data.evaluate_metrics(p, y, 0.5),
        "fold_metrics": fold_metrics,
        "fold_mean": {key: data.average_defined([m[key] for m in fold_metrics.values()]) for key in KEYS},
    }


def compare(old_path, clean_path, output):
    old = read_predictions(old_path)
    new = read_predictions(clean_path)
    byid = {r["Recording_ID"]: r for r in old}
    if set(byid) != {r["Recording_ID"] for r in new}:
        raise ValueError("Recording sets differ: comparison refused")
    paired_old = [byid[r["Recording_ID"]] for r in new]
    for a, b in zip(paired_old, new):
        for key in ["fold"] + [f"{x}_{s}" for x in ("OccTrue", "Type") for s in data.SEATS]:
            if str(a[key]) != str(b[key]):
                raise ValueError(f"Label/fold mismatch: {b['Recording_ID']}/{key}")
    a, b = summarize(paired_old), summarize(new)
    op, y = arrays(paired_old)
    np_, _ = arrays(new)
    old_good = (op >= 0.5) == y
    new_good = (np_ >= 0.5) == y
    result = {
        "comparison": "original minus task-specific branches vs scratch clean",
        "unit": "recording",
        "threshold": 0.5,
        "exploratory_reused_development_folds": True,
        "original": a,
        "clean": b,
        "delta_clean_minus_original": {
            level: {
                key: b[level][key] - a[level][key]
                if a[level][key] is not None and b[level][key] is not None
                else None
                for key in KEYS
            }
            for level in ("pooled_oof", "fold_mean")
        },
        "exact_improved_recordings": int((~old_good.all(1) & new_good.all(1)).sum()),
        "exact_worsened_recordings": int((old_good.all(1) & ~new_good.all(1)).sum()),
        "decision_fixes": int((~old_good & new_good).sum()),
        "decision_regressions": int((old_good & ~new_good).sum()),
    }
    data.save_json(output, result)
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--original", required=True)
    p.add_argument("--clean", required=True)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    out = Path(a.out)
    if out.exists():
        raise FileExistsError(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    result = compare(a.original, a.clean, out)
    print(json.dumps(result["delta_clean_minus_original"], indent=2))
