#!/usr/bin/env python3
"""A living metrikák újraszámolása mentett predikciókból."""

import argparse
import json
from pathlib import Path

import common
from metrics import compare_reference, read_predictions, summarize


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--predictions", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--reference")
    a = p.parse_args()
    out = Path(a.out)
    if out.exists():
        raise FileExistsError(out)
    out.mkdir(parents=True)
    rows = read_predictions(a.predictions)
    summary = summarize(rows)
    common.save_json(out / "cv_summary.json", summary)
    common.save_csv(
        out / "seat_metrics.csv", [{"seat": s, **m} for s, m in summary["pooled_oof"]["per_seat"].items()]
    )
    if a.reference:
        common.save_json(out / "comparison_with_v11.json", compare_reference(a.reference, rows))
    print(json.dumps({k: summary[k] for k in ("pooled_oof", "fold_mean")}, indent=2))


if __name__ == "__main__":
    main()
