"""A metrikák újraszámolása mentett predikciókból."""

import argparse
from pathlib import Path

import common
from compare_results import read_rows
from evaluation import summarize


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--predictions", required=True)
    p.add_argument("--mode", required=True, choices=["occupancy_only", "living_only", "multitask"])
    p.add_argument("--out", required=True)
    a = p.parse_args()
    out = Path(a.out)
    if out.exists():
        raise FileExistsError(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    common.save_json(out, summarize(read_rows(a.predictions), a.mode))


if __name__ == "__main__":
    main()
