#!/usr/bin/env python3
"""Páros bootstrap a macro ROC-AUC különbségekre (a dolgozat 9.6. alfejezete).

Az összevont OOF felvételszintű predikciókból dolgozik, tanítás nélkül. Kétféle
újramintavétel: felvételenként és mérési családonként.
"""

import argparse
import csv
import math
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
SEATS = ("D", "FP", "RL", "RC", "RR")
PREFIX = {"occupancy": "Occ", "living": "Live"}
OOF = "all_folds_test_predictions_recording.csv"

# (elnevezés, feladat, viszonyítási futás, vizsgált futás)
COMPARISONS = [
    ("MTL - occupancy-only kontroll", "occupancy", "multitask/occupancy_only", "multitask/multitask"),
    ("MTL - living-only kontroll", "living", "multitask/living_only", "multitask/multitask"),
    ("MTL - clean occupancy", "occupancy", "occupancy", "multitask/multitask"),
    ("occupancy-only kontroll - clean occupancy", "occupancy", "occupancy", "multitask/occupancy_only"),
]


def load(run, task, results):
    with (results / run / OOF).open(newline="", encoding="utf-8") as f:
        rows = {r["Recording_ID"]: r for r in csv.DictReader(f)}
    ids = sorted(rows)
    p = np.array([[float(rows[r][f"{PREFIX[task]}Prob_{s}"]) for s in SEATS] for r in ids])
    y = np.array([[int(rows[r][f"{PREFIX[task]}True_{s}"]) for s in SEATS] for r in ids])
    return ids, p, y


def macro_auc(p, y, weight):
    """Macro ROC-AUC; weight azt adja meg, hányszor szerepel egy felvétel a mintában."""
    values = []
    for i in range(len(SEATS)):
        pos, neg = y[:, i] == 1, y[:, i] == 0
        wp, wn = weight[pos], weight[neg]
        if wp.sum() == 0 or wn.sum() == 0:
            continue
        a, b = p[pos, i][:, None], p[neg, i][None, :]
        score = (a > b) + 0.5 * (a == b)
        values.append(wp @ score @ wn / (wp.sum() * wn.sum()))
    return float(np.mean(values))


def bootstrap(p_ref, p_new, y, groups, repeats, seed):
    """A macro AUC-különbség 95%-os percentilis intervalluma."""
    rng = np.random.default_rng(seed)
    n = groups.max() + 1
    diffs = np.empty(repeats)
    for k in range(repeats):
        weight = np.bincount(rng.integers(0, n, n), minlength=n)[groups].astype(float)
        diffs[k] = macro_auc(p_new, y, weight) - macro_auc(p_ref, y, weight)
    return np.percentile(diffs, [2.5, 97.5])


def sign_test(improved, worsened):
    n = improved + worsened
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, k) for k in range(min(improved, worsened) + 1)) / 2**n
    return min(1.0, 2 * tail)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--results", type=Path, default=REPO / "results")
    ap.add_argument("--families", type=Path, default=REPO / "data/families_used.csv")
    ap.add_argument("--repeats", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=20260101)
    args = ap.parse_args()

    with args.families.open(newline="", encoding="utf-8") as f:
        family = {r["Recording_ID"]: r["Family"] for r in csv.DictReader(f)}

    for name, task, ref, new in COMPARISONS:
        ids, p_ref, y = load(ref, task, args.results)
        ids_new, p_new, y_new = load(new, task, args.results)
        if ids != ids_new or not np.array_equal(y, y_new):
            raise ValueError(f"{name}: eltérő felvételek vagy címkék")
        ones = np.ones(len(ids))
        delta = macro_auc(p_new, y, ones) - macro_auc(p_ref, y, ones)
        by_recording = np.arange(len(ids))
        by_family = np.unique([family[r] for r in ids], return_inverse=True)[1]

        ok_ref = ((p_ref >= 0.5) == y).all(1)
        ok_new = ((p_new >= 0.5) == y).all(1)
        improved, worsened = int((~ok_ref & ok_new).sum()), int((ok_ref & ~ok_new).sum())

        print(f"{name} ({task}): {delta:+.4f}")
        for label, groups in (("felvétel", by_recording), ("család", by_family)):
            lo, hi = bootstrap(p_ref, p_new, y, groups, args.repeats, args.seed)
            print(f"  95% KI, {label}szint: {lo:+.3f} ... {hi:+.3f}")
        print(f"  javult/romlott: {improved}/{worsened}, előjelpróba p = {sign_test(improved, worsened):.2f}")


if __name__ == "__main__":
    main()
