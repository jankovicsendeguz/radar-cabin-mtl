"""Felvételszintű living metrikák, rögzített 0,5 küszöbbel."""

import csv
from pathlib import Path

import common
import numpy as np

SEATS = common.SEATS
KEYS = ("macro_auc", "macro_balanced_accuracy", "exact_seat_match", "living_count_mae")


def evaluate(p, y, types):
    p, y, types = np.asarray(p, dtype=float), np.asarray(y), np.asarray(types)
    if p.shape != y.shape or types.shape != y.shape or p.ndim != 2 or p.shape[1] != 5 or len(p) == 0:
        raise ValueError("Expected matching nonempty (N,5) arrays")
    if not np.isfinite(p).all() or np.any((p < 0) | (p > 1)) or not np.isin(y, [0, 1]).all():
        raise ValueError("Invalid probabilities or labels")
    if not np.array_equal(y, types == "human"):
        raise ValueError("Living target must be corrected occupant type == human")
    m = common.evaluate_metrics(p, y, 0.5)
    for b in [*m["per_seat"].values(), m["micro"]]:
        b["human_positive_support"] = b.pop("occupied")
        b["nonhuman_negative_support"] = b.pop("empty")
    m["living_count_mae"] = m.pop("count_mae")
    m["no_human_recordings"] = m.pop("empty_vehicle_support")
    m["no_human_recordings_with_false_alarm"] = m.pop("empty_vehicle_false_alarms")
    m["single_human_recordings"] = m.pop("single_occupied_support")
    m["single_human_argmax_accuracy"] = m.pop("single_occupied_argmax_accuracy")
    pred = p >= 0.5
    m["exact_correct"] = int((pred == y).all(1).sum())
    m["rear_macro_auc"] = common.average_defined([m["per_seat"][s]["roc_auc"] for s in SEATS[2:]])
    m["rear_macro_balanced_accuracy"] = common.average_defined(
        [m["per_seat"][s]["balanced_accuracy"] for s in SEATS[2:]]
    )
    m["rear_human_support"] = int(y[:, 2:].sum())
    m["rear_human_recalled"] = int((pred[:, 2:] & (y[:, 2:] == 1)).sum())
    m["rear_negative_support"] = int((y[:, 2:] == 0).sum())
    m["rear_false_positives"] = int((pred[:, 2:] & (y[:, 2:] == 0)).sum())
    m["rear_exact_correct"] = int((pred[:, 2:] == y[:, 2:]).all(1).sum())
    physically_empty = (types == "empty").all(1)
    m["physically_empty_recordings"] = int(physically_empty.sum())
    m["physically_empty_recordings_with_false_alarm"] = int(pred[physically_empty].any(1).sum())
    m["by_occupant_type"] = {}
    for typ in common.OCCUPANTS:
        mask = types == typ
        support = int(mask.sum())
        correct = int((pred[mask] == y[mask]).sum())
        m["by_occupant_type"][typ] = {
            "support": support,
            "correct": correct,
            "accuracy": correct / support if support else None,
            "false_positive": int((pred[mask] & (y[mask] == 0)).sum()),
            "false_negative": int((~pred[mask] & (y[mask] == 1)).sum()),
        }
    return m


def prediction_rows(ids, probabilities, records, fold):
    rr = []
    for rid, p in zip(ids, probabilities):
        rec = records[rid]
        y = rec["living_target"]
        row = {
            "fold": fold,
            "Recording_ID": rid,
            "Dataset": rec.get("Dataset", ""),
            "Scenario_ID": rec.get("Scenario_ID", ""),
            "true_living_count": int(y.sum()),
            "pred_living_count": int((p >= 0.5).sum()),
            "living_exact05": int(np.array_equal(p >= 0.5, y.astype(bool))),
        }
        for i, seat in enumerate(SEATS):
            row.update(
                {
                    f"Type_{seat}": rec["types"][i],
                    f"LiveTrue_{seat}": int(y[i]),
                    f"LiveProb_{seat}": float(p[i]),
                    f"LivePred05_{seat}": int(p[i] >= 0.5),
                }
            )
        rr.append(row)
    return rr


def read_predictions(path):
    with Path(path).open() as f:
        rr = list(csv.DictReader(f))
    if not rr or len({r["Recording_ID"] for r in rr}) != len(rr):
        raise ValueError("OOF must have one row per recording")
    return rr


def arrays(rows):
    return (
        np.array([[float(r[f"LiveProb_{s}"]) for s in SEATS] for r in rows]),
        np.array([[int(r[f"LiveTrue_{s}"]) for s in SEATS] for r in rows]),
        np.array([[r[f"Type_{s}"] for s in SEATS] for r in rows]),
    )


def summarize(rows):
    pooled = evaluate(*arrays(rows))
    folds = {
        str(k): evaluate(*arrays([r for r in rows if str(r["fold"]) == str(k)]))
        for k in sorted({r["fold"] for r in rows})
    }
    campaigns = {
        c: evaluate(*arrays([r for r in rows if r["Dataset"] == c]))
        for c in sorted({r["Dataset"] for r in rows})
    }
    return {
        "pooled_oof": pooled,
        "fold_metrics": folds,
        "fold_mean": {key: common.average_defined([m[key] for m in folds.values()]) for key in KEYS},
        "by_campaign": campaigns,
        "unit": "recording",
        "threshold": 0.5,
        "exploratory_reused_development_folds": True,
    }


def compare_reference(reference, current):
    ref_rows = read_predictions(reference)
    ref = {r["Recording_ID"]: r for r in ref_rows}
    if set(ref) != {r["Recording_ID"] for r in current}:
        raise ValueError("Reference recording set differs")
    paired = [ref[r["Recording_ID"]] for r in current]
    for a, b in zip(paired, current):
        for key in ["fold"] + [f"{x}_{s}" for x in ("LiveTrue", "Type") for s in SEATS]:
            if str(a[key]) != str(b[key]):
                raise ValueError(f"Reference label/fold mismatch: {b['Recording_ID']}/{key}")
    old, new = summarize(paired), summarize(current)
    p, y, _ = arrays(paired)
    q, _, _ = arrays(current)
    a, b = (p >= 0.5) == y, (q >= 0.5) == y
    return {
        "reference_source": str(reference),
        "reference": old,
        "living_only": new,
        "delta_new_minus_reference": {
            level: {
                k: new[level][k] - old[level][k]
                if new[level][k] is not None and old[level][k] is not None
                else None
                for k in KEYS
            }
            for level in ("pooled_oof", "fold_mean")
        },
        "exact_improved_recordings": int((~a.all(1) & b.all(1)).sum()),
        "exact_worsened_recordings": int((a.all(1) & ~b.all(1)).sum()),
    }
