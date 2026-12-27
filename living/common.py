"""Közös segédfüggvények: címkék, foldok, metrikák, mentés."""

import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

SEATS = ("D", "FP", "RL", "RC", "RR")


OCCUPANTS = ("empty", "human", "dummy", "object", "child_seat")


def save_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


def read_manifest(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        required = {"Recording_ID", "Filename", "Sequence_Type", "Label_Uncertain"}
        required.update(("Seat_" + s for s in SEATS))
        if not required.issubset(reader.fieldnames or []):
            raise ValueError(f"Hiányzó CSV oszlopok: {sorted(required - set(reader.fieldnames or []))}")
        raw = list(reader)
    rows, excluded, records, filenames, windows = ([], Counter(), {}, set(), set())
    for source in raw:
        if source["Label_Uncertain"].strip().lower() not in ("0", "0.0", "false"):
            excluded["uncertain_or_missing_label_flag"] += 1
            continue
        if source["Sequence_Type"].strip() != "STANDARD":
            excluded["nonstandard_sequence"] += 1
            continue
        row = dict(source)
        rid, filename = (row["Recording_ID"].strip(), row["Filename"].strip())
        if not rid or not filename:
            raise ValueError("Üres Recording_ID vagy Filename a manifestben")
        row["Recording_ID"], row["Filename"] = (rid, filename)
        types = tuple((row["Seat_" + seat].strip().lower() for seat in SEATS))
        if any((t not in OCCUPANTS for t in types)):
            raise ValueError(f"{rid}: ismeretlen üléscímke: {types}")
        row["types"] = types
        if rid in records and records[rid]["types"] != types:
            raise ValueError(f"{rid}: eltérő Seat_* címkék az ablakok között")
        key = (rid, row.get("Start_Frame", row.get("Win_Idx", filename)))
        if filename in filenames or key in windows:
            raise ValueError(f"Ismételt ablak/NPZ a manifestben: {filename}")
        filenames.add(filename)
        windows.add(key)
        records.setdefault(rid, row)
        rows.append(row)
    if not rows:
        raise ValueError("Nincs biztos címkéjű STANDARD ablak")
    return (rows, records, dict(excluded))


def roc_auc(p, y):
    pos, neg = (p[y == 1], p[y == 0])
    if not len(pos) or not len(neg):
        return None
    return float(((pos[:, None] > neg).sum() + 0.5 * (pos[:, None] == neg).sum()) / (len(pos) * len(neg)))


def binary_metrics(p, y, threshold):
    pred = p >= threshold
    tp, tn = (int((pred & (y == 1)).sum()), int((~pred & (y == 0)).sum()))
    fp, fn = (int((pred & (y == 0)).sum()), int((~pred & (y == 1)).sum()))
    rec = tp / (tp + fn) if tp + fn else None
    spec = tn / (tn + fp) if tn + fp else None
    return {
        "n": len(y),
        "occupied": tp + fn,
        "empty": tn + fp,
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "recall": rec,
        "specificity": spec,
        "balanced_accuracy": (rec + spec) / 2 if rec is not None and spec is not None else None,
        "precision": tp / (tp + fp) if tp + fp else None,
        "f1": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else None,
        "accuracy": (tp + tn) / len(y) if len(y) else None,
        "roc_auc": roc_auc(p, y),
    }


def average_defined(values):
    present = [v for v in values if v is not None]
    return float(np.mean(present)) if present else None


def evaluate_metrics(p, y, threshold):
    per_seat = {s: binary_metrics(p[:, i], y[:, i], threshold) for i, s in enumerate(SEATS)}
    pred = p >= threshold
    empty = y.sum(1) == 0
    one = y.sum(1) == 1
    return {
        "recordings": len(y),
        "threshold": threshold,
        "per_seat": per_seat,
        "macro_balanced_accuracy": average_defined([m["balanced_accuracy"] for m in per_seat.values()]),
        "macro_auc": average_defined([m["roc_auc"] for m in per_seat.values()]),
        "macro_f1": average_defined([m["f1"] for m in per_seat.values()]),
        "seats_with_both_classes": sum((m["roc_auc"] is not None for m in per_seat.values())),
        "micro": binary_metrics(p.ravel(), y.ravel(), threshold),
        "exact_seat_match": float(np.mean(np.all(pred == y, axis=1))),
        "count_mae": float(np.abs(pred.sum(1) - y.sum(1)).mean()),
        "empty_vehicle_support": int(empty.sum()),
        "empty_vehicle_false_alarms": int(pred[empty].any(1).sum()),
        "single_occupied_support": int(one.sum()),
        "single_occupied_argmax_accuracy": float(np.mean(p[one].argmax(1) == y[one].argmax(1)))
        if one.any()
        else None,
    }


def aggregate(probabilities, rows, ids):
    buckets = defaultdict(list)
    for p, row in zip(probabilities, rows):
        buckets[row["Recording_ID"]].append(p)
    return np.stack([np.mean(buckets[rid], axis=0) for rid in ids])


def save_csv(path, rows):
    if not rows:
        raise ValueError(f"Üres CSV: {path}")
    with Path(path).open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def load_folds(path, records):
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    keys = [f"fold_{i}" for i in range(1, 6)]
    if set(raw) != set(keys) or any((not isinstance(raw[k], list) or not raw[k] for k in keys)):
        raise ValueError("A baseline folds.json öt nem üres fold_1 ... fold_5 listát vár")
    folds = [raw[k] for k in keys]
    all_ids = [rid for fold in folds for rid in fold]
    if len(all_ids) != len(set(all_ids)) or set(all_ids) != set(records):
        raise ValueError("A baseline foldok és a feldolgozott CSV Recording_ID-i eltérnek")
    return folds


def make_split(folds, k):
    val_k = (k + 1) % len(folds)
    return {
        "train": sorted((r for i, fold in enumerate(folds) if i not in (k, val_k) for r in fold)),
        "val": sorted(folds[val_k]),
        "test": sorted(folds[k]),
    }
