"""Címkék, foldok, normalizáció, metrikák és NPZ-beolvasás az occupancy modellhez."""

from __future__ import annotations

import csv
import hashlib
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
        row["target"] = np.array([int(t != "empty") for t in types], np.float32)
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


def fit_normalization(rows, cache):
    """Csatornánkénti átlag és szórás a tanítórészből, felvételenként azonos súllyal."""
    grouped = defaultdict(list)
    for row in rows:
        x = cache[row["Filename"]].astype(np.float64)
        grouped[row["Recording_ID"]].append((x.mean((1, 2)), np.square(x).mean((1, 2))))
    first = np.stack([np.mean([v[0] for v in seq], axis=0) for seq in grouped.values()]).mean(0)
    second = np.stack([np.mean([v[1] for v in seq], axis=0) for seq in grouped.values()]).mean(0)
    std = np.sqrt(np.maximum(second - first**2, 1e-06))
    return (first.astype(np.float32), std.astype(np.float32))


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


def build_model(torch, channels, dropout):
    nn = torch.nn
    return nn.Sequential(
        nn.Conv2d(channels, 12, 3, padding=1),
        nn.GELU(),
        nn.Conv2d(12, 24, 3, stride=2, padding=1),
        nn.GELU(),
        nn.AdaptiveAvgPool2d((6, 4)),
        nn.Flatten(),
        nn.Linear(24 * 6 * 4, 64),
        nn.LayerNorm(64),
        nn.GELU(),
        nn.Dropout(dropout),
        nn.Linear(64, len(SEATS)),
    )


def save_csv(path, rows):
    if not rows:
        raise ValueError(f"Üres CSV: {path}")
    with Path(path).open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def summarize_npz_v33_elevation_split(path):
    """Négy (range, azimut) térkép egy ablakból, dB-ben.

    0-1: statikus teljesítmény az EL 0:4 és EL 4:8 tartományban
    2-3: a dinamikus térkép időbeli átlaga és szórása

    Az elevációs összegzés lineáris teljesítményben történik.
    """
    path = Path(path)
    with np.load(path, allow_pickle=False) as z:
        required = {"spatial_static_3d", "spatial", "frame_mask"}
        missing = required - set(z.files)
        if missing:
            raise ValueError(f"{path}: hiányzó V3.3 feature: {sorted(missing)}")
        s3 = np.asarray(z["spatial_static_3d"], dtype=np.float32)
        dyn = np.asarray(z["spatial"], dtype=np.float32)
        mask = np.asarray(z["frame_mask"], dtype=bool)
        if s3.ndim != 3 or s3.shape[1] != 8:
            raise ValueError(f"{path}: spatial_static_3d alak {s3.shape}, várt (R,8,AZ)")
        if dyn.ndim != 3 or mask.shape != (dyn.shape[0],) or (not mask.any()):
            raise ValueError(f"{path}: hibás spatial/frame_mask: {dyn.shape}, {mask.shape}")
        if s3.shape[0] != dyn.shape[1] or s3.shape[2] != dyn.shape[2]:
            raise ValueError(f"{path}: static3d/dynamic térbeli alak eltér: {s3.shape} vs {dyn.shape}")
        if not np.isfinite(s3).all() or not np.isfinite(dyn[mask]).all():
            raise ValueError(f"{path}: NaN/Inf feature")
        p = np.power(10.0, s3 / 10.0, dtype=np.float32)
        eps = np.finfo(np.float32).tiny
        static_lo = 10.0 * np.log10(np.maximum(p[:, 0:4, :].sum(axis=1), eps))
        static_hi = 10.0 * np.log10(np.maximum(p[:, 4:8, :].sum(axis=1), eps))
        valid = dyn[mask]
        dynamic_mean = valid.mean(axis=0)
        dynamic_std = valid.std(axis=0)
        x = np.stack((static_lo, static_hi, dynamic_mean, dynamic_std)).astype(np.float32)
        if not np.isfinite(x).all():
            raise ValueError(f"{path}: NaN/Inf az összegzett feature-ben")
        return x


def prepare_features_v33_elevation_split(rows, split, npz_dir):
    """Térképek betöltése; hibát dob, ha azonos bemenet két különböző foldban szerepel."""
    cache, shape, fingerprints = ({}, None, {})
    roles = {rid: part for part, ids in split.items() for rid in ids}
    for i, row in enumerate(rows):
        path = Path(npz_dir) / row["Filename"]
        if not path.is_file():
            raise FileNotFoundError(f"Hiányzó NPZ: {path}")
        x = summarize_npz_v33_elevation_split(path)
        if shape is None:
            shape = x.shape
        if x.shape != shape:
            raise ValueError(f"{path}: {x.shape}, várt {shape}")
        signature = hashlib.sha256(x.tobytes()).hexdigest()
        previous_item = fingerprints.get(signature)
        role = roles[row["Recording_ID"]]
        if previous_item and previous_item[0] != role:
            raise ValueError(f"Azonos bemeneti térkép eltérő splitekben: {previous_item[1]} és {path.name}")
        fingerprints[signature] = (role, path.name)
        cache[row["Filename"]] = x
        if (i + 1) % 200 == 0:
            print(f"Térképek betöltve: {i + 1}/{len(rows)}", flush=True)
    return cache


def load_modalities(rows, npz_dir, frames):
    """A liveness, a frame-maszk és a légzési térképek betöltése."""
    cache = {}
    for row in rows:
        path = Path(npz_dir) / row["Filename"]
        with np.load(path, allow_pickle=False) as z:
            l = np.asarray(z["liveness"], dtype=np.float32)
            m = np.asarray(z["frame_mask"], dtype=bool)
            p = np.asarray(z["resp_power"], dtype=np.float32)
            ratio = np.asarray(z["resp_ratio"], dtype=np.float32)
        if l.ndim != 2 or l.shape[1] != 24 or len(l) != frames or (m.shape != (frames,)):
            raise ValueError(f"{path}: a 15 s liveness/frame_mask alakja hibás: {l.shape}/{m.shape}")
        if p.shape != (24, 8, 16) or ratio.shape != p.shape or (not m.any()):
            raise ValueError(f"{path}: resp shape vagy mask hiba: {p.shape}/{ratio.shape}")
        if not all((np.isfinite(a).all() for a in (l[m], p, ratio))):
            raise ValueError(f"{path}: NaN/Inf az érvényes bemenetben")
        p -= np.median(p)
        ratio = np.clip(ratio, 0.0, 1.0)
        cache[row["Filename"]] = (l, m, np.stack((p, ratio)))
    return cache


def fit_norm(rows, cache):
    """A liveness és a légzési bemenet normalizációja, felvételenként azonos súllyal."""
    grouped = defaultdict(list)
    for row in rows:
        l, m, r = cache[row["Filename"]]
        valid = l[m].astype(np.float64)
        grouped[row["Recording_ID"]].append(
            (valid.mean(0), np.square(valid).mean(0), r.mean((1, 2, 3)), np.square(r).mean((1, 2, 3)))
        )
    if not grouped:
        raise ValueError("Üres tanítóhalmaz")
    stats = []
    for index in range(4):
        stats.append(
            np.stack([np.stack([w[index] for w in windows]).mean(0) for windows in grouped.values()]).mean(0)
        )
    lm, l2, rm, r2 = stats
    return {
        "liveness_mean": lm.astype(np.float32),
        "liveness_std": np.sqrt(np.maximum(l2 - lm**2, 1e-06)).astype(np.float32),
        "resp_mean": rm.astype(np.float32),
        "resp_std": np.sqrt(np.maximum(r2 - rm**2, 1e-06)).astype(np.float32),
    }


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
