#!/usr/bin/env python3
"""ADC V5: ötüléses foglaltsági alapmodell.

Bemenet a térbeli dB-térképek maszkolt időbeli átlaga és szórása. Pozitív osztály:
ember, próbabábu, tárgy, gyerekülés. A felosztás és a metrikák felvételszintűek.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import random
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

SEATS = ("D", "FP", "RL", "RC", "RR")
OCCUPANTS = ("empty", "human", "dummy", "object", "child_seat")
VERSION = "adc-physical-v5"


def save_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


def save_csv(path, rows, columns):
    with Path(path).open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=columns)
        w.writeheader()
        w.writerows(rows)


def read_manifest(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        required = {"Recording_ID", "Filename", "Sequence_Type", "Label_Uncertain"}
        required.update("Seat_" + s for s in SEATS)
        if not required.issubset(reader.fieldnames or []):
            raise ValueError(f"Hiányzó CSV oszlopok: {sorted(required - set(reader.fieldnames or []))}")
        raw = list(reader)
    rows, excluded, records, filenames, windows = [], Counter(), {}, set(), set()
    for source in raw:
        if source["Label_Uncertain"].strip().lower() not in ("0", "0.0", "false"):
            excluded["uncertain_or_missing_label_flag"] += 1
            continue
        if source["Sequence_Type"].strip() != "STANDARD":
            excluded["nonstandard_sequence"] += 1
            continue
        row = dict(source)
        rid, filename = row["Recording_ID"].strip(), row["Filename"].strip()
        if not rid or not filename:
            raise ValueError("Üres Recording_ID vagy Filename a manifestben")
        row["Recording_ID"], row["Filename"] = rid, filename
        types = tuple(row["Seat_" + seat].strip().lower() for seat in SEATS)
        if any(t not in OCCUPANTS for t in types):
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
    return rows, records, dict(excluded)


def load_split(path, records):
    split = json.loads(Path(path).read_text(encoding="utf-8"))
    if set(split) != {"train", "val", "test"}:
        raise ValueError("A split JSON train/val/test Recording_ID listákat tartalmazzon")
    seen = set()
    for part, ids in split.items():
        if not isinstance(ids, list) or not ids or not all(isinstance(x, str) for x in ids):
            raise ValueError(f"{part}: nem üres Recording_ID lista szükséges")
        if len(ids) != len(set(ids)) or seen.intersection(ids):
            raise ValueError(f"{part}: ismételt vagy másik splitbe is tartozó felvétel")
        seen.update(ids)
    if seen != set(records):
        raise ValueError(
            f"Split/manifest eltérés. CSV-ből hiányzik: {sorted(seen - set(records))[:5]}; "
            f"splitből hiányzik: {sorted(set(records) - seen)[:5]}"
        )
    return split


def summarize_npz(path, input_mode):
    """Időbeli átlag és szórás dB-ben; a range és az azimut tengely megmarad."""
    keys = {
        "static": ("spatial_static",),
        "dynamic": ("spatial",),
        "static_dynamic": ("spatial_static", "spatial"),
    }[input_mode]
    maps, expected = [], None
    with np.load(path, allow_pickle=False) as z:
        if "frame_mask" not in z:
            raise ValueError(f"{path}: nincs frame_mask; V3.2 NPZ szükséges")
        mask = np.asarray(z["frame_mask"], dtype=bool)
        for key in keys:
            a = np.asarray(z[key], dtype=np.float32)
            if a.ndim != 3 or mask.shape != (a.shape[0],) or not mask.any():
                raise ValueError(f"{path}: hibás {key}/maszk: {a.shape}, {mask.shape}")
            if expected is not None and a.shape != expected:
                raise ValueError(f"{path}: a statikus/dinamikus térkép alakja eltér")
            expected = a.shape
            if not np.isfinite(a[mask]).all():
                raise ValueError(f"{path}: NaN/Inf az érvényes {key} frame-ekben")
            valid = a[mask]
            maps.extend((valid.mean(axis=0), valid.std(axis=0)))
    return np.stack(maps).astype(np.float32)


def prepare_features(rows, split, npz_dir, input_mode):
    """Térképek betöltése; hibát dob, ha azonos bemenet két különböző részben szerepel."""
    cache, shape, fingerprints = {}, None, {}
    roles = {rid: part for part, ids in split.items() for rid in ids}
    for i, row in enumerate(rows):
        path = Path(npz_dir) / row["Filename"]
        if not path.is_file():
            raise FileNotFoundError(f"Hiányzó NPZ: {path}")
        x = summarize_npz(path, input_mode)
        if shape is None:
            shape = x.shape
        if x.shape != shape:
            raise ValueError(f"{path}: {x.shape}, várt {shape}")
        signature = hashlib.sha256(x.tobytes()).hexdigest()
        previous = fingerprints.get(signature)
        role = roles[row["Recording_ID"]]
        if previous and previous[0] != role:
            raise ValueError(f"Azonos bemeneti térkép eltérő splitekben: {previous[1]} és {path.name}")
        fingerprints[signature] = (role, path.name)
        cache[row["Filename"]] = x
        if (i + 1) % 200 == 0:
            print(f"Térképek betöltve: {i + 1}/{len(rows)}", flush=True)
    return cache


def fit_normalization(rows, cache):
    """Csatornánkénti átlag és szórás a tanítórészből, felvételenként azonos súllyal."""
    grouped = defaultdict(list)
    for row in rows:
        x = cache[row["Filename"]].astype(np.float64)
        grouped[row["Recording_ID"]].append((x.mean((1, 2)), np.square(x).mean((1, 2))))
    first = np.stack([np.mean([v[0] for v in seq], axis=0) for seq in grouped.values()]).mean(0)
    second = np.stack([np.mean([v[1] for v in seq], axis=0) for seq in grouped.values()]).mean(0)
    std = np.sqrt(np.maximum(second - first**2, 1e-6))
    return first.astype(np.float32), std.astype(np.float32)


def roc_auc(p, y):
    pos, neg = p[y == 1], p[y == 0]
    if not len(pos) or not len(neg):
        return None
    return float(((pos[:, None] > neg).sum() + 0.5 * (pos[:, None] == neg).sum()) / (len(pos) * len(neg)))


def binary_metrics(p, y, threshold):
    pred = p >= threshold
    tp, tn = int((pred & (y == 1)).sum()), int((~pred & (y == 0)).sum())
    fp, fn = int((pred & (y == 0)).sum()), int((~pred & (y == 1)).sum())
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
        "seats_with_both_classes": sum(m["roc_auc"] is not None for m in per_seat.values()),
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


def tune_threshold(p, y):
    """Az öt ülésre közös küszöb a validációs részen."""
    candidates = np.linspace(0.05, 0.95, 19)

    def score(t):
        m = evaluate_metrics(p, y, float(t))
        return (
            m["macro_balanced_accuracy"] if m["macro_balanced_accuracy"] is not None else -1,
            -abs(float(t) - 0.5),
        )

    return float(max(candidates, key=score))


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


def report_support(records, split, out):
    audit = []
    for part, ids in split.items():
        print(
            f"{part.upper()}: {len(ids)} mérés | kampányok={dict(Counter(records[r]['Dataset'] for r in ids))}"
        )
        for i, seat in enumerate(SEATS):
            types = Counter(records[r]["types"][i] for r in ids)
            occupied = len(ids) - types["empty"]
            audit.append(
                {
                    "split": part,
                    "seat": seat,
                    "recordings": len(ids),
                    "occupied": occupied,
                    **{t: types[t] for t in OCCUPANTS},
                }
            )
            print(f"  {seat}: occupied={occupied}, empty={types['empty']} | {dict(types)}")
            if min(occupied, types["empty"]) < 3:
                print(f"  [!] {part}/{seat}: az egyik osztályból kevesebb mint 3 felvétel")
    save_csv(out / "seat_support.csv", audit, ("split", "seat", "recordings", "occupied", *OCCUPANTS))


def prediction_rows(ids, p, records, counts, threshold):
    result = []
    for rid, probability in zip(ids, p):
        row = records[rid]
        pred05, predval = probability >= 0.5, probability >= threshold
        item = {
            "Recording_ID": rid,
            "Dataset": row.get("Dataset", ""),
            "Session": row.get("Session", ""),
            "Windows": counts[rid],
            "TrueCount": int(row["target"].sum()),
            "CountAt05": int(pred05.sum()),
            "CountAtVal": int(predval.sum()),
            "ValidationThreshold": threshold,
        }
        for i, seat in enumerate(SEATS):
            item.update(
                {
                    f"Type_{seat}": row["types"][i],
                    f"Target_{seat}": int(row["target"][i]),
                    f"Probability_{seat}": float(probability[i]),
                    f"Pred05_{seat}": int(pred05[i]),
                    f"PredVal_{seat}": int(predval[i]),
                }
            )
        result.append(item)
    return result


def write_test_diagnostics(out, ids, p, y, records, threshold):
    metric_rows, subtype_rows = [], []
    for point, t in (("fixed_0.5", 0.5), ("validation_global", threshold)):
        for i, seat in enumerate(SEATS):
            metric_rows.append(
                {"operating_point": point, "seat": seat, **binary_metrics(p[:, i], y[:, i], t)}
            )
            for occupant in OCCUPANTS:
                selected = np.array([records[r]["types"][i] == occupant for r in ids])
                n = int(selected.sum())
                if n:
                    predictions = p[selected, i] >= t
                    subtype_rows.append(
                        {
                            "operating_point": point,
                            "seat": seat,
                            "occupant_type": occupant,
                            "n": n,
                            "correct": int((predictions == (occupant != "empty")).sum()),
                            "occupied_predictions": int(predictions.sum()),
                        }
                    )
    save_csv(out / "test_seat_metrics.csv", metric_rows, list(metric_rows[0]))
    save_csv(out / "test_by_occupant_type.csv", subtype_rows, list(subtype_rows[0]))
    confusion = np.zeros((5, 5), dtype=int)
    for truth, prob in zip(y, p):
        if truth.sum() == 1:
            confusion[truth.argmax(), prob.argmax()] += 1
    # Csak a pontosan egy foglalt ülést tartalmazó felvételekre.
    save_csv(
        out / "single_occupied_argmax_confusion.csv",
        [
            {"TrueSeat": s, **{t: int(confusion[i, j]) for j, t in enumerate(SEATS)}}
            for i, s in enumerate(SEATS)
        ],
        ("TrueSeat", *SEATS),
    )
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(5.5, 4.5))
        im = ax.imshow(confusion, cmap="Blues", vmin=0)
        ax.set(
            xticks=range(5),
            yticks=range(5),
            xticklabels=SEATS,
            yticklabels=SEATS,
            xlabel="Legnagyobb becsült foglaltságú ülés",
            ylabel="Valódi foglalt ülés",
            title=f"Egyetlen foglalt ülés – {confusion.sum()} tesztfelvétel",
        )
        for i in range(5):
            for j in range(5):
                ax.text(
                    j,
                    i,
                    str(confusion[i, j]),
                    ha="center",
                    va="center",
                    color="white" if confusion[i, j] > confusion.max() / 2 else "black",
                )
        fig.colorbar(im, ax=ax)
        fig.tight_layout()
        fig.savefig(out / "single_occupied_argmax_confusion.png", dpi=150)
        plt.close(fig)
    except ImportError:
        print("matplotlib nincs telepítve; az ábra helyett a confusion CSV készült el")


def train(args):
    import torch
    from torch.utils.data import DataLoader, TensorDataset, WeightedRandomSampler

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    if args.device == "cpu":
        torch.set_num_threads(min(4, torch.get_num_threads()))
    device = torch.device(
        "cuda"
        if args.device == "auto" and torch.cuda.is_available()
        else "cpu"
        if args.device == "auto"
        else args.device
    )
    amp = not args.no_amp and device.type == "cuda"
    if args.epochs < 1 or args.patience < 1 or args.batch_size < 1:
        raise ValueError("epochs, patience és batch-size pozitív legyen")
    out = Path(args.output_dir)
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"A kimeneti mappa nem üres: {out}. Adj új --output-dir útvonalat.")
    rows, records, excluded = read_manifest(args.csv)
    split = load_split(args.split_json, records)
    meta_path = Path(args.npz_dir) / "meta.json"
    if meta_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if "seats" in meta and tuple(meta["seats"]) != SEATS:
            raise ValueError("A meta.json üléssorrendje eltér: D, FP, RL, RC, RR szükséges")
    out.mkdir(parents=True, exist_ok=True)
    save_json(out / "args.json", vars(args))
    save_json(out / "split_recordings.json", split)
    print(f"{VERSION}: {len(records)} mérés, {len(rows)} ablak, kizárt ablakok={excluded}")
    print(f"Ülések={SEATS}; input={args.input}; eszköz={device}; AMP={amp}")
    report_support(records, split, out)
    if args.audit_only:
        print("Audit kész. --audit-only: nem történt tanítás vagy NPZ-betöltés.")
        return
    cache = prepare_features(rows, split, args.npz_dir, args.input)
    part_rows = {part: [r for r in rows if r["Recording_ID"] in set(ids)] for part, ids in split.items()}
    mean, std = fit_normalization(part_rows["train"], cache)
    shape = next(iter(cache.values())).shape
    channel_names = [
        f"{k}_{stat}_dB"
        for k in (
            {"static": ["static"], "dynamic": ["dynamic"], "static_dynamic": ["static", "dynamic"]}[
                args.input
            ]
        )
        for stat in ("mean", "std")
    ]
    normalization = {
        "mean": mean.tolist(),
        "std": std.tolist(),
        "channels": channel_names,
        "input_shape": list(shape),
        "source": "train only; equal recording weights",
    }
    save_json(out / "normalization.json", normalization)
    fingerprints = Counter(r.get("Processing_Fingerprint", "missing") for r in rows)
    save_json(
        out / "data_audit.json",
        {
            "seats": SEATS,
            "excluded_windows": excluded,
            "processing_fingerprints": dict(fingerprints),
            "csv_sha256": hashlib.sha256(Path(args.csv).read_bytes()).hexdigest(),
            "split_sha256": hashlib.sha256(Path(args.split_json).read_bytes()).hexdigest(),
            "unit": "recording",
            "input_summary": "valid-frame mean/std of dB maps",
            "label_source": "corrected Seat_* columns; no filename parsing",
            "scope": "recording-disjoint; subject/scenario independence is not established",
            "sessions": {
                part: dict(Counter(records[r].get("Session", "") for r in ids)) for part, ids in split.items()
            },
        },
    )
    tensors, loaders, y_recording = {}, {}, {}
    counts = Counter(r["Recording_ID"] for r in rows)
    for part, rr in part_rows.items():
        x = np.stack([cache[r["Filename"]] for r in rr])
        x = np.clip((x - mean[None, :, None, None]) / std[None, :, None, None], -8, 8)
        y = np.stack([r["target"] for r in rr])
        tensors[part] = TensorDataset(torch.from_numpy(x), torch.from_numpy(y))
        y_recording[part] = np.stack([records[r]["target"] for r in split[part]])
        loaders[part] = DataLoader(tensors[part], batch_size=args.batch_size, shuffle=False)
    weights = [1 / counts[r["Recording_ID"]] for r in part_rows["train"]]
    sampler = WeightedRandomSampler(
        weights, len(weights), replacement=True, generator=torch.Generator().manual_seed(args.seed)
    )
    train_loader = DataLoader(tensors["train"], batch_size=args.batch_size, sampler=sampler)
    positives = y_recording["train"].sum(0)
    negatives = len(split["train"]) - positives
    pw = np.clip(negatives / np.maximum(positives, 1), 0.5, 5.0).astype(np.float32)
    for i, seat in enumerate(SEATS):
        if min(positives[i], negatives[i]) == 0:
            print(f"[!] TRAIN/{seat}: csak egy osztály; erre az ülésre nincs megbízható baseline")
    save_json(out / "class_weights.json", {s: float(pw[i]) for i, s in enumerate(SEATS)})
    model = build_model(torch, shape[0], args.dropout).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=1e-3)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-5)
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    pos_weight = torch.tensor(pw, device=device)
    print(f"Tanítható paraméterek: {sum(p.numel() for p in model.parameters()):,}; pos_weight={pw.round(2)}")

    def predict(part):
        model.eval()
        probs = []
        with torch.no_grad():
            for xb, _ in loaders[part]:
                with torch.autocast(device_type=device.type, enabled=amp):
                    logits = model(xb.to(device))
                probs.append(torch.sigmoid(logits.float()).cpu().numpy())
        windows = np.concatenate(probs)
        p = aggregate(windows, part_rows[part], split[part])
        clipped = np.clip(p, 1e-7, 1 - 1e-7)
        y = y_recording[part]
        loss = float(-np.mean(y * np.log(clipped) + (1 - y) * np.log(1 - clipped)))
        return p, loss, windows

    run = None
    if not args.no_wandb:
        try:
            import wandb
        except ImportError as e:
            raise RuntimeError("pip install wandb, vagy használd a --no-wandb kapcsolót") from e
        run = wandb.init(
            project=args.wandb_project,
            name=args.wandb_name or out.name,
            config={**vars(args), "seats": SEATS, "input_shape": shape},
        )
    history, best, stale = [], -math.inf, 0
    best_loss = math.inf
    checkpoint_path = out / "best_adc_physical.pt"
    try:
        for epoch in range(1, args.epochs + 1):
            model.train()
            total, count = 0.0, 0
            for xb, yb in train_loader:
                xb, yb = xb.to(device), yb.to(device)
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(device_type=device.type, enabled=amp):
                    logits = model(xb)
                    loss = torch.nn.functional.binary_cross_entropy_with_logits(
                        logits, yb, pos_weight=pos_weight
                    )
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
                total += float(loss.detach()) * len(xb)
                count += len(xb)
            p, val_loss, _ = predict("val")
            m = evaluate_metrics(p, y_recording["val"], 0.5)
            score = m["macro_auc"] if m["macro_auc"] is not None else -val_loss
            item = {
                "epoch": epoch,
                "train_loss_weighted": total / count,
                "val_recording_loss": val_loss,
                "val_macro_auc": m["macro_auc"],
                "val_macro_balanced_at05": m["macro_balanced_accuracy"],
                "val_exact_at05": m["exact_seat_match"],
                "lr": optimizer.param_groups[0]["lr"],
            }
            history.append(item)
            if run:
                run.log({k: v for k, v in item.items() if v is not None}, step=epoch)
            print(
                f"Ep {epoch:03d}/{args.epochs} | train={total / count:.4f} val={val_loss:.4f} | "
                f"val AUC={m['macro_auc']} bal@.5={m['macro_balanced_accuracy']} "
                f"exact@.5={m['exact_seat_match']:.3f}",
                flush=True,
            )
            improved = score > best + 1e-5 or (abs(score - best) <= 1e-5 and val_loss < best_loss - 1e-4)
            if improved:
                best, best_loss, stale = score, val_loss, 0
                torch.save(
                    {
                        "version": VERSION,
                        "model_state": model.state_dict(),
                        "epoch": epoch,
                        "args": vars(args),
                        "normalization": normalization,
                        "seats": SEATS,
                        "val_macro_auc": m["macro_auc"],
                        "val_loss": val_loss,
                    },
                    checkpoint_path,
                )
            else:
                stale += 1
            scheduler.step()
            if stale >= args.patience:
                print(f"Early stopping: {args.patience} epoch javulás nélkül")
                break
        save_csv(out / "training_history.csv", history, list(history[0]))
        checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
        model.load_state_dict(checkpoint["model_state"])
        val_p, _, _ = predict("val")
        threshold = tune_threshold(val_p, y_recording["val"])
        checkpoint["validation_threshold"] = threshold
        torch.save(checkpoint, checkpoint_path)
        test_p, test_loss, test_windows = predict("test")
        fixed = evaluate_metrics(test_p, y_recording["test"], 0.5)
        calibrated = evaluate_metrics(test_p, y_recording["test"], threshold)
        prevalence = y_recording["train"].mean(0)
        constant = evaluate_metrics(np.tile(prevalence, (len(split["test"]), 1)), y_recording["test"], 0.5)
        final = {
            "version": VERSION,
            "task": "five_seat_physical_occupancy",
            "positive_types": list(OCCUPANTS[1:]),
            "seats": SEATS,
            "input": args.input,
            "best_epoch": checkpoint["epoch"],
            "selection": "val macro AUC; tie: val recording BCE",
            "support": {k: len(v) for k, v in split.items()},
            "unit": "recording",
            "val_fixed05": evaluate_metrics(val_p, y_recording["val"], 0.5),
            "validation_global_threshold": threshold,
            "test_loss": test_loss,
            "test_fixed05": fixed,
            "test_validation_threshold": calibrated,
            "train_prevalence_constant_baseline": constant,
            "note": "Five binary physical-occupancy labels; not living/child classification",
        }
        save_json(out / "final_metrics.json", final)
        for part, probabilities in (("val", val_p), ("test", test_p)):
            detailed = prediction_rows(split[part], probabilities, records, counts, threshold)
            save_csv(out / f"{part}_predictions_recording.csv", detailed, list(detailed[0]))
            if part == "test":
                save_csv(
                    out / "test_empty_recordings.csv",
                    [r for r in detailed if r["TrueCount"] == 0],
                    list(detailed[0]),
                )
        window_rows = []
        for row, prob in zip(part_rows["test"], test_windows):
            item = {
                "Filename": row["Filename"],
                "Recording_ID": row["Recording_ID"],
                "N_Bad_Frames": row.get("N_Bad_Frames", ""),
            }
            item.update({f"Probability_{s}": float(prob[i]) for i, s in enumerate(SEATS)})
            window_rows.append(item)
        save_csv(out / "test_predictions_window.csv", window_rows, list(window_rows[0]))
        write_test_diagnostics(out, split["test"], test_p, y_recording["test"], records, threshold)
        print(
            f"TEST @0.5: macro bal={fixed['macro_balanced_accuracy']}, "
            f"AUC={fixed['macro_auc']}, exact={fixed['exact_seat_match']:.3f}"
        )
        print(
            f"TEST @val({threshold:.2f}): macro bal={calibrated['macro_balanced_accuracy']}, "
            f"exact={calibrated['exact_seat_match']:.3f}; kimenet: {out}"
        )
        for seat, metric in calibrated["per_seat"].items():
            print(f"  {seat}: TP/TN/FP/FN={metric['tp']}/{metric['tn']}/{metric['fp']}/{metric['fn']}")
        if not calibrated["empty_vehicle_support"]:
            print("[!] Ebben a tesztben nincs teljesen üres jármű. Az üres ÜLÉSEK metrikája külön értendő.")
        if run:
            for key in ("macro_balanced_accuracy", "macro_auc", "exact_seat_match", "count_mae"):
                run.summary[f"test/fixed05/{key}"] = fixed[key]
                run.summary[f"test/val_threshold/{key}"] = calibrated[key]
    finally:
        if run:
            run.finish()


def parse_args():
    base = Path.home() / "Downloads"
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--csv", default=str(base / "adc_dataset/processed_v3_2_15s/labels_windows.csv"))
    p.add_argument("--npz-dir", default=str(base / "adc_dataset/processed_v3_2_15s"))
    p.add_argument(
        "--split-json",
        default=str(base / "adc_modalities_v3_2_compare/regular/liveness/split_recordings.json"),
    )
    p.add_argument("--output-dir", default=str(base / "adc_physical_v5_regular"))
    p.add_argument("--input", choices=("static", "dynamic", "static_dynamic"), default="static_dynamic")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--patience", type=int, default=12)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--learning-rate", type=float, default=3e-4)
    p.add_argument("--dropout", type=float, default=0.2)
    p.add_argument("--device", default="auto")
    p.add_argument("--no-amp", action="store_true")
    p.add_argument("--audit-only", action="store_true")
    p.add_argument("--wandb-project", default="bosch-cpd-adc")
    p.add_argument("--wandb-name", default="")
    p.add_argument("--no-wandb", action="store_true")
    return p.parse_args()


if __name__ == "__main__":
    train(parse_args())
