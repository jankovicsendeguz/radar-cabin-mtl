#!/usr/bin/env python3
"""ADC V5: statikus korrekciós ág a rögzített dinamikus modell mellé, öt folddal.

A dinamikus CNN súlyai nem változnak; a statikus ág nulla korrekcióval indul.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import train_adc_physical_v5 as base
from torch.utils.data import DataLoader, TensorDataset, WeightedRandomSampler

METRICS = ("macro_auc", "macro_balanced_accuracy", "exact_seat_match", "count_mae")


def save_csv(path, items):
    if not items:
        raise ValueError(f"Nincsenek menthető sorok: {path}")
    with Path(path).open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(items[0]))
        writer.writeheader()
        writer.writerows(items)


def load_folds(path, records):
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    keys = [f"fold_{i}" for i in range(1, 6)]
    if set(raw) != set(keys) or any(not isinstance(raw[k], list) or not raw[k] for k in keys):
        raise ValueError("A baseline folds.json öt nem üres fold_1 ... fold_5 listát vár")
    folds = [raw[k] for k in keys]
    all_ids = [rid for fold in folds for rid in fold]
    if len(all_ids) != len(set(all_ids)) or set(all_ids) != set(records):
        raise ValueError("A baseline foldok és a feldolgozott CSV Recording_ID-i eltérnek")
    return folds


def make_split(folds, k):
    val_k = (k + 1) % len(folds)
    return {
        "train": sorted(r for i, fold in enumerate(folds) if i not in (k, val_k) for r in fold),
        "val": sorted(folds[val_k]),
        "test": sorted(folds[k]),
    }


class StaticResidual(torch.nn.Module):
    """Rögzített dinamikus CNN és tanítható, ülésenként kapuzott statikus CNN."""

    def __init__(self, dynamic, dropout):
        super().__init__()
        self.dynamic = dynamic
        self.dynamic.requires_grad_(False)
        self.dynamic.eval()
        self.static = base.build_model(torch, 2, dropout)
        torch.nn.init.zeros_(self.static[-1].weight)
        torch.nn.init.zeros_(self.static[-1].bias)
        self.static_gate_logit = torch.nn.Parameter(torch.full((len(base.SEATS),), -1.5))

    def train(self, mode=True):
        super().train(mode)
        self.dynamic.eval()  # a rögzített CNN-ben a dropout kikapcsolva marad
        return self

    def forward(self, dynamic, static):
        with torch.no_grad():
            dynamic_logits = self.dynamic(dynamic)
        static_delta = torch.sigmoid(self.static_gate_logit) * self.static(static)
        return dynamic_logits, dynamic_logits + static_delta


def group_diagnostics(ids, p, baseline_p, records, fold):
    rows = []
    for rid, probs, old_probs in zip(ids, p, baseline_p):
        row = records[rid]
        truth = row["target"].astype(bool)
        pred = probs >= 0.5
        old_pred = old_probs >= 0.5
        item = {
            "fold": fold,
            "Recording_ID": rid,
            "Dataset": row.get("Dataset", ""),
            "Scenario_ID": row.get("Scenario_ID", ""),
            "Sequence_Type": row.get("Sequence_Type", ""),
            "true_count": int(truth.sum()),
            "pred_count": int(pred.sum()),
            "exact_match": int(np.array_equal(truth, pred)),
            "baseline_pred_count": int(old_pred.sum()),
            "baseline_exact_match": int(np.array_equal(truth, old_pred)),
            "wrong_seats": ";".join(s for i, s in enumerate(base.SEATS) if pred[i] != truth[i]),
        }
        for i, s in enumerate(base.SEATS):
            item.update(
                {
                    f"Type_{s}": row["types"][i],
                    f"Target_{s}": int(truth[i]),
                    f"Probability_{s}": float(probs[i]),
                    f"Pred05_{s}": int(pred[i]),
                    f"BaselineProbability_{s}": float(old_probs[i]),
                    f"BaselinePred05_{s}": int(old_pred[i]),
                    f"BaselineCorrect_{s}": int(old_pred[i] == truth[i]),
                    f"Error_{s}": "TP"
                    if truth[i] and pred[i]
                    else "FN"
                    if truth[i]
                    else "FP"
                    if pred[i]
                    else "TN",
                }
            )
        rows.append(item)
    return rows


def summarize_groups(predictions):
    by_type, by_count = [], []
    for seat in (*base.SEATS, "ALL"):
        for typ in base.OCCUPANTS:
            matches = [
                (r, s)
                for r in predictions
                for s in (base.SEATS if seat == "ALL" else (seat,))
                if r[f"Type_{s}"] == typ
            ]
            if matches:
                hits = sum(r[f"Error_{s}"] == ("TN" if typ == "empty" else "TP") for r, s in matches)
                old_hits = sum(r[f"BaselineCorrect_{s}"] for r, s in matches)
                by_type.append(
                    {
                        "seat": seat,
                        "occupant_type": typ,
                        "support_seat_instances": len(matches),
                        "baseline_correct": old_hits,
                        "static_late_correct": hits,
                        "delta_correct": hits - old_hits,
                        "baseline_fraction": old_hits / len(matches),
                        "static_late_fraction": hits / len(matches),
                    }
                )
    for count in range(len(base.SEATS) + 1):
        group = [r for r in predictions if r["true_count"] == count]
        if group:
            by_count.append(
                {
                    "true_count": count,
                    "recordings": len(group),
                    "baseline_exact_match": sum(r["baseline_exact_match"] for r in group) / len(group),
                    "static_late_exact_match": sum(r["exact_match"] for r in group) / len(group),
                    "baseline_count_mae": sum(abs(r["true_count"] - r["baseline_pred_count"]) for r in group)
                    / len(group),
                    "static_late_count_mae": sum(abs(r["true_count"] - r["pred_count"]) for r in group)
                    / len(group),
                }
            )
    return by_type, by_count


def train_fold(k, folds, rows, records, cache, args, out):
    fold = k + 1
    split = make_split(folds, k)
    fold_dir = out / f"fold_{fold}"
    fold_dir.mkdir()
    base.save_json(fold_dir / "split_recordings.json", split)
    baseline_folder = Path(args.baseline_dir) / f"fold_{fold}"
    previous_split = baseline_folder / "split_recordings.json"
    if previous_split.is_file() and json.loads(previous_split.read_text(encoding="utf-8")) != split:
        raise ValueError(f"Fold {fold}: a baseline splitje eltér az öt fold leírásától")

    seed = args.seed + k
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    device = torch.device(
        "cuda"
        if args.device == "auto" and torch.cuda.is_available()
        else "cpu"
        if args.device == "auto"
        else args.device
    )
    amp = device.type == "cuda" and not args.no_amp
    if device.type == "cpu":
        torch.set_num_threads(min(4, torch.get_num_threads()))

    ckpt_file = baseline_folder / "best_adc_v5_cv.pt"
    if not ckpt_file.is_file():
        raise FileNotFoundError(f"A baseline checkpoint hiányzik: {ckpt_file}")
    pretrained = torch.load(ckpt_file, map_location="cpu", weights_only=False)
    if pretrained.get("fold") != fold:
        raise ValueError(f"Fold {fold}: téves baseline checkpoint fold azonosító")
    normalization = pretrained["normalization"]
    if normalization.get("channels") != ["dynamic_mean_dB", "dynamic_std_dB"]:
        raise ValueError(f"Fold {fold}: ismeretlen dynamic bemeneti csatornák")
    mean_dynamic = np.asarray(normalization["mean"], dtype=np.float32)
    std_dynamic = np.asarray(normalization["std"], dtype=np.float32)
    if mean_dynamic.shape != (2,) or std_dynamic.shape != (2,) or np.any(std_dynamic <= 0):
        raise ValueError(f"Fold {fold}: hibás dynamic normalizálás")

    part_rows = {part: [r for r in rows if r["Recording_ID"] in set(ids)] for part, ids in split.items()}
    static_cache = {name: x[:2] for name, x in cache.items()}
    dynamic_cache = {name: x[2:] for name, x in cache.items()}
    # A checkpoint normalizációjának egyeznie kell a tanítórészből számolttal.
    md, sd = base.fit_normalization(part_rows["train"], dynamic_cache)
    if not (
        np.allclose(md, mean_dynamic, atol=1e-4, rtol=1e-5)
        and np.allclose(sd, std_dynamic, atol=1e-4, rtol=1e-5)
    ):
        raise ValueError(f"Fold {fold}: a dynamic checkpoint nem ehhez a tanító splithez tartozik")
    mean_static, std_static = base.fit_normalization(part_rows["train"], static_cache)
    base.save_json(
        fold_dir / "normalization.json",
        {
            "dynamic": normalization,
            "static": {
                "channels": ["static_mean_dB", "static_std_dB"],
                "mean": mean_static.tolist(),
                "std": std_static.tolist(),
                "source": "train only; equal recording weights",
            },
        },
    )

    train_y = np.stack([records[r]["target"] for r in split["train"]])
    positives = train_y.sum(0)
    weights = np.clip((len(train_y) - positives) / np.maximum(positives, 1), 0.5, 5).astype(np.float32)
    base.save_json(fold_dir / "class_weights.json", dict(zip(base.SEATS, map(float, weights))))

    tensors, loaders, y_recording = {}, {}, {}
    for part, rr in part_rows.items():
        x_static = np.stack([static_cache[r["Filename"]] for r in rr])
        x_dynamic = np.stack([dynamic_cache[r["Filename"]] for r in rr])
        x_static = np.clip(
            (x_static - mean_static[None, :, None, None]) / std_static[None, :, None, None], -8, 8
        ).astype(np.float32)
        x_dynamic = np.clip(
            (x_dynamic - mean_dynamic[None, :, None, None]) / std_dynamic[None, :, None, None], -8, 8
        ).astype(np.float32)
        targets = np.stack([r["target"] for r in rr]).astype(np.float32)
        tensors[part] = TensorDataset(
            torch.from_numpy(x_dynamic), torch.from_numpy(x_static), torch.from_numpy(targets)
        )
        loaders[part] = DataLoader(tensors[part], batch_size=args.batch_size, shuffle=False)
        y_recording[part] = np.stack([records[r]["target"] for r in split[part]])

    counts = Counter(r["Recording_ID"] for r in rows)
    sampler = WeightedRandomSampler(
        [1 / counts[r["Recording_ID"]] for r in part_rows["train"]],
        len(part_rows["train"]),
        replacement=True,
        generator=torch.Generator().manual_seed(seed),
    )
    train_loader = DataLoader(tensors["train"], batch_size=args.batch_size, sampler=sampler)
    dynamic = base.build_model(torch, 2, args.dropout)
    dynamic.load_state_dict(pretrained["model_state"])
    model = StaticResidual(dynamic, args.dropout).to(device)
    optimizer = torch.optim.AdamW(
        (p for p in model.parameters() if p.requires_grad), lr=args.learning_rate, weight_decay=1e-3
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-5)
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    pos_weight = torch.tensor(weights, device=device)
    print(
        f"Fold {fold}/5 | train={len(split['train'])}, val={len(split['val'])}, "
        f"test={len(split['test'])}; static tanítható paraméterek="
        f"{sum(p.numel() for p in model.parameters() if p.requires_grad):,}",
        flush=True,
    )

    def predict(part):
        model.eval()
        baseline, fusion = [], []
        with torch.no_grad():
            for xd, xs, _ in loaders[part]:
                with torch.autocast(device_type=device.type, enabled=amp):
                    dyn_logits, fused_logits = model(xd.to(device), xs.to(device))
                baseline.append(torch.sigmoid(dyn_logits.float()).cpu().numpy())
                fusion.append(torch.sigmoid(fused_logits.float()).cpu().numpy())
        pd = base.aggregate(np.concatenate(baseline), part_rows[part], split[part])
        pf = base.aggregate(np.concatenate(fusion), part_rows[part], split[part])
        y = y_recording[part]
        prob = np.clip(pf, 1e-7, 1 - 1e-7)
        val_loss = float(-np.mean(y * np.log(prob) + (1 - y) * np.log(1 - prob)))
        return pd, pf, val_loss

    # A dinamikus alapmodell teszteredményének reprodukálhatónak kell lennie.
    baseline_test, initial_test, _ = predict("test")
    if not np.allclose(baseline_test, initial_test, atol=1e-6):
        raise RuntimeError("Epoch 0 nem egyezik a dynamic baseline-nal")
    baseline_metrics = base.evaluate_metrics(baseline_test, y_recording["test"], 0.5)
    old_metrics = baseline_folder / "final_metrics.json"
    if old_metrics.is_file():
        expected = json.loads(old_metrics.read_text(encoding="utf-8"))["fixed05"]
        for key in METRICS:
            if abs(baseline_metrics[key] - expected[key]) > 2e-3:
                raise ValueError(
                    f"Fold {fold}: baseline {key} eltérés: {baseline_metrics[key]} vs. {expected[key]}"
                )

    best_score, best_loss, stale, history = -math.inf, math.inf, 0, []
    checkpoint_path = fold_dir / "best_adc_static_late.pt"

    def evaluate_and_save(epoch, train_loss):
        nonlocal best_score, best_loss, stale
        _, val_p, val_loss = predict("val")
        m = base.evaluate_metrics(val_p, y_recording["val"], 0.5)
        score = m["macro_auc"] if m["macro_auc"] is not None else -val_loss
        item = {
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "val_macro_auc": m["macro_auc"],
            "val_macro_balanced_at05": m["macro_balanced_accuracy"],
            "val_exact_at05": m["exact_seat_match"],
            "lr": optimizer.param_groups[0]["lr"],
        }
        history.append(item)
        improved = score > best_score + 1e-5 or (
            abs(score - best_score) <= 1e-5 and val_loss < best_loss - 1e-4
        )
        if improved:
            best_score, best_loss, stale = score, val_loss, 0
            torch.save(
                {
                    "model_state": model.state_dict(),
                    "epoch": epoch,
                    "fold": fold,
                    "seats": base.SEATS,
                    "normalization": {
                        "dynamic": normalization,
                        "static_mean": mean_static.tolist(),
                        "static_std": std_static.tolist(),
                    },
                    "baseline_checkpoint": str(ckpt_file),
                    "val_macro_auc": m["macro_auc"],
                },
                checkpoint_path,
            )
        else:
            stale += 1
        train_text = "baseline" if train_loss is None else f"{train_loss:.4f}"
        print(
            f"  epoch={epoch:02d} | train={train_text} val={val_loss:.4f} "
            f"AUC={m['macro_auc']} exact@.5={m['exact_seat_match']:.3f} "
            f"{'best' if improved else ''}",
            flush=True,
        )

    evaluate_and_save(0, None)
    for epoch in range(1, args.epochs + 1):
        model.train()
        total, n = 0.0, 0
        for xd, xs, yb in train_loader:
            xd, xs, yb = xd.to(device), xs.to(device), yb.to(device)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, enabled=amp):
                _, fused_logits = model(xd, xs)
                loss = torch.nn.functional.binary_cross_entropy_with_logits(
                    fused_logits, yb, pos_weight=pos_weight
                )
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_((p for p in model.parameters() if p.requires_grad), 1.0)
            scaler.step(optimizer)
            scaler.update()
            total += loss.detach().item() * len(xd)
            n += len(xd)
        evaluate_and_save(epoch, total / n)
        scheduler.step()
        if stale >= args.patience:
            print(f"Fold {fold}: early stopping ({args.patience})")
            break
    save_csv(fold_dir / "training_history.csv", history)
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state"])
    _, val_p, _ = predict("val")
    threshold = base.tune_threshold(val_p, y_recording["val"])
    _, test_p, _ = predict("test")
    test_fixed = base.evaluate_metrics(test_p, y_recording["test"], 0.5)
    result = {
        "fold": fold,
        "seed": seed,
        "best_epoch": checkpoint["epoch"],
        "train_n": len(split["train"]),
        "val_n": len(split["val"]),
        "test_n": len(split["test"]),
        "validation_threshold": threshold,
        "baseline_fixed05": baseline_metrics,
        "fixed05": test_fixed,
        "validation_threshold_metrics": base.evaluate_metrics(test_p, y_recording["test"], threshold),
        "delta_vs_baseline": {key: float(test_fixed[key] - baseline_metrics[key]) for key in METRICS},
    }
    base.save_json(fold_dir / "final_metrics.json", result)
    predictions = group_diagnostics(split["test"], test_p, baseline_test, records, fold)
    save_csv(fold_dir / "test_predictions_recording.csv", predictions)
    print(
        f"Fold {fold}: baseline AUC={baseline_metrics['macro_auc']:.3f}, "
        f"static late AUC={test_fixed['macro_auc']:.3f}; "
        f"exact={baseline_metrics['exact_seat_match']:.3f}->{test_fixed['exact_seat_match']:.3f}; "
        f"object/RR correct={sum(r['Error_RR'] == 'TP' and r['Type_RR'] == 'object' for r in predictions)}/"
        f"{sum(r['Type_RR'] == 'object' for r in predictions)}"
    )
    return result, predictions


def summarize(results, predictions, out):
    fold_rows = []
    for r in results:
        row = {
            "fold": r["fold"],
            "seed": r["seed"],
            "best_epoch": r["best_epoch"],
            "validation_threshold": r["validation_threshold"],
        }
        for key in METRICS:
            row[f"baseline_{key}"] = r["baseline_fixed05"][key]
            row[f"static_late_{key}"] = r["fixed05"][key]
            row[f"delta_{key}"] = r["delta_vs_baseline"][key]
        fold_rows.append(row)
    save_csv(out / "cv_folds.csv", fold_rows)

    stats = {}
    for key in METRICS:
        stats[key] = {}
        for label, accessor in (
            ("baseline", lambda r: r["baseline_fixed05"][key]),
            ("static_late", lambda r: r["fixed05"][key]),
            ("paired_delta", lambda r: r["delta_vs_baseline"][key]),
        ):
            vals = np.asarray([accessor(r) for r in results], dtype=float)
            stats[key][label] = {
                "mean": float(vals.mean()),
                "std": float(vals.std(ddof=1)) if len(vals) > 1 else 0.0,
                "values": vals.tolist(),
            }
    base.save_json(
        out / "cv_summary.json",
        {
            "folds": len(results),
            "test_recordings": len(predictions),
            "method": "frozen dynamic baseline; train-only normalized static residual CNN; "
            "validation macro AUC checkpoint; fixed 0.5 primary test threshold",
            "metric_units": "per-fold recording-level test metrics; unweighted fold mean",
            "stats": stats,
        },
    )
    save_csv(out / "all_folds_test_predictions_recording.csv", predictions)
    types, counts = summarize_groups(predictions)
    save_csv(out / "cv_by_occupant_type.csv", types)
    save_csv(out / "cv_by_occupancy_count.csv", counts)
    print("\n5-FOLD TESZT (@0.5), azonos foldokon, recording-szinten:")
    for key in METRICS:
        s = stats[key]
        print(
            f"  {key}: dynamic {s['baseline']['mean']:.3f} +/- {s['baseline']['std']:.3f} "
            f"-> static late {s['static_late']['mean']:.3f} +/- {s['static_late']['std']:.3f}; "
            f"paired delta {s['paired_delta']['mean']:+.3f}"
        )
    print(f"Eredmények: {out}")


def parse_args():
    home_downloads = Path.home() / "Downloads"
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--csv", default=str(home_downloads / "adc_dataset/processed_v3_2_15s/labels_windows.csv"))
    p.add_argument("--npz-dir", default=str(home_downloads / "adc_dataset/processed_v3_2_15s"))
    p.add_argument(
        "--baseline-dir",
        default=str(home_downloads / "adc_v5_dynamic_cv5"),
        help="Eredeti dynamic V5 öt foldjának folds.json-ja és fold_*/best_adc_v5_cv.pt fájljai",
    )
    p.add_argument("--output-dir", default=str(home_downloads / "adc_v5_static_late_cv5"))
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--patience", type=int, default=12)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--learning-rate", type=float, default=3e-4)
    p.add_argument("--dropout", type=float, default=0.2)
    p.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    p.add_argument("--no-amp", action="store_true")
    return p.parse_args()


def main():
    args = parse_args()
    if min(args.epochs, args.patience, args.batch_size) <= 0:
        raise ValueError("--epochs, --patience és --batch-size legyen pozitív")
    out = Path(args.output_dir)
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"A kimeneti mappa nem üres: {out}")
    rows, records, excluded = base.read_manifest(args.csv)
    folds = load_folds(Path(args.baseline_dir) / "folds.json", records)
    print(
        f"ADC static late 5-fold: {len(records)} recording, {len(rows)} ablak, "
        f"kizárva={excluded}, fold méretek={[len(f) for f in folds]}"
    )
    if len(records) != 100:
        print("[!] Eltér az eredeti 100 felvételtől; ellenőrizd a manifestet és a baseline-t")
    out.mkdir(parents=True, exist_ok=True)
    base.save_json(out / "args.json", vars(args))
    base.save_json(out / "folds.json", {f"fold_{i + 1}": fold for i, fold in enumerate(folds)})
    # Csatornák: statikus átlag/szórás, dinamikus átlag/szórás.
    cache = base.prepare_features(
        rows, {f"fold_{i + 1}": fold for i, fold in enumerate(folds)}, args.npz_dir, "static_dynamic"
    )
    if next(iter(cache.values())).shape[0] != 4:
        raise ValueError("Két static és két dynamic térkép csatorna szükséges")
    results, predictions = [], []
    for k in range(5):
        fold_result, fold_predictions = train_fold(k, folds, rows, records, cache, args, out)
        results.append(fold_result)
        predictions.extend(fold_predictions)
    summarize(results, predictions, out)


if __name__ == "__main__":
    main()
