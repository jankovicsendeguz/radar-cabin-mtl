#!/usr/bin/env python3
"""ADC V6: foglaltság a térbeli, a liveness- és a légzési jellemzőkből.

A V5 térbeli modell foldonként rögzített; az új ág ülésenkénti logit-korrekciót tanul.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
import train_adc_physical_v5 as base
import train_adc_static_late_cv5 as previous
from torch import nn
from torch.utils.data import DataLoader, TensorDataset, WeightedRandomSampler


def save_csv(path, rows):
    if not rows:
        raise ValueError(f"Üres CSV: {path}")
    with Path(path).open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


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
        if l.ndim != 2 or l.shape[1] != 24 or len(l) != frames or m.shape != (frames,):
            raise ValueError(f"{path}: a 15 s liveness/frame_mask alakja hibás: {l.shape}/{m.shape}")
        if p.shape != (24, 8, 16) or ratio.shape != p.shape or not m.any():
            raise ValueError(f"{path}: resp shape vagy mask hiba: {p.shape}/{ratio.shape}")
        if not all(np.isfinite(a).all() for a in (l[m], p, ratio)):
            raise ValueError(f"{path}: NaN/Inf az érvényes bemenetben")
        # A medián levonása csökkenti a felvételek eltérő jelszintjének hatását.
        p -= np.median(p)
        ratio = np.clip(ratio, 0.0, 1.0)
        cache[row["Filename"]] = (l, m, np.stack((p, ratio)))
    return cache


def fit_norm(rows, cache):
    """Normalizáció a tanítórészből, felvételenként azonos súllyal."""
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
        "liveness_std": np.sqrt(np.maximum(l2 - lm**2, 1e-6)).astype(np.float32),
        "resp_mean": rm.astype(np.float32),
        "resp_std": np.sqrt(np.maximum(r2 - rm**2, 1e-6)).astype(np.float32),
    }


def build_arrays(rows, cache, norm, spatial_logits):
    ls, rs, logits, target = [], [], [], []
    for row in rows:
        l, m, r = cache[row["Filename"]]
        lx = np.clip((l - norm["liveness_mean"]) / norm["liveness_std"], -8.0, 8.0)
        lx = lx.copy()
        lx[~m] = 0.0
        rx = np.clip(
            (r - norm["resp_mean"][:, None, None, None]) / norm["resp_std"][:, None, None, None], -8.0, 8.0
        )
        ls.append(lx[None])
        rs.append(rx)
        logits.append(spatial_logits[row["Filename"]])
        target.append(row["target"])
    return TensorDataset(
        *(torch.from_numpy(np.stack(seq).astype(np.float32)) for seq in (ls, rs, logits, target))
    )


class LocalizationFusion(nn.Module):
    """Tanult, ülésenkénti additív logit-korrekció."""

    def __init__(self, dropout):
        super().__init__()
        self.live = nn.Sequential(
            nn.Conv2d(1, 8, (7, 3), padding=(3, 1)),
            nn.GELU(),
            nn.Conv2d(8, 16, 3, stride=(2, 1), padding=1),
            nn.GELU(),
            nn.Conv2d(16, 24, 3, stride=(2, 2), padding=1),
            nn.GELU(),
            nn.AdaptiveAvgPool2d((4, 4)),
            nn.Flatten(),
            nn.Linear(24 * 4 * 4, 32),
            nn.LayerNorm(32),
            nn.GELU(),
        )
        self.resp = nn.Sequential(
            nn.Conv3d(2, 8, 3, stride=(2, 1, 1), padding=1),
            nn.GELU(),
            nn.Conv3d(8, 16, 3, stride=(2, 2, 2), padding=1),
            nn.GELU(),
            nn.AdaptiveAvgPool3d((3, 2, 4)),
            nn.Flatten(),
            nn.Linear(16 * 3 * 2 * 4, 32),
            nn.LayerNorm(32),
            nn.GELU(),
        )
        self.fusion = nn.Sequential(
            nn.Linear(5 + 32 + 32, 48), nn.GELU(), nn.Dropout(dropout), nn.Linear(48, len(base.SEATS))
        )
        # Nulla súlyokkal indul, így a kezdő kimenet a térbeli modellé.
        nn.init.zeros_(self.fusion[-1].weight)
        nn.init.zeros_(self.fusion[-1].bias)

    def forward(self, live, resp, spatial_logits):
        embedding = torch.cat((spatial_logits, self.live(live), self.resp(resp)), dim=1)
        correction = self.fusion(embedding)
        return spatial_logits + correction, correction


def compute_spatial_logits(rows, cache, fold_dir, split, device, amp, batch_size, dropout):
    path = fold_dir / "best_adc_static_late.pt"
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    fold = int(fold_dir.name.split("_")[-1])
    if int(checkpoint["fold"]) != fold or tuple(checkpoint["seats"]) != base.SEATS:
        raise ValueError(f"{path}: fold/üléssorrend eltérés")
    old_split = json.loads((fold_dir / "split_recordings.json").read_text(encoding="utf-8"))
    if old_split != split:
        raise ValueError(f"{fold_dir}: a régi és az új train/val/test split eltér")
    n = checkpoint["normalization"]
    if n["dynamic"]["channels"] != ["dynamic_mean_dB", "dynamic_std_dB"]:
        raise ValueError(f"{path}: dynamic csatornák eltérnek")
    mean = np.asarray([*n["static_mean"], *n["dynamic"]["mean"]], dtype=np.float32)
    std = np.asarray([*n["static_std"], *n["dynamic"]["std"]], dtype=np.float32)
    if mean.shape != (4,) or std.shape != (4,) or not (std > 0).all():
        raise ValueError(f"{path}: spatial normalizáció hibás")
    dynamic = base.build_model(torch, 2, dropout)
    spatial = previous.StaticResidual(dynamic, dropout)
    spatial.load_state_dict(checkpoint["model_state"])
    spatial.to(device).eval()
    names, all_logits = [r["Filename"] for r in rows], []
    with torch.inference_mode():
        for start in range(0, len(names), batch_size):
            raw = np.stack([cache[name] for name in names[start : start + batch_size]])
            raw = np.clip((raw - mean[None, :, None, None]) / std[None, :, None, None], -8.0, 8.0).astype(
                np.float32
            )
            t = torch.from_numpy(raw).to(device)
            with torch.autocast(device_type=device.type, enabled=amp):
                _, fused = spatial(t[:, 2:], t[:, :2])
            all_logits.append(fused.float().cpu().numpy())
    return dict(zip(names, np.concatenate(all_logits)))


def predict(model, loader, device, amp):
    model.eval()
    new, old, corrections = [], [], []
    with torch.inference_mode():
        for l, r, s, _ in loader:
            with torch.autocast(device_type=device.type, enabled=amp):
                logits, delta = model(l.to(device), r.to(device), s.to(device))
            new.append(torch.sigmoid(logits.float()).cpu().numpy())
            old.append(torch.sigmoid(s.float()).numpy())
            corrections.append(delta.float().cpu().numpy())
    return np.concatenate(new), np.concatenate(old), np.concatenate(corrections)


def run_fold(k, folds, rows, records, maps, modalities, args, out):
    fold, split = k + 1, previous.make_split(folds, k)
    output = out / f"fold_{fold}"
    output.mkdir()
    base.save_json(output / "split_recordings.json", split)
    torch.manual_seed(args.seed + k)
    np.random.seed(args.seed + k)
    random.seed(args.seed + k)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed + k)
    device = torch.device(
        "cuda"
        if args.device == "auto" and torch.cuda.is_available()
        else "cpu"
        if args.device == "auto"
        else args.device
    )
    amp = device.type == "cuda" and not args.no_amp
    old_dir = Path(args.spatial_dir) / f"fold_{fold}"
    logits = compute_spatial_logits(rows, maps, old_dir, split, device, amp, args.batch_size, args.dropout)
    parts = {part: [r for r in rows if r["Recording_ID"] in set(ids)] for part, ids in split.items()}
    norm = fit_norm(parts["train"], modalities)
    base.save_json(output / "normalization.json", {k: v.tolist() for k, v in norm.items()})
    datasets = {part: build_arrays(pr, modalities, norm, logits) for part, pr in parts.items()}
    loaders = {
        part: DataLoader(dataset, batch_size=args.batch_size, shuffle=False)
        for part, dataset in datasets.items()
    }
    counts = Counter(r["Recording_ID"] for r in parts["train"])
    weights = [1.0 / counts[r["Recording_ID"]] for r in parts["train"]]
    sampler = WeightedRandomSampler(
        weights, len(weights), replacement=True, generator=torch.Generator().manual_seed(args.seed + k)
    )
    train_loader = DataLoader(datasets["train"], batch_size=args.batch_size, sampler=sampler)
    y = {p: np.stack([records[r]["target"] for r in ids]) for p, ids in split.items()}
    counts_pos = y["train"].sum(0)
    pw = np.clip((len(y["train"]) - counts_pos) / np.maximum(counts_pos, 1), 0.5, 5.0)
    pos_weight = torch.tensor(pw, dtype=torch.float32, device=device)
    model = LocalizationFusion(args.dropout).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=1e-3)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-5)
    scaler = torch.amp.GradScaler("cuda", enabled=amp)

    def evaluate(part):
        fresh, old, delta = predict(model, loaders[part], device, amp)
        ids = split[part]
        fresh = base.aggregate(fresh, parts[part], ids)
        old = base.aggregate(old, parts[part], ids)
        p = np.clip(fresh, 1e-7, 1 - 1e-7)
        loss = float(-np.mean(y[part] * np.log(p) + (1 - y[part]) * np.log(1 - p)))
        return fresh, old, loss, base.aggregate(delta, parts[part], ids)

    best_auc, best_loss, stale, history = -math.inf, math.inf, 0, []
    checkpoint_path = output / "best_adc_multimodal_v6.pt"
    print(
        f"Fold {fold}: train={len(split['train'])}, val={len(split['val'])}, "
        f"test={len(split['test'])}; új paraméterek={sum(p.numel() for p in model.parameters()):,}",
        flush=True,
    )
    for epoch in range(args.epochs + 1):
        train_loss = None
        if epoch:
            model.train()
            losses, total = 0.0, 0
            for l, r, s, target in train_loader:
                l, r, s, target = (x.to(device) for x in (l, r, s, target))
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(device_type=device.type, enabled=amp):
                    pred, correction = model(l, r, s)
                    bce = nn.functional.binary_cross_entropy_with_logits(
                        pred.float(), target, pos_weight=pos_weight
                    )
                    loss = bce + args.correction_penalty * correction.float().square().mean()
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
                losses += float(loss.item()) * len(l)
                total += len(l)
            scheduler.step()
            train_loss = losses / total
        val, baseline, val_loss, _ = evaluate("val")
        metrics = base.evaluate_metrics(val, y["val"], 0.5)
        score = metrics["macro_auc"] if metrics["macro_auc"] is not None else -val_loss
        improved = score > best_auc + 1e-5 or (abs(score - best_auc) <= 1e-5 and val_loss < best_loss - 1e-4)
        if improved:
            best_auc, best_loss, stale = score, val_loss, 0
            torch.save(
                {
                    "model_state": model.state_dict(),
                    "fold": fold,
                    "seats": base.SEATS,
                    "epoch": epoch,
                    "spatial_checkpoint": str(old_dir / "best_adc_static_late.pt"),
                    "normalization": {k: v.tolist() for k, v in norm.items()},
                },
                checkpoint_path,
            )
        else:
            stale += 1
        history.append(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "val_loss": val_loss,
                "val_auc": metrics["macro_auc"],
                "val_bal05": metrics["macro_balanced_accuracy"],
                "val_exact05": metrics["exact_seat_match"],
            }
        )
        print(
            f"  epoch {epoch:02d} train={train_loss} val={val_loss:.4f} "
            f"AUC={metrics['macro_auc']} exact@.5={metrics['exact_seat_match']:.3f}"
            + (" best" if improved else ""),
            flush=True,
        )
        if epoch and stale >= args.patience:
            break
    save_csv(output / "training_history.csv", history)
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state"])
    val, _, _, _ = evaluate("val")
    threshold = base.tune_threshold(val, y["val"])
    test, spatial, _, corrections = evaluate("test")
    baseline_metric = base.evaluate_metrics(spatial, y["test"], 0.5)
    metric = base.evaluate_metrics(test, y["test"], 0.5)
    spatial_file = old_dir / "final_metrics.json"
    if spatial_file.exists():
        prior = json.loads(spatial_file.read_text(encoding="utf-8"))["fixed05"]
        for key in previous.METRICS:
            if abs(prior[key] - baseline_metric[key]) > 0.002:
                raise RuntimeError(
                    f"Fold {fold}: a spatial checkpoint újrapredikciója eltér ({key}): "
                    f"{prior[key]} vs {baseline_metric[key]}"
                )
    if int(checkpoint["epoch"]) == 0 and not np.allclose(test, spatial, atol=1e-5):
        raise RuntimeError("Az epoch 0 nem őrzi a spatial predikciókat")
    result = {
        "fold": fold,
        "best_epoch": checkpoint["epoch"],
        "train_n": len(split["train"]),
        "val_n": len(split["val"]),
        "test_n": len(split["test"]),
        "validation_threshold": threshold,
        "spatial_fixed05": baseline_metric,
        "multimodal_fixed05": metric,
        "multimodal_validation_threshold": base.evaluate_metrics(test, y["test"], threshold),
        "delta_vs_spatial": {key: metric[key] - baseline_metric[key] for key in previous.METRICS},
    }
    base.save_json(output / "final_metrics.json", result)
    preds = previous.group_diagnostics(split["test"], test, spatial, records, fold)
    for row, correction in zip(preds, corrections):
        row.update({f"CorrectionLogit_{seat}": float(correction[i]) for i, seat in enumerate(base.SEATS)})
    save_csv(output / "test_predictions_recording.csv", preds)
    print(
        f"Fold {fold} TEST: spatial AUC={baseline_metric['macro_auc']:.3f} "
        f"exact={baseline_metric['exact_seat_match']:.3f} -> "
        f"multimodal AUC={metric['macro_auc']:.3f} exact={metric['exact_seat_match']:.3f}",
        flush=True,
    )
    return result, preds


def main():
    home = Path.home() / "Downloads"
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--csv", default=str(home / "adc_dataset/processed_v3_2_15s/labels_windows.csv"))
    p.add_argument("--npz-dir", default=str(home / "adc_dataset/processed_v3_2_15s"))
    p.add_argument("--spatial-dir", default=str(home / "adc_v5_static_late_cv5"))
    p.add_argument("--output-dir", default=str(home / "adc_v6_occupancy_multimodal_cv5"))
    p.add_argument("--frames", type=int, default=150)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--patience", type=int, default=12)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--learning-rate", type=float, default=2e-4)
    p.add_argument("--dropout", type=float, default=0.25)
    p.add_argument("--correction-penalty", type=float, default=0.01)
    p.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    p.add_argument("--no-amp", action="store_true")
    args = p.parse_args()
    if min(args.epochs, args.patience, args.batch_size, args.frames) < 1:
        p.error("epochs/patience/batch-size/frames: pozitív egész szám szükséges")
    if not 0 <= args.dropout < 1 or args.correction_penalty < 0:
        p.error("dropout 0..1 közötti, correction-penalty nemnegatív legyen")
    out = Path(args.output_dir)
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"A kimeneti mappa nem üres: {out}")
    rows, records, excluded = base.read_manifest(args.csv)
    folds = previous.load_folds(Path(args.spatial_dir) / "folds.json", records)
    print(
        f"ADC V6: {len(records)} recording, {len(rows)} window, kizárt={excluded}, "
        f"fold méretek={[len(f) for f in folds]}",
        flush=True,
    )
    old_pred_file = Path(args.spatial_dir) / "all_folds_test_predictions_recording.csv"
    if not old_pred_file.exists():
        raise FileNotFoundError(f"A régi tesztpredikciók hiányoznak: {old_pred_file}")
    for k in range(5):
        fold_dir = Path(args.spatial_dir) / f"fold_{k + 1}"
        for name in ("best_adc_static_late.pt", "split_recordings.json"):
            if not (fold_dir / name).is_file():
                raise FileNotFoundError(f"Hiányzik: {fold_dir / name}")
    maps = base.prepare_features(
        rows, {f"fold_{i + 1}": v for i, v in enumerate(folds)}, args.npz_dir, "static_dynamic"
    )
    modalities = load_modalities(rows, args.npz_dir, args.frames)
    out.mkdir(parents=True)
    base.save_json(out / "args.json", vars(args))
    base.save_json(out / "folds.json", {f"fold_{i + 1}": fold for i, fold in enumerate(folds)})
    results, predictions = [], []
    for k in range(5):
        result, pred = run_fold(k, folds, rows, records, maps, modalities, args, out)
        results.append(result)
        predictions.extend(pred)
    stats = {}
    for key in previous.METRICS:
        a = np.asarray([r["spatial_fixed05"][key] for r in results])
        b = np.asarray([r["multimodal_fixed05"][key] for r in results])
        stats[key] = {
            "spatial_mean": float(a.mean()),
            "multimodal_mean": float(b.mean()),
            "delta_mean": float((b - a).mean()),
            "delta_per_fold": (b - a).tolist(),
        }
    base.save_json(
        out / "cv_summary.json",
        {
            "folds": 5,
            "recordings": len(predictions),
            "method": "Frozen spatial V5 static-late; ungated liveness(T,R)+resp(R,F,A) correction; "
            "per-fold train normalization; val macro AUC selection; fixed 0.5 test",
            "statistics": stats,
        },
    )
    save_csv(out / "all_folds_test_predictions_recording.csv", predictions)
    types, counts = previous.summarize_groups(predictions)
    # A segédfüggvény oszlopneveit a V6-hoz igazítjuk.
    for table in (types, counts):
        for row in table:
            for key in list(row):
                new_key = key.replace("static_late", "multimodal").replace("baseline", "spatial")
                if new_key != key:
                    row[new_key] = row.pop(key)
    save_csv(out / "cv_by_occupant_type.csv", types)
    save_csv(out / "cv_by_occupancy_count.csv", counts)
    print("Öt fold, felvételszintű teszt, 0.5 küszöb:", flush=True)
    for key, value in stats.items():
        print(
            f"  {key}: spatial {value['spatial_mean']:.3f} -> új {value['multimodal_mean']:.3f} "
            f"(különbség {value['delta_mean']:+.3f})",
            flush=True,
        )
    print(f"Kimenet: {out}", flush=True)


if __name__ == "__main__":
    main()
