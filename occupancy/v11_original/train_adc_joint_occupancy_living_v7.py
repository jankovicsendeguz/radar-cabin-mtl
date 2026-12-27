#!/usr/bin/env python3
"""ADC V7: fizikai foglaltság és élő jelenlét közös tanítása öt ülésre.

A két térbeli CNN a V5 azonos foldhoz tartozó checkpointjából indul, de tovább tanul.
A living fej csak a liveness és a légzési encoderből dolgozik.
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
import train_adc_occupancy_multimodal_v6 as data_helpers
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


def living_label(row):
    expected = np.asarray([int(t == "human") for t in row["types"]], dtype=np.float32)
    for i, seat in enumerate(base.SEATS):
        actual = str(row.get("Live_" + seat, "")).strip().lower()
        if actual not in ("0", "1") or int(actual) != int(expected[i]):
            raise ValueError(f"{row['Recording_ID']} / {seat}: Live_* és Seat_* címke ütközik")
    return expected


def build_dataset(rows, spatial, modalities, norm, mean, std):
    dynamic, static, live, resp, occupied, living = ([] for _ in range(6))
    for row in rows:
        filename = row["Filename"]
        raw = np.clip((spatial[filename] - mean[:, None, None]) / std[:, None, None], -8.0, 8.0).astype(
            np.float32
        )
        l, mask, r = modalities[filename]
        norm_l = np.clip((l - norm["liveness_mean"]) / norm["liveness_std"], -8.0, 8.0).copy()
        norm_l[~mask] = 0
        norm_r = np.clip(
            (r - norm["resp_mean"][:, None, None, None]) / norm["resp_std"][:, None, None, None], -8.0, 8.0
        )
        dynamic.append(raw[2:])
        static.append(raw[:2])
        live.append(norm_l[None])
        resp.append(norm_r)
        occupied.append(row["target"])
        living.append(row["live_target"])
    return TensorDataset(
        *(
            torch.from_numpy(np.stack(x).astype(np.float32))
            for x in (dynamic, static, live, resp, occupied, living)
        )
    )


class JointNet(nn.Module):
    def __init__(self, dropout):
        super().__init__()
        dyn, sta = base.build_model(torch, 2, dropout), base.build_model(torch, 2, dropout)
        self.dynamic_body, self.dynamic_head = nn.Sequential(*list(dyn.children())[:-1]), dyn[-1]
        self.static_body, self.static_head = nn.Sequential(*list(sta.children())[:-1]), sta[-1]
        self.liveness = nn.Sequential(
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
        self.respiration = nn.Sequential(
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
        self.modal_occupancy = nn.Linear(64, 5)
        self.joint_occupancy = nn.Sequential(
            nn.Linear(64 + 64 + 32 + 32, 64), nn.GELU(), nn.Dropout(dropout), nn.Linear(64, 5)
        )
        self.living_head = nn.Sequential(nn.Linear(64, 48), nn.GELU(), nn.Dropout(dropout), nn.Linear(48, 5))
        for layer in (self.modal_occupancy, self.joint_occupancy[-1]):
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)

    def load_spatial(self, checkpoint, dropout):
        prior = previous.StaticResidual(base.build_model(torch, 2, dropout), dropout)
        prior.load_state_dict(checkpoint["model_state"])
        self.dynamic_body.load_state_dict(nn.Sequential(*list(prior.dynamic.children())[:-1]).state_dict())
        self.static_body.load_state_dict(nn.Sequential(*list(prior.static.children())[:-1]).state_dict())
        self.dynamic_head.load_state_dict(prior.dynamic[-1].state_dict())
        # A korábbi statikus kapu szorzóját a fej súlyaiba olvasztjuk.
        gate = torch.sigmoid(prior.static_gate_logit.detach())
        with torch.no_grad():
            self.static_head.weight.copy_(prior.static[-1].weight * gate[:, None])
            self.static_head.bias.copy_(prior.static[-1].bias * gate)

    def forward(self, dynamic, static, liveness, respiration):
        d = self.dynamic_body(dynamic)
        s = self.static_body(static)
        l = self.liveness(liveness)
        r = self.respiration(respiration)
        modalities = torch.cat((l, r), dim=1)
        occ = (
            self.dynamic_head(d)
            + self.static_head(s)
            + self.modal_occupancy(modalities)
            + self.joint_occupancy(torch.cat((d, s, l, r), dim=1))
        )
        living = self.living_head(modalities)
        return occ, living


def run_predictions(model, loader, device, amp):
    model.eval()
    p_occ, p_live = [], []
    with torch.inference_mode():
        for d, s, l, r, _, _ in loader:
            with torch.autocast(device_type=device.type, enabled=amp):
                o, v = model(d.to(device), s.to(device), l.to(device), r.to(device))
            p_occ.append(torch.sigmoid(o.float()).cpu().numpy())
            p_live.append(torch.sigmoid(v.float()).cpu().numpy())
    return np.concatenate(p_occ), np.concatenate(p_live)


def train_fold(k, folds, rows, records, maps, modalities, args, output):
    fold = k + 1
    split = previous.make_split(folds, k)
    fold_out = output / f"fold_{fold}"
    fold_out.mkdir()
    base.save_json(fold_out / "split_recordings.json", split)
    prior_dir = Path(args.spatial_dir) / f"fold_{fold}"
    if json.loads((prior_dir / "split_recordings.json").read_text(encoding="utf-8")) != split:
        raise ValueError(f"Fold {fold}: a korábbi spatial split nem egyezik")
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
    checkpoint = torch.load(prior_dir / "best_adc_static_late.pt", map_location="cpu", weights_only=False)
    if int(checkpoint["fold"]) != fold or tuple(checkpoint["seats"]) != base.SEATS:
        raise ValueError(f"Fold {fold}: régi spatial checkpoint hibás fold/üléssorrend")
    old_norm = checkpoint["normalization"]
    if old_norm["dynamic"]["channels"] != ["dynamic_mean_dB", "dynamic_std_dB"]:
        raise ValueError(f"Fold {fold}: dynamic csatornasorrend eltér")
    mean = np.asarray([*old_norm["static_mean"], *old_norm["dynamic"]["mean"]], dtype=np.float32)
    std = np.asarray([*old_norm["static_std"], *old_norm["dynamic"]["std"]], dtype=np.float32)
    if mean.shape != (4,) or std.shape != (4,) or not (std > 0).all():
        raise ValueError(f"Fold {fold}: hibás spatial normalizáció")
    parts = {name: [r for r in rows if r["Recording_ID"] in set(ids)] for name, ids in split.items()}
    # Egyeznie kell a korábbi, tanítórészből számolt normalizációval.
    md, sd = base.fit_normalization(parts["train"], {n: x[2:] for n, x in maps.items()})
    ms, ss = base.fit_normalization(parts["train"], {n: x[:2] for n, x in maps.items()})
    if not (
        np.allclose(md, mean[2:], atol=1e-4, rtol=1e-5)
        and np.allclose(sd, std[2:], atol=1e-4, rtol=1e-5)
        and np.allclose(ms, mean[:2], atol=1e-4, rtol=1e-5)
        and np.allclose(ss, std[:2], atol=1e-4, rtol=1e-5)
    ):
        raise ValueError(f"Fold {fold}: a checkpoint nem ebből a train halmazból készült")
    norm = data_helpers.fit_norm(parts["train"], modalities)
    base.save_json(fold_out / "normalization.json", {key: value.tolist() for key, value in norm.items()})
    data = {name: build_dataset(rr, maps, modalities, norm, mean, std) for name, rr in parts.items()}
    loaders = {
        name: DataLoader(dataset, batch_size=args.batch_size, shuffle=False) for name, dataset in data.items()
    }
    counts = Counter(r["Recording_ID"] for r in parts["train"])
    sample_weights = [1.0 / counts[r["Recording_ID"]] for r in parts["train"]]
    sampler = WeightedRandomSampler(
        sample_weights,
        len(sample_weights),
        replacement=True,
        generator=torch.Generator().manual_seed(args.seed + k),
    )
    loader_train = DataLoader(data["train"], batch_size=args.batch_size, sampler=sampler)
    y_occ = {p: np.stack([records[r]["target"] for r in ids]) for p, ids in split.items()}
    y_live = {p: np.stack([records[r]["live_target"] for r in ids]) for p, ids in split.items()}
    for seat, present in zip(base.SEATS, y_live["train"].sum(0)):
        if present < 1:
            raise ValueError(f"Fold {fold}: {seat} élő pozitív minta hiányzik")

    def weight(target):
        positive = target.sum(0)
        return torch.tensor(
            np.clip((len(target) - positive) / np.maximum(positive, 1), 0.5, 5.0),
            dtype=torch.float32,
            device=device,
        )

    pw_occ, pw_live = weight(y_occ["train"]), weight(y_live["train"])
    model = JointNet(args.dropout)
    model.load_spatial(checkpoint, args.dropout)
    model.to(device)
    # Az átvett súlyoknak ugyanazt a kezdő kimenetet kell adniuk.
    model.eval()
    initial = next(iter(loaders["train"]))
    with torch.inference_mode():
        d0, s0, l0, r0 = (x.to(device) for x in initial[:4])
        first_occ, _ = model(d0, s0, l0, r0)
        old = previous.StaticResidual(base.build_model(torch, 2, args.dropout), args.dropout)
        old.load_state_dict(checkpoint["model_state"])
        old.to(device).eval()
        _, old_occ = old(d0, s0)
        if not torch.allclose(first_occ.float(), old_occ.float(), atol=2e-5, rtol=2e-5):
            raise RuntimeError(f"Fold {fold}: a gate nélküli init nem reprodukálja a régi spatial modellt")
        del old
    groups = [
        {
            "params": list(model.dynamic_body.parameters())
            + list(model.dynamic_head.parameters())
            + list(model.static_body.parameters())
            + list(model.static_head.parameters()),
            "lr": args.spatial_lr,
        },
        {
            "params": list(model.liveness.parameters())
            + list(model.respiration.parameters())
            + list(model.modal_occupancy.parameters())
            + list(model.joint_occupancy.parameters())
            + list(model.living_head.parameters()),
            "lr": args.new_lr,
        },
    ]
    optimizer = torch.optim.AdamW(groups, weight_decay=1e-3)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-6)
    scaler = torch.amp.GradScaler("cuda", enabled=amp)

    def evaluate(part):
        win_occ, win_live = run_predictions(model, loaders[part], device, amp)
        p_occ = base.aggregate(win_occ, parts[part], split[part])
        p_live = base.aggregate(win_live, parts[part], split[part])

        def bce(p, y):
            p = np.clip(p, 1e-7, 1 - 1e-7)
            return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))

        val_loss = bce(p_occ, y_occ[part]) + args.living_weight * bce(p_live, y_live[part])
        return p_occ, p_live, val_loss

    best_score, best_loss, stale, history = -math.inf, math.inf, 0, []
    model_file = fold_out / "best_adc_joint_v7.pt"
    print(
        f"Fold {fold}: train/val/test={len(split['train'])}/{len(split['val'])}/"
        f"{len(split['test'])}; train human-seats={y_live['train'].sum(0).astype(int).tolist()}",
        flush=True,
    )
    for epoch in range(args.epochs + 1):
        train_loss = None
        if epoch:
            model.train()
            loss_sum = n = 0
            for d, s, l, r, occ, living in loader_train:
                d, s, l, r, occ, living = (x.to(device) for x in (d, s, l, r, occ, living))
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(device_type=device.type, enabled=amp):
                    occ_out, live_out = model(d, s, l, r)
                    occ_loss = nn.functional.binary_cross_entropy_with_logits(
                        occ_out.float(), occ, pos_weight=pw_occ
                    )
                    live_loss = nn.functional.binary_cross_entropy_with_logits(
                        live_out.float(), living, pos_weight=pw_live
                    )
                    loss = occ_loss + args.living_weight * live_loss
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
                loss_sum += loss.detach().item() * len(d)
                n += len(d)
            scheduler.step()
            train_loss = loss_sum / n
        val_occ, val_live, val_loss = evaluate("val")
        om = base.evaluate_metrics(val_occ, y_occ["val"], 0.5)
        lm = base.evaluate_metrics(val_live, y_live["val"], 0.5)
        oa, la = om["macro_auc"], lm["macro_auc"]
        score = (oa if oa is not None else -val_loss) + args.selection_living_weight * (la or 0.0)
        improved = score > best_score + 1e-5 or (
            abs(score - best_score) <= 1e-5 and val_loss < best_loss - 1e-4
        )
        if improved:
            best_score, best_loss, stale = score, val_loss, 0
            torch.save(
                {
                    "model_state": model.state_dict(),
                    "fold": fold,
                    "seats": base.SEATS,
                    "epoch": epoch,
                    "spatial_checkpoint": str(prior_dir / "best_adc_static_late.pt"),
                    "normalization": {key: value.tolist() for key, value in norm.items()},
                },
                model_file,
            )
        else:
            stale += 1
        history.append(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "val_loss": val_loss,
                "occ_auc": oa,
                "occ_bal05": om["macro_balanced_accuracy"],
                "occ_exact05": om["exact_seat_match"],
                "living_auc": la,
                "living_exact05": lm["exact_seat_match"],
            }
        )
        print(
            f"  ep {epoch:02d}: train={train_loss} val={val_loss:.4f} "
            f"occ_auc={oa} occ_exact={om['exact_seat_match']:.3f} living_auc={la}"
            + (" best" if improved else ""),
            flush=True,
        )
        if epoch and stale >= args.patience:
            break
    save_csv(fold_out / "training_history.csv", history)
    winner = torch.load(model_file, map_location=device, weights_only=False)
    model.load_state_dict(winner["model_state"])
    val_occ, val_live, _ = evaluate("val")
    occ_threshold = base.tune_threshold(val_occ, y_occ["val"])
    live_threshold = base.tune_threshold(val_live, y_live["val"])
    test_occ, test_live, _ = evaluate("test")
    old_metric = json.loads((prior_dir / "final_metrics.json").read_text(encoding="utf-8"))["fixed05"]
    metrics = {
        "fold": fold,
        "best_epoch": winner["epoch"],
        "test_n": len(split["test"]),
        "spatial_fixed05": old_metric,
        "occupancy_fixed05": base.evaluate_metrics(test_occ, y_occ["test"], 0.5),
        "living_fixed05": base.evaluate_metrics(test_live, y_live["test"], 0.5),
        "occ_val_threshold": occ_threshold,
        "living_val_threshold": live_threshold,
        "occupancy_calibrated": base.evaluate_metrics(test_occ, y_occ["test"], occ_threshold),
        "living_calibrated": base.evaluate_metrics(test_live, y_live["test"], live_threshold),
    }
    base.save_json(fold_out / "final_metrics.json", metrics)
    predictions = []
    for rid, po, pl, yo, yl in zip(split["test"], test_occ, test_live, y_occ["test"], y_live["test"]):
        rec = records[rid]
        item = {
            "fold": fold,
            "Recording_ID": rid,
            "Dataset": rec.get("Dataset", ""),
            "Scenario_ID": rec.get("Scenario_ID", ""),
            "true_count": int(yo.sum()),
            "pred_count": int((po >= 0.5).sum()),
            "occ_exact05": int(np.array_equal(po >= 0.5, yo.astype(bool))),
            "living_exact05": int(np.array_equal(pl >= 0.5, yl.astype(bool))),
        }
        for i, seat in enumerate(base.SEATS):
            item.update(
                {
                    f"Type_{seat}": rec["types"][i],
                    f"OccTrue_{seat}": int(yo[i]),
                    f"OccProb_{seat}": float(po[i]),
                    f"OccPred05_{seat}": int(po[i] >= 0.5),
                    f"LiveTrue_{seat}": int(yl[i]),
                    f"LiveProb_{seat}": float(pl[i]),
                    f"LivePred05_{seat}": int(pl[i] >= 0.5),
                }
            )
        predictions.append(item)
    save_csv(fold_out / "test_predictions_recording.csv", predictions)
    print(
        f"Fold {fold} TEST: spatial occ exact={old_metric['exact_seat_match']:.3f} -> "
        f"joint={metrics['occupancy_fixed05']['exact_seat_match']:.3f}; "
        f"living AUC={metrics['living_fixed05']['macro_auc']}",
        flush=True,
    )
    return metrics, predictions


def main():
    home = Path.home() / "Downloads"
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--csv", default=str(home / "adc_dataset/processed_v3_2_15s/labels_windows.csv"))
    p.add_argument("--npz-dir", default=str(home / "adc_dataset/processed_v3_2_15s"))
    p.add_argument("--spatial-dir", default=str(home / "adc_v5_static_late_cv5"))
    p.add_argument("--output-dir", default=str(home / "adc_v7_joint_occupancy_living_cv5"))
    p.add_argument("--frames", type=int, default=150)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--patience", type=int, default=12)
    p.add_argument("--batch-size", type=int, default=24)
    p.add_argument("--spatial-lr", type=float, default=2e-5)
    p.add_argument("--new-lr", type=float, default=2e-4)
    p.add_argument("--dropout", type=float, default=0.2)
    p.add_argument("--living-weight", type=float, default=0.5)
    p.add_argument("--selection-living-weight", type=float, default=0.25)
    p.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    p.add_argument("--no-amp", action="store_true")
    args = p.parse_args()
    if (
        min(args.epochs, args.patience, args.batch_size, args.frames) < 1
        or min(args.spatial_lr, args.new_lr, args.living_weight) <= 0
    ):
        p.error("Érvénytelen epochs, patience, batch-size, frames vagy learning-rate")
    if args.selection_living_weight < 0 or not 0 <= args.dropout < 1:
        p.error("Érvénytelen selection-living-weight vagy dropout")
    out = Path(args.output_dir)
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"A kimeneti mappa nem üres: {out}")
    rows, records, excluded = base.read_manifest(args.csv)
    for r in rows:
        r["live_target"] = living_label(r)
    for rid, row in records.items():
        row["live_target"] = living_label(row)
    folds = previous.load_folds(Path(args.spatial_dir) / "folds.json", records)
    for k in range(1, 6):
        folder = Path(args.spatial_dir) / f"fold_{k}"
        for filename in ("best_adc_static_late.pt", "split_recordings.json", "final_metrics.json"):
            if not (folder / filename).is_file():
                raise FileNotFoundError(f"Hiányzó korábbi fold fájl: {folder / filename}")
    print(f"V7 joint: {len(records)} felvétel / {len(rows)} ablak, kizárva={excluded}", flush=True)
    maps = base.prepare_features(
        rows, {f"fold_{i + 1}": ids for i, ids in enumerate(folds)}, args.npz_dir, "static_dynamic"
    )
    modalities = data_helpers.load_modalities(rows, args.npz_dir, args.frames)
    out.mkdir(parents=True)
    base.save_json(out / "args.json", vars(args))
    base.save_json(out / "folds.json", {f"fold_{i + 1}": ids for i, ids in enumerate(folds)})
    results, all_predictions = [], []
    for i in range(5):
        result, predictions = train_fold(i, folds, rows, records, maps, modalities, args, out)
        results.append(result)
        all_predictions.extend(predictions)
    stats = {}
    for task, key in (
        ("spatial_occupancy", "spatial_fixed05"),
        ("joint_occupancy", "occupancy_fixed05"),
        ("joint_living", "living_fixed05"),
    ):
        stats[task] = {
            metric: float(np.mean([r[key][metric] for r in results]))
            for metric in ("macro_auc", "macro_balanced_accuracy", "exact_seat_match", "count_mae")
            if all(r[key][metric] is not None for r in results)
        }
    base.save_json(
        out / "cv_summary.json",
        {
            "recordings": len(all_predictions),
            "method": "trainable spatial + liveness + resp, joint occupancy and living; no gate",
            "metrics": stats,
        },
    )
    save_csv(out / "all_folds_test_predictions_recording.csv", all_predictions)
    by_type = []
    for seat in (*base.SEATS, "ALL"):
        seats = base.SEATS if seat == "ALL" else (seat,)
        for typ in base.OCCUPANTS:
            examples = [(r, s) for r in all_predictions for s in seats if r[f"Type_{s}"] == typ]
            if not examples:
                continue
            occ_hits = sum(r[f"OccTrue_{s}"] == r[f"OccPred05_{s}"] for r, s in examples)
            live_hits = sum(r[f"LiveTrue_{s}"] == r[f"LivePred05_{s}"] for r, s in examples)
            by_type.append(
                {
                    "seat": seat,
                    "occupant_type": typ,
                    "support": len(examples),
                    "occupancy_correct": occ_hits,
                    "living_correct": live_hits,
                    "occupancy_accuracy": occ_hits / len(examples),
                    "living_accuracy": live_hits / len(examples),
                    "living_false_positive": sum(
                        r[f"LiveTrue_{s}"] == 0 and r[f"LivePred05_{s}"] == 1 for r, s in examples
                    ),
                }
            )
    save_csv(out / "cv_by_occupant_type.csv", by_type)
    print("Felvételszintű öt fold, 0.5 küszöb:", json.dumps(stats, indent=2), flush=True)
    print(f"Kimenet: {out}", flush=True)


if __name__ == "__main__":
    main()
