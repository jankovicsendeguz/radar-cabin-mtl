#!/usr/bin/env python3
"""A clean occupancy modell ötfoldos tanítása.

Célváltozó: az öt ülés (D, FP, RL, RC, RR) fizikai foglaltsága; az ember, a próbabábu,
a tárgy és a gyerekülés egyaránt foglaltnak számít.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import random
from collections import Counter
from pathlib import Path

import numpy as np
import occupancy_data as data
import torch
from compare_occupancy import compare, summarize
from occupancy_model import initialize_like_original
from occupancy_runtime import bce, build_dataset, predict, recording_rows
from torch import nn
from torch.utils.data import DataLoader, WeightedRandomSampler

ROOT = Path(__file__).resolve().parent


def family_audit(folds, path):
    with Path(path).open() as f:
        families = {r["Recording_ID"]: r["Family"] for r in csv.DictReader(f)}
    result = []
    for k in range(5):
        split = data.make_split(folds, k)
        if set(r for ids in split.values() for r in ids) - set(families):
            raise ValueError("Family map lacks recordings")
        groups = {part: {families[r] for r in ids} for part, ids in split.items()}
        result.append(
            {
                "fold": k + 1,
                "overlaps": {
                    a + "_" + b: sorted(groups[a] & groups[b])
                    for a, b in [("train", "val"), ("train", "test"), ("val", "test")]
                },
            }
        )
    return result


def train_fold(k, folds, rows, records, maps, modalities, args, out):
    split = data.make_split(folds, k)
    fold = k + 1
    output = out / f"fold_{fold}"
    output.mkdir()
    data.save_json(output / "split_recordings.json", split)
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
    parts = {p: [r for r in rows if r["Recording_ID"] in set(ids)] for p, ids in split.items()}
    md, sd = data.fit_normalization(parts["train"], {n: x[2:] for n, x in maps.items()})
    ms, ss = data.fit_normalization(parts["train"], {n: x[:2] for n, x in maps.items()})
    mean, std = np.r_[ms, md], np.r_[ss, sd]
    norm = data.fit_norm(parts["train"], modalities)
    normalization = {
        "spatial_mean": mean.tolist(),
        "spatial_std": std.tolist(),
        **{n: v.tolist() for n, v in norm.items()},
    }
    data.save_json(output / "normalization.json", normalization)
    datasets = {p: build_dataset(rr, maps, modalities, norm, mean, std) for p, rr in parts.items()}
    loaders = {p: DataLoader(ds, batch_size=args.batch_size, shuffle=False) for p, ds in datasets.items()}
    counts = Counter(r["Recording_ID"] for r in parts["train"])
    sampler = WeightedRandomSampler(
        [1.0 / counts[r["Recording_ID"]] for r in parts["train"]],
        len(parts["train"]),
        replacement=True,
        generator=torch.Generator().manual_seed(args.seed + k),
    )
    train_loader = DataLoader(datasets["train"], batch_size=args.batch_size, sampler=sampler)
    targets = {p: np.stack([records[r]["target"] for r in ids]) for p, ids in split.items()}
    positives = targets["train"].sum(0)
    pw = torch.tensor(
        np.clip((len(targets["train"]) - positives) / np.maximum(positives, 1), 0.5, 5.0),
        dtype=torch.float32,
        device=device,
    )
    model = initialize_like_original(args.dropout).to(device)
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
            + list(model.joint_occupancy.parameters()),
            "lr": args.new_lr,
        },
        {"params": list(model.grid_readout.parameters()), "lr": args.attention_lr},
    ]
    optimizer = torch.optim.AdamW(groups, weight_decay=1e-3)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-6)
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    # Kezdeti forward, mint az eredeti V11-ben; a véletlengenerátor állapota miatt marad.
    model.eval()
    initial = next(iter(loaders["train"]))
    if not torch.count_nonzero(model.grid_readout.linear.weight).item() == 0:
        raise RuntimeError("Grid residual must start zero")
    with torch.inference_mode():
        check = model(*(x.to(device) for x in initial[:4]))
        if not torch.isfinite(check).all():
            raise ValueError("Nonfinite initial logits")
    best_score, best_loss, stale = -math.inf, math.inf, 0
    history, model_path = [], output / "best_adc_v11_occupancy_only.pt"
    print(
        f"Fold {fold}: train/val/test={len(split['train'])}/{len(split['val'])}/{len(split['test'])}; "
        f"params={sum(p.numel() for p in model.parameters())}; pos_weight={pw.tolist()}",
        flush=True,
    )

    def evaluate(part):
        win = predict(model, loaders[part], device, amp)
        p = data.aggregate(win, parts[part], split[part])
        return p, win, bce(p, targets[part])

    # A 0. epoch (tanítás előtti állapot) is kiválasztható.
    for epoch in range(args.epochs + 1):
        train_loss = None
        if epoch:
            model.train()
            total, n = 0.0, 0
            for d, s, l, r, y in train_loader:
                d, s, l, r, y = (v.to(device) for v in (d, s, l, r, y))
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(device_type=device.type, enabled=amp):
                    logits = model(d, s, l, r)
                    loss = nn.functional.binary_cross_entropy_with_logits(logits.float(), y, pos_weight=pw)
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
                total += loss.detach().item() * len(d)
                n += len(d)
            scheduler.step()
            train_loss = total / n
        val_p, _, val_loss = evaluate("val")
        m = data.evaluate_metrics(val_p, targets["val"], 0.5)
        score = m["macro_auc"] if m["macro_auc"] is not None else -val_loss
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
                    "seats": data.SEATS,
                    "architecture": "V11_global_plus_fullgrid_occupancy_only",
                    "normalization": normalization,
                    "args": vars(args),
                    "split": split,
                    "threshold": 0.5,
                    "initialization": "same_seed_common_weights_as_original_V11_no_pretrained_checkpoint",
                    "selection": "validation occupancy macro AUC, occupancy BCE tie-break",
                },
                model_path,
            )
        else:
            stale += 1
        history.append(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "val_loss": val_loss,
                "occ_auc": m["macro_auc"],
                "occ_bal05": m["macro_balanced_accuracy"],
                "occ_exact05": m["exact_seat_match"],
                "lr": optimizer.param_groups[0]["lr"],
            }
        )
        print(
            f"  ep {epoch:02d}: train={train_loss} val={val_loss:.4f} "
            f"occ_auc={m['macro_auc']} occ_exact={m['exact_seat_match']:.3f}" + (" best" if improved else ""),
            flush=True,
        )
        if epoch and stale >= args.patience:
            break
    data.save_csv(output / "training_history.csv", history)
    checkpoint = torch.load(model_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state"])
    for part in ("val", "test"):
        p, win, loss = evaluate(part)
        prediction_rows = recording_rows(split[part], p, records, fold)
        data.save_csv(output / f"{part}_predictions_recording.csv", prediction_rows)
        wr = []
        for row, prob in zip(parts[part], win):
            wr.append(
                {
                    "Recording_ID": row["Recording_ID"],
                    "Filename": row["Filename"],
                    **{f"OccProb_{s}": float(prob[i]) for i, s in enumerate(data.SEATS)},
                }
            )
        data.save_csv(output / f"{part}_predictions_window.csv", wr)
        m = data.evaluate_metrics(p, targets[part], 0.5)
        data.save_json(output / f"{part}_metrics.json", {"occupancy_fixed05": m, "bce": loss})
        data.save_csv(
            output / f"{part}_seat_metrics.csv", [{"seat": s, **sm} for s, sm in m["per_seat"].items()]
        )
        if part == "test":
            test_predictions, test_metrics = prediction_rows, m
    data.save_json(
        output / "model_resources.json",
        {
            "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
            "total_parameters": sum(p.numel() for p in model.parameters()),
            "checkpoint_file_bytes": model_path.stat().st_size,
            "checkpoint_scope": "weights + normalization + args + split; no optimizer state",
        },
    )
    model.cpu()
    del model, optimizer
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return test_metrics, test_predictions


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--csv", default=str(ROOT.parent / "data/labels_windows.csv"))
    p.add_argument("--npz-dir", default=str(ROOT.parent / "data/processed_v3_3_static3d"))
    p.add_argument("--folds-json", default=str(ROOT.parent / "data/folds.json"))
    p.add_argument("--output-dir", default=str(ROOT / "runs/v11_occupancy_only_cv5"))
    p.add_argument("--frames", type=int, default=150)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--epochs", type=int, default=80)
    p.add_argument("--patience", type=int, default=15)
    p.add_argument("--batch-size", type=int, default=24)
    p.add_argument("--spatial-lr", type=float, default=2e-4)
    p.add_argument("--new-lr", type=float, default=2e-4)
    p.add_argument(
        "--attention-lr", type=float, default=2e-4, help="Retained full-grid LR; original group name"
    )
    p.add_argument("--dropout", type=float, default=0.2)
    p.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    p.add_argument("--no-amp", action="store_true")
    p.add_argument("--baseline-predictions", default=str(ROOT / "reference/original_predictions.csv"))
    p.add_argument("--family-map", default=str(ROOT.parent / "data/families_used.csv"))
    p.add_argument(
        "--skip-profile", action="store_true", help="Skip resource timing, not training or metrics"
    )
    args = p.parse_args()
    if (
        min(args.epochs, args.patience, args.batch_size, args.frames) < 1
        or min(args.spatial_lr, args.new_lr, args.attention_lr) <= 0
        or not 0 <= args.dropout < 1
    ):
        p.error("Invalid training arguments")
    out = Path(args.output_dir).resolve()
    if any(
        out == Path(x).resolve() or out in Path(x).resolve().parents
        for x in (args.csv, args.npz_dir, args.folds_json)
    ):
        p.error("Output may not contain input files/directories")
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"Output is not empty: {out}")
    rows, records, excluded = data.read_manifest(args.csv)
    folds = data.load_folds(args.folds_json, records)
    audit = family_audit(folds, args.family_map)
    print(
        f"Clean V11 physical occupancy: {len(records)} recordings / {len(rows)} windows; excluded={excluded}",
        flush=True,
    )
    if any(any(x["overlaps"].values()) for x in audit):
        print(
            "A foldok között van családszintű átfedés.",
            flush=True,
        )
    maps = data.prepare_features_v33_elevation_split(
        rows, {f"fold_{i + 1}": ids for i, ids in enumerate(folds)}, args.npz_dir
    )
    modalities = data.load_modalities(rows, args.npz_dir, args.frames)
    out.mkdir(parents=True)
    data.save_json(out / "args.json", vars(args))
    data.save_json(out / "folds.json", {f"fold_{i + 1}": ids for i, ids in enumerate(folds)})
    files = [
        Path(args.csv),
        Path(args.folds_json),
        *ROOT.glob("*.py"),
        *(ROOT / "original_reference").glob("*.py"),
    ]
    data.save_json(
        out / "provenance.json",
        {
            "files_sha256": {str(f): hashlib.sha256(f.read_bytes()).hexdigest() for f in files},
            "exploratory_reused_development_folds": True,
            "family_audit": audit,
            "feature_fingerprints": dict(Counter(r.get("Processing_Fingerprint", "") for r in rows)),
            "torch": torch.__version__,
            "numpy": np.__version__,
            "cuda": torch.version.cuda,
            "cudnn": torch.backends.cudnn.version(),
            "cudnn_deterministic": torch.backends.cudnn.deterministic,
            "cudnn_benchmark": torch.backends.cudnn.benchmark,
            "augmentation": "none, same as original V11",
            "changes": [
                "occupancy BCE only",
                "remove living reinforcement",
                "remove auxiliary heads/gate/losses",
                "checkpoint score no longer includes living AUC; BCE tie-break occupancy only",
            ],
            "kept": [
                "all four occupancy input branches",
                "global occupancy logits",
                "zero-initialized full-grid readout",
                "same common initial weights and construction RNG as original",
                "epoch zero selection",
                "legacy split/sampler/LR/threshold/metrics",
            ],
        },
    )
    results, all_predictions = [], []
    for k in range(5):
        result, predictions = train_fold(k, folds, rows, records, maps, modalities, args, out)
        results.append(result)
        all_predictions.extend(predictions)
    if Counter(r["Recording_ID"] for r in all_predictions) != Counter({r: 1 for r in records}):
        raise RuntimeError("OOF recording coverage failed")
    predictions_path = out / "all_folds_test_predictions_recording.csv"
    data.save_csv(predictions_path, all_predictions)
    summary = summarize(all_predictions)
    summary.update(
        {
            "recordings": len(all_predictions),
            "task": "physical_occupancy",
            "exploratory_reused_test_folds": True,
        }
    )
    data.save_json(out / "cv_summary.json", summary)
    baseline = Path(args.baseline_predictions)
    if baseline.is_file():
        try:
            compare(baseline, predictions_path, out / "comparison_with_original.json")
        except ValueError as e:
            data.save_json(out / "comparison_refused.json", {"reason": str(e)})
    if not args.skip_profile:
        from profile_resources import profile_pair

        try:
            profile_pair(
                out / "resource_comparison.json",
                args.device,
                args.frames,
                amp=not args.no_amp,
                dropout=args.dropout,
            )
        except Exception as error:
            data.save_json(
                out / "resource_measurement_unavailable.json",
                {"type": type(error).__name__, "reason": str(error)},
            )
            print(f"Resource measurement unavailable; saved CV results remain valid: {error}", flush=True)
    print(
        json.dumps({"pooled_oof": summary["pooled_oof"], "fold_mean": summary["fold_mean"]}, indent=2),
        flush=True,
    )
    print(f"FINISHED: {out}", flush=True)


if __name__ == "__main__":
    main()
