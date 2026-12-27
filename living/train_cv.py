#!/usr/bin/env python3
"""A clean living modell ötfoldos tanítása.

A teszt-kiértékelés csak azután indul, hogy mind az öt fold modellje ki lett választva.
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

import common
import numpy as np
import torch
from dataset import LivingWindows, fit_normalization, load_cache, read_labels, serialize_norm
from metrics import compare_reference, evaluate, prediction_rows, summarize
from model import LivingSeatNet
from torch import nn
from torch.utils.data import DataLoader, WeightedRandomSampler

ROOT = Path(__file__).resolve().parent


def choose_device(name):
    return torch.device(
        "cuda" if name == "auto" and torch.cuda.is_available() else "cpu" if name == "auto" else name
    )


def family_audit(folds, path):
    with Path(path).open() as f:
        rr = list(csv.DictReader(f))
    fam = {r["Recording_ID"]: r["Family"] for r in rr}
    if len(fam) != len(rr):
        raise ValueError("Duplicate family mapping")
    result = []
    for k in range(5):
        split = common.make_split(folds, k)
        if {r for ids in split.values() for r in ids} - set(fam):
            raise ValueError("Family map lacks recordings")
        groups = {p: {fam[r] for r in ids} for p, ids in split.items()}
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


def infer(model, loader, device, amp):
    model.eval()
    result = []
    with torch.inference_mode():
        for d, r, mask, _ in loader:
            with torch.autocast(device_type=device.type, enabled=amp):
                logit = model(d.to(device), r.to(device), mask.to(device))
            result.append(logit.float().sigmoid().cpu().numpy())
    return np.concatenate(result)


def bce(p, y):
    p = np.clip(p, 1e-7, 1 - 1e-7)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def loader_for(rows, cache, norm, batch_size):
    return DataLoader(LivingWindows(rows, cache, norm), batch_size=batch_size, shuffle=False, num_workers=0)


def train_fold(k, folds, rows, records, cache, args, out):
    split = common.make_split(folds, k)
    folder = out / f"fold_{k + 1}"
    folder.mkdir()
    common.save_json(folder / "split_recordings.json", split)
    seed = args.seed + k
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    device = choose_device(args.device)
    amp = device.type == "cuda" and not args.no_amp
    parts = {p: [r for r in rows if r["Recording_ID"] in set(ids)] for p, ids in split.items()}
    norm = fit_normalization(parts["train"], cache)
    norm_json = serialize_norm(norm)
    common.save_json(folder / "normalization.json", {**norm_json, "fitted_recording_ids": split["train"]})
    y = {p: np.stack([records[r]["living_target"] for r in ids]) for p, ids in split.items()}
    types = {p: np.array([records[r]["types"] for r in ids]) for p, ids in split.items()}
    positive = y["train"].sum(0)
    negative = len(y["train"]) - positive
    if np.any(positive == 0) or np.any(negative == 0):
        raise ValueError(f"Fold {k + 1}: both train classes required for every seat")
    pos_weight = torch.tensor(np.clip(negative / positive, 0.5, 5.0), dtype=torch.float32, device=device)
    common.save_json(
        folder / "support.json",
        {
            p: {
                "recordings": len(y[p]),
                "human": y[p].sum(0).tolist(),
                "negative": (len(y[p]) - y[p].sum(0)).tolist(),
            }
            for p in split
        },
    )
    counts = Counter(r["Recording_ID"] for r in parts["train"])
    sampler = WeightedRandomSampler(
        [1.0 / counts[r["Recording_ID"]] for r in parts["train"]],
        len(parts["train"]),
        replacement=True,
        generator=torch.Generator().manual_seed(seed),
    )
    train_loader = DataLoader(
        LivingWindows(parts["train"], cache, norm), batch_size=args.batch_size, sampler=sampler, num_workers=0
    )
    val_loader = loader_for(parts["val"], cache, norm, args.batch_size)
    model = LivingSeatNet(args.dropout).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=1e-6)
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    best, best_loss, stale = -math.inf, math.inf, 0
    ckpt_path = folder / "best_living_only.pt"
    hist = []
    print(
        f"Fold {k + 1}: train/val/test={len(split['train'])}/{len(split['val'])}/{len(split['test'])}; "
        f"params={sum(p.numel() for p in model.parameters())}; train human={positive.tolist()}",
        flush=True,
    )
    for epoch in range(args.epochs + 1):
        training_loss = None
        if epoch:
            model.train()
            total, n = 0.0, 0
            for d, r, mask, target in train_loader:
                d, r, mask, target = (x.to(device) for x in (d, r, mask, target))
                opt.zero_grad(set_to_none=True)
                with torch.autocast(device_type=device.type, enabled=amp):
                    logit = model(d, r, mask)
                    loss = nn.functional.binary_cross_entropy_with_logits(
                        logit.float(), target, pos_weight=pos_weight
                    )
                if not torch.isfinite(loss):
                    raise FloatingPointError("Nonfinite training loss")
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=not amp)
                scaler.step(opt)
                scaler.update()
                total += loss.detach().item() * len(target)
                n += len(target)
            sched.step()
            training_loss = total / n
        p = common.aggregate(infer(model, val_loader, device, amp), parts["val"], split["val"])
        val_loss = bce(p, y["val"])
        val_metrics = evaluate(p, y["val"], types["val"])
        score = val_metrics["macro_auc"] if val_metrics["macro_auc"] is not None else -val_loss
        improved = score > best + 1e-5 or (abs(score - best) <= 1e-5 and val_loss < best_loss - 1e-4)
        if improved:
            best, best_loss, stale = score, val_loss, 0
            torch.save(
                {
                    "model_state": model.state_dict(),
                    "epoch": epoch,
                    "fold": k + 1,
                    "seats": common.SEATS,
                    "model_config": {"dropout": args.dropout},
                    "normalization": norm_json,
                    "split": split,
                    "args": vars(args),
                    "task": "human_presence_only",
                    "positive": "human",
                    "negative": ["empty", "dummy", "object", "child_seat"],
                    "threshold": 0.5,
                    "initialization": "scratch_seed_42_plus_fold_index_no_pretrained",
                    "architecture_spec_sha256": hashlib.sha256(
                        (ROOT / "ARCHITECTURE_SPEC.json").read_bytes()
                    ).hexdigest(),
                },
                ckpt_path,
            )
        else:
            stale += 1
        hist.append(
            {
                "epoch": epoch,
                "train_loss": training_loss,
                "val_bce": val_loss,
                "val_macro_auc": val_metrics["macro_auc"],
                "val_macro_ba": val_metrics["macro_balanced_accuracy"],
                "val_exact": val_metrics["exact_seat_match"],
                "lr": opt.param_groups[0]["lr"],
                "best": int(improved),
            }
        )
        print(
            f"  ep {epoch:02d}: loss={training_loss} val AUC={val_metrics['macro_auc']} "
            f"BA={val_metrics['macro_balanced_accuracy']} exact={val_metrics['exact_seat_match']:.3f}"
            + (" best" if improved else ""),
            flush=True,
        )
        if epoch and stale >= args.patience:
            break
    common.save_csv(folder / "training_history.csv", hist)
    ck = torch.load(ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(ck["model_state"])
    p = common.aggregate(infer(model, val_loader, device, amp), parts["val"], split["val"])
    common.save_csv(
        folder / "val_predictions_recording.csv", prediction_rows(split["val"], p, records, k + 1)
    )
    common.save_json(folder / "val_metrics.json", evaluate(p, y["val"], types["val"]))
    from profile_resources import model_size

    common.save_json(
        folder / "model_resources.json",
        {
            **model_size(model),
            "best_epoch": ck["epoch"],
            "checkpoint_file_bytes": ckpt_path.stat().st_size,
            "checkpoint_scope": "weights + normalization + split/config, no optimizer",
        },
    )
    model.cpu()
    del model, opt, ck
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return ckpt_path


def evaluate_test(k, checkpoint, rows, records, cache, args, out):
    device = choose_device(args.device)
    amp = device.type == "cuda" and not args.no_amp
    ck = torch.load(checkpoint, map_location="cpu", weights_only=False)
    split = ck["split"]
    if ck["fold"] != k + 1 or tuple(ck["seats"]) != common.SEATS:
        raise ValueError("Checkpoint seat/fold mismatch")
    norm = {n: np.array(v, dtype=np.float32) for n, v in ck["normalization"].items()}
    test_rows = [r for r in rows if r["Recording_ID"] in set(split["test"])]
    loader = loader_for(test_rows, cache, norm, args.batch_size)
    model = LivingSeatNet(**ck["model_config"]).to(device)
    model.load_state_dict(ck["model_state"])
    windows = infer(model, loader, device, amp)
    p = common.aggregate(windows, test_rows, split["test"])
    rr = prediction_rows(split["test"], p, records, k + 1)
    folder = out / f"fold_{k + 1}"
    common.save_csv(folder / "test_predictions_recording.csv", rr)
    window_rows = []
    for row, prob in zip(test_rows, windows):
        window_rows.append(
            {
                "fold": k + 1,
                "Recording_ID": row["Recording_ID"],
                "Filename": row["Filename"],
                **{f"LiveProb_{s}": float(prob[i]) for i, s in enumerate(common.SEATS)},
            }
        )
    common.save_csv(folder / "test_predictions_window.csv", window_rows)
    m = evaluate(
        p,
        np.stack([records[r]["living_target"] for r in split["test"]]),
        np.array([records[r]["types"] for r in split["test"]]),
    )
    common.save_json(folder / "test_metrics.json", m)
    common.save_csv(folder / "test_seat_metrics.csv", [{"seat": s, **sm} for s, sm in m["per_seat"].items()])
    del model, ck
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return rr


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--npz-dir", default=str(ROOT.parent / "data/processed_v3_3_static3d"))
    p.add_argument("--csv", default=str(ROOT.parent / "data/labels_windows.csv"))
    p.add_argument("--folds-json", default=str(ROOT.parent / "data/folds.json"))
    p.add_argument("--family-map", default=str(ROOT.parent / "data/families_used.csv"))
    p.add_argument("--out", default=str(ROOT / "runs/living_only_cv5"))
    p.add_argument("--reference-predictions", default=str(ROOT / "reference/v11_living_predictions.csv"))
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--epochs", type=int, default=80)
    p.add_argument("--patience", type=int, default=15)
    p.add_argument("--batch-size", type=int, default=24)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--dropout", type=float, default=0.2)
    p.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    p.add_argument("--no-amp", action="store_true")
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--check-only", action="store_true")
    p.add_argument("--skip-profile", action="store_true")
    args = p.parse_args()
    if (
        min(args.epochs, args.patience, args.batch_size, args.threads) < 1
        or args.lr <= 0
        or not 0 <= args.dropout < 1
    ):
        p.error("Invalid training arguments")
    torch.set_num_threads(args.threads)
    out = Path(args.out).resolve()
    if any(
        out == Path(v).resolve() or out in Path(v).resolve().parents
        for v in [args.csv, args.npz_dir, args.folds_json, args.family_map]
    ):
        p.error("Output cannot contain inputs")
    if not args.check_only and out.exists() and any(out.iterdir()):
        raise FileExistsError(out)
    rows, records, excluded = read_labels(args.csv)
    folds = common.load_folds(args.folds_json, records)
    support = {}
    for k in range(5):
        split = common.make_split(folds, k)
        y = np.stack([records[r]["living_target"] for r in split["train"]])
        support[f"fold_{k + 1}"] = {"human": y.sum(0).tolist(), "negative": (len(y) - y.sum(0)).tolist()}
        if np.any(y.sum(0) == 0) or np.any(y.sum(0) == len(y)):
            raise ValueError(f"Fold {k + 1} lacks positive/negative living support")
    audit = family_audit(folds, args.family_map)
    print(
        f"{len(records)} recordings / {len(rows)} windows. human positive; dummy/object/child_seat/empty negative.",
        flush=True,
    )
    if any(any(x["overlaps"].values()) for x in audit):
        print("A foldok között van családszintű átfedés.", flush=True)
    cache = load_cache(rows, args.npz_dir)
    hashes, by_hash = {}, {}
    role = {rid: k for k, fold in enumerate(folds) for rid in fold}
    for row in rows:
        d, r, mask = cache[row["Filename"]]
        key = hashlib.sha256(d.tobytes() + r.tobytes() + mask.tobytes()).hexdigest()
        old = by_hash.get(key)
        if old and role[old["Recording_ID"]] != role[row["Recording_ID"]]:
            raise ValueError(f"Duplicate model input across test folds: {old['Filename']}, {row['Filename']}")
        by_hash[key] = row
        hashes[row["Filename"]] = key
    if args.check_only:
        print(
            "CHECK PASSED: labels, support, folds and NPZ shapes/finite inputs. No training/output.",
            flush=True,
        )
        return
    out.mkdir(parents=True, exist_ok=True)
    common.save_json(out / "args.json", vars(args))
    common.save_json(out / "folds.json", {f"fold_{k + 1}": v for k, v in enumerate(folds)})
    files = [
        Path(args.csv),
        Path(args.folds_json),
        Path(args.family_map),
        ROOT / "ARCHITECTURE_SPEC.json",
        *ROOT.glob("*.py"),
    ]
    common.save_json(
        out / "provenance.json",
        {
            "source_and_input_sha256": {str(f): hashlib.sha256(f.read_bytes()).hexdigest() for f in files},
            "feature_sha256": hashes,
            "train_living_support": support,
            "excluded_windows": excluded,
            "family_audit": audit,
            "torch": torch.__version__,
            "numpy": np.__version__,
            "cuda": torch.version.cuda,
            "cudnn": torch.backends.cudnn.version(),
            "cudnn_benchmark": torch.backends.cudnn.benchmark,
            "cudnn_deterministic": torch.backends.cudnn.deterministic,
            "architecture_locked_before_real_test_evaluation": True,
            "test_policy": "all five checkpoints selected before any test inference",
            "target": "corrected Seat_* == human; Live_* cross-checked if present",
            "frames": 150,
            "normalization": "train recordings only, equal recording contribution",
            "augmentation": "none",
            "loss": "living BCEWithLogitsLoss, recording neg/pos clipped [.5,5]",
            "threshold": 0.5,
            "selection": "validation recording macro living AUC, BCE tie-break; epoch0 eligible",
            "calibrated_geometry_used": False,
            "new_raw_extraction": False,
            "exploratory_reused_development_data": True,
        },
    )
    checkpoints = []
    for k in range(5):
        checkpoints.append(train_fold(k, folds, rows, records, cache, args, out))
    print("All five checkpoints selected. Starting one final OOF test evaluation.", flush=True)
    all_rows = []
    for k, ck in enumerate(checkpoints):
        all_rows.extend(evaluate_test(k, ck, rows, records, cache, args, out))
    if Counter(r["Recording_ID"] for r in all_rows) != Counter({r: 1 for r in records}):
        raise RuntimeError("OOF coverage error")
    common.save_csv(out / "all_folds_test_predictions_recording.csv", all_rows)
    summary = summarize(all_rows)
    common.save_json(out / "cv_summary.json", summary)
    common.save_csv(
        out / "seat_metrics.csv", [{"seat": s, **m} for s, m in summary["pooled_oof"]["per_seat"].items()]
    )
    if Path(args.reference_predictions).is_file():
        try:
            common.save_json(
                out / "comparison_with_v11.json", compare_reference(args.reference_predictions, all_rows)
            )
        except ValueError as error:
            common.save_json(out / "reference_comparison_refused.json", {"reason": str(error)})
    if not args.skip_profile:
        from profile_resources import profile_living

        try:
            profile_living(
                out / "resource_profile.json", args.device, amp=not args.no_amp, checkpoint=checkpoints[0]
            )
        except Exception as error:
            common.save_json(
                out / "resource_measurement_unavailable.json",
                {"type": type(error).__name__, "reason": str(error)},
            )
            print(f"Resource profile failed; CV results remain saved: {error}", flush=True)
    print(
        json.dumps({"pooled_oof": summary["pooled_oof"], "fold_mean": summary["fold_mean"]}, indent=2),
        flush=True,
    )
    print(f"FINISHED: {out}", flush=True)


if __name__ == "__main__":
    main()
