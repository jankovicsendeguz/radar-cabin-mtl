#!/usr/bin/env python3
"""Az MTL modell ötfoldos tanítása közös vagy egyfeladatos veszteséggel."""

import argparse
import csv
import hashlib
import math
import random
from collections import Counter
from pathlib import Path

import common
import numpy as np
import torch
from dataset import Windows, fit_normalization, load_cache, read_labels
from evaluation import TASKS, evaluate, prediction_rows, summarize
from model import OccupancyLivingMTL
from torch import nn
from torch.utils.data import DataLoader, WeightedRandomSampler

ROOT = Path(__file__).resolve().parent


def active_tasks(mode):
    return TASKS if mode == "multitask" else (mode.removesuffix("_only"),)


def choose_device(name):
    return torch.device(
        "cuda" if name == "auto" and torch.cuda.is_available() else "cpu" if name == "auto" else name
    )


def objective(logits, target, weights, mode):
    active = active_tasks(mode)
    losses = {
        t: nn.functional.binary_cross_entropy_with_logits(
            logits[t].float(), target[:, TASKS.index(t)], pos_weight=weights[t]
        )
        for t in active
    }
    return sum(losses.values()) / len(active), losses


def family_audit(folds, path):
    with open(path) as f:
        rr = list(csv.DictReader(f))
    fam = {r["Recording_ID"]: r["Family"] for r in rr}
    if len(fam) != len(rr):
        raise ValueError("Duplicate family mapping")
    out = []
    for k in range(5):
        sp = common.make_split(folds, k)
        groups = {p: {fam[r] for r in ids} for p, ids in sp.items()}
        out.append(
            {
                "fold": k + 1,
                "overlaps": {
                    a + "_" + b: sorted(groups[a] & groups[b])
                    for a, b in [("train", "val"), ("train", "test"), ("val", "test")]
                },
            }
        )
    return out


def loader(rows, cache, norm, batch):
    return DataLoader(Windows(rows, cache, norm), batch_size=batch, num_workers=0)


def infer(model, dl, device, amp):
    model.eval()
    result = {t: [] for t in TASKS}
    with torch.inference_mode():
        for *xs, y in dl:
            with torch.autocast(device_type=device.type, enabled=amp):
                z = model(*[x.to(device) for x in xs])
            for t in TASKS:
                result[t].append(z[t].float().sigmoid().cpu().numpy())
    return {t: np.concatenate(v) for t, v in result.items()}


def bce(p, y):
    p = np.clip(p, 1e-7, 1 - 1e-7)
    return float(-(y * np.log(p) + (1 - y) * np.log(1 - p)).mean())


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
    norm_json = {k: v.tolist() for k, v in norm.items()}
    common.save_json(folder / "normalization.json", {**norm_json, "fitted_recording_ids": split["train"]})
    targets = {
        p: {t: np.stack([records[r][t + "_target"] for r in ids]) for t in TASKS} for p, ids in split.items()
    }
    weights = {}
    for t in TASKS:
        y = targets["train"][t]
        pos = y.sum(0)
        if np.any(pos == 0) or np.any(pos == len(y)):
            raise ValueError(f"Fold{k + 1} {t}: train classes missing")
        weights[t] = torch.tensor(np.clip((len(y) - pos) / pos, 0.5, 5.0), dtype=torch.float32, device=device)
    common.save_json(
        folder / "support.json",
        {
            p: {
                t: {"positive": y.sum(0).tolist(), "negative": (len(y) - y.sum(0)).tolist()}
                for t, y in ys.items()
            }
            for p, ys in targets.items()
        },
    )
    counts = Counter(r["Recording_ID"] for r in parts["train"])
    sampler = WeightedRandomSampler(
        [1 / counts[r["Recording_ID"]] for r in parts["train"]],
        len(parts["train"]),
        replacement=True,
        generator=torch.Generator().manual_seed(seed),
    )
    dl = DataLoader(
        Windows(parts["train"], cache, norm), batch_size=args.batch_size, sampler=sampler, num_workers=0
    )
    vd = loader(parts["val"], cache, norm, args.batch_size)
    model = OccupancyLivingMTL(args.dropout).to(device)
    init_hash = hashlib.sha256(
        b"".join(p.detach().cpu().numpy().tobytes() for p in model.parameters())
    ).hexdigest()
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=1e-6)
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    best, bestloss, stale = -math.inf, math.inf, 0
    history = []
    cp = folder / "best.pt"
    active = active_tasks(args.mode)
    for epoch in range(args.epochs + 1):
        totals = {t: 0.0 for t in active}
        n = 0
        if epoch:
            model.train()
            for *xs, y in dl:
                y = y.to(device)
                opt.zero_grad(set_to_none=True)
                with torch.autocast(device_type=device.type, enabled=amp):
                    z = model(*[x.to(device) for x in xs])
                    loss, ls = objective(z, y, weights, args.mode)
                if not torch.isfinite(loss):
                    raise FloatingPointError("Nonfinite loss")
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=not amp)
                scaler.step(opt)
                scaler.update()
                for t in active:
                    totals[t] += float(ls[t].detach()) * len(y)
                n += len(y)
            sched.step()
        win = infer(model, vd, device, amp)
        p = {t: common.aggregate(win[t], parts["val"], split["val"]) for t in TASKS}
        typ = np.array([records[r]["types"] for r in split["val"]])
        val = {t: evaluate(p[t], targets["val"][t], typ, t) for t in active}
        vl = float(np.mean([bce(p[t], targets["val"][t]) for t in active]))
        scores = [
            val[t]["macro_auc"] if val[t]["macro_auc"] is not None else -bce(p[t], targets["val"][t])
            for t in active
        ]
        score = float(np.mean(scores))
        improved = score > best + 1e-5 or (abs(score - best) <= 1e-5 and vl < bestloss - 1e-4)
        if improved:
            best, bestloss, stale = score, vl, 0
            torch.save(
                {
                    "model_state": model.state_dict(),
                    "model_config": {"dropout": args.dropout},
                    "epoch": epoch,
                    "mode": args.mode,
                    "fold": k + 1,
                    "seats": common.SEATS,
                    "split": split,
                    "normalization": norm_json,
                    "args": vars(args),
                    "initial_state_sha256": init_hash,
                    "architecture_sha256": hashlib.sha256((ROOT / "model.py").read_bytes()).hexdigest(),
                },
                cp,
            )
        else:
            stale += 1
        history.append(
            {
                "epoch": epoch,
                "selection_score": score,
                "val_bce_mean": vl,
                "lr": opt.param_groups[0]["lr"],
                "best": int(improved),
                **{f"train_{t}_loss": totals[t] / n if n else None for t in active},
                **{f"val_{t}_auc": val[t]["macro_auc"] for t in active},
                **{f"val_{t}_ba": val[t]["macro_balanced_accuracy"] for t in active},
            }
        )
        print(
            f"{args.mode} fold{k + 1} ep{epoch}: val score={score:.5f}" + (" best" if improved else ""),
            flush=True,
        )
        if epoch and stale >= args.patience:
            break
    common.save_csv(folder / "training_history.csv", history)
    ck = torch.load(cp, map_location=device, weights_only=False)
    model.load_state_dict(ck["model_state"])
    win = infer(model, vd, device, amp)
    p = {t: common.aggregate(win[t], parts["val"], split["val"]) for t in TASKS}
    common.save_csv(
        folder / "val_predictions_recording.csv", prediction_rows(split["val"], p, records, k + 1)
    )
    common.save_json(
        folder / "selection.json",
        {
            "epoch": ck["epoch"],
            "initial_state_sha256": init_hash,
            "active_tasks": active,
            "score": "mean active-task validation macro AUC; mean BCE tie-break; epoch0 eligible",
        },
    )
    del model, opt, ck
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return cp


def evaluate_test(k, cp, rows, records, cache, args, out):
    device = choose_device(args.device)
    amp = device.type == "cuda" and not args.no_amp
    ck = torch.load(cp, map_location="cpu", weights_only=False)
    if ck["mode"] != args.mode or ck["fold"] != k + 1 or tuple(ck["seats"]) != common.SEATS:
        raise ValueError("Checkpoint mismatch")
    ids = ck["split"]["test"]
    rr = [r for r in rows if r["Recording_ID"] in set(ids)]
    norm = {n: np.array(v, dtype="f4") for n, v in ck["normalization"].items()}
    model = OccupancyLivingMTL(**ck["model_config"]).to(device)
    model.load_state_dict(ck["model_state"])
    win = infer(model, loader(rr, cache, norm, args.batch_size), device, amp)
    pred = prediction_rows(ids, {t: common.aggregate(win[t], rr, ids) for t in TASKS}, records, k + 1)
    folder = out / f"fold_{k + 1}"
    common.save_csv(folder / "test_predictions_recording.csv", pred)
    common.save_json(folder / "test_metrics.json", summarize(pred, args.mode))
    common.save_csv(
        folder / "test_predictions_window.csv",
        [
            {
                "Recording_ID": r["Recording_ID"],
                "Filename": r["Filename"],
                **{f"{t}Prob_{s}": float(win[t][j, i]) for t in TASKS for i, s in enumerate(common.SEATS)},
            }
            for j, r in enumerate(rr)
        ],
    )
    return pred


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mode", choices=["multitask", "occupancy_only", "living_only"], default="multitask")
    ap.add_argument("--npz-dir", default=str(ROOT.parent / "data/processed_v3_3_static3d"))
    ap.add_argument("--csv", default=str(ROOT.parent / "data/labels_windows.csv"))
    ap.add_argument("--folds-json", default=str(ROOT.parent / "data/folds.json"))
    ap.add_argument("--family-map", default=str(ROOT.parent / "data/families_used.csv"))
    ap.add_argument("--out")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--patience", type=int, default=15)
    ap.add_argument("--batch-size", type=int, default=24)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--dropout", type=float, default=0.2)
    ap.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    ap.add_argument("--no-amp", action="store_true")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--check-only", action="store_true")
    ap.add_argument("--skip-profile", action="store_true")
    a = ap.parse_args()
    a.out = a.out or str(ROOT / "runs" / a.mode)
    if min(a.epochs, a.patience, a.batch_size, a.threads) < 1 or a.lr <= 0 or not 0 <= a.dropout < 1:
        ap.error("Invalid settings")
    torch.set_num_threads(a.threads)
    out = Path(a.out).resolve()
    for p in [a.npz_dir, a.csv, a.folds_json, a.family_map]:
        if Path(p).resolve() == out or out in Path(p).resolve().parents:
            raise ValueError("Output contains input")
    if not a.check_only and out.exists() and any(out.iterdir()):
        raise FileExistsError(out)
    rows, records, excluded = read_labels(a.csv)
    folds = common.load_folds(a.folds_json, records)
    audit = family_audit(folds, a.family_map)
    print(f"{len(records)} recordings/{len(rows)} windows; legacy exploratory CV", flush=True)
    cache = load_cache(rows, a.npz_dir)
    hashes = {}
    seen = {}
    roles = {r: k for k, ff in enumerate(folds) for r in ff}
    for row in rows:
        h = hashlib.sha256(b"".join(x.tobytes() for x in cache[row["Filename"]])).hexdigest()
        if h in seen and roles[seen[h]] != roles[row["Recording_ID"]]:
            raise ValueError("Identical input across folds")
        hashes[row["Filename"]] = h
        seen[h] = row["Recording_ID"]
    for k in range(5):
        for t in TASKS:
            y = np.stack([records[r][t + "_target"] for r in common.make_split(folds, k)["train"]])
            if np.any(y.sum(0) == 0) or np.any(y.sum(0) == len(y)):
                raise ValueError("Missing train class")
    if a.check_only:
        print("CHECK PASSED", flush=True)
        return
    out.mkdir(parents=True, exist_ok=True)
    common.save_json(out / "args.json", vars(a))
    common.save_json(out / "folds.json", {f"fold_{k + 1}": v for k, v in enumerate(folds)})
    common.save_json(
        out / "provenance.json",
        {
            "source_sha256": {f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in ROOT.glob("*.py")},
            "input_manifest_sha256": {
                str(f): hashlib.sha256(Path(f).read_bytes()).hexdigest()
                for f in [a.csv, a.folds_json, a.family_map]
            },
            "feature_sha256": hashes,
            "family_audit": audit,
            "excluded": excluded,
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
            "cudnn_deterministic": torch.backends.cudnn.deterministic,
            "cudnn_benchmark": torch.backends.cudnn.benchmark,
            "test_policy": "all five checkpoints selected before test inference",
            "threshold": 0.5,
            "frames": 150,
            "loss": "mean active-task BCE; per-task train-recording pos_weight clipped [.5,5]",
            "selection": "mean active-task validation macro AUC; BCE tie-break; epoch0 eligible",
            "normalization": "train only; equal recording weighting",
            "augmentation": "none",
            "exploratory_reused_development_folds": True,
        },
    )
    cps = [train_fold(k, folds, rows, records, cache, a, out) for k in range(5)]
    print("All five checkpoints selected; final OOF evaluation starts now.", flush=True)
    pred = []
    for k, cp in enumerate(cps):
        pred.extend(evaluate_test(k, cp, rows, records, cache, a, out))
    if Counter(r["Recording_ID"] for r in pred) != Counter({r: 1 for r in records}):
        raise ValueError("OOF coverage mismatch")
    common.save_csv(out / "all_folds_test_predictions_recording.csv", pred)
    summary = summarize(pred, a.mode)
    common.save_json(out / "cv_summary.json", summary)
    for t in active_tasks(a.mode):
        common.save_csv(
            out / f"{t}_seat_metrics.csv",
            [{"seat": s, **m} for s, m in summary[t]["pooled_oof"]["per_seat"].items()],
        )
    from compare_results import compare_baselines

    common.save_json(out / "comparison_vs_single_task.json", compare_baselines(summary, pred))
    if not a.skip_profile:
        from profile_resources import profile

        try:
            profile(out / "resource_profile.json", a.device, not a.no_amp, a.threads, checkpoint=cps[0])
        except Exception as error:
            common.save_json(
                out / "resource_measurement_unavailable.json",
                {"reason": str(error), "type": type(error).__name__},
            )
            print(f"Profiling unavailable; completed CV preserved: {error}", flush=True)
    print(f"FINISHED {out}", flush=True)


if __name__ == "__main__":
    main()
