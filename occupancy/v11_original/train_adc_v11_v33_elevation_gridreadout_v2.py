#!/usr/bin/env python3
"""ADC V11: közös occupancy-living modell teljes rácsos ülésenkénti kiolvasással.

A V10-hez képest csak a helyi occupancy-kiolvasás változott: a figyelmi összegzés helyett
a teljes 24x12x8-as dinamikus és statikus térképből lineáris réteg becsli az ülésenkénti
logit-korrekciót. A réteg nulla súlyokkal indul. Véletlen inicializálás, 0,5-ös küszöb.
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
import torch
import train_adc_joint_occupancy_living_v7 as v7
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
        if dyn.ndim != 3 or mask.shape != (dyn.shape[0],) or not mask.any():
            raise ValueError(f"{path}: hibás spatial/frame_mask: {dyn.shape}, {mask.shape}")
        if s3.shape[0] != dyn.shape[1] or s3.shape[2] != dyn.shape[2]:
            raise ValueError(f"{path}: static3d/dynamic térbeli alak eltér: {s3.shape} vs {dyn.shape}")
        if not np.isfinite(s3).all() or not np.isfinite(dyn[mask]).all():
            raise ValueError(f"{path}: NaN/Inf feature")

        # A V3.3 dB-ben tárol, ezért előbb visszaváltunk lineáris teljesítményre.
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
    cache, shape, fingerprints = {}, None, {}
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


class LocalizedSeatAttention(nn.Module):
    """Ülésenkénti térbeli figyelem tanult középponttal.

    A tanh miatt a középpont mindig a térképen belül marad; a tartalmi tag korlátos.
    """

    def __init__(
        self,
        feature_channels=24,
        seats=5,
        hidden=24,
        min_precision=0.75,
        init_precision=1.50,
        max_abs_rho=0.85,
        content_strength=0.75,
    ):
        super().__init__()
        self.feature_channels = int(feature_channels)
        self.seats = int(seats)
        self.min_precision = float(min_precision)
        self.max_abs_rho = float(max_abs_rho)
        self.content_strength = float(content_strength)

        # Ülésenként külön középpont és szórás; |rho| < 1 miatt a kvadratikus alak definit.
        self.center_raw = nn.Parameter(torch.zeros(seats, 2))
        init_extra = max(float(init_precision) - self.min_precision, 1e-3)
        inv_softplus = math.log(math.expm1(init_extra))
        self.precision_raw = nn.Parameter(torch.full((seats, 2), inv_softplus))
        self.rho_raw = nn.Parameter(torch.zeros(seats))

        # Bemenet: 24 jellemzőcsatorna és az abszolút range/azimut koordináta.
        self.content_scorer = nn.Sequential(
            nn.Conv2d(feature_channels + 2, hidden, 1),
            nn.GELU(),
            nn.Conv2d(hidden, seats, 1),
        )
        nn.init.normal_(self.content_scorer[-1].weight, mean=0.0, std=1e-3)
        nn.init.zeros_(self.content_scorer[-1].bias)

    @staticmethod
    def axes(map_features):
        _, _, nr, na = map_features.shape
        axis_r = torch.linspace(-1, 1, nr, dtype=map_features.dtype, device=map_features.device)
        axis_a = torch.linspace(-1, 1, na, dtype=map_features.dtype, device=map_features.device)
        return torch.meshgrid(axis_r, axis_a, indexing="ij")

    def geometry(self):
        center = torch.tanh(self.center_raw)
        precision = self.min_precision + nn.functional.softplus(self.precision_raw)
        rho = self.max_abs_rho * torch.tanh(self.rho_raw)
        return center, precision, rho

    def forward(self, map_features, return_weights=False):
        b = map_features.shape[0]
        r, a = self.axes(map_features)
        center, precision, rho = self.geometry()

        # [1,K,H,W]
        dr = r[None, None] - center[:, 0][None, :, None, None]
        da = a[None, None] - center[:, 1][None, :, None, None]
        pr = precision[:, 0][None, :, None, None]
        pa = precision[:, 1][None, :, None, None]
        rr = rho[None, :, None, None]

        prior = -pr * dr.square() - pa * da.square() + 2.0 * rr * torch.sqrt(pr * pa) * dr * da

        # A tartalmi tagot a tanh korlátozza.
        r_map = r[None, None].expand(b, 1, -1, -1)
        a_map = a[None, None].expand(b, 1, -1, -1)
        scorer_in = torch.cat((map_features, r_map, a_map), dim=1)
        content = self.content_strength * torch.tanh(self.content_scorer(scorer_in))

        logits = prior.expand(b, -1, -1, -1) + content
        weights = logits.flatten(2).softmax(-1)

        # 24 CNN-jellemző és az abszolút range/azimut koordináta.
        values = torch.cat((map_features, r_map, a_map), dim=1)
        pooled = torch.einsum("bkn,bcn->bkc", weights.float(), values.float().flatten(2))
        if return_weights:
            return pooled, weights
        return pooled


class SpatialGridSeatReadout(nn.Module):
    """Ülésenkénti lineáris kiolvasás a teljes 12x8-as dinamikus és statikus rácsból."""

    def __init__(self, feature_channels=24, map_shape=(12, 8), seats=5, dropout=0.2):
        super().__init__()
        self.feature_channels = int(feature_channels)
        self.map_shape = tuple(int(x) for x in map_shape)
        self.seats = int(seats)
        self.dropout = nn.Dropout(dropout)
        in_features = 2 * self.feature_channels * self.map_shape[0] * self.map_shape[1]
        self.linear = nn.Linear(in_features, self.seats)
        nn.init.zeros_(self.linear.weight)
        nn.init.zeros_(self.linear.bias)

    def forward(self, dynamic_map, static_map):
        if dynamic_map.shape != static_map.shape:
            raise ValueError(
                f"dynamic/static feature-map alak eltér: {tuple(dynamic_map.shape)} vs "
                f"{tuple(static_map.shape)}"
            )
        if dynamic_map.ndim != 4:
            raise ValueError(f"4D spatial feature-map szükséges, kapott: {tuple(dynamic_map.shape)}")
        _, channels, height, width = dynamic_map.shape
        if channels != self.feature_channels or (height, width) != self.map_shape:
            raise ValueError(
                f"V11 grid readout alakhiba: {(channels, height, width)}, "
                f"várt {(self.feature_channels, *self.map_shape)}"
            )
        grid = torch.cat((dynamic_map, static_map), dim=1).flatten(1)
        return self.linear(self.dropout(grid))


class JointNet(v7.JointNet):
    """Globális occupancy-ág, living fej, nonliving segédágak és teljes rácsos kiolvasás."""

    def __init__(self, dropout, live_midpoint=0.92, live_softness=0.04, live_strength=0.86):
        super().__init__(dropout)
        self.live_midpoint = live_midpoint
        self.live_softness = live_softness
        self.live_strength = live_strength

        self.dynamic_attention = LocalizedSeatAttention(feature_channels=24, seats=5)
        self.static_attention = LocalizedSeatAttention(feature_channels=24, seats=5)

        # A V11 újdonsága: kiolvasás a teljes rácsból, figyelmi összegzés nélkül.
        self.grid_readout = SpatialGridSeatReadout(
            feature_channels=24, map_shape=(12, 8), seats=5, dropout=dropout
        )

        # Nonliving segédág; a kapuja nulláról indul.
        self.nonliving_head = nn.Sequential(
            nn.Linear(52, 32), nn.GELU(), nn.Dropout(dropout), nn.Linear(32, 1)
        )
        self.static_nonliving_head = nn.Sequential(
            nn.Linear(26, 24), nn.GELU(), nn.Dropout(dropout), nn.Linear(24, 1)
        )
        for head in (self.nonliving_head, self.static_nonliving_head):
            nn.init.zeros_(head[-1].weight)
            nn.init.zeros_(head[-1].bias)
        self.nonliving_residual_raw = nn.Parameter(torch.zeros(5))

    def residual_scale(self):
        return torch.tanh(self.nonliving_residual_raw)

    def apply_living_evidence(self, raw_occ, living):
        p_raw = torch.sigmoid(raw_occ.float())
        p_live = torch.sigmoid(living.float())
        confidence = torch.sigmoid((p_live - self.live_midpoint) / self.live_softness)
        factor = self.live_strength * p_live * confidence
        p_occ = (p_raw + (1.0 - p_raw) * factor).clamp(1e-6, 1 - 1e-6)
        return torch.logit(p_occ)

    def forward(self, dynamic, static, liveness, respiration, return_parts=False):
        # Globális occupancy-ág.
        old_occ, living = super().forward(dynamic, static, liveness, respiration)

        # Közös térképek a rácsos kiolvasáshoz és a segédágakhoz.
        dynamic_map = self.dynamic_body[:4](dynamic)
        static_map = self.static_body[:4](static)

        grid_residual = self.grid_readout(dynamic_map, static_map)
        grid_raw = old_occ + grid_residual

        # Nonliving segédágak.
        local_dynamic = self.dynamic_attention(dynamic_map)
        local_static = self.static_attention(static_map)
        local = torch.cat((local_dynamic, local_static), dim=-1)
        nonliving = self.nonliving_head(local).squeeze(-1)
        static_nonliving = self.static_nonliving_head(local_static).squeeze(-1)
        alpha = self.residual_scale()[None, :]
        raw_occ = grid_raw + alpha * nonliving

        final_occ = self.apply_living_evidence(raw_occ, living)
        grid_no_nonliving_final = self.apply_living_evidence(grid_raw, living)
        global_only_final = self.apply_living_evidence(old_occ, living)

        if return_parts:
            return (
                final_occ,
                living,
                raw_occ,
                grid_raw,
                grid_no_nonliving_final,
                nonliving,
                static_nonliving,
                grid_residual,
                global_only_final,
            )
        return final_occ, living


def run_predictions(model, loader, device, amp):
    model.eval()
    # final_occ, living, nonliving, static_nonliving,
    # grid_without_nonliving, global_backbone_only,
    # raw_occ_logit, grid_raw_logit, grid_residual_logit
    buckets = [[] for _ in range(9)]
    with torch.inference_mode():
        for d, s, l, r, _, _ in loader:
            with torch.autocast(device_type=device.type, enabled=amp):
                out = model(d.to(device), s.to(device), l.to(device), r.to(device), return_parts=True)
            (
                final_occ,
                living,
                raw_occ,
                grid_raw,
                grid_final,
                nonliving,
                static_nonliving,
                grid_residual,
                global_final,
            ) = out
            values = (
                torch.sigmoid(final_occ.float()),
                torch.sigmoid(living.float()),
                torch.sigmoid(nonliving.float()),
                torch.sigmoid(static_nonliving.float()),
                torch.sigmoid(grid_final.float()),
                torch.sigmoid(global_final.float()),
                raw_occ.float(),
                grid_raw.float(),
                grid_residual.float(),
            )
            for bucket, tensor in zip(buckets, values):
                bucket.append(tensor.cpu().numpy())
    return tuple(np.concatenate(x) for x in buckets)


def evaluate_nonliving_metrics(p, y, valid, threshold=0.5):
    """Metrikák az ember által foglalt ülések kihagyásával."""
    valid_bool = valid.astype(bool)
    per_seat = {}
    for i, seat in enumerate(base.SEATS):
        mask = valid_bool[:, i]
        per_seat[seat] = base.binary_metrics(p[mask, i], y[mask, i], threshold)
    pred = p >= threshold
    row_correct = np.all((pred == y.astype(bool)) | ~valid_bool, axis=1)
    true_count = (y * valid).sum(1)
    pred_count = (pred * valid_bool).sum(1)
    flat_mask = valid_bool.ravel()
    return {
        "recordings": len(y),
        "threshold": float(threshold),
        "per_seat": per_seat,
        "macro_balanced_accuracy": base.average_defined([m["balanced_accuracy"] for m in per_seat.values()]),
        "macro_auc": base.average_defined([m["roc_auc"] for m in per_seat.values()]),
        "macro_f1": base.average_defined([m["f1"] for m in per_seat.values()]),
        "micro": base.binary_metrics(p.ravel()[flat_mask], y.ravel()[flat_mask], threshold),
        "exact_seat_match": float(row_correct.mean()),
        "count_mae": float(np.abs(pred_count - true_count).mean()),
        "valid_seat_labels": int(valid_bool.sum()),
    }


def save_attention_geometry(path, model):
    """A figyelmi középpontok és a kapuk mentése."""
    rows = []
    scales = model.residual_scale().detach().float().cpu().numpy()
    for modality, module in (
        ("dynamic", model.dynamic_attention),
        ("static", model.static_attention),
    ):
        center, precision, rho = module.geometry()
        center = center.detach().float().cpu().numpy()
        precision = precision.detach().float().cpu().numpy()
        rho = rho.detach().float().cpu().numpy()
        for i, seat in enumerate(base.SEATS):
            pr, pa = float(precision[i, 0]), float(precision[i, 1])
            rr = float(rho[i])
            q = np.asarray([[pr, -rr * np.sqrt(pr * pa)], [-rr * np.sqrt(pr * pa), pa]], dtype=np.float64)
            eig = np.linalg.eigvalsh(q)
            rows.append(
                {
                    "modality": modality,
                    "seat": seat,
                    "center_r": float(center[i, 0]),
                    "center_a": float(center[i, 1]),
                    "precision_r": pr,
                    "precision_a": pa,
                    "rho": rr,
                    "precision_min_eigenvalue": float(eig.min()),
                    "prior_guaranteed_localized": int(
                        eig.min() > 0 and abs(center[i, 0]) <= 1.0 and abs(center[i, 1]) <= 1.0
                    ),
                    "nonliving_residual_scale": float(scales[i]),
                    "content_strength_bound": float(module.content_strength),
                }
            )
    save_csv(path, rows)


def save_grid_readout_stats(path, model):
    """A rácsos kiolvasás súlyainak rövid statisztikája."""
    w = model.grid_readout.linear.weight.detach().float().cpu().numpy()
    b = model.grid_readout.linear.bias.detach().float().cpu().numpy()
    # sorrend: [24 dinamikus, 24 statikus csatorna] x 12 x 8
    w = w.reshape(len(base.SEATS), 48, 12, 8)
    rows = []
    for i, seat in enumerate(base.SEATS):
        dyn = w[i, :24]
        sta = w[i, 24:]
        rows.append(
            {
                "seat": seat,
                "bias": float(b[i]),
                "weight_l2": float(np.linalg.norm(w[i])),
                "weight_abs_mean": float(np.abs(w[i]).mean()),
                "weight_abs_max": float(np.abs(w[i]).max()),
                "dynamic_weight_l2": float(np.linalg.norm(dyn)),
                "static_weight_l2": float(np.linalg.norm(sta)),
                "dynamic_fraction_l2": float(np.linalg.norm(dyn) / max(np.linalg.norm(w[i]), 1e-12)),
                "static_fraction_l2": float(np.linalg.norm(sta) / max(np.linalg.norm(w[i]), 1e-12)),
            }
        )
    save_csv(path, rows)


def train_fold(k, folds, rows, records, maps, modalities, args, output):
    fold = k + 1
    split = previous.make_split(folds, k)
    fold_out = output / f"fold_{fold}"
    fold_out.mkdir()
    base.save_json(fold_out / "split_recordings.json", split)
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
    parts = {name: [r for r in rows if r["Recording_ID"] in set(ids)] for name, ids in split.items()}
    md, sd = base.fit_normalization(parts["train"], {n: x[2:] for n, x in maps.items()})
    ms, ss = base.fit_normalization(parts["train"], {n: x[:2] for n, x in maps.items()})
    mean, std = np.r_[ms, md], np.r_[ss, sd]
    norm = data_helpers.fit_norm(parts["train"], modalities)
    base.save_json(
        fold_out / "normalization.json",
        {
            "spatial_channels": [
                "static_EL0_3_linearPowerSum_dB",
                "static_EL4_7_linearPowerSum_dB",
                "dynamic_mean_dB",
                "dynamic_std_dB",
            ],
            "spatial_mean": mean.tolist(),
            "spatial_std": std.tolist(),
            **{key: value.tolist() for key, value in norm.items()},
        },
    )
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
    y_nonliving = {p: y_occ[p] * (1.0 - y_live[p]) for p in split}
    nonliving_valid = {p: 1.0 - y_live[p] for p in split}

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

    def masked_weight(target, valid):
        positive = (target * valid).sum(0)
        total = valid.sum(0)
        negative = total - positive
        return torch.tensor(
            np.clip(negative / np.maximum(positive, 1), 0.5, 5.0), dtype=torch.float32, device=device
        )

    pw_occ = weight(y_occ["train"])
    pw_live = weight(y_live["train"])
    pw_nonliving = masked_weight(y_nonliving["train"], nonliving_valid["train"])

    model = JointNet(args.dropout, args.live_midpoint, args.live_softness, args.live_strength)
    model.to(device)

    # Tanítás előtt a kimenetnek meg kell egyeznie a globális ágéval.
    model.eval()
    initial = next(iter(loaders["train"]))
    with torch.inference_mode():
        d0, s0, l0, r0 = (x.to(device) for x in initial[:4])
        (final0, living0, _, grid_raw0, grid_final0, _, _, grid_res0, global_final0) = model(
            d0, s0, l0, r0, return_parts=True
        )
        legacy_occ0, legacy_living0 = v7.JointNet.forward(model, d0, s0, l0, r0)
        expected0 = model.apply_living_evidence(legacy_occ0, legacy_living0)
        if not torch.allclose(grid_res0.float(), torch.zeros_like(grid_res0.float()), atol=1e-7, rtol=0):
            raise RuntimeError(f"Fold {fold}: grid residual nem nulla induláskor")
        if not torch.allclose(
            model.residual_scale().float(),
            torch.zeros_like(model.residual_scale().float()),
            atol=1e-7,
            rtol=0,
        ):
            raise RuntimeError(f"Fold {fold}: non-living residual gate nem nulla induláskor")
        if not (
            torch.allclose(grid_raw0.float(), legacy_occ0.float(), atol=2e-5, rtol=2e-5)
            and torch.allclose(final0.float(), expected0.float(), atol=2e-5, rtol=2e-5)
            and torch.allclose(grid_final0.float(), expected0.float(), atol=2e-5, rtol=2e-5)
            and torch.allclose(global_final0.float(), expected0.float(), atol=2e-5, rtol=2e-5)
        ):
            raise RuntimeError(f"Fold {fold}: V11 indulás nem reprodukálja a V8-style forwardot")
    model.train()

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
        {
            "params": list(model.dynamic_attention.parameters())
            + list(model.static_attention.parameters())
            + list(model.grid_readout.parameters())
            + list(model.nonliving_head.parameters())
            + list(model.static_nonliving_head.parameters()),
            "lr": args.attention_lr,
        },
        {"params": [model.nonliving_residual_raw], "lr": args.residual_lr},
    ]
    trainable_parameters = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(
        f"Fold {fold}: trainable params={trainable_parameters:,}; "
        f"occ pos_weight={pw_occ.detach().cpu().numpy().round(2).tolist()}; "
        f"nonliving pos_weight={pw_nonliving.detach().cpu().numpy().round(2).tolist()}",
        flush=True,
    )
    optimizer = torch.optim.AdamW(groups, weight_decay=1e-3)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-6)
    scaler = torch.amp.GradScaler("cuda", enabled=amp)

    def evaluate(part):
        (
            win_occ,
            win_live,
            win_nonliving,
            win_static_nonliving,
            win_grid,
            win_global,
            _,
            _,
            win_grid_residual,
        ) = run_predictions(model, loaders[part], device, amp)
        p_occ = base.aggregate(win_occ, parts[part], split[part])
        p_live = base.aggregate(win_live, parts[part], split[part])
        p_nonliving = base.aggregate(win_nonliving, parts[part], split[part])
        p_static_nonliving = base.aggregate(win_static_nonliving, parts[part], split[part])
        p_grid = base.aggregate(win_grid, parts[part], split[part])
        p_global = base.aggregate(win_global, parts[part], split[part])
        grid_residual = base.aggregate(win_grid_residual, parts[part], split[part])

        def bce(p, y):
            p = np.clip(p, 1e-7, 1 - 1e-7)
            return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))

        def masked_bce(p, y, valid):
            p = np.clip(p, 1e-7, 1 - 1e-7)
            loss = -(y * np.log(p) + (1 - y) * np.log(1 - p)) * valid
            return float(loss.sum() / np.maximum(valid.sum(), 1.0))

        val_loss = (
            bce(p_occ, y_occ[part])
            + args.living_weight * bce(p_live, y_live[part])
            + args.nonliving_weight * masked_bce(p_nonliving, y_nonliving[part], nonliving_valid[part])
            + args.static_aux_weight
            * masked_bce(p_static_nonliving, y_nonliving[part], nonliving_valid[part])
        )
        return (p_occ, p_live, p_nonliving, p_static_nonliving, p_grid, p_global, grid_residual, val_loss)

    best_score, best_loss, stale, history = -math.inf, math.inf, 0, []
    model_file = fold_out / "best_adc_v11_v8backbone_spatial_grid_readout.pt"
    print(
        f"Fold {fold} V11: train/val/test={len(split['train'])}/{len(split['val'])}/"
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
                    (
                        occ_out,
                        live_out,
                        raw_occ,
                        grid_raw,
                        _,
                        nonliving_out,
                        static_nonliving_out,
                        grid_residual,
                        _,
                    ) = model(d, s, l, r, return_parts=True)

                    # Elsődleges veszteség
                    occ_loss = nn.functional.binary_cross_entropy_with_logits(
                        occ_out.float(), occ, pos_weight=pw_occ
                    )
                    live_loss = nn.functional.binary_cross_entropy_with_logits(
                        live_out.float(), living, pos_weight=pw_live
                    )

                    # Nonliving segédveszteség, az ember által foglalt ülések nélkül
                    nonliving_target = occ * (1.0 - living)
                    nonliving_mask = 1.0 - living
                    nonliving_elem = nn.functional.binary_cross_entropy_with_logits(
                        nonliving_out.float(), nonliving_target, pos_weight=pw_nonliving, reduction="none"
                    )
                    nonliving_loss = (nonliving_elem * nonliving_mask).sum() / nonliving_mask.sum().clamp_min(
                        1.0
                    )

                    static_elem = nn.functional.binary_cross_entropy_with_logits(
                        static_nonliving_out.float(),
                        nonliving_target,
                        pos_weight=pw_nonliving,
                        reduction="none",
                    )
                    static_nonliving_loss = (
                        static_elem * nonliving_mask
                    ).sum() / nonliving_mask.sum().clamp_min(1.0)

                    # Living-occupancy konzisztencia
                    consistency = (
                        torch.relu(torch.sigmoid(live_out.float()) - torch.sigmoid(raw_occ.float())).square()
                        * living
                    ).sum()
                    consistency = consistency / living.sum().clamp_min(1.0)

                    # A korrekció nagyságának büntetése
                    residual_scale_penalty = model.residual_scale().square().mean()

                    loss = (
                        occ_loss
                        + args.living_weight * live_loss
                        + args.nonliving_weight * nonliving_loss
                        + args.static_aux_weight * static_nonliving_loss
                        + args.consistency_weight * consistency
                        + args.residual_scale_weight * residual_scale_penalty
                    )
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
                loss_sum += loss.detach().item() * len(d)
                n += len(d)
            scheduler.step()
            train_loss = loss_sum / n
        (
            val_occ,
            val_live,
            val_nonliving,
            val_static_nonliving,
            val_grid,
            val_global,
            val_grid_residual,
            val_loss,
        ) = evaluate("val")
        om = base.evaluate_metrics(val_occ, y_occ["val"], 0.5)
        lm = base.evaluate_metrics(val_live, y_live["val"], 0.5)
        nm = evaluate_nonliving_metrics(val_nonliving, y_nonliving["val"], nonliving_valid["val"], 0.5)
        nsm = evaluate_nonliving_metrics(
            val_static_nonliving, y_nonliving["val"], nonliving_valid["val"], 0.5
        )
        gm = base.evaluate_metrics(val_grid, y_occ["val"], 0.5)
        gbm = base.evaluate_metrics(val_global, y_occ["val"], 0.5)
        # A kiválasztásban a végső occupancy számít, a nonliving metrikák nem.
        oa, la, na = om["macro_auc"], lm["macro_auc"], nm["macro_auc"]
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
                    "initialization": "random_no_pretrained_checkpoint",
                    "architecture": "v11_v8backbone_full_spatial_grid_seat_readout_aux_nonliving",
                    "occupancy_local_readout": "flattened dynamic+static 24x12x8 grids -> zero-initialized seat-specific linear residual",
                    "aux_attention_prior": "negative-definite centered quadratic; tanh center; positive precision; bounded rho",
                    "aux_attention_scorer": "bounded nonlinear 1x1 MLP content modulation; auxiliary nonliving only",
                    "v8_initial_equivalence_checked": True,
                    "nonliving_target": "dummy/object/child_seat positive; empty negative; human masked",
                    "static_nonliving_auxiliary": True,
                    "nonliving_role": "auxiliary classifier + zero-initialized gated logit residual",
                    "live_midpoint": args.live_midpoint,
                    "live_softness": args.live_softness,
                    "live_strength": args.live_strength,
                    "normalization": {
                        "spatial_mean": mean.tolist(),
                        "spatial_std": std.tolist(),
                        **{key: value.tolist() for key, value in norm.items()},
                    },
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
                "nonliving_auc": na,
                "nonliving_bal05": nm["macro_balanced_accuracy"],
                "nonliving_exact05": nm["exact_seat_match"],
                "static_nonliving_auc": nsm["macro_auc"],
                "static_nonliving_bal05": nsm["macro_balanced_accuracy"],
                "static_nonliving_exact05": nsm["exact_seat_match"],
                "grid_no_nonliving_occ_auc": gm["macro_auc"],
                "grid_no_nonliving_occ_exact05": gm["exact_seat_match"],
                "global_backbone_occ_auc": gbm["macro_auc"],
                "global_backbone_occ_exact05": gbm["exact_seat_match"],
                "grid_residual_abs_mean": float(np.abs(val_grid_residual).mean()),
                **{
                    f"nonliving_alpha_{seat}": float(model.residual_scale()[i].detach().cpu())
                    for i, seat in enumerate(base.SEATS)
                },
            }
        )
        print(
            f"  ep {epoch:02d}: train={train_loss} val={val_loss:.4f} "
            f"occ_auc={oa} occ_exact={om['exact_seat_match']:.3f} "
            f"living_auc={la} nonliving_auc={na} grid_exact={gm['exact_seat_match']:.3f} "
            + f"global_exact={gbm['exact_seat_match']:.3f} grid_res={np.abs(val_grid_residual).mean():.4f} "
            + f"alpha={model.residual_scale().detach().cpu().numpy().round(3).tolist()}"
            + (" best" if improved else ""),
            flush=True,
        )
        if epoch and stale >= args.patience:
            break
    save_csv(fold_out / "training_history.csv", history)
    winner = torch.load(model_file, map_location=device, weights_only=False)
    model.load_state_dict(winner["model_state"])
    save_attention_geometry(fold_out / "aux_attention_geometry.csv", model)
    save_grid_readout_stats(fold_out / "grid_readout_weights.csv", model)
    (val_occ, val_live, val_nonliving, val_static_nonliving, val_grid, val_global, val_grid_residual, _) = (
        evaluate("val")
    )
    occ_threshold = base.tune_threshold(val_occ, y_occ["val"])
    live_threshold = base.tune_threshold(val_live, y_live["val"])
    (
        test_occ,
        test_live,
        test_nonliving,
        test_static_nonliving,
        test_grid,
        test_global,
        test_grid_residual,
        _,
    ) = evaluate("test")
    metrics = {
        "fold": fold,
        "best_epoch": winner["epoch"],
        "test_n": len(split["test"]),
        "occupancy_fixed05": base.evaluate_metrics(test_occ, y_occ["test"], 0.5),
        "living_fixed05": base.evaluate_metrics(test_live, y_live["test"], 0.5),
        "nonliving_fixed05": evaluate_nonliving_metrics(
            test_nonliving, y_nonliving["test"], nonliving_valid["test"], 0.5
        ),
        "static_nonliving_fixed05": evaluate_nonliving_metrics(
            test_static_nonliving, y_nonliving["test"], nonliving_valid["test"], 0.5
        ),
        "grid_without_nonliving_residual_fixed05": base.evaluate_metrics(test_grid, y_occ["test"], 0.5),
        "global_backbone_only_fixed05": base.evaluate_metrics(test_global, y_occ["test"], 0.5),
        "grid_residual_abs_mean": float(np.abs(test_grid_residual).mean()),
        "grid_residual_abs_by_seat": {
            seat: float(np.abs(test_grid_residual[:, i]).mean()) for i, seat in enumerate(base.SEATS)
        },
        "nonliving_residual_scale": {
            seat: float(model.residual_scale()[i].detach().cpu()) for i, seat in enumerate(base.SEATS)
        },
        "occ_val_threshold": occ_threshold,
        "living_val_threshold": live_threshold,
        "occupancy_calibrated": base.evaluate_metrics(test_occ, y_occ["test"], occ_threshold),
        "living_calibrated": base.evaluate_metrics(test_live, y_live["test"], live_threshold),
    }
    base.save_json(fold_out / "final_metrics.json", metrics)
    predictions = []
    for rid, po, pl, pn, pns, pg, pglob, gres, yo, yl, yn, nv in zip(
        split["test"],
        test_occ,
        test_live,
        test_nonliving,
        test_static_nonliving,
        test_grid,
        test_global,
        test_grid_residual,
        y_occ["test"],
        y_live["test"],
        y_nonliving["test"],
        nonliving_valid["test"],
    ):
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
                    f"NonLiveTrue_{seat}": int(yn[i]),
                    f"NonLiveValid_{seat}": int(nv[i]),
                    f"NonLiveProb_{seat}": float(pn[i]),
                    f"NonLivePred05_{seat}": int(pn[i] >= 0.5),
                    f"StaticNonLiveProb_{seat}": float(pns[i]),
                    f"StaticNonLivePred05_{seat}": int(pns[i] >= 0.5),
                    f"GridNoNonlivingProb_{seat}": float(pg[i]),
                    f"GlobalBackboneProb_{seat}": float(pglob[i]),
                    f"GridResidualLogit_{seat}": float(gres[i]),
                    f"NonLiveResidualScale_{seat}": float(model.residual_scale()[i].detach().cpu()),
                }
            )
        predictions.append(item)
    save_csv(fold_out / "test_predictions_recording.csv", predictions)
    print(
        f"Fold {fold} TEST: V11 occ exact={metrics['occupancy_fixed05']['exact_seat_match']:.3f}; "
        f"living AUC={metrics['living_fixed05']['macro_auc']}; "
        f"nonliving AUC={metrics['nonliving_fixed05']['macro_auc']}",
        flush=True,
    )
    return metrics, predictions


def main():
    home = Path.home() / "Downloads"
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--csv", default=str(home / "adc_dataset/processed_v3_3_static3d/labels_windows.csv"))
    p.add_argument("--npz-dir", default=str(home / "adc_dataset/processed_v3_3_static3d"))
    p.add_argument(
        "--folds-json",
        default=str(home / "adc_folds_v2.json"),
        help="Csak a rögzített Recording_ID foldok; checkpoint nem kerül betöltésre",
    )
    p.add_argument("--output-dir", default=str(home / "adc_v11_v33_elevation_gridreadout_cv5"))
    p.add_argument("--frames", type=int, default=150)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--epochs", type=int, default=80)
    p.add_argument("--patience", type=int, default=15)
    p.add_argument("--batch-size", type=int, default=24)
    p.add_argument("--spatial-lr", type=float, default=2e-4)
    p.add_argument("--new-lr", type=float, default=2e-4)
    p.add_argument("--attention-lr", type=float, default=2e-4)
    p.add_argument("--residual-lr", type=float, default=1e-4)
    p.add_argument("--dropout", type=float, default=0.2)
    p.add_argument("--living-weight", type=float, default=0.5)
    p.add_argument(
        "--nonliving-weight",
        type=float,
        default=0.20,
        help="Auxiliary non-living masked BCE súlya; nem helyettesíti az occupancy loss-t",
    )
    p.add_argument(
        "--static-aux-weight", type=float, default=0.05, help="Static-only non-living auxiliary loss súlya"
    )
    p.add_argument("--consistency-weight", type=float, default=0.05)
    p.add_argument("--residual-scale-weight", type=float, default=0.01)
    p.add_argument("--selection-living-weight", type=float, default=0.25)
    p.add_argument("--live-midpoint", type=float, default=0.92)
    p.add_argument("--live-softness", type=float, default=0.04)
    p.add_argument("--live-strength", type=float, default=0.86)
    p.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    p.add_argument("--no-amp", action="store_true")
    args = p.parse_args()
    if (
        min(args.epochs, args.patience, args.batch_size, args.frames) < 1
        or min(
            args.spatial_lr,
            args.new_lr,
            args.attention_lr,
            args.residual_lr,
            args.living_weight,
            args.nonliving_weight,
        )
        <= 0
    ):
        p.error("Érvénytelen epochs, patience, batch-size, frames vagy learning-rate")
    if (
        args.selection_living_weight < 0
        or args.static_aux_weight < 0
        or args.consistency_weight < 0
        or args.residual_scale_weight < 0
        or not 0 <= args.dropout < 1
        or not 0 < args.live_midpoint < 1
        or not 0 < args.live_softness < 1
        or not 0 <= args.live_strength <= 1
    ):
        p.error("Érvénytelen dropout, élő-konfidencia vagy loss súly")
    out = Path(args.output_dir)
    if out.resolve() == Path(args.npz_dir).resolve() or Path(args.folds_json).resolve().is_relative_to(
        out.resolve()
    ):
        p.error("Az output-dir nem írhatja felül a bemenetet vagy a folds.json-t")
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"A kimeneti mappa nem üres: {out}")
    rows, records, excluded = base.read_manifest(args.csv)
    for r in rows:
        r["live_target"] = living_label(r)
    for rid, row in records.items():
        row["live_target"] = living_label(row)
    folds = previous.load_folds(args.folds_json, records)
    print(
        f"V11 V3.3 ELEVATION + FULL-GRID SEAT READOUT scratch: {len(records)} felvétel / {len(rows)} ablak, "
        f"kizárva={excluded}; a korábban látott CV-foldokon feltáró összehasonlítás",
        flush=True,
    )
    maps = prepare_features_v33_elevation_split(
        rows, {f"fold_{i + 1}": ids for i, ids in enumerate(folds)}, args.npz_dir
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
        ("v11_occupancy", "occupancy_fixed05"),
        ("v11_living", "living_fixed05"),
        ("v11_nonliving_aux", "nonliving_fixed05"),
        ("v11_static_nonliving_aux", "static_nonliving_fixed05"),
        ("v11_grid_without_nonliving_residual", "grid_without_nonliving_residual_fixed05"),
        ("v11_global_backbone_only", "global_backbone_only_fixed05"),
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
            "exploratory_reused_test_folds": True,
            "method": (
                "V11 V3.3 elevation: V10 attention-pooled final seat residual replaced by a zero-initialized seat-specific linear readout of the full dynamic+static 24x12x8 feature grids; auxiliary nonliving attention branches unchanged; full V8 global backbone retained; no pretrained weights; train-only normalization"
            ),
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
            nonlive_valid_examples = [(r, s) for r, s in examples if r[f"NonLiveValid_{s}"] == 1]
            nonlive_hits = sum(
                r[f"NonLiveTrue_{s}"] == r[f"NonLivePred05_{s}"] for r, s in nonlive_valid_examples
            )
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
                    "nonliving_valid_support": len(nonlive_valid_examples),
                    "nonliving_correct": nonlive_hits,
                    "nonliving_accuracy": (
                        nonlive_hits / len(nonlive_valid_examples) if nonlive_valid_examples else None
                    ),
                    "nonliving_prob_mean": float(np.mean([r[f"NonLiveProb_{s}"] for r, s in examples])),
                }
            )
    save_csv(out / "cv_by_occupant_type.csv", by_type)
    print("V11 felvételszintű öt fold, fixed 0.5:", json.dumps(stats, indent=2), flush=True)
    print(f"Kimenet: {out}", flush=True)


if __name__ == "__main__":
    main()
