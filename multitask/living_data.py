"""A living modell bemenetei, célváltozója és normalizációja."""

from collections import defaultdict
from pathlib import Path

import common
import numpy as np
import torch
from torch.utils.data import Dataset


def living_target(row):
    y = np.array([t == "human" for t in row["types"]], dtype=np.float32)
    for i, seat in enumerate(common.SEATS):
        key = "Live_" + seat
        if key in row:
            try:
                actual = float(row[key])
            except (ValueError, TypeError) as error:
                raise ValueError(f"{row['Recording_ID']}: invalid {key}") from error
            if actual not in (0.0, 1.0) or actual != y[i]:
                raise ValueError(f"{row['Recording_ID']}: corrected Seat_{seat} conflicts with {key}")
    return y


def read_labels(path):
    rows, records, excluded = common.read_manifest(path)
    for row in rows:
        if "Frames" in row and float(row["Frames"]) != 150:
            raise ValueError("This protocol requires original 150-frame V3.3 windows")
        row["living_target"] = living_target(row)
    return rows, records, excluded


def load_window(path, frames=150):
    with np.load(path, allow_pickle=False) as z:
        required = {"spatial", "liveness", "resp_power", "resp_ratio", "frame_mask"}
        missing = required - set(z.files)
        if missing:
            raise ValueError(f"{path}: missing V3.3 features {sorted(missing)}")
        spatial = np.asarray(z["spatial"], dtype=np.float32)
        live = np.asarray(z["liveness"], dtype=np.float32)
        power = np.asarray(z["resp_power"], dtype=np.float32)
        ratio = np.asarray(z["resp_ratio"], dtype=np.float32)
        mask = np.asarray(z["frame_mask"], dtype=bool)
    if spatial.shape != (frames, 24, 16) or live.shape != (frames, 24) or mask.shape != (frames,):
        raise ValueError(
            f"{path}: wrong dynamic/liveness/mask shapes {spatial.shape}/{live.shape}/{mask.shape}"
        )
    if power.shape != (24, 8, 16) or ratio.shape != power.shape or mask.sum() < 2:
        raise ValueError(f"{path}: wrong respiratory shape or fewer than 2 valid frames")
    if not all(np.isfinite(a).all() for a in (spatial[mask], live[mask], power, ratio)):
        raise ValueError(f"{path}: nonfinite valid features")
    # A különbség az adott irány részesedése a teljes dinamikus teljesítményből (dB).
    safe_spatial = np.where(mask[:, None, None], spatial, 0.0)
    safe_live = np.where(mask[:, None], live, 0.0)
    dynamic = np.stack((safe_spatial, safe_spatial - safe_live[..., None]))
    respiration = np.stack((power - np.median(power), np.clip(ratio, 0.0, 1.0)))
    return dynamic.astype(np.float32), respiration.astype(np.float32), mask


def load_cache(rows, npz_dir):
    missing = [r["Filename"] for r in rows if not (Path(npz_dir) / r["Filename"]).is_file()]
    if missing:
        raise FileNotFoundError(f"{len(missing)} NPZ files missing. First 5: {missing[:5]}")
    cache = {}
    for i, row in enumerate(rows):
        cache[row["Filename"]] = load_window(Path(npz_dir) / row["Filename"])
        if (i + 1) % 200 == 0:
            print(f"Features loaded: {i + 1}/{len(rows)}", flush=True)
    return cache


def fit_normalization(train_rows, cache):
    grouped = defaultdict(list)
    for row in train_rows:
        d, r, mask = cache[row["Filename"]]
        d = d[:, mask].astype(np.float64)
        r = r.astype(np.float64)
        grouped[row["Recording_ID"]].append(
            (d.mean((1, 2, 3)), np.square(d).mean((1, 2, 3)), r.mean((1, 2, 3)), np.square(r).mean((1, 2, 3)))
        )
    if not grouped:
        raise ValueError("Empty normalization train set")
    stats = [
        np.stack([np.stack([w[i] for w in seq]).mean(0) for seq in grouped.values()]).mean(0)
        for i in range(4)
    ]
    dm, d2, rm, r2 = stats
    return {
        "dynamic_mean": dm.astype("f4"),
        "dynamic_std": np.sqrt(np.maximum(d2 - dm**2, 1e-6)).astype("f4"),
        "resp_mean": rm.astype("f4"),
        "resp_std": np.sqrt(np.maximum(r2 - rm**2, 1e-6)).astype("f4"),
    }


def serialize_norm(norm):
    return {k: v.tolist() for k, v in norm.items()}


def normalize(inputs, norm):
    d, r, mask = inputs
    d = np.clip(
        (d - norm["dynamic_mean"][:, None, None, None]) / norm["dynamic_std"][:, None, None, None], -8.0, 8.0
    ).astype("f4")
    d[:, ~mask] = 0.0
    r = np.clip(
        (r - norm["resp_mean"][:, None, None, None]) / norm["resp_std"][:, None, None, None], -8.0, 8.0
    ).astype("f4")
    return d, r, mask


class LivingWindows(Dataset):
    def __init__(self, rows, cache, norm):
        self.rows, self.cache, self.norm = rows, cache, norm

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        d, r, mask = normalize(self.cache[row["Filename"]], self.norm)
        return (
            torch.from_numpy(d),
            torch.from_numpy(r),
            torch.from_numpy(mask),
            torch.from_numpy(row["living_target"].copy()),
        )
