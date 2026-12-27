"""Az MTL modell bemenetei: living bemenetek és a kétsávos statikus térkép."""

from collections import defaultdict
from pathlib import Path

import living_data
import numpy as np
import torch
from occupancy_data import summarize_npz_v33_elevation_split
from torch.utils.data import Dataset


def read_labels(path):
    rows, records, excluded = living_data.read_labels(path)
    for row in rows:
        row["occupancy_target"] = np.array([t != "empty" for t in row["types"]], dtype="f4")
        if np.any(row["living_target"] > row["occupancy_target"]):
            raise ValueError("Inconsistent nested targets")
    return rows, records, excluded


def load_window(path):
    d, r, m = living_data.load_window(path)
    s = summarize_npz_v33_elevation_split(path)[:2]
    return d, r, m, s


def load_cache(rows, npz_dir):
    return {r["Filename"]: load_window(Path(npz_dir) / r["Filename"]) for r in rows}


def fit_normalization(rows, cache):
    norm = living_data.fit_normalization(rows, {k: v[:3] for k, v in cache.items()})
    groups = defaultdict(list)
    for row in rows:
        s = cache[row["Filename"]][3].astype("f8")
        groups[row["Recording_ID"]].append((s.mean((1, 2)), (s * s).mean((1, 2))))
    mean, second = np.stack([np.mean(v, axis=0) for v in groups.values()]).mean(0)
    norm.update(
        static_mean=mean.astype("f4"), static_std=np.sqrt(np.maximum(second - mean**2, 1e-6)).astype("f4")
    )
    return norm


def normalize(inputs, norm):
    d, r, m = living_data.normalize(inputs[:3], norm)
    s = np.clip(
        (inputs[3] - norm["static_mean"][:, None, None]) / norm["static_std"][:, None, None], -8, 8
    ).astype("f4")
    return d, r, m, s


class Windows(Dataset):
    def __init__(self, rows, cache, norm):
        self.rows, self.cache, self.norm = rows, cache, norm

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        row = self.rows[i]
        return (
            *[torch.from_numpy(x) for x in normalize(self.cache[row["Filename"]], self.norm)],
            torch.from_numpy(np.stack((row["occupancy_target"], row["living_target"]))),
        )
