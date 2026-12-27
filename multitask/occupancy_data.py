"""A statikus térkép előállítása és a clean occupancy modell térbeli ága."""

from pathlib import Path

import numpy as np

SEATS = ("D", "FP", "RL", "RC", "RR")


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
        if dyn.ndim != 3 or mask.shape != (dyn.shape[0],) or (not mask.any()):
            raise ValueError(f"{path}: hibás spatial/frame_mask: {dyn.shape}, {mask.shape}")
        if s3.shape[0] != dyn.shape[1] or s3.shape[2] != dyn.shape[2]:
            raise ValueError(f"{path}: static3d/dynamic térbeli alak eltér: {s3.shape} vs {dyn.shape}")
        if not np.isfinite(s3).all() or not np.isfinite(dyn[mask]).all():
            raise ValueError(f"{path}: NaN/Inf feature")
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
