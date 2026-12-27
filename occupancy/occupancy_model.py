"""A V11 occupancy-ága a living- és nonliving-részek nélkül (clean occupancy modell)."""

import importlib
import sys
from pathlib import Path

import torch
from occupancy_data import build_model
from torch import nn


class SpatialGridSeatReadout(nn.Module):
    """Ülésenkénti lineáris kiolvasás a teljes 12x8-as dinamikus és statikus rácsból.

    Nulla súlyokkal indul, ezért tanítás előtt nem módosítja a globális ág kimenetét.
    """

    def __init__(self, feature_channels=24, map_shape=(12, 8), seats=5, dropout=0.2):
        super().__init__()
        self.feature_channels = int(feature_channels)
        self.map_shape = tuple((int(x) for x in map_shape))
        self.seats = int(seats)
        self.dropout = nn.Dropout(dropout)
        in_features = 2 * self.feature_channels * self.map_shape[0] * self.map_shape[1]
        self.linear = nn.Linear(in_features, self.seats)
        nn.init.zeros_(self.linear.weight)
        nn.init.zeros_(self.linear.bias)

    def forward(self, dynamic_map, static_map):
        if dynamic_map.shape != static_map.shape:
            raise ValueError(
                f"dynamic/static feature-map alak eltér: {tuple(dynamic_map.shape)} vs {tuple(static_map.shape)}"
            )
        if dynamic_map.ndim != 4:
            raise ValueError(f"4D spatial feature-map szükséges, kapott: {tuple(dynamic_map.shape)}")
        _, channels, height, width = dynamic_map.shape
        if channels != self.feature_channels or (height, width) != self.map_shape:
            raise ValueError(
                f"V11 grid readout alakhiba: {(channels, height, width)}, várt {(self.feature_channels, *self.map_shape)}"
            )
        grid = torch.cat((dynamic_map, static_map), dim=1).flatten(1)
        return self.linear(self.dropout(grid))


class OccupancyOnlyV11(nn.Module):
    def __init__(self, dropout):
        super().__init__()
        dyn, sta = (build_model(torch, 2, dropout), build_model(torch, 2, dropout))
        self.dynamic_body, self.dynamic_head = (nn.Sequential(*list(dyn.children())[:-1]), dyn[-1])
        self.static_body, self.static_head = (nn.Sequential(*list(sta.children())[:-1]), sta[-1])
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
        for layer in (self.modal_occupancy, self.joint_occupancy[-1]):
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)
        self.grid_readout = SpatialGridSeatReadout(dropout=dropout)

    def forward(self, dynamic, static, liveness, respiration):
        d = self.dynamic_body(dynamic)
        s = self.static_body(static)
        l = self.liveness(liveness)
        r = self.respiration(respiration)
        modalities = torch.cat((l, r), dim=1)
        global_logit = (
            self.dynamic_head(d)
            + self.static_head(s)
            + self.modal_occupancy(modalities)
            + self.joint_occupancy(torch.cat((d, s, l, r), dim=1))
        )
        # A térbeli ágak az eredeti V11-hez hasonlóan itt még egyszer lefutnak.
        grid = self.grid_readout(self.dynamic_body[:4](dynamic), self.static_body[:4](static))
        return global_logit + grid


def original_module():
    path = str(Path(__file__).resolve().parent / "v11_original")
    if path not in sys.path:
        sys.path.insert(0, path)
    return importlib.import_module("train_adc_v11_v33_elevation_gridreadout_v2")


def load_retained_state(model, original_state):
    required = model.state_dict()
    missing = set(required) - set(original_state)
    if missing:
        raise ValueError(f"Missing original occupancy weights: {sorted(missing)}")
    model.load_state_dict({k: original_state[k] for k in required}, strict=True)
    return sorted(set(original_state) - set(required))


def initialize_like_original(dropout):
    # Az eredeti modell létrehozása biztosítja, hogy azonos seed mellett
    # a kezdősúlyok és a véletlengenerátor állapota is megegyezzen a V11-ével.
    reference = original_module().JointNet(dropout)
    with torch.random.fork_rng(devices=[]):
        model = OccupancyOnlyV11(dropout)
    load_retained_state(model, reference.state_dict())
    del reference
    return model
