"""Részlegesen megosztott occupancy-living modell."""

import torch
from living_components import ChannelwiseSeatReadout, LivingSeatNet
from torch import nn


class OccupancyLivingMTL(LivingSeatNet):
    def __init__(self, dropout=0.2):
        super().__init__(dropout)
        self.static_encoder = nn.Sequential(
            nn.Conv2d(2, 12, 3, padding=1), nn.GELU(), nn.Conv2d(12, 24, 3, stride=2, padding=1), nn.GELU()
        )
        # 16 átlag + 16 szórás a közös encoderből, 24 csatorna a statikus ágból.
        self.occ_global = nn.Sequential(
            nn.AdaptiveAvgPool2d((3, 2)),
            nn.Flatten(),
            nn.Linear(56 * 3 * 2, 64),
            nn.LayerNorm(64),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(64, 5),
        )
        self.occ_grid = nn.Sequential(nn.Dropout(dropout), nn.Flatten(), nn.Linear(56 * 12 * 8, 5))
        nn.init.zeros_(self.occ_grid[-1].weight)
        nn.init.zeros_(self.occ_grid[-1].bias)
        # Az occupancy-ág külön kiolvasást kap a közös légzési térképről.
        self.occ_resp_seats = ChannelwiseSeatReadout(12, (12, 4, 8))
        self.occ_resp_head = nn.Sequential(nn.Linear(12, 16), nn.GELU(), nn.Linear(16, 1))

    def forward(self, dynamic, respiration, frame_mask, static):
        b, c, t, r, a = dynamic.shape
        if (c, t, r, a) != (2, 150, 24, 16) or static.shape != (b, 2, 24, 16):
            raise ValueError("Expected B2x150x24x16 dynamic and B2x24x16 EL2")
        if respiration.shape != (b, 2, 24, 8, 16) or frame_mask.shape != (b, t):
            raise ValueError("Respiration/mask shape mismatch")
        mask = frame_mask.bool()
        x = (
            torch.where(mask[:, None, :, None, None], dynamic, 0.0)
            .permute(0, 2, 1, 3, 4)
            .reshape(b * t, 2, 24, 16)
        )
        shared = self.frame_encoder(x)
        motion = self.motion_seats(shared).reshape(b, t, 5, 16)
        temporal = self.temporal(motion, mask)
        breath = self.resp_encoder(respiration)
        living = self.classifier(torch.cat((temporal, self.resp_seats(breath)), -1)).squeeze(-1)
        frames = shared.reshape(b, t, 16, 12, 8).float()
        w = mask[:, :, None, None, None].to(frames.dtype)
        n = w.sum(1).clamp_min(1.0)
        mean = (frames * w).sum(1) / n
        std = (((frames - mean[:, None]).square() * w).sum(1) / n + 1e-6).sqrt()
        grid = torch.cat((mean, std, self.static_encoder(static)), 1)
        occupancy = (
            self.occ_global(grid)
            + self.occ_grid(grid)
            + self.occ_resp_head(self.occ_resp_seats(breath)).squeeze(-1)
        )
        return {"occupancy": occupancy, "living": living}
