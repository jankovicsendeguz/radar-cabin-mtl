"""Ülésenkénti élőjelenlét-detektor a V3.3 bemenetekhez (clean living modell)."""

import math

import torch
from torch import nn


class ChannelwiseSeatReadout(nn.Module):
    """Ülésenként és csatornánként tanult, előjeles súlyozott összeg a teljes térbeli rácson."""

    def __init__(self, channels, grid_shape, seats=5):
        super().__init__()
        self.channels = channels
        self.grid_shape = tuple(grid_shape)
        self.weight = nn.Parameter(torch.empty(seats, channels, *grid_shape))
        nn.init.normal_(self.weight, std=1.0 / math.sqrt(math.prod(grid_shape)))
        self.norm = nn.LayerNorm(channels)

    def forward(self, x):
        if tuple(x.shape[1:]) != (self.channels, *self.grid_shape):
            raise ValueError(
                f"Readout grid {tuple(x.shape[1:])}; expected {(self.channels, *self.grid_shape)}"
            )
        token = torch.einsum("bcn,zcn->bzc", x.flatten(2), self.weight.flatten(2))
        return self.norm(token)


class TemporalSeatEncoder(nn.Module):
    """Minden ülésre közös időbeli CNN, utána maszkolt átlag és szórás.

    A dilatációk 1, 3 és 9, a receptív mező 53 frame (kb. 5,3 s).
    """

    def __init__(self, dropout):
        super().__init__()
        self.blocks = nn.ModuleList(
            [
                nn.Sequential(nn.Conv1d(16, 24, 5, padding=2), nn.GELU(), nn.Dropout(dropout)),
                nn.Sequential(nn.Conv1d(24, 24, 5, dilation=3, padding=6), nn.GELU(), nn.Dropout(dropout)),
                nn.Sequential(nn.Conv1d(24, 24, 5, dilation=9, padding=18), nn.GELU(), nn.Dropout(dropout)),
            ]
        )

    def forward(self, tokens, mask):
        # tokens: (B, T, ülés, C), mask: (B, T)
        b, t, z, c = tokens.shape
        x = tokens.permute(0, 2, 3, 1).reshape(b * z, c, t)
        valid = mask[:, None, None, :].expand(b, z, 1, t).reshape(b * z, 1, t)
        x = torch.where(valid, x, 0.0)
        for block in self.blocks:
            x = torch.where(valid, block(x), 0.0)
        # AMP mellett is float32-ben számoljuk a momentumokat.
        x = x.float()
        w = valid.to(x.dtype)
        count = w.sum(-1).clamp_min(1.0)
        mean = (x * w).sum(-1) / count
        variance = ((x - mean[..., None]).square() * w).sum(-1) / count
        std = (variance + 1e-6).sqrt()
        return torch.cat((mean, std), dim=-1).reshape(b, z, 48)


class LivingSeatNet(nn.Module):
    def __init__(self, dropout=0.2):
        super().__init__()
        self.dropout = float(dropout)
        self.frame_encoder = nn.Sequential(
            nn.Conv2d(2, 8, 3, stride=(2, 1), padding=1),
            nn.GroupNorm(4, 8),
            nn.GELU(),
            nn.Conv2d(8, 16, 3, stride=(1, 2), padding=1),
            nn.GroupNorm(4, 16),
            nn.GELU(),
        )
        self.motion_seats = ChannelwiseSeatReadout(16, (12, 8))
        self.temporal = TemporalSeatEncoder(dropout)
        self.resp_encoder = nn.Sequential(
            nn.Conv3d(2, 8, 3, stride=(2, 1, 2), padding=1),
            nn.GroupNorm(4, 8),
            nn.GELU(),
            nn.Conv3d(8, 12, 3, stride=(1, 2, 1), padding=1),
            nn.GroupNorm(4, 12),
            nn.GELU(),
        )
        self.resp_seats = ChannelwiseSeatReadout(12, (12, 4, 8))
        self.classifier = nn.Sequential(
            nn.LayerNorm(60), nn.Linear(60, 32), nn.GELU(), nn.Dropout(dropout), nn.Linear(32, 1)
        )

    def forward(self, dynamic, respiration, frame_mask):
        if dynamic.ndim != 5 or tuple(dynamic.shape[1:2] + dynamic.shape[3:]) != (2, 24, 16):
            raise ValueError("dynamic must have shape (B,2,T,24,16)")
        b, _, t, _, _ = dynamic.shape
        if tuple(respiration.shape) != (b, 2, 24, 8, 16) or tuple(frame_mask.shape) != (b, t):
            raise ValueError("Invalid respiration or frame_mask shape")
        mask = frame_mask.bool()
        # A kimaszkolt frame-ek nullázva mennek be a CNN-be.
        x = torch.where(mask[:, None, :, None, None], dynamic, 0.0)
        x = x.permute(0, 2, 1, 3, 4).reshape(b * t, 2, 24, 16)
        motion = self.motion_seats(self.frame_encoder(x)).reshape(b, t, 5, 16)
        temporal = self.temporal(motion, mask)
        breathing = self.resp_seats(self.resp_encoder(respiration))
        return self.classifier(torch.cat((temporal, breathing), dim=-1)).squeeze(-1)
