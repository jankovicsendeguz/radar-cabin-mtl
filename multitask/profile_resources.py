"""Az egymás után futtatott két egyfeladatos modell és az MTL modell erőforrásigénye."""

import argparse
import hashlib
import json
import platform
from pathlib import Path

import common
import numpy as np
import torch
from living_components import LivingSeatNet
from model import OccupancyLivingMTL
from occupancy_model import OccupancyOnlyV11
from profile_base import benchmark_model, readout_macs
from torch import nn


class SequentialPair(nn.Module):
    def __init__(self):
        super().__init__()
        self.occupancy = OccupancyOnlyV11(0.2)
        self.living = LivingSeatNet(0.2)

    def forward(self, d, r, m, s, od, ol):
        occ = self.occupancy(od, s, ol, r)
        live = self.living(d, r, m)
        return occ, live


def inputs():
    g = torch.Generator().manual_seed(6789)
    d = torch.randn(1, 2, 150, 24, 16, generator=g)
    r = torch.randn(1, 2, 24, 8, 16, generator=g)
    m = torch.ones(1, 150, dtype=torch.bool)
    s = torch.randn(1, 2, 24, 16, generator=g)
    od = torch.stack((d[:, 0].mean(1), d[:, 0].std(1, correction=0)), 1)
    ol = d[:, 0].mean(-1).unsqueeze(1)
    return d, r, m, s, od, ol


def profile(out, device_name="auto", amp=False, threads=4, warmup=10, repeats=100, checkpoint=None):
    if min(threads, warmup, repeats) < 1:
        raise ValueError("Positive threads/warmup/repeats required")
    torch.set_num_threads(threads)
    device = torch.device(
        "cuda"
        if device_name == "auto" and torch.cuda.is_available()
        else "cpu"
        if device_name == "auto"
        else device_name
    )
    amp = bool(amp and device.type == "cuda")
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(42)
        mtl = OccupancyLivingMTL().eval()
        pair = SequentialPair().eval()
        if checkpoint:
            ck = torch.load(checkpoint, map_location="cpu", weights_only=False)
            mtl = OccupancyLivingMTL(**ck["model_config"]).eval()
            mtl.load_state_dict(ck["model_state"])
        x = inputs()
        mi = x[:4]
        models = {
            "mtl": (mtl, mi),
            "sequential_single_task_pair": (pair, x),
            "clean_occupancy": (pair.occupancy, (x[4], x[3], x[5], x[1])),
            "clean_living": (pair.living, x[:3]),
        }
        readouts = {k: readout_macs(m, xx) for k, (m, xx) in models.items()}
        passes = {k: [] for k in models}
        # A két egyfeladatos modell együtt van a GPU-n, az éppen nem mért modell a CPU-n marad.
        for key in [
            "sequential_single_task_pair",
            "mtl",
            "mtl",
            "sequential_single_task_pair",
            "clean_occupancy",
            "clean_living",
            "clean_living",
            "clean_occupancy",
        ]:
            m, xx = models[key]
            passes[key].append(benchmark_model(m, xx, device, amp, warmup, repeats))
        result = {
            k: {
                **v[0],
                "latency_ms_median": float(np.mean([z["latency_ms_median"] for z in v])),
                "measurement_passes": v,
                "seat_readout_macs": readouts[k],
                "partial_macs_with_readout": v[0]["conv_linear_macs"] + readouts[k],
            }
            for k, v in passes.items()
        }
        base = result["sequential_single_task_pair"]
        new = result["mtl"]
        keys = [
            "total_parameters",
            "state_dict_serialized_bytes",
            "conv_linear_macs",
            "partial_macs_with_readout",
            "latency_ms_median",
            "peak_gpu_allocated_bytes",
        ]
        result["reduction_percent"] = {k: 100 * (1 - new[k] / base[k]) if base[k] else None for k in keys}
        result["environment"] = {
            "torch": torch.__version__,
            "python": platform.python_version(),
            "device": str(device),
            "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
            "threads": threads,
            "amp": amp,
        }
        result["protocol"] = {
            "batch": 1,
            "frames": 150,
            "warmup": warmup,
            "repeats_per_pass": repeats,
            "pair_order": "occupancy then living, both outputs retained",
            "input_sha256": hashlib.sha256(b"".join(a.numpy().tobytes() for a in x)).hexdigest(),
            "input": "fixed synthetic finite tensors, matching existing input shapes; not benchmark accuracy or exact physical normalized input",
            "scope": "forward only, no loading/DSP/normalization/H2D; host sync timing, 2 pass medians averaged",
            "mac_scope": "executed Conv1d/2d/3d/Linear; seat einsum separately. Excludes normalization/GELU/moments/pooling/elementwise/memory. NOT full FLOPs",
            "memory": "measured pair peak, not sum. allocated baseline=model+input; incremental peak separate; CPU=null",
            "weights": "scratch reference models for forward cost; optional MTL checkpoint. No weight-dependent pruning/conditional execution",
        }
        if checkpoint:
            result["mtl"]["checkpoint_file_bytes"] = Path(checkpoint).stat().st_size
    common.save_json(out, result)
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", default="resources_pair_vs_mtl.json")
    p.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    p.add_argument("--amp", action="store_true")
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--warmup", type=int, default=10)
    p.add_argument("--repeats", type=int, default=100)
    p.add_argument("--checkpoint")
    a = p.parse_args()
    out = Path(a.out)
    if out.exists():
        raise FileExistsError(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    print(json.dumps(profile(out, a.device, a.amp, a.threads, a.warmup, a.repeats, a.checkpoint), indent=2))
