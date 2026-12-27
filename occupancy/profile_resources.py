#!/usr/bin/env python3
"""Az eredeti V11 és a clean occupancy modell erőforrásigénye (paraméter, MAC, késleltetés, memória).

Csak a forward futást méri. A MAC a Conv és Linear rétegekre vonatkozik.
"""

import argparse
import gc
import hashlib
import io
import json
import platform
import time
from pathlib import Path

import numpy as np
import occupancy_data as data
import torch
from occupancy_model import OccupancyOnlyV11, load_retained_state, original_module
from torch import nn


def model_size(model):
    buffer = io.BytesIO()
    torch.save(model.state_dict(), buffer)
    return {
        "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
        "total_parameters": sum(p.numel() for p in model.parameters()),
        "parameter_bytes": sum(p.numel() * p.element_size() for p in model.parameters()),
        "buffer_bytes": sum(p.numel() * p.element_size() for p in model.buffers()),
        "state_dict_serialized_bytes": len(buffer.getvalue()),
    }


def mac_estimate(model, inputs):
    counts = {"conv_linear_macs": 0}
    handles = []

    def hook(layer, args, out):
        if isinstance(layer, (nn.Conv2d, nn.Conv3d)):
            n = out.numel() * (layer.in_channels // layer.groups) * int(np.prod(layer.kernel_size))
        else:
            n = out.numel() * layer.in_features
        counts["conv_linear_macs"] += int(n)

    for m in model.modules():
        if isinstance(m, (nn.Conv2d, nn.Conv3d, nn.Linear)):
            handles.append(m.register_forward_hook(hook))
    try:
        with torch.inference_mode():
            model(*inputs)
    finally:
        for h in handles:
            h.remove()
    counts["twice_conv_linear_macs_flop_estimate"] = 2 * counts["conv_linear_macs"]
    counts["scope"] = (
        "Executed Conv2d/Conv3d/Linear only, including repeated calls. Excludes attention einsum, nonlinearities, normalization, pooling, softmax and elementwise arithmetic. NOT total FLOPs."
    )
    return counts


def benchmark_model(model, inputs_cpu, device, amp, warmup, repeats):
    model.eval().to(device)
    inputs = tuple(x.to(device) for x in inputs_cpu)

    def sync():
        if device.type == "cuda":
            torch.cuda.synchronize(device)

    def call():
        with torch.inference_mode(), torch.autocast(device_type=device.type, enabled=amp):
            return model(*inputs)

    for _ in range(warmup):
        call()
    sync()
    mem = {
        "peak_gpu_allocated_bytes": None,
        "incremental_peak_gpu_allocated_bytes": None,
        "gpu_allocated_baseline_bytes": None,
        "peak_gpu_reserved_bytes": None,
    }
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
        baseline = torch.cuda.memory_allocated(device)
        call()
        sync()
        peak = torch.cuda.max_memory_allocated(device)
        mem = {
            "peak_gpu_allocated_bytes": peak,
            "incremental_peak_gpu_allocated_bytes": peak - baseline,
            "gpu_allocated_baseline_bytes": baseline,
            "peak_gpu_reserved_bytes": torch.cuda.max_memory_reserved(device),
        }
    timings = []
    for _ in range(repeats):
        sync()
        start = time.perf_counter()
        call()
        sync()
        timings.append((time.perf_counter() - start) * 1000)
    result = {
        **model_size(model),
        **mac_estimate(model, inputs),
        **mem,
        "latency_ms_median": float(np.median(timings)),
        "latency_ms_mean": float(np.mean(timings)),
        "latency_ms_p95": float(np.percentile(timings, 95)),
    }
    model.cpu()
    del inputs
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return result


def profile_pair(
    out,
    device_name="auto",
    frames=150,
    batch=1,
    warmup=10,
    repeats=100,
    amp=False,
    dropout=0.2,
    checkpoint=None,
):
    if repeats < 1 or warmup < 1 or batch < 1:
        raise ValueError("Positive repetitions/warmup/batch required")
    device = torch.device(
        "cuda"
        if device_name == "auto" and torch.cuda.is_available()
        else "cpu"
        if device_name == "auto"
        else device_name
    )
    amp = bool(amp and device.type == "cuda")
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(12345)
        original = original_module().JointNet(dropout).eval()
        clean = OccupancyOnlyV11(dropout).eval()
        if checkpoint:
            ck = torch.load(checkpoint, map_location="cpu", weights_only=False)
            original.load_state_dict(ck["model_state"])
        load_retained_state(clean, original.state_dict())
        generator = torch.Generator().manual_seed(6789)
        inputs = tuple(
            torch.randn(shape, generator=generator)
            for shape in [
                (batch, 2, 24, 16),
                (batch, 2, 24, 16),
                (batch, 1, frames, 24),
                (batch, 2, 24, 8, 16),
            ]
        )
        # A-B-B-A sorrend, hogy a mérési sorrend ne torzítson.
        measurements = {"original_v11": [], "clean_occupancy": []}
        for name, model in [
            ("original_v11", original),
            ("clean_occupancy", clean),
            ("clean_occupancy", clean),
            ("original_v11", original),
        ]:
            measurements[name].append(benchmark_model(model, inputs, device, amp, warmup, repeats))
    aggregate = {}
    for name, runs in measurements.items():
        aggregate[name] = {
            **runs[0],
            "latency_ms_median": float(np.mean([r["latency_ms_median"] for r in runs])),
            "latency_two_pass_ms": [r["latency_ms_median"] for r in runs],
            "measurement_passes": runs,
        }
    a, b = aggregate["original_v11"], aggregate["clean_occupancy"]
    result = {
        "environment": {
            "torch": torch.__version__,
            "python": platform.python_version(),
            "platform": platform.platform(),
            "device": str(device),
            "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
            "cpu_threads": torch.get_num_threads(),
            "amp": amp,
            "cuda_version": torch.version.cuda,
            "cudnn_version": torch.backends.cudnn.version(),
        },
        "protocol": {
            "batch": batch,
            "frames": frames,
            "warmup": warmup,
            "repeats_per_pass": repeats,
            "order": ["original", "clean", "clean", "original"],
            "same_input_sha256": hashlib.sha256(b"".join(x.numpy().tobytes() for x in inputs)).hexdigest(),
            "input_shapes": [list(x.shape) for x in inputs],
            "input_kind": "fixed synthetic normalized float32 tensors; same values for both",
            "latency_scope": "model forward including original returned tuple and internal diagnostic forwards; excludes input transfer/preprocessing/loading/recording aggregation",
            "timing": "host perf_counter with CUDA synchronize each repetition; no torch.compile",
            "memory": "single compared model resident; CUDA allocated baseline includes model+inputs; incremental peak subtracts this baseline; reserved is allocator/cache dependent",
            "weights": str(checkpoint)
            if checkpoint
            else "random original weights, retained weights copied into clean",
        },
        **aggregate,
        "reduction_percent": {
            key: 100 * (a[key] - b[key]) / a[key] if a[key] else None
            for key in (
                "total_parameters",
                "trainable_parameters",
                "parameter_bytes",
                "state_dict_serialized_bytes",
                "conv_linear_macs",
                "latency_ms_median",
            )
        },
    }
    data.save_json(out, result)
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", default="resources_local.json")
    p.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    p.add_argument("--frames", type=int, default=150)
    p.add_argument("--batch", type=int, default=1)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--warmup", type=int, default=10)
    p.add_argument("--repeats", type=int, default=100)
    p.add_argument("--amp", action="store_true")
    p.add_argument("--original-checkpoint")
    a = p.parse_args()
    out = Path(a.out)
    if out.exists():
        raise FileExistsError(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(a.threads)
    r = profile_pair(
        out, a.device, a.frames, a.batch, a.warmup, a.repeats, a.amp, checkpoint=a.original_checkpoint
    )
    print(json.dumps({k: r[k] for k in ("original_v11", "clean_occupancy", "reduction_percent")}, indent=2))
