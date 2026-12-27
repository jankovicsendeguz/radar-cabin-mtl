"""A clean living modell erőforrásigénye (paraméter, MAC, késleltetés, memória)."""

import argparse
import gc
import hashlib
import io
import json
import platform
import time
from pathlib import Path

import common
import numpy as np
import torch
from model import ChannelwiseSeatReadout, LivingSeatNet
from torch import nn


def model_size(model):
    buffer = io.BytesIO()
    torch.save(model.state_dict(), buffer)
    return {
        "trainable_parameters": sum((p.numel() for p in model.parameters() if p.requires_grad)),
        "total_parameters": sum((p.numel() for p in model.parameters())),
        "parameter_bytes": sum((p.numel() * p.element_size() for p in model.parameters())),
        "buffer_bytes": sum((p.numel() * p.element_size() for p in model.buffers())),
        "state_dict_serialized_bytes": len(buffer.getvalue()),
    }


def mac_estimate(model, inputs):
    counts = {"conv_linear_macs": 0}
    handles = []

    def hook(layer, args, out):
        if isinstance(layer, (nn.Conv1d, nn.Conv2d, nn.Conv3d)):
            n = out.numel() * (layer.in_channels // layer.groups) * int(np.prod(layer.kernel_size))
        else:
            n = out.numel() * layer.in_features
        counts["conv_linear_macs"] += int(n)

    for m in model.modules():
        if isinstance(m, (nn.Conv1d, nn.Conv2d, nn.Conv3d, nn.Linear)):
            handles.append(m.register_forward_hook(hook))
    try:
        with torch.inference_mode():
            model(*inputs)
    finally:
        for h in handles:
            h.remove()
    counts["twice_conv_linear_macs_flop_estimate"] = 2 * counts["conv_linear_macs"]
    counts["scope"] = (
        "Executed Conv1d/Conv2d/Conv3d/Linear only, including repeated calls. Excludes attention einsum, nonlinearities, normalization, pooling, softmax and elementwise arithmetic. NOT total FLOPs."
    )
    return counts


def benchmark_model(model, inputs_cpu, device, amp, warmup, repeats):
    model.eval().to(device)
    inputs = tuple((x.to(device) for x in inputs_cpu))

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


def readout_macs(model, inputs):
    total = [0]
    handles = []

    def count(layer, args, out):
        total[0] += int(args[0].shape[0] * layer.weight.numel())

    for layer in model.modules():
        if isinstance(layer, ChannelwiseSeatReadout):
            handles.append(layer.register_forward_hook(count))
    try:
        with torch.inference_mode():
            model(*inputs)
    finally:
        for h in handles:
            h.remove()
    return total[0]


def profile_living(
    out, device_name="auto", batch=1, warmup=10, repeats=100, amp=False, checkpoint=None, sample_npz=None
):
    if min(batch, warmup, repeats) < 1:
        raise ValueError("Positive batch/warmup/repeats required")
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
        ck = torch.load(checkpoint, map_location="cpu", weights_only=False) if checkpoint else None
        model = LivingSeatNet(**ck["model_config"]) if ck else LivingSeatNet()
        if ck:
            model.load_state_dict(ck["model_state"])
        if sample_npz:
            if not ck:
                raise ValueError("--sample-npz requires a checkpoint with train-fitted normalization")
            from dataset import load_window, normalize

            norm = {k: np.asarray(v, np.float32) for k, v in ck["normalization"].items()}
            d, r, m = normalize(load_window(sample_npz), norm)
            inputs = tuple(
                torch.from_numpy(a).unsqueeze(0).repeat((batch,) + (1,) * a.ndim) for a in (d, r, m)
            )
            kind = "real V3.3 window, checkpoint TRAIN normalization; no fitting"
        else:
            gen = torch.Generator().manual_seed(6789)
            inputs = (
                torch.randn(batch, 2, 150, 24, 16, generator=gen),
                torch.randn(batch, 2, 24, 8, 16, generator=gen),
                torch.ones(batch, 150, dtype=torch.bool),
            )
            kind = "fixed synthetic normalized float32 features and all-valid mask"
        model.eval()
        readout_count = readout_macs(model, inputs)
        passes = [benchmark_model(model, inputs, device, amp, warmup, repeats) for _ in range(2)]
        result = {
            **passes[0],
            "latency_ms_median": float(np.mean([r["latency_ms_median"] for r in passes])),
            "latency_two_pass_ms": [r["latency_ms_median"] for r in passes],
            "measurement_passes": passes,
            "seat_readout_mac_estimate": readout_count,
            "conv_linear_plus_seat_readout_mac_estimate": passes[0]["conv_linear_macs"] + readout_count,
            "scope": "Conv/Linear MACs use same convention as clean occupancy, now also including Conv1d. Separate seat readout einsum MAC estimate. Neither is full FLOPs; exclude GroupNorm/LayerNorm/GELU/dropout/masked moments/pointwise/reshape/memory costs.",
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
                "frames": 150,
                "warmup": warmup,
                "repeats_per_pass": repeats,
                "latency_definition": "mean of two pass medians; each pass p95/mean retained separately",
                "same_input_sha256": hashlib.sha256(
                    b"".join(x.numpy().tobytes() for x in inputs)
                ).hexdigest(),
                "input_shapes": [list(x.shape) for x in inputs],
                "input_kind": kind,
                "timing": "host perf_counter with CUDA synchronization per repetition, eager eval/inference_mode",
                "scope": "forward only; excludes ADC DSP/NPZ loading/normalization/transfers/recording aggregation",
                "memory": "peak allocated and model+input baseline-subtracted incremental peak, after warmup; CPU=null; reserved allocator-dependent",
            },
        }
        if checkpoint:
            result["checkpoint_file_bytes"] = Path(checkpoint).stat().st_size
    common.save_json(out, result)
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", default="living_resources.json")
    p.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--batch", type=int, default=1)
    p.add_argument("--warmup", type=int, default=10)
    p.add_argument("--repeats", type=int, default=100)
    p.add_argument("--amp", action="store_true")
    p.add_argument("--checkpoint")
    p.add_argument("--sample-npz")
    a = p.parse_args()
    out = Path(a.out)
    if out.exists():
        raise FileExistsError(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(a.threads)
    result = profile_living(out, a.device, a.batch, a.warmup, a.repeats, a.amp, a.checkpoint, a.sample_npz)
    print(json.dumps(result, indent=2))
