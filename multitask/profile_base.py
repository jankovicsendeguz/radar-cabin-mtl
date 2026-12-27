"""Közös mérőfüggvények: modellméret, MAC-becslés, késleltetés és GPU-memória."""

import gc
import io
import time

import numpy as np
import torch
from living_components import ChannelwiseSeatReadout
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
