"""Runtime parameter count and real wall-clock inference latency profiler."""

from __future__ import annotations

import time
from typing import Any, Callable, Dict

import numpy as np
import torch
import torch.nn as nn


class ModelProfiler:
    """Measures genuine parameter counts, memory footprint, and forward latency."""

    @staticmethod
    def count_parameters(model: nn.Module) -> Dict[str, Any]:
        total = sum(p.numel() for p in model.parameters())
        trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        param_bytes = sum(p.numel() * p.element_size() for p in model.parameters())
        return {
            "total_parameters": int(total),
            "trainable_parameters": int(trainable),
            "frozen_parameters": int(total - trainable),
            "weight_memory_mb": round(param_bytes / (1024**2), 3),
        }

    @staticmethod
    def profile_macs_flops(
        model: nn.Module,
        *inputs: Any,
        **kwargs: Any,
    ) -> Dict[str, float]:
        """Measure genuine forward-pass MACs and FLOPs via PyTorch module hooks."""
        macs_accum = 0.0
        handles = []

        def _conv2d_hook(mod: nn.Conv2d, _inp: Any, out: torch.Tensor) -> None:
            nonlocal macs_accum
            if isinstance(out, torch.Tensor) and out.ndim == 4:
                b, c_out, h_out, w_out = out.shape
                k_h, k_w = mod.kernel_size
                c_in_grp = mod.in_channels // mod.groups
                macs_accum += float(b * c_out * h_out * w_out * c_in_grp * k_h * k_w)

        def _linear_hook(mod: nn.Linear, inp: Any, out: torch.Tensor) -> None:
            nonlocal macs_accum
            x = inp[0] if isinstance(inp, tuple) and inp else out
            batch_elements = float(x.numel() // max(1, mod.in_features))
            macs_accum += batch_elements * float(mod.in_features * mod.out_features)

        def _mha_hook(mod: nn.MultiheadAttention, inp: Any, _out: Any) -> None:
            nonlocal macs_accum
            if isinstance(inp, tuple) and len(inp) >= 3 and isinstance(inp[0], torch.Tensor):
                q, k = inp[0], inp[1]
                if mod.batch_first:
                    b, tgt_len, d = q.shape
                    src_len = k.shape[1]
                else:
                    tgt_len, b, d = q.shape
                    src_len = k.shape[0]
                macs_accum += float(b) * (
                    float(tgt_len) * float(d * d) * 2.0
                    + float(src_len) * float(d * d) * 2.0
                    + 2.0 * float(tgt_len) * float(src_len) * float(d)
                )

        def _norm_hook(_mod: nn.Module, inp: Any, _out: Any) -> None:
            nonlocal macs_accum
            if isinstance(inp, tuple) and inp and isinstance(inp[0], torch.Tensor):
                macs_accum += float(inp[0].numel()) * 2.0

        for sub in model.modules():
            if isinstance(sub, nn.Conv2d):
                handles.append(sub.register_forward_hook(_conv2d_hook))
            elif isinstance(sub, nn.Linear):
                handles.append(sub.register_forward_hook(_linear_hook))
            elif isinstance(sub, nn.MultiheadAttention):
                handles.append(sub.register_forward_hook(_mha_hook))
            elif isinstance(sub, (nn.BatchNorm1d, nn.BatchNorm2d, nn.LayerNorm)):
                handles.append(sub.register_forward_hook(_norm_hook))

        was_training = model.training
        model.eval()
        try:
            with torch.no_grad():
                model(*inputs, **kwargs)
        finally:
            for handle in handles:
                handle.remove()
            if was_training:
                model.train()

        total_flops = macs_accum * 2.0
        return {
            "total_macs": float(macs_accum),
            "total_flops": float(total_flops),
            "mflops": round(total_flops / 1e6, 4),
            "gflops": round(total_flops / 1e9, 6),
        }

    @staticmethod
    def benchmark_latency(
        fn: Callable[[], Any],
        warmup_runs: int = 5,
        measure_runs: int = 25,
    ) -> Dict[str, float]:
        """Measure empirical wall-clock mean, p95, and throughput using perf_counter."""
        for _ in range(warmup_runs):
            fn()
        if torch.cuda.is_available():
            torch.cuda.synchronize()

        times_ms = []
        for _ in range(measure_runs):
            t0 = time.perf_counter()
            fn()
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            times_ms.append((time.perf_counter() - t0) * 1000.0)

        arr = np.asarray(times_ms, dtype=np.float64)
        mean_ms = float(np.mean(arr))
        return {
            "mean_ms": round(mean_ms, 3),
            "p95_ms": round(float(np.percentile(arr, 95)), 3),
            "min_ms": round(float(np.min(arr)), 3),
            "max_ms": round(float(np.max(arr)), 3),
            "throughput_calls_per_sec": round(1000.0 / max(1e-6, mean_ms), 2),
        }
