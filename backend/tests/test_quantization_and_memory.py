"""Quantization speedup/mAP gate & 1,000-frame bounded memory regression tests."""

from __future__ import annotations

import gc
import os

import cv2
import numpy as np
import psutil
import pytest

from app.ml.dataset import generate_pcb_sample
from app.services.inference import get_visionqc_engine


def test_quantization_benchmark_meets_speedup_and_map_slo():
    engine = get_visionqc_engine()
    if not engine.is_ready:
        pytest.skip("VisionQC ONNX models not trained yet.")

    report = engine.benchmark_report
    assert report["effective_edge_speedup"] >= 2.0, (
        f"Expected >= 2.0x speedup, got {report['effective_edge_speedup']}"
    )
    assert report["map_delta_pct"] <= 1.5, f"Expected <= 1.5% mAP degradation, got {report['map_delta_pct']}%"
    assert report["onnx_int8"]["map_50"] >= 0.70


@pytest.mark.asyncio
async def test_1000_frame_inference_zero_memory_leak():
    engine = get_visionqc_engine()
    if not engine.is_ready:
        pytest.skip("VisionQC ONNX models not trained yet.")

    rng = np.random.default_rng(77)
    smp = generate_pcb_sample(rng, forced_classes=[0, 2])
    ok, encoded = cv2.imencode(".png", cv2.cvtColor(smp.image_rgb, cv2.COLOR_RGB2BGR))
    assert ok
    raw_bytes = encoded.tobytes()

    # Warmup 20 frames
    for _ in range(20):
        await engine.inspect_frame(raw_bytes, "warm.png", compare_fp32=False)

    gc.collect()
    proc = psutil.Process(os.getpid())
    rss_start_mb = proc.memory_info().rss / (1024 * 1024)

    for _ in range(1000):
        await engine.inspect_frame(raw_bytes, "stress.png", compare_fp32=False)

    gc.collect()
    rss_end_mb = proc.memory_info().rss / (1024 * 1024)
    delta_mb = rss_end_mb - rss_start_mb
    assert delta_mb < 45.0, f"Memory grew by {delta_mb:.2f} MB across 1,000 frames!"
