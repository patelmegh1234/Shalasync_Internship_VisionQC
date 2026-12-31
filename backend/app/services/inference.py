"""Memory-safe OpenCV preprocessing, async micro-batcher, and FP32/INT8 ONNX inference."""

from __future__ import annotations

import asyncio
import json
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import onnxruntime as ort
from prometheus_client import Counter, Histogram

from app.core.config import get_settings
from app.ml.dataset import IMG_SIZE
from app.ml.metrics import decode_grid_predictions

INFER_LATENCY_SEC = Histogram(
    "visionqc_inference_latency_seconds",
    "ONNX quantized defect inspection latency",
    ["precision"],
    buckets=(0.005, 0.01, 0.02, 0.04, 0.08, 0.15, 0.3),
)
UNCERTAINTY_ROUTED_TOTAL = Counter(
    "visionqc_uncertainty_routed_total",
    "Frames routed to Active Learning queue via entropy/margin gate",
)


@dataclass
class _BatchRequest:
    tensor: np.ndarray  # (3, 256, 256) float32
    future: asyncio.Future


class VisionQCEngine:
    """Loads ONNX INT8 & FP32 sessions + bounded async micro-batcher."""

    def __init__(self, artifacts_dir: Path | None = None) -> None:
        settings = get_settings()
        self.artifacts_dir = artifacts_dir or settings.artifacts_dir
        self.fp32_path = self.artifacts_dir / "visionqc_fp32.onnx"
        self.int8_path = self.artifacts_dir / "visionqc_int8.onnx"
        self.bench_path = self.artifacts_dir / "quantization_benchmark.json"

        self.fp32_sess: ort.InferenceSession | None = None
        self.int8_sess: ort.InferenceSession | None = None
        self.benchmark_report: dict[str, Any] = {}

        self._queue: asyncio.Queue[_BatchRequest] | None = None
        self._worker_task: asyncio.Task | None = None
        self.load()

    def load(self) -> None:
        opts = ort.SessionOptions()
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        opts.intra_op_num_threads = 2

        if self.fp32_path.exists():
            self.fp32_sess = ort.InferenceSession(
                str(self.fp32_path), sess_options=opts, providers=["CPUExecutionProvider"]
            )
        if self.int8_path.exists():
            self.int8_sess = ort.InferenceSession(
                str(self.int8_path), sess_options=opts, providers=["CPUExecutionProvider"]
            )
        if self.bench_path.exists():
            self.benchmark_report = json.loads(self.bench_path.read_text(encoding="utf-8"))

    @property
    def is_ready(self) -> bool:
        return self.int8_sess is not None and self.fp32_sess is not None

    def preprocess_image_bytes(self, raw_bytes: bytes) -> tuple[np.ndarray, tuple[int, int]]:
        """Decode image cleanly without memory leaks and resize to (3, 256, 256) float32."""
        arr = np.frombuffer(raw_bytes, dtype=np.uint8)
        bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if bgr is None or bgr.size == 0:
            raise ValueError("Unable to decode image payload.")
        orig_h, orig_w = bgr.shape[:2]
        if orig_h > 4096 or orig_w > 4096:
            raise ValueError("Image dimensions exceed 4096x4096 safety bound.")

        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        if orig_h != IMG_SIZE or orig_w != IMG_SIZE:
            rgb = cv2.resize(rgb, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_AREA)

        tensor = np.ascontiguousarray(rgb.transpose(2, 0, 1), dtype=np.float32) / 255.0
        return tensor, (orig_w, orig_h)

    async def start_batcher(self) -> None:
        settings = get_settings()
        if self._worker_task is not None and not self._worker_task.done():
            return
        self._queue = asyncio.Queue(maxsize=settings.max_queue_depth)
        self._worker_task = asyncio.create_task(self._batch_loop())

    async def stop_batcher(self) -> None:
        if self._worker_task is not None:
            self._worker_task.cancel()
            try:
                await self._worker_task
            except asyncio.CancelledError:
                pass

    async def _batch_loop(self) -> None:
        settings = get_settings()
        assert self._queue is not None
        while True:
            first = await self._queue.get()
            batch: list[_BatchRequest] = [first]
            deadline = time.perf_counter() + (settings.max_batch_wait_ms / 1000.0)

            while len(batch) < settings.max_batch_size:
                remaining = deadline - time.perf_counter()
                if remaining <= 0:
                    break
                try:
                    nxt = await asyncio.wait_for(self._queue.get(), timeout=remaining)
                    batch.append(nxt)
                except TimeoutError:
                    break

            try:
                assert self.int8_sess is not None
                stacked = np.stack([item.tensor for item in batch], axis=0)
                det_out, mask_out = self.int8_sess.run(None, {"image": stacked})
                for idx, item in enumerate(batch):
                    if not item.future.done():
                        item.future.set_result((det_out[idx], mask_out[idx]))
            except Exception as exc:
                for item in batch:
                    if not item.future.done():
                        item.future.set_exception(exc)

    async def infer_int8_batched(self, tensor: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
        t0 = time.perf_counter()
        if self._queue is not None and self._worker_task is not None and not self._worker_task.done():
            loop = asyncio.get_running_loop()
            fut = loop.create_future()
            await self._queue.put(_BatchRequest(tensor=tensor, future=fut))
            det, mask = await fut
        else:
            assert self.int8_sess is not None
            det_b, mask_b = self.int8_sess.run(None, {"image": tensor[None, ...]})
            det, mask = det_b[0], mask_b[0]

        elapsed_sec = time.perf_counter() - t0
        INFER_LATENCY_SEC.labels(precision="int8").observe(elapsed_sec)
        return det, mask, elapsed_sec * 1000.0

    def infer_fp32_sync(self, tensor: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
        assert self.fp32_sess is not None
        t0 = time.perf_counter()
        det_b, mask_b = self.fp32_sess.run(None, {"image": tensor[None, ...]})
        elapsed_sec = time.perf_counter() - t0
        INFER_LATENCY_SEC.labels(precision="fp32").observe(elapsed_sec)
        return det_b[0], mask_b[0], elapsed_sec * 1000.0

    @staticmethod
    def compute_uncertainty_metrics(
        det_grid: np.ndarray, detections: list[dict[str, Any]]
    ) -> tuple[float, float, float, bool]:
        settings = get_settings()
        if detections:
            mean_ent = float(np.mean([d["entropy"] for d in detections]))
            min_margin = float(np.min([d["margin"] for d in detections]))
            min_conf = float(np.min([d["confidence"] for d in detections]))
            uncertainty = float(np.clip(0.5 * mean_ent + 0.5 * (1.0 - min_margin), 0.0, 1.0))
            routed = (
                mean_ent >= settings.entropy_route_threshold
                or min_margin <= settings.margin_route_threshold
                or (0.35 <= min_conf <= 0.62)
            )
            return round(uncertainty, 4), round(mean_ent, 4), round(min_margin, 4), routed

        # Check borderline objectness cells even if none crossed conf_thresh
        obj_probs = 1.0 / (1.0 + np.exp(-np.clip(det_grid[0], -20.0, 20.0)))
        peak_obj = float(np.max(obj_probs))
        borderline = 0.25 <= peak_obj <= 0.65
        return round(peak_obj if borderline else 0.05, 4), 0.0, 1.0, borderline

    async def inspect_frame(
        self, raw_bytes: bytes, filename: str, compare_fp32: bool = True
    ) -> dict[str, Any]:
        if not self.is_ready:
            raise RuntimeError("ONNX FP32/INT8 artifacts missing. Run python -m app.ml.train first.")

        settings = get_settings()
        tensor, orig_dims = self.preprocess_image_bytes(raw_bytes)
        det_int8, mask_int8, int8_ms = await self.infer_int8_batched(tensor)
        int8_dets = decode_grid_predictions(det_int8, conf_thresh=settings.conf_threshold)

        fp32_dets = []
        fp32_ms = 0.0
        if compare_fp32:
            det_fp32, _, fp32_ms = self.infer_fp32_sync(tensor)
            fp32_dets = decode_grid_predictions(det_fp32, conf_thresh=settings.conf_threshold)

        unc_score, mean_ent, min_margin, routed = self.compute_uncertainty_metrics(det_int8, int8_dets)
        if routed:
            UNCERTAINTY_ROUTED_TOTAL.inc()

        # Compact 32x32 defect heatmap summary from mask logits
        mask_slice = mask_int8[0] if mask_int8.shape[-1] <= 32 else mask_int8[0, ::2, ::2]
        mask_probs = 1.0 / (1.0 + np.exp(-np.clip(mask_slice, -20.0, 20.0)))

        return {
            "inspection_id": str(uuid.uuid4()),
            "filename": filename,
            "original_size": {"width": orig_dims[0], "height": orig_dims[1]},
            "int8_latency_ms": round(int8_ms, 2),
            "fp32_latency_ms": round(fp32_ms, 2),
            "int8_detections": int8_dets,
            "fp32_detections": fp32_dets,
            "uncertainty_score": unc_score,
            "mean_entropy": mean_ent,
            "min_margin": min_margin,
            "routed_to_active_learning": routed,
            "mask_heatmap_32x32": np.round(mask_probs, 2).tolist(),
        }


_engine_singleton: VisionQCEngine | None = None


def get_visionqc_engine() -> VisionQCEngine:
    global _engine_singleton
    if _engine_singleton is None:
        _engine_singleton = VisionQCEngine()
    return _engine_singleton
