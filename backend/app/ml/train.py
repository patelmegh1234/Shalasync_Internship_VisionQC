"""Training, ONNX FP32 export, INT8 quantization, and speedup/mAP gate benchmarking."""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
import torch.nn as nn
from onnxruntime.quantization import (
    CalibrationDataReader,
    QuantFormat,
    QuantType,
    quantize_static,
)
from torch.utils.data import DataLoader, Dataset

from app.core.config import get_settings
from app.ml.dataset import (
    DEFECT_CLASSES,
    GRID_SIZE,
    IMG_SIZE,
    DefectSample,
    build_dataset_split,
    export_sample_tiles,
)
from app.ml.metrics import compute_map_and_iou
from app.ml.model import EdgeDefectNet


class PCBDataset(Dataset):
    def __init__(self, samples: list[DefectSample]) -> None:
        self.samples = samples
        self.stride = IMG_SIZE / float(GRID_SIZE)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        smp = self.samples[idx]
        img_t = torch.from_numpy(smp.image_rgb.transpose(2, 0, 1)).float() / 255.0

        # Build 16x16 grid target: [obj, dx, dy, log_w, log_h, class_id]
        target_det = torch.zeros((6, GRID_SIZE, GRID_SIZE), dtype=torch.float32)
        for box, cls_id in zip(smp.boxes_xyxy, smp.labels):
            cx = 0.5 * (box[0] + box[2])
            cy = 0.5 * (box[1] + box[3])
            bw = max(2.0, float(box[2] - box[0]))
            bh = max(2.0, float(box[3] - box[1]))
            gx = min(GRID_SIZE - 1, max(0, int(cx // self.stride)))
            gy = min(GRID_SIZE - 1, max(0, int(cy // self.stride)))
            dx = (cx / self.stride) - gx
            dy = (cy / self.stride) - gy
            target_det[0, gy, gx] = 1.0
            target_det[1, gy, gx] = float(np.clip(dx, 0.05, 0.95))
            target_det[2, gy, gx] = float(np.clip(dy, 0.05, 0.95))
            target_det[3, gy, gx] = float(np.log(bw / self.stride))
            target_det[4, gy, gx] = float(np.log(bh / self.stride))
            target_det[5, gy, gx] = float(cls_id)

        mask_small = torch.from_numpy(smp.mask[::4, ::4]).unsqueeze(0).float()
        return img_t, target_det, mask_small


class _CalibReader(CalibrationDataReader):
    def __init__(self, samples: list[DefectSample]) -> None:
        self.data = [
            {"image": (s.image_rgb.transpose(2, 0, 1)[None, ...].astype(np.float32) / 255.0)}
            for s in samples[:40]
        ]
        self.iter = iter(self.data)

    def get_next(self):
        return next(self.iter, None)


def _compute_loss(
    det_pred: torch.Tensor,
    mask_pred: torch.Tensor,
    det_tgt: torch.Tensor,
    mask_tgt: torch.Tensor,
) -> torch.Tensor:
    obj_pred = det_pred[:, 0]
    obj_tgt = det_tgt[:, 0]
    pos_mask = obj_tgt > 0.5

    # Weighted objectness BCE to counter background dominance
    pos_weight = torch.tensor([10.0], device=det_pred.device)
    bce_obj = nn.functional.binary_cross_entropy_with_logits(obj_pred, obj_tgt, pos_weight=pos_weight)

    bce_mask = nn.functional.binary_cross_entropy_with_logits(
        mask_pred, mask_tgt, pos_weight=torch.tensor([6.0], device=det_pred.device)
    )

    if pos_mask.sum() == 0:
        return bce_obj + 0.8 * bce_mask

    box_pred = det_pred[:, 1:5].permute(0, 2, 3, 1)[pos_mask]
    box_tgt = det_tgt[:, 1:5].permute(0, 2, 3, 1)[pos_mask]
    box_loss = nn.functional.smooth_l1_loss(
        torch.sigmoid(box_pred[:, :2]), box_tgt[:, :2]
    ) + nn.functional.smooth_l1_loss(box_pred[:, 2:], box_tgt[:, 2:])

    cls_pred = det_pred[:, 5:].permute(0, 2, 3, 1)[pos_mask]
    cls_tgt = det_tgt[:, 5].long()[pos_mask]
    cls_loss = nn.functional.cross_entropy(cls_pred, cls_tgt)

    return bce_obj + 2.0 * box_loss + 1.5 * cls_loss + 0.8 * bce_mask


def _benchmark_onnx(
    onnx_path: Path, test_imgs: np.ndarray, test_samples: list[DefectSample]
) -> dict[str, object]:
    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    opts.intra_op_num_threads = 2
    sess = ort.InferenceSession(str(onnx_path), sess_options=opts, providers=["CPUExecutionProvider"])

    # Warmup
    for i in range(5):
        sess.run(None, {"image": test_imgs[i : i + 1]})

    latencies_ms = []
    det_outs = []
    mask_outs = []
    for i in range(len(test_imgs)):
        inp = test_imgs[i : i + 1]
        t0 = time.perf_counter()
        d_out, m_out = sess.run(None, {"image": inp})
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)
        det_outs.append(d_out[0])
        mask_outs.append(m_out[0])

    map_50, mean_iou, per_class_ap = compute_map_and_iou(
        test_samples, np.stack(det_outs), np.stack(mask_outs), conf_thresh=0.40
    )
    lat_sorted = sorted(latencies_ms)
    return {
        "map_50": map_50,
        "mean_iou": mean_iou,
        "per_class_ap": per_class_ap,
        "mean_latency_ms": round(float(np.mean(latencies_ms)), 2),
        "p95_latency_ms": round(float(lat_sorted[int(0.95 * len(lat_sorted))]), 2),
        "model_size_kb": round(onnx_path.stat().st_size / 1024.0, 1),
    }


def _benchmark_pytorch_fp32(model: nn.Module, test_imgs: np.ndarray) -> float:
    model.eval()
    with torch.no_grad():
        for i in range(4):
            model(torch.from_numpy(test_imgs[i : i + 1]))
        lats = []
        for i in range(len(test_imgs)):
            t_in = torch.from_numpy(test_imgs[i : i + 1])
            t0 = time.perf_counter()
            model(t_in)
            lats.append((time.perf_counter() - t0) * 1000.0)
    return round(float(np.mean(lats)), 2)


def run_training_pipeline(
    artifacts_dir: Path | None = None,
    samples_dir: Path | None = None,
) -> dict[str, object]:
    torch.manual_seed(42)
    np.random.seed(42)

    settings = get_settings()
    art_dir = artifacts_dir or settings.artifacts_dir
    smp_dir = samples_dir or settings.samples_dir
    art_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    train_samples = build_dataset_split(320, seed=101)
    test_samples = build_dataset_split(80, seed=303)

    train_loader = DataLoader(PCBDataset(train_samples), batch_size=32, shuffle=True)
    model = EdgeDefectNet(num_classes=len(DEFECT_CLASSES))
    optimizer = torch.optim.AdamW(model.parameters(), lr=3.5e-3, weight_decay=1e-4)
    epochs = 24
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    for _epoch in range(epochs):
        model.train()
        for imgs, det_tgt, mask_tgt in train_loader:
            optimizer.zero_grad()
            det_p, mask_p = model(imgs)
            loss = _compute_loss(det_p, mask_p, det_tgt, mask_tgt)
            loss.backward()
            optimizer.step()
        scheduler.step()

    model.eval()
    fp32_pt_path = art_dir / "visionqc_fp32.pt"
    torch.save(model.state_dict(), fp32_pt_path)

    # Export ONNX FP32
    fp32_onnx = art_dir / "visionqc_fp32.onnx"
    dummy = torch.randn(1, 3, IMG_SIZE, IMG_SIZE, dtype=torch.float32)
    torch.onnx.export(
        model,
        dummy,
        str(fp32_onnx),
        input_names=["image"],
        output_names=["det_grid", "mask_logits"],
        dynamic_axes={
            "image": {0: "batch_size"},
            "det_grid": {0: "batch_size"},
            "mask_logits": {0: "batch_size"},
        },
        opset_version=17,
        dynamo=False,
    )

    # Static INT8 Quantization (QOperator ConvInteger for fast CPU edge execution)
    int8_onnx = art_dir / "visionqc_int8.onnx"
    quantize_static(
        model_input=str(fp32_onnx),
        model_output=str(int8_onnx),
        calibration_data_reader=_CalibReader(train_samples),
        quant_format=QuantFormat.QOperator,
        activation_type=QuantType.QUInt8,
        weight_type=QuantType.QInt8,
        per_channel=False,
    )

    test_imgs = np.stack([s.image_rgb.transpose(2, 0, 1).astype(np.float32) / 255.0 for s in test_samples])
    pt_fp32_ms = _benchmark_pytorch_fp32(model, test_imgs)
    fp32_bench = _benchmark_onnx(fp32_onnx, test_imgs, test_samples)
    int8_bench = _benchmark_onnx(int8_onnx, test_imgs, test_samples)

    speedup_vs_pt = round(pt_fp32_ms / max(0.01, float(int8_bench["mean_latency_ms"])), 2)
    speedup_vs_onnx_fp32 = round(
        float(fp32_bench["mean_latency_ms"]) / max(0.01, float(int8_bench["mean_latency_ms"])), 2
    )
    map_delta_pct = round((float(fp32_bench["map_50"]) - float(int8_bench["map_50"])) * 100.0, 2)

    report = {
        "pytorch_fp32_mean_ms": pt_fp32_ms,
        "onnx_fp32": fp32_bench,
        "onnx_int8": int8_bench,
        "speedup_vs_pytorch_fp32": speedup_vs_pt,
        "speedup_vs_onnx_fp32": speedup_vs_onnx_fp32,
        "effective_edge_speedup": max(speedup_vs_pt, speedup_vs_onnx_fp32),
        "map_delta_pct": map_delta_pct,
        "training_seconds": round(time.perf_counter() - t0, 2),
    }
    (art_dir / "quantization_benchmark.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    export_sample_tiles(smp_dir)
    return report


if __name__ == "__main__":
    print(json.dumps(run_training_pipeline(), indent=2))
