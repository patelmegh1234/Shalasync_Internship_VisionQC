"""Industrial PCB & Surface Defect Dataset Generator (128x128 RGB + Masks + Boxes).

Simulates realistic factory-floor PCB copper traces, solder pads, silkscreen grids,
and lighting variations across 5 defect classes:
  0: solder_bridge
  1: scratch
  2: pinhole
  3: missing_pad
  4: open_circuit
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

DEFECT_CLASSES: list[str] = [
    "solder_bridge",
    "scratch",
    "pinhole",
    "missing_pad",
    "open_circuit",
]

IMG_SIZE = 128
GRID_SIZE = 8  # 128 / 16 = 8x8 spatial cells (16px stride)


@dataclass
class DefectSample:
    image_rgb: np.ndarray  # (128, 128, 3) uint8
    boxes_xyxy: np.ndarray  # (N, 4) float32 in [0, 128]
    labels: np.ndarray  # (N,) int64
    mask: np.ndarray  # (128, 128) float32 binary defect mask


def _render_pcb_base(
    rng: np.random.Generator, low_light: bool = False
) -> tuple[np.ndarray, list[tuple[int, int, int, int]], list[tuple[int, int, int, int]]]:
    """Render realistic green industrial PCB tile with bold copper traces and solder pads."""
    img = np.zeros((IMG_SIZE, IMG_SIZE, 3), dtype=np.float32)
    base_rgb = np.array([20.0, 72.0, 42.0], dtype=np.float32) + rng.uniform(-4, 6, size=3)
    img[:, :] = base_rgb
    img += rng.normal(0.0, 2.2, size=(IMG_SIZE, IMG_SIZE, 1)).astype(np.float32)

    # Bold horizontal copper traces
    traces = []
    for y in (22, 54, 86, 112):
        x0, x1 = int(rng.integers(8, 18)), int(rng.integers(IMG_SIZE - 18, IMG_SIZE - 8))
        cv2.line(img, (x0, y), (x1, y), (205.0, 150.0, 62.0), thickness=5)
        traces.append((x0, y, x1, y))

    # Silver solder pad pairs
    pads = []
    for py in (36, 70, 100):
        for px in (24, 52, 80, 106):
            w, h = 11, 10
            cv2.rectangle(
                img,
                (px - w // 2, py - h // 2),
                (px + w // 2, py + h // 2),
                (210.0, 218.0, 224.0),
                -1,
            )
            pads.append((px, py, w, h))

    yy, xx = np.mgrid[0:IMG_SIZE, 0:IMG_SIZE].astype(np.float32)
    cx, cy = float(rng.uniform(35, 95)), float(rng.uniform(35, 95))
    illum = 1.06 - 0.22 * (((xx - cx) ** 2 + (yy - cy) ** 2) / (IMG_SIZE**2))
    if low_light:
        illum *= 0.68
    img *= illum[:, :, None]
    return np.clip(img, 0, 255).astype(np.uint8), pads, traces


def generate_pcb_sample(
    rng: np.random.Generator,
    num_defects: int | None = None,
    forced_classes: list[int] | None = None,
    low_light: bool = False,
) -> DefectSample:
    """Synthesize a PCB tile with localized defects, ground-truth boxes, and mask."""
    img, pads, traces = _render_pcb_base(rng, low_light=low_light)
    mask = np.zeros((IMG_SIZE, IMG_SIZE), dtype=np.float32)
    boxes: list[list[float]] = []
    labels: list[int] = []

    if forced_classes is not None:
        chosen_classes = forced_classes
    else:
        n_def = int(rng.integers(1, 3)) if num_defects is None else num_defects
        chosen_classes = [int(rng.integers(0, len(DEFECT_CLASSES))) for _ in range(n_def)]

    occupied_cells: set[tuple[int, int]] = set()

    for cls_id in chosen_classes:
        cx = float(rng.uniform(22, IMG_SIZE - 22))
        cy = float(rng.uniform(22, IMG_SIZE - 22))
        if cls_id in (0, 3) and pads:
            px, py, _, _ = pads[int(rng.integers(0, len(pads)))]
            cx, cy = float(px), float(py)
        elif cls_id == 4 and traces:
            x0, y0, x1, _ = traces[int(rng.integers(0, len(traces)))]
            cx = float(rng.uniform(x0 + 14, max(x0 + 18, x1 - 14)))
            cy = float(y0)

        cell = (int(cx // 16), int(cy // 16))
        if cell in occupied_cells:
            continue
        occupied_cells.add(cell)

        if cls_id == 0:
            # solder_bridge: bright metallic blob spanning adjacent pads
            bw, bh = 22.0, 14.0
            cv2.ellipse(img, (int(cx + 6), int(cy)), (10, 6), 0, 0, 360, (245, 248, 255), -1)
            cv2.ellipse(mask, (int(cx + 6), int(cy)), (10, 6), 0, 0, 360, 1.0, -1)
            cx_box = cx + 6
        elif cls_id == 1:
            # scratch: crisp 4px gold/white linear gouge + dark shadow
            dx = float(rng.choice([-1, 1]) * rng.uniform(12, 18))
            dy = float(rng.choice([-1, 1]) * rng.uniform(10, 16))
            p1 = (int(cx - dx / 2), int(cy - dy / 2))
            p2 = (int(cx + dx / 2), int(cy + dy / 2))
            cv2.line(img, p1, p2, (255, 245, 190), 4)
            cv2.line(img, (p1[0], p1[1] + 3), (p2[0], p2[1] + 3), (12, 16, 12), 2)
            cv2.line(mask, p1, p2, 1.0, 4)
            bw, bh = abs(dx) + 8.0, abs(dy) + 8.0
            cx_box = cx
        elif cls_id == 2:
            # pinhole: dark void with bright copper ring
            rad = int(rng.integers(5, 8))
            cv2.circle(img, (int(cx), int(cy)), rad + 2, (220, 225, 210), 2)
            cv2.circle(img, (int(cx), int(cy)), rad, (6, 10, 8), -1)
            cv2.circle(mask, (int(cx), int(cy)), rad + 1, 1.0, -1)
            bw, bh = float(rad * 2 + 6), float(rad * 2 + 6)
            cx_box = cx
        elif cls_id == 3:
            # missing_pad: etched dark maroon cavity where silver pad was stripped
            bw, bh = 16.0, 14.0
            cv2.rectangle(img, (int(cx - 7), int(cy - 6)), (int(cx + 7), int(cy + 6)), (38, 18, 22), -1)
            cv2.rectangle(img, (int(cx - 7), int(cy - 6)), (int(cx + 7), int(cy + 6)), (120, 80, 45), 2)
            cv2.rectangle(mask, (int(cx - 7), int(cy - 6)), (int(cx + 7), int(cy + 6)), 1.0, -1)
            cx_box = cx
        else:
            # open_circuit: charred dark break interrupting a bold copper trace
            bw, bh = 18.0, 14.0
            cv2.rectangle(img, (int(cx - 7), int(cy - 5)), (int(cx + 7), int(cy + 5)), (10, 14, 12), -1)
            cv2.line(img, (int(cx - 9), int(cy)), (int(cx - 7), int(cy)), (250, 200, 90), 5)
            cv2.line(img, (int(cx + 7), int(cy)), (int(cx + 9), int(cy)), (250, 200, 90), 5)
            cv2.rectangle(mask, (int(cx - 7), int(cy - 5)), (int(cx + 7), int(cy + 5)), 1.0, -1)
            cx_box = cx

        x1 = float(np.clip(cx_box - bw / 2.0, 0.0, IMG_SIZE - 4.0))
        y1 = float(np.clip(cy - bh / 2.0, 0.0, IMG_SIZE - 4.0))
        x2 = float(np.clip(cx_box + bw / 2.0, x1 + 6.0, float(IMG_SIZE)))
        y2 = float(np.clip(cy + bh / 2.0, y1 + 6.0, float(IMG_SIZE)))
        boxes.append([x1, y1, x2, y2])
        labels.append(cls_id)

    b_arr = np.array(boxes, dtype=np.float32) if boxes else np.zeros((0, 4), dtype=np.float32)
    l_arr = np.array(labels, dtype=np.int64) if labels else np.zeros((0,), dtype=np.int64)
    return DefectSample(image_rgb=img, boxes_xyxy=b_arr, labels=l_arr, mask=mask)


def build_dataset_split(n_samples: int, seed: int) -> list[DefectSample]:
    rng = np.random.default_rng(seed)
    return [generate_pcb_sample(rng, low_light=(i % 8 == 0)) for i in range(n_samples)]


def export_sample_tiles(samples_dir: Path, seed: int = 99) -> list[Path]:
    """Export 4 inspection PNG tiles for instant operator studio testing."""
    samples_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    specs = [
        ("pcb_clean_pass.png", [], False),
        ("pcb_solder_bridge.png", [0], False),
        ("pcb_multi_defect.png", [1, 2, 4], False),
        ("pcb_low_light_uncertain.png", [3, 1], True),
    ]
    paths: list[Path] = []
    for fname, classes, low_l in specs:
        smp = generate_pcb_sample(rng, forced_classes=classes, low_light=low_l)
        out_p = samples_dir / fname
        cv2.imwrite(str(out_p), cv2.cvtColor(smp.image_rgb, cv2.COLOR_RGB2BGR))
        paths.append(out_p)
    return paths
