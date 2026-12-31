"""Automated mAP@0.5, mean IoU, and NMS post-processing utilities."""

from __future__ import annotations

import numpy as np

from app.ml.dataset import DEFECT_CLASSES, GRID_SIZE, IMG_SIZE


def box_iou_matrix(boxes_a: np.ndarray, boxes_b: np.ndarray) -> np.ndarray:
    """Compute pairwise IoU between (N, 4) and (M, 4) xyxy boxes."""
    if len(boxes_a) == 0 or len(boxes_b) == 0:
        return np.zeros((len(boxes_a), len(boxes_b)), dtype=np.float32)

    xa1 = np.maximum(boxes_a[:, None, 0], boxes_b[None, :, 0])
    ya1 = np.maximum(boxes_a[:, None, 1], boxes_b[None, :, 1])
    xa2 = np.minimum(boxes_a[:, None, 2], boxes_b[None, :, 2])
    ya2 = np.minimum(boxes_a[:, None, 3], boxes_b[None, :, 3])

    inter = np.maximum(0.0, xa2 - xa1) * np.maximum(0.0, ya2 - ya1)
    area_a = np.maximum(0.0, boxes_a[:, 2] - boxes_a[:, 0]) * np.maximum(0.0, boxes_a[:, 3] - boxes_a[:, 1])
    area_b = np.maximum(0.0, boxes_b[:, 2] - boxes_b[:, 0]) * np.maximum(0.0, boxes_b[:, 3] - boxes_b[:, 1])
    union = area_a[:, None] + area_b[None, :] - inter + 1e-6
    return inter / union


def nms_boxes(boxes: np.ndarray, scores: np.ndarray, iou_thresh: float = 0.45) -> list[int]:
    if len(boxes) == 0:
        return []
    order = np.argsort(scores)[::-1]
    keep: list[int] = []
    while order.size > 0:
        i = int(order[0])
        keep.append(i)
        if order.size == 1:
            break
        ious = box_iou_matrix(boxes[i : i + 1], boxes[order[1:]])[0]
        order = order[1:][ious <= iou_thresh]
    return keep


def decode_grid_predictions(
    det_grid: np.ndarray,
    conf_thresh: float = 0.40,
    iou_thresh: float = 0.45,
) -> list[dict[str, object]]:
    """Decode (10, 16, 16) prediction tensor into NMS-filtered bounding boxes + entropy."""
    # Channels: 0=obj_logit, 1..4=(dx, dy, bw, bh), 5..9=class_logits
    stride = IMG_SIZE / float(GRID_SIZE)
    obj_prob = 1.0 / (1.0 + np.exp(-np.clip(det_grid[0], -20.0, 20.0)))

    cls_logits = det_grid[5:]
    cls_logits = cls_logits - np.max(cls_logits, axis=0, keepdims=True)
    cls_exp = np.exp(cls_logits)
    cls_probs = cls_exp / (np.sum(cls_exp, axis=0, keepdims=True) + 1e-8)

    raw_boxes: list[list[float]] = []
    raw_scores: list[float] = []
    raw_classes: list[int] = []
    raw_entropies: list[float] = []
    raw_margins: list[float] = []
    raw_class_vecs: list[list[float]] = []

    for gy in range(GRID_SIZE):
        for gx in range(GRID_SIZE):
            p_obj = float(obj_prob[gy, gx])
            if p_obj < conf_thresh * 0.55:
                continue

            cvec = cls_probs[:, gy, gx]
            top_cls = int(np.argmax(cvec))
            top_p = float(cvec[top_cls])
            conf = p_obj * top_p
            if conf < conf_thresh * 0.65:
                continue

            sorted_p = np.sort(cvec)[::-1]
            margin = float(sorted_p[0] - sorted_p[1]) if len(sorted_p) > 1 else 1.0
            entropy = float(-np.sum(cvec * np.log(cvec + 1e-8)) / np.log(len(DEFECT_CLASSES)))

            dx = 1.0 / (1.0 + np.exp(-det_grid[1, gy, gx]))
            dy = 1.0 / (1.0 + np.exp(-det_grid[2, gy, gx]))
            bw = np.exp(np.clip(det_grid[3, gy, gx], -2.5, 2.5)) * stride
            bh = np.exp(np.clip(det_grid[4, gy, gx], -2.5, 2.5)) * stride

            cx = (gx + dx) * stride
            cy = (gy + dy) * stride
            x1 = float(np.clip(cx - bw / 2.0, 0.0, IMG_SIZE))
            y1 = float(np.clip(cy - bh / 2.0, 0.0, IMG_SIZE))
            x2 = float(np.clip(cx + bw / 2.0, 0.0, IMG_SIZE))
            y2 = float(np.clip(cy + bh / 2.0, 0.0, IMG_SIZE))

            raw_boxes.append([x1, y1, x2, y2])
            raw_scores.append(conf)
            raw_classes.append(top_cls)
            raw_entropies.append(entropy)
            raw_margins.append(margin)
            raw_class_vecs.append([round(float(x), 4) for x in cvec])

    if not raw_boxes:
        return []

    b_arr = np.array(raw_boxes, dtype=np.float32)
    s_arr = np.array(raw_scores, dtype=np.float32)
    keep = nms_boxes(b_arr, s_arr, iou_thresh=iou_thresh)

    detections: list[dict[str, object]] = []
    for idx in keep:
        if raw_scores[idx] < conf_thresh:
            continue
        detections.append(
            {
                "box_xyxy": [round(float(v), 1) for v in raw_boxes[idx]],
                "class_id": raw_classes[idx],
                "class_name": DEFECT_CLASSES[raw_classes[idx]],
                "confidence": round(float(raw_scores[idx]), 4),
                "entropy": round(float(raw_entropies[idx]), 4),
                "margin": round(float(raw_margins[idx]), 4),
                "class_probabilities": {
                    DEFECT_CLASSES[c]: raw_class_vecs[idx][c] for c in range(len(DEFECT_CLASSES))
                },
            }
        )
    return detections


def compute_map_and_iou(
    samples: list,
    pred_grids: np.ndarray,
    pred_masks: np.ndarray,
    conf_thresh: float = 0.40,
) -> tuple[float, float, dict[str, float]]:
    """Compute mAP@0.5 across all defect classes and mean segmentation IoU."""
    num_classes = len(DEFECT_CLASSES)
    aps: dict[str, float] = {}
    ious: list[float] = []

    all_preds: list[tuple[int, float, int, np.ndarray]] = []  # (img_idx, conf, cls, box)
    gt_by_cls: dict[int, dict[int, list[tuple[np.ndarray, bool]]]] = {c: {} for c in range(num_classes)}

    for img_i, smp in enumerate(samples):
        # Segmentation IoU (upsample 64x64 mask to 256x256 or downsample GT)
        pm = 1.0 / (1.0 + np.exp(-np.clip(pred_masks[img_i, 0], -20.0, 20.0)))
        gt_small = smp.mask[::4, ::4] > 0.5
        pm_bin = pm > 0.5
        inter = float(np.sum(gt_small & pm_bin))
        union = float(np.sum(gt_small | pm_bin))
        if union > 0:
            ious.append(inter / union)

        for b, c in zip(smp.boxes_xyxy, smp.labels):
            gt_by_cls[int(c)].setdefault(img_i, []).append((b, False))

        dets = decode_grid_predictions(pred_grids[img_i], conf_thresh=conf_thresh)
        for d in dets:
            all_preds.append(
                (
                    img_i,
                    float(d["confidence"]),  # type: ignore[arg-type]
                    int(d["class_id"]),  # type: ignore[arg-type]
                    np.array(d["box_xyxy"], dtype=np.float32),
                )
            )

    for c in range(num_classes):
        cls_preds = sorted([p for p in all_preds if p[2] == c], key=lambda x: x[1], reverse=True)
        total_gt = sum(len(v) for v in gt_by_cls[c].values())
        if total_gt == 0:
            aps[DEFECT_CLASSES[c]] = 1.0
            continue
        if not cls_preds:
            aps[DEFECT_CLASSES[c]] = 0.0
            continue

        tp = np.zeros(len(cls_preds), dtype=np.float32)
        fp = np.zeros(len(cls_preds), dtype=np.float32)
        # Reset matched flags
        matched: dict[int, list[bool]] = {im: [False] * len(lst) for im, lst in gt_by_cls[c].items()}

        for k, (im_i, _, _, pbox) in enumerate(cls_preds):
            gts = gt_by_cls[c].get(im_i, [])
            if not gts:
                fp[k] = 1.0
                continue
            gt_boxes = np.stack([g[0] for g in gts])
            iou_vals = box_iou_matrix(pbox[None, :], gt_boxes)[0]
            best_j = int(np.argmax(iou_vals))
            if iou_vals[best_j] >= 0.50 and not matched[im_i][best_j]:
                tp[k] = 1.0
                matched[im_i][best_j] = True
            else:
                fp[k] = 1.0

        tp_cum = np.cumsum(tp)
        fp_cum = np.cumsum(fp)
        recalls = tp_cum / float(total_gt)
        precisions = tp_cum / np.maximum(tp_cum + fp_cum, 1e-6)

        # 11-point interpolated AP
        ap = 0.0
        for r_thr in np.linspace(0.0, 1.0, 11):
            p_at_r = precisions[recalls >= r_thr]
            ap += (float(np.max(p_at_r)) if p_at_r.size > 0 else 0.0) / 11.0
        aps[DEFECT_CLASSES[c]] = round(ap, 4)

    mean_ap = float(np.mean(list(aps.values())))
    mean_iou = float(np.mean(ious)) if ious else 0.0
    return round(mean_ap, 4), round(mean_iou, 4), aps
