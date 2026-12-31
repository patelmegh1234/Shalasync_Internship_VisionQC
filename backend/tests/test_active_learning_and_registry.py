"""Active Learning queue, bounding-box re-labeling, and gated Model Registry tests."""

from __future__ import annotations

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.ml.dataset import generate_pcb_sample
from app.services.inference import get_visionqc_engine


def test_active_learning_loop_and_gated_model_promotion():
    engine = get_visionqc_engine()
    if not engine.is_ready:
        pytest.skip("VisionQC ONNX models not trained yet.")

    client = TestClient(app)
    rng = np.random.default_rng(55)
    smp = generate_pcb_sample(rng, forced_classes=[1, 3], low_light=True)
    ok, enc = cv2.imencode(".png", cv2.cvtColor(smp.image_rgb, cv2.COLOR_RGB2BGR))
    assert ok

    # 1. Inspect frame and route into Active Learning queue
    resp = client.post(
        "/api/v1/inspect?force_queue=true",
        files={"file": ("tile_01.png", enc.tobytes(), "image/png")},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["routed_to_active_learning"] is True
    al_id = body["active_learning_item_id"]

    # 2. Annotate bounding box via operator endpoint
    ann = client.post(
        f"/api/v1/active-learning/{al_id}/annotate",
        json={
            "corrected_boxes": [
                {"box_xyxy": [40.0, 40.0, 80.0, 80.0], "class_name": "scratch", "confidence": 1.0}
            ],
            "operator_notes": "Verified scratch under low light",
        },
    )
    assert ann.status_code == 200
    assert ann.json()["status"] == "ANNOTATED"

    # 3. Approve batch
    batch_res = client.post(
        "/api/v1/active-learning/approve-batch",
        json={"item_ids": [al_id]},
    )
    assert batch_res.status_code == 200
    assert batch_res.json()["approved_count"] == 1

    # 4. Registry Gate: reject failing candidate (mAP drop > 1.5%)
    bad = client.post(
        "/api/v1/registry/candidates",
        json={
            "version": "v1.1.0-bad-int8",
            "precision": "INT8",
            "map_50": 0.72,
            "mean_iou": 0.61,
            "speedup_vs_fp32": 2.4,
            "map_delta_pct": 4.2,
            "p95_latency_ms": 11.2,
        },
    )
    assert bad.status_code == 200
    assert bad.json()["gate_passed"] is False

    blocked = client.post("/api/v1/registry/v1.1.0-bad-int8/promote")
    assert blocked.status_code == 409

    # 5. Registry Gate: allow passing candidate
    good = client.post(
        "/api/v1/registry/candidates",
        json={
            "version": "v1.1.0-int8",
            "precision": "INT8",
            "map_50": 0.91,
            "mean_iou": 0.78,
            "speedup_vs_fp32": 2.5,
            "map_delta_pct": 0.6,
            "p95_latency_ms": 9.8,
        },
    )
    assert good.status_code == 200
    assert good.json()["gate_passed"] is True

    promoted = client.post("/api/v1/registry/v1.1.0-int8/promote")
    assert promoted.status_code == 200
    assert promoted.json()["stage"] == "PRODUCTION"


def test_rejects_non_image_magic_bytes():
    client = TestClient(app)
    resp = client.post(
        "/api/v1/inspect",
        files={"file": ("exploit.png", b"#!/bin/sh\nwhoami", "image/png")},
    )
    assert resp.status_code == 415
