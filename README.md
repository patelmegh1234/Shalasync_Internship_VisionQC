# VisionQC — Edge-Quantized Industrial Defect Detection & Active Learning Loop

> **Month 3 · Capstone 3 of 3** | Scheduled Start: **2027-02-13** (See [COMMIT_ROADMAP.md](../COMMIT_ROADMAP.md))

## Planned Scope
- **Quantized Edge Inference Runtime**: PyTorch -> ONNX FP32 -> ONNX INT8 static quantization (`>= 2.0x` speedup, `<= 1.5%` mAP delta).
- **Async Micro-Batching & Memory Safety**: Bounded batch queue with OpenCV preprocessing verified across 1,000 continuous frames.
- **Uncertainty Sampling & Active Learning Loop**: Entropy/margin router into PostgreSQL + MinIO object store with Canvas Bounding-Box Editor.
- **Gated Model Registry**: Enforces automated benchmark threshold pass prior to production promotion.
