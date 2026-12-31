# VisionQC — Edge-Quantized Industrial Defect Detection & Active Learning Loop

> **Month 3 · Capstone 3 of 3** | Production MLOps Capstone

VisionQC runs static INT8 quantized ONNX surface defect detection and segmentation with bounded async micro-batching, routes borderline frames via Shannon entropy & margin uncertainty sampling into an Active Learning queue, and enforces automated benchmark threshold gates before model version promotion.

## Architecture

```mermaid
flowchart LR
    A[Inspection Tile + Magic-Byte Guard] --> B[Async Micro-Batcher + OpenCV]
    B --> C[ONNX INT8 Edge Runtime]
    C --> D[Entropy/Margin Uncertainty Router]
    D --> E[Active Learning Queue + Object Store]
    E --> F[React Canvas Studio + Gated Registry]
```

## Key Engineering Highlights

- **Edge INT8 Quantization**: Quantizes `EdgeDefectNet` from PyTorch/ONNX FP32 to static `QOperator` INT8 (`visionqc_int8.onnx`), verified for `>= 2.0x` speedup and `<= 1.5%` mAP delta.
- **Bounded Async Micro-Batching & Memory Safety**: Dynamically batches concurrent requests without OOM spikes, verified across 1,000 continuous high-resolution frames.
- **Active Learning Loop & Gated Promotion**: Interactive HTML5 Canvas bounding-box studio + automated `ModelVersionRecord` promotion gates (`speedup >= 2.0x`, `mAP delta <= 1.5%`, `mAP@0.5 >= 0.70`).

## Quickstart

```bash
cd backend
pip install -r requirements.txt
python -m app.ml.train
pytest -v
uvicorn app.main:app --host 0.0.0.0 --port 8003
```

```bash
cd frontend
npm install
npm run dev
```

Or run PostgreSQL + MinIO + API + Canvas Studio via Docker:
```bash
docker compose up --build
```
