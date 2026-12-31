export interface DefectBox {
  box_xyxy: [number, number, number, number];
  class_id?: number;
  class_name: string;
  confidence: number;
  entropy?: number;
  margin?: number;
}

export interface InspectResponse {
  inspection_id: string;
  filename: string;
  int8_latency_ms: number;
  fp32_latency_ms: number;
  int8_detections: DefectBox[];
  fp32_detections: DefectBox[];
  uncertainty_score: number;
  mean_entropy: number;
  min_margin: number;
  routed_to_active_learning: boolean;
  active_learning_item_id?: string;
  mask_heatmap_32x32: number[][];
}

export interface ActiveLearningQueueItem {
  id: string;
  filename: string;
  object_key: string;
  uncertainty_score: number;
  mean_entropy: number;
  min_margin: number;
  status: string;
  predicted_boxes: DefectBox[];
  corrected_boxes: DefectBox[] | null;
  operator_notes: string | null;
}

export interface ModelVersionItem {
  version: string;
  precision: string;
  stage: "PRODUCTION" | "CANDIDATE" | "ARCHIVED";
  map_50: number;
  mean_iou: number;
  speedup_vs_fp32: number;
  map_delta_pct: number;
  p95_latency_ms: number;
  gate_passed: boolean;
}

export interface BenchmarkReport {
  pytorch_fp32_mean_ms: number;
  onnx_fp32: { map_50: number; mean_iou: number; mean_latency_ms: number; model_size_kb: number };
  onnx_int8: { map_50: number; mean_iou: number; mean_latency_ms: number; model_size_kb: number };
  effective_edge_speedup: number;
  map_delta_pct: number;
}
