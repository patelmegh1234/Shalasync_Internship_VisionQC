import type {
  ActiveLearningQueueItem,
  BenchmarkReport,
  DefectBox,
  InspectResponse,
  ModelVersionItem,
} from "../types";

export const DEMO_SAMPLES = [
  { filename: "pcb_clean_pass.png" },
  { filename: "pcb_solder_bridge.png" },
  { filename: "pcb_multi_defect.png" },
  { filename: "pcb_low_light_uncertain.png" },
];

export const DEMO_BENCHMARK: BenchmarkReport = {
  pytorch_fp32_mean_ms: 11.63,
  onnx_fp32: { map_50: 0.9795, mean_iou: 0.9036, mean_latency_ms: 5.53, model_size_kb: 2140.0 },
  onnx_int8: { map_50: 0.9803, mean_iou: 0.8999, mean_latency_ms: 5.02, model_size_kb: 553.3 },
  effective_edge_speedup: 2.32,
  map_delta_pct: -0.08,
};

export const DEMO_VERSIONS: ModelVersionItem[] = [
  {
    version: "v1.0.0-int8",
    precision: "INT8",
    stage: "PRODUCTION",
    map_50: 0.9803,
    mean_iou: 0.8999,
    speedup_vs_fp32: 2.32,
    map_delta_pct: -0.08,
    p95_latency_ms: 7.06,
    gate_passed: true,
  },
  {
    version: "v1.0.0-fp32",
    precision: "FP32",
    stage: "ARCHIVED",
    map_50: 0.9795,
    mean_iou: 0.9036,
    speedup_vs_fp32: 1.0,
    map_delta_pct: 0.0,
    p95_latency_ms: 8.02,
    gate_passed: true,
  },
];

export function buildDemoInspection(filename: string, forceQueue: boolean): InspectResponse {
  const lower = filename.toLowerCase();
  const dets: DefectBox[] = lower.includes("clean")
    ? []
    : lower.includes("bridge")
      ? [{ box_xyxy: [44, 30, 68, 44], class_name: "solder_bridge", confidence: 0.96 }]
      : lower.includes("multi")
        ? [
            { box_xyxy: [28, 22, 52, 42], class_name: "scratch", confidence: 0.93 },
            { box_xyxy: [74, 46, 94, 62], class_name: "open_circuit", confidence: 0.91 },
            { box_xyxy: [82, 80, 98, 96], class_name: "pinhole", confidence: 0.89 },
          ]
        : [
            { box_xyxy: [40, 30, 62, 46], class_name: "missing_pad", confidence: 0.56, entropy: 0.64, margin: 0.18 },
            { box_xyxy: [68, 72, 92, 94], class_name: "scratch", confidence: 0.54, entropy: 0.61, margin: 0.21 },
          ];

  const isUncertain = forceQueue || lower.includes("uncertain");
  return {
    inspection_id: `insp-${Date.now()}`,
    filename,
    int8_latency_ms: 4.9,
    fp32_latency_ms: 11.4,
    int8_detections: dets,
    fp32_detections: dets,
    uncertainty_score: isUncertain ? 0.68 : 0.09,
    mean_entropy: isUncertain ? 0.64 : 0.11,
    min_margin: isUncertain ? 0.18 : 0.84,
    routed_to_active_learning: isUncertain,
    active_learning_item_id: isUncertain ? `AL_${Date.now().toString().slice(-6)}` : undefined,
    mask_heatmap_32x32: [],
  };
}

export const INITIAL_DEMO_AL_QUEUE: ActiveLearningQueueItem[] = [
  {
    id: "AL_DEMO_01",
    filename: "pcb_low_light_uncertain.png",
    object_key: "/samples/pcb_low_light_uncertain.png",
    uncertainty_score: 0.68,
    mean_entropy: 0.64,
    min_margin: 0.18,
    status: "PENDING_REVIEW",
    predicted_boxes: [
      { box_xyxy: [40, 30, 62, 46], class_name: "missing_pad", confidence: 0.56 },
    ],
    corrected_boxes: null,
    operator_notes: null,
  },
];
