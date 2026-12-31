import { useEffect, useState } from "react";
import {
  Award,
  Check,
  Cpu,
  Layers,
  PlusSquare,
  Rocket,
  Trash2,
  UploadCloud,
} from "lucide-react";
import { Bar, BarChart, CartesianGrid, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { CanvasAnnotator } from "./components/CanvasAnnotator";
import {
  DEMO_BENCHMARK,
  DEMO_SAMPLES,
  DEMO_VERSIONS,
  INITIAL_DEMO_AL_QUEUE,
  buildDemoInspection,
} from "./utils/demoFallback";
import type {
  ActiveLearningQueueItem,
  BenchmarkReport,
  DefectBox,
  InspectResponse,
  ModelVersionItem,
} from "./types";

const API_BASE = "";
const CLASSES = ["solder_bridge", "scratch", "pinhole", "missing_pad", "open_circuit"];

export function App() {
  const [tab, setTab] = useState<"inspect" | "studio" | "registry">("inspect");
  const [samples, setSamples] = useState<Array<{ filename: string }>>(DEMO_SAMPLES);
  const [benchmark, setBenchmark] = useState<BenchmarkReport | null>(DEMO_BENCHMARK);
  const [inspectRes, setInspectRes] = useState<InspectResponse | null>(null);
  const [previewUrl, setPreviewUrl] = useState<string | null>(null);
  const [alQueue, setAlQueue] = useState<ActiveLearningQueueItem[]>(INITIAL_DEMO_AL_QUEUE);
  const [selectedAl, setSelectedAl] = useState<ActiveLearningQueueItem | null>(
    INITIAL_DEMO_AL_QUEUE[0]
  );
  const [editBoxes, setEditBoxes] = useState<DefectBox[]>(
    INITIAL_DEMO_AL_QUEUE[0].predicted_boxes
  );
  const [activeClass, setActiveClass] = useState<string>("solder_bridge");
  const [versions, setVersions] = useState<ModelVersionItem[]>(DEMO_VERSIONS);
  const [analytics, setAnalytics] = useState<Array<{ defect_class: string; count: number }>>([
    { defect_class: "solder_bridge", count: 14 },
    { defect_class: "scratch", count: 9 },
    { defect_class: "pinhole", count: 11 },
    { defect_class: "missing_pad", count: 6 },
    { defect_class: "open_circuit", count: 8 },
  ]);
  const [busy, setBusy] = useState(false);
  const [demoMode, setDemoMode] = useState(false);

  const refreshAll = async () => {
    try {
      const [smpR, benchR, alR, regR, anaR] = await Promise.all([
        fetch(`${API_BASE}/api/v1/samples`),
        fetch(`${API_BASE}/api/v1/benchmark`),
        fetch(`${API_BASE}/api/v1/active-learning`),
        fetch(`${API_BASE}/api/v1/registry`),
        fetch(`${API_BASE}/api/v1/analytics/defects`),
      ]);
      if (smpR.ok && benchR.ok) {
        setSamples((await smpR.json()).samples ?? DEMO_SAMPLES);
        setBenchmark((await benchR.json()).benchmark ?? DEMO_BENCHMARK);
        if (alR.ok) {
          const items: ActiveLearningQueueItem[] = (await alR.json()).items ?? [];
          setAlQueue(items);
          if (!selectedAl && items.length > 0) {
            setSelectedAl(items[0]);
            setEditBoxes(items[0].corrected_boxes ?? items[0].predicted_boxes);
          }
        }
        if (regR.ok) setVersions((await regR.json()).versions ?? DEMO_VERSIONS);
        if (anaR.ok) setAnalytics((await anaR.json()).class_distribution ?? []);
        setDemoMode(false);
        return;
      }
    } catch {
      // Vercel static fallback
    }
    setDemoMode(true);
  };

  useEffect(() => {
    refreshAll();
  }, []);

  const inspectFile = async (file: File, forceQueue = false) => {
    setBusy(true);
    const objUrl = URL.createObjectURL(file);
    setPreviewUrl(objUrl);
    try {
      const fd = new FormData();
      fd.append("file", file);
      const res = await fetch(
        `${API_BASE}/api/v1/inspect?compare_fp32=true&force_queue=${forceQueue}`,
        { method: "POST", body: fd }
      );
      if (res.ok) {
        setInspectRes(await res.json());
        await refreshAll();
        return;
      }
    } catch {
      // fallback
    }
    setDemoMode(true);
    const sim = buildDemoInspection(file.name, forceQueue);
    setInspectRes(sim);
    if (sim.routed_to_active_learning && sim.active_learning_item_id) {
      const newAl: ActiveLearningQueueItem = {
        id: sim.active_learning_item_id,
        filename: file.name,
        object_key: objUrl,
        uncertainty_score: sim.uncertainty_score,
        mean_entropy: sim.mean_entropy,
        min_margin: sim.min_margin,
        status: "PENDING_REVIEW",
        predicted_boxes: sim.int8_detections,
        corrected_boxes: null,
        operator_notes: null,
      };
      setAlQueue((prev) => [newAl, ...prev]);
      setSelectedAl(newAl);
      setEditBoxes(newAl.predicted_boxes);
    }
    setBusy(false);
  };

  const runSample = async (filename: string, forceQueue = false) => {
    let r = await fetch(`${API_BASE}/api/v1/samples/${filename}`).catch(() => null);
    if (!r || !r.ok) {
      r = await fetch(`/samples/${filename}`);
    }
    if (!r.ok) return;
    const blob = await r.blob();
    await inspectFile(new File([blob], filename, { type: "image/png" }), forceQueue);
    setBusy(false);
  };

  const saveAnnotation = async () => {
    if (!selectedAl) return;
    if (!demoMode) {
      const res = await fetch(`${API_BASE}/api/v1/active-learning/${selectedAl.id}/annotate`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          corrected_boxes: editBoxes,
          operator_notes: "Operator adjusted via Canvas Studio",
        }),
      });
      if (res.ok) {
        await refreshAll();
        return;
      }
    }
    setAlQueue((prev) =>
      prev.map((item) =>
        item.id === selectedAl.id
          ? { ...item, corrected_boxes: editBoxes, status: "ANNOTATED" }
          : item
      )
    );
  };

  const approveAnnotated = async () => {
    const ids = alQueue.filter((i) => i.status === "ANNOTATED").map((i) => i.id);
    if (ids.length === 0) return;
    if (!demoMode) {
      await fetch(`${API_BASE}/api/v1/active-learning/approve-batch`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ item_ids: ids }),
      });
      await refreshAll();
      return;
    }
    setAlQueue((prev) =>
      prev.map((i) => (ids.includes(i.id) ? { ...i, status: "APPROVED_FOR_RETRAIN" } : i))
    );
  };

  const promoteModel = async (version: string) => {
    if (!demoMode) {
      await fetch(`${API_BASE}/api/v1/registry/${version}/promote`, { method: "POST" });
      await refreshAll();
      return;
    }
    setVersions((prev) =>
      prev.map((v) => ({
        ...v,
        stage: v.version === version ? "PRODUCTION" : v.stage === "PRODUCTION" ? "ARCHIVED" : v.stage,
      }))
    );
  };

  const selectedAlImgUrl = selectedAl
    ? demoMode || selectedAl.object_key.startsWith("/") || selectedAl.object_key.startsWith("blob:")
      ? selectedAl.object_key
      : `${API_BASE}/api/v1/active-learning/${selectedAl.id}/image`
    : null;

  return (
    <div className="min-h-screen bg-slate-950 text-slate-100">
      <header className="border-b border-slate-800/80 bg-slate-900/70 backdrop-blur">
        <div className="mx-auto flex max-w-7xl flex-wrap items-center justify-between gap-4 px-6 py-4">
          <div className="flex items-center gap-3">
            <div className="flex h-10 w-10 items-center justify-center rounded-xl bg-amber-500/15 ring-1 ring-amber-500/40">
              <Cpu className="h-5 w-5 text-amber-400" />
            </div>
            <div>
              <h1 className="text-lg font-bold text-white">
                VisionQC <span className="text-amber-400">Edge Studio</span>
              </h1>
              <p className="text-xs text-slate-400">
                ONNX INT8 Micro-Batched Defect Detection &amp; Active Learning Loop
              </p>
            </div>
          </div>

          <div className="flex flex-wrap items-center gap-2 text-xs">
            {demoMode && (
              <span className="rounded-full border border-sky-500/30 bg-sky-500/10 px-3 py-1 font-mono text-sky-300">
                Interactive Preview Mode
              </span>
            )}
            {benchmark && (
              <span className="rounded-full border border-emerald-500/30 bg-emerald-500/10 px-3 py-1 font-mono text-emerald-300">
                INT8 Speedup: {benchmark.effective_edge_speedup}x · mAP Δ:{" "}
                {benchmark.map_delta_pct}%
              </span>
            )}
            <button
              type="button"
              onClick={() => setTab("inspect")}
              className={`rounded-lg px-3 py-1.5 font-semibold ${
                tab === "inspect"
                  ? "bg-amber-400 text-slate-950"
                  : "border border-slate-700 text-slate-300"
              }`}
            >
              FP32 vs INT8 Inspector
            </button>
            <button
              type="button"
              onClick={() => setTab("studio")}
              className={`rounded-lg px-3 py-1.5 font-semibold ${
                tab === "studio"
                  ? "bg-amber-400 text-slate-950"
                  : "border border-slate-700 text-slate-300"
              }`}
            >
              Canvas Re-Labeling ({alQueue.length})
            </button>
            <button
              type="button"
              onClick={() => setTab("registry")}
              className={`rounded-lg px-3 py-1.5 font-semibold ${
                tab === "registry"
                  ? "bg-amber-400 text-slate-950"
                  : "border border-slate-700 text-slate-300"
              }`}
            >
              Registry &amp; Analytics
            </button>
          </div>
        </div>
      </header>

      <main className="mx-auto max-w-7xl space-y-6 px-6 py-6">
        {tab === "inspect" && (
          <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
            <aside className="space-y-4 lg:col-span-4">
              <label className="flex cursor-pointer flex-col items-center justify-center rounded-xl border-2 border-dashed border-slate-700 bg-slate-900/50 p-5 text-center hover:border-amber-400/60">
                <UploadCloud className="mb-2 h-7 w-7 text-amber-400" />
                <span className="text-sm font-semibold text-white">Upload PCB / Surface Tile</span>
                <span className="mt-1 text-xs text-slate-400">
                  Magic-byte guarded PNG, JPEG, BMP, WEBP
                </span>
                <input
                  type="file"
                  accept="image/*"
                  className="hidden"
                  onChange={(e) => {
                    const f = e.target.files?.[0];
                    if (f) inspectFile(f, false);
                  }}
                />
              </label>

              <div className="rounded-xl border border-slate-800 bg-slate-900/60 p-4">
                <h2 className="mb-3 text-xs font-semibold uppercase tracking-wider text-slate-300">
                  Factory Line Sample Tiles
                </h2>
                <div className="space-y-2">
                  {samples.map((s) => (
                    <div key={s.filename} className="flex gap-2">
                      <button
                        type="button"
                        disabled={busy}
                        onClick={() => runSample(s.filename, false)}
                        className="flex-1 rounded-lg border border-slate-800 bg-slate-950/70 px-3 py-2 text-left font-mono text-xs text-slate-200 hover:border-slate-600"
                      >
                        {s.filename}
                      </button>
                      <button
                        type="button"
                        disabled={busy}
                        onClick={() => runSample(s.filename, true)}
                        title="Send straight to Active Learning queue"
                        className="rounded-lg border border-amber-500/30 bg-amber-500/10 px-2.5 text-[11px] font-semibold text-amber-300 hover:bg-amber-500/20"
                      >
                        +AL
                      </button>
                    </div>
                  ))}
                </div>
              </div>

              {inspectRes && (
                <div className="space-y-2 rounded-xl border border-slate-800 bg-slate-900/60 p-4 text-xs">
                  <div className="flex justify-between">
                    <span className="text-slate-400">Uncertainty Score</span>
                    <span className="font-mono font-bold text-amber-300">
                      {inspectRes.uncertainty_score.toFixed(3)}
                    </span>
                  </div>
                  <div className="flex justify-between">
                    <span className="text-slate-400">Active Learning Routed</span>
                    <span
                      className={`font-mono font-bold ${
                        inspectRes.routed_to_active_learning ? "text-amber-300" : "text-emerald-300"
                      }`}
                    >
                      {inspectRes.routed_to_active_learning ? "YES (QUEUED)" : "NO"}
                    </span>
                  </div>
                </div>
              )}
            </aside>

            <section className="grid grid-cols-1 gap-4 md:grid-cols-2 lg:col-span-8">
              <CanvasAnnotator
                imageUrl={previewUrl}
                boxes={inspectRes?.fp32_detections ?? []}
                title="ONNX FP32 Baseline"
                badgeText={
                  inspectRes ? `${inspectRes.fp32_latency_ms.toFixed(2)} ms` : "FP32"
                }
              />
              <CanvasAnnotator
                imageUrl={previewUrl}
                boxes={inspectRes?.int8_detections ?? []}
                title="ONNX INT8 Edge Production"
                badgeText={
                  inspectRes ? `${inspectRes.int8_latency_ms.toFixed(2)} ms` : "INT8"
                }
              />

              {benchmark && (
                <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-4 md:col-span-2">
                  <h3 className="mb-3 text-xs font-semibold uppercase tracking-wider text-slate-300">
                    FP32 vs INT8 Quantization Benchmark Gate
                  </h3>
                  <div className="grid grid-cols-2 gap-3 text-xs sm:grid-cols-4">
                    <div className="rounded-lg bg-slate-950/80 p-3">
                      <div className="text-slate-400">FP32 mAP@0.5</div>
                      <div className="mt-1 font-mono text-lg font-bold text-sky-300">
                        {(benchmark.onnx_fp32.map_50 * 100).toFixed(1)}%
                      </div>
                    </div>
                    <div className="rounded-lg bg-slate-950/80 p-3">
                      <div className="text-slate-400">INT8 mAP@0.5</div>
                      <div className="mt-1 font-mono text-lg font-bold text-emerald-300">
                        {(benchmark.onnx_int8.map_50 * 100).toFixed(1)}%
                      </div>
                    </div>
                    <div className="rounded-lg bg-slate-950/80 p-3">
                      <div className="text-slate-400">Edge Speedup</div>
                      <div className="mt-1 font-mono text-lg font-bold text-amber-300">
                        {benchmark.effective_edge_speedup}x
                      </div>
                    </div>
                    <div className="rounded-lg bg-slate-950/80 p-3">
                      <div className="text-slate-400">Artifact Size</div>
                      <div className="mt-1 font-mono text-lg font-bold text-slate-200">
                        {benchmark.onnx_int8.model_size_kb} KB
                      </div>
                    </div>
                  </div>
                </div>
              )}
            </section>
          </div>
        )}

        {tab === "studio" && (
          <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
            <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-4 lg:col-span-4">
              <div className="mb-3 flex items-center justify-between">
                <h2 className="text-xs font-semibold uppercase tracking-wider text-slate-300">
                  Uncertainty Queue
                </h2>
                <button
                  type="button"
                  onClick={approveAnnotated}
                  className="inline-flex items-center gap-1 rounded bg-emerald-500/20 px-2.5 py-1 text-[11px] font-semibold text-emerald-300 hover:bg-emerald-500/30"
                >
                  <Check className="h-3 w-3" /> Approve Annotated
                </button>
              </div>
              <div className="max-h-96 space-y-2 overflow-y-auto">
                {alQueue.map((item) => (
                  <button
                    key={item.id}
                    type="button"
                    onClick={() => {
                      setSelectedAl(item);
                      setEditBoxes(item.corrected_boxes ?? item.predicted_boxes);
                    }}
                    className={`w-full rounded-lg border p-3 text-left text-xs ${
                      selectedAl?.id === item.id
                        ? "border-amber-400 bg-amber-400/10"
                        : "border-slate-800 bg-slate-950/70"
                    }`}
                  >
                    <div className="flex justify-between font-mono font-semibold">
                      <span>{item.filename}</span>
                      <span className="text-amber-300">{item.status}</span>
                    </div>
                    <div className="mt-1 font-mono text-[10px] text-slate-400">
                      Uncertainty: {item.uncertainty_score.toFixed(3)} · Entropy:{" "}
                      {item.mean_entropy.toFixed(3)}
                    </div>
                  </button>
                ))}
              </div>
            </div>

            <div className="grid grid-cols-1 gap-4 md:grid-cols-2 lg:col-span-8">
              <CanvasAnnotator
                imageUrl={selectedAlImgUrl}
                boxes={editBoxes}
                editable={true}
                activeClass={activeClass}
                onBoxesChange={setEditBoxes}
                title="Interactive Bounding-Box Canvas (Drag to Draw Box)"
                badgeText={activeClass}
              />

              <div className="flex flex-col justify-between rounded-xl border border-slate-800 bg-slate-900/70 p-4 text-xs">
                <div className="space-y-3">
                  <div className="flex items-center justify-between">
                    <span className="font-semibold text-slate-200">Active Brush Class</span>
                    <select
                      value={activeClass}
                      onChange={(e) => setActiveClass(e.target.value)}
                      className="rounded border border-slate-700 bg-slate-950 px-2.5 py-1 font-mono"
                    >
                      {CLASSES.map((c) => (
                        <option key={c} value={c}>
                          {c}
                        </option>
                      ))}
                    </select>
                  </div>

                  <div className="max-h-48 space-y-1.5 overflow-y-auto">
                    {editBoxes.map((b, idx) => (
                      <div
                        key={idx}
                        className="flex items-center justify-between rounded bg-slate-950/80 px-2.5 py-1.5 font-mono"
                      >
                        <span>
                          {b.class_name} [{b.box_xyxy.join(", ")}]
                        </span>
                        <button
                          type="button"
                          onClick={() => setEditBoxes(editBoxes.filter((_, i) => i !== idx))}
                          className="text-red-400 hover:text-red-300"
                        >
                          <Trash2 className="h-3.5 w-3.5" />
                        </button>
                      </div>
                    ))}
                  </div>
                </div>

                <button
                  type="button"
                  disabled={!selectedAl}
                  onClick={saveAnnotation}
                  className="mt-4 inline-flex w-full items-center justify-center gap-2 rounded-lg bg-amber-400 py-2 font-semibold text-slate-950 hover:bg-amber-300 disabled:opacity-40"
                >
                  <PlusSquare className="h-4 w-4" /> Save Corrected Labels
                </button>
              </div>
            </div>
          </div>
        )}

        {tab === "registry" && (
          <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
            <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-4 lg:col-span-7">
              <h2 className="mb-3 flex items-center gap-2 text-xs font-semibold uppercase tracking-wider text-slate-300">
                <Layers className="h-4 w-4 text-amber-400" />
                Gated Versioned Model Registry (Speedup &ge; 2.0x &amp; mAP Δ &le; 1.5%)
              </h2>
              <div className="space-y-2">
                {versions.map((v) => (
                  <div
                    key={v.version}
                    className="flex flex-wrap items-center justify-between gap-2 rounded-lg border border-slate-800 bg-slate-950/70 p-3 text-xs"
                  >
                    <div>
                      <div className="flex items-center gap-2 font-mono font-bold text-white">
                        <span>{v.version}</span>
                        <span
                          className={`rounded px-2 py-0.5 text-[10px] ${
                            v.stage === "PRODUCTION"
                              ? "bg-emerald-500/20 text-emerald-300"
                              : "bg-slate-800 text-slate-300"
                          }`}
                        >
                          {v.stage}
                        </span>
                      </div>
                      <div className="mt-1 font-mono text-[11px] text-slate-400">
                        mAP@0.5: {(v.map_50 * 100).toFixed(1)}% · IoU: {(v.mean_iou * 100).toFixed(1)}%
                        · Speedup: {v.speedup_vs_fp32}x · Δ: {v.map_delta_pct}%
                      </div>
                    </div>
                    {v.stage !== "PRODUCTION" && (
                      <button
                        type="button"
                        disabled={!v.gate_passed}
                        onClick={() => promoteModel(v.version)}
                        className="inline-flex items-center gap-1 rounded bg-sky-500 px-3 py-1 font-semibold text-slate-950 disabled:bg-slate-800 disabled:text-slate-500"
                      >
                        <Rocket className="h-3.5 w-3.5" />
                        {v.gate_passed ? "Promote" : "Gate Blocked"}
                      </button>
                    )}
                    {v.stage === "PRODUCTION" && <Award className="h-5 w-5 text-emerald-400" />}
                  </div>
                ))}
              </div>
            </div>

            <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-4 lg:col-span-5">
              <h2 className="mb-3 text-xs font-semibold uppercase tracking-wider text-slate-300">
                Defect Class Trends
              </h2>
              <div className="h-64 w-full">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart data={analytics}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                    <XAxis dataKey="defect_class" stroke="#94a3b8" fontSize={10} />
                    <YAxis stroke="#94a3b8" fontSize={10} />
                    <Tooltip
                      contentStyle={{
                        backgroundColor: "#0f172a",
                        borderColor: "#334155",
                        fontSize: 11,
                      }}
                    />
                    <Bar dataKey="count" fill="#f59e0b" radius={[4, 4, 0, 0]} />
                  </BarChart>
                </ResponsiveContainer>
              </div>
            </div>
          </div>
        )}
      </main>
    </div>
  );
}

export default App;
