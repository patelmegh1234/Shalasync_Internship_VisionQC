import React, { useEffect, useRef, useState } from "react";
import type { DefectBox } from "../types";

interface Props {
  imageUrl: string | null;
  boxes: DefectBox[];
  editable?: boolean;
  activeClass?: string;
  onBoxesChange?: (boxes: DefectBox[]) => void;
  title: string;
  badgeText?: string;
}

const CLASS_COLORS: Record<string, string> = {
  solder_bridge: "#ef4444",
  scratch: "#f59e0b",
  pinhole: "#38bdf8",
  missing_pad: "#a855f7",
  open_circuit: "#10b981",
};

export const CanvasAnnotator: React.FC<Props> = ({
  imageUrl,
  boxes,
  editable = false,
  activeClass = "solder_bridge",
  onBoxesChange,
  title,
  badgeText,
}) => {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const [drawStart, setDrawStart] = useState<[number, number] | null>(null);
  const [dragCurrent, setDragCurrent] = useState<[number, number] | null>(null);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    const renderAll = (img: HTMLImageElement | null) => {
      ctx.clearRect(0, 0, 256, 256);
      if (img) {
        ctx.drawImage(img, 0, 0, 256, 256);
      } else {
        ctx.fillStyle = "#090d16";
        ctx.fillRect(0, 0, 256, 256);
      }

      const scale = 2.0; // model operates in 128x128 coordinates, canvas renders 256x256
      boxes.forEach((b) => {
        const [bx1, by1, bx2, by2] = b.box_xyxy;
        const x1 = bx1 * scale;
        const y1 = by1 * scale;
        const x2 = bx2 * scale;
        const y2 = by2 * scale;
        const color = CLASS_COLORS[b.class_name] ?? "#f8fafc";
        ctx.strokeStyle = color;
        ctx.lineWidth = 2;
        ctx.strokeRect(x1, y1, x2 - x1, y2 - y1);

        const label = `${b.class_name} ${Math.round(b.confidence * 100)}%`;
        ctx.font = "bold 10px monospace";
        const tw = ctx.measureText(label).width + 6;
        ctx.fillStyle = color;
        ctx.fillRect(x1, Math.max(0, y1 - 14), tw, 14);
        ctx.fillStyle = "#020617";
        ctx.fillText(label, x1 + 3, Math.max(10, y1 - 3));
      });

      if (drawStart && dragCurrent) {
        ctx.strokeStyle = "#facc15";
        ctx.lineWidth = 2;
        ctx.setLineDash([4, 3]);
        ctx.strokeRect(
          drawStart[0],
          drawStart[1],
          dragCurrent[0] - drawStart[0],
          dragCurrent[1] - drawStart[1]
        );
        ctx.setLineDash([]);
      }
    };

    if (!imageUrl) {
      renderAll(null);
      return;
    }

    const img = new Image();
    img.crossOrigin = "anonymous";
    img.onload = () => renderAll(img);
    img.src = imageUrl;
  }, [imageUrl, boxes, drawStart, dragCurrent]);

  const toCanvasCoords = (e: React.PointerEvent<HTMLCanvasElement>): [number, number] => {
    const rect = e.currentTarget.getBoundingClientRect();
    const scaleX = 256 / rect.width;
    const scaleY = 256 / rect.height;
    return [
      Math.max(0, Math.min(256, (e.clientX - rect.left) * scaleX)),
      Math.max(0, Math.min(256, (e.clientY - rect.top) * scaleY)),
    ];
  };

  return (
    <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-3">
      <div className="mb-2 flex items-center justify-between text-xs">
        <span className="font-semibold text-slate-200">{title}</span>
        {badgeText && (
          <span className="rounded bg-slate-800 px-2 py-0.5 font-mono text-[11px] text-sky-300">
            {badgeText}
          </span>
        )}
      </div>
      <canvas
        ref={canvasRef}
        width={256}
        height={256}
        onPointerDown={(e) => {
          if (!editable || !imageUrl) return;
          const pt = toCanvasCoords(e);
          setDrawStart(pt);
          setDragCurrent(pt);
        }}
        onPointerMove={(e) => {
          if (!editable || !drawStart) return;
          setDragCurrent(toCanvasCoords(e));
        }}
        onPointerUp={() => {
          if (!editable || !drawStart || !dragCurrent || !onBoxesChange) {
            setDrawStart(null);
            setDragCurrent(null);
            return;
          }
          const x1 = Math.min(drawStart[0], dragCurrent[0]);
          const y1 = Math.min(drawStart[1], dragCurrent[1]);
          const x2 = Math.max(drawStart[0], dragCurrent[0]);
          const y2 = Math.max(drawStart[1], dragCurrent[1]);
          if (x2 - x1 >= 6 && y2 - y1 >= 6) {
            onBoxesChange([
              ...boxes,
              {
                box_xyxy: [
                  Math.round(x1 / 2),
                  Math.round(y1 / 2),
                  Math.round(x2 / 2),
                  Math.round(y2 / 2),
                ],
                class_name: activeClass,
                confidence: 1.0,
              },
            ]);
          }
          setDrawStart(null);
          setDragCurrent(null);
        }}
        className={`aspect-square w-full rounded-lg border border-slate-800 bg-slate-950 ${
          editable ? "cursor-crosshair touch-none" : ""
        }`}
      />
    </div>
  );
};
