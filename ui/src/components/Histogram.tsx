import React from "react";
import type { HistogramData } from "../types";

interface HistogramProps {
  data?: HistogramData;
}

export const Histogram: React.FC<HistogramProps> = ({ data }) => {
  const width = 280;
  const height = 76;

  const buildArea = (bins: number[]) => {
    if (!bins.length) return "";
    const step = width / (bins.length - 1);
    const pts = bins.map((v, i) => `${(i * step).toFixed(1)},${(height - (v / 100) * (height - 8) - 2).toFixed(1)}`);
    return `0,${height} ${pts.join(" ")} ${width},${height}`;
  };

  return (
    <div className="rounded-lg bg-[#0B0C10] border border-white/[0.07] p-2.5">
      <div className="flex items-center justify-between text-[11px] text-slate-400 mb-1.5">
        <span className="font-medium text-slate-300">RGB Histogram</span>
        <span className="font-mono text-[10px] text-slate-500">0 — 255</span>
      </div>
      <svg viewBox={`0 0 ${width} ${height}`} className="w-full h-20 rounded bg-[#07080B] overflow-hidden">
        <line x1={width * 0.25} y1={0} x2={width * 0.25} y2={height} stroke="rgba(255,255,255,0.05)" />
        <line x1={width * 0.5} y1={0} x2={width * 0.5} y2={height} stroke="rgba(255,255,255,0.05)" />
        <line x1={width * 0.75} y1={0} x2={width * 0.75} y2={height} stroke="rgba(255,255,255,0.05)" />
        {data ? (
          <>
            <polygon points={buildArea(data.r)} fill="rgba(239,68,68,0.28)" stroke="#ef4444" strokeWidth="1" />
            <polygon points={buildArea(data.g)} fill="rgba(34,197,94,0.26)" stroke="#22c55e" strokeWidth="1" />
            <polygon points={buildArea(data.b)} fill="rgba(59,130,246,0.28)" stroke="#3b82f6" strokeWidth="1" />
          </>
        ) : (
          <text x={width / 2} y={height / 2 + 4} textAnchor="middle" fill="#64748b" fontSize="11">
            Waiting for frame...
          </text>
        )}
      </svg>
    </div>
  );
};
