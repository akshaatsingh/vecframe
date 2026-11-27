import React, { useState } from "react";
import type { HistogramData } from "../types";

interface HistogramProps {
  data?: HistogramData;
}

export const Histogram: React.FC<HistogramProps> = ({ data }) => {
  const [mode, setMode] = useState<"rgb" | "luma">("rgb");
  const width = 280;
  const height = 74;

  const buildArea = (bins: number[]) => {
    if (!bins.length) return "";
    const step = width / (bins.length - 1);
    const pts = bins.map(
      (v, i) => `${(i * step).toFixed(1)},${(height - (v / 100) * (height - 8) - 2).toFixed(1)}`
    );
    return `0,${height} ${pts.join(" ")} ${width},${height}`;
  };

  const buildLine = (bins: number[]) => {
    if (!bins.length) return "";
    const step = width / (bins.length - 1);
    return bins
      .map((v, i) => `${(i * step).toFixed(1)},${(height - (v / 100) * (height - 8) - 2).toFixed(1)}`)
      .join(" ");
  };

  const lumaBins = data
    ? data.r.map((r, i) => Math.min(100, Math.round(0.2126 * r + 0.7152 * data.g[i] + 0.0722 * data.b[i])))
    : [];

  return (
    <div className="rounded-md bg-[#0B0C10] border border-[#242732] p-2.5">
      <div className="flex items-center justify-between text-[11px] mb-1.5">
        <span className="font-medium text-slate-300">
          {mode === "rgb" ? "RGB Parade Scope" : "Luminance Scope"}
        </span>
        <div className="flex items-center gap-0.5 p-0.5 rounded bg-[#14151A] border border-[#262832] text-[10px]">
          <button
            type="button"
            onClick={() => setMode("rgb")}
            className={`px-1.5 py-0.5 rounded ${mode === "rgb" ? "bg-[#242833] text-white" : "text-slate-500 hover:text-slate-300"}`}
          >
            RGB
          </button>
          <button
            type="button"
            onClick={() => setMode("luma")}
            className={`px-1.5 py-0.5 rounded ${mode === "luma" ? "bg-[#242833] text-white" : "text-slate-500 hover:text-slate-300"}`}
          >
            Luma
          </button>
        </div>
      </div>

      <svg viewBox={`0 0 ${width} ${height}`} className="w-full h-[74px] rounded bg-[#07080B] border border-white/[0.04] overflow-hidden">
        {/* Scope graticule */}
        <line x1={width * 0.25} y1={0} x2={width * 0.25} y2={height} stroke="rgba(255,255,255,0.05)" strokeDasharray="2 2" />
        <line x1={width * 0.5} y1={0} x2={width * 0.5} y2={height} stroke="rgba(255,255,255,0.08)" strokeDasharray="2 2" />
        <line x1={width * 0.75} y1={0} x2={width * 0.75} y2={height} stroke="rgba(255,255,255,0.05)" strokeDasharray="2 2" />
        <line x1={0} y1={height * 0.5} x2={width} y2={height * 0.5} stroke="rgba(255,255,255,0.05)" />

        {data ? (
          mode === "rgb" ? (
            <>
              <polygon points={buildArea(data.r)} fill="rgba(239,68,68,0.22)" />
              <polyline points={buildLine(data.r)} fill="none" stroke="#ef4444" strokeWidth="1.2" />
              <polygon points={buildArea(data.g)} fill="rgba(34,197,94,0.22)" />
              <polyline points={buildLine(data.g)} fill="none" stroke="#22c55e" strokeWidth="1.2" />
              <polygon points={buildArea(data.b)} fill="rgba(59,130,246,0.24)" />
              <polyline points={buildLine(data.b)} fill="none" stroke="#3b82f6" strokeWidth="1.2" />
            </>
          ) : (
            <>
              <polygon points={buildArea(lumaBins)} fill="rgba(226,232,240,0.22)" />
              <polyline points={buildLine(lumaBins)} fill="none" stroke="#e2e8f0" strokeWidth="1.4" />
            </>
          )
        ) : (
          <text x={width / 2} y={height / 2 + 4} textAnchor="middle" fill="#64748b" fontSize="11">
            Waiting for frame...
          </text>
        )}
      </svg>
    </div>
  );
};
