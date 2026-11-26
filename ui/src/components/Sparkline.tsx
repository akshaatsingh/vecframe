import React from "react";

interface SparklineProps {
  values: number[];
  color: string;
  label: string;
  unit?: string;
}

export const Sparkline: React.FC<SparklineProps> = ({ values, color, label, unit = "FPS" }) => {
  const width = 180;
  const height = 40;
  const latest = values.length > 0 ? values[values.length - 1] : 0;
  const maxVal = Math.max(1, ...values, latest * 1.1);
  const minVal = 0;

  const points = values
    .map((v, idx) => {
      const x = values.length === 1 ? width : (idx / (values.length - 1)) * width;
      const y = height - ((v - minVal) / (maxVal - minVal)) * (height - 6) - 3;
      return `${x.toFixed(1)},${y.toFixed(1)}`;
    })
    .join(" ");

  return (
    <div className="rounded-lg bg-[#0A0B0E] border border-white/[0.07] px-3 py-2 flex items-center justify-between gap-3">
      <div className="min-w-0">
        <div className="text-[11px] font-medium text-slate-400 truncate">{label}</div>
        <div className="text-sm font-mono font-semibold tabular-nums" style={{ color }}>
          {latest > 0 ? `${latest.toFixed(1)} ${unit}` : "—"}
        </div>
      </div>
      <svg width={width} height={height} className="shrink-0 overflow-visible">
        {values.length > 1 ? (
          <polyline
            fill="none"
            stroke={color}
            strokeWidth="1.75"
            strokeLinecap="round"
            strokeLinejoin="round"
            points={points}
          />
        ) : (
          <line x1={0} y1={height / 2} x2={width} y2={height / 2} stroke="rgba(255,255,255,0.08)" />
        )}
      </svg>
    </div>
  );
};
