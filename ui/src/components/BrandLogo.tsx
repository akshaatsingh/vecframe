import React from "react";

export const BrandLogo: React.FC = () => (
  <div className="flex items-center gap-2.5 select-none">
    <div className="relative w-7 h-7 rounded-md bg-[#1A1D24] border border-[#2D313E] flex items-center justify-center shadow-inner">
      <svg width="18" height="18" viewBox="0 0 24 24" fill="none" aria-hidden="true">
        {/* Precision frame corners */}
        <path
          d="M4 8V5.5A1.5 1.5 0 0 1 5.5 4H8M16 4h2.5A1.5 1.5 0 0 1 20 5.5V8M20 16v2.5a1.5 1.5 0 0 1-1.5 1.5H16M8 20H5.5A1.5 1.5 0 0 1 4 18.5V16"
          stroke="#9CA3AF"
          strokeWidth="1.75"
          strokeLinecap="round"
        />
        {/* Vector acceleration chevron */}
        <path
          d="M8.5 8.5L12 15.5L15.5 8.5"
          stroke="#22C55E"
          strokeWidth="2.1"
          strokeLinecap="round"
          strokeLinejoin="round"
        />
      </svg>
    </div>
    <div className="leading-none">
      <div className="flex items-baseline gap-1.5">
        <span className="text-[13px] font-semibold tracking-tight text-white">vecframe</span>
        <span className="text-[10px] font-mono text-emerald-400/90 uppercase tracking-wider">accel</span>
      </div>
      <div className="text-[10px] text-slate-500 mt-0.5 hidden sm:block">deskcam studio</div>
    </div>
  </div>
);
