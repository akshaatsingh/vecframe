import React from "react";

export const BrandLogo: React.FC = () => (
  <div className="flex items-center gap-2.5 select-none group">
    <svg
      width="30"
      height="30"
      viewBox="0 0 32 32"
      fill="none"
      xmlns="http://www.w3.org/2000/svg"
      className="shrink-0 drop-shadow-[0_2px_6px_rgba(0,0,0,0.5)]"
      aria-hidden="true"
    >
      <defs>
        <linearGradient id="vf_bg" x1="2" y1="2" x2="30" y2="30" gradientUnits="userSpaceOnUse">
          <stop offset="0%" stopColor="#252936" />
          <stop offset="100%" stopColor="#12141B" />
        </linearGradient>
        <linearGradient id="vf_emerald" x1="15" y1="7" x2="25" y2="24" gradientUnits="userSpaceOnUse">
          <stop offset="0%" stopColor="#34D399" />
          <stop offset="100%" stopColor="#059669" />
        </linearGradient>
        <linearGradient id="vf_silver" x1="7" y1="7" x2="17" y2="24" gradientUnits="userSpaceOnUse">
          <stop offset="0%" stopColor="#F8FAFC" />
          <stop offset="100%" stopColor="#94A3B8" />
        </linearGradient>
      </defs>

      {/* Machined outer housing */}
      <rect x="1.5" y="1.5" width="29" height="29" rx="7.5" fill="url(#vf_bg)" stroke="#333848" strokeWidth="1" />
      <rect x="3.5" y="3.5" width="25" height="25" rx="5.5" stroke="rgba(255,255,255,0.05)" strokeWidth="1" />

      {/* Optical aperture ring arcs */}
      <path
        d="M9.5 6.5H7.5A1.5 1.5 0 0 0 6 8V10M22.5 6.5H24.5A1.5 1.5 0 0 1 26 8V10M26 22V24A1.5 1.5 0 0 1 24.5 25.5H22.5M6 22V24A1.5 1.5 0 0 0 7.5 25.5H9.5"
        stroke="rgba(148,163,184,0.35)"
        strokeWidth="1.2"
        strokeLinecap="round"
      />

      {/* Interlocking Vector Prism 'V' */}
      <path
        d="M8.5 9.5L13.2 9.5L16.3 18.2L14.2 22.8L8.5 9.5Z"
        fill="url(#vf_silver)"
      />
      <path
        d="M23.5 9.5L18.8 9.5L14.2 22.8L17.8 22.8L23.5 9.5Z"
        fill="url(#vf_emerald)"
      />
      {/* Specular optical glint */}
      <circle cx="16" cy="11.5" r="1.35" fill="#38BDF8" />
    </svg>

    <div className="leading-none">
      <div className="flex items-center gap-1.5">
        <span className="text-[14px] font-semibold tracking-[-0.02em] text-white">vecframe</span>
        <span className="px-1.5 py-0.5 rounded bg-emerald-500/15 border border-emerald-500/30 text-[9px] font-mono font-semibold tracking-wider text-emerald-400">
          STUDIO
        </span>
      </div>
      <div className="text-[10px] text-slate-500 mt-0.5 tracking-wide hidden sm:block">
        deskcam accel engine
      </div>
    </div>
  </div>
);
