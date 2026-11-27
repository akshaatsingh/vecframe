import React from "react";

export const BrandLogo: React.FC = () => (
  <div className="flex items-center gap-2.5 select-none group">
    <svg
      width="32"
      height="32"
      viewBox="0 0 36 36"
      fill="none"
      xmlns="http://www.w3.org/2000/svg"
      className="shrink-0 drop-shadow-[0_2px_10px_rgba(16,185,129,0.18)]"
      aria-hidden="true"
    >
      <defs>
        <linearGradient id="vf_chassis" x1="3" y1="2" x2="33" y2="34" gradientUnits="userSpaceOnUse">
          <stop offset="0%" stopColor="#262A36" />
          <stop offset="55%" stopColor="#141720" />
          <stop offset="100%" stopColor="#0C0E13" />
        </linearGradient>
        <linearGradient id="vf_rim" x1="4" y1="3" x2="32" y2="33" gradientUnits="userSpaceOnUse">
          <stop offset="0%" stopColor="#64748B" stopOpacity="0.6" />
          <stop offset="50%" stopColor="#334155" stopOpacity="0.25" />
          <stop offset="100%" stopColor="#10B981" stopOpacity="0.45" />
        </linearGradient>
        <linearGradient id="vf_wing_l" x1="8" y1="9" x2="18" y2="27" gradientUnits="userSpaceOnUse">
          <stop offset="0%" stopColor="#F8FAFC" />
          <stop offset="65%" stopColor="#CBD5E1" />
          <stop offset="100%" stopColor="#64748B" />
        </linearGradient>
        <linearGradient id="vf_wing_r" x1="27" y1="9" x2="17" y2="28" gradientUnits="userSpaceOnUse">
          <stop offset="0%" stopColor="#6EE7B7" />
          <stop offset="48%" stopColor="#10B981" />
          <stop offset="100%" stopColor="#047857" />
        </linearGradient>
        <linearGradient id="vf_prism_core" x1="18" y1="9" x2="18" y2="22" gradientUnits="userSpaceOnUse">
          <stop offset="0%" stopColor="#38BDF8" />
          <stop offset="100%" stopColor="#059669" stopOpacity="0.15" />
        </linearGradient>
      </defs>

      {/* Chamfered Octagonal Anodized Chassis */}
      <polygon
        points="9.5,2.5 26.5,2.5 33.5,9.5 33.5,26.5 26.5,33.5 9.5,33.5 2.5,26.5 2.5,9.5"
        fill="url(#vf_chassis)"
        stroke="url(#vf_rim)"
        strokeWidth="1.1"
      />

      {/* Inner Precision Milled Bevel */}
      <polygon
        points="10.8,4.8 25.2,4.8 31.2,10.8 31.2,25.2 25.2,31.2 10.8,31.2 4.8,25.2 4.8,10.8"
        stroke="rgba(255,255,255,0.06)"
        strokeWidth="0.9"
      />

      {/* Optical Reticle Registration Ticks */}
      <path
        d="M18 5.4V7.2M18 28.8V30.6M5.4 18H7.2M28.8 18H30.6"
        stroke="rgba(148,163,184,0.42)"
        strokeWidth="1"
        strokeLinecap="round"
      />

      {/* Center Refracted Beam Core */}
      <polygon points="14.2,9.8 21.8,9.8 18,21.5" fill="url(#vf_prism_core)" opacity="0.55" />

      {/* Left Sculpted Wing (Brushed Titanium) */}
      <polygon points="8.6,10.4 13.7,10.4 18,22.4 16.4,26.6" fill="url(#vf_wing_l)" />

      {/* Deep Bevel Under-Cut Shadow */}
      <polygon points="16.4,26.6 18,22.4 19.6,26.6" fill="#064E3B" opacity="0.85" />

      {/* Right Sculpted Wing (Sapphire Emerald Prism) */}
      <polygon points="27.4,10.4 22.3,10.4 16.4,26.6 19.8,26.6" fill="url(#vf_wing_r)" />

      {/* Specular Edge Highlight on Right Blade */}
      <path
        d="M22.3 10.4L19.8 26.6"
        stroke="#A7F3D0"
        strokeOpacity="0.55"
        strokeWidth="0.7"
      />
    </svg>

    <div className="leading-none">
      <div className="flex items-center gap-1.5">
        <span className="text-[14.5px] font-semibold tracking-[-0.025em] text-white">vecframe</span>
        <span className="px-1.5 py-0.5 rounded bg-emerald-500/12 border border-emerald-500/25 text-[9px] font-mono font-semibold tracking-wider text-emerald-400">
          STUDIO
        </span>
      </div>
      <div className="text-[9.5px] text-slate-500 mt-0.5 font-mono tracking-wide hidden sm:block">
        CUDA · AVX2 · VULKAN
      </div>
    </div>
  </div>
);
