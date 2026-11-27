import React from "react";
import { X } from "lucide-react";

interface HelpModalProps {
  open: boolean;
  onClose: () => void;
}

export const HelpModal: React.FC<HelpModalProps> = ({ open, onClose }) => {
  if (!open) return null;

  const shortcuts = [
    ["Space", "Play or pause video stream"],
    ["1 – 4", "Switch engine live (Naive C++, OpenCV, AVX2 SIMD, CUDA/Vulkan)"],
    ["B", "Toggle Before / After split curtain"],
    ["H", "Show or hide corner telemetry overlay"],
    ["S", "Save current processed frame as PNG snapshot"],
    ["?", "Open or close this quick guide"],
  ];

  return (
    <div className="fixed inset-0 z-50 bg-black/70 backdrop-blur-sm flex items-center justify-center p-4">
      <div className="w-full max-w-lg rounded-xl bg-[#13151B] border border-white/10 shadow-2xl overflow-hidden">
        <div className="px-5 py-3.5 border-b border-white/[0.07] flex items-center justify-between">
          <h2 className="text-sm font-semibold text-slate-100">Quick Guide &amp; Keyboard Shortcuts</h2>
          <button onClick={onClose} className="p-1 rounded hover:bg-white/10 text-slate-400 hover:text-white">
            <X className="w-4 h-4" />
          </button>
        </div>

        <div className="p-5 space-y-4 text-xs text-slate-300 leading-relaxed">
          <div className="space-y-1.5">
            <div className="font-semibold text-slate-100">How to use the Studio</div>
            <p className="text-slate-400">
              Pick a source (Demo Scene, Live Webcam, or upload any Photo / MP4 Video), choose a 1-click Look
              at the top of the right panel, or fine-tune each filter stage. Drag stages to change processing order.
            </p>
            <p className="text-slate-400">
              You can upload your own <code className="text-slate-200 font-mono">.cube</code> 3D LUT file, inspect
              exact RGB values by hovering on the image, or record a <code className="text-slate-200 font-mono">.webm</code> clip.
            </p>
          </div>

          <div>
            <div className="font-semibold text-slate-100 mb-2">Keyboard Shortcuts</div>
            <div className="divide-y divide-white/[0.06] rounded-lg border border-white/[0.07] bg-[#0B0C10]">
              {shortcuts.map(([key, desc]) => (
                <div key={key} className="px-3 py-2 flex items-center justify-between gap-4">
                  <span className="text-slate-300">{desc}</span>
                  <kbd className="px-2 py-0.5 rounded bg-[#191C24] border border-white/10 font-mono text-[11px] text-slate-200 shrink-0">
                    {key}
                  </kbd>
                </div>
              ))}
            </div>
          </div>
        </div>
      </div>
    </div>
  );
};
