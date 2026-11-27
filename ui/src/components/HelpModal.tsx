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
    ["1 – 5", "Switch engine live (Naive, OpenCV, AVX2, CUDA, Vulkan)"],
    ["B", "Toggle Before / After split curtain"],
    ["G", "Toggle Rule-of-Thirds framing guides"],
    ["H", "Show or hide telemetry overlay"],
    ["S", "Save current graded frame as PNG snapshot"],
    ["?", "Open or close this quick guide"],
  ];

  return (
    <div className="fixed inset-0 z-50 bg-black/75 backdrop-blur-sm flex items-center justify-center p-4">
      <div className="w-full max-w-lg rounded-lg bg-[#14151A] border border-[#2A2D37] shadow-2xl overflow-hidden">
        <div className="px-4 py-3 border-b border-[#262832] flex items-center justify-between">
          <h2 className="text-xs font-semibold uppercase tracking-wider text-slate-200">
            Studio Guide &amp; Shortcuts
          </h2>
          <button onClick={onClose} className="p-1 rounded hover:bg-[#23262F] text-slate-400 hover:text-white">
            <X className="w-4 h-4" />
          </button>
        </div>

        <div className="p-4 space-y-4 text-xs text-slate-300 leading-relaxed">
          <div className="space-y-1.5">
            <div className="font-semibold text-white">Workflow</div>
            <p className="text-slate-400">
              Choose a source (<strong className="text-slate-200">Studio Demo</strong>,{" "}
              <strong className="text-slate-200">Webcam</strong>, or{" "}
              <strong className="text-slate-200">Open Photo / Video</strong>), apply a 1-click look or load any{" "}
              <code className="font-mono text-slate-200">.cube</code> 3D LUT, and switch compute engines live with{" "}
              <code className="font-mono text-slate-200">1–5</code>. Click any slider readout (or double-click a fader)
              to reset it to default.
            </p>
          </div>

          <div>
            <div className="font-semibold text-white mb-2">Keyboard Shortcuts</div>
            <div className="divide-y divide-[#22242E] rounded-md border border-[#262832] bg-[#0D0E12]">
              {shortcuts.map(([key, desc]) => (
                <div key={key} className="px-3 py-2 flex items-center justify-between gap-4">
                  <span className="text-slate-300">{desc}</span>
                  <kbd className="px-2 py-0.5 rounded bg-[#1B1D24] border border-[#2E313D] font-mono text-[11px] text-slate-200 shrink-0">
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
