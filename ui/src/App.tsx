import React, { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  Activity,
  BarChart3,
  Camera,
  ChevronDown,
  ChevronUp,
  Copy,
  Download,
  Eye,
  EyeOff,
  GripVertical,
  Layers,
  PanelRightClose,
  PanelRightOpen,
  Pause,
  Play,
  RotateCcw,
  Sliders,
  SplitSquareHorizontal,
  Upload,
  Zap,
} from "lucide-react";
import { Sparkline } from "./components/Sparkline";
import type {
  BackendCapability,
  BackendKey,
  BenchmarkSuiteResult,
  FilterStageConfig,
  ResolutionKey,
  TelemetryPacket,
} from "./types";

const LUT_PRESET_META: Record<
  string,
  { label: string; gradient: string }
> = {
  identity: {
    label: "Bypass / Identity",
    gradient: "linear-gradient(135deg, #334155 0%, #64748b 50%, #94a3b8 100%)",
  },
  cinematic_teal_orange: {
    label: "Teal & Orange",
    gradient: "linear-gradient(135deg, #0f766e 0%, #06b6d4 45%, #f97316 100%)",
  },
  kodak_2383: {
    label: "Kodak 2383",
    gradient: "linear-gradient(135deg, #1e293b 0%, #b45309 55%, #fde68a 100%)",
  },
  crisp_daylight: {
    label: "Crisp Daylight",
    gradient: "linear-gradient(135deg, #0284c7 0%, #38bdf8 50%, #ecfeff 100%)",
  },
  cyberpunk_neon: {
    label: "Cyberpunk Neon",
    gradient: "linear-gradient(135deg, #3b0764 0%, #ec4899 55%, #22d3ee 100%)",
  },
  noir_contrast: {
    label: "Noir Contrast",
    gradient: "linear-gradient(135deg, #09090b 0%, #52525b 55%, #e4e4e7 100%)",
  },
};

const BACKEND_COLORS: Record<string, string> = {
  cpu_naive: "#64748B",
  opencv: "#F59E0B",
  cpu_simd: "#3B82F6",
  gpu_cuda: "#10B981",
  gpu_vulkan: "#06B6D4",
};

const DEFAULT_STAGES: FilterStageConfig[] = [
  {
    id: "stage-gaussian",
    type: "gaussian",
    enabled: true,
    params: { radius: 8, sigma: 4.0 },
  },
  {
    id: "stage-bilateral",
    type: "bilateral",
    enabled: true,
    params: { radius: 3, sigma_space: 3.5, sigma_color: 24.0 },
  },
  {
    id: "stage-color",
    type: "color_grade",
    enabled: true,
    params: {
      preset: "cinematic_teal_orange",
      intensity: 0.85,
      exposure: 0.08,
      contrast: 1.06,
      aces_tonemap: true,
    },
  },
];

export default function App() {
  const [capabilities, setCapabilities] = useState<BackendCapability[]>([]);
  const [activeBackend, setActiveBackend] = useState<BackendKey>("cpu_simd");
  const [resolution, setResolution] = useState<ResolutionKey>("1080p");
  const [paused, setPaused] = useState(false);
  const [stages, setStages] = useState<FilterStageConfig[]>(DEFAULT_STAGES);
  const [presets, setPresets] = useState<string[]>(Object.keys(LUT_PRESET_META));

  const [splitEnabled, setSplitEnabled] = useState(true);
  const [splitPos, setSplitPos] = useState(0.5);
  const [hudVisible, setHudVisible] = useState(true);
  const [inspectorOpen, setInspectorOpen] = useState(true);
  const [drawerOpen, setDrawerOpen] = useState(false);

  const [telemetry, setTelemetry] = useState<TelemetryPacket | null>(null);
  const [fpsHistory, setFpsHistory] = useState<Record<string, number[]>>({});
  const [benchResult, setBenchResult] = useState<BenchmarkSuiteResult | null>(null);
  const [benchRunning, setBenchRunning] = useState(false);
  const [copiedReport, setCopiedReport] = useState(false);

  const [wsConnected, setWsConnected] = useState(false);
  const [webcamActive, setWebcamActive] = useState(false);
  const [bannerMsg, setBannerMsg] = useState<string | null>(null);
  const [dragStageId, setDragStageId] = useState<string | null>(null);

  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const viewportRef = useRef<HTMLDivElement | null>(null);
  const wsRef = useRef<WebSocket | null>(null);
  const draggingSplitRef = useRef(false);
  const webcamVideoRef = useRef<HTMLVideoElement | null>(null);
  const fileInputRef = useRef<HTMLInputElement | null>(null);

  const splitEnabledRef = useRef(splitEnabled);
  const splitPosRef = useRef(splitPos);
  splitEnabledRef.current = splitEnabled;
  splitPosRef.current = splitPos;

  const hasCuda = useMemo(
    () => capabilities.some((c) => c.type === "gpu_cuda" && c.available),
    [capabilities]
  );
  const hasVulkan = useMemo(
    () => capabilities.some((c) => c.type === "gpu_vulkan" && c.available),
    [capabilities]
  );
  const hasOpenCV = useMemo(
    () => capabilities.some((c) => c.type === "opencv" && c.available),
    [capabilities]
  );

  // Initial status fetch
  useEffect(() => {
    fetch("/api/status")
      .then((r) => r.json())
      .then((data) => {
        setCapabilities(data.capabilities || []);
        if (data.active_backend) setActiveBackend(data.active_backend);
        if (data.resolution) setResolution(data.resolution);
        if (data.presets) setPresets(data.presets);
        if (data.stages) setStages(data.stages);

        const cudaOk = (data.capabilities || []).some(
          (c: BackendCapability) => c.type === "gpu_cuda" && c.available
        );
        if (!cudaOk) {
          const vkOk = (data.capabilities || []).some(
            (c: BackendCapability) => c.type === "gpu_vulkan" && c.available
          );
          setBannerMsg(
            vkOk
              ? "No CUDA GPU detected — running on Vulkan Compute + 4K Synthetic Studio Pattern."
              : "No CUDA/Vulkan GPU detected — running on AVX2 SIMD + 4K Synthetic Studio Pattern."
          );
        }
      })
      .catch(() => {
        setBannerMsg("Waiting for deskcam-accel Python bridge (port 8000)...");
      });
  }, []);

  // Push config updates over WebSocket + HTTP fallback
  const pushConfig = useCallback(
    (nextBackend: BackendKey, nextRes: ResolutionKey, nextPaused: boolean, nextStages: FilterStageConfig[]) => {
      const payload = {
        backend: nextBackend,
        resolution: nextRes,
        paused: nextPaused,
        stages: nextStages,
      };
      if (wsRef.current && wsRef.current.readyState === WebSocket.OPEN) {
        wsRef.current.send(JSON.stringify({ type: "config", payload }));
      } else {
        fetch("/api/config", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(payload),
        }).catch(() => {});
      }
    },
    []
  );

  // WebSocket frame streaming + canvas rendering
  useEffect(() => {
    const proto = window.location.protocol === "https:" ? "wss" : "ws";
    const wsUrl = `${proto}://${window.location.host}/ws/stream`;
    let closed = false;

    const connect = () => {
      const ws = new WebSocket(wsUrl);
      ws.binaryType = "arraybuffer";
      wsRef.current = ws;

      ws.onopen = () => {
        setWsConnected(true);
      };

      ws.onclose = () => {
        setWsConnected(false);
        if (!closed) {
          setTimeout(connect, 1200);
        }
      };

      ws.onmessage = async (ev) => {
        if (!(ev.data instanceof ArrayBuffer)) return;
        const buf = ev.data;
        const view = new DataView(buf);
        const headerLen = view.getUint32(0, true);
        const beforeLen = view.getUint32(4, true);

        const headerBytes = new Uint8Array(buf, 8, headerLen);
        const tel: TelemetryPacket = JSON.parse(new TextDecoder().decode(headerBytes));
        const beforeBlob = new Blob([new Uint8Array(buf, 8 + headerLen, beforeLen)], {
          type: "image/jpeg",
        });
        const afterBlob = new Blob(
          [new Uint8Array(buf, 8 + headerLen + beforeLen)],
          { type: "image/jpeg" }
        );

        const [beforeBmp, afterBmp] = await Promise.all([
          createImageBitmap(beforeBlob),
          createImageBitmap(afterBlob),
        ]);

        const canvas = canvasRef.current;
        if (canvas) {
          if (canvas.width !== afterBmp.width || canvas.height !== afterBmp.height) {
            canvas.width = afterBmp.width;
            canvas.height = afterBmp.height;
          }
          const ctx = canvas.getContext("2d");
          if (ctx) {
            if (splitEnabledRef.current) {
              const splitX = Math.round(canvas.width * splitPosRef.current);
              ctx.drawImage(afterBmp, 0, 0);
              ctx.save();
              ctx.beginPath();
              ctx.rect(0, 0, splitX, canvas.height);
              ctx.clip();
              ctx.drawImage(beforeBmp, 0, 0);
              ctx.restore();
            } else {
              ctx.drawImage(afterBmp, 0, 0);
            }
          }
        }

        beforeBmp.close();
        afterBmp.close();

        setTelemetry(tel);
        setFpsHistory((prev) => {
          const cur = prev[tel.backend] || [];
          const next = [...cur.slice(-39), tel.fps];
          return { ...prev, [tel.backend]: next };
        });
      };
    };

    connect();
    return () => {
      closed = true;
      wsRef.current?.close();
    };
  }, []);

  const switchBackend = useCallback(
    (b: BackendKey) => {
      setActiveBackend(b);
      pushConfig(b, resolution, paused, stages);
    },
    [paused, pushConfig, resolution, stages]
  );

  const switchResolution = useCallback(
    (r: ResolutionKey) => {
      setResolution(r);
      pushConfig(activeBackend, r, paused, stages);
    },
    [activeBackend, paused, pushConfig, stages]
  );

  const togglePaused = useCallback(() => {
    setPaused((p) => {
      const next = !p;
      pushConfig(activeBackend, resolution, next, stages);
      return next;
    });
  }, [activeBackend, pushConfig, resolution, stages]);

  // Keyboard shortcuts: Space (pause/play), 1-4 (backend), B (split), H (HUD)
  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      const tag = (e.target as HTMLElement | null)?.tagName;
      if (tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT") return;
      if (e.code === "Space") {
        e.preventDefault();
        togglePaused();
      } else if (e.key === "1") {
        switchBackend("cpu_naive");
      } else if (e.key === "2" && hasOpenCV) {
        switchBackend("opencv");
      } else if (e.key === "3") {
        switchBackend("cpu_simd");
      } else if (e.key === "4") {
        if (hasCuda) switchBackend("gpu_cuda");
        else if (hasVulkan) switchBackend("gpu_vulkan");
      } else if (e.key.toLowerCase() === "b") {
        setSplitEnabled((v) => !v);
      } else if (e.key.toLowerCase() === "h") {
        setHudVisible((v) => !v);
      }
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [hasCuda, hasOpenCV, hasVulkan, switchBackend, togglePaused]);

  // Split curtain pointer dragging
  const updateSplitFromClientX = (clientX: number) => {
    const rect = viewportRef.current?.getBoundingClientRect();
    if (!rect || rect.width <= 0) return;
    const ratio = Math.min(0.98, Math.max(0.02, (clientX - rect.left) / rect.width));
    setSplitPos(ratio);
  };

  const updateStage = (id: string, patch: Partial<FilterStageConfig>) => {
    setStages((prev) => {
      const next = prev.map((s) => (s.id === id ? { ...s, ...patch } : s));
      pushConfig(activeBackend, resolution, paused, next);
      return next;
    });
  };

  const updateStageParam = (id: string, key: string, value: number | string | boolean) => {
    setStages((prev) => {
      const next = prev.map((s) =>
        s.id === id ? { ...s, params: { ...s.params, [key]: value } } : s
      );
      pushConfig(activeBackend, resolution, paused, next);
      return next;
    });
  };

  const handleStageDrop = (targetId: string) => {
    if (!dragStageId || dragStageId === targetId) return;
    setStages((prev) => {
      const fromIdx = prev.findIndex((s) => s.id === dragStageId);
      const toIdx = prev.findIndex((s) => s.id === targetId);
      if (fromIdx < 0 || toIdx < 0) return prev;
      const copy = [...prev];
      const [moved] = copy.splice(fromIdx, 1);
      copy.splice(toIdx, 0, moved);
      pushConfig(activeBackend, resolution, paused, copy);
      return copy;
    });
    setDragStageId(null);
  };

  const runFullBenchmark = async () => {
    setDrawerOpen(true);
    setBenchRunning(true);
    try {
      const res = await fetch(`/api/benchmark/run?res=${resolution}`, { method: "POST" });
      const data: BenchmarkSuiteResult = await res.json();
      setBenchResult(data);
    } finally {
      setBenchRunning(false);
    }
  };

  const exportMarkdownReport = async () => {
    if (!benchResult?.markdown) return;
    try {
      await navigator.clipboard.writeText(benchResult.markdown);
      setCopiedReport(true);
      setTimeout(() => setCopiedReport(false), 2000);
    } catch {
      // Fallback file download
    }
    const blob = new Blob([benchResult.markdown], { type: "text/markdown" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = "BENCHMARK_REPORT.md";
    a.click();
    URL.revokeObjectURL(url);
  };

  const handleUploadFile = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;
    const fd = new FormData();
    fd.append("file", file);
    await fetch("/api/upload", { method: "POST", body: fd });
    setBannerMsg(`Loaded custom frame: ${file.name}`);
  };

  const toggleWebcam = async () => {
    if (webcamActive) {
      const stream = webcamVideoRef.current?.srcObject as MediaStream | null;
      stream?.getTracks().forEach((t) => t.stop());
      setWebcamActive(false);
      await fetch("/api/reset-pattern", { method: "POST" });
      return;
    }
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ video: true });
      if (webcamVideoRef.current) {
        webcamVideoRef.current.srcObject = stream;
        await webcamVideoRef.current.play();
      }
      setWebcamActive(true);
      setBannerMsg("Live webcam stream active (uploading frames to engine).");
    } catch {
      setBannerMsg("No webcam accessible — staying on 4K Synthetic Studio Pattern.");
    }
  };

  // Push webcam frames periodically when webcam mode is active
  useEffect(() => {
    if (!webcamActive) return;
    const offscreen = document.createElement("canvas");
    const timer = setInterval(() => {
      const vid = webcamVideoRef.current;
      if (!vid || vid.videoWidth === 0) return;
      offscreen.width = vid.videoWidth;
      offscreen.height = vid.videoHeight;
      const ctx = offscreen.getContext("2d");
      if (!ctx) return;
      ctx.drawImage(vid, 0, 0);
      offscreen.toBlob((blob) => {
        if (!blob) return;
        const fd = new FormData();
        fd.append("file", blob, "webcam.jpg");
        fetch("/api/upload", { method: "POST", body: fd }).catch(() => {});
      }, "image/jpeg", 0.85);
    }, 100);
    return () => clearInterval(timer);
  }, [webcamActive]);

  const gpuChoice: { key: BackendKey; label: string; available: boolean } = hasCuda
    ? { key: "gpu_cuda", label: "CUDA", available: true }
    : { key: "gpu_vulkan", label: "Vulkan", available: hasVulkan };

  const backendButtons: Array<{ key: BackendKey; label: string; shortcut: string; available: boolean }> = [
    { key: "cpu_naive", label: "Naive C++", shortcut: "1", available: true },
    { key: "opencv", label: "OpenCV", shortcut: "2", available: hasOpenCV },
    { key: "cpu_simd", label: "AVX2 SIMD", shortcut: "3", available: true },
    { key: gpuChoice.key, label: gpuChoice.label, shortcut: "4", available: gpuChoice.available },
  ];

  const activeCap = capabilities.find((c) => c.type === activeBackend);
  const totalMs = telemetry?.total_ms || 0.001;
  const h2dPct = telemetry ? (telemetry.h2d_ms / totalMs) * 100 : 0;
  const kernPct = telemetry ? (telemetry.kernel_ms / totalMs) * 100 : 100;
  const d2hPct = telemetry ? (telemetry.d2h_ms / totalMs) * 100 : 0;

  return (
    <div className="h-screen w-screen overflow-hidden flex flex-col bg-[#0A0B0E] text-slate-100 select-none">
      <video ref={webcamVideoRef} className="hidden" muted playsInline />
      <input
        ref={fileInputRef}
        type="file"
        accept="image/*"
        className="hidden"
        onChange={handleUploadFile}
      />

      {/* ZONE 1: Top Command Bar (48px) */}
      <header className="h-12 shrink-0 px-3 bg-[#12141A] border-b border-white/[0.07] flex items-center justify-between gap-3">
        <div className="flex items-center gap-3 min-w-0">
          <div className="flex items-center gap-2 font-semibold tracking-tight text-sm">
            <span className="w-6 h-6 rounded-md bg-gradient-to-br from-emerald-400 to-cyan-500 flex items-center justify-center text-[#0A0B0E]">
              <Zap className="w-3.5 h-3.5 stroke-[2.5]" />
            </span>
            <span>deskcam-accel</span>
          </div>

          <div className="hidden md:flex items-center gap-2 px-2.5 py-1 rounded-full bg-[#0A0B0E] border border-white/[0.07] text-[11px] text-slate-300 truncate max-w-[290px]">
            <span
              className={`w-1.5 h-1.5 rounded-full shrink-0 ${
                wsConnected ? "bg-emerald-400 animate-pulse" : "bg-amber-400"
              }`}
            />
            <span className="truncate font-mono">
              {activeCap?.device_name || telemetry?.device_name || "Probing hardware..."}
            </span>
          </div>
        </div>

        {/* Segmented Backend Switcher */}
        <div className="flex items-center gap-1 p-0.5 rounded-lg bg-[#0A0B0E] border border-white/[0.07]">
          {backendButtons.map((b) => {
            const isActive = activeBackend === b.key;
            return (
              <button
                key={b.key}
                disabled={!b.available}
                onClick={() => switchBackend(b.key)}
                title={b.available ? `Switch to ${b.label} (Key ${b.shortcut})` : `${b.label} unavailable`}
                className={`px-2.5 py-1 rounded-md text-xs font-medium transition-all duration-150 flex items-center gap-1.5 ${
                  isActive
                    ? b.key.startsWith("gpu")
                      ? "bg-emerald-500/20 text-emerald-300 border border-emerald-500/40"
                      : "bg-cyan-500/20 text-cyan-300 border border-cyan-500/40"
                    : b.available
                    ? "text-slate-400 hover:text-slate-100 hover:bg-white/[0.04] border border-transparent"
                    : "text-slate-600 cursor-not-allowed border border-transparent"
                }`}
              >
                <span>{b.label}</span>
                <kbd className="hidden lg:inline text-[10px] font-mono text-slate-500">
                  {b.shortcut}
                </kbd>
              </button>
            );
          })}
          {hasCuda && hasVulkan && (
            <button
              onClick={() => switchBackend("gpu_vulkan")}
              className={`px-2 py-1 rounded-md text-xs font-medium transition-all duration-150 ${
                activeBackend === "gpu_vulkan"
                  ? "bg-cyan-500/20 text-cyan-300 border border-cyan-500/40"
                  : "text-slate-400 hover:text-slate-100 border border-transparent"
              }`}
            >
              Vulkan
            </button>
          )}
        </div>

        {/* Resolution + CTA */}
        <div className="flex items-center gap-2">
          <div className="flex items-center p-0.5 rounded-lg bg-[#0A0B0E] border border-white/[0.07]">
            {(["720p", "1080p", "4K"] as ResolutionKey[]).map((r) => (
              <button
                key={r}
                onClick={() => switchResolution(r)}
                className={`px-2 py-1 rounded-md text-[11px] font-mono font-medium transition-all duration-150 ${
                  resolution === r
                    ? "bg-white/10 text-white"
                    : "text-slate-400 hover:text-slate-200"
                }`}
              >
                {r}
              </button>
            ))}
          </div>

          <button
            onClick={runFullBenchmark}
            disabled={benchRunning}
            className="px-3 py-1.5 rounded-lg text-xs font-semibold bg-gradient-to-r from-emerald-500 to-cyan-500 text-[#0A0B0E] hover:brightness-110 transition-all duration-150 flex items-center gap-1.5 disabled:opacity-60"
          >
            <BarChart3 className="w-3.5 h-3.5" />
            <span>{benchRunning ? "Benchmarking..." : "Run Full Benchmark"}</span>
          </button>

          <button
            onClick={() => setInspectorOpen((v) => !v)}
            className="p-1.5 rounded-lg bg-[#0A0B0E] border border-white/[0.07] text-slate-400 hover:text-white transition-colors"
            title="Toggle Inspector Rail"
          >
            {inspectorOpen ? <PanelRightClose className="w-4 h-4" /> : <PanelRightOpen className="w-4 h-4" />}
          </button>
        </div>
      </header>

      {/* Main 2-column Studio Body */}
      <div className="flex-1 min-h-0 flex overflow-hidden">
        {/* ZONE 2: Center Live Viewport */}
        <main className="flex-1 min-w-0 flex flex-col bg-[#0A0B0E] relative">
          {bannerMsg && (
            <div className="px-3 py-1.5 bg-cyan-500/10 border-b border-cyan-500/20 text-[11px] text-cyan-200 flex items-center justify-between">
              <span>{bannerMsg}</span>
              <button
                onClick={() => setBannerMsg(null)}
                className="text-cyan-300/70 hover:text-cyan-100 ml-3"
              >
                Dismiss
              </button>
            </div>
          )}

          <div
            ref={viewportRef}
            onPointerDown={(e) => {
              if (!splitEnabled) return;
              draggingSplitRef.current = true;
              updateSplitFromClientX(e.clientX);
            }}
            onPointerMove={(e) => {
              if (draggingSplitRef.current) updateSplitFromClientX(e.clientX);
            }}
            onPointerUp={() => {
              draggingSplitRef.current = false;
            }}
            onPointerLeave={() => {
              draggingSplitRef.current = false;
            }}
            className="flex-1 min-h-0 relative flex items-center justify-center p-3 overflow-hidden cursor-ew-resize"
          >
            <canvas
              ref={canvasRef}
              className="max-w-full max-h-full object-contain rounded-lg border border-white/[0.07] shadow-2xl bg-black"
            />

            {/* Before/After Split Curtain Handle */}
            {splitEnabled && (
              <>
                <div
                  className="absolute top-3 bottom-3 w-0.5 bg-emerald-400/90 shadow-[0_0_12px_rgba(16,185,129,0.7)] pointer-events-none"
                  style={{ left: `${splitPos * 100}%` }}
                >
                  <div className="absolute top-1/2 -translate-y-1/2 -translate-x-1/2 w-7 h-7 rounded-full bg-[#12141A] border border-emerald-400 flex items-center justify-center shadow-lg">
                    <SplitSquareHorizontal className="w-3.5 h-3.5 text-emerald-400" />
                  </div>
                </div>
                <span className="absolute top-5 left-5 px-2 py-0.5 rounded bg-black/65 backdrop-blur-md border border-white/10 text-[10px] font-mono tracking-wider text-slate-300 pointer-events-none">
                  BEFORE (RAW)
                </span>
                <span className="absolute top-5 right-5 px-2 py-0.5 rounded bg-emerald-950/75 backdrop-blur-md border border-emerald-500/30 text-[10px] font-mono tracking-wider text-emerald-300 pointer-events-none">
                  AFTER ({telemetry?.backend_name || activeBackend})
                </span>
              </>
            )}

            {/* Floating Telemetry HUD */}
            {hudVisible && telemetry && (
              <div className="absolute bottom-6 left-6 w-72 rounded-xl bg-[#12141A]/90 backdrop-blur-md border border-white/[0.09] p-3 shadow-2xl pointer-events-none">
                <div className="flex items-baseline justify-between mb-2">
                  <div>
                    <div className="text-[10px] uppercase tracking-wider text-slate-400 font-medium">
                      Realtime Throughput
                    </div>
                    <div className="text-2xl font-mono font-bold tabular-nums text-emerald-400">
                      {telemetry.fps.toFixed(1)}{" "}
                      <span className="text-xs font-normal text-slate-400">FPS</span>
                    </div>
                  </div>
                  <div className="text-right">
                    <div className="text-[10px] uppercase tracking-wider text-slate-400 font-medium">
                      Frame Time
                    </div>
                    <div className="text-lg font-mono font-semibold tabular-nums text-slate-100">
                      {telemetry.total_ms.toFixed(2)}{" "}
                      <span className="text-xs font-normal text-slate-400">ms</span>
                    </div>
                  </div>
                </div>

                {/* H2D / Kernel / D2H Breakdown Bar */}
                <div className="h-2 w-full rounded-full overflow-hidden bg-black/50 flex mb-1.5">
                  <div style={{ width: `${h2dPct}%` }} className="bg-cyan-400" title="H2D" />
                  <div style={{ width: `${kernPct}%` }} className="bg-emerald-400" title="Compute" />
                  <div style={{ width: `${d2hPct}%` }} className="bg-indigo-400" title="D2H" />
                </div>
                <div className="flex items-center justify-between text-[10px] font-mono tabular-nums text-slate-400">
                  <span className="text-cyan-300">H2D {telemetry.h2d_ms.toFixed(2)}ms</span>
                  <span className="text-emerald-300">Kern {telemetry.kernel_ms.toFixed(2)}ms</span>
                  <span className="text-indigo-300">D2H {telemetry.d2h_ms.toFixed(2)}ms</span>
                </div>

                <div className="mt-2 pt-2 border-t border-white/[0.07] flex items-center justify-between text-[11px] font-mono tabular-nums">
                  <span className="text-slate-400">Eff. Bandwidth</span>
                  <span className="text-cyan-300 font-semibold">
                    {telemetry.bandwidth_gbps.toFixed(2)} GB/s
                  </span>
                </div>
              </div>
            )}

            {/* Floating Viewport Controls */}
            <div className="absolute bottom-6 right-6 flex items-center gap-1.5 bg-[#12141A]/90 backdrop-blur-md border border-white/[0.09] rounded-lg p-1">
              <button
                onClick={togglePaused}
                className="p-1.5 rounded hover:bg-white/10 text-slate-200"
                title="Play / Pause (Space)"
              >
                {paused ? <Play className="w-3.5 h-3.5" /> : <Pause className="w-3.5 h-3.5" />}
              </button>
              <button
                onClick={() => setSplitEnabled((v) => !v)}
                className={`p-1.5 rounded hover:bg-white/10 ${
                  splitEnabled ? "text-emerald-400" : "text-slate-400"
                }`}
                title="Toggle Before/After Split (B)"
              >
                <SplitSquareHorizontal className="w-3.5 h-3.5" />
              </button>
              <button
                onClick={() => setHudVisible((v) => !v)}
                className={`p-1.5 rounded hover:bg-white/10 ${
                  hudVisible ? "text-cyan-400" : "text-slate-400"
                }`}
                title="Toggle Telemetry HUD (H)"
              >
                <Activity className="w-3.5 h-3.5" />
              </button>
              <div className="w-px h-4 bg-white/10 mx-0.5" />
              <button
                onClick={toggleWebcam}
                className={`p-1.5 rounded hover:bg-white/10 ${
                  webcamActive ? "text-emerald-400" : "text-slate-300"
                }`}
                title="Toggle Live Webcam"
              >
                <Camera className="w-3.5 h-3.5" />
              </button>
              <button
                onClick={() => fileInputRef.current?.click()}
                className="p-1.5 rounded hover:bg-white/10 text-slate-300"
                title="Upload Image Frame"
              >
                <Upload className="w-3.5 h-3.5" />
              </button>
              <button
                onClick={() => fetch("/api/reset-pattern", { method: "POST" })}
                className="p-1.5 rounded hover:bg-white/10 text-slate-300"
                title="Reset 4K Synthetic Pattern"
              >
                <RotateCcw className="w-3.5 h-3.5" />
              </button>
            </div>
          </div>

          {/* Bottom Expandable Benchmark Drawer */}
          <div className="shrink-0 bg-[#12141A] border-t border-white/[0.07]">
            <button
              onClick={() => setDrawerOpen((v) => !v)}
              className="w-full h-9 px-4 flex items-center justify-between text-xs font-medium text-slate-300 hover:bg-white/[0.03] transition-colors"
            >
              <div className="flex items-center gap-2">
                <BarChart3 className="w-3.5 h-3.5 text-emerald-400" />
                <span>Live Profiler &amp; Benchmark Comparison Drawer</span>
              </div>
              {drawerOpen ? <ChevronDown className="w-4 h-4" /> : <ChevronUp className="w-4 h-4" />}
            </button>

            {drawerOpen && (
              <div className="p-3 border-t border-white/[0.07] space-y-3 max-h-72 overflow-y-auto">
                {/* Live Sparklines */}
                <div className="grid grid-cols-2 lg:grid-cols-4 gap-2">
                  {backendButtons.map((b) => (
                    <Sparkline
                      key={b.key}
                      label={b.label}
                      values={fpsHistory[b.key] || []}
                      color={BACKEND_COLORS[b.key] || "#10B981"}
                    />
                  ))}
                </div>

                {/* Comparison Table + Export */}
                <div className="flex items-center justify-between">
                  <span className="text-xs text-slate-400">
                    {benchResult
                      ? `Benchmark completed (${benchResult.results.length} measurements)`
                      : "Click 'Run Full Benchmark' to measure ms/frame, GB/s, FPS, and Speedup."}
                  </span>
                  {benchResult && (
                    <button
                      onClick={exportMarkdownReport}
                      className="px-2.5 py-1 rounded-md bg-white/[0.06] hover:bg-white/[0.12] border border-white/[0.08] text-xs font-medium flex items-center gap-1.5 text-emerald-300"
                    >
                      {copiedReport ? <Copy className="w-3.5 h-3.5" /> : <Download className="w-3.5 h-3.5" />}
                      <span>{copiedReport ? "Copied + Downloaded!" : "Export Markdown Report"}</span>
                    </button>
                  )}
                </div>

                {benchResult && (
                  <div className="overflow-x-auto rounded-lg border border-white/[0.07]">
                    <table className="w-full text-left text-xs font-mono tabular-nums">
                      <thead className="bg-[#0A0B0E] text-slate-400">
                        <tr>
                          <th className="px-3 py-2">Res</th>
                          <th className="px-3 py-2">Filter</th>
                          <th className="px-3 py-2">Backend</th>
                          <th className="px-3 py-2 text-right">ms/frame</th>
                          <th className="px-3 py-2 text-right">Kernel ms</th>
                          <th className="px-3 py-2 text-right">GB/s</th>
                          <th className="px-3 py-2 text-right">FPS</th>
                          <th className="px-3 py-2 text-right">Speedup</th>
                        </tr>
                      </thead>
                      <tbody className="divide-y divide-white/[0.05]">
                        {benchResult.results.map((r, i) => (
                          <tr key={i} className="hover:bg-white/[0.02]">
                            <td className="px-3 py-1.5 text-slate-300">{r.resolution}</td>
                            <td className="px-3 py-1.5 text-slate-200">{r.filter}</td>
                            <td className="px-3 py-1.5 font-sans font-medium text-cyan-300">{r.backend}</td>
                            <td className="px-3 py-1.5 text-right">{r.ms_per_frame.toFixed(3)}</td>
                            <td className="px-3 py-1.5 text-right">{r.kernel_ms.toFixed(3)}</td>
                            <td className="px-3 py-1.5 text-right text-cyan-300">{r.bandwidth_gbps.toFixed(2)}</td>
                            <td className="px-3 py-1.5 text-right text-emerald-400 font-semibold">{r.fps.toFixed(1)}</td>
                            <td className="px-3 py-1.5 text-right text-emerald-300">{r.speedup.toFixed(2)}x</td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                )}
              </div>
            )}
          </div>
        </main>

        {/* ZONE 3: Right Inspector Rail (30% width, collapsible) */}
        {inspectorOpen && (
          <aside className="w-[340px] xl:w-[380px] shrink-0 bg-[#12141A] border-l border-white/[0.07] flex flex-col overflow-hidden">
            <div className="h-10 px-4 border-b border-white/[0.07] flex items-center justify-between">
              <div className="flex items-center gap-2 text-xs font-semibold uppercase tracking-wider text-slate-300">
                <Layers className="w-3.5 h-3.5 text-emerald-400" />
                <span>Filter Pipeline Stack</span>
              </div>
              <span className="text-[11px] text-slate-500">Drag to reorder</span>
            </div>

            <div className="flex-1 overflow-y-auto p-3 space-y-3">
              {stages.map((st) => (
                <div
                  key={st.id}
                  draggable
                  onDragStart={() => setDragStageId(st.id)}
                  onDragOver={(e) => e.preventDefault()}
                  onDrop={() => handleStageDrop(st.id)}
                  className={`rounded-xl bg-[#0A0B0E] border transition-all duration-150 p-3 space-y-3 ${
                    st.enabled
                      ? "border-white/[0.09]"
                      : "border-white/[0.04] opacity-60"
                  }`}
                >
                  <div className="flex items-center justify-between">
                    <div className="flex items-center gap-2">
                      <GripVertical className="w-4 h-4 text-slate-500 cursor-grab" />
                      <Sliders className="w-3.5 h-3.5 text-cyan-400" />
                      <span className="text-xs font-semibold text-slate-100">
                        {st.type === "gaussian"
                          ? "Separable Gaussian Blur"
                          : st.type === "bilateral"
                          ? "Edge-Aware Bilateral"
                          : "3D LUT Color Grading"}
                      </span>
                    </div>
                    <button
                      onClick={() => updateStage(st.id, { enabled: !st.enabled })}
                      className={`p-1 rounded-md transition-colors ${
                        st.enabled
                          ? "bg-emerald-500/20 text-emerald-300"
                          : "bg-white/5 text-slate-500"
                      }`}
                    >
                      {st.enabled ? <Eye className="w-3.5 h-3.5" /> : <EyeOff className="w-3.5 h-3.5" />}
                    </button>
                  </div>

                  {st.type === "gaussian" && (
                    <div className="space-y-2.5">
                      <div>
                        <div className="flex justify-between text-[11px] mb-1">
                          <span className="text-slate-400">Blur Radius (Kernel {Number(st.params.radius) * 2 + 1}×{Number(st.params.radius) * 2 + 1})</span>
                          <span className="font-mono tabular-nums text-emerald-300">{String(st.params.radius)} px</span>
                        </div>
                        <input
                          type="range"
                          min={0}
                          max={15}
                          step={1}
                          value={Number(st.params.radius)}
                          onChange={(e) => updateStageParam(st.id, "radius", Number(e.target.value))}
                          className="w-full studio-slider"
                        />
                      </div>
                      <div>
                        <div className="flex justify-between text-[11px] mb-1">
                          <span className="text-slate-400">Gaussian Sigma</span>
                          <span className="font-mono tabular-nums text-cyan-300">{Number(st.params.sigma).toFixed(1)}</span>
                        </div>
                        <input
                          type="range"
                          min={0.5}
                          max={12}
                          step={0.5}
                          value={Number(st.params.sigma)}
                          onChange={(e) => updateStageParam(st.id, "sigma", Number(e.target.value))}
                          className="w-full studio-slider"
                        />
                      </div>
                    </div>
                  )}

                  {st.type === "bilateral" && (
                    <div className="space-y-2.5">
                      <div>
                        <div className="flex justify-between text-[11px] mb-1">
                          <span className="text-slate-400">Spatial Radius</span>
                          <span className="font-mono tabular-nums text-emerald-300">{String(st.params.radius)} px</span>
                        </div>
                        <input
                          type="range"
                          min={1}
                          max={10}
                          step={1}
                          value={Number(st.params.radius)}
                          onChange={(e) => updateStageParam(st.id, "radius", Number(e.target.value))}
                          className="w-full studio-slider"
                        />
                      </div>
                      <div>
                        <div className="flex justify-between text-[11px] mb-1">
                          <span className="text-slate-400">Edge Sigma (Color)</span>
                          <span className="font-mono tabular-nums text-cyan-300">{Number(st.params.sigma_color).toFixed(0)}</span>
                        </div>
                        <input
                          type="range"
                          min={5}
                          max={80}
                          step={1}
                          value={Number(st.params.sigma_color)}
                          onChange={(e) => updateStageParam(st.id, "sigma_color", Number(e.target.value))}
                          className="w-full studio-slider"
                        />
                      </div>
                    </div>
                  )}

                  {st.type === "color_grade" && (
                    <div className="space-y-3">
                      {/* Visual LUT Thumbnail Chips */}
                      <div>
                        <div className="text-[11px] text-slate-400 mb-1.5">3D LUT Preset (.cube)</div>
                        <div className="grid grid-cols-2 gap-1.5">
                          {presets.map((p) => {
                            const meta = LUT_PRESET_META[p] || {
                              label: p,
                              gradient: "linear-gradient(135deg, #10b981, #06b6d4)",
                            };
                            const selected = st.params.preset === p;
                            return (
                              <button
                                key={p}
                                onClick={() => updateStageParam(st.id, "preset", p)}
                                className={`flex items-center gap-2 p-1.5 rounded-lg border text-left transition-all duration-150 ${
                                  selected
                                    ? "bg-emerald-500/15 border-emerald-500/50 text-emerald-200"
                                    : "bg-[#12141A] border-white/[0.07] text-slate-300 hover:border-white/20"
                                }`}
                              >
                                <span
                                  className="w-5 h-5 rounded shrink-0 border border-white/20"
                                  style={{ background: meta.gradient }}
                                />
                                <span className="text-[11px] font-medium truncate">{meta.label}</span>
                              </button>
                            );
                          })}
                        </div>
                      </div>

                      <div>
                        <div className="flex justify-between text-[11px] mb-1">
                          <span className="text-slate-400">LUT Intensity</span>
                          <span className="font-mono tabular-nums text-emerald-300">
                            {Math.round(Number(st.params.intensity) * 100)}%
                          </span>
                        </div>
                        <input
                          type="range"
                          min={0}
                          max={1}
                          step={0.02}
                          value={Number(st.params.intensity)}
                          onChange={(e) => updateStageParam(st.id, "intensity", Number(e.target.value))}
                          className="w-full studio-slider"
                        />
                      </div>

                      <div className="grid grid-cols-2 gap-2">
                        <div>
                          <div className="flex justify-between text-[11px] mb-1">
                            <span className="text-slate-400">Exposure</span>
                            <span className="font-mono tabular-nums text-cyan-300">
                              {Number(st.params.exposure).toFixed(2)} EV
                            </span>
                          </div>
                          <input
                            type="range"
                            min={-1.5}
                            max={1.5}
                            step={0.05}
                            value={Number(st.params.exposure)}
                            onChange={(e) => updateStageParam(st.id, "exposure", Number(e.target.value))}
                            className="w-full studio-slider"
                          />
                        </div>
                        <div>
                          <div className="flex justify-between text-[11px] mb-1">
                            <span className="text-slate-400">Contrast</span>
                            <span className="font-mono tabular-nums text-cyan-300">
                              {Number(st.params.contrast).toFixed(2)}x
                            </span>
                          </div>
                          <input
                            type="range"
                            min={0.6}
                            max={1.4}
                            step={0.02}
                            value={Number(st.params.contrast)}
                            onChange={(e) => updateStageParam(st.id, "contrast", Number(e.target.value))}
                            className="w-full studio-slider"
                          />
                        </div>
                      </div>

                      <label className="flex items-center justify-between pt-1 cursor-pointer">
                        <span className="text-[11px] text-slate-300">ACES Filmic Tone Mapping</span>
                        <input
                          type="checkbox"
                          checked={Boolean(st.params.aces_tonemap)}
                          onChange={(e) =>
                            updateStageParam(st.id, "aces_tonemap", e.target.checked)
                          }
                          className="accent-emerald-500 w-3.5 h-3.5"
                        />
                      </label>
                    </div>
                  )}
                </div>
              ))}
            </div>

            <div className="px-4 py-2.5 border-t border-white/[0.07] text-[10px] font-mono text-slate-500 flex items-center justify-between">
              <span>Space: Play/Pause · 1-4: Backend</span>
              <span>B: Split · H: HUD</span>
            </div>
          </aside>
        )}
      </div>
    </div>
  );
}
