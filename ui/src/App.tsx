import React, { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  Activity,
  ArrowDown,
  ArrowUp,
  BarChart3,
  Camera,
  ChevronDown,
  ChevronUp,
  Columns2,
  Copy,
  Download,
  Eye,
  EyeOff,
  FileUp,
  Film,
  GripVertical,
  HelpCircle,
  Image as ImageIcon,
  Layers,
  PanelRightClose,
  PanelRightOpen,
  Pause,
  Play,
  RotateCcw,
  Sliders,
  Sparkles,
  SplitSquareHorizontal,
  Video,
  ZoomIn,
  ZoomOut,
} from "lucide-react";
import { HelpModal } from "./components/HelpModal";
import { Histogram } from "./components/Histogram";
import { Sparkline } from "./components/Sparkline";
import type {
  BackendCapability,
  BackendKey,
  BenchmarkSuiteResult,
  CustomLutInfo,
  FilterStageConfig,
  MaskMode,
  ResolutionKey,
  TelemetryPacket,
  ViewMode,
} from "./types";

const LUT_PRESET_META: Record<string, { label: string; swatch: string }> = {
  identity: { label: "Original", swatch: "linear-gradient(135deg, #334155, #94a3b8)" },
  cinematic_teal_orange: { label: "Teal & Orange", swatch: "linear-gradient(135deg, #0f766e, #f97316)" },
  kodak_2383: { label: "Kodak 2383", swatch: "linear-gradient(135deg, #1e293b, #d97706)" },
  crisp_daylight: { label: "Crisp Daylight", swatch: "linear-gradient(135deg, #0284c7, #bae6fd)" },
  cyberpunk_neon: { label: "Neon Night", swatch: "linear-gradient(135deg, #581c87, #06b6d4)" },
  noir_contrast: { label: "Noir B&W", swatch: "linear-gradient(135deg, #09090b, #e4e4e7)" },
};

const BACKEND_COLORS: Record<string, string> = {
  cpu_naive: "#94A3B8",
  opencv: "#F59E0B",
  cpu_simd: "#38BDF8",
  gpu_cuda: "#22C55E",
  gpu_vulkan: "#2DD4BF",
};

const DEFAULT_STAGES: FilterStageConfig[] = [
  { id: "stage-gaussian", type: "gaussian", enabled: true, params: { radius: 8, sigma: 4.0 } },
  { id: "stage-bilateral", type: "bilateral", enabled: true, params: { radius: 3, sigma_space: 3.5, sigma_color: 24.0 } },
  {
    id: "stage-color",
    type: "color_grade",
    enabled: true,
    params: {
      preset: "cinematic_teal_orange",
      intensity: 0.85,
      exposure: 0.08,
      contrast: 1.06,
      saturation: 1.05,
      temperature: 0.0,
      aces_tonemap: true,
    },
  },
  { id: "stage-enhance", type: "enhance", enabled: true, params: { sharpen: 0.25, vignette: 0.15 } },
];

interface StudioLook {
  id: string;
  label: string;
  desc: string;
  maskMode: MaskMode;
  stages: FilterStageConfig[];
}

const STUDIO_LOOKS: StudioLook[] = [
  {
    id: "podcast",
    label: "Studio Clean",
    desc: "Natural skin + soft backdrop",
    maskMode: "portrait",
    stages: [
      { id: "stage-gaussian", type: "gaussian", enabled: true, params: { radius: 9, sigma: 4.5 } },
      { id: "stage-bilateral", type: "bilateral", enabled: true, params: { radius: 3, sigma_space: 3.5, sigma_color: 22 } },
      {
        id: "stage-color",
        type: "color_grade",
        enabled: true,
        params: { preset: "crisp_daylight", intensity: 0.65, exposure: 0.08, contrast: 1.04, saturation: 1.05, temperature: 0.05, aces_tonemap: false },
      },
      { id: "stage-enhance", type: "enhance", enabled: true, params: { sharpen: 0.3, vignette: 0.12 } },
    ],
  },
  {
    id: "cinema",
    label: "Warm Cinema",
    desc: "Teal & Orange + ACES film",
    maskMode: "portrait",
    stages: [
      { id: "stage-gaussian", type: "gaussian", enabled: true, params: { radius: 11, sigma: 5.5 } },
      { id: "stage-bilateral", type: "bilateral", enabled: true, params: { radius: 3, sigma_space: 3.0, sigma_color: 20 } },
      {
        id: "stage-color",
        type: "color_grade",
        enabled: true,
        params: { preset: "cinematic_teal_orange", intensity: 0.9, exposure: 0.05, contrast: 1.08, saturation: 1.1, temperature: 0.12, aces_tonemap: true },
      },
      { id: "stage-enhance", type: "enhance", enabled: true, params: { sharpen: 0.22, vignette: 0.28 } },
    ],
  },
  {
    id: "tech",
    label: "Crisp Desk",
    desc: "Sharp edges + Kodak print",
    maskMode: "spotlight",
    stages: [
      { id: "stage-gaussian", type: "gaussian", enabled: true, params: { radius: 6, sigma: 3.0 } },
      { id: "stage-bilateral", type: "bilateral", enabled: false, params: { radius: 2, sigma_space: 2.5, sigma_color: 18 } },
      {
        id: "stage-color",
        type: "color_grade",
        enabled: true,
        params: { preset: "kodak_2383", intensity: 0.7, exposure: 0.04, contrast: 1.06, saturation: 1.02, temperature: -0.04, aces_tonemap: true },
      },
      { id: "stage-enhance", type: "enhance", enabled: true, params: { sharpen: 0.55, vignette: 0.1 } },
    ],
  },
  {
    id: "noir",
    label: "Noir Film",
    desc: "Monochrome high contrast",
    maskMode: "portrait",
    stages: [
      { id: "stage-gaussian", type: "gaussian", enabled: true, params: { radius: 10, sigma: 5.0 } },
      { id: "stage-bilateral", type: "bilateral", enabled: true, params: { radius: 4, sigma_space: 4.0, sigma_color: 26 } },
      {
        id: "stage-color",
        type: "color_grade",
        enabled: true,
        params: { preset: "noir_contrast", intensity: 1.0, exposure: -0.05, contrast: 1.18, saturation: 1.0, temperature: 0.0, aces_tonemap: true },
      },
      { id: "stage-enhance", type: "enhance", enabled: true, params: { sharpen: 0.35, vignette: 0.45 } },
    ],
  },
  {
    id: "bypass",
    label: "Raw Off",
    desc: "Bypass all effects",
    maskMode: "portrait",
    stages: DEFAULT_STAGES.map((s) => ({ ...s, enabled: false })),
  },
];

interface SliderRowProps {
  label: string;
  valueText: string;
  value: number;
  min: number;
  max: number;
  step: number;
  defaultVal: number;
  centerDetent?: boolean;
  onChange: (val: number) => void;
}

const SliderRow: React.FC<SliderRowProps> = ({
  label,
  valueText,
  value,
  min,
  max,
  step,
  defaultVal,
  centerDetent,
  onChange,
}) => (
  <div className="space-y-1">
    <div className="flex items-center justify-between text-[11px]">
      <span className="text-slate-300">{label}</span>
      <button
        type="button"
        onClick={() => onChange(defaultVal)}
        title="Click to reset to default"
        className="font-mono tabular-nums text-slate-300 hover:text-emerald-400 transition-colors"
      >
        {valueText}
      </button>
    </div>
    <div className="relative flex items-center">
      {centerDetent && (
        <span className="absolute left-1/2 -translate-x-1/2 w-px h-2 bg-slate-500/70 pointer-events-none" />
      )}
      <input
        type="range"
        min={min}
        max={max}
        step={step}
        value={value}
        onDoubleClick={() => onChange(defaultVal)}
        onChange={(e) => onChange(Number(e.target.value))}
        className="w-full studio-slider relative z-10"
      />
    </div>
  </div>
);

export default function App() {
  const [capabilities, setCapabilities] = useState<BackendCapability[]>([]);
  const [activeBackend, setActiveBackend] = useState<BackendKey>("cpu_simd");
  const [resolution, setResolution] = useState<ResolutionKey>("1080p");
  const [paused, setPaused] = useState(false);
  const [stages, setStages] = useState<FilterStageConfig[]>(DEFAULT_STAGES);
  const [presets, setPresets] = useState<string[]>(Object.keys(LUT_PRESET_META));
  const [customLuts, setCustomLuts] = useState<CustomLutInfo[]>([]);

  const [maskMode, setMaskMode] = useState<MaskMode>("portrait");
  const [maskScale, setMaskScale] = useState(1.0);
  const [showMaskOverlay, setShowMaskOverlay] = useState(false);

  const [viewMode, setViewMode] = useState<ViewMode>("split");
  const [splitPos, setSplitPos] = useState(0.5);
  const [zoom, setZoom] = useState(1);
  const [hudVisible, setHudVisible] = useState(true);
  const [inspectorOpen, setInspectorOpen] = useState(true);
  const [inspectorTab, setInspectorTab] = useState<"color" | "focus" | "pipeline">("color");
  const [drawerOpen, setDrawerOpen] = useState(false);
  const [drawerTab, setDrawerTab] = useState<"scopes" | "benchmark">("scopes");
  const [helpOpen, setHelpOpen] = useState(false);
  const [activeLook, setActiveLook] = useState<string>("cinema");

  const [telemetry, setTelemetry] = useState<TelemetryPacket | null>(null);
  const [fpsHistory, setFpsHistory] = useState<Record<string, number[]>>({});
  const [benchResult, setBenchResult] = useState<BenchmarkSuiteResult | null>(null);
  const [benchRunning, setBenchRunning] = useState(false);
  const [copiedReport, setCopiedReport] = useState(false);

  const [wsConnected, setWsConnected] = useState(false);
  const [webcamActive, setWebcamActive] = useState(false);
  const [sourceLabel, setSourceLabel] = useState("Studio Portrait Scene");
  const [notice, setNotice] = useState<string | null>(null);
  const [dragStageId, setDragStageId] = useState<string | null>(null);
  const [recording, setRecording] = useState(false);
  const [loupe, setLoupe] = useState<{ x: number; y: number; hex: string } | null>(null);

  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const exportCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const lastBeforeBmpRef = useRef<ImageBitmap | null>(null);
  const decodingFrameRef = useRef(false);
  const latestBufferRef = useRef<ArrayBuffer | null>(null);

  const wsRef = useRef<WebSocket | null>(null);
  const webcamWsRef = useRef<WebSocket | null>(null);
  const draggingSplitRef = useRef(false);
  const webcamVideoRef = useRef<HTMLVideoElement | null>(null);
  const mediaInputRef = useRef<HTMLInputElement | null>(null);
  const lutInputRef = useRef<HTMLInputElement | null>(null);
  const recorderRef = useRef<MediaRecorder | null>(null);
  const recordedChunksRef = useRef<Blob[]>([]);

  const viewModeRef = useRef(viewMode);
  const splitPosRef = useRef(splitPos);
  viewModeRef.current = viewMode;
  splitPosRef.current = splitPos;

  const hasCuda = useMemo(() => capabilities.some((c) => c.type === "gpu_cuda" && c.available), [capabilities]);
  const hasVulkan = useMemo(() => capabilities.some((c) => c.type === "gpu_vulkan" && c.available), [capabilities]);
  const hasOpenCV = useMemo(() => capabilities.some((c) => c.type === "opencv" && c.available), [capabilities]);

  useEffect(() => {
    fetch("/api/status")
      .then((r) => r.json())
      .then((data) => {
        setCapabilities(data.capabilities || []);
        if (data.active_backend) setActiveBackend(data.active_backend);
        if (data.resolution) setResolution(data.resolution);
        if (data.presets) setPresets(data.presets);
        if (data.custom_luts) setCustomLuts(data.custom_luts);
        if (data.stages) setStages(data.stages);
        if (data.mask_mode) setMaskMode(data.mask_mode);
        if (data.mask_scale) setMaskScale(data.mask_scale);
        if (data.source_label) setSourceLabel(data.source_label);
      })
      .catch(() => setNotice("Connecting to local processing engine..."));
  }, []);

  const pushConfig = useCallback(
    (
      nextBackend: BackendKey,
      nextRes: ResolutionKey,
      nextPaused: boolean,
      nextStages: FilterStageConfig[],
      nextMaskMode: MaskMode = maskMode,
      nextMaskScale: number = maskScale,
      nextOverlay: boolean = showMaskOverlay
    ) => {
      const payload = {
        backend: nextBackend,
        resolution: nextRes,
        paused: nextPaused,
        mask_mode: nextMaskMode,
        mask_scale: nextMaskScale,
        show_mask_overlay: nextOverlay,
        include_histogram: true,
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
    [maskMode, maskScale, showMaskOverlay]
  );

  // Zero-backpressure WebSocket frame decoder & renderer
  useEffect(() => {
    const proto = window.location.protocol === "https:" ? "wss" : "ws";
    const wsUrl = `${proto}://${window.location.host}/ws/stream`;
    let closed = false;

    const processBuffer = async (buf: ArrayBuffer) => {
      decodingFrameRef.current = true;
      try {
        const view = new DataView(buf);
        const headerLen = view.getUint32(0, true);
        const beforeLen = view.getUint32(4, true);

        const headerBytes = new Uint8Array(buf, 8, headerLen);
        const tel: TelemetryPacket = JSON.parse(new TextDecoder().decode(headerBytes));
        const afterBlob = new Blob([new Uint8Array(buf, 8 + headerLen + beforeLen)], { type: "image/jpeg" });

        let beforeBmp = lastBeforeBmpRef.current;
        let afterBmp: ImageBitmap;

        if (beforeLen > 0) {
          const beforeBlob = new Blob([new Uint8Array(buf, 8 + headerLen, beforeLen)], { type: "image/jpeg" });
          const [newBefore, newAfter] = await Promise.all([
            createImageBitmap(beforeBlob),
            createImageBitmap(afterBlob),
          ]);
          if (lastBeforeBmpRef.current) lastBeforeBmpRef.current.close();
          lastBeforeBmpRef.current = newBefore;
          beforeBmp = newBefore;
          afterBmp = newAfter;
        } else {
          afterBmp = await createImageBitmap(afterBlob);
          if (!beforeBmp) beforeBmp = afterBmp;
        }

        if (!exportCanvasRef.current) {
          exportCanvasRef.current = document.createElement("canvas");
        }
        const exCanvas = exportCanvasRef.current;
        if (exCanvas.width !== afterBmp.width || exCanvas.height !== afterBmp.height) {
          exCanvas.width = afterBmp.width;
          exCanvas.height = afterBmp.height;
        }
        exCanvas.getContext("2d")?.drawImage(afterBmp, 0, 0);

        const canvas = canvasRef.current;
        if (canvas) {
          const mode = viewModeRef.current;
          const targetW = mode === "side_by_side" ? afterBmp.width * 2 : afterBmp.width;
          const targetH = afterBmp.height;
          if (canvas.width !== targetW || canvas.height !== targetH) {
            canvas.width = targetW;
            canvas.height = targetH;
          }
          const ctx = canvas.getContext("2d");
          if (ctx) {
            if (mode === "side_by_side") {
              ctx.drawImage(beforeBmp, 0, 0);
              ctx.drawImage(afterBmp, afterBmp.width, 0);
            } else if (mode === "before") {
              ctx.drawImage(beforeBmp, 0, 0);
            } else if (mode === "after") {
              ctx.drawImage(afterBmp, 0, 0);
            } else {
              const splitX = Math.round(canvas.width * splitPosRef.current);
              ctx.drawImage(afterBmp, 0, 0);
              ctx.save();
              ctx.beginPath();
              ctx.rect(0, 0, splitX, canvas.height);
              ctx.clip();
              ctx.drawImage(beforeBmp, 0, 0);
              ctx.restore();
            }
          }
        }

        if (afterBmp !== lastBeforeBmpRef.current) {
          afterBmp.close();
        }

        setTelemetry(tel);
        setFpsHistory((prev) => {
          const cur = prev[tel.backend] || [];
          return { ...prev, [tel.backend]: [...cur.slice(-39), tel.fps] };
        });
      } finally {
        decodingFrameRef.current = false;
        const queued = latestBufferRef.current;
        if (queued) {
          latestBufferRef.current = null;
          void processBuffer(queued);
        }
      }
    };

    const connect = () => {
      const ws = new WebSocket(wsUrl);
      ws.binaryType = "arraybuffer";
      wsRef.current = ws;

      ws.onopen = () => {
        setWsConnected(true);
        setNotice(null);
      };
      ws.onclose = () => {
        setWsConnected(false);
        if (!closed) setTimeout(connect, 1000);
      };
      ws.onmessage = (ev) => {
        if (!(ev.data instanceof ArrayBuffer)) return;
        if (decodingFrameRef.current) {
          latestBufferRef.current = ev.data;  // Drop older stale frame; render only freshest
          return;
        }
        void processBuffer(ev.data);
      };
    };

    connect();
    return () => {
      closed = true;
      wsRef.current?.close();
      lastBeforeBmpRef.current?.close();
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

  const saveSnapshot = useCallback(() => {
    const srcCanvas = exportCanvasRef.current || canvasRef.current;
    if (!srcCanvas) return;
    srcCanvas.toBlob((blob) => {
      if (!blob) return;
      const url = URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = url;
      a.download = `deskcam-snapshot-${Date.now()}.png`;
      a.click();
      URL.revokeObjectURL(url);
      setNotice("Saved PNG snapshot.");
    }, "image/png");
  }, []);

  const toggleRecording = () => {
    if (recording) {
      recorderRef.current?.stop();
      setRecording(false);
      return;
    }
    const target = exportCanvasRef.current || canvasRef.current;
    if (!target || typeof MediaRecorder === "undefined") {
      setNotice("Browser recording is unavailable.");
      return;
    }
    recordedChunksRef.current = [];
    const stream = target.captureStream(60);
    const rec = new MediaRecorder(stream, { mimeType: "video/webm" });
    rec.ondataavailable = (e) => {
      if (e.data.size > 0) recordedChunksRef.current.push(e.data);
    };
    rec.onstop = () => {
      const blob = new Blob(recordedChunksRef.current, { type: "video/webm" });
      const url = URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = url;
      a.download = `deskcam-clip-${Date.now()}.webm`;
      a.click();
      URL.revokeObjectURL(url);
      setNotice("Exported WebM video clip.");
    };
    recorderRef.current = rec;
    rec.start();
    setRecording(true);
    setNotice("Recording processed video...");
  };

  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      const tag = (e.target as HTMLElement | null)?.tagName;
      if (tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT") return;
      if (e.code === "Space") {
        e.preventDefault();
        togglePaused();
      } else if (e.key === "1") switchBackend("cpu_naive");
      else if (e.key === "2" && hasOpenCV) switchBackend("opencv");
      else if (e.key === "3") switchBackend("cpu_simd");
      else if (e.key === "4") {
        if (hasCuda) switchBackend("gpu_cuda");
        else if (hasVulkan) switchBackend("gpu_vulkan");
      } else if (e.key.toLowerCase() === "b") setViewMode((v) => (v === "split" ? "after" : "split"));
      else if (e.key.toLowerCase() === "h") setHudVisible((v) => !v);
      else if (e.key.toLowerCase() === "s") saveSnapshot();
      else if (e.key === "?") setHelpOpen((v) => !v);
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [hasCuda, hasOpenCV, hasVulkan, saveSnapshot, switchBackend, togglePaused]);

  const updateSplitFromClientX = (clientX: number) => {
    const rect = canvasRef.current?.getBoundingClientRect();
    if (!rect || rect.width <= 0) return;
    setSplitPos(Math.min(0.98, Math.max(0.02, (clientX - rect.left) / rect.width)));
  };

  const handleCanvasHover = (e: React.MouseEvent<HTMLCanvasElement>) => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const rect = canvas.getBoundingClientRect();
    if (rect.width <= 0 || rect.height <= 0) return;
    const x = Math.min(canvas.width - 1, Math.max(0, Math.floor(((e.clientX - rect.left) / rect.width) * canvas.width)));
    const y = Math.min(canvas.height - 1, Math.max(0, Math.floor(((e.clientY - rect.top) / rect.height) * canvas.height)));
    const ctx = canvas.getContext("2d", { willReadFrequently: true });
    if (!ctx) return;
    const px = ctx.getImageData(x, y, 1, 1).data;
    const hex = `#${[px[0], px[1], px[2]].map((c) => c.toString(16).padStart(2, "0")).join("")}`;
    setLoupe({ x, y, hex: hex.toUpperCase() });
  };

  const applyStudioLook = (look: StudioLook) => {
    setActiveLook(look.id);
    setMaskMode(look.maskMode);
    const cloned = look.stages.map((s) => ({ ...s, params: { ...s.params } }));
    setStages(cloned);
    pushConfig(activeBackend, resolution, paused, cloned, look.maskMode, maskScale, showMaskOverlay);
  };

  const updateStage = (id: string, patch: Partial<FilterStageConfig>) => {
    setActiveLook("");
    setStages((prev) => {
      const next = prev.map((s) => (s.id === id ? { ...s, ...patch } : s));
      pushConfig(activeBackend, resolution, paused, next);
      return next;
    });
  };

  const updateStageParam = (id: string, key: string, value: number | string | boolean) => {
    setActiveLook("");
    setStages((prev) => {
      const next = prev.map((s) =>
        s.id === id ? { ...s, params: { ...s.params, [key]: value } } : s
      );
      pushConfig(activeBackend, resolution, paused, next);
      return next;
    });
  };

  const moveStage = (index: number, delta: -1 | 1) => {
    const target = index + delta;
    if (target < 0 || target >= stages.length) return;
    setStages((prev) => {
      const copy = [...prev];
      const [item] = copy.splice(index, 1);
      copy.splice(target, 0, item);
      pushConfig(activeBackend, resolution, paused, copy);
      return copy;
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

  const resetStage = (id: string) => {
    const def = DEFAULT_STAGES.find((s) => s.id === id);
    if (!def) return;
    updateStage(id, { enabled: true, params: { ...def.params } });
  };

  const runFullBenchmark = async () => {
    setDrawerOpen(true);
    setDrawerTab("benchmark");
    setBenchRunning(true);
    try {
      const res = await fetch(`/api/benchmark/run?res=${resolution}`, { method: "POST" });
      setBenchResult(await res.json());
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
      // ignore
    }
    const blob = new Blob([benchResult.markdown], { type: "text/markdown" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = "BENCHMARK_REPORT.md";
    a.click();
    URL.revokeObjectURL(url);
  };

  const handleMediaUpload = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;
    const fd = new FormData();
    fd.append("file", file);
    const res = await fetch("/api/upload", { method: "POST", body: fd });
    const data = await res.json();
    if (data.ok) {
      setWebcamActive(false);
      setSourceLabel(file.name);
      setNotice(`Loaded ${data.mode === "video" ? "video" : "image"}: ${file.name}`);
    }
  };

  const handleCubeUpload = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;
    const fd = new FormData();
    fd.append("file", file);
    const res = await fetch("/api/lut/upload", { method: "POST", body: fd });
    const data = await res.json();
    if (data.ok) {
      setPresets((p) => (p.includes(data.preset) ? p : [...p, data.preset]));
      setCustomLuts((c) => [...c.filter((x) => x.id !== data.preset), { id: data.preset, title: data.title, size: data.size }]);
      updateStageParam("stage-color", "preset", data.preset);
      setNotice(`Loaded .cube LUT: ${data.title} (${data.size}³)`);
    } else {
      setNotice(`LUT error: ${data.error}`);
    }
  };

  const resetToDemo = async () => {
    if (webcamActive) {
      const stream = webcamVideoRef.current?.srcObject as MediaStream | null;
      stream?.getTracks().forEach((t) => t.stop());
      webcamWsRef.current?.close();
      setWebcamActive(false);
    }
    await fetch("/api/reset-pattern", { method: "POST" });
    setSourceLabel("Studio Portrait Scene");
    setNotice(null);
  };

  const toggleWebcam = async () => {
    if (webcamActive) {
      await resetToDemo();
      return;
    }
    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        video: { width: { ideal: 1280 }, height: { ideal: 720 }, frameRate: { ideal: 60 } },
      });
      if (webcamVideoRef.current) {
        webcamVideoRef.current.srcObject = stream;
        await webcamVideoRef.current.play();
      }
      setWebcamActive(true);
      setSourceLabel("Live Webcam");
      setNotice("Live webcam streaming over binary WebSocket.");
    } catch {
      setNotice("No webcam available or permission denied — staying on Studio Portrait Scene.");
    }
  };

  // High-speed binary WebSocket webcam capture loop (no HTTP overhead!)
  useEffect(() => {
    if (!webcamActive) return;
    const proto = window.location.protocol === "https:" ? "wss" : "ws";
    const wws = new WebSocket(`${proto}://${window.location.host}/ws/webcam`);
    wws.binaryType = "arraybuffer";
    webcamWsRef.current = wws;

    const offscreen = document.createElement("canvas");
    let stopped = false;
    let encoding = false;

    const pump = () => {
      if (stopped) return;
      const vid = webcamVideoRef.current;
      if (
        vid &&
        vid.videoWidth > 0 &&
        !encoding &&
        wws.readyState === WebSocket.OPEN &&
        wws.bufferedAmount < 65536
      ) {
        const capW = Math.min(1280, vid.videoWidth);
        const capH = Math.round((capW / vid.videoWidth) * vid.videoHeight);
        if (offscreen.width !== capW || offscreen.height !== capH) {
          offscreen.width = capW;
          offscreen.height = capH;
        }
        const ctx = offscreen.getContext("2d");
        if (ctx) {
          encoding = true;
          ctx.drawImage(vid, 0, 0, capW, capH);
          offscreen.toBlob(
            async (blob) => {
              if (blob && !stopped && wws.readyState === WebSocket.OPEN) {
                wws.send(await blob.arrayBuffer());
              }
              encoding = false;
            },
            "image/jpeg",
            0.78
          );
        }
      }
      requestAnimationFrame(pump);
    };

    const rafId = requestAnimationFrame(pump);
    return () => {
      stopped = true;
      cancelAnimationFrame(rafId);
      wws.close();
      webcamWsRef.current = null;
    };
  }, [webcamActive]);

  const backendButtons: Array<{ key: BackendKey; label: string; available: boolean }> = [
    { key: "cpu_naive", label: "Naive", available: true },
    { key: "opencv", label: "OpenCV", available: hasOpenCV },
    { key: "cpu_simd", label: "AVX2", available: true },
    { key: "gpu_cuda", label: "CUDA", available: hasCuda },
    { key: "gpu_vulkan", label: "Vulkan", available: hasVulkan },
  ];

  const activeCap = capabilities.find((c) => c.type === activeBackend);
  const gaussStage = stages.find((s) => s.type === "gaussian");
  const bilatStage = stages.find((s) => s.type === "bilateral");
  const colorStage = stages.find((s) => s.type === "color_grade");
  const enhStage = stages.find((s) => s.type === "enhance");

  const totalMs = telemetry?.total_ms || 0.001;
  const h2dPct = telemetry ? (telemetry.h2d_ms / totalMs) * 100 : 0;
  const kernPct = telemetry ? (telemetry.kernel_ms / totalMs) * 100 : 100;
  const d2hPct = telemetry ? (telemetry.d2h_ms / totalMs) * 100 : 0;

  return (
    <div className="h-screen w-screen overflow-hidden flex flex-col bg-[#0D0E12] text-[#E5E7EB] select-none">
      <video ref={webcamVideoRef} className="hidden" muted playsInline />
      <input
        ref={mediaInputRef}
        type="file"
        accept="image/*,video/mp4,video/webm,video/quicktime"
        className="hidden"
        onChange={handleMediaUpload}
      />
      <input ref={lutInputRef} type="file" accept=".cube" className="hidden" onChange={handleCubeUpload} />
      <HelpModal open={helpOpen} onClose={() => setHelpOpen(false)} />

      {/* TOP WORKSTATION BAR (44px) */}
      <header className="h-11 shrink-0 px-3 bg-[#14151A] border-b border-[#262832] flex items-center justify-between gap-2">
        <div className="flex items-center gap-3 min-w-0">
          <div className="flex items-center gap-2 text-[13px] font-semibold tracking-tight text-white">
            <span className="w-2 h-2 rounded-full bg-emerald-500" />
            <span>deskcam</span>
            <span className="text-slate-500 font-normal">Studio</span>
          </div>

          <div className="hidden lg:flex items-center gap-2 px-2 py-0.5 rounded bg-[#0D0E12] border border-[#262832] text-[11px] text-slate-400 truncate max-w-[260px]">
            <span className={`w-1.5 h-1.5 rounded-full shrink-0 ${wsConnected ? "bg-emerald-500" : "bg-amber-500"}`} />
            <span className="truncate">{activeCap?.device_name || telemetry?.device_name || "Detecting..."}</span>
          </div>
        </div>

        {/* Engine Switcher */}
        <div className="flex items-center p-0.5 rounded-md bg-[#0D0E12] border border-[#262832]">
          {backendButtons.map((b) => {
            const isActive = activeBackend === b.key;
            return (
              <button
                key={b.key}
                disabled={!b.available}
                onClick={() => switchBackend(b.key)}
                className={`px-2.5 py-1 rounded text-[11px] font-medium transition-colors ${
                  isActive
                    ? "bg-[#23262F] text-white"
                    : b.available
                    ? "text-slate-400 hover:text-slate-200"
                    : "text-slate-600 cursor-not-allowed"
                }`}
              >
                {b.label}
              </button>
            );
          })}
        </div>

        {/* Resolution + Benchmark + Guide */}
        <div className="flex items-center gap-1.5">
          <div className="hidden sm:flex items-center p-0.5 rounded-md bg-[#0D0E12] border border-[#262832]">
            {(["720p", "1080p", "4K"] as ResolutionKey[]).map((r) => (
              <button
                key={r}
                onClick={() => switchResolution(r)}
                className={`px-2 py-1 rounded text-[11px] font-mono transition-colors ${
                  resolution === r ? "bg-[#23262F] text-white" : "text-slate-400 hover:text-slate-200"
                }`}
              >
                {r}
              </button>
            ))}
          </div>

          <button
            onClick={runFullBenchmark}
            disabled={benchRunning}
            className="px-2.5 py-1 rounded-md text-[11px] font-medium bg-[#22252E] hover:bg-[#2C303C] border border-[#343846] text-slate-100 flex items-center gap-1.5 disabled:opacity-50"
          >
            <BarChart3 className="w-3.5 h-3.5 text-emerald-400" />
            <span className="hidden md:inline">{benchRunning ? "Running..." : "Benchmark"}</span>
          </button>

          <button
            onClick={() => setHelpOpen(true)}
            className="p-1.5 rounded-md hover:bg-[#23262F] text-slate-400 hover:text-white"
            title="Shortcuts & Guide (?)"
          >
            <HelpCircle className="w-4 h-4" />
          </button>

          <button
            onClick={() => setInspectorOpen((v) => !v)}
            className="p-1.5 rounded-md hover:bg-[#23262F] text-slate-400 hover:text-white"
            title="Toggle Inspector"
          >
            {inspectorOpen ? <PanelRightClose className="w-4 h-4" /> : <PanelRightOpen className="w-4 h-4" />}
          </button>
        </div>
      </header>

      {/* MAIN WORKSPACE */}
      <div className="flex-1 min-h-0 flex overflow-hidden">
        {/* LEFT/CENTER VIEWPORT */}
        <main className="flex-1 min-w-0 flex flex-col bg-[#0D0E12]">
          {/* Viewport Transport Strip */}
          <div className="h-9 shrink-0 px-3 bg-[#111217] border-b border-[#22242D] flex items-center justify-between gap-2 overflow-x-auto">
            <div className="flex items-center gap-1 shrink-0">
              <button
                onClick={resetToDemo}
                className={`px-2 py-1 rounded text-[11px] font-medium flex items-center gap-1.5 ${
                  !webcamActive && sourceLabel === "Studio Portrait Scene"
                    ? "bg-[#23262F] text-white"
                    : "text-slate-400 hover:text-slate-200"
                }`}
              >
                <ImageIcon className="w-3 h-3" />
                <span>Studio Demo</span>
              </button>
              <button
                onClick={toggleWebcam}
                className={`px-2 py-1 rounded text-[11px] font-medium flex items-center gap-1.5 ${
                  webcamActive
                    ? "bg-emerald-600/20 text-emerald-300 border border-emerald-500/40"
                    : "text-slate-400 hover:text-slate-200"
                }`}
              >
                <Camera className="w-3 h-3" />
                <span>Webcam</span>
              </button>
              <button
                onClick={() => mediaInputRef.current?.click()}
                className="px-2 py-1 rounded text-[11px] font-medium text-slate-400 hover:text-slate-100 flex items-center gap-1.5"
              >
                <FileUp className="w-3 h-3" />
                <span>Open Photo / Video</span>
              </button>
            </div>

            <div className="flex items-center gap-2 shrink-0">
              <div className="flex items-center p-0.5 rounded bg-[#0D0E12] border border-[#262832] text-[11px]">
                {(
                  [
                    ["split", "Split", SplitSquareHorizontal],
                    ["side_by_side", "Side-by-Side", Columns2],
                    ["after", "Graded", Eye],
                    ["before", "Raw", EyeOff],
                  ] as const
                ).map(([m, label, Icon]) => (
                  <button
                    key={m}
                    onClick={() => setViewMode(m)}
                    className={`px-2 py-0.5 rounded flex items-center gap-1 ${
                      viewMode === m ? "bg-[#23262F] text-white" : "text-slate-400 hover:text-slate-200"
                    }`}
                  >
                    <Icon className="w-3 h-3" />
                    <span className="hidden md:inline">{label}</span>
                  </button>
                ))}
              </div>

              <div className="hidden xl:flex items-center gap-1 px-1.5 py-0.5 rounded bg-[#0D0E12] border border-[#262832] text-[11px] font-mono">
                <button onClick={() => setZoom((z) => Math.max(1, Number((z - 0.25).toFixed(2))))} className="text-slate-400 hover:text-white">
                  <ZoomOut className="w-3 h-3" />
                </button>
                <button onClick={() => setZoom(1)} className="px-1 text-slate-300 hover:text-white">
                  {Math.round(zoom * 100)}%
                </button>
                <button onClick={() => setZoom((z) => Math.min(2.5, Number((z + 0.25).toFixed(2))))} className="text-slate-400 hover:text-white">
                  <ZoomIn className="w-3 h-3" />
                </button>
              </div>

              <button
                onClick={saveSnapshot}
                className="px-2 py-1 rounded bg-[#1B1D24] hover:bg-[#242731] border border-[#2E313D] text-[11px] text-slate-200 flex items-center gap-1"
                title="Save PNG Snapshot (S)"
              >
                <Download className="w-3 h-3" />
                <span>Snapshot</span>
              </button>

              <button
                onClick={toggleRecording}
                className={`px-2 py-1 rounded border text-[11px] flex items-center gap-1 ${
                  recording
                    ? "bg-red-500/20 border-red-500/50 text-red-300"
                    : "bg-[#1B1D24] hover:bg-[#242731] border-[#2E313D] text-slate-200"
                }`}
              >
                <Video className="w-3 h-3" />
                <span>{recording ? "Stop" : "Record"}</span>
              </button>
            </div>
          </div>

          {notice && (
            <div className="px-3 py-1 bg-[#171920] border-b border-[#262832] text-[11px] text-slate-300 flex items-center justify-between">
              <span>{notice}</span>
              <button onClick={() => setNotice(null)} className="text-slate-500 hover:text-slate-200">
                Close
              </button>
            </div>
          )}

          {/* VIDEO CANVAS */}
          <div
            onPointerDown={(e) => {
              if (viewMode !== "split") return;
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
              setLoupe(null);
            }}
            className={`flex-1 min-h-0 relative flex items-center justify-center p-3 overflow-auto ${
              viewMode === "split" ? "cursor-ew-resize" : "cursor-crosshair"
            }`}
          >
            <div
              className="relative inline-flex items-center justify-center transition-transform duration-150"
              style={{ transform: `scale(${zoom})`, transformOrigin: "center center" }}
            >
              <canvas
                ref={canvasRef}
                onMouseMove={handleCanvasHover}
                className="max-w-full max-h-[calc(100vh-13rem)] object-contain rounded border border-[#262832] shadow-2xl bg-black"
              />

              {viewMode === "split" && (
                <>
                  <div
                    className="absolute top-0 bottom-0 w-px bg-white/85 shadow-[0_0_6px_rgba(0,0,0,0.85)] pointer-events-none"
                    style={{ left: `${splitPos * 100}%` }}
                  >
                    <div className="absolute top-1/2 -translate-y-1/2 -translate-x-1/2 w-6 h-6 rounded-full bg-[#14151A] border border-white/75 flex items-center justify-center shadow">
                      <SplitSquareHorizontal className="w-3 h-3 text-white" />
                    </div>
                  </div>
                  <span className="absolute top-2.5 left-2.5 px-1.5 py-0.5 rounded bg-black/65 text-[10px] font-mono text-slate-300 pointer-events-none">
                    RAW
                  </span>
                  <span className="absolute top-2.5 right-2.5 px-1.5 py-0.5 rounded bg-black/65 text-[10px] font-mono text-emerald-300 pointer-events-none">
                    GRADED
                  </span>
                </>
              )}
            </div>

            {/* Restrained Telemetry Overlay */}
            {hudVisible && telemetry && (
              <div className="absolute bottom-4 left-4 rounded-md bg-[#14151A]/90 backdrop-blur-md border border-[#2A2D37] px-3 py-1.5 shadow-lg pointer-events-none flex items-center gap-3.5 text-[11px]">
                <div className="flex items-baseline gap-1.5">
                  <span className="font-mono font-semibold tabular-nums text-emerald-400 text-sm">
                    {telemetry.fps.toFixed(0)}
                  </span>
                  <span className="text-slate-400">FPS</span>
                </div>
                <div className="w-px h-4 bg-[#2A2D37]" />
                <div className="font-mono tabular-nums text-slate-200">
                  {telemetry.total_ms.toFixed(2)} ms
                </div>
                <div className="w-px h-4 bg-[#2A2D37] hidden sm:block" />
                <div className="hidden sm:block font-mono tabular-nums text-slate-400">
                  {telemetry.width}×{telemetry.height}
                </div>
                {loupe && (
                  <>
                    <div className="w-px h-4 bg-[#2A2D37] hidden md:block" />
                    <div className="hidden md:flex items-center gap-1.5 font-mono text-[10px] text-slate-300">
                      <span className="w-2.5 h-2.5 rounded-sm border border-white/25" style={{ backgroundColor: loupe.hex }} />
                      <span>{loupe.hex}</span>
                    </div>
                  </>
                )}
              </div>
            )}

            <div className="absolute bottom-4 right-4 flex items-center gap-1 bg-[#14151A]/90 backdrop-blur-md border border-[#2A2D37] rounded-md p-0.5">
              <button
                onClick={togglePaused}
                className="p-1.5 rounded hover:bg-[#23262F] text-slate-200"
                title="Play / Pause (Space)"
              >
                {paused ? <Play className="w-3.5 h-3.5" /> : <Pause className="w-3.5 h-3.5" />}
              </button>
              <button
                onClick={() => setHudVisible((v) => !v)}
                className={`p-1.5 rounded hover:bg-[#23262F] ${hudVisible ? "text-emerald-400" : "text-slate-400"}`}
                title="Toggle Overlay (H)"
              >
                <Activity className="w-3.5 h-3.5" />
              </button>
            </div>
          </div>

          {/* BOTTOM SCOPES & BENCHMARK DRAWER */}
          <div className="shrink-0 bg-[#14151A] border-t border-[#262832]">
            <div className="h-8 px-3 flex items-center justify-between">
              <button
                onClick={() => setDrawerOpen((v) => !v)}
                className="flex items-center gap-2 text-[11px] font-medium text-slate-300 hover:text-white"
              >
                <Activity className="w-3.5 h-3.5 text-emerald-400" />
                <span>Scopes, Hardware Telemetry &amp; Benchmarks</span>
                {drawerOpen ? <ChevronDown className="w-3.5 h-3.5" /> : <ChevronUp className="w-3.5 h-3.5" />}
              </button>

              {drawerOpen && (
                <div className="flex items-center gap-0.5 p-0.5 rounded bg-[#0D0E12] border border-[#262832] text-[11px]">
                  <button
                    onClick={() => setDrawerTab("scopes")}
                    className={`px-2 py-0.5 rounded ${drawerTab === "scopes" ? "bg-[#23262F] text-white" : "text-slate-400"}`}
                  >
                    Scopes &amp; Timing
                  </button>
                  <button
                    onClick={() => setDrawerTab("benchmark")}
                    className={`px-2 py-0.5 rounded ${drawerTab === "benchmark" ? "bg-[#23262F] text-white" : "text-slate-400"}`}
                  >
                    Benchmark Table
                  </button>
                </div>
              )}
            </div>

            {drawerOpen && drawerTab === "scopes" && (
              <div className="p-3 border-t border-[#262832] grid grid-cols-1 lg:grid-cols-3 gap-3 max-h-60 overflow-y-auto">
                <Histogram data={telemetry?.histogram} />

                <div className="rounded-md bg-[#0D0E12] border border-[#262832] p-2.5 flex flex-col justify-between">
                  <div className="flex items-center justify-between text-[11px] mb-1.5">
                    <span className="font-medium text-slate-300">Pipeline Timing</span>
                    <span className="font-mono text-sky-400">
                      {telemetry ? `${telemetry.bandwidth_gbps.toFixed(1)} GB/s` : "—"}
                    </span>
                  </div>
                  <div className="h-2 w-full rounded overflow-hidden bg-[#1D2029] flex mb-2">
                    <div style={{ width: `${h2dPct}%` }} className="bg-sky-400" />
                    <div style={{ width: `${kernPct}%` }} className="bg-emerald-400" />
                    <div style={{ width: `${d2hPct}%` }} className="bg-indigo-400" />
                  </div>
                  <div className="grid grid-cols-3 gap-2 text-[11px] font-mono tabular-nums">
                    <div>
                      <div className="text-slate-500 text-[10px]">Upload</div>
                      <div className="text-sky-300">{telemetry ? `${telemetry.h2d_ms.toFixed(2)} ms` : "—"}</div>
                    </div>
                    <div>
                      <div className="text-slate-500 text-[10px]">Compute</div>
                      <div className="text-emerald-300">{telemetry ? `${telemetry.kernel_ms.toFixed(2)} ms` : "—"}</div>
                    </div>
                    <div>
                      <div className="text-slate-500 text-[10px]">Readback</div>
                      <div className="text-indigo-300">{telemetry ? `${telemetry.d2h_ms.toFixed(2)} ms` : "—"}</div>
                    </div>
                  </div>
                </div>

                <div className="grid grid-cols-2 gap-2">
                  {backendButtons
                    .filter((b) => b.available)
                    .slice(0, 4)
                    .map((b) => (
                      <Sparkline
                        key={b.key}
                        label={b.label}
                        values={fpsHistory[b.key] || []}
                        color={BACKEND_COLORS[b.key] || "#22C55E"}
                      />
                    ))}
                </div>
              </div>
            )}

            {drawerOpen && drawerTab === "benchmark" && (
              <div className="p-3 border-t border-[#262832] space-y-2 max-h-60 overflow-y-auto">
                <div className="flex items-center justify-between text-xs">
                  <span className="text-slate-400">
                    {benchResult
                      ? `${benchResult.results.length} measurements completed`
                      : "Click Benchmark in the top bar to compare all engines."}
                  </span>
                  {benchResult && (
                    <button
                      onClick={exportMarkdownReport}
                      className="px-2.5 py-1 rounded bg-[#1B1D24] hover:bg-[#23262F] border border-[#2E313D] text-[11px] flex items-center gap-1.5 text-emerald-300"
                    >
                      {copiedReport ? <Copy className="w-3 h-3" /> : <Download className="w-3 h-3" />}
                      <span>{copiedReport ? "Copied & Saved" : "Export Markdown"}</span>
                    </button>
                  )}
                </div>

                {benchResult && (
                  <div className="overflow-x-auto rounded border border-[#262832]">
                    <table className="w-full text-left text-[11px] font-mono tabular-nums">
                      <thead className="bg-[#0D0E12] text-slate-400">
                        <tr>
                          <th className="px-2.5 py-1.5">Res</th>
                          <th className="px-2.5 py-1.5">Filter</th>
                          <th className="px-2.5 py-1.5">Engine</th>
                          <th className="px-2.5 py-1.5 text-right">ms/frame</th>
                          <th className="px-2.5 py-1.5 text-right">Kernel ms</th>
                          <th className="px-2.5 py-1.5 text-right">GB/s</th>
                          <th className="px-2.5 py-1.5 text-right">FPS</th>
                          <th className="px-2.5 py-1.5 text-right">Speedup</th>
                        </tr>
                      </thead>
                      <tbody className="divide-y divide-[#1E2029]">
                        {benchResult.results.map((r, i) => (
                          <tr key={i} className="hover:bg-white/[0.02]">
                            <td className="px-2.5 py-1 text-slate-300">{r.resolution}</td>
                            <td className="px-2.5 py-1 text-slate-200">{r.filter}</td>
                            <td className="px-2.5 py-1 font-sans font-medium text-sky-300">{r.backend}</td>
                            <td className="px-2.5 py-1 text-right">{r.ms_per_frame.toFixed(3)}</td>
                            <td className="px-2.5 py-1 text-right">{r.kernel_ms.toFixed(3)}</td>
                            <td className="px-2.5 py-1 text-right text-sky-300">{r.bandwidth_gbps.toFixed(2)}</td>
                            <td className="px-2.5 py-1 text-right text-emerald-400 font-semibold">{r.fps.toFixed(1)}</td>
                            <td className="px-2.5 py-1 text-right text-emerald-300">{r.speedup.toFixed(2)}x</td>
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

        {/* RIGHT INSPECTOR PANEL (344px, Tabbed Workstation Layout) */}
        {inspectorOpen && (
          <aside className="w-[344px] shrink-0 bg-[#14151A] border-l border-[#262832] flex flex-col overflow-hidden">
            {/* Inspector Tabs */}
            <div className="h-9 px-2 border-b border-[#262832] grid grid-cols-3 gap-1 items-center">
              {(
                [
                  ["color", "Color & Looks", Sparkles],
                  ["focus", "Blur & Detail", Sliders],
                  ["pipeline", "Pipeline", Layers],
                ] as const
              ).map(([tab, label, Icon]) => (
                <button
                  key={tab}
                  onClick={() => setInspectorTab(tab)}
                  className={`py-1 rounded text-[11px] font-medium flex items-center justify-center gap-1.5 transition-colors ${
                    inspectorTab === tab
                      ? "bg-[#23262F] text-white"
                      : "text-slate-400 hover:text-slate-200"
                  }`}
                >
                  <Icon className="w-3 h-3" />
                  <span>{label}</span>
                </button>
              ))}
            </div>

            <div className="flex-1 overflow-y-auto divide-y divide-[#22242E]">
              {/* TAB 1: COLOR & LOOKS */}
              {inspectorTab === "color" && (
                <>
                  <section className="p-3.5 space-y-2.5">
                    <div className="flex items-center justify-between">
                      <span className="text-[11px] font-semibold uppercase tracking-wider text-slate-400">
                        One-Click Looks
                      </span>
                      <span className="text-[10px] text-slate-500">Click any preset</span>
                    </div>
                    <div className="grid grid-cols-2 gap-1.5">
                      {STUDIO_LOOKS.map((look) => (
                        <button
                          key={look.id}
                          onClick={() => applyStudioLook(look)}
                          className={`px-2.5 py-2 rounded-md border text-left transition-colors ${
                            activeLook === look.id
                              ? "bg-[#1E232D] border-emerald-500/60 text-white"
                              : "bg-[#181A20] border-[#262832] text-slate-300 hover:border-[#363A47]"
                          }`}
                        >
                          <div className="text-[11px] font-semibold">{look.label}</div>
                          <div className="text-[10px] text-slate-500 truncate">{look.desc}</div>
                        </button>
                      ))}
                    </div>
                  </section>

                  {colorStage && (
                    <>
                      <section className="p-3.5 space-y-2.5">
                        <div className="flex items-center justify-between">
                          <span className="text-[11px] font-semibold uppercase tracking-wider text-slate-400">
                            3D Film LUTs
                          </span>
                          <div className="flex items-center gap-1.5">
                            <button
                              onClick={() => lutInputRef.current?.click()}
                              className="px-2 py-0.5 rounded bg-[#1B1D24] hover:bg-[#242731] border border-[#2E313D] text-[10px] text-slate-200 flex items-center gap-1"
                            >
                              <Film className="w-3 h-3" />
                              <span>Load .cube</span>
                            </button>
                            <button
                              onClick={() => updateStage(colorStage.id, { enabled: !colorStage.enabled })}
                              className={`p-1 rounded ${colorStage.enabled ? "text-emerald-400" : "text-slate-500"}`}
                              title="Toggle Color Grading"
                            >
                              {colorStage.enabled ? <Eye className="w-3.5 h-3.5" /> : <EyeOff className="w-3.5 h-3.5" />}
                            </button>
                          </div>
                        </div>

                        <div className="grid grid-cols-2 gap-1.5">
                          {presets.map((p) => {
                            const custom = customLuts.find((c) => c.id === p);
                            const meta = LUT_PRESET_META[p] || {
                              label: custom?.title || p,
                              swatch: "linear-gradient(135deg, #22c55e, #38bdf8)",
                            };
                            const selected = colorStage.params.preset === p;
                            return (
                              <button
                                key={p}
                                onClick={() => updateStageParam(colorStage.id, "preset", p)}
                                className={`flex items-center gap-2 px-2 py-1.5 rounded-md border text-left ${
                                  selected
                                    ? "bg-[#1E232D] border-emerald-500/60 text-white"
                                    : "bg-[#181A20] border-[#262832] text-slate-300 hover:border-[#363A47]"
                                }`}
                              >
                                <span className="w-3.5 h-3.5 rounded-sm shrink-0 border border-white/20" style={{ background: meta.swatch }} />
                                <span className="text-[11px] truncate">{meta.label}</span>
                              </button>
                            );
                          })}
                        </div>

                        <SliderRow
                          label="LUT Intensity"
                          valueText={`${Math.round(Number(colorStage.params.intensity) * 100)}%`}
                          value={Number(colorStage.params.intensity)}
                          min={0}
                          max={1}
                          step={0.02}
                          defaultVal={0.85}
                          onChange={(v) => updateStageParam(colorStage.id, "intensity", v)}
                        />
                      </section>

                      <section className="p-3.5 space-y-3">
                        <div className="flex items-center justify-between">
                          <span className="text-[11px] font-semibold uppercase tracking-wider text-slate-400">
                            Light &amp; White Balance
                          </span>
                          <button
                            onClick={() => resetStage(colorStage.id)}
                            className="text-[10px] text-slate-500 hover:text-slate-200 flex items-center gap-1"
                          >
                            <RotateCcw className="w-3 h-3" />
                            <span>Reset</span>
                          </button>
                        </div>

                        <SliderRow
                          label="Exposure"
                          valueText={`${Number(colorStage.params.exposure) >= 0 ? "+" : ""}${Number(colorStage.params.exposure).toFixed(2)} EV`}
                          value={Number(colorStage.params.exposure)}
                          min={-1.5}
                          max={1.5}
                          step={0.05}
                          defaultVal={0}
                          centerDetent
                          onChange={(v) => updateStageParam(colorStage.id, "exposure", v)}
                        />
                        <SliderRow
                          label="Contrast"
                          valueText={`${Number(colorStage.params.contrast).toFixed(2)}×`}
                          value={Number(colorStage.params.contrast)}
                          min={0.6}
                          max={1.4}
                          step={0.02}
                          defaultVal={1}
                          onChange={(v) => updateStageParam(colorStage.id, "contrast", v)}
                        />
                        <SliderRow
                          label="Saturation"
                          valueText={`${Math.round(Number(colorStage.params.saturation ?? 1) * 100)}%`}
                          value={Number(colorStage.params.saturation ?? 1)}
                          min={0}
                          max={2}
                          step={0.05}
                          defaultVal={1}
                          centerDetent
                          onChange={(v) => updateStageParam(colorStage.id, "saturation", v)}
                        />
                        <SliderRow
                          label="Warmth (Temperature)"
                          valueText={`${Number(colorStage.params.temperature ?? 0).toFixed(2)}`}
                          value={Number(colorStage.params.temperature ?? 0)}
                          min={-1}
                          max={1}
                          step={0.05}
                          defaultVal={0}
                          centerDetent
                          onChange={(v) => updateStageParam(colorStage.id, "temperature", v)}
                        />

                        <label className="flex items-center justify-between pt-1 cursor-pointer">
                          <span className="text-[11px] text-slate-300">ACES Filmic Tone Mapping</span>
                          <input
                            type="checkbox"
                            checked={Boolean(colorStage.params.aces_tonemap)}
                            onChange={(e) => updateStageParam(colorStage.id, "aces_tonemap", e.target.checked)}
                            className="accent-emerald-500 w-3.5 h-3.5"
                          />
                        </label>
                      </section>
                    </>
                  )}
                </>
              )}

              {/* TAB 2: BLUR & DETAIL */}
              {inspectorTab === "focus" && (
                <>
                  {gaussStage && (
                    <section className="p-3.5 space-y-3">
                      <div className="flex items-center justify-between">
                        <div>
                          <div className="text-xs font-semibold text-slate-100">Background Blur</div>
                          <div className="text-[10px] text-slate-500">Separable 2D Gaussian with mask</div>
                        </div>
                        <button
                          onClick={() => updateStage(gaussStage.id, { enabled: !gaussStage.enabled })}
                          className={`p-1 rounded ${gaussStage.enabled ? "text-emerald-400" : "text-slate-500"}`}
                        >
                          {gaussStage.enabled ? <Eye className="w-4 h-4" /> : <EyeOff className="w-4 h-4" />}
                        </button>
                      </div>

                      <div className="space-y-1.5">
                        <div className="flex items-center justify-between text-[11px]">
                          <span className="text-slate-400">Subject Mask</span>
                          <button
                            onClick={() => {
                              const next = !showMaskOverlay;
                              setShowMaskOverlay(next);
                              pushConfig(activeBackend, resolution, paused, stages, maskMode, maskScale, next);
                            }}
                            className={`text-[10px] px-1.5 py-0.5 rounded border ${
                              showMaskOverlay
                                ? "bg-rose-500/20 border-rose-500/40 text-rose-300"
                                : "bg-[#181A20] border-[#262832] text-slate-400"
                            }`}
                          >
                            {showMaskOverlay ? "Hide Overlay" : "Show Overlay"}
                          </button>
                        </div>
                        <div className="grid grid-cols-4 gap-1">
                          {(
                            [
                              ["portrait", "Portrait"],
                              ["spotlight", "Circle"],
                              ["full_frame", "Full"],
                              ["none", "None"],
                            ] as const
                          ).map(([mode, label]) => (
                            <button
                              key={mode}
                              onClick={() => {
                                setMaskMode(mode);
                                pushConfig(activeBackend, resolution, paused, stages, mode, maskScale, showMaskOverlay);
                              }}
                              className={`py-1 rounded text-[10px] font-medium border ${
                                maskMode === mode
                                  ? "bg-[#23262F] border-emerald-500/50 text-white"
                                  : "bg-[#181A20] border-[#262832] text-slate-400 hover:text-slate-200"
                              }`}
                            >
                              {label}
                            </button>
                          ))}
                        </div>
                      </div>

                      {(maskMode === "portrait" || maskMode === "spotlight") && (
                        <SliderRow
                          label="Cutout Size"
                          valueText={`${Math.round(maskScale * 100)}%`}
                          value={maskScale}
                          min={0.5}
                          max={1.8}
                          step={0.05}
                          defaultVal={1}
                          onChange={(v) => {
                            setMaskScale(v);
                            pushConfig(activeBackend, resolution, paused, stages, maskMode, v, showMaskOverlay);
                          }}
                        />
                      )}

                      <SliderRow
                        label={`Blur Radius (${Number(gaussStage.params.radius) * 2 + 1}×${Number(gaussStage.params.radius) * 2 + 1})`}
                        valueText={`${String(gaussStage.params.radius)} px`}
                        value={Number(gaussStage.params.radius)}
                        min={0}
                        max={15}
                        step={1}
                        defaultVal={8}
                        onChange={(v) => updateStageParam(gaussStage.id, "radius", v)}
                      />

                      <SliderRow
                        label="Blur Softness (Sigma)"
                        valueText={Number(gaussStage.params.sigma).toFixed(1)}
                        value={Number(gaussStage.params.sigma)}
                        min={0.5}
                        max={12}
                        step={0.5}
                        defaultVal={4}
                        onChange={(v) => updateStageParam(gaussStage.id, "sigma", v)}
                      />
                    </section>
                  )}

                  {bilatStage && (
                    <section className="p-3.5 space-y-3">
                      <div className="flex items-center justify-between">
                        <div>
                          <div className="text-xs font-semibold text-slate-100">Skin &amp; Noise Smoothing</div>
                          <div className="text-[10px] text-slate-500">Edge-preserving bilateral filter</div>
                        </div>
                        <button
                          onClick={() => updateStage(bilatStage.id, { enabled: !bilatStage.enabled })}
                          className={`p-1 rounded ${bilatStage.enabled ? "text-emerald-400" : "text-slate-500"}`}
                        >
                          {bilatStage.enabled ? <Eye className="w-4 h-4" /> : <EyeOff className="w-4 h-4" />}
                        </button>
                      </div>

                      <SliderRow
                        label="Smoothing Area"
                        valueText={`${String(bilatStage.params.radius)} px`}
                        value={Number(bilatStage.params.radius)}
                        min={1}
                        max={10}
                        step={1}
                        defaultVal={3}
                        onChange={(v) => updateStageParam(bilatStage.id, "radius", v)}
                      />
                      <SliderRow
                        label="Edge Threshold"
                        valueText={Number(bilatStage.params.sigma_color).toFixed(0)}
                        value={Number(bilatStage.params.sigma_color)}
                        min={5}
                        max={80}
                        step={1}
                        defaultVal={24}
                        onChange={(v) => updateStageParam(bilatStage.id, "sigma_color", v)}
                      />
                    </section>
                  )}

                  {enhStage && (
                    <section className="p-3.5 space-y-3">
                      <div className="flex items-center justify-between">
                        <div>
                          <div className="text-xs font-semibold text-slate-100">Sharpness &amp; Vignette</div>
                          <div className="text-[10px] text-slate-500">3×3 unsharp mask + radial lens falloff</div>
                        </div>
                        <button
                          onClick={() => updateStage(enhStage.id, { enabled: !enhStage.enabled })}
                          className={`p-1 rounded ${enhStage.enabled ? "text-emerald-400" : "text-slate-500"}`}
                        >
                          {enhStage.enabled ? <Eye className="w-4 h-4" /> : <EyeOff className="w-4 h-4" />}
                        </button>
                      </div>

                      <SliderRow
                        label="Detail Sharpen"
                        valueText={`${Math.round(Number(enhStage.params.sharpen ?? 0) * 100)}%`}
                        value={Number(enhStage.params.sharpen ?? 0)}
                        min={0}
                        max={1.5}
                        step={0.05}
                        defaultVal={0.25}
                        onChange={(v) => updateStageParam(enhStage.id, "sharpen", v)}
                      />
                      <SliderRow
                        label="Edge Vignette"
                        valueText={`${Math.round(Number(enhStage.params.vignette ?? 0) * 100)}%`}
                        value={Number(enhStage.params.vignette ?? 0)}
                        min={0}
                        max={1}
                        step={0.05}
                        defaultVal={0.15}
                        onChange={(v) => updateStageParam(enhStage.id, "vignette", v)}
                      />
                    </section>
                  )}
                </>
              )}

              {/* TAB 3: PIPELINE ORDER */}
              {inspectorTab === "pipeline" && (
                <section className="p-3.5 space-y-2.5">
                  <div className="flex items-center justify-between">
                    <span className="text-[11px] text-slate-400">Drag stages to change execution order</span>
                    <button
                      onClick={() => applyStudioLook(STUDIO_LOOKS[1])}
                      className="text-[11px] text-slate-400 hover:text-white flex items-center gap-1"
                    >
                      <RotateCcw className="w-3 h-3" />
                      <span>Reset All</span>
                    </button>
                  </div>

                  <div className="space-y-1.5">
                    {stages.map((st, idx) => (
                      <div
                        key={st.id}
                        draggable
                        onDragStart={() => setDragStageId(st.id)}
                        onDragOver={(e) => e.preventDefault()}
                        onDrop={() => handleStageDrop(st.id)}
                        className={`px-2.5 py-2 rounded-md border flex items-center justify-between gap-2 ${
                          st.enabled
                            ? "bg-[#181A20] border-[#262832] text-slate-100"
                            : "bg-[#121318] border-[#1E2028] text-slate-500"
                        }`}
                      >
                        <div className="flex items-center gap-2 min-w-0">
                          <GripVertical className="w-3.5 h-3.5 text-slate-600 cursor-grab shrink-0" />
                          <span className="text-[11px] font-mono text-slate-500">{idx + 1}.</span>
                          <span className="text-xs font-medium truncate">
                            {st.type === "gaussian"
                              ? "Background Blur"
                              : st.type === "bilateral"
                              ? "Skin & Noise Smoothing"
                              : st.type === "color_grade"
                              ? "Color & 3D LUT"
                              : "Sharpness & Vignette"}
                          </span>
                        </div>
                        <div className="flex items-center gap-1 shrink-0">
                          <button
                            onClick={() => moveStage(idx, -1)}
                            disabled={idx === 0}
                            className="p-1 rounded hover:bg-white/5 disabled:opacity-30"
                          >
                            <ArrowUp className="w-3 h-3" />
                          </button>
                          <button
                            onClick={() => moveStage(idx, 1)}
                            disabled={idx === stages.length - 1}
                            className="p-1 rounded hover:bg-white/5 disabled:opacity-30"
                          >
                            <ArrowDown className="w-3 h-3" />
                          </button>
                          <button
                            onClick={() => updateStage(st.id, { enabled: !st.enabled })}
                            className={`p-1 rounded ${st.enabled ? "text-emerald-400" : "text-slate-500"}`}
                          >
                            {st.enabled ? <Eye className="w-3.5 h-3.5" /> : <EyeOff className="w-3.5 h-3.5" />}
                          </button>
                        </div>
                      </div>
                    ))}
                  </div>
                </section>
              )}
            </div>

            <div className="px-3 py-2 border-t border-[#262832] text-[10px] font-mono text-slate-500 flex items-center justify-between">
              <span>Click value to reset slider</span>
              <span>Space · 1-4 · S · ?</span>
            </div>
          </aside>
        )}
      </div>
    </div>
  );
}
