import React, { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  Activity,
  ArrowDown,
  ArrowRight,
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
  Grid3x3,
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
import { BrandLogo } from "./components/BrandLogo";
import { HelpModal } from "./components/HelpModal";
import { Histogram } from "./components/Histogram";
import { Sparkline } from "./components/Sparkline";
import type {
  BackendCapability,
  BackendKey,
  BenchmarkSuiteResult,
  CustomLutInfo,
  DemoSceneKey,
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
  accent: string;
  maskMode: MaskMode;
  stages: FilterStageConfig[];
}

const STUDIO_LOOKS: StudioLook[] = [
  {
    id: "podcast",
    label: "Studio Clean",
    desc: "Natural skin + soft bokeh",
    accent: "#38BDF8",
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
    accent: "#10B981",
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
    desc: "Sharp optics + Kodak 2383",
    accent: "#F59E0B",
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
    accent: "#CBD5E1",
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
    desc: "Bypass all stages",
    accent: "#64748B",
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
}) => {
  const pct = Math.min(100, Math.max(0, ((value - min) / (max - min)) * 100));
  const trackStyle: React.CSSProperties = centerDetent
    ? (() => {
        const lo = Math.min(50, pct);
        const hi = Math.max(50, pct);
        return {
          background: `linear-gradient(to right, #262934 0%, #262934 ${lo}%, #10b981 ${lo}%, #10b981 ${hi}%, #262934 ${hi}%, #262934 100%)`,
        };
      })()
    : {
        background: `linear-gradient(to right, #10b981 0%, #10b981 ${pct}%, #262934 ${pct}%, #262934 100%)`,
      };

  return (
    <div className="space-y-1.5">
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
          <span className="absolute left-1/2 -translate-x-1/2 w-0.5 h-2.5 bg-slate-500/70 pointer-events-none rounded-full" />
        )}
        <input
          type="range"
          min={min}
          max={max}
          step={step}
          value={value}
          style={trackStyle}
          onDoubleClick={() => onChange(defaultVal)}
          onChange={(e) => onChange(Number(e.target.value))}
          className="w-full studio-slider relative z-10"
        />
      </div>
    </div>
  );
};

export default function App() {
  const [capabilities, setCapabilities] = useState<BackendCapability[]>([]);
  const [activeBackend, setActiveBackend] = useState<BackendKey>("cpu_simd");
  const [resolution, setResolution] = useState<ResolutionKey>("1080p");
  const [paused, setPaused] = useState(false);
  const [stages, setStages] = useState<FilterStageConfig[]>(DEFAULT_STAGES);
  const [presets, setPresets] = useState<string[]>(Object.keys(LUT_PRESET_META));
  const [customLuts, setCustomLuts] = useState<CustomLutInfo[]>([]);

  const [demoScene, setDemoScene] = useState<DemoSceneKey>("portrait");
  const [maskMode, setMaskMode] = useState<MaskMode>("portrait");
  const [maskScale, setMaskScale] = useState(1.0);
  const [showMaskOverlay, setShowMaskOverlay] = useState(false);

  const [viewMode, setViewMode] = useState<ViewMode>("split");
  const [splitPos, setSplitPos] = useState(0.5);
  const [zoom, setZoom] = useState(1);
  const [guidesVisible, setGuidesVisible] = useState(false);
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
  const [sourceMode, setSourceMode] = useState<"synthetic" | "webcam" | "image" | "video">("synthetic");
  const [webcamActive, setWebcamActive] = useState(false);
  const [cameras, setCameras] = useState<MediaDeviceInfo[]>([]);
  const [selectedCamId, setSelectedCamId] = useState<string>("");
  const [sourceLabel, setSourceLabel] = useState("Studio Lens");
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
        if (data.demo_scene) setDemoScene(data.demo_scene);
        if (data.source_mode) setSourceMode(data.source_mode);
        if (data.source_label) setSourceLabel(data.source_label);
      })
      .catch(() => setNotice("Connecting to local engine..."));
  }, []);

  const pushConfig = useCallback(
    (
      nextBackend: BackendKey,
      nextRes: ResolutionKey,
      nextPaused: boolean,
      nextStages: FilterStageConfig[],
      nextMaskMode: MaskMode = maskMode,
      nextMaskScale: number = maskScale,
      nextOverlay: boolean = showMaskOverlay,
      nextScene: DemoSceneKey = demoScene
    ) => {
      const payload = {
        backend: nextBackend,
        resolution: nextRes,
        paused: nextPaused,
        mask_mode: nextMaskMode,
        mask_scale: nextMaskScale,
        show_mask_overlay: nextOverlay,
        include_histogram: true,
        demo_scene: nextScene,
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
    [demoScene, maskMode, maskScale, showMaskOverlay]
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
          latestBufferRef.current = ev.data;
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
      a.download = `vecframe-snapshot-${Date.now()}.png`;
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
      a.download = `vecframe-clip-${Date.now()}.webm`;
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
      else if (e.key === "4" && hasCuda) switchBackend("gpu_cuda");
      else if (e.key === "5" && hasVulkan) switchBackend("gpu_vulkan");
      else if (e.key.toLowerCase() === "b") setViewMode((v) => (v === "split" ? "after" : "split"));
      else if (e.key.toLowerCase() === "g") setGuidesVisible((v) => !v);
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
    pushConfig(activeBackend, resolution, paused, cloned, look.maskMode, maskScale, showMaskOverlay, demoScene);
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
      const next = prev.map((s) => (s.id === id ? { ...s, params: { ...s.params, [key]: value } } : s));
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

  const runFullBenchmark = async (targetRes: string = resolution) => {
    setDrawerOpen(true);
    setDrawerTab("benchmark");
    setBenchRunning(true);
    try {
      const res = await fetch(`/api/benchmark/run?res=${encodeURIComponent(targetRes)}`, { method: "POST" });
      if (!res.ok) {
        const err = await res.json().catch(() => ({}));
        setNotice(`Benchmark failed: ${err.detail || err.error || res.statusText}`);
        return;
      }
      setBenchResult(await res.json());
    } catch {
      setNotice("Benchmark request failed — ensure local backend is running.");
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
    e.target.value = "";
    if (!file) return;
    try {
      const fd = new FormData();
      fd.append("file", file);
      const res = await fetch("/api/upload", { method: "POST", body: fd });
      const data = await res.json();
      if (res.ok && data.ok) {
        if (webcamActive) {
          const stream = webcamVideoRef.current?.srcObject as MediaStream | null;
          stream?.getTracks().forEach((t) => t.stop());
          webcamWsRef.current?.close();
          setWebcamActive(false);
        }
        setSourceMode(data.mode === "video" ? "video" : "image");
        setSourceLabel(file.name);
        setNotice(`Loaded ${data.mode === "video" ? "video loop" : "image"}: ${file.name}`);
      } else {
        setNotice(`Media load failed: ${data.error || res.statusText}`);
      }
    } catch {
      setNotice("Failed to upload media file.");
    }
  };

  const handleCubeUpload = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    e.target.value = "";
    if (!file) return;
    try {
      const fd = new FormData();
      fd.append("file", file);
      const res = await fetch("/api/lut/upload", { method: "POST", body: fd });
      const data = await res.json();
      if (res.ok && data.ok) {
        setPresets((p) => (p.includes(data.preset) ? p : [...p, data.preset]));
        setCustomLuts((c) => [...c.filter((x) => x.id !== data.preset), { id: data.preset, title: data.title, size: data.size }]);
        updateStageParam("stage-color", "preset", data.preset);
        setNotice(`Loaded .cube LUT: ${data.title} (${data.size}³)`);
      } else {
        setNotice(`LUT error: ${data.error || res.statusText}`);
      }
    } catch {
      setNotice("Failed to upload .cube LUT.");
    }
  };

  const selectDemoScene = useCallback(async (scene: DemoSceneKey) => {
    if (webcamActive) {
      const stream = webcamVideoRef.current?.srcObject as MediaStream | null;
      stream?.getTracks().forEach((t) => t.stop());
      webcamWsRef.current?.close();
      setWebcamActive(false);
    }
    setDemoScene(scene);
    setSourceMode("synthetic");
    try {
      const res = await fetch(`/api/reset-pattern?scene=${scene}`, { method: "POST" });
      const data = await res.json();
      setSourceLabel(data.source_label || "Studio Lens");
      setNotice(null);
    } catch {
      setNotice("Unable to switch scene — check connection.");
    }
  }, [webcamActive]);

  const startWebcamStream = async (deviceId?: string) => {
    if (!navigator.mediaDevices?.getUserMedia) {
      setWebcamActive(false);
      setNotice("Webcam requires HTTPS or localhost — staying on demo scene.");
      return;
    }
    try {
      const existing = webcamVideoRef.current?.srcObject as MediaStream | null;
      existing?.getTracks().forEach((t) => t.stop());

      const constraints: MediaStreamConstraints = {
        video: deviceId
          ? { deviceId: { exact: deviceId }, width: { ideal: 1280 }, height: { ideal: 720 }, frameRate: { ideal: 60 } }
          : { width: { ideal: 1280 }, height: { ideal: 720 }, frameRate: { ideal: 60 } },
      };
      const stream = await navigator.mediaDevices.getUserMedia(constraints);
      const track = stream.getVideoTracks()[0];
      if (track) {
        track.onended = () => {
          setWebcamActive(false);
          setSourceMode("synthetic");
          setNotice("Camera stream ended — returned to demo scene.");
          void fetch(`/api/reset-pattern?scene=${demoScene}`, { method: "POST" });
        };
      }
      if (webcamVideoRef.current) {
        webcamVideoRef.current.srcObject = stream;
        await webcamVideoRef.current.play();
      }
      const devs = await navigator.mediaDevices.enumerateDevices();
      const vids = devs.filter((d) => d.kind === "videoinput");
      setCameras(vids);
      const trackId = track?.getSettings().deviceId || deviceId || "";
      setSelectedCamId(trackId);
      setWebcamActive(true);
      setSourceMode("webcam");
      setSourceLabel("Live Webcam");
      setNotice(null);
    } catch {
      setWebcamActive(false);
      setNotice("No webcam accessible or permission denied — staying on demo scene.");
    }
  };

  const toggleWebcam = async () => {
    if (webcamActive) {
      await selectDemoScene(demoScene);
      return;
    }
    await startWebcamStream(selectedCamId || undefined);
  };

  useEffect(() => {
    if (!webcamActive) return;
    const proto = window.location.protocol === "https:" ? "wss" : "ws";
    const wws = new WebSocket(`${proto}://${window.location.host}/ws/webcam`);
    wws.binaryType = "arraybuffer";
    webcamWsRef.current = wws;

    const offscreen = document.createElement("canvas");
    let stopped = false;
    let encoding = false;

    const captureAndSend = () => {
      const vid = webcamVideoRef.current;
      if (
        stopped ||
        !vid ||
        vid.readyState < 2 ||
        vid.videoWidth === 0 ||
        encoding ||
        wws.readyState !== WebSocket.OPEN ||
        wws.bufferedAmount > 65536
      ) {
        return;
      }
      const capW = Math.min(960, vid.videoWidth);
      const capH = Math.round((capW / vid.videoWidth) * vid.videoHeight);
      if (offscreen.width !== capW || offscreen.height !== capH) {
        offscreen.width = capW;
        offscreen.height = capH;
      }
      const ctx = offscreen.getContext("2d");
      if (!ctx) return;
      encoding = true;
      ctx.drawImage(vid, 0, 0, capW, capH);
      offscreen.toBlob(
        (blob) => {
          if (blob && !stopped && wws.readyState === WebSocket.OPEN) {
            wws.send(blob);
          }
          encoding = false;
        },
        "image/jpeg",
        0.74
      );
    };

    const vid = webcamVideoRef.current as (HTMLVideoElement & {
      requestVideoFrameCallback?: (cb: () => void) => number;
    }) | null;

    let rafId = 0;
    const loop = () => {
      if (stopped) return;
      captureAndSend();
      if (vid && typeof vid.requestVideoFrameCallback === "function") {
        vid.requestVideoFrameCallback(loop);
      } else {
        rafId = requestAnimationFrame(loop);
      }
    };
    loop();

    return () => {
      stopped = true;
      if (rafId) cancelAnimationFrame(rafId);
      wws.close();
      webcamWsRef.current = null;
    };
  }, [webcamActive]);

  const backendButtons: Array<{ key: BackendKey; label: string; keyHint: string; available: boolean }> = [
    { key: "cpu_naive", label: "Naive", keyHint: "1", available: true },
    { key: "opencv", label: "OpenCV", keyHint: "2", available: hasOpenCV },
    { key: "cpu_simd", label: "AVX2", keyHint: "3", available: true },
    { key: "gpu_cuda", label: "CUDA", keyHint: "4", available: hasCuda },
    { key: "gpu_vulkan", label: "Vulkan", keyHint: "5", available: hasVulkan },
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

  const stageShortName = (t: FilterStageConfig["type"]) =>
    t === "gaussian" ? "Blur" : t === "bilateral" ? "Smooth" : t === "color_grade" ? "3D LUT" : "Enhance";

  return (
    <div className="h-screen w-screen overflow-hidden flex flex-col bg-[#090A0D] text-[#E5E7EB] select-none">
      <video
        ref={webcamVideoRef}
        className="fixed -left-[9999px] top-0 w-px h-px opacity-0 pointer-events-none"
        muted
        playsInline
        autoPlay
      />
      <input
        ref={mediaInputRef}
        type="file"
        accept="image/*,video/mp4,video/webm,video/quicktime"
        className="hidden"
        onChange={handleMediaUpload}
      />
      <input ref={lutInputRef} type="file" accept=".cube" className="hidden" onChange={handleCubeUpload} />
      <HelpModal open={helpOpen} onClose={() => setHelpOpen(false)} />

      {/* TOP WORKSTATION BAR (48px) */}
      <header className="h-12 shrink-0 px-3.5 bg-[#121318] border-b border-[#22252F] flex items-center justify-between gap-2">
        <div className="flex items-center gap-3.5 min-w-0">
          <BrandLogo />
          <div className="hidden xl:flex items-center gap-2 px-2.5 py-1 rounded-md bg-[#0B0C10] border border-[#22252F] text-[11px] text-slate-400 truncate max-w-[240px]">
            <span className={`w-1.5 h-1.5 rounded-full shrink-0 ${wsConnected ? "bg-emerald-500" : "bg-amber-500"}`} />
            <span className="truncate">{activeCap?.device_name || telemetry?.device_name || "Probing..."}</span>
          </div>
        </div>

        {/* Engine Switcher */}
        <div className="flex items-center p-0.5 rounded-md bg-[#0B0C10] border border-[#22252F]">
          {backendButtons.map((b) => {
            const isActive = activeBackend === b.key;
            return (
              <button
                key={b.key}
                disabled={!b.available}
                onClick={() => switchBackend(b.key)}
                title={`${b.label} (Key ${b.keyHint})`}
                className={`px-2.5 py-1 rounded text-[11px] font-medium transition-colors ${
                  isActive
                    ? "bg-[#232732] text-white shadow-sm"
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

        {/* Resolution + Export + Benchmark */}
        <div className="flex items-center gap-1.5 shrink-0">
          <div className="flex items-center p-0.5 rounded-md bg-[#0B0C10] border border-[#22252F]">
            {(["720p", "1080p", "4K"] as ResolutionKey[]).map((r) => (
              <button
                key={r}
                onClick={() => switchResolution(r)}
                className={`px-2 py-1 rounded text-[11px] font-mono transition-colors ${
                  resolution === r ? "bg-[#232732] text-white" : "text-slate-400 hover:text-slate-200"
                }`}
              >
                {r}
              </button>
            ))}
          </div>

          <button
            onClick={saveSnapshot}
            className="px-2 py-1 rounded-md text-[11px] font-medium bg-[#1A1C23] hover:bg-[#232732] border border-[#2B2F3B] text-slate-200 flex items-center gap-1"
            title="Save PNG Snapshot (S)"
          >
            <Download className="w-3.5 h-3.5" />
            <span className="hidden lg:inline">Snapshot</span>
          </button>

          <button
            onClick={toggleRecording}
            className={`px-2 py-1 rounded-md border text-[11px] font-medium flex items-center gap-1 ${
              recording
                ? "bg-red-500/20 border-red-500/50 text-red-300"
                : "bg-[#1A1C23] hover:bg-[#232732] border-[#2B2F3B] text-slate-200"
            }`}
            title="Record .webm clip"
          >
            <Video className="w-3.5 h-3.5" />
            <span className="hidden lg:inline">{recording ? "Stop" : "Record"}</span>
          </button>

          <button
            onClick={() => runFullBenchmark(resolution)}
            disabled={benchRunning}
            className="px-2.5 py-1 rounded-md text-[11px] font-medium bg-emerald-600 hover:bg-emerald-500 text-white flex items-center gap-1.5 disabled:opacity-50"
          >
            <BarChart3 className="w-3.5 h-3.5" />
            <span className="hidden md:inline">{benchRunning ? "Running..." : "Benchmark"}</span>
          </button>

          <button
            onClick={() => setHelpOpen(true)}
            className="p-1.5 rounded-md hover:bg-[#232732] text-slate-400 hover:text-white"
            title="Shortcuts & Guide (?)"
          >
            <HelpCircle className="w-4 h-4" />
          </button>

          <button
            onClick={() => setInspectorOpen((v) => !v)}
            className="p-1.5 rounded-md hover:bg-[#232732] text-slate-400 hover:text-white"
            title="Toggle Inspector"
          >
            {inspectorOpen ? <PanelRightClose className="w-4 h-4" /> : <PanelRightOpen className="w-4 h-4" />}
          </button>
        </div>
      </header>

      {/* WORKSPACE BODY */}
      <div className="flex-1 min-h-0 flex overflow-hidden">
        {/* CENTER THEATER STAGE */}
        <main className="flex-1 min-w-0 flex flex-col bg-[radial-gradient(ellipse_at_center,_#141720_0%,_#090A0D_78%)]">
          {/* Single-Row Theater Transport & View Strip */}
          <div className="min-h-10 shrink-0 py-1 px-3 bg-[#0E0F14]/90 border-b border-[#1E202A] flex flex-wrap items-center justify-between gap-1.5">
            <div className="flex flex-wrap items-center gap-1">
              <div className="flex items-center p-0.5 rounded bg-[#14161D] border border-[#242732] text-[11px]">
                {(
                  [
                    ["portrait", "Lens"],
                    ["loft", "Loft"],
                    ["calibration", "Chart"],
                  ] as const
                ).map(([sKey, sLabel]) => (
                  <button
                    key={sKey}
                    onClick={() => selectDemoScene(sKey)}
                    className={`px-2 py-0.5 rounded flex items-center gap-1 transition-colors ${
                      sourceMode === "synthetic" && demoScene === sKey
                        ? "bg-[#242834] text-white"
                        : "text-slate-400 hover:text-slate-200"
                    }`}
                  >
                    <ImageIcon className="w-3 h-3" />
                    <span>{sLabel}</span>
                  </button>
                ))}
              </div>

              <button
                onClick={toggleWebcam}
                className={`px-2 py-1 rounded text-[11px] font-medium flex items-center gap-1 border transition-colors ${
                  webcamActive
                    ? "bg-emerald-600/20 border-emerald-500/40 text-emerald-300"
                    : "bg-[#14161D] border-[#242732] text-slate-300 hover:border-[#363A47]"
                }`}
              >
                <Camera className="w-3 h-3" />
                <span>{webcamActive ? "Stop" : "Webcam"}</span>
              </button>

              {webcamActive && cameras.length > 1 && (
                <select
                  value={selectedCamId}
                  onChange={(e) => startWebcamStream(e.target.value)}
                  className="bg-[#14161D] border border-[#242732] rounded px-1.5 py-0.5 text-[11px] text-slate-200 max-w-[120px]"
                >
                  {cameras.map((c, idx) => (
                    <option key={c.deviceId} value={c.deviceId}>
                      {c.label || `Camera ${idx + 1}`}
                    </option>
                  ))}
                </select>
              )}

              <button
                onClick={() => mediaInputRef.current?.click()}
                className="px-2 py-1 rounded text-[11px] font-medium bg-[#14161D] border border-[#242732] text-slate-300 hover:border-[#363A47] flex items-center gap-1"
              >
                <FileUp className="w-3 h-3" />
                <span>Media</span>
              </button>

              {(sourceMode === "image" || sourceMode === "video") && (
                <button
                  onClick={() => selectDemoScene(demoScene)}
                  title={`Active: ${sourceLabel} — click to return to demo scene`}
                  className="px-2 py-1 rounded text-[11px] bg-[#191C24] border border-emerald-500/35 text-emerald-300 hover:bg-[#232732] flex items-center gap-1 max-w-[140px]"
                >
                  <span className="truncate">{sourceLabel}</span>
                  <span className="text-slate-400 hover:text-white">×</span>
                </button>
              )}
            </div>

            <div className="flex items-center gap-1.5">
              <div className="flex items-center p-0.5 rounded bg-[#14161D] border border-[#242732] text-[11px]">
                {(
                  [
                    ["split", "Split", SplitSquareHorizontal],
                    ["side_by_side", "Compare", Columns2],
                    ["after", "Graded", Eye],
                    ["before", "Raw", EyeOff],
                  ] as const
                ).map(([m, label, Icon]) => (
                  <button
                    key={m}
                    onClick={() => setViewMode(m)}
                    className={`px-2 py-0.5 rounded flex items-center gap-1 transition-colors ${
                      viewMode === m ? "bg-[#242834] text-white" : "text-slate-400 hover:text-slate-200"
                    }`}
                  >
                    <Icon className="w-3 h-3" />
                    <span className="hidden sm:inline">{label}</span>
                  </button>
                ))}
              </div>

              <button
                onClick={() => setGuidesVisible((v) => !v)}
                className={`p-1 rounded border text-[11px] ${
                  guidesVisible
                    ? "bg-[#242834] border-emerald-500/40 text-emerald-300"
                    : "bg-[#14161D] border-[#242732] text-slate-400 hover:text-slate-200"
                }`}
                title="Framing Guides (G)"
              >
                <Grid3x3 className="w-3.5 h-3.5" />
              </button>

              <div className="flex items-center gap-1 px-1.5 py-0.5 rounded bg-[#14161D] border border-[#242732] text-[11px] font-mono">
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
            </div>
          </div>

          {notice && (
            <div className="px-3 py-1 bg-[#161922] border-b border-[#242732] text-[11px] text-slate-300 flex items-center justify-between">
              <span>{notice}</span>
              <button onClick={() => setNotice(null)} className="text-slate-500 hover:text-slate-200">
                Close
              </button>
            </div>
          )}

          {/* FULL-THEATER VIEWPORT CANVAS */}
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
            className={`flex-1 min-h-0 relative flex items-center justify-center p-3 overflow-hidden ${
              viewMode === "split" ? "cursor-ew-resize" : "cursor-crosshair"
            }`}
          >
            <div
              className="relative w-full h-full flex items-center justify-center transition-transform duration-150"
              style={{ transform: `scale(${zoom})`, transformOrigin: "center center" }}
            >
              <div className="relative flex items-center justify-center max-w-full max-h-full">
                <canvas
                  ref={canvasRef}
                  onMouseMove={handleCanvasHover}
                  className="max-w-full max-h-[calc(100vh-12.5rem)] w-auto h-auto object-contain rounded-md border border-white/[0.09] shadow-[0_24px_70px_rgba(0,0,0,0.75)] bg-black"
                />

                {guidesVisible && (
                  <div className="absolute inset-0 pointer-events-none">
                    <div className="absolute left-1/3 top-0 bottom-0 w-px bg-white/15" />
                    <div className="absolute left-2/3 top-0 bottom-0 w-px bg-white/15" />
                    <div className="absolute top-1/3 left-0 right-0 h-px bg-white/15" />
                    <div className="absolute top-2/3 left-0 right-0 h-px bg-white/15" />
                    <div className="absolute left-1/2 top-1/2 -translate-x-1/2 -translate-y-1/2 w-5 h-5 border border-white/25 rounded-full" />
                  </div>
                )}

                {viewMode === "split" && (
                  <>
                    <div
                      className="absolute top-0 bottom-0 w-px bg-white/90 shadow-[0_0_8px_rgba(0,0,0,0.9)] pointer-events-none"
                      style={{ left: `${splitPos * 100}%` }}
                    >
                      <div className="absolute top-1/2 -translate-y-1/2 -translate-x-1/2 w-6 h-6 rounded-full bg-[#121318] border border-white/85 flex items-center justify-center shadow-lg">
                        <SplitSquareHorizontal className="w-3 h-3 text-white" />
                      </div>
                    </div>
                    <span className="absolute top-2.5 left-2.5 px-1.5 py-0.5 rounded bg-black/70 border border-white/10 text-[10px] font-mono text-slate-300 pointer-events-none">
                      RAW
                    </span>
                    <span className="absolute top-2.5 right-2.5 px-1.5 py-0.5 rounded bg-black/70 border border-emerald-500/30 text-[10px] font-mono text-emerald-300 pointer-events-none">
                      GRADED
                    </span>
                  </>
                )}
              </div>
            </div>
          </div>

          {/* LIVE PIPELINE NODE BAR & TRANSPORT FOOTER */}
          <div className="shrink-0 px-3 py-1.5 bg-[#0E0F14] border-t border-[#1E202A] flex flex-wrap items-center justify-between gap-2">
            {/* Left: Telemetry Readout + Loupe */}
            <div className="flex items-center gap-3 text-[11px]">
              <button
                onClick={togglePaused}
                className="p-1 rounded bg-[#161820] hover:bg-[#222632] border border-[#262934] text-slate-200"
                title="Play / Pause (Space)"
              >
                {paused ? <Play className="w-3 h-3" /> : <Pause className="w-3 h-3" />}
              </button>

              {hudVisible && telemetry && (
                <div className="flex items-center gap-2.5 font-mono tabular-nums">
                  <span className="text-emerald-400 font-semibold">{telemetry.fps.toFixed(0)} FPS</span>
                  <span className="text-slate-600">·</span>
                  <span className="text-slate-200">{telemetry.total_ms.toFixed(2)} ms</span>
                  <span className="text-slate-600 hidden sm:inline">·</span>
                  <span className="text-slate-400 hidden sm:inline">{telemetry.width}×{telemetry.height}</span>
                  {telemetry.webcam_fps && telemetry.webcam_fps > 0 ? (
                    <>
                      <span className="text-slate-600">·</span>
                      <span className="text-sky-300">Cam {telemetry.webcam_fps.toFixed(0)} Hz</span>
                    </>
                  ) : null}
                  {loupe && (
                    <span className="hidden md:inline-flex items-center gap-1.5 pl-2 border-l border-[#262934] text-[10px] text-slate-300">
                      <span className="w-2.5 h-2.5 rounded-sm border border-white/25" style={{ backgroundColor: loupe.hex }} />
                      <span>{loupe.hex}</span>
                    </span>
                  )}
                </div>
              )}
            </div>

            {/* Right: Interactive Pipeline Node Flow */}
            <div className="hidden md:flex items-center gap-1 text-[10px]">
              {stages.map((st, i) => (
                <React.Fragment key={st.id}>
                  <button
                    onClick={() => updateStage(st.id, { enabled: !st.enabled })}
                    title="Click to toggle stage"
                    className={`px-2 py-0.5 rounded border font-medium transition-colors ${
                      st.enabled
                        ? "bg-[#191C24] border-emerald-500/35 text-slate-100 hover:border-emerald-400/60"
                        : "bg-[#111217] border-[#22242D] text-slate-500 line-through"
                    }`}
                  >
                    {i + 1}. {stageShortName(st.type)}
                  </button>
                  {i < stages.length - 1 && <ArrowRight className="w-2.5 h-2.5 text-slate-600" />}
                </React.Fragment>
              ))}
              <button
                onClick={() => setHudVisible((v) => !v)}
                className={`ml-1.5 p-1 rounded border ${
                  hudVisible ? "border-[#2A2E3B] text-emerald-400" : "border-[#22242D] text-slate-500"
                }`}
                title="Toggle Telemetry (H)"
              >
                <Activity className="w-3 h-3" />
              </button>
            </div>
          </div>

          {/* BOTTOM PROFILER & BENCHMARK DRAWER */}
          <div className="shrink-0 bg-[#121318] border-t border-[#22252F]">
            <div className="h-8 px-3 flex items-center justify-between">
              <button
                onClick={() => setDrawerOpen((v) => !v)}
                className="flex items-center gap-2 text-[11px] font-medium text-slate-300 hover:text-white"
              >
                <BarChart3 className="w-3.5 h-3.5 text-emerald-400" />
                <span>Scopes, Hardware Telemetry &amp; Benchmarks</span>
                {drawerOpen ? <ChevronDown className="w-3.5 h-3.5" /> : <ChevronUp className="w-3.5 h-3.5" />}
              </button>

              {drawerOpen && (
                <div className="flex items-center gap-0.5 p-0.5 rounded bg-[#0B0C10] border border-[#22252F] text-[11px]">
                  <button
                    onClick={() => setDrawerTab("scopes")}
                    className={`px-2 py-0.5 rounded ${drawerTab === "scopes" ? "bg-[#232732] text-white" : "text-slate-400"}`}
                  >
                    Scopes &amp; Timing
                  </button>
                  <button
                    onClick={() => setDrawerTab("benchmark")}
                    className={`px-2 py-0.5 rounded ${drawerTab === "benchmark" ? "bg-[#232732] text-white" : "text-slate-400"}`}
                  >
                    Benchmark Table
                  </button>
                </div>
              )}
            </div>

            {drawerOpen && drawerTab === "scopes" && (
              <div className="p-3 border-t border-[#22252F] grid grid-cols-1 lg:grid-cols-3 gap-3 max-h-56 overflow-y-auto">
                <Histogram data={telemetry?.histogram} />

                <div className="rounded-md bg-[#0B0C10] border border-[#242732] p-2.5 flex flex-col justify-between">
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
              <div className="p-3 border-t border-[#22252F] space-y-2 max-h-56 overflow-y-auto">
                <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
                  <span className="text-slate-400">
                    {benchResult
                      ? `${benchResult.results.length} measurements completed`
                      : "Compare Naive C++, OpenCV, AVX2 SIMD, CUDA, and Vulkan."}
                  </span>
                  <div className="flex items-center gap-1.5">
                    <button
                      onClick={() => runFullBenchmark(resolution)}
                      disabled={benchRunning}
                      className="px-2 py-1 rounded bg-[#1A1C23] hover:bg-[#232732] border border-[#2B2F3B] text-[11px] text-slate-200 disabled:opacity-50"
                    >
                      Run {resolution}
                    </button>
                    <button
                      onClick={() => runFullBenchmark("all")}
                      disabled={benchRunning}
                      className="px-2 py-1 rounded bg-emerald-600/20 hover:bg-emerald-600/30 border border-emerald-500/40 text-[11px] text-emerald-300 disabled:opacity-50"
                    >
                      Run 1080p + 4K
                    </button>
                    {benchResult && (
                      <button
                        onClick={exportMarkdownReport}
                        className="px-2.5 py-1 rounded bg-[#1A1C23] hover:bg-[#232732] border border-[#2B2F3B] text-[11px] flex items-center gap-1.5 text-emerald-300"
                      >
                        {copiedReport ? <Copy className="w-3 h-3" /> : <Download className="w-3 h-3" />}
                        <span>{copiedReport ? "Copied & Saved" : "Export Markdown"}</span>
                      </button>
                    )}
                  </div>
                </div>

                {benchResult && (
                  <div className="overflow-x-auto rounded border border-[#242732]">
                    <table className="w-full text-left text-[11px] font-mono tabular-nums">
                      <thead className="bg-[#0B0C10] text-slate-400">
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

        {/* RIGHT INSPECTOR PANEL (352px) */}
        {inspectorOpen && (
          <aside className="w-[352px] shrink-0 bg-[#121318] border-l border-[#22252F] flex flex-col overflow-hidden">
            <div className="h-10 px-2 border-b border-[#22252F] grid grid-cols-3 gap-1 items-center">
              {(
                [
                  ["color", "Color & LUTs", Sparkles],
                  ["focus", "Blur & Detail", Sliders],
                  ["pipeline", "Pipeline", Layers],
                ] as const
              ).map(([tab, label, Icon]) => (
                <button
                  key={tab}
                  onClick={() => setInspectorTab(tab)}
                  className={`py-1.5 rounded text-[11px] font-medium flex items-center justify-center gap-1.5 transition-colors ${
                    inspectorTab === tab ? "bg-[#232732] text-white" : "text-slate-400 hover:text-slate-200"
                  }`}
                >
                  <Icon className="w-3 h-3" />
                  <span>{label}</span>
                </button>
              ))}
            </div>

            <div className="flex-1 overflow-y-auto divide-y divide-[#1E202A]">
              {/* TAB 1: COLOR & LUTS */}
              {inspectorTab === "color" && (
                <>
                  <div className="p-3 bg-[#0E0F14]">
                    <Histogram data={telemetry?.histogram} />
                  </div>

                  <section className="p-3.5 space-y-2">
                    <div className="flex items-center justify-between">
                      <span className="text-[11px] font-semibold uppercase tracking-wider text-slate-400">
                        Studio Looks
                      </span>
                      <span className="text-[10px] text-slate-500">1-Click Presets</span>
                    </div>
                    <div className="grid grid-cols-2 gap-1.5">
                      {STUDIO_LOOKS.map((look) => (
                        <button
                          key={look.id}
                          onClick={() => applyStudioLook(look)}
                          className={`px-2.5 py-1.5 rounded-md border text-left transition-colors relative overflow-hidden ${
                            activeLook === look.id
                              ? "bg-[#1C212B] border-emerald-500/60 text-white"
                              : "bg-[#16181F] border-[#242732] text-slate-300 hover:border-[#363A47]"
                          }`}
                        >
                          <span
                            className="absolute left-0 top-0 bottom-0 w-0.5"
                            style={{ backgroundColor: look.accent, opacity: activeLook === look.id ? 1 : 0.45 }}
                          />
                          <div className="text-[11px] font-semibold pl-1">{look.label}</div>
                          <div className="text-[10px] text-slate-500 truncate pl-1">{look.desc}</div>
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
                              className="px-2 py-0.5 rounded bg-[#1A1C23] hover:bg-[#232732] border border-[#2B2F3B] text-[10px] text-slate-200 flex items-center gap-1"
                            >
                              <Film className="w-3 h-3" />
                              <span>Load .cube</span>
                            </button>
                            <button
                              onClick={() => updateStage(colorStage.id, { enabled: !colorStage.enabled })}
                              className={`p-1 rounded ${colorStage.enabled ? "text-emerald-400" : "text-slate-500"}`}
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
                                    ? "bg-[#1C212B] border-emerald-500/60 text-white"
                                    : "bg-[#16181F] border-[#242732] text-slate-300 hover:border-[#363A47]"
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
                                : "bg-[#16181F] border-[#242732] text-slate-400"
                            }`}
                          >
                            {showMaskOverlay ? "Hide Overlay" : "Show Overlay"}
                          </button>
                        </div>
                        <div className="grid grid-cols-3 gap-1">
                          {(
                            [
                              ["portrait", "Portrait"],
                              ["spotlight", "Center"],
                              ["full_frame", "Full Frame"],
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
                                  ? "bg-[#232732] border-emerald-500/50 text-white"
                                  : "bg-[#16181F] border-[#242732] text-slate-400 hover:text-slate-200"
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

              {/* TAB 3: PIPELINE & HARDWARE */}
              {inspectorTab === "pipeline" && (
                <>
                  <section className="p-3.5 space-y-2.5">
                    <div className="flex items-center justify-between">
                      <span className="text-[11px] font-semibold uppercase tracking-wider text-slate-400">
                        Stage Execution Order
                      </span>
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
                              ? "bg-[#16181F] border-[#242732] text-slate-100"
                              : "bg-[#111217] border-[#1E2028] text-slate-500"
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

                  <section className="p-3.5 space-y-2">
                    <div className="text-[11px] font-semibold uppercase tracking-wider text-slate-400">
                      Detected Hardware Backends
                    </div>
                    <div className="space-y-1.5">
                      {capabilities.map((cap) => (
                        <div
                          key={cap.type}
                          className="px-2.5 py-2 rounded-md bg-[#16181F] border border-[#242732] flex items-center justify-between gap-2 text-[11px]"
                        >
                          <div className="min-w-0">
                            <div className="font-medium text-slate-200">{cap.name}</div>
                            <div className="text-[10px] text-slate-500 truncate">{cap.device_name}</div>
                          </div>
                          <div className="text-right shrink-0 font-mono text-[10px]">
                            <span className={cap.available ? "text-emerald-400" : "text-slate-600"}>
                              {cap.available ? "READY" : "N/A"}
                            </span>
                            {cap.vram_bytes > 0 && (
                              <div className="text-slate-500">{(cap.vram_bytes / 1024 ** 3).toFixed(1)} GB</div>
                            )}
                          </div>
                        </div>
                      ))}
                    </div>
                  </section>
                </>
              )}
            </div>

            <div className="px-3 py-2 border-t border-[#22252F] text-[10px] font-mono text-slate-500 flex items-center justify-between">
              <span>Click value to reset slider</span>
              <span>1-5 · B · G · S · ?</span>
            </div>
          </aside>
        )}
      </div>
    </div>
  );
}
