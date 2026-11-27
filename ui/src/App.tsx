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
  SlidersHorizontal,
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
      saturation: 1.05,
      temperature: 0.0,
      aces_tonemap: true,
    },
  },
  {
    id: "stage-enhance",
    type: "enhance",
    enabled: true,
    params: { sharpen: 0.25, vignette: 0.15 },
  },
];

interface StudioLook {
  id: string;
  label: string;
  maskMode: MaskMode;
  stages: FilterStageConfig[];
}

const STUDIO_LOOKS: StudioLook[] = [
  {
    id: "podcast",
    label: "Studio Clean",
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
      { id: "stage-enhance", type: "enhance", enabled: true, params: { sharpen: 0.22, vignette: 0.3 } },
    ],
  },
  {
    id: "tech",
    label: "Crisp Desk",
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
    maskMode: "portrait",
    stages: DEFAULT_STAGES.map((s) => ({ ...s, enabled: false })),
  },
];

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
  const [sourceLabel, setSourceLabel] = useState("Demo Studio Scene");
  const [notice, setNotice] = useState<string | null>(null);
  const [dragStageId, setDragStageId] = useState<string | null>(null);
  const [recording, setRecording] = useState(false);
  const [loupe, setLoupe] = useState<{ x: number; y: number; rgb: string; hex: string } | null>(null);

  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const exportCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const viewportRef = useRef<HTMLDivElement | null>(null);
  const wsRef = useRef<WebSocket | null>(null);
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
        setNotice(null);
      };

      ws.onclose = () => {
        setWsConnected(false);
        if (!closed) setTimeout(connect, 1200);
      };

      ws.onmessage = async (ev) => {
        if (!(ev.data instanceof ArrayBuffer)) return;
        const buf = ev.data;
        const view = new DataView(buf);
        const headerLen = view.getUint32(0, true);
        const beforeLen = view.getUint32(4, true);

        const headerBytes = new Uint8Array(buf, 8, headerLen);
        const tel: TelemetryPacket = JSON.parse(new TextDecoder().decode(headerBytes));
        const beforeBlob = new Blob([new Uint8Array(buf, 8 + headerLen, beforeLen)], { type: "image/jpeg" });
        const afterBlob = new Blob([new Uint8Array(buf, 8 + headerLen + beforeLen)], { type: "image/jpeg" });

        const [beforeBmp, afterBmp] = await Promise.all([
          createImageBitmap(beforeBlob),
          createImageBitmap(afterBlob),
        ]);

        // Keep an offscreen copy of the clean processed output for snapshots & video recording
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

        beforeBmp.close();
        afterBmp.close();

        setTelemetry(tel);
        setFpsHistory((prev) => {
          const cur = prev[tel.backend] || [];
          return { ...prev, [tel.backend]: [...cur.slice(-39), tel.fps] };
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
    const stream = target.captureStream(30);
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
    setNotice("Recording processed output...");
  };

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
        setViewMode((v) => (v === "split" ? "after" : "split"));
      } else if (e.key.toLowerCase() === "h") {
        setHudVisible((v) => !v);
      } else if (e.key.toLowerCase() === "s") {
        saveSnapshot();
      } else if (e.key === "?") {
        setHelpOpen((v) => !v);
      }
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [hasCuda, hasOpenCV, hasVulkan, saveSnapshot, switchBackend, togglePaused]);

  const updateSplitFromClientX = (clientX: number) => {
    const rect = canvasRef.current?.getBoundingClientRect();
    if (!rect || rect.width <= 0) return;
    const ratio = Math.min(0.98, Math.max(0.02, (clientX - rect.left) / rect.width));
    setSplitPos(ratio);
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
    setLoupe({ x, y, rgb: `${px[0]}, ${px[1]}, ${px[2]}`, hex: hex.toUpperCase() });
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
      // ignore clipboard errors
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
      setNotice(`Loaded ${data.mode === "video" ? "video loop" : "image"}: ${file.name}`);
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
      setWebcamActive(false);
    }
    await fetch("/api/reset-pattern", { method: "POST" });
    setSourceLabel("Demo Studio Scene");
    setNotice("Switched back to Demo Studio Scene.");
  };

  const toggleWebcam = async () => {
    if (webcamActive) {
      await resetToDemo();
      return;
    }
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ video: true });
      if (webcamVideoRef.current) {
        webcamVideoRef.current.srcObject = stream;
        await webcamVideoRef.current.play();
      }
      setWebcamActive(true);
      setSourceLabel("Live Webcam");
      setNotice("Live webcam active.");
    } catch {
      setNotice("No webcam available or permission denied — keeping Demo Studio Scene.");
    }
  };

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
    }, 90);
    return () => clearInterval(timer);
  }, [webcamActive]);

  const backendButtons: Array<{ key: BackendKey; label: string; shortcut: string; available: boolean }> = [
    { key: "cpu_naive", label: "Naive C++", shortcut: "1", available: true },
    { key: "opencv", label: "OpenCV", shortcut: "2", available: hasOpenCV },
    { key: "cpu_simd", label: "AVX2 SIMD", shortcut: "3", available: true },
    { key: "gpu_cuda", label: "CUDA", shortcut: "4", available: hasCuda },
    { key: "gpu_vulkan", label: "Vulkan", shortcut: "5", available: hasVulkan },
  ];

  const activeCap = capabilities.find((c) => c.type === activeBackend);
  const totalMs = telemetry?.total_ms || 0.001;
  const h2dPct = telemetry ? (telemetry.h2d_ms / totalMs) * 100 : 0;
  const kernPct = telemetry ? (telemetry.kernel_ms / totalMs) * 100 : 100;
  const d2hPct = telemetry ? (telemetry.d2h_ms / totalMs) * 100 : 0;

  return (
    <div className="h-screen w-screen overflow-hidden flex flex-col bg-[#0B0C10] text-slate-100 select-none">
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

      {/* TOP BAR */}
      <header className="h-12 shrink-0 px-3 bg-[#13151B] border-b border-white/[0.08] flex items-center justify-between gap-2">
        <div className="flex items-center gap-3 min-w-0">
          <div className="flex items-center gap-2 font-semibold text-sm tracking-tight text-slate-100">
            <span className="w-6 h-6 rounded-md bg-[#1D222D] border border-white/10 flex items-center justify-center text-emerald-400">
              <SlidersHorizontal className="w-3.5 h-3.5" />
            </span>
            <span>deskcam</span>
            <span className="text-slate-500 font-normal hidden sm:inline">Studio</span>
          </div>

          <div
            className="hidden lg:flex items-center gap-2 px-2.5 py-1 rounded-md bg-[#0B0C10] border border-white/[0.07] text-[11px] text-slate-300 truncate max-w-[270px]"
            title="Detected compute hardware"
          >
            <span className={`w-1.5 h-1.5 rounded-full shrink-0 ${wsConnected ? "bg-emerald-400" : "bg-amber-400"}`} />
            <span className="truncate">{activeCap?.device_name || telemetry?.device_name || "Detecting device..."}</span>
          </div>
        </div>

        {/* Engine Switcher */}
        <div className="flex items-center gap-0.5 p-0.5 rounded-lg bg-[#0B0C10] border border-white/[0.08]">
          {backendButtons.map((b) => {
            const isActive = activeBackend === b.key;
            return (
              <button
                key={b.key}
                disabled={!b.available}
                onClick={() => switchBackend(b.key)}
                title={b.available ? `Switch to ${b.label}` : `${b.label} unavailable`}
                className={`px-2.5 py-1 rounded-md text-xs font-medium transition-colors duration-150 ${
                  isActive
                    ? "bg-[#222631] text-white border border-white/15"
                    : b.available
                    ? "text-slate-400 hover:text-slate-100 border border-transparent"
                    : "text-slate-600 cursor-not-allowed border border-transparent"
                }`}
              >
                {b.label}
              </button>
            );
          })}
        </div>

        {/* Resolution + Benchmark + Help */}
        <div className="flex items-center gap-2">
          <div className="hidden sm:flex items-center p-0.5 rounded-lg bg-[#0B0C10] border border-white/[0.08]">
            {(["720p", "1080p", "4K"] as ResolutionKey[]).map((r) => (
              <button
                key={r}
                onClick={() => switchResolution(r)}
                className={`px-2 py-1 rounded-md text-[11px] font-mono transition-colors ${
                  resolution === r ? "bg-[#222631] text-white" : "text-slate-400 hover:text-slate-200"
                }`}
              >
                {r}
              </button>
            ))}
          </div>

          <button
            onClick={runFullBenchmark}
            disabled={benchRunning}
            className="px-2.5 py-1.5 rounded-lg text-xs font-medium bg-emerald-600 hover:bg-emerald-500 text-white transition-colors flex items-center gap-1.5 disabled:opacity-60"
          >
            <BarChart3 className="w-3.5 h-3.5" />
            <span className="hidden md:inline">{benchRunning ? "Running..." : "Benchmark"}</span>
          </button>

          <button
            onClick={() => setHelpOpen(true)}
            className="p-1.5 rounded-lg bg-[#0B0C10] border border-white/[0.08] text-slate-400 hover:text-white"
            title="Shortcuts & Guide (?)"
          >
            <HelpCircle className="w-4 h-4" />
          </button>

          <button
            onClick={() => setInspectorOpen((v) => !v)}
            className="p-1.5 rounded-lg bg-[#0B0C10] border border-white/[0.08] text-slate-400 hover:text-white"
            title="Toggle Filter Panel"
          >
            {inspectorOpen ? <PanelRightClose className="w-4 h-4" /> : <PanelRightOpen className="w-4 h-4" />}
          </button>
        </div>
      </header>

      {/* BODY */}
      <div className="flex-1 min-h-0 flex overflow-hidden">
        {/* VIEWPORT ZONE */}
        <main className="flex-1 min-w-0 flex flex-col bg-[#0B0C10] relative">
          {/* Secondary Viewport Action Strip (Source, View Mode, Zoom, Export) */}
          <div className="h-10 shrink-0 px-3 bg-[#101218] border-b border-white/[0.06] flex items-center justify-between gap-2 overflow-x-auto">
            {/* Input Source */}
            <div className="flex items-center gap-1.5 shrink-0">
              <span className="text-[11px] text-slate-500 mr-1">Source:</span>
              <button
                onClick={resetToDemo}
                className={`px-2 py-1 rounded text-[11px] font-medium flex items-center gap-1.5 transition-colors ${
                  !webcamActive && sourceLabel === "Demo Studio Scene"
                    ? "bg-[#222631] text-white"
                    : "text-slate-400 hover:text-slate-200 hover:bg-white/[0.04]"
                }`}
              >
                <ImageIcon className="w-3 h-3" />
                <span>Demo Scene</span>
              </button>
              <button
                onClick={toggleWebcam}
                className={`px-2 py-1 rounded text-[11px] font-medium flex items-center gap-1.5 transition-colors ${
                  webcamActive
                    ? "bg-emerald-600/25 text-emerald-300 border border-emerald-500/40"
                    : "text-slate-400 hover:text-slate-200 hover:bg-white/[0.04]"
                }`}
              >
                <Camera className="w-3 h-3" />
                <span>Webcam</span>
              </button>
              <button
                onClick={() => mediaInputRef.current?.click()}
                className="px-2 py-1 rounded text-[11px] font-medium text-slate-300 hover:text-white hover:bg-white/[0.05] flex items-center gap-1.5"
              >
                <FileUp className="w-3 h-3" />
                <span>Upload Photo / Video</span>
              </button>
            </div>

            {/* View Mode + Zoom + Export */}
            <div className="flex items-center gap-2 shrink-0">
              <div className="flex items-center p-0.5 rounded bg-[#0B0C10] border border-white/[0.07] text-[11px]">
                {(
                  [
                    ["split", "Split", SplitSquareHorizontal],
                    ["side_by_side", "Compare", Columns2],
                    ["after", "After", Eye],
                    ["before", "Original", EyeOff],
                  ] as const
                ).map(([m, label, Icon]) => (
                  <button
                    key={m}
                    onClick={() => setViewMode(m)}
                    className={`px-2 py-0.5 rounded flex items-center gap-1 transition-colors ${
                      viewMode === m ? "bg-[#222631] text-white" : "text-slate-400 hover:text-slate-200"
                    }`}
                  >
                    <Icon className="w-3 h-3" />
                    <span className="hidden md:inline">{label}</span>
                  </button>
                ))}
              </div>

              <div className="hidden xl:flex items-center gap-1 px-1.5 py-0.5 rounded bg-[#0B0C10] border border-white/[0.07] text-[11px] font-mono">
                <button onClick={() => setZoom((z) => Math.max(1, Number((z - 0.25).toFixed(2))))} className="text-slate-400 hover:text-white">
                  <ZoomOut className="w-3 h-3" />
                </button>
                <button onClick={() => setZoom(1)} className="px-1 text-slate-300 hover:text-white" title="Reset Zoom">
                  {Math.round(zoom * 100)}%
                </button>
                <button onClick={() => setZoom((z) => Math.min(2.5, Number((z + 0.25).toFixed(2))))} className="text-slate-400 hover:text-white">
                  <ZoomIn className="w-3 h-3" />
                </button>
              </div>

              <button
                onClick={saveSnapshot}
                className="px-2 py-1 rounded bg-[#191C24] hover:bg-[#232732] border border-white/[0.08] text-[11px] font-medium text-slate-200 flex items-center gap-1.5"
                title="Save PNG Snapshot (S)"
              >
                <Download className="w-3 h-3" />
                <span>Snapshot</span>
              </button>

              <button
                onClick={toggleRecording}
                className={`px-2 py-1 rounded border text-[11px] font-medium flex items-center gap-1.5 transition-colors ${
                  recording
                    ? "bg-red-500/20 border-red-500/50 text-red-300 animate-pulse"
                    : "bg-[#191C24] hover:bg-[#232732] border-white/[0.08] text-slate-200"
                }`}
              >
                <Video className="w-3 h-3" />
                <span>{recording ? "Stop Rec" : "Record"}</span>
              </button>
            </div>
          </div>

          {notice && (
            <div className="px-3 py-1 bg-[#161922] border-b border-white/[0.07] text-[11px] text-slate-300 flex items-center justify-between">
              <span>{notice}</span>
              <button onClick={() => setNotice(null)} className="text-slate-500 hover:text-slate-200">
                Dismiss
              </button>
            </div>
          )}

          {/* Canvas Container */}
          <div
            ref={viewportRef}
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
                className="max-w-full max-h-[calc(100vh-14rem)] object-contain rounded-lg border border-white/[0.08] shadow-2xl bg-black"
              />

              {viewMode === "split" && (
                <>
                  <div
                    className="absolute top-0 bottom-0 w-0.5 bg-white/80 shadow-[0_0_8px_rgba(0,0,0,0.8)] pointer-events-none"
                    style={{ left: `${splitPos * 100}%` }}
                  >
                    <div className="absolute top-1/2 -translate-y-1/2 -translate-x-1/2 w-7 h-7 rounded-full bg-[#13151B] border border-white/60 flex items-center justify-center shadow-lg">
                      <SplitSquareHorizontal className="w-3.5 h-3.5 text-white" />
                    </div>
                  </div>
                  <span className="absolute top-3 left-3 px-2 py-0.5 rounded bg-black/70 text-[10px] font-mono text-slate-200 pointer-events-none">
                    Original
                  </span>
                  <span className="absolute top-3 right-3 px-2 py-0.5 rounded bg-black/70 text-[10px] font-mono text-emerald-300 pointer-events-none">
                    Processed ({telemetry?.backend_name || activeBackend})
                  </span>
                </>
              )}
            </div>

            {/* Compact Telemetry Corner Pill */}
            {hudVisible && telemetry && (
              <div className="absolute bottom-4 left-4 rounded-lg bg-[#13151B]/90 backdrop-blur-md border border-white/[0.09] px-3 py-2 shadow-xl pointer-events-none flex items-center gap-4 text-xs">
                <div>
                  <div className="text-[10px] text-slate-400">Speed</div>
                  <div className="font-mono font-semibold tabular-nums text-emerald-400">
                    {telemetry.fps.toFixed(1)} FPS
                  </div>
                </div>
                <div className="w-px h-6 bg-white/10" />
                <div>
                  <div className="text-[10px] text-slate-400">Frame Time</div>
                  <div className="font-mono font-semibold tabular-nums text-slate-100">
                    {telemetry.total_ms.toFixed(2)} ms
                  </div>
                </div>
                <div className="w-px h-6 bg-white/10 hidden sm:block" />
                <div className="hidden sm:block">
                  <div className="text-[10px] text-slate-400">Source</div>
                  <div className="text-slate-200 truncate max-w-[140px]">{sourceLabel}</div>
                </div>
                {loupe && (
                  <>
                    <div className="w-px h-6 bg-white/10 hidden md:block" />
                    <div className="hidden md:flex items-center gap-2 font-mono text-[11px]">
                      <span className="w-3 h-3 rounded-sm border border-white/20" style={{ backgroundColor: loupe.hex }} />
                      <span className="text-slate-300">
                        ({loupe.x},{loupe.y}) {loupe.hex}
                      </span>
                    </div>
                  </>
                )}
              </div>
            )}

            {/* Playback + HUD toggle */}
            <div className="absolute bottom-4 right-4 flex items-center gap-1 bg-[#13151B]/90 backdrop-blur-md border border-white/[0.09] rounded-lg p-1">
              <button
                onClick={togglePaused}
                className="p-1.5 rounded hover:bg-white/10 text-slate-200"
                title="Play / Pause (Space)"
              >
                {paused ? <Play className="w-3.5 h-3.5" /> : <Pause className="w-3.5 h-3.5" />}
              </button>
              <button
                onClick={() => setHudVisible((v) => !v)}
                className={`p-1.5 rounded hover:bg-white/10 ${hudVisible ? "text-emerald-400" : "text-slate-400"}`}
                title="Toggle Telemetry Overlay (H)"
              >
                <Activity className="w-3.5 h-3.5" />
              </button>
            </div>
          </div>

          {/* BOTTOM PROFILER, SCOPES & BENCHMARK DRAWER */}
          <div className="shrink-0 bg-[#13151B] border-t border-white/[0.08]">
            <div className="h-9 px-4 flex items-center justify-between">
              <button
                onClick={() => setDrawerOpen((v) => !v)}
                className="flex items-center gap-2 text-xs font-medium text-slate-300 hover:text-white"
              >
                <Activity className="w-3.5 h-3.5 text-emerald-400" />
                <span>Scopes, Hardware Telemetry &amp; Benchmarks</span>
                {drawerOpen ? <ChevronDown className="w-4 h-4" /> : <ChevronUp className="w-4 h-4" />}
              </button>

              {drawerOpen && (
                <div className="flex items-center gap-1 p-0.5 rounded bg-[#0B0C10] border border-white/[0.07] text-[11px]">
                  <button
                    onClick={() => setDrawerTab("scopes")}
                    className={`px-2.5 py-0.5 rounded ${drawerTab === "scopes" ? "bg-[#222631] text-white" : "text-slate-400"}`}
                  >
                    Scopes &amp; Telemetry
                  </button>
                  <button
                    onClick={() => setDrawerTab("benchmark")}
                    className={`px-2.5 py-0.5 rounded ${drawerTab === "benchmark" ? "bg-[#222631] text-white" : "text-slate-400"}`}
                  >
                    Benchmark Table
                  </button>
                </div>
              )}
            </div>

            {drawerOpen && drawerTab === "scopes" && (
              <div className="p-3 border-t border-white/[0.07] grid grid-cols-1 lg:grid-cols-3 gap-3 max-h-64 overflow-y-auto">
                <Histogram data={telemetry?.histogram} />

                <div className="rounded-lg bg-[#0B0C10] border border-white/[0.07] p-3 flex flex-col justify-between">
                  <div className="flex items-center justify-between text-xs mb-2">
                    <span className="font-medium text-slate-300">Pipeline Breakdown</span>
                    <span className="font-mono text-sky-400">
                      {telemetry ? `${telemetry.bandwidth_gbps.toFixed(2)} GB/s` : "—"}
                    </span>
                  </div>
                  <div className="h-2.5 w-full rounded-full overflow-hidden bg-[#191C24] flex mb-2">
                    <div style={{ width: `${h2dPct}%` }} className="bg-sky-400" title="Host to Device" />
                    <div style={{ width: `${kernPct}%` }} className="bg-emerald-400" title="Kernel Compute" />
                    <div style={{ width: `${d2hPct}%` }} className="bg-indigo-400" title="Device to Host" />
                  </div>
                  <div className="grid grid-cols-3 gap-2 text-[11px] font-mono tabular-nums">
                    <div>
                      <div className="text-slate-500 text-[10px]">Upload (H2D)</div>
                      <div className="text-sky-300">{telemetry ? `${telemetry.h2d_ms.toFixed(2)} ms` : "—"}</div>
                    </div>
                    <div>
                      <div className="text-slate-500 text-[10px]">Compute</div>
                      <div className="text-emerald-300">{telemetry ? `${telemetry.kernel_ms.toFixed(2)} ms` : "—"}</div>
                    </div>
                    <div>
                      <div className="text-slate-500 text-[10px]">Readback (D2H)</div>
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
              <div className="p-3 border-t border-white/[0.07] space-y-2.5 max-h-64 overflow-y-auto">
                <div className="flex items-center justify-between">
                  <span className="text-xs text-slate-400">
                    {benchResult
                      ? `Measured ${benchResult.results.length} filter/backend runs`
                      : "Run Benchmark to compare Naive C++, OpenCV, AVX2 SIMD, CUDA, and Vulkan."}
                  </span>
                  {benchResult && (
                    <button
                      onClick={exportMarkdownReport}
                      className="px-2.5 py-1 rounded bg-[#191C24] hover:bg-[#232732] border border-white/[0.08] text-xs font-medium flex items-center gap-1.5 text-emerald-300"
                    >
                      {copiedReport ? <Copy className="w-3.5 h-3.5" /> : <Download className="w-3.5 h-3.5" />}
                      <span>{copiedReport ? "Copied & Saved!" : "Export Markdown Report"}</span>
                    </button>
                  )}
                </div>

                {benchResult && (
                  <div className="overflow-x-auto rounded-lg border border-white/[0.07]">
                    <table className="w-full text-left text-xs font-mono tabular-nums">
                      <thead className="bg-[#0B0C10] text-slate-400">
                        <tr>
                          <th className="px-3 py-1.5">Res</th>
                          <th className="px-3 py-1.5">Filter</th>
                          <th className="px-3 py-1.5">Backend</th>
                          <th className="px-3 py-1.5 text-right">ms/frame</th>
                          <th className="px-3 py-1.5 text-right">Kernel ms</th>
                          <th className="px-3 py-1.5 text-right">GB/s</th>
                          <th className="px-3 py-1.5 text-right">FPS</th>
                          <th className="px-3 py-1.5 text-right">Speedup</th>
                        </tr>
                      </thead>
                      <tbody className="divide-y divide-white/[0.05]">
                        {benchResult.results.map((r, i) => (
                          <tr key={i} className="hover:bg-white/[0.02]">
                            <td className="px-3 py-1.5 text-slate-300">{r.resolution}</td>
                            <td className="px-3 py-1.5 text-slate-200">{r.filter}</td>
                            <td className="px-3 py-1.5 font-sans font-medium text-sky-300">{r.backend}</td>
                            <td className="px-3 py-1.5 text-right">{r.ms_per_frame.toFixed(3)}</td>
                            <td className="px-3 py-1.5 text-right">{r.kernel_ms.toFixed(3)}</td>
                            <td className="px-3 py-1.5 text-right text-sky-300">{r.bandwidth_gbps.toFixed(2)}</td>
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

        {/* RIGHT INSPECTOR RAIL */}
        {inspectorOpen && (
          <aside className="w-[340px] xl:w-[376px] shrink-0 bg-[#13151B] border-l border-white/[0.08] flex flex-col overflow-hidden">
            {/* Quick 1-Click Studio Looks */}
            <div className="p-3 border-b border-white/[0.07] space-y-2">
              <div className="flex items-center justify-between">
                <span className="text-[11px] font-semibold uppercase tracking-wider text-slate-400">
                  Quick Studio Looks
                </span>
                <span className="text-[10px] text-slate-500">1-Click Presets</span>
              </div>
              <div className="flex flex-wrap gap-1.5">
                {STUDIO_LOOKS.map((look) => (
                  <button
                    key={look.id}
                    onClick={() => applyStudioLook(look)}
                    className={`px-2.5 py-1 rounded-md text-[11px] font-medium border transition-colors ${
                      activeLook === look.id
                        ? "bg-[#222631] border-emerald-500/50 text-emerald-300"
                        : "bg-[#0B0C10] border-white/[0.07] text-slate-300 hover:border-white/20"
                    }`}
                  >
                    {look.label}
                  </button>
                ))}
              </div>
            </div>

            <div className="h-9 px-3 border-b border-white/[0.07] flex items-center justify-between">
              <div className="flex items-center gap-2 text-[11px] font-semibold uppercase tracking-wider text-slate-400">
                <Layers className="w-3.5 h-3.5 text-emerald-400" />
                <span>Filter Pipeline</span>
              </div>
              <span className="text-[10px] text-slate-500">Drag or use arrows to reorder</span>
            </div>

            <div className="flex-1 overflow-y-auto p-3 space-y-2.5">
              {stages.map((st, idx) => (
                <div
                  key={st.id}
                  draggable
                  onDragStart={() => setDragStageId(st.id)}
                  onDragOver={(e) => e.preventDefault()}
                  onDrop={() => handleStageDrop(st.id)}
                  className={`rounded-xl bg-[#0B0C10] border transition-colors p-3 space-y-2.5 ${
                    st.enabled ? "border-white/[0.09]" : "border-white/[0.04] opacity-55"
                  }`}
                >
                  <div className="flex items-center justify-between gap-2">
                    <div className="flex items-center gap-1.5 min-w-0">
                      <GripVertical className="w-3.5 h-3.5 text-slate-600 cursor-grab shrink-0" />
                      <div className="min-w-0">
                        <div className="text-xs font-semibold text-slate-100 truncate">
                          {st.type === "gaussian"
                            ? "Background Blur"
                            : st.type === "bilateral"
                            ? "Skin & Noise Smoothing"
                            : st.type === "color_grade"
                            ? "Color, Lighting & LUTs"
                            : "Sharpness & Vignette"}
                        </div>
                        <div className="text-[10px] text-slate-500 truncate">
                          {st.type === "gaussian"
                            ? "Softens background around subject"
                            : st.type === "bilateral"
                            ? "Smooths noise while keeping edges crisp"
                            : st.type === "color_grade"
                            ? "Exposure, color balance & .cube 3D LUT"
                            : "Detail crispness & lens edge shading"}
                        </div>
                      </div>
                    </div>

                    <div className="flex items-center gap-1 shrink-0">
                      <button
                        onClick={() => moveStage(idx, -1)}
                        disabled={idx === 0}
                        className="p-1 rounded text-slate-500 hover:text-slate-200 disabled:opacity-30"
                        title="Move up"
                      >
                        <ArrowUp className="w-3 h-3" />
                      </button>
                      <button
                        onClick={() => moveStage(idx, 1)}
                        disabled={idx === stages.length - 1}
                        className="p-1 rounded text-slate-500 hover:text-slate-200 disabled:opacity-30"
                        title="Move down"
                      >
                        <ArrowDown className="w-3 h-3" />
                      </button>
                      <button
                        onClick={() => resetStage(st.id)}
                        className="p-1 rounded text-slate-500 hover:text-slate-200"
                        title="Reset filter"
                      >
                        <RotateCcw className="w-3 h-3" />
                      </button>
                      <button
                        onClick={() => updateStage(st.id, { enabled: !st.enabled })}
                        className={`p-1 rounded transition-colors ${
                          st.enabled ? "bg-emerald-500/20 text-emerald-300" : "bg-white/5 text-slate-500"
                        }`}
                        title={st.enabled ? "Disable filter" : "Enable filter"}
                      >
                        {st.enabled ? <Eye className="w-3.5 h-3.5" /> : <EyeOff className="w-3.5 h-3.5" />}
                      </button>
                    </div>
                  </div>

                  {st.type === "gaussian" && (
                    <div className="space-y-2.5 pt-1">
                      <div>
                        <div className="flex items-center justify-between text-[11px] mb-1">
                          <span className="text-slate-400">Subject Cutout Mask</span>
                          <button
                            onClick={() => {
                              const next = !showMaskOverlay;
                              setShowMaskOverlay(next);
                              pushConfig(activeBackend, resolution, paused, stages, maskMode, maskScale, next);
                            }}
                            className={`text-[10px] px-1.5 py-0.5 rounded border ${
                              showMaskOverlay
                                ? "bg-rose-500/20 border-rose-500/40 text-rose-300"
                                : "bg-[#13151B] border-white/[0.08] text-slate-400 hover:text-slate-200"
                            }`}
                          >
                            {showMaskOverlay ? "Hide Mask" : "Show Mask"}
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
                                  ? "bg-[#222631] border-emerald-500/40 text-emerald-300"
                                  : "bg-[#13151B] border-white/[0.06] text-slate-400 hover:text-slate-200"
                              }`}
                            >
                              {label}
                            </button>
                          ))}
                        </div>
                      </div>

                      {(maskMode === "portrait" || maskMode === "spotlight") && (
                        <div>
                          <div className="flex justify-between text-[11px] mb-1">
                            <span className="text-slate-400">Cutout Size</span>
                            <span className="font-mono text-slate-200">{Math.round(maskScale * 100)}%</span>
                          </div>
                          <input
                            type="range"
                            min={0.5}
                            max={1.8}
                            step={0.05}
                            value={maskScale}
                            onChange={(e) => {
                              const val = Number(e.target.value);
                              setMaskScale(val);
                              pushConfig(activeBackend, resolution, paused, stages, maskMode, val, showMaskOverlay);
                            }}
                            className="w-full studio-slider"
                          />
                        </div>
                      )}

                      <div>
                        <div className="flex justify-between text-[11px] mb-1">
                          <span className="text-slate-400">
                            Blur Strength ({Number(st.params.radius) * 2 + 1}×{Number(st.params.radius) * 2 + 1})
                          </span>
                          <span className="font-mono text-emerald-300">{String(st.params.radius)} px</span>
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
                          <span className="text-slate-400">Blur Softness</span>
                          <span className="font-mono text-slate-200">{Number(st.params.sigma).toFixed(1)}</span>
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
                    <div className="space-y-2.5 pt-1">
                      <div>
                        <div className="flex justify-between text-[11px] mb-1">
                          <span className="text-slate-400">Smoothing Area</span>
                          <span className="font-mono text-emerald-300">{String(st.params.radius)} px</span>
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
                          <span className="text-slate-400">Smoothing Strength</span>
                          <span className="font-mono text-slate-200">{Number(st.params.sigma_color).toFixed(0)}</span>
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
                    <div className="space-y-2.5 pt-1">
                      <div className="flex items-center justify-between">
                        <span className="text-[11px] text-slate-400">Color Look (.cube LUT)</span>
                        <button
                          onClick={() => lutInputRef.current?.click()}
                          className="px-2 py-0.5 rounded bg-[#191C24] hover:bg-[#232732] border border-white/[0.08] text-[10px] font-medium text-slate-200 flex items-center gap-1"
                        >
                          <Film className="w-3 h-3 text-emerald-400" />
                          <span>Load .cube</span>
                        </button>
                      </div>

                      <div className="grid grid-cols-2 gap-1.5">
                        {presets.map((p) => {
                          const custom = customLuts.find((c) => c.id === p);
                          const meta = LUT_PRESET_META[p] || {
                            label: custom?.title || p,
                            swatch: "linear-gradient(135deg, #22c55e, #38bdf8)",
                          };
                          const selected = st.params.preset === p;
                          return (
                            <button
                              key={p}
                              onClick={() => updateStageParam(st.id, "preset", p)}
                              className={`flex items-center gap-2 p-1.5 rounded-lg border text-left transition-colors ${
                                selected
                                  ? "bg-[#1B2320] border-emerald-500/50 text-emerald-200"
                                  : "bg-[#13151B] border-white/[0.06] text-slate-300 hover:border-white/20"
                              }`}
                            >
                              <span className="w-4 h-4 rounded shrink-0 border border-white/20" style={{ background: meta.swatch }} />
                              <span className="text-[11px] font-medium truncate">{meta.label}</span>
                            </button>
                          );
                        })}
                      </div>

                      <div>
                        <div className="flex justify-between text-[11px] mb-1">
                          <span className="text-slate-400">Look Intensity</span>
                          <span className="font-mono text-emerald-300">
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

                      <div className="grid grid-cols-2 gap-2.5">
                        <div>
                          <div className="flex justify-between text-[11px] mb-1">
                            <span className="text-slate-400">Brightness</span>
                            <span className="font-mono text-slate-200">{Number(st.params.exposure).toFixed(2)} EV</span>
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
                            <span className="font-mono text-slate-200">{Number(st.params.contrast).toFixed(2)}x</span>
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
                        <div>
                          <div className="flex justify-between text-[11px] mb-1">
                            <span className="text-slate-400">Saturation</span>
                            <span className="font-mono text-slate-200">{Math.round(Number(st.params.saturation ?? 1) * 100)}%</span>
                          </div>
                          <input
                            type="range"
                            min={0}
                            max={2}
                            step={0.05}
                            value={Number(st.params.saturation ?? 1)}
                            onChange={(e) => updateStageParam(st.id, "saturation", Number(e.target.value))}
                            className="w-full studio-slider"
                          />
                        </div>
                        <div>
                          <div className="flex justify-between text-[11px] mb-1">
                            <span className="text-slate-400">Warmth</span>
                            <span className="font-mono text-slate-200">{Number(st.params.temperature ?? 0).toFixed(2)}</span>
                          </div>
                          <input
                            type="range"
                            min={-1}
                            max={1}
                            step={0.05}
                            value={Number(st.params.temperature ?? 0)}
                            onChange={(e) => updateStageParam(st.id, "temperature", Number(e.target.value))}
                            className="w-full studio-slider"
                          />
                        </div>
                      </div>

                      <label className="flex items-center justify-between pt-1 cursor-pointer">
                        <span className="text-[11px] text-slate-300">Film Tone Curve (ACES)</span>
                        <input
                          type="checkbox"
                          checked={Boolean(st.params.aces_tonemap)}
                          onChange={(e) => updateStageParam(st.id, "aces_tonemap", e.target.checked)}
                          className="accent-emerald-500 w-3.5 h-3.5"
                        />
                      </label>
                    </div>
                  )}

                  {st.type === "enhance" && (
                    <div className="space-y-2.5 pt-1">
                      <div>
                        <div className="flex justify-between text-[11px] mb-1">
                          <span className="text-slate-400">Detail Sharpen</span>
                          <span className="font-mono text-emerald-300">
                            {Math.round(Number(st.params.sharpen ?? 0) * 100)}%
                          </span>
                        </div>
                        <input
                          type="range"
                          min={0}
                          max={1.5}
                          step={0.05}
                          value={Number(st.params.sharpen ?? 0)}
                          onChange={(e) => updateStageParam(st.id, "sharpen", Number(e.target.value))}
                          className="w-full studio-slider"
                        />
                      </div>
                      <div>
                        <div className="flex justify-between text-[11px] mb-1">
                          <span className="text-slate-400">Edge Vignette</span>
                          <span className="font-mono text-slate-200">
                            {Math.round(Number(st.params.vignette ?? 0) * 100)}%
                          </span>
                        </div>
                        <input
                          type="range"
                          min={0}
                          max={1}
                          step={0.05}
                          value={Number(st.params.vignette ?? 0)}
                          onChange={(e) => updateStageParam(st.id, "vignette", Number(e.target.value))}
                          className="w-full studio-slider"
                        />
                      </div>
                    </div>
                  )}
                </div>
              ))}
            </div>

            <div className="px-3 py-2 border-t border-white/[0.07] text-[10px] font-mono text-slate-500 flex items-center justify-between">
              <span>Space: Pause · S: Snapshot</span>
              <span>1-4: Engine · ?: Guide</span>
            </div>
          </aside>
        )}
      </div>
    </div>
  );
}
