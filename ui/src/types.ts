export type BackendKey = "cpu_naive" | "opencv" | "cpu_simd" | "gpu_cuda" | "gpu_vulkan";
export type ResolutionKey = "720p" | "1080p" | "4K";
export type MaskMode = "portrait" | "spotlight" | "full_frame" | "none";
export type ViewMode = "split" | "side_by_side" | "after" | "before";
export type DemoSceneKey = "portrait" | "loft" | "calibration";

export interface BackendCapability {
  type: BackendKey | string;
  name: string;
  device_name: string;
  available: boolean;
  vram_bytes: number;
  compute_units: number;
}

export interface CustomLutInfo {
  id: string;
  title: string;
  size: number;
}

export interface FilterStageConfig {
  id: string;
  type: "gaussian" | "bilateral" | "color_grade" | "enhance";
  enabled: boolean;
  params: Record<string, number | string | boolean>;
}

export interface HistogramData {
  r: number[];
  g: number[];
  b: number[];
}

export interface TelemetryPacket {
  backend: string;
  backend_name: string;
  device_name: string;
  width: number;
  height: number;
  h2d_ms: number;
  kernel_ms: number;
  d2h_ms: number;
  total_ms: number;
  fps: number;
  bandwidth_gbps: number;
  webcam_fps?: number;
  histogram?: HistogramData;
}

export interface BenchmarkRow {
  resolution: string;
  filter: string;
  backend: string;
  ms_per_frame: number;
  kernel_ms: number;
  bandwidth_gbps: number;
  fps: number;
  speedup: number;
}

export interface BenchmarkSuiteResult {
  results: BenchmarkRow[];
  markdown: string;
}
