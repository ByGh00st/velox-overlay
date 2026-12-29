export type TranslatorMode = "ultra_lite" | "offline" | "byok";

export type ByokProvider =
  | "deepl_free"
  | "deepl_pro"
  | "gemini"
  | "open_ai_compatible"
  | "ollama";

export type OcrEngineMode = "win_rt" | "paddle_onnx" | "manga_ocr" | "hybrid";

export interface CaptureRegion {
  x: number;
  y: number;
  width: number;
  height: number;
}

export interface MonitorDescriptor {
  index: number;
  device_name: string;
  left: number;
  top: number;
  width: number;
  height: number;
  is_primary: boolean;
  dpi_scale: number;
}

export type ScriptFamily =
  | "auto"
  | "latin"
  | "cyrillic"
  | "japanese"
  | "chinese"
  | "korean"
  | "arabic"
  | "greek"
  | "devanagari";

export interface ByokKeyStatus {
  provider: ByokProvider;
  has_key: boolean;
  masked_hint: string | null;
  key_required: boolean;
}

export interface HotkeyConfig {
  toggle: string;
  region: string;
  subtitle: string;
  audio: string;
  pause: string;
  rescan: string;
  quit: string;
  hard_shutdown: string;
}

export interface GlossaryEntry {
  source: string;
  target: string;
}

export interface AppConfig {
  translator_mode: TranslatorMode;
  ocr_engine: OcrEngineMode;
  paddle_high_accuracy_det?: boolean;
  manga_mode: boolean;
  translate_sfx?: boolean;
  glossary?: GlossaryEntry[];
  subtitle_mode: boolean;
  audio_caption_mode: boolean;
  audio_device_id?: string | null;
  audio_target_pid?: number | null;
  audio_target_label?: string | null;
  hotkeys: HotkeyConfig;
  source_lang: string;
  target_lang: string;
  ui_lang: "tr" | "en";
  byok_provider: ByokProvider;
  byok_model: string;
  byok_endpoint: string;
  byok_context_window: number;
  monitor_index: number;
  capture_region: CaptureRegion | null;
  target_fps: number;
  scroll_velocity_threshold_px: number;
  settle_delay_ms: number;
  idle_rescan_ms: number;
  cache_capacity: number;
  max_decode_tokens: number;
  nmt_intra_threads: number;
  idle_unload_secs: number;
  enable_gpu_optical_flow: boolean;
  low_impact_scheduling: boolean;
  visible_in_capture: boolean;
  min_font_size: number;
  max_font_size: number;
  mask_opacity: number;
  fade_in_ms: number;
  model_dir: string;
  ocr_model_dir: string;
  audio_model_dir: string;
  auto_download_model: boolean;
  diagnostic_logs_enabled: boolean;
  preferred_ocr_lang: string;
  block_ttl_ms: number;
}

export interface EngineStatus {
  running: boolean;
  visible: boolean;
  paused: boolean;
  subtitle_mode: boolean;
  audio_caption_mode: boolean;
  ram_mb: number;
  active_blocks: number;
  cache_hits: number;
  cache_misses: number;
  last_ocr_ms: number;
  last_nmt_ms: number;
  last_flow_us: number;
  render_fps: number;
  active_ocr_lang: string;
  active_engine: string;
  offline_model_ready: boolean;
  offline_pair_supported: boolean;
  session_online_fallback: boolean;
  offline_route_kind: "direct" | "pivot" | "unsupported" | string;
  offline_route_label: string;
  offline_missing_pairs: string[];
  paddle_ocr_ready: boolean;
  paddle_ocr_pack: string;
  manga_ocr_ready: boolean;
  whisper_model_ready: boolean;
  autostart_enabled: boolean;
  active_region: CaptureRegion | null;
  byok_key_status: ByokKeyStatus;
  last_error: string | null;
}

export interface LanguageEntry {
  code: string;
  name_en: string;
  name_tr: string;
  native_name: string;
  ocr_tag: string;
  ocr_capability: string;
  script: ScriptFamily;
  selectable_as_target: boolean;
  ocr_installed: boolean;
}

export interface InstalledOcrLanguage {
  tag: string;
  display_name: string;
}

export interface LanguageCatalog {
  languages: LanguageEntry[];
  installed_ocr: InstalledOcrLanguage[];
}

export interface PreviewTranslation {
  source: string;
  translated: string;
  latency_ms: number;
  engine: string;
  ram_mb: number;
}

export interface HardwareProfile {
  cpu_logical_cores: number;
  total_ram_gb: number;
  gpu_name: string;
  gpu_vram_mb: number;
  is_discrete_gpu: boolean;
  monitor_refresh_hz: number;
  tier: "high" | "balanced" | "lite" | string;
  recommended_fps: number;
  recommended_nmt_threads: number;
  recommended_gpu_flow: boolean;
  recommended_low_impact: boolean;
  recommended_settle_ms: number;
  recommended_idle_rescan_ms: number;
  recommended_cache_capacity: number;
  recommended_idle_unload_secs: number;
}

export interface AutoTuneResult {
  config: AppConfig;
  profile: HardwareProfile;
}

export interface OfflinePairInfo {
  pair_id: string;
  src: string;
  dst: string;
  engine: "firefox_int8" | "opus_int8" | string;
  approx_mb: number;
  installed: boolean;
  disk_bytes: number;
}

export interface DownloadProgressEvent {
  pair_id: string;
  file_name: string;
  file_index: number;
  total_files: number;
  bytes_downloaded: number;
  total_bytes: number;
  percent: number;
}

export interface AudioDeviceInfo {
  id: string;
  name: string;
  is_default: boolean;
}

export interface AudioTargetWindow {
  pid: number;
  hwnd: number;
  process_name: string;
  title: string;
}
