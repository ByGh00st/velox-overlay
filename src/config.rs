use std::path::PathBuf;

use serde::{Deserialize, Serialize};

use crate::error::AppError;
use crate::hotkeys::HotkeyConfig;
use crate::lang::{is_valid_source_lang, is_valid_target_lang};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum TranslatorMode {
    /// 100% internet-free local ONNX INT8+Q4 model (default first-class engine).
    #[default]
    Offline,
    /// Zero-RAM-spike (~16 MB RAM total, 0% CPU burst) batched keep-alive translator.
    UltraLite,
    /// Context-aware BYOK translator (DeepL, Gemini, OpenAI, or local Ollama) with
    /// rolling dialogue memory for high-accuracy Manga/RPG translation.
    Byok,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum ByokProvider {
    #[default]
    DeeplFree,
    DeeplPro,
    Gemini,
    OpenAiCompatible,
    Ollama,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum OcrEngineMode {
    /// Windows native WinRT OCR (11-15 ms, zero extra RAM, best for standard UI/web/docs).
    #[default]
    WinRt,
    /// Local PaddleOCR PP-OCRv5 ONNX (DBNet + SVTR CTC) with vertical rotation for stylized
    /// game fonts and multi-language OCR.
    PaddleOnnx,
    /// Dedicated Japanese MangaOCR ViT+BERT ONNX model trained on Manga109 for dense furigana,
    /// vertical bubbles, brush fonts, and screentones.
    MangaOcr,
    /// WinRT first, with PaddleOCR assistance only for empty or fragmented regions.
    Hybrid,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CaptureRegion {
    pub x: f32,
    pub y: f32,
    pub width: f32,
    pub height: f32,
}

impl CaptureRegion {
    /// Converts this persisted region into a physical-pixel [`crate::types::RectF`].
    pub fn to_rect_f(self) -> crate::types::RectF {
        crate::types::RectF::new(self.x, self.y, self.width, self.height)
    }

    /// Constructs a serializable capture region from a physical-pixel [`crate::types::RectF`].
    pub fn from_rect_f(r: crate::types::RectF) -> Self {
        Self {
            x: r.x,
            y: r.y,
            width: r.width,
            height: r.height,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GlossaryEntry {
    pub source: String,
    pub target: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct AppConfig {
    /// Active translation engine profile (`ultra_lite`, `offline`, or `byok`).
    #[serde(default)]
    pub translator_mode: TranslatorMode,
    /// Active OCR engine (`win_rt` default or `paddle_onnx` for manga/stylized fonts).
    #[serde(default)]
    pub ocr_engine: OcrEngineMode,
    /// When `false` (default), PaddleOCR & MangaOCR use fast 2.32 MB `PP-OCRv3_mobile_det`
    /// across all scripts (~10-15× faster, ~5× lower RAM). When `true`, uses 84 MB
    /// `PP-OCRv5_server_det` for maximum recall on dense/noisy scans.
    #[serde(default)]
    pub paddle_high_accuracy_det: bool,
    /// Enables vertical right-to-left Manga speech-bubble clustering and bubble widening.
    #[serde(default)]
    pub manga_mode: bool,
    /// When `true` (default), translates standalone manga sound effects (SFX) as well as dialogue.
    /// When `false` (MangaSumi-style SFX toggle), skips standalone onomatopoeia to keep art clean.
    #[serde(default = "default_translate_sfx")]
    pub translate_sfx: bool,
    /// Per-series character name and terminology glossary enforced across Offline, UltraLite, and BYOK.
    #[serde(default)]
    pub glossary: Vec<GlossaryEntry>,
    /// Enables Cinema & Game Subtitle Mode: fast 200ms lower-band polling, zero camera-pan
    /// velocity suppression, and stable high-contrast subtitle pill rendering for fullscreen
    /// games and movies.
    #[serde(default)]
    pub subtitle_mode: bool,
    /// Enables 100% local WASAPI System Audio Loopback + Whisper-Tiny ONNX live speech captions
    /// for subtitle-free movies, anime, and fullscreen games.
    #[serde(default)]
    pub audio_caption_mode: bool,
    /// Optional Windows WASAPI render device endpoint ID (`None` = system default output).
    #[serde(default)]
    pub audio_device_id: Option<String>,
    /// Optional target application PID for Windows 10/11 WASAPI Process Loopback isolation
    /// (`PROCESS_LOOPBACK_MODE_INCLUDE_TARGET_PROCESS_TREE`): captures ONLY the chosen window/app
    /// so Discord voice chat and other background apps never bleed into Whisper STT.
    #[serde(default)]
    pub audio_target_pid: Option<u32>,
    /// Human-readable label of the selected audio target app (e.g. `"brave.exe — YouTube"`).
    #[serde(default)]
    pub audio_target_label: Option<String>,
    /// Customizable global hotkeys (default conflict-free `Ctrl+Alt+*`).
    #[serde(default)]
    pub hotkeys: HotkeyConfig,
    /// Source language code (`"auto"`, `"en"`, `"ja"`, `"ru"`, `"de"`, etc.).
    #[serde(default = "default_source_lang")]
    pub source_lang: String,
    /// Target language code (`"tr"`, `"en"`, `"de"`, `"ja"`, `"es"`, `"ar"`, etc.).
    #[serde(default = "default_target_lang")]
    pub target_lang: String,
    /// Desktop UI & status pill display language (`"tr"` or `"en"`).
    #[serde(default = "default_ui_lang")]
    pub ui_lang: String,
    /// BYOK provider selection (API key itself is stored separately in `secrets.json`).
    #[serde(default)]
    pub byok_provider: ByokProvider,
    /// Model name for Gemini / OpenAI / Ollama (e.g. `"gemini-2.5-flash-lite"`, `"gpt-4o-mini"`, `"qwen2.5:3b"`).
    #[serde(default = "default_byok_model")]
    pub byok_model: String,
    /// Custom base endpoint URL (used by OpenAI-compatible or local Ollama).
    #[serde(default = "default_byok_endpoint")]
    pub byok_endpoint: String,
    /// Number of prior translated dialogue lines fed as rolling context in BYOK mode.
    #[serde(default = "default_context_window")]
    pub byok_context_window: usize,
    /// Display monitor index for DXGI Desktop Duplication (0 = primary).
    pub monitor_index: u32,
    /// Optional custom capture region (monitor-local physical pixels) selected via Ctrl+Alt+S.
    #[serde(default)]
    pub capture_region: Option<CaptureRegion>,
    /// Maximum active capture cadence in Hz during motion (drops to 0 FPS when idle).
    pub target_fps: u32,
    /// Minimum pixel movement per frame to classify as active scroll.
    pub scroll_velocity_threshold_px: f32,
    /// Milliseconds the frame must remain steady before firing dirty-region OCR.
    pub settle_delay_ms: u64,
    /// Periodic fallback full-screen verification interval when idle (ms).
    pub idle_rescan_ms: u64,
    /// Maximum cached translations in L1 LRU cache (4096 entries ~= 500 KB RAM).
    pub cache_capacity: usize,
    /// Maximum generated tokens per text block during greedy NMT decoding.
    pub max_decode_tokens: usize,
    /// Number of intra-op CPU threads for ONNX Runtime inference.
    pub nmt_intra_threads: usize,
    /// Unload ONNX sessions from RAM after this many idle seconds without cache misses.
    pub idle_unload_secs: u64,
    /// Enable GPU HLSL optical flow (automatically disabled on software/low-spec adapters).
    pub enable_gpu_optical_flow: bool,
    /// Enable Windows EcoQoS + BELOW_NORMAL priority on background worker threads.
    pub low_impact_scheduling: bool,
    /// When `true`, sets `WDA_NONE` so Discord screen share, OBS, and screenshots can capture
    /// the translated overlay (briefly cloaking capture for ~1 frame during fresh OCR snapshots).
    #[serde(default)]
    pub visible_in_capture: bool,
    /// Minimum auto-fit font size in DIPs.
    pub min_font_size: f32,
    /// Maximum auto-fit font size in DIPs.
    pub max_font_size: f32,
    /// Background fill opacity (0.0..=1.0).
    pub mask_opacity: f32,
    /// Fade-in duration in ms for newly translated blocks.
    pub fade_in_ms: u64,
    /// Directory storing downloaded offline ONNX NMT model files.
    pub model_dir: PathBuf,
    /// Directory storing optional PaddleOCR PP-OCRv5 / MangaOCR ONNX files.
    #[serde(default = "default_ocr_model_dir")]
    pub ocr_model_dir: PathBuf,
    /// Directory storing optional local Whisper-Tiny ONNX audio captioning weights.
    #[serde(default = "default_audio_model_dir")]
    pub audio_model_dir: PathBuf,
    /// Whether the user has explicitly opted in to automatic offline model downloads.
    pub auto_download_model: bool,
    /// Write verbose runtime diagnostics to a bounded rotating file when explicitly enabled.
    #[serde(default)]
    pub diagnostic_logs_enabled: bool,
    /// Preferred OCR BCP-47 language tag (auto-falls back to profile language if missing).
    pub preferred_ocr_lang: String,
    /// Maximum time-to-live (ms) for an unrefreshed block before expiring.
    pub block_ttl_ms: u64,
}

impl Default for AppConfig {
    fn default() -> Self {
        let base_dir = default_app_data_dir();
        let logical_cpus = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(2);
        let nmt_threads = (logical_cpus / 2).clamp(2, 6);

        Self {
            translator_mode: TranslatorMode::Offline,
            ocr_engine: OcrEngineMode::WinRt,
            paddle_high_accuracy_det: false,
            manga_mode: false,
            translate_sfx: default_translate_sfx(),
            glossary: Vec::new(),
            subtitle_mode: false,
            audio_caption_mode: false,
            audio_device_id: None,
            audio_target_pid: None,
            audio_target_label: None,
            hotkeys: HotkeyConfig::default(),
            source_lang: default_source_lang(),
            target_lang: default_target_lang(),
            ui_lang: default_ui_lang(),
            byok_provider: ByokProvider::DeeplFree,
            byok_model: default_byok_model(),
            byok_endpoint: default_byok_endpoint(),
            byok_context_window: default_context_window(),
            monitor_index: 0,
            capture_region: None,
            target_fps: 60,
            scroll_velocity_threshold_px: 2.5,
            settle_delay_ms: 65,
            idle_rescan_ms: 1200,
            cache_capacity: 4_096,
            max_decode_tokens: 128,
            nmt_intra_threads: nmt_threads,
            idle_unload_secs: 45,
            enable_gpu_optical_flow: true,
            low_impact_scheduling: false,
            visible_in_capture: false,
            min_font_size: 9.5,
            max_font_size: 42.0,
            mask_opacity: 1.0,
            fade_in_ms: 80,
            model_dir: base_dir.join("models").join("firefox-en-tr-int8"),
            ocr_model_dir: default_ocr_model_dir(),
            audio_model_dir: default_audio_model_dir(),
            auto_download_model: false,
            diagnostic_logs_enabled: false,
            preferred_ocr_lang: "en-US".to_string(),
            block_ttl_ms: 15_000,
        }
    }
}

impl AppConfig {
    /// Returns the persisted JSON config path (`%LOCALAPPDATA%\velox-overlay\config.json`).
    pub fn config_path() -> PathBuf {
        default_app_data_dir().join("config.json")
    }

    /// Loads `config.json` from disk, migrates legacy defaults, sanitizes bounds, or builds an
    /// auto-tuned hardware profile default on first launch.
    pub fn load_or_default() -> Result<Self, AppError> {
        let path = Self::config_path();
        if !path.exists() {
            let mut cfg = Self::default();
            let profile = crate::hardware::detect_hardware_profile(cfg.monitor_index);
            crate::hardware::apply_hardware_profile(&mut cfg, &profile);
            return Ok(cfg);
        }
        let raw = std::fs::read_to_string(&path)
            .map_err(|e| AppError::Config(format!("failed to read {}: {e}", path.display())))?;
        let mut cfg: Self = serde_json::from_str(&raw)
            .map_err(|e| AppError::Config(format!("failed to parse {}: {e}", path.display())))?;
        // Seamless migration from legacy 459 MB Opus-MT default path to 34 MB Firefox INT8 SSRU.
        let legacy_default = default_app_data_dir()
            .join("models")
            .join("opus-mt-tc-big-en-tr");
        if cfg.model_dir == legacy_default {
            cfg.model_dir = default_app_data_dir()
                .join("models")
                .join("firefox-en-tr-int8");
        }
        // Migrate the old 35ms settle that predated edge-strip scans to the faster stable default,
        // plus the short 20s idle ONNX unload to its current default.
        if cfg.settle_delay_ms <= 45 {
            cfg.settle_delay_ms = 65;
        }
        if cfg.idle_unload_secs == 20 {
            cfg.idle_unload_secs = 180;
        }
        cfg.sanitize();
        Ok(cfg)
    }

    /// Persists the current configuration to `config.json`, creating parent directories as needed.
    pub fn save(&self) -> Result<(), AppError> {
        let path = Self::config_path();
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent).map_err(|e| {
                AppError::Config(format!("failed to create {}: {e}", parent.display()))
            })?;
        }
        let json = serde_json::to_string_pretty(self)
            .map_err(|e| AppError::Config(format!("failed to serialize config: {e}")))?;
        std::fs::write(&path, json)
            .map_err(|e| AppError::Config(format!("failed to write {}: {e}", path.display())))?;
        Ok(())
    }

    /// Clamps numeric thresholds, validates language codes/hotkeys, and prunes invalid glossary entries.
    pub fn sanitize(&mut self) {
        if !is_valid_source_lang(&self.source_lang) {
            self.source_lang = default_source_lang();
        }
        if !is_valid_target_lang(&self.target_lang) {
            self.target_lang = default_target_lang();
        }
        if !matches!(self.ui_lang.as_str(), "tr" | "en") {
            self.ui_lang = default_ui_lang();
        }
        self.hotkeys.sanitize();
        if let Some(reg) = self.capture_region
            && (!reg.to_rect_f().is_valid() || reg.width < 24.0 || reg.height < 24.0)
        {
            self.capture_region = None;
        }
        self.byok_context_window = self.byok_context_window.min(12);
        self.glossary.retain(|entry| {
            !entry.source.trim().is_empty() && !entry.target.trim().is_empty()
        });
        for entry in &mut self.glossary {
            entry.source = entry.source.trim().chars().take(80).collect();
            entry.target = entry.target.trim().chars().take(80).collect();
        }
        self.glossary.truncate(256);
        self.target_fps = self.target_fps.clamp(15, 240);
        self.scroll_velocity_threshold_px = self.scroll_velocity_threshold_px.clamp(0.5, 64.0);
        self.settle_delay_ms = self.settle_delay_ms.clamp(20, 1000);
        self.idle_rescan_ms = self.idle_rescan_ms.clamp(250, 15_000);
        self.cache_capacity = self.cache_capacity.clamp(256, 65_536);
        self.max_decode_tokens = self.max_decode_tokens.clamp(16, 512);
        self.nmt_intra_threads = self.nmt_intra_threads.clamp(1, 8);
        self.idle_unload_secs = self.idle_unload_secs.min(600);
        self.min_font_size = self.min_font_size.clamp(6.0, 24.0);
        self.max_font_size = self.max_font_size.clamp(self.min_font_size, 96.0);
        self.mask_opacity = self.mask_opacity.clamp(0.2, 1.0);
        self.block_ttl_ms = self.block_ttl_ms.clamp(1_000, 120_000);
    }
}

fn default_source_lang() -> String {
    "auto".to_string()
}

fn default_target_lang() -> String {
    "tr".to_string()
}

fn default_ui_lang() -> String {
    "tr".to_string()
}

fn default_byok_model() -> String {
    "gemini-2.5-flash-lite".to_string()
}

fn default_byok_endpoint() -> String {
    "http://localhost:11434/v1/chat/completions".to_string()
}

fn default_context_window() -> usize {
    5
}

fn default_translate_sfx() -> bool {
    true
}

fn default_ocr_model_dir() -> PathBuf {
    default_app_data_dir().join("ocr-models").join("ppocr-v5")
}

fn default_audio_model_dir() -> PathBuf {
    default_app_data_dir().join("audio-models")
}

/// Returns the root application data directory (`%LOCALAPPDATA%\velox-overlay` on Windows).
pub fn default_app_data_dir() -> PathBuf {
    if let Ok(local_app_data) = std::env::var("LOCALAPPDATA") {
        PathBuf::from(local_app_data).join("velox-overlay")
    } else {
        PathBuf::from(".").join(".velox-overlay")
    }
}
