//! # Velox Overlay (`velox-overlay`)
//!
//! Hardware-agnostic Windows 10/11 native screen, manga/webtoon, game subtitle, and live local
//! audio translator written in Rust.
//!
//! ## High-Level Pipeline
//!
//! ```text
//!  DXGI Desktop Duplication (clean pixels via WDA_EXCLUDEFROMCAPTURE / 2-VSync OBS cloak)
//!       │
//!       ▼
//!  Capture & Motion Loop (`capture::dxgi` + `capture::gpu_flow` + `capture::win_event`)
//!       │  1px 8-strip HLSL optical flow (60-240+ Hz) & clean-frame change verification
//!       ├──► Zero-redraw scroll offset -> DirectComposition UI thread (`overlay::renderer`)
//!       │
//!       ▼  ScanJob (bounded channel, capacity 1)
//!  Async OCR & Translation Worker (`app::ocr_nmt_worker_loop`)
//!       │  1. OCR: WinRT / PaddleOCR PP-OCRv5 ONNX / MangaOCR ViT+BERT / Hybrid (`ocr::*`)
//!       │  2. Line & Bubble Merging + Comic Cleanup + SFX Filter (`ocr::merger`)
//!       │  3. L1 `xxh3_64` Cache + Glossary + Translation (`translate::*`)
//!       │     - Offline INT8 ONNX (32 packs / 272 pairs via 2-hop EN pivot)
//!       │     - Ultra-Lite HTTPS (batched + MyMemory fallback)
//!       │     - Context-Aware BYOK (DeepL, Gemini, OpenAI, Local Ollama)
//!       ▼  ScanResult waves (Wave 1 fast paint -> authoritative final wave + recovery guard)
//!  ScrollTracker Reconciliation (`capture::tracker`)
//!       │  Geometry hysteresis, overlap dedup, unscanned-gap & clipped-edge tracking
//!       ▼  Immutable `OverlayScene` snapshot + Condvar wake (0% idle GPU)
//!  DirectComposition + Direct2D + DirectWrite Renderer (`overlay::renderer`)
//! ```
//!
//! ## Threading & Ownership Invariants
//!
//! - **UI / Render Thread (`overlay::window`, `overlay::renderer`)**: Owns the click-through
//!   Win32 `HWND`, DirectComposition visual tree, Direct2D context, and DirectWrite layouts.
//!   Wakes strictly on `Condvar` events (`0.0%` GPU when static).
//! - **Capture / Flow Thread (`capture::dxgi`, `capture::gpu_flow`, `capture::tracker`)**: Owns
//!   `IDXGIOutputDuplication` and the D3D11 compute shaders (`motion_and_color.hlsl`).
//! - **OCR + NMT + Whisper Worker (`app::worker`, `ocr::*`, `translate::*`, `audio::whisper_onnx`)**:
//!   Runs asynchronous OCR, text merging, translation waves, and optional Whisper STT off the UI
//!   and capture threads so screen scrolling never stalls.
//! - **WinEvent / Raw Input Thread (`capture::win_event`)**: Tracks wheel input, middle-click
//!   autoscroll (`⇕`), and foreground editable focus exclusions.
//! - **WASAPI Loopback Thread (`audio::wasapi`)**: Optional 16 kHz per-application process-tree
//!   audio capture feeding `audio::whisper_onnx`.
//!
//! For a full walkthrough of every file, channel, and extension point, see `docs/CODEBASE_GUIDE.md`.

/// Main multi-threaded overlay runtime orchestrating UI, capture, OCR/NMT, and audio threads.
pub mod app;
/// 100% local system/per-app WASAPI loopback audio capture, mel spectrogram, and Whisper-Tiny ONNX.
pub mod audio;
/// Windows Registry (`HKCU\...\Run`) startup registration helper.
pub mod autostart;
/// Lock-free / mutex-guarded L1 `xxh3_64` whitespace-normalized LRU translation cache.
pub mod cache;
/// DXGI Desktop Duplication, HLSL optical flow, WinEvent hooks, multi-monitor enumeration, and `ScrollTracker`.
pub mod capture;
/// Persisted `AppConfig` schema (`config.json`), reading modes, glossary entries, and sanitization.
pub mod config;
/// Thread-safe runtime controller bridged to the Tauri v2 desktop Control Center (`src-tauri`).
pub mod controller;
/// Typed error hierarchy (`AppError`, `CaptureError`, `OcrError`, `TranslateError`, `RenderError`).
pub mod error;
/// Automatic CPU, GPU, VRAM, RAM, and refresh-rate profiler for hardware-agnostic tuning.
pub mod hardware;
/// Global shortcut parsing, normalization, deduplication, and `Ctrl+Alt+*` conflict-free defaults.
pub mod hotkeys;
/// Supported language catalog (20 entries), Unicode script classification, and DirectWrite locales.
pub mod lang;
/// Universal 19-language same-language guard and lightweight script/stopword language detector.
pub mod lang_detect;
/// Local-time structured logging formatter and target-scoped filter presets.
pub mod logging;
/// Local OCR backends (WinRT, PaddleOCR PP-OCRv5, MangaOCR ViT+BERT, Hybrid) and bubble/paragraph merger.
pub mod ocr;
/// Process-wide shared ONNX Runtime environment singleton (prevents duplicate ORT thread pools).
pub mod ort_env;
/// Click-through DirectComposition overlay window, Direct2D/DirectWrite renderer, and region selector.
pub mod overlay;
/// Translation backends (Offline Firefox/Opus-MT INT8, UltraLite, BYOK/Ollama), downloader, and glossary wrapper.
pub mod translate;
/// Shared geometry (`RectF`), WCAG contrast color (`RgbaColor`), motion, OCR, and scene snapshot types.
pub mod types;
