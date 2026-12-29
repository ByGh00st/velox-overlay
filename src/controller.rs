use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicIsize, Ordering};
use std::thread::{self, JoinHandle};
use std::time::Instant;

use parking_lot::{Mutex, RwLock};
use serde::Serialize;

use crate::app::{OverlayControlSignals, run_overlay_with_signals};
use crate::audio::wasapi::{
    AudioDeviceInfo, AudioTargetWindow, list_audio_target_windows, list_render_audio_devices,
};
use crate::audio::whisper_onnx::{
    WhisperModelPaths, delete_whisper_model, ensure_whisper_model_with_progress,
};
use crate::autostart::{is_autostart_enabled, set_autostart_enabled};
use crate::capture::monitors::{MonitorDescriptor, list_monitors};
use crate::config::{AppConfig, ByokProvider, CaptureRegion, TranslatorMode};
use crate::error::AppError;
use crate::hardware::{HardwareProfile, apply_hardware_profile, detect_hardware_profile};
use crate::lang::is_offline_pair_supported;
use crate::ocr::OcrBackend;
use crate::ocr::manga_ocr::{MangaOcrPaths, ensure_manga_ocr_model_with_det};
use crate::ocr::onnx_ocr::{
    PaddlePackPaths, ensure_paddle_ocr_pack_with_det, paddle_pack_for_lang,
};
use crate::ocr::winrt::WinRtOcrBackend;
use crate::overlay::region_selector::select_screen_region;
use crate::translate::Translator;
use crate::translate::byok::{ByokKeyStatus, ByokSecretStore, ContextAwareByokTranslator};
use crate::translate::downloader::{
    DownloadProgressEvent, ModelFormat, OfflinePairInfo, OfflineRoute, delete_firefox_pair_model,
    ensure_en_tr_model, ensure_firefox_pair_model, find_firefox_pair, is_firefox_pair_installed,
    is_offline_route_ready, list_firefox_pair_statuses, models_root_dir, resolve_offline_route,
};
use crate::translate::marian_onnx::{MultiPairOfflineTranslator, current_working_set_mb};
use crate::translate::ultra_lite::UltraLiteTranslator;
use crate::types::{RectF, TelemetryCounters};

#[derive(Debug, Clone, Serialize)]
pub struct EngineStatusDto {
    pub running: bool,
    pub visible: bool,
    pub paused: bool,
    pub subtitle_mode: bool,
    pub audio_caption_mode: bool,
    pub ram_mb: f64,
    pub active_blocks: u64,
    pub cache_hits: u64,
    pub cache_misses: u64,
    pub last_ocr_ms: u64,
    pub last_nmt_ms: u64,
    pub last_flow_us: u64,
    pub render_fps: f32,
    pub active_ocr_lang: String,
    pub active_engine: String,
    pub offline_model_ready: bool,
    pub offline_pair_supported: bool,
    pub session_online_fallback: bool,
    pub offline_route_kind: String,
    pub offline_route_label: String,
    pub offline_missing_pairs: Vec<String>,
    pub paddle_ocr_ready: bool,
    pub paddle_ocr_pack: String,
    pub manga_ocr_ready: bool,
    pub whisper_model_ready: bool,
    pub autostart_enabled: bool,
    pub active_region: Option<CaptureRegion>,
    pub byok_key_status: ByokKeyStatus,
    pub last_error: Option<String>,
}

#[derive(Debug, Clone, Serialize)]
pub struct PreviewTranslationDto {
    pub source: String,
    pub translated: String,
    pub latency_ms: u64,
    pub engine: String,
    pub ram_mb: f64,
}

/// Thread-safe runtime controller embedded in the Tauri v2 backend so the desktop UI can
/// start, stop, pause, switch languages/modes, and stream live telemetry with zero overhead.
pub struct OverlayController {
    config: RwLock<AppConfig>,
    running: Arc<AtomicBool>,
    visible: Arc<AtomicBool>,
    paused: Arc<AtomicBool>,
    subtitle_mode: Arc<AtomicBool>,
    audio_caption_mode: Arc<AtomicBool>,
    force_rescan: Arc<AtomicBool>,
    excluded_host_hwnd: Arc<AtomicIsize>,
    active_region: Arc<RwLock<Option<RectF>>>,
    telemetry: Arc<TelemetryCounters>,
    active_ocr_lang: Arc<RwLock<String>>,
    active_engine: Arc<RwLock<String>>,
    last_error: Arc<RwLock<Option<String>>>,
    session_online_fallback: AtomicBool,
    lifecycle_lock: Mutex<()>,
    engine_thread: Mutex<Option<JoinHandle<()>>>,
    model_download_lock: Mutex<()>,
    /// Bounded preview cache holding at most 1 active route (max 1 pair for Direct, 2 for Pivot).
    preview_offline_cache: Mutex<Option<(String, Arc<MultiPairOfflineTranslator>)>>,
}

impl OverlayController {
    /// Initializes a stopped controller by loading `config.json` and probing the active WinRT OCR pack.
    pub fn new() -> Self {
        let cfg = AppConfig::load_or_default().unwrap_or_default();
        let initial_ocr = WinRtOcrBackend::new_for_pair(
            &cfg.source_lang,
            &cfg.target_lang,
            &cfg.preferred_ocr_lang,
        )
        .map(|o| o.language_tag().to_string())
        .unwrap_or_else(|_| "yok".to_string());

        let initial_region = cfg.capture_region.map(CaptureRegion::to_rect_f);
        let initial_subtitle = cfg.subtitle_mode;
        let initial_audio = cfg.audio_caption_mode;

        Self {
            config: RwLock::new(cfg),
            running: Arc::new(AtomicBool::new(false)),
            visible: Arc::new(AtomicBool::new(true)),
            paused: Arc::new(AtomicBool::new(false)),
            subtitle_mode: Arc::new(AtomicBool::new(initial_subtitle)),
            audio_caption_mode: Arc::new(AtomicBool::new(initial_audio)),
            force_rescan: Arc::new(AtomicBool::new(false)),
            excluded_host_hwnd: Arc::new(AtomicIsize::new(0)),
            active_region: Arc::new(RwLock::new(initial_region)),
            telemetry: Arc::new(TelemetryCounters::default()),
            active_ocr_lang: Arc::new(RwLock::new(initial_ocr)),
            active_engine: Arc::new(RwLock::new("Beklemede".to_string())),
            last_error: Arc::new(RwLock::new(None)),
            session_online_fallback: AtomicBool::new(false),
            lifecycle_lock: Mutex::new(()),
            engine_thread: Mutex::new(None),
            model_download_lock: Mutex::new(()),
            preview_offline_cache: Mutex::new(None),
        }
    }

    /// Registers the host desktop Control Center's native Win32 HWND so live OCR never
    /// self-captures or overlays its own UI window.
    pub fn set_excluded_host_hwnd(&self, raw_hwnd: isize) {
        self.excluded_host_hwnd.store(raw_hwnd, Ordering::Release);
    }

    /// Returns `true` while the native overlay engine thread is running.
    pub fn is_running(&self) -> bool {
        self.running.load(Ordering::Acquire)
    }

    /// Returns a cloned snapshot of the current persisted [`AppConfig`].
    pub fn config(&self) -> AppConfig {
        self.config.read().clone()
    }

    /// Sanitizes, saves, and applies a new [`AppConfig`], restarting the engine only if engine-relevant settings changed.
    pub fn update_config(&self, mut next: AppConfig) -> Result<AppConfig, AppError> {
        let _lifecycle = self.lifecycle_lock.lock();
        let previous = self.config.read().clone();
        let previous_monitor = previous.monitor_index;
        let was_running = self.running.load(Ordering::Acquire);
        let was_visible = self.visible.load(Ordering::Acquire);
        let was_paused = self.paused.load(Ordering::Acquire);
        if next.monitor_index != previous_monitor {
            // A selected region uses monitor-local coordinates; it cannot be reused safely
            // after switching to a different display.
            next.capture_region = None;
        }
        next.sanitize();
        if next.translator_mode != previous.translator_mode
            || next.source_lang != previous.source_lang
            || next.target_lang != previous.target_lang
        {
            self.session_online_fallback.store(false, Ordering::Release);
        }
        next.save()?;
        *self.active_region.write() = next.capture_region.map(CaptureRegion::to_rect_f);
        self.subtitle_mode
            .store(next.subtitle_mode, Ordering::Release);
        self.audio_caption_mode
            .store(next.audio_caption_mode, Ordering::Release);
        *self.config.write() = next.clone();
        if let Some((_, prev)) = self.preview_offline_cache.lock().take() {
            prev.unload_now();
        }

        if was_running && needs_engine_restart(&previous, &next) {
            self.stop_engine();
            self.start_with_state(was_visible, was_paused)?;
        }
        Ok(next)
    }

    /// Starts the native overlay engine thread with overlay visibility enabled.
    pub fn start(&self) -> Result<(), AppError> {
        let _lifecycle = self.lifecycle_lock.lock();
        self.start_with_state(true, false)
    }

    fn start_with_state(&self, visible: bool, paused: bool) -> Result<(), AppError> {
        let mut slot = self.engine_thread.lock();
        if self.running.load(Ordering::Acquire) && slot.is_some() {
            return Ok(());
        }
        // Join any finished previous thread cleanly.
        if let Some(prev) = slot.take() {
            let _ = prev.join();
        }

        // Reclaim any cached preview ONNX sessions before starting the live overlay so we
        // never hold duplicate encoder/decoder sessions in RAM simultaneously.
        if let Some((_, prev_preview)) = self.preview_offline_cache.lock().take() {
            prev_preview.unload_now();
        }

        let mut cfg = self.config.read().clone();
        if self.session_online_fallback.load(Ordering::Acquire)
            && cfg.translator_mode == TranslatorMode::Offline
        {
            cfg.translator_mode = TranslatorMode::UltraLite;
        }
        self.running.store(true, Ordering::Release);
        self.visible.store(visible, Ordering::Release);
        self.paused.store(paused, Ordering::Release);
        self.subtitle_mode
            .store(cfg.subtitle_mode, Ordering::Release);
        self.audio_caption_mode
            .store(cfg.audio_caption_mode, Ordering::Release);
        *self.last_error.write() = None;

        let signals = OverlayControlSignals {
            running: Arc::clone(&self.running),
            enabled: Arc::clone(&self.visible),
            paused: Arc::clone(&self.paused),
            subtitle_mode: Arc::clone(&self.subtitle_mode),
            audio_caption_mode: Arc::clone(&self.audio_caption_mode),
            force_rescan: Arc::clone(&self.force_rescan),
            excluded_host_hwnd: Arc::clone(&self.excluded_host_hwnd),
            active_region: Arc::clone(&self.active_region),
            telemetry: Arc::clone(&self.telemetry),
            active_ocr_lang: Arc::clone(&self.active_ocr_lang),
            active_engine: Arc::clone(&self.active_engine),
            last_error: Arc::clone(&self.last_error),
            with_tray_icon: false, // Tauri manages the desktop window/tray surface.
        };
        let running_flag = Arc::clone(&self.running);
        let err_slot = Arc::clone(&self.last_error);

        let handle = thread::Builder::new()
            .name("velox-engine-host".to_string())
            .spawn(move || {
                let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    run_overlay_with_signals(cfg, signals)
                }));
                match outcome {
                    Ok(Ok(())) => {}
                    Ok(Err(err)) => {
                        tracing::error!(error = %err, "overlay engine exited with error");
                        *err_slot.write() = Some(err.to_string());
                    }
                    Err(panic_payload) => {
                        let msg = panic_payload
                            .downcast_ref::<&str>()
                            .map(|s| (*s).to_string())
                            .or_else(|| panic_payload.downcast_ref::<String>().cloned())
                            .unwrap_or_else(|| "unexpected internal engine panic".to_string());
                        tracing::error!(panic = %msg, "overlay engine panic caught safely");
                        *err_slot.write() = Some(format!("Motor beklenmedik hata verdi: {msg}"));
                    }
                }
                running_flag.store(false, Ordering::Release);
            })
            .map_err(|e| {
                self.running.store(false, Ordering::Release);
                AppError::Config(format!("failed to spawn engine host: {e}"))
            })?;

        *slot = Some(handle);
        Ok(())
    }

    /// Stops the active overlay engine thread and clears session fallback overrides.
    pub fn stop(&self) {
        let _lifecycle = self.lifecycle_lock.lock();
        self.session_online_fallback.store(false, Ordering::Release);
        self.stop_engine();
    }

    fn stop_engine(&self) {
        self.running.store(false, Ordering::Release);
        if let Some(handle) = self.engine_thread.lock().take() {
            let _ = handle.join();
        }
        *self.active_engine.write() = "Beklemede".to_string();
        self.telemetry.active_blocks.store(0, Ordering::Relaxed);
    }

    /// Applies the user's explicit one-session choice to use Ultra-Lite while preserving the
    /// saved Offline preference. The override remains until Stop or a route/mode change.
    pub fn use_online_fallback_for_session(&self) -> Result<(), AppError> {
        let _lifecycle = self.lifecycle_lock.lock();
        self.session_online_fallback.store(true, Ordering::Release);
        if self.running.load(Ordering::Acquire) {
            let visible = self.visible.load(Ordering::Acquire);
            let paused = self.paused.load(Ordering::Acquire);
            self.stop_engine();
            self.start_with_state(visible, paused)?;
        }
        Ok(())
    }

    /// Toggles live overlay visibility on or off without tearing down capture threads.
    pub fn toggle_visible(&self) -> bool {
        let next = !self.visible.load(Ordering::Acquire);
        self.visible.store(next, Ordering::Release);
        next
    }

    /// Toggles pause/resume state for screen tracking and OCR scans.
    pub fn toggle_paused(&self) -> bool {
        let next = !self.paused.load(Ordering::Acquire);
        self.paused.store(next, Ordering::Release);
        next
    }

    /// Signals the capture thread to abort any in-flight scan and perform a fresh full-viewport scan.
    pub fn request_rescan(&self) {
        self.force_rescan.store(true, Ordering::Release);
    }

    /// Collects live engine telemetry, model readiness, OCR status, and recent errors for the UI.
    pub fn status(&self) -> EngineStatusDto {
        let cfg = self.config.read().clone();
        let snap = self.telemetry.snapshot();
        let route = resolve_offline_route(&cfg.source_lang, &cfg.target_lang);
        let offline_pair = is_offline_pair_supported(&cfg.source_lang, &cfg.target_lang);
        let offline_ready =
            is_offline_route_ready(&cfg.model_dir, &cfg.source_lang, &cfg.target_lang);
        let root = models_root_dir(&cfg.model_dir);
        let (offline_route_kind, offline_route_label, offline_missing_pairs) = match &route {
            OfflineRoute::Direct { pair } => {
                let mut parts = pair.split('-');
                let s = parts.next().unwrap_or("en");
                let d = parts.next().unwrap_or("tr");
                let missing = if offline_ready {
                    Vec::new()
                } else {
                    vec![pair.clone()]
                };
                let prefix = match find_firefox_pair(pair).map(|p| p.format) {
                    Some(ModelFormat::OpusMtInt8) => "Opus-MT INT8",
                    _ => "Firefox INT8",
                };
                (
                    "direct".to_string(),
                    format!("{prefix} ({s} → {d})"),
                    missing,
                )
            }
            OfflineRoute::Pivot { hop1, hop2 } => {
                let s = hop1.split('-').next().unwrap_or(&cfg.source_lang);
                let d = hop2.split('-').nth(1).unwrap_or(&cfg.target_lang);
                let mut missing = Vec::new();
                if !is_firefox_pair_installed(&root, hop1) {
                    missing.push(hop1.clone());
                }
                if !is_firefox_pair_installed(&root, hop2) {
                    missing.push(hop2.clone());
                }
                let both_firefox = find_firefox_pair(hop1)
                    .is_some_and(|p| p.format == ModelFormat::FirefoxBergamotInt8)
                    && find_firefox_pair(hop2)
                        .is_some_and(|p| p.format == ModelFormat::FirefoxBergamotInt8);
                let prefix = if both_firefox {
                    "Firefox INT8 Pivot"
                } else {
                    "Local INT8 Pivot"
                };
                (
                    "pivot".to_string(),
                    format!("{prefix} ({s} → en → {d})"),
                    missing,
                )
            }
            OfflineRoute::Unsupported => (
                "unsupported".to_string(),
                "Online Fallback".to_string(),
                Vec::new(),
            ),
        };
        let paddle_pack = paddle_pack_for_lang(&cfg.source_lang);
        let paddle_ready = PaddlePackPaths::for_pack_with_det(
            &cfg.ocr_model_dir,
            paddle_pack,
            cfg.paddle_high_accuracy_det,
        )
        .is_ready();
        let manga_ready =
            MangaOcrPaths::from_dir_with_det(&cfg.ocr_model_dir, cfg.paddle_high_accuracy_det)
                .is_ready();
        let whisper_ready = WhisperModelPaths::from_dir(&cfg.audio_model_dir).is_ready();
        let autostart = is_autostart_enabled();
        let active_region = self.active_region.read().map(CaptureRegion::from_rect_f);
        let byok_key_status = ByokSecretStore::status(cfg.byok_provider);

        EngineStatusDto {
            running: self.running.load(Ordering::Acquire),
            visible: self.visible.load(Ordering::Acquire),
            paused: self.paused.load(Ordering::Acquire),
            subtitle_mode: self.subtitle_mode.load(Ordering::Acquire),
            audio_caption_mode: self.audio_caption_mode.load(Ordering::Acquire),
            ram_mb: current_working_set_mb(),
            active_blocks: snap.active_blocks,
            cache_hits: snap.cache_hits,
            cache_misses: snap.cache_misses,
            last_ocr_ms: snap.last_ocr_ms,
            last_nmt_ms: snap.last_nmt_ms,
            last_flow_us: snap.last_flow_us,
            render_fps: snap.render_fps,
            active_ocr_lang: self.active_ocr_lang.read().clone(),
            active_engine: self.active_engine.read().clone(),
            offline_model_ready: offline_ready,
            offline_pair_supported: offline_pair,
            session_online_fallback: self.session_online_fallback.load(Ordering::Acquire),
            offline_route_kind,
            offline_route_label,
            offline_missing_pairs,
            paddle_ocr_ready: paddle_ready,
            paddle_ocr_pack: paddle_pack.to_string(),
            manga_ocr_ready: manga_ready,
            whisper_model_ready: whisper_ready,
            autostart_enabled: autostart,
            active_region,
            byok_key_status,
            last_error: self.last_error.read().clone(),
        }
    }

    /// Runs a single text translation preview using the configured engine and active glossary.
    pub fn translate_preview(
        &self,
        text: &str,
        source_override: Option<&str>,
        target_override: Option<&str>,
    ) -> Result<PreviewTranslationDto, AppError> {
        let cfg = self.config.read().clone();
        let src = source_override.unwrap_or(&cfg.source_lang);
        let dst = target_override.unwrap_or(&cfg.target_lang);

        let t0 = Instant::now();
        let (translated, engine) = match cfg.translator_mode {
            TranslatorMode::Offline => {
                let route = resolve_offline_route(src, dst);
                let ready = is_offline_route_ready(&cfg.model_dir, src, dst);
                if !route.is_supported() {
                    return Err(AppError::Config(format!(
                        "No offline pack supports {src} -> {dst}. Choose Ultra-Lite or BYOK Ollama first."
                    )));
                }
                if !ready && !cfg.auto_download_model {
                    return Err(AppError::Config(format!(
                        "Offline pack for {src} -> {dst} is missing. Download it or enable automatic offline downloads first."
                    )));
                }
                if !ready && cfg.auto_download_model {
                    let loaded = Arc::new(MultiPairOfflineTranslator::load_for_pair(
                        &cfg.model_dir,
                        src,
                        dst,
                        true,
                        cfg.nmt_intra_threads,
                        cfg.max_decode_tokens,
                    )?);
                    let wrapped = crate::translate::GlossaryTranslator::wrap(
                        loaded.clone(),
                        cfg.glossary.clone(),
                    );
                    let out = wrapped.translate_one(text)?;
                    let label = loaded.model_name().to_string();
                    (out, label)
                } else {
                    let cache_key = format!(
                        "{}->{}:{}",
                        src.to_ascii_lowercase(),
                        dst.to_ascii_lowercase(),
                        cfg.model_dir.display()
                    );
                    let local = {
                        let mut guard = self.preview_offline_cache.lock();
                        if let Some((k, existing)) = guard.as_ref()
                            && k == &cache_key
                        {
                            Arc::clone(existing)
                        } else {
                            if let Some((_, old)) = guard.take() {
                                old.unload_now();
                            }
                            let loaded = Arc::new(MultiPairOfflineTranslator::load_for_pair(
                                &cfg.model_dir,
                                src,
                                dst,
                                cfg.auto_download_model,
                                cfg.nmt_intra_threads,
                                cfg.max_decode_tokens,
                            )?);
                            *guard = Some((cache_key, Arc::clone(&loaded)));
                            loaded
                        }
                    };
                    let wrapped = crate::translate::GlossaryTranslator::wrap(
                        local.clone(),
                        cfg.glossary.clone(),
                    );
                    let out = wrapped.translate_one(text)?;
                    let label = local.model_name().to_string();
                    (out, label)
                }
            }
            TranslatorMode::Byok => {
                let key = ByokSecretStore::get_key(cfg.byok_provider);
                let byok = ContextAwareByokTranslator::new_with_options(
                    cfg.byok_provider,
                    key,
                    cfg.byok_endpoint.clone(),
                    cfg.byok_model.clone(),
                    src.to_string(),
                    dst.to_string(),
                    cfg.manga_mode,
                    cfg.translate_sfx,
                    cfg.glossary.clone(),
                    cfg.byok_context_window,
                )?;
                let wrapped =
                    crate::translate::GlossaryTranslator::wrap(Arc::new(byok), cfg.glossary.clone());
                let out = wrapped.translate_one(text)?;
                (out, wrapped.model_name().to_string())
            }
            TranslatorMode::UltraLite => {
                let lite = UltraLiteTranslator::new(src, dst);
                let wrapped =
                    crate::translate::GlossaryTranslator::wrap(Arc::new(lite), cfg.glossary.clone());
                let out = wrapped.translate_one(text)?;
                (out, wrapped.model_name().to_string())
            }
        };

        Ok(PreviewTranslationDto {
            source: text.to_string(),
            translated,
            latency_ms: t0.elapsed().as_millis() as u64,
            engine,
            ram_mb: current_working_set_mb(),
        })
    }

    /// Lists all 32 supported offline INT8 language packs along with local install status and disk size.
    pub fn list_offline_pairs(&self) -> Vec<OfflinePairInfo> {
        let cfg = self.config.read().clone();
        list_firefox_pair_statuses(&cfg.model_dir)
    }

    /// Downloads and SHA-256 verifies a specific offline INT8 pack, seamlessly upgrading a running engine.
    pub fn download_offline_pair(
        &self,
        pair_id: &str,
        on_progress: Option<&(dyn Fn(DownloadProgressEvent) + Send + Sync)>,
    ) -> Result<OfflinePairInfo, AppError> {
        let _download_guard = self.model_download_lock.lock();
        let cfg = self.config.read().clone();
        ensure_firefox_pair_model(&cfg.model_dir, pair_id, true, on_progress)?;
        if let Some((_, prev)) = self.preview_offline_cache.lock().take() {
            prev.unload_now();
        }
        // If the overlay is currently running on online fallback for this newly installed pair,
        // restart seamlessly so it immediately upgrades to 100% local INT8 inference.
        let was_running = self.running.load(Ordering::Acquire);
        let was_visible = self.visible.load(Ordering::Acquire);
        let was_paused = self.paused.load(Ordering::Acquire);
        if was_running
            && cfg.translator_mode == TranslatorMode::Offline
            && is_offline_route_ready(&cfg.model_dir, &cfg.source_lang, &cfg.target_lang)
        {
            self.session_online_fallback.store(false, Ordering::Release);
            self.stop_engine();
            let _ = self.start_with_state(was_visible, was_paused);
        }
        list_firefox_pair_statuses(&cfg.model_dir)
            .into_iter()
            .find(|p| p.pair_id.eq_ignore_ascii_case(pair_id))
            .ok_or_else(|| AppError::Config(format!("unknown offline pair: {pair_id}")))
    }

    /// Downloads all offline INT8 pack(s) required for the currently selected `source_lang -> target_lang` route.
    pub fn download_active_offline_route(
        &self,
        on_progress: Option<&(dyn Fn(DownloadProgressEvent) + Send + Sync)>,
    ) -> Result<Vec<String>, AppError> {
        let _download_guard = self.model_download_lock.lock();
        let cfg = self.config.read().clone();
        let route = resolve_offline_route(&cfg.source_lang, &cfg.target_lang);
        let required: Vec<String> = route
            .required_pairs()
            .into_iter()
            .map(ToString::to_string)
            .collect();
        if required.is_empty() {
            return Err(AppError::Config(format!(
                "no offline translation route is available for {} -> {}",
                cfg.source_lang, cfg.target_lang
            )));
        }
        for pair_id in &required {
            ensure_firefox_pair_model(&cfg.model_dir, pair_id, true, on_progress)?;
        }
        if let Some((_, prev)) = self.preview_offline_cache.lock().take() {
            prev.unload_now();
        }
        let was_running = self.running.load(Ordering::Acquire);
        let was_visible = self.visible.load(Ordering::Acquire);
        let was_paused = self.paused.load(Ordering::Acquire);
        if cfg.translator_mode == TranslatorMode::Offline {
            self.session_online_fallback.store(false, Ordering::Release);
            if was_running {
                self.stop_engine();
            }
            self.start_with_state(was_visible, was_paused)?;
        }
        Ok(required)
    }

    /// Deletes an installed offline INT8 pack from disk, stopping and restarting the engine if in use.
    pub fn delete_offline_pair(&self, pair_id: &str) -> Result<bool, AppError> {
        let _download_guard = self.model_download_lock.lock();
        let cfg = self.config.read().clone();
        if let Some((_, prev)) = self.preview_offline_cache.lock().take() {
            prev.unload_now();
        }
        let was_running = self.running.load(Ordering::Acquire);
        let was_visible = self.visible.load(Ordering::Acquire);
        let was_paused = self.paused.load(Ordering::Acquire);
        let route = resolve_offline_route(&cfg.source_lang, &cfg.target_lang);
        let active_uses_pair = was_running
            && cfg.translator_mode == TranslatorMode::Offline
            && route
                .required_pairs()
                .iter()
                .any(|p| p.eq_ignore_ascii_case(pair_id));
        if active_uses_pair {
            self.stop_engine();
        }
        let deleted = delete_firefox_pair_model(&cfg.model_dir, pair_id)?;
        if active_uses_pair {
            let _ = self.start_with_state(was_visible, was_paused);
        }
        Ok(deleted)
    }

    /// Convenience wrapper downloading the active offline route without progress callbacks.
    pub fn download_offline_model(&self) -> Result<String, AppError> {
        let downloaded = self.download_active_offline_route(None)?;
        Ok(downloaded.join(", "))
    }

    /// Downloads the PaddleOCR PP-OCRv5 detector and recognizer pack matching `cfg.source_lang`.
    pub fn download_paddle_ocr_pack(&self) -> Result<String, AppError> {
        let _download_guard = self.model_download_lock.lock();
        let cfg = self.config.read().clone();
        let paths = ensure_paddle_ocr_pack_with_det(
            &cfg.ocr_model_dir,
            &cfg.source_lang,
            true,
            cfg.paddle_high_accuracy_det,
        )?;
        Ok(paths.pack_name)
    }

    /// One-click per-language installer: downloads the matching PaddleOCR ONNX pack for
    /// `lang_code` (no admin elevation required) and ensures local EN→TR NMT weights when applicable.
    pub fn install_language_pack(&self, lang_code: &str) -> Result<String, AppError> {
        let _download_guard = self.model_download_lock.lock();
        let cfg = self.config.read().clone();
        let paths = ensure_paddle_ocr_pack_with_det(
            &cfg.ocr_model_dir,
            lang_code,
            true,
            cfg.paddle_high_accuracy_det,
        )?;
        if lang_code.eq_ignore_ascii_case("en") || lang_code.eq_ignore_ascii_case("tr") {
            let _ = ensure_en_tr_model(&cfg.model_dir, true)?;
        }
        Ok(paths.pack_name)
    }

    /// Downloads English OCR + local EN→TR translation models, configures the matching pair,
    /// and starts the overlay so the user can recover from remote translation rate limits.
    pub fn setup_local_english_to_turkish(&self) -> Result<EngineStatusDto, AppError> {
        let _download_guard = self.model_download_lock.lock();
        let mut cfg = self.config.read().clone();
        ensure_paddle_ocr_pack_with_det(
            &cfg.ocr_model_dir,
            "en",
            true,
            cfg.paddle_high_accuracy_det,
        )?;
        ensure_en_tr_model(&cfg.model_dir, true)?;

        configure_local_english_to_turkish(&mut cfg);
        self.update_config(cfg)?;
        self.start()?;
        Ok(self.status())
    }

    /// Downloads quantized MangaOCR (ViT encoder + BERT decoder + vocab) and its shared DBNet detector.
    pub fn download_manga_ocr_model(&self) -> Result<String, AppError> {
        let _download_guard = self.model_download_lock.lock();
        let cfg = self.config.read().clone();
        let paths = ensure_manga_ocr_model_with_det(
            &cfg.ocr_model_dir,
            true,
            cfg.paddle_high_accuracy_det,
        )?;
        Ok(paths.encoder_onnx.display().to_string())
    }

    /// Downloads SHA-256 verified Whisper-Tiny ONNX weights for local WASAPI live audio captions.
    pub fn download_whisper_model(
        &self,
        on_progress: Option<&(dyn Fn(DownloadProgressEvent) + Send + Sync)>,
    ) -> Result<String, AppError> {
        let _download_guard = self.model_download_lock.lock();
        let cfg = self.config.read().clone();
        let paths = ensure_whisper_model_with_progress(&cfg.audio_model_dir, true, on_progress)?;
        *self.last_error.write() = None;
        Ok(paths.encoder_onnx.display().to_string())
    }

    /// Deletes downloaded Whisper-Tiny ONNX weights from disk, pausing audio captioning if active.
    pub fn delete_whisper_model(&self) -> Result<bool, AppError> {
        let _download_guard = self.model_download_lock.lock();
        let cfg = self.config.read().clone();
        let was_running = self.running.load(Ordering::Acquire);
        let was_visible = self.visible.load(Ordering::Acquire);
        let was_paused = self.paused.load(Ordering::Acquire);
        let active_audio = was_running && self.audio_caption_mode.load(Ordering::Acquire);
        if active_audio {
            self.stop_engine();
        }
        let deleted = delete_whisper_model(&cfg.audio_model_dir)?;
        if active_audio {
            let _ = self.start_with_state(was_visible, was_paused);
        }
        Ok(deleted)
    }

    /// Enumerates active Windows WASAPI audio playback endpoints for system loopback capture.
    pub fn list_audio_devices(&self) -> Vec<AudioDeviceInfo> {
        list_render_audio_devices()
    }

    /// Enumerates visible top-level windows eligible for per-application WASAPI Process Loopback isolation.
    pub fn list_audio_windows(&self) -> Vec<AudioTargetWindow> {
        list_audio_target_windows()
    }

    /// Registers or removes Velox Overlay from the current user's Windows startup registry key.
    pub fn set_autostart(&self, enabled: bool) -> Result<bool, AppError> {
        set_autostart_enabled(enabled)
    }

    /// Enumerates connected displays with physical pixel bounds and PerMonitorV2 DPI scale factors.
    pub fn list_monitors(&self) -> Vec<MonitorDescriptor> {
        list_monitors()
    }

    /// Probes CPU, RAM, GPU, and monitor refresh rate for the active `monitor_index`.
    pub fn hardware_profile(&self) -> HardwareProfile {
        let mon_idx = self.config.read().monitor_index;
        detect_hardware_profile(mon_idx)
    }

    /// Detects host hardware capabilities, applies recommended settings, and persists the tuned config.
    pub fn auto_tune_hardware(&self) -> Result<(AppConfig, HardwareProfile), AppError> {
        let mut cfg = self.config.read().clone();
        let profile = detect_hardware_profile(cfg.monitor_index);
        apply_hardware_profile(&mut cfg, &profile);
        let saved = self.update_config(cfg)?;
        Ok((saved, profile))
    }

    /// Launches the interactive rubber-band screen selector and binds OCR capture to the chosen rectangle.
    pub fn select_region_interactive(&self) -> Result<Option<CaptureRegion>, AppError> {
        let mon_idx = self.config.read().monitor_index;
        let selected = select_screen_region(mon_idx)?;
        let region = selected.map(CaptureRegion::from_rect_f);
        if region.is_some() {
            let mut cfg = self.config.read().clone();
            cfg.capture_region = region;
            cfg.save()?;
            *self.config.write() = cfg;
            *self.active_region.write() = selected;
            self.force_rescan.store(true, Ordering::Release);
        }
        Ok(region)
    }

    /// Clears any active capture region so OCR scans the full foreground content viewport again.
    pub fn clear_region(&self) -> Result<AppConfig, AppError> {
        let mut cfg = self.config.read().clone();
        cfg.capture_region = None;
        cfg.save()?;
        *self.config.write() = cfg.clone();
        *self.active_region.write() = None;
        self.force_rescan.store(true, Ordering::Release);
        Ok(cfg)
    }

    /// Saves or clears a BYOK provider API key in `%LOCALAPPDATA%\velox-overlay\secrets.json`.
    pub fn save_byok_key(
        &self,
        provider: ByokProvider,
        api_key: &str,
    ) -> Result<ByokKeyStatus, AppError> {
        ByokSecretStore::save_key(provider, api_key)?;
        Ok(ByokSecretStore::status(provider))
    }

    /// Returns masked presence status for a BYOK provider without ever exposing plaintext secrets.
    pub fn get_byok_status(&self, provider: ByokProvider) -> ByokKeyStatus {
        ByokSecretStore::status(provider)
    }
}

fn needs_engine_restart(prev: &AppConfig, next: &AppConfig) -> bool {
    // Non-engine UI/logging preferences (`ui_lang`, `diagnostic_logs_enabled`,
    // `auto_download_model`) do not require tearing down and recreating DXGI/DirectComposition/ONNX.
    prev.translator_mode != next.translator_mode
        || prev.ocr_engine != next.ocr_engine
        || prev.paddle_high_accuracy_det != next.paddle_high_accuracy_det
        || prev.manga_mode != next.manga_mode
        || prev.translate_sfx != next.translate_sfx
        || prev.glossary != next.glossary
        || prev.subtitle_mode != next.subtitle_mode
        || prev.audio_caption_mode != next.audio_caption_mode
        || prev.audio_device_id != next.audio_device_id
        || prev.audio_target_pid != next.audio_target_pid
        || prev.audio_target_label != next.audio_target_label
        || prev.hotkeys != next.hotkeys
        || prev.source_lang != next.source_lang
        || prev.target_lang != next.target_lang
        || prev.byok_provider != next.byok_provider
        || prev.byok_model != next.byok_model
        || prev.byok_endpoint != next.byok_endpoint
        || prev.byok_context_window != next.byok_context_window
        || prev.monitor_index != next.monitor_index
        || prev.capture_region != next.capture_region
        || prev.target_fps != next.target_fps
        || prev.scroll_velocity_threshold_px.to_bits()
            != next.scroll_velocity_threshold_px.to_bits()
        || prev.settle_delay_ms != next.settle_delay_ms
        || prev.idle_rescan_ms != next.idle_rescan_ms
        || prev.cache_capacity != next.cache_capacity
        || prev.max_decode_tokens != next.max_decode_tokens
        || prev.nmt_intra_threads != next.nmt_intra_threads
        || prev.idle_unload_secs != next.idle_unload_secs
        || prev.enable_gpu_optical_flow != next.enable_gpu_optical_flow
        || prev.low_impact_scheduling != next.low_impact_scheduling
        || prev.visible_in_capture != next.visible_in_capture
        || prev.min_font_size.to_bits() != next.min_font_size.to_bits()
        || prev.max_font_size.to_bits() != next.max_font_size.to_bits()
        || prev.mask_opacity.to_bits() != next.mask_opacity.to_bits()
        || prev.fade_in_ms != next.fade_in_ms
        || prev.model_dir != next.model_dir
        || prev.ocr_model_dir != next.ocr_model_dir
        || prev.audio_model_dir != next.audio_model_dir
        || prev.preferred_ocr_lang != next.preferred_ocr_lang
        || prev.block_ttl_ms != next.block_ttl_ms
}

fn configure_local_english_to_turkish(cfg: &mut AppConfig) {
    cfg.source_lang = "en".to_string();
    cfg.target_lang = "tr".to_string();
    cfg.translator_mode = TranslatorMode::Offline;
    cfg.ocr_engine = crate::config::OcrEngineMode::PaddleOnnx;
    cfg.preferred_ocr_lang = "en-US".to_string();
}

impl Default for OverlayController {
    fn default() -> Self {
        Self::new()
    }
}

impl Drop for OverlayController {
    fn drop(&mut self) {
        self.stop();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn local_setup_selects_matching_english_ocr_and_turkish_translation() {
        let mut cfg = AppConfig {
            source_lang: "auto".to_string(),
            target_lang: "ja".to_string(),
            translator_mode: TranslatorMode::UltraLite,
            ocr_engine: crate::config::OcrEngineMode::WinRt,
            ..AppConfig::default()
        };

        configure_local_english_to_turkish(&mut cfg);

        assert_eq!(cfg.source_lang, "en");
        assert_eq!(cfg.target_lang, "tr");
        assert_eq!(cfg.translator_mode, TranslatorMode::Offline);
        assert_eq!(cfg.ocr_engine, crate::config::OcrEngineMode::PaddleOnnx);
        assert_eq!(cfg.preferred_ocr_lang, "en-US");
    }

    #[test]
    fn non_engine_preferences_do_not_trigger_overlay_restart() {
        let base = AppConfig::default();

        let mut log_only = base.clone();
        log_only.diagnostic_logs_enabled = !base.diagnostic_logs_enabled;
        log_only.ui_lang = if base.ui_lang == "tr" {
            "en".to_string()
        } else {
            "tr".to_string()
        };
        log_only.auto_download_model = !base.auto_download_model;
        assert!(!needs_engine_restart(&base, &log_only));

        let mut obs_toggle = base.clone();
        obs_toggle.visible_in_capture = !base.visible_in_capture;
        assert!(needs_engine_restart(&base, &obs_toggle));
    }
}
