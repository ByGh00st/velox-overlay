use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicIsize, Ordering};
use std::thread;
use std::time::{Duration, Instant};

use crossbeam_channel::{Receiver, Sender, bounded};
use global_hotkey::hotkey::{Code, HotKey, Modifiers};
use global_hotkey::{GlobalHotKeyEvent, GlobalHotKeyManager, HotKeyState};
use parking_lot::{Condvar, Mutex, RwLock};
use tray_icon::menu::{Menu, MenuEvent, MenuItem, PredefinedMenuItem};
use tray_icon::{Icon, TrayIcon, TrayIconBuilder};
use windows::Win32::Foundation::{HWND, RECT};
use windows::Win32::System::Threading::{
    GetCurrentThread, SetThreadInformation, SetThreadPriority,
    THREAD_POWER_THROTTLING_CURRENT_VERSION, THREAD_POWER_THROTTLING_EXECUTION_SPEED,
    THREAD_POWER_THROTTLING_STATE, THREAD_PRIORITY_BELOW_NORMAL, ThreadPowerThrottling,
};
use windows::Win32::UI::WindowsAndMessaging::{GetWindowRect, IsWindowVisible};

use crate::audio::wasapi::run_wasapi_loopback_capture;
use crate::audio::whisper_onnx::{WhisperModelPaths, WhisperOnnxRecognizer};
use crate::cache::TranslationCache;
use crate::capture::dxgi::DxgiDuplicator;
use crate::capture::gpu_flow::GpuFlowEngine;
use crate::capture::monitors::monitor_rect_for_index;
use crate::capture::tracker::{ScanDecision, ScrollTracker};
use crate::capture::win_event::WinEventMotionMonitor;
use crate::config::{AppConfig, OcrEngineMode, TranslatorMode};
use crate::error::{AppError, TranslateError};
use crate::hotkeys::parse_hotkey_string;
use crate::lang::{
    dwrite_locale_for_target, is_offline_pair_supported, is_rtl_language, recommended_ocr_tag,
};
use crate::ocr::OcrBackend;
use crate::ocr::manga_ocr::MangaOcrBackend;
use crate::ocr::merger::merge_lines_to_blocks_with_options;
use crate::ocr::onnx_ocr::PaddleOnnxOcrBackend;
use crate::ocr::winrt::WinRtOcrBackend;
use crate::overlay::region_selector::select_screen_region;
use crate::overlay::renderer::DirectCompositionRenderer;
use crate::overlay::window::OverlayWindow;
use crate::translate::byok::{ByokSecretStore, ContextAwareByokTranslator};
use crate::translate::marian_onnx::MarianOnnxTranslator;
use crate::translate::ultra_lite::UltraLiteTranslator;
use crate::translate::{CachedTranslator, Translator};
use crate::types::{
    MotionSource, MotionVector, OverlayScene, RectF, RgbaColor, TelemetryCounters, TrackedBlock,
};

struct ScanJob {
    roi: Option<RectF>,
    offset_x: f32,
    offset_y: f32,
    width: u32,
    height: u32,
    bgra: Vec<u8>,
}

struct ScanResult {
    roi: Option<RectF>,
    blocks: Vec<TrackedBlock>,
}

struct DisabledTranslator {
    label: &'static str,
    reason: String,
}

impl Translator for DisabledTranslator {
    fn model_name(&self) -> &str {
        self.label
    }

    fn translate_one(&self, _text: &str) -> Result<String, TranslateError> {
        Err(TranslateError::ModelMissing(self.reason.clone()))
    }
}

pub struct OverlayControlSignals {
    pub running: Arc<AtomicBool>,
    pub enabled: Arc<AtomicBool>,
    pub paused: Arc<AtomicBool>,
    pub subtitle_mode: Arc<AtomicBool>,
    pub audio_caption_mode: Arc<AtomicBool>,
    pub force_rescan: Arc<AtomicBool>,
    /// Optional native HWND of the host Control Center window so Velox never self-OCRs
    /// or paints translation boxes over its own settings interface.
    pub excluded_host_hwnd: Arc<AtomicIsize>,
    pub active_region: Arc<RwLock<Option<RectF>>>,
    pub telemetry: Arc<TelemetryCounters>,
    pub active_ocr_lang: Arc<RwLock<String>>,
    pub active_engine: Arc<RwLock<String>>,
    pub last_error: Arc<RwLock<Option<String>>>,
    pub with_tray_icon: bool,
}

/// Runs the standalone CLI/tray real-time screen & audio translation overlay application.
pub fn run_overlay_app(cfg: AppConfig) -> Result<(), AppError> {
    let initial_region = cfg.capture_region.map(|r| r.to_rect_f());
    let initial_subtitle = cfg.subtitle_mode;
    let initial_audio = cfg.audio_caption_mode;
    let signals = OverlayControlSignals {
        running: Arc::new(AtomicBool::new(true)),
        enabled: Arc::new(AtomicBool::new(true)),
        paused: Arc::new(AtomicBool::new(false)),
        subtitle_mode: Arc::new(AtomicBool::new(initial_subtitle)),
        audio_caption_mode: Arc::new(AtomicBool::new(initial_audio)),
        force_rescan: Arc::new(AtomicBool::new(false)),
        excluded_host_hwnd: Arc::new(AtomicIsize::new(0)),
        active_region: Arc::new(RwLock::new(initial_region)),
        telemetry: Arc::new(TelemetryCounters::default()),
        active_ocr_lang: Arc::new(RwLock::new(String::new())),
        active_engine: Arc::new(RwLock::new(String::new())),
        last_error: Arc::new(RwLock::new(None)),
        with_tray_icon: true,
    };
    run_overlay_with_signals(cfg, signals)
}

/// Runs the real-time overlay engine driven by external control signals (used by both
/// standalone CLI mode and the Tauri v2 `OverlayController`).
pub fn run_overlay_with_signals(
    cfg: AppConfig,
    signals: OverlayControlSignals,
) -> Result<(), AppError> {
    let start_instant = Instant::now();
    let now_ms = move || start_instant.elapsed().as_millis() as u64;

    let running = signals.running;
    let enabled = signals.enabled;
    let paused = signals.paused;
    let subtitle_mode = signals.subtitle_mode;
    let audio_caption_mode = signals.audio_caption_mode;
    let force_rescan = signals.force_rescan;
    let excluded_host_hwnd = signals.excluded_host_hwnd;
    let active_region = signals.active_region;
    let telemetry = signals.telemetry;
    let active_ocr_lang = signals.active_ocr_lang;
    let active_engine = signals.active_engine;
    let last_error = signals.last_error;
    let scene_slot: Arc<RwLock<Arc<OverlayScene>>> =
        Arc::new(RwLock::new(Arc::new(OverlayScene::default())));
    let audio_caption_slot: Arc<RwLock<Option<TrackedBlock>>> = Arc::new(RwLock::new(None));
    // Instant sub-millisecond Condvar wakeup from capture/audio thread to DirectComposition render thread
    // enabling true 60 / 120 / 144 FPS scroll lock with 0.0% idle CPU/GPU overhead.
    let render_wake = Arc::new((Mutex::new(0u64), Condvar::new()));

    // -----------------------------------------------------------------------
    // 1. Main-thread Overlay HWND (`WDA_EXCLUDEFROMCAPTURE`) + DComp Renderer
    // -----------------------------------------------------------------------
    let window = OverlayWindow::create_for_monitor(cfg.monitor_index)?;
    let (win_w, win_h) = window.dimensions();
    let renderer = DirectCompositionRenderer::new_for_locale(
        window.hwnd(),
        win_w,
        win_h,
        cfg.min_font_size,
        cfg.max_font_size,
        cfg.fade_in_ms,
        dwrite_locale_for_target(&cfg.target_lang),
        is_rtl_language(&cfg.target_lang),
        &cfg.ui_lang,
        &cfg.hotkeys.pause,
    )?;

    // -----------------------------------------------------------------------
    // 2. Customizable Global Hotkeys (defaults: conflict-free Ctrl+Alt+T/S/G/A/P/R/Q)
    // -----------------------------------------------------------------------
    let hotkey_manager = GlobalHotKeyManager::new()
        .map_err(|e| AppError::Config(format!("failed to initialize global hotkeys: {e}")))?;

    let ctrl_alt = Some(Modifiers::CONTROL | Modifiers::ALT);
    let hk_toggle = parse_hotkey_string(&cfg.hotkeys.toggle)
        .unwrap_or_else(|_| HotKey::new(ctrl_alt, Code::KeyT));
    let hk_pause = parse_hotkey_string(&cfg.hotkeys.pause)
        .unwrap_or_else(|_| HotKey::new(ctrl_alt, Code::KeyP));
    let hk_rescan = parse_hotkey_string(&cfg.hotkeys.rescan)
        .unwrap_or_else(|_| HotKey::new(ctrl_alt, Code::KeyR));
    let hk_region = parse_hotkey_string(&cfg.hotkeys.region)
        .unwrap_or_else(|_| HotKey::new(ctrl_alt, Code::KeyS));
    let hk_subtitle = parse_hotkey_string(&cfg.hotkeys.subtitle)
        .unwrap_or_else(|_| HotKey::new(ctrl_alt, Code::KeyG));
    let hk_audio = parse_hotkey_string(&cfg.hotkeys.audio)
        .unwrap_or_else(|_| HotKey::new(ctrl_alt, Code::KeyA));
    let hk_quit = parse_hotkey_string(&cfg.hotkeys.quit)
        .unwrap_or_else(|_| HotKey::new(ctrl_alt, Code::KeyQ));
    let hk_hard_shutdown = parse_hotkey_string(&cfg.hotkeys.hard_shutdown)
        .unwrap_or_else(|_| HotKey::new(ctrl_alt, Code::KeyX));

    for hk in [
        hk_toggle,
        hk_pause,
        hk_rescan,
        hk_region,
        hk_subtitle,
        hk_audio,
        hk_quit,
        hk_hard_shutdown,
    ] {
        if let Err(e) = hotkey_manager.register(hk) {
            tracing::warn!(hotkey = ?hk, error = %e, "could not register global hotkey");
        }
    }

    // -----------------------------------------------------------------------
    // 3. Optional System Tray Icon & Menu (enabled in standalone CLI mode)
    // -----------------------------------------------------------------------
    let tray_bundle = if signals.with_tray_icon {
        Some(build_tray_icon(
            &cfg.source_lang,
            &cfg.target_lang,
            &cfg.ui_lang,
            &cfg.hotkeys,
        )?)
    } else {
        None
    };

    // -----------------------------------------------------------------------
    // 4. Bounded Channels between Capture/Audio Threads and OCR+NMT Worker
    // -----------------------------------------------------------------------
    let (job_tx, job_rx): (Sender<ScanJob>, Receiver<ScanJob>) = bounded(1);
    let (res_tx, res_rx): (Sender<ScanResult>, Receiver<ScanResult>) = bounded(2);
    let (audio_tx, audio_rx): (Sender<Vec<f32>>, Receiver<Vec<f32>>) = bounded(2);
    let ocr_busy = Arc::new(AtomicBool::new(false));

    // Optional Thread 5: 100% Local WASAPI System Audio Loopback Capture (zero CPU when inactive).
    let wasapi_handle = {
        let running_a = Arc::clone(&running);
        let audio_active = Arc::clone(&audio_caption_mode);
        let tx_a = audio_tx;
        thread::Builder::new()
            .name("velox-wasapi-loopback".to_string())
            .spawn(move || {
                if let Err(err) = run_wasapi_loopback_capture(running_a, audio_active, tx_a) {
                    tracing::warn!(error = %err, "WASAPI loopback audio capture unavailable");
                }
            })
            .ok()
    };

    // Spawn Thread 3: Async OCR + Whisper Audio STT + Translation Worker.
    let worker_handle = {
        let cfg_w = cfg.clone();
        let running_w = Arc::clone(&running);
        let audio_mode_w = Arc::clone(&audio_caption_mode);
        let excluded_hwnd_w = Arc::clone(&excluded_host_hwnd);
        let audio_slot_w = Arc::clone(&audio_caption_slot);
        let wake_w = Arc::clone(&render_wake);
        let ocr_busy_w = Arc::clone(&ocr_busy);
        let telemetry_w = Arc::clone(&telemetry);
        let active_ocr_w = Arc::clone(&active_ocr_lang);
        let active_eng_w = Arc::clone(&active_engine);
        let last_error_w = Arc::clone(&last_error);
        thread::Builder::new()
            .name("velox-ocr-nmt".to_string())
            .spawn(move || {
                ocr_nmt_worker_loop(
                    cfg_w,
                    running_w,
                    audio_mode_w,
                    excluded_hwnd_w,
                    audio_slot_w,
                    wake_w,
                    ocr_busy_w,
                    telemetry_w,
                    active_ocr_w,
                    active_eng_w,
                    last_error_w,
                    job_rx,
                    audio_rx,
                    res_tx,
                    win_w,
                    win_h,
                    start_instant,
                );
            })
            .map_err(|e| AppError::Config(format!("failed to spawn OCR/NMT worker: {e}")))?
    };

    // Spawn Thread 4: WinEvent foreground window move hook.
    let win_event_monitor = WinEventMotionMonitor::start(Arc::clone(&running));

    // Spawn Thread 2: DXGI Desktop Duplication + GPU Optical Flow + Scroll Tracker.
    let capture_handle = {
        let cfg_c = cfg.clone();
        let running_c = Arc::clone(&running);
        let enabled_c = Arc::clone(&enabled);
        let paused_c = Arc::clone(&paused);
        let subtitle_c = Arc::clone(&subtitle_mode);
        let force_rescan_c = Arc::clone(&force_rescan);
        let active_region_c = Arc::clone(&active_region);
        let ocr_busy_c = Arc::clone(&ocr_busy);
        let scene_slot_c = Arc::clone(&scene_slot);
        let render_wake_c = Arc::clone(&render_wake);
        let telemetry_c = Arc::clone(&telemetry);
        thread::Builder::new()
            .name("velox-capture-flow".to_string())
            .spawn(move || {
                capture_and_track_loop(
                    cfg_c,
                    running_c,
                    enabled_c,
                    paused_c,
                    subtitle_c,
                    force_rescan_c,
                    active_region_c,
                    ocr_busy_c,
                    scene_slot_c,
                    render_wake_c,
                    telemetry_c,
                    win_event_monitor,
                    job_tx,
                    res_rx,
                    start_instant,
                );
            })
            .map_err(|e| AppError::Config(format!("failed to spawn capture thread: {e}")))?
    };

    tracing::info!(
        "velox-overlay running | Hotkeys: Ctrl+Alt+T (Toggle), Ctrl+Alt+S (Region), Ctrl+Alt+G (Game/Movie Subtitle), Ctrl+Alt+P (Pause), Ctrl+Alt+R (Rescan), Ctrl+Alt+Q (Quit)"
    );

    // -----------------------------------------------------------------------
    // 5. Event-Driven Dirty Render & Event Loop (Up to 144 FPS active, 0% GPU idle!)
    // -----------------------------------------------------------------------
    let hotkey_rx = GlobalHotKeyEvent::receiver();
    let menu_rx = MenuEvent::receiver();
    let mut fps_window_start = Instant::now();
    let mut fps_frames = 0u64;
    let mut last_rendered_gen = u64::MAX;
    let min_frame_interval =
        Duration::from_micros(1_000_000 / u64::from(cfg.target_fps.clamp(30, 240)));
    let mut last_present = Instant::now() - min_frame_interval;
    let mut last_topmost_assert = Instant::now();

    while running.load(Ordering::Acquire) {
        if !window.pump_messages() {
            running.store(false, Ordering::Release);
            break;
        }

        // Keep overlay above borderless fullscreen games and fullscreen video players.
        if enabled.load(Ordering::Acquire)
            && last_topmost_assert.elapsed() >= Duration::from_millis(500)
        {
            window.assert_topmost();
            last_topmost_assert = Instant::now();
        }

        // Drain global hotkeys.
        while let Ok(ev) = hotkey_rx.try_recv() {
            if ev.state != HotKeyState::Pressed {
                continue;
            }
            if ev.id == hk_toggle.id() {
                let next = !enabled.load(Ordering::Acquire);
                enabled.store(next, Ordering::Release);
                last_rendered_gen = u64::MAX;
                tracing::info!(enabled = next, "overlay toggled (Ctrl+Alt+T)");
            } else if ev.id == hk_pause.id() {
                let next = !paused.load(Ordering::Acquire);
                paused.store(next, Ordering::Release);
                last_rendered_gen = u64::MAX;
                tracing::info!(paused = next, "tracking paused state changed (Ctrl+Alt+P)");
            } else if ev.id == hk_rescan.id() {
                force_rescan.store(true, Ordering::Release);
                tracing::info!("manual full-screen rescan requested (Ctrl+Alt+R)");
            } else if ev.id == hk_subtitle.id() {
                let next = !subtitle_mode.load(Ordering::Acquire);
                subtitle_mode.store(next, Ordering::Release);
                force_rescan.store(true, Ordering::Release);
                tracing::info!(subtitle_mode = next, "cinema & game subtitle mode toggled");
            } else if ev.id == hk_audio.id() {
                let next = !audio_caption_mode.load(Ordering::Acquire);
                audio_caption_mode.store(next, Ordering::Release);
                if !next {
                    *audio_caption_slot.write() = None;
                }
                last_rendered_gen = u64::MAX;
                tracing::info!(
                    audio_caption_mode = next,
                    "live WASAPI audio captions toggled"
                );
            } else if ev.id == hk_region.id() {
                let mon_idx = cfg.monitor_index;
                let reg_slot = Arc::clone(&active_region);
                let rescan_flag = Arc::clone(&force_rescan);
                tracing::info!("interactive region selection requested (Ctrl+Alt+S)");
                let _ = thread::Builder::new()
                    .name("velox-region-select".to_string())
                    .spawn(move || {
                        if let Ok(selected) = select_screen_region(mon_idx) {
                            *reg_slot.write() = selected;
                            rescan_flag.store(true, Ordering::Release);
                        }
                    });
            } else if ev.id == hk_quit.id() {
                tracing::info!("quit hotkey pressed ({})", cfg.hotkeys.quit);
                running.store(false, Ordering::Release);
            } else if ev.id == hk_hard_shutdown.id() {
                tracing::warn!(
                    hotkey = %cfg.hotkeys.hard_shutdown,
                    "hard shutdown hotkey triggered — clearing overlay and terminating process immediately"
                );
                // Drop overlay HWND first so screen clears instantly, then exit with zero thread-join wait.
                drop(window);
                std::process::exit(0);
            }
        }

        // Drain system tray menu events (standalone mode).
        if let Some((
            _,
            ref menu_toggle_id,
            ref menu_pause_id,
            ref menu_rescan_id,
            ref menu_quit_id,
        )) = tray_bundle
        {
            while let Ok(ev) = menu_rx.try_recv() {
                if ev.id == *menu_toggle_id {
                    let next = !enabled.load(Ordering::Acquire);
                    enabled.store(next, Ordering::Release);
                    last_rendered_gen = u64::MAX;
                } else if ev.id == *menu_pause_id {
                    let next = !paused.load(Ordering::Acquire);
                    paused.store(next, Ordering::Release);
                    last_rendered_gen = u64::MAX;
                } else if ev.id == *menu_rescan_id {
                    force_rescan.store(true, Ordering::Release);
                } else if ev.id == *menu_quit_id {
                    running.store(false, Ordering::Release);
                }
            }
        }

        // Event-driven dirty check: ONLY draw & Present() when coordinates/text changed,
        // a live audio caption arrived/expired, or a short fade-in animation is finishing -> 0.0% idle GPU!
        let now = now_ms();
        let base_scene = Arc::clone(&scene_slot.read());
        let live_audio_block = {
            let guard = audio_caption_slot.read();
            guard.as_ref().and_then(|b| {
                if now.saturating_sub(b.last_seen_ms) <= 5_500 {
                    Some(b.clone())
                } else {
                    None
                }
            })
        };
        let audio_gen_tag = live_audio_block
            .as_ref()
            .map_or(0u64, |b| b.id ^ b.last_seen_ms);
        let composite_gen = base_scene
            .generation
            .wrapping_mul(31)
            .wrapping_add(audio_gen_tag);
        let any_fading = base_scene.enabled
            && (base_scene
                .blocks
                .iter()
                .any(|b| now.saturating_sub(b.created_at_ms) < cfg.fade_in_ms)
                || live_audio_block
                    .as_ref()
                    .is_some_and(|b| now.saturating_sub(b.created_at_ms) < cfg.fade_in_ms));

        if composite_gen != last_rendered_gen || any_fading {
            let since_last = last_present.elapsed();
            if since_last < min_frame_interval {
                let wait_rem = min_frame_interval - since_last;
                let (lock, cvar) = &*render_wake;
                let mut g = lock.lock();
                let _ = cvar.wait_for(&mut g, wait_rem);
            }
            let render_res = if let Some(audio_blk) = live_audio_block {
                let mut combined = (*base_scene).clone();
                combined.blocks.push(audio_blk);
                renderer.render(&combined, now_ms())
            } else {
                renderer.render(&base_scene, now_ms())
            };
            if let Err(err) = render_res {
                tracing::error!(error = %err, "DirectComposition render error");
            }
            last_present = Instant::now();
            last_rendered_gen = composite_gen;
            fps_frames += 1;
        } else {
            // Zero-CPU idle wait that wakes in < 0.05 ms on the very next 60/120/144 Hz scroll frame!
            let (lock, cvar) = &*render_wake;
            let mut g = lock.lock();
            if *g == base_scene.generation {
                let _ = cvar.wait_for(&mut g, Duration::from_millis(16));
            }
        }

        let fps_elapsed = fps_window_start.elapsed();
        if fps_elapsed >= Duration::from_secs(1) {
            let fps_x10 = ((fps_frames as f64 / fps_elapsed.as_secs_f64()) * 10.0) as u64;
            telemetry.render_fps_x10.store(fps_x10, Ordering::Relaxed);
            fps_frames = 0;
            fps_window_start = Instant::now();
        }
    }

    // Graceful teardown.
    running.store(false, Ordering::Release);
    let _ = capture_handle.join();
    let _ = worker_handle.join();
    if let Some(h) = wasapi_handle {
        let _ = h.join();
    }
    tracing::info!("velox-overlay exited cleanly");
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn capture_and_track_loop(
    cfg: AppConfig,
    running: Arc<AtomicBool>,
    enabled: Arc<AtomicBool>,
    paused: Arc<AtomicBool>,
    subtitle_mode: Arc<AtomicBool>,
    force_rescan: Arc<AtomicBool>,
    active_region: Arc<RwLock<Option<RectF>>>,
    ocr_busy: Arc<AtomicBool>,
    scene_slot: Arc<RwLock<Arc<OverlayScene>>>,
    render_wake: Arc<(Mutex<u64>, Condvar)>,
    telemetry: Arc<TelemetryCounters>,
    win_event_monitor: WinEventMotionMonitor,
    job_tx: Sender<ScanJob>,
    res_rx: Receiver<ScanResult>,
    start_instant: Instant,
) {
    if cfg.low_impact_scheduling {
        apply_low_impact_thread_qos();
    }

    let mut duplicator = match DxgiDuplicator::new(cfg.monitor_index) {
        Ok(d) => d,
        Err(err) => {
            tracing::error!(error = %err, "failed to initialize DXGI Desktop Duplication");
            return;
        }
    };

    let (mut width, mut height) = duplicator.dimensions();
    let use_gpu_flow = cfg.enable_gpu_optical_flow && duplicator.is_hardware_gpu();
    let mut gpu_flow = if use_gpu_flow {
        match GpuFlowEngine::new(
            duplicator.device().clone(),
            duplicator.context().clone(),
            duplicator.frame_texture(),
            width,
            height,
        ) {
            Ok(g) => Some(g),
            Err(err) => {
                tracing::warn!(error = %err, "HLSL flow unavailable; running zero-GPU tracking mode");
                None
            }
        }
    } else {
        None
    };

    let mut tracker = ScrollTracker::new(
        width,
        height,
        cfg.scroll_velocity_threshold_px,
        cfg.settle_delay_ms,
        cfg.idle_rescan_ms,
        cfg.block_ttl_ms,
    );
    tracker.set_subtitle_mode(subtitle_mode.load(Ordering::Acquire));

    // Supports 60 Hz (16ms), 120 Hz (8ms), and 144+ Hz (6ms) DXGI frame acquisition cadence.
    let frame_timeout_ms = (1000 / cfg.target_fps.max(15)).clamp(4, 33);
    let mut generation = 0u64;
    let mut last_roi_read_ms = 0u64;
    let mut prev_enabled = true;
    let mut prev_paused = false;

    while running.load(Ordering::Acquire) {
        let now_ms = start_instant.elapsed().as_millis() as u64;
        let is_enabled = enabled.load(Ordering::Acquire);
        let is_paused = paused.load(Ordering::Acquire);
        let is_subtitle_mode = subtitle_mode.load(Ordering::Acquire);
        tracker.set_subtitle_mode(is_subtitle_mode);

        let user_region = *active_region.read();

        if force_rescan.swap(false, Ordering::AcqRel) {
            tracker.clear_blocks();
            tracker.force_full_rescan();
        }

        // Ingest completed OCR + NMT scan results and sample GPU perimeter colors.
        let mut received_new_scan = false;
        while let Ok(scan_res) = res_rx.try_recv() {
            received_new_scan = true;
            tracker.reconcile_scan_results(now_ms, scan_res.roi, scan_res.blocks);
            if is_subtitle_mode {
                // Stable high-contrast cinema backdrop prevents flickering over moving video/game scenes.
                let cinema_bg = RgbaColor::new(0.04, 0.05, 0.08, cfg.mask_opacity);
                for b in tracker.blocks_mut() {
                    b.bg_color = cinema_bg;
                    b.fg_color = RgbaColor::LIGHT_TEXT;
                }
            } else if let Some(ref flow) = gpu_flow {
                let rects: Vec<RectF> = tracker.blocks().iter().map(|b| b.rect).collect();
                if let Ok(colors) = flow.sample_box_colors(&rects) {
                    tracker.apply_sampled_colors(&colors, cfg.mask_opacity);
                }
            }
            telemetry
                .active_blocks
                .store(tracker.blocks().len() as u64, Ordering::Relaxed);
        }

        // Free CPU staging texture after 3s idle to keep memory footprint minimal.
        if last_roi_read_ms > 0 && now_ms.saturating_sub(last_roi_read_ms) > 3_000 {
            duplicator.release_staging_buffer();
            last_roi_read_ms = 0;
        }

        if !is_enabled || is_paused {
            if is_enabled != prev_enabled || is_paused != prev_paused {
                prev_enabled = is_enabled;
                prev_paused = is_paused;
                publish_scene(
                    &scene_slot,
                    &render_wake,
                    &mut generation,
                    is_enabled,
                    is_paused,
                    width,
                    height,
                    now_ms,
                    tracker.blocks(),
                );
            }
            thread::sleep(Duration::from_millis(50));
            continue;
        }
        let state_changed = is_enabled != prev_enabled || is_paused != prev_paused;
        prev_enabled = is_enabled;
        prev_paused = is_paused;

        let hook_motion = win_event_monitor.take_delta();
        let acquired = match duplicator.acquire_frame(frame_timeout_ms) {
            Ok(frame) => frame,
            Err(crate::error::CaptureError::AccessLost) => {
                tracing::warn!("DXGI duplication lost access; recreating output duplicator");
                thread::sleep(Duration::from_millis(150));
                if duplicator.recreate().is_ok() {
                    let (nw, nh) = duplicator.dimensions();
                    if nw != width || nh != height {
                        width = nw;
                        height = nh;
                        tracker.resize(width, height);
                    }
                    if let Some(ref mut flow) = gpu_flow {
                        let _ =
                            flow.rebind_frame_texture(duplicator.frame_texture(), width, height);
                    }
                }
                continue;
            }
            Err(err) => {
                tracing::warn!(error = %err, "DXGI capture transient error");
                thread::sleep(Duration::from_millis(100));
                continue;
            }
        };

        let (motion, dirty_rects) = match acquired {
            Some(meta) => {
                // Skip HLSL optical flow completely in Cinema/Game Subtitle Mode, when no active
                // blocks need scroll-tracking, or when WinEvent/DWM already provided displacement.
                let need_gpu_flow = !is_subtitle_mode
                    && meta.desktop_updated
                    && hook_motion.is_none()
                    && meta.dwm_motion.is_none()
                    && !tracker.blocks().is_empty();

                let gpu_motion = if need_gpu_flow && let Some(ref mut flow) = gpu_flow {
                    let flow_t0 = Instant::now();
                    let mv = flow.compute_motion().unwrap_or(MotionVector::ZERO);
                    telemetry
                        .last_flow_us
                        .store(flow_t0.elapsed().as_micros() as u64, Ordering::Relaxed);
                    mv
                } else {
                    MotionVector::ZERO
                };

                let combined = if let Some(hm) = hook_motion {
                    hm
                } else if let Some(dm) = meta.dwm_motion {
                    dm
                } else {
                    gpu_motion
                };
                (combined, meta.dirty_rects)
            }
            None => (hook_motion.unwrap_or(MotionVector::ZERO), Vec::new()),
        };

        let decision = tracker.on_frame(
            now_ms,
            motion,
            &dirty_rects,
            ocr_busy.load(Ordering::Acquire),
        );

        match decision {
            ScanDecision::Skip => {}
            ScanDecision::ScanFull => {
                let target_roi = user_region
                    .and_then(|r| r.clamp_to_bounds(width as f32, height as f32))
                    .unwrap_or_else(|| RectF::new(0.0, 0.0, width as f32, height as f32));
                if let Ok((w, h, bgra)) = duplicator.read_roi_bgra(target_roi) {
                    last_roi_read_ms = now_ms;
                    let _ = job_tx.try_send(ScanJob {
                        roi: user_region,
                        offset_x: target_roi.x.floor().max(0.0),
                        offset_y: target_roi.y.floor().max(0.0),
                        width: w,
                        height: h,
                        bgra,
                    });
                }
            }
            ScanDecision::ScanRoi(roi) => {
                // In Subtitle Mode, a user-locked Ctrl+Alt+S region overrides the default lower
                // subtitle band (e.g. for RPG top dialogue boxes or Windows Live Captions).
                let effective_roi = match user_region {
                    Some(bounds) if is_subtitle_mode => {
                        bounds.clamp_to_bounds(width as f32, height as f32)
                    }
                    Some(bounds) => roi.intersection(bounds),
                    None => Some(roi),
                };
                if let Some(target_roi) = effective_roi
                    && let Ok((w, h, bgra)) = duplicator.read_roi_bgra(target_roi)
                {
                    last_roi_read_ms = now_ms;
                    let _ = job_tx.try_send(ScanJob {
                        roi: Some(target_roi),
                        offset_x: target_roi.x.floor().max(0.0),
                        offset_y: target_roi.y.floor().max(0.0),
                        width: w,
                        height: h,
                        bgra,
                    });
                }
            }
        }

        // Only publish a new scene generation when blocks actually moved, arrived, or toggled!
        if received_new_scan
            || state_changed
            || (motion.source != MotionSource::None && !tracker.blocks().is_empty())
            || generation == 0
        {
            publish_scene(
                &scene_slot,
                &render_wake,
                &mut generation,
                is_enabled,
                is_paused,
                width,
                height,
                now_ms,
                tracker.blocks(),
            );
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn publish_scene(
    scene_slot: &RwLock<Arc<OverlayScene>>,
    render_wake: &(Mutex<u64>, Condvar),
    generation: &mut u64,
    enabled: bool,
    paused: bool,
    width: u32,
    height: u32,
    now_ms: u64,
    blocks: &[TrackedBlock],
) {
    *generation = generation.wrapping_add(1);
    let snapshot = Arc::new(OverlayScene {
        generation: *generation,
        enabled,
        paused,
        screen_width: width,
        screen_height: height,
        now_ms,
        blocks: blocks.to_vec(),
    });
    *scene_slot.write() = snapshot;
    let (lock, cvar) = render_wake;
    *lock.lock() = *generation;
    cvar.notify_one();
}

#[allow(clippy::too_many_arguments)]
fn ocr_nmt_worker_loop(
    cfg: AppConfig,
    running: Arc<AtomicBool>,
    audio_caption_mode: Arc<AtomicBool>,
    excluded_host_hwnd: Arc<AtomicIsize>,
    audio_caption_slot: Arc<RwLock<Option<TrackedBlock>>>,
    render_wake: Arc<(Mutex<u64>, Condvar)>,
    ocr_busy: Arc<AtomicBool>,
    telemetry: Arc<TelemetryCounters>,
    active_ocr_lang: Arc<RwLock<String>>,
    active_engine: Arc<RwLock<String>>,
    last_error: Arc<RwLock<Option<String>>>,
    job_rx: Receiver<ScanJob>,
    audio_rx: Receiver<Vec<f32>>,
    res_tx: Sender<ScanResult>,
    win_w: u32,
    win_h: u32,
    start_instant: Instant,
) {
    if cfg.low_impact_scheduling {
        apply_low_impact_thread_qos();
    }

    let ocr: Box<dyn OcrBackend> = match cfg.ocr_engine {
        OcrEngineMode::PaddleOnnx => {
            match PaddleOnnxOcrBackend::load(
                &cfg.ocr_model_dir,
                &cfg.source_lang,
                false,
                cfg.nmt_intra_threads,
            ) {
                Ok(p) => Box::new(p),
                Err(err) => {
                    tracing::warn!(error = %err, "PaddleOCR ONNX pack not ready; falling back to WinRT OCR");
                    let ocr_tag = recommended_ocr_tag(&cfg.source_lang, &cfg.preferred_ocr_lang);
                    match WinRtOcrBackend::new(&ocr_tag) {
                        Ok(o) => {
                            *last_error.write() = Some(format!(
                                "PaddleOCR model is unavailable ({err}); using Windows OCR ({}) instead. Download and select PaddleOCR to recognize the selected source language accurately.",
                                o.language_tag()
                            ));
                            Box::new(o)
                        }
                        Err(e) => {
                            tracing::error!(error = %e, "WinRT OCR initialization failed");
                            return;
                        }
                    }
                }
            }
        }
        OcrEngineMode::MangaOcr => {
            match MangaOcrBackend::load(&cfg.ocr_model_dir, false, cfg.nmt_intra_threads) {
                Ok(m) => Box::new(m),
                Err(err) => {
                    tracing::warn!(error = %err, "MangaOCR ONNX model not ready; falling back to WinRT OCR");
                    let ocr_tag = recommended_ocr_tag(&cfg.source_lang, &cfg.preferred_ocr_lang);
                    match WinRtOcrBackend::new(&ocr_tag) {
                        Ok(o) => {
                            *last_error.write() = Some(format!(
                                "MangaOCR model is unavailable ({err}); using Windows OCR ({}) instead. Download and select MangaOCR to recognize manga text accurately.",
                                o.language_tag()
                            ));
                            Box::new(o)
                        }
                        Err(e) => {
                            tracing::error!(error = %e, "WinRT OCR initialization failed");
                            return;
                        }
                    }
                }
            }
        }
        OcrEngineMode::WinRt => {
            let ocr_tag = recommended_ocr_tag(&cfg.source_lang, &cfg.preferred_ocr_lang);
            match WinRtOcrBackend::new(&ocr_tag) {
                Ok(o) => {
                    if !o.is_preferred_installed() {
                        *last_error.write() = Some(format!(
                            "Requested Windows OCR language {ocr_tag} is not installed; using {}. Install the language pack or choose PaddleOCR for one-click local setup.",
                            o.language_tag()
                        ));
                    }
                    Box::new(o)
                }
                Err(err) => {
                    tracing::error!(error = %err, "WinRT OCR initialization failed");
                    return;
                }
            }
        }
    };
    *active_ocr_lang.write() = ocr.language_tag().to_string();

    let mut offline_translator: Option<Arc<MarianOnnxTranslator>> = None;
    let active_backend: Arc<dyn Translator> = match cfg.translator_mode {
        TranslatorMode::Offline => {
            if !is_offline_pair_supported(&cfg.source_lang, &cfg.target_lang) {
                let reason = format!(
                    "Offline translation supports English → Turkish; selected pair is {} → {}. No text was sent to an online service.",
                    cfg.source_lang, cfg.target_lang
                );
                tracing::warn!(%reason, "offline translation pair is unsupported");
                Arc::new(DisabledTranslator {
                    label: "offline pair unsupported",
                    reason,
                })
            } else {
                match MarianOnnxTranslator::load(
                    &cfg.model_dir,
                    cfg.auto_download_model,
                    cfg.nmt_intra_threads,
                    cfg.max_decode_tokens,
                ) {
                    Ok(local) => {
                        let local = Arc::new(local);
                        offline_translator = Some(Arc::clone(&local));
                        local
                    }
                    Err(err) => {
                        let reason = format!("Offline translation is unavailable: {err}");
                        tracing::error!(%err, "offline translator initialization failed");
                        Arc::new(DisabledTranslator {
                            label: "offline model unavailable",
                            reason,
                        })
                    }
                }
            }
        }
        TranslatorMode::Byok => {
            let key = ByokSecretStore::get_key(cfg.byok_provider);
            match ContextAwareByokTranslator::new(
                cfg.byok_provider,
                key,
                cfg.byok_endpoint.clone(),
                cfg.byok_model.clone(),
                cfg.source_lang.clone(),
                cfg.target_lang.clone(),
                cfg.manga_mode,
                cfg.byok_context_window,
            ) {
                Ok(byok) => Arc::new(byok),
                Err(err) => {
                    let reason = format!("Selected BYOK translator is unavailable: {err}");
                    tracing::warn!(%err, "BYOK translator initialization failed");
                    Arc::new(DisabledTranslator {
                        label: "BYOK translator unavailable",
                        reason,
                    })
                }
            }
        }
        TranslatorMode::UltraLite => {
            Arc::new(UltraLiteTranslator::new(&cfg.source_lang, &cfg.target_lang))
        }
    };
    *active_engine.write() = active_backend.model_name().to_string();

    let cache = Arc::new(TranslationCache::new(cfg.cache_capacity));
    let translator = CachedTranslator::new(active_backend, cache, Arc::clone(&telemetry));
    let idle_unload = Duration::from_secs(cfg.idle_unload_secs);
    let mut whisper_recognizer: Option<WhisperOnnxRecognizer> = None;
    let mut audio_caption_seq = 900_000u64;

    tracing::info!(
        ocr_lang = ocr.language_tag(),
        mode = ?cfg.translator_mode,
        idle_unload_secs = cfg.idle_unload_secs,
        "OCR + Audio Whisper + Low-RAM translation worker ready"
    );

    while running.load(Ordering::Acquire) {
        // Priority check: drain any freshly completed WASAPI speech utterance for live audio captions.
        if audio_caption_mode.load(Ordering::Acquire)
            && let Ok(utterance_16k) = audio_rx.try_recv()
        {
            if whisper_recognizer.is_none()
                && WhisperModelPaths::from_dir(&cfg.audio_model_dir).is_ready()
            {
                match WhisperOnnxRecognizer::load(
                    &cfg.audio_model_dir,
                    false,
                    cfg.nmt_intra_threads,
                ) {
                    Ok(w) => whisper_recognizer = Some(w),
                    Err(err) => {
                        tracing::warn!(error = %err, "failed to load Whisper ONNX recognizer")
                    }
                }
            }
            if let Some(ref recognizer) = whisper_recognizer {
                match recognizer.transcribe_16k(&utterance_16k, &cfg.source_lang) {
                    Ok(spoken) if !spoken.trim().is_empty() => {
                        if let Ok(translated_vec) =
                            translator.translate_batch_cached(std::slice::from_ref(&spoken))
                            && let Some(tr) = translated_vec.into_iter().next()
                            && !tr.trim().is_empty()
                        {
                            let now_ms = start_instant.elapsed().as_millis() as u64;
                            audio_caption_seq = audio_caption_seq.wrapping_add(1);
                            let cap_w = (win_w as f32 * 0.72).clamp(320.0, 1280.0);
                            let cap_h = (win_h as f32 * 0.085).clamp(52.0, 96.0);
                            let cap_x = ((win_w as f32 - cap_w) * 0.5).max(8.0);
                            let cap_y = (win_h as f32 * 0.85)
                                .min(win_h as f32 - cap_h - 16.0)
                                .max(8.0);
                            let (src_hash, norm) = TranslationCache::hash_text(&spoken);
                            *audio_caption_slot.write() = Some(TrackedBlock {
                                id: audio_caption_seq,
                                rect: RectF::new(cap_x, cap_y, cap_w, cap_h),
                                source_hash: src_hash,
                                source_text: norm,
                                translated_text: tr,
                                bg_color: RgbaColor::new(0.04, 0.05, 0.08, cfg.mask_opacity),
                                fg_color: RgbaColor::LIGHT_TEXT,
                                avg_line_height: 24.0,
                                created_at_ms: now_ms,
                                last_seen_ms: now_ms,
                                hwnd: 0,
                            });
                            let (lock, cvar) = &*render_wake;
                            let mut g = lock.lock();
                            *g = g.wrapping_add(1);
                            cvar.notify_one();
                        }
                    }
                    Ok(_) => {}
                    Err(err) => tracing::warn!(error = %err, "Whisper audio transcription failed"),
                }
            }
        }

        let job = match job_rx.recv_timeout(Duration::from_millis(120)) {
            Ok(j) => j,
            Err(crossbeam_channel::RecvTimeoutError::Timeout) => {
                // Reclaim ONNX RAM completely while user reads or scrolls cached text!
                if let Some(ref local) = offline_translator {
                    local.maybe_unload_if_idle(idle_unload);
                }
                if let Some(ref w) = whisper_recognizer {
                    w.maybe_unload_if_idle(idle_unload);
                }
                continue;
            }
            Err(crossbeam_channel::RecvTimeoutError::Disconnected) => break,
        };

        ocr_busy.store(true, Ordering::Release);

        let ocr_t0 = Instant::now();
        let ocr_res = ocr.recognize_bgra(job.width, job.height, &job.bgra);
        let ocr_ms = ocr_t0.elapsed().as_millis() as u64;
        telemetry.last_ocr_ms.store(ocr_ms, Ordering::Relaxed);

        match ocr_res {
            Ok(lines) => {
                let excluded_rect = host_window_local_rect(
                    excluded_host_hwnd.load(Ordering::Acquire),
                    cfg.monitor_index,
                );
                let merged: Vec<_> = merge_lines_to_blocks_with_options(
                    &lines,
                    job.offset_x,
                    job.offset_y,
                    &cfg.source_lang,
                    &cfg.target_lang,
                    cfg.manga_mode,
                )
                .into_iter()
                .filter(|blk| {
                    // Never self-OCR or paint over our own visible Velox Control Center window.
                    !excluded_rect.is_some_and(|ex| rect_center_inside(blk.rect, ex))
                })
                .collect();
                let sources: Vec<String> = merged.iter().map(|b| b.source_text.clone()).collect();

                if !sources.is_empty() {
                    match translator.translate_batch_cached(&sources) {
                        Ok(translated) => {
                            *last_error.write() = None;
                            let now_ms = start_instant.elapsed().as_millis() as u64;
                            let blocks: Vec<TrackedBlock> = merged
                                .into_iter()
                                .zip(translated)
                                .filter(|(blk, tr)| {
                                    let trimmed = tr.trim();
                                    !trimmed.is_empty()
                                        && !is_effectively_same_text(&blk.source_text, trimmed)
                                })
                                .map(|(blk, tr)| TrackedBlock {
                                    id: 0,
                                    rect: blk.rect,
                                    source_hash: blk.source_hash,
                                    source_text: blk.source_text,
                                    translated_text: tr,
                                    bg_color: RgbaColor::DARK_BG,
                                    fg_color: RgbaColor::LIGHT_TEXT,
                                    avg_line_height: blk.avg_line_height,
                                    created_at_ms: now_ms,
                                    last_seen_ms: now_ms,
                                    hwnd: 0,
                                })
                                .collect();
                            let _ = res_tx.try_send(ScanResult {
                                roi: job.roi,
                                blocks,
                            });
                        }
                        Err(err) => {
                            *last_error.write() = Some(err.to_string());
                            tracing::warn!(error = %err, "NMT batch translation failed");
                        }
                    }
                } else {
                    let _ = res_tx.try_send(ScanResult {
                        roi: job.roi,
                        blocks: Vec::new(),
                    });
                }
            }
            Err(err) => {
                *last_error.write() = Some(err.to_string());
                tracing::warn!(error = %err, "WinRT OCR recognition error");
            }
        }

        ocr_busy.store(false, Ordering::Release);
    }
}

/// Applies Windows EcoQoS (Efficiency Mode) and BELOW_NORMAL priority so background capture,
/// OCR, and NMT threads never steal CPU cycles or cause FPS drops in foreground games/apps.
fn apply_low_impact_thread_qos() {
    // SAFETY: Standard Win32 thread priority & EcoQoS hint on the calling thread handle.
    unsafe {
        let thread = GetCurrentThread();
        let _ = SetThreadPriority(thread, THREAD_PRIORITY_BELOW_NORMAL);

        let throttle = THREAD_POWER_THROTTLING_STATE {
            Version: THREAD_POWER_THROTTLING_CURRENT_VERSION,
            ControlMask: THREAD_POWER_THROTTLING_EXECUTION_SPEED,
            StateMask: THREAD_POWER_THROTTLING_EXECUTION_SPEED,
        };
        let _ = SetThreadInformation(
            thread,
            ThreadPowerThrottling,
            (&raw const throttle).cast(),
            std::mem::size_of::<THREAD_POWER_THROTTLING_STATE>() as u32,
        );
    }
}

fn build_tray_icon(
    source_lang: &str,
    target_lang: &str,
    ui_lang: &str,
    hotkeys: &crate::hotkeys::HotkeyConfig,
) -> Result<
    (
        TrayIcon,
        tray_icon::menu::MenuId,
        tray_icon::menu::MenuId,
        tray_icon::menu::MenuId,
        tray_icon::menu::MenuId,
    ),
    AppError,
> {
    let is_en = ui_lang.eq_ignore_ascii_case("en");
    let menu = Menu::new();
    let item_toggle = MenuItem::new(
        if is_en {
            format!("Toggle Overlay ({})", hotkeys.toggle)
        } else {
            format!("Aç / Kapat ({})", hotkeys.toggle)
        },
        true,
        None,
    );
    let item_pause = MenuItem::new(
        if is_en {
            format!("Pause / Resume ({})", hotkeys.pause)
        } else {
            format!("Duraklat / Devam Et ({})", hotkeys.pause)
        },
        true,
        None,
    );
    let item_rescan = MenuItem::new(
        if is_en {
            format!("Force Rescan ({})", hotkeys.rescan)
        } else {
            format!("Ekranı Yeniden Tara ({})", hotkeys.rescan)
        },
        true,
        None,
    );
    let item_quit = MenuItem::new(
        if is_en {
            format!("Quit ({})", hotkeys.quit)
        } else {
            format!("Çıkış ({})", hotkeys.quit)
        },
        true,
        None,
    );

    menu.append_items(&[
        &item_toggle,
        &item_pause,
        &item_rescan,
        &PredefinedMenuItem::separator(),
        &item_quit,
    ])
    .map_err(|e| AppError::Config(format!("failed to build tray menu: {e}")))?;

    let icon = synthesize_tray_icon()?;
    let tooltip = format!(
        "Velox Overlay — {} → {}",
        source_lang.to_uppercase(),
        target_lang.to_uppercase()
    );
    let tray = TrayIconBuilder::new()
        .with_menu(Box::new(menu))
        .with_tooltip(tooltip)
        .with_icon(icon)
        .build()
        .map_err(|e| AppError::Config(format!("failed to create tray icon: {e}")))?;

    Ok((
        tray,
        item_toggle.id().clone(),
        item_pause.id().clone(),
        item_rescan.id().clone(),
        item_quit.id().clone(),
    ))
}

/// Synthesizes a clean 32x32 teal-emerald RGBA badge icon with a crisp white 'V' mark
/// so the binary is fully self-contained with zero external icon asset dependencies.
fn synthesize_tray_icon() -> Result<Icon, AppError> {
    const W: usize = 32;
    const H: usize = 32;
    let mut rgba = vec![0u8; W * H * 4];

    for y in 0..H {
        for x in 0..W {
            let idx = (y * W + x) * 4;
            let dx = x as f32 - 15.5;
            let dy = y as f32 - 15.5;
            let dist = (dx * dx + dy * dy).sqrt();

            if dist <= 14.5 {
                // Deep emerald rounded circle background
                rgba[idx] = 16;
                rgba[idx + 1] = 168;
                rgba[idx + 2] = 132;
                rgba[idx + 3] = 255;

                // Crisp 'V' glyph centered in badge
                let fy = y as f32;
                let fx = x as f32;
                let in_v_band = (8.0..=24.0).contains(&fy);
                let progress = (fy - 8.0) / 16.0;
                let left_arm = 8.5 + progress * 7.0;
                let right_arm = 22.5 - progress * 7.0;
                if in_v_band && ((fx - left_arm).abs() <= 1.9 || (fx - right_arm).abs() <= 1.9) {
                    rgba[idx] = 250;
                    rgba[idx + 1] = 252;
                    rgba[idx + 2] = 255;
                    rgba[idx + 3] = 255;
                }
            }
        }
    }

    Icon::from_rgba(rgba, W as u32, H as u32)
        .map_err(|e| AppError::Config(format!("failed to synthesize tray icon: {e}")))
}

/// Returns the monitor-local physical rectangle of the visible host Control Center HWND
/// (if open), preventing Velox from self-OCR'ing and painting over its own Settings window.
fn host_window_local_rect(raw_hwnd: isize, monitor_index: u32) -> Option<RectF> {
    if raw_hwnd == 0 {
        return None;
    }
    let hwnd = HWND(raw_hwnd as *mut core::ffi::c_void);
    let mut rc = RECT::default();
    // SAFETY: Read-only Win32 visibility and bounds query on a host window handle.
    let valid = unsafe { IsWindowVisible(hwnd).as_bool() && GetWindowRect(hwnd, &mut rc).is_ok() };
    if !valid {
        return None;
    }
    let mon = monitor_rect_for_index(monitor_index);
    let w = (rc.right - rc.left) as f32;
    let h = (rc.bottom - rc.top) as f32;
    let local = RectF::new((rc.left - mon.left) as f32, (rc.top - mon.top) as f32, w, h);
    local.is_valid().then_some(local)
}

#[inline]
fn rect_center_inside(inner: RectF, container: RectF) -> bool {
    let cx = inner.x + inner.width * 0.5;
    let cy = inner.y + inner.height * 0.5;
    cx >= container.x && cx <= container.right() && cy >= container.y && cy <= container.bottom()
}

/// Returns `true` when `translated` is effectively identical to `source` (ignoring case,
/// whitespace, and outer punctuation), preventing the overlay from painting opaque boxes
/// over brand names, code tokens, or text already written in the target language.
pub(crate) fn is_effectively_same_text(source: &str, translated: &str) -> bool {
    let norm = |s: &str| -> String {
        s.chars()
            .filter(|c| c.is_alphanumeric())
            .flat_map(char::to_lowercase)
            .collect()
    };
    let a = norm(source);
    let b = norm(translated);
    a.is_empty() || b.is_empty() || a == b
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn suppresses_unchanged_and_already_target_language_overlays() {
        assert!(is_effectively_same_text("Ayarlar", "ayarlar"));
        assert!(is_effectively_same_text("YouTube", "YouTube."));
        assert!(is_effectively_same_text("Velox Overlay!", "velox overlay"));
        assert!(!is_effectively_same_text("Settings", "Ayarlar"));
        assert!(!is_effectively_same_text("Open File", "Dosyayı Aç"));
    }
}
