use std::collections::HashSet;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicIsize, AtomicU64, Ordering};
use std::thread;
use std::time::{Duration, Instant};

use crossbeam_channel::{Receiver, Sender, bounded, select};
use global_hotkey::hotkey::{Code, HotKey, Modifiers};
use global_hotkey::{GlobalHotKeyEvent, GlobalHotKeyManager, HotKeyState};
use parking_lot::{Condvar, Mutex, RwLock};
use tray_icon::menu::{Menu, MenuEvent, MenuItem, PredefinedMenuItem};
use tray_icon::{Icon, TrayIcon, TrayIconBuilder};
use windows::Win32::Foundation::{HWND, POINT, RECT};
use windows::Win32::Graphics::Gdi::ClientToScreen;
use windows::Win32::System::Threading::{
    GetCurrentThread, SetThreadInformation, SetThreadPriority,
    THREAD_POWER_THROTTLING_CURRENT_VERSION, THREAD_POWER_THROTTLING_EXECUTION_SPEED,
    THREAD_POWER_THROTTLING_STATE, THREAD_PRIORITY_BELOW_NORMAL, ThreadPowerThrottling,
};
use windows::Win32::UI::WindowsAndMessaging::{
    GetClassNameW, GetClientRect, GetForegroundWindow, GetWindowRect, GetWindowTextW, IsIconic,
    IsWindowVisible,
};

use crate::audio::wasapi::run_wasapi_loopback_capture;
use crate::audio::whisper_onnx::{WhisperModelPaths, WhisperOnnxRecognizer};
use crate::cache::TranslationCache;
use crate::capture::dxgi::DxgiDuplicator;
use crate::capture::gpu_flow::GpuFlowEngine;
use crate::capture::monitors::{
    monitor_descriptor_for_index, monitor_rect_for_index, monitor_work_area_local,
};
use crate::capture::tracker::{ScanDecision, ScrollTracker};
use crate::capture::win_event::WinEventMotionMonitor;
use crate::config::{AppConfig, OcrEngineMode, TranslatorMode};
use crate::error::{AppError, TranslateError};
use crate::hotkeys::parse_hotkey_string;
use crate::lang::{dwrite_locale_for_target, is_rtl_language};
use crate::lang_detect::is_already_target_language;
use crate::ocr::OcrBackend;
use crate::ocr::manga_ocr::MangaOcrBackend;
use crate::ocr::merger::merge_lines_to_blocks_with_frame_and_sfx_traced;
use crate::ocr::onnx_ocr::PaddleOnnxOcrBackend;
use crate::ocr::winrt::{compute_adaptive_ocr_scale, WinRtOcrBackend};
use crate::overlay::region_selector::select_screen_region;
use crate::overlay::renderer::{DirectCompositionRenderer, compute_rect_neighbor_limits};
use crate::overlay::window::OverlayWindow;
use crate::translate::byok::{ByokSecretStore, ContextAwareByokTranslator};
use crate::translate::downloader::{is_offline_route_ready, resolve_offline_route};
use crate::translate::marian_onnx::{MultiPairOfflineTranslator, trim_process_working_set};
use crate::translate::ultra_lite::UltraLiteTranslator;
use crate::translate::{CachedTranslator, Translator};
use crate::types::{
    MotionSource, MotionVector, OverlayScene, RectF, RgbaColor, TelemetryCounters, TrackedBlock,
};

struct ScanJob {
    roi: Option<RectF>,
    is_full_viewport_scan: bool,
    scroll_x: f32,
    scroll_y: f32,
    abort_epoch: u64,
    /// Foreground window whose pixels were captured. Use this snapshot identity when deciding
    /// whether OCR belongs to our own Control Center; the foreground may change while OCR
    /// is running, so querying it only after OCR can suppress a browser page by mistake.
    captured_foreground_hwnd: isize,
    /// Capture-time monitor-local bounds of the host Control Center window.
    host_local_rect: Option<RectF>,
    offset_x: f32,
    offset_y: f32,
    width: u32,
    height: u32,
    dpi_scale: f32,
    is_targeted_roi: bool,
    latency_reason: &'static str,
    latency_started_at: Instant,
    capture_queued_at: Instant,
    capture_ms: u64,
    cloak_wait_ms: u64,
    bgra: Vec<u8>,
}

struct ScanResult {
    scan_id: u64,
    roi: Option<RectF>,
    is_full_viewport_scan: bool,
    scroll_x: f32,
    scroll_y: f32,
    abort_epoch: u64,
    is_final_wave: bool,
    needs_gpu_color_sampling: bool,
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
    window.set_capture_visible(cfg.visible_in_capture);
    let (win_w, win_h) = window.dimensions();
    // Disable multi-frame alpha fade-in when `visible_in_capture == true` so newly painted boxes
    // appear cleanly in 1 frame instead of feeding 80 ms of self-repaint frames into DXGI flow.
    let effective_fade_in_ms = if cfg.visible_in_capture {
        0
    } else {
        cfg.fade_in_ms
    };
    let renderer = DirectCompositionRenderer::new_for_locale(
        window.hwnd(),
        win_w,
        win_h,
        cfg.min_font_size,
        cfg.max_font_size,
        effective_fade_in_ms,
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
    let (res_tx, res_rx): (Sender<ScanResult>, Receiver<ScanResult>) = bounded(16);
    let (audio_tx, audio_rx): (Sender<Vec<f32>>, Receiver<Vec<f32>>) = bounded(2);
    let ocr_busy = Arc::new(AtomicBool::new(false));
    let abort_epoch = Arc::new(AtomicU64::new(0));
    let incomplete_scan_retry = Arc::new(AtomicBool::new(false));
    // Capture-visibility cloak handshake (only active when `cfg.visible_in_capture == true`):
    // temporarily sets `WDA_EXCLUDEFROMCAPTURE` during OCR snapshots and active user scroll so
    // the monitor stays 100% visible while DXGI reads clean browser pixels with zero self-echo.
    let cloak_for_ocr = Arc::new(AtomicBool::new(false));
    let cloak_for_scroll = Arc::new(AtomicBool::new(false));
    let cloak_applied = Arc::new(AtomicBool::new(false));
    let cloak_req_epoch = Arc::new(AtomicU64::new(0));
    let cloak_applied_epoch = Arc::new(AtomicU64::new(0));
    // Live cumulative scroll position `(total_scroll_x, total_scroll_y, seq)` for race-free
    // zero-redraw DirectComposition hardware scrolling.
    let scroll_visual_offset = Arc::new(Mutex::new((0.0f32, 0.0f32, 0u64)));
    // Stationary content-viewport clip rect (below browser tab/address bar, above taskbar)
    // applied via `IDCompositionRectangleClip` on the parent visual so scrolling boxes never bleed.
    let viewport_clip_slot: Arc<Mutex<Option<RectF>>> = Arc::new(Mutex::new(None));

    // Optional Thread 5: 100% Local WASAPI System / Per-Process Loopback Capture (zero CPU when inactive).
    let wasapi_handle = {
        let running_a = Arc::clone(&running);
        let audio_active = Arc::clone(&audio_caption_mode);
        let audio_dev_id = cfg.audio_device_id.clone();
        let audio_target_pid = cfg.audio_target_pid;
        let tx_a = audio_tx;
        thread::Builder::new()
            .name("velox-wasapi-loopback".to_string())
            .spawn(move || {
                if let Err(err) = run_wasapi_loopback_capture(
                    running_a,
                    audio_active,
                    audio_dev_id,
                    audio_target_pid,
                    tx_a,
                ) {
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
        let abort_epoch_w = Arc::clone(&abort_epoch);
        let incomplete_retry_w = Arc::clone(&incomplete_scan_retry);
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
                    abort_epoch_w,
                    incomplete_retry_w,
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
        let audio_mode_c = Arc::clone(&audio_caption_mode);
        let force_rescan_c = Arc::clone(&force_rescan);
        let active_region_c = Arc::clone(&active_region);
        let ocr_busy_c = Arc::clone(&ocr_busy);
        let abort_epoch_c = Arc::clone(&abort_epoch);
        let incomplete_retry_c = Arc::clone(&incomplete_scan_retry);
        let cloak_for_ocr_c = Arc::clone(&cloak_for_ocr);
        let cloak_for_scroll_c = Arc::clone(&cloak_for_scroll);
        let cloak_applied_c = Arc::clone(&cloak_applied);
        let cloak_req_epoch_c = Arc::clone(&cloak_req_epoch);
        let cloak_applied_epoch_c = Arc::clone(&cloak_applied_epoch);
        let excluded_hwnd_c = Arc::clone(&excluded_host_hwnd);
        let scroll_offset_c = Arc::clone(&scroll_visual_offset);
        let viewport_clip_c = Arc::clone(&viewport_clip_slot);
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
                    audio_mode_c,
                    force_rescan_c,
                    active_region_c,
                    ocr_busy_c,
                    abort_epoch_c,
                    incomplete_retry_c,
                    cloak_for_ocr_c,
                    cloak_for_scroll_c,
                    cloak_applied_c,
                    cloak_req_epoch_c,
                    cloak_applied_epoch_c,
                    excluded_hwnd_c,
                    scroll_offset_c,
                    viewport_clip_c,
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
    // 5. Event-Driven Zero-Redraw Scroll & Dirty Render Loop (60-240+ Hz, 0% idle GPU!)
    // -----------------------------------------------------------------------
    let hotkey_rx = GlobalHotKeyEvent::receiver();
    let menu_rx = MenuEvent::receiver();
    let mut fps_window_start = Instant::now();
    let mut fps_frames = 0u64;
    let mut last_rendered_gen = u64::MAX;
    let mut last_scroll_seq = 0u64;
    let mut last_topmost_assert = Instant::now();
    let mut currently_cloaked = false;

    while running.load(Ordering::Acquire) {
        if !window.pump_messages() {
            running.store(false, Ordering::Release);
            break;
        }

        if cfg.visible_in_capture {
            let want_cloak =
                cloak_for_ocr.load(Ordering::Acquire) || cloak_for_scroll.load(Ordering::Acquire);
            let req_ep = cloak_req_epoch.load(Ordering::Acquire);
            if (want_cloak != currently_cloaked
                || cloak_applied_epoch.load(Ordering::Acquire) != req_ep)
                && window.set_capture_visible(!want_cloak)
            {
                currently_cloaked = want_cloak;
                cloak_applied.store(want_cloak, Ordering::Release);
                cloak_applied_epoch.store(req_ep, Ordering::Release);
            }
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
                    force_rescan.store(true, Ordering::Release);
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
        // Read `base_scene` and `scroll_visual_offset` together under the same lightweight lock so
        // `live_sy - base_scene.baked_scroll_y` can NEVER observe a 1-frame torn double-shift.
        let now = now_ms();
        let (base_scene, live_sx, live_sy, scroll_seq) = {
            let off = scroll_visual_offset.lock();
            (Arc::clone(&scene_slot.read()), off.0, off.1, off.2)
        };
        let live_audio_block = {
            let guard = audio_caption_slot.read();
            guard.as_ref().and_then(|b| {
                if now.saturating_sub(b.last_seen_ms) <= 6_000 {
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
        // Never fall back to full 4ms D2D fade-in redraws while active hardware scroll offsets
        // are streaming — keep scrolling strictly on the 4us zero-redraw `SetOffsetY` fast path.
        let any_fading = !cfg.visible_in_capture
            && scroll_seq == last_scroll_seq
            && base_scene.enabled
            && (base_scene
                .blocks
                .iter()
                .any(|b| now.saturating_sub(b.created_at_ms) < cfg.fade_in_ms)
                || live_audio_block
                    .as_ref()
                    .is_some_and(|b| now.saturating_sub(b.created_at_ms) < cfg.fade_in_ms));
        let subtitle_or_audio = subtitle_mode.load(Ordering::Acquire) || live_audio_block.is_some();
        let clip_rect = if subtitle_or_audio || !base_scene.enabled {
            None
        } else {
            *viewport_clip_slot.lock()
        };
        let clip_changed = renderer.set_viewport_clip(clip_rect, win_w as f32, win_h as f32);

        let (eff_ox, eff_oy) = if subtitle_or_audio || !base_scene.enabled {
            (0.0, 0.0)
        } else {
            (
                live_sx - base_scene.baked_scroll_x,
                live_sy - base_scene.baked_scroll_y,
            )
        };

        if composite_gen != last_rendered_gen || any_fading {
            // Re-bake blocks into the swap chain and atomically apply `(eff_ox, eff_oy)`
            // in the same DirectComposition Commit() -> zero double-shift flicker and zero dropped scroll.
            let was_same_gen = composite_gen == last_rendered_gen;
            let render_t0 = Instant::now();
            let render_res = if let Some(audio_blk) = live_audio_block {
                let mut combined = (*base_scene).clone();
                combined.blocks.push(audio_blk);
                renderer.render_with_offset(&combined, now_ms(), 0.0, 0.0)
            } else {
                renderer.render_with_offset(&base_scene, now_ms(), eff_ox, eff_oy)
            };
            if let Err(err) = render_res {
                tracing::error!(error = %err, "DirectComposition render error");
            } else {
                let render_ms = render_t0.elapsed().as_secs_f64() * 1000.0;
                let clip = clip_rect.unwrap_or(RectF::new(0.0, 0.0, win_w as f32, win_h as f32));
                tracing::info!(
                    generation = base_scene.generation,
                    scene_blocks = base_scene.blocks.len(),
                    nonempty_blocks = base_scene
                        .blocks
                        .iter()
                        .filter(|b| !b.translated_text.trim().is_empty())
                        .count(),
                    visible_in_clip = base_scene
                        .blocks
                        .iter()
                        .filter(|b| {
                            !b.translated_text.trim().is_empty()
                                && b.rect.translated(eff_ox, eff_oy).intersection(clip).is_some()
                        })
                        .count(),
                    "live trace: renderer presented scene"
                );
                if base_scene
                    .blocks
                    .iter()
                    .any(|b| !b.translated_text.trim().is_empty())
                {
                    tracing::info!(
                        generation = base_scene.generation,
                        scene_blocks = base_scene.blocks.len(),
                        render_ms,
                        "live latency: scene painted to DirectComposition"
                    );
                }
            }
            last_rendered_gen = composite_gen;
            last_scroll_seq = scroll_seq;
            fps_frames += 1;
            if was_same_gen && any_fading {
                // Smooth ~120 Hz pacing during fade-in without busy-spinning a core;
                // still wakes immediately (< 0.05 ms) if a scroll or new scene arrives.
                let (lock, cvar) = &*render_wake;
                let mut g = lock.lock();
                let cloak_pending = cfg.visible_in_capture
                    && ((cloak_for_ocr.load(Ordering::Acquire)
                        || cloak_for_scroll.load(Ordering::Acquire))
                        != currently_cloaked
                        || cloak_applied_epoch.load(Ordering::Acquire)
                            != cloak_req_epoch.load(Ordering::Acquire));
                if *g == base_scene.generation
                    && scroll_visual_offset.lock().2 == last_scroll_seq
                    && !cloak_pending
                {
                    let _ = cvar.wait_for(&mut g, Duration::from_millis(8));
                }
            }
        } else if scroll_seq != last_scroll_seq && !subtitle_or_audio && base_scene.enabled {
            // Zero-redraw hardware scroll: pure IDCompositionVisual::SetOffsetX/Y + Commit (< 0.05 ms).
            if let Err(err) = renderer.set_scroll_offset(eff_ox, eff_oy) {
                tracing::error!(error = %err, "DirectComposition scroll offset error");
            }
            last_scroll_seq = scroll_seq;
            fps_frames += 1;
        } else {
            if clip_changed && let Err(err) = renderer.commit_composition() {
                tracing::error!(error = %err, "DirectComposition clip commit error");
            }
            // Zero-CPU idle wait; wakes immediately (< 0.05 ms) on next DXGI scroll or OCR event.
            let (lock, cvar) = &*render_wake;
            let mut g = lock.lock();
            let cur_seq = scroll_visual_offset.lock().2;
            let cloak_pending = cfg.visible_in_capture
                && ((cloak_for_ocr.load(Ordering::Acquire)
                    || cloak_for_scroll.load(Ordering::Acquire))
                    != currently_cloaked
                    || cloak_applied_epoch.load(Ordering::Acquire)
                        != cloak_req_epoch.load(Ordering::Acquire));
            if *g == base_scene.generation && cur_seq == last_scroll_seq && !cloak_pending {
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
    audio_caption_mode: Arc<AtomicBool>,
    force_rescan: Arc<AtomicBool>,
    active_region: Arc<RwLock<Option<RectF>>>,
    ocr_busy: Arc<AtomicBool>,
    abort_epoch: Arc<AtomicU64>,
    incomplete_scan_retry: Arc<AtomicBool>,
    cloak_for_ocr: Arc<AtomicBool>,
    cloak_for_scroll: Arc<AtomicBool>,
    cloak_applied: Arc<AtomicBool>,
    cloak_req_epoch: Arc<AtomicU64>,
    cloak_applied_epoch: Arc<AtomicU64>,
    excluded_host_hwnd: Arc<AtomicIsize>,
    scroll_visual_offset: Arc<Mutex<(f32, f32, u64)>>,
    viewport_clip_slot: Arc<Mutex<Option<RectF>>>,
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

    // Supports 60 Hz (16ms), 120 Hz (8ms), 144 Hz (6ms), and 240 Hz (4ms) DXGI acquisition cadence.
    let frame_timeout_ms = (1000 / cfg.target_fps.max(15)).clamp(4, 33);
    let monitor_dpi_scale =
        monitor_descriptor_for_index(cfg.monitor_index).map_or(1.0, |m| m.dpi_scale);
    let mut generation = 0u64;
    let mut last_published_visible_ids: Vec<u64> = Vec::new();
    let mut total_scroll_x = 0.0f32;
    let mut total_scroll_y = 0.0f32;
    let mut active_job_scroll: Option<(f32, f32)> = None;
    let mut prev_enabled = true;
    let mut prev_paused = false;
    let mut last_fg_check: Option<Instant> = None;
    let mut cached_content_rect: Option<RectF> = None;
    let mut ignore_present_dirty_until_ms = 0u64;
    let mut prev_clean_frame: Option<CleanFrameSignature> = None;
    let mut last_full_clean_sig: Option<CleanFrameSignature> = None;
    // Clean signature of an in-flight `ScanFull` keyed by its `abort_epoch`. Only promoted to
    // `last_full_clean_sig` once `is_final_wave` actually completes cleanly, so an aborted or
    // dropped Wave 2+ can NEVER poison the baseline and freeze a page half-translated!
    let mut pending_full_clean_sig: Option<(u64, CleanFrameSignature)> = None;
    let mut clean_frame_idle = false;
    let mut last_dirty_activity_ms = 0u64;
    let mut pending_context_pixel_check = false;
    let mut pending_latency_origin: Option<(&'static str, Instant)> = None;
    let mut last_autoscroll_motion_ms = 0u64;
    let mut scroll_cloak_active = false;
    // Tracks whether `gpu_flow`'s keyframe signature was captured from a clean overlay-free frame
    // (always `true` when `WDA_EXCLUDEFROMCAPTURE` is permanently active; synced on cloaked/empty
    // frames when `visible_in_capture == true` so Frame 1 of every scroll measures exact motion
    // with zero lost initial pixels).
    let mut gpu_keyframe_is_clean = !cfg.visible_in_capture;
    let mut context_tracker = ForegroundContextTracker::new();
    let mut last_context_check: Option<Instant> = None;
    let mut last_interaction_version = crate::capture::win_event::interaction_snapshot().version;

    while running.load(Ordering::Acquire) {
        let now_ms = start_instant.elapsed().as_millis() as u64;
        let is_enabled = enabled.load(Ordering::Acquire);
        let is_paused = paused.load(Ordering::Acquire);
        let is_subtitle_mode = subtitle_mode.load(Ordering::Acquire);
        let is_audio_mode = audio_caption_mode.load(Ordering::Acquire);
        let is_scroll_reconciling = tracker.is_scrolling()
            || win_event_monitor.is_user_scrolling_recently(750)
            || win_event_monitor.is_autoscroll_active();
        tracker.set_subtitle_mode(is_subtitle_mode);

        let user_region = *active_region.read();

        // Raw Input / WinEvent owns focus discovery; this is only a cheap version check to copy
        // event-produced rectangles. UIA itself is never queried from the frame loop.
        let interaction = crate::capture::win_event::interaction_snapshot();
        if interaction.version != last_interaction_version {
            last_interaction_version = interaction.version;
            let monitor = monitor_descriptor_for_index(cfg.monitor_index);
            let mut local_rects = Vec::with_capacity(2);
            for idx in 0..interaction.active.len() {
                if !interaction.active[idx] {
                    continue;
                }
                let (left, top, right, bottom) = interaction.rects[idx];
                let (origin_x, origin_y) = monitor.as_ref().map_or((0, 0), |m| (m.left, m.top));
                if let Some(rect) = RectF::new(
                    (left - origin_x) as f32,
                    (top - origin_y) as f32,
                    (right - left).max(0) as f32,
                    (bottom - top).max(0) as f32,
                )
                .clamp_to_bounds(width as f32, height as f32)
                {
                    local_rects.push(rect);
                }
            }
            if tracker.set_interaction_exclusions(&local_rects) {
                let visible = tracker.visible_blocks_snapshot();
                publish_scene_atomic(
                    &scene_slot,
                    &scroll_visual_offset,
                    &render_wake,
                    &mut generation,
                    is_enabled,
                    is_paused,
                    cfg.manga_mode,
                    width,
                    height,
                    now_ms,
                    total_scroll_x,
                    total_scroll_y,
                    &visible,
                );
            }
        }

        if force_rescan.swap(false, Ordering::AcqRel) {
            abort_epoch.fetch_add(1, Ordering::Release);
            active_job_scroll = None;
            clean_frame_idle = false;
            last_full_clean_sig = None;
            pending_full_clean_sig = None;
            incomplete_scan_retry.store(false, Ordering::Release);
            tracker.mark_unscanned_gaps();
            tracker.force_full_rescan();
        }

        // Recovery guard: if a previous scan aborted mid-wave (e.g. Wave 1 painted half the page
        // and Wave 2 was interrupted or timed out), automatically force a clean full completion
        // pass as soon as OCR is idle and scrolling is quiet so a page can NEVER stay half-done.
        if !ocr_busy.load(Ordering::Acquire)
            && !tracker.is_scrolling()
            && !is_scroll_reconciling
            && incomplete_scan_retry.swap(false, Ordering::AcqRel)
        {
            clean_frame_idle = false;
            last_full_clean_sig = None;
            pending_full_clean_sig = None;
            tracker.mark_unscanned_gaps();
            tracker.force_full_rescan();
            tracing::info!("recovering incomplete multi-wave translation with fresh full-page pass");
        }

        // Check page ownership BEFORE consuming asynchronous OCR/NMT results. Dynamic title
        // counters (`(2)`, `•`, `Page 3`, `12/34`, `Ch. 5`) on the same HWND keep the active
        // wave alive (Regression Guard #1). A genuine base-title/tab or window switch still
        // aborts and clears stale blocks immediately.
        if last_context_check.is_none_or(|t| t.elapsed() >= Duration::from_millis(12)) {
            last_context_check = Some(Instant::now());
            let (fg_hwnd, fg_title, fg_minimized) = read_foreground_window_context();
            let previous_fg_hwnd = context_tracker.last_hwnd;
            let previous_fg_title = context_tracker.last_raw_title.clone();
            let switch_kind =
                context_tracker.check_context_switch_at(fg_hwnd, &fg_title, fg_minimized, now_ms);
            if switch_kind == ContextSwitchKind::RealSwitch
                && (!tracker.blocks().is_empty()
                    || total_scroll_y.abs() >= 0.5
                    || total_scroll_x.abs() >= 0.5
                    || active_job_scroll.is_some()
                    || ocr_busy.load(Ordering::Acquire))
            {
                abort_epoch.fetch_add(1, Ordering::Release);
                win_event_monitor.disarm_autoscroll();
                active_job_scroll = None;
                tracker.clear_blocks();
                tracker.force_full_rescan();
                pending_context_pixel_check = false;
                clean_frame_idle = false;
                prev_clean_frame = None;
                last_full_clean_sig = None;
                pending_full_clean_sig = None;
                incomplete_scan_retry.store(false, Ordering::Release);
                total_scroll_x = 0.0;
                total_scroll_y = 0.0;
                if let Some(ref mut flow) = gpu_flow
                    && flow.sync_reference_frame().is_ok()
                {
                    gpu_keyframe_is_clean = true;
                }
                publish_scene_atomic(
                    &scene_slot,
                    &scroll_visual_offset,
                    &render_wake,
                    &mut generation,
                    is_enabled,
                    is_paused,
                    cfg.manga_mode,
                    width,
                    height,
                    now_ms,
                    0.0,
                    0.0,
                    &[],
                );
                tracing::info!(
                    previous_hwnd = previous_fg_hwnd,
                    current_hwnd = fg_hwnd,
                    previous_title = %previous_fg_title,
                    current_title = %fg_title,
                    "foreground context changed; aborted old scan and cleared stale overlay"
                );
            } else if switch_kind == ContextSwitchKind::DynamicCounterOnly {
                pending_context_pixel_check = true;
                tracing::debug!("dynamic title counter changed on same page; preserving active NMT wave");
            }
        }

        // Ingest completed OCR + NMT scan results with coordinate compensation for minor
        // scroll tails (so completed translations land accurately instead of being discarded).
        let mut received_new_scan = false;
        let (vp_top, vp_bot) =
            cached_content_rect.map_or((0.0, height as f32), |cr| (cr.y, cr.bottom()));
        while let Ok(mut scan_res) = res_rx.try_recv() {
            if scan_res.abort_epoch != abort_epoch.load(Ordering::Acquire) {
                // Aborted due to a large jump / PageDown / manual rescan.
                continue;
            }
            if !scan_res.is_final_wave && (tracker.is_scrolling() || is_scroll_reconciling) {
                // Streaming NMT waves intentionally omit blocks that have not decoded yet. Adding
                // these partial results while content is moving makes translated bubbles blink in
                // and out as each wave is reconciled against a different scroll position. The
                // final wave contains the complete resolved set and is still accepted below.
                tracing::debug!(
                    scan_id = scan_res.scan_id,
                    "deferring intermediate OCR/NMT wave during scroll"
                );
                continue;
            }
            let comp_dx = total_scroll_x - scan_res.scroll_x;
            let comp_dy = total_scroll_y - scan_res.scroll_y;
            let comp_shift_l1 = comp_dx.abs() + comp_dy.abs();
            // During active/cruise scrolling, drop half-clipped speech bubbles touching the
            // incoming viewport edge at capture time (e.g. only line 1 peeking at the bottom) so
            // they wait ~250ms until fully inside view instead of painting truncated fragments.
            let mut dropped_clipped_blocks = false;
            if (tracker.is_scrolling() || comp_shift_l1 > 8.0) && comp_dy.abs() >= 4.0 {
                if comp_dy < 0.0 {
                    for block in &scan_res.blocks {
                        if block.rect.bottom() >= vp_bot - 10.0 {
                            tracker.note_clipped_scroll_block(block.rect, comp_dy);
                            dropped_clipped_blocks = true;
                        }
                    }
                    scan_res.blocks.retain(|b| b.rect.bottom() < vp_bot - 10.0);
                } else {
                    for block in &scan_res.blocks {
                        if block.rect.y <= vp_top + 10.0 {
                            tracker.note_clipped_scroll_block(block.rect, comp_dy);
                            dropped_clipped_blocks = true;
                        }
                    }
                    scan_res.blocks.retain(|b| b.rect.y > vp_top + 10.0);
                }
            }
            if comp_dx.abs() >= 0.5 || comp_dy.abs() >= 0.5 {
                let w_f = width as f32;
                let h_f = height as f32;
                scan_res.blocks.retain_mut(|b| {
                    let shifted = b.rect.translated(comp_dx, comp_dy);
                    let visible = shifted.right() > 4.0
                        && shifted.x < w_f - 4.0
                        && shifted.bottom() > 4.0
                        && shifted.y < h_f - 4.0;
                    if visible {
                        b.translate_by(comp_dx, comp_dy);
                        true
                    } else {
                        false
                    }
                });
                scan_res.roi = scan_res
                    .roi
                    .and_then(|r| r.translated(comp_dx, comp_dy).clamp_to_bounds(w_f, h_f));
            }
            received_new_scan = true;
            if scan_res.is_final_wave {
                active_job_scroll = None;
                if scan_res.is_full_viewport_scan {
                    if !dropped_clipped_blocks && comp_shift_l1 <= 24.0 {
                        if let Some((sig_epoch, sig)) = pending_full_clean_sig.take()
                            && sig_epoch == scan_res.abort_epoch
                        {
                            last_full_clean_sig = Some(sig);
                        }
                    } else {
                        // Significant scroll or edge-clipped bubbles happened while this full scan
                        // was in flight: never lock `last_full_clean_sig` yet so the follow-up pass
                        // translates the newly exposed portion of the page cleanly.
                        pending_full_clean_sig = None;
                        last_full_clean_sig = None;
                        clean_frame_idle = false;
                    }
                }
                if !scan_res.is_full_viewport_scan && scan_res.roi.is_some() && is_scroll_reconciling
                {
                    // Edge-strip results append/upsert only during scroll. Existing visible
                    // blocks have already moved with the compositor and may only leave via the
                    // tracker's viewport clipping path.
                    tracker.append_scroll_strip_blocks(now_ms, scan_res.blocks);
                } else {
                    tracker.reconcile_scan_results_full(
                        now_ms,
                        scan_res.roi,
                        scan_res.is_full_viewport_scan,
                        scan_res.blocks,
                        comp_shift_l1,
                    );
                }
                if dropped_clipped_blocks || comp_shift_l1 > 24.0 {
                    tracker.mark_unscanned_gaps();
                }
            } else {
                // Intermediate wave: upsert newly translated blocks without flashing/wiping
                // already-visible blocks on screen.
                if is_scroll_reconciling {
                    tracker.append_scroll_strip_blocks(now_ms, scan_res.blocks);
                } else {
                    tracker.upsert_wave_blocks(now_ms, scan_res.blocks);
                }
            }
            if is_subtitle_mode {
                let cinema_bg = RgbaColor::new(0.04, 0.05, 0.08, cfg.mask_opacity);
                for b in tracker.blocks_mut() {
                    b.bg_color = cinema_bg;
                    b.fg_color = RgbaColor::LIGHT_TEXT;
                }
            } else if let Some(ref mut flow) = gpu_flow {
                // Only fall back to live GPU color sampling when the scan did not sample colors
                // from an immutable clean CPU BGRA frame. Never overwrite clean CPU-sampled colors
                // with an uncloaked or scroll-shifted live GPU texture.
                if scan_res.needs_gpu_color_sampling {
                    let missing_indices: Vec<usize> = tracker
                        .blocks()
                        .iter()
                        .enumerate()
                        .filter_map(|(i, b)| (b.bg_color == RgbaColor::DARK_BG).then_some(i))
                        .collect();
                    if !missing_indices.is_empty() {
                        let missing_rects: Vec<RectF> = missing_indices
                            .iter()
                            .map(|&i| tracker.blocks()[i].rect)
                            .collect();
                        if let Ok(colors) = flow.sample_box_colors(&missing_rects) {
                            let blocks_mut = tracker.blocks_mut();
                            for (&idx, &(bg_raw, fg_raw)) in
                                missing_indices.iter().zip(colors.iter())
                            {
                                let bg = RgbaColor::new(bg_raw.r, bg_raw.g, bg_raw.b, 1.0);
                                let fg = RgbaColor::ensure_contrast(fg_raw, bg);
                                blocks_mut[idx].bg_color = bg;
                                blocks_mut[idx].fg_color = fg;
                            }
                        }
                    }
                }
                if scan_res.is_final_wave
                    && !tracker.is_scrolling()
                    && (!cfg.visible_in_capture
                        || scroll_cloak_active
                        || tracker.blocks().is_empty())
                {
                    flow.reanchor_keyframe_to_current();
                    gpu_keyframe_is_clean = true;
                }
            }
            telemetry
                .active_blocks
                .store(tracker.blocks().len() as u64, Ordering::Relaxed);
        }

        if !is_enabled || is_paused {
            duplicator.release_held_frame();
            win_event_monitor.disarm_autoscroll();
            active_job_scroll = None;
            if scroll_cloak_active {
                cloak_for_scroll.store(false, Ordering::Release);
                scroll_cloak_active = false;
            }
            if is_enabled != prev_enabled || is_paused != prev_paused {
                prev_enabled = is_enabled;
                prev_paused = is_paused;
                let visible = tracker.visible_blocks_snapshot();
                publish_scene_atomic(
                    &scene_slot,
                    &scroll_visual_offset,
                    &render_wake,
                    &mut generation,
                    is_enabled,
                    is_paused,
                    cfg.manga_mode,
                    width,
                    height,
                    now_ms,
                    total_scroll_x,
                    total_scroll_y,
                    &visible,
                );
            }
            thread::sleep(Duration::from_millis(50));
            continue;
        }
        let state_changed = is_enabled != prev_enabled || is_paused != prev_paused;
        prev_enabled = is_enabled;
        prev_paused = is_paused;

        // Live Audio Captions mode (`WASAPI + Whisper-Tiny`): isolate completely from screen OCR
        // so enabling Audio Captions translates ONLY spoken desktop audio into bottom subtitles
        // instead of painting OCR boxes over the video/browser screen (0% DXGI/OCR overhead).
        if is_audio_mode {
            duplicator.release_held_frame();
            if scroll_cloak_active {
                cloak_for_scroll.store(false, Ordering::Release);
                scroll_cloak_active = false;
            }
            if !tracker.blocks().is_empty() || state_changed || generation == 0 {
                abort_epoch.fetch_add(1, Ordering::Release);
                tracker.clear_blocks();
                tracker.force_full_rescan();
                total_scroll_x = 0.0;
                total_scroll_y = 0.0;
                publish_scene_atomic(
                    &scene_slot,
                    &scroll_visual_offset,
                    &render_wake,
                    &mut generation,
                    is_enabled,
                    is_paused,
                    cfg.manga_mode,
                    width,
                    height,
                    now_ms,
                    0.0,
                    0.0,
                    &[],
                );
            }
            thread::sleep(Duration::from_millis(40));
            continue;
        }

        // Refresh active foreground scrollable content viewport (~4 Hz) so browser chrome and
        // taskbar are excluded from OCR, 1px strip flow correlation, and DirectComposition clip.
        if last_fg_check.is_none_or(|t| t.elapsed() >= Duration::from_millis(250)) {
            last_fg_check = Some(Instant::now());
            let host_hwnd = excluded_host_hwnd.load(Ordering::Acquire);
            cached_content_rect = foreground_content_viewport_rect(
                cfg.monitor_index,
                host_hwnd,
                width,
                height,
                monitor_dpi_scale,
            );
            let active_clip = user_region
                .and_then(|r| r.clamp_to_bounds(width as f32, height as f32))
                .or(cached_content_rect);
            *viewport_clip_slot.lock() = active_clip;
            tracker.set_viewport_rect(active_clip);
            tracker.set_client_viewport_area(
                active_clip.map_or((width as f32) * (height as f32), RectF::area),
            );
            if let Some(ref mut flow) = gpu_flow
                && let Some(cr) = active_clip
            {
                let top_m = cr.y.round().max(0.0) as u32;
                let bot_m = (height as f32 - cr.bottom()).round().max(0.0) as u32;
                flow.set_vertical_margins(top_m, bot_m);
            }
        }

        let hook_motion = win_event_monitor.take_delta();
        let is_ocr_busy_now = ocr_busy.load(Ordering::Acquire);
        if !is_ocr_busy_now {
            active_job_scroll = None;
        }
        // 750 ms smooth-scroll flow window covers Chromium/Brave/Edge smooth-scroll deceleration
        // curves (~450-650 ms), touchpad inertia tails, AND active middle-click autoscroll (`⇕`)
        // so optical flow never cuts off during continuous reading-speed scrolling.
        let autoscroll_active = win_event_monitor.is_autoscroll_active();
        let user_scroll_active = is_scroll_reconciling;
        let active_scroll_motion = tracker.is_scrolling()
            || autoscroll_active
            || win_event_monitor.is_user_scrolling_recently(320);
        let user_hscroll_active = win_event_monitor.is_user_hscrolling_recently(320);
        let user_scroll_cloak_hold = win_event_monitor.is_user_scrolling_recently(600);
        let autoscroll_cloak_hold = autoscroll_active
            && (last_autoscroll_motion_ms == 0
                || now_ms.saturating_sub(last_autoscroll_motion_ms) <= 1_200);
        let mut scroll_cloak_just_engaged = false;
        if cfg.visible_in_capture {
            let want_scroll_cloak = !is_subtitle_mode
                && !tracker.blocks().is_empty()
                && (user_scroll_cloak_hold
                    || autoscroll_cloak_hold
                    || tracker.is_scrolling()
                    || tracker.has_pending_rescan()
                    || (scroll_cloak_active && is_ocr_busy_now));
            if want_scroll_cloak && !scroll_cloak_active {
                cloak_for_scroll.store(true, Ordering::Release);
                let target_ep = cloak_req_epoch.fetch_add(1, Ordering::AcqRel).wrapping_add(1);
                {
                    let (lock, cvar) = &*render_wake;
                    let _g = lock.lock();
                    cvar.notify_one();
                }
                let wait_t0 = Instant::now();
                while !(cloak_applied.load(Ordering::Acquire)
                    && cloak_applied_epoch.load(Ordering::Acquire) >= target_ep)
                    && wait_t0.elapsed() < Duration::from_millis(25)
                {
                    thread::sleep(Duration::from_millis(1));
                }
                scroll_cloak_active = cloak_applied.load(Ordering::Acquire)
                    && cloak_applied_epoch.load(Ordering::Acquire) >= target_ep;
                scroll_cloak_just_engaged = scroll_cloak_active;
                if scroll_cloak_active {
                    // Drain any pre-cloak buffered frame FIRST, then wait >= 12ms (at least 2
                    // VSyncs on 200/240 Hz displays) so DWM finishes compositing
                    // `WDA_EXCLUDEFROMCAPTURE` into DXGI's next coalesced desktop frame.
                    let _ = duplicator.acquire_frame(0);
                    wait_for_dwm_cloak_settle();
                }
            } else if !want_scroll_cloak
                && scroll_cloak_active
                && !is_ocr_busy_now
                && res_rx.is_empty()
            {
                cloak_for_scroll.store(false, Ordering::Release);
                cloak_req_epoch.fetch_add(1, Ordering::AcqRel);
                {
                    let (lock, cvar) = &*render_wake;
                    let _g = lock.lock();
                    cvar.notify_one();
                }
                scroll_cloak_active = false;
                ignore_present_dirty_until_ms = now_ms.saturating_add(45);
            }
        }

        // `AcquireNextFrame` wakes immediately from the kernel the instant DWM finishes
        // compositing a new desktop frame (with `ReleaseFrame` right before it for zero missed
        // frames and zero extra VSync stall).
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
                    gpu_keyframe_is_clean = !cfg.visible_in_capture;
                }
                continue;
            }
            Err(err) => {
                tracing::warn!(error = %err, "DXGI capture transient error");
                thread::sleep(Duration::from_millis(100));
                continue;
            }
        };

        let mut captured_frame_updated = false;
        let (motion, dirty_rects, dirty_viewport_frac) = match acquired {
            Some(meta) => {
                captured_frame_updated = meta.desktop_updated;
                let viewport_area = cached_content_rect
                    .map_or((width as f32) * (height as f32), RectF::area)
                    .max(1.0);
                let dirty_frac = compute_dirty_coverage_fraction(&meta.dirty_rects, viewport_area);

                // Universal Idle Scroll Gate: if NO real user scroll input occurred within the
                // smooth-scroll window, lock HLSL optical flow strictly at `dy = 0`. Even with
                // `WDA_EXCLUDEFROMCAPTURE` (`visible_in_capture == false`), DWM notifies DXGI with
                // `dirty_frac = 1.0` on our own DirectComposition Present(), so never treat raw
                // `dirty_frac` as a programmatic scroll trigger.
                let scroll_input_permits_flow = user_scroll_active || tracker.is_scrolling();
                // Keep GPU optical flow running whenever blocks are painted OR an OCR/NMT job is
                // in flight (`is_ocr_busy_now`), so `total_scroll_y` ALWAYS tracks motion between
                // `ScanJob` capture and `ScanResult` arrival (fixing newly translated blocks
                // landing below scrolled-in manga bubbles!).
                let need_scroll_tracking = !tracker.blocks().is_empty() || is_ocr_busy_now;
                // When `tracker.blocks().is_empty()`, nothing is painted on the overlay so DXGI
                // capture is already 100% clean even with `visible_in_capture == true`.
                let capture_flow_safe = !cfg.visible_in_capture
                    || tracker.blocks().is_empty()
                    || (scroll_cloak_active
                        && (gpu_keyframe_is_clean || !scroll_cloak_just_engaged));

                // Skip HLSL optical flow completely in Cinema/Game Subtitle Mode, when neither
                // active blocks nor an in-flight OCR job need scroll compensation, when idle
                // without scroll input, or when WinEvent/DWM already provided displacement.
                let need_gpu_flow = !is_subtitle_mode
                    && meta.desktop_updated
                    && hook_motion.is_none()
                    && meta.dwm_motion.is_none()
                    && need_scroll_tracking
                    && scroll_input_permits_flow
                    && capture_flow_safe;

                let frame_visibly_changed = meta.desktop_updated && dirty_frac > 0.05;
                let gpu_motion = if need_gpu_flow && let Some(ref mut flow) = gpu_flow {
                    let flow_t0 = Instant::now();
                    let raw_mv = flow
                        .compute_motion_with_active_scroll(
                            active_scroll_motion,
                            frame_visibly_changed,
                        )
                        .unwrap_or(MotionVector::ZERO);
                    // On-demand horizontal (X-axis) column-signature correlation (Workstream 6):
                    // zero GPU dispatches when idle or scrolling cleanly vertically.
                    let want_hflow = user_hscroll_active
                        || (active_scroll_motion
                            && raw_mv.source == MotionSource::None
                            && frame_visibly_changed);
                    let chosen_mv = if want_hflow
                        && let Ok(h_mv) =
                            flow.compute_horizontal_motion_with_active_scroll(active_scroll_motion)
                        && h_mv.source != MotionSource::None
                        && h_mv.dx.abs() >= raw_mv.dy.abs().max(0.45)
                    {
                        h_mv
                    } else {
                        raw_mv
                    };
                    if flow.take_low_conf_or_dead_reckon_flag() {
                        tracker.note_flow_uncertainty();
                    }
                    telemetry
                        .last_flow_us
                        .store(flow_t0.elapsed().as_micros() as u64, Ordering::Relaxed);
                    // When no scroll input was observed (`programmatic_full_shift` fallback only),
                    // require high-confidence uniform shift (>= 0.85, >= 4px) to accept motion.
                    let programmatic_verified =
                        chosen_mv.confidence >= 0.85 && chosen_mv.magnitude_l1() >= 4.0;
                    if user_scroll_active || tracker.is_scrolling() || programmatic_verified {
                        chosen_mv
                    } else {
                        MotionVector::ZERO
                    }
                } else {
                    // Never overwrite `gpu_flow`'s clean keyframe with uncloaked overlay-polluted
                    // pixels while `visible_in_capture == true` and blocks are painted on screen.
                    let frame_is_clean_for_ref = !cfg.visible_in_capture
                        || scroll_cloak_active
                        || tracker.blocks().is_empty();
                    let had_clean_kf = gpu_keyframe_is_clean;
                    if !is_subtitle_mode
                        && meta.desktop_updated
                        && frame_is_clean_for_ref
                        && let Some(ref mut flow) = gpu_flow
                        && flow.sync_reference_frame().is_ok()
                    {
                        gpu_keyframe_is_clean = true;
                    }
                    if (scroll_cloak_just_engaged && !had_clean_kf && meta.desktop_updated)
                        || (!is_subtitle_mode
                            && meta.desktop_updated
                            && tracker.blocks().is_empty()
                            && (user_scroll_active || meta.dwm_motion.is_some()))
                    {
                        // Also notify `ScrollTracker` when scrolling across empty / artwork-only
                        // manga panels so `ScanFull` always fires once scrolling settles on the
                        // next speech-bubble panel instead of getting skipped during `ocr_busy`.
                        tracker.mark_external_scroll_activity(now_ms);
                    }
                    if autoscroll_active && meta.desktop_updated && !scroll_cloak_active {
                        // Resuming middle-click autoscroll after a motionless reading pause:
                        // wake `autoscroll_cloak_hold` immediately for the next frame.
                        last_autoscroll_motion_ms = now_ms;
                    }
                    MotionVector::ZERO
                };

                let combined = if let Some(hm) = hook_motion {
                    hm
                } else if let Some(dm) = meta.dwm_motion {
                    dm
                } else {
                    gpu_motion
                };
                (combined, meta.dirty_rects, dirty_frac)
            }
            None => (hook_motion.unwrap_or(MotionVector::ZERO), Vec::new(), 0.0),
        };

        let had_blocks = !tracker.visible_blocks_snapshot().is_empty();
        if motion.source != MotionSource::None
            && motion.magnitude_l1() >= if active_scroll_motion { 0.01 } else { 0.35 }
        {
            total_scroll_x += motion.dx;
            total_scroll_y += motion.dy;
            if autoscroll_active {
                win_event_monitor.touch_autoscroll_activity();
                last_autoscroll_motion_ms = now_ms;
            }
            // Abort stale in-flight NMT only when cumulative scroll exceeds 85% of viewport
            // so steady reading-speed scrolling does not kill valid OCR/NMT waves prematurely.
            let cum_exceeded = active_job_scroll.is_some_and(|(jx, jy)| {
                (total_scroll_y - jy).abs() > (height as f32) * 0.85
                    || (total_scroll_x - jx).abs() > (width as f32) * 0.85
            });
            if motion.dy.abs() > (height as f32) * 0.45
                || motion.dx.abs() > (width as f32) * 0.45
                || cum_exceeded
            {
                abort_epoch.fetch_add(1, Ordering::Release);
                active_job_scroll = None;
                pending_full_clean_sig = None;
                last_full_clean_sig = None;
                clean_frame_idle = false;
                tracker.mark_unscanned_gaps();
            }
        }

        // Even with `WDA_EXCLUDEFROMCAPTURE` (`visible_in_capture == false`), DWM sends
        // `desktop_updated = true` + `dirty_viewport_frac = 1.0` whenever our DirectComposition
        // swap chain calls `Present()`. Apply the present-settle and clean-frame-idle echo
        // barrier uniformly across BOTH `visible_in_capture = false` and `visible_in_capture = true`.
        let still_settling_present = now_ms < ignore_present_dirty_until_ms;
        let dirty_after_quiet = !is_subtitle_mode
            && clean_frame_idle
            && !dirty_rects.is_empty()
            && (last_dirty_activity_ms == 0
                || now_ms.saturating_sub(last_dirty_activity_ms) >= 150);
        if !dirty_rects.is_empty() {
            last_dirty_activity_ms = now_ms;
        }
        let effective_dirty: &[RectF] = if still_settling_present
            || (!is_subtitle_mode && clean_frame_idle && !dirty_after_quiet)
        {
            &[]
        } else {
            &dirty_rects
        };
        let effective_dirty_frac = compute_dirty_coverage_fraction(
            effective_dirty,
            cached_content_rect.map_or((width as f32 * height as f32).max(1.0), |cr| cr.area()),
        );
        // Self-echo barrier: evaluate manga slide/swipe transitions strictly AFTER present-settle
        // and echo filtering. Only a real horizontal motion impulse (`|dx| >= 24 px`) may fire
        // here; full-viewport dirty flashes ALWAYS wait for clean-frame pixel verification below
        // (`changed_fraction >= 0.30`) in BOTH `visible_in_capture` modes.
        let slide_transition = should_trigger_manga_slide_transition(
            cfg.manga_mode,
            is_subtitle_mode,
            !tracker.blocks().is_empty(),
            tracker.is_scrolling(),
            cfg.visible_in_capture,
            still_settling_present,
            user_scroll_active,
            user_hscroll_active,
            captured_frame_updated,
            effective_dirty_frac,
            motion.dx,
            None,
        );
        if slide_transition {
            abort_epoch.fetch_add(1, Ordering::Release);
            active_job_scroll = None;
            total_scroll_x = 0.0;
            total_scroll_y = 0.0;
            tracker.trigger_slide_transition(now_ms);
            publish_scene_atomic(
                &scene_slot,
                &scroll_visual_offset,
                &render_wake,
                &mut generation,
                is_enabled,
                is_paused,
                cfg.manga_mode,
                width,
                height,
                now_ms,
                0.0,
                0.0,
                &[],
            );
            last_published_visible_ids.clear();
            tracing::info!(
                effective_dirty_frac,
                dx = motion.dx,
                "slide/swipe manga transition detected; clearing overlay and waiting for stable frames"
            );
        }
        let mut decision = tracker.on_frame_with_scroll_activity(
            now_ms,
            motion,
            effective_dirty,
            ocr_busy.load(Ordering::Acquire),
            active_scroll_motion,
        );
        if dirty_after_quiet
            && !is_subtitle_mode
            && !still_settling_present
            && !ocr_busy.load(Ordering::Acquire)
            && !tracker.is_scrolling()
            && !tracker.has_pending_rescan()
            && !tracker.is_in_slide_settle()
        {
            decision = ScanDecision::ScanFull;
        }
        if pending_context_pixel_check && !ocr_busy.load(Ordering::Acquire) {
            decision = ScanDecision::ScanFull;
            if is_subtitle_mode {
                pending_context_pixel_check = false;
            }
        }
        if matches!(decision, ScanDecision::Skip) {
            tracing::trace!(
                dirty_rects = dirty_rects.len(),
                effective_dirty_rects = effective_dirty.len(),
                dirty_viewport_frac,
                tracker_blocks = tracker.blocks().len(),
                ocr_busy = ocr_busy.load(Ordering::Acquire),
                "live trace: capture -> tracker skipped"
            );
        } else {
            tracing::info!(
                visible_in_capture = cfg.visible_in_capture,
                captured_frame = true,
                desktop_updated = captured_frame_updated,
                dirty_rects = dirty_rects.len(),
                effective_dirty_rects = effective_dirty.len(),
                dirty_viewport_frac,
                tracker_decision = ?decision,
                tracker_blocks = tracker.blocks().len(),
                ocr_busy = ocr_busy.load(Ordering::Acquire),
                "live trace: capture -> tracker"
            );
        }

        // When Discord/OBS capture visibility (`WDA_NONE`) is enabled and blocks are already
        // painted on screen, briefly cloak the overlay from capture for ~1 frame right before
        // grabbing OCR pixels so DXGI reads 100% clean source text underneath (0% monitor flicker!).
        let need_ocr_cloak = cfg.visible_in_capture
            && !scroll_cloak_active
            && !matches!(decision, ScanDecision::Skip)
            && !tracker.blocks().is_empty();
        let mut cloak_frame_verified = true;
        let mut cloak_wait_ms = 0u64;
        if need_ocr_cloak {
            let cloak_t0 = Instant::now();
            cloak_for_ocr.store(true, Ordering::Release);
            let target_ep = cloak_req_epoch.fetch_add(1, Ordering::AcqRel).wrapping_add(1);
            {
                let (lock, cvar) = &*render_wake;
                let _g = lock.lock();
                cvar.notify_one();
            }
            let wait_t0 = Instant::now();
            while !(cloak_applied.load(Ordering::Acquire)
                && cloak_applied_epoch.load(Ordering::Acquire) >= target_ep)
                && wait_t0.elapsed() < Duration::from_millis(30)
            {
                thread::sleep(Duration::from_millis(1));
            }
            let cloak_acked = cloak_applied.load(Ordering::Acquire)
                && cloak_applied_epoch.load(Ordering::Acquire) >= target_ep;
            if cloak_acked {
                // Drain any pre-cloak buffered frame FIRST, wait >= 12ms (at least 2 VSyncs on
                // 200/240 Hz monitors) so `WDA_EXCLUDEFROMCAPTURE` is composited by DWM, and verify
                // that DXGI actually delivered a fresh updated frame (fail-closed: never run OCR on
                // a stale uncloaked frame containing our own Turkish overlay boxes!).
                let _ = duplicator.acquire_frame(0);
                wait_for_dwm_cloak_settle();
                cloak_frame_verified = matches!(
                    duplicator.acquire_frame(65),
                    Ok(Some(ref m)) if m.desktop_updated
                );
            } else {
                cloak_frame_verified = false;
            }
            cloak_wait_ms = cloak_t0.elapsed().as_millis() as u64;
            // A missed verification remains pending through `on_scan_dropped()` below.
            if cloak_frame_verified
                && !is_subtitle_mode
                && let Some(ref mut flow) = gpu_flow
                && flow.sync_reference_frame().is_ok()
            {
                gpu_keyframe_is_clean = true;
            }
        }

        // Verify candidate scans against the clean underlying desktop frame in BOTH
        // `visible_in_capture = false` (0 ms cloak wait — already overlay-free) and
        // `visible_in_capture = true` (post-cloak). This downsampled luma grid distinguishes
        // genuine underlying content updates from DWM DirectComposition Present echoes and
        // avoids redundant full-screen OCR storms when the page has not changed.
        if !is_subtitle_mode && !matches!(decision, ScanDecision::Skip) && cloak_frame_verified {
            let full_frame = RectF::new(0.0, 0.0, width as f32, height as f32);
            if let Ok((fw, fh, bgra)) = duplicator.read_roi_bgra(full_frame) {
                let curr_clean_frame = CleanFrameSignature::from_bgra(fw, fh, &bgra);
                let mut accept_clean_baseline = true;
                let is_full_candidate = matches!(decision, ScanDecision::ScanFull);
                let must_fill_gaps = tracker.has_unscanned_gaps();
                // Full-screen scans compare against `last_full_clean_sig` (NEVER overwritten by
                // partial `ScanRoi` strips) so post-scroll `ScanFull` is never fooled by a recent
                // edge strip returning `changed_fraction == 0.0`.
                let baseline_ref = if is_full_candidate {
                    last_full_clean_sig.as_ref().or(prev_clean_frame.as_ref())
                } else {
                    prev_clean_frame.as_ref()
                };
                if let Some(prev) = baseline_ref {
                    let changed_fraction = prev.changed_fraction(&curr_clean_frame);
                    let changed_bounds = prev.changed_bounds(&curr_clean_frame);
                    tracing::info!(
                        changed_fraction,
                        localized = changed_fraction < CLEAN_FRAME_MAJOR_CHANGE_THRESHOLD,
                        must_fill_gaps,
                        is_full_candidate,
                        "live trace: clean frame verification"
                    );
                    let localized = changed_fraction < CLEAN_FRAME_MAJOR_CHANGE_THRESHOLD;
                    let verified_slide = should_trigger_manga_slide_transition(
                        cfg.manga_mode,
                        is_subtitle_mode,
                        !tracker.blocks().is_empty(),
                        tracker.is_scrolling(),
                        cfg.visible_in_capture,
                        false,
                        user_scroll_active,
                        user_hscroll_active,
                        captured_frame_updated,
                        effective_dirty_frac,
                        motion.dx,
                        Some(changed_fraction),
                    );
                    if verified_slide {
                        abort_epoch.fetch_add(1, Ordering::Release);
                        active_job_scroll = None;
                        total_scroll_x = 0.0;
                        total_scroll_y = 0.0;
                        tracker.trigger_slide_transition(now_ms);
                        decision = ScanDecision::Skip;
                        publish_scene_atomic(
                            &scene_slot,
                            &scroll_visual_offset,
                            &render_wake,
                            &mut generation,
                            is_enabled,
                            is_paused,
                            cfg.manga_mode,
                            width,
                            height,
                            now_ms,
                            0.0,
                            0.0,
                            &[],
                        );
                        last_published_visible_ids.clear();
                        tracing::info!(
                            changed_fraction,
                            dx = motion.dx,
                            "verified slide/swipe manga transition detected; clearing overlay and waiting for stable frames"
                        );
                    } else if !localized || changed_fraction >= 0.45 {
                        abort_epoch.fetch_add(1, Ordering::Release);
                        active_job_scroll = None;
                        tracker.clear_blocks();
                        tracker.force_full_rescan();
                        pending_context_pixel_check = false;
                        clean_frame_idle = false;
                        total_scroll_x = 0.0;
                        total_scroll_y = 0.0;
                        decision = ScanDecision::ScanFull;
                        publish_scene_atomic(
                            &scene_slot,
                            &scroll_visual_offset,
                            &render_wake,
                            &mut generation,
                            is_enabled,
                            is_paused,
                            cfg.manga_mode,
                            width,
                            height,
                            now_ms,
                            0.0,
                            0.0,
                            &[],
                        );
                        tracing::info!(
                            changed_fraction,
                            localized,
                            "major clean-frame change during scroll cleared stale blocks and forced full scan"
                        );
                    } else if changed_bounds.is_none() {
                        if must_fill_gaps && is_full_candidate {
                            // Unscanned middle paragraphs/panels remain in the viewport from a
                            // fast or ocr_busy scroll: NEVER skip `ScanFull` even when the latest
                            // clean signature matches.
                            clean_frame_idle = false;
                            pending_context_pixel_check = false;
                            decision = ScanDecision::ScanFull;
                            tracing::info!(
                                changed_fraction,
                                "forcing ScanFull despite unchanged clean baseline to fill unscanned viewport gaps"
                            );
                        } else if pending_context_pixel_check && is_scroll_reconciling {
                            // A title update during scroll is not permission to clear or full-scan
                            // the moving page. Keep the pending context check for the settled
                            // frame and ignore the cloak-only dirty burst for now.
                            clean_frame_idle = true;
                            decision = ScanDecision::Skip;
                            tracing::info!(
                                changed_fraction,
                                "unchanged clean frame during scroll; retaining blocks until settle"
                            );
                        } else {
                            tracker.discard_pending_dirty_changes(now_ms);
                            if pending_context_pixel_check {
                                // The title changed even though this low-resolution signature did
                                // not. Run a full clean-frame OCR reconciliation; its final wave
                                // decides whether old text remains on the current page.
                                clean_frame_idle = false;
                                pending_context_pixel_check = false;
                                decision = ScanDecision::ScanFull;
                                tracing::info!(
                                    changed_fraction,
                                    "clean grid unchanged after title change; forcing full OCR reconciliation"
                                );
                            } else {
                                clean_frame_idle = true;
                                decision = ScanDecision::Skip;
                                tracing::info!(
                                    changed_fraction,
                                    "clean underlying frame unchanged; keeping translations"
                                );
                            }
                        }
                    } else {
                        clean_frame_idle = false;
                        let context_reconciliation = pending_context_pixel_check;
                        pending_context_pixel_check = false;
                        let active_typing = interaction.active.iter().any(|active| *active);
                        if !must_fill_gaps
                            && is_ignorable_clean_frame_micro_change(
                                changed_fraction,
                                context_reconciliation,
                                is_scroll_reconciling,
                                active_typing,
                            )
                        {
                            // One or a few changed luma cells are usually a caret blink or glyph
                            // shimmer. Keep comparing against the last accepted baseline so real
                            // gradual content updates accumulate above the threshold.
                            tracker.discard_pending_dirty_changes(now_ms);
                            clean_frame_idle = true;
                            decision = ScanDecision::Skip;
                            accept_clean_baseline = false;
                            tracing::debug!(
                                changed_fraction,
                                threshold = CLEAN_FRAME_NOISE_THRESHOLD,
                                "ignored sub-threshold clean-frame micro-change"
                            );
                        } else if context_reconciliation && !is_scroll_reconciling {
                            abort_epoch.fetch_add(1, Ordering::Release);
                            active_job_scroll = None;
                            decision = ScanDecision::ScanFull;
                            tracing::info!(
                                changed_fraction,
                                "clean pixels changed after title change; forcing full OCR reconciliation"
                            );
                        } else if is_scroll_reconciling {
                            if matches!(decision, ScanDecision::ScanFull)
                                && !must_fill_gaps
                                && tracker.is_scrolling()
                            {
                                let strip = 320.0f32.min(height as f32);
                                let y = if motion.dy < 0.0 {
                                    height as f32 - strip
                                } else {
                                    0.0
                                };
                                let roi = tracker.expand_scroll_scan_roi(
                                    RectF::new(0.0, y, width as f32, strip),
                                    motion.dy < 0.0,
                                );
                                decision = ScanDecision::ScanRoi(roi);
                            }
                            tracing::info!(
                                changed_fraction,
                                must_fill_gaps,
                                tracker_blocks = tracker.blocks().len(),
                                "clean frame changed during scroll; preserving existing blocks"
                            );
                        } else {
                            abort_epoch.fetch_add(1, Ordering::Release);
                            active_job_scroll = None;
                            let changed_block_fraction = if tracker.blocks().is_empty() {
                                0.0
                            } else {
                                tracker
                                    .blocks()
                                    .iter()
                                    .filter(|b| prev.has_changes_in_rect(&curr_clean_frame, b.rect))
                                    .count() as f32
                                    / tracker.blocks().len() as f32
                            };
                            let major_change = changed_block_fraction >= 0.50;
                            if major_change {
                                tracing::info!(
                                    changed_fraction,
                                    changed_block_fraction,
                                    "major localized clean-frame change cleared stale blocks and forced full scan"
                                );
                                tracker.clear_blocks();
                                tracker.force_full_rescan();
                                decision = ScanDecision::ScanFull;
                                total_scroll_x = 0.0;
                                total_scroll_y = 0.0;
                                publish_scene_atomic(
                                    &scene_slot,
                                    &scroll_visual_offset,
                                    &render_wake,
                                    &mut generation,
                                    is_enabled,
                                    is_paused,
                                    cfg.manga_mode,
                                    width,
                                    height,
                                    now_ms,
                                    0.0,
                                    0.0,
                                    &[],
                                );
                            } else if !must_fill_gaps
                                && let Some(roi) = changed_bounds
                                    .and_then(|r| r.clamp_to_bounds(width as f32, height as f32))
                            {
                                // Keep all current blocks visible while refreshing only the changed
                                // clean-frame region in the background.
                                decision = ScanDecision::ScanRoi(roi);
                            }
                        }
                    }
                }
                if accept_clean_baseline {
                    // Stage full-scan clean signature in `pending_full_clean_sig` (NEVER promote
                    // to `last_full_clean_sig` until `is_final_wave` actually completes!) so an
                    // aborted/dropped Wave 2+ can never lock the page in a half-translated state.
                    if matches!(decision, ScanDecision::ScanFull) {
                        pending_full_clean_sig =
                            Some((abort_epoch.load(Ordering::Acquire), curr_clean_frame.clone()));
                    }
                    prev_clean_frame = Some(curr_clean_frame);
                }
            } else {
                tracing::warn!("clean frame verification read failed; preserving scan request");
            }
        }

        let cur_epoch = abort_epoch.load(Ordering::Acquire);
        // Always stage clean CPU BGRA pixels (~0.7 ms DMA copy) so ALL resolutions (1080p/1440p/4K)
        // receive uniform dark-theme luma defringing, 16px border padding, clean-frame color
        // sampling, and manga bubble probing without live-GPU texture races.
        let mut capture_payload = |target_roi: RectF| -> Option<(u32, u32, Vec<u8>)> {
            duplicator.read_roi_bgra(target_roi).ok()
        };

        if !cloak_frame_verified && !matches!(decision, ScanDecision::Skip) {
            tracker.on_scan_dropped();
        }
        let decision = if cloak_frame_verified {
            decision
        } else {
            ScanDecision::Skip
        };
        let (latency_reason, latency_started_at) = pending_latency_origin.unwrap_or_else(|| {
            if matches!(decision, ScanDecision::ScanRoi(_))
                && !tracker.is_scrolling()
                && is_scroll_reconciling
            {
                (
                    "scroll_stop",
                    start_instant + Duration::from_millis(tracker.last_motion_ms()),
                )
            } else {
                ("scan", Instant::now())
            }
        });
        match decision {
            ScanDecision::Skip => {}
            ScanDecision::ScanFull => {
                // Anchor `gpu_flow` cleanly to the exact frame `ScanFull` captures whenever no
                // active blocks are painted yet (or keyframe isn't clean), so any scroll while
                // OCR+NMT is in flight is measured with 0.00 px drift relative to `job_scroll_y`.
                if (!gpu_keyframe_is_clean || tracker.blocks().is_empty())
                    && !is_subtitle_mode
                    && (!cfg.visible_in_capture
                        || scroll_cloak_active
                        || tracker.blocks().is_empty())
                    && let Some(ref mut flow) = gpu_flow
                    && flow.sync_reference_frame().is_ok()
                {
                    gpu_keyframe_is_clean = true;
                }
                // Crop full scans tightly to user region or active foreground content area
                // (excluding Windows taskbar and browser top chrome) to cut wasted pixels & latency.
                let is_targeted = user_region.is_some();
                let target_roi = user_region
                    .and_then(|r| r.clamp_to_bounds(width as f32, height as f32))
                    .or(cached_content_rect)
                    .unwrap_or_else(|| RectF::new(0.0, 0.0, width as f32, height as f32));
                // SAFETY: Read-only Win32 foreground HWND query at exact pixel capture instant.
                let captured_fg_hwnd = unsafe { GetForegroundWindow().0 as isize };
                let host_hwnd_now = excluded_host_hwnd.load(Ordering::Acquire);
                let captured_host_rect = host_window_local_rect(host_hwnd_now, cfg.monitor_index);
                let roi_covered_by_host =
                    capture_belongs_to_host_window(captured_fg_hwnd, host_hwnd_now)
                        && captured_host_rect.is_some_and(|hr| {
                            target_roi
                                .intersection(hr)
                                .is_some_and(|inter| inter.area() >= target_roi.area() * 0.90)
                        });
                if roi_covered_by_host {
                    tracing::debug!(
                        captured_fg_hwnd,
                        host_hwnd = host_hwnd_now,
                        "skipping ScanFull because host Control Center covers capture ROI"
                    );
                    tracker.on_scan_dropped();
                } else {
                    let capture_t0 = Instant::now();
                    if let Some((w, h, bgra)) = capture_payload(target_roi) {
                        let capture_ms = capture_t0.elapsed().as_millis() as u64;
                        let capture_queued_at = Instant::now();
                        if job_tx
                            .try_send(ScanJob {
                                roi: user_region,
                                is_full_viewport_scan: true,
                                scroll_x: total_scroll_x,
                                scroll_y: total_scroll_y,
                                abort_epoch: cur_epoch,
                                captured_foreground_hwnd: captured_fg_hwnd,
                                host_local_rect: captured_host_rect,
                                offset_x: target_roi.x.floor().max(0.0),
                                offset_y: target_roi.y.floor().max(0.0),
                                width: w,
                                height: h,
                                dpi_scale: monitor_dpi_scale,
                                is_targeted_roi: is_targeted,
                                latency_reason,
                                latency_started_at,
                                capture_queued_at,
                                capture_ms,
                                cloak_wait_ms,
                                bgra,
                            })
                            .is_ok()
                        {
                            ocr_busy.store(true, Ordering::Release);
                            active_job_scroll = Some((total_scroll_x, total_scroll_y));
                            pending_latency_origin = None;
                        } else {
                            tracker.on_scan_dropped();
                        }
                    } else {
                        tracker.on_scan_dropped();
                    }
                }
            }
            ScanDecision::ScanRoi(roi) => {
                // Every ROI scan is bounded work (including edge strips during scroll), so it may
                // use 2x WinRT upscaling when it remains under the source budget.
                let is_targeted = true;
                let effective_roi = match user_region {
                    Some(bounds) if is_subtitle_mode => {
                        bounds.clamp_to_bounds(width as f32, height as f32)
                    }
                    Some(bounds) => roi.intersection(bounds),
                    None => match cached_content_rect {
                        Some(cr) if !is_subtitle_mode => roi.intersection(cr),
                        _ => Some(roi),
                    },
                };
                if let Some(target_roi) = effective_roi {
                    // SAFETY: Read-only Win32 foreground HWND query at exact pixel capture instant.
                    let captured_fg_hwnd = unsafe { GetForegroundWindow().0 as isize };
                    let host_hwnd_now = excluded_host_hwnd.load(Ordering::Acquire);
                    let captured_host_rect =
                        host_window_local_rect(host_hwnd_now, cfg.monitor_index);
                    let roi_covered_by_host =
                        capture_belongs_to_host_window(captured_fg_hwnd, host_hwnd_now)
                            && captured_host_rect.is_some_and(|hr| {
                                target_roi
                                    .intersection(hr)
                                    .is_some_and(|inter| inter.area() >= target_roi.area() * 0.90)
                            });
                    if roi_covered_by_host {
                        tracing::debug!(
                            captured_fg_hwnd,
                            host_hwnd = host_hwnd_now,
                            "skipping ScanRoi because host Control Center covers ROI"
                        );
                        tracker.on_scan_dropped();
                    } else {
                        let capture_t0 = Instant::now();
                        if let Some((w, h, bgra)) = capture_payload(target_roi) {
                            let capture_ms = capture_t0.elapsed().as_millis() as u64;
                            let capture_queued_at = Instant::now();
                            if job_tx
                                .try_send(ScanJob {
                                    roi: Some(target_roi),
                                    is_full_viewport_scan: false,
                                    scroll_x: total_scroll_x,
                                    scroll_y: total_scroll_y,
                                    abort_epoch: cur_epoch,
                                    captured_foreground_hwnd: captured_fg_hwnd,
                                    host_local_rect: captured_host_rect,
                                    offset_x: target_roi.x.floor().max(0.0),
                                    offset_y: target_roi.y.floor().max(0.0),
                                    width: w,
                                    height: h,
                                    dpi_scale: monitor_dpi_scale,
                                    is_targeted_roi: is_targeted,
                                    latency_reason,
                                    latency_started_at,
                                    capture_queued_at,
                                    capture_ms,
                                    cloak_wait_ms,
                                    bgra,
                                })
                                .is_ok()
                            {
                                ocr_busy.store(true, Ordering::Release);
                                active_job_scroll = Some((total_scroll_x, total_scroll_y));
                                pending_latency_origin = None;
                            } else {
                                tracker.on_scan_dropped();
                            }
                        } else {
                            tracker.on_scan_dropped();
                        }
                    }
                } else {
                    tracker.on_scan_dropped();
                }
            }
        }

        if need_ocr_cloak {
            cloak_for_ocr.store(false, Ordering::Release);
            cloak_req_epoch.fetch_add(1, Ordering::AcqRel);
            let (lock, cvar) = &*render_wake;
            let _g = lock.lock();
            cvar.notify_one();
            ignore_present_dirty_until_ms = now_ms.saturating_add(45);
        }

        let visible_now = tracker.visible_blocks_snapshot();
        let visible_ids: Vec<u64> = visible_now.iter().map(|block| block.id).collect();
        let visibility_changed = visible_ids != last_published_visible_ids;
        let has_blocks_now = !visible_now.is_empty();
        // Ghost-block fix: if the last visible block scrolled off-screen, always publish empty scene!
        let last_block_cleared = had_blocks && !has_blocks_now;
        let active_scroll_motion = active_scroll_motion
            || (motion.source != MotionSource::None && motion.magnitude_l1() >= 0.01);

        if received_new_scan
            || state_changed
            || last_block_cleared
            || visibility_changed
            || generation == 0
        {
            if !scroll_cloak_active {
                let settle_ms = if cfg.visible_in_capture {
                    45
                } else {
                    cfg.fade_in_ms.saturating_add(45)
                };
                ignore_present_dirty_until_ms = now_ms.saturating_add(settle_ms);
            }
            publish_scene_atomic(
                &scene_slot,
                &scroll_visual_offset,
                &render_wake,
                &mut generation,
                is_enabled,
                is_paused,
                cfg.manga_mode,
                width,
                height,
                now_ms,
                total_scroll_x,
                total_scroll_y,
                &visible_now,
            );
            last_published_visible_ids = visible_ids;
        } else if active_scroll_motion && has_blocks_now && !is_subtitle_mode && !is_audio_mode {
            // Zero-redraw hardware scroll: update live cumulative scroll position and wake DComp
            // render thread without re-rasterizing Direct2D/DirectWrite or calling Present().
            {
                let mut off = scroll_visual_offset.lock();
                off.0 = total_scroll_x;
                off.1 = total_scroll_y;
                off.2 = off.2.wrapping_add(1);
            }
            let (lock, cvar) = &*render_wake;
            let _g = lock.lock();
            cvar.notify_one();
        }
    }
}

/// Waits at least 2 DWM composition ticks (`>= 12 ms` even on 200/240 Hz displays) so a
/// `SetWindowDisplayAffinity(WDA_EXCLUDEFROMCAPTURE)` toggle has fully propagated into DXGI
/// Desktop Duplication before grabbing clean pixels.
#[inline]
fn wait_for_dwm_cloak_settle() {
    let t0 = Instant::now();
    crate::capture::dxgi::wait_dwm_vsync();
    crate::capture::dxgi::wait_dwm_vsync();
    if let Some(rem) = Duration::from_millis(12).checked_sub(t0.elapsed()) {
        thread::sleep(rem);
    }
}

#[allow(clippy::too_many_arguments)]
fn should_trigger_manga_slide_transition(
    manga_mode: bool,
    is_subtitle_mode: bool,
    has_blocks: bool,
    is_scrolling: bool,
    _visible_in_capture: bool,
    still_settling_present: bool,
    user_scroll_active: bool,
    user_hscroll_active: bool,
    _captured_frame_updated: bool,
    _effective_dirty_frac: f32,
    motion_dx: f32,
    verified_clean_changed_frac: Option<f32>,
) -> bool {
    if !manga_mode || is_subtitle_mode || !has_blocks || is_scrolling || still_settling_present {
        return false;
    }
    // Genuine horizontal slide/swipe velocity impulse (distinct from user horizontal pan).
    if motion_dx.abs() >= 24.0 && !user_hscroll_active {
        return true;
    }
    if user_scroll_active {
        return false;
    }
    // Even with `WDA_EXCLUDEFROMCAPTURE` (`visible_in_capture == false`), DWM notifies DXGI with
    // `desktop_updated = true, dirty_viewport_frac = 1.0` when our DirectComposition swap chain
    // calls `Present()`. Always require clean-frame pixel proof (`>= 0.30`) before wiping the
    // overlay for a manga slide/swipe transition.
    verified_clean_changed_frac.is_some_and(|frac| frac >= 0.30)
}

#[allow(clippy::too_many_arguments)]
fn publish_scene_atomic(
    scene_slot: &RwLock<Arc<OverlayScene>>,
    scroll_visual_offset: &Mutex<(f32, f32, u64)>,
    render_wake: &(Mutex<u64>, Condvar),
    generation: &mut u64,
    enabled: bool,
    paused: bool,
    manga_mode: bool,
    width: u32,
    height: u32,
    now_ms: u64,
    baked_scroll_x: f32,
    baked_scroll_y: f32,
    blocks: &[TrackedBlock],
) {
    let mut deduped = blocks.to_vec();
    crate::capture::tracker::deduplicate_overlapping_blocks(&mut deduped);
    tracing::info!(
        generation = generation.wrapping_add(1),
        enabled,
        paused,
        blocks = deduped.len(),
        visible_blocks = deduped
            .iter()
            .filter(|b| !b.translated_text.trim().is_empty())
            .count(),
        "live trace: scene published"
    );
    *generation = generation.wrapping_add(1);
    let snapshot = Arc::new(OverlayScene {
        generation: *generation,
        enabled,
        paused,
        manga_mode,
        screen_width: width,
        screen_height: height,
        now_ms,
        baked_scroll_x,
        baked_scroll_y,
        blocks: deduped,
    });
    // Hold `scroll_visual_offset` while swapping `scene_slot` so the render thread always observes
    // matching `(baked_scroll_y, live_sy)` -> zero 1-frame double-shift flicker.
    {
        let mut off = scroll_visual_offset.lock();
        *scene_slot.write() = snapshot;
        off.0 = baked_scroll_x;
        off.1 = baked_scroll_y;
        off.2 = off.2.wrapping_add(1);
    }
    let (lock, cvar) = render_wake;
    *lock.lock() = *generation;
    cvar.notify_one();
}

/// Tracks active foreground window HWND & title (which changes immediately on browser tab switch
/// or page navigation) plus major viewport visual replacement (`> 35%` dirty coverage) to trigger
/// instant overlay clearing with zero stale/zombie residue.
/// Distinguishes dynamic same-tab title counters (`Page 3`, `(2)`, `12/34`) from genuine
/// foreground tab/window switches so reader page indicators never abort live NMT waves.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ContextSwitchKind {
    None,
    DynamicCounterOnly,
    RealSwitch,
}

#[derive(Debug, Default)]
pub(crate) struct ForegroundContextTracker {
    last_hwnd: isize,
    last_title: String,
    last_raw_title: String,
    initialized: bool,
    null_hwnd_since_ms: Option<u64>,
}

impl ForegroundContextTracker {
    /// Creates an uninitialized foreground window/title tracker.
    pub(crate) fn new() -> Self {
        Self::default()
    }

    /// Evaluates whether the foreground HWND or normalized base title switched (tab/app change),
    /// only updated a dynamic reader counter (`Page 3`, `(2)`), or stayed unchanged.
    pub(crate) fn check_context_switch_at(
        &mut self,
        hwnd: isize,
        title: &str,
        minimized: bool,
        now_ms: u64,
    ) -> ContextSwitchKind {
        let base_title = normalize_foreground_title(title);
        if !self.initialized {
            if hwnd == 0 && !minimized {
                return ContextSwitchKind::None;
            }
            self.last_hwnd = hwnd;
            self.last_title.clear();
            self.last_title.push_str(&base_title);
            self.last_raw_title.clear();
            self.last_raw_title.push_str(title.trim());
            self.initialized = true;
            return ContextSwitchKind::None;
        }
        if hwnd == 0 && !minimized {
            let since = *self.null_hwnd_since_ms.get_or_insert(now_ms);
            if now_ms.saturating_sub(since) < FOREGROUND_NULL_HWND_DEBOUNCE_MS {
                return ContextSwitchKind::None;
            }
        } else {
            self.null_hwnd_since_ms = None;
        }
        if minimized || hwnd == 0 {
            let changed = self.last_hwnd != 0 || !self.last_title.is_empty();
            self.last_hwnd = 0;
            self.last_title.clear();
            self.last_raw_title.clear();
            return if changed {
                ContextSwitchKind::RealSwitch
            } else {
                ContextSwitchKind::None
            };
        }
        let raw_trimmed = title.trim();
        if hwnd != self.last_hwnd || base_title != self.last_title {
            self.last_hwnd = hwnd;
            self.last_title.clear();
            self.last_title.push_str(&base_title);
            self.last_raw_title.clear();
            self.last_raw_title.push_str(raw_trimmed);
            ContextSwitchKind::RealSwitch
        } else if raw_trimmed != self.last_raw_title {
            self.last_raw_title.clear();
            self.last_raw_title.push_str(raw_trimmed);
            ContextSwitchKind::DynamicCounterOnly
        } else {
            ContextSwitchKind::None
        }
    }

    /// Returns `true` when the active window or its normalized base title changed (tab/URL switch),
    /// or it was minimized / lost focus.
    #[cfg(test)]
    pub(crate) fn check_window_switch_at(
        &mut self,
        hwnd: isize,
        title: &str,
        minimized: bool,
        now_ms: u64,
    ) -> bool {
        self.check_context_switch_at(hwnd, title, minimized, now_ms)
            == ContextSwitchKind::RealSwitch
    }
}

const FOREGROUND_NULL_HWND_DEBOUNCE_MS: u64 = 150;

#[inline]
fn is_ignorable_clean_frame_micro_change(
    changed_fraction: f32,
    context_reconciliation: bool,
    is_scrolling: bool,
    active_typing: bool,
) -> bool {
    changed_fraction < CLEAN_FRAME_NOISE_THRESHOLD
        && !context_reconciliation
        && !is_scrolling
        && !active_typing
}

fn normalize_foreground_title(title: &str) -> String {
    let mut s = title.trim();
    // Strip leading notification badges/dots (`(2) `, `(14) `, `• `, `· `, `● `).
    loop {
        if let Some(rest) = s
            .strip_prefix('•')
            .or_else(|| s.strip_prefix('·'))
            .or_else(|| s.strip_prefix('●'))
        {
            s = rest.trim_start();
            continue;
        }
        if let Some(after_open) = s.strip_prefix('(')
            && let Some(close_idx) = after_open.find(')')
            && close_idx > 0
            && after_open[..close_idx].bytes().all(|b| b.is_ascii_digit())
        {
            s = after_open[close_idx + 1..].trim_start();
            continue;
        }
        break;
    }
    // Strip trailing browser application branding (`- Brave`, `- Google Chrome`, `- Microsoft Edge`,
    // `— Mozilla Firefox`, etc.) so dynamic page/chapter counters placed right before the browser
    // suffix (`Manga - Page 3 - Brave`) are recognized and stripped consistently.
    const BROWSER_SUFFIXES: &[&str] = &[
        " - brave",
        " — brave",
        " - google chrome",
        " — google chrome",
        " - microsoft edge",
        " — microsoft edge",
        " - mozilla firefox",
        " — mozilla firefox",
        " - opera",
        " - opera gx",
        " - vivaldi",
        " - waterfox",
        " - floorp",
        " - arc",
        " - chromium",
    ];
    let mut base = s.to_string();
    loop {
        let lower = base.to_ascii_lowercase();
        let mut stripped = false;
        for suf in BROWSER_SUFFIXES {
            if lower.ends_with(suf) && base.len() > suf.len() {
                base.truncate(base.len() - suf.len());
                base = base.trim_end().to_string();
                stripped = true;
                break;
            }
        }
        if !stripped {
            break;
        }
    }
    // Remove embedded dynamic reader counter segments (` - Page 12/40 - `, ` | 12/40 | `, ` - Ch. 5`)
    // while keeping genuine site/series/tab names intact.
    let mut segments: Vec<String> = Vec::new();
    for seg in base.split(" - ") {
        let seg_t = seg.trim();
        if seg_t.is_empty() || is_dynamic_reader_counter_segment(seg_t) {
            continue;
        }
        let mut cleaned = seg_t.to_string();
        loop {
            let next = strip_trailing_reader_counter(cleaned.trim_end());
            if next.len() == cleaned.len() {
                break;
            }
            cleaned = next
                .trim_end_matches([' ', '-', '–', '—', '|', '·', '•'])
                .to_string();
        }
        if !cleaned.is_empty() {
            segments.push(cleaned);
        }
    }
    if segments.is_empty() {
        base
    } else {
        segments.join(" - ")
    }
}

fn is_dynamic_reader_counter_segment(seg: &str) -> bool {
    let trimmed = seg.trim();
    if trimmed.is_empty() {
        return false;
    }
    let no_ws: String = trimmed.chars().filter(|c| !c.is_whitespace()).collect();
    if let Some((a, b)) = no_ws.split_once('/')
        && !a.is_empty()
        && !b.is_empty()
        && a.bytes().all(|x| x.is_ascii_digit())
        && b.bytes().all(|x| x.is_ascii_digit())
    {
        return true;
    }
    let low = trimmed.to_ascii_lowercase();
    for prefix in [
        "page ", "page", "pg. ", "pg ", "p. ", "ch. ", "ch ", "chapter ", "ep. ", "ep ",
        "episode ",
    ] {
        if let Some(rest) = low.strip_prefix(prefix) {
            let rest_clean: String = rest.chars().filter(|c| !c.is_whitespace()).collect();
            if !rest_clean.is_empty()
                && rest_clean
                    .bytes()
                    .all(|x| x.is_ascii_digit() || matches!(x, b'/' | b'-' | b'.'))
            {
                return true;
            }
        }
    }
    false
}

fn strip_trailing_reader_counter(s: &str) -> &str {
    // Strip trailing `12/40`, `12 / 40`, `Page 12`, `Ch. 5`, `Chapter 5`, or lone `Page`.
    if let Some((prefix, _)) = s.rsplit_once([' ', '-', '|', '—', '–']) {
        let tail = s[prefix.len() + 1..].trim();
        let tail_no_ws: String = tail.chars().filter(|c| !c.is_whitespace()).collect();
        let low = tail.to_ascii_lowercase();
        if matches!(low.as_str(), "page" | "p." | "ch" | "ch." | "chapter" | "pg" | "pg.") {
            return prefix;
        }
        if let Some((a, b)) = tail_no_ws.split_once('/')
            && !a.is_empty()
            && !b.is_empty()
            && a.bytes().all(|x| x.is_ascii_digit())
            && b.bytes().all(|x| x.is_ascii_digit())
        {
            return prefix;
        }
        if low.bytes().all(|x| x.is_ascii_digit())
            && let Some((before_kw, kw)) = prefix.trim_end().rsplit_once(' ')
        {
            let kw_low = kw.to_ascii_lowercase();
            if matches!(kw_low.as_str(), "page" | "p." | "ch" | "ch." | "chapter" | "pg" | "pg.") {
                return before_kw;
            }
        }
        if let Some(num) = low
            .strip_prefix("page")
            .or_else(|| low.strip_prefix("ch."))
            .or_else(|| low.strip_prefix("chapter"))
            .map(str::trim)
            && !num.is_empty()
            && num.bytes().all(|x| x.is_ascii_digit() || x == b'/')
        {
            return prefix;
        }
    }
    s
}

fn read_foreground_window_context() -> (isize, String, bool) {
    // SAFETY: Read-only Win32 foreground window & title queries.
    unsafe {
        let fg = GetForegroundWindow();
        if fg.0.is_null() {
            // Transient null foreground during focus transitions / Snipping / Alt+Tab:
            // report `minimized = false` so the 150 ms debounce absorbs brief `A -> 0 -> A` blips.
            return (0, String::new(), false);
        }
        if IsIconic(fg).as_bool() {
            return (0, String::new(), true);
        }
        if !IsWindowVisible(fg).as_bool() {
            return (0, String::new(), false);
        }
        let mut title_buf = [0u16; 256];
        let len = GetWindowTextW(fg, &mut title_buf).max(0) as usize;
        let title = String::from_utf16_lossy(&title_buf[..len.min(title_buf.len())]);
        (fg.0 as isize, title, false)
    }
}

#[inline]
fn compute_dirty_coverage_fraction(dirty_rects: &[RectF], viewport_area: f32) -> f32 {
    if dirty_rects.is_empty() || viewport_area <= 1.0 {
        return 0.0;
    }
    let total: f32 = dirty_rects.iter().map(|r| r.area()).sum();
    (total / viewport_area).clamp(0.0, 1.0)
}

// A 96×54 grid samples at roughly 20 px on a 1080p monitor. The old 48×27 grid averaged
// over 40×40 px cells and missed localized text/layout changes on low-contrast pages.
const CLEAN_FRAME_GRID_W: usize = 96;
const CLEAN_FRAME_GRID_H: usize = 54;
const CLEAN_FRAME_NOISE_THRESHOLD: f32 = 0.005;
const CLEAN_FRAME_MAJOR_CHANGE_THRESHOLD: f32 = 0.40;

#[derive(Clone, Debug)]
struct CleanFrameSignature {
    width: u32,
    height: u32,
    luma_grid: Vec<u8>,
}

impl CleanFrameSignature {
    fn from_bgra(width: u32, height: u32, bgra: &[u8]) -> Self {
        let mut luma_grid = vec![0; CLEAN_FRAME_GRID_W * CLEAN_FRAME_GRID_H];
        if width == 0 || height == 0 || bgra.len() < (width as usize) * (height as usize) * 4 {
            return Self {
                width,
                height,
                luma_grid,
            };
        }

        for gy in 0..CLEAN_FRAME_GRID_H {
            for gx in 0..CLEAN_FRAME_GRID_W {
                let x0 = gx * width as usize / CLEAN_FRAME_GRID_W;
                let x1 = ((gx + 1) * width as usize / CLEAN_FRAME_GRID_W).max(x0 + 1);
                let y0 = gy * height as usize / CLEAN_FRAME_GRID_H;
                let y1 = ((gy + 1) * height as usize / CLEAN_FRAME_GRID_H).max(y0 + 1);
                let mut sum = 0u64;
                let mut samples = 0u64;
                let step_x = ((x1 - x0) / 4).max(1);
                let step_y = ((y1 - y0) / 4).max(1);
                for y in (y0..y1.min(height as usize)).step_by(step_y) {
                    for x in (x0..x1.min(width as usize)).step_by(step_x) {
                        let i = (y * width as usize + x) * 4;
                        let b = bgra[i] as u64;
                        let g = bgra[i + 1] as u64;
                        let r = bgra[i + 2] as u64;
                        sum += (29 * b + 150 * g + 77 * r) >> 8;
                        samples += 1;
                    }
                }
                luma_grid[gy * CLEAN_FRAME_GRID_W + gx] = (sum / samples.max(1)).min(255) as u8;
            }
        }
        Self {
            width,
            height,
            luma_grid,
        }
    }

    fn changed_fraction(&self, other: &Self) -> f32 {
        if self.width != other.width || self.height != other.height {
            return 1.0;
        }
        let changed = self
            .luma_grid
            .iter()
            .zip(&other.luma_grid)
            .filter(|(a, b)| a.abs_diff(**b) >= 12)
            .count();
        changed as f32 / self.luma_grid.len().max(1) as f32
    }

    fn changed_bounds(&self, other: &Self) -> Option<RectF> {
        if self.width != other.width || self.height != other.height {
            return Some(RectF::new(
                0.0,
                0.0,
                self.width.min(other.width) as f32,
                self.height.min(other.height) as f32,
            ));
        }
        let (mut min_x, mut min_y) = (CLEAN_FRAME_GRID_W, CLEAN_FRAME_GRID_H);
        let (mut max_x, mut max_y) = (0usize, 0usize);
        for (index, (before, after)) in self.luma_grid.iter().zip(&other.luma_grid).enumerate() {
            if before.abs_diff(*after) >= 12 {
                let x = index % CLEAN_FRAME_GRID_W;
                let y = index / CLEAN_FRAME_GRID_W;
                min_x = min_x.min(x);
                min_y = min_y.min(y);
                max_x = max_x.max(x + 1);
                max_y = max_y.max(y + 1);
            }
        }
        if max_x == 0 || max_y == 0 {
            return None;
        }
        let cell_w = self.width as f32 / CLEAN_FRAME_GRID_W as f32;
        let cell_h = self.height as f32 / CLEAN_FRAME_GRID_H as f32;
        RectF::new(
            min_x as f32 * cell_w,
            min_y as f32 * cell_h,
            (max_x - min_x) as f32 * cell_w,
            (max_y - min_y) as f32 * cell_h,
        )
        .expanded(cell_w, cell_h)
        .clamp_to_bounds(self.width as f32, self.height as f32)
    }

    fn has_changes_in_rect(&self, other: &Self, rect: RectF) -> bool {
        if self.width != other.width || self.height != other.height {
            return true;
        }
        self.luma_grid
            .iter()
            .zip(&other.luma_grid)
            .enumerate()
            .any(|(index, (before, after))| {
                if before.abs_diff(*after) < 12 {
                    return false;
                }
                let x = index % CLEAN_FRAME_GRID_W;
                let y = index / CLEAN_FRAME_GRID_W;
                let cell = RectF::new(
                    x as f32 * self.width as f32 / CLEAN_FRAME_GRID_W as f32,
                    y as f32 * self.height as f32 / CLEAN_FRAME_GRID_H as f32,
                    self.width as f32 / CLEAN_FRAME_GRID_W as f32,
                    self.height as f32 / CLEAN_FRAME_GRID_H as f32,
                );
                cell.intersection(rect).is_some()
            })
    }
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
    abort_epoch: Arc<AtomicU64>,
    incomplete_scan_retry: Arc<AtomicBool>,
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
        OcrEngineMode::Hybrid => {
            match crate::ocr::onnx_ocr::HybridOcrBackend::load(
                &cfg.ocr_model_dir,
                &cfg.source_lang,
                &cfg.target_lang,
                &cfg.preferred_ocr_lang,
                cfg.nmt_intra_threads,
                cfg.paddle_high_accuracy_det,
            ) {
                Ok(backend) => Box::new(backend),
                Err(err) => {
                    tracing::warn!(error = %err, "hybrid OCR pack unavailable; falling back to WinRT OCR");
                    match WinRtOcrBackend::new_for_pair(
                        &cfg.source_lang,
                        &cfg.target_lang,
                        &cfg.preferred_ocr_lang,
                    ) {
                        Ok(backend) => {
                            *last_error.write() = Some(format!(
                                "Hybrid OCR requires the PaddleOCR mobile pack ({err}); continuing with Windows OCR ({}) until it is installed.",
                                backend.language_tag()
                            ));
                            Box::new(backend)
                        }
                        Err(winrt_err) => {
                            *last_error.write() = Some(format!(
                                "Hybrid OCR could not start ({err}) and Windows OCR fallback failed ({winrt_err})."
                            ));
                            return;
                        }
                    }
                }
            }
        }
        OcrEngineMode::PaddleOnnx => {
            // When a recognizer pack exists but its default 4.6 MB mobile detector is missing,
            // auto-fetch the mobile asset only with opt-in. Never silently select the 84 MB server
            // detector; it is reserved for the explicit high-accuracy setting.
            let rec_ready = crate::ocr::onnx_ocr::PaddlePackPaths::for_pack_with_det(
                &cfg.ocr_model_dir,
                crate::ocr::onnx_ocr::paddle_pack_for_lang(&cfg.source_lang),
                cfg.paddle_high_accuracy_det,
            )
            .is_rec_ready();
            let allow_det_upgrade =
                rec_ready && cfg.auto_download_model && !cfg.paddle_high_accuracy_det;
            match PaddleOnnxOcrBackend::load_with_det(
                &cfg.ocr_model_dir,
                &cfg.source_lang,
                allow_det_upgrade,
                cfg.nmt_intra_threads,
                cfg.paddle_high_accuracy_det,
            )
            .or_else(|_| {
                PaddleOnnxOcrBackend::load_with_det(
                    &cfg.ocr_model_dir,
                    &cfg.source_lang,
                    false,
                    cfg.nmt_intra_threads,
                    cfg.paddle_high_accuracy_det,
                )
            }) {
                Ok(p) => Box::new(p),
                Err(err) => {
                    tracing::warn!(error = %err, "PaddleOCR ONNX pack not ready; falling back to WinRT OCR");
                    match WinRtOcrBackend::new_for_pair(
                        &cfg.source_lang,
                        &cfg.target_lang,
                        &cfg.preferred_ocr_lang,
                    ) {
                        Ok(o) => {
                            *last_error.write() = Some(format!(
                                "PaddleOCR model is unavailable ({err}); using Windows OCR ({}) instead. Open Languages & OCR to download PaddleOCR or use the one-click local setup.",
                                o.language_tag()
                            ));
                            Box::new(o)
                        }
                        Err(e) => {
                            let message = format!(
                                "PaddleOCR model is unavailable ({err}) and the Windows OCR fallback could not start ({e})."
                            );
                            *last_error.write() = Some(message);
                            tracing::error!(error = %e, paddle_error = %err, "OCR initialization failed");
                            return;
                        }
                    }
                }
            }
        }
        OcrEngineMode::MangaOcr => {
            match MangaOcrBackend::load_with_det(
                &cfg.ocr_model_dir,
                false,
                cfg.nmt_intra_threads,
                cfg.paddle_high_accuracy_det,
            ) {
                Ok(m) => Box::new(m),
                Err(err) => {
                    tracing::warn!(error = %err, "MangaOCR ONNX model not ready; falling back to WinRT OCR");
                    match WinRtOcrBackend::new_for_pair(
                        &cfg.source_lang,
                        &cfg.target_lang,
                        &cfg.preferred_ocr_lang,
                    ) {
                        Ok(o) => {
                            *last_error.write() = Some(format!(
                                "MangaOCR model is unavailable ({err}); using Windows OCR ({}) instead. Open Languages & OCR to download MangaOCR.",
                                o.language_tag()
                            ));
                            Box::new(o)
                        }
                        Err(e) => {
                            let message = format!(
                                "MangaOCR model is unavailable ({err}) and the Windows OCR fallback could not start ({e})."
                            );
                            *last_error.write() = Some(message);
                            tracing::error!(error = %e, manga_error = %err, "OCR initialization failed");
                            return;
                        }
                    }
                }
            }
        }
        OcrEngineMode::WinRt => {
            match WinRtOcrBackend::new_for_pair(
                &cfg.source_lang,
                &cfg.target_lang,
                &cfg.preferred_ocr_lang,
            ) {
                Ok(o) => {
                    if !o.is_preferred_installed() {
                        tracing::info!(
                            source = %cfg.source_lang,
                            target = %cfg.target_lang,
                            active = %o.language_tag(),
                            "using installed Windows OCR language pack as automatic fallback"
                        );
                    }
                    Box::new(o)
                }
                Err(err) => {
                    *last_error.write() = Some(format!(
                        "Windows OCR could not start for {} -> {}: {err}. Install a Windows OCR pack or select PaddleOCR.",
                        cfg.source_lang, cfg.target_lang
                    ));
                    tracing::error!(error = %err, "WinRT OCR initialization failed");
                    return;
                }
            }
        }
    };
    *active_ocr_lang.write() = ocr.language_tag().to_string();

    let mut offline_translator: Option<Arc<MultiPairOfflineTranslator>> = None;
    let active_backend: Arc<dyn Translator> = match cfg.translator_mode {
        TranslatorMode::Offline => {
            let route = resolve_offline_route(&cfg.source_lang, &cfg.target_lang);
            let route_ready =
                is_offline_route_ready(&cfg.model_dir, &cfg.source_lang, &cfg.target_lang);
            if !route.is_supported() {
                let reason = format!(
                    "No offline translation pack supports {} -> {}. Choose Ultra-Lite or BYOK Ollama in the Control Center.",
                    cfg.source_lang, cfg.target_lang
                );
                *last_error.write() = Some(reason.clone());
                tracing::warn!(
                    src = %cfg.source_lang,
                    dst = %cfg.target_lang,
                    supported = false,
                    "offline route unsupported; waiting for an explicit translator choice"
                );
                Arc::new(DisabledTranslator {
                    label: "offline route unavailable",
                    reason,
                })
            } else {
                if !route_ready && !cfg.auto_download_model {
                    tracing::warn!(
                        src = %cfg.source_lang,
                        dst = %cfg.target_lang,
                        "offline route pack missing; download consent is required before translation"
                    );
                }
                tracing::info!(
                    src = %cfg.source_lang,
                    dst = %cfg.target_lang,
                    ready = route_ready,
                    auto_download = cfg.auto_download_model,
                    "initializing selected offline translation route"
                );
                match MultiPairOfflineTranslator::load_for_pair(
                    &cfg.model_dir,
                    &cfg.source_lang,
                    &cfg.target_lang,
                    cfg.auto_download_model,
                    cfg.nmt_intra_threads,
                    cfg.max_decode_tokens,
                ) {
                    Ok(local) => {
                        let local = Arc::new(local);
                        let warmup_ref = Arc::clone(&local);
                        let _ = thread::Builder::new()
                            .name("velox-onnx-warmup".to_string())
                            .spawn(move || warmup_ref.warmup());
                        offline_translator = Some(Arc::clone(&local));
                        local
                    }
                    Err(err) => {
                        let reason = format!("Offline translation is unavailable: {err}");
                        *last_error.write() = Some(reason.clone());
                        tracing::error!(%err, auto_download = cfg.auto_download_model, "offline translator initialization failed");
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
            match ContextAwareByokTranslator::new_with_options(
                cfg.byok_provider,
                key,
                cfg.byok_endpoint.clone(),
                cfg.byok_model.clone(),
                cfg.source_lang.clone(),
                cfg.target_lang.clone(),
                cfg.manga_mode,
                cfg.translate_sfx,
                cfg.glossary.clone(),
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
    let active_backend =
        crate::translate::GlossaryTranslator::wrap(active_backend, cfg.glossary.clone());
    *active_engine.write() = active_backend.model_name().to_string();

    let cache = Arc::new(TranslationCache::new(cfg.cache_capacity));
    let translator = CachedTranslator::new(active_backend, cache, Arc::clone(&telemetry));
    let idle_unload = Duration::from_secs(cfg.idle_unload_secs);
    let mut whisper_recognizer: Option<WhisperOnnxRecognizer> = None;
    let mut audio_pair_translator: Option<(String, MultiPairOfflineTranslator)> = None;
    let mut audio_caption_seq = 900_000u64;
    let mut unchanged_prose_retry_hashes = HashSet::new();
    let mut last_scan_finished: Option<Instant> = None;
    let mut trimmed_after_scan = true;
    let mut reported_missing_whisper = false;
    let mut next_scan_id = 0u64;

    tracing::info!(
        ocr_lang = ocr.language_tag(),
        mode = ?cfg.translator_mode,
        idle_unload_secs = cfg.idle_unload_secs,
        "OCR + Audio Whisper + Low-RAM translation worker ready"
    );

    let whisper_missing_msg = if cfg.ui_lang == "en" {
        "Live Audio Captions requires the Whisper-Tiny ONNX model (~93 MB). Click 'Download Whisper' to install."
    } else {
        "Canlı Sesli Altyazı için Whisper-Tiny ONNX modeli (~93 MB) indirilmeli. 'Whisper İndir' butonuna tıklayın."
    };

    while running.load(Ordering::Acquire) {
        let is_audio = audio_caption_mode.load(Ordering::Acquire);
        if is_audio {
            if whisper_recognizer.is_none() {
                if WhisperModelPaths::from_dir(&cfg.audio_model_dir).is_ready() {
                    match WhisperOnnxRecognizer::load(
                        &cfg.audio_model_dir,
                        false,
                        cfg.nmt_intra_threads,
                    ) {
                        Ok(w) => {
                            whisper_recognizer = Some(w);
                            if reported_missing_whisper {
                                *last_error.write() = None;
                                reported_missing_whisper = false;
                            }
                        }
                        Err(err) => {
                            *last_error.write() = Some(format!("Whisper yüklenemedi: {err}"));
                            tracing::warn!(error = %err, "failed to load Whisper ONNX recognizer");
                        }
                    }
                } else if !reported_missing_whisper {
                    *last_error.write() = Some(whisper_missing_msg.to_string());
                    reported_missing_whisper = true;
                }
            }
        } else if reported_missing_whisper {
            *last_error.write() = None;
            reported_missing_whisper = false;
        }

        // Wait reactively on BOTH `audio_rx` (sub-millisecond wakeup for live speech) and `job_rx`
        // (screen OCR) without stalling audio captions behind a 120 ms OCR timeout.
        enum WorkerEvent {
            Audio(Vec<f32>),
            Ocr(ScanJob),
            Idle,
            Closed,
        }
        let event = select! {
            recv(audio_rx) -> msg => match msg {
                Ok(pcm) => WorkerEvent::Audio(pcm),
                Err(_) => WorkerEvent::Idle,
            },
            recv(job_rx) -> msg => match msg {
                Ok(j) => WorkerEvent::Ocr(j),
                Err(_) => WorkerEvent::Closed,
            },
            default(Duration::from_millis(120)) => WorkerEvent::Idle,
        };

        let job = match event {
            WorkerEvent::Audio(utterance_16k) => {
                if !audio_caption_mode.load(Ordering::Acquire) {
                    continue;
                }
                if let Some(ref recognizer) = whisper_recognizer {
                    let stt_t0 = Instant::now();
                    match recognizer.transcribe_16k_with_lang(&utterance_16k, &cfg.source_lang) {
                        Ok((spoken, detected_lang)) if !spoken.trim().is_empty() => {
                            let stt_ms = stt_t0.elapsed().as_millis() as u64;
                            telemetry.last_ocr_ms.store(stt_ms, Ordering::Relaxed);
                            let eff_src = detected_lang.unwrap_or(cfg.source_lang.as_str());
                            let already_target = eff_src.eq_ignore_ascii_case(&cfg.target_lang)
                                || is_already_target_language(&spoken, eff_src, &cfg.target_lang);
                            let lang_diverged = !(eff_src.eq_ignore_ascii_case("auto")
                                || eff_src.eq_ignore_ascii_case(&cfg.source_lang)
                                || (cfg.source_lang.eq_ignore_ascii_case("auto")
                                    && eff_src.eq_ignore_ascii_case("en")));

                            let translated_opt = if already_target {
                                Some(spoken.clone())
                            } else if lang_diverged
                                && cfg.translator_mode == TranslatorMode::Offline
                            {
                                // Speech was detected in a language different from the primary
                                // offline translator's configured source (e.g. Italian/Japanese
                                // film while `source_lang` was `"auto"` or `"en"`): reuse a cached
                                // local offline pair if installed, else route cleanly online.
                                if is_offline_route_ready(&cfg.model_dir, eff_src, &cfg.target_lang)
                                {
                                    let needs_load = audio_pair_translator
                                        .as_ref()
                                        .is_none_or(|(k, _)| !k.eq_ignore_ascii_case(eff_src));
                                    if needs_load {
                                        audio_pair_translator =
                                            MultiPairOfflineTranslator::load_for_pair(
                                                &cfg.model_dir,
                                                eff_src,
                                                &cfg.target_lang,
                                                false,
                                                cfg.nmt_intra_threads,
                                                cfg.max_decode_tokens,
                                            )
                                            .ok()
                                            .map(|tr| (eff_src.to_string(), tr));
                                    }
                                    audio_pair_translator.as_ref().and_then(|(_, pair_tr)| {
                                        pair_tr.translate_one(&spoken).ok()
                                    })
                                } else {
                                    UltraLiteTranslator::new(eff_src, &cfg.target_lang)
                                        .translate_one(&spoken)
                                        .ok()
                                }
                            } else if lang_diverged
                                && cfg.translator_mode == TranslatorMode::UltraLite
                            {
                                UltraLiteTranslator::new(eff_src, &cfg.target_lang)
                                    .translate_one(&spoken)
                                    .ok()
                            } else {
                                translator
                                    .translate_batch_cached(std::slice::from_ref(&spoken))
                                    .ok()
                                    .and_then(|v| v.into_iter().next())
                            };

                            if let Some(tr) = translated_opt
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
                                    scan_id: 0,
                                    rect: RectF::new(cap_x, cap_y, cap_w, cap_h),
                                    source_hash: src_hash,
                                    source_text: norm,
                                    translated_text: tr,
                                    bg_color: RgbaColor::new(0.05, 0.06, 0.09, 0.92),
                                    fg_color: RgbaColor::LIGHT_TEXT,
                                    avg_line_height: 24.0,
                                    bubble_bounds: None,
                                    max_expand_w: 0.0,
                                    max_expand_h: 0.0,
                                    created_at_ms: now_ms,
                                    last_seen_ms: now_ms,
                                    hwnd: 0,
                                });
                                let (lock, cvar) = &*render_wake;
                                let mut g = lock.lock();
                                *g = g.wrapping_add(1);
                                cvar.notify_one();
                                last_scan_finished = Some(Instant::now());
                                trimmed_after_scan = false;
                            }
                        }
                        Ok(_) => {}
                        Err(err) => {
                            *last_error.write() = Some(format!("Whisper hatası: {err}"));
                            tracing::warn!(error = %err, "Whisper audio transcription failed");
                        }
                    }
                }
                continue;
            }
            WorkerEvent::Ocr(j) => {
                if audio_caption_mode.load(Ordering::Acquire) {
                    ocr_busy.store(false, Ordering::Release);
                    continue;
                }
                j
            }
            WorkerEvent::Idle => {
                if !trimmed_after_scan
                    && last_scan_finished.is_some_and(|t| t.elapsed() >= Duration::from_secs(3))
                {
                    trim_process_working_set();
                    trimmed_after_scan = true;
                }
                if let Some(ref local) = offline_translator {
                    local.maybe_unload_if_idle(idle_unload);
                }
                ocr.maybe_unload_if_idle(idle_unload);
                if let Some(ref w) = whisper_recognizer {
                    w.maybe_unload_if_idle(idle_unload);
                }
                if let Some((_, ref pair_tr)) = audio_pair_translator {
                    pair_tr.maybe_unload_if_idle(idle_unload);
                }
                continue;
            }
            WorkerEvent::Closed => break,
        };

        ocr_busy.store(true, Ordering::Release);
        next_scan_id = next_scan_id.wrapping_add(1);
        let scan_id = next_scan_id;

        let ScanJob {
            roi: job_roi,
            is_full_viewport_scan,
            scroll_x: job_scroll_x,
            scroll_y: job_scroll_y,
            abort_epoch: job_abort_epoch,
            captured_foreground_hwnd,
            host_local_rect: captured_host_rect,
            offset_x: job_offset_x,
            offset_y: job_offset_y,
            width: job_width,
            height: job_height,
            dpi_scale: job_dpi_scale,
            is_targeted_roi: job_is_targeted_roi,
            latency_reason,
            latency_started_at,
            capture_queued_at,
            capture_ms,
            cloak_wait_ms,
            bgra,
        } = job;

        let queue_wait_ms = capture_queued_at.elapsed().as_millis() as u64;
        let needs_small_text_rescue = cfg.ocr_engine == OcrEngineMode::WinRt
            && !cfg.manga_mode
            && (cfg.source_lang.eq_ignore_ascii_case("en")
                || cfg.source_lang.eq_ignore_ascii_case("auto"))
            && !cfg.target_lang.eq_ignore_ascii_case("en")
            && !job_is_targeted_roi
            && (1400..=2048).contains(&job_width)
            && job_height >= 700;
        let ocr_t0 = Instant::now();
        let mut ocr_res = ocr.recognize_bgra_adaptive(
            job_width,
            job_height,
            &bgra,
            job_dpi_scale,
            job_is_targeted_roi,
        );
        if needs_small_text_rescue
            && !job_is_targeted_roi
            && let Ok(lines) = &mut ocr_res
        {
            match rescue_partial_wide_viewport_lines(
                ocr.as_ref(),
                lines,
                &bgra,
                job_width,
                job_height,
                job_dpi_scale,
            ) {
                Ok(rescued) if rescued > 0 => tracing::debug!(
                    scan_id,
                    rescued_partial_lines = rescued,
                    "re-read clipped Web & Reading text rows at 2x ROI scale"
                ),
                Ok(_) => {}
                Err(error) => tracing::debug!(
                    scan_id,
                    %error,
                    "small-text OCR rescue failed; keeping initial full-frame OCR"
                ),
            }
        }
        // Sample per-line foreground ink colors from CPU BGRA before merger; keep `bgra`
        // alive across `merge_lines_to_blocks_with_frame_traced` so manga bubble borders and
        // panel dividers can be probed at zero extra copy cost, then drop immediately before NMT.
        let line_colors: Option<Vec<Option<RgbaColor>>> = match &ocr_res {
            Ok(lines) if !lines.is_empty() => Some(sample_line_ink_colors_bgra(
                &bgra,
                job_width,
                job_height,
                lines,
            )),
            _ => None,
        };
        let ocr_ms = ocr_t0.elapsed().as_millis() as u64;
        telemetry.last_ocr_ms.store(ocr_ms, Ordering::Relaxed);

        match ocr_res {
            Ok(lines) => {
                tracing::info!(
                    visible_in_capture = cfg.visible_in_capture,
                    ocr_lines = lines.len(),
                    ocr_engine = ?cfg.ocr_engine,
                    "live trace: OCR completed"
                );
                let host_hwnd = excluded_host_hwnd.load(Ordering::Acquire);
                let host_rect = captured_host_rect
                    .or_else(|| host_window_local_rect(host_hwnd, cfg.monitor_index));
                let host_was_foreground =
                    capture_belongs_to_host_window(captured_foreground_hwnd, host_hwnd);
                tracing::debug!(
                    scan_id,
                    captured_foreground_hwnd,
                    current_foreground_hwnd = unsafe { GetForegroundWindow().0 as isize },
                    host_hwnd,
                    host_was_foreground,
                    host_rect = ?host_rect,
                    "capture-time host-window OCR exclusion decision"
                );
                let merged_candidates = merge_lines_to_blocks_with_frame_and_sfx_traced(
                    &lines,
                    line_colors.as_deref(),
                    job_offset_x,
                    job_offset_y,
                    &cfg.source_lang,
                    &cfg.target_lang,
                    cfg.manga_mode,
                    cfg.translate_sfx,
                    Some((bgra.as_slice(), job_width, job_height)),
                    scan_id,
                );
                // Release full-screen BGRA immediately BEFORE NMT allocates decode tensors!
                drop(bgra);
                let merged_candidate_count = merged_candidates.len();
                let merged: Vec<_> = merged_candidates
                    .into_iter()
                    .filter(|blk| {
                        // Only suppress OCR blocks actually visible on our host Control Center window
                        // (respecting Win32 Z-order so a foreground browser/game over a maximized
                        // Control Center is NEVER suppressed!).
                        !is_block_on_visible_host_window(host_was_foreground, host_rect, blk.rect)
                    })
                    .collect();
                let host_window_suppressed = merged_candidate_count.saturating_sub(merged.len());
                if host_window_suppressed > 0 {
                    tracing::debug!(
                        scan_id,
                        host_was_foreground,
                        host_rect = ?host_rect,
                        host_window_suppressed,
                        "OCR candidates suppressed because the Control Center was foreground"
                    );
                }
                let sources: Vec<String> = merged.iter().map(|b| b.source_text.clone()).collect();
                tracing::info!(
                    visible_in_capture = cfg.visible_in_capture,
                    ocr_lines = lines.len(),
                    merger_candidates = merged_candidate_count,
                    merged_blocks = merged.len(),
                    host_window_suppressed,
                    "live trace: OCR merged blocks"
                );
                // Precompute scroll-invariant neighbor expansion limits against ALL detected OCR
                // blocks before streaming Wave 1 so early waves never grow and then shrink when
                // neighboring waves arrive 50 ms later.
                let merged_rects: Vec<RectF> = merged.iter().map(|b| b.rect).collect();
                let precomputed_limits = compute_rect_neighbor_limits(
                    &merged_rects,
                    win_w.max(1) as f32,
                    win_h.max(1) as f32,
                );

                if !sources.is_empty() {
                    let (mut resolved, mut misses) = translator.split_cached(&sources);
                    // A verbatim batch result can be cached by L1. Retry an eligible English
                    // paragraph at most once per source hash, including on later cache hits.
                    for (idx, cached) in resolved.iter_mut().enumerate() {
                        if cached.as_deref().is_some_and(|translated| {
                            is_effectively_same_text(&sources[idx], translated)
                                && should_retry_unchanged_english_text(
                                    &sources[idx],
                                    &cfg.source_lang,
                                    &cfg.target_lang,
                                )
                        }) {
                            let hash = merged[idx].source_hash;
                            // Do not insert into `unchanged_prose_retry_hashes` yet; the
                            // single-item normalized retry block below consumes the slot once
                            // it actually runs, preventing cached unchanged hits from skipping
                            // the normalized retry.
                            if !unchanged_prose_retry_hashes.contains(&hash) {
                                *cached = None;
                                misses.push((idx, sources[idx].clone()));
                                tracing::debug!(
                                    scan_id,
                                    source_bbox = ?merged[idx].rect,
                                    source_chars = sources[idx].chars().count(),
                                    "cached NMT output matches English prose; scheduling one retry"
                                );
                            }
                        }
                    }
                    if unchanged_prose_retry_hashes.len() > 16_384 {
                        unchanged_prose_retry_hashes.clear();
                    }
                    let mut published_wave = 0u32;
                    let mut final_wave_delivered = false;
                    let mut publish_current =
                        |resolved_slice: &[Option<String>],
                         is_final_wave: bool,
                         wave_started_at: Instant| -> bool {
                            if abort_epoch.load(Ordering::Acquire) != job_abort_epoch {
                                tracing::debug!(
                                    job_epoch = job_abort_epoch,
                                    current_epoch = abort_epoch.load(Ordering::Acquire),
                                    "stale translation wave rejected before publish"
                                );
                                return false;
                            }
                            published_wave += 1;
                            let now_ms = start_instant.elapsed().as_millis() as u64;
                            let mut missing_nmt_outputs = 0usize;
                            let mut same_text_outputs = 0usize;
                            let blocks: Vec<TrackedBlock> = merged
                                .iter()
                                .enumerate()
                                .zip(resolved_slice.iter())
                                .filter_map(|((idx, blk), opt_tr)| {
                                    let Some(tr) = opt_tr.as_deref() else {
                                        missing_nmt_outputs += 1;
                                        tracing::debug!(
                                            scan_id,
                                            source_bbox = ?blk.rect,
                                            source_chars = blk.source_text.chars().count(),
                                            reason = "missing_nmt_output",
                                            "translation candidate omitted"
                                        );
                                        return None;
                                    };
                                    let tr = tr.trim();
                                    if tr.is_empty() {
                                        missing_nmt_outputs += 1;
                                        tracing::debug!(
                                            scan_id,
                                            source_bbox = ?blk.rect,
                                            source_chars = blk.source_text.chars().count(),
                                            reason = "empty_nmt_output",
                                            "translation candidate omitted"
                                        );
                                        return None;
                                    }
                                    if is_effectively_same_text(&blk.source_text, tr) {
                                        same_text_outputs += 1;
                                        tracing::debug!(
                                            scan_id,
                                            source_bbox = ?blk.rect,
                                            source_text = %blk.source_text,
                                            translated = %tr,
                                            source_chars = blk.source_text.chars().count(),
                                            reason = "nmt_same_as_source",
                                            "translation candidate omitted"
                                        );
                                        return None;
                                    }
                                    let (max_expand_w, max_expand_h) =
                                        precomputed_limits.get(idx).copied().unwrap_or((0.0, 0.0));
                                    let (bg_color, fg_color) = blk
                                        .sampled_colors
                                        .unwrap_or((RgbaColor::DARK_BG, RgbaColor::LIGHT_TEXT));
                                    Some(TrackedBlock {
                                        id: 0,
                                        scan_id,
                                        rect: blk.rect,
                                        source_hash: blk.source_hash,
                                        source_text: blk.source_text.clone(),
                                        translated_text: tr.to_string(),
                                        bg_color,
                                        fg_color,
                                        avg_line_height: blk.avg_line_height,
                                        bubble_bounds: blk.bubble_bounds,
                                        max_expand_w,
                                        max_expand_h,
                                        created_at_ms: now_ms,
                                        last_seen_ms: now_ms,
                                        hwnd: 0,
                                    })
                                })
                                .collect();
                            tracing::info!(
                                visible_in_capture = cfg.visible_in_capture,
                                source_blocks = merged.len(),
                                translated_blocks = blocks.len(),
                                missing_nmt_outputs,
                                same_text_outputs,
                                final_wave = is_final_wave,
                                "live trace: translation results"
                            );
                            if blocks.is_empty() && is_final_wave {
                                tracing::warn!(
                                    source_blocks = merged.len(),
                                    "empty final translation wave dropped; keeping current overlay"
                                );
                                return true;
                            }
                            if let Some(first) = blocks.first() {
                                tracing::info!(
                                    latency_reason,
                                    wave = published_wave,
                                    request_to_wave_ms =
                                        latency_started_at.elapsed().as_millis() as u64,
                                    cloak_wait_ms,
                                    capture_ms,
                                    queue_wait_ms,
                                    ocr_ms,
                                    nmt_wave_ms = wave_started_at.elapsed().as_millis() as u64,
                                    nmt_ms = telemetry.last_nmt_ms.load(Ordering::Relaxed),
                                    configured_settle_delay_ms = cfg.settle_delay_ms,
                                    blocks = blocks.len(),
                                    is_final_wave,
                                    x = first.rect.x,
                                    y = first.rect.y,
                                    "live latency: translated wave ready for rendering"
                                );
                            }
                            let mut scan_result = ScanResult {
                                scan_id,
                                roi: job_roi,
                                is_full_viewport_scan,
                                scroll_x: job_scroll_x,
                                scroll_y: job_scroll_y,
                                abort_epoch: job_abort_epoch,
                                is_final_wave,
                                needs_gpu_color_sampling: false,
                                blocks,
                            };
                            if is_final_wave {
                                // Never silently drop the authoritative final wave on a brief
                                // 250ms capture-thread stall (e.g. DXGI recreate / DWM cloak):
                                // retry boundedly while this job epoch is still live.
                                for _ in 0..10 {
                                    if !running.load(Ordering::Acquire)
                                        || abort_epoch.load(Ordering::Acquire) != job_abort_epoch
                                    {
                                        return false;
                                    }
                                    match res_tx
                                        .send_timeout(scan_result, Duration::from_millis(200))
                                    {
                                        Ok(()) => return true,
                                        Err(crossbeam_channel::SendTimeoutError::Timeout(
                                            returned,
                                        )) => {
                                            scan_result = returned;
                                        }
                                        Err(
                                            crossbeam_channel::SendTimeoutError::Disconnected(_),
                                        ) => return false,
                                    }
                                }
                                tracing::warn!(
                                    scan_id,
                                    "final translation wave delivery timed out after 2s; arming automatic recovery"
                                );
                                false
                            } else {
                                res_tx.try_send(scan_result).is_ok()
                            }
                        };

                    if misses.is_empty() {
                        // All blocks resolved from L1 cache (< 1 ms) -> single final snap wave!
                        final_wave_delivered = publish_current(&resolved, true, Instant::now());
                    } else if resolved.iter().any(Option::is_some) {
                        // Publish L1 cache hits immediately without erasing remaining visible blocks.
                        let _ = publish_current(&resolved, false, Instant::now());
                    }

                    if !misses.is_empty() {
                        // Priority-order cache misses: central viewport reading band top-to-bottom
                        // first, then outer chrome/margins, streaming in B=4 first wave for instant
                        // first paint followed by B=12 waves so full pages finish quickly with
                        // minimal interruption windows.
                        let mut ordered_misses = misses;
                        let vh = win_h.max(1) as f32;
                        let vw = win_w.max(1) as f32;
                        let spread_rects: Vec<RectF> = merged.iter().map(|b| b.rect).collect();
                        let rtl_manga_priority = cfg.manga_mode
                            && should_prioritize_rtl_manga_spread(&spread_rects, vw, &cfg.source_lang);
                        sort_nmt_miss_priority(
                            &mut ordered_misses,
                            &spread_rects,
                            vw,
                            vh,
                            rtl_manga_priority,
                        );

                        let mut offset = 0usize;
                        let mut failed_err: Option<TranslateError> = None;
                        while offset < ordered_misses.len() {
                            if !running.load(Ordering::Acquire)
                                || abort_epoch.load(Ordering::Acquire) != job_abort_epoch
                            {
                                tracing::debug!(
                                    scan_id,
                                    completed_misses = offset,
                                    total_misses = ordered_misses.len(),
                                    pending_misses = ordered_misses.len().saturating_sub(offset),
                                    worker_running = running.load(Ordering::Acquire),
                                    job_epoch = job_abort_epoch,
                                    current_epoch = abort_epoch.load(Ordering::Acquire),
                                    "NMT waves stopped before all source blocks were resolved"
                                );
                                break;
                            }
                            let batch_cap = if cfg.translator_mode == TranslatorMode::Offline {
                                // Fast 4-block first paint, then 12-block follow-up waves so a
                                // dense page completes in 2 waves instead of getting interrupted.
                                if offset == 0 { 4 } else { 12 }
                            } else {
                                ordered_misses.len()
                            };
                            let end = (offset + batch_cap).min(ordered_misses.len());
                            let miss_chunk = &ordered_misses[offset..end];
                            offset = end;

                            let chunk_vec = miss_chunk.to_vec();
                            let chunk_len = chunk_vec.len();
                            let chunk_inputs: Vec<String> =
                                chunk_vec.iter().map(|(_, s)| s.clone()).collect();
                            let empty_slots = vec![None; chunk_len];
                            let rel_misses: Vec<(usize, String)> =
                                chunk_inputs.into_iter().enumerate().collect();
                            let nmt_wave_started_at = Instant::now();
                            match translator.finish_misses(empty_slots, rel_misses) {
                                Ok(chunk_out) => {
                                    *last_error.write() = None;
                                    for ((orig_idx, input), tr) in
                                        chunk_vec.into_iter().zip(chunk_out)
                                    {
                                        let mut final_text = tr;
                                        if is_effectively_same_text(&input, &final_text)
                                            && should_retry_unchanged_english_text(
                                                &input,
                                                &cfg.source_lang,
                                                &cfg.target_lang,
                                            )
                                            && unchanged_prose_retry_hashes
                                                .insert(merged[orig_idx].source_hash)
                                        {
                                            let (retry_input, added_period) =
                                                normalize_short_comic_retry_hint(&input);
                                            tracing::debug!(
                                                scan_id,
                                                source_bbox = ?merged[orig_idx].rect,
                                                source_chars = input.chars().count(),
                                                source_text = %input,
                                                "NMT returned unchanged English text; retrying with normalized hint"
                                            );
                                            match translator.finish_misses(
                                                vec![None],
                                                vec![(0, retry_input)],
                                            ) {
                                                Ok(retry)
                                                    if retry.first().is_some_and(|text| {
                                                        let cleaned =
                                                            strip_synthetic_retry_period(
                                                                text,
                                                                added_period,
                                                            );
                                                        !is_effectively_same_text(&input, cleaned)
                                                            && !cleaned.trim().is_empty()
                                                    }) =>
                                                {
                                                    final_text = strip_synthetic_retry_period(
                                                        &retry[0],
                                                        added_period,
                                                    )
                                                    .to_string();
                                                    // Overwrite any verbatim L1 cache entry under
                                                    // the original source key so future scans hit
                                                    // the healed translation immediately.
                                                    translator
                                                        .cache_insert(&input, final_text.clone());
                                                }
                                                Ok(_) => {
                                                    tracing::debug!(
                                                        scan_id,
                                                        source_bbox = ?merged[orig_idx].rect,
                                                        "single-item NMT retry also returned unchanged text"
                                                    );
                                                }
                                                Err(error) => {
                                                    tracing::warn!(
                                                        scan_id,
                                                        source_bbox = ?merged[orig_idx].rect,
                                                        %error,
                                                        "single-item NMT retry failed for unchanged text"
                                                    );
                                                }
                                            }
                                        }
                                        resolved[orig_idx] = Some(final_text);
                                    }
                                    if abort_epoch.load(Ordering::Acquire) == job_abort_epoch {
                                        let is_final = offset >= ordered_misses.len();
                                        let sent =
                                            publish_current(&resolved, is_final, nmt_wave_started_at);
                                        if is_final && sent {
                                            final_wave_delivered = true;
                                        }
                                    }
                                }
                                Err(err) => {
                                    tracing::warn!(
                                        visible_in_capture = cfg.visible_in_capture,
                                        translation_inputs = chunk_len,
                                        translations_returned = 0,
                                        error = %err,
                                        "live trace: NMT batch failed; retrying items individually"
                                    );
                                    let mut item_errors = Vec::new();
                                    for (orig_idx, input) in chunk_vec {
                                        if !running.load(Ordering::Acquire)
                                            || abort_epoch.load(Ordering::Acquire)
                                                != job_abort_epoch
                                        {
                                            break;
                                        }
                                        match translator.finish_misses(vec![None], vec![(0, input)])
                                        {
                                            Ok(mut one) if !one.is_empty() => {
                                                resolved[orig_idx] =
                                                    Some(one.pop().unwrap_or_default());
                                            }
                                            Ok(_) => {
                                                item_errors.push("empty item result".to_string())
                                            }
                                            Err(item_err) => item_errors.push(item_err.to_string()),
                                        }
                                    }
                                    if !item_errors.is_empty() {
                                        failed_err = Some(TranslateError::Ort(format!(
                                            "batch failed ({err}); {} individual retries failed",
                                            item_errors.len()
                                        )));
                                    } else {
                                        *last_error.write() = None;
                                    }
                                    if abort_epoch.load(Ordering::Acquire) == job_abort_epoch {
                                        let is_final = offset >= ordered_misses.len();
                                        let sent =
                                            publish_current(&resolved, is_final, nmt_wave_started_at);
                                        if is_final && sent {
                                            final_wave_delivered = true;
                                        }
                                    }
                                }
                            }
                        }
                        if let Some(err) = failed_err {
                            *last_error.write() = Some(err.to_string());
                            tracing::warn!(error = %err, "NMT batch translation failed");
                        }
                    }
                    // If Wave 1 (or cache hits) rendered only part of the page and the final wave
                    // was interrupted or failed to deliver, arm automatic completion retry so the
                    // overlay never stops half-translated on a static page.
                    if !final_wave_delivered && running.load(Ordering::Acquire) {
                        incomplete_scan_retry.store(true, Ordering::Release);
                    }
                } else if lines.is_empty() {
                    // A genuine no-text OCR pass may clear stale text after a page replacement.
                    let _ = res_tx.send_timeout(
                        ScanResult {
                            scan_id,
                            roi: job_roi,
                            is_full_viewport_scan,
                            scroll_x: job_scroll_x,
                            scroll_y: job_scroll_y,
                            abort_epoch: job_abort_epoch,
                            is_final_wave: true,
                            needs_gpu_color_sampling: false,
                            blocks: Vec::new(),
                        },
                        Duration::from_millis(250),
                    );
                } else if host_window_suppressed > 0 && host_was_foreground {
                    tracing::debug!(
                        ocr_lines = lines.len(),
                        host_window_suppressed,
                        "all OCR lines belonged to foreground Control Center; keeping current overlay"
                    );
                } else {
                    // OCR did see lines, but the merger guard removed every candidate. This
                    // is not reliable evidence that the underlying page is blank; don't publish
                    // an empty final wave that erases the currently visible translations.
                    tracing::warn!(
                        ocr_lines = lines.len(),
                        source_lang = %cfg.source_lang,
                        target_lang = %cfg.target_lang,
                        "all OCR lines were filtered; keeping current overlay"
                    );
                }
            }
            Err(err) => {
                *last_error.write() = Some(err.to_string());
                tracing::warn!(error = %err, "WinRT OCR recognition error");
            }
        }

        last_scan_finished = Some(Instant::now());
        trimmed_after_scan = false;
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

/// Computes the monitor-local physical scrollable content viewport for the active foreground
/// window, excluding the Windows taskbar (`rcWork`) and top browser chrome (tabs/URL bar) so
/// OCR, GPU scroll strip correlation, and `IDCompositionRectangleClip` stay tightly focused.
fn foreground_content_viewport_rect(
    monitor_index: u32,
    excluded_host_hwnd: isize,
    screen_w: u32,
    screen_h: u32,
    dpi_scale: f32,
) -> Option<RectF> {
    let sw = screen_w as f32;
    let sh = screen_h as f32;
    let work_area =
        monitor_work_area_local(monitor_index).unwrap_or_else(|| RectF::new(0.0, 0.0, sw, sh));
    let mon = monitor_rect_for_index(monitor_index);

    // SAFETY: Read-only Win32 foreground window & client geometry inspection.
    let fg = unsafe { GetForegroundWindow() };
    if fg.0.is_null() || (excluded_host_hwnd != 0 && fg.0 as isize == excluded_host_hwnd) {
        return Some(work_area);
    }

    let mut client = RECT::default();
    let mut origin = POINT { x: 0, y: 0 };
    let mut class_buf = [0u16; 64];
    // SAFETY: Read-only Win32 window visibility/client/class queries on valid `fg` HWND.
    let (ok, class_len) = unsafe {
        let valid = IsWindowVisible(fg).as_bool()
            && !IsIconic(fg).as_bool()
            && GetClientRect(fg, &mut client).is_ok()
            && ClientToScreen(fg, &mut origin).as_bool();
        let len = if valid {
            GetClassNameW(fg, &mut class_buf) as usize
        } else {
            0
        };
        (valid, len)
    };
    if !ok {
        return Some(work_area);
    }

    let cw = (client.right - client.left) as f32;
    let ch = (client.bottom - client.top) as f32;
    if cw < 160.0 || ch < 120.0 {
        return Some(work_area);
    }

    let mut local = RectF::new(
        (origin.x - mon.left) as f32,
        (origin.y - mon.top) as f32,
        cw,
        ch,
    );
    let class_name = String::from_utf16_lossy(&class_buf[..class_len.min(class_buf.len())]);
    let is_browser = class_name == "Chrome_WidgetWin_1"
        || class_name == "MozillaWindowClass"
        || class_name == "ApplicationFrameWindow";

    let is_fullscreen_window = local.x <= 1.0
        && local.y <= 1.0
        && local.width >= sw - 2.0
        && local.height >= sh - 2.0;

    // Exclude static browser top chrome (tabs + address bar ~96px @ 100% DPI) when window is
    // large and NOT in F11 borderless fullscreen mode.
    if is_browser && !is_fullscreen_window && local.height > 260.0 * dpi_scale {
        let chrome_top = (96.0 * dpi_scale).round().min(local.height * 0.25);
        local.y += chrome_top;
        local.height -= chrome_top;
    }

    let clamp_bounds = if is_fullscreen_window {
        RectF::new(0.0, 0.0, sw, sh)
    } else {
        work_area
    };

    local
        .intersection(clamp_bounds)
        .filter(|r| r.width >= 160.0 && r.height >= 120.0)
        .or(Some(work_area))
}

/// Returns the monitor-local physical rectangle of the non-minimized host Control Center HWND.
fn host_window_local_rect(raw_hwnd: isize, monitor_index: u32) -> Option<RectF> {
    if raw_hwnd == 0 {
        return None;
    }
    let hwnd = HWND(raw_hwnd as *mut core::ffi::c_void);
    let mut rc = RECT::default();
    // SAFETY: Read-only Win32 visibility, iconic state, and bounds query on a host window handle.
    let valid = unsafe {
        IsWindowVisible(hwnd).as_bool()
            && !IsIconic(hwnd).as_bool()
            && GetWindowRect(hwnd, &mut rc).is_ok()
    };
    if !valid {
        return None;
    }
    let mon = monitor_rect_for_index(monitor_index);
    let w = (rc.right - rc.left) as f32;
    let h = (rc.bottom - rc.top) as f32;
    let local = RectF::new((rc.left - mon.left) as f32, (rc.top - mon.top) as f32, w, h);
    local.is_valid().then_some(local)
}

/// Suppress OCR only when the Control Center is the foreground window at scan completion.
/// `WindowFromPoint` is unsuitable here: the full-monitor click-through overlay can be returned
/// for points over translated content and make unrelated foreground pages look like our UI.
fn is_block_on_visible_host_window(
    host_was_foreground: bool,
    host_local_rect: Option<RectF>,
    inner: RectF,
) -> bool {
    if !host_was_foreground {
        return false;
    }
    let Some(container) = host_local_rect else {
        return false;
    };
    rect_center_inside(inner, container)
}

#[inline]
fn capture_belongs_to_host_window(captured_hwnd: isize, host_hwnd: isize) -> bool {
    host_hwnd != 0 && captured_hwnd == host_hwnd
}

#[inline]
fn rect_center_inside(inner: RectF, container: RectF) -> bool {
    let cx = inner.x + inner.width * 0.5;
    let cy = inner.y + inner.height * 0.5;
    cx >= container.x && cx <= container.right() && cy >= container.y && cy <= container.bottom()
}

/// Re-reads one suspiciously short fragment from a wide full-screen web row using a small 2x
/// WinRT ROI. This keeps the normal full-screen pass at 1x while recovering 10–14 px prose that
/// WinRT sometimes reports as only a short middle fragment on Gutenberg-style pages.
fn rescue_partial_wide_viewport_lines(
    ocr: &dyn OcrBackend,
    lines: &mut Vec<crate::types::OcrLine>,
    bgra: &[u8],
    width: u32,
    height: u32,
    dpi_scale: f32,
) -> Result<usize, crate::error::OcrError> {
    if !(1400..=2048).contains(&width)
        || height < 128
        || bgra.len() != (width as usize) * (height as usize) * 4
    {
        return Ok(0);
    }
    let Some((line_idx, original)) = lines
        .iter()
        .enumerate()
        .filter(|(_, line)| is_partial_wide_prose_candidate(line, width))
        .max_by_key(|(_, line)| line.text.chars().filter(|c| c.is_alphabetic()).count())
        .map(|(idx, line)| (idx, line.clone()))
    else {
        return Ok(0);
    };
    let Some((band_y, band_h)) = small_text_rescue_band(original.rect, height) else {
        return Ok(0);
    };
    // 1920x~70 px remains below the WinRT 1.2 MP upscale budget, so this one narrow re-read is
    // integer 2x without paying the ~1 s cost of scaling the complete 1080p frame.
    if compute_adaptive_ocr_scale(width, band_h, dpi_scale, true, 4096) < 1.99 {
        return Ok(0);
    }
    let crop_start = band_y as usize * width as usize * 4;
    let crop_end = (band_y as usize + band_h as usize) * width as usize * 4;
    let crop = &bgra[crop_start..crop_end];
    let mut rescanned = ocr.recognize_bgra_adaptive(width, band_h, crop, dpi_scale, true)?;
    for line in &mut rescanned {
        line.rect.y += band_y as f32;
    }
    let Some(best) = rescanned
        .into_iter()
        .filter(|line| {
            same_visual_text_row(original.rect, line.rect)
                && line.rect.x < original.rect.right() + 8.0
                && line.rect.right() > original.rect.x - 8.0
        })
        .max_by_key(|line| line.text.chars().filter(|c| c.is_alphabetic()).count())
    else {
        return Ok(0);
    };
    let old_chars = original.text.chars().filter(|c| c.is_alphabetic()).count();
    let new_chars = best.text.chars().filter(|c| c.is_alphabetic()).count();
    let required_gain = if old_chars >= 24 { 8 } else { 2 };
    if new_chars < old_chars.saturating_add(required_gain)
        && best.rect.width < original.rect.width * 1.25
    {
        return Ok(0);
    }

    let full_row_box = best.rect;
    let original_row = original.rect;
    let row_height = original_row.height.max(full_row_box.height).max(8.0);
    let mut rebuilt = Vec::with_capacity(lines.len());
    for (idx, line) in lines.drain(..).enumerate() {
        if idx == line_idx {
            rebuilt.push(best.clone());
            continue;
        }
        let same_row = same_visual_text_row(original_row, line.rect);
        let inside_recovered_span =
            line.rect.x >= full_row_box.x - 4.0 && line.rect.right() <= full_row_box.right() + 4.0;
        if !(same_row && inside_recovered_span && line.rect.height <= row_height * 1.8) {
            rebuilt.push(line);
        }
    }
    *lines = rebuilt;
    Ok(1)
}

#[inline]
fn is_partial_wide_prose_candidate(line: &crate::types::OcrLine, viewport_width: u32) -> bool {
    let alphabetic = line.text.chars().filter(|c| c.is_alphabetic()).count();
    line.rect.is_valid()
        && line.rect.height <= 24.0
        && line.rect.width <= viewport_width as f32 * 0.42
        && alphabetic >= if line.rect.height <= 14.0 { 4 } else { 32 }
}

#[inline]
fn same_visual_text_row(a: RectF, b: RectF) -> bool {
    let ac = a.y + a.height * 0.5;
    let bc = b.y + b.height * 0.5;
    (ac - bc).abs() <= (a.height.max(b.height) * 0.65).max(5.0)
}

fn small_text_rescue_band(rect: RectF, frame_height: u32) -> Option<(u32, u32)> {
    if !rect.is_valid() || frame_height == 0 {
        return None;
    }
    let pad = (rect.height * 1.5 + 8.0).clamp(18.0, 30.0);
    let top = (rect.y - pad).floor().max(0.0) as u32;
    let bottom = (rect.bottom() + pad).ceil().min(frame_height as f32) as u32;
    (bottom > top).then_some((top, bottom - top))
}

/// Fast per-line ink color sampler over CPU BGRA ROI pixels (< 0.1 ms per screen) used to
/// keep differently styled card rows (e.g. blue link titles vs dark body copy vs muted metadata)
/// from merging together.
fn sample_line_ink_colors_bgra(
    bgra: &[u8],
    width: u32,
    height: u32,
    lines: &[crate::types::OcrLine],
) -> Vec<Option<RgbaColor>> {
    let w = width as usize;
    let h = height as usize;
    if w == 0 || h == 0 || bgra.len() < w * h * 4 {
        return vec![None; lines.len()];
    }
    let px_rgb = |x: usize, y: usize| -> (f32, f32, f32) {
        let idx = (y * w + x) * 4;
        (
            f32::from(bgra[idx + 2]) / 255.0,
            f32::from(bgra[idx + 1]) / 255.0,
            f32::from(bgra[idx]) / 255.0,
        )
    };
    let luma = |r: f32, g: f32, b: f32| 0.2126 * r + 0.7152 * g + 0.0722 * b;

    lines
        .iter()
        .map(|line| {
            let r = line.rect;
            if !r.is_valid() {
                return None;
            }
            let x0 = (r.x.floor().max(0.0) as usize).min(w - 1);
            let x1 = (r.right().ceil().max(0.0) as usize).min(w - 1);
            let y_top = (r.y.floor() as isize - 2).clamp(0, (h - 1) as isize) as usize;
            let y_bot = (r.bottom().ceil() as isize + 2).clamp(0, (h - 1) as isize) as usize;
            let mut bg_lumas = [0.0f32; 8];
            for (i, slot) in bg_lumas.iter_mut().enumerate() {
                let tx = (i as f32 + 0.5) / 8.0;
                let sx = x0 + (((x1 - x0) as f32) * tx) as usize;
                let (cr, cg, cb) = px_rgb(sx.min(w - 1), if i % 2 == 0 { y_top } else { y_bot });
                *slot = luma(cr, cg, cb);
            }
            bg_lumas.sort_by(f32::total_cmp);
            let bg_l = bg_lumas[5]; // 75th percentile resists adjacent dark text on light pages.

            let mut sum = (0.0f32, 0.0f32, 0.0f32);
            let mut cnt = 0.0f32;
            for iy in 0..3 {
                let sy =
                    (r.y + r.height * (iy as f32 + 0.5) / 3.0).clamp(0.0, (h - 1) as f32) as usize;
                for ix in 0..10 {
                    let sx = (r.x + r.width * (ix as f32 + 0.5) / 10.0).clamp(0.0, (w - 1) as f32)
                        as usize;
                    let (cr, cg, cb) = px_rgb(sx, sy);
                    if (luma(cr, cg, cb) - bg_l).abs() >= 0.18 {
                        sum.0 += cr;
                        sum.1 += cg;
                        sum.2 += cb;
                        cnt += 1.0;
                    }
                }
            }
            if cnt >= 2.0 {
                Some(RgbaColor::new(sum.0 / cnt, sum.1 / cnt, sum.2 / cnt, 1.0))
            } else {
                None
            }
        })
        .collect()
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

/// Retries unchanged non-target text (both short 1–8 word comic/UI words and long prose)
/// once per source hash across all supported source languages (not only English).
fn should_retry_unchanged_english_text(
    source: &str,
    source_lang: &str,
    target_lang: &str,
) -> bool {
    if source_lang.eq_ignore_ascii_case(target_lang) {
        return false;
    }
    let trimmed = source.trim();
    if trimmed.is_empty()
        || trimmed.starts_with("http://")
        || trimmed.starts_with("https://")
        || trimmed.contains("::")
        || trimmed.contains('/')
    {
        return false;
    }
    let letters = trimmed.chars().filter(|ch| ch.is_alphabetic()).count();
    letters >= 1
}

/// Collapses dramatic comic letter stretching (`"NOOOOO!!"` -> `"No!!"`, `"WHAAAAT?!"` -> `"What?!"`,
/// `"STOOOP!"` -> `"Stop!"`) down to at most 2 repeated letters (or 1 when >= 3 identical vowels
/// stretch a single word) so student NMT models recognize and translate the base word cleanly.
fn collapse_comic_elongation(word: &str) -> String {
    let chars: Vec<char> = word.chars().collect();
    if chars.len() < 4 {
        return word.to_string();
    }
    let mut out = String::with_capacity(word.len());
    let mut i = 0usize;
    while i < chars.len() {
        let ch = chars[i];
        let mut run = 1usize;
        while i + run < chars.len() && chars[i + run] == ch {
            run += 1;
        }
        if ch.is_ascii_alphabetic() && run >= 3 {
            out.push(ch);
        } else {
            for _ in 0..run {
                out.push(ch);
            }
        }
        i += run;
    }
    out
}

/// Normalizes short ALL-CAPS, elongated, or stuttered comic cues (`"WAIT"` -> `"Wait."`,
/// `"M-mom.."` -> `"Mom.."`, `"W-W-WHAT?!"` -> `"What?!"`, `"NOOOOO!!"` -> `"No!!"`,
/// `"I'M READY"` -> `"I'm ready."`) for a single NMT retry.
fn normalize_short_comic_retry_hint(input: &str) -> (String, bool) {
    let trimmed = input.trim();
    let words: Vec<&str> = trimmed.split_whitespace().collect();
    if words.len() <= 8 && !trimmed.is_empty() {
        let mut normalized_words = Vec::with_capacity(words.len());
        for (idx, &raw_word) in words.iter().enumerate() {
            let mut w = raw_word.to_lowercase();
            // De-stutter multi-prefix comic hyphenated stutters (`m-mom..`, `w-w-what?!`, `i-i`).
            loop {
                let bytes = w.as_bytes();
                if bytes.len() >= 3
                    && bytes[0].is_ascii_alphabetic()
                    && bytes[1] == b'-'
                    && bytes[2].is_ascii_alphabetic()
                    && bytes[0] == bytes[2]
                {
                    w = w[2..].to_string();
                } else {
                    break;
                }
            }
            w = collapse_comic_elongation(&w);
            // Preserve English first-person pronoun `I` and its contractions (`I'm`, `I'll`, etc.).
            let is_i_pronoun = matches!(
                w.trim_matches(|c: char| !c.is_alphanumeric() && c != '\'' && c != '’'),
                "i" | "i'm" | "i'll" | "i've" | "i'd" | "i’m" | "i’ll" | "i’ve" | "i’d"
            );
            if (idx == 0 || is_i_pronoun)
                && let Some(first_alpha_idx) = w.find(|c: char| c.is_alphabetic())
            {
                let ch = w[first_alpha_idx..].chars().next().unwrap_or(' ');
                let upper: String = ch.to_uppercase().collect();
                w.replace_range(first_alpha_idx..first_alpha_idx + ch.len_utf8(), &upper);
            }
            normalized_words.push(w);
        }
        let mut s = normalized_words.join(" ");
        let needs_period = !s.ends_with(['.', '!', '?', '…', ':', '。', '！', '？']);
        if needs_period {
            s.push('.');
        }
        (s, needs_period)
    } else {
        (trimmed.to_string(), false)
    }
}

fn strip_synthetic_retry_period(text: &str, added_period: bool) -> &str {
    let trimmed = text.trim();
    if added_period && !trimmed.ends_with("..") {
        trimmed.strip_suffix('.').unwrap_or(trimmed).trim_end()
    } else {
        trimmed
    }
}

/// Detects RTL manga source languages or double-page spreads spanning both viewport halves.
fn should_prioritize_rtl_manga_spread(rects: &[RectF], view_w: f32, source_lang: &str) -> bool {
    if matches!(
        source_lang.to_ascii_lowercase().as_str(),
        "ja" | "ar" | "zh-tw"
    ) {
        return true;
    }
    let has_left = rects.iter().any(|r| r.x + r.width * 0.5 < view_w * 0.45);
    let has_right = rects.iter().any(|r| r.x + r.width * 0.5 > view_w * 0.55);
    has_left && has_right
}

/// Orders NMT cache-miss waves: in RTL/double-page manga mode, right page renders first
/// (top-to-bottom, right-to-left) before the left page.
fn sort_nmt_miss_priority(
    ordered_misses: &mut [(usize, String)],
    rects: &[RectF],
    view_w: f32,
    view_h: f32,
    rtl_manga_spread: bool,
) {
    ordered_misses.sort_by(|a, b| {
        let ra = rects[a.0];
        let rb = rects[b.0];
        if rtl_manga_spread {
            let right_a = ra.x + ra.width * 0.5 >= view_w * 0.5;
            let right_b = rb.x + rb.width * 0.5 >= view_w * 0.5;
            return right_b
                .cmp(&right_a)
                .then_with(|| ra.y.total_cmp(&rb.y))
                .then_with(|| rb.x.total_cmp(&ra.x));
        }
        let ya = ra.y + ra.height * 0.5;
        let yb = rb.y + rb.height * 0.5;
        let in_center_a = ya >= view_h * 0.12 && ya <= view_h * 0.88;
        let in_center_b = yb >= view_h * 0.12 && yb <= view_h * 0.88;
        in_center_b
            .cmp(&in_center_a)
            .then_with(|| ra.y.total_cmp(&rb.y))
            .then_with(|| ra.x.total_cmp(&rb.x))
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn clean_frame_signature_ignores_same_pixels_and_detects_page_replacement() {
        let mut before = vec![0u8; 64 * 64 * 4];
        for px in before.as_chunks_mut::<4>().0 {
            px.copy_from_slice(&[20, 20, 20, 255]);
        }
        let unchanged = CleanFrameSignature::from_bgra(64, 64, &before);
        let same = CleanFrameSignature::from_bgra(64, 64, &before);
        assert_eq!(unchanged.changed_fraction(&same), 0.0);

        for y in 0..48usize {
            for x in 0..48usize {
                let i = (y * 64 + x) * 4;
                before[i..i + 4].copy_from_slice(&[230, 230, 230, 255]);
            }
        }
        let replaced = CleanFrameSignature::from_bgra(64, 64, &before);
        assert!(unchanged.changed_fraction(&replaced) > 0.0);
        assert!(unchanged.changed_bounds(&replaced).is_some());
        assert!(unchanged.changed_bounds(&same).is_none());
    }

    #[test]
    fn localized_clean_frame_change_has_a_bounded_rescan_region() {
        let mut before = vec![0u8; 640 * 360 * 4];
        for px in before.as_chunks_mut::<4>().0 {
            px.copy_from_slice(&[20, 20, 20, 255]);
        }
        let prev = CleanFrameSignature::from_bgra(640, 360, &before);
        for y in 120..180usize {
            for x in 280..360usize {
                let i = (y * 640 + x) * 4;
                before[i..i + 4].copy_from_slice(&[230, 230, 230, 255]);
            }
        }
        let curr = CleanFrameSignature::from_bgra(640, 360, &before);
        let fraction = prev.changed_fraction(&curr);
        let bounds = prev.changed_bounds(&curr).expect("localized pixel diff");
        assert!(fraction < CLEAN_FRAME_MAJOR_CHANGE_THRESHOLD);
        assert!(bounds.width < 640.0 && bounds.height < 360.0);
        assert!(prev.has_changes_in_rect(&curr, bounds));
        assert!(!prev.has_changes_in_rect(&curr, RectF::new(0.0, 0.0, 100.0, 100.0)));
    }

    #[test]
    fn clean_frame_grid_detects_small_low_area_text_changes() {
        let mut before = vec![18u8; 640 * 360 * 4];
        for pixel in before.as_chunks_mut::<4>().0 {
            pixel[3] = 255;
        }
        let prev = CleanFrameSignature::from_bgra(640, 360, &before);
        // Simulate a small text glyph inside an otherwise unchanged page region.
        for y in 142..150usize {
            for x in 302..306usize {
                let i = (y * 640 + x) * 4;
                before[i..i + 4].copy_from_slice(&[232, 232, 232, 255]);
            }
        }
        let curr = CleanFrameSignature::from_bgra(640, 360, &before);
        assert!(prev.changed_fraction(&curr) > 0.0);
        let changed = prev.changed_bounds(&curr).expect("small glyph pixel diff");
        assert!(changed.width < 80.0 && changed.height < 80.0);
        assert!(prev.has_changes_in_rect(&curr, RectF::new(290.0, 130.0, 40.0, 40.0)));
    }

    #[test]
    fn micro_clean_frame_change_does_not_retrigger_settled_ocr() {
        assert!(is_ignorable_clean_frame_micro_change(
            0.0005, false, false, false
        ));
        assert!(!is_ignorable_clean_frame_micro_change(
            0.005, false, false, false
        ));
        assert!(!is_ignorable_clean_frame_micro_change(
            0.0005, true, false, false
        ));
        assert!(!is_ignorable_clean_frame_micro_change(
            0.0005, false, true, false
        ));
        assert!(!is_ignorable_clean_frame_micro_change(
            0.0005, false, false, true
        ));
    }

    #[test]
    fn suppresses_unchanged_and_already_target_language_overlays() {
        assert!(is_effectively_same_text("Ayarlar", "ayarlar"));
        assert!(is_effectively_same_text("YouTube", "YouTube."));
        assert!(is_effectively_same_text("Velox Overlay!", "velox overlay"));
        assert!(!is_effectively_same_text("Settings", "Ayarlar"));
        assert!(!is_effectively_same_text("Open File", "Dosyayı Aç"));
    }

    #[test]
    fn context_tracker_triggers_instant_clear_on_tab_window_or_viewport_switch() {
        let mut ctx = ForegroundContextTracker::new();
        // Initial observation establishes baseline without spurious clear.
        assert!(!ctx.check_window_switch_at(100, "Wikipedia — Artificial intelligence", false, 0));
        // Same window & title -> no clear.
        assert!(!ctx.check_window_switch_at(100, "Wikipedia — Artificial intelligence", false, 12));
        // Browser tab switch / URL navigation changes title on same HWND -> INSTANT CLEAR!
        assert!(ctx.check_window_switch_at(100, "Trending repositories on GitHub", false, 24));
        // Window switch (Alt+Tab) -> INSTANT CLEAR!
        assert!(ctx.check_window_switch_at(200, "Visual Studio Code", false, 36));
        // Window minimized -> INSTANT CLEAR!
        assert!(ctx.check_window_switch_at(200, "Visual Studio Code", true, 48));
    }

    #[test]
    fn browser_title_transient_prefixes_do_not_fake_tab_switches() {
        let mut ctx = ForegroundContextTracker::new();
        assert!(!ctx.check_window_switch_at(100, "GitHub", false, 0));
        assert!(!ctx.check_window_switch_at(100, "(2) GitHub", false, 12));
        assert!(!ctx.check_window_switch_at(100, "• GitHub", false, 24));
        assert!(!ctx.check_window_switch_at(100, "(3) GitHub", false, 36));
        assert!(!ctx.check_window_switch_at(100, "(2) GitHub", false, 48));
        assert!(!ctx.check_window_switch_at(100, "· GitHub", false, 60));
        assert!(ctx.check_window_switch_at(100, "GitHub — Releases", false, 72));
    }

    #[test]
    fn transient_null_foreground_does_not_clear_or_restart_scan() {
        let mut ctx = ForegroundContextTracker::new();
        assert!(!ctx.check_window_switch_at(100, "GitHub", false, 0));
        assert!(!ctx.check_window_switch_at(0, "", false, 10));
        assert!(!ctx.check_window_switch_at(0, "", false, 24));
        assert!(!ctx.check_window_switch_at(100, "GitHub", false, 24));
        assert!(!ctx.check_window_switch_at(0, "", false, 100));
        assert!(!ctx.check_window_switch_at(0, "", false, 249));
        assert!(ctx.check_window_switch_at(0, "", false, 250));
    }

    #[test]
    fn transient_title_prefix_normalization_strips_all_dynamic_badges_and_counters() {
        assert_eq!(normalize_foreground_title("(2) • GitHub"), "GitHub");
        assert_eq!(normalize_foreground_title("(3) GitHub"), "GitHub");
        assert_eq!(normalize_foreground_title("· GitHub"), "GitHub");
        assert_eq!(
            normalize_foreground_title("MangaSite — Chapter 5 Page 12/24"),
            "MangaSite"
        );
    }

    #[test]
    fn host_window_exclusion_uses_capture_context_not_later_foreground() {
        let browser_hwnd = 100;
        let host_hwnd = 200;
        assert!(!capture_belongs_to_host_window(browser_hwnd, host_hwnd));
        assert!(capture_belongs_to_host_window(host_hwnd, host_hwnd));
        assert!(!capture_belongs_to_host_window(0, host_hwnd));
        assert!(!capture_belongs_to_host_window(host_hwnd, 0));
    }

    #[test]
    fn small_serif_partial_line_is_selected_for_a_narrow_2x_rescue_read() {
        let line = crate::types::OcrLine {
            text: "However little known the feelings or views of such a man may be".into(),
            rect: RectF::new(429.5, 54.0, 308.5, 14.5),
            words: Vec::new(),
        };
        assert!(is_partial_wide_prose_candidate(&line, 1920));
        assert!(!is_partial_wide_prose_candidate(&line, 600));
        let (top, height) = small_text_rescue_band(line.rect, 1080).unwrap();
        assert!(top < 54);
        assert!(height < 100);
        assert!(compute_adaptive_ocr_scale(1920, height, 1.0, true, 4096) >= 2.0);
    }

    #[test]
    fn dynamic_reader_title_counters_do_not_trigger_real_switch_but_tab_change_does() {
        let mut ctx = ForegroundContextTracker::new();
        assert_eq!(
            ctx.check_context_switch_at(500, "MangaReader — One Piece Page 1/24", false, 0),
            ContextSwitchKind::None
        );
        assert_eq!(
            ctx.check_context_switch_at(500, "MangaReader — One Piece Page 2/24", false, 16),
            ContextSwitchKind::DynamicCounterOnly
        );
        assert_eq!(
            ctx.check_context_switch_at(500, "(3) MangaReader — One Piece Page 3/24", false, 32),
            ContextSwitchKind::DynamicCounterOnly
        );
        assert_eq!(
            ctx.check_context_switch_at(500, "GitHub — velox-overlay", false, 48),
            ContextSwitchKind::RealSwitch
        );
    }

    #[test]
    fn short_unchanged_english_comic_word_triggers_normalized_retry() {
        assert!(should_retry_unchanged_english_text("WAIT", "en", "tr"));
        assert!(!should_retry_unchanged_english_text("https://example.com", "en", "tr"));
        let (hint, added) = normalize_short_comic_retry_hint("WAIT");
        assert_eq!(hint, "Wait.");
        assert!(added);
        assert_eq!(strip_synthetic_retry_period("Bekle.", added), "Bekle");
    }

    #[test]
    fn rtl_double_page_spread_prioritizes_right_page_top_to_bottom() {
        let rects = vec![
            RectF::new(120.0, 100.0, 200.0, 40.0), // left page top (idx 0)
            RectF::new(1200.0, 300.0, 200.0, 40.0), // right page lower (idx 1)
            RectF::new(1200.0, 100.0, 200.0, 40.0), // right page top (idx 2)
        ];
        assert!(should_prioritize_rtl_manga_spread(&rects, 1920.0, "en"));
        let mut misses = vec![(0, "L".into()), (1, "R2".into()), (2, "R1".into())];
        sort_nmt_miss_priority(&mut misses, &rects, 1920.0, 1080.0, true);
        let order: Vec<usize> = misses.into_iter().map(|(i, _)| i).collect();
        assert_eq!(order, vec![2, 1, 0]);
    }

    #[test]
    fn visible_in_capture_present_echo_never_triggers_false_manga_slide_transition() {
        // Overlay Present/cloak echo (`visible_in_capture=true`, `dirty_viewport_frac=1.0`, `dx=0.0`)
        // must NEVER trigger slide transition before clean-frame proof or while settling present.
        assert!(!should_trigger_manga_slide_transition(
            true, false, true, false, true, true, false, false, true, 1.0, 0.0, None
        ));
        assert!(!should_trigger_manga_slide_transition(
            true, false, true, false, true, false, false, false, true, 1.0, 0.0, None
        ));
        assert!(!should_trigger_manga_slide_transition(
            true, false, true, false, true, false, false, false, true, 1.0, 0.0, Some(0.04)
        ));
        // Verified real clean-frame change (>= 0.30) or genuine horizontal slide impulse DOES fire.
        assert!(should_trigger_manga_slide_transition(
            true, false, true, false, true, false, false, false, true, 1.0, 0.0, Some(0.36)
        ));
        assert!(should_trigger_manga_slide_transition(
            true, false, true, false, true, false, false, false, true, 0.0, -32.0, None
        ));
    }

    #[test]
    fn transient_null_hwnd_blip_under_150ms_does_not_abort_active_nmt_wave() {
        let mut ctx = ForegroundContextTracker::new();
        assert_eq!(
            ctx.check_context_switch_at(329834, "MangaPlus — Brave", false, 0),
            ContextSwitchKind::None
        );
        // Transient `A -> 0 (40ms) -> A` focus blip must NOT fire `RealSwitch`.
        assert_eq!(
            ctx.check_context_switch_at(0, "", false, 16),
            ContextSwitchKind::None
        );
        assert_eq!(
            ctx.check_context_switch_at(0, "", false, 56),
            ContextSwitchKind::None
        );
        assert_eq!(
            ctx.check_context_switch_at(329834, "MangaPlus — Brave", false, 72),
            ContextSwitchKind::None
        );
        // Genuine `A -> B` window switch still fires immediately (`0 ms`).
        assert_eq!(
            ctx.check_context_switch_at(999111, "GitHub — Brave", false, 80),
            ContextSwitchKind::RealSwitch
        );
    }

    #[test]
    fn obs_off_present_echo_never_triggers_false_manga_slide_transition() {
        // Primary OBS-off bug: when `visible_in_capture == false`, DWM still notifies DXGI with
        // `desktop_updated = true, dirty_viewport_frac = 1.0` after our DirectComposition Present.
        // Without clean-frame pixel proof (`verified_clean_changed_frac >= 0.30`), slide
        // transition MUST NOT wipe the newly painted manga overlay!
        assert!(!should_trigger_manga_slide_transition(
            true, false, true, false, false, false, false, false, true, 1.0, 0.0, None
        ));
        assert!(!should_trigger_manga_slide_transition(
            true, false, true, false, false, false, false, false, true, 1.0, 0.0, Some(0.05)
        ));
        assert!(should_trigger_manga_slide_transition(
            true, false, true, false, false, false, false, false, true, 1.0, 0.0, Some(0.35)
        ));
    }

    #[test]
    fn normalize_title_strips_browser_suffix_and_in_title_reader_counters() {
        assert_eq!(
            normalize_foreground_title("[#002] Baby Steps - Page 3 - MangaPlus - Brave"),
            "[#002] Baby Steps - MangaPlus"
        );
        assert_eq!(
            normalize_foreground_title("[#002] Baby Steps - Page 4 - MangaPlus - Brave"),
            "[#002] Baby Steps - MangaPlus"
        );
        assert_eq!(
            normalize_foreground_title("One Piece - 12/40 - MangaDex - Google Chrome"),
            "One Piece - MangaDex"
        );
        assert_eq!(
            normalize_foreground_title("One Piece - Ch. 105 - MangaDex - Microsoft Edge"),
            "One Piece - MangaDex"
        );
        // Genuine tab switch still produces a different base title.
        assert_ne!(
            normalize_foreground_title("One Piece - Page 3 - MangaDex - Brave"),
            normalize_foreground_title("ByGh00st/velox-overlay - Brave")
        );
    }

    #[test]
    fn short_comic_retry_hint_destutters_and_preserves_i_and_ellipsis() {
        let (hint1, added1) = normalize_short_comic_retry_hint("M-MOM..");
        assert_eq!(hint1, "Mom..");
        assert!(!added1);
        assert_eq!(strip_synthetic_retry_period("Anne..", true), "Anne..");

        let (hint2, added2) = normalize_short_comic_retry_hint("I'M READY");
        assert_eq!(hint2, "I'm ready.");
        assert!(added2);

        let (hint3, added3) = normalize_short_comic_retry_hint("W-W-WHAAAAT?!");
        assert_eq!(hint3, "What?!");
        assert!(!added3);

        let (hint4, added4) = normalize_short_comic_retry_hint("NOOOOO!!");
        assert_eq!(hint4, "No!!");
        assert!(!added4);

        assert!(should_retry_unchanged_english_text("WAIT", "auto", "tr"));
        assert!(should_retry_unchanged_english_text("待って", "ja", "tr"));
        assert!(!should_retry_unchanged_english_text("Merhaba", "tr", "tr"));
    }
}
