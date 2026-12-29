use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicIsize, AtomicU64, Ordering};
use std::thread;
use std::time::{Duration, Instant};

use crossbeam_channel::{Receiver, Sender, bounded};
use global_hotkey::hotkey::{Code, HotKey, Modifiers};
use global_hotkey::{GlobalHotKeyEvent, GlobalHotKeyManager, HotKeyState};
use parking_lot::{Condvar, Mutex, RwLock};
use tray_icon::menu::{Menu, MenuEvent, MenuItem, PredefinedMenuItem};
use tray_icon::{Icon, TrayIcon, TrayIconBuilder};
use windows::Win32::System::Threading::{
    GetCurrentThread, SetThreadInformation, SetThreadPriority,
    THREAD_POWER_THROTTLING_CURRENT_VERSION, THREAD_POWER_THROTTLING_EXECUTION_SPEED,
    THREAD_POWER_THROTTLING_STATE, THREAD_PRIORITY_BELOW_NORMAL, ThreadPowerThrottling,
};

use crate::audio::wasapi::run_wasapi_loopback_capture;
use crate::capture::win_event::WinEventMotionMonitor;
use crate::config::AppConfig;
use crate::error::{AppError, TranslateError};
use crate::hotkeys::parse_hotkey_string;
use crate::lang::{dwrite_locale_for_target, is_rtl_language};
use crate::overlay::region_selector::select_screen_region;
use crate::overlay::renderer::DirectCompositionRenderer;
use crate::overlay::window::OverlayWindow;
use crate::translate::Translator;
use crate::types::{OverlayScene, RectF, TelemetryCounters, TrackedBlock};

pub(super) struct ScanJob {
    pub(super) roi: Option<RectF>,
    pub(super) is_full_viewport_scan: bool,
    pub(super) scroll_x: f32,
    pub(super) scroll_y: f32,
    pub(super) abort_epoch: u64,
    /// Foreground window whose pixels were captured. Use this snapshot identity when deciding
    /// whether OCR belongs to our own Control Center; the foreground may change while OCR
    /// is running, so querying it only after OCR can suppress a browser page by mistake.
    pub(super) captured_foreground_hwnd: isize,
    /// Capture-time monitor-local bounds of the host Control Center window.
    pub(super) host_local_rect: Option<RectF>,
    pub(super) offset_x: f32,
    pub(super) offset_y: f32,
    pub(super) width: u32,
    pub(super) height: u32,
    pub(super) dpi_scale: f32,
    pub(super) is_targeted_roi: bool,
    pub(super) latency_reason: &'static str,
    pub(super) latency_started_at: Instant,
    pub(super) capture_queued_at: Instant,
    pub(super) capture_ms: u64,
    pub(super) cloak_wait_ms: u64,
    pub(super) bgra: Vec<u8>,
}

pub(super) struct ScanResult {
    pub(super) scan_id: u64,
    pub(super) roi: Option<RectF>,
    pub(super) is_full_viewport_scan: bool,
    pub(super) scroll_x: f32,
    pub(super) scroll_y: f32,
    pub(super) abort_epoch: u64,
    pub(super) is_final_wave: bool,
    pub(super) needs_gpu_color_sampling: bool,
    pub(super) blocks: Vec<TrackedBlock>,
}

pub(super) struct DisabledTranslator {
    pub(super) label: &'static str,
    pub(super) reason: String,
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
                tracing::debug!(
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
                    tracing::debug!(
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


mod capture_loop;
mod context;
mod helpers;
mod worker;
#[cfg(test)]
mod tests;

use self::capture_loop::capture_and_track_loop;
use self::worker::ocr_nmt_worker_loop;

/// Applies Windows EcoQoS (Efficiency Mode) and BELOW_NORMAL priority so background capture,
/// OCR, and NMT threads never steal CPU cycles or cause FPS drops in foreground games/apps.
pub(super) fn apply_low_impact_thread_qos() {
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

