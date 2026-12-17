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
use windows::Graphics::DirectX::Direct3D11::IDirect3DSurface;
use windows::Win32::Foundation::{HWND, POINT, RECT};
use windows::Win32::Graphics::Gdi::ClientToScreen;
use windows::Win32::System::Threading::{
    GetCurrentThread, SetThreadInformation, SetThreadPriority,
    THREAD_POWER_THROTTLING_CURRENT_VERSION, THREAD_POWER_THROTTLING_EXECUTION_SPEED,
    THREAD_POWER_THROTTLING_STATE, THREAD_PRIORITY_BELOW_NORMAL, ThreadPowerThrottling,
};
use windows::Win32::UI::WindowsAndMessaging::{
    GA_ROOT, GetAncestor, GetClassNameW, GetClientRect, GetForegroundWindow, GetWindowRect,
    GetWindowTextW, IsIconic, IsWindowVisible, WindowFromPoint,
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
use crate::ocr::merger::merge_lines_to_blocks_with_colors;
use crate::ocr::onnx_ocr::PaddleOnnxOcrBackend;
use crate::ocr::winrt::{WinRtOcrBackend, compute_adaptive_ocr_scale};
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

struct SendDirect3DSurface(IDirect3DSurface);

// SAFETY: WinRT `IDirect3DSurface` created via `CreateDirect3D11SurfaceFromDXGISurface`
// implements `IAgileObject` (free-threaded) and its backing `ID3D11Device` has
// `ID3D11Multithread::SetMultithreadProtected(true)` enabled on creation.
unsafe impl Send for SendDirect3DSurface {}

enum ScanPayload {
    GpuSurface(SendDirect3DSurface),
    CpuBgra(Vec<u8>),
}

struct ScanJob {
    roi: Option<RectF>,
    scroll_x: f32,
    scroll_y: f32,
    abort_epoch: u64,
    offset_x: f32,
    offset_y: f32,
    width: u32,
    height: u32,
    dpi_scale: f32,
    is_targeted_roi: bool,
    payload: ScanPayload,
}

struct ScanResult {
    roi: Option<RectF>,
    scroll_x: f32,
    scroll_y: f32,
    abort_epoch: u64,
    is_final_wave: bool,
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
    let gpu_ocr_interop_ok = Arc::new(AtomicBool::new(true));
    // Capture-visibility cloak handshake (only active when `cfg.visible_in_capture == true`):
    // temporarily sets `WDA_EXCLUDEFROMCAPTURE` during OCR snapshots and active user scroll so
    // the monitor stays 100% visible while DXGI reads clean browser pixels with zero self-echo.
    let cloak_for_ocr = Arc::new(AtomicBool::new(false));
    let cloak_for_scroll = Arc::new(AtomicBool::new(false));
    let cloak_applied = Arc::new(AtomicBool::new(false));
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
        let gpu_ocr_ok_w = Arc::clone(&gpu_ocr_interop_ok);
        let force_rescan_w = Arc::clone(&force_rescan);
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
                    gpu_ocr_ok_w,
                    force_rescan_w,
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
        let gpu_ocr_ok_c = Arc::clone(&gpu_ocr_interop_ok);
        let cloak_for_ocr_c = Arc::clone(&cloak_for_ocr);
        let cloak_for_scroll_c = Arc::clone(&cloak_for_scroll);
        let cloak_applied_c = Arc::clone(&cloak_applied);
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
                    gpu_ocr_ok_c,
                    cloak_for_ocr_c,
                    cloak_for_scroll_c,
                    cloak_applied_c,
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
            if want_cloak != currently_cloaked {
                window.set_capture_visible(!want_cloak);
                currently_cloaked = want_cloak;
                cloak_applied.store(want_cloak, Ordering::Release);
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
        renderer.set_viewport_clip(clip_rect, win_w as f32, win_h as f32);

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
                                && b.rect.intersection(clip).is_some()
                        })
                        .count(),
                    "live trace: renderer presented scene"
                );
            }
            last_rendered_gen = composite_gen;
            last_scroll_seq = scroll_seq;
            fps_frames += 1;
            if was_same_gen && any_fading {
                // Smooth ~120 Hz pacing during fade-in without busy-spinning a core;
                // still wakes immediately (< 0.05 ms) if a scroll or new scene arrives.
                let (lock, cvar) = &*render_wake;
                let mut g = lock.lock();
                if *g == base_scene.generation && scroll_visual_offset.lock().2 == last_scroll_seq {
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
            // Zero-CPU idle wait; wakes immediately (< 0.05 ms) on next DXGI scroll or OCR event.
            let (lock, cvar) = &*render_wake;
            let mut g = lock.lock();
            let cur_seq = scroll_visual_offset.lock().2;
            if *g == base_scene.generation && cur_seq == last_scroll_seq {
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
    gpu_ocr_interop_ok: Arc<AtomicBool>,
    cloak_for_ocr: Arc<AtomicBool>,
    cloak_for_scroll: Arc<AtomicBool>,
    cloak_applied: Arc<AtomicBool>,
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
    let mut total_scroll_x = 0.0f32;
    let mut total_scroll_y = 0.0f32;
    let mut active_job_scroll: Option<(f32, f32)> = None;
    let mut prev_enabled = true;
    let mut prev_paused = false;
    let mut last_fg_check: Option<Instant> = None;
    let mut cached_content_rect: Option<RectF> = None;
    let mut ignore_present_dirty_until_ms = 0u64;
    let mut prev_clean_frame: Option<CleanFrameSignature> = None;
    let mut clean_frame_idle = false;
    let mut last_dirty_activity_ms = 0u64;
    let mut pending_context_pixel_check = false;
    let mut last_autoscroll_motion_ms = 0u64;
    let mut scroll_cloak_active = false;
    // Tracks whether `gpu_flow`'s keyframe signature was captured from a clean overlay-free frame
    // (always `true` when `WDA_EXCLUDEFROMCAPTURE` is permanently active; synced on cloaked/empty
    // frames when `visible_in_capture == true` so Frame 1 of every scroll measures exact motion
    // with zero lost initial pixels).
    let mut gpu_keyframe_is_clean = !cfg.visible_in_capture;
    let mut context_tracker = ForegroundContextTracker::new();
    let mut last_context_check: Option<Instant> = None;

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

        if force_rescan.swap(false, Ordering::AcqRel) {
            abort_epoch.fetch_add(1, Ordering::Release);
            active_job_scroll = None;
            if !cfg.visible_in_capture {
                tracker.clear_blocks();
            }
            tracker.force_full_rescan();
        }

        // Check page ownership BEFORE consuming asynchronous OCR/NMT results. If a window or
        // browser tab changed while NMT was busy, bumping the epoch here prevents the old job
        // from painting into the newly focused page during this same loop iteration.
        if last_context_check.is_none_or(|t| t.elapsed() >= Duration::from_millis(40)) {
            last_context_check = Some(Instant::now());
            let (fg_hwnd, fg_title, fg_minimized) = read_foreground_window_context();
            let previous_fg_hwnd = context_tracker.last_hwnd;
            let switched = context_tracker.check_window_switch(fg_hwnd, &fg_title, fg_minimized);
            if switched
                && (!tracker.blocks().is_empty()
                    || total_scroll_y.abs() >= 0.5
                    || active_job_scroll.is_some()
                    || ocr_busy.load(Ordering::Acquire))
            {
                if cfg.visible_in_capture && previous_fg_hwnd == fg_hwnd {
                    abort_epoch.fetch_add(1, Ordering::Release);
                    active_job_scroll = None;
                    pending_context_pixel_check = true;
                    tracing::info!("foreground title changed; scheduling full OCR reconciliation");
                } else {
                    abort_epoch.fetch_add(1, Ordering::Release);
                    win_event_monitor.disarm_autoscroll();
                    active_job_scroll = None;
                    tracker.clear_blocks();
                    tracker.force_full_rescan();
                    pending_context_pixel_check = false;
                    clean_frame_idle = false;
                    prev_clean_frame = None;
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
                        "foreground context changed; aborted old scan and cleared stale overlay"
                    );
                }
            }
        }

        // Ingest completed OCR + NMT scan results with coordinate compensation for minor
        // scroll tails (so completed translations land accurately instead of being discarded).
        let mut received_new_scan = false;
        let cur_abort_epoch = abort_epoch.load(Ordering::Acquire);
        let (vp_top, vp_bot) =
            cached_content_rect.map_or((0.0, height as f32), |cr| (cr.y, cr.bottom()));
        while let Ok(mut scan_res) = res_rx.try_recv() {
            if scan_res.abort_epoch != cur_abort_epoch {
                // Aborted due to a large jump / PageDown / manual rescan.
                continue;
            }
            let comp_dx = total_scroll_x - scan_res.scroll_x;
            let comp_dy = total_scroll_y - scan_res.scroll_y;
            let comp_shift_l1 = comp_dx.abs() + comp_dy.abs();
            // During active/cruise scrolling, drop half-clipped speech bubbles touching the
            // incoming viewport edge at capture time (e.g. only line 1 peeking at the bottom) so
            // they wait ~250ms until fully inside view instead of painting truncated fragments.
            if (tracker.is_scrolling() || comp_shift_l1 > 8.0) && comp_dy.abs() >= 4.0 {
                if comp_dy < 0.0 {
                    scan_res.blocks.retain(|b| b.rect.bottom() < vp_bot - 10.0);
                } else {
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
                        b.rect = shifted;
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
                if scan_res.roi.is_some() && is_scroll_reconciling {
                    // Edge-strip results append/upsert only during scroll. Existing visible
                    // blocks have already moved with the compositor and may only leave via the
                    // tracker's viewport clipping path.
                    tracker.append_scroll_strip_blocks(now_ms, scan_res.blocks);
                } else {
                    tracker.reconcile_scan_results_with_comp(
                        now_ms,
                        scan_res.roi,
                        scan_res.blocks,
                        comp_shift_l1,
                    );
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
                let rects: Vec<RectF> = tracker.blocks().iter().map(|b| b.rect).collect();
                if let Ok(colors) = flow.sample_box_colors(&rects) {
                    tracker.apply_sampled_colors(&colors, cfg.mask_opacity);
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
                publish_scene_atomic(
                    &scene_slot,
                    &scroll_visual_offset,
                    &render_wake,
                    &mut generation,
                    is_enabled,
                    is_paused,
                    width,
                    height,
                    now_ms,
                    total_scroll_x,
                    total_scroll_y,
                    tracker.blocks(),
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
            || win_event_monitor.is_user_scrolling_recently(100);
        let user_scroll_cloak_hold = win_event_monitor.is_user_scrolling_recently(350);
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
                {
                    let (lock, cvar) = &*render_wake;
                    let _g = lock.lock();
                    cvar.notify_one();
                }
                let wait_t0 = Instant::now();
                while !cloak_applied.load(Ordering::Acquire)
                    && wait_t0.elapsed() < Duration::from_millis(25)
                {
                    thread::sleep(Duration::from_millis(1));
                }
                scroll_cloak_active = cloak_applied.load(Ordering::Acquire);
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
                // smooth-scroll window, lock HLSL optical flow strictly at `dy = 0` UNLESS >50% of
                // the viewport shifted uniformly (programmatic/touchpad scroll when
                // `visible_in_capture == false`).
                let programmatic_full_shift = !cfg.visible_in_capture && dirty_frac > 0.50;
                let scroll_input_permits_flow =
                    user_scroll_active || tracker.is_scrolling() || programmatic_full_shift;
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

                let gpu_motion = if need_gpu_flow && let Some(ref mut flow) = gpu_flow {
                    let flow_t0 = Instant::now();
                    let raw_mv = flow
                        .compute_motion_with_active_scroll(active_scroll_motion)
                        .unwrap_or(MotionVector::ZERO);
                    telemetry
                        .last_flow_us
                        .store(flow_t0.elapsed().as_micros() as u64, Ordering::Relaxed);
                    // When no scroll input was observed (`programmatic_full_shift` fallback only),
                    // require high-confidence uniform shift (>= 0.85, >= 4px) to accept motion.
                    let programmatic_verified = raw_mv.confidence >= 0.85 && raw_mv.dy.abs() >= 4.0;
                    if user_scroll_active || tracker.is_scrolling() || programmatic_verified {
                        raw_mv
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

        let had_blocks = !tracker.blocks().is_empty();
        if motion.source != MotionSource::None
            && motion.magnitude_l1() >= if active_scroll_motion { 0.01 } else { 0.35 }
        {
            total_scroll_x += motion.dx;
            total_scroll_y += motion.dy;
            if autoscroll_active {
                win_event_monitor.touch_autoscroll_activity();
                last_autoscroll_motion_ms = now_ms;
            }
            // Abort stale in-flight NMT immediately on large single-frame jumps (>35% viewport)
            // OR when cumulative scroll since the in-flight job's capture exceeds 45% of the
            // viewport (prevents obsolete mid-scroll panels from painting over new panels).
            let cum_exceeded = active_job_scroll.is_some_and(|(jx, jy)| {
                (total_scroll_y - jy).abs() > (height as f32) * 0.45
                    || (total_scroll_x - jx).abs() > (width as f32) * 0.45
            });
            if motion.dy.abs() > (height as f32) * 0.35
                || motion.dx.abs() > (width as f32) * 0.35
                || cum_exceeded
            {
                abort_epoch.fetch_add(1, Ordering::Release);
                active_job_scroll = None;
            }
        }

        let still_settling_present =
            cfg.visible_in_capture && now_ms < ignore_present_dirty_until_ms;
        let dirty_after_quiet = clean_frame_idle
            && !dirty_rects.is_empty()
            && (last_dirty_activity_ms == 0
                || now_ms.saturating_sub(last_dirty_activity_ms) >= 150);
        if !dirty_rects.is_empty() {
            last_dirty_activity_ms = now_ms;
        }
        let effective_dirty: &[RectF] = if still_settling_present
            || (cfg.visible_in_capture && clean_frame_idle && !dirty_after_quiet)
        {
            &[]
        } else {
            &dirty_rects
        };
        let mut decision = tracker.on_frame_with_scroll_activity(
            now_ms,
            motion,
            effective_dirty,
            ocr_busy.load(Ordering::Acquire),
            active_scroll_motion,
        );
        if cfg.visible_in_capture
            && dirty_after_quiet
            && !still_settling_present
            && !ocr_busy.load(Ordering::Acquire)
            && !tracker.is_scrolling()
        {
            decision = ScanDecision::ScanFull;
        }
        if pending_context_pixel_check && !ocr_busy.load(Ordering::Acquire) {
            decision = ScanDecision::ScanFull;
        }
        if !dirty_rects.is_empty() || !matches!(decision, ScanDecision::Skip) {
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
        if need_ocr_cloak {
            cloak_for_ocr.store(true, Ordering::Release);
            {
                let (lock, cvar) = &*render_wake;
                let _g = lock.lock();
                cvar.notify_one();
            }
            let wait_t0 = Instant::now();
            while !cloak_applied.load(Ordering::Acquire)
                && wait_t0.elapsed() < Duration::from_millis(30)
            {
                thread::sleep(Duration::from_millis(1));
            }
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
            // A missed verification remains pending through the underlying dirty/quiet-burst
            // gate above; don't manufacture another scan from the cloak transition itself.
            if cloak_frame_verified
                && !is_subtitle_mode
                && let Some(ref mut flow) = gpu_flow
                && flow.sync_reference_frame().is_ok()
            {
                gpu_keyframe_is_clean = true;
            }
        }

        // WDA_NONE exposes the overlay to Discord/OBS. Any candidate scan is therefore verified
        // against a clean underlying frame before touching the current translations. The short
        // settle above excludes cloak/Present echoes; this downsampled luma grid distinguishes a
        // real content update from our own composition dirties without consulting user input.
        if cfg.visible_in_capture && !matches!(decision, ScanDecision::Skip) && cloak_frame_verified
        {
            let full_frame = RectF::new(0.0, 0.0, width as f32, height as f32);
            if let Ok((fw, fh, bgra)) = duplicator.read_roi_bgra(full_frame) {
                let curr_clean_frame = CleanFrameSignature::from_bgra(fw, fh, &bgra);
                if let Some(prev) = prev_clean_frame.as_ref() {
                    let changed_fraction = prev.changed_fraction(&curr_clean_frame);
                    let changed_bounds = prev.changed_bounds(&curr_clean_frame);
                    tracing::info!(
                        changed_fraction,
                        localized = changed_fraction < CLEAN_FRAME_MAJOR_CHANGE_THRESHOLD,
                        "live trace: clean frame verification"
                    );
                    if changed_bounds.is_none() {
                        if pending_context_pixel_check && is_scroll_reconciling {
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
                        if context_reconciliation && !is_scroll_reconciling {
                            abort_epoch.fetch_add(1, Ordering::Release);
                            active_job_scroll = None;
                            decision = ScanDecision::ScanFull;
                            tracing::info!(
                                changed_fraction,
                                "clean pixels changed after title change; forcing full OCR reconciliation"
                            );
                        } else if is_scroll_reconciling {
                            if matches!(decision, ScanDecision::ScanFull) {
                                let strip = 320.0f32.min(height as f32);
                                let y = if motion.dy < 0.0 {
                                    height as f32 - strip
                                } else {
                                    0.0
                                };
                                decision =
                                    ScanDecision::ScanRoi(RectF::new(0.0, y, width as f32, strip));
                            }
                            tracing::info!(
                                changed_fraction,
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
                            let major_change = changed_fraction
                                >= CLEAN_FRAME_MAJOR_CHANGE_THRESHOLD
                                || changed_block_fraction >= 0.50;
                            if major_change {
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
                                    width,
                                    height,
                                    now_ms,
                                    0.0,
                                    0.0,
                                    &[],
                                );
                            } else if let Some(roi) = changed_bounds
                                .and_then(|r| r.clamp_to_bounds(width as f32, height as f32))
                            {
                                // Keep all current blocks visible while refreshing only the changed
                                // clean-frame region in the background.
                                decision = ScanDecision::ScanRoi(roi);
                            }
                        }
                    }
                }
                prev_clean_frame = Some(curr_clean_frame);
            } else {
                tracing::warn!("clean frame verification read failed; preserving scan request");
            }
        }

        let cur_epoch = abort_epoch.load(Ordering::Acquire);
        let prefer_gpu_surface = cfg.ocr_engine == OcrEngineMode::WinRt
            && duplicator.is_hardware_gpu()
            && gpu_ocr_interop_ok.load(Ordering::Acquire);
        let mut capture_payload = |target_roi: RectF,
                                   is_targeted: bool|
         -> Option<(u32, u32, ScanPayload)> {
            let roi_w = target_roi.width.ceil().max(1.0) as u32;
            let roi_h = target_roi.height.ceil().max(1.0) as u32;
            // On standard-DPI (<=1080p) or targeted ROIs, use adaptive small-text upscaling +
            // 16px border padding on CPU BGRA (~0.7ms staging copy + faster LockBuffer path).
            // On native 4K high-DPI full scans where scale == 1.0, use GPU IDirect3DSurface zero-copy.
            let needs_adaptive_upscale = cfg.ocr_engine == OcrEngineMode::WinRt
                && compute_adaptive_ocr_scale(roi_w, roi_h, monitor_dpi_scale, is_targeted, 4096)
                    > 1.01;
            if prefer_gpu_surface && !needs_adaptive_upscale {
                match duplicator.copy_roi_to_d3d_surface(target_roi) {
                    Ok((w, h, surf)) => {
                        return Some((w, h, ScanPayload::GpuSurface(SendDirect3DSurface(surf))));
                    }
                    Err(err) => {
                        tracing::warn!(
                            error = %err,
                            "WinRT Direct3D11 surface interop unavailable; falling back to CPU staging readback"
                        );
                        gpu_ocr_interop_ok.store(false, Ordering::Release);
                    }
                }
            }
            duplicator
                .read_roi_bgra(target_roi)
                .ok()
                .map(|(w, h, bgra)| (w, h, ScanPayload::CpuBgra(bgra)))
        };

        match if cloak_frame_verified {
            decision
        } else {
            ScanDecision::Skip
        } {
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
                if let Some((w, h, payload)) = capture_payload(target_roi, is_targeted)
                    && job_tx
                        .try_send(ScanJob {
                            roi: user_region,
                            scroll_x: total_scroll_x,
                            scroll_y: total_scroll_y,
                            abort_epoch: cur_epoch,
                            offset_x: target_roi.x.floor().max(0.0),
                            offset_y: target_roi.y.floor().max(0.0),
                            width: w,
                            height: h,
                            dpi_scale: monitor_dpi_scale,
                            is_targeted_roi: is_targeted,
                            payload,
                        })
                        .is_ok()
                {
                    ocr_busy.store(true, Ordering::Release);
                    active_job_scroll = Some((total_scroll_x, total_scroll_y));
                }
            }
            ScanDecision::ScanRoi(roi) => {
                // Match `ScanFull`'s OCR upscale factor for automatic dirty-rect rescans so OCR
                // text and bounding rects stay 100% consistent (maximizing L1 cache hits and
                // eliminating post-dirty-scan re-translation / re-alignment jitter).
                let is_targeted = user_region.is_some() || is_subtitle_mode;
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
                if let Some(target_roi) = effective_roi
                    && let Some((w, h, payload)) = capture_payload(target_roi, is_targeted)
                    && job_tx
                        .try_send(ScanJob {
                            roi: Some(target_roi),
                            scroll_x: total_scroll_x,
                            scroll_y: total_scroll_y,
                            abort_epoch: cur_epoch,
                            offset_x: target_roi.x.floor().max(0.0),
                            offset_y: target_roi.y.floor().max(0.0),
                            width: w,
                            height: h,
                            dpi_scale: monitor_dpi_scale,
                            is_targeted_roi: is_targeted,
                            payload,
                        })
                        .is_ok()
                {
                    ocr_busy.store(true, Ordering::Release);
                    active_job_scroll = Some((total_scroll_x, total_scroll_y));
                }
            }
        }

        if need_ocr_cloak {
            cloak_for_ocr.store(false, Ordering::Release);
            let (lock, cvar) = &*render_wake;
            let _g = lock.lock();
            cvar.notify_one();
            ignore_present_dirty_until_ms = now_ms.saturating_add(45);
        }

        let has_blocks_now = !tracker.blocks().is_empty();
        // Ghost-block fix: if the last visible block scrolled off-screen, always publish empty scene!
        let last_block_cleared = had_blocks && !has_blocks_now;
        let active_scroll_motion = active_scroll_motion
            || (motion.source != MotionSource::None && motion.magnitude_l1() >= 0.01);

        if received_new_scan || state_changed || last_block_cleared || generation == 0 {
            if cfg.visible_in_capture && !scroll_cloak_active {
                ignore_present_dirty_until_ms = now_ms.saturating_add(45);
            }
            publish_scene_atomic(
                &scene_slot,
                &scroll_visual_offset,
                &render_wake,
                &mut generation,
                is_enabled,
                is_paused,
                width,
                height,
                now_ms,
                total_scroll_x,
                total_scroll_y,
                tracker.blocks(),
            );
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
fn publish_scene_atomic(
    scene_slot: &RwLock<Arc<OverlayScene>>,
    scroll_visual_offset: &Mutex<(f32, f32, u64)>,
    render_wake: &(Mutex<u64>, Condvar),
    generation: &mut u64,
    enabled: bool,
    paused: bool,
    width: u32,
    height: u32,
    now_ms: u64,
    baked_scroll_x: f32,
    baked_scroll_y: f32,
    blocks: &[TrackedBlock],
) {
    tracing::info!(
        generation = generation.wrapping_add(1),
        enabled,
        paused,
        blocks = blocks.len(),
        visible_blocks = blocks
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
        screen_width: width,
        screen_height: height,
        now_ms,
        baked_scroll_x,
        baked_scroll_y,
        blocks: blocks.to_vec(),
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
#[derive(Debug, Default)]
pub(crate) struct ForegroundContextTracker {
    last_hwnd: isize,
    last_title: String,
    initialized: bool,
}

impl ForegroundContextTracker {
    pub(crate) fn new() -> Self {
        Self::default()
    }

    /// Returns `true` when the active window changed, its title changed (tab/URL switch), or it
    /// was minimized / lost focus.
    pub(crate) fn check_window_switch(
        &mut self,
        hwnd: isize,
        title: &str,
        minimized: bool,
    ) -> bool {
        if !self.initialized {
            self.last_hwnd = hwnd;
            self.last_title.clear();
            self.last_title.push_str(title);
            self.initialized = true;
            return false;
        }
        if minimized || hwnd == 0 {
            let changed = self.last_hwnd != 0 || !self.last_title.is_empty();
            self.last_hwnd = 0;
            self.last_title.clear();
            return changed;
        }
        let changed = hwnd != self.last_hwnd || title != self.last_title;
        if changed {
            self.last_hwnd = hwnd;
            self.last_title.clear();
            self.last_title.push_str(title);
        }
        changed
    }
}

fn read_foreground_window_context() -> (isize, String, bool) {
    // SAFETY: Read-only Win32 foreground window & title queries.
    unsafe {
        let fg = GetForegroundWindow();
        if fg.0.is_null() {
            return (0, String::new(), true);
        }
        if IsIconic(fg).as_bool() || !IsWindowVisible(fg).as_bool() {
            return (0, String::new(), true);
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
    gpu_ocr_interop_ok: Arc<AtomicBool>,
    force_rescan: Arc<AtomicBool>,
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
    let mut audio_pair_translator: Option<(String, MultiPairOfflineTranslator)> = None;
    let mut audio_caption_seq = 900_000u64;
    let mut last_scan_finished: Option<Instant> = None;
    let mut trimmed_after_scan = true;
    let mut reported_missing_whisper = false;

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
                                    rect: RectF::new(cap_x, cap_y, cap_w, cap_h),
                                    source_hash: src_hash,
                                    source_text: norm,
                                    translated_text: tr,
                                    bg_color: RgbaColor::new(0.05, 0.06, 0.09, 0.92),
                                    fg_color: RgbaColor::LIGHT_TEXT,
                                    avg_line_height: 24.0,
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

        let ScanJob {
            roi: job_roi,
            scroll_x: job_scroll_x,
            scroll_y: job_scroll_y,
            abort_epoch: job_abort_epoch,
            offset_x: job_offset_x,
            offset_y: job_offset_y,
            width: job_width,
            height: job_height,
            dpi_scale: job_dpi_scale,
            is_targeted_roi: job_is_targeted_roi,
            payload,
        } = job;

        let ocr_t0 = Instant::now();
        let ocr_res = match &payload {
            ScanPayload::GpuSurface(surf) => match ocr.recognize_d3d_surface(&surf.0) {
                Some(Ok(lines)) => Ok(lines),
                Some(Err(err)) => {
                    tracing::warn!(
                        error = %err,
                        "WinRT GPU surface OCR failed on this driver; switching permanently to CPU staging fallback"
                    );
                    gpu_ocr_interop_ok.store(false, Ordering::Release);
                    force_rescan.store(true, Ordering::Release);
                    Err(err)
                }
                None => {
                    gpu_ocr_interop_ok.store(false, Ordering::Release);
                    force_rescan.store(true, Ordering::Release);
                    Ok(Vec::new())
                }
            },
            ScanPayload::CpuBgra(bgra) => ocr.recognize_bgra_adaptive(
                job_width,
                job_height,
                bgra,
                job_dpi_scale,
                job_is_targeted_roi,
            ),
        };
        // Sample per-line foreground ink colors from CPU BGRA before releasing the frame buffer
        // (< 0.1 ms for ~40 lines) so card titles, prose descriptions, and metadata stay separated.
        let line_colors: Option<Vec<Option<RgbaColor>>> = match (&ocr_res, &payload) {
            (Ok(lines), ScanPayload::CpuBgra(bgra)) if !lines.is_empty() => Some(
                sample_line_ink_colors_bgra(bgra, job_width, job_height, lines),
            ),
            _ => None,
        };
        // Release full-screen BGRA / D3D11 surface immediately BEFORE NMT allocates decode tensors!
        drop(payload);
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
                let host_rect = host_window_local_rect(host_hwnd, cfg.monitor_index);
                let merged_candidates = merge_lines_to_blocks_with_colors(
                    &lines,
                    line_colors.as_deref(),
                    job_offset_x,
                    job_offset_y,
                    &cfg.source_lang,
                    &cfg.target_lang,
                    cfg.manga_mode,
                );
                let merged_candidate_count = merged_candidates.len();
                let merged: Vec<_> = merged_candidates
                    .into_iter()
                    .filter(|blk| {
                        // Only suppress OCR blocks actually visible on our host Control Center window
                        // (respecting Win32 Z-order so a foreground browser/game over a maximized
                        // Control Center is NEVER suppressed!).
                        !is_block_on_visible_host_window(
                            host_hwnd,
                            host_rect,
                            cfg.monitor_index,
                            blk.rect,
                        )
                    })
                    .collect();
                let sources: Vec<String> = merged.iter().map(|b| b.source_text.clone()).collect();
                tracing::info!(
                    visible_in_capture = cfg.visible_in_capture,
                    ocr_lines = lines.len(),
                    merger_candidates = merged_candidate_count,
                    merged_blocks = merged.len(),
                    host_window_suppressed = merged_candidate_count.saturating_sub(merged.len()),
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
                    let (mut resolved, misses) = translator.split_cached(&sources);
                    let publish_current =
                        |resolved_slice: &[Option<String>], is_final_wave: bool| {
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
                                        return None;
                                    };
                                    let tr = tr.trim();
                                    if tr.is_empty() {
                                        missing_nmt_outputs += 1;
                                        return None;
                                    }
                                    if is_effectively_same_text(&blk.source_text, tr) {
                                        same_text_outputs += 1;
                                        return None;
                                    }
                                    let (max_expand_w, max_expand_h) =
                                        precomputed_limits.get(idx).copied().unwrap_or((0.0, 0.0));
                                    Some(TrackedBlock {
                                        id: 0,
                                        rect: blk.rect,
                                        source_hash: blk.source_hash,
                                        source_text: blk.source_text.clone(),
                                        translated_text: tr.to_string(),
                                        bg_color: RgbaColor::DARK_BG,
                                        fg_color: RgbaColor::LIGHT_TEXT,
                                        avg_line_height: blk.avg_line_height,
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
                                return;
                            }
                            if let Some(first) = blocks.first() {
                                tracing::info!(
                                    ocr_ms,
                                    nmt_ms = telemetry.last_nmt_ms.load(Ordering::Relaxed),
                                    blocks = blocks.len(),
                                    is_final_wave,
                                    x = first.rect.x,
                                    y = first.rect.y,
                                    "overlay blocks painted"
                                );
                            }
                            let scan_result = ScanResult {
                                roi: job_roi,
                                scroll_x: job_scroll_x,
                                scroll_y: job_scroll_y,
                                abort_epoch: job_abort_epoch,
                                is_final_wave,
                                blocks,
                            };
                            if is_final_wave {
                                let _ =
                                    res_tx.send_timeout(scan_result, Duration::from_millis(250));
                            } else {
                                let _ = res_tx.try_send(scan_result);
                            }
                        };

                    if misses.is_empty() {
                        // All blocks resolved from L1 cache (< 1 ms) -> single final snap wave!
                        publish_current(&resolved, true);
                    } else if resolved.iter().any(Option::is_some) {
                        // Publish L1 cache hits immediately without erasing remaining visible blocks.
                        publish_current(&resolved, false);
                    }

                    if !misses.is_empty() {
                        // Priority-order cache misses: central viewport reading band top-to-bottom
                        // first, then outer chrome/margins, streaming in B=4 micro-batch waves
                        // (~50-65 ms/wave with Firefox INT8) so translations appear instantly.
                        let mut ordered_misses = misses;
                        let vh = win_h.max(1) as f32;
                        ordered_misses.sort_by(|a, b| {
                            let ra = merged[a.0].rect;
                            let rb = merged[b.0].rect;
                            let ya = ra.y + ra.height * 0.5;
                            let yb = rb.y + rb.height * 0.5;
                            let in_center_a = ya >= vh * 0.12 && ya <= vh * 0.88;
                            let in_center_b = yb >= vh * 0.12 && yb <= vh * 0.88;
                            in_center_b
                                .cmp(&in_center_a)
                                .then_with(|| ra.y.total_cmp(&rb.y))
                                .then_with(|| ra.x.total_cmp(&rb.x))
                        });

                        let mut offset = 0usize;
                        let mut failed_err: Option<TranslateError> = None;
                        while offset < ordered_misses.len() {
                            if !running.load(Ordering::Acquire)
                                || abort_epoch.load(Ordering::Acquire) != job_abort_epoch
                            {
                                break;
                            }
                            let batch_cap = if cfg.translator_mode == TranslatorMode::Offline {
                                // Keep the first center-viewport wave small for fast first paint;
                                // larger follow-up waves reduce session-call/streaming overhead.
                                if offset == 0 { 4 } else { 8 }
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
                            match translator.finish_misses(empty_slots, rel_misses) {
                                Ok(chunk_out) => {
                                    *last_error.write() = None;
                                    for ((orig_idx, _), tr) in chunk_vec.into_iter().zip(chunk_out)
                                    {
                                        resolved[orig_idx] = Some(tr);
                                    }
                                    if abort_epoch.load(Ordering::Acquire) == job_abort_epoch {
                                        let is_final = offset >= ordered_misses.len();
                                        publish_current(&resolved, is_final);
                                    }
                                }
                                Err(err) => {
                                    tracing::warn!(
                                        visible_in_capture = cfg.visible_in_capture,
                                        translation_inputs = chunk_len,
                                        translations_returned = 0,
                                        error = %err,
                                        "live trace: NMT batch returned no translations"
                                    );
                                    failed_err = Some(err);
                                    break;
                                }
                            }
                        }
                        if let Some(err) = failed_err {
                            *last_error.write() = Some(err.to_string());
                            tracing::warn!(error = %err, "NMT batch translation failed");
                        }
                    }
                } else if lines.is_empty() {
                    // A genuine no-text OCR pass may clear stale text after a page replacement.
                    let _ = res_tx.send_timeout(
                        ScanResult {
                            roi: job_roi,
                            scroll_x: job_scroll_x,
                            scroll_y: job_scroll_y,
                            abort_epoch: job_abort_epoch,
                            is_final_wave: true,
                            blocks: Vec::new(),
                        },
                        Duration::from_millis(250),
                    );
                } else {
                    // OCR did see lines, but the merger/host guard removed every candidate. This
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

    // Exclude static browser top chrome (tabs + address bar ~96px @ 100% DPI) when window is large.
    if is_browser && local.height > 260.0 * dpi_scale {
        let chrome_top = (96.0 * dpi_scale).round().min(local.height * 0.25);
        local.y += chrome_top;
        local.height -= chrome_top;
    }

    local
        .intersection(work_area)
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

/// Z-order aware check: returns `true` ONLY when the center pixel of `inner` actually hits
/// our host Control Center window on top (not an app/browser placed in front of it).
fn is_block_on_visible_host_window(
    raw_hwnd: isize,
    host_local_rect: Option<RectF>,
    monitor_index: u32,
    inner: RectF,
) -> bool {
    let Some(container) = host_local_rect else {
        return false;
    };
    if !rect_center_inside(inner, container) {
        return false;
    }
    let host_hwnd = HWND(raw_hwnd as *mut core::ffi::c_void);
    let mon = monitor_rect_for_index(monitor_index);
    let screen_pt = POINT {
        x: mon.left + (inner.x + inner.width * 0.5).round() as i32,
        y: mon.top + (inner.y + inner.height * 0.5).round() as i32,
    };
    // SAFETY: Read-only Win32 hit-test respecting desktop Z-order (our transparent click-through
    // overlay HWND is skipped automatically by WindowFromPoint).
    let top_root = unsafe {
        let hit = WindowFromPoint(screen_pt);
        if hit.0.is_null() {
            return false;
        }
        GetAncestor(hit, GA_ROOT)
    };
    top_root == host_hwnd
}

#[inline]
fn rect_center_inside(inner: RectF, container: RectF) -> bool {
    let cx = inner.x + inner.width * 0.5;
    let cy = inner.y + inner.height * 0.5;
    cx >= container.x && cx <= container.right() && cy >= container.y && cy <= container.bottom()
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn clean_frame_signature_ignores_same_pixels_and_detects_page_replacement() {
        let mut before = vec![0u8; 64 * 64 * 4];
        for px in before.chunks_exact_mut(4) {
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
        for px in before.chunks_exact_mut(4) {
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
        for pixel in before.chunks_exact_mut(4) {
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
        assert!(!ctx.check_window_switch(100, "Wikipedia — Artificial intelligence", false));
        // Same window & title -> no clear.
        assert!(!ctx.check_window_switch(100, "Wikipedia — Artificial intelligence", false));
        // Browser tab switch / URL navigation changes title on same HWND -> INSTANT CLEAR!
        assert!(ctx.check_window_switch(100, "Trending repositories on GitHub", false));
        // Window switch (Alt+Tab) -> INSTANT CLEAR!
        assert!(ctx.check_window_switch(200, "Visual Studio Code", false));
        // Window minimized -> INSTANT CLEAR!
        assert!(ctx.check_window_switch(200, "Visual Studio Code", true));
    }
}
