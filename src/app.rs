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
    IsIconic, IsWindowVisible, WindowFromPoint,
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
use crate::ocr::OcrBackend;
use crate::ocr::manga_ocr::MangaOcrBackend;
use crate::ocr::merger::merge_lines_to_blocks_with_options;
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
    let abort_epoch = Arc::new(AtomicU64::new(0));
    let gpu_ocr_interop_ok = Arc::new(AtomicBool::new(true));
    // Capture-visibility OCR cloak handshake (only active when `cfg.visible_in_capture == true`):
    // temporarily sets `WDA_EXCLUDEFROMCAPTURE` for ~1 DWM frame during a fresh OCR snapshot so
    // Discord/OBS see the overlay 99.5% of the time while DXGI reads clean source text underneath.
    let cloak_for_ocr = Arc::new(AtomicBool::new(false));
    let cloak_applied = Arc::new(AtomicBool::new(false));
    // Live cumulative scroll position `(total_scroll_x, total_scroll_y, seq)` for race-free
    // zero-redraw DirectComposition hardware scrolling.
    let scroll_visual_offset = Arc::new(Mutex::new((0.0f32, 0.0f32, 0u64)));
    // Stationary content-viewport clip rect (below browser tab/address bar, above taskbar)
    // applied via `IDCompositionRectangleClip` on the parent visual so scrolling boxes never bleed.
    let viewport_clip_slot: Arc<Mutex<Option<RectF>>> = Arc::new(Mutex::new(None));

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
            let want_cloak = cloak_for_ocr.load(Ordering::Acquire);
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
        let (live_sx, live_sy, scroll_seq) = *scroll_visual_offset.lock();
        // Never fall back to full 4ms D2D fade-in redraws while active hardware scroll offsets
        // are streaming — keep scrolling strictly on the 4us zero-redraw `SetOffsetY` fast path.
        let any_fading = scroll_seq == last_scroll_seq
            && base_scene.enabled
            && (base_scene
                .blocks
                .iter()
                .any(|b| now.saturating_sub(b.created_at_ms) < cfg.fade_in_ms)
                || live_audio_block
                    .as_ref()
                    .is_some_and(|b| now.saturating_sub(b.created_at_ms) < cfg.fade_in_ms));
        let subtitle_or_audio =
            subtitle_mode.load(Ordering::Acquire) || live_audio_block.is_some();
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
    let monitor_dpi_scale = monitor_descriptor_for_index(cfg.monitor_index)
        .map_or(1.0, |m| m.dpi_scale);
    let mut generation = 0u64;
    let mut total_scroll_x = 0.0f32;
    let mut total_scroll_y = 0.0f32;
    let mut prev_enabled = true;
    let mut prev_paused = false;
    let mut last_fg_check: Option<Instant> = None;
    let mut cached_content_rect: Option<RectF> = None;
    let mut suppress_self_dirty_until_ms = 0u64;

    while running.load(Ordering::Acquire) {
        let now_ms = start_instant.elapsed().as_millis() as u64;
        let is_enabled = enabled.load(Ordering::Acquire);
        let is_paused = paused.load(Ordering::Acquire);
        let is_subtitle_mode = subtitle_mode.load(Ordering::Acquire);
        let is_audio_mode = audio_caption_mode.load(Ordering::Acquire);
        tracker.set_subtitle_mode(is_subtitle_mode);

        let user_region = *active_region.read();

        if force_rescan.swap(false, Ordering::AcqRel) {
            abort_epoch.fetch_add(1, Ordering::Release);
            tracker.clear_blocks();
            tracker.force_full_rescan();
        }

        // Ingest completed OCR + NMT scan results with coordinate compensation for minor
        // scroll tails (so completed translations land accurately instead of being discarded).
        let mut received_new_scan = false;
        let cur_abort_epoch = abort_epoch.load(Ordering::Acquire);
        while let Ok(mut scan_res) = res_rx.try_recv() {
            if scan_res.abort_epoch != cur_abort_epoch {
                // Aborted due to a large jump / PageDown / manual rescan.
                continue;
            }
            let comp_dx = total_scroll_x - scan_res.scroll_x;
            let comp_dy = total_scroll_y - scan_res.scroll_y;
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
                tracker.reconcile_scan_results(now_ms, scan_res.roi, scan_res.blocks);
            } else {
                // Intermediate wave: upsert newly translated blocks without flashing/wiping
                // already-visible blocks on screen.
                tracker.upsert_wave_blocks(now_ms, scan_res.blocks);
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
                if scan_res.is_final_wave && !tracker.is_scrolling() {
                    flow.reanchor_keyframe_to_current();
                }
            }
            telemetry
                .active_blocks
                .store(tracker.blocks().len() as u64, Ordering::Relaxed);
        }

        if !is_enabled || is_paused {
            duplicator.release_held_frame();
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
            if let Some(ref mut flow) = gpu_flow
                && let Some(cr) = active_clip
            {
                let top_m = cr.y.round().max(0.0) as u32;
                let bot_m = (height as f32 - cr.bottom()).round().max(0.0) as u32;
                flow.set_vertical_margins(top_m, bot_m);
            }
        }

        let hook_motion = win_event_monitor.take_delta();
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
                    if !is_subtitle_mode
                        && meta.desktop_updated
                        && let Some(ref mut flow) = gpu_flow
                    {
                        let _ = flow.sync_reference_frame();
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
                (combined, meta.dirty_rects)
            }
            None => (hook_motion.unwrap_or(MotionVector::ZERO), Vec::new()),
        };

        let had_blocks = !tracker.blocks().is_empty();
        if motion.source != MotionSource::None && motion.magnitude_l1() >= 0.35 {
            total_scroll_x += motion.dx;
            total_scroll_y += motion.dy;
            // Abort stale in-flight NMT immediately ONLY on large page jumps (>35% viewport).
            if motion.dy.abs() > (height as f32) * 0.35
                || motion.dx.abs() > (width as f32) * 0.35
            {
                abort_epoch.fetch_add(1, Ordering::Release);
            }
        }

        let effective_dirty: &[RectF] =
            if cfg.visible_in_capture && now_ms < suppress_self_dirty_until_ms {
                &[]
            } else {
                &dirty_rects
            };
        let decision = tracker.on_frame(
            now_ms,
            motion,
            effective_dirty,
            ocr_busy.load(Ordering::Acquire),
        );

        // When Discord/OBS capture visibility (`WDA_NONE`) is enabled and blocks are already
        // painted on screen, briefly cloak the overlay from capture for ~1 frame right before
        // grabbing OCR pixels so DXGI reads 100% clean source text underneath (0% monitor flicker!).
        let need_ocr_cloak = cfg.visible_in_capture
            && !matches!(decision, ScanDecision::Skip)
            && !tracker.blocks().is_empty();
        if need_ocr_cloak {
            cloak_for_ocr.store(true, Ordering::Release);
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
            // Acquire 1 fresh DWM frame after `WDA_EXCLUDEFROMCAPTURE` took effect.
            let _ = duplicator.acquire_frame(35);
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

        match decision {
            ScanDecision::Skip => {}
            ScanDecision::ScanFull => {
                // Crop full scans tightly to user region or active foreground content area
                // (excluding Windows taskbar and browser top chrome) to cut wasted pixels & latency.
                let is_targeted = user_region.is_some();
                let target_roi = user_region
                    .and_then(|r| r.clamp_to_bounds(width as f32, height as f32))
                    .or(cached_content_rect)
                    .unwrap_or_else(|| RectF::new(0.0, 0.0, width as f32, height as f32));
                if let Some((w, h, payload)) = capture_payload(target_roi, is_targeted) {
                    let _ = job_tx.try_send(ScanJob {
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
                    });
                }
            }
            ScanDecision::ScanRoi(roi) => {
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
                    && let Some((w, h, payload)) = capture_payload(target_roi, true)
                {
                    let _ = job_tx.try_send(ScanJob {
                        roi: Some(target_roi),
                        scroll_x: total_scroll_x,
                        scroll_y: total_scroll_y,
                        abort_epoch: cur_epoch,
                        offset_x: target_roi.x.floor().max(0.0),
                        offset_y: target_roi.y.floor().max(0.0),
                        width: w,
                        height: h,
                        dpi_scale: monitor_dpi_scale,
                        is_targeted_roi: true,
                        payload,
                    });
                }
            }
        }

        if need_ocr_cloak {
            cloak_for_ocr.store(false, Ordering::Release);
            let (lock, cvar) = &*render_wake;
            let _g = lock.lock();
            cvar.notify_one();
            suppress_self_dirty_until_ms = now_ms.saturating_add(160);
        }

        let has_blocks_now = !tracker.blocks().is_empty();
        // Ghost-block fix: if the last visible block scrolled off-screen, always publish empty scene!
        let last_block_cleared = had_blocks && !has_blocks_now;
        let active_scroll_motion =
            motion.source != MotionSource::None && motion.magnitude_l1() >= 0.35;

        if received_new_scan || state_changed || last_block_cleared || generation == 0 {
            if cfg.visible_in_capture {
                suppress_self_dirty_until_ms = now_ms.saturating_add(160);
            }
            {
                let mut off = scroll_visual_offset.lock();
                off.0 = total_scroll_x;
                off.1 = total_scroll_y;
                off.2 = off.2.wrapping_add(1);
            }
            publish_scene(
                &scene_slot,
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
    baked_scroll_x: f32,
    baked_scroll_y: f32,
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
        baked_scroll_x,
        baked_scroll_y,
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
            match PaddleOnnxOcrBackend::load(
                &cfg.ocr_model_dir,
                &cfg.source_lang,
                false,
                cfg.nmt_intra_threads,
            ) {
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
            match MangaOcrBackend::load(&cfg.ocr_model_dir, false, cfg.nmt_intra_threads) {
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
            if !route.is_supported() || !route_ready {
                tracing::info!(
                    src = %cfg.source_lang,
                    dst = %cfg.target_lang,
                    supported = route.is_supported(),
                    ready = route_ready,
                    "offline INT8 pack not installed or pair outside registry; using UltraLite online fallback"
                );
                Arc::new(UltraLiteTranslator::new(&cfg.source_lang, &cfg.target_lang))
            } else {
                match MultiPairOfflineTranslator::load_for_pair(
                    &cfg.model_dir,
                    &cfg.source_lang,
                    &cfg.target_lang,
                    false,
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
    let mut last_scan_finished: Option<Instant> = None;
    let mut trimmed_after_scan = true;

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
                // Trim transient OCR/BGRA/decode working-set pages 3s after a scan while keeping
                // ONNX sessions hot; then unload sessions completely after `idle_unload_secs`.
                if !trimmed_after_scan
                    && last_scan_finished
                        .is_some_and(|t| t.elapsed() >= Duration::from_secs(3))
                {
                    trim_process_working_set();
                    trimmed_after_scan = true;
                }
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
        // Release full-screen BGRA / D3D11 surface immediately BEFORE NMT allocates decode tensors!
        drop(payload);
        let ocr_ms = ocr_t0.elapsed().as_millis() as u64;
        telemetry.last_ocr_ms.store(ocr_ms, Ordering::Relaxed);

        match ocr_res {
            Ok(lines) => {
                let host_hwnd = excluded_host_hwnd.load(Ordering::Acquire);
                let host_rect = host_window_local_rect(host_hwnd, cfg.monitor_index);
                let merged: Vec<_> = merge_lines_to_blocks_with_options(
                    &lines,
                    job_offset_x,
                    job_offset_y,
                    &cfg.source_lang,
                    &cfg.target_lang,
                    cfg.manga_mode,
                )
                .into_iter()
                .filter(|blk| {
                    // Only suppress OCR blocks actually visible on our host Control Center window
                    // (respecting Win32 Z-order so a foreground browser/game over a maximized
                    // Control Center is NEVER suppressed!).
                    !is_block_on_visible_host_window(host_hwnd, host_rect, cfg.monitor_index, blk.rect)
                })
                .collect();
                let sources: Vec<String> = merged.iter().map(|b| b.source_text.clone()).collect();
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
                    let publish_current = |resolved_slice: &[Option<String>], is_final_wave: bool| {
                        let now_ms = start_instant.elapsed().as_millis() as u64;
                        let blocks: Vec<TrackedBlock> = merged
                            .iter()
                            .enumerate()
                            .zip(resolved_slice.iter())
                            .filter_map(|((idx, blk), opt_tr)| {
                                let tr = opt_tr.as_deref()?.trim();
                                if tr.is_empty() || is_effectively_same_text(&blk.source_text, tr) {
                                    return None;
                                }
                                let (max_expand_w, max_expand_h) = precomputed_limits
                                    .get(idx)
                                    .copied()
                                    .unwrap_or((0.0, 0.0));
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
                        if let Some(first) = blocks.first() {
                            tracing::info!(
                                ocr_ms,
                                nmt_ms = telemetry.last_nmt_ms.load(Ordering::Relaxed),
                                blocks = blocks.len(),
                                is_final_wave,
                                x = first.rect.x,
                                y = first.rect.y,
                                src = %first.source_text,
                                tr = %first.translated_text,
                                "overlay blocks painted"
                            );
                        }
                        let _ = res_tx.try_send(ScanResult {
                            roi: job_roi,
                            scroll_x: job_scroll_x,
                            scroll_y: job_scroll_y,
                            abort_epoch: job_abort_epoch,
                            is_final_wave,
                            blocks,
                        });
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
                                4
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
                } else {
                    let _ = res_tx.try_send(ScanResult {
                        roi: job_roi,
                        scroll_x: job_scroll_x,
                        scroll_y: job_scroll_y,
                        abort_epoch: job_abort_epoch,
                        is_final_wave: true,
                        blocks: Vec::new(),
                    });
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

    let mut local = RectF::new((origin.x - mon.left) as f32, (origin.y - mon.top) as f32, cw, ch);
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
