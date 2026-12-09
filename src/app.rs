use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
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

use crate::cache::TranslationCache;
use crate::capture::dxgi::DxgiDuplicator;
use crate::capture::gpu_flow::GpuFlowEngine;
use crate::capture::tracker::{ScanDecision, ScrollTracker};
use crate::capture::win_event::WinEventMotionMonitor;
use crate::config::{AppConfig, OcrEngineMode, TranslatorMode};
use crate::error::AppError;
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

pub struct OverlayControlSignals {
    pub running: Arc<AtomicBool>,
    pub enabled: Arc<AtomicBool>,
    pub paused: Arc<AtomicBool>,
    pub subtitle_mode: Arc<AtomicBool>,
    pub force_rescan: Arc<AtomicBool>,
    pub active_region: Arc<RwLock<Option<RectF>>>,
    pub telemetry: Arc<TelemetryCounters>,
    pub active_ocr_lang: Arc<RwLock<String>>,
    pub active_engine: Arc<RwLock<String>>,
    pub with_tray_icon: bool,
}

/// Runs the standalone CLI/tray 4-thread real-time screen translation overlay application.
pub fn run_overlay_app(cfg: AppConfig) -> Result<(), AppError> {
    let initial_region = cfg.capture_region.map(|r| r.to_rect_f());
    let initial_subtitle = cfg.subtitle_mode;
    let signals = OverlayControlSignals {
        running: Arc::new(AtomicBool::new(true)),
        enabled: Arc::new(AtomicBool::new(true)),
        paused: Arc::new(AtomicBool::new(false)),
        subtitle_mode: Arc::new(AtomicBool::new(initial_subtitle)),
        force_rescan: Arc::new(AtomicBool::new(false)),
        active_region: Arc::new(RwLock::new(initial_region)),
        telemetry: Arc::new(TelemetryCounters::default()),
        active_ocr_lang: Arc::new(RwLock::new(String::new())),
        active_engine: Arc::new(RwLock::new(String::new())),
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
    let force_rescan = signals.force_rescan;
    let active_region = signals.active_region;
    let telemetry = signals.telemetry;
    let active_ocr_lang = signals.active_ocr_lang;
    let active_engine = signals.active_engine;
    let scene_slot: Arc<RwLock<Arc<OverlayScene>>> =
        Arc::new(RwLock::new(Arc::new(OverlayScene::default())));
    // Instant sub-millisecond Condvar wakeup from capture thread to DirectComposition render thread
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
    )?;

    // -----------------------------------------------------------------------
    // 2. Conflict-Free Global Hotkeys (Ctrl+Alt+T/S/G/P/R/Q — avoids NVIDIA/AMD Alt+R clash)
    // -----------------------------------------------------------------------
    let hotkey_manager = GlobalHotKeyManager::new()
        .map_err(|e| AppError::Config(format!("failed to initialize global hotkeys: {e}")))?;

    let ctrl_alt = Some(Modifiers::CONTROL | Modifiers::ALT);
    let hk_toggle = HotKey::new(ctrl_alt, Code::KeyT);
    let hk_pause = HotKey::new(ctrl_alt, Code::KeyP);
    let hk_rescan = HotKey::new(ctrl_alt, Code::KeyR);
    let hk_region = HotKey::new(ctrl_alt, Code::KeyS);
    let hk_subtitle = HotKey::new(ctrl_alt, Code::KeyG);
    let hk_quit = HotKey::new(ctrl_alt, Code::KeyQ);

    for hk in [hk_toggle, hk_pause, hk_rescan, hk_region, hk_subtitle, hk_quit] {
        if let Err(e) = hotkey_manager.register(hk) {
            tracing::warn!(hotkey = ?hk, error = %e, "could not register global hotkey");
        }
    }

    // -----------------------------------------------------------------------
    // 3. Optional System Tray Icon & Menu (enabled in standalone CLI mode)
    // -----------------------------------------------------------------------
    let tray_bundle = if signals.with_tray_icon {
        Some(build_tray_icon(&cfg.source_lang, &cfg.target_lang, &cfg.ui_lang)?)
    } else {
        None
    };

    // -----------------------------------------------------------------------
    // 4. Bounded Channels between Capture/Tracker Thread and OCR+NMT Worker
    // -----------------------------------------------------------------------
    let (job_tx, job_rx): (Sender<ScanJob>, Receiver<ScanJob>) = bounded(1);
    let (res_tx, res_rx): (Sender<ScanResult>, Receiver<ScanResult>) = bounded(2);
    let ocr_busy = Arc::new(AtomicBool::new(false));

    // Spawn Thread 3: Async OCR + Translation Worker.
    let worker_handle = {
        let cfg_w = cfg.clone();
        let running_w = Arc::clone(&running);
        let ocr_busy_w = Arc::clone(&ocr_busy);
        let telemetry_w = Arc::clone(&telemetry);
        let active_ocr_w = Arc::clone(&active_ocr_lang);
        let active_eng_w = Arc::clone(&active_engine);
        thread::Builder::new()
            .name("velox-ocr-nmt".to_string())
            .spawn(move || {
                ocr_nmt_worker_loop(
                    cfg_w,
                    running_w,
                    ocr_busy_w,
                    telemetry_w,
                    active_ocr_w,
                    active_eng_w,
                    job_rx,
                    res_tx,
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
    let min_frame_interval = Duration::from_micros(1_000_000 / u64::from(cfg.target_fps.clamp(30, 240)));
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
                tracing::info!(
                    subtitle_mode = next,
                    "cinema & game subtitle mode toggled (Ctrl+Alt+G)"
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
                tracing::info!("quit hotkey pressed (Ctrl+Alt+Q)");
                running.store(false, Ordering::Release);
            }
        }

        // Drain system tray menu events (standalone mode).
        if let Some((_, ref menu_toggle_id, ref menu_pause_id, ref menu_rescan_id, ref menu_quit_id)) =
            tray_bundle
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

        // Event-driven dirty check: ONLY draw & Present() when coordinates/text changed
        // or a short fade-in animation is actively finishing -> 0.0% GPU usage when idle!
        let now = now_ms();
        let scene = Arc::clone(&scene_slot.read());
        let any_fading = scene.enabled
            && scene
                .blocks
                .iter()
                .any(|b| now.saturating_sub(b.created_at_ms) < cfg.fade_in_ms);

        if scene.generation != last_rendered_gen || any_fading {
            let since_last = last_present.elapsed();
            if since_last < min_frame_interval {
                let wait_rem = min_frame_interval - since_last;
                let (lock, cvar) = &*render_wake;
                let mut g = lock.lock();
                let _ = cvar.wait_for(&mut g, wait_rem);
            }
            if let Err(err) = renderer.render(&scene, now_ms()) {
                tracing::error!(error = %err, "DirectComposition render error");
            }
            last_present = Instant::now();
            last_rendered_gen = scene.generation;
            fps_frames += 1;
        } else {
            // Zero-CPU idle wait that wakes in < 0.05 ms on the very next 60/120/144 Hz scroll frame!
            let (lock, cvar) = &*render_wake;
            let mut g = lock.lock();
            if *g == last_rendered_gen {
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
                        let _ = flow.rebind_frame_texture(duplicator.frame_texture(), width, height);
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

                let gpu_motion = if need_gpu_flow
                    && let Some(ref mut flow) = gpu_flow
                {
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
    ocr_busy: Arc<AtomicBool>,
    telemetry: Arc<TelemetryCounters>,
    active_ocr_lang: Arc<RwLock<String>>,
    active_engine: Arc<RwLock<String>>,
    job_rx: Receiver<ScanJob>,
    res_tx: Sender<ScanResult>,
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
                        Ok(o) => Box::new(o),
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
                        Ok(o) => Box::new(o),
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
                Ok(o) => Box::new(o),
                Err(err) => {
                    tracing::error!(error = %err, "WinRT OCR initialization failed");
                    return;
                }
            }
        }
    };
    *active_ocr_lang.write() = ocr.language_tag().to_string();

    let use_offline = cfg.translator_mode == TranslatorMode::Offline
        && is_offline_pair_supported(&cfg.source_lang, &cfg.target_lang);

    let offline_translator: Option<Arc<MarianOnnxTranslator>> = if use_offline {
        match MarianOnnxTranslator::load(
            &cfg.model_dir,
            cfg.auto_download_model,
            cfg.nmt_intra_threads,
            cfg.max_decode_tokens,
        ) {
            Ok(t) => Some(Arc::new(t)),
            Err(err) => {
                tracing::error!(error = %err, "ONNX offline translator init failed; falling back to Ultra-Lite mode");
                None
            }
        }
    } else {
        None
    };

    let active_backend: Arc<dyn Translator> = if let Some(ref local) = offline_translator {
        Arc::clone(local) as Arc<dyn Translator>
    } else if cfg.translator_mode == TranslatorMode::Byok {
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
                tracing::warn!(error = %err, "BYOK translator unavailable; falling back to Ultra-Lite");
                Arc::new(UltraLiteTranslator::new(&cfg.source_lang, &cfg.target_lang))
            }
        }
    } else {
        Arc::new(UltraLiteTranslator::new(&cfg.source_lang, &cfg.target_lang))
    };
    *active_engine.write() = active_backend.model_name().to_string();

    let cache = Arc::new(TranslationCache::new(cfg.cache_capacity));
    let translator = CachedTranslator::new(active_backend, cache, Arc::clone(&telemetry));
    let idle_unload = Duration::from_secs(cfg.idle_unload_secs);

    tracing::info!(
        ocr_lang = ocr.language_tag(),
        mode = ?cfg.translator_mode,
        idle_unload_secs = cfg.idle_unload_secs,
        "OCR + Low-RAM translation worker ready"
    );

    while running.load(Ordering::Acquire) {
        let job = match job_rx.recv_timeout(Duration::from_millis(250)) {
            Ok(j) => j,
            Err(crossbeam_channel::RecvTimeoutError::Timeout) => {
                // Reclaim ONNX RAM completely while user reads or scrolls cached text!
                if let Some(ref local) = offline_translator {
                    local.maybe_unload_if_idle(idle_unload);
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
                let merged = merge_lines_to_blocks_with_options(
                    &lines,
                    job.offset_x,
                    job.offset_y,
                    &cfg.source_lang,
                    &cfg.target_lang,
                    cfg.manga_mode,
                );
                let sources: Vec<String> = merged.iter().map(|b| b.source_text.clone()).collect();

                if !sources.is_empty() {
                    match translator.translate_batch_cached(&sources) {
                        Ok(translated) => {
                            let now_ms = start_instant.elapsed().as_millis() as u64;
                            let blocks: Vec<TrackedBlock> = merged
                                .into_iter()
                                .zip(translated)
                                .filter(|(_, tr)| !tr.trim().is_empty())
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
            "Toggle Overlay (Ctrl+Alt+T)"
        } else {
            "Aç / Kapat (Ctrl+Alt+T)"
        },
        true,
        None,
    );
    let item_pause = MenuItem::new(
        if is_en {
            "Pause / Resume (Ctrl+Alt+P)"
        } else {
            "Duraklat / Devam Et (Ctrl+Alt+P)"
        },
        true,
        None,
    );
    let item_rescan = MenuItem::new(
        if is_en {
            "Force Rescan (Ctrl+Alt+R)"
        } else {
            "Ekranı Yeniden Tara (Ctrl+Alt+R)"
        },
        true,
        None,
    );
    let item_quit = MenuItem::new(
        if is_en {
            "Quit (Ctrl+Alt+Q)"
        } else {
            "Çıkış (Ctrl+Alt+Q)"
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
