use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicIsize, AtomicU64, Ordering};
use std::thread;
use std::time::{Duration, Instant};

use crossbeam_channel::{Receiver, Sender};
use parking_lot::{Condvar, Mutex, RwLock};

use super::context::{
    CLEAN_FRAME_MAJOR_CHANGE_THRESHOLD, CLEAN_FRAME_NOISE_THRESHOLD, CleanFrameSignature,
    ContextSwitchKind, ForegroundContextTracker, compute_dirty_coverage_fraction,
    foreground_content_viewport_rect, host_window_local_rect,
    is_ignorable_clean_frame_micro_change, is_transient_system_overlay_window,
    read_foreground_window_context, should_skip_scan_for_foreground,
};
use super::{ScanJob, ScanResult, apply_low_impact_thread_qos};
use crate::capture::dxgi::DxgiDuplicator;
use crate::capture::monitors::monitor_descriptor_for_index;
use crate::capture::gpu_flow::GpuFlowEngine;
use crate::capture::tracker::{ScanDecision, ScrollTracker};
use crate::capture::win_event::WinEventMotionMonitor;
use crate::config::AppConfig;
use crate::types::{
    MotionSource, MotionVector, OverlayScene, RectF, RgbaColor, TelemetryCounters, TrackedBlock,
};

#[allow(clippy::too_many_arguments)]
pub(super) fn capture_and_track_loop(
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
        // wave alive (Regression Guard #1). Transient system screenshot/snipping overlays
        // (`Ekran Alıntısı Aracı Katmanı`, `ScreenClippingHost`, Alt+Tab) preserve the active
        // overlay without wiping or triggering self-capture scans. A genuine base-title/tab or
        // window switch still aborts and clears stale blocks immediately.
        if last_context_check.is_none_or(|t| t.elapsed() >= Duration::from_millis(12)) {
            last_context_check = Some(Instant::now());
            let (fg_hwnd, fg_title, fg_class, fg_minimized) = read_foreground_window_context();
            if is_transient_system_overlay_window(&fg_title, &fg_class) {
                tracing::trace!(
                    fg_hwnd,
                    fg_title = %fg_title,
                    fg_class = %fg_class,
                    "transient system overlay foreground; preserving current overlay and skipping context switch"
                );
            } else {
                let previous_fg_hwnd = context_tracker.last_hwnd;
                let previous_fg_title = context_tracker.last_raw_title.clone();
                let switch_kind = context_tracker.check_context_switch_at(
                    fg_hwnd,
                    &fg_title,
                    fg_minimized,
                    now_ms,
                );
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
                    tracing::debug!(
                        "dynamic title counter changed on same page; preserving active NMT wave"
                    );
                }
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
        // 750 ms smooth-scroll flow window covers browser smooth-scroll deceleration
        // curves (~450-650 ms), touchpad inertia tails, AND active middle-click autoscroll (`⇕`)
        // so optical flow never cuts off during continuous reading-speed scrolling.
        let autoscroll_active = win_event_monitor.is_autoscroll_active();
        let user_scroll_active = is_scroll_reconciling;
        let active_scroll_motion = tracker.is_scrolling()
            || autoscroll_active
            || win_event_monitor.is_user_scrolling_recently(320);
        let user_hscroll_active = win_event_monitor.is_user_hscrolling_recently(320);
        let user_scroll_cloak_hold = win_event_monitor.is_user_scrolling_recently(1_500);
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
        let worker_or_queue_busy = ocr_busy.load(Ordering::Acquire) || !res_rx.is_empty();
        let mut decision = tracker.on_frame_with_scroll_activity(
            now_ms,
            motion,
            effective_dirty,
            worker_or_queue_busy,
            active_scroll_motion,
        );
        if dirty_after_quiet
            && !is_subtitle_mode
            && !still_settling_present
            && !worker_or_queue_busy
            && !tracker.is_scrolling()
            && !tracker.has_pending_rescan()
            && !tracker.is_in_slide_settle()
        {
            decision = ScanDecision::ScanFull;
        }
        if pending_context_pixel_check && !worker_or_queue_busy {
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
            tracing::debug!(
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
                    tracing::debug!(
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
                    let recent_scroll_context = is_scroll_reconciling
                        || tracker.is_scrolling()
                        || must_fill_gaps
                        || win_event_monitor.is_user_scrolling_recently(2_500)
                        || total_scroll_y.abs() >= 24.0
                        || total_scroll_x.abs() >= 24.0;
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
                    } else if !recent_scroll_context && (!localized || changed_fraction >= 0.45) {
                        abort_epoch.fetch_add(1, Ordering::Release);
                        active_job_scroll = None;
                        pending_full_clean_sig = None;
                        last_full_clean_sig = None;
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
                            "major static clean-frame change cleared stale blocks and forced full scan"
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
                        } else if is_scroll_reconciling || recent_scroll_context {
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
                let (captured_fg_hwnd, captured_fg_title, captured_fg_class, _) =
                    read_foreground_window_context();
                let host_hwnd_now = excluded_host_hwnd.load(Ordering::Acquire);
                let captured_host_rect = host_window_local_rect(host_hwnd_now, cfg.monitor_index);
                if should_skip_scan_for_foreground(
                    captured_fg_hwnd,
                    host_hwnd_now,
                    &captured_fg_title,
                    &captured_fg_class,
                ) {
                    tracing::debug!(
                        captured_fg_hwnd,
                        host_hwnd = host_hwnd_now,
                        fg_title = %captured_fg_title,
                        fg_class = %captured_fg_class,
                        "skipping ScanFull because host Control Center or system screenshot overlay is foreground"
                    );
                    tracker.discard_pending_dirty_changes(now_ms);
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
                    let (captured_fg_hwnd, captured_fg_title, captured_fg_class, _) =
                        read_foreground_window_context();
                    let host_hwnd_now = excluded_host_hwnd.load(Ordering::Acquire);
                    let captured_host_rect =
                        host_window_local_rect(host_hwnd_now, cfg.monitor_index);
                    if should_skip_scan_for_foreground(
                        captured_fg_hwnd,
                        host_hwnd_now,
                        &captured_fg_title,
                        &captured_fg_class,
                    ) {
                        tracing::debug!(
                            captured_fg_hwnd,
                            host_hwnd = host_hwnd_now,
                            fg_title = %captured_fg_title,
                            fg_class = %captured_fg_class,
                            "skipping ScanRoi because host Control Center or system screenshot overlay is foreground"
                        );
                        tracker.discard_pending_dirty_changes(now_ms);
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

        // Never force a full Direct2D redraw + scroll-offset rebake just because one top-edge
        // block crossed `y <= 0` during active scrolling: `dcomp_root_visual`'s static rectangle
        // clip already hides off-viewport blocks smoothly at < 0.05 ms with zero flicker!
        if received_new_scan
            || state_changed
            || last_block_cleared
            || (visibility_changed && !active_scroll_motion && !is_scroll_reconciling)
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
pub(super) fn should_trigger_manga_slide_transition(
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
pub(super) fn publish_scene_atomic(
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
    tracing::debug!(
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

