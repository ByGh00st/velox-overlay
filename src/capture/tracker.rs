use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};

use crate::types::{MotionSource, MotionVector, RectF, RgbaColor, TrackedBlock};

static NEXT_BLOCK_ID: AtomicU64 = AtomicU64::new(1);

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum ScanDecision {
    /// Active scroll or no meaningful change — keep shifting blocks only.
    Skip,
    /// Frame has settled after motion or localized dirty cluster — scan this ROI.
    ScanRoi(RectF),
    /// First scan, large jump, or post-scroll full-viewport verification.
    ScanFull,
}

/// Spatially clusters DXGI dirty rectangles within `merge_gap_px` so distant micro-updates
/// (e.g. a blinking text cursor at top-left + taskbar clock at bottom-right) never merge into
/// one giant full-screen union box.
pub fn cluster_dirty_rects(
    existing: &mut Vec<RectF>,
    incoming: &[RectF],
    merge_gap_px: f32,
    max_clusters: usize,
) {
    for &r in incoming {
        if !r.is_valid() {
            continue;
        }
        // Ignore tiny 1-8px blinking carets / sub-glyph noise that carry no readable text.
        if r.width < 10.0 && r.height < 10.0 {
            continue;
        }
        let expanded = r.expanded(merge_gap_px, merge_gap_px);
        let mut merged_idx: Option<usize> = None;
        for (i, cluster) in existing.iter_mut().enumerate() {
            if cluster.intersection(expanded).is_some() {
                *cluster = cluster.union(r);
                merged_idx = Some(i);
                break;
            }
        }
        if let Some(mut idx) = merged_idx {
            // Transitive merge if growing cluster now touches another cluster.
            let mut changed = true;
            while changed && idx < existing.len() {
                changed = false;
                let probe = existing[idx].expanded(merge_gap_px, merge_gap_px);
                let mut merge_other = None;
                for (j, other) in existing.iter().enumerate() {
                    if j != idx && other.intersection(probe).is_some() {
                        merge_other = Some(j);
                        break;
                    }
                }
                if let Some(j) = merge_other {
                    let other = existing.remove(j);
                    let target = if j < idx { idx - 1 } else { idx };
                    existing[target] = existing[target].union(other);
                    idx = target;
                    changed = true;
                }
            }
        } else if existing.len() < max_clusters {
            existing.push(r);
        } else if let Some(last) = existing.last_mut() {
            *last = last.union(r);
        }
    }
}

/// Coordinates motion integration, velocity gating, spatial dirty-region clustering,
/// zero-waste static idle gating, and flicker-free reconciliation.
pub struct ScrollTracker {
    screen_w: f32,
    screen_h: f32,
    viewport_rect: RectF,
    client_viewport_area: f32,
    velocity_threshold_px: f32,
    settle_delay_ms: u64,
    idle_rescan_ms: u64,
    block_ttl_ms: u64,
    subtitle_mode: bool,

    is_scrolling: bool,
    pending_rescan_after_motion: bool,
    pending_dirty_rescan: bool,
    unverified_shift_accum: f32,
    scroll_since_last_scan: f32,
    cumulative_scroll_since_full_snap: f32,
    had_dead_reckon_or_low_conf: bool,
    viewport_has_unscanned_gaps: bool,
    unscanned_scroll_x: f32,
    unscanned_scroll_y: f32,
    slide_settle_frames: Option<u8>,
    slide_started_ms: u64,
    deferred_bottom_frontier: Option<RectF>,
    deferred_top_frontier: Option<RectF>,
    last_scan_was_post_scroll: bool,
    has_unverified_changes: bool,
    last_motion_ms: u64,
    last_scan_ms: u64,
    last_full_scan_ms: u64,
    pending_dirty_clusters: Vec<RectF>,
    interaction_exclusions: Vec<RectF>,
    /// 2D virtual document-camera position; tracked block screen coordinates are projected from
    /// `(doc_x - camera_x, doc_y - camera_y)`, retaining nearby offscreen content on both axes.
    camera_x: f32,
    camera_y: f32,
    doc_x_by_id: HashMap<u64, f32>,
    doc_y_by_id: HashMap<u64, f32>,

    blocks: Vec<TrackedBlock>,
}

impl ScrollTracker {
    /// Creates a document-space scroll and scan-scheduling state machine for a `(screen_w, screen_h)` monitor.
    pub fn new(
        screen_w: u32,
        screen_h: u32,
        velocity_threshold_px: f32,
        settle_delay_ms: u64,
        idle_rescan_ms: u64,
        block_ttl_ms: u64,
    ) -> Self {
        Self {
            screen_w: screen_w as f32,
            screen_h: screen_h as f32,
            viewport_rect: RectF::new(0.0, 0.0, screen_w as f32, screen_h as f32),
            client_viewport_area: ((screen_w as f32) * (screen_h as f32)).max(1.0),
            velocity_threshold_px,
            settle_delay_ms,
            idle_rescan_ms,
            block_ttl_ms,
            subtitle_mode: false,
            is_scrolling: false,
            pending_rescan_after_motion: true,
            pending_dirty_rescan: false,
            unverified_shift_accum: 0.0,
            scroll_since_last_scan: 0.0,
            cumulative_scroll_since_full_snap: 0.0,
            had_dead_reckon_or_low_conf: false,
            viewport_has_unscanned_gaps: false,
            unscanned_scroll_x: 0.0,
            unscanned_scroll_y: 0.0,
            slide_settle_frames: None,
            slide_started_ms: 0,
            deferred_bottom_frontier: None,
            deferred_top_frontier: None,
            last_scan_was_post_scroll: false,
            has_unverified_changes: true,
            last_motion_ms: 0,
            last_scan_ms: 0,
            last_full_scan_ms: 0,
            pending_dirty_clusters: Vec::with_capacity(8),
            interaction_exclusions: Vec::with_capacity(2),
            camera_x: 0.0,
            camera_y: 0.0,
            doc_x_by_id: HashMap::with_capacity(256),
            doc_y_by_id: HashMap::with_capacity(256),
            blocks: Vec::new(),
        }
    }

    /// Resets tracked blocks and viewport bounds after a display resolution or monitor switch.
    pub fn resize(&mut self, screen_w: u32, screen_h: u32) {
        self.screen_w = screen_w as f32;
        self.screen_h = screen_h as f32;
        self.viewport_rect = RectF::new(0.0, 0.0, self.screen_w, self.screen_h);
        self.client_viewport_area = (self.screen_w * self.screen_h).max(1.0);
        self.blocks.clear();
        self.doc_x_by_id.clear();
        self.doc_y_by_id.clear();
        self.camera_x = 0.0;
        self.camera_y = 0.0;
        self.pending_rescan_after_motion = true;
        self.pending_dirty_rescan = false;
        self.unverified_shift_accum = 0.0;
        self.scroll_since_last_scan = 0.0;
        self.cumulative_scroll_since_full_snap = 0.0;
        self.had_dead_reckon_or_low_conf = false;
        self.viewport_has_unscanned_gaps = false;
        self.unscanned_scroll_x = 0.0;
        self.unscanned_scroll_y = 0.0;
        self.slide_settle_frames = None;
        self.deferred_bottom_frontier = None;
        self.deferred_top_frontier = None;
        self.has_unverified_changes = true;
    }

    /// Updates the active foreground window's client viewport area (in physical px²) so
    /// page-turn & dirty-coverage heuristics remain identical across 16:9, 21:9 ultrawide,
    /// 4K, and windowed readers.
    pub fn set_client_viewport_area(&mut self, area: f32) {
        let max_area = (self.screen_w * self.screen_h).max(1.0);
        self.client_viewport_area = area.clamp(16_384.0, max_area);
    }

    /// Updates the active content/region bounds so scroll-strip `ScanRoi` boxes always anchor
    /// inside the visible browser/user region instead of monitor chrome or taskbar edges.
    pub fn set_viewport_rect(&mut self, rect: Option<RectF>) {
        let full = RectF::new(0.0, 0.0, self.screen_w, self.screen_h);
        self.viewport_rect = rect
            .and_then(|r| r.clamp_to_bounds(self.screen_w, self.screen_h))
            .filter(|r| r.width >= 64.0 && r.height >= 64.0)
            .unwrap_or(full);
    }

    /// Marks the entire viewport dirty and resets scan timers so the next idle frame runs `ScanFull`.
    pub fn force_full_rescan(&mut self) {
        self.pending_rescan_after_motion = true;
        self.pending_dirty_rescan = false;
        self.slide_settle_frames = None;
        self.slide_started_ms = 0;
        self.has_unverified_changes = true;
        self.viewport_has_unscanned_gaps = true;
        self.pending_dirty_clusters.clear();
        self.last_scan_ms = 0;
        self.last_full_scan_ms = 0;
    }

    /// Restores pending scan state when a dispatched `ScanFull`/`ScanRoi` had to be dropped
    /// (e.g. unverified cloak frame or full worker channel) so the overlay never stays blank.
    pub fn on_scan_dropped(&mut self) {
        self.has_unverified_changes = true;
        self.viewport_has_unscanned_gaps = true;
        self.last_full_scan_ms = 0;
    }

    /// Returns `true` while waiting for a manga slide/swipe transition to settle before OCR.
    #[inline]
    pub fn is_in_slide_settle(&self) -> bool {
        self.slide_settle_frames.is_some()
    }

    /// Drops dirty rectangles proven to be overlay-only by a clean underlying-frame comparison.
    /// Existing translations and the last completed scan remain intact.
    pub fn discard_pending_dirty_changes(&mut self, now_ms: u64) {
        self.pending_dirty_clusters.clear();
        self.pending_dirty_rescan = false;
        self.pending_rescan_after_motion = false;
        self.is_scrolling = false;
        self.unverified_shift_accum = 0.0;
        self.scroll_since_last_scan = 0.0;
        self.cumulative_scroll_since_full_snap = 0.0;
        self.had_dead_reckon_or_low_conf = false;
        self.unscanned_scroll_x = 0.0;
        self.unscanned_scroll_y = 0.0;
        self.slide_settle_frames = None;
        self.deferred_bottom_frontier = None;
        self.deferred_top_frontier = None;
        self.last_scan_was_post_scroll = false;
        self.has_unverified_changes = false;
        self.last_scan_ms = now_ms;
        self.last_full_scan_ms = now_ms;
        self.last_motion_ms = now_ms;
    }

    /// Clears all tracked overlay blocks, document-space coordinates, and pending scroll state.
    pub fn clear_blocks(&mut self) {
        self.blocks.clear();
        self.doc_x_by_id.clear();
        self.doc_y_by_id.clear();
        self.camera_x = 0.0;
        self.camera_y = 0.0;
        self.is_scrolling = false;
        self.pending_rescan_after_motion = false;
        self.pending_dirty_rescan = false;
        self.unverified_shift_accum = 0.0;
        self.scroll_since_last_scan = 0.0;
        self.cumulative_scroll_since_full_snap = 0.0;
        self.had_dead_reckon_or_low_conf = false;
        self.viewport_has_unscanned_gaps = false;
        self.unscanned_scroll_x = 0.0;
        self.unscanned_scroll_y = 0.0;
        self.slide_settle_frames = None;
        self.slide_started_ms = 0;
        self.deferred_bottom_frontier = None;
        self.deferred_top_frontier = None;
        self.last_scan_was_post_scroll = false;
        self.pending_dirty_clusters.clear();
        self.last_scan_ms = 0;
        self.last_full_scan_ms = 0;
        self.has_unverified_changes = true;
    }

    /// Switches between normal viewport tracking and 200 ms lower-band Cinema/Game Subtitle Mode.
    pub fn set_subtitle_mode(&mut self, enabled: bool) {
        if self.subtitle_mode != enabled {
            self.subtitle_mode = enabled;
            self.blocks.clear();
            self.doc_x_by_id.clear();
            self.doc_y_by_id.clear();
            self.camera_x = 0.0;
            self.camera_y = 0.0;
            self.is_scrolling = false;
            self.pending_rescan_after_motion = false;
            self.pending_dirty_rescan = false;
            self.unverified_shift_accum = 0.0;
            self.scroll_since_last_scan = 0.0;
            self.cumulative_scroll_since_full_snap = 0.0;
            self.had_dead_reckon_or_low_conf = false;
            self.viewport_has_unscanned_gaps = false;
            self.unscanned_scroll_x = 0.0;
            self.unscanned_scroll_y = 0.0;
            self.slide_settle_frames = None;
            self.slide_started_ms = 0;
            self.deferred_bottom_frontier = None;
            self.deferred_top_frontier = None;
            self.last_scan_was_post_scroll = false;
            self.has_unverified_changes = true;
            self.pending_dirty_clusters.clear();
            self.last_scan_ms = 0;
            self.last_full_scan_ms = 0;
        }
    }

    /// Flags optical-flow uncertainty (low confidence or blank-gutter dead-reckoning) so the next
    /// settled frame executes a single L1-cache `ScanFull` re-snap (Regression Guard #2).
    pub fn note_flow_uncertainty(&mut self) {
        self.had_dead_reckon_or_low_conf = true;
        self.viewport_has_unscanned_gaps = true;
    }

    /// Returns `true` when scrolling occurred while OCR was busy, fast scroll skipped past a
    /// middle band, or an incoming edge clipped a bubble/paragraph so a settled `ScanFull` is
    /// required to cover every visible region on screen.
    #[inline]
    pub fn has_unscanned_gaps(&self) -> bool {
        self.viewport_has_unscanned_gaps
    }

    /// Explicitly marks the viewport as containing unscanned regions until a `ScanFull` completes.
    #[inline]
    pub fn mark_unscanned_gaps(&mut self) {
        self.viewport_has_unscanned_gaps = true;
    }

    /// Clears stale blocks immediately on a slide/swipe manga page transition and waits for 2
    /// consecutive stable frames (~50-70 ms) before triggering `ScanFull`.
    pub fn trigger_slide_transition(&mut self, now_ms: u64) {
        self.clear_blocks();
        self.slide_settle_frames = Some(0);
        self.slide_started_ms = now_ms;
        self.last_motion_ms = now_ms;
        self.has_unverified_changes = true;
    }

    /// Computes the default lower-third capture band (`y = 68%..98%`) used in Subtitle Mode.
    pub fn default_subtitle_band(screen_w: f32, screen_h: f32) -> RectF {
        RectF::new(
            (screen_w * 0.06).floor(),
            (screen_h * 0.68).floor(),
            (screen_w * 0.88).ceil().max(64.0),
            (screen_h * 0.30).ceil().max(48.0),
        )
    }

    /// Returns `true` while active scrolling motion is in progress.
    pub fn is_scrolling(&self) -> bool {
        self.is_scrolling
    }

    /// Returns `true` when a post-scroll settle scan is queued.
    pub fn has_pending_rescan(&self) -> bool {
        self.pending_rescan_after_motion
    }

    /// Marks that a real user scroll input caused a desktop update (even if the very first
    /// cloak-transition frame was absorbed for reference sync), ensuring post-scroll re-snap runs.
    pub fn mark_external_scroll_activity(&mut self, now_ms: u64) {
        self.has_unverified_changes = true;
        self.pending_rescan_after_motion = true;
        self.viewport_has_unscanned_gaps = true;
        self.last_motion_ms = now_ms;
    }

    /// Remembers an OCR result deliberately skipped because it was clipped by the moving
    /// viewport edge. Coordinates are converted to document space so later motion can bring the
    /// complete bubble or paragraph back into a rescan ROI.
    pub fn note_clipped_scroll_block(&mut self, rect_at_capture: RectF, comp_dy: f32) {
        if !rect_at_capture.is_valid() || !comp_dy.is_finite() || comp_dy.abs() < 0.5 {
            return;
        }
        self.viewport_has_unscanned_gaps = true;
        let document_rect = rect_at_capture.translated(0.0, comp_dy + self.camera_y);
        let frontier = if comp_dy < 0.0 {
            &mut self.deferred_bottom_frontier
        } else {
            &mut self.deferred_top_frontier
        };
        *frontier = Some(frontier.map_or(document_rect, |previous| previous.union(document_rect)));
    }

    /// Expands a scroll-edge `ScanRoi` by `96 px` overlap and includes any previously clipped frontier blocks.
    pub fn expand_scroll_scan_roi(&mut self, roi: RectF, content_moves_up: bool) -> RectF {
        const SCROLL_OVERLAP_PX: f32 = 96.0;
        let vp = self.viewport_rect;
        let overlap_top = if content_moves_up {
            SCROLL_OVERLAP_PX
        } else {
            0.0
        };
        let overlap_bottom = if content_moves_up {
            0.0
        } else {
            SCROLL_OVERLAP_PX
        };
        let mut top = (roi.y - overlap_top).max(vp.y);
        let mut bottom = (roi.bottom() + overlap_bottom).min(vp.bottom());
        let frontier_slot = if content_moves_up {
            &mut self.deferred_bottom_frontier
        } else {
            &mut self.deferred_top_frontier
        };
        if let Some(document_rect) = *frontier_slot {
            let screen_rect = document_rect.translated(0.0, -self.camera_y);
            if screen_rect.bottom() > vp.y && screen_rect.y < vp.bottom() {
                top = top.min((screen_rect.y - SCROLL_OVERLAP_PX).max(vp.y));
                bottom = bottom.max((screen_rect.bottom() + SCROLL_OVERLAP_PX).min(vp.bottom()));
                *frontier_slot = None;
            }
        }
        RectF::new(vp.x, top, vp.width.max(1.0), (bottom - top).max(1.0))
    }

    /// Returns an immutable slice of all currently tracked overlay blocks (including offscreen ring buffer).
    pub fn blocks(&self) -> &[TrackedBlock] {
        &self.blocks
    }

    /// Returns the timestamp (`ms`) of the most recent observed scroll motion.
    #[inline]
    pub fn last_motion_ms(&self) -> u64 {
        self.last_motion_ms
    }

    /// Updates event-driven editable/selection suppression areas. Existing blocks remain cached
    /// so clearing the exclusion restores them without OCR or translation work.
    pub fn set_interaction_exclusions(&mut self, rects: &[RectF]) -> bool {
        if self.interaction_exclusions == rects {
            return false;
        }
        self.interaction_exclusions.clear();
        self.interaction_exclusions.extend_from_slice(rects);
        true
    }

    /// Produces the scene-visible subset while preserving the cached source blocks for restoration.
    pub fn visible_blocks_snapshot(&self) -> Vec<TrackedBlock> {
        self.blocks
            .iter()
            .filter(|block| {
                block.rect.bottom() > 0.0
                    && block.rect.y < self.screen_h
                    && block.rect.right() > 0.0
                    && block.rect.x < self.screen_w
                    && !self
                        .interaction_exclusions
                        .iter()
                        .any(|rect| rect.intersection(block.rect).is_some())
            })
            .cloned()
            .collect()
    }

    /// Compares the current viewport block identities without cloning OCR text or allocating.
    /// Used on scroll frames to redraw only when a cached block enters/leaves the viewport.
    pub fn visible_block_ids_match(&self, ids: &[u64]) -> bool {
        let mut visible = self.blocks.iter().filter(|block| {
            block.rect.bottom() > 0.0
                && block.rect.y < self.screen_h
                && block.rect.right() > 0.0
                && block.rect.x < self.screen_w
                && !self
                    .interaction_exclusions
                    .iter()
                    .any(|rect| rect.intersection(block.rect).is_some())
        });
        ids.iter()
            .all(|id| visible.next().is_some_and(|block| block.id == *id))
            && visible.next().is_none()
    }

    /// Returns a mutable slice of all tracked blocks for in-place color or style updates.
    pub fn blocks_mut(&mut self) -> &mut [TrackedBlock] {
        &mut self.blocks
    }

    /// Returns the cumulative vertical camera offset in document space.
    pub fn camera_y(&self) -> f32 {
        self.camera_y
    }

    /// Returns the cumulative horizontal camera offset in document space.
    pub fn camera_x(&self) -> f32 {
        self.camera_x
    }

    fn sync_doc_y_index(&mut self) {
        self.doc_x_by_id
            .retain(|id, _| self.blocks.iter().any(|block| block.id == *id));
        self.doc_y_by_id
            .retain(|id, _| self.blocks.iter().any(|block| block.id == *id));
        for block in &self.blocks {
            // Always overwrite with the authoritative reconciled screen position so post-scroll
            // snaps never revert back to stale pre-snap drifted coordinates on the next scroll.
            self.doc_x_by_id
                .insert(block.id, block.rect.x + self.camera_x);
            self.doc_y_by_id
                .insert(block.id, block.rect.y + self.camera_y);
        }
    }

    /// Applies per-frame motion (`DwmMoveRect`, `GpuOpticalFlow`, or `WinEventHook`) and
    /// decides whether the OCR worker should be triggered now.
    pub fn on_frame(
        &mut self,
        now_ms: u64,
        motion: MotionVector,
        dirty_rects: &[RectF],
        ocr_busy: bool,
    ) -> ScanDecision {
        self.on_frame_with_scroll_activity(now_ms, motion, dirty_rects, ocr_busy, false)
    }

    /// Advances the scroll/dirty-rect state machine with explicit user scroll-activity state and returns the next [`ScanDecision`].
    pub fn on_frame_with_scroll_activity(
        &mut self,
        now_ms: u64,
        motion: MotionVector,
        dirty_rects: &[RectF],
        ocr_busy: bool,
        active_scroll: bool,
    ) -> ScanDecision {
        if self.subtitle_mode {
            let subtitle_ttl = self.block_ttl_ms.min(4_500);
            if !ocr_busy {
                self.blocks
                    .retain(|b| now_ms.saturating_sub(b.last_seen_ms) <= subtitle_ttl);
            }

            if ocr_busy {
                return ScanDecision::Skip;
            }
            const SUBTITLE_POLL_MS: u64 = 200;
            if self.last_scan_ms == 0
                || now_ms.saturating_sub(self.last_scan_ms) >= SUBTITLE_POLL_MS
            {
                self.last_scan_ms = now_ms;
                return ScanDecision::ScanRoi(Self::default_subtitle_band(
                    self.screen_w,
                    self.screen_h,
                ));
            }
            return ScanDecision::Skip;
        }

        // Slide / Swipe animation guard: wait for 2 consecutive quiet frames before OCR,
        // ignoring tiny caret/spinner noise and capping settle at 350 ms so the screen can never
        // stay permanently blank under repeating dirty rects.
        if let Some(stable_count) = self.slide_settle_frames {
            let mag_now = motion.magnitude_l1();
            let meaningful_dirty_area: f32 = dirty_rects
                .iter()
                .filter(|r| r.is_valid() && (r.width >= 10.0 || r.height >= 10.0))
                .map(|r| r.area())
                .sum();
            let meaningful_dirty =
                (meaningful_dirty_area / self.client_viewport_area.max(1.0)) >= 0.02;
            let timed_out = now_ms.saturating_sub(self.slide_started_ms) >= 350;
            if !timed_out && (mag_now >= 0.5 || meaningful_dirty) {
                self.slide_settle_frames = Some(0);
                self.last_motion_ms = now_ms;
                return ScanDecision::Skip;
            }
            let next_stable = stable_count.saturating_add(1);
            if (next_stable >= 2 || timed_out) && !ocr_busy {
                self.slide_settle_frames = None;
                self.slide_started_ms = 0;
                self.last_scan_ms = now_ms;
                self.last_full_scan_ms = now_ms;
                self.cumulative_scroll_since_full_snap = 0.0;
                self.had_dead_reckon_or_low_conf = false;
                self.viewport_has_unscanned_gaps = true;
                self.has_unverified_changes = true;
                self.pending_dirty_clusters.clear();
                return ScanDecision::ScanFull;
            }
            self.slide_settle_frames = Some(next_stable);
            return ScanDecision::Skip;
        }

        // Shift tracked blocks immediately on motion for 60-240Hz visual lock.
        let mag = motion.magnitude_l1();
        let prev_motion_ms = self.last_motion_ms;
        let motion_floor = if active_scroll { 0.01 } else { 0.35 };
        if motion.source != MotionSource::None
            && mag >= motion_floor
            && motion.dx.is_finite()
            && motion.dy.is_finite()
        {
            self.shift_blocks(motion.dx, motion.dy);
            self.has_unverified_changes = true;
            self.unverified_shift_accum += mag;
            self.scroll_since_last_scan += mag;
            self.unscanned_scroll_x += motion.dx;
            self.unscanned_scroll_y += motion.dy;
            self.last_motion_ms = now_ms;
            if (ocr_busy && mag >= 0.5) || self.scroll_since_last_scan > 320.0 {
                self.viewport_has_unscanned_gaps = true;
            }
            if self.unverified_shift_accum >= 2.0 {
                self.pending_rescan_after_motion = true;
            }
        }

        // Time-normalized Velocity Gate: scales per-frame threshold cleanly from 60 Hz (16.67ms)
        // up to 120/144/200/240 Hz (4-8ms) so high-refresh displays classify smooth scrolls
        // accurately, and also engages scrolling during sustained steady slow downward scrolls
        // (`unverified_shift_accum >= 6.0` across consecutive frames, e.g. autoscroll on manga).
        let dt_ms = if prev_motion_ms == 0 {
            16u64
        } else {
            now_ms.saturating_sub(prev_motion_ms).clamp(4, 33)
        };
        let eff_velocity_threshold = (self.velocity_threshold_px * (dt_ms as f32 / 16.67))
            .clamp(0.6, self.velocity_threshold_px);
        let sustained_steady_scroll = motion.source != MotionSource::None
            && mag >= 0.35
            && prev_motion_ms > 0
            && now_ms.saturating_sub(prev_motion_ms) <= 60
            && self.unverified_shift_accum >= 6.0;
        if (active_scroll && mag >= 0.01)
            || mag >= eff_velocity_threshold
            || sustained_steady_scroll
        {
            self.is_scrolling = true;
            self.pending_rescan_after_motion = true;
            self.last_motion_ms = now_ms;
            self.pending_dirty_clusters.clear();
            // A huge jump exposes a fundamentally different page region; skip edge-strip
            // accumulation and request one full scan. Ordinary scroll stays strip-only.
            if !ocr_busy && (motion.dy.abs() >= self.screen_h * 0.70 || motion.dx.abs() >= self.screen_w * 0.70) {
                self.scroll_since_last_scan = 0.0;
                self.unscanned_scroll_x = 0.0;
                self.unscanned_scroll_y = 0.0;
                self.cumulative_scroll_since_full_snap = 0.0;
                self.had_dead_reckon_or_low_conf = false;
                self.last_scan_ms = now_ms;
                self.last_full_scan_ms = now_ms;
                return ScanDecision::ScanFull;
            }
            if !ocr_busy
                && self.scroll_since_last_scan >= 120.0
                && now_ms.saturating_sub(self.last_scan_ms) >= 180
            {
                let strip = (self.scroll_since_last_scan + 64.0).clamp(120.0, 320.0);
                self.scroll_since_last_scan = 0.0;
                self.unscanned_scroll_x = 0.0;
                self.unscanned_scroll_y = 0.0;
                self.last_scan_ms = now_ms;
                self.last_scan_was_post_scroll = false;
                let vp = self.viewport_rect;
                let roi = if motion.dy.abs() >= motion.dx.abs() {
                    let h = strip.min(vp.height);
                    let y = if motion.dy < 0.0 {
                        (vp.bottom() - h).max(vp.y)
                    } else {
                        vp.y
                    };
                    RectF::new(vp.x, y, vp.width, h)
                } else {
                    let w = strip.min(vp.width);
                    let x = if motion.dx < 0.0 {
                        (vp.right() - w).max(vp.x)
                    } else {
                        vp.x
                    };
                    RectF::new(x, vp.y, w, vp.height)
                };
                if motion.dy.abs() >= motion.dx.abs() {
                    return ScanDecision::ScanRoi(self.expand_scroll_scan_roi(roi, motion.dy < 0.0));
                }
                return ScanDecision::ScanRoi(roi);
            }
            return ScanDecision::Skip;
        }

        // Cluster dirty rects spatially when not actively scrolling or awaiting post-scroll settle.
        // Resolution- and ultrawide-independent: evaluates coverage against the active foreground
        // client area AND existing translated blocks. When `ocr_busy == true`, NEVER drop a
        // meaningful content change (>= 12% of client area OR >= 50% of existing blocks covered):
        // record it as `pending_dirty_rescan` so it triggers immediately once OCR frees up!
        if !self.is_scrolling && !self.pending_rescan_after_motion && !dirty_rects.is_empty() {
            let client_area = self.client_viewport_area.max(1.0);
            let dirty_area: f32 = dirty_rects.iter().map(|r| r.area()).sum();
            let dirty_client_frac = dirty_area / client_area;
            let covered_blocks_frac = if self.blocks.is_empty() {
                0.0
            } else {
                let hits = self
                    .blocks
                    .iter()
                    .filter(|b| dirty_rects.iter().any(|d| d.intersection(b.rect).is_some()))
                    .count();
                hits as f32 / self.blocks.len() as f32
            };
            let meaningful_while_busy =
                ocr_busy && (dirty_client_frac >= 0.12 || covered_blocks_frac >= 0.50);
            if !ocr_busy || meaningful_while_busy {
                let prev_clusters = self.pending_dirty_clusters.len();
                cluster_dirty_rects(&mut self.pending_dirty_clusters, dirty_rects, 48.0, 12);
                if self.pending_dirty_clusters.len() != prev_clusters
                    || !self.pending_dirty_clusters.is_empty()
                {
                    self.has_unverified_changes = true;
                    if meaningful_while_busy {
                        self.pending_dirty_rescan = true;
                    }
                }
            }
        }

        if ocr_busy {
            return ScanDecision::Skip;
        }

        // First scan immediately on startup.
        if self.last_scan_ms == 0 {
            self.last_scan_ms = now_ms;
            self.last_full_scan_ms = now_ms;
            self.pending_rescan_after_motion = false;
            self.unverified_shift_accum = 0.0;
            self.last_scan_was_post_scroll = true;
            self.has_unverified_changes = false;
            self.pending_dirty_clusters.clear();
            return ScanDecision::ScanFull;
        }

        // Post-scroll settle (Regression Guard #2): keep fast edge-strip `ScanRoi` for normal
        // clean scrolls, and only trigger a full L1-cache `ScanFull` re-snap when cumulative scroll
        // reached `>= 500 px` OR optical flow reported uncertainty/dead-reckoning.
        if self.pending_rescan_after_motion {
            if now_ms.saturating_sub(self.last_motion_ms) < self.settle_delay_ms {
                return ScanDecision::Skip;
            }
            self.is_scrolling = false;
            self.pending_rescan_after_motion = false;
            self.unverified_shift_accum = 0.0;
            let delta_x = std::mem::take(&mut self.unscanned_scroll_x);
            let delta_y = std::mem::take(&mut self.unscanned_scroll_y);
            self.scroll_since_last_scan = 0.0;
            self.last_scan_was_post_scroll = false;
            let need_full_resnap = self.cumulative_scroll_since_full_snap >= 360.0
                || self.had_dead_reckon_or_low_conf
                || self.viewport_has_unscanned_gaps;
            if need_full_resnap {
                self.cumulative_scroll_since_full_snap = 0.0;
                self.had_dead_reckon_or_low_conf = false;
                self.last_scan_was_post_scroll = true;
                self.last_scan_ms = now_ms;
                self.last_full_scan_ms = now_ms;
                self.has_unverified_changes = false;
                self.pending_dirty_clusters.clear();
                return ScanDecision::ScanFull;
            }
            if delta_y.abs() < 0.5 && delta_x.abs() < 0.5 {
                self.has_unverified_changes = false;
                return ScanDecision::Skip;
            }
            let vp = self.viewport_rect;
            let roi = if delta_y.abs() >= delta_x.abs() {
                let strip_h = (delta_y.abs() + 48.0).ceil().min(vp.height);
                let strip_y = if delta_y < 0.0 {
                    (vp.bottom() - strip_h).max(vp.y)
                } else {
                    vp.y
                };
                self.expand_scroll_scan_roi(
                    RectF::new(vp.x, strip_y, vp.width, strip_h),
                    delta_y < 0.0,
                )
            } else {
                let strip_w = (delta_x.abs() + 48.0).ceil().min(vp.width);
                let strip_x = if delta_x < 0.0 {
                    (vp.right() - strip_w).max(vp.x)
                } else {
                    vp.x
                };
                RectF::new(strip_x, vp.y, strip_w, vp.height)
            };
            self.last_scan_was_post_scroll = true;
            self.last_scan_ms = now_ms;
            self.has_unverified_changes = false;
            self.pending_dirty_clusters.clear();
            return ScanDecision::ScanRoi(roi);
        }

        // Spatially clustered dirty-rect localized scan (pop largest meaningful cluster).
        // Resolution- and ultrawide-independent debounce:
        // - Queued `pending_dirty_rescan` (arrived during `ocr_busy`): 0 ms extra wait!
        // - Major page/panel/dialog changes (>= 12% of active client area OR >= 50% of existing
        //   blocks overlapped): fast 35 ms debounce.
        // - Small hovers/tooltips/clock ticks: calm 180 ms debounce so cursor moves never churn OCR.
        if !self.pending_dirty_clusters.is_empty() {
            let best_idx = self
                .pending_dirty_clusters
                .iter()
                .enumerate()
                .max_by(|(_, a), (_, b)| a.area().total_cmp(&b.area()))
                .map(|(i, _)| i);

            if let Some(idx) = best_idx {
                let client_area = self.client_viewport_area.max(1.0);
                let cand = self.pending_dirty_clusters[idx];
                let largest_client_cov = cand.area() / client_area;
                let hit_blocks = self
                    .blocks
                    .iter()
                    .filter(|b| cand.intersection(b.rect).is_some())
                    .count();
                let single_block_flip_ok = self.blocks.len() != 1
                    || largest_client_cov >= 0.12
                    || cand.area() >= self.blocks[0].rect.area() * 2.5;
                let covers_half_blocks = !self.blocks.is_empty()
                    && hit_blocks * 2 >= self.blocks.len()
                    && single_block_flip_ok;
                let dirty_debounce_ms = if self.pending_dirty_rescan {
                    0
                } else if largest_client_cov >= 0.12 || covers_half_blocks {
                    35
                } else {
                    self.settle_delay_ms.max(180)
                };
                if now_ms.saturating_sub(self.last_scan_ms) >= dirty_debounce_ms {
                    self.pending_dirty_rescan = false;
                    let dirty = self.pending_dirty_clusters.swap_remove(idx);
                    if self.pending_dirty_clusters.is_empty() {
                        self.has_unverified_changes = false;
                    }
                    let mut expanded = dirty.expanded(24.0, 24.0);
                    // Enclose every existing tracked block intersected by this dirty ROI so a partial
                    // repaint/hover NEVER slices a multi-line paragraph in half and makes it shrink.
                    let mut grew = true;
                    while grew {
                        grew = false;
                        for blk in &self.blocks {
                            if blk.rect.intersection(expanded).is_some() {
                                let enclosing = expanded.union(blk.rect.expanded(8.0, 8.0));
                                if (enclosing.width - expanded.width).abs() > 0.5
                                    || (enclosing.height - expanded.height).abs() > 0.5
                                    || (enclosing.x - expanded.x).abs() > 0.5
                                    || (enclosing.y - expanded.y).abs() > 0.5
                                {
                                    expanded = enclosing;
                                    grew = true;
                                }
                            }
                        }
                    }
                    if let Some(clamped) = expanded.clamp_to_bounds(self.screen_w, self.screen_h) {
                        self.last_scan_ms = now_ms;
                        self.last_scan_was_post_scroll = false;
                        if clamped.area() / client_area > 0.45 || covers_half_blocks {
                            self.last_full_scan_ms = now_ms;
                            self.pending_dirty_clusters.clear();
                            self.has_unverified_changes = false;
                            return ScanDecision::ScanFull;
                        }
                        return ScanDecision::ScanRoi(clamped);
                    }
                }
            }
        }

        // Zero-waste static idle gate: ONLY run periodic full reconciliation if unverified changes
        // occurred since the last full scan (0% CPU while reading static pages!).
        if self.has_unverified_changes
            && now_ms.saturating_sub(self.last_full_scan_ms) >= self.idle_rescan_ms
        {
            self.last_scan_ms = now_ms;
            self.last_full_scan_ms = now_ms;
            self.last_scan_was_post_scroll = false;
            self.has_unverified_changes = false;
            self.pending_dirty_clusters.clear();
            return ScanDecision::ScanFull;
        }

        ScanDecision::Skip
    }

    /// Translates all active overlay blocks by `(dx, dy)` in 2D document space and drops
    /// blocks scrolled far outside the buffered ring.
    fn shift_blocks(&mut self, dx: f32, dy: f32) {
        let w = self.screen_w;
        let h = self.screen_h;
        self.camera_x -= dx;
        self.camera_y -= dy;
        self.cumulative_scroll_since_full_snap += dx.abs() + dy.abs();
        for block in &mut self.blocks {
            let doc_x = *self
                .doc_x_by_id
                .entry(block.id)
                .or_insert(block.rect.x + self.camera_x + dx);
            let doc_y = *self
                .doc_y_by_id
                .entry(block.id)
                .or_insert(block.rect.y + self.camera_y + dy);
            block.set_position(doc_x - self.camera_x, doc_y - self.camera_y);
        }
        let camera_x = self.camera_x;
        let camera_y = self.camera_y;
        self.blocks.retain(|block| {
            let within_ring = block.rect.y >= -2.5 * h
                && block.rect.y <= 3.5 * h
                && block.rect.right() > -2.5 * w
                && block.rect.x < 3.5 * w;
            if !within_ring {
                self.doc_x_by_id.remove(&block.id);
                self.doc_y_by_id.remove(&block.id);
            }
            within_ring
                && self.doc_x_by_id.contains_key(&block.id)
                && self.doc_y_by_id.contains_key(&block.id)
                && camera_x.is_finite()
                && camera_y.is_finite()
        });
    }

    /// Intermediate streaming wave upsert: snaps matching blocks and adds newly translated
    /// blocks WITHOUT erasing existing visible blocks until the final wave completes, while
    /// locking unchanged blocks against ±1–5 px OCR micro-jitter and removing spatially-colliding
    /// or duplicate-text stale blocks so two translations never stack on top of each other.
    pub fn upsert_wave_blocks(&mut self, now_ms: u64, new_blocks: Vec<TrackedBlock>) {
        let allow_pos_snap = self.last_scan_was_post_scroll;
        let active_scroll = self.is_scrolling;
        for mut incoming in new_blocks {
            if let Some(existing) = self
                .blocks
                .iter_mut()
                .find(|k| is_duplicate_or_overlapping_block(k, &incoming))
            {
                apply_stabilized_update(existing, incoming, now_ms, allow_pos_snap, active_scroll);
                continue;
            }
            if incoming.id == 0 {
                incoming.id = NEXT_BLOCK_ID.fetch_add(1, Ordering::Relaxed);
                incoming.created_at_ms = now_ms;
            }
            incoming.last_seen_ms = now_ms;
            self.blocks.push(incoming);
        }
        deduplicate_blocks(&mut self.blocks);
        self.sync_doc_y_index();
    }

    /// Appends OCR from a newly exposed scroll strip while enforcing zero spatial-overlap stacking.
    /// Matches existing blocks by content similarity OR strong spatial overlap (`IoU >= 0.35` or
    /// `minor_area_overlap >= 0.55`): retains the fuller/fresher block so a truncated strip
    /// fragment never overwrites or stacks on top of a complete bubble, and a complete bubble
    /// cleanly replaces an earlier clipped fragment.
    pub fn append_scroll_strip_blocks(&mut self, now_ms: u64, new_blocks: Vec<TrackedBlock>) {
        for mut incoming in new_blocks {
            let incoming_doc_x = incoming.rect.x + self.camera_x;
            let incoming_doc_y = incoming.rect.y + self.camera_y;
            let matching_index = self
                .blocks
                .iter()
                .enumerate()
                .filter(|(_, existing)| {
                    rects_strongly_overlap(existing.rect, incoming.rect)
                        || is_same_block_content(existing, &incoming)
                        || (texts_nearly_identical(&existing.source_text, &incoming.source_text)
                            && texts_nearly_identical(
                                &existing.translated_text,
                                &incoming.translated_text,
                            ))
                })
                .filter(|(_, existing)| {
                    if rects_strongly_overlap(existing.rect, incoming.rect) {
                        return true;
                    }
                    // For non-overlapping same-text matches, require close spatial alignment
                    // so repeated short UI/manga labels (`"What?!"`, `"Reply"`) on opposite sides
                    // of the page never teleport or erase each other.
                    is_horizontally_aligned_nearby(existing.rect, incoming.rect, 220.0)
                        || ((existing.rect.y - incoming.rect.y).abs() <= 48.0
                            && (existing.rect.x - incoming.rect.x).abs() <= 220.0)
                })
                .min_by(|(_, a), (_, b)| {
                    let a_overlap = rects_strongly_overlap(a.rect, incoming.rect);
                    let b_overlap = rects_strongly_overlap(b.rect, incoming.rect);
                    match (a_overlap, b_overlap) {
                        (true, false) => std::cmp::Ordering::Less,
                        (false, true) => std::cmp::Ordering::Greater,
                        _ => {
                            let ax = self
                                .doc_x_by_id
                                .get(&a.id)
                                .copied()
                                .unwrap_or(a.rect.x + self.camera_x);
                            let ay = self
                                .doc_y_by_id
                                .get(&a.id)
                                .copied()
                                .unwrap_or(a.rect.y + self.camera_y);
                            let bx = self
                                .doc_x_by_id
                                .get(&b.id)
                                .copied()
                                .unwrap_or(b.rect.x + self.camera_x);
                            let by = self
                                .doc_y_by_id
                                .get(&b.id)
                                .copied()
                                .unwrap_or(b.rect.y + self.camera_y);
                            ((ay - incoming_doc_y).abs() + (ax - incoming_doc_x).abs())
                                .total_cmp(&((by - incoming_doc_y).abs() + (bx - incoming_doc_x).abs()))
                        }
                    }
                })
                .map(|(idx, _)| idx);
            if let Some(index) = matching_index {
                if !should_prefer_incoming(&self.blocks[index], &incoming) {
                    self.blocks[index].last_seen_ms = now_ms;
                    continue;
                }
                let matched_id = self.blocks[index].id;
                let allow_snap = !is_same_block_content(&self.blocks[index], &incoming);
                apply_stabilized_update(&mut self.blocks[index], incoming, now_ms, allow_snap, true);
                let updated_doc_x = self.blocks[index].rect.x + self.camera_x;
                let updated_doc_y = self.blocks[index].rect.y + self.camera_y;
                self.doc_x_by_id.insert(matched_id, updated_doc_x);
                self.doc_y_by_id.insert(matched_id, updated_doc_y);
                continue;
            }
            if incoming.id == 0 {
                incoming.id = NEXT_BLOCK_ID.fetch_add(1, Ordering::Relaxed);
                incoming.created_at_ms = now_ms;
            }
            incoming.last_seen_ms = now_ms;
            self.blocks.push(incoming);
        }
        deduplicate_overlapping_blocks(&mut self.blocks);
        self.sync_doc_y_index();
    }

    /// Reconciles freshly translated blocks from `scanned_roi` with existing tracked blocks.
    /// Strictly evicts any previously tracked block inside `scanned_roi` whose source text no
    /// longer exists there (zero zombie retention), deduplicates overlapping/drifted boxes
    /// (`IoU > 0.35` or identical normalized text nearby), and freezes OCR micro-jitter on
    /// unchanged blocks.
    pub fn reconcile_scan_results(
        &mut self,
        now_ms: u64,
        scanned_roi: Option<RectF>,
        new_blocks: Vec<TrackedBlock>,
    ) {
        self.reconcile_scan_results_with_comp(now_ms, scanned_roi, new_blocks, 0.0);
    }

    /// Reconciles a completed scan whose coordinates were compensated by `comp_shift_l1` pixels
    /// of residual scroll tail while OCR/NMT was in flight. Resets post-completion debounce timers
    /// and suppresses redundant follow-up full scans when the compensated shift was minor (<= 24 px).
    pub fn reconcile_scan_results_with_comp(
        &mut self,
        now_ms: u64,
        scanned_roi: Option<RectF>,
        new_blocks: Vec<TrackedBlock>,
        comp_shift_l1: f32,
    ) {
        self.reconcile_scan_results_full(
            now_ms,
            scanned_roi,
            scanned_roi.is_none(),
            new_blocks,
            comp_shift_l1,
        );
    }

    /// Reconciles a completed scan with explicit `is_full_viewport_scan` (true for `ScanFull`
    /// even when a custom `capture_region` is active so `viewport_has_unscanned_gaps` clears).
    pub fn reconcile_scan_results_full(
        &mut self,
        now_ms: u64,
        scanned_roi: Option<RectF>,
        is_full_viewport_scan: bool,
        new_blocks: Vec<TrackedBlock>,
        comp_shift_l1: f32,
    ) {
        let allow_pos_snap = self.last_scan_was_post_scroll;
        let active_scroll = self.is_scrolling;
        self.last_scan_was_post_scroll = false;
        self.last_scan_ms = self.last_scan_ms.max(now_ms);
        if is_full_viewport_scan {
            self.last_full_scan_ms = self.last_full_scan_ms.max(now_ms);
            self.pending_dirty_clusters.clear();
            self.pending_dirty_rescan = false;
            let has_clipped_frontiers = self.deferred_bottom_frontier.is_some()
                || self.deferred_top_frontier.is_some();
            // ONLY clear `viewport_has_unscanned_gaps` when the full scan finished with minimal
            // scroll tail (`<= 24 px`) and zero deferred edge-clipped bubbles. Otherwise keep
            // the gap flag armed so the newly scrolled-in half of the page is guaranteed to scan!
            if comp_shift_l1 <= 24.0 && !has_clipped_frontiers {
                self.viewport_has_unscanned_gaps = false;
            } else {
                self.viewport_has_unscanned_gaps = true;
                self.pending_rescan_after_motion = true;
            }
            // If only a tiny smooth-scroll tail (<= 24 px) occurred while this full scan was in
            // flight and motion has already paused (`>= 32 ms` since `last_motion_ms`),
            // `comp_dx/comp_dy` already aligned every block to ±0 px and no new text band entered
            // the viewport — clear `is_scrolling` and `pending_rescan_after_motion` to prevent a
            // redundant second full-screen re-scan / re-align pass.
            let motion_quiet = now_ms.saturating_sub(self.last_motion_ms) >= 32;
            if motion_quiet
                && !has_clipped_frontiers
                && comp_shift_l1 <= 24.0
                && self.unverified_shift_accum <= 24.0
            {
                self.is_scrolling = false;
                self.pending_rescan_after_motion = false;
                self.unverified_shift_accum = 0.0;
                self.scroll_since_last_scan = 0.0;
                self.unscanned_scroll_x = 0.0;
                self.unscanned_scroll_y = 0.0;
                self.has_unverified_changes = false;
            }
        }

        let mut kept: Vec<TrackedBlock> = Vec::with_capacity(self.blocks.len() + new_blocks.len());
        let mut inside_roi_old: Vec<TrackedBlock> = Vec::new();

        match scanned_roi {
            None => {
                // Reconcile only blocks currently in the 2D viewport; offscreen document-space
                // history remains available for a short reverse scroll without re-OCR/NMT.
                for old in self.blocks.drain(..) {
                    if old.rect.bottom() > 0.0
                        && old.rect.y < self.screen_h
                        && old.rect.right() > 0.0
                        && old.rect.x < self.screen_w
                    {
                        inside_roi_old.push(old);
                    } else {
                        kept.push(old);
                    }
                }
            }
            Some(roi) => {
                for old in self.blocks.drain(..) {
                    let inter_area = old.rect.intersection(roi).map_or(0.0, RectF::area);
                    let overlap_frac = inter_area / old.rect.area().max(1.0);
                    let cx = old.rect.x + old.rect.width * 0.5;
                    let cy = old.rect.y + old.rect.height * 0.5;
                    let center_in_roi =
                        cx >= roi.x && cx <= roi.right() && cy >= roi.y && cy <= roi.bottom();
                    if center_in_roi || overlap_frac >= 0.35 {
                        inside_roi_old.push(old);
                    } else {
                        kept.push(old);
                    }
                }
            }
        }

        for mut incoming in new_blocks {
            // Seam & spatial-collision deduplication: never allow two overlapping or duplicate
            // boxes to stack on top of each other.
            if let Some(existing_kept) = kept
                .iter_mut()
                .find(|k| is_duplicate_or_overlapping_block(k, &incoming))
            {
                apply_stabilized_update(
                    existing_kept,
                    incoming,
                    now_ms,
                    allow_pos_snap,
                    active_scroll,
                );
                continue;
            }

            let matched = inside_roi_old
                .iter()
                .filter(|old| {
                    (is_same_block_content(old, &incoming) && old.rect.iou(incoming.rect) >= 0.15)
                        || (old.rect.iou(incoming.rect) >= 0.70
                            && texts_nearly_identical(&old.source_text, &incoming.source_text))
                        || (allow_pos_snap
                            && is_same_block_content(old, &incoming)
                            && is_horizontally_aligned_nearby(old.rect, incoming.rect, 140.0))
                })
                .min_by(|a, b| {
                    let da = ((a.rect.y + a.rect.height * 0.5)
                        - (incoming.rect.y + incoming.rect.height * 0.5))
                        .abs();
                    let db = ((b.rect.y + b.rect.height * 0.5)
                        - (incoming.rect.y + incoming.rect.height * 0.5))
                        .abs();
                    da.total_cmp(&db)
                });
            if let Some(prev) = matched {
                incoming.id = prev.id;
                incoming.created_at_ms = prev.created_at_ms;
                let jumped_far = allow_pos_snap
                    && ((incoming.rect.y - prev.rect.y).abs() > 12.0
                        || (incoming.rect.x - prev.rect.x).abs() > 12.0);
                // If post-scroll snap corrected a drifted box by > 12 px, force fresh GPU color
                // sampling at the true text location instead of reusing a stale background color.
                if incoming.bg_color == RgbaColor::DARK_BG && !jumped_far {
                    incoming.bg_color = prev.bg_color;
                    incoming.fg_color = prev.fg_color;
                }
                stabilize_block_geometry(prev, &mut incoming, allow_pos_snap, active_scroll);
            } else if incoming.id == 0 {
                incoming.id = NEXT_BLOCK_ID.fetch_add(1, Ordering::Relaxed);
                incoming.created_at_ms = now_ms;
            }
            incoming.last_seen_ms = now_ms;
            kept.push(incoming);
        }

        deduplicate_blocks(&mut kept);
        self.blocks = kept;
        self.sync_doc_y_index();
    }

    /// Applies GPU-sampled `(background, foreground)` color pairs to tracked blocks while enforcing WCAG contrast.
    pub fn apply_sampled_colors(&mut self, colors: &[(RgbaColor, RgbaColor)], mask_opacity: f32) {
        for (block, &(bg_raw, fg_raw)) in self.blocks.iter_mut().zip(colors.iter()) {
            let opacity = sampled_background_mask_opacity(mask_opacity, bg_raw.a);
            let bg = RgbaColor::new(bg_raw.r, bg_raw.g, bg_raw.b, opacity);
            let fg = RgbaColor::ensure_contrast(fg_raw, bg);
            block.bg_color = bg;
            block.fg_color = fg;
        }
    }
}

/// Replacement masks stay opaque; sample confidence selects RGB only, never alpha.
#[inline]
fn sampled_background_mask_opacity(_configured_opacity: f32, _flat_confidence: f32) -> f32 {
    1.0
}

/// Returns `true` when two blocks represent the same translated text (identical source hash,
/// identical translated output, or >= 80% character-overlap similarity resilient to 1-character
/// OCR punctuation flicker on hover/dirty rescans).
#[inline]
fn is_same_block_content(a: &TrackedBlock, b: &TrackedBlock) -> bool {
    a.source_hash == b.source_hash
        || (!a.translated_text.is_empty() && a.translated_text == b.translated_text)
        || (a.rect.iou(b.rect) >= 0.70 && texts_nearly_identical(&a.source_text, &b.source_text))
}

/// Fast, zero-allocation character-similarity check (`>= 0.80` common prefix+suffix or matching
/// alphanumeric skeleton) so a 1-character OCR punctuation flicker never resets a block's ID,
/// fade-in timer, or locked screen geometry.
fn texts_nearly_identical(a: &str, b: &str) -> bool {
    if a == b {
        return true;
    }
    let a_alnum: Vec<char> = a
        .chars()
        .filter(|c| c.is_alphanumeric())
        .flat_map(char::to_lowercase)
        .collect();
    let b_alnum: Vec<char> = b
        .chars()
        .filter(|c| c.is_alphanumeric())
        .flat_map(char::to_lowercase)
        .collect();
    if a_alnum.is_empty() || b_alnum.is_empty() {
        return false;
    }
    if a_alnum == b_alnum {
        return true;
    }
    let max_len = a_alnum.len().max(b_alnum.len());
    let min_len = a_alnum.len().min(b_alnum.len());
    if min_len * 5 < max_len * 4 {
        return false;
    }
    let prefix = a_alnum
        .iter()
        .zip(b_alnum.iter())
        .take_while(|(x, y)| x == y)
        .count();
    let suffix = a_alnum[prefix..]
        .iter()
        .rev()
        .zip(b_alnum[prefix..].iter().rev())
        .take_while(|(x, y)| x == y)
        .count();
    (prefix + suffix) * 5 >= max_len * 4
}

/// Applies hysteresis deadband to an incoming block that matches `prev`:
/// - Freezes `(width, height, avg_line_height, max_expand_w/h)` when within OCR micro-jitter
///   (`<= 10 px` width, `<= 6 px` height) so DirectWrite never pops font size or re-wraps lines.
/// - On static/hover/dirty scans (`!allow_pos_snap`), also freezes `(x, y)` within `<= 6 px`
///   so boxes stay rock-steady. On the single post-scroll settle scan (`allow_pos_snap`), lets
///   `(x, y)` snap to exact `±0 px` true coordinates while keeping box size/font locked.
fn stabilize_block_geometry(
    prev: &TrackedBlock,
    incoming: &mut TrackedBlock,
    allow_pos_snap: bool,
    active_scroll: bool,
) {
    if !is_same_block_content(prev, incoming) {
        return;
    }
    let dx = (incoming.rect.x - prev.rect.x).abs();
    let dy = (incoming.rect.y - prev.rect.y).abs();
    let dw = (incoming.rect.width - prev.rect.width).abs();
    let dh = (incoming.rect.height - prev.rect.height).abs();

    if dw <= 10.0 && dh <= 6.0 {
        incoming.rect.width = prev.rect.width;
        incoming.rect.height = prev.rect.height;
        incoming.avg_line_height = prev.avg_line_height;
        if prev.max_expand_w > 0.0
            && (incoming.max_expand_w <= 0.0
                || (incoming.max_expand_w - prev.max_expand_w).abs() <= 14.0)
        {
            incoming.max_expand_w = prev.max_expand_w;
        }
        if prev.max_expand_h > 0.0
            && (incoming.max_expand_h <= 0.0
                || (incoming.max_expand_h - prev.max_expand_h).abs() <= 10.0)
        {
            incoming.max_expand_h = prev.max_expand_h;
        }
    }
    // Freeze OCR micro-jitter: `<= 6 px` on static/dirty/cruise scans, and `< 1.5 px` even on
    // post-scroll settle snaps so accurately tracked blocks never twitch ±1 px on settle.
    let pos_deadband = if active_scroll {
        2.5
    } else if allow_pos_snap {
        1.49
    } else {
        6.0
    };
    if dx <= pos_deadband && dy <= pos_deadband {
        incoming.set_position(prev.rect.x, prev.rect.y);
    }
}

fn apply_stabilized_update(
    existing: &mut TrackedBlock,
    mut incoming: TrackedBlock,
    now_ms: u64,
    allow_pos_snap: bool,
    active_scroll: bool,
) {
    let prev_x = existing.rect.x;
    let prev_y = existing.rect.y;
    let jumped_far = allow_pos_snap
        && ((incoming.rect.y - existing.rect.y).abs() > 12.0
            || (incoming.rect.x - existing.rect.x).abs() > 12.0);
    stabilize_block_geometry(existing, &mut incoming, allow_pos_snap, active_scroll);
    existing.rect = incoming.rect;
    if let Some(bb) = incoming.bubble_bounds {
        existing.bubble_bounds = Some(bb);
    } else if let Some(bb) = existing.bubble_bounds {
        existing.bubble_bounds = Some(bb.translated(existing.rect.x - prev_x, existing.rect.y - prev_y));
    }
    if incoming.bg_color != RgbaColor::DARK_BG {
        existing.bg_color = incoming.bg_color;
        existing.fg_color = incoming.fg_color;
    } else if jumped_far {
        existing.bg_color = RgbaColor::DARK_BG;
    }
    existing.scan_id = incoming.scan_id.max(existing.scan_id);
    existing.source_hash = incoming.source_hash;
    existing.source_text = incoming.source_text;
    existing.translated_text = incoming.translated_text;
    existing.avg_line_height = incoming.avg_line_height;
    existing.max_expand_w = incoming.max_expand_w;
    existing.max_expand_h = incoming.max_expand_h;
    existing.last_seen_ms = now_ms;
}

/// Decides whether `incoming` should supersede a spatially overlapping `existing` block.
/// Prefers the more complete (non-truncated) bubble/paragraph when one is a clipped fragment,
/// and otherwise keeps the fresher scan.
#[inline]
fn should_prefer_incoming(existing: &TrackedBlock, incoming: &TrackedBlock) -> bool {
    let ex_area = existing.rect.area().max(1.0);
    let in_area = incoming.rect.area().max(1.0);
    let ex_chars = existing.source_text.chars().count();
    let in_chars = incoming.source_text.chars().count();

    // Never replace a complete bubble with a severely truncated strip fragment.
    let incoming_is_clipped_fragment =
        in_area < ex_area * 0.55 && in_chars.saturating_mul(3) < ex_chars.saturating_mul(2);
    if incoming_is_clipped_fragment {
        return false;
    }
    // Always let a substantially fuller bubble replace a clipped fragment (e.g. `"HE'S"` -> full line).
    let existing_is_clipped_fragment =
        ex_area < in_area * 0.65 && ex_chars.saturating_mul(3) < in_chars.saturating_mul(2);
    if existing_is_clipped_fragment {
        return true;
    }
    if incoming.scan_id != existing.scan_id {
        return incoming.scan_id > existing.scan_id;
    }
    if incoming.last_seen_ms != existing.last_seen_ms {
        return incoming.last_seen_ms > existing.last_seen_ms;
    }
    in_chars >= ex_chars
}

/// Returns `true` when two blocks occupy essentially the same screen region (`IoU >= 0.35` or
/// `>= 55%` of the smaller box is covered), preventing overlapping stale/duplicate boxes.
#[inline]
fn rects_strongly_overlap(a: RectF, b: RectF) -> bool {
    let Some(inter) = a.intersection(b) else {
        return false;
    };
    let inter_area = inter.area();
    let min_area = a.area().min(b.area()).max(1.0);
    a.iou(b) >= 0.35 || (inter_area / min_area) >= 0.55
}

/// Returns `true` when `a` and `b` share substantial horizontal alignment (`>= 40%` of narrower
/// width) and their vertical centers lie within `max_cy_diff` pixels.
#[inline]
fn is_horizontally_aligned_nearby(a: RectF, b: RectF, max_cy_diff: f32) -> bool {
    let horiz_overlap = (a.right().min(b.right()) - a.x.max(b.x)).max(0.0);
    let min_w = a.width.min(b.width).max(1.0);
    let cy_diff = ((a.y + a.height * 0.5) - (b.y + b.height * 0.5)).abs();
    horiz_overlap / min_w >= 0.40 && cy_diff <= max_cy_diff
}

/// Returns `true` when `a` and `b` represent duplicate or spatially colliding blocks (either
/// overlapping boxes or identical normalized text drifted within close vertical proximity).
#[inline]
fn is_duplicate_or_overlapping_block(a: &TrackedBlock, b: &TrackedBlock) -> bool {
    if rects_strongly_overlap(a.rect, b.rect) {
        return true;
    }
    if is_same_block_content(a, b) {
        if a.rect.iou(b.rect) >= 0.12 {
            return true;
        }
        // Catch drifted duplicate boxes of the exact same paragraph in close proximity.
        if is_horizontally_aligned_nearby(a.rect, b.rect, 140.0) {
            return true;
        }
    }
    false
}

/// Drops any duplicate/overlapping stale blocks in-place, retaining the fuller/fresher instance.
pub(crate) fn deduplicate_overlapping_blocks(blocks: &mut Vec<TrackedBlock>) {
    let mut i = 0;
    while i < blocks.len() {
        let mut j = i + 1;
        while j < blocks.len() {
            if is_duplicate_or_overlapping_block(&blocks[i], &blocks[j]) {
                if should_prefer_incoming(&blocks[i], &blocks[j]) {
                    blocks.swap(i, j);
                    blocks.remove(j);
                    // Re-check newly promoted `blocks[i]` against all siblings after `i`.
                    j = i + 1;
                } else {
                    blocks.remove(j);
                }
            } else {
                j += 1;
            }
        }
        i += 1;
    }
}

#[inline]
fn deduplicate_blocks(blocks: &mut Vec<TrackedBlock>) {
    deduplicate_overlapping_blocks(blocks);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_active_replacement_mask_is_opaque() {
        assert_eq!(sampled_background_mask_opacity(1.0, 0.99), 1.0);
        assert_eq!(sampled_background_mask_opacity(1.0, 0.95), 1.0);
        assert_eq!(sampled_background_mask_opacity(1.0, 0.60), 1.0);
        assert_eq!(sampled_background_mask_opacity(1.0, 0.20), 1.0);
        assert_eq!(sampled_background_mask_opacity(0.50, 0.95), 1.0);
    }

    #[test]
    fn scroll_roi_overlaps_the_new_strip_and_revisits_deferred_edge_text() {
        let mut tracker = ScrollTracker::new(1920, 1080, 2.5, 100, 1200, 15_000);
        tracker.camera_y = 300.0;
        tracker.note_clipped_scroll_block(RectF::new(80.0, 950.0, 360.0, 75.0), -40.0);

        let roi = tracker.expand_scroll_scan_roi(RectF::new(0.0, 900.0, 1920.0, 180.0), true);
        assert!(
            roi.y <= 814.0,
            "deferred text must be inside the expanded ROI: {roi:?}"
        );
        assert_eq!(roi.x, 0.0);
        assert_eq!(roi.width, 1920.0);
        assert!(roi.bottom() <= 1080.0);
    }

    fn mk_block(id: u64, x: f32, y: f32, hash: u64) -> TrackedBlock {
        TrackedBlock {
            id,
            scan_id: 0,
            rect: RectF::new(x, y, 200.0, 40.0),
            source_hash: hash,
            source_text: "Hello".to_string(),
            translated_text: "Merhaba".to_string(),
            bg_color: RgbaColor::DARK_BG,
            fg_color: RgbaColor::LIGHT_TEXT,
            avg_line_height: 20.0,
            bubble_bounds: None,
            max_expand_w: 0.0,
            max_expand_h: 0.0,
            created_at_ms: 100,
            last_seen_ms: 100,
            hwnd: 0,
        }
    }

    #[test]
    fn editable_rect_excludes_intersecting_blocks_and_restores_cached_translation() {
        let mut tracker = ScrollTracker::new(1000, 800, 3.0, 120, 500, 5000);
        tracker.blocks = vec![mk_block(1, 10.0, 20.0, 1), mk_block(2, 400.0, 20.0, 2)];
        assert!(tracker.set_interaction_exclusions(&[RectF::new(40.0, 25.0, 80.0, 28.0)]));
        let visible = tracker.visible_blocks_snapshot();
        assert_eq!(visible.len(), 1);
        assert_eq!(visible[0].id, 2);
        assert_eq!(tracker.blocks().len(), 2, "hidden OCR state remains cached");
        assert!(tracker.set_interaction_exclusions(&[]));
        assert_eq!(tracker.visible_blocks_snapshot().len(), 2);
    }

    #[test]
    fn typing_backspace_and_drag_peek_rects_suppress_only_intersecting_blocks() {
        let mut tracker = ScrollTracker::new(1000, 800, 3.0, 120, 500, 5000);
        tracker.blocks = vec![mk_block(1, 100.0, 100.0, 1), mk_block(2, 500.0, 100.0, 2)];
        // The event adapter uses this same exclusion channel for typing/backspace fallback.
        tracker.set_interaction_exclusions(&[RectF::new(90.0, 96.0, 24.0, 20.0)]);
        assert_eq!(
            tracker
                .visible_blocks_snapshot()
                .iter()
                .map(|b| b.id)
                .collect::<Vec<_>>(),
            [2]
        );
        // Drag/double-click peek is localized to the clicked original text box.
        tracker.set_interaction_exclusions(&[RectF::new(490.0, 110.0, 24.0, 20.0)]);
        assert_eq!(
            tracker
                .visible_blocks_snapshot()
                .iter()
                .map(|b| b.id)
                .collect::<Vec<_>>(),
            [1]
        );
    }

    #[test]
    fn scroll_back_ring_reuses_same_translation_identity_and_fade_state() {
        let mut tracker = ScrollTracker::new(1000, 800, 3.0, 90, 2000, 15_000);
        let mut block = mk_block(41, 100.0, 100.0, 41);
        block.created_at_ms = 17;
        block.translated_text = "cached translation".into();
        tracker.blocks.push(block);
        tracker.sync_doc_y_index();

        tracker.shift_blocks(0.0, -900.0);
        assert!(tracker.visible_blocks_snapshot().is_empty());
        assert_eq!(tracker.blocks().len(), 1, "offscreen history stays in ring");

        tracker.shift_blocks(0.0, 900.0);
        let visible = tracker.visible_blocks_snapshot();
        assert_eq!(visible.len(), 1);
        assert_eq!(visible[0].id, 41);
        assert_eq!(visible[0].created_at_ms, 17);
        assert_eq!(visible[0].translated_text, "cached translation");
    }

    #[test]
    fn scroll_strip_deduplicates_same_text_at_drifted_document_y() {
        let mut tracker = ScrollTracker::new(1000, 800, 3.0, 90, 2000, 15_000);
        let mut original = mk_block(71, 320.0, 500.0, 71);
        original.source_text = "Promethean merged 2 commits into master".into();
        original.translated_text = "Promethean iki commit'i master'a birleştirdi".into();
        original.created_at_ms = 22;
        tracker.blocks.push(original);
        tracker.sync_doc_y_index();

        let mut drifted = mk_block(0, 320.0, 680.0, 71);
        drifted.source_text = "Promethean merged 2 commits into master".into();
        drifted.translated_text = "Promethean iki commit'i master'a birleştirdi".into();
        tracker.append_scroll_strip_blocks(100, vec![drifted]);

        assert_eq!(tracker.blocks().len(), 1);
        assert_eq!(tracker.blocks()[0].id, 71);
        assert_eq!(tracker.blocks()[0].created_at_ms, 22);
        assert!((tracker.blocks()[0].rect.y - 680.0).abs() < 1.0);
        assert_eq!(tracker.doc_y_by_id.get(&71), Some(&680.0));
    }

    #[test]
    fn duplicate_line_with_changed_hash_is_still_reused_across_document_ring() {
        let mut tracker = ScrollTracker::new(1000, 800, 3.0, 90, 2000, 15_000);
        let mut old = mk_block(9, 100.0, 100.0, 9);
        old.source_text = "Promethean merged 2 commits into master".into();
        old.translated_text = "Promethean iki commit'i master'a birleştirdi".into();
        tracker.blocks.push(old);
        tracker.sync_doc_y_index();

        let mut incoming = mk_block(0, 100.0, 280.0, 10);
        incoming.source_text = "Promethean merged 2 commits into master.".into();
        incoming.translated_text = "Promethean iki commit'i master'a birleştirdi.".into();
        tracker.append_scroll_strip_blocks(200, vec![incoming]);
        assert_eq!(tracker.blocks().len(), 1);
        assert_eq!(tracker.blocks()[0].id, 9);
    }

    #[test]
    fn clear_blocks_resets_scrollback_camera_and_pending_scroll_state() {
        let mut tracker = ScrollTracker::new(1000, 800, 3.0, 90, 2000, 15_000);
        tracker.blocks.push(mk_block(5, 30.0, 200.0, 5));
        tracker.sync_doc_y_index();
        tracker.shift_blocks(0.0, -120.0);
        assert_ne!(tracker.camera_y(), 0.0);
        assert!(tracker.doc_y_by_id.contains_key(&5));
        tracker.clear_blocks();
        tracker.force_full_rescan();
        assert!(tracker.blocks().is_empty());
        assert!(tracker.doc_y_by_id.is_empty());
        assert_eq!(tracker.camera_y(), 0.0);
        assert!(!tracker.is_scrolling());
        assert_eq!(
            tracker.on_frame(200, MotionVector::ZERO, &[], false),
            ScanDecision::ScanFull
        );
    }

    #[test]
    fn velocity_gate_pauses_ocr_during_scroll_and_resnaps_midscreen_via_l1_cache() {
        use crate::cache::TranslationCache;
        use crate::error::TranslateError;
        use crate::translate::{CachedTranslator, Translator};
        use crate::types::TelemetryCounters;
        use std::sync::Arc;
        use std::sync::atomic::{AtomicUsize, Ordering};

        struct CountingTranslator(AtomicUsize);
        impl Translator for CountingTranslator {
            fn model_name(&self) -> &str {
                "counting-mock"
            }
            fn translate_one(&self, text: &str) -> Result<String, TranslateError> {
                self.0.fetch_add(1, Ordering::SeqCst);
                Ok(format!("TR:{text}"))
            }
        }

        let mut tracker = ScrollTracker::new(1920, 1080, 2.5, 65, 1500, 15_000);
        let backend = Arc::new(CountingTranslator(AtomicUsize::new(0)));
        let cache = Arc::new(TranslationCache::new(256));
        let telemetry = Arc::new(TelemetryCounters::default());
        let cached = CachedTranslator::new(backend.clone(), cache, telemetry);

        assert_eq!(
            tracker.on_frame(100, MotionVector::ZERO, &[], false),
            ScanDecision::ScanFull
        );

        let initial_tr = cached
            .translate_batch_cached(&["Hello world".to_string()])
            .unwrap();
        assert_eq!(backend.0.load(Ordering::SeqCst), 1);
        let (h, _) = TranslationCache::hash_text("Hello world");
        let mut blk = mk_block(1, 100.0, 300.0, h);
        blk.source_text = "Hello world".to_string();
        blk.translated_text = initial_tr[0].clone();
        tracker.reconcile_scan_results(100, None, vec![blk]);

        let scroll = MotionVector {
            dx: 0.0,
            dy: -60.0,
            confidence: 0.9,
            source: MotionSource::GpuOpticalFlow,
        };
        assert_eq!(
            tracker.on_frame(116, scroll, &[], false),
            ScanDecision::Skip
        );
        assert_eq!(
            tracker.on_frame(132, scroll, &[], false),
            ScanDecision::Skip
        );
        // Slightly drifted estimate (180.0 instead of exact 182.0).
        assert!((tracker.blocks()[0].rect.y - 180.0).abs() < 1e-3);

        // Before settle_delay_ms (65ms): still Skip.
        assert_eq!(
            tracker.on_frame(170, MotionVector::ZERO, &[], false),
            ScanDecision::Skip
        );

        // After settle, only the newly exposed bottom edge is rescanned.
        match tracker.on_frame(205, MotionVector::ZERO, &[], false) {
            ScanDecision::ScanRoi(roi) => {
                assert!(roi.y <= 900.0 && roi.y >= 700.0 && roi.bottom() <= 1080.0);
            }
            other => panic!("expected settled edge strip, got {other:?}"),
        }

        // Re-snap resolves mid-screen block strictly from L1 cache (0 redundant NMT calls!)
        // and snaps its coordinate to exact `182.0` while preserving its block ID.
        let (resolved, misses) = cached.split_cached(&["Hello world".to_string()]);
        assert!(
            misses.is_empty(),
            "mid-screen block must hit L1 cache with zero NMT"
        );
        assert_eq!(backend.0.load(Ordering::SeqCst), 1);

        let mut snapped = mk_block(0, 100.0, 182.0, h);
        snapped.source_text = "Hello world".to_string();
        snapped.translated_text = resolved[0].clone().unwrap();
        tracker.reconcile_scan_results(205, None, vec![snapped]);
        assert_eq!(tracker.blocks().len(), 1);
        assert_eq!(tracker.blocks()[0].id, 1);
        assert!((tracker.blocks()[0].rect.y - 182.0).abs() < 1e-3);
    }

    #[test]
    fn offscreen_blocks_are_hidden_but_retained_in_scrollback_ring() {
        let mut tracker = ScrollTracker::new(1920, 1080, 2.5, 90, 1500, 15_000);
        tracker.on_frame(10, MotionVector::ZERO, &[], false);
        tracker.reconcile_scan_results(10, None, vec![mk_block(1, 100.0, 20.0, 7)]);

        let big_up = MotionVector {
            dx: 0.0,
            dy: -100.0,
            confidence: 1.0,
            source: MotionSource::DwmMoveRect,
        };
        tracker.on_frame(26, big_up, &[], false);
        assert!(tracker.visible_blocks_snapshot().is_empty());
        assert_eq!(tracker.blocks().len(), 1);
    }

    #[test]
    fn translated_blocks_do_not_expire_while_ocr_is_busy() {
        let mut tracker = ScrollTracker::new(1920, 1080, 2.5, 90, 1_500, 100);
        tracker.blocks.push(mk_block(1, 100.0, 200.0, 7));
        tracker.has_unverified_changes = true;

        assert_eq!(
            tracker.on_frame(1_000, MotionVector::ZERO, &[], true),
            ScanDecision::Skip
        );
        assert_eq!(tracker.blocks().len(), 1);

        tracker.set_subtitle_mode(true);
        tracker.blocks.push(mk_block(2, 100.0, 200.0, 8));
        assert_eq!(
            tracker.on_frame(2_000, MotionVector::ZERO, &[], true),
            ScanDecision::Skip
        );
        assert_eq!(tracker.blocks().len(), 1);
    }

    #[test]
    fn visible_blocks_are_not_expired_before_clean_frame_verification() {
        let mut tracker = ScrollTracker::new(1920, 1080, 2.5, 90, 1_500, 100);
        tracker.blocks.push(mk_block(1, 100.0, 200.0, 7));
        tracker.last_scan_ms = 1;
        tracker.last_full_scan_ms = 1;
        tracker.has_unverified_changes = true;

        let _ = tracker.on_frame(1_000, MotionVector::ZERO, &[], false);
        assert_eq!(
            tracker.blocks().len(),
            1,
            "only a verified scan may reconcile or remove visible blocks"
        );
    }

    #[test]
    fn mid_scroll_strip_upsert_preserves_existing_block_id_and_completed_fade() {
        let mut tracker = ScrollTracker::new(1920, 1080, 2.5, 90, 1_500, 100);
        let mut existing = mk_block(71, 320.0, 500.0, 71);
        existing.created_at_ms = 0;
        existing.last_seen_ms = 1_000;
        tracker.blocks.push(existing);

        let scroll = MotionVector {
            dx: 0.0,
            dy: -40.0,
            confidence: 0.95,
            source: MotionSource::GpuOpticalFlow,
        };
        let _ = tracker.on_frame_with_scroll_activity(1_010, scroll, &[], false, true);
        let old_y = tracker.blocks()[0].rect.y;
        let mut strip_block = mk_block(0, 320.0, 900.0, 72);
        strip_block.source_text = "newly exposed line".into();
        strip_block.translated_text = "yeni görünen satır".into();
        strip_block.created_at_ms = 1_020;

        tracker.append_scroll_strip_blocks(1_020, vec![strip_block]);
        assert_eq!(tracker.blocks().len(), 2);
        let preserved = tracker.blocks().iter().find(|b| b.id == 71).unwrap();
        assert_eq!(preserved.rect.y, old_y);
        assert_eq!(preserved.created_at_ms, 0);
        let fade = (0.65 + 0.35 * (1_020u64.saturating_sub(preserved.created_at_ms) as f32 / 80.0))
            .clamp(0.65, 1.0);
        assert_eq!(fade, 1.0);
    }

    #[test]
    fn active_scroll_keeps_subpixel_deceleration_tail_without_deadband() {
        let mut tracker = ScrollTracker::new(1920, 1080, 2.5, 90, 1_500, 15_000);
        tracker.blocks.push(mk_block(1, 100.0, 500.0, 7));
        let deltas = [-5.0, -120.0, -0.4, 0.0];
        for (i, dy) in deltas.into_iter().enumerate() {
            let mv = if dy == 0.0 {
                MotionVector::ZERO
            } else {
                MotionVector {
                    dx: 0.0,
                    dy,
                    confidence: 0.95,
                    source: MotionSource::GpuOpticalFlow,
                }
            };
            let _ =
                tracker.on_frame_with_scroll_activity(100 + i as u64 * 16, mv, &[], false, true);
        }
        assert!((tracker.blocks()[0].rect.y - 374.6).abs() < 0.01);
    }

    #[test]
    fn unchanged_clean_frame_preserves_blocks_and_disarms_forced_full_scan_loop() {
        let mut tracker = ScrollTracker::new(1920, 1080, 2.5, 100, 1200, 15_000);
        assert_eq!(
            tracker.on_frame(10, MotionVector::ZERO, &[], false),
            ScanDecision::ScanFull
        );
        tracker.reconcile_scan_results(20, None, vec![mk_block(1, 300.0, 200.0, 1)]);

        tracker.force_full_rescan();
        tracker.discard_pending_dirty_changes(100);

        assert_eq!(tracker.blocks().len(), 1);
        assert_eq!(
            tracker.on_frame(150, MotionVector::ZERO, &[], false),
            ScanDecision::Skip,
            "a clean unchanged frame must settle the tracker until a new real update"
        );
        assert_eq!(tracker.blocks().len(), 1);
    }

    #[test]
    fn subtitle_mode_ignores_camera_motion_and_polls_subtitle_band_rapidly() {
        let mut tracker = ScrollTracker::new(1920, 1080, 2.5, 90, 2000, 15_000);
        tracker.set_subtitle_mode(true);

        let fast_camera_pan = MotionVector {
            dx: 48.0,
            dy: -36.0,
            confidence: 0.95,
            source: MotionSource::GpuOpticalFlow,
        };

        match tracker.on_frame(100, fast_camera_pan, &[], false) {
            ScanDecision::ScanRoi(roi) => {
                assert!(roi.y >= 700.0 && roi.bottom() <= 1080.0);
            }
            other => panic!("expected lower-band ScanRoi in subtitle mode, got {other:?}"),
        }

        tracker.reconcile_scan_results(100, None, vec![mk_block(1, 600.0, 920.0, 99)]);
        assert_eq!(
            tracker.on_frame(180, fast_camera_pan, &[], false),
            ScanDecision::Skip
        );
        assert!((tracker.blocks()[0].rect.x - 600.0).abs() < 1e-3);
        assert!((tracker.blocks()[0].rect.y - 920.0).abs() < 1e-3);

        assert!(matches!(
            tracker.on_frame(305, fast_camera_pan, &[], false),
            ScanDecision::ScanRoi(_)
        ));
    }

    #[test]
    fn transitive_dirty_rect_merge_when_j_lt_idx_never_panics() {
        // Reproduces the exact 2-cluster transitive merge (`idx == 1, j == 0`) that previously
        // caused an out-of-bounds panic when `idx` was not updated after `existing.remove(0)`.
        let mut clusters = vec![
            RectF::new(100.0, 100.0, 40.0, 20.0),
            RectF::new(260.0, 100.0, 40.0, 20.0),
        ];
        // Incoming bridge touches cluster 1 first (if reordered) or expands cluster 1 leftwards
        // to overlap cluster 0's merge halo.
        let bridge = [
            RectF::new(200.0, 100.0, 40.0, 20.0),
            RectF::new(150.0, 100.0, 40.0, 20.0),
        ];
        // Force `merged_idx = Some(1)` then transitive merge with `j = 0`:
        let mut clusters2 = vec![
            RectF::new(100.0, 100.0, 20.0, 20.0),
            RectF::new(200.0, 100.0, 20.0, 20.0),
        ];
        // Bridge lies at x=165..220: doesn't touch [100..120] (gap=45 <= 48? wait use gap=50)
        // Use merge_gap_px = 30.0: cluster 0 [100..120], cluster 1 [200..220].
        // Rect [135..205] has expanded [105..235] which touches cluster 0 first; instead put
        // cluster 0 at [100..120], cluster 1 at [180..200], incoming at [165..175]:
        // expanded [135..205] misses cluster 0 ([100..120], gap 15? no 135>120!) and hits cluster 1!
        // Cluster 1 becomes [165..200], wait expanded [135..230] still misses 120.
        // Incoming [140..175] with merge_gap_px=25: expanded [115..200] -> hits cluster 0 first.
        // Make incoming [160..175] with gap=20: expanded [140..195] misses cluster 0 [100..120],
        // hits cluster 1 [180..200] -> cluster 1 = [160..200]; then add [125..150] which hits
        // cluster 0 or make cluster 0 [100..145], cluster 1 [220..240], gap=30:
        // incoming [176..210]: expanded [146..240] -> misses cluster 0 (146 > 145!), hits cluster 1!
        // Cluster 1 grows to [176..240], probe [146..270] misses 145; wait if cluster 0 is [100..145]
        // and incoming is [175.5..210] with gap=30 -> expanded [145.5..240] misses 145, cluster 1 = [175.5..240].
        // Exact trigger: 3 clusters [0..20], [100..120], [200..220] with gap=30:
        // Step 1: incoming [151..180] (exp [121..210]) misses C1 (121>120), hits C2 -> C2=[151..220].
        // Actually even simpler: cluster 0 [100..120], cluster 1 [160..180], incoming [145..165] with gap=20:
        // expanded [125..185] misses C0 (125>120), hits C1 -> C1 becomes [145..180].
        // Still need probe of C1 to hit C0: C1=[145..180], probe=[125..200] misses 120.
        // Because `probe = existing[idx].expanded(g)` vs `r.expanded(g)`: `r` only makes C1 reach C0
        // if C1 ALREADY extended toward C0? No! If C0 is ABOVE and C1 is RIGHT, `r` spans Y to C1
        // and X to C0? YES! 2D rectangle!
        // C0 = (0, 0, 20, 20), C1 = (60, 60, 20, 20), gap = 20:
        // r = (0, 50, 50, 20): r.expanded(20) = (-20, 30, 90, 60) -> misses C0 (y: 30 > 20!),
        // hits C1 (x: 70 >= 60, y: 90 >= 60)! C1 = C1.union(r) = (0, 50, 80, 30)...
        // To hit C0 after union: C0 = (80, 0, 20, 20), C1 = (0, 60, 20, 20), r = (0, 0, 70, 50)? No.
        // C0 = (80, 0, 20, 20), C1 = (60, 50, 30, 20), r = (10, 25, 50, 35) with gap=15:
        // r.expanded(15) = (-5, 10, 80, 65) -> right=75 < 80 (misses C0!), hits C1 (x:75>=60, y:75>=50)!
        // C1.union(r) = (10, 25, 80, 45) -> right=90, top=25!
        // Now probe = C1.expanded(15) = (-5, 10, 110, 75) -> x:[-5..105], y:[10..85] HITS C0 (80..100, 0..20)!!
        let mut c2d = vec![
            RectF::new(80.0, 0.0, 20.0, 20.0),
            RectF::new(60.0, 50.0, 30.0, 20.0),
        ];
        cluster_dirty_rects(&mut c2d, &[RectF::new(10.0, 25.0, 50.0, 35.0)], 15.0, 12);
        assert_eq!(
            c2d.len(),
            1,
            "2D transitive merge must collapse cleanly into 1 cluster"
        );

        cluster_dirty_rects(&mut clusters, &bridge, 48.0, 12);
        cluster_dirty_rects(&mut clusters2, &bridge, 48.0, 12);
        assert_eq!(clusters.len(), 1);
        assert_eq!(clusters2.len(), 1);
    }

    #[test]
    fn dirty_rect_spatial_clustering_prevents_full_screen_explosion() {
        let mut tracker = ScrollTracker::new(1920, 1080, 2.5, 35, 800, 15_000);
        assert_eq!(
            tracker.on_frame(10, MotionVector::ZERO, &[], false),
            ScanDecision::ScanFull
        );

        // Two distant small rects: caret near top-left + taskbar clock at bottom-right.
        let dirty = [
            RectF::new(120.0, 100.0, 40.0, 24.0),
            RectF::new(1820.0, 1040.0, 80.0, 32.0),
        ];
        match tracker.on_frame(240, MotionVector::ZERO, &dirty, false) {
            ScanDecision::ScanRoi(roi) => {
                assert!(
                    roi.area() < 1920.0 * 1080.0 * 0.10,
                    "distant dirty rects must NOT merge into full-screen union, got {roi:?}"
                );
            }
            other => panic!("expected localized ScanRoi, got {other:?}"),
        }
    }

    #[test]
    fn static_idle_screen_performs_zero_redundant_scans() {
        let mut tracker = ScrollTracker::new(1920, 1080, 2.5, 35, 800, 15_000);
        assert_eq!(
            tracker.on_frame(10, MotionVector::ZERO, &[], false),
            ScanDecision::ScanFull
        );
        tracker.reconcile_scan_results(10, None, vec![mk_block(1, 200.0, 300.0, 11)]);

        // Simulate 10 seconds of completely static screen reading -> zero OCR scans!
        for step in 1..=100 {
            let t = 10 + step * 100;
            assert_eq!(
                tracker.on_frame(t, MotionVector::ZERO, &[], false),
                ScanDecision::Skip,
                "static screen must not re-OCR at t={t}ms"
            );
        }
        assert_eq!(tracker.blocks().len(), 1);
    }

    #[test]
    fn static_ocr_micro_jitter_is_frozen_without_shifting_or_resizing() {
        let mut tracker = ScrollTracker::new(1920, 1080, 2.5, 65, 1500, 15_000);
        assert_eq!(
            tracker.on_frame(10, MotionVector::ZERO, &[], false),
            ScanDecision::ScanFull
        );
        let mut base = mk_block(1, 300.0, 240.0, 42);
        base.rect = RectF::new(300.0, 240.0, 520.0, 84.0);
        base.avg_line_height = 19.0;
        base.max_expand_w = 560.0;
        base.max_expand_h = 110.0;
        tracker.reconcile_scan_results(10, None, vec![base.clone()]);

        // Simulate a static/dirty re-scan returning ±3 px position jitter and ±4 px size jitter.
        let mut jittered = base.clone();
        jittered.id = 0;
        jittered.rect = RectF::new(303.0, 237.5, 525.0, 87.5);
        jittered.avg_line_height = 20.5;
        jittered.max_expand_w = 566.0;
        jittered.max_expand_h = 114.0;
        tracker.reconcile_scan_results(300, None, vec![jittered]);

        assert_eq!(tracker.blocks().len(), 1);
        let locked = &tracker.blocks()[0];
        assert_eq!(locked.id, 1);
        assert!(
            (locked.rect.x - 300.0).abs() < 1e-4,
            "x must remain locked, got {}",
            locked.rect.x
        );
        assert!(
            (locked.rect.y - 240.0).abs() < 1e-4,
            "y must remain locked, got {}",
            locked.rect.y
        );
        assert!(
            (locked.rect.width - 520.0).abs() < 1e-4,
            "width must remain locked"
        );
        assert!(
            (locked.rect.height - 84.0).abs() < 1e-4,
            "height must remain locked"
        );
        assert!(
            (locked.avg_line_height - 19.0).abs() < 1e-4,
            "avg_line_height must remain locked"
        );
        assert!((locked.max_expand_w - 560.0).abs() < 1e-4);
        assert!((locked.max_expand_h - 110.0).abs() < 1e-4);
    }

    #[test]
    fn dirty_roi_expands_to_enclose_intersected_multiline_block() {
        let mut tracker = ScrollTracker::new(1920, 1080, 2.5, 35, 1500, 15_000);
        assert_eq!(
            tracker.on_frame(10, MotionVector::ZERO, &[], false),
            ScanDecision::ScanFull
        );
        let mut para = mk_block(1, 200.0, 300.0, 77);
        para.rect = RectF::new(200.0, 300.0, 600.0, 140.0);
        tracker.reconcile_scan_results(10, None, vec![para]);

        // Small hover/repaint dirty rect hits only the top-left corner of the 4-line paragraph.
        let small_dirty = [RectF::new(210.0, 305.0, 80.0, 24.0)];
        match tracker.on_frame(240, MotionVector::ZERO, &small_dirty, false) {
            ScanDecision::ScanRoi(roi) => {
                assert!(
                    roi.x <= 200.0
                        && roi.y <= 300.0
                        && roi.right() >= 800.0
                        && roi.bottom() >= 440.0,
                    "dirty ROI must enclose the entire intersected paragraph instead of slicing it, got {roi:?}"
                );
            }
            other => panic!("expected enclosing ScanRoi, got {other:?}"),
        }
    }

    #[test]
    fn sub_threshold_smooth_scroll_tail_triggers_post_scroll_resnap() {
        let mut tracker = ScrollTracker::new(1920, 1080, 3.5, 90, 2000, 15_000);
        assert_eq!(
            tracker.on_frame(10, MotionVector::ZERO, &[], false),
            ScanDecision::ScanFull
        );
        tracker.reconcile_scan_results(10, None, vec![mk_block(1, 200.0, 300.0, 99)]);

        // Three tiny -1.0px smooth-scroll micro-steps (each below velocity_threshold_px = 3.5).
        let micro = MotionVector {
            dx: 0.0,
            dy: -1.0,
            confidence: 1.0,
            source: MotionSource::GpuOpticalFlow,
        };
        assert_eq!(tracker.on_frame(30, micro, &[], false), ScanDecision::Skip);
        assert_eq!(tracker.on_frame(46, micro, &[], false), ScanDecision::Skip);
        assert_eq!(tracker.on_frame(62, micro, &[], false), ScanDecision::Skip);
        assert!(tracker.has_pending_rescan());

        // Still settling at +50ms -> Skip.
        assert_eq!(
            tracker.on_frame(112, MotionVector::ZERO, &[], false),
            ScanDecision::Skip
        );
        // After settle_delay_ms (90ms), only the newly exposed edge is scanned.
        assert!(matches!(
            tracker.on_frame(160, MotionVector::ZERO, &[], false),
            ScanDecision::ScanRoi(_)
        ));
    }

    #[test]
    fn strict_zombie_eviction_and_duplicate_block_suppression() {
        let mut tracker = ScrollTracker::new(1920, 1080, 2.5, 90, 2000, 15_000);
        let b1 = mk_block(1, 200.0, 200.0, 11);
        let b2 = mk_block(2, 200.0, 400.0, 22);
        tracker.reconcile_scan_results(10, None, vec![b1, b2]);
        assert_eq!(tracker.blocks().len(), 2);

        // Full viewport scan where old block #2 is gone -> immediately evicted (zero zombie!).
        let b1_updated = mk_block(0, 200.0, 200.0, 11);
        // Overlapping duplicate (`IoU > 0.35`) + drifted same-text duplicate must collapse to 1.
        let b1_overlap_dup = mk_block(0, 210.0, 205.0, 11);
        let b1_drifted_dup = mk_block(0, 200.0, 260.0, 11);
        tracker.reconcile_scan_results(200, None, vec![b1_updated, b1_overlap_dup, b1_drifted_dup]);
        assert_eq!(
            tracker.blocks().len(),
            1,
            "gone blocks must evict immediately and duplicates must collapse to 1"
        );
        assert_eq!(tracker.blocks()[0].source_hash, 11);
    }

    #[test]
    fn high_refresh_200hz_smooth_scroll_engages_velocity_gate_and_suppresses_post_scan_churn() {
        let mut tracker = ScrollTracker::new(1920, 1080, 2.5, 105, 1200, 15_000);
        assert_eq!(
            tracker.on_frame(10, MotionVector::ZERO, &[], false),
            ScanDecision::ScanFull
        );
        let mut initial = mk_block(1, 200.0, 300.0, 77);
        initial.rect = RectF::new(200.0, 300.0, 240.0, 20.0);
        initial.bg_color = RgbaColor::new(0.95, 0.95, 0.95, 1.0);
        tracker.reconcile_scan_results_with_comp(20, None, vec![initial], 0.0);

        // 200 Hz (5ms cadence) smooth scroll at -1.2 px/frame (= 240 px/s) must engage velocity gate!
        let step = MotionVector {
            dx: 0.0,
            dy: -1.2,
            confidence: 0.95,
            source: MotionSource::GpuOpticalFlow,
        };
        let scrollbar_dirty = [RectF::new(1900.0, 200.0, 16.0, 240.0)];
        assert_eq!(
            tracker.on_frame(100, step, &scrollbar_dirty, false),
            ScanDecision::Skip
        );
        assert_eq!(
            tracker.on_frame(105, step, &scrollbar_dirty, false),
            ScanDecision::Skip
        );
        assert!(
            tracker.is_scrolling(),
            "200 Hz -1.2px/5ms scroll (240 px/s) must engage velocity gate"
        );
        assert_eq!(
            tracker.on_frame(110, step, &scrollbar_dirty, false),
            ScanDecision::Skip
        );

        // After settle_delay_ms (105ms), fires one newly exposed edge-strip scan.
        assert!(matches!(
            tracker.on_frame(220, MotionVector::ZERO, &[], false),
            ScanDecision::ScanRoi(_)
        ));

        // While OCR is busy, a minor -3.0px smooth-scroll tail + scrollbar fade dirty rect arrive.
        let tail = MotionVector {
            dx: 0.0,
            dy: -3.0,
            confidence: 0.95,
            source: MotionSource::GpuOpticalFlow,
        };
        assert_eq!(
            tracker.on_frame(240, tail, &scrollbar_dirty, true),
            ScanDecision::Skip
        );

        // Scan completes at t=310ms with comp_shift_l1=3.0 already applied and drifted single-line snap
        // (IoU=0.0, cy_diff=28px): must preserve block ID, refresh stale bg_color (jumped > 12px)
        // so brown-desert -> white-bubble re-samples cleanly, AND suppress redundant re-scans!
        let mut snapped = mk_block(0, 200.0, 265.0, 77);
        snapped.rect = RectF::new(200.0, 265.0, 240.0, 20.0);
        tracker.reconcile_scan_results_with_comp(310, None, vec![snapped], 3.0);

        assert_eq!(tracker.blocks().len(), 1);
        assert_eq!(
            tracker.blocks()[0].id,
            1,
            "post-scroll snap must preserve block ID"
        );
        assert_eq!(
            tracker.blocks()[0].bg_color,
            RgbaColor::DARK_BG,
            "post-scroll snap > 12px must invalidate stale bg_color for fresh GPU sampling"
        );
        assert!(
            !tracker.has_pending_rescan(),
            "minor compensated tail must not queue a 2nd ScanFull"
        );

        // Immediately after scan completes (t=315..450ms), zero redundant ScanFull or ScanRoi!
        assert_eq!(
            tracker.on_frame(350, MotionVector::ZERO, &scrollbar_dirty, false),
            ScanDecision::Skip
        );
        assert_eq!(
            tracker.on_frame(450, MotionVector::ZERO, &[], false),
            ScanDecision::Skip
        );
    }

    #[test]
    fn sustained_steady_slow_downward_scroll_engages_scrolling_lock() {
        let mut tracker = ScrollTracker::new(1920, 1080, 2.5, 105, 1200, 15_000);
        assert_eq!(
            tracker.on_frame(10, MotionVector::ZERO, &[], false),
            ScanDecision::ScanFull
        );
        tracker.reconcile_scan_results_with_comp(
            20,
            None,
            vec![mk_block(1, 300.0, 500.0, 55)],
            0.0,
        );

        // Steady slow downward scroll at -0.55 px / 5ms (= 110 px/s, below 0.75px single-frame gate).
        let slow_step = MotionVector {
            dx: 0.0,
            dy: -0.55,
            confidence: 0.95,
            source: MotionSource::GpuOpticalFlow,
        };
        for i in 0..14u64 {
            assert_eq!(
                tracker.on_frame(100 + i * 5, slow_step, &[], false),
                ScanDecision::Skip
            );
        }
        assert!(
            tracker.is_scrolling(),
            "sustained steady slow downward scroll (>= 6px cumulative) must lock is_scrolling=true"
        );

        // Continuing scroll must scan newly exposed edge strips before the user stops scrolling.
        let cruise_step = MotionVector {
            dx: 0.0,
            dy: -1.5, // 300 px/s @ 200 Hz
            confidence: 0.95,
            source: MotionSource::GpuOpticalFlow,
        };
        let mut strip_scans = 0usize;
        for i in 0..200u64 {
            let t = 175 + i * 5;
            if let ScanDecision::ScanRoi(roi) = tracker.on_frame(t, cruise_step, &[], false) {
                strip_scans += 1;
                assert!(roi.height <= 320.0);
                assert!(
                    tracker.is_scrolling(),
                    "edge-strip scans must keep is_scrolling=true during active scrolling"
                );
            }
        }
        assert!(
            strip_scans >= 1,
            "continuous scroll must translate newly exposed text before motion stops"
        );
    }

    #[test]
    fn ultrawide_windowed_page_flip_during_ocr_busy_retains_dirty_and_fires_immediately() {
        // 21:9 Ultrawide monitor (3440x1440) with a narrow 900x1000 manga/PDF reader window
        // (~18% of monitor area). Must NOT rely on full-monitor percentages!
        let mut tracker = ScrollTracker::new(3440, 1440, 2.5, 105, 1200, 15_000);
        tracker.set_client_viewport_area(900.0 * 1000.0);

        assert_eq!(
            tracker.on_frame(10, MotionVector::ZERO, &[], false),
            ScanDecision::ScanFull
        );
        tracker.reconcile_scan_results_with_comp(
            20,
            None,
            vec![
                mk_block(1, 1300.0, 220.0, 101),
                mk_block(2, 1320.0, 520.0, 102),
                mk_block(3, 1350.0, 760.0, 103),
            ],
            0.0,
        );

        // User left-clicks to turn page while a previous OCR scan is still in flight (`ocr_busy=true`).
        // The dirty rect covers 600x800 (~9.7% of 3440x1440 monitor, but 53% of reader window &
        // 3/3 = 100% of existing blocks!). Must be retained as `pending_dirty_rescan`.
        let page_dirty = [RectF::new(1250.0, 150.0, 600.0, 800.0)];
        assert_eq!(
            tracker.on_frame(40, MotionVector::ZERO, &page_dirty, true),
            ScanDecision::Skip
        );

        // As soon as `ocr_busy` clears 10ms later, `pending_dirty_rescan` must fire IMMEDIATELY
        // with zero 180ms hover debounce!
        assert_eq!(
            tracker.on_frame(50, MotionVector::ZERO, &[], false),
            ScanDecision::ScanFull
        );
    }

    #[test]
    fn post_scroll_full_resnap_triggers_at_500px_or_flow_uncertainty() {
        let mut tracker = ScrollTracker::new(1920, 1080, 2.5, 50, 1500, 15_000);
        let _ = tracker.on_frame(10, MotionVector::ZERO, &[], false);
        tracker.reconcile_scan_results(10, None, vec![mk_block(1, 200.0, 300.0, 1)]);

        // Small clean scroll (~100px) must keep fast edge-strip ScanRoi (Regression Guard #2).
        let small_scroll = MotionVector {
            dx: 0.0,
            dy: -100.0,
            confidence: 0.95,
            source: MotionSource::GpuOpticalFlow,
        };
        let _ = tracker.on_frame(26, small_scroll, &[], false);
        assert!(matches!(
            tracker.on_frame(90, MotionVector::ZERO, &[], false),
            ScanDecision::ScanRoi(_)
        ));

        // Uncertainty flag forces ScanFull even after a short scroll.
        let _ = tracker.on_frame(110, small_scroll, &[], false);
        tracker.note_flow_uncertainty();
        assert_eq!(
            tracker.on_frame(180, MotionVector::ZERO, &[], false),
            ScanDecision::ScanFull
        );
    }

    #[test]
    fn slide_transition_waits_two_stable_frames_before_scanning() {
        let mut tracker = ScrollTracker::new(1920, 1080, 2.5, 50, 1500, 15_000);
        tracker.blocks.push(mk_block(1, 200.0, 300.0, 1));
        tracker.trigger_slide_transition(100);
        assert!(tracker.blocks().is_empty());
        // Still moving -> stay Skip and reset counter.
        assert_eq!(
            tracker.on_frame(116, MotionVector::ZERO, &[RectF::new(0.0, 0.0, 400.0, 400.0)], false),
            ScanDecision::Skip
        );
        // First quiet frame -> Skip.
        assert_eq!(
            tracker.on_frame(132, MotionVector::ZERO, &[], false),
            ScanDecision::Skip
        );
        // Second consecutive quiet frame -> ScanFull.
        assert_eq!(
            tracker.on_frame(148, MotionVector::ZERO, &[], false),
            ScanDecision::ScanFull
        );
    }

    #[test]
    fn translate_by_keeps_bubble_bounds_in_sync_and_strip_append_dedups_fragments() {
        let mut tracker = ScrollTracker::new(1920, 1080, 2.5, 50, 1500, 15_000);
        let mut frag = mk_block(1, 200.0, 500.0, 101);
        frag.rect = RectF::new(200.0, 500.0, 55.0, 24.0);
        frag.source_text = "HE'S".into();
        frag.translated_text = "o zaman".into();
        frag.bubble_bounds = Some(RectF::new(180.0, 480.0, 160.0, 140.0));
        tracker.reconcile_scan_results(10, None, vec![frag]);

        // Scroll shifts BOTH `rect` and `bubble_bounds` atomically by exact `(dx, dy)`.
        let scroll = MotionVector {
            dx: -12.0,
            dy: -85.0,
            confidence: 0.96,
            source: MotionSource::GpuOpticalFlow,
        };
        let _ = tracker.on_frame(26, scroll, &[], false);
        assert!((tracker.blocks()[0].rect.x - 188.0).abs() < 1e-3);
        assert!((tracker.blocks()[0].rect.y - 415.0).abs() < 1e-3);
        let bb = tracker.blocks()[0].bubble_bounds.expect("bubble_bounds retained");
        assert!((bb.x - 168.0).abs() < 1e-3);
        assert!((bb.y - 395.0).abs() < 1e-3);

        // Full bubble arriving on strip replaces the overlapping `"HE'S"` fragment with zero stacking.
        let mut full = mk_block(0, 184.0, 412.0, 202);
        full.scan_id = 2;
        full.rect = RectF::new(184.0, 412.0, 130.0, 96.0);
        full.source_text = "HE'S A LITTLE ON THE OVER-PROTECTIVE SIDE.".into();
        full.translated_text = "O biraz aşırı koruyucu tarafta.".into();
        full.bubble_bounds = Some(RectF::new(168.0, 395.0, 160.0, 140.0));
        tracker.append_scroll_strip_blocks(40, vec![full]);
        assert_eq!(tracker.blocks().len(), 1, "overlapping fragment must be deduplicated");
        assert_eq!(
            tracker.blocks()[0].translated_text,
            "O biraz aşırı koruyucu tarafta."
        );

        // A later clipped fragment overlapping the complete bubble must NOT overwrite or stack on it.
        let mut late_frag = mk_block(0, 186.0, 414.0, 303);
        late_frag.scan_id = 3;
        late_frag.rect = RectF::new(186.0, 414.0, 48.0, 22.0);
        late_frag.source_text = "HE'S".into();
        late_frag.translated_text = "o zaman".into();
        tracker.append_scroll_strip_blocks(56, vec![late_frag]);
        assert_eq!(tracker.blocks().len(), 1);
        assert_eq!(
            tracker.blocks()[0].translated_text,
            "O biraz aşırı koruyucu tarafta."
        );
    }

    #[test]
    fn unscanned_gaps_force_post_scroll_scan_full_and_apply_sampled_colors_updates_stale_color() {
        let mut tracker = ScrollTracker::new(1920, 1080, 2.5, 50, 1500, 15_000);
        let _ = tracker.on_frame(10, MotionVector::ZERO, &[], false);
        let mut blk = mk_block(1, 200.0, 300.0, 11);
        blk.bg_color = RgbaColor::new(0.08, 0.08, 0.08, 1.0); // stale wrong black box
        tracker.reconcile_scan_results(10, None, vec![blk]);

        // Scrolling while `ocr_busy == true` flags `viewport_has_unscanned_gaps`.
        let mv = MotionVector {
            dx: 0.0,
            dy: -120.0,
            confidence: 0.95,
            source: MotionSource::GpuOpticalFlow,
        };
        let _ = tracker.on_frame(26, mv, &[], true);
        assert!(tracker.has_unscanned_gaps());

        // `discard_pending_dirty_changes` must NOT erase the gap flag.
        tracker.discard_pending_dirty_changes(40);
        assert!(tracker.has_unscanned_gaps());

        // Post-scroll settle must force `ScanFull` even though scroll < 500 px.
        let _ = tracker.on_frame(56, mv, &[], true);
        assert_eq!(
            tracker.on_frame(140, MotionVector::ZERO, &[], false),
            ScanDecision::ScanFull
        );
        // Only a completed `ScanFull` clears `viewport_has_unscanned_gaps`.
        tracker.reconcile_scan_results(150, None, vec![mk_block(1, 200.0, 180.0, 11)]);
        assert!(!tracker.has_unscanned_gaps());

        // `apply_sampled_colors` must update an already-colored wrong dark box to fresh white.
        let white = RgbaColor::new(0.97, 0.97, 0.97, 1.0);
        tracker.blocks[0].bg_color = RgbaColor::new(0.08, 0.08, 0.08, 1.0);
        tracker.apply_sampled_colors(&[(white, RgbaColor::DARK_TEXT)], 1.0);
        assert!(
            tracker.blocks[0].bg_color.luminance() > 0.85,
            "rescan color update must replace stale dark bg: {:?}",
            tracker.blocks[0].bg_color
        );
    }

    #[test]
    fn post_scroll_resnap_updates_doc_y_index_and_slide_settle_ignores_caret_noise() {
        let mut tracker = ScrollTracker::new(1920, 1080, 2.5, 50, 1500, 15_000);
        tracker.set_viewport_rect(Some(RectF::new(100.0, 96.0, 1400.0, 920.0)));
        let _ = tracker.on_frame(10, MotionVector::ZERO, &[], false);
        tracker.reconcile_scan_results_full(10, None, true, vec![mk_block(1, 200.0, 300.0, 77)], 0.0);

        // Scroll slightly, then re-snap block 1 to exact y=245.0.
        let mv = MotionVector {
            dx: 0.0,
            dy: -50.0,
            confidence: 0.95,
            source: MotionSource::GpuOpticalFlow,
        };
        let _ = tracker.on_frame(26, mv, &[], false);
        tracker.reconcile_scan_results_full(
            100,
            Some(RectF::new(100.0, 96.0, 1400.0, 920.0)),
            true,
            vec![mk_block(1, 200.0, 245.0, 77)],
            0.0,
        );
        assert!(!tracker.has_unscanned_gaps());

        // Subsequent 10px scroll must shift from snapped 245.0 -> 235.0, NOT old drifted 250.0!
        let small_mv = MotionVector {
            dx: 0.0,
            dy: -10.0,
            confidence: 0.95,
            source: MotionSource::GpuOpticalFlow,
        };
        let _ = tracker.on_frame(116, small_mv, &[], false);
        assert!(
            (tracker.blocks()[0].rect.y - 235.0).abs() < 1e-2,
            "doc_y index must reflect post-scroll snap, got y={}",
            tracker.blocks()[0].rect.y
        );

        // Slide settle must ignore tiny 2x16 blinking cursor dirties and finish in 2 frames.
        tracker.trigger_slide_transition(200);
        assert!(tracker.is_in_slide_settle());
        let caret = [RectF::new(300.0, 300.0, 2.0, 16.0)];
        assert_eq!(
            tracker.on_frame(216, MotionVector::ZERO, &caret, false),
            ScanDecision::Skip
        );
        assert_eq!(
            tracker.on_frame(232, MotionVector::ZERO, &caret, false),
            ScanDecision::ScanFull
        );
        assert!(!tracker.is_in_slide_settle());
    }

    #[test]
    fn full_scan_with_scroll_tail_or_clipped_frontier_preserves_unscanned_gaps() {
        let mut tracker = ScrollTracker::new(1920, 1080, 2.5, 65, 1200, 15_000);
        let _ = tracker.on_frame(10, MotionVector::ZERO, &[], false);

        // Case 1: Significant scroll happened while `ScanFull` was in flight (`comp_shift_l1 = 140`).
        // Reconciling must NOT clear `viewport_has_unscanned_gaps`, and once scroll settles,
        // the tracker must trigger a full follow-up scan to cover the newly exposed half-page!
        tracker.reconcile_scan_results_full(
            120,
            None,
            true,
            vec![mk_block(1, 200.0, 120.0, 11)],
            140.0,
        );
        assert!(tracker.has_unscanned_gaps());
        assert_eq!(
            tracker.on_frame(220, MotionVector::ZERO, &[], false),
            ScanDecision::ScanFull
        );

        // Case 2: Edge-clipped bottom bubble was deferred right before `reconcile_scan_results_full`.
        tracker.note_clipped_scroll_block(RectF::new(200.0, 1065.0, 240.0, 24.0), -12.0);
        tracker.reconcile_scan_results_full(
            300,
            None,
            true,
            vec![mk_block(2, 200.0, 200.0, 22)],
            12.0,
        );
        assert!(tracker.has_unscanned_gaps());
        assert_eq!(
            tracker.on_frame(400, MotionVector::ZERO, &[], false),
            ScanDecision::ScanFull
        );
    }
}
