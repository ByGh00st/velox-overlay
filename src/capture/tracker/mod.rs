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
mod tests;
