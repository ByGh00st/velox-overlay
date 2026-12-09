use std::sync::atomic::{AtomicU64, Ordering};

use crate::types::{MotionSource, MotionVector, RectF, RgbaColor, TrackedBlock};

static NEXT_BLOCK_ID: AtomicU64 = AtomicU64::new(1);

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum ScanDecision {
    /// Active scroll or no significant change — keep shifting blocks only.
    Skip,
    /// Frame has settled after motion or dirty update — scan this ROI.
    ScanRoi(RectF),
    /// Periodic full-screen reconciliation or first scan.
    ScanFull,
}

/// Coordinates motion integration, velocity gating, dirty-region scheduling, and
/// flicker-free reconciliation between tracked overlay blocks and fresh OCR outputs.
pub struct ScrollTracker {
    screen_w: f32,
    screen_h: f32,
    velocity_threshold_px: f32,
    settle_delay_ms: u64,
    idle_rescan_ms: u64,
    block_ttl_ms: u64,
    subtitle_mode: bool,

    is_scrolling: bool,
    pending_rescan_after_motion: bool,
    last_motion_ms: u64,
    last_scan_ms: u64,
    accumulated_dx: f32,
    accumulated_dy: f32,
    pending_dirty_union: Option<RectF>,

    blocks: Vec<TrackedBlock>,
}

impl ScrollTracker {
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
            velocity_threshold_px,
            settle_delay_ms,
            idle_rescan_ms,
            block_ttl_ms,
            subtitle_mode: false,
            is_scrolling: false,
            pending_rescan_after_motion: true,
            last_motion_ms: 0,
            last_scan_ms: 0,
            accumulated_dx: 0.0,
            accumulated_dy: 0.0,
            pending_dirty_union: None,
            blocks: Vec::new(),
        }
    }

    pub fn resize(&mut self, screen_w: u32, screen_h: u32) {
        self.screen_w = screen_w as f32;
        self.screen_h = screen_h as f32;
        self.blocks.clear();
        self.pending_rescan_after_motion = true;
    }

    pub fn force_full_rescan(&mut self) {
        self.pending_rescan_after_motion = true;
        self.pending_dirty_union = None;
        self.last_scan_ms = 0;
    }

    pub fn clear_blocks(&mut self) {
        self.blocks.clear();
    }

    /// Toggles Cinema & Game Subtitle Mode: decouples OCR from scene/camera motion and polls
    /// the lower subtitle band rapidly (~200 ms) so fullscreen games and movies stay synchronized.
    pub fn set_subtitle_mode(&mut self, enabled: bool) {
        if self.subtitle_mode != enabled {
            self.subtitle_mode = enabled;
            self.blocks.clear();
            self.is_scrolling = false;
            self.pending_rescan_after_motion = false;
            self.pending_dirty_union = None;
            self.accumulated_dx = 0.0;
            self.accumulated_dy = 0.0;
            self.last_scan_ms = 0;
        }
    }

    /// Default lower-third centered subtitle band for fullscreen movies and games when no
    /// custom `Ctrl+Alt+S` capture region is locked.
    pub fn default_subtitle_band(screen_w: f32, screen_h: f32) -> RectF {
        RectF::new(
            (screen_w * 0.06).floor(),
            (screen_h * 0.68).floor(),
            (screen_w * 0.88).ceil().max(64.0),
            (screen_h * 0.30).ceil().max(48.0),
        )
    }

    pub fn blocks(&self) -> &[TrackedBlock] {
        &self.blocks
    }

    pub fn blocks_mut(&mut self) -> &mut [TrackedBlock] {
        &mut self.blocks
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
        // Cinema & Game Subtitle Mode: video backgrounds and 3D game cameras move continuously,
        // so bypass scroll-velocity suppression and poll the subtitle band rapidly (~200 ms).
        if self.subtitle_mode {
            let subtitle_ttl = self.block_ttl_ms.min(4_500);
            self.blocks
                .retain(|b| now_ms.saturating_sub(b.last_seen_ms) <= subtitle_ttl);

            if ocr_busy {
                return ScanDecision::Skip;
            }
            const SUBTITLE_POLL_MS: u64 = 200;
            if self.last_scan_ms == 0 || now_ms.saturating_sub(self.last_scan_ms) >= SUBTITLE_POLL_MS
            {
                self.last_scan_ms = now_ms;
                return ScanDecision::ScanRoi(Self::default_subtitle_band(
                    self.screen_w,
                    self.screen_h,
                ));
            }
            return ScanDecision::Skip;
        }

        // Record any non-empty dirty rects from DXGI.
        for &r in dirty_rects {
            if r.is_valid() {
                self.pending_dirty_union = Some(match self.pending_dirty_union {
                    Some(existing) => existing.union(r),
                    None => r,
                });
            }
        }

        // Shift tracked blocks immediately on motion for 60-144Hz visual lock.
        let mag = motion.magnitude_l1();
        if motion.source != MotionSource::None && mag >= 0.5 && motion.dx.is_finite() && motion.dy.is_finite() {
            self.shift_blocks(motion.dx, motion.dy);
            self.accumulated_dx += motion.dx;
            self.accumulated_dy += motion.dy;
        }

        // Velocity Gate: pause OCR during active scrolling to avoid motion-blur churn.
        if mag >= self.velocity_threshold_px {
            self.is_scrolling = true;
            self.pending_rescan_after_motion = true;
            self.last_motion_ms = now_ms;
            return ScanDecision::Skip;
        }

        // Expire stale blocks that haven't been re-observed within TTL.
        self.blocks
            .retain(|b| now_ms.saturating_sub(b.last_seen_ms) <= self.block_ttl_ms);

        if ocr_busy {
            return ScanDecision::Skip;
        }

        // First scan immediately on startup.
        if self.last_scan_ms == 0 {
            self.last_scan_ms = now_ms;
            self.pending_rescan_after_motion = false;
            self.pending_dirty_union = None;
            self.accumulated_dx = 0.0;
            self.accumulated_dy = 0.0;
            return ScanDecision::ScanFull;
        }

        // Post-scroll settle check.
        if self.pending_rescan_after_motion {
            if now_ms.saturating_sub(self.last_motion_ms) < self.settle_delay_ms {
                return ScanDecision::Skip;
            }
            self.is_scrolling = false;
            self.pending_rescan_after_motion = false;
            self.last_scan_ms = now_ms;

            let roi = self.compute_post_scroll_roi();
            self.accumulated_dx = 0.0;
            self.accumulated_dy = 0.0;
            self.pending_dirty_union = None;
            return roi;
        }

        // Dirty-rect driven localized scan (e.g. hover tooltip, new chat line, tab switch).
        if let Some(dirty) = self.pending_dirty_union.take() {
            if now_ms.saturating_sub(self.last_scan_ms) >= self.settle_delay_ms {
                self.last_scan_ms = now_ms;
                let expanded = dirty.expanded(24.0, 24.0);
                if let Some(clamped) = expanded.clamp_to_bounds(self.screen_w, self.screen_h) {
                    let screen_area = (self.screen_w * self.screen_h).max(1.0);
                    if clamped.area() / screen_area > 0.55 {
                        return ScanDecision::ScanFull;
                    }
                    return ScanDecision::ScanRoi(clamped);
                }
            } else {
                // Re-queue until settle interval passes.
                self.pending_dirty_union = Some(dirty);
            }
        }

        // Periodic full verification when idle.
        if now_ms.saturating_sub(self.last_scan_ms) >= self.idle_rescan_ms {
            self.last_scan_ms = now_ms;
            return ScanDecision::ScanFull;
        }

        ScanDecision::Skip
    }

    fn compute_post_scroll_roi(&self) -> ScanDecision {
        // Large displacement (page jump / tab switch) -> full rescan.
        if self.accumulated_dy.abs() > self.screen_h * 0.45
            || self.accumulated_dx.abs() > self.screen_w * 0.35
        {
            return ScanDecision::ScanFull;
        }

        // Vertical scroll: scan only the newly revealed strip (+ generous overlap margin).
        let margin = 80.0;
        if self.accumulated_dy < -self.velocity_threshold_px {
            // Content moved UP -> new content revealed at BOTTOM.
            let strip_h = (self.accumulated_dy.abs() + margin).min(self.screen_h);
            let roi = RectF::new(0.0, (self.screen_h - strip_h).max(0.0), self.screen_w, strip_h);
            return ScanDecision::ScanRoi(roi);
        }
        if self.accumulated_dy > self.velocity_threshold_px {
            // Content moved DOWN -> new content revealed at TOP.
            let strip_h = (self.accumulated_dy.abs() + margin).min(self.screen_h);
            let roi = RectF::new(0.0, 0.0, self.screen_w, strip_h);
            return ScanDecision::ScanRoi(roi);
        }

        ScanDecision::ScanFull
    }

    /// Translates all active overlay blocks by `(dx, dy)` and drops blocks scrolled off-screen.
    fn shift_blocks(&mut self, dx: f32, dy: f32) {
        let w = self.screen_w;
        let h = self.screen_h;
        self.blocks.retain_mut(|block| {
            let shifted = block.rect.translated(dx, dy);
            // Keep block as long as it still overlaps the visible monitor.
            let visible = shifted.right() > 4.0
                && shifted.x < w - 4.0
                && shifted.bottom() > 4.0
                && shifted.y < h - 4.0;
            if visible {
                block.rect = shifted;
                true
            } else {
                false
            }
        });
    }

    /// Reconciles freshly translated blocks from `scanned_roi` with existing tracked blocks.
    /// Blocks outside `scanned_roi` remain untouched; matching blocks preserve their ID and fade state.
    pub fn reconcile_scan_results(
        &mut self,
        now_ms: u64,
        scanned_roi: Option<RectF>,
        new_blocks: Vec<TrackedBlock>,
    ) {
        let roi = scanned_roi.unwrap_or_else(|| RectF::new(0.0, 0.0, self.screen_w, self.screen_h));

        // Preserve existing blocks that sit mostly outside the scanned ROI.
        let mut kept: Vec<TrackedBlock> = Vec::with_capacity(self.blocks.len() + new_blocks.len());
        let mut inside_roi_old: Vec<TrackedBlock> = Vec::new();

        for old in self.blocks.drain(..) {
            let inter_area = old.rect.intersection(roi).map_or(0.0, RectF::area);
            let overlap_frac = inter_area / old.rect.area().max(1.0);
            if overlap_frac < 0.50 {
                kept.push(old);
            } else {
                inside_roi_old.push(old);
            }
        }

        for mut incoming in new_blocks {
            // Try matching against an existing block in the ROI to avoid fade-in flicker.
            let matched = inside_roi_old.iter().find(|old| {
                old.source_hash == incoming.source_hash && old.rect.iou(incoming.rect) >= 0.20
            });
            if let Some(prev) = matched {
                incoming.id = prev.id;
                incoming.created_at_ms = prev.created_at_ms;
                // Keep sampled colors until GPU color sampler updates them.
                if incoming.bg_color == RgbaColor::DARK_BG {
                    incoming.bg_color = prev.bg_color;
                    incoming.fg_color = prev.fg_color;
                }
            } else if incoming.id == 0 {
                incoming.id = NEXT_BLOCK_ID.fetch_add(1, Ordering::Relaxed);
                incoming.created_at_ms = now_ms;
            }
            incoming.last_seen_ms = now_ms;
            kept.push(incoming);
        }

        self.blocks = kept;
    }

    /// Applies updated GPU-sampled perimeter background and interior foreground colors.
    pub fn apply_sampled_colors(&mut self, colors: &[(RgbaColor, RgbaColor)], mask_opacity: f32) {
        for (block, &(raw_bg, raw_fg)) in self.blocks.iter_mut().zip(colors.iter()) {
            let bg = RgbaColor::new(raw_bg.r, raw_bg.g, raw_bg.b, mask_opacity);
            let fg = RgbaColor::ensure_contrast(raw_fg, bg);
            block.bg_color = bg;
            block.fg_color = fg;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mk_block(id: u64, x: f32, y: f32, hash: u64) -> TrackedBlock {
        TrackedBlock {
            id,
            rect: RectF::new(x, y, 200.0, 30.0),
            source_hash: hash,
            source_text: "Hello".to_string(),
            translated_text: "Merhaba".to_string(),
            bg_color: RgbaColor::DARK_BG,
            fg_color: RgbaColor::LIGHT_TEXT,
            avg_line_height: 20.0,
            created_at_ms: 100,
            last_seen_ms: 100,
            hwnd: 0,
        }
    }

    #[test]
    fn velocity_gate_pauses_ocr_during_scroll_and_scans_revealed_strip() {
        let mut tracker = ScrollTracker::new(1920, 1080, 2.5, 90, 1500, 15_000);

        // Startup -> full scan.
        assert_eq!(
            tracker.on_frame(100, MotionVector::ZERO, &[], false),
            ScanDecision::ScanFull
        );

        tracker.reconcile_scan_results(100, None, vec![mk_block(1, 100.0, 300.0, 42)]);

        // Active upward scroll (content moves up by -60px each frame) -> OCR skipped, block shifts.
        let scroll = MotionVector {
            dx: 0.0,
            dy: -60.0,
            confidence: 0.9,
            source: MotionSource::GpuOpticalFlow,
        };
        assert_eq!(tracker.on_frame(116, scroll, &[], false), ScanDecision::Skip);
        assert_eq!(tracker.on_frame(132, scroll, &[], false), ScanDecision::Skip);
        assert!((tracker.blocks()[0].rect.y - 180.0).abs() < 1e-3);

        // Motion stops, before 90ms settle -> still Skip.
        assert_eq!(
            tracker.on_frame(180, MotionVector::ZERO, &[], false),
            ScanDecision::Skip
        );

        // After 90ms settle -> localized bottom strip ROI scan!
        match tracker.on_frame(230, MotionVector::ZERO, &[], false) {
            ScanDecision::ScanRoi(roi) => {
                assert!(roi.y > 700.0, "expected bottom strip ROI, got {roi:?}");
                assert!((roi.bottom() - 1080.0).abs() < 1.0);
            }
            other => panic!("expected ScanRoi at bottom strip, got {other:?}"),
        }
    }

    #[test]
    fn offscreen_blocks_are_clipped_on_scroll() {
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
        assert!(tracker.blocks().is_empty());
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

        // First frame immediately scans the lower subtitle band even during fast motion.
        match tracker.on_frame(100, fast_camera_pan, &[], false) {
            ScanDecision::ScanRoi(roi) => {
                assert!(roi.y >= 700.0 && roi.bottom() <= 1080.0);
            }
            other => panic!("expected lower-band ScanRoi in subtitle mode, got {other:?}"),
        }

        // Active subtitle block stays anchored despite camera panning.
        tracker.reconcile_scan_results(100, None, vec![mk_block(1, 600.0, 920.0, 99)]);
        assert_eq!(
            tracker.on_frame(180, fast_camera_pan, &[], false),
            ScanDecision::Skip
        );
        assert!((tracker.blocks()[0].rect.x - 600.0).abs() < 1e-3);
        assert!((tracker.blocks()[0].rect.y - 920.0).abs() < 1e-3);

        // After 200ms cadence -> next subtitle band scan fires immediately.
        assert!(matches!(
            tracker.on_frame(305, fast_camera_pan, &[], false),
            ScanDecision::ScanRoi(_)
        ));
    }
}
