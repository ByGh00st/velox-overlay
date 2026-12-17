use std::sync::atomic::{AtomicU64, Ordering};

/// Axis-aligned rectangle in physical screen pixel coordinates.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct RectF {
    pub x: f32,
    pub y: f32,
    pub width: f32,
    pub height: f32,
}

impl RectF {
    #[inline]
    pub const fn new(x: f32, y: f32, width: f32, height: f32) -> Self {
        Self {
            x,
            y,
            width,
            height,
        }
    }

    #[inline]
    pub fn right(self) -> f32 {
        self.x + self.width
    }

    #[inline]
    pub fn bottom(self) -> f32 {
        self.y + self.height
    }

    #[inline]
    pub fn area(self) -> f32 {
        if self.width <= 0.0 || self.height <= 0.0 {
            0.0
        } else {
            self.width * self.height
        }
    }

    #[inline]
    pub fn is_valid(self) -> bool {
        self.x.is_finite()
            && self.y.is_finite()
            && self.width.is_finite()
            && self.height.is_finite()
            && self.width > 1.0
            && self.height > 1.0
    }

    #[inline]
    pub fn translated(self, dx: f32, dy: f32) -> Self {
        if !dx.is_finite() || !dy.is_finite() {
            return self;
        }
        Self {
            x: self.x + dx,
            y: self.y + dy,
            width: self.width,
            height: self.height,
        }
    }

    #[inline]
    pub fn expanded(self, pad_x: f32, pad_y: f32) -> Self {
        Self {
            x: self.x - pad_x,
            y: self.y - pad_y,
            width: (self.width + pad_x * 2.0).max(0.0),
            height: (self.height + pad_y * 2.0).max(0.0),
        }
    }

    #[inline]
    pub fn clamp_to_bounds(self, max_w: f32, max_h: f32) -> Option<Self> {
        let left = self.x.clamp(0.0, max_w);
        let top = self.y.clamp(0.0, max_h);
        let right = self.right().clamp(0.0, max_w);
        let bottom = self.bottom().clamp(0.0, max_h);
        let w = right - left;
        let h = bottom - top;
        if w > 1.0 && h > 1.0 {
            Some(Self::new(left, top, w, h))
        } else {
            None
        }
    }

    #[inline]
    pub fn union(self, other: Self) -> Self {
        let left = self.x.min(other.x);
        let top = self.y.min(other.y);
        let right = self.right().max(other.right());
        let bottom = self.bottom().max(other.bottom());
        Self::new(left, top, (right - left).max(0.0), (bottom - top).max(0.0))
    }

    #[inline]
    pub fn intersection(self, other: Self) -> Option<Self> {
        let left = self.x.max(other.x);
        let top = self.y.max(other.y);
        let right = self.right().min(other.right());
        let bottom = self.bottom().min(other.bottom());
        let w = right - left;
        let h = bottom - top;
        if w > 0.0 && h > 0.0 {
            Some(Self::new(left, top, w, h))
        } else {
            None
        }
    }

    #[inline]
    pub fn iou(self, other: Self) -> f32 {
        let inter = self.intersection(other).map_or(0.0, Self::area);
        if inter <= 0.0 {
            return 0.0;
        }
        let denom = self.area() + other.area() - inter;
        if denom <= 0.0 { 0.0 } else { inter / denom }
    }
}

/// Normalized sRGB color in [0.0, 1.0].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RgbaColor {
    pub r: f32,
    pub g: f32,
    pub b: f32,
    pub a: f32,
}

impl RgbaColor {
    pub const DARK_BG: Self = Self::new(0.09, 0.10, 0.12, 0.95);
    pub const LIGHT_TEXT: Self = Self::new(0.9529, 0.9569, 0.9647, 1.0); // #F3F4F6
    pub const DARK_TEXT: Self = Self::new(0.0667, 0.0667, 0.0667, 1.0); // #111111

    #[inline]
    pub const fn new(r: f32, g: f32, b: f32, a: f32) -> Self {
        Self { r, g, b, a }
    }

    #[inline]
    pub fn from_bgra_u8(b: u8, g: u8, r: u8, a: u8) -> Self {
        Self {
            r: f32::from(r) / 255.0,
            g: f32::from(g) / 255.0,
            b: f32::from(b) / 255.0,
            a: f32::from(a) / 255.0,
        }
    }

    /// Relative luminance per WCAG 2.1.
    #[inline]
    pub fn luminance(self) -> f32 {
        fn linearize(c: f32) -> f32 {
            let c = c.clamp(0.0, 1.0);
            if c <= 0.03928 {
                c / 12.92
            } else {
                ((c + 0.055) / 1.055).powf(2.4)
            }
        }
        0.2126 * linearize(self.r) + 0.7152 * linearize(self.g) + 0.0722 * linearize(self.b)
    }

    /// WCAG contrast ratio in [1.0, 21.0].
    #[inline]
    pub fn contrast_ratio(self, other: Self) -> f32 {
        let l1 = self.luminance();
        let l2 = other.luminance();
        let (hi, lo) = if l1 >= l2 { (l1, l2) } else { (l2, l1) };
        (hi + 0.05) / (lo + 0.05)
    }

    /// Ensures the foreground color achieves at least WCAG AA (4.5:1) contrast against `bg`,
    /// while snapping low-chroma or ClearType-tinted near-neutral ink cleanly to `#111111` (light
    /// background) or `#F3F4F6` (dark background) and preserving genuine saturated links/headings.
    #[inline]
    pub fn ensure_contrast(fg: Self, bg: Self) -> Self {
        let cmax = fg.r.max(fg.g).max(fg.b);
        let cmin = fg.r.min(fg.g).min(fg.b);
        let chroma = cmax - cmin;
        let bg_is_light = bg.luminance() > 0.36;

        // Snap low-chroma / ClearType-fringed near-neutral ink directly to crisp neutral ink.
        let candidate = if chroma < 0.18 {
            if bg_is_light {
                Self::DARK_TEXT
            } else {
                Self::LIGHT_TEXT
            }
        } else {
            Self::new(fg.r, fg.g, fg.b, 1.0)
        };

        if candidate.contrast_ratio(bg) >= 4.5 {
            return candidate;
        }
        let light_ratio = Self::LIGHT_TEXT.contrast_ratio(bg);
        let dark_ratio = Self::DARK_TEXT.contrast_ratio(bg);
        if light_ratio >= dark_ratio {
            Self::LIGHT_TEXT
        } else {
            Self::DARK_TEXT
        }
    }
}

impl Default for RgbaColor {
    fn default() -> Self {
        Self::DARK_BG
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MotionSource {
    None,
    DwmMoveRect,
    GpuOpticalFlow,
    WinEventHook,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MotionVector {
    pub dx: f32,
    pub dy: f32,
    pub confidence: f32,
    pub source: MotionSource,
}

impl MotionVector {
    pub const ZERO: Self = Self {
        dx: 0.0,
        dy: 0.0,
        confidence: 1.0,
        source: MotionSource::None,
    };

    #[inline]
    pub fn magnitude_l1(self) -> f32 {
        self.dx.abs() + self.dy.abs()
    }
}

#[derive(Debug, Clone)]
pub struct OcrWord {
    pub text: String,
    pub rect: RectF,
}

#[derive(Debug, Clone)]
pub struct OcrLine {
    pub text: String,
    pub rect: RectF,
    pub words: Vec<OcrWord>,
}

#[derive(Debug, Clone)]
pub struct TextBlock {
    pub source_text: String,
    pub source_hash: u64,
    pub rect: RectF,
    pub line_count: usize,
    pub avg_line_height: f32,
}

#[derive(Debug, Clone)]
pub struct TrackedBlock {
    pub id: u64,
    pub rect: RectF,
    pub source_hash: u64,
    pub source_text: String,
    pub translated_text: String,
    pub bg_color: RgbaColor,
    pub fg_color: RgbaColor,
    pub avg_line_height: f32,
    /// Precomputed scroll-invariant maximum expansion width relative to `rect.x` against ALL
    /// detected OCR blocks on screen (`0.0` = compute dynamically from `scene.blocks`).
    /// Prevents Wave-1 blocks from resizing/re-wrapping when Wave-2 neighbors arrive.
    pub max_expand_w: f32,
    /// Precomputed scroll-invariant maximum expansion height relative to `rect.y` against ALL
    /// detected OCR blocks on screen (`0.0` = compute dynamically from `scene.blocks`).
    pub max_expand_h: f32,
    pub created_at_ms: u64,
    pub last_seen_ms: u64,
    pub hwnd: isize,
}

/// Cache-line aligned immutable scene snapshot consumed lock-free by the render thread.
#[repr(align(64))]
#[derive(Debug, Clone)]
pub struct OverlayScene {
    pub generation: u64,
    pub enabled: bool,
    pub paused: bool,
    pub screen_width: u32,
    pub screen_height: u32,
    pub now_ms: u64,
    /// Cumulative scroll position baked into `blocks` at publish time so the render thread
    /// can compute the exact delta `(live_scroll - baked_scroll)` without race-induced drops.
    pub baked_scroll_x: f32,
    pub baked_scroll_y: f32,
    pub blocks: Vec<TrackedBlock>,
}

impl Default for OverlayScene {
    fn default() -> Self {
        Self {
            generation: 0,
            enabled: true,
            paused: false,
            screen_width: 1920,
            screen_height: 1080,
            now_ms: 0,
            baked_scroll_x: 0.0,
            baked_scroll_y: 0.0,
            blocks: Vec::new(),
        }
    }
}

/// Lock-free atomic telemetry counters shared with the tray/status surface.
#[repr(align(64))]
#[derive(Debug, Default)]
pub struct TelemetryCounters {
    pub render_fps_x10: AtomicU64,
    pub last_flow_us: AtomicU64,
    pub last_ocr_ms: AtomicU64,
    pub last_nmt_ms: AtomicU64,
    pub cache_hits: AtomicU64,
    pub cache_misses: AtomicU64,
    pub active_blocks: AtomicU64,
}

impl TelemetryCounters {
    pub fn snapshot(&self) -> TelemetrySnapshot {
        TelemetrySnapshot {
            render_fps: self.render_fps_x10.load(Ordering::Relaxed) as f32 / 10.0,
            last_flow_us: self.last_flow_us.load(Ordering::Relaxed),
            last_ocr_ms: self.last_ocr_ms.load(Ordering::Relaxed),
            last_nmt_ms: self.last_nmt_ms.load(Ordering::Relaxed),
            cache_hits: self.cache_hits.load(Ordering::Relaxed),
            cache_misses: self.cache_misses.load(Ordering::Relaxed),
            active_blocks: self.active_blocks.load(Ordering::Relaxed),
        }
    }
}

#[derive(Debug, Clone, Copy, Default)]
pub struct TelemetrySnapshot {
    pub render_fps: f32,
    pub last_flow_us: u64,
    pub last_ocr_ms: u64,
    pub last_nmt_ms: u64,
    pub cache_hits: u64,
    pub cache_misses: u64,
    pub active_blocks: u64,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rect_geometry_and_clamping() {
        let a = RectF::new(10.0, 20.0, 100.0, 40.0);
        let b = a.translated(50.0, 0.0);
        let inter = a.intersection(b).expect("must intersect");
        assert!((inter.width - 50.0).abs() < 1e-4);
        assert!((inter.height - 40.0).abs() < 1e-4);
        assert!((a.iou(b) - (2000.0 / 6000.0)).abs() < 1e-4);

        let offscreen = RectF::new(-200.0, 10.0, 100.0, 20.0);
        assert!(offscreen.clamp_to_bounds(1920.0, 1080.0).is_none());

        let partial = RectF::new(1870.0, 10.0, 100.0, 20.0);
        let clamped = partial
            .clamp_to_bounds(1920.0, 1080.0)
            .expect("partial visible");
        assert!((clamped.width - 50.0).abs() < 1e-4);
    }

    #[test]
    fn wcag_contrast_enforces_readability() {
        let dark_bg = RgbaColor::new(0.08, 0.09, 0.11, 1.0);
        let bad_fg = RgbaColor::new(0.15, 0.16, 0.18, 1.0);
        let fixed = RgbaColor::ensure_contrast(bad_fg, dark_bg);
        assert!(fixed.contrast_ratio(dark_bg) >= 4.5);

        let white_bg = RgbaColor::new(0.97, 0.97, 0.97, 1.0);
        let fixed_light = RgbaColor::ensure_contrast(RgbaColor::LIGHT_TEXT, white_bg);
        assert!(fixed_light.contrast_ratio(white_bg) >= 4.5);
    }
}
