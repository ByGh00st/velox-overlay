use windows::Win32::Graphics::Direct2D::Common::D2D1_COLOR_F;
use windows::Win32::Graphics::DirectWrite::{
    DWRITE_PARAGRAPH_ALIGNMENT_CENTER, DWRITE_PARAGRAPH_ALIGNMENT_NEAR,
    DWRITE_TEXT_ALIGNMENT_CENTER, DWRITE_TEXT_ALIGNMENT_LEADING, DWRITE_TEXT_ALIGNMENT_TRAILING,
    DWRITE_TEXT_METRICS, DWRITE_WORD_WRAPPING_WHOLE_WORD, DWRITE_WORD_WRAPPING_WRAP,
    IDWriteTextLayout,
};

use crate::types::{RectF, RgbaColor, TrackedBlock};

/// Precomputes scroll-invariant `(max_expand_w, max_expand_h)` expansion budgets for every OCR
/// rectangle against ALL detected rectangles in the current scan (before streaming Wave 1
/// publishes), so Wave 1 and Wave 2+ render every block with bit-identical box size and font size.
pub(crate) fn compute_rect_neighbor_limits(
    rects: &[RectF],
    screen_w: f32,
    screen_h: f32,
) -> Vec<(f32, f32)> {
    let mut out = Vec::with_capacity(rects.len());
    for (i, &a) in rects.iter().enumerate() {
        if !a.is_valid() {
            out.push((0.0, 0.0));
            continue;
        }
        let mut max_right = (screen_w - 2.0).max(a.right());
        let mut max_bottom = (screen_h - 2.0).max(a.bottom());
        for (j, &b) in rects.iter().enumerate() {
            if i == j || !b.is_valid() {
                continue;
            }
            let horiz_overlap = a.x < b.right() - 2.0 && b.x < a.right() - 2.0;
            if horiz_overlap && b.y > a.y + 4.0 {
                let candidate_bot = (b.y - 2.0).max(a.bottom());
                if candidate_bot < max_bottom {
                    max_bottom = candidate_bot;
                }
            }
            let vert_overlap = a.y < b.bottom() - 2.0 && b.y < a.bottom() - 2.0;
            if vert_overlap && b.x > a.x + 8.0 {
                let candidate_right = (b.x - 4.0).max(a.right());
                if candidate_right < max_right {
                    max_right = candidate_right;
                }
            }
        }
        let is_narrow_bubble = a.width < a.height * 1.4;
        let w_ceiling = if is_narrow_bubble {
            (a.width * 1.7).max(280.0)
        } else {
            // OCR rectangles on prose are often only as wide as a short recognized fragment.
            // The previous `+80 px` floor let a 40–60 px fragment paint a long opaque streak
            // through the surrounding paragraph. Give translation a small breathing margin;
            // font fitting handles the rest inside the measured source bounds.
            a.width + (a.width * 0.45).clamp(18.0, 96.0)
        };
        let h_ceiling = (a.height * 2.4).max(a.height + 72.0);
        let max_expand_w = (max_right - a.x).max(a.width).min(w_ceiling);
        let max_expand_h = (max_bottom - a.y).max(a.height).min(h_ceiling);
        out.push((max_expand_w, max_expand_h));
    }
    out
}

/// Computes non-overlapping `(max_right, max_bottom)` expansion limits for every block against
/// all neighboring blocks AND any precomputed full-scan `max_expand_w/h` budget so dense
/// paragraphs & side-by-side columns never draw over each other or pop across streaming waves.
pub(crate) fn compute_neighbor_bounds(
    blocks: &[TrackedBlock],
    screen_w: f32,
    screen_h: f32,
) -> Vec<(f32, f32)> {
    let mut out = Vec::with_capacity(blocks.len());
    for (i, a) in blocks.iter().enumerate() {
        let mut max_right = screen_w - 2.0;
        let mut max_bottom = screen_h - 2.0;
        if a.max_expand_w > 0.0 && a.max_expand_w.is_finite() {
            max_right = max_right.min((a.rect.x + a.max_expand_w).max(a.rect.right()));
        }
        if a.max_expand_h > 0.0 && a.max_expand_h.is_finite() {
            max_bottom = max_bottom.min((a.rect.y + a.max_expand_h).max(a.rect.bottom()));
        }
        for (j, b) in blocks.iter().enumerate() {
            if i == j || b.translated_text.is_empty() || !b.rect.is_valid() {
                continue;
            }
            // Horizontal overlap check -> cap vertical expansion above lower neighbor `b`.
            let horiz_overlap = a.rect.x < b.rect.right() - 2.0 && b.rect.x < a.rect.right() - 2.0;
            if horiz_overlap && b.rect.y > a.rect.y + 4.0 {
                let candidate_bot = (b.rect.y - 2.0).max(a.rect.bottom());
                if candidate_bot < max_bottom {
                    max_bottom = candidate_bot;
                }
            }
            // Vertical overlap check -> cap rightward expansion before right-side neighbor `b`.
            let vert_overlap = a.rect.y < b.rect.bottom() - 2.0 && b.rect.y < a.rect.bottom() - 2.0;
            if vert_overlap && b.rect.x > a.rect.x + 8.0 {
                let candidate_right = (b.rect.x - 4.0).max(a.rect.right());
                if candidate_right < max_right {
                    max_right = candidate_right;
                }
            }
        }
        out.push((max_right, max_bottom));
    }
    out
}

#[inline]
pub(super) fn box_padding_for_height(raw_h: f32) -> (f32, f32) {
    if raw_h < 20.0 { (2.0, 1.0) } else { (2.5, 1.0) }
}

#[inline]
pub(super) fn source_font_size_cap(source_line_height: f32, configured_max: f32) -> f32 {
    configured_max.min(source_line_height.max(1.0) * 1.05)
}

#[inline]
pub(super) fn fitted_mask_height(
    source_union_height: f32,
    translated_layout_height: f32,
    allow_expand: bool,
    max: f32,
) -> f32 {
    if allow_expand {
        source_union_height.max(translated_layout_height).min(max)
    } else {
        source_union_height
    }
}

pub(super) fn measure_layout_extents(layout: &IDWriteTextLayout) -> (f32, f32) {
    let mut metrics = DWRITE_TEXT_METRICS::default();
    // SAFETY: `metrics` is a valid out-parameter struct for DirectWrite layout measurement.
    if unsafe { layout.GetMetrics(&mut metrics) }.is_err() {
        return (0.0, 0.0);
    }
    (metrics.widthIncludingTrailingWhitespace, metrics.height)
}

pub(super) fn layout_fits(layout: &IDWriteTextLayout, max_w: f32, max_h: f32) -> bool {
    let (w, h) = measure_layout_extents(layout);
    h <= max_h + 2.0 && w <= max_w + 4.0
}

/// Opaque replacement geometry covers the original source pixels and the measured DirectWrite
/// glyph extent. Horizontal expansion stops cleanly at neighboring columns without shrinking
/// below `source` itself.
pub(super) fn opaque_replacement_rect(
    source: RectF,
    text: RectF,
    max_right: f32,
    screen_w: f32,
    screen_h: f32,
) -> RectF {
    let mut union = source.union(text);
    let right_limit = max_right.min(screen_w - 1.0).max(source.right());
    union.width = (union.right().min(right_limit) - union.x).max(source.width.max(1.0));
    union.x = union.x.max(0.0);
    union.y = union.y.max(0.0);
    union.width = union.width.min((screen_w - union.x).max(1.0));
    union.height = union.height.min((screen_h - union.y).max(1.0));
    union
}

#[allow(clippy::too_many_arguments)]
pub(super) fn aligned_glyph_rect(
    draw_x: f32,
    draw_y: f32,
    avail_w: f32,
    avail_h: f32,
    measured_w: f32,
    measured_h: f32,
    manga_mode: bool,
    is_rtl: bool,
    is_multiline: bool,
) -> RectF {
    let gx = if manga_mode {
        draw_x + ((avail_w - measured_w) * 0.5).max(0.0)
    } else if is_rtl {
        draw_x + (avail_w - measured_w).max(0.0)
    } else {
        draw_x
    };
    let gy = if manga_mode || !is_multiline {
        draw_y + ((avail_h - measured_h) * 0.5).max(0.0)
    } else {
        draw_y
    };
    RectF::new(gx, gy, measured_w.max(0.0), measured_h.max(0.0))
}

#[inline]
pub(super) fn hysteresis_scroll_axis(target: f32, prev: i32) -> i32 {
    if (target - prev as f32).abs() < 0.65 {
        prev
    } else {
        target.round() as i32
    }
}

#[inline]
pub(super) fn opaque_replacement_background(color: RgbaColor) -> RgbaColor {
    RgbaColor::new(color.r, color.g, color.b, 1.0)
}

pub(super) fn manga_contrast_colors(bg: RgbaColor, _fg: RgbaColor) -> (RgbaColor, RgbaColor) {
    let luminance = 0.2126 * bg.r + 0.7152 * bg.g + 0.0722 * bg.b;
    if luminance < 0.28 {
        (
            RgbaColor::new(0.08, 0.08, 0.08, 1.0),
            RgbaColor::new(1.0, 1.0, 1.0, 1.0),
        )
    } else if luminance <= 0.70 {
        (
            RgbaColor::new(0.95, 0.95, 0.95, 1.0),
            RgbaColor::new(0.0, 0.0, 0.0, 1.0),
        )
    } else {
        (bg, RgbaColor::new(0.0, 0.0, 0.0, 1.0))
    }
}

pub(super) fn manga_corner_radius(width: f32, height: f32) -> f32 {
    (width.min(height) * 0.12).clamp(2.0, 6.0)
}

/// Smooth oval/capsule corner radius for speech bubbles whose interior walls were measured by
/// raycasting, preventing rectangular corners from poking outside curved manga balloons.
pub(super) fn manga_oval_corner_radius(width: f32, height: f32) -> f32 {
    (width.min(height) * 0.34).clamp(6.0, 28.0)
}

pub(super) fn manga_centered_width_limit(base: RectF, max_right: f32, screen_w: f32) -> f32 {
    let center_x = base.x + base.width * 0.5;
    let right_barrier = ((max_right - center_x) * 2.0).max(base.width);
    let left_screen_barrier = ((center_x - 4.0) * 2.0).max(base.width);
    (base.width * 1.6)
        .max(160.0)
        .min(right_barrier)
        .min(left_screen_barrier)
        .min((screen_w - 16.0).max(64.0))
        .max(base.width)
}

pub(super) fn text_alignment_for_mode(
    manga_mode: bool,
    is_rtl: bool,
) -> windows::Win32::Graphics::DirectWrite::DWRITE_TEXT_ALIGNMENT {
    if manga_mode {
        DWRITE_TEXT_ALIGNMENT_CENTER
    } else if is_rtl {
        DWRITE_TEXT_ALIGNMENT_TRAILING
    } else {
        DWRITE_TEXT_ALIGNMENT_LEADING
    }
}

pub(super) fn paragraph_alignment_for_mode(
    manga_mode: bool,
    is_multiline: bool,
) -> windows::Win32::Graphics::DirectWrite::DWRITE_PARAGRAPH_ALIGNMENT {
    if manga_mode || !is_multiline {
        DWRITE_PARAGRAPH_ALIGNMENT_CENTER
    } else {
        DWRITE_PARAGRAPH_ALIGNMENT_NEAR
    }
}

pub(super) fn word_wrapping_for_mode(
    manga_mode: bool,
) -> windows::Win32::Graphics::DirectWrite::DWRITE_WORD_WRAPPING {
    if manga_mode {
        DWRITE_WORD_WRAPPING_WHOLE_WORD
    } else {
        DWRITE_WORD_WRAPPING_WRAP
    }
}

pub(super) fn render_pass_order(block_count: usize) -> Vec<(usize, bool)> {
    (0..block_count)
        .map(|index| (index, true))
        .chain((0..block_count).map(|index| (index, false)))
        .collect()
}

pub(super) fn clamp_box_to_screen(rect: RectF, screen_w: f32, screen_h: f32) -> RectF {
    let x = rect.x.clamp(2.0, (screen_w - 20.0).max(2.0));
    let w = rect.width.min((screen_w - x - 2.0).max(16.0)).max(16.0);
    // Preserve negative `y` for blocks partially scrolled past the top edge so they remain
    // pixel-locked to underlying text and clip cleanly against `IDCompositionRectangleClip`.
    let (y, h) = if rect.y < 2.0 {
        let h = rect.height.min((screen_h - 4.0).max(12.0)).max(12.0);
        (rect.y.max(-h), h)
    } else {
        let y = rect.y.min((screen_h - 16.0).max(2.0));
        let h = rect.height.min((screen_h - y - 2.0).max(12.0)).max(12.0);
        (y, h)
    };
    RectF::new(x, y, w, h)
}

/// Anchors horizontal text strictly at `(base.x, base.y)` and expands rightward/downward
/// within screen bounds so small web/UI lines never jump left or creep over lines above.
pub(crate) fn expand_rect_anchored_clamped(
    base: RectF,
    new_w: f32,
    new_h: f32,
    screen_w: f32,
    screen_h: f32,
) -> RectF {
    let w = new_w.min((screen_w - 8.0).max(16.0)).max(16.0);
    let h = new_h.min((screen_h - 8.0).max(10.0)).max(10.0);
    let x = base.x.clamp(2.0, (screen_w - w - 2.0).max(2.0));
    let y = if base.y < 2.0 {
        base.y.max(-h)
    } else {
        base.y.clamp(2.0, (screen_h - h - 2.0).max(2.0))
    };
    RectF::new(x, y, w, h)
}

/// Expands `base` to `(new_w, new_h)` around its center while keeping all four edges
/// strictly inside `[4..screen_w-4, 4..screen_h-4]` (preventing off-edge clipping on manga panels).
pub(crate) fn expand_rect_centered_clamped(
    base: RectF,
    new_w: f32,
    new_h: f32,
    screen_w: f32,
    screen_h: f32,
) -> RectF {
    let w = new_w.min((screen_w - 8.0).max(16.0)).max(16.0);
    let h = new_h.min((screen_h - 8.0).max(12.0)).max(12.0);
    let cx = base.x + base.width * 0.5;
    let cy = base.y + base.height * 0.5;
    let x = (cx - w * 0.5).clamp(4.0, (screen_w - w - 4.0).max(4.0));
    let raw_y = cy - h * 0.5;
    // Preserve negative off-top scroll coordinates so partially scrolled manga bubbles glide off
    // smoothly under the viewport clip instead of detaching and piling up at `y = 4.0`.
    let y = if raw_y < 4.0 && base.y < 4.0 {
        raw_y.max(-h)
    } else {
        raw_y.clamp(4.0, (screen_h - h - 4.0).max(4.0))
    };
    RectF::new(x, y, w, h)
}

#[inline]
pub(super) fn to_d2d_color(c: RgbaColor, fade: f32) -> D2D1_COLOR_F {
    D2D1_COLOR_F {
        r: c.r.clamp(0.0, 1.0),
        g: c.g.clamp(0.0, 1.0),
        b: c.b.clamp(0.0, 1.0),
        a: (c.a * fade).clamp(0.0, 1.0),
    }
}

