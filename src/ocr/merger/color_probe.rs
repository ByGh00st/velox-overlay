use super::FrameBgra;
use crate::types::{RectF, RgbaColor};

#[inline]
fn sample_rgb(frame: FrameBgra<'_>, sx_screen: f32, sy_screen: f32) -> Option<(f32, f32, f32)> {
    let lx = (sx_screen - frame.roi_offset_x).round() as isize;
    let ly = (sy_screen - frame.roi_offset_y).round() as isize;
    if lx < 0 || ly < 0 || lx >= frame.width as isize || ly >= frame.height as isize {
        return None;
    }
    let idx = (ly as usize * frame.width as usize + lx as usize) * 4;
    let b = f32::from(frame.pixels[idx]) / 255.0;
    let g = f32::from(frame.pixels[idx + 1]) / 255.0;
    let r = f32::from(frame.pixels[idx + 2]) / 255.0;
    Some((r, g, b))
}

#[inline]
fn sample_luma(frame: FrameBgra<'_>, sx_screen: f32, sy_screen: f32) -> Option<f32> {
    sample_rgb(frame, sx_screen, sy_screen).map(|(r, g, b)| 0.2126 * r + 0.7152 * g + 0.0722 * b)
}

/// Samples `(bg_color, fg_color)` directly from the immutable clean CPU BGRA capture frame
/// (< 0.3 ms per screen in L1 cache) so color assignment is immune to live GPU scroll drift and
/// `visible_in_capture` cloak echoes. When `bubble_bounds` is present, samples strictly inside
/// the bubble walls so exterior black manga linework never turns a white speech bubble black.
pub(super) fn sample_block_colors_from_frame(
    frame: FrameBgra<'_>,
    rect: RectF,
    bubble_bounds: Option<RectF>,
    manga_mode: bool,
) -> Option<(RgbaColor, RgbaColor)> {
    if !rect.is_valid() {
        return None;
    }
    let mut samples = [(0.0f32, 0.0f32, 0.0f32); 52];
    let mut count = 0usize;
    let mut push_sample = |px: f32, py: f32| {
        if count < samples.len()
            && let Some(rgb) = sample_rgb(frame, px, py)
        {
            samples[count] = rgb;
            count += 1;
        }
    };

    if let Some(bb) = bubble_bounds.filter(|b| b.is_valid()) {
        // Sample along an inscribed ellipse inside `bb` (radius 0.80) PLUS tight perimeter around
        // `rect` so oval speech bubbles NEVER sample exterior dark manga artwork in the 4 corners!
        let cx = bb.x + bb.width * 0.5;
        let cy = bb.y + bb.height * 0.5;
        let rx = (bb.width * 0.5 - 2.0).max(1.0) * 0.80;
        let ry = (bb.height * 0.5 - 2.0).max(1.0) * 0.80;
        for i in 0..24 {
            let angle = (i as f32) * (std::f32::consts::TAU / 24.0);
            push_sample(cx + rx * angle.cos(), cy + ry * angle.sin());
        }
        // Tight perimeter around `rect` (guaranteed inside the bubble wall).
        let top_y = rect.y - 2.0;
        let bot_y = rect.bottom() + 2.0;
        let left_x = rect.x - 2.0;
        let right_x = rect.right() + 2.0;
        for i in 0..6 {
            let t = (i as f32 + 0.5) / 6.0;
            let sx = rect.x + rect.width * t;
            let sy = rect.y + rect.height * t;
            push_sample(sx, top_y);
            push_sample(sx, bot_y);
            push_sample(left_x, sy);
            push_sample(right_x, sy);
        }
    } else {
        // Dual-ring perimeter around `rect` (`±2 px` and `±4 px`).
        for ring in [2.0f32, 4.0f32] {
            let top_y = rect.y - ring;
            let bot_y = rect.bottom() + ring;
            let left_x = rect.x - ring;
            let right_x = rect.right() + ring;
            for i in 0..6 {
                let t = (i as f32 + 0.5) / 6.0;
                let sx = rect.x + rect.width * t;
                let sy = rect.y + rect.height * t;
                push_sample(sx, top_y);
                push_sample(sx, bot_y);
                push_sample(left_x, sy);
                push_sample(right_x, sy);
            }
        }
    }

    if count == 0 {
        return None;
    }

    // Consensus mode cluster (L1 color distance <= 0.12) resists adjacent ink/borders.
    let valid = &samples[..count];
    let mut best_support = 0usize;
    let mut best_rgb = valid[0];
    for &(ar, ag, ab) in valid {
        let mut support = 0usize;
        let mut sr = 0.0f32;
        let mut sg = 0.0f32;
        let mut sb = 0.0f32;
        for &(br, bg, bb) in valid {
            if (ar - br).abs() + (ag - bg).abs() + (ab - bb).abs() <= 0.12 {
                support += 1;
                sr += br;
                sg += bg;
                sb += bb;
            }
        }
        if support > best_support {
            best_support = support;
            let inv = 1.0 / support as f32;
            best_rgb = (sr * inv, sg * inv, sb * inv);
        }
    }

    let mut bg_luma = 0.2126 * best_rgb.0 + 0.7152 * best_rgb.1 + 0.0722 * best_rgb.2;
    if (manga_mode || bubble_bounds.is_some()) && bg_luma < 0.65 {
        let mut bright_cnt = 0usize;
        let mut br_sum = (0.0f32, 0.0f32, 0.0f32);
        for &(r, g, b) in valid {
            let l = 0.2126 * r + 0.7152 * g + 0.0722 * b;
            if l >= 0.72 {
                bright_cnt += 1;
                br_sum.0 += r;
                br_sum.1 += g;
                br_sum.2 += b;
            }
        }
        if bright_cnt * 100 >= count * 35 {
            let inv = 1.0 / bright_cnt as f32;
            best_rgb = (br_sum.0 * inv, br_sum.1 * inv, br_sum.2 * inv);
            bg_luma = 0.2126 * best_rgb.0 + 0.7152 * best_rgb.1 + 0.0722 * best_rgb.2;
        }
    }

    let bg = RgbaColor::new(best_rgb.0, best_rgb.1, best_rgb.2, 1.0);

    // Interior foreground ink sampling (6x4 grid) selecting highest-contrast pixels.
    let mut fg_sum = (0.0f32, 0.0f32, 0.0f32);
    let mut fg_cnt = 0.0f32;
    for iy in 0..4 {
        let py = rect.y + rect.height * (iy as f32 + 0.5) / 4.0;
        for ix in 0..6 {
            let px = rect.x + rect.width * (ix as f32 + 0.5) / 6.0;
            if let Some((r, g, b)) = sample_rgb(frame, px, py) {
                let l = 0.2126 * r + 0.7152 * g + 0.0722 * b;
                if (l - bg_luma).abs() >= 0.18 {
                    fg_sum.0 += r;
                    fg_sum.1 += g;
                    fg_sum.2 += b;
                    fg_cnt += 1.0;
                }
            }
        }
    }
    let fg_raw = if fg_cnt >= 1.0 {
        let fr = fg_sum.0 / fg_cnt;
        let fg_g = fg_sum.1 / fg_cnt;
        let fb = fg_sum.2 / fg_cnt;
        let fg_luma = 0.2126 * fr + 0.7152 * fg_g + 0.0722 * fb;
        let chroma = fr.max(fg_g).max(fb) - fr.min(fg_g).min(fb);
        // On white/light paper (`bg_luma >= 0.78`), thin serif ClearType RGB subpixel fringes
        // often tint black text slightly blue/brown (`chroma < 0.28`); snap cleanly to neutral
        // dark ink while preserving genuinely saturated colored headings/links.
        if bg_luma >= 0.78 && fg_luma < 0.50 && chroma < 0.28 {
            RgbaColor::DARK_TEXT
        } else {
            RgbaColor::new(fr, fg_g, fb, 1.0)
        }
    } else if bg_luma > 0.5 {
        RgbaColor::DARK_TEXT
    } else {
        RgbaColor::LIGHT_TEXT
    };
    let fg = RgbaColor::ensure_contrast(fg_raw, bg);
    Some((bg, fg))
}

fn estimate_rect_perimeter_luma(frame: FrameBgra<'_>, rect: RectF) -> Option<f32> {
    let mut lumas = [0.0f32; 16];
    let mut count = 0usize;
    let top_y = rect.y - 2.0;
    let bot_y = rect.bottom() + 2.0;
    let left_x = rect.x - 2.0;
    let right_x = rect.right() + 2.0;
    for i in 0..4 {
        let t = (i as f32 + 0.5) / 4.0;
        let sx = rect.x + rect.width * t;
        let sy = rect.y + rect.height * t;
        for (px, py) in [(sx, top_y), (sx, bot_y), (left_x, sy), (right_x, sy)] {
            if count < lumas.len()
                && let Some(l) = sample_luma(frame, px, py)
            {
                lumas[count] = l;
                count += 1;
            }
        }
    }
    if count == 0 {
        return None;
    }
    // Consensus mode luma (cluster tolerance 0.12) works accurately on BOTH white and dark boxes.
    let valid = &lumas[..count];
    let mut best_support = 0usize;
    let mut best_luma = valid[0];
    for &a in valid {
        let mut support = 0usize;
        let mut sum = 0.0f32;
        for &b in valid {
            if (a - b).abs() <= 0.12 {
                support += 1;
                sum += b;
            }
        }
        if support > best_support {
            best_support = support;
            best_luma = sum / support as f32;
        }
    }
    Some(best_luma)
}

/// Rejects vertical merging across manga panel borders or separate stacked speech bubbles.
/// Insets 2 px from both glyph edges and requires `>= 75%` continuous contrast across the overlap
/// span so descenders (`g, y, p, q`) and flat ALL-CAPS strokes never shatter a speech bubble.
pub(super) fn has_visual_divider_between_lines(frame: FrameBgra<'_>, prev: RectF, next: RectF) -> bool {
    let overlap_x0 = prev.x.max(next.x);
    let overlap_x1 = prev.right().min(next.right());
    if overlap_x1 <= overlap_x0 + 12.0 {
        return false;
    }
    let prev_bg = estimate_rect_perimeter_luma(frame, prev);
    let next_bg = estimate_rect_perimeter_luma(frame, next);
    if let (Some(a), Some(b)) = (prev_bg, next_bg)
        && (a - b).abs() >= 0.34
    {
        return true;
    }
    let y_start = prev.bottom().ceil() as isize + 2;
    let y_end = (next.y.floor() as isize - 1).min(y_start + 48);
    if y_end <= y_start {
        return false;
    }
    let bg_ref = match (prev_bg, next_bg) {
        (Some(a), Some(b)) => (a + b) * 0.5,
        (Some(a), None) | (None, Some(a)) => a,
        (None, None) => return false,
    };
    let x_samples = 12usize;
    for y in y_start..y_end {
        let mut contrast_hits = 0usize;
        let mut sampled = 0usize;
        for i in 0..x_samples {
            let t = (i as f32 + 0.5) / x_samples as f32;
            let sx = overlap_x0 + (overlap_x1 - overlap_x0) * t;
            if let Some(l) = sample_luma(frame, sx, y as f32) {
                sampled += 1;
                if (l - bg_ref).abs() >= 0.40 {
                    contrast_hits += 1;
                }
            }
        }
        if sampled >= 4 && contrast_hits * 4 >= sampled * 3 {
            return true;
        }
    }
    false
}

/// Rejects horizontal merging across vertical panel borders or double-page spread spines.
pub(super) fn has_horizontal_visual_divider_between_lines(
    frame: FrameBgra<'_>,
    prev: RectF,
    next: RectF,
) -> bool {
    let overlap_y0 = prev.y.max(next.y);
    let overlap_y1 = prev.bottom().min(next.bottom());
    if overlap_y1 <= overlap_y0 + 8.0 {
        return false;
    }
    let prev_bg = estimate_rect_perimeter_luma(frame, prev);
    let next_bg = estimate_rect_perimeter_luma(frame, next);
    if let (Some(a), Some(b)) = (prev_bg, next_bg)
        && (a - b).abs() >= 0.34
    {
        return true;
    }
    let x_start = prev.right().ceil() as isize + 2;
    let x_end = (next.x.floor() as isize - 1).min(x_start + 48);
    if x_end <= x_start {
        return false;
    }
    let bg_ref = match (prev_bg, next_bg) {
        (Some(a), Some(b)) => (a + b) * 0.5,
        (Some(a), None) | (None, Some(a)) => a,
        (None, None) => return false,
    };
    let y_samples = 8usize;
    for x in x_start..x_end {
        let mut contrast_hits = 0usize;
        let mut sampled = 0usize;
        for i in 0..y_samples {
            let t = (i as f32 + 0.5) / y_samples as f32;
            let sy = overlap_y0 + (overlap_y1 - overlap_y0) * t;
            if let Some(l) = sample_luma(frame, x as f32, sy) {
                sampled += 1;
                if (l - bg_ref).abs() >= 0.40 {
                    contrast_hits += 1;
                }
            }
        }
        if sampled >= 4 && contrast_hits * 4 >= sampled * 3 {
            return true;
        }
    }
    false
}

/// 4-way median raycast from a manga cluster's perimeter to locate an enclosing bubble/box wall.
/// Requires 2 consecutive high-contrast pixels to ignore 1px screentone speckles and clamps cleanly
/// to ROI boundaries instead of failing on edge bubbles.
pub(super) fn probe_manga_bubble_bounds(frame: FrameBgra<'_>, cluster: RectF) -> Option<RectF> {
    if !cluster.is_valid() {
        return None;
    }
    let bg_luma = estimate_rect_perimeter_luma(frame, cluster)?;
    let max_dist = 220isize;
    let cast_ray = |ox: f32, oy: f32, dx: f32, dy: f32| -> Option<f32> {
        let mut hit_streak = 0u8;
        let mut last_valid_d = None;
        for d in 2..=max_dist {
            let px = ox + dx * d as f32;
            let py = oy + dy * d as f32;
            let Some(l) = sample_luma(frame, px, py) else {
                // Treat ROI/frame edge as a clamped wall rather than aborting the whole bubble.
                return last_valid_d;
            };
            last_valid_d = Some(d as f32);
            if (l - bg_luma).abs() > 0.24 {
                hit_streak += 1;
                if hit_streak >= 2 {
                    return Some((d - 1).max(2) as f32);
                }
            } else {
                hit_streak = 0;
            }
        }
        None
    };
    let median3 = |mut vals: Vec<f32>| -> Option<f32> {
        if vals.len() < 2 {
            return None;
        }
        vals.sort_by(f32::total_cmp);
        Some(vals[vals.len() / 2])
    };

    let y_probes = [
        cluster.y + cluster.height * 0.25,
        cluster.y + cluster.height * 0.50,
        cluster.y + cluster.height * 0.75,
    ];
    let x_probes = [
        cluster.x + cluster.width * 0.25,
        cluster.x + cluster.width * 0.50,
        cluster.x + cluster.width * 0.75,
    ];

    let left_d = median3(
        y_probes
            .iter()
            .filter_map(|&y| cast_ray(cluster.x, y, -1.0, 0.0))
            .collect(),
    )?;
    let right_d = median3(
        y_probes
            .iter()
            .filter_map(|&y| cast_ray(cluster.right(), y, 1.0, 0.0))
            .collect(),
    )?;
    let top_d = median3(
        x_probes
            .iter()
            .filter_map(|&x| cast_ray(x, cluster.y, 0.0, -1.0))
            .collect(),
    )?;
    let bot_d = median3(
        x_probes
            .iter()
            .filter_map(|&x| cast_ray(x, cluster.bottom(), 0.0, 1.0))
            .collect(),
    )?;

    let inset = 3.0f32;
    let inner_left = cluster.x - (left_d - inset).max(0.0);
    let inner_right = cluster.right() + (right_d - inset).max(0.0);
    let inner_top = cluster.y - (top_d - inset).max(0.0);
    let inner_bottom = cluster.bottom() + (bot_d - inset).max(0.0);
    let inner = RectF::new(
        inner_left,
        inner_top,
        (inner_right - inner_left).max(0.0),
        (inner_bottom - inner_top).max(0.0),
    );
    (inner.is_valid()
        && inner.width >= cluster.width
        && inner.height >= cluster.height
        && inner.width <= cluster.width + 440.0
        && inner.height <= cluster.height + 440.0)
        .then_some(inner)
}

