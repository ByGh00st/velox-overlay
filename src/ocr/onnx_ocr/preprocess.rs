use std::ops::Range;

use ndarray::Array4;

use crate::types::RectF;

#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct DetTile {
    pub x: u32,
    pub y: u32,
    pub w: u32,
    pub h: u32,
    pub scale: f32,
}

/// Plans overlapping fine-grid DBNet detector tiles so even 6–10 px micro-text is inspected
/// at ~2.3x–2.5x magnification (15–25 px tall inside DBNet, well above its 0.4-shrunk kernel
/// floor) while keeping every tile within bounded GPU memory.
pub(crate) fn plan_det_tiles(
    crop_x: u32,
    crop_y: u32,
    crop_w: u32,
    crop_h: u32,
    server_model: bool,
) -> Vec<DetTile> {
    if crop_w == 0 || crop_h == 0 {
        return Vec::new();
    }
    let target_scale = if server_model { 1.85f32 } else { 2.50f32 };
    let max_tile_side = if server_model { 1792u32 } else { 1920u32 };
    let max_tile_pixels: f32 = if server_model { 2_100_000.0 } else { 2_450_000.0 };

    // Fast single-tile path when the entire cropped region fits comfortably at full target scale
    // (e.g. targeted ROIs or compact strips).
    let single_w = (crop_w as f32 * target_scale).round() as u32;
    let single_h = (crop_h as f32 * target_scale).round() as u32;
    if single_w <= max_tile_side
        && single_h <= max_tile_side
        && (single_w as f32) * (single_h as f32) <= max_tile_pixels
    {
        return vec![DetTile {
            x: crop_x,
            y: crop_y,
            w: crop_w,
            h: crop_h,
            scale: target_scale,
        }];
    }

    // Fine overlapping grid:
    // - Centered manga (~800x936) -> 2x2 tiles (~464x516) at 2.50x (1152x1280 each)
    // - Full 1080p (1920x936) -> 3x2 tiles (~725x516) at ~2.45x–2.50x (1792x1280 each)
    // - 1440p / 4K -> 4x3 tiles capped smoothly within max_tile_side & max_tile_pixels.
    let cols: u32 = if (crop_w as f32 * target_scale) <= max_tile_side as f32 {
        1
    } else if crop_w <= 1320 {
        2
    } else if crop_w <= 2200 {
        3
    } else {
        4
    };
    let approx_tile_w = crop_w.div_ceil(cols) + if cols > 1 { 64 } else { 0 };
    let max_h_for_pixels =
        max_tile_pixels / ((approx_tile_w as f32 * target_scale).min(max_tile_side as f32)).max(1.0);
    let rows: u32 = if (crop_h as f32 * target_scale) <= max_h_for_pixels.min(max_tile_side as f32)
    {
        1
    } else if crop_h <= 1250 {
        2
    } else {
        3
    };

    let overlap_x: u32 = if cols > 1 { 128 } else { 0 };
    let overlap_y: u32 = if rows > 1 { 96 } else { 0 };
    let mut tiles = Vec::with_capacity((cols * rows) as usize);

    for r in 0..rows {
        let base_y0 = (r * crop_h) / rows;
        let base_y1 = ((r + 1) * crop_h) / rows;
        let ty0 = if r == 0 {
            0
        } else {
            base_y0.saturating_sub(overlap_y / 2)
        };
        let ty1 = if r + 1 == rows {
            crop_h
        } else {
            (base_y1 + overlap_y / 2).min(crop_h)
        };
        let th = ty1.saturating_sub(ty0);
        if th < 8 {
            continue;
        }
        for c in 0..cols {
            let base_x0 = (c * crop_w) / cols;
            let base_x1 = ((c + 1) * crop_w) / cols;
            let tx0 = if c == 0 {
                0
            } else {
                base_x0.saturating_sub(overlap_x / 2)
            };
            let tx1 = if c + 1 == cols {
                crop_w
            } else {
                (base_x1 + overlap_x / 2).min(crop_w)
            };
            let tw = tx1.saturating_sub(tx0);
            if tw < 8 {
                continue;
            }
            let max_by_side = (max_tile_side as f32) / (tw.max(th) as f32);
            let max_by_area = (max_tile_pixels / (tw as f32 * th as f32).max(1.0)).sqrt();
            let scale = target_scale.min(max_by_side).min(max_by_area).max(1.0);
            tiles.push(DetTile {
                x: crop_x + tx0,
                y: crop_y + ty0,
                w: tw,
                h: th,
                scale,
            });
        }
    }
    tiles
}


#[inline]
pub(super) fn recognizer_width_bucket(width: usize) -> usize {
    width.max(16).next_power_of_two()
}

/// Fast pre-recognition visual filter over a preprocessed `1x3x48xW` crop (`[-1.0, 1.0]`):
/// rejects flat uniform patches, faint borders, and low-contrast speckles before SVTR inference.
pub(super) fn crop_has_text_signal(crop: &Array4<f32>) -> bool {
    let shape = crop.shape();
    if shape.len() != 4 || shape[2] < 8 || shape[3] < 8 {
        return false;
    }
    let h = shape[2];
    let w = shape[3];
    let mut min_v = f32::INFINITY;
    let mut max_v = f32::NEG_INFINITY;
    let mut strong_edges = 0usize;
    let mut samples = 0usize;
    // Sample every 2nd row/column across the interior band where glyph strokes live.
    for y in (4..h.saturating_sub(4)).step_by(2) {
        let mut prev = crop[[0, 1, y, 0]];
        for x in (2..w).step_by(2) {
            let v = crop[[0, 1, y, x]];
            min_v = min_v.min(v);
            max_v = max_v.max(v);
            if (v - prev).abs() >= 0.14 {
                strong_edges += 1;
            }
            prev = v;
            samples += 1;
        }
    }
    if samples == 0 || !min_v.is_finite() || !max_v.is_finite() {
        return false;
    }
    let dynamic_range = max_v - min_v;
    dynamic_range >= 0.22 && strong_edges.saturating_mul(200) >= samples
}

/// Splits width-sorted crops into bounded batches strictly within power-of-two width buckets
/// while keeping `max_w / min_w <= 1.65` so PP-OCRv5 SVTR's global width attention never
/// suffers character-skipping on shorter lines while still consolidating batch dispatches.
pub(super) fn recognizer_batch_ranges(widths: &[usize], batch_size: usize) -> Vec<Range<usize>> {
    if widths.is_empty() || batch_size == 0 {
        return Vec::new();
    }
    let mut ranges = Vec::new();
    let mut start = 0;
    while start < widths.len() {
        let bucket = recognizer_width_bucket(widths[start]);
        let min_w = widths[start].max(1) as f32;
        let mut end = start + 1;
        while end < widths.len()
            && end - start < batch_size
            && recognizer_width_bucket(widths[end]) == bucket
            && (widths[end] as f32) <= min_w * 1.65
        {
            end += 1;
        }
        ranges.push(start..end);
        start = end;
    }
    ranges
}


/// Trims uniform solid-color left/right sidebars (such as dark browser gutters around a
/// centered manga/webtoon page) so DBNet preserves native pixel detail on thin comic fonts.
#[cfg(test)]
pub(crate) fn find_active_content_x_bounds(src_w: u32, src_h: u32, bgra: &[u8]) -> (u32, u32) {
    let (x, _, w, _) = find_active_content_bounds(src_w, src_h, bgra);
    (x, w)
}

/// Detects uniform solid-color margins on all four sides (e.g. dark manga reader sidebars) and
/// returns the active content bounding box `(x, y, width, height)` for tiled DBNet detection.
pub(crate) fn find_active_content_bounds(
    src_w: u32,
    src_h: u32,
    bgra: &[u8],
) -> (u32, u32, u32, u32) {
    if src_w < 640 || src_h < 120 {
        return (0, 0, src_w, src_h);
    }
    let w = src_w as usize;
    let h = src_h as usize;
    // Step <= 4 px so small 8–22 px footnotes, bubbles, or side labels near the left/right/top/bottom
    // edges can NEVER fall between sparse sample rows and get sliced off as "uniform margin".
    let row_step = 4usize;
    let col_step = 4usize;

    let column_is_uniform = |cx: usize| -> bool {
        let mut min_l = 255u8;
        let mut max_l = 0u8;
        let mut y = row_step / 2;
        while y < h {
            let idx = (y * w + cx) * 4;
            let luma = ((u16::from(bgra[idx + 2]) * 77
                + u16::from(bgra[idx + 1]) * 150
                + u16::from(bgra[idx]) * 29)
                >> 8) as u8;
            min_l = min_l.min(luma);
            max_l = max_l.max(luma);
            if max_l.saturating_sub(min_l) > 14 {
                return false;
            }
            y += row_step;
        }
        true
    };

    let row_is_uniform = |cy: usize| -> bool {
        let mut min_l = 255u8;
        let mut max_l = 0u8;
        let mut x = col_step / 2;
        while x < w {
            let idx = (cy * w + x) * 4;
            let luma = ((u16::from(bgra[idx + 2]) * 77
                + u16::from(bgra[idx + 1]) * 150
                + u16::from(bgra[idx]) * 29)
                >> 8) as u8;
            min_l = min_l.min(luma);
            max_l = max_l.max(luma);
            if max_l.saturating_sub(min_l) > 14 {
                return false;
            }
            x += col_step;
        }
        true
    };

    let mut left_x = 0usize;
    let max_trim = w / 3;
    while left_x + col_step < max_trim && column_is_uniform(left_x) {
        left_x += col_step;
    }
    let mut right_x = w.saturating_sub(1);
    let min_right = w.saturating_sub(max_trim);
    while right_x > min_right + col_step && column_is_uniform(right_x) {
        right_x -= col_step;
    }

    let left = left_x.saturating_sub(16);
    let right = (right_x + 17).min(w);
    let (left, right) = if right.saturating_sub(left) < 320 || right.saturating_sub(left) + 96 >= w
    {
        (0, w)
    } else {
        (left, right)
    };

    let row_scan_step = 4usize;
    let mut top = 0usize;
    while top + row_scan_step < h / 3 && row_is_uniform(top) {
        top += row_scan_step;
    }
    let mut bottom = h;
    while bottom > h - h / 3 + row_scan_step && row_is_uniform(bottom.saturating_sub(1)) {
        bottom = bottom.saturating_sub(row_scan_step);
    }
    let top = top.saturating_sub(16);
    let bottom = bottom.saturating_add(16).min(h);
    let (top, bottom) = if bottom.saturating_sub(top) < 240 || bottom.saturating_sub(top) + 96 >= h
    {
        (0, h)
    } else {
        (top, bottom)
    };
    (
        left as u32,
        top as u32,
        right.saturating_sub(left) as u32,
        bottom.saturating_sub(top) as u32,
    )
}

pub(super) fn offset_boxes_to_frame(boxes: &mut [RectF], crop_x: u32, crop_y: u32) {
    for rect in boxes {
        rect.x += crop_x as f32;
        rect.y += crop_y as f32;
    }
}

/// Sharpened Hermite S-curve interpolation weight: preserves crisp 1px glyph strokes during
/// 1.75x–4x small-text upscaling without introducing halo ringing.
#[inline]
fn hermite_sharpen_weight(t: f32) -> f32 {
    let t = t.clamp(0.0, 1.0);
    let smooth = t * t * (3.0 - 2.0 * t);
    t + (smooth - t) * 0.55
}

/// Area-averaged (when downscaling) / Hermite-sharpened bilinear DBNet preprocessor so thin
/// 1px comic and small web strokes remain crisp at 1.75x–2.0x tile super-resolution.
#[allow(clippy::too_many_arguments)]
pub(crate) fn preprocess_det_bgra_tile(
    src_w: u32,
    _src_h: u32,
    bgra: &[u8],
    crop_x: u32,
    crop_y: u32,
    crop_w: u32,
    crop_h: u32,
    scale: f32,
) -> (usize, usize, Array4<f32>) {
    let scale = scale.max(0.25);
    let dst_w = (((crop_w as f32 * scale) / 32.0).round() as usize * 32).max(32);
    let dst_h = (((crop_h as f32 * scale) / 32.0).round() as usize * 32).max(32);

    let mut arr = Array4::<f32>::zeros((1, 3, dst_h, dst_w));
    const MEAN: [f32; 3] = [0.485, 0.456, 0.406];
    const STD: [f32; 3] = [0.229, 0.224, 0.225];

    let full_w = src_w as usize;
    let cx0 = crop_x as usize;
    let cy0 = crop_y as usize;
    let cw = crop_w as usize;
    let sh = crop_h as usize;
    let scale_x = cw as f32 / dst_w as f32;
    let scale_y = sh as f32 / dst_h as f32;
    let use_area = scale_x > 1.15 || scale_y > 1.15;
    let upscaling = scale_x < 0.95 || scale_y < 0.95;

    for y in 0..dst_h {
        let sy_start = ((y as f32) * scale_y).floor() as usize;
        let sy_end = (((y + 1) as f32) * scale_y).ceil() as usize;
        let sy0 = sy_start.min(sh - 1);
        let sy1 = sy_end.clamp(sy0 + 1, sh);
        let sy_mid = ((y as f32 + 0.5) * scale_y - 0.5).clamp(0.0, (sh - 1) as f32);
        let sy_b0 = sy_mid.floor() as usize;
        let sy_b1 = (sy_b0 + 1).min(sh - 1);
        let raw_wy = sy_mid - sy_b0 as f32;
        let wy = if upscaling {
            hermite_sharpen_weight(raw_wy)
        } else {
            raw_wy
        };
        for x in 0..dst_w {
            let (r, g, b) = if use_area {
                let sx_start = ((x as f32) * scale_x).floor() as usize;
                let sx_end = (((x + 1) as f32) * scale_x).ceil() as usize;
                let sx0 = sx_start.min(cw - 1);
                let sx1 = sx_end.clamp(sx0 + 1, cw);
                let mut r_sum = 0.0f32;
                let mut g_sum = 0.0f32;
                let mut b_sum = 0.0f32;
                let mut n = 0.0f32;
                for sy in sy0..sy1 {
                    let row = (cy0 + sy) * full_w + cx0;
                    for sx in sx0..sx1 {
                        let idx = (row + sx) * 4;
                        b_sum += f32::from(bgra[idx]);
                        g_sum += f32::from(bgra[idx + 1]);
                        r_sum += f32::from(bgra[idx + 2]);
                        n += 1.0;
                    }
                }
                let inv = 1.0 / (n * 255.0).max(1.0);
                (r_sum * inv, g_sum * inv, b_sum * inv)
            } else {
                let sx_f = ((x as f32 + 0.5) * scale_x - 0.5).clamp(0.0, (cw - 1) as f32);
                let sx0 = sx_f.floor() as usize;
                let sx1 = (sx0 + 1).min(cw - 1);
                let raw_wx = sx_f - sx0 as f32;
                let wx = if upscaling {
                    hermite_sharpen_weight(raw_wx)
                } else {
                    raw_wx
                };
                let i00 = ((cy0 + sy_b0) * full_w + cx0 + sx0) * 4;
                let i10 = ((cy0 + sy_b0) * full_w + cx0 + sx1) * 4;
                let i01 = ((cy0 + sy_b1) * full_w + cx0 + sx0) * 4;
                let i11 = ((cy0 + sy_b1) * full_w + cx0 + sx1) * 4;
                let lerp_ch = |off: usize| -> f32 {
                    let top = f32::from(bgra[i00 + off])
                        + (f32::from(bgra[i10 + off]) - f32::from(bgra[i00 + off])) * wx;
                    let bot = f32::from(bgra[i01 + off])
                        + (f32::from(bgra[i11 + off]) - f32::from(bgra[i01 + off])) * wx;
                    (top + (bot - top) * wy) / 255.0
                };
                (lerp_ch(2), lerp_ch(1), lerp_ch(0))
            };
            // Official PaddleOCR DBNet `inference.yml` uses `img_mode: BGR` with ImageNet mean/std.
            arr[[0, 0, y, x]] = (b - MEAN[0]) / STD[0];
            arr[[0, 1, y, x]] = (g - MEAN[1]) / STD[1];
            arr[[0, 2, y, x]] = (r - MEAN[2]) / STD[2];
        }
    }
    (dst_w, dst_h, arr)
}


/// Samples the 16-point perimeter of `rect` and returns `true` when the text sits on a dark
/// background (e.g. black manga speech bubbles / dark narration boxes with white lettering).
pub(super) fn crop_has_dark_background(src_w: u32, src_h: u32, bgra: &[u8], rect: RectF) -> bool {
    if src_w < 4 || src_h < 4 || !rect.is_valid() {
        return false;
    }
    let w = src_w as usize;
    let h = src_h as usize;
    let mut lumas = [0u8; 16];
    let mut count = 0usize;
    let top_y = (rect.y.floor() as isize - 2).clamp(0, (h - 1) as isize) as usize;
    let bot_y = (rect.bottom().ceil() as isize + 2).clamp(0, (h - 1) as isize) as usize;
    let left_x = (rect.x.floor() as isize - 2).clamp(0, (w - 1) as isize) as usize;
    let right_x = (rect.right().ceil() as isize + 2).clamp(0, (w - 1) as isize) as usize;
    let mut push = |x: usize, y: usize| {
        if count < lumas.len() {
            let idx = (y * w + x) * 4;
            if idx + 2 < bgra.len() {
                let y_luma = ((u16::from(bgra[idx + 2]) * 77
                    + u16::from(bgra[idx + 1]) * 150
                    + u16::from(bgra[idx]) * 29)
                    >> 8) as u8;
                lumas[count] = y_luma;
                count += 1;
            }
        }
    };
    for i in 0..4 {
        let t = (i as f32 + 0.5) / 4.0;
        let sx = ((rect.x + rect.width * t).round() as isize).clamp(0, (w - 1) as isize) as usize;
        let sy = ((rect.y + rect.height * t).round() as isize).clamp(0, (h - 1) as isize) as usize;
        push(sx, top_y);
        push(sx, bot_y);
        push(left_x, sy);
        push(right_x, sy);
    }
    if count < 4 {
        return false;
    }
    let valid = &mut lumas[..count];
    valid.sort_unstable();
    valid[count / 2] < 110
}

/// Crops `rect` from `bgra`, rotates 90° counter-clockwise automatically when the box is
/// a vertical Manga column (`height > width * 1.4` for CJK, `2.2` for Latin/other), and
/// bilinearly resizes to SVTR height `target_h` (48).
#[allow(clippy::too_many_arguments)]
pub(super) fn preprocess_rec_crop(
    src_w: u32,
    src_h: u32,
    bgra: &[u8],
    rect: RectF,
    target_h: usize,
    is_cjk_pack: bool,
    pad_x_px: f32,
    pad_y_px: f32,
    enhance_small_text: bool,
) -> Array4<f32> {
    preprocess_rec_crop_ex(
        src_w,
        src_h,
        bgra,
        rect,
        target_h,
        is_cjk_pack,
        pad_x_px,
        pad_y_px,
        enhance_small_text,
        false,
        false,
    )
}

#[allow(clippy::too_many_arguments)]
pub(super) fn preprocess_rec_crop_ex(
    src_w: u32,
    src_h: u32,
    bgra: &[u8],
    rect: RectF,
    target_h: usize,
    is_cjk_pack: bool,
    pad_x_px: f32,
    pad_y_px: f32,
    enhance_small_text: bool,
    invert_polarity: bool,
    force_no_rotate: bool,
) -> Array4<f32> {
    let pad_x_px = pad_x_px.max(0.0);
    let pad_y_px = pad_y_px.max(0.0);
    let x0 = (rect.x - pad_x_px).floor().max(0.0) as usize;
    let y0 = (rect.y - pad_y_px).floor().max(0.0) as usize;
    let x1 = (rect.right() + pad_x_px).ceil().clamp(1.0, src_w as f32) as usize;
    let y1 = (rect.bottom() + pad_y_px)
        .ceil()
        .clamp(1.0, src_h as f32) as usize;
    let cw = x1.saturating_sub(x0).max(1);
    let ch = y1.saturating_sub(y0).max(1);

    let rot_ratio = if is_cjk_pack { 1.4 } else { 2.2 };
    let rotate_vertical = !force_no_rotate && (ch as f32 > cw as f32 * rot_ratio);
    let (eff_w, eff_h) = if rotate_vertical { (ch, cw) } else { (cw, ch) };

    let side_pad = 4usize;
    let inner_w = ((eff_w as f32 * target_h as f32 / eff_h.max(1) as f32).ceil() as usize)
        .clamp(16, 2048 - side_pad * 2);
    let dst_w = inner_w + side_pad * 2;
    let mut arr = Array4::<f32>::zeros((1, 3, target_h, dst_w));

    let max_ex = (eff_w.saturating_sub(1)) as f32;
    let max_ey = (eff_h.saturating_sub(1)) as f32;
    let sharpen_upscale = enhance_small_text || eff_h < target_h;
    // X interpolation is identical for every output row; precompute it once instead of doing
    // floating-point scale/clamp work inside every 48-pixel SVTR crop row.
    let x_samples: Vec<(usize, usize, f32)> = (0..dst_w)
        .map(|dx| {
            let ix = dx.saturating_sub(side_pad).min(inner_w - 1);
            let fex =
                (((ix as f32 + 0.5) * eff_w as f32 / inner_w as f32) - 0.5).clamp(0.0, max_ex);
            let ex0 = fex.floor() as usize;
            let raw_w = fex - ex0 as f32;
            let w = if sharpen_upscale {
                hermite_sharpen_weight(raw_w)
            } else {
                raw_w
            };
            (ex0, (ex0 + 1).min(eff_w - 1), w)
        })
        .collect();
    let y_samples: Vec<(usize, usize, f32)> = (0..target_h)
        .map(|dy| {
            let fey =
                (((dy as f32 + 0.5) * eff_h as f32 / target_h as f32) - 0.5).clamp(0.0, max_ey);
            let ey0 = fey.floor() as usize;
            let raw_w = fey - ey0 as f32;
            let w = if sharpen_upscale {
                hermite_sharpen_weight(raw_w)
            } else {
                raw_w
            };
            (ey0, (ey0 + 1).min(eff_h - 1), w)
        })
        .collect();

    // For small crops (`enhance_small_text`), estimate the crop's actual `[p05..p95]` dynamic
    // range so low-contrast gray whispers (`#888` on `#fff`) and muted dark-mode labels (`#8b949e`
    // on `#0d1117`) are normalized cleanly across `[12..243]` before SVTR recognition.
    let (norm_lo, norm_scale) = if enhance_small_text {
        let mut hist = [0u32; 64];
        let mut total = 0u32;
        for sy in y0..y1 {
            let row = sy * src_w as usize;
            for sx in x0..x1 {
                let idx = (row + sx) * 4;
                let y_luma = ((u16::from(bgra[idx + 2]) * 77
                    + u16::from(bgra[idx + 1]) * 150
                    + u16::from(bgra[idx]) * 29)
                    >> 8) as usize;
                hist[y_luma >> 2] += 1;
                total += 1;
            }
        }
        if total >= 16 {
            let lo_target = (total / 25).max(1);
            let hi_target = total.saturating_sub(lo_target);
            let mut acc = 0u32;
            let mut p_lo = 0.0f32;
            let mut p_hi = 255.0f32;
            let mut found_lo = false;
            for (bin, &cnt) in hist.iter().enumerate() {
                acc += cnt;
                if !found_lo && acc >= lo_target {
                    p_lo = (bin * 4) as f32;
                    found_lo = true;
                }
                if acc >= hi_target {
                    p_hi = (bin * 4 + 3) as f32;
                    break;
                }
            }
            let span = p_hi - p_lo;
            if (16.0..220.0).contains(&span) {
                (p_lo, (232.0 / span).min(2.6))
            } else {
                (0.0, 0.0)
            }
        } else {
            (0.0, 0.0)
        }
    } else {
        (0.0, 0.0)
    };

    for (dy, &(ey0, ey1, wy)) in y_samples.iter().enumerate() {
        for (dx, &(ex0, ex1, wx)) in x_samples.iter().enumerate() {
            let sample = |ex: usize, ey: usize| -> (f32, f32, f32) {
                // 90° CCW rotation maps top-to-bottom vertical column into left-to-right SVTR strip.
                let (sx, sy) = if rotate_vertical {
                    (x0 + (cw - 1 - ey), y0 + ex)
                } else {
                    (x0 + ex, y0 + ey)
                };
                let idx = (sy * src_w as usize + sx) * 4;
                (
                    f32::from(bgra[idx + 2]),
                    f32::from(bgra[idx + 1]),
                    f32::from(bgra[idx]),
                )
            };
            let (r00, g00, b00) = sample(ex0, ey0);
            let (r10, g10, b10) = sample(ex1, ey0);
            let (r01, g01, b01) = sample(ex0, ey1);
            let (r11, g11, b11) = sample(ex1, ey1);

            let bilerp = |v00: f32, v10: f32, v01: f32, v11: f32| -> f32 {
                let top = v00 + (v10 - v00) * wx;
                let bot = v01 + (v11 - v01) * wx;
                let value = top + (bot - top) * wy;
                let contrasted = if norm_scale > 0.0 {
                    12.0 + (value - norm_lo) * norm_scale
                } else if enhance_small_text {
                    (value - 127.5) * 1.18 + 127.5
                } else {
                    value
                };
                let clamped = contrasted.clamp(0.0, 255.0);
                let polarized = if invert_polarity {
                    255.0 - clamped
                } else {
                    clamped
                };
                (polarized / 255.0 - 0.5) / 0.5
            };
            // PaddleOCR SVTR expects OpenCV BGR channel order (matching `preprocess_det_bgra_region`).
            arr[[0, 0, dy, dx]] = bilerp(b00, b10, b01, b11);
            arr[[0, 1, dy, dx]] = bilerp(g00, g10, g01, g11);
            arr[[0, 2, dy, dx]] = bilerp(r00, r10, r01, r11);
        }
    }

    arr
}

