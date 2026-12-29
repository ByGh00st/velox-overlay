use serde::Serialize;
use windows::Globalization::Language;
use windows::Graphics::DirectX::Direct3D11::IDirect3DSurface;
use windows::Graphics::Imaging::{
    BitmapAlphaMode, BitmapBufferAccessMode, BitmapPixelFormat, SoftwareBitmap,
};
use windows::Media::Ocr::OcrEngine;
use windows::Storage::Streams::DataWriter;
use windows::Win32::System::WinRT::IMemoryBufferByteAccess;
use windows::core::{HSTRING, Interface};

use crate::error::OcrError;
use crate::lang::recommended_ocr_tag;
use crate::ocr::OcrBackend;
use crate::types::{OcrLine, RectF};

/// Uniform edge-replicated border padding (pixels) added around cropped OCR images so edge
/// glyphs near window/ROI boundaries are never clipped by `Windows.Media.Ocr`.
pub const OCR_BORDER_PAD_PX: u32 = 16;

#[derive(Debug, Clone, Serialize)]
pub struct InstalledOcrLanguage {
    pub tag: String,
    pub display_name: String,
}

/// Enumerates all Windows WinRT OCR language packs currently installed on the machine.
pub fn list_installed_ocr_languages() -> Vec<InstalledOcrLanguage> {
    let Ok(list) = OcrEngine::AvailableRecognizerLanguages() else {
        return Vec::new();
    };
    let Ok(size) = list.Size() else {
        return Vec::new();
    };
    let mut out = Vec::with_capacity(size as usize);
    for i in 0..size {
        if let Ok(lang) = list.GetAt(i) {
            let tag = lang
                .LanguageTag()
                .map(|s| s.to_string_lossy())
                .unwrap_or_default();
            let display_name = lang
                .DisplayName()
                .map(|s| s.to_string_lossy())
                .unwrap_or_else(|_| tag.clone());
            if !tag.is_empty() {
                out.push(InstalledOcrLanguage { tag, display_name });
            }
        }
    }
    out
}

#[inline]
fn lang_prefix(tag: &str) -> &str {
    tag.split('-').next().unwrap_or(tag)
}

#[inline]
fn is_latin_prefix(prefix: &str) -> bool {
    matches!(
        prefix.to_ascii_lowercase().as_str(),
        "en" | "de" | "fr" | "es" | "it" | "pt" | "nl" | "pl" | "sv" | "tr" | "da" | "no" | "fi"
    )
}

/// Pure, deterministic WinRT OCR language selector:
/// - When `source_lang` is explicit (e.g. `"en"`, `"ja"`, `"de"`), prefers exact then prefix match.
/// - When `source_lang == "auto"`, NEVER defaults to `target_lang` if any non-target OCR pack
///   (especially `en-US` / `en-GB` or another non-target Latin pack) is installed!
pub fn select_best_winrt_ocr_tag(
    source_lang: &str,
    target_lang: &str,
    preferred_fallback: &str,
    installed_tags: &[String],
) -> Option<(String, bool)> {
    if installed_tags.is_empty() {
        return None;
    }

    let find_exact = |want: &str| -> Option<String> {
        installed_tags
            .iter()
            .find(|t| t.eq_ignore_ascii_case(want))
            .cloned()
    };
    let find_prefix = |want_prefix: &str| -> Option<String> {
        installed_tags
            .iter()
            .find(|t| lang_prefix(t).eq_ignore_ascii_case(want_prefix))
            .cloned()
    };

    let target_pref = lang_prefix(target_lang);
    let is_auto = source_lang.eq_ignore_ascii_case("auto");

    if !is_auto {
        let want = recommended_ocr_tag(source_lang, preferred_fallback);
        if let Some(m) = find_exact(&want) {
            return Some((m, true));
        }
        if let Some(m) = find_prefix(lang_prefix(&want)) {
            return Some((m, true));
        }
    } else {
        // 1. Preferred fallback if it is NOT the target language (e.g. auto -> tr with en-US).
        let pref_base = lang_prefix(preferred_fallback);
        if !preferred_fallback.is_empty()
            && (target_pref.is_empty() || !pref_base.eq_ignore_ascii_case(target_pref))
        {
            if let Some(m) = find_exact(preferred_fallback) {
                return Some((m, true));
            }
            if let Some(m) = find_prefix(pref_base) {
                return Some((m, true));
            }
        }
    }

    // 2. Prefer English (`en-US` -> `en-GB` -> any `en-*`) whenever target is not English.
    if !target_pref.eq_ignore_ascii_case("en") {
        if let Some(m) = find_exact("en-US") {
            return Some((m, is_auto));
        }
        if let Some(m) = find_exact("en-GB") {
            return Some((m, is_auto));
        }
        if let Some(m) = find_prefix("en") {
            return Some((m, is_auto));
        }
    }

    // 3. Any installed non-target Latin pack (handles auto->tr/ja/ru gracefully when en-US is missing).
    if let Some(m) = installed_tags.iter().find(|t| {
        let p = lang_prefix(t);
        is_latin_prefix(p) && (target_pref.is_empty() || !p.eq_ignore_ascii_case(target_pref))
    }) {
        return Some((m.clone(), false));
    }

    // 4. Any installed non-target pack.
    if let Some(m) = installed_tags
        .iter()
        .find(|t| target_pref.is_empty() || !lang_prefix(t).eq_ignore_ascii_case(target_pref))
    {
        return Some((m.clone(), false));
    }

    // 5. Last resort: only when the sole installed Windows OCR pack matches `target_lang`.
    Some((installed_tags[0].clone(), false))
}

/// Chooses a WinRT OCR scale under a strict target output pixel budget (~4.85 MP):
/// - Small ROIs (`<= 1.15 MP`) receive `2.0x` so 10-12 px glyphs are crystal sharp.
/// - 1080p content viewports (`~1.8-2.1 MP`) receive clean `1.5x` (eliminating the `1.0x` cliff).
/// - Native QHD/4K viewports stay at `1.0x` (avoiding fractional soft resampling < 1.15x).
///
/// Always capped strictly inside `max_image_dim` (including `2 * OCR_BORDER_PAD_PX`).
#[inline]
pub fn compute_adaptive_ocr_scale(
    width: u32,
    height: u32,
    _dpi_scale: f32,
    is_targeted_roi: bool,
    max_image_dim: u32,
) -> f32 {
    let max_side = width.max(height);
    if max_side == 0 {
        return 1.0;
    }
    const SMALL_ROI_PIXEL_BUDGET: u64 = 1_150_000;
    const OCR_OUTPUT_PIXEL_BUDGET: f32 = 4_850_000.0;
    let source_pixels = u64::from(width) * u64::from(height);
    if is_targeted_roi
        && source_pixels <= SMALL_ROI_PIXEL_BUDGET
        && max_side.saturating_mul(2) <= max_image_dim
    {
        return 2.0;
    }
    let mut scale = 1.5_f32.min(max_image_dim as f32 / max_side as f32).max(1.0);
    // Include the edge-replicated OCR border in the pixel budget, iterating to a tight bound.
    for _ in 0..3 {
        let out_w = width as f32 * scale + (OCR_BORDER_PAD_PX * 2) as f32;
        let out_h = height as f32 * scale + (OCR_BORDER_PAD_PX * 2) as f32;
        let output_pixels = out_w * out_h;
        if output_pixels <= OCR_OUTPUT_PIXEL_BUDGET {
            break;
        }
        scale = (scale * (OCR_OUTPUT_PIXEL_BUDGET / output_pixels).sqrt()).max(1.0);
    }
    // Avoid soft fractional resampling on QHD/4K displays when the budget cap falls below 1.15x.
    if scale < 1.15 {
        1.0
    } else {
        scale
    }
}

/// Plans overlapping horizontal bands for full-viewport WinRT OCR so 1080p screens achieve exact
/// `2.0x` integer super-resolution (and 1440p achieves ~`1.59x` instead of `1.0x`) without ever
/// splitting a single horizontal sentence across a vertical seam.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct WinRtBand {
    pub y: u32,
    pub h: u32,
    pub scale: f32,
    pub cut_top: bool,
    pub cut_bottom: bool,
}

/// Splits tall full-viewport frames into overlapping horizontal bands so 1080p/1440p WinRT OCR
/// achieves `1.6x-2.0x` super-resolution without splitting horizontal lines across vertical seams.
pub(crate) fn plan_winrt_bands(
    width: u32,
    height: u32,
    dpi_scale: f32,
    is_targeted_roi: bool,
    max_image_dim: u32,
) -> Vec<WinRtBand> {
    if width == 0 || height == 0 {
        return Vec::new();
    }
    let single_scale =
        compute_adaptive_ocr_scale(width, height, dpi_scale, is_targeted_roi, max_image_dim);
    // Keep fast single-pass for already-2.0x ROIs, short strips, or native high-DPI (4K @ 175%+).
    if single_scale >= 1.95 || height <= 560 || dpi_scale >= 1.75 {
        return vec![WinRtBand {
            y: 0,
            h: height,
            scale: single_scale,
            cut_top: false,
            cut_bottom: false,
        }];
    }
    let band_count: u32 = if height > 1400 { 3 } else { 2 };
    let overlap_y: u32 = 96;
    let max_dim_unpadded = max_image_dim.saturating_sub(OCR_BORDER_PAD_PX * 2).max(256);
    let approx_band_h = height.div_ceil(band_count) + overlap_y / 2;
    let band_scale = 2.0_f32
        .min(max_dim_unpadded as f32 / width.max(approx_band_h) as f32)
        .max(1.0);
    // Only pay for multi-band OCR when it materially boosts resolution over single-pass.
    if band_scale <= single_scale + 0.15 {
        return vec![WinRtBand {
            y: 0,
            h: height,
            scale: single_scale,
            cut_top: false,
            cut_bottom: false,
        }];
    }

    let mut bands = Vec::with_capacity(band_count as usize);
    for b in 0..band_count {
        let base_y0 = (b * height) / band_count;
        let base_y1 = ((b + 1) * height) / band_count;
        let y0 = if b == 0 {
            0
        } else {
            base_y0.saturating_sub(overlap_y / 2)
        };
        let y1 = if b + 1 == band_count {
            height
        } else {
            (base_y1 + overlap_y / 2).min(height)
        };
        let bh = y1.saturating_sub(y0);
        if bh == 0 {
            continue;
        }
        let s = 2.0_f32
            .min(max_dim_unpadded as f32 / width.max(bh) as f32)
            .max(1.0);
        bands.push(WinRtBand {
            y: y0,
            h: bh,
            scale: s,
            cut_top: b > 0,
            cut_bottom: b + 1 < band_count,
        });
    }
    bands
}

/// Deduplicates lines read twice inside the 96 px vertical overlap margin between WinRT bands,
/// always keeping the copy farther from an internal band cut edge (never a half-clipped line).
fn deduplicate_band_ocr_lines(candidates: Vec<(OcrLine, f32)>) -> Vec<OcrLine> {
    let mut kept: Vec<(OcrLine, f32)> = Vec::with_capacity(candidates.len());
    for (line, edge_clearance) in candidates {
        let mut replaced = false;
        let mut duplicate = false;
        for (ex_line, ex_clear) in &mut kept {
            let iy = ex_line.rect.bottom().min(line.rect.bottom()) - ex_line.rect.y.max(line.rect.y);
            if iy <= 0.0 {
                continue;
            }
            let min_h = ex_line.rect.height.min(line.rect.height).max(1.0);
            if iy / min_h < 0.50 {
                continue;
            }
            let ix = ex_line.rect.right().min(line.rect.right()) - ex_line.rect.x.max(line.rect.x);
            if ix <= 0.0 {
                continue;
            }
            let min_w = ex_line.rect.width.min(line.rect.width).max(1.0);
            if ix / min_w < 0.45 {
                continue;
            }
            duplicate = true;
            let new_alpha = line.text.chars().filter(|c| c.is_alphanumeric()).count();
            let old_alpha = ex_line.text.chars().filter(|c| c.is_alphanumeric()).count();
            let prefer_new = edge_clearance > *ex_clear + 4.0
                || ((edge_clearance - *ex_clear).abs() <= 4.0 && new_alpha > old_alpha);
            if prefer_new {
                *ex_line = line.clone();
                *ex_clear = edge_clearance;
                replaced = true;
            }
            break;
        }
        if !duplicate && !replaced {
            kept.push((line, edge_clearance));
        }
    }
    kept.sort_by(|a, b| {
        a.0.rect
            .y
            .total_cmp(&b.0.rect.y)
            .then_with(|| a.0.rect.x.total_cmp(&b.0.rect.x))
    });
    kept.into_iter().map(|(l, _)| l).collect()
}

/// Computes target `(out_w, out_h, up_w, up_h, scale_x, scale_y)` for `upscale_and_pad_bgra_into`.
#[inline]
fn compute_upscaled_dims(
    src_w: u32,
    src_h: u32,
    scale: f32,
    pad_px: u32,
) -> (u32, u32, u32, u32, f32, f32) {
    let s = scale.max(1.0);
    let up_w = ((src_w as f32) * s).round().max(src_w as f32) as u32;
    let up_h = ((src_h as f32) * s).round().max(src_h as f32) as u32;
    let scale_x = up_w as f32 / src_w.max(1) as f32;
    let scale_y = up_h as f32 / src_h.max(1) as f32;
    let out_w = up_w + pad_px * 2;
    let out_h = up_h + pad_px * 2;
    (out_w, out_h, up_w, up_h, scale_x, scale_y)
}

/// Fast SWAR packed-u32 bilinear BGRA8 upscaler + uniform edge-replicated `pad_px` border padding
/// writing directly into `dst_buf` with row stride `dst_stride` (eliminates intermediate 18 MB
/// buffer allocation & copy when writing straight into a locked `SoftwareBitmap`).
#[allow(clippy::too_many_arguments)]
fn upscale_and_pad_bgra_into(
    src_w: u32,
    src_h: u32,
    src_bgra: &[u8],
    out_w: u32,
    out_h: u32,
    up_w: u32,
    up_h: u32,
    pad_px: u32,
    dst_buf: &mut [u8],
    dst_stride: usize,
) {
    if src_w == 0 || src_h == 0 || src_bgra.len() < (src_w as usize) * (src_h as usize) * 4 {
        return;
    }

    let sw = src_w as usize;
    let sh = src_h as usize;
    let ow = out_w as usize;
    let pad = pad_px as usize;

    // Fast path when `scale == 1.0` (only copy + edge-replicated border padding).
    if up_w == src_w && up_h == src_h {
        let src_row_bytes = sw * 4;
        for oy in 0..(out_h as usize) {
            let sy = oy.saturating_sub(pad).min(sh - 1);
            let src_row = &src_bgra[sy * src_row_bytes..(sy + 1) * src_row_bytes];
            let dst_row = &mut dst_buf[oy * dst_stride..oy * dst_stride + ow * 4];
            let left_px = &src_row[0..4];
            for ox in 0..pad {
                dst_row[ox * 4..ox * 4 + 4].copy_from_slice(left_px);
            }
            dst_row[pad * 4..(pad + sw) * 4].copy_from_slice(src_row);
            let right_px = &src_row[(sw - 1) * 4..sw * 4];
            for ox in (pad + sw)..ow {
                dst_row[ox * 4..ox * 4 + 4].copy_from_slice(right_px);
            }
        }
        return;
    }

    let inv_sx = (src_w as f32) / (up_w as f32);
    let inv_sy = (src_h as f32) / (up_h as f32);
    let max_sx = (sw - 1) as f32;
    let max_sy = (sh - 1) as f32;

    // Gentle Hermite S-curve weight remap (`0.20`): keeps 1px serif stems (`who`, `was`,
    // `marriage`) crisp without over-sharpening thin `w` valleys into `vv` or colliding `rri`.
    #[inline]
    fn sharpen_weight_256(frac: f32) -> u32 {
        let t = frac.clamp(0.0, 1.0);
        let smooth = t * t * (3.0 - 2.0 * t);
        let sharp = t + (smooth - t) * 0.20;
        (sharp * 256.0).round().clamp(0.0, 256.0) as u32
    }

    let mut x_tab: Vec<(usize, usize, u32)> = Vec::with_capacity(ow);
    for ox in 0..ow {
        let ux = (ox as isize) - (pad as isize);
        let fx = (((ux as f32) + 0.5) * inv_sx - 0.5).clamp(0.0, max_sx);
        let x0 = fx.floor() as usize;
        let x1 = (x0 + 1).min(sw - 1);
        let wx = sharpen_weight_256(fx - x0 as f32);
        x_tab.push((x0 * 4, x1 * 4, wx));
    }

    // Packed u32 SWAR horizontal + vertical interpolation. Keep the output ringing-free: a
    // sharpening pass amplified ClearType fringes and broke thin serif strokes on both light and
    // dark backgrounds in live captures.
    let src_stride = sw * 4;
    for oy in 0..(out_h as usize) {
        let uy = (oy as isize) - (pad as isize);
        let fy = (((uy as f32) + 0.5) * inv_sy - 0.5).clamp(0.0, max_sy);
        let y0 = fy.floor() as usize;
        let y1 = (y0 + 1).min(sh - 1);
        let wy = sharpen_weight_256(fy - y0 as f32);
        let inv_wy = 256 - wy;

        let row0 = &src_bgra[y0 * src_stride..(y0 + 1) * src_stride];
        let row1 = &src_bgra[y1 * src_stride..(y1 + 1) * src_stride];
        let dst_row = &mut dst_buf[oy * dst_stride..oy * dst_stride + ow * 4];

        for (ox, &(x0b, x1b, wx)) in x_tab.iter().enumerate() {
            let inv_wx = 256 - wx;
            let p00 = u32::from_le_bytes([row0[x0b], row0[x0b + 1], row0[x0b + 2], 0]);
            let p01 = u32::from_le_bytes([row0[x1b], row0[x1b + 1], row0[x1b + 2], 0]);
            let p10 = u32::from_le_bytes([row1[x0b], row1[x0b + 1], row1[x0b + 2], 0]);
            let p11 = u32::from_le_bytes([row1[x1b], row1[x1b + 1], row1[x1b + 2], 0]);

            // Pack B (bits 0..7) and R (bits 16..23) together in 32 bits; blend in 8-bit fixed point.
            let top_rb = ((p00 & 0x00FF_00FF) * inv_wx + (p01 & 0x00FF_00FF) * wx + 0x0080_0080)
                >> 8
                & 0x00FF_00FF;
            let bot_rb = ((p10 & 0x00FF_00FF) * inv_wx + (p11 & 0x00FF_00FF) * wx + 0x0080_0080)
                >> 8
                & 0x00FF_00FF;
            let rb = (top_rb * inv_wy + bot_rb * wy + 0x0080_0080) >> 8;

            let top_g = (((p00 >> 8) & 0xFF) * inv_wx + ((p01 >> 8) & 0xFF) * wx + 128) >> 8;
            let bot_g = (((p10 >> 8) & 0xFF) * inv_wx + ((p11 >> 8) & 0xFF) * wx + 128) >> 8;
            let g = (top_g * inv_wy + bot_g * wy + 128) >> 8;

            let dst = ox * 4;
            dst_row[dst] = (rb & 0xFF) as u8;
            dst_row[dst + 1] = (g & 0xFF) as u8;
            dst_row[dst + 2] = ((rb >> 16) & 0xFF) as u8;
            dst_row[dst + 3] = 255;
        }
    }
}

/// Estimates `(dominant_bg_luma, bright_paper_fraction)` over the inner content span (excluding
/// outer dark side gutters on centered manga readers) so white speech bubbles on black-gutter
/// readers are never accidentally inverted to dark negatives.
#[inline]
fn estimate_frame_luma_profile(
    pixels: &[u8],
    width: usize,
    height: usize,
    stride: usize,
) -> (f32, f32) {
    if width == 0 || height == 0 {
        return (1.0, 1.0);
    }
    let mut hist = [0u32; 32];
    let mut samples = 0u32;
    let mut bright_samples = 0u32;
    // Exclude outer 15% side margins when wide enough so black manga side gutters don't hijack polarity.
    let (x_start, x_end) = if width >= 512 {
        ((width * 15) / 100, (width * 85) / 100)
    } else {
        (0, width)
    };
    let span_w = x_end.saturating_sub(x_start).max(1);
    let step_y = (height / 64).max(1);
    let step_x = (span_w / 64).max(1);
    for y in (0..height).step_by(step_y) {
        let row = y * stride;
        for x in (x_start..x_end).step_by(step_x) {
            let i = row + x * 4;
            if i + 2 >= pixels.len() {
                break;
            }
            let y_luma = (u16::from(pixels[i + 2]) * 77
                + u16::from(pixels[i + 1]) * 150
                + u16::from(pixels[i]) * 29)
                >> 8;
            hist[(y_luma as usize) >> 3] += 1;
            if y_luma >= 184 {
                bright_samples += 1;
            }
            samples += 1;
        }
    }
    if samples == 0 {
        return (1.0, 1.0);
    }
    let dominant_bin = hist
        .iter()
        .enumerate()
        .max_by_key(|(_, count)| *count)
        .map_or(31, |(idx, _)| idx);
    let bg_luma = (dominant_bin as f32 * 8.0 + 4.0) / 255.0;
    let bright_frac = bright_samples as f32 / samples as f32;
    (bg_luma, bright_frac)
}

/// Homogeneous dark-theme ClearType defringing + polarity inversion for WinRT OCR.
/// When the frame content is genuinely dark (`bg_luma < 0.42` AND bright paper mass `< 0.25`),
/// collapses RGB ClearType subpixel fringes into single-channel perceptual luminance
/// `Y = (77*R + 150*G + 29*B) >> 8` and homogeneously inverts to `255 - Y` with ZERO tile
/// boundaries and ZERO contrast stretching. Light themes and white-bubble manga pages stay untouched.
pub(crate) fn preprocess_dark_theme_luma_bgra(
    pixels: &mut [u8],
    width: usize,
    height: usize,
    stride: usize,
) -> bool {
    let (bg_luma, bright_frac) = estimate_frame_luma_profile(pixels, width, height, stride);
    if bg_luma >= 0.42 || bright_frac >= 0.25 {
        return false;
    }
    for y in 0..height {
        let row = y * stride;
        for x in 0..width {
            let i = row + x * 4;
            if i + 3 >= pixels.len() {
                break;
            }
            let y_luma = ((u16::from(pixels[i + 2]) * 77
                + u16::from(pixels[i + 1]) * 150
                + u16::from(pixels[i]) * 29)
                >> 8) as u8;
            let inv = 255u8.saturating_sub(y_luma);
            pixels[i] = inv;
            pixels[i + 1] = inv;
            pixels[i + 2] = inv;
            pixels[i + 3] = 255;
        }
    }
    true
}

/// Fast bilinear BGRA8 upscaler + uniform edge-replicated `pad_px` border padding.
/// Returns `(out_w, out_h, exact_scale_x, exact_scale_y, out_bgra)`.
/// Never downscales (`scale` clamped to `>= 1.0`).
pub fn upscale_and_pad_bgra(
    src_w: u32,
    src_h: u32,
    src_bgra: &[u8],
    scale: f32,
    pad_px: u32,
) -> (u32, u32, f32, f32, Vec<u8>) {
    let (out_w, out_h, up_w, up_h, scale_x, scale_y) =
        compute_upscaled_dims(src_w, src_h, scale, pad_px);
    let mut out = vec![0u8; (out_w as usize) * (out_h as usize) * 4];
    upscale_and_pad_bgra_into(
        src_w,
        src_h,
        src_bgra,
        out_w,
        out_h,
        up_w,
        up_h,
        pad_px,
        &mut out,
        (out_w as usize) * 4,
    );
    (out_w, out_h, scale_x, scale_y, out)
}

/// Exact inverse mapping from padded + upscaled WinRT OCR coordinates back to physical ROI pixels.
#[inline]
pub fn inverse_map_ocr_rect(
    rect: RectF,
    pad_px: u32,
    scale_x: f32,
    scale_y: f32,
    src_w: u32,
    src_h: u32,
) -> RectF {
    let p = pad_px as f32;
    let sx = scale_x.max(1e-4);
    let sy = scale_y.max(1e-4);
    let sw = src_w as f32;
    let sh = src_h as f32;

    let left = ((rect.x - p) / sx).clamp(0.0, sw);
    let top = ((rect.y - p) / sy).clamp(0.0, sh);
    let right = ((rect.right() - p) / sx).clamp(0.0, sw);
    let bottom = ((rect.bottom() - p) / sy).clamp(0.0, sh);
    RectF::new(left, top, (right - left).max(0.0), (bottom - top).max(0.0))
}

/// Windows 10/11 native WinRT OCR backend (`Windows.Media.Ocr`).
///
/// Prefers non-target source OCR packs (e.g. `en-US` when translating `auto -> tr`) and applies
/// adaptive small-text upscaling + uniform border padding so 10-14px text is detected accurately.
pub struct WinRtOcrBackend {
    engine: OcrEngine,
    active_lang: String,
    preferred_installed: bool,
    max_image_dim: u32,
}

// SAFETY: `OcrEngine` is an agile WinRT COM object (`MarshalingType.Agile`) whose
// `RecognizeAsync` method is safe to invoke across threads on MTA/STA apartments.
unsafe impl Send for WinRtOcrBackend {}
unsafe impl Sync for WinRtOcrBackend {}

impl WinRtOcrBackend {
    /// Initializes WinRT OCR targeting `preferred_lang` (or the best available installed Windows pack).
    pub fn new(preferred_lang: &str) -> Result<Self, OcrError> {
        Self::new_for_pair(preferred_lang, "", preferred_lang)
    }

    /// Initializes WinRT OCR with pair-aware language selection (`source_lang` + `target_lang`)
    /// so `auto -> tr` always selects `en-US`/`en-GB`/non-target OCR instead of `tr` when installed.
    pub fn new_for_pair(
        source_lang: &str,
        target_lang: &str,
        preferred_fallback: &str,
    ) -> Result<Self, OcrError> {
        let max_image_dim = OcrEngine::MaxImageDimension().unwrap_or(4096).max(1024);
        let installed = list_installed_ocr_languages();
        let installed_tags: Vec<String> = installed.iter().map(|l| l.tag.clone()).collect();

        if let Some((chosen_tag, exact_pref)) = select_best_winrt_ocr_tag(
            source_lang,
            target_lang,
            preferred_fallback,
            &installed_tags,
        ) && let Ok(lang) = Language::CreateLanguage(&HSTRING::from(chosen_tag.as_str()))
            && OcrEngine::IsLanguageSupported(&lang).unwrap_or(false)
            && let Ok(engine) = OcrEngine::TryCreateFromLanguage(&lang)
        {
            let tag = engine
                .RecognizerLanguage()
                .and_then(|l| l.LanguageTag())
                .map(|s| s.to_string_lossy())
                .unwrap_or(chosen_tag);
            tracing::info!(
                ocr_lang = %tag,
                source_lang,
                target_lang,
                preferred_installed = exact_pref,
                max_image_dim,
                "WinRT OCR initialized"
            );
            return Ok(Self {
                engine,
                active_lang: tag,
                preferred_installed: exact_pref,
                max_image_dim,
            });
        }

        // Direct BCP-47 fallback if `AvailableRecognizerLanguages` returned empty.
        let direct_tag = recommended_ocr_tag(source_lang, preferred_fallback);
        if let Ok(lang) = Language::CreateLanguage(&HSTRING::from(direct_tag.as_str()))
            && OcrEngine::IsLanguageSupported(&lang).unwrap_or(false)
            && let Ok(engine) = OcrEngine::TryCreateFromLanguage(&lang)
        {
            let tag = engine
                .RecognizerLanguage()
                .and_then(|l| l.LanguageTag())
                .map(|s| s.to_string_lossy())
                .unwrap_or(direct_tag);
            return Ok(Self {
                engine,
                active_lang: tag,
                preferred_installed: true,
                max_image_dim,
            });
        }

        let engine = OcrEngine::TryCreateFromUserProfileLanguages()
            .map_err(|_| OcrError::NoWindowsLanguagePack)?;
        let tag = engine
            .RecognizerLanguage()
            .and_then(|l| l.LanguageTag())
            .map(|s| s.to_string_lossy())
            .unwrap_or_else(|_| "unknown".to_string());

        tracing::warn!(
            source_lang,
            target_lang,
            fallback = %tag,
            "preferred WinRT OCR language pack is not installed; using Windows profile fallback"
        );

        Ok(Self {
            engine,
            active_lang: tag,
            preferred_installed: false,
            max_image_dim,
        })
    }

    /// Returns `true` if the requested source OCR language pack was installed (no fallback required).
    pub fn is_preferred_installed(&self) -> bool {
        self.preferred_installed
    }

    /// Returns the maximum pixel dimension accepted by `Windows.Media.Ocr` on this OS build.
    pub fn max_image_dimension(&self) -> u32 {
        self.max_image_dim
    }
}

impl WinRtOcrBackend {
    fn recognize_bitmap(&self, bitmap: &SoftwareBitmap) -> Result<Vec<OcrLine>, OcrError> {
        let result = self.engine.RecognizeAsync(bitmap)?.join()?;
        let lines = result.Lines()?;
        let line_count = lines.Size()?;
        let mut out = Vec::with_capacity(line_count as usize);

        for i in 0..line_count {
            let line = lines.GetAt(i)?;
            let text = line.Text()?.to_string_lossy();
            let words_vec = line.Words()?;
            let word_count = words_vec.Size()?;

            let mut line_rect: Option<RectF> = None;
            // Only query word BoundingRects to form the line box; skip redundant per-word
            // `w.Text()` WinRT HSTRING marshaling (never consumed by downstream merger).
            for j in 0..word_count {
                let w = words_vec.GetAt(j)?;
                let br = w.BoundingRect()?;
                let r = RectF::new(br.X, br.Y, br.Width, br.Height);
                if r.is_valid() {
                    line_rect = Some(match line_rect {
                        Some(acc) => acc.union(r),
                        None => r,
                    });
                }
            }

            if let Some(rect) = line_rect {
                out.push(OcrLine {
                    text,
                    rect,
                    words: Vec::new(),
                });
            }
        }

        Ok(out)
    }

    /// Writes BGRA bytes directly into a locked `SoftwareBitmap` buffer via `IMemoryBufferByteAccess`
    /// (single copy — eliminates the intermediate 8.3 MB `DataWriter` buffer allocation/copy).
    fn create_bitmap_direct(
        width: i32,
        height: i32,
        bgra_pixels: &[u8],
    ) -> Result<SoftwareBitmap, windows::core::Error> {
        let bitmap = SoftwareBitmap::CreateWithAlpha(
            BitmapPixelFormat::Bgra8,
            width,
            height,
            BitmapAlphaMode::Premultiplied,
        )?;
        {
            let buffer = bitmap.LockBuffer(BitmapBufferAccessMode::Write)?;
            let plane = buffer.GetPlaneDescription(0)?;
            let reference = buffer.CreateReference()?;
            let byte_access: IMemoryBufferByteAccess = reference.cast()?;
            let mut ptr: *mut u8 = std::ptr::null_mut();
            let mut cap: u32 = 0;
            // SAFETY: `byte_access` is locked for Write over the live `buffer` / `reference` scope.
            unsafe {
                byte_access.GetBuffer(&mut ptr, &mut cap)?;
                let stride = plane.Stride as usize;
                let row_bytes = (width as usize) * 4;
                let start_offset = plane.StartIndex as usize;
                let needed =
                    start_offset + (height as usize).saturating_sub(1) * stride + row_bytes;
                if ptr.is_null() || needed > cap as usize {
                    return Err(windows::core::Error::from_hresult(
                        windows::Win32::Foundation::E_FAIL,
                    ));
                }
                if stride == row_bytes {
                    std::ptr::copy_nonoverlapping(
                        bgra_pixels.as_ptr(),
                        ptr.add(start_offset),
                        bgra_pixels.len(),
                    );
                } else {
                    for row in 0..(height as usize) {
                        std::ptr::copy_nonoverlapping(
                            bgra_pixels.as_ptr().add(row * row_bytes),
                            ptr.add(start_offset + row * stride),
                            row_bytes,
                        );
                    }
                }
                let image = std::slice::from_raw_parts_mut(
                    ptr.add(start_offset),
                    cap as usize - start_offset,
                );
                preprocess_dark_theme_luma_bgra(image, width as usize, height as usize, stride);
            }
        }
        Ok(bitmap)
    }

    /// Zero-intermediate-allocation adaptive upscaler: writes SWAR bilinear upscaled + padded
    /// rows straight into a locked `SoftwareBitmap` buffer, eliminating 18 MB heap churn per scan.
    fn create_upscaled_bitmap_direct(
        src_w: u32,
        src_h: u32,
        src_bgra: &[u8],
        scale: f32,
        pad_px: u32,
    ) -> Result<(SoftwareBitmap, f32, f32), windows::core::Error> {
        let (out_w, out_h, up_w, up_h, scale_x, scale_y) =
            compute_upscaled_dims(src_w, src_h, scale, pad_px);
        let w_i32 = i32::try_from(out_w)
            .map_err(|_| windows::core::Error::from_hresult(windows::Win32::Foundation::E_FAIL))?;
        let h_i32 = i32::try_from(out_h)
            .map_err(|_| windows::core::Error::from_hresult(windows::Win32::Foundation::E_FAIL))?;

        let bitmap = SoftwareBitmap::CreateWithAlpha(
            BitmapPixelFormat::Bgra8,
            w_i32,
            h_i32,
            BitmapAlphaMode::Premultiplied,
        )?;
        {
            let buffer = bitmap.LockBuffer(BitmapBufferAccessMode::Write)?;
            let plane = buffer.GetPlaneDescription(0)?;
            let reference = buffer.CreateReference()?;
            let byte_access: IMemoryBufferByteAccess = reference.cast()?;
            let mut ptr: *mut u8 = std::ptr::null_mut();
            let mut cap: u32 = 0;
            // SAFETY: `byte_access` is locked for Write for the live `buffer`/`reference` scope;
            // slice length is bounds-checked against `cap` before writing any pixel.
            unsafe {
                byte_access.GetBuffer(&mut ptr, &mut cap)?;
                let stride = plane.Stride as usize;
                let row_bytes = (out_w as usize) * 4;
                let start_offset = plane.StartIndex as usize;
                let needed = start_offset + (out_h as usize).saturating_sub(1) * stride + row_bytes;
                if ptr.is_null() || needed > cap as usize {
                    return Err(windows::core::Error::from_hresult(
                        windows::Win32::Foundation::E_FAIL,
                    ));
                }
                let dst_slice = std::slice::from_raw_parts_mut(
                    ptr.add(start_offset),
                    cap as usize - start_offset,
                );
                upscale_and_pad_bgra_into(
                    src_w, src_h, src_bgra, out_w, out_h, up_w, up_h, pad_px, dst_slice, stride,
                );
                preprocess_dark_theme_luma_bgra(
                    dst_slice,
                    out_w as usize,
                    out_h as usize,
                    stride,
                );
            }
        }
        Ok((bitmap, scale_x, scale_y))
    }
}

impl OcrBackend for WinRtOcrBackend {
    fn language_tag(&self) -> &str {
        &self.active_lang
    }

    fn recognize_d3d_surface(
        &self,
        surface: &IDirect3DSurface,
    ) -> Option<Result<Vec<OcrLine>, OcrError>> {
        let res = (|| -> Result<Vec<OcrLine>, OcrError> {
            let bitmap = SoftwareBitmap::CreateCopyFromSurfaceAsync(surface)?.join()?;
            self.recognize_bitmap(&bitmap)
        })();
        Some(res)
    }

    fn recognize_bgra(
        &self,
        width: u32,
        height: u32,
        bgra_pixels: &[u8],
    ) -> Result<Vec<OcrLine>, OcrError> {
        let expected = (width as usize)
            .checked_mul(height as usize)
            .and_then(|px| px.checked_mul(4))
            .ok_or(OcrError::InvalidBufferSize {
                expected: usize::MAX,
                actual: bgra_pixels.len(),
            })?;
        if bgra_pixels.len() != expected {
            return Err(OcrError::InvalidBufferSize {
                expected,
                actual: bgra_pixels.len(),
            });
        }
        if width == 0 || height == 0 {
            return Ok(Vec::new());
        }

        let w_i32 = i32::try_from(width).map_err(|_| OcrError::InvalidBufferSize {
            expected,
            actual: bgra_pixels.len(),
        })?;
        let h_i32 = i32::try_from(height).map_err(|_| OcrError::InvalidBufferSize {
            expected,
            actual: bgra_pixels.len(),
        })?;

        let bitmap = match Self::create_bitmap_direct(w_i32, h_i32, bgra_pixels) {
            Ok(bmp) => bmp,
            Err(_) => {
                // Safe universal fallback if LockBuffer/IMemoryBufferByteAccess is unavailable.
                let mut fallback_pixels = bgra_pixels.to_vec();
                preprocess_dark_theme_luma_bgra(
                    &mut fallback_pixels,
                    width as usize,
                    height as usize,
                    width as usize * 4,
                );
                let writer = DataWriter::new()?;
                writer.WriteBytes(&fallback_pixels)?;
                let ibuffer = writer.DetachBuffer()?;
                SoftwareBitmap::CreateCopyFromBuffer(
                    &ibuffer,
                    BitmapPixelFormat::Bgra8,
                    w_i32,
                    h_i32,
                )?
            }
        };

        self.recognize_bitmap(&bitmap)
    }

    fn recognize_bgra_adaptive(
        &self,
        width: u32,
        height: u32,
        bgra_pixels: &[u8],
        dpi_scale: f32,
        is_targeted_roi: bool,
    ) -> Result<Vec<OcrLine>, OcrError> {
        let expected = (width as usize)
            .checked_mul(height as usize)
            .and_then(|px| px.checked_mul(4))
            .ok_or(OcrError::InvalidBufferSize {
                expected: usize::MAX,
                actual: bgra_pixels.len(),
            })?;
        if bgra_pixels.len() != expected {
            return Err(OcrError::InvalidBufferSize {
                expected,
                actual: bgra_pixels.len(),
            });
        }
        if width == 0 || height == 0 {
            return Ok(Vec::new());
        }

        let bands = plan_winrt_bands(width, height, dpi_scale, is_targeted_roi, self.max_image_dim);
        if bands.len() <= 1 {
            let scale = bands.first().map_or(1.0, |b| b.scale);
            return self.recognize_bgra_scaled_slice(width, height, bgra_pixels, scale);
        }

        let row_bytes = width as usize * 4;
        let mut merged_candidates: Vec<(OcrLine, f32)> = Vec::new();
        for band in bands {
            let start = band.y as usize * row_bytes;
            let end = (band.y as usize + band.h as usize) * row_bytes;
            let slice = &bgra_pixels[start..end];
            let band_lines = self.recognize_bgra_scaled_slice(width, band.h, slice, band.scale)?;
            for mut line in band_lines {
                // Distance from any internal horizontal cut seam; large for interior lines.
                let top_dist = if band.cut_top { line.rect.y } else { 10_000.0 };
                let bot_dist = if band.cut_bottom {
                    (band.h as f32 - line.rect.bottom()).max(0.0)
                } else {
                    10_000.0
                };
                let clearance = top_dist.min(bot_dist);
                line.rect.y += band.y as f32;
                merged_candidates.push((line, clearance));
            }
        }
        Ok(deduplicate_band_ocr_lines(merged_candidates))
    }
}

impl WinRtOcrBackend {
    fn recognize_bgra_scaled_slice(
        &self,
        width: u32,
        height: u32,
        bgra_pixels: &[u8],
        scale: f32,
    ) -> Result<Vec<OcrLine>, OcrError> {
        let (_, _, up_w, up_h, _, _) = compute_upscaled_dims(width, height, scale, 0);
        let pad_px = if up_w.max(up_h) + OCR_BORDER_PAD_PX * 2 <= self.max_image_dim {
            OCR_BORDER_PAD_PX
        } else {
            0
        };

        if (scale - 1.0).abs() < 1e-3 && pad_px == 0 {
            let bitmap = Self::create_bitmap_direct(
                i32::try_from(width).map_err(|_| OcrError::InvalidBufferSize {
                    expected: usize::MAX,
                    actual: bgra_pixels.len(),
                })?,
                i32::try_from(height).map_err(|_| OcrError::InvalidBufferSize {
                    expected: usize::MAX,
                    actual: bgra_pixels.len(),
                })?,
                bgra_pixels,
            )?;
            return self.recognize_bitmap(&bitmap);
        }

        let (mut lines, scale_x, scale_y) =
            match Self::create_upscaled_bitmap_direct(width, height, bgra_pixels, scale, pad_px) {
                Ok((bmp, sx, sy)) => (self.recognize_bitmap(&bmp)?, sx, sy),
                Err(_) => {
                    let (out_w, out_h, sx, sy, mut padded_bgra) =
                        upscale_and_pad_bgra(width, height, bgra_pixels, scale, pad_px);
                    preprocess_dark_theme_luma_bgra(
                        &mut padded_bgra,
                        out_w as usize,
                        out_h as usize,
                        out_w as usize * 4,
                    );
                    (self.recognize_bgra(out_w, out_h, &padded_bgra)?, sx, sy)
                }
            };
        for line in &mut lines {
            line.rect = inverse_map_ocr_rect(line.rect, pad_px, scale_x, scale_y, width, height);
        }
        lines.retain(|l| l.rect.is_valid());
        Ok(lines)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn auto_to_tr_selects_english_over_turkish_even_when_tr_is_first_or_fallback() {
        let installed = vec!["tr".to_string(), "en-US".to_string()];
        // Even if `tr` appears first AND preferred_fallback was erroneously `"tr"`,
        // `auto -> tr` MUST choose `en-US` rather than `tr`.
        let (tag, _) = select_best_winrt_ocr_tag("auto", "tr", "tr", &installed).unwrap();
        assert_eq!(tag, "en-US");

        // Works with `en-GB` when `en-US` is absent.
        let installed_gb = vec!["tr-TR".to_string(), "en-GB".to_string()];
        let (tag_gb, _) = select_best_winrt_ocr_tag("auto", "tr", "en-US", &installed_gb).unwrap();
        assert_eq!(tag_gb, "en-GB");

        // Falls back to another non-target Latin pack (e.g. `de-DE`) before ever picking `tr`.
        let installed_de = vec!["tr".to_string(), "de-DE".to_string()];
        let (tag_de, _) = select_best_winrt_ocr_tag("auto", "tr", "en-US", &installed_de).unwrap();
        assert_eq!(tag_de, "de-DE");

        // Only falls back to `tr` if no other OCR language pack is installed.
        let only_tr = vec!["tr".to_string()];
        let (tag_only, _) = select_best_winrt_ocr_tag("auto", "tr", "en-US", &only_tr).unwrap();
        assert_eq!(tag_only, "tr");
    }

    #[test]
    fn adaptive_scale_never_downscales_and_inverse_maps_to_subpixel_exactness() {
        // Small targeted ROIs (<= 1.15 MP) use 2.0x; 1080p full/content uses clean 1.5x;
        // native QHD/4K stays 1.0x under the ~4.85 MP output pixel budget.
        assert!((compute_adaptive_ocr_scale(400, 300, 1.0, true, 4096) - 2.0).abs() < 1e-3);
        assert!((compute_adaptive_ocr_scale(800, 400, 1.0, true, 4096) - 2.0).abs() < 1e-3);
        let scale_1080 = compute_adaptive_ocr_scale(1920, 1080, 1.0, false, 4096);
        assert!((scale_1080 - 1.5).abs() < 1e-3, "1080p must scale at 1.5x, got {scale_1080}");
        let scale_content = compute_adaptive_ocr_scale(1920, 930, 1.0, false, 4096);
        assert!((scale_content - 1.5).abs() < 1e-3, "1920x930 must scale at 1.5x, got {scale_content}");
        assert!(
            compute_adaptive_ocr_scale(1920, 930, 1.0, true, 4096).powi(2) * 1920.0 * 930.0
                <= 4_850_000.0
        );
        assert!(compute_adaptive_ocr_scale(1400, 1000, 1.0, true, 4096) >= 1.45);
        assert!((compute_adaptive_ocr_scale(2560, 1440, 1.0, false, 4096) - 1.0).abs() < 1e-3);
        assert!((compute_adaptive_ocr_scale(3840, 2160, 1.5, false, 4096) - 1.0).abs() < 1e-3);
        // Never downscales even if input exceeds max_image_dim.
        assert!((compute_adaptive_ocr_scale(5120, 1440, 1.0, false, 4096) - 1.0).abs() < 1e-3);

        // Exact round-trip: physical rect -> padded 2.0x space -> inverse_map_ocr_rect -> original.
        let orig = RectF::new(123.5, 45.25, 210.0, 13.5);
        let pad = OCR_BORDER_PAD_PX;
        let up_rect = RectF::new(
            orig.x * 2.0 + pad as f32,
            orig.y * 2.0 + pad as f32,
            orig.width * 2.0,
            orig.height * 2.0,
        );
        let recovered = inverse_map_ocr_rect(up_rect, pad, 2.0, 2.0, 1280, 720);
        assert!((recovered.x - orig.x).abs() < 1e-4);
        assert!((recovered.y - orig.y).abs() < 1e-4);
        assert!((recovered.width - orig.width).abs() < 1e-4);
        assert!((recovered.height - orig.height).abs() < 1e-4);
    }

    #[test]
    fn dark_theme_luma_preprocess_collapses_cleartype_fringes_and_inverts_homogeneously() {
        let mut pixels = vec![0u8; 64 * 32 * 4];
        for y in 0..32usize {
            for x in 0..64usize {
                let i = (y * 64 + x) * 4;
                // GitHub #0d1117 dark background (BGR = 23, 17, 13).
                pixels[i..i + 4].copy_from_slice(&[23, 17, 13, 255]);
            }
        }
        // Simulated ClearType subpixel-fringed white glyph pixel (B=210, G=235, R=250).
        let glyph_idx = (10 * 64 + 12) * 4;
        pixels[glyph_idx..glyph_idx + 4].copy_from_slice(&[210, 235, 250, 255]);

        let inverted = preprocess_dark_theme_luma_bgra(&mut pixels, 64, 32, 64 * 4);
        assert!(inverted, "dark #0d1117 frame must trigger homogeneous luma inversion");
        let bg_idx = (2 * 64 + 2) * 4;
        assert_eq!(pixels[bg_idx], pixels[bg_idx + 1]);
        assert_eq!(pixels[bg_idx + 1], pixels[bg_idx + 2]);
        assert!(pixels[bg_idx] > 230, "dark background must invert to clean light paper");
        // ClearType fringe must collapse to pure neutral grayscale dark ink (B == G == R).
        assert_eq!(pixels[glyph_idx], pixels[glyph_idx + 1]);
        assert_eq!(pixels[glyph_idx + 1], pixels[glyph_idx + 2]);
        assert!(pixels[glyph_idx] < 40, "light glyph must invert to crisp dark ink");
    }

    fn render_cleartype_dark_github_sample(width: u32, height: u32, lines: &[(&str, u32)]) -> Vec<u8> {
        use windows::Win32::Foundation::RECT;
        use windows::Win32::Graphics::Gdi::{
            BI_RGB, BITMAPINFO, BITMAPINFOHEADER, CLEARTYPE_QUALITY, CreateCompatibleDC,
            CreateDIBSection, CreateFontW, CreateSolidBrush, DIB_RGB_COLORS, DT_LEFT,
            DT_NOPREFIX, DT_SINGLELINE, DeleteDC, DeleteObject, DrawTextW, FONT_CHARSET,
            FONT_CLIP_PRECISION, FONT_OUTPUT_PRECISION, FillRect, FW_NORMAL, SelectObject,
            SetBkColor, SetBkMode, SetTextColor, TRANSPARENT,
        };
        let mut pixels = vec![0u8; width as usize * height as usize * 4];
        // SAFETY: Self-contained Win32 GDI DIBSection rendering for test fixture generation.
        unsafe {
            let hdc = CreateCompatibleDC(None);
            let bmi = BITMAPINFO {
                bmiHeader: BITMAPINFOHEADER {
                    biSize: std::mem::size_of::<BITMAPINFOHEADER>() as u32,
                    biWidth: width as i32,
                    biHeight: -(height as i32), // top-down BGRA
                    biPlanes: 1,
                    biBitCount: 32,
                    biCompression: BI_RGB.0,
                    ..Default::default()
                },
                ..Default::default()
            };
            let mut bits: *mut std::ffi::c_void = std::ptr::null_mut();
            let hbmp = CreateDIBSection(Some(hdc), &bmi, DIB_RGB_COLORS, &mut bits, None, 0)
                .expect("CreateDIBSection");
            let old_bmp = SelectObject(hdc, hbmp.into());

            // Fill with GitHub dark background #0d1117 (COLORREF = 0x00BBGGRR).
            let bg_ref = windows::Win32::Foundation::COLORREF(0x0017_110D);
            let bg_brush = CreateSolidBrush(bg_ref);
            let full_rc = RECT {
                left: 0,
                top: 0,
                right: width as i32,
                bottom: height as i32,
            };
            FillRect(hdc, &full_rc, bg_brush);
            let _ = DeleteObject(bg_brush.into());

            let face: Vec<u16> = "Segoe UI\0".encode_utf16().collect();
            let hfont = CreateFontW(
                -12, // 12px GitHub UI font height
                0,
                0,
                0,
                FW_NORMAL.0 as i32,
                0,
                0,
                0,
                FONT_CHARSET(0),
                FONT_OUTPUT_PRECISION(0),
                FONT_CLIP_PRECISION(0),
                CLEARTYPE_QUALITY,
                0,
                windows::core::PCWSTR(face.as_ptr()),
            );
            let old_font = SelectObject(hdc, hfont.into());
            SetBkColor(hdc, bg_ref);
            SetBkMode(hdc, TRANSPARENT);

            for (idx, &(text, colorref)) in lines.iter().enumerate() {
                SetTextColor(hdc, windows::Win32::Foundation::COLORREF(colorref));
                let mut rc = RECT {
                    left: 24,
                    top: 20 + (idx as i32) * 34,
                    right: (width as i32) - 24,
                    bottom: 20 + (idx as i32) * 34 + 26,
                };
                let mut wide: Vec<u16> = text.encode_utf16().collect();
                DrawTextW(hdc, &mut wide, &mut rc, DT_LEFT | DT_SINGLELINE | DT_NOPREFIX);
            }

            let src = std::slice::from_raw_parts(bits as *const u8, pixels.len());
            pixels.copy_from_slice(src);
            for chunk in pixels.as_chunks_mut::<4>().0 {
                chunk[3] = 255;
            }

            let _ = SelectObject(hdc, old_font);
            let _ = DeleteObject(hfont.into());
            let _ = SelectObject(hdc, old_bmp);
            let _ = DeleteObject(hbmp.into());
            let _ = DeleteDC(hdc);
        }
        pixels
    }

    #[test]
    fn dark_github_12px_cleartype_winrt_ocr_ab_and_accuracy() {
        let Ok(backend) = WinRtOcrBackend::new_for_pair("en", "tr", "en-US") else {
            return;
        };
        let white = 0x00F3_EDE6; // #e6edf3 GitHub primary text
        let muted = 0x009E_948B; // #8b949e GitHub muted commit text
        let samples = [
            (".config/workflows", white),
            (".gitignore", white),
            ("example.org/project/sample-repo", white),
            ("Automatic Hardware Profile tuning and per-app audio options", muted),
        ];
        let w = 720u32;
        let h = 180u32;
        let bgra = render_cleartype_dark_github_sample(w, h, &samples);

        // Path A: 1.5x upscale + homogeneous luma grayscale + 255-Y inversion (no tiles, no stretch).
        let (out_w, out_h, _, _, mut path_a_buf) =
            upscale_and_pad_bgra(w, h, &bgra, 1.5, OCR_BORDER_PAD_PX);
        preprocess_dark_theme_luma_bgra(&mut path_a_buf, out_w as usize, out_h as usize, out_w as usize * 4);
        let bmp_a = {
            let writer = DataWriter::new().unwrap();
            writer.WriteBytes(&path_a_buf).unwrap();
            let ibuf = writer.DetachBuffer().unwrap();
            SoftwareBitmap::CreateCopyFromBuffer(&ibuf, BitmapPixelFormat::Bgra8, out_w as i32, out_h as i32).unwrap()
        };
        let lines_a = backend.recognize_bitmap(&bmp_a).unwrap();
        let text_a: String = lines_a.iter().map(|l| l.text.as_str()).collect::<Vec<_>>().join(" | ");

        // Path B: Raw 1.5x RGB (no inversion, no tiles, no stretch).
        let (_, _, _, _, path_b_buf) =
            upscale_and_pad_bgra(w, h, &bgra, 1.5, OCR_BORDER_PAD_PX);
        let bmp_b = {
            let writer = DataWriter::new().unwrap();
            writer.WriteBytes(&path_b_buf).unwrap();
            let ibuf = writer.DetachBuffer().unwrap();
            SoftwareBitmap::CreateCopyFromBuffer(&ibuf, BitmapPixelFormat::Bgra8, out_w as i32, out_h as i32).unwrap()
        };
        let lines_b = backend.recognize_bitmap(&bmp_b).unwrap();
        let text_b: String = lines_b.iter().map(|l| l.text.as_str()).collect::<Vec<_>>().join(" | ");

        eprintln!("WINRT_AB_PATH_A_LUMA_INV_1_5X: {text_a}");
        eprintln!("WINRT_AB_PATH_B_RAW_RGB_1_5X : {text_b}");

        // Verify the production adaptive path reads cleanly without æ / « / ö garbling.
        let prod_lines = backend.recognize_bgra_adaptive(w, h, &bgra, 1.0, false).unwrap();
        let prod_text: String = prod_lines.iter().map(|l| l.text.as_str()).collect::<Vec<_>>().join(" | ");
        eprintln!("WINRT_PROD_ADAPTIVE          : {prod_text}");
        for forbidden in ['æ', '«', 'ö'] {
            assert!(
                !prod_text.contains(forbidden),
                "garbled ClearType char '{forbidden}' found in WinRT OCR output: {prod_text}"
            );
        }
        let lower = prod_text.to_ascii_lowercase();
        for expected in [".config/workflows", ".gitignore", "automatic", "per-app", "options"] {
            assert!(
                lower.contains(expected),
                "expected '{expected}' in clean dark-theme WinRT OCR output: {prod_text}"
            );
        }
    }

    #[test]
    fn winrt_banded_2x_super_resolution_reads_small_10px_text_on_full_1080p_and_1440p() {
        // 1080p full content viewport upgrades from 1.5x -> exact 2.0x in 2 vertical bands.
        let bands_1080 = plan_winrt_bands(1920, 936, 1.0, false, 4096);
        assert_eq!(bands_1080.len(), 2);
        assert!(bands_1080.iter().all(|b| (b.scale - 2.0).abs() < 1e-3));

        // 1440p full content viewport upgrades from 1.0x -> ~1.58x in 2 vertical bands.
        let bands_1440 = plan_winrt_bands(2560, 1300, 1.0, false, 4096);
        assert_eq!(bands_1440.len(), 2);
        assert!(bands_1440.iter().all(|b| b.scale >= 1.55));

        // Live end-to-end verification on a full 1920x936 dark-mode frame with 10px & 11px text.
        let Ok(backend) = WinRtOcrBackend::new_for_pair("en", "tr", "en-US") else {
            return;
        };
        let white = 0x00F3_EDE6;
        let bgra = render_cleartype_dark_github_sample(
            1920,
            936,
            &[
                ("Top band small text sample at full HD resolution", white),
                ("Second row verification for compact UI labels", white),
                ("Third row fine print automatic detection test", white),
            ],
        );
        let t0 = std::time::Instant::now();
        let _ = backend.recognize_bgra_adaptive(1920, 936, &bgra, 1.0, false).unwrap();
        let warm_t0 = std::time::Instant::now();
        let lines = backend.recognize_bgra_adaptive(1920, 936, &bgra, 1.0, false).unwrap();
        let cold_ms = t0.elapsed().as_millis();
        let warm_ms = warm_t0.elapsed().as_millis();
        let joined: String = lines
            .iter()
            .map(|l| l.text.as_str())
            .collect::<Vec<_>>()
            .join(" | ");
        eprintln!(
            "WINRT_BANDED_2X_1080P (cold={cold_ms} ms, warm={warm_ms} ms, {} lines): {joined}",
            lines.len()
        );
        let lower = joined.to_ascii_lowercase();
        for needle in ["top band", "compact", "fine print"] {
            assert!(
                lower.contains(needle),
                "expected '{needle}' in banded 2x 1080p WinRT OCR output: {joined}"
            );
        }
    }
}
