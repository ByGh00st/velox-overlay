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

/// Computes an adaptive, never-downscaling upsample factor for `Windows.Media.Ocr`:
/// - Native 4K / high-DPI full viewports (`dpi_scale > 1.25 && max_dim >= 2400`) stay at `1.0x`.
/// - Small targeted ROIs / dirty strips upscale up to `2.0x`; larger selected regions use `1.45x`
///   to avoid multiplying megapixel OCR work for little accuracy gain.
/// - Standard-DPI (`<= 1080p` / `dpi_scale <= 1.25`) viewport scans upscale to `1.75x`.
///
/// Always capped strictly inside `max_image_dim` (including `2 * OCR_BORDER_PAD_PX`).
#[inline]
pub fn compute_adaptive_ocr_scale(
    width: u32,
    height: u32,
    dpi_scale: f32,
    is_targeted_roi: bool,
    max_image_dim: u32,
) -> f32 {
    let max_side = width.max(height);
    if max_side == 0 {
        return 1.0;
    }
    let desired = if is_targeted_roi && max_side <= 512 {
        2.0f32
    } else if dpi_scale > 1.25 && max_side >= 2400 {
        1.0f32
    } else {
        1.45f32
    };
    let usable_max = max_image_dim.saturating_sub(OCR_BORDER_PAD_PX * 2);
    if usable_max <= max_side {
        return 1.0;
    }
    let cap = (usable_max as f32) / (max_side as f32);
    desired.min(cap).max(1.0)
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

    // Sharpened Hermite S-curve weight remap: tightens 1px thin-serif stems (`who`, `when`)
    // compared to soft linear weights with zero extra per-pixel math.
    #[inline]
    fn sharpen_weight_256(frac: f32) -> u32 {
        let t = frac.clamp(0.0, 1.0);
        let smooth = t * t * (3.0 - 2.0 * t);
        let sharp = t + (smooth - t) * 0.60;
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

    // Packed u32 SWAR horizontal + vertical lerp for B+R and G channels (alpha = 255 for desktop
    // BGRA), followed by a zero-allocation in-L1 3-tap horizontal unsharp pass to keep thin serif
    // stems razor sharp for `Windows.Media.Ocr`.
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

        // In-place L1-cached 3-tap horizontal unsharp mask (`+0.375` edge boost) over the
        // non-padded image span so thin serif glyphs (`w`, `v`, `n`, `m`) stay crisp.
        if ow >= pad * 2 + 3 {
            let start = pad.max(1);
            let end = (ow - pad).min(ow - 1);
            let mut prev_b = i32::from(dst_row[(start - 1) * 4]);
            let mut prev_g = i32::from(dst_row[(start - 1) * 4 + 1]);
            let mut prev_r = i32::from(dst_row[(start - 1) * 4 + 2]);
            for ox in start..end {
                let idx = ox * 4;
                let cur_b = i32::from(dst_row[idx]);
                let cur_g = i32::from(dst_row[idx + 1]);
                let cur_r = i32::from(dst_row[idx + 2]);
                let nxt_b = i32::from(dst_row[idx + 4]);
                let nxt_g = i32::from(dst_row[idx + 5]);
                let nxt_r = i32::from(dst_row[idx + 6]);

                let sb = (cur_b + ((3 * (2 * cur_b - prev_b - nxt_b)) >> 4)).clamp(0, 255) as u8;
                let sg = (cur_g + ((3 * (2 * cur_g - prev_g - nxt_g)) >> 4)).clamp(0, 255) as u8;
                let sr = (cur_r + ((3 * (2 * cur_r - prev_r - nxt_r)) >> 4)).clamp(0, 255) as u8;

                prev_b = cur_b;
                prev_g = cur_g;
                prev_r = cur_r;

                dst_row[idx] = sb;
                dst_row[idx + 1] = sg;
                dst_row[idx + 2] = sr;
            }
        }
    }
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

    pub fn is_preferred_installed(&self) -> bool {
        self.preferred_installed
    }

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
                let writer = DataWriter::new()?;
                writer.WriteBytes(bgra_pixels)?;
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

        let scale = compute_adaptive_ocr_scale(
            width,
            height,
            dpi_scale,
            is_targeted_roi,
            self.max_image_dim,
        );
        let pad_px = if width.max(height) + OCR_BORDER_PAD_PX * 2 <= self.max_image_dim {
            OCR_BORDER_PAD_PX
        } else {
            0
        };

        if (scale - 1.0).abs() < 1e-3 && pad_px == 0 {
            return self.recognize_bgra(width, height, bgra_pixels);
        }

        let (mut lines, scale_x, scale_y) =
            match Self::create_upscaled_bitmap_direct(width, height, bgra_pixels, scale, pad_px) {
                Ok((bmp, sx, sy)) => (self.recognize_bitmap(&bmp)?, sx, sy),
                Err(_) => {
                    let (out_w, out_h, sx, sy, padded_bgra) =
                        upscale_and_pad_bgra(width, height, bgra_pixels, scale, pad_px);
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
        // Targeted ROI upscales 2.0x; standard 1080p upscales 1.45x; native 4K high-DPI stays 1.0x.
        assert!((compute_adaptive_ocr_scale(400, 300, 1.0, true, 4096) - 2.0).abs() < 1e-3);
        assert!((compute_adaptive_ocr_scale(800, 400, 1.0, true, 4096) - 1.45).abs() < 1e-3);
        assert!((compute_adaptive_ocr_scale(1920, 1080, 1.0, false, 4096) - 1.45).abs() < 1e-3);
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
}
