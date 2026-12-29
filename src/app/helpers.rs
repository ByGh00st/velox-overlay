use crate::ocr::OcrBackend;
use crate::ocr::winrt::compute_adaptive_ocr_scale;
use crate::types::{RectF, RgbaColor};

/// Re-reads one suspiciously short fragment from a wide full-screen web row using a small 2x
/// WinRT ROI. This keeps the normal full-screen pass at 1x while recovering 10–14 px prose that
/// WinRT sometimes reports as only a short middle fragment on dense wide serif pages.
pub(super) fn rescue_partial_wide_viewport_lines(
    ocr: &dyn OcrBackend,
    lines: &mut Vec<crate::types::OcrLine>,
    bgra: &[u8],
    width: u32,
    height: u32,
    dpi_scale: f32,
) -> Result<usize, crate::error::OcrError> {
    if !(1400..=2048).contains(&width)
        || height < 128
        || bgra.len() != (width as usize) * (height as usize) * 4
    {
        return Ok(0);
    }
    let Some((line_idx, original)) = lines
        .iter()
        .enumerate()
        .filter(|(_, line)| is_partial_wide_prose_candidate(line, width))
        .max_by_key(|(_, line)| line.text.chars().filter(|c| c.is_alphabetic()).count())
        .map(|(idx, line)| (idx, line.clone()))
    else {
        return Ok(0);
    };
    let Some((band_y, band_h)) = small_text_rescue_band(original.rect, height) else {
        return Ok(0);
    };
    // 1920x~70 px remains below the WinRT 1.2 MP upscale budget, so this one narrow re-read is
    // integer 2x without paying the ~1 s cost of scaling the complete 1080p frame.
    if compute_adaptive_ocr_scale(width, band_h, dpi_scale, true, 4096) < 1.99 {
        return Ok(0);
    }
    let crop_start = band_y as usize * width as usize * 4;
    let crop_end = (band_y as usize + band_h as usize) * width as usize * 4;
    let crop = &bgra[crop_start..crop_end];
    let mut rescanned = ocr.recognize_bgra_adaptive(width, band_h, crop, dpi_scale, true)?;
    for line in &mut rescanned {
        line.rect.y += band_y as f32;
    }
    let Some(best) = rescanned
        .into_iter()
        .filter(|line| {
            same_visual_text_row(original.rect, line.rect)
                && line.rect.x < original.rect.right() + 8.0
                && line.rect.right() > original.rect.x - 8.0
        })
        .max_by_key(|line| line.text.chars().filter(|c| c.is_alphabetic()).count())
    else {
        return Ok(0);
    };
    let old_chars = original.text.chars().filter(|c| c.is_alphabetic()).count();
    let new_chars = best.text.chars().filter(|c| c.is_alphabetic()).count();
    let required_gain = if old_chars >= 24 { 8 } else { 2 };
    if new_chars < old_chars.saturating_add(required_gain)
        && best.rect.width < original.rect.width * 1.25
    {
        return Ok(0);
    }

    let full_row_box = best.rect;
    let original_row = original.rect;
    let row_height = original_row.height.max(full_row_box.height).max(8.0);
    let mut rebuilt = Vec::with_capacity(lines.len());
    for (idx, line) in lines.drain(..).enumerate() {
        if idx == line_idx {
            rebuilt.push(best.clone());
            continue;
        }
        let same_row = same_visual_text_row(original_row, line.rect);
        let inside_recovered_span =
            line.rect.x >= full_row_box.x - 4.0 && line.rect.right() <= full_row_box.right() + 4.0;
        if !(same_row && inside_recovered_span && line.rect.height <= row_height * 1.8) {
            rebuilt.push(line);
        }
    }
    *lines = rebuilt;
    Ok(1)
}

#[inline]
pub(super) fn is_partial_wide_prose_candidate(line: &crate::types::OcrLine, viewport_width: u32) -> bool {
    let alphabetic = line.text.chars().filter(|c| c.is_alphabetic()).count();
    line.rect.is_valid()
        && line.rect.height <= 24.0
        && line.rect.width <= viewport_width as f32 * 0.42
        && alphabetic >= if line.rect.height <= 14.0 { 4 } else { 32 }
}

#[inline]
fn same_visual_text_row(a: RectF, b: RectF) -> bool {
    let ac = a.y + a.height * 0.5;
    let bc = b.y + b.height * 0.5;
    (ac - bc).abs() <= (a.height.max(b.height) * 0.65).max(5.0)
}

pub(super) fn small_text_rescue_band(rect: RectF, frame_height: u32) -> Option<(u32, u32)> {
    if !rect.is_valid() || frame_height == 0 {
        return None;
    }
    let pad = (rect.height * 1.5 + 8.0).clamp(18.0, 30.0);
    let top = (rect.y - pad).floor().max(0.0) as u32;
    let bottom = (rect.bottom() + pad).ceil().min(frame_height as f32) as u32;
    (bottom > top).then_some((top, bottom - top))
}

/// Fast per-line ink color sampler over CPU BGRA ROI pixels (< 0.1 ms per screen) used to
/// keep differently styled card rows (e.g. blue link titles vs dark body copy vs muted metadata)
/// from merging together.
pub(super) fn sample_line_ink_colors_bgra(
    bgra: &[u8],
    width: u32,
    height: u32,
    lines: &[crate::types::OcrLine],
) -> Vec<Option<RgbaColor>> {
    let w = width as usize;
    let h = height as usize;
    if w == 0 || h == 0 || bgra.len() < w * h * 4 {
        return vec![None; lines.len()];
    }
    let px_rgb = |x: usize, y: usize| -> (f32, f32, f32) {
        let idx = (y * w + x) * 4;
        (
            f32::from(bgra[idx + 2]) / 255.0,
            f32::from(bgra[idx + 1]) / 255.0,
            f32::from(bgra[idx]) / 255.0,
        )
    };
    let luma = |r: f32, g: f32, b: f32| 0.2126 * r + 0.7152 * g + 0.0722 * b;

    lines
        .iter()
        .map(|line| {
            let r = line.rect;
            if !r.is_valid() {
                return None;
            }
            let x0 = (r.x.floor().max(0.0) as usize).min(w - 1);
            let x1 = (r.right().ceil().max(0.0) as usize).min(w - 1);
            let y_top = (r.y.floor() as isize - 2).clamp(0, (h - 1) as isize) as usize;
            let y_bot = (r.bottom().ceil() as isize + 2).clamp(0, (h - 1) as isize) as usize;
            let mut bg_lumas = [0.0f32; 8];
            for (i, slot) in bg_lumas.iter_mut().enumerate() {
                let tx = (i as f32 + 0.5) / 8.0;
                let sx = x0 + (((x1 - x0) as f32) * tx) as usize;
                let (cr, cg, cb) = px_rgb(sx.min(w - 1), if i % 2 == 0 { y_top } else { y_bot });
                *slot = luma(cr, cg, cb);
            }
            bg_lumas.sort_by(f32::total_cmp);
            let bg_l = bg_lumas[5]; // 75th percentile resists adjacent dark text on light pages.

            let mut sum = (0.0f32, 0.0f32, 0.0f32);
            let mut cnt = 0.0f32;
            for iy in 0..3 {
                let sy =
                    (r.y + r.height * (iy as f32 + 0.5) / 3.0).clamp(0.0, (h - 1) as f32) as usize;
                for ix in 0..10 {
                    let sx = (r.x + r.width * (ix as f32 + 0.5) / 10.0).clamp(0.0, (w - 1) as f32)
                        as usize;
                    let (cr, cg, cb) = px_rgb(sx, sy);
                    if (luma(cr, cg, cb) - bg_l).abs() >= 0.18 {
                        sum.0 += cr;
                        sum.1 += cg;
                        sum.2 += cb;
                        cnt += 1.0;
                    }
                }
            }
            if cnt >= 2.0 {
                Some(RgbaColor::new(sum.0 / cnt, sum.1 / cnt, sum.2 / cnt, 1.0))
            } else {
                None
            }
        })
        .collect()
}

/// Returns `true` when `translated` is effectively identical to `source` (ignoring case,
/// whitespace, and outer punctuation), preventing the overlay from painting opaque boxes
/// over brand names, code tokens, or text already written in the target language.
pub(crate) fn is_effectively_same_text(source: &str, translated: &str) -> bool {
    let norm = |s: &str| -> String {
        s.chars()
            .filter(|c| c.is_alphanumeric())
            .flat_map(char::to_lowercase)
            .collect()
    };
    let a = norm(source);
    let b = norm(translated);
    a.is_empty() || b.is_empty() || a == b
}

/// Retries unchanged non-target text (both short 1–8 word comic/UI words and long prose)
/// once per source hash across all supported source languages (not only English).
pub(super) fn should_retry_unchanged_english_text(
    source: &str,
    source_lang: &str,
    target_lang: &str,
) -> bool {
    if source_lang.eq_ignore_ascii_case(target_lang) {
        return false;
    }
    let trimmed = source.trim();
    if trimmed.is_empty()
        || trimmed.starts_with("http://")
        || trimmed.starts_with("https://")
        || trimmed.contains("::")
        || trimmed.contains('/')
    {
        return false;
    }
    let letters = trimmed.chars().filter(|ch| ch.is_alphabetic()).count();
    letters >= 1
}

/// Collapses dramatic comic letter stretching (`"NOOOOO!!"` -> `"No!!"`, `"WHAAAAT?!"` -> `"What?!"`,
/// `"STOOOP!"` -> `"Stop!"`) down to at most 2 repeated letters (or 1 when >= 3 identical vowels
/// stretch a single word) so student NMT models recognize and translate the base word cleanly.
fn collapse_comic_elongation(word: &str) -> String {
    let chars: Vec<char> = word.chars().collect();
    if chars.len() < 4 {
        return word.to_string();
    }
    let mut out = String::with_capacity(word.len());
    let mut i = 0usize;
    while i < chars.len() {
        let ch = chars[i];
        let mut run = 1usize;
        while i + run < chars.len() && chars[i + run] == ch {
            run += 1;
        }
        if ch.is_ascii_alphabetic() && run >= 3 {
            out.push(ch);
        } else {
            for _ in 0..run {
                out.push(ch);
            }
        }
        i += run;
    }
    out
}

/// Normalizes short ALL-CAPS, elongated, or stuttered comic cues (`"WAIT"` -> `"Wait."`,
/// `"S-stop.."` -> `"Stop.."`, `"W-W-WHAT?!"` -> `"What?!"`, `"NOOOOO!!"` -> `"No!!"`,
/// `"I'M READY"` -> `"I'm ready."`) for a single NMT retry.
pub(super) fn normalize_short_comic_retry_hint(input: &str) -> (String, bool) {
    let trimmed = input.trim();
    let words: Vec<&str> = trimmed.split_whitespace().collect();
    if words.len() <= 8 && !trimmed.is_empty() {
        let mut normalized_words = Vec::with_capacity(words.len());
        for (idx, &raw_word) in words.iter().enumerate() {
            let mut w = raw_word.to_lowercase();
            // De-stutter multi-prefix comic hyphenated stutters (`s-stop..`, `w-w-what?!`, `i-i`).
            loop {
                let bytes = w.as_bytes();
                if bytes.len() >= 3
                    && bytes[0].is_ascii_alphabetic()
                    && bytes[1] == b'-'
                    && bytes[2].is_ascii_alphabetic()
                    && bytes[0] == bytes[2]
                {
                    w = w[2..].to_string();
                } else {
                    break;
                }
            }
            w = collapse_comic_elongation(&w);
            // Preserve English first-person pronoun `I` and its contractions (`I'm`, `I'll`, etc.).
            let is_i_pronoun = matches!(
                w.trim_matches(|c: char| !c.is_alphanumeric() && c != '\'' && c != '’'),
                "i" | "i'm" | "i'll" | "i've" | "i'd" | "i’m" | "i’ll" | "i’ve" | "i’d"
            );
            if (idx == 0 || is_i_pronoun)
                && let Some(first_alpha_idx) = w.find(|c: char| c.is_alphabetic())
            {
                let ch = w[first_alpha_idx..].chars().next().unwrap_or(' ');
                let upper: String = ch.to_uppercase().collect();
                w.replace_range(first_alpha_idx..first_alpha_idx + ch.len_utf8(), &upper);
            }
            normalized_words.push(w);
        }
        let mut s = normalized_words.join(" ");
        let needs_period = !s.ends_with(['.', '!', '?', '…', ':', '。', '！', '？']);
        if needs_period {
            s.push('.');
        }
        (s, needs_period)
    } else {
        (trimmed.to_string(), false)
    }
}

pub(super) fn strip_synthetic_retry_period(text: &str, added_period: bool) -> &str {
    let trimmed = text.trim();
    if added_period && !trimmed.ends_with("..") {
        trimmed.strip_suffix('.').unwrap_or(trimmed).trim_end()
    } else {
        trimmed
    }
}

/// Detects RTL manga source languages or double-page spreads spanning both viewport halves.
pub(super) fn should_prioritize_rtl_manga_spread(rects: &[RectF], view_w: f32, source_lang: &str) -> bool {
    if matches!(
        source_lang.to_ascii_lowercase().as_str(),
        "ja" | "ar" | "zh-tw"
    ) {
        return true;
    }
    let has_left = rects.iter().any(|r| r.x + r.width * 0.5 < view_w * 0.45);
    let has_right = rects.iter().any(|r| r.x + r.width * 0.5 > view_w * 0.55);
    has_left && has_right
}

/// Orders NMT cache-miss waves: in RTL/double-page manga mode, right page renders first
/// (top-to-bottom, right-to-left) before the left page.
pub(super) fn sort_nmt_miss_priority(
    ordered_misses: &mut [(usize, String)],
    rects: &[RectF],
    view_w: f32,
    view_h: f32,
    rtl_manga_spread: bool,
) {
    ordered_misses.sort_by(|a, b| {
        let ra = rects[a.0];
        let rb = rects[b.0];
        if rtl_manga_spread {
            let right_a = ra.x + ra.width * 0.5 >= view_w * 0.5;
            let right_b = rb.x + rb.width * 0.5 >= view_w * 0.5;
            return right_b
                .cmp(&right_a)
                .then_with(|| ra.y.total_cmp(&rb.y))
                .then_with(|| rb.x.total_cmp(&ra.x));
        }
        let ya = ra.y + ra.height * 0.5;
        let yb = rb.y + rb.height * 0.5;
        let in_center_a = ya >= view_h * 0.12 && ya <= view_h * 0.88;
        let in_center_b = yb >= view_h * 0.12 && yb <= view_h * 0.88;
        in_center_b
            .cmp(&in_center_a)
            .then_with(|| ra.y.total_cmp(&rb.y))
            .then_with(|| ra.x.total_cmp(&rb.x))
    });
}

