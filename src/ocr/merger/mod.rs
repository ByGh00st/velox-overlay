use crate::cache::TranslationCache;
use crate::lang::{ScriptFamily, char_script};
use crate::lang_detect::is_already_target_language;
use crate::types::{OcrLine, RectF, RgbaColor, TextBlock};

/// Groups OCR lines into coherent paragraphs / UI labels for default `auto -> tr` horizontal mode.
pub fn merge_lines_to_blocks(
    lines: &[OcrLine],
    roi_offset_x: f32,
    roi_offset_y: f32,
) -> Vec<TextBlock> {
    merge_lines_to_blocks_with_options(lines, roi_offset_x, roi_offset_y, "auto", "tr", false)
}

/// Groups OCR lines into coherent paragraphs / UI labels with multi-script filtering.
pub fn merge_lines_to_blocks_for_lang(
    lines: &[OcrLine],
    roi_offset_x: f32,
    roi_offset_y: f32,
    source_lang: &str,
    target_lang: &str,
) -> Vec<TextBlock> {
    merge_lines_to_blocks_with_options(
        lines,
        roi_offset_x,
        roi_offset_y,
        source_lang,
        target_lang,
        false,
    )
}

/// Groups OCR lines into coherent paragraphs or right-to-left vertical Manga speech bubbles.
///
/// When `manga_mode` is enabled (or vertical CJK columns are detected), vertical text columns
/// (`height > width * 1.35`) are clustered **right-to-left** per speech bubble, joined without
/// spurious ASCII spaces, and widened gently so horizontal Turkish translations remain readable.
pub fn merge_lines_to_blocks_with_options(
    lines: &[OcrLine],
    roi_offset_x: f32,
    roi_offset_y: f32,
    source_lang: &str,
    target_lang: &str,
    manga_mode: bool,
) -> Vec<TextBlock> {
    merge_lines_to_blocks_with_colors(
        lines,
        None,
        roi_offset_x,
        roi_offset_y,
        source_lang,
        target_lang,
        manga_mode,
    )
}

/// Groups OCR lines into coherent paragraphs or right-to-left vertical Manga speech bubbles,
/// optionally respecting per-line sampled foreground colors so differently styled rows on cards
/// (e.g. blue `user/repo` titles, dark body copy, muted metadata) never over-merge.
pub fn merge_lines_to_blocks_with_colors(
    lines: &[OcrLine],
    line_colors: Option<&[Option<RgbaColor>]>,
    roi_offset_x: f32,
    roi_offset_y: f32,
    source_lang: &str,
    target_lang: &str,
    manga_mode: bool,
) -> Vec<TextBlock> {
    merge_lines_to_blocks_with_colors_traced(
        lines,
        line_colors,
        roi_offset_x,
        roi_offset_y,
        source_lang,
        target_lang,
        manga_mode,
        0,
    )
}

/// Merges OCR lines into text blocks with optional per-line colors and structured `scan_id` tracing.
#[allow(clippy::too_many_arguments)]
pub fn merge_lines_to_blocks_with_colors_traced(
    lines: &[OcrLine],
    line_colors: Option<&[Option<RgbaColor>]>,
    roi_offset_x: f32,
    roi_offset_y: f32,
    source_lang: &str,
    target_lang: &str,
    manga_mode: bool,
    scan_id: u64,
) -> Vec<TextBlock> {
    merge_lines_to_blocks_with_frame_traced(
        lines,
        line_colors,
        roi_offset_x,
        roi_offset_y,
        source_lang,
        target_lang,
        manga_mode,
        None,
        scan_id,
    )
}

#[derive(Clone, Copy)]
pub(super) struct FrameBgra<'a> {
    pub(super) pixels: &'a [u8],
    pub(super) width: u32,
    pub(super) height: u32,
    pub(super) roi_offset_x: f32,
    pub(super) roi_offset_y: f32,
}

/// Merges OCR lines into blocks using the clean BGRA frame for manga divider detection, bubble
/// wall raycasting, and background/ink color sampling (with SFX translation enabled).
#[allow(clippy::too_many_arguments)]
pub fn merge_lines_to_blocks_with_frame_traced(
    lines: &[OcrLine],
    line_colors: Option<&[Option<RgbaColor>]>,
    roi_offset_x: f32,
    roi_offset_y: f32,
    source_lang: &str,
    target_lang: &str,
    manga_mode: bool,
    frame_bgra: Option<(&[u8], u32, u32)>,
    scan_id: u64,
) -> Vec<TextBlock> {
    merge_lines_to_blocks_with_frame_and_sfx_traced(
        lines,
        line_colors,
        roi_offset_x,
        roi_offset_y,
        source_lang,
        target_lang,
        manga_mode,
        true,
        frame_bgra,
        scan_id,
    )
}

/// Full OCR layout merger supporting horizontal paragraphs, right-to-left vertical manga bubbles,
/// clean-frame bubble/color probing, comic OCR artifact repair, and optional standalone SFX filtering.
#[allow(clippy::too_many_arguments)]
pub fn merge_lines_to_blocks_with_frame_and_sfx_traced(
    lines: &[OcrLine],
    line_colors: Option<&[Option<RgbaColor>]>,
    roi_offset_x: f32,
    roi_offset_y: f32,
    source_lang: &str,
    target_lang: &str,
    manga_mode: bool,
    translate_sfx: bool,
    frame_bgra: Option<(&[u8], u32, u32)>,
    scan_id: u64,
) -> Vec<TextBlock> {
    if lines.is_empty() {
        return Vec::new();
    }

    let frame = frame_bgra.and_then(|(pixels, width, height)| {
        let needed = (width as usize)
            .checked_mul(height as usize)
            .and_then(|px| px.checked_mul(4))?;
        (width >= 4 && height >= 4 && pixels.len() >= needed).then_some(FrameBgra {
            pixels,
            width,
            height,
            roi_offset_x,
            roi_offset_y,
        })
    });

    let mut dropped_empty = 0usize;
    let mut dropped_icon_noise = 0usize;
    let mut dropped_invalid_rect = 0usize;
    let mut dropped_code_identifier = 0usize;
    let mut language_guard_drops = 0usize;
    let mut code_guard_drops = 0usize;
    let trust_explicit_english =
        source_lang.eq_ignore_ascii_case("en") && target_lang.eq_ignore_ascii_case("tr");
    let items: Vec<(String, RectF, Option<RgbaColor>, bool)> = lines
        .iter()
        .enumerate()
        .filter_map(|(i, line)| {
            let raw = line.text.trim();
            let source_bbox = line.rect.translated(roi_offset_x, roi_offset_y);
            if raw.is_empty() {
                dropped_empty += 1;
                tracing::debug!(scan_id, line_index = i, source_bbox = ?source_bbox, source_text = %raw, reason = "empty", "OCR line dropped");
                return None;
            }
            if is_source_code_line(raw) && !trust_explicit_english && !manga_mode {
                code_guard_drops += 1;
                tracing::debug!(scan_id, line_index = i, source_bbox = ?source_bbox, text_len = raw.len(), reason = "code_guard", "OCR line dropped");
                return None;
            }
            if manga_mode && is_garbled_mixed_alphanumeric_sfx(raw) {
                tracing::debug!(scan_id, line_index = i, source_bbox = ?source_bbox, source_text = %raw, reason = "garbled_mixed_alphanumeric_sfx", "OCR line dropped");
                return None;
            }
            // Before merging, only drop pure non-alphabetic icon noise (`<`, `>`, `*`, `•`, `38`)
            // or icon+metric counters (`Y 1,234`). Short alphabetic tokens (`AM`, `an`, `I?`, `m?`)
            // stay eligible to merge with adjacent words on the same row.
            let raw_has_alpha = raw.chars().any(char::is_alphabetic);
            if !has_cjk_chars(raw) && (!raw_has_alpha || is_icon_plus_metric(raw)) && is_isolated_ui_icon_garbage(raw) {
                dropped_icon_noise += 1;
                tracing::debug!(scan_id, line_index = i, source_bbox = ?source_bbox, source_text = %raw, text_len = raw.len(), reason = "icon_noise", "OCR line dropped");
                return None;
            }
            let (stripped, had_ui_marker) = if manga_mode {
                (raw.to_string(), false)
            } else {
                strip_ui_icon_prefixes_with_flag(raw)
            };
            let trimmed = stripped.trim();
            let trimmed_has_alpha = trimmed.chars().any(char::is_alphabetic);
            if trimmed.is_empty()
                || (!has_cjk_chars(trimmed)
                    && (!trimmed_has_alpha || is_icon_plus_metric(trimmed))
                    && is_isolated_ui_icon_garbage(trimmed))
            {
                dropped_icon_noise += 1;
                tracing::debug!(scan_id, line_index = i, source_bbox = ?source_bbox, source_text = %raw, text_len = raw.len(), reason = "icon_prefix_or_noise", "OCR line dropped");
                return None;
            }
            let rect = source_bbox;
            if !rect.is_valid() {
                dropped_invalid_rect += 1;
                tracing::debug!(scan_id, line_index = i, source_bbox = ?rect, source_text = %trimmed, text_len = trimmed.len(), reason = "invalid_bbox", "OCR line dropped");
                return None;
            }
            // Explicit EN->TR bypasses language guessing, but short technical tags in web UI
            // remain identifiers. Manga lettering is handled separately above.
            if !manga_mode && is_code_or_repo_identifier(trimmed) {
                dropped_code_identifier += 1;
                tracing::debug!(scan_id, line_index = i, source_bbox = ?rect, source_text = %trimmed, text_len = trimmed.len(), reason = "code_or_repo_identifier", "OCR line dropped");
                return None;
            }
            let color = line_colors.and_then(|cs| cs.get(i).copied().flatten());
            Some((trimmed.to_string(), rect, color, had_ui_marker))
        })
        .collect();
    let accepted_lines = items.len();

    if items.is_empty() {
        tracing::info!(
            input_lines = lines.len(),
            accepted_lines = 0,
            dropped_empty,
            dropped_icon_noise,
            dropped_invalid_rect,
            dropped_code_identifier,
            language_guard_drops,
            code_guard_drops,
            output_blocks = 0,
            "OCR merger diagnostics"
        );
        return Vec::new();
    }

    let is_cjk_source = matches!(
        source_lang.to_ascii_lowercase().as_str(),
        "ja" | "zh-cn" | "zh-tw"
    );

    let mut vertical_items = Vec::new();
    let mut horizontal_items = Vec::new();

    if manga_mode || is_cjk_source {
        for (text, r, color, had_ui_marker) in items {
            if r.height > r.width * 1.35 && has_cjk_chars(&text) {
                vertical_items.push((text, r));
            } else {
                horizontal_items.push((text, r, color, had_ui_marker));
            }
        }
    } else {
        horizontal_items = items;
    }

    let mut blocks = Vec::new();
    if !vertical_items.is_empty() {
        blocks.extend(merge_vertical_manga_columns(
            vertical_items,
            source_lang,
            target_lang,
            manga_mode,
            frame,
            &mut language_guard_drops,
            scan_id,
        ));
    }
    if !horizontal_items.is_empty() {
        blocks.extend(merge_horizontal_lines(
            horizontal_items,
            source_lang,
            target_lang,
            manga_mode,
            frame,
            &mut language_guard_drops,
            scan_id,
        ));
    }
    if manga_mode && !translate_sfx {
        blocks.retain(|blk| !is_standalone_manga_sfx(&blk.source_text));
    }
    tracing::info!(
        input_lines = lines.len(),
        accepted_lines,
        dropped_empty,
        dropped_icon_noise,
        dropped_invalid_rect,
        dropped_code_identifier,
        language_guard_drops,
        code_guard_drops,
        output_blocks = blocks.len(),
        source_lang,
        target_lang,
        "OCR merger diagnostics"
    );
    blocks
}


mod color_probe;
mod filters;
#[cfg(test)]
mod tests;

use self::color_probe::{
    has_horizontal_visual_divider_between_lines, has_visual_divider_between_lines,
    probe_manga_bubble_bounds, sample_block_colors_from_frame,
};
pub use self::filters::{
    clean_english_ocr_artifacts, is_code_or_repo_identifier, is_isolated_ui_icon_garbage,
    is_source_code_line, is_standalone_manga_sfx, normalize_comic_all_caps,
    should_translate_for_mode, should_translate_for_target, should_translate_text,
    strip_ui_icon_prefixes,
};
use self::filters::{
    is_card_metadata_row, is_garbled_mixed_alphanumeric_sfx, is_icon_plus_metric,
    is_short_sidebar_label, looks_like_comic_all_caps, should_keep_or_translate,
    strip_ui_icon_prefixes_with_flag,
};
#[cfg(test)]
use self::filters::is_browser_zoom_widget;

fn has_cjk_chars(s: &str) -> bool {
    s.chars().any(|c| {
        matches!(
            char_script(c),
            Some(ScriptFamily::Japanese | ScriptFamily::Chinese | ScriptFamily::Korean)
        )
    })
}

#[inline]
fn starts_with_list_marker(s: &str) -> bool {
    let t = s.trim_start();
    t.starts_with(['•', '▪', '◦', '‣', '●', '○', '▸', '►'])
        || t.starts_with("- ")
        || t.starts_with("* ")
}

/// Clusters vertical Manga/CJK columns in authentic **right-to-left** reading order.
fn merge_vertical_manga_columns(
    mut columns: Vec<(String, RectF)>,
    source_lang: &str,
    target_lang: &str,
    manga_mode: bool,
    frame: Option<FrameBgra<'_>>,
    language_guard_drops: &mut usize,
    scan_id: u64,
) -> Vec<TextBlock> {
    // Sort right-to-left (highest X first), then top-to-bottom.
    columns.sort_by(|a, b| {
        b.1.right()
            .total_cmp(&a.1.right())
            .then_with(|| a.1.y.total_cmp(&b.1.y))
    });

    struct VerticalBubble {
        cols: Vec<String>,
        rect: RectF,
        last_col_rect: RectF,
        width_sum: f32,
    }

    let mut bubbles: Vec<VerticalBubble> = Vec::with_capacity(columns.len());

    for (text, rect) in columns {
        let mut best_idx: Option<usize> = None;
        let mut best_score = f32::MAX;

        for (idx, bubble) in bubbles.iter().enumerate() {
            let avg_w = bubble.width_sum / bubble.cols.len() as f32;
            let ref_w = avg_w.max(rect.width).max(10.0);

            // Column width similarity check (separates dialogue from giant brush SFX).
            let w_ratio = (avg_w / rect.width.max(1.0)).max(rect.width / avg_w.max(1.0));
            if w_ratio > 1.85 {
                continue;
            }

            // Horizontal proximity moving right-to-left: new column sits just left of `last_col_rect`.
            let h_gap = bubble.last_col_rect.x - rect.right();
            if h_gap < -ref_w * 0.45 || h_gap > ref_w * 1.75 {
                continue;
            }

            // Vertical overlap or top-edge alignment within the same speech bubble.
            let vert_overlap =
                (rect.bottom().min(bubble.rect.bottom()) - rect.y.max(bubble.rect.y)).max(0.0);
            let min_h = rect.height.min(bubble.rect.height).max(1.0);
            let overlap_ratio = vert_overlap / min_h;
            let top_diff = (rect.y - bubble.rect.y).abs();

            if !(overlap_ratio >= 0.30 || top_diff <= ref_w * 2.2) {
                continue;
            }

            let score = h_gap.abs() + top_diff * 0.2;
            if score < best_score {
                best_score = score;
                best_idx = Some(idx);
            }
        }

        if let Some(idx) = best_idx {
            let b = &mut bubbles[idx];
            b.cols.push(text);
            b.rect = b.rect.union(rect);
            b.last_col_rect = rect;
            b.width_sum += rect.width;
        } else {
            bubbles.push(VerticalBubble {
                cols: vec![text],
                rect,
                last_col_rect: rect,
                width_sum: rect.width,
            });
        }
    }

    bubbles
        .into_iter()
        .filter_map(|b| {
            // CJK vertical columns join without spaces for accurate Japanese/Chinese NMT.
            let merged: String = b.cols.iter().map(|s| s.trim()).collect();
            if !should_keep_or_translate(&merged, source_lang, target_lang, manga_mode) {
                *language_guard_drops += 1;
                tracing::debug!(scan_id, source_bbox = ?b.rect, source_text = %merged, text_len = merged.len(), reason = "language_guard", "merged OCR block dropped");
                return None;
            }
            let (source_hash, normalized) = TranslationCache::hash_text(&merged);
            let col_count = b.cols.len();
            let avg_col_w = b.width_sum / col_count as f32;
            let bubble_bounds = frame.and_then(|f| probe_manga_bubble_bounds(f, b.rect));

            // Sample foreground/background from the true text column `b.rect` (before widening).
            let sampled_colors =
                frame.and_then(|f| sample_block_colors_from_frame(f, b.rect, bubble_bounds, true));
            // Widen narrow vertical speech bubbles horizontally around their center so
            // horizontal Turkish sentences remain crisp and readable inside the bubble.
            let render_rect = widen_vertical_bubble(b.rect);
            Some(TextBlock {
                source_text: normalized,
                source_hash,
                rect: render_rect,
                line_count: col_count,
                avg_line_height: avg_col_w.clamp(14.0, 26.0),
                bubble_bounds,
                sampled_colors,
            })
        })
        .collect()
}

/// Gently expands very narrow vertical speech-bubble rects horizontally around their center
/// so horizontal Turkish text does not get crushed into tiny 6pt glyphs.
fn widen_vertical_bubble(rect: RectF) -> RectF {
    if rect.width >= rect.height * 0.85 || rect.width >= 160.0 {
        return rect;
    }
    let target_w = (rect.height * 0.85).clamp(130.0, 260.0).max(rect.width);
    let cx = rect.x + rect.width * 0.5;
    let new_x = (cx - target_w * 0.5).max(2.0);
    RectF::new(new_x, rect.y, target_w, rect.height)
}

fn merge_horizontal_lines(
    mut sorted: Vec<(String, RectF, Option<RgbaColor>, bool)>,
    source_lang: &str,
    target_lang: &str,
    manga_mode: bool,
    frame: Option<FrameBgra<'_>>,
    language_guard_drops: &mut usize,
    scan_id: u64,
) -> Vec<TextBlock> {
    let is_rtl_source = source_lang.eq_ignore_ascii_case("ar")
        || sorted.iter().any(|(t, _, _, _)| {
            t.chars()
                .any(|c| char_script(c) == Some(ScriptFamily::Arabic))
        });
    // Derive one page-wide row bucket from Q1 (25th percentile) line height so oversized titles
    // or brush SFX never distort row bucketing for stacked small body lines.
    let mut row_heights: Vec<f32> = sorted
        .iter()
        .map(|(_, rect, _, _)| rect.height)
        .filter(|height| height.is_finite() && *height > 0.0)
        .collect();
    row_heights.sort_by(f32::total_cmp);
    let q1_h = row_heights
        .get(row_heights.len() / 4)
        .copied()
        .unwrap_or(8.0);
    let row_bucket_px = (q1_h * 0.38).clamp(2.5, 6.0);
    let row_key = |y: f32| (y / row_bucket_px).round() as i64;
    // Top-to-bottom by quantized visual row; within a row, preserve natural script direction.
    sorted.sort_by(|a, b| {
        row_key(a.1.y)
            .cmp(&row_key(b.1.y))
            .then_with(|| {
                if is_rtl_source {
                    b.1.x.total_cmp(&a.1.x)
                } else {
                    a.1.x.total_cmp(&b.1.x)
                }
            })
            .then_with(|| a.1.y.total_cmp(&b.1.y))
            .then_with(|| a.1.width.total_cmp(&b.1.width))
            .then_with(|| a.1.height.total_cmp(&b.1.height))
            .then_with(|| a.0.cmp(&b.0))
    });

    struct Cluster {
        entries: Vec<(String, RectF)>,
        rect: RectF,
        last_line_rect: RectF,
        last_row_rect: RectF,
        height_sum: f32,
        is_non_prose: bool,
    }

    let mut clusters: Vec<Cluster> = Vec::with_capacity(sorted.len());

    for (text, rect, _line_color, had_ui_marker) in sorted {
        let line_is_non_prose = !manga_mode
            && (had_ui_marker
                || is_code_or_repo_identifier(&text)
                || is_card_metadata_row(&text)
                || is_short_sidebar_label(&text));
        let mut best_cluster: Option<usize> = None;
        let mut best_score = f32::MAX;

        for (idx, cluster) in clusters.iter().enumerate() {
            // Never merge a repo/code title or card metadata footer into prose paragraphs.
            if line_is_non_prose || cluster.is_non_prose {
                continue;
            }

            let avg_h = cluster.height_sum / cluster.entries.len() as f32;
            let ref_h = avg_h.max(rect.height).max(8.0);
            let prev_h = cluster.last_line_rect.height.max(1.0);
            let same_row = (rect.y - cluster.last_line_rect.y).abs() < ref_h * 0.55;
            let same_row_height_ratio =
                (prev_h / rect.height.max(1.0)).max(rect.height.max(1.0) / prev_h);

            let max_h_ratio = if manga_mode { 1.65 } else { 1.35 };
            let h_ratio_avg = (avg_h / rect.height.max(1.0)).max(rect.height / avg_h.max(1.0));
            let same_row_max_h_ratio = if manga_mode { 3.0 } else { 2.8 };
            let allowed_height_ratio = if same_row {
                same_row_max_h_ratio
            } else {
                max_h_ratio
            };
            if h_ratio_avg > allowed_height_ratio
                || (same_row && same_row_height_ratio > same_row_max_h_ratio)
                || (!same_row && h_ratio_avg > max_h_ratio)
            {
                continue;
            }

            let is_comic_caps_pair = manga_mode
                && looks_like_comic_all_caps(&text)
                && cluster
                    .entries
                    .last()
                    .is_some_and(|(l, _)| looks_like_comic_all_caps(l));

            let line_cap = if manga_mode || is_comic_caps_pair {
                12
            } else {
                16
            };
            let cluster_chars: usize = cluster.entries.iter().map(|(s, _)| s.len()).sum();
            if cluster.entries.len() >= line_cap || cluster_chars + text.len() > 800 {
                continue;
            }

            if same_row {
                let h_gap = if is_rtl_source {
                    cluster.last_line_rect.x - rect.right()
                } else {
                    rect.x - cluster.last_line_rect.right()
                };
                let max_gap = if manga_mode {
                    (ref_h * 2.1).clamp(14.0, 42.0)
                } else {
                    (ref_h * 2.4).min(35.0)
                };
                if h_gap < -ref_h * 0.65 || h_gap > max_gap {
                    continue;
                }
                if manga_mode
                    && let Some(f) = frame
                    && has_horizontal_visual_divider_between_lines(
                        f,
                        if is_rtl_source { rect } else { cluster.last_line_rect },
                        if is_rtl_source { cluster.last_line_rect } else { rect },
                    )
                {
                    continue;
                }
                let score = h_gap.abs();
                if score < best_score {
                    best_score = score;
                    best_cluster = Some(idx);
                }
                continue;
            }

            // Web paragraphs use tight leading; manga bubbles allow generous vertical spacing.
            let max_v_gap = if manga_mode {
                ref_h * 1.55
            } else {
                ref_h * 0.85
            };
            let v_gap = rect.y - cluster.last_row_rect.bottom();
            if v_gap < -ref_h * 0.4 || v_gap > max_v_gap {
                continue;
            }
            // Never merge a new bullet/list item into the previous paragraph or bullet item.
            if !manga_mode && starts_with_list_marker(&text) && v_gap > ref_h * 0.15 {
                continue;
            }
            // Respect book/novel first-line paragraph indentation: when a line starts clearly
            // indented to the right of the cluster's left margin after sentence-ending punctuation
            // (e.g. classic dialogue paragraphs), start a new paragraph cleanly.
            if !manga_mode && !is_rtl_source {
                let first_line_indent = rect.x - cluster.rect.x;
                let prev_ended_sentence = cluster
                    .entries
                    .last()
                    .map(|(s, _)| s.trim_end())
                    .is_some_and(|s| {
                        s.ends_with(['.', '!', '?', '"', '”', '’', '\''])
                    });
                if first_line_indent >= ref_h * 1.15 && prev_ended_sentence {
                    continue;
                }
            }

            let left_diff = (rect.x - cluster.rect.x).abs();
            let horiz_overlap =
                (rect.right().min(cluster.rect.right()) - rect.x.max(cluster.rect.x)).max(0.0);
            let min_w = rect.width.min(cluster.rect.width).max(1.0);
            let overlap_ratio = horiz_overlap / min_w;

            let left_aligned = left_diff <= if manga_mode { ref_h * 1.5 } else { ref_h * 2.8 };
            let rect_cx = rect.x + rect.width * 0.5;
            let cluster_cx = cluster.rect.x + cluster.rect.width * 0.5;
            let center_aligned =
                (rect_cx - cluster_cx).abs() <= ref_h * 4.4 && overlap_ratio >= 0.20;
            let centered_or_overlapping =
                (overlap_ratio >= 0.35 && left_diff <= cluster.rect.width * 0.55) || center_aligned;

            if manga_mode {
                if !(overlap_ratio >= 0.30 || (center_aligned && overlap_ratio >= 0.18)) {
                    continue;
                }
                if let Some(f) = frame
                    && has_visual_divider_between_lines(f, cluster.last_row_rect, rect)
                {
                    continue;
                }
            } else if !(left_aligned || centered_or_overlapping) {
                continue;
            }

            let score = v_gap.abs() + left_diff * 0.25;
            if score < best_score {
                best_score = score;
                best_cluster = Some(idx);
            }
        }

        if let Some(idx) = best_cluster {
            let c = &mut clusters[idx];
            let avg_h = c.height_sum / c.entries.len().max(1) as f32;
            let ref_h = avg_h.max(rect.height).max(8.0);
            let same_row = (rect.y - c.last_row_rect.y).abs() < ref_h * 0.55;
            c.entries.push((text, rect));
            c.rect = c.rect.union(rect);
            c.last_line_rect = rect;
            c.last_row_rect = if same_row {
                c.last_row_rect.union(rect)
            } else {
                rect
            };
            c.height_sum += rect.height;
        } else {
            clusters.push(Cluster {
                entries: vec![(text, rect)],
                rect,
                last_line_rect: rect,
                last_row_rect: rect,
                height_sum: rect.height,
                is_non_prose: line_is_non_prose,
            });
        }
    }

    clusters
        .into_iter()
        .filter_map(|mut c| {
            // Verify true geometric reading order inside each finalized cluster.
            let line_count = c.entries.len();
            let avg_line_height = c.height_sum / line_count.max(1) as f32;
            let local_bucket = (avg_line_height * 0.45).clamp(2.5, 16.0);
            c.entries.sort_by(|a, b| {
                let ra = (a.1.y / local_bucket).round() as i64;
                let rb = (b.1.y / local_bucket).round() as i64;
                ra.cmp(&rb).then_with(|| {
                    if is_rtl_source {
                        b.1.x.total_cmp(&a.1.x)
                    } else {
                        a.1.x.total_cmp(&b.1.x)
                    }
                })
            });
            let line_texts: Vec<String> = c.entries.into_iter().map(|(s, _)| s).collect();
            let raw_merged = join_paragraph_lines(&line_texts);
            let pre_cleaned = if looks_like_comic_all_caps(&raw_merged)
                && !is_already_target_language(&raw_merged, source_lang, target_lang)
            {
                clean_english_ocr_artifacts(&raw_merged, source_lang, target_lang)
            } else {
                raw_merged
            };
            let normalized_case = normalize_comic_all_caps(&pre_cleaned);
            if !should_keep_or_translate(&normalized_case, source_lang, target_lang, manga_mode) {
                *language_guard_drops += 1;
                tracing::debug!(scan_id, source_bbox = ?c.rect, source_text = %normalized_case, line_count, text_len = normalized_case.len(), reason = "language_guard", "merged OCR block dropped");
                return None;
            }
            let cleaned = clean_english_ocr_artifacts(&normalized_case, source_lang, target_lang);
            let (source_hash, normalized) = TranslationCache::hash_text(&cleaned);
            let bubble_bounds = if manga_mode {
                frame.and_then(|f| probe_manga_bubble_bounds(f, c.rect))
            } else {
                None
            };
            let sampled_colors = frame.and_then(|f| {
                sample_block_colors_from_frame(f, c.rect, bubble_bounds, manga_mode)
            });
            Some(TextBlock {
                source_text: normalized,
                source_hash,
                rect: c.rect,
                line_count,
                avg_line_height,
                bubble_bounds,
                sampled_colors,
            })
        })
        .collect()
}

/// Joins wrapped lines cleanly, de-hyphenating line breaks (`auto-\nmatic` -> `automatic`).
fn join_paragraph_lines(lines: &[String]) -> String {
    let mut out = String::new();
    for (i, line) in lines.iter().enumerate() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        if i > 0 {
            if out.ends_with('-') && !out.ends_with(" -") {
                out.pop();
            } else if !has_cjk_chars(trimmed) {
                out.push(' ');
            }
        }
        out.push_str(trimmed);
    }
    out
}

