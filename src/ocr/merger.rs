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
struct FrameBgra<'a> {
    pixels: &'a [u8],
    width: u32,
    height: u32,
    roi_offset_x: f32,
    roi_offset_y: f32,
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

/// Skips source-code lines before paragraph merging so code syntax cannot be fed to language
/// detection/NMT and then hidden under an opaque translated mask.
pub fn is_source_code_line(text: &str) -> bool {
    let line = text.trim();
    if line.is_empty() {
        return false;
    }
    let starts_code = [
        "fn ", "let ", "use ", "impl ", "pub ", "struct ", "enum ", "trait ", "mod ", "const ",
        "static ", "import ", "from ", "class ", "def ",
    ]
    .iter()
    .any(|prefix| line.starts_with(prefix));
    let strong_syntax = ["::", "->", "println!", "();", "=>", "!=", "==", "&&", "||"]
        .iter()
        .filter(|marker| line.contains(**marker))
        .count();
    let punctuation = line
        .chars()
        .filter(|c| matches!(c, '{' | '}' | '(' | ')' | ';' | '=' | '<' | '>'))
        .count();
    starts_code
        || strong_syntax >= 2
        || (line.ends_with(';') && punctuation >= 2)
        || (line.starts_with('{') && line.ends_with('}'))
}

fn is_garbled_mixed_alphanumeric_sfx(text: &str) -> bool {
    let token = text.trim();
    if token.is_empty()
        || token.len() > 10
        || token.chars().any(|ch| !ch.is_ascii_alphanumeric())
        || ["3D", "B2B", "COVID19", "R2D2", "B52", "K9"]
            .iter()
            .any(|known| token.eq_ignore_ascii_case(known))
    {
        return false;
    }
    let lower = token.to_ascii_lowercase();
    // Preserve ordinals (`1st`, `2nd`, `3rd`, `4th`..), multipliers (`2x`, `10x`),
    // currency/time/unit expressions (`500yen`, `3am`, `10pm`, `24h`, `10km`, `50kg`),
    // and common game/manga labels (`LV99`, `HP50`, `MP10`, `Ch1`, `Ep2`, `Vol3`, `No1`).
    for suffix in [
        "st", "nd", "rd", "th", "x", "yen", "am", "pm", "km", "kg", "cm", "mm", "hr", "hrs",
        "min", "sec", "pts", "pt", "px", "mb", "gb", "fps", "hz", "h", "m", "s", "k",
    ] {
        if let Some(prefix) = lower.strip_suffix(suffix)
            && !prefix.is_empty()
            && prefix.bytes().all(|b| b.is_ascii_digit())
        {
            return false;
        }
    }
    for tag in [
        "lv", "lvl", "hp", "mp", "sp", "xp", "ch", "ep", "vol", "no", "s", "f", "b", "g", "v",
        "p",
    ] {
        if let Some(rest) = lower.strip_prefix(tag)
            && !rest.is_empty()
            && rest.bytes().all(|b| b.is_ascii_digit())
        {
            return false;
        }
    }
    token.bytes().any(|b| b.is_ascii_alphabetic()) && token.bytes().any(|b| b.is_ascii_digit())
}

/// Detects standalone manga sound-effect (SFX) onomatopoeia when the user explicitly disables
/// SFX translation (matching MangaSumi's SFX toggle) so background artwork stays uncluttered
/// while real dialogue bubbles remain untouched.
pub fn is_standalone_manga_sfx(text: &str) -> bool {
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return false;
    }
    // Pure Japanese katakana onomatopoeia (1-6 chars, e.g. ドン, ゴゴゴ, バキッ, ザッ, ドキドキ)
    // without kanji or hiragana grammatical particles.
    let jp_core: Vec<char> = trimmed
        .chars()
        .filter(|c| !c.is_whitespace() && !matches!(c, '!' | '?' | '！' | '？' | '…' | '・' | 'ー' | '〜' | '~'))
        .collect();
    if !jp_core.is_empty()
        && jp_core.len() <= 6
        && jp_core.iter().all(|&c| ('\u{30A0}'..='\u{30FF}').contains(&c))
    {
        return true;
    }
    // Single-token Latin comic onomatopoeia (e.g. "BOOM!", "BAM!!", "WHOOSH", "CRACK!", "SLASH!").
    if trimmed.split_whitespace().count() == 1 {
        let lower = trimmed
            .trim_matches(|c: char| !c.is_ascii_alphabetic())
            .to_ascii_lowercase();
        const LATIN_SFX: &[&str] = &[
            "bam", "bang", "boom", "kaboom", "pow", "wham", "whack", "smack", "slap", "thud",
            "thump", "crash", "smash", "crack", "snap", "slash", "swish", "whoosh", "woosh",
            "swoosh", "zoom", "vroom", "zapp", "zap", "bzz", "bzzz", "buzz", "hiss", "roar",
            "growl", "rumble", "clank", "clang", "clatter", "click", "clack", "tick", "tock",
            "drip", "drop", "splash", "splat", "squish", "crunch", "chomp", "gulp", "gasp",
            "pant", "huff", "puff", "sob", "sniff", "fwoosh", "shing", "ting", "ding", "ring",
            "blam", "baam", "booom", "krrk", "grrr", "arggh", "fwip", "whip", "poof", "pop",
            "plop", "bonk", "boing", "sizzle", "crackle", "creak", "squeak", "rustle", "flutter",
            "tap", "pat", "step", "stomp", "throb", "ba-dump", "badump", "doki",
        ];
        if LATIN_SFX.contains(&lower.as_str()) {
            return true;
        }
    }
    false
}

fn is_short_sidebar_label(text: &str) -> bool {
    let trimmed = text.trim().trim_end_matches(['.', ':']);
    const LABELS: &[&str] = &[
        "home",
        "search",
        "explore",
        "history",
        "my apps",
        "gallery",
        "settings",
        "library",
        "profile",
        "account",
        "bookmarks",
        "downloads",
        "collections",
    ];
    LABELS
        .iter()
        .any(|label| trimmed.eq_ignore_ascii_case(label))
}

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
fn sample_block_colors_from_frame(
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
        RgbaColor::new(fg_sum.0 / fg_cnt, fg_sum.1 / fg_cnt, fg_sum.2 / fg_cnt, 1.0)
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
fn has_visual_divider_between_lines(frame: FrameBgra<'_>, prev: RectF, next: RectF) -> bool {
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
fn has_horizontal_visual_divider_between_lines(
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
fn probe_manga_bubble_bounds(frame: FrameBgra<'_>, cluster: RectF) -> Option<RectF> {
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

#[inline]
fn looks_like_comic_all_caps(s: &str) -> bool {
    let mut upper = 0usize;
    let mut lower = 0usize;
    for ch in s.chars() {
        if ch.is_ascii_uppercase() || ch == 'İ' {
            upper += 1;
        } else if ch.is_ascii_lowercase() || ch == 'ı' {
            lower += 1;
        }
    }
    (upper >= 2 && lower == 0) || (upper >= 4 && upper >= lower.saturating_mul(4))
}

fn is_known_camelcase_brand(word: &str) -> bool {
    let trimmed = word.trim_matches(|c: char| !c.is_ascii_alphanumeric());
    matches!(
        trimmed,
        "GitHub"
            | "YouTube"
            | "JavaScript"
            | "TypeScript"
            | "DirectX"
            | "Direct2D"
            | "Direct3D"
            | "DirectComposition"
            | "DirectWrite"
            | "WebView"
            | "WebView2"
            | "OpenAI"
            | "DeepL"
            | "PlayStation"
            | "iPhone"
            | "iPad"
            | "macOS"
            | "iOS"
            | "eBay"
            | "PayPal"
            | "LinkedIn"
            | "WhatsApp"
            | "TikTok"
            | "PowerShell"
            | "OneDrive"
            | "AppData"
            | "MacBook"
            | "SteamOS"
            | "WinRT"
            | "PaddleOCR"
            | "MangaOCR"
            | "McDonald"
            | "McDonalds"
    )
}

fn is_erratic_mixed_case_word(word: &str) -> bool {
    let alpha: Vec<char> = word.chars().filter(|c| c.is_ascii_alphabetic()).collect();
    if alpha.len() < 3 || is_known_camelcase_brand(word) {
        return false;
    }
    let has_upper = alpha.iter().any(|c| c.is_ascii_uppercase());
    let has_lower = alpha.iter().any(|c| c.is_ascii_lowercase());
    if !has_upper || !has_lower {
        return false;
    }
    // Preserve plural acronyms (`APIs`, `PDFs`, `URLs`, `NPCs`, `GPUs`, `CPUs`).
    if alpha.len() >= 3
        && alpha[..alpha.len() - 1].iter().all(|c| c.is_ascii_uppercase())
        && *alpha.last().unwrap_or(&' ') == 's'
    {
        return false;
    }
    // Normal `Titlecase`: 1st char uppercase, rest lowercase -> NOT erratic.
    if alpha[0].is_ascii_uppercase() && alpha[1..].iter().all(|c| c.is_ascii_lowercase()) {
        return false;
    }
    // Everything else mixing upper & lower inside a single non-brand word (`SeveN`, `PIXel`,
    // `maNGa`, `tExt`, `WHISpEr`, `SmALL`, `piXel`) is micro-font OCR casing noise.
    true
}

/// Repairs erratic mid-word capitalization produced by 6–8 px micro-text OCR
/// (`"SeveN PIXel small maNGa WhIsper"` -> `"Seven pixel small manga whisper"`)
/// so case-sensitive SentencePiece tokenizers in Marian/Firefox NMT translate it cleanly.
pub(crate) fn normalize_erratic_mixed_case_ocr(input: &str) -> String {
    if !input.split_whitespace().any(is_erratic_mixed_case_word) {
        return input.to_string();
    }
    let mut out = String::with_capacity(input.len());
    let mut start_of_sentence = true;
    for token in input.split_inclusive(|c: char| c.is_whitespace()) {
        let word_end = token
            .find(|c: char| c.is_whitespace())
            .unwrap_or(token.len());
        let (word, ws) = token.split_at(word_end);
        if is_erratic_mixed_case_word(word) {
            let mut cap_next = start_of_sentence;
            for ch in word.chars() {
                if ch.is_ascii_alphabetic() {
                    if cap_next {
                        out.push(ch.to_ascii_uppercase());
                        cap_next = false;
                    } else {
                        out.push(ch.to_ascii_lowercase());
                    }
                } else {
                    out.push(ch);
                }
            }
        } else {
            out.push_str(word);
        }
        let trimmed_word = word.trim_end_matches(['"', '\'', ')', ']', '”', '’']);
        start_of_sentence = trimmed_word.ends_with(['.', '!', '?']);
        out.push_str(ws);
    }
    out
}

/// Converts ALL-CAPS comic/webtoon lettering (e.g. `"THE SPECK OF LIGHT ROSE..."`) into
/// natural sentence case before NMT so translators do not misclassify words as acronyms.
/// Also repairs erratic mid-word capitalization on 6–8 px micro-text OCR so SentencePiece
/// never shatters words into untranslatable subwords.
/// Preserves standalone English `"I"` pronouns (`I`, `I'm`, `I'll`, `I've`, `I'd`) and common
/// short UI/gaming abbreviations (`HP`, `MP`, `XP`, `NPC`, `FPS`, `OK`, `AI`, `UI`).
pub fn normalize_comic_all_caps(input: &str) -> String {
    if !looks_like_comic_all_caps(input) {
        return normalize_erratic_mixed_case_ocr(input);
    }

    const KEEP_UPPER: &[&str] = &[
        "HP", "MP", "XP", "SP", "LV", "LVL", "NPC", "FPS", "OK", "AI", "UI", "UX", "ID", "URL",
        "PDF", "CPU", "GPU", "RAM", "USB", "API", "FAQ", "USA", "UK", "EU", "TV", "PC",
    ];

    // Normalize tight comic em/en dashes (`BADLANDS—I DIDN'T` -> `BADLANDS — I DIDN'T`) before
    // tokenizing so pronouns (`I`, `I'm`) and compound words on either side stay distinct for NMT.
    let spaced_dashes = input.replace('—', " — ").replace('–', " – ");
    let mut out = String::with_capacity(spaced_dashes.len());
    let mut start_of_sentence = true;

    for token in spaced_dashes.split_inclusive(|c: char| c.is_whitespace()) {
        let word_end = token
            .find(|c: char| c.is_whitespace())
            .unwrap_or(token.len());
        let (word, ws) = token.split_at(word_end);

        let alpha_only: String = word.chars().filter(|c| c.is_ascii_alphabetic()).collect();
        let is_kept_acronym = KEEP_UPPER.contains(&alpha_only.as_str());
        let is_i_pronoun = matches!(
            word.trim_matches(|c: char| !c.is_ascii_alphabetic() && c != '\'' && c != '’')
                .replace('’', "'")
                .as_str(),
            "I" | "I'M" | "I'LL" | "I'VE" | "I'D"
        );

        if is_kept_acronym {
            out.push_str(word);
        } else if is_i_pronoun {
            let mut first_alpha = true;
            for ch in word.chars() {
                if ch.is_ascii_alphabetic() {
                    if first_alpha {
                        out.push('I');
                        first_alpha = false;
                    } else {
                        out.push(ch.to_ascii_lowercase());
                    }
                } else {
                    out.push(ch);
                }
            }
        } else {
            let mut capitalize_next = start_of_sentence;
            for ch in word.chars() {
                if ch.is_ascii_alphabetic() {
                    if capitalize_next {
                        out.push(ch.to_ascii_uppercase());
                        capitalize_next = false;
                    } else {
                        out.push(ch.to_ascii_lowercase());
                    }
                } else {
                    out.push(ch);
                }
            }
        }

        // Update sentence-start tracker based on trailing punctuation of `word`.
        let trimmed_word = word.trim_end_matches(['"', '\'', ')', ']', '”', '’']);
        start_of_sentence = trimmed_word.ends_with(['.', '!', '?']);
        out.push_str(ws);
    }

    out
}

/// Filters out pure numbers, timestamps, URLs, short symbols, and text already in Turkish.
pub fn should_translate_text(text: &str) -> bool {
    should_translate_for_target(text, "auto", "tr")
}

/// Multi-script filter supporting Latin, Cyrillic, Japanese, Chinese, Korean, Arabic, Greek,
/// and Devanagari while skipping bare URLs, numbers, and text already written in `target_lang`.
pub fn should_translate_for_target(text: &str, source_lang: &str, target_lang: &str) -> bool {
    should_translate_for_mode(text, source_lang, target_lang, false)
}

/// Multi-script filter supporting Latin, Cyrillic, Japanese, Chinese, Korean, Arabic, Greek,
/// and Devanagari while skipping bare URLs, numbers, and text already written in `target_lang`.
pub fn should_translate_for_mode(
    text: &str,
    source_lang: &str,
    target_lang: &str,
    manga_mode: bool,
) -> bool {
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return false;
    }

    if !manga_mode && is_code_or_repo_identifier(trimmed) {
        return false;
    }

    if trimmed.starts_with("http://")
        || trimmed.starts_with("https://")
        || trimmed.starts_with("C:\\")
        || trimmed.starts_with("c:\\")
    {
        return false;
    }

    let mut total_letters = 0usize;
    let mut cjk_or_non_latin = 0usize;

    for ch in trimmed.chars() {
        if ch.is_alphabetic() {
            total_letters += 1;
            if let Some(sc) = char_script(ch)
                && sc != ScriptFamily::Latin
            {
                cjk_or_non_latin += 1;
            }
        }
    }

    let is_single_valid_comic_word = manga_mode
        && matches!(
            trimmed
                .trim_matches(|c: char| matches!(c, '!' | '?' | '.' | ',' | '"' | '\'' | '’' | '…'))
                .to_ascii_lowercase()
                .as_str(),
            "i" | "a" | "o"
        );
    let min_letters = if cjk_or_non_latin > 0 || is_single_valid_comic_word {
        1
    } else {
        2
    };
    if total_letters < min_letters {
        return false;
    }

    let non_ws = trimmed
        .chars()
        .filter(|c| !c.is_whitespace())
        .count()
        .max(1);
    if (total_letters as f32 / non_ws as f32) < 0.20 {
        return false;
    }

    if cjk_or_non_latin == 0 && is_isolated_ui_icon_garbage(trimmed) {
        return false;
    }

    if is_already_target_language(trimmed, source_lang, target_lang) {
        return false;
    }

    true
}

fn should_keep_or_translate(
    text: &str,
    source_lang: &str,
    target_lang: &str,
    manga_mode: bool,
) -> bool {
    should_translate_for_mode(text.trim(), source_lang, target_lang, manga_mode)
}

/// Strips leading OCR-misread UI radio/checkbox/bullet icon prefixes (`"O Standard"`, `"C) Large"`,
/// `"ç; Settings"`) so clean labels translate without stray glyph prefixes.
pub fn strip_ui_icon_prefixes(input: &str) -> String {
    strip_ui_icon_prefixes_with_flag(input).0
}

fn strip_ui_icon_prefixes_with_flag(input: &str) -> (String, bool) {
    let mut s = input.trim();
    let mut stripped_any = false;
    loop {
        let next = if let Some(rest) = s
            .strip_prefix("C) ")
            .or_else(|| s.strip_prefix("c) "))
            .or_else(|| s.strip_prefix("O) "))
            .or_else(|| s.strip_prefix("o) "))
            .or_else(|| s.strip_prefix("() "))
            .or_else(|| s.strip_prefix("ç; "))
            .or_else(|| s.strip_prefix("c; "))
        {
            rest.trim_start()
        } else if let Some(rest) = s.strip_prefix("O ").or_else(|| s.strip_prefix("o ")) {
            // Only strip standalone leading `O ` / `o ` when followed by a capitalized label/lang
            // (radio button dot or GitHub language circle), preserving normal prose.
            let next_starts_upper = rest.chars().next().is_some_and(char::is_uppercase);
            if next_starts_upper {
                rest.trim_start()
            } else {
                break;
            }
        } else {
            break;
        };
        if next.len() == s.len() {
            break;
        }
        stripped_any = true;
        s = next;
    }
    (s.to_string(), stripped_any)
}

fn is_icon_plus_metric(trimmed: &str) -> bool {
    let mut parts = trimmed.split_whitespace();
    if let (Some(first), Some(second), None) = (parts.next(), parts.next(), parts.next()) {
        let first_is_icon = first.chars().count() <= 2
            && first.chars().all(|c| {
                matches!(
                    c,
                    'O' | 'o'
                        | 'C'
                        | 'c'
                        | 'Y'
                        | 'v'
                        | 'V'
                        | 'ç'
                        | ';'
                        | ')'
                        | '*'
                        | '•'
                        | '☆'
                        | '★'
                )
            });
        let second_is_metric = second
            .chars()
            .all(|c| c.is_ascii_digit() || matches!(c, ',' | '.' | 'k' | 'K' | 'm' | 'M' | '+'));
        return first_is_icon && second_is_metric;
    }
    false
}

fn is_browser_zoom_widget(trimmed: &str) -> bool {
    // Rejects browser/reader zoom controls like `Q 1.0x`, `Q 1.0x Q`, `1.0x α`, `100%`.
    let tokens: Vec<&str> = trimmed.split_whitespace().collect();
    if tokens.is_empty() || tokens.len() > 3 {
        return false;
    }
    let has_zoom = tokens.iter().any(|t| {
        let lower = t.to_ascii_lowercase();
        lower.ends_with('x')
            && lower.len() >= 2
            && lower[..lower.len() - 1]
                .chars()
                .all(|c| c.is_ascii_digit() || c == '.')
            && lower[..lower.len() - 1].chars().any(|c| c.is_ascii_digit())
    });
    has_zoom
        && tokens.iter().all(|t| {
            let lower = t.to_ascii_lowercase();
            (lower.ends_with('x')
                && lower[..lower.len() - 1]
                    .chars()
                    .all(|c| c.is_ascii_digit() || c == '.'))
                || t.chars().count() == 1
        })
}

/// Detects isolated UI icon OCR noise (`ç;`, `O`, `C)`, `Y`, `Y 1,234`, `Q 1.0x`, `12k`, etc.)
/// that should never be rendered as a translated box.
pub fn is_isolated_ui_icon_garbage(trimmed: &str) -> bool {
    if is_browser_zoom_widget(trimmed) {
        return true;
    }
    let core = trimmed
        .trim_matches(|c: char| {
            matches!(
                c,
                '!' | '?' | '.' | ',' | '"' | '\'' | '’' | '‘' | '“' | '”' | '…' | ':' | ';'
            )
        })
        .trim();
    let core_len = core.chars().count();
    if core_len == 0 {
        return true;
    }
    if core_len <= 2 && trimmed.chars().count() <= 4 {
        // Allow genuine short 1-2 letter words even with outer punctuation (`I?`, `No!`, `Ah!`).
        const SHORT_WORDS: &[&str] = &[
            "i", "a", "ok", "no", "go", "up", "in", "on", "to", "by", "or", "at", "of", "as", "if",
            "is", "it", "we", "me", "my", "he", "be", "do", "so", "us", "hi", "ah", "oh", "eh",
            "ha", "uh", "um", "ow", "yo", "ai", "ui", "ux", "id", "en", "tr", "de", "fr", "es",
            "ja", "ko", "ru", "ar", "zh", "am", "an", "ex", "hm", "mm", "ya", "ye", "mr", "ms",
            "dr", "st", "vs", "ma", "pa", "ho", "aw", "ew", "sh",
        ];
        let lower = core.to_ascii_lowercase();
        if SHORT_WORDS.contains(&lower.as_str()) {
            return false;
        }
        return true;
    }

    is_icon_plus_metric(trimmed)
}

fn is_comic_stammer_token(parts: &[&str]) -> bool {
    if parts.len() < 2 {
        return false;
    }
    let prefix_short = parts[..parts.len() - 1]
        .iter()
        .all(|p| !p.is_empty() && p.len() <= 2 && p.bytes().all(|b| b.is_ascii_alphabetic()));
    let all_alpha = parts
        .iter()
        .all(|p| !p.is_empty() && p.bytes().all(|b| b.is_ascii_alphabetic()));
    let repeated_same = parts.windows(2).any(|w| w[0].eq_ignore_ascii_case(w[1]));
    let matching_initial = parts[0].as_bytes().first().is_some_and(|first| {
        parts[1..].iter().all(|p| {
            p.as_bytes()
                .first()
                .is_some_and(|b| b.eq_ignore_ascii_case(first))
        })
    });
    all_alpha && prefix_short && (repeated_same || matching_initial)
}

/// Detects code identifiers, repository slugs (`username / repo-name`, `owner/repo`), `snake_case`,
/// and source file paths that must stay untranslated.
pub fn is_code_or_repo_identifier(trimmed: &str) -> bool {
    let token = trimmed.trim();
    if !token.is_empty() && !token.contains(char::is_whitespace) {
        let lower = token.to_ascii_lowercase();
        // GitHub names and technical badges are labels, not prose. Keep this deliberately
        // narrow so ordinary short UI words such as About, Fork, and yesterday remain eligible.
        if matches!(
            lower.as_str(),
            "dxgi" | "onnx" | "overlay" | "wasapi" | "tauri" | "xgi" | "directcomposition"
        ) {
            return true;
        }
        if token.starts_with('.') && !token[1..].contains('.') {
            return true; // `.cargo`, `.gitignore`, `.github`
        }
        if let Some(version) = lower.strip_prefix('v')
            && version.split('.').count() >= 2
            && version
                .split('.')
                .all(|part| !part.is_empty() && part.chars().all(|c| c.is_ascii_digit()))
        {
            return true; // standalone semantic version such as `v0.5.0`
        }
        if token.contains('-')
            && token
                .chars()
                .all(|c| c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.'))
            && token.chars().any(|c| c.is_ascii_alphabetic())
        {
            let parts: Vec<&str> = token.split('-').filter(|part| !part.is_empty()).collect();
            let known_project_slug = matches!(
                lower.as_str(),
                "velox-overlay" | "src-tauri" | "direct-composition" | "high-dpi"
            );
            // A single hyphen is common in ordinary prose (well-known, hard-working, two-faced).
            // Keep those translatable; retain only strong package/repository signals here.
            if !is_comic_stammer_token(&parts)
                && (known_project_slug
                    || token.chars().any(|c| c.is_ascii_digit())
                    || token.matches('-').count() >= 2
                    || parts.iter().any(|part| {
                        matches!(
                            part.to_ascii_lowercase().as_str(),
                            "src"
                                | "test"
                                | "tests"
                                | "tauri"
                                | "cargo"
                                | "overlay"
                                | "ocr"
                                | "onnx"
                                | "wasapi"
                        )
                    }))
            {
                return true;
            }
        }
    }

    // 1. Repository slug or path (`owner/repo`, `src/app.rs`, or explicit hyphenated/versioned
    // GitHub breadcrumb `openai / whisper-tiny`). Never reject spaced plain-word UI labels such
    // as `"OCR / Çeviri"`, `"OCR / qeviri"`, `"Games / Movies"`, or `"On / Off"`.
    if let Some((left, right)) = trimmed.split_once('/') {
        let is_contiguous = !trimmed.contains(char::is_whitespace);
        let l = left.trim();
        let r = right.trim();
        let is_slug_seg = |seg: &str| -> bool {
            !seg.is_empty()
                && !seg.contains(char::is_whitespace)
                && seg
                    .chars()
                    .all(|c| c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.'))
                && seg.chars().any(|c| c.is_ascii_alphanumeric())
        };
        if is_slug_seg(l) && is_slug_seg(r) {
            let has_explicit_code_punct_or_digit = l.contains(['-', '_', '.'])
                || r.contains(['-', '_', '.'])
                || l.chars().any(|c| c.is_ascii_digit())
                || r.chars().any(|c| c.is_ascii_digit());
            let contiguous_looks_code = is_contiguous
                && (has_explicit_code_punct_or_digit
                    || (r.chars().next().is_some_and(|c| c.is_ascii_lowercase()) && r.len() >= 3)
                    || (l.chars().skip(1).any(|c| c.is_ascii_uppercase())
                        && l.chars().any(|c| c.is_ascii_lowercase())));
            if contiguous_looks_code || (!is_contiguous && has_explicit_code_punct_or_digit) {
                return true;
            }
        }
    }

    // 2. Single-token code identifier (`snake_case`, `kebab-case-pkg`, `file.rs`, `foo::bar`).
    if !trimmed.contains(char::is_whitespace) {
        if trimmed.contains('_') || trimmed.contains("::") || trimmed.starts_with("--") {
            return true;
        }
        if let Some((stem, ext)) = trimmed.rsplit_once('.')
            && !stem.is_empty()
            && matches!(
                ext.to_ascii_lowercase().as_str(),
                "rs" | "ts"
                    | "tsx"
                    | "js"
                    | "jsx"
                    | "py"
                    | "go"
                    | "cpp"
                    | "hpp"
                    | "c"
                    | "h"
                    | "json"
                    | "toml"
                    | "yaml"
                    | "yml"
                    | "md"
                    | "hlsl"
                    | "onnx"
                    | "exe"
                    | "dll"
            )
        {
            return true;
        }
    }
    false
}

/// Detects GitHub/dashboard card metadata footers (e.g. `Python 12,345 1,234`, `1,200 stars today`,
/// `Built by`) so they stay separate from card body descriptions above them.
fn is_card_metadata_row(trimmed: &str) -> bool {
    let lower = trimmed.to_ascii_lowercase();
    if lower.contains("stars today")
        || lower.contains("stars this week")
        || lower.contains("stars this month")
        || lower.starts_with("built by")
    {
        return true;
    }
    let tokens: Vec<&str> = trimmed.split_whitespace().collect();
    if tokens.len() >= 2 && tokens.len() <= 6 {
        let numeric_tokens = tokens
            .iter()
            .filter(|t| {
                t.chars().any(|c| c.is_ascii_digit())
                    && t.chars().all(|c| {
                        c.is_ascii_digit() || matches!(c, ',' | '.' | 'k' | 'K' | 'm' | 'M' | '+')
                    })
            })
            .count();
        if numeric_tokens >= 2 {
            return true;
        }
    }
    false
}

/// Repairs isolated Turkish-OCR confusable artifacts (`ı` -> `i`, `İ` -> `I`) and common comic
/// font `1` -> `I` pronoun misreads (`"1 am "`, `"1'm"`, `"1 was "`, `"1 didn't"`, etc.) inside
/// already-verified English/non-Turkish text.
pub fn clean_english_ocr_artifacts(text: &str, source_lang: &str, target_lang: &str) -> String {
    let mut base = if !target_lang.eq_ignore_ascii_case("tr")
        || source_lang.eq_ignore_ascii_case("tr")
        || !text.contains(['ı', 'İ'])
    {
        text.to_string()
    } else {
        let mut out = String::with_capacity(text.len());
        for ch in text.chars() {
            match ch {
                'ı' => out.push('i'),
                'İ' => out.push('I'),
                other => out.push(other),
            }
        }
        out
    };

    if matches!(
        source_lang.to_ascii_lowercase().as_str(),
        "en" | "en-us" | "en-gb" | "auto"
    ) && !target_lang.eq_ignore_ascii_case("en")
        && base.contains('1')
    {
        base = repair_comic_one_as_i_pronoun(&base);
    }
    if matches!(
        source_lang.to_ascii_lowercase().as_str(),
        "en" | "en-us" | "en-gb" | "auto"
    ) && !target_lang.eq_ignore_ascii_case("en")
    {
        base = repair_small_english_ocr_confusions(&base);
    }
    base
}

fn repair_small_english_ocr_confusions(input: &str) -> String {
    let mut output = input
        .replace("t'm", "I'm")
        .replace("l'm", "I'm")
        .replace("l'll", "I'll")
        .replace("l've", "I've")
        .replace("l'd", "I'd")
        .replace("T'M", "I'm")
        .replace("L'M", "I'm")
        .replace("H0OD", "HOOD")
        .replace("H0od", "Hood")
        .replace("h0od", "hood");
    // A lone OCR vertical stroke is a pronoun only when followed by a common first-person
    // predicate/contraction; digits and identifiers are deliberately left alone.
    for suffix in [
        " am", "'m", " will", "'ll", " have", "'ve", " was", " did", " don't", " can",
    ] {
        output = output.replace(&format!("|{suffix}"), &format!("I{suffix}"));
    }

    // Repair standalone lowercase `l` misread for uppercase comic pronoun `I` (`"l don't know"`,
    // `"l was there"`) and digit `0` inside ALL-CAPS comic words (`"Y0U"`, `"D0N'T"`, `"ST0P"`)
    // without touching real numbers or alphanumeric identifiers (`B2B`, `007`, `S01`, `C4`).
    const AFTER_L_PRONOUN_WORDS: &[&str] = &[
        "am", "was", "have", "had", "will", "would", "can", "could", "should", "must", "shall",
        "do", "did", "don't", "didn't", "can't", "won't", "haven't", "just", "only", "never",
        "always", "think", "thought", "know", "knew", "see", "saw", "want", "need", "hope",
        "guess", "swear", "promise", "got", "came", "went", "feel", "felt", "mean", "meant",
    ];
    const SHORT_ZERO_CAPS_WORDS: &[&str] = &["N0", "S0", "T0", "G0", "0H", "0K", "D0", "0N", "0R"];

    let tokens: Vec<&str> = output.split_inclusive(|c: char| c.is_whitespace()).collect();
    let mut rebuilt = String::with_capacity(output.len());
    for (idx, &tok) in tokens.iter().enumerate() {
        let word_end = tok.find(|c: char| c.is_whitespace()).unwrap_or(tok.len());
        let (word, ws) = tok.split_at(word_end);

        // 1. Standalone lowercase `l` followed by an English first-person verb.
        if word == "l" {
            let next_word = tokens
                .get(idx + 1)
                .map(|nt| {
                    nt.trim()
                        .trim_matches(|c: char| !c.is_ascii_alphabetic() && c != '\'' && c != '’')
                        .replace('’', "'")
                        .to_ascii_lowercase()
                })
                .unwrap_or_default();
            if AFTER_L_PRONOUN_WORDS.contains(&next_word.as_str()) {
                rebuilt.push('I');
                rebuilt.push_str(ws);
                continue;
            }
        }

        // 2. Digit `0` inside an ALL-CAPS alphabetic comic word (no other digits 1..9, no lowercase).
        if word.contains('0')
            && !word.bytes().any(|b| b.is_ascii_lowercase() || (b'1'..=b'9').contains(&b))
        {
            let core = word.trim_matches(|c: char| !c.is_ascii_alphanumeric());
            let upper_letters = core.bytes().filter(|b| b.is_ascii_uppercase()).count();
            let zero_count = core.bytes().filter(|&b| b == b'0').count();
            let is_caps_word_with_zero = (upper_letters >= 2 && zero_count >= 1)
                || SHORT_ZERO_CAPS_WORDS.contains(&core);
            if is_caps_word_with_zero {
                for ch in word.chars() {
                    rebuilt.push(if ch == '0' { 'O' } else { ch });
                }
                rebuilt.push_str(ws);
                continue;
            }
        }

        rebuilt.push_str(word);
        rebuilt.push_str(ws);
    }
    rebuilt
}

/// Repairs stylized comic-font OCR misreads where uppercase `"I"` is read as `"1"` before common
/// English verbs/contractions (`1'm`, `1'll`, `1've`, `1'd`, `1 am`, `1 was`, `1 have`, `1 didn't`,
/// `1 don't`, `1 can`, `1 will`, `1 just`, `1 snatched`, etc.) without touching real numbers.
fn repair_comic_one_as_i_pronoun(input: &str) -> String {
    const AFTER_I_WORDS: &[&str] = &[
        "am", "was", "have", "had", "will", "would", "can", "could", "should", "must", "shall",
        "do", "did", "don't", "didn't", "can't", "won't", "haven't", "just", "only", "never",
        "always", "think", "thought", "know", "knew", "see", "saw", "want", "need", "hope",
        "guess", "swear", "promise", "snatched", "took", "found", "got", "came", "went",
    ];
    let tokens: Vec<&str> = input.split_inclusive(|c: char| c.is_whitespace()).collect();
    let mut out = String::with_capacity(input.len());
    for (idx, &tok) in tokens.iter().enumerate() {
        let word_end = tok.find(|c: char| c.is_whitespace()).unwrap_or(tok.len());
        let (word, ws) = tok.split_at(word_end);
        let low = word.to_ascii_lowercase();
        let replaced: Option<&str> = match low.as_str() {
            "1'm" | "1m" => Some("I'm"),
            "1'll" => Some("I'll"),
            "1've" => Some("I've"),
            "1'd" => Some("I'd"),
            "1" => {
                let next_word = tokens
                    .get(idx + 1)
                    .map(|nt| {
                        nt.trim()
                            .trim_matches(|c: char| !c.is_ascii_alphabetic() && c != '\'')
                            .to_ascii_lowercase()
                    })
                    .unwrap_or_default();
                if AFTER_I_WORDS.contains(&next_word.as_str()) {
                    Some("I")
                } else {
                    None
                }
            }
            _ => None,
        };
        if let Some(r) = replaced {
            out.push_str(r);
        } else {
            out.push_str(word);
        }
        out.push_str(ws);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mk_line(text: &str, x: f32, y: f32, w: f32, h: f32) -> OcrLine {
        OcrLine {
            text: text.to_string(),
            rect: RectF::new(x, y, w, h),
            words: Vec::new(),
        }
    }

    #[test]
    fn mixed_letter_digit_manga_sfx_is_filtered_without_rejecting_common_tokens() {
        assert!(is_garbled_mixed_alphanumeric_sfx("MeA17"));
        assert!(!is_garbled_mixed_alphanumeric_sfx("B2B"));
        assert!(!is_garbled_mixed_alphanumeric_sfx("R2D2"));
        assert!(!is_garbled_mixed_alphanumeric_sfx("Chapter 2"));
    }

    #[test]
    fn small_english_ocr_confusions_are_fixed_without_changing_real_numbers() {
        assert_eq!(
            clean_english_ocr_artifacts(
                "t'm fine. H0OD is here. BET 1 AM! 18 in 1894.",
                "en",
                "tr"
            ),
            "I'm fine. HOOD is here. BET I AM! 18 in 1894."
        );
        assert_eq!(
            clean_english_ocr_artifacts("| am ready; |'m sure.", "en", "tr"),
            "I am ready; I'm sure."
        );
        assert_eq!(
            clean_english_ocr_artifacts(
                "l don't know! D0N'T ST0P Y0U N0W! 500yen S01",
                "en",
                "tr"
            ),
            "I don't know! DON'T STOP YOU NOW! 500yen S01"
        );
    }

    #[test]
    fn sfx_filter_skips_standalone_onomatopoeia_but_preserves_dialogue() {
        assert!(is_standalone_manga_sfx("ゴゴゴ"));
        assert!(is_standalone_manga_sfx("BOOM!!"));
        assert!(!is_standalone_manga_sfx("Don't run away!"));
        assert!(!is_standalone_manga_sfx("お前は誰だ"));
        assert!(!is_garbled_mixed_alphanumeric_sfx("500yen"));
        assert!(!is_garbled_mixed_alphanumeric_sfx("Ch1"));
    }

    #[test]
    fn explicit_english_keeps_short_ascii_comic_text_but_skips_turkish_ui_phrases() {
        for text in ["YES", "WHOA", "WAIT", "HEY", "STOP", "AH!"] {
            assert!(should_keep_or_translate(text, "en", "tr", true), "{text}");
        }
        assert!(!should_keep_or_translate("Dikkat et", "en", "tr", true));
    }

    #[test]
    fn manga_staggered_neighboring_panels_do_not_merge_by_left_edge_alone() {
        let lines = vec![
            mk_line("Our father was younger", 100.0, 100.0, 150.0, 22.0),
            mk_line("Kei is her younger sister", 360.0, 126.0, 180.0, 22.0),
        ];
        let blocks = merge_lines_to_blocks_with_options(&lines, 0.0, 0.0, "en", "tr", true);
        assert_eq!(blocks.len(), 2);
    }

    #[test]
    fn merges_wrapped_paragraph_without_crossing_columns() {
        let lines = vec![
            mk_line("The quick brown fox jumps over", 100.0, 100.0, 320.0, 20.0),
            mk_line("the lazy dog near the river.", 100.0, 126.0, 300.0, 20.0),
            mk_line("Sidebar Settings", 600.0, 100.0, 180.0, 20.0),
            mk_line("Display Options", 600.0, 126.0, 180.0, 20.0),
        ];

        let blocks = merge_lines_to_blocks(&lines, 0.0, 0.0);
        assert_eq!(blocks.len(), 2);
        assert_eq!(
            blocks[0].source_text,
            "The quick brown fox jumps over the lazy dog near the river."
        );
        assert_eq!(blocks[1].source_text, "Sidebar Settings Display Options");
    }

    #[test]
    fn never_merges_same_row_spans_across_thirty_six_pixel_column_gap() {
        let lines = vec![
            mk_line("Commit message", 100.0, 100.0, 180.0, 18.0),
            mk_line("yesterday", 316.0, 100.0, 70.0, 18.0), // 36px empty gap
            mk_line("onnx", 500.0, 160.0, 32.0, 14.0),
            mk_line("overlay", 568.0, 160.0, 52.0, 14.0), // 36px empty gap
        ];
        let blocks = merge_lines_to_blocks_with_options(&lines, 0.0, 0.0, "en", "tr", false);
        assert_eq!(
            blocks.len(),
            2,
            "timestamps remain separate; technical pills are skipped: {blocks:?}"
        );
        assert!(
            blocks
                .iter()
                .any(|block| block.source_text == "Commit message")
        );
        assert!(blocks.iter().any(|block| block.source_text == "yesterday"));
    }

    #[test]
    fn manga_mode_keeps_a_hard_twelve_line_limit_for_long_web_paragraphs() {
        let lines: Vec<_> = (0..15)
            .map(|i| {
                mk_line(
                    &format!("This is a normal paragraph line number {i}."),
                    120.0,
                    100.0 + i as f32 * 20.0,
                    420.0,
                    16.0,
                )
            })
            .collect();
        let blocks = merge_lines_to_blocks_with_options(&lines, 0.0, 0.0, "en", "tr", true);
        assert_eq!(blocks.iter().map(|b| b.line_count).sum::<usize>(), 15);
        assert!(
            blocks.len() >= 2,
            "must split long manga-mode prose: {blocks:?}"
        );
        assert!(blocks.iter().all(|b| b.line_count <= 12));
    }

    #[test]
    fn protects_filenames_paths_and_topic_slugs_but_keeps_short_ui_and_commit_prose() {
        for identifier in [
            ".cargo",
            ".gitignore",
            ".github/workflows",
            "Cargo.toml",
            "build.rs",
            "v0.5.0",
            "velox-overlay",
            "src-tauri",
            "docs/assets",
            "dxgi",
            "onnx",
            "wasapi",
        ] {
            assert!(
                !should_translate_for_target(identifier, "en", "tr"),
                "{identifier}"
            );
        }
        for prose in [
            "About",
            "yesterday",
            "Publish your first package",
            "Starred",
            "Watch",
            "Fork",
            "feat: release v1.2.0 — jitter-free autoscroll, per-app WASAPI support",
            "ci: 2 days ago update workflow",
        ] {
            assert!(should_translate_for_target(prose, "en", "tr"), "{prose}");
        }
    }

    #[test]
    fn manga_mode_clusters_vertical_japanese_right_to_left() {
        // Speech bubble 1 (right side of page): right column read first, left column second.
        let lines = vec![
            mk_line("誰だ！", 760.0, 120.0, 26.0, 140.0),
            mk_line("お前は", 800.0, 118.0, 26.0, 145.0),
            // Separate speech bubble 2 on the left side of the page
            mk_line("逃げろ", 220.0, 150.0, 26.0, 130.0),
        ];

        let blocks = merge_lines_to_blocks_with_options(&lines, 0.0, 0.0, "ja", "tr", true);
        assert_eq!(blocks.len(), 2);
        assert_eq!(blocks[0].source_text, "お前は誰だ！");
        assert_eq!(blocks[1].source_text, "逃げろ");
        // Verify narrow vertical bubble was widened for horizontal Turkish readability.
        assert!(blocks[1].rect.width >= 110.0);
    }

    #[test]
    fn merges_centered_two_line_movie_subtitle_into_single_sentence() {
        let lines = vec![
            mk_line("Wait!", 910.0, 910.0, 100.0, 34.0),
            mk_line(
                "We need to reach the extraction point before sunrise.",
                560.0,
                952.0,
                800.0,
                34.0,
            ),
        ];
        let blocks = merge_lines_to_blocks_with_options(&lines, 0.0, 0.0, "en", "tr", false);
        assert_eq!(blocks.len(), 1);
        assert_eq!(
            blocks[0].source_text,
            "Wait! We need to reach the extraction point before sunrise."
        );
    }

    #[test]
    fn filters_numbers_urls_and_existing_turkish() {
        assert!(!should_translate_text("12:45:00"));
        assert!(!should_translate_text("https://example.com/docs"));
        assert!(!should_translate_text("Ayarlar ve Görünüm Değiştir"));
        assert!(should_translate_text("Settings and Display Options"));
        assert!(should_translate_text("Open File"));
        assert!(should_translate_for_target("設定", "ja", "tr"));
        assert!(should_translate_for_target("Привет мир", "ru", "tr"));
        assert!(should_translate_for_target("你好世界", "zh-CN", "tr"));
        assert!(should_translate_for_target("안녕하세요", "ko", "tr"));
        assert!(should_translate_for_target("Einstellungen", "de", "tr"));
        assert!(!should_translate_for_target("Привет мир", "auto", "ru"));

        // Long English paragraph with 3 Turkish OCR artifacts (`ı`, `İ`, `ü`) MUST still translate!
        let long_en_with_tr_ocr_glitches = "How slowly the time passes here, encompassed as I am by frost and snow! \
            Yet a second step ıs taken towards my enterprise. İ have hired a vessel and am occupied in collecting \
            my sailors; those whom I have already engaged appear to be men on whom I can depend and are certainly \
            possessed of dauntless courage. You may deem me romantic, my dear sister, but I bitterly feel the want.";
        assert!(
            should_translate_for_target(long_en_with_tr_ocr_glitches, "auto", "tr"),
            "long English paragraph with <1% Turkish OCR glitches must NOT be dropped"
        );
        let cleaned = clean_english_ocr_artifacts("What are you doıng? İt is ready.", "auto", "tr");
        assert_eq!(cleaned, "What are you doing? It is ready.");
        assert_eq!(
            clean_english_ocr_artifacts("1 am Li Yi! 1 didn't take 1 item.", "en", "tr"),
            "I am Li Yi! I didn't take 1 item."
        );
        // Already-Turkish ASCII UI labels must NOT be sent to EN->TR translator.
        assert!(!should_translate_for_target(
            "Anasayfa Kurumsal Mevzuat",
            "auto",
            "tr"
        ));
        assert!(!should_translate_for_target(
            "Kamuoyu Duyurusu (Veri Ihlali Bildirimi) — Hotels.com L.P.",
            "auto",
            "tr"
        ));
        assert!(should_translate_for_target(
            "Eliminated sub-pixel jitter across scrolling browser windows.",
            "en",
            "tr"
        ));
        assert!(should_translate_for_target(
            "Added Windows 10 and Windows 11 support for display capture.",
            "en",
            "tr"
        ));
    }

    #[test]
    fn code_guard_skips_rust_python_js_without_suppressing_normal_prose() {
        for code in [
            "let result = archive.read()?;",
            "use std::io::{Read, Write};",
            "fn main() {",
            "fn main() { let mut w = ZipFileEntry::new(); }",
            "println!(\"done\");",
            "const output = input => transform(input);",
            "def parse_entry(data):",
        ] {
            assert!(is_source_code_line(code), "expected code guard: {code}");
        }
        for prose in [
            "Use this option to read the archive.",
            "The function returns a valid entry.",
            "A -> B is shown in the diagram.",
            "The ZipFileEntry::with_reader helper uses enforce_header_consistency(true) to validate uploaded archive entries.",
        ] {
            assert!(
                !is_source_code_line(prose),
                "false positive on prose: {prose}"
            );
        }
        let lines = vec![
            OcrLine {
                text: "let value = 1;".into(),
                rect: RectF::new(10.0, 10.0, 160.0, 20.0),
                words: vec![],
            },
            OcrLine {
                text: "Use this option to continue reading.".into(),
                rect: RectF::new(10.0, 50.0, 280.0, 20.0),
                words: vec![],
            },
        ];
        let blocks = merge_lines_to_blocks_with_options(&lines, 0.0, 0.0, "en", "tr", false);
        assert_eq!(blocks.len(), 2);
        assert!(
            blocks.iter().any(|b| b.source_text == "let value = 1;"),
            "explicit EN→TR selection must pass code-like lines to translation"
        );
        assert!(
            blocks
                .iter()
                .any(|block| block.source_text.starts_with("Use this option"))
        );
    }

    #[test]
    fn web_paragraph_merging_ignores_inline_ink_color_changes_and_keeps_sidebar_items_separate() {
        let prose = vec![
            mk_line("Eliminated sub-pixel jitter", 260.0, 120.0, 190.0, 18.0),
            mk_line(
                "across scrolling browser windows.",
                260.0,
                140.0,
                230.0,
                18.0,
            ),
        ];
        let colors = vec![
            Some(RgbaColor::new(0.08, 0.32, 0.86, 1.0)),
            Some(RgbaColor::new(0.18, 0.18, 0.18, 1.0)),
        ];
        let prose_blocks =
            merge_lines_to_blocks_with_colors(&prose, Some(&colors), 0.0, 0.0, "en", "tr", false);
        assert_eq!(prose_blocks.len(), 1);
        assert_eq!(prose_blocks[0].line_count, 2);

        let sidebar = vec![
            mk_line("Explore", 40.0, 100.0, 76.0, 18.0),
            mk_line("History", 40.0, 128.0, 70.0, 18.0),
            mk_line("My apps", 40.0, 156.0, 78.0, 18.0),
            mk_line("Gallery", 40.0, 184.0, 68.0, 18.0),
        ];
        let sidebar_blocks =
            merge_lines_to_blocks_with_options(&sidebar, 0.0, 0.0, "en", "tr", false);
        assert_eq!(sidebar_blocks.len(), sidebar.len());

        // WinRT may split a same-baseline Gutenberg sentence into OCR boxes around italic/link
        // runs. Those nearby fragments must be masked and translated together so source English
        // does not remain visible between Turkish fragments.
        let fragmented_row = vec![
            mk_line("The author linked", 740.0, 220.0, 120.0, 14.0),
            mk_line("the archive helper", 870.0, 221.0, 125.0, 13.0),
            mk_line("in the comment.", 1000.0, 220.0, 100.0, 14.0),
        ];
        let fragmented_blocks =
            merge_lines_to_blocks_with_options(&fragmented_row, 0.0, 0.0, "en", "tr", false);
        assert_eq!(
            fragmented_blocks.len(),
            1,
            "fragments: {fragmented_blocks:?}"
        );
        assert_eq!(fragmented_blocks[0].line_count, 3);
        assert_eq!(
            fragmented_blocks[0].source_text,
            "The author linked the archive helper in the comment."
        );
        assert!(fragmented_blocks[0].rect.width >= 360.0);
    }

    #[test]
    fn same_baseline_inline_fragments_merge_despite_italic_ocr_height_variance() {
        let lines = vec![
            mk_line(
                "The characteristics of Austen's humour",
                100.0,
                100.0,
                260.0,
                20.0,
            ),
            // Small italic/style run is measured at less than half the neighboring line height.
            mk_line("are subtle and delicate", 372.0, 102.0, 160.0, 9.0),
        ];

        let blocks = merge_lines_to_blocks_with_options(&lines, 0.0, 0.0, "en", "tr", false);
        assert_eq!(blocks.len(), 1);
        assert_eq!(
            blocks[0].source_text,
            "The characteristics of Austen's humour are subtle and delicate"
        );
        assert!(blocks[0].rect.width >= 432.0);
    }

    #[test]
    fn dehyphenates_wrapped_words() {
        let joined = join_paragraph_lines(&[
            "Hardware accelera-".to_string(),
            "tion is enabled.".to_string(),
        ]);
        assert_eq!(joined, "Hardware acceleration is enabled.");
    }

    #[test]
    fn normalizes_all_caps_webtoon_lettering_preserving_i_and_acronyms() {
        let raw = "I'M NOT SURE MY HP WILL LAST! STOP THE NPC NOW.";
        let fixed = normalize_comic_all_caps(raw);
        assert_eq!(fixed, "I'm not sure my HP will last! Stop the NPC now.");

        // Mixed-case text must remain completely untouched.
        let normal = "Settings and Display Options";
        assert_eq!(normalize_comic_all_caps(normal), normal);

        // ALL-CAPS manga bubbles read via Windows `OCR: tr` fallback (`İ`/`ı` glitches + wider
        // comic leading) must still merge, repair `İ`/`ı`, and normalize in Manga mode.
        let lines = vec![
            mk_line("YOUNG MASTER", 560.0, 420.0, 140.0, 20.0),
            mk_line("YUN, WE FOUND IT FIRST,", 510.0, 443.0, 240.0, 20.0),
            mk_line("AND NONE OF US SAW", 530.0, 466.0, 200.0, 20.0),
            mk_line("YOU FİGHT IT.", 565.0, 489.0, 130.0, 20.0),
        ];
        let blocks = merge_lines_to_blocks_with_options(&lines, 0.0, 0.0, "en", "tr", true);
        assert_eq!(
            blocks.len(),
            1,
            "centered comic bubble must merge into 1 block: {blocks:?}"
        );
        assert_eq!(
            blocks[0].source_text,
            "Young master yun, we found it first, and none of us saw you fight it."
        );

        // Two multi-line ALL-CAPS speech bubbles with anti-aliased grayscale ink jitter and tight
        // em-dash (`BADLANDS—I DIDN'T`) must each merge into 1 cohesive sentence instead of
        // splitting into 3 broken fragments that invert negation (`I didn't` / `expect`).
        let two_bubbles = vec![
            mk_line("TRUTH IS, MY FIGHT", 699.0, 266.0, 216.0, 22.0),
            mk_line("WITH THIS DEMONIC BEAST", 665.0, 296.0, 285.0, 22.0),
            mk_line("TORE OPEN A SPATIAL PASSAGE", 645.0, 328.0, 324.0, 22.0),
            mk_line("AND DUMPED US STRAIGHT", 667.0, 359.0, 281.0, 21.0),
            mk_line("OUT HERE.", 755.0, 389.0, 95.0, 23.0),
            mk_line("I WAS BADLY", 1006.0, 472.0, 110.0, 21.0),
            mk_line("INJURED MYSELF AND", 961.0, 502.0, 224.0, 22.0),
            mk_line("ONLY JUST FINISHED HEALING UP", 903.0, 534.0, 340.0, 20.0),
            mk_line("IN THESE BADLANDS—I DIDN'T", 918.0, 564.0, 310.0, 22.0),
            mk_line("EXPECT YOU ALL TO STUMBLE", 915.0, 596.0, 315.0, 22.0),
            mk_line("ACROSS IT FIRST.", 984.0, 627.0, 184.0, 23.0),
        ];
        let aa_ink_colors = vec![
            Some(RgbaColor::new(0.28, 0.28, 0.28, 1.0)),
            Some(RgbaColor::new(0.10, 0.10, 0.10, 1.0)),
            Some(RgbaColor::new(0.26, 0.26, 0.26, 1.0)),
            Some(RgbaColor::new(0.11, 0.11, 0.11, 1.0)),
            Some(RgbaColor::new(0.25, 0.25, 0.25, 1.0)),
            Some(RgbaColor::new(0.27, 0.27, 0.27, 1.0)),
            Some(RgbaColor::new(0.12, 0.12, 0.12, 1.0)),
            Some(RgbaColor::new(0.29, 0.29, 0.29, 1.0)),
            Some(RgbaColor::new(0.11, 0.11, 0.11, 1.0)),
            Some(RgbaColor::new(0.26, 0.26, 0.26, 1.0)),
            Some(RgbaColor::new(0.12, 0.12, 0.12, 1.0)),
        ];
        let merged_bubbles = merge_lines_to_blocks_with_colors(
            &two_bubbles,
            Some(&aa_ink_colors),
            0.0,
            0.0,
            "en",
            "tr",
            true,
        );
        assert_eq!(
            merged_bubbles.len(),
            2,
            "two speech bubbles must merge cleanly into exactly 2 whole-sentence blocks, got: {merged_bubbles:?}"
        );
        assert_eq!(
            merged_bubbles[0].source_text,
            "Truth is, my fight with this demonic beast tore open a spatial passage and dumped us straight out here."
        );
        assert_eq!(
            merged_bubbles[1].source_text,
            "I was badly injured myself and only just finished healing up in these badlands — I didn't expect you all to stumble across it first."
        );
    }

    #[test]
    fn separates_multi_style_github_cards_and_filters_ui_icons_and_repo_slugs() {
        // Multi-style GitHub Trending card:
        // - 20px blue `owner / repo-name` title (must stay separate & untranslated!)
        // - 14px dark body description (2 wrapped lines -> must merge together into 1 block!)
        // - 12px muted metadata footer (`Python 12,345 1,234` -> must NOT merge into body!)
        let lines = vec![
            mk_line("openai / whisper-tiny", 100.0, 100.0, 240.0, 20.0),
            mk_line(
                "Robust speech recognition via large-scale weak supervision",
                100.0,
                126.0,
                460.0,
                14.0,
            ),
            mk_line(
                "running fast locally on consumer CPUs.",
                100.0,
                144.0,
                320.0,
                14.0,
            ),
            mk_line("O Python 12,345 1,234", 100.0, 162.0, 220.0, 12.0),
            mk_line("ç;", 50.0, 100.0, 14.0, 14.0),
            mk_line("Y 1,234", 350.0, 162.0, 60.0, 12.0),
            mk_line("O Standard", 800.0, 200.0, 110.0, 14.0),
            mk_line("C) Large", 800.0, 226.0, 100.0, 14.0),
        ];
        let colors = vec![
            Some(RgbaColor::new(0.04, 0.41, 0.85, 1.0)), // GitHub link blue
            Some(RgbaColor::new(0.14, 0.16, 0.18, 1.0)), // dark prose
            Some(RgbaColor::new(0.14, 0.16, 0.18, 1.0)), // dark prose
            Some(RgbaColor::new(0.40, 0.43, 0.46, 1.0)), // muted gray metadata
            None,
            None,
            None,
            None,
        ];

        let blocks =
            merge_lines_to_blocks_with_colors(&lines, Some(&colors), 0.0, 0.0, "en", "tr", false);
        // Explicit EN→TR keeps repo/code labels; icon noise is filtered while body prose stays
        // separate from metadata and radio labels have icon prefixes stripped.
        assert!(
            blocks.iter().any(|b| b.source_text
                == "Robust speech recognition via large-scale weak supervision running fast locally on consumer CPUs."),
            "expected merged 2-line body prose without swallowing title or metadata; got: {blocks:?}"
        );
        assert!(
            !blocks
                .iter()
                .any(|b| b.source_text.contains("whisper-tiny")),
            "repository slugs must stay out of translation candidates: {blocks:?}"
        );
        assert!(
            !blocks.iter().any(|b| b.source_text.contains("ç;")),
            "isolated icon garbage must be filtered"
        );
        assert!(
            blocks.iter().any(|b| b.source_text == "Standard"),
            "leading radio icon `O ` must be stripped cleanly; got: {blocks:?}"
        );
        assert!(
            blocks.iter().any(|b| b.source_text == "Large"),
            "leading radio icon `C) ` must be stripped cleanly; got: {blocks:?}"
        );
    }

    #[test]
    fn sorts_arabic_rtl_same_row_segments_right_to_left() {
        let lines = vec![
            OcrLine {
                text: "العالم".to_string(),
                rect: RectF::new(100.0, 40.0, 70.0, 22.0),
                words: Vec::new(),
            },
            OcrLine {
                text: "مرحبا".to_string(),
                rect: RectF::new(190.0, 41.0, 70.0, 22.0),
                words: Vec::new(),
            },
        ];
        let blocks = merge_lines_to_blocks_with_colors(&lines, None, 0.0, 0.0, "ar", "en", false);
        assert!(!blocks.is_empty());
        // Rightmost Arabic token (`مرحبا` at x=190) must precede leftmost (`العالم` at x=100).
        let joined: String = blocks
            .iter()
            .map(|b| b.source_text.as_str())
            .collect::<Vec<_>>()
            .join(" ");
        let p1 = joined.find("مرحبا").expect("missing first RTL word");
        let p2 = joined.find("العالم").expect("missing second RTL word");
        assert!(
            p1 < p2,
            "expected RTL order مرحبا before العالم, got: {joined:?}"
        );
    }

    #[test]
    fn short_english_words_stammers_and_ordinals_survive_guards() {
        for word in ["AM", "AN", "I?", "No!", "Ah!", "Oh?", "W-W-WHAT", "HA-HA-HA", "1st", "2nd", "LV99", "HP50"] {
            assert!(
                should_keep_or_translate(word, "en", "tr", true),
                "expected manga mode to keep {word}"
            );
        }
        assert!(is_isolated_ui_icon_garbage("<"));
        assert!(is_isolated_ui_icon_garbage("×"));
        assert!(!is_isolated_ui_icon_garbage("I?"));
        assert!(!is_isolated_ui_icon_garbage("AM"));
        assert!(!is_garbled_mixed_alphanumeric_sfx("1st"));
        assert!(!is_garbled_mixed_alphanumeric_sfx("LV99"));
        assert!(!is_garbled_mixed_alphanumeric_sfx("2x"));
        assert!(looks_like_comic_all_caps("WHY"));
        assert!(looks_like_comic_all_caps("NO!"));
    }

    #[test]
    fn mixed_font_page_keeps_small_text_lines_in_true_reading_order() {
        let lines = vec![
            mk_line("GIANT TITLE", 100.0, 20.0, 320.0, 46.0),
            mk_line("line two small", 100.0, 122.0, 120.0, 11.0),
            mk_line("line one small", 100.0, 110.0, 120.0, 11.0),
        ];
        let blocks = merge_lines_to_blocks_with_options(&lines, 0.0, 0.0, "en", "tr", false);
        let small = blocks
            .iter()
            .find(|b| b.source_text.contains("line one"))
            .expect("small block must exist");
        let p1 = small.source_text.find("line one small").unwrap();
        let p2 = small.source_text.find("line two small").unwrap();
        assert!(p1 < p2, "small lines out of order: {:?}", small.source_text);
    }

    #[test]
    fn manga_vertical_and_horizontal_black_dividers_keep_neighboring_bubbles_separate() {
        let (w, h) = (320u32, 220u32);
        let mut bgra = vec![255u8; (w * h * 4) as usize];
        // Horizontal black border between stacked bubbles at y=95..98.
        for y in 95..=98usize {
            for x in 10..150usize {
                let idx = (y * w as usize + x) * 4;
                bgra[idx..idx + 4].copy_from_slice(&[0, 0, 0, 255]);
            }
        }
        // Vertical black panel border / spine between side-by-side bubbles at x=165..168.
        for y in 10..210usize {
            for x in 165..=168usize {
                let idx = (y * w as usize + x) * 4;
                bgra[idx..idx + 4].copy_from_slice(&[0, 0, 0, 255]);
            }
        }
        let lines = vec![
            mk_line("FIRST BUBBLE", 20.0, 65.0, 120.0, 22.0),
            mk_line("SECOND BUBBLE", 20.0, 108.0, 120.0, 22.0),
            mk_line("RIGHT SIDE", 176.0, 108.0, 120.0, 22.0),
        ];
        let blocks = merge_lines_to_blocks_with_frame_traced(
            &lines,
            None,
            0.0,
            0.0,
            "en",
            "tr",
            true,
            Some((&bgra, w, h)),
            1,
        );
        assert_eq!(blocks.len(), 3, "dividers must keep all 3 bubbles separate: {blocks:?}");
    }

    #[test]
    fn clean_bgra_manga_bubble_color_sampling_stays_white_despite_surrounding_black_artwork() {
        let (w, h) = (260u32, 200u32);
        // Solid pitch-black manga artwork everywhere outside the speech bubble.
        let mut bgra = vec![0u8; (w * h * 4) as usize];
        for px in bgra.as_chunks_mut::<4>().0 {
            px[3] = 255;
        }
        // White speech bubble interior at x=60..200, y=40..160 with crisp black wall border.
        for y in 44..156usize {
            for x in 64..196usize {
                let idx = (y * w as usize + x) * 4;
                bgra[idx..idx + 4].copy_from_slice(&[248, 248, 248, 255]);
            }
        }
        // Black comic lettering `"LIGHTS!"` centered at x=95..165, y=88..112.
        for y in 92..108usize {
            for x in 100..160usize {
                if (x + y) % 3 == 0 {
                    let idx = (y * w as usize + x) * 4;
                    bgra[idx..idx + 4].copy_from_slice(&[12, 12, 12, 255]);
                }
            }
        }
        let lines = vec![mk_line("LIGHTS!", 95.0, 88.0, 70.0, 24.0)];
        let blocks = merge_lines_to_blocks_with_frame_traced(
            &lines,
            None,
            0.0,
            0.0,
            "en",
            "tr",
            true,
            Some((&bgra, w, h)),
            1,
        );
        assert_eq!(blocks.len(), 1);
        let (bg, fg) = blocks[0]
            .sampled_colors
            .expect("clean BGRA frame must populate sampled_colors");
        assert!(
            bg.luminance() > 0.80,
            "white manga bubble surrounded by black artwork must sample white, got {bg:?}"
        );
        assert!(
            fg.contrast_ratio(bg) >= 7.0,
            "foreground must maintain WCAG AAA contrast against white bubble: bg={bg:?}, fg={fg:?}"
        );
    }

    #[test]
    fn spaced_slash_ui_labels_are_preserved_while_contiguous_repo_paths_are_filtered() {
        assert!(!is_code_or_repo_identifier("OCR / Çeviri"));
        assert!(!is_code_or_repo_identifier("OCR / qeviri"));
        assert!(!is_code_or_repo_identifier("Games / Movies"));
        assert!(!is_code_or_repo_identifier("On / Off"));
        assert!(is_code_or_repo_identifier("owner/repo"));
        assert!(is_code_or_repo_identifier("src/app.rs"));
        assert!(is_browser_zoom_widget("Q 1.0x"));
        assert!(is_browser_zoom_widget("1.0x α"));
        assert!(!is_browser_zoom_widget("WAIT!"));
    }

    #[test]
    fn oval_white_manga_bubble_with_black_corners_samples_white_background() {
        let (w, h) = (240u32, 200u32);
        let mut bgra = vec![0u8; (w * h * 4) as usize];
        for px in bgra.as_chunks_mut::<4>().0 {
            px[3] = 255;
        }
        // True oval speech bubble centered at (120, 100), rx=64, ry=56; outer corners of its
        // bounding box are solid black artwork!
        for y in 0..h as usize {
            for x in 0..w as usize {
                let dx = (x as f32 - 120.0) / 64.0;
                let dy = (y as f32 - 100.0) / 56.0;
                if dx * dx + dy * dy <= 1.0 {
                    let idx = (y * w as usize + x) * 4;
                    bgra[idx..idx + 4].copy_from_slice(&[246, 246, 246, 255]);
                }
            }
        }
        for y in 92..108usize {
            for x in 96..144usize {
                if (x + y) % 3 == 0 {
                    let idx = (y * w as usize + x) * 4;
                    bgra[idx..idx + 4].copy_from_slice(&[10, 10, 10, 255]);
                }
            }
        }
        let lines = vec![mk_line("HELLO!", 92.0, 88.0, 56.0, 24.0)];
        let blocks = merge_lines_to_blocks_with_frame_traced(
            &lines,
            None,
            0.0,
            0.0,
            "en",
            "tr",
            true,
            Some((&bgra, w, h)),
            1,
        );
        assert_eq!(blocks.len(), 1);
        let (bg, _) = blocks[0].sampled_colors.expect("sampled_colors");
        assert!(
            bg.luminance() > 0.80,
            "oval white bubble must not sample black bounding-box corners: {bg:?}"
        );
    }

    #[test]
    fn micro_ocr_erratic_mixed_case_is_repaired_while_brands_stay_intact() {
        assert_eq!(
            normalize_comic_all_caps("SeveN PIXel small maNGa WhIsper"),
            "Seven pixel small manga whisper"
        );
        assert_eq!(
            normalize_comic_all_caps("Six pxel ultra Tiny tExt"),
            "Six pxel ultra Tiny text"
        );
        assert_eq!(
            normalize_comic_all_caps("Open GitHub and YouTube APIs"),
            "Open GitHub and YouTube APIs"
        );
    }
}
