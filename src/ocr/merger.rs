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
    if lines.is_empty() {
        return Vec::new();
    }

    let mut dropped_empty = 0usize;
    let mut dropped_icon_noise = 0usize;
    let mut dropped_invalid_rect = 0usize;
    let mut language_guard_drops = 0usize;
    let items: Vec<(String, RectF, Option<RgbaColor>, bool)> = lines
        .iter()
        .enumerate()
        .filter_map(|(i, line)| {
            let raw = line.text.trim();
            if raw.is_empty() {
                dropped_empty += 1;
                return None;
            }
            if !has_cjk_chars(raw) && is_isolated_ui_icon_garbage(raw) {
                dropped_icon_noise += 1;
                return None;
            }
            let (stripped, had_ui_marker) = strip_ui_icon_prefixes_with_flag(raw);
            let trimmed = stripped.trim();
            if trimmed.is_empty()
                || (!has_cjk_chars(trimmed) && is_isolated_ui_icon_garbage(trimmed))
            {
                dropped_icon_noise += 1;
                return None;
            }
            let rect = line.rect.translated(roi_offset_x, roi_offset_y);
            if !rect.is_valid() {
                dropped_invalid_rect += 1;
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
            language_guard_drops,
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
            &mut language_guard_drops,
        ));
    }
    if !horizontal_items.is_empty() {
        blocks.extend(merge_horizontal_lines(
            horizontal_items,
            source_lang,
            target_lang,
            manga_mode,
            &mut language_guard_drops,
        ));
    }
    tracing::info!(
        input_lines = lines.len(),
        accepted_lines,
        dropped_empty,
        dropped_icon_noise,
        dropped_invalid_rect,
        language_guard_drops,
        output_blocks = blocks.len(),
        source_lang,
        target_lang,
        "OCR merger diagnostics"
    );
    blocks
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
    language_guard_drops: &mut usize,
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
            if !should_translate_for_target(&merged, source_lang, target_lang) {
                *language_guard_drops += 1;
                return None;
            }
            let (source_hash, normalized) = TranslationCache::hash_text(&merged);
            let col_count = b.cols.len();
            let avg_col_w = b.width_sum / col_count as f32;

            // Widen narrow vertical speech bubbles horizontally around their center so
            // horizontal Turkish sentences remain crisp and readable inside the bubble.
            let render_rect = widen_vertical_bubble(b.rect);
            Some(TextBlock {
                source_text: normalized,
                source_hash,
                rect: render_rect,
                line_count: col_count,
                avg_line_height: avg_col_w.clamp(14.0, 26.0),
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
    language_guard_drops: &mut usize,
) -> Vec<TextBlock> {
    let is_rtl_source = source_lang.eq_ignore_ascii_case("ar")
        || sorted.iter().any(|(t, _, _, _)| {
            t.chars()
                .any(|c| char_script(c) == Some(ScriptFamily::Arabic))
        });
    // Sort top-to-bottom; on same visual row sort right-to-left for Arabic/RTL scripts and
    // left-to-right for LTR scripts (Latin, Cyrillic, CJK horizontal, Greek, Devanagari).
    sorted.sort_by(|a, b| {
        let row_tol = a.1.height.min(b.1.height) * 0.45;
        if (a.1.y - b.1.y).abs() <= row_tol {
            if is_rtl_source {
                b.1.x.total_cmp(&a.1.x)
            } else {
                a.1.x.total_cmp(&b.1.x)
            }
        } else {
            a.1.y.total_cmp(&b.1.y)
        }
    });

    struct Cluster {
        lines: Vec<String>,
        rect: RectF,
        last_line_rect: RectF,
        height_sum: f32,
        is_non_prose: bool,
    }

    let mut clusters: Vec<Cluster> = Vec::with_capacity(sorted.len());

    for (text, rect, _line_color, had_ui_marker) in sorted {
        let line_is_non_prose = !manga_mode
            && (had_ui_marker || is_code_or_repo_identifier(&text) || is_card_metadata_row(&text));
        let mut best_cluster: Option<usize> = None;
        let mut best_score = f32::MAX;

        for (idx, cluster) in clusters.iter().enumerate() {
            // Never merge a repo/code title or card metadata footer into prose paragraphs.
            if line_is_non_prose || cluster.is_non_prose {
                continue;
            }

            let avg_h = cluster.height_sum / cluster.lines.len() as f32;
            let ref_h = avg_h.max(rect.height).max(8.0);

            // Web prose groups only lines with nearly identical glyph height. Manga bubbles
            // tolerate larger perspective/lettering differences.
            let max_h_ratio = if manga_mode { 1.45 } else { 1.18 };
            let h_ratio_avg = (avg_h / rect.height.max(1.0)).max(rect.height / avg_h.max(1.0));
            let prev_h = cluster.last_line_rect.height.max(1.0);
            let h_ratio_prev = (prev_h / rect.height.max(1.0)).max(rect.height / prev_h);
            if h_ratio_avg > max_h_ratio || h_ratio_prev > max_h_ratio {
                continue;
            }

            // Detect ALL-CAPS comic/webtoon speech-bubble lines automatically even when `manga_mode`
            // is off so centered multi-line English manhua/webtoon bubbles stay intact instead of
            // splitting mid-sentence on anti-aliased ink variance, 5-line cap, or 1.25x leading.
            let is_comic_caps_pair = manga_mode
                && looks_like_comic_all_caps(&text)
                && cluster
                    .lines
                    .last()
                    .is_some_and(|l| looks_like_comic_all_caps(l));

            let line_cap = if manga_mode || is_comic_caps_pair {
                8
            } else {
                12
            };
            let cluster_chars: usize = cluster.lines.iter().map(String::len).sum();
            if !manga_mode && (cluster.lines.len() >= line_cap || cluster_chars + text.len() > 560)
            {
                continue;
            }

            // Web paragraphs use tight leading; manga bubbles allow generous vertical spacing.
            let max_v_gap = if manga_mode {
                ref_h * 1.35
            } else {
                ref_h * 0.45
            };
            let v_gap = rect.y - cluster.last_line_rect.bottom();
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

            let left_aligned = left_diff <= ref_h * 2.2;
            let rect_cx = rect.x + rect.width * 0.5;
            let cluster_cx = cluster.rect.x + cluster.rect.width * 0.5;
            let center_aligned =
                (rect_cx - cluster_cx).abs() <= ref_h * 3.8 && overlap_ratio >= 0.25;
            let centered_or_overlapping =
                (overlap_ratio >= 0.35 && left_diff <= cluster.rect.width * 0.55) || center_aligned;

            if !(left_aligned || centered_or_overlapping) {
                continue;
            }

            let same_row = (rect.y - cluster.last_line_rect.y).abs() < ref_h * 0.45;
            if same_row {
                let h_gap = rect.x - cluster.last_line_rect.right();
                if h_gap > ref_h * 1.6 {
                    continue;
                }
            }

            let score = v_gap.abs() + left_diff * 0.25;
            if score < best_score {
                best_score = score;
                best_cluster = Some(idx);
            }
        }

        if let Some(idx) = best_cluster {
            let c = &mut clusters[idx];
            c.lines.push(text);
            c.rect = c.rect.union(rect);
            c.last_line_rect = rect;
            c.height_sum += rect.height;
        } else {
            clusters.push(Cluster {
                lines: vec![text],
                rect,
                last_line_rect: rect,
                height_sum: rect.height,
                is_non_prose: line_is_non_prose,
            });
        }
    }

    clusters
        .into_iter()
        .filter_map(|c| {
            let raw_merged = join_paragraph_lines(&c.lines);
            // Repair isolated `İ`/`ı` Turkish-OCR fallback glitches inside ALL-CAPS English comic
            // lettering BEFORE `normalize_comic_all_caps` and `should_translate_for_target`, so
            // `"YOU FİGHT IT."` / `"ORDİNARY ... ıs JUST TOO.."` are normalized cleanly instead of
            // keeping stray `İ`/`ı` or failing the same-language check.
            let pre_cleaned = if looks_like_comic_all_caps(&raw_merged)
                && !is_already_target_language(&raw_merged, source_lang, target_lang)
            {
                clean_english_ocr_artifacts(&raw_merged, source_lang, target_lang)
            } else {
                raw_merged
            };
            let normalized_case = if manga_mode {
                normalize_comic_all_caps(&pre_cleaned)
            } else {
                pre_cleaned
            };
            if !should_translate_for_target(&normalized_case, source_lang, target_lang) {
                *language_guard_drops += 1;
                return None;
            }
            let cleaned = clean_english_ocr_artifacts(&normalized_case, source_lang, target_lang);
            let (source_hash, normalized) = TranslationCache::hash_text(&cleaned);
            let line_count = c.lines.len();
            let avg_line_height = c.height_sum / line_count as f32;
            Some(TextBlock {
                source_text: normalized,
                source_hash,
                rect: c.rect,
                line_count,
                avg_line_height,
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

/// Returns `true` when `s` is predominantly ALL-CAPS comic/webtoon lettering (`>= 4` uppercase
/// Latin letters and `>= 80%` uppercase ratio, tolerating 1-2 lowercase OCR noise glyphs like
/// `ıs` or `TH's` produced when `Windows.Media.Ocr (tr)` reads stylized hand-lettered bubbles).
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
    upper >= 4 && upper >= lower.saturating_mul(4)
}

/// Converts ALL-CAPS comic/webtoon lettering (e.g. `"THE SPECK OF LIGHT ROSE..."`) into
/// natural sentence case before NMT so translators do not misclassify words as acronyms.
/// Preserves standalone English `"I"` pronouns (`I`, `I'm`, `I'll`, `I've`, `I'd`) and common
/// short UI/gaming abbreviations (`HP`, `MP`, `XP`, `NPC`, `FPS`, `OK`, `AI`, `UI`).
pub fn normalize_comic_all_caps(input: &str) -> String {
    if !looks_like_comic_all_caps(input) {
        return input.to_string();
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
            word.trim_matches(|c: char| !c.is_ascii_alphabetic() && c != '\''),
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
    let trimmed = text.trim();
    if trimmed.is_empty() {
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

    let min_letters = if cjk_or_non_latin > 0 { 1 } else { 2 };
    if total_letters < min_letters {
        return false;
    }

    let non_ws = trimmed
        .chars()
        .filter(|c| !c.is_whitespace())
        .count()
        .max(1);
    if (total_letters as f32 / non_ws as f32) < 0.30 {
        return false;
    }

    // Filter isolated 1-2 char UI icon OCR artifacts (`ç;`, `O`, `C)`, `Y`) and code/repo paths
    // (`username / repo-name`, `snake_case`, file paths) so UI icons and code stay untouched.
    if cjk_or_non_latin == 0
        && (is_isolated_ui_icon_garbage(trimmed) || is_code_or_repo_identifier(trimmed))
    {
        return false;
    }

    // Universal 19-language guard: never translate text that is already written in `target_lang`
    // (works across all Latin & non-Latin scripts while rescuing English OCR `ı`/`İ` glitches).
    if is_already_target_language(trimmed, source_lang, target_lang) {
        return false;
    }

    true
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

/// Detects isolated UI icon OCR noise (`ç;`, `O`, `C)`, `Y`, `Y 1,234`, `12k`, etc.) that should
/// never be rendered as a translated box.
pub fn is_isolated_ui_icon_garbage(trimmed: &str) -> bool {
    let char_count = trimmed.chars().count();
    if char_count <= 2 {
        // Allow genuine short 2-letter English/Latin words; reject icon+punctuation (`ç;`, `C)`).
        const SHORT_WORDS: &[&str] = &[
            "ok", "no", "go", "up", "in", "on", "to", "by", "or", "at", "of", "as", "if", "is",
            "it", "we", "me", "my", "he", "be", "do", "so", "us", "hi", "ai", "ui", "ux", "id",
            "en", "tr", "de", "fr", "es", "ja", "ko", "ru", "ar", "zh",
        ];
        let lower = trimmed.to_ascii_lowercase();
        if SHORT_WORDS.contains(&lower.as_str()) {
            return false;
        }
        return true;
    }

    // Single isolated icon glyph followed only by a count/number (e.g. `Y 1,234`, `O 42`, `v 3.1`).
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
        if first_is_icon && second_is_metric {
            return true;
        }
    }
    false
}

/// Detects code identifiers, repository slugs (`username / repo-name`, `owner/repo`), `snake_case`,
/// and source file paths that must stay untranslated.
pub fn is_code_or_repo_identifier(trimmed: &str) -> bool {
    // 1. Repository slug: `owner/repo` or `owner / repo-name` (strictly 2 identifier segments).
    if let Some((left, right)) = trimmed.split_once('/') {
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
            // Distinguish `user/repo-name` or `ByGh00st / velox-overlay` from prose `Yes / No`.
            let looks_code = l.contains(['-', '_', '.'])
                || r.contains(['-', '_', '.'])
                || l.chars().any(|c| c.is_ascii_digit())
                || r.chars().any(|c| c.is_ascii_digit())
                || (r.chars().next().is_some_and(|c| c.is_ascii_lowercase()) && r.len() >= 3)
                || (l.chars().skip(1).any(|c| c.is_ascii_uppercase())
                    && l.chars().any(|c| c.is_ascii_lowercase()));
            if looks_code {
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
    base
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
        // Repo slug `openai / whisper-tiny`, `ç;`, and `Y 1,234` are filtered out;
        // body prose stays cleanly separate from metadata and radio labels have icon prefixes stripped.
        assert!(
            blocks.iter().any(|b| b.source_text
                == "Robust speech recognition via large-scale weak supervision running fast locally on consumer CPUs."),
            "expected merged 2-line body prose without swallowing title or metadata; got: {blocks:?}"
        );
        assert!(
            !blocks
                .iter()
                .any(|b| b.source_text.contains("whisper-tiny")),
            "repo slug must stay untranslated; got: {blocks:?}"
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
}
