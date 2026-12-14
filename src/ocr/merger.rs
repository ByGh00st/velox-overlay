use crate::cache::TranslationCache;
use crate::lang::{ScriptFamily, char_script};
use crate::lang_detect::is_already_target_language;
use crate::types::{OcrLine, RectF, TextBlock};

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
    if lines.is_empty() {
        return Vec::new();
    }

    let items: Vec<(String, RectF)> = lines
        .iter()
        .filter_map(|line| {
            let trimmed = line.text.trim();
            if trimmed.is_empty() {
                return None;
            }
            let rect = line.rect.translated(roi_offset_x, roi_offset_y);
            if !rect.is_valid() {
                return None;
            }
            Some((trimmed.to_string(), rect))
        })
        .collect();

    if items.is_empty() {
        return Vec::new();
    }

    let is_cjk_source = matches!(
        source_lang.to_ascii_lowercase().as_str(),
        "ja" | "zh-cn" | "zh-tw"
    );

    let mut vertical_items = Vec::new();
    let mut horizontal_items = Vec::new();

    if manga_mode || is_cjk_source {
        for item in items {
            let r = item.1;
            if r.height > r.width * 1.35 && has_cjk_chars(&item.0) {
                vertical_items.push(item);
            } else {
                horizontal_items.push(item);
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
        ));
    }
    if !horizontal_items.is_empty() {
        blocks.extend(merge_horizontal_lines(
            horizontal_items,
            source_lang,
            target_lang,
            manga_mode,
        ));
    }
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
            let vert_overlap = (rect.bottom().min(bubble.rect.bottom())
                - rect.y.max(bubble.rect.y))
            .max(0.0);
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
    mut sorted: Vec<(String, RectF)>,
    source_lang: &str,
    target_lang: &str,
    manga_mode: bool,
) -> Vec<TextBlock> {
    // Sort top-to-bottom, then left-to-right.
    sorted.sort_by(|a, b| {
        a.1.y
            .total_cmp(&b.1.y)
            .then_with(|| a.1.x.total_cmp(&b.1.x))
    });

    struct Cluster {
        lines: Vec<String>,
        rect: RectF,
        last_line_rect: RectF,
        height_sum: f32,
    }

    let mut clusters: Vec<Cluster> = Vec::with_capacity(sorted.len());

    for (text, rect) in sorted {
        let mut best_cluster: Option<usize> = None;
        let mut best_score = f32::MAX;

        for (idx, cluster) in clusters.iter().enumerate() {
            let avg_h = cluster.height_sum / cluster.lines.len() as f32;
            let ref_h = avg_h.max(rect.height).max(8.0);

            let h_ratio = (avg_h / rect.height.max(1.0)).max(rect.height / avg_h.max(1.0));
            if h_ratio > 1.45 {
                continue;
            }

            // Bound oversized book/article paragraphs (e.g. 10-15 line walls of text) into clean
            // <= 5-line / <= 480-char chunks so boxes fit cleanly, cache better on scroll, and
            // stream progressively without delaying the entire page.
            let cluster_chars: usize = cluster.lines.iter().map(String::len).sum();
            if !manga_mode && (cluster.lines.len() >= 5 || cluster_chars + text.len() > 480) {
                continue;
            }

            // Manga English speech bubbles often have slightly tighter centered wrapping.
            // Keep non-manga vertical gap tight (0.92x) so distinct small-text rows/items do not over-merge.
            let max_v_gap = if manga_mode { ref_h * 1.35 } else { ref_h * 0.92 };
            let v_gap = rect.y - cluster.last_line_rect.bottom();
            if v_gap < -ref_h * 0.4 || v_gap > max_v_gap {
                continue;
            }
            // Never merge a new bullet/list item into the previous paragraph or bullet item.
            if !manga_mode && starts_with_list_marker(&text) && v_gap > ref_h * 0.15 {
                continue;
            }

            let left_diff = (rect.x - cluster.rect.x).abs();
            let horiz_overlap = (rect.right().min(cluster.rect.right())
                - rect.x.max(cluster.rect.x))
            .max(0.0);
            let min_w = rect.width.min(cluster.rect.width).max(1.0);
            let overlap_ratio = horiz_overlap / min_w;

            let left_aligned = left_diff <= ref_h * 2.2;
            let rect_cx = rect.x + rect.width * 0.5;
            let cluster_cx = cluster.rect.x + cluster.rect.width * 0.5;
            let center_aligned = (rect_cx - cluster_cx).abs() <= ref_h * 3.8 && overlap_ratio >= 0.25;
            let centered_or_overlapping =
                (overlap_ratio >= 0.35 && left_diff <= cluster.rect.width * 0.55)
                    || center_aligned;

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
            });
        }
    }

    clusters
        .into_iter()
        .filter_map(|c| {
            let raw_merged = join_paragraph_lines(&c.lines);
            let normalized_case = normalize_comic_all_caps(&raw_merged);
            if !should_translate_for_target(&normalized_case, source_lang, target_lang) {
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

/// Converts ALL-CAPS comic/webtoon lettering (e.g. `"THE SPECK OF LIGHT ROSE..."`) into
/// natural sentence case before NMT so translators do not misclassify words as acronyms.
/// Preserves standalone English `"I"` pronouns (`I`, `I'm`, `I'll`, `I've`, `I'd`) and common
/// short UI/gaming abbreviations (`HP`, `MP`, `XP`, `NPC`, `FPS`, `OK`, `AI`, `UI`).
pub fn normalize_comic_all_caps(input: &str) -> String {
    let mut upper_ascii = 0usize;
    let mut lower_ascii = 0usize;
    for ch in input.chars() {
        if ch.is_ascii_uppercase() {
            upper_ascii += 1;
        } else if ch.is_ascii_lowercase() {
            lower_ascii += 1;
        }
    }

    // Only normalize when text is decisively ALL-CAPS lettering (>= 6 uppercase, 0 lowercase).
    if upper_ascii < 6 || lower_ascii > 0 {
        return input.to_string();
    }

    const KEEP_UPPER: &[&str] = &[
        "HP", "MP", "XP", "SP", "LV", "LVL", "NPC", "FPS", "OK", "AI", "UI", "UX", "ID", "URL",
        "PDF", "CPU", "GPU", "RAM", "USB", "API", "FAQ", "USA", "UK", "EU", "TV", "PC",
    ];

    let mut out = String::with_capacity(input.len());
    let mut start_of_sentence = true;

    for token in input.split_inclusive(|c: char| c.is_whitespace()) {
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

    let non_ws = trimmed.chars().filter(|c| !c.is_whitespace()).count().max(1);
    if (total_letters as f32 / non_ws as f32) < 0.30 {
        return false;
    }

    // Universal 19-language guard: never translate text that is already written in `target_lang`
    // (works across all Latin & non-Latin scripts while rescuing English OCR `ı`/`İ` glitches).
    if is_already_target_language(trimmed, source_lang, target_lang) {
        return false;
    }

    true
}

/// Repairs isolated Turkish-OCR confusable artifacts (`ı` -> `i`, `İ` -> `I`) inside already-verified
/// English/non-Turkish text (common when Windows falls back to `OCR: tr` on small fonts or subtitles).
pub fn clean_english_ocr_artifacts(text: &str, source_lang: &str, target_lang: &str) -> String {
    if !target_lang.eq_ignore_ascii_case("tr") || source_lang.eq_ignore_ascii_case("tr") {
        return text.to_string();
    }
    if !text.contains(['ı', 'İ']) {
        return text.to_string();
    }
    let mut out = String::with_capacity(text.len());
    for ch in text.chars() {
        match ch {
            'ı' => out.push('i'),
            'İ' => out.push('I'),
            other => out.push(other),
        }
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
        // Already-Turkish ASCII UI labels must NOT be sent to EN->TR translator.
        assert!(!should_translate_for_target("Anasayfa Kurumsal Mevzuat", "auto", "tr"));
        assert!(!should_translate_for_target(
            "Kamuoyu Duyurusu (Veri Ihlali Bildirimi) — Hotels.com L.P.",
            "auto",
            "tr"
        ));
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
    }
}
