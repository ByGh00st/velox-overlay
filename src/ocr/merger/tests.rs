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

    // WinRT may split a same-baseline serif sentence into OCR boxes around italic/link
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
        mk_line("CAPTAIN,", 560.0, 420.0, 140.0, 20.0),
        mk_line("WE FOUND THIS AREA FIRST,", 510.0, 443.0, 240.0, 20.0),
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
        "Captain, we found this area first, and none of us saw you fight it."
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
        normalize_comic_all_caps("Open DirectX and WebView2 APIs"),
        "Open DirectX and WebView2 APIs"
    );
}

#[test]
fn horizontal_merger_splits_indented_book_paragraphs() {
    // Two consecutive book paragraphs where line 2 starts indented after sentence punctuation.
    let lines = vec![
        mk_line(
            "The first paragraph ends right here with a closing quote.\"",
            80.0,
            300.0,
            400.0,
            16.0,
        ),
        mk_line(
            "\"The second paragraph starts indented on the next line.\"",
            130.0,
            321.0,
            520.0,
            16.0,
        ),
    ];
    let blocks = merge_lines_to_blocks(&lines, 0.0, 0.0);
    assert_eq!(
        blocks.len(),
        2,
        "indented paragraph after closing sentence punctuation must not merge"
    );
}

#[test]
fn cleartype_blue_fringe_on_white_paper_snaps_to_dark_ink() {
    let (w, h) = (160u32, 48u32);
    let mut bgra = vec![255u8; (w * h * 4) as usize];
    // Simulate ClearType RGB subpixel fringe (bluish dark gray BGRA: B=110, G=70, R=55).
    for y in 16..30usize {
        for x in 20..140usize {
            if (x % 4) < 2 {
                let idx = (y * w as usize + x) * 4;
                bgra[idx..idx + 4].copy_from_slice(&[110, 70, 55, 255]);
            }
        }
    }
    let lines = vec![mk_line("CHAPTER 1.", 16.0, 12.0, 128.0, 22.0)];
    let blocks = merge_lines_to_blocks_with_frame_traced(
        &lines,
        None,
        0.0,
        0.0,
        "en",
        "tr",
        false,
        Some((&bgra, w, h)),
        1,
    );
    assert_eq!(blocks.len(), 1);
    let (bg, fg) = blocks[0].sampled_colors.expect("sampled_colors");
    assert!(bg.luminance() > 0.85);
    assert_eq!(
        fg,
        RgbaColor::DARK_TEXT,
        "ClearType bluish fringe on white page must snap to DARK_TEXT: {fg:?}"
    );
}
