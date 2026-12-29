use super::*;

#[test]
fn firefox_token_chunks_keep_every_source_id_and_add_terminal_eos() {
    let source: Vec<i64> = (1..=140).collect();
    let mut encoded = source.clone();
    encoded.push(2);
    let chunks = split_source_ids_with_eos(&encoded, 64, 2);
    assert!(chunks.iter().all(|chunk| chunk.len() <= 64));
    assert!(chunks.iter().all(|chunk| chunk.last() == Some(&2)));
    let recovered: Vec<i64> = chunks
        .iter()
        .flat_map(|chunk| chunk[..chunk.len() - 1].iter().copied())
        .collect();
    assert_eq!(recovered, source);
    assert_eq!(chunks.len(), 3);
}

#[test]
fn branchless_argmax_skips_pad_and_length_grouping_isolates_long_paragraphs() {
    let logits = [0.2f32, 9.9, 5.5, 1.0];
    assert_eq!(greedy_argmax_excluding(&logits, 1, 0), 2);
    assert_eq!(greedy_argmax_excluding(&logits, 99, 0), 1);

    let items = vec![
        (0usize, vec![1i64; 4]),
        (1usize, vec![1i64; 40]),
        (2usize, vec![1i64; 6]),
        (3usize, vec![1i64; 5]),
        (4usize, vec![1i64; 45]),
    ];
    let groups = group_length_sorted_batches(&items, 8, 2.2);
    assert_eq!(groups.len(), 2);
    assert_eq!(groups[0].len(), 3);
    assert_eq!(groups[1].len(), 2);
}

#[test]
fn strips_null_precompiled_normalizer_preserving_rest() {
    let input = r#"{"version":"1.0","normalizer": { "type": "Precompiled", "precompiled_charsmap": null },"vocab":[]}"#;
    let out = strip_null_precompiled_normalizer(input);
    assert!(out.contains("\"normalizer\": null"));
    assert!(out.contains("\"vocab\":[]"));
}

#[test]
fn parses_byte_fallback_and_viterbi_unigram() {
    assert_eq!(parse_byte_piece("<0xC3>"), Some(0xC3));
    assert_eq!(parse_byte_piece("<0x00>"), Some(0x00));
    assert_eq!(parse_byte_piece("▁hello"), None);

    let mut pieces = HashMap::new();
    pieces.insert("▁hello".to_string(), (10i64, -2.0f32));
    pieces.insert("▁".to_string(), (11i64, -5.0f32));
    pieces.insert("h".to_string(), (12i64, -6.0f32));
    pieces.insert("ello".to_string(), (13i64, -6.0f32));
    pieces.insert("▁world".to_string(), (20i64, -2.5f32));
    let mut byte_ids = [1i64; 256];
    for (b, slot) in byte_ids.iter_mut().enumerate() {
        *slot = 7 + b as i64;
    }
    let spm = SpmUnigramTokenizer {
        pieces,
        byte_ids,
        has_byte_fallback: true,
        unk_id: 1,
        max_piece_bytes: 16,
    };
    assert_eq!(spm.encode("  hello   world ", 0), vec![10, 20, 0]);
    // Unseen '!' falls back to byte token 7 + 0x21 = 40 cleanly without `<unk>`.
    assert_eq!(spm.encode("hello!", 0), vec![10, 7 + i64::from(b'!'), 0]);
}

#[test]
fn splits_long_prose_paragraphs_cleanly_preserving_abbreviations() {
    let para = "Report to Dr. Miller, Dept. 4. The calibration step finished cleanly without any packet loss or memory spike! \
        Next, a second benchmark pass measures end-to-end latency across every active pipeline stage; \
        all test modules verify deterministic output ordering under concurrent load.";
    let chunks = split_text_for_nmt(para, 180);
    assert!(
        chunks.len() >= 2,
        "long paragraph must split into sentence chunks: {chunks:?}"
    );
    assert!(
        chunks[0].starts_with("Report to Dr. Miller, Dept. 4."),
        "Dr./Dept. abbreviation must not split prematurely: {:?}",
        chunks[0]
    );
    assert!(chunks.iter().all(|c| c.len() <= 180));
}

#[test]
fn postprocesses_cjk_spacing_and_preserves_arabic_and_latin() {
    assert_eq!(
        postprocess_decoded_text("これ は テスト です 。", "ja"),
        "これはテストです。"
    );
    assert_eq!(
        postprocess_decoded_text("在 Windows 11 上 运行 良好 。", "zh"),
        "在 Windows 11 上运行良好。"
    );
    assert_eq!(
        postprocess_decoded_text("مرحبا  بكم  في  العالم", "ar"),
        "مرحبا بكم في العالم"
    );
    assert_eq!(
        postprocess_decoded_text("한국어  번역  테스트", "ko"),
        "한국어 번역 테스트"
    );
}

#[test]
fn spm_normalizer_rewrites_smart_quotes_dashes_and_ellipsis() {
    let mut pieces = HashMap::new();
    for (i, p) in ["▁don't", "▁...", "▁", "-", "▁wait"].iter().enumerate() {
        pieces.insert((*p).to_string(), (i as i64 + 1, -1.0));
    }
    let tok = SpmUnigramTokenizer {
        pieces,
        byte_ids: [0; 256],
        has_byte_fallback: false,
        unk_id: 0,
        max_piece_bytes: 16,
    };
    let ids = tok.encode("don\u{2019}t\u{200B} \u{2026}\u{2014}wait", 99);
    assert_eq!(ids.last(), Some(&99));
    assert!(ids.contains(&1), "smart apostrophe must map to ASCII piece: {ids:?}");
}

#[test]
fn repetition_guard_breaks_multigram_loops_and_splitter_keeps_ellipsis_continuations() {
    assert!(has_trailing_ngram_repetition(&[10, 20, 10, 20, 10, 20]));
    assert!(has_trailing_ngram_repetition(&[5, 6, 7, 5, 6, 7, 5, 6, 7]));
    assert!(!has_trailing_ngram_repetition(&[10, 20, 30, 10, 20, 31]));

    let comic = "I... didn't mean to say that at all! Wait for Vol. 2 now.";
    let chunks = split_text_for_nmt(comic, 180);
    assert_eq!(chunks.len(), 1, "short comic sentence with ellipsis must stay intact: {chunks:?}");
    assert_eq!(chunks[0], comic);

    let long_comic = "I... didn't know you were still waiting outside in the pouring rain for Vol. 2 of the manga, honestly! \
        Please come inside before you catch a cold and tell me what happened on the way here.";
    let long_chunks = split_text_for_nmt(long_comic, 120);
    assert!(long_chunks.len() >= 2);
    assert!(
        long_chunks[0].starts_with("I... didn't know"),
        "mid-sentence ellipsis followed by lowercase must not split: {:?}",
        long_chunks[0]
    );
}
