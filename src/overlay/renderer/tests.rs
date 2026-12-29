use super::*;
use windows::Win32::Graphics::DirectWrite::{
    DWRITE_PARAGRAPH_ALIGNMENT_CENTER, DWRITE_TEXT_ALIGNMENT_CENTER,
    DWRITE_WORD_WRAPPING_WHOLE_WORD,
};

#[test]
fn manga_uses_centered_whole_word_layout_and_rounded_opaque_masks() {
    assert_eq!(
        text_alignment_for_mode(true, false),
        DWRITE_TEXT_ALIGNMENT_CENTER
    );
    assert_eq!(
        text_alignment_for_mode(true, true),
        DWRITE_TEXT_ALIGNMENT_CENTER
    );
    assert_eq!(
        paragraph_alignment_for_mode(true, true),
        DWRITE_PARAGRAPH_ALIGNMENT_CENTER
    );
    assert_eq!(
        word_wrapping_for_mode(true),
        DWRITE_WORD_WRAPPING_WHOLE_WORD
    );
    assert!((manga_corner_radius(80.0, 40.0) - 4.8).abs() < 1e-4);
    let (gray_mask, text) =
        manga_contrast_colors(RgbaColor::new(0.40, 0.40, 0.40, 0.4), RgbaColor::LIGHT_TEXT);
    assert_eq!(gray_mask.a, 1.0);
    assert!(
        gray_mask.r >= 0.90,
        "mid-gray bubble bleed (0.40) must stay off-white, not black: {gray_mask:?}"
    );
    assert!(gray_mask.contrast_ratio(text) >= 7.0);
    let (dark_mask, dark_text) =
        manga_contrast_colors(RgbaColor::new(0.18, 0.18, 0.18, 1.0), RgbaColor::DARK_TEXT);
    assert!(dark_mask.r <= 0.12 && dark_text.r >= 0.95);
}

#[test]
fn manga_box_expansion_stops_at_neighbor_and_screen_barriers() {
    let base = RectF::new(1200.0, 250.0, 120.0, 48.0);
    let width = manga_centered_width_limit(base, 1340.0, 1920.0);
    let expanded = expand_rect_centered_clamped(base, width, 70.0, 1920.0, 1080.0);
    assert!(expanded.right() <= 1340.0 + 1e-3);
    assert!(expanded.x >= 4.0);
}

#[test]
fn collision_render_order_paints_all_masks_before_any_label() {
    let order = render_pass_order(3);
    assert_eq!(
        order,
        vec![
            (0, true),
            (1, true),
            (2, true),
            (0, false),
            (1, false),
            (2, false)
        ]
    );
}

#[test]
fn whole_word_wrapping_keeps_turkish_suffixes_and_punctuation_attached() {
    assert_eq!(
        word_wrapping_for_mode(true),
        DWRITE_WORD_WRAPPING_WHOLE_WORD
    );
    assert_eq!(
        "Tüm durak lambalarını izleyin!".split_whitespace().nth(2),
        Some("lambalarını")
    );
    assert_eq!(
        "Gerçekten, dikkatli ol, tamam mı?"
            .split_whitespace()
            .next(),
        Some("Gerçekten,")
    );
}

#[test]
fn neighbor_collision_limits_keep_expanded_masks_out_of_adjacent_boxes() {
    let a = RectF::new(100.0, 100.0, 180.0, 40.0);
    let b = RectF::new(350.0, 110.0, 90.0, 32.0);
    let blocks = [a, b].map(|rect| TrackedBlock {
        id: 1,
        scan_id: 1,
        rect,
        source_hash: 1,
        source_text: String::new(),
        translated_text: "translation".into(),
        bg_color: RgbaColor::DARK_BG,
        fg_color: RgbaColor::LIGHT_TEXT,
        avg_line_height: 18.0,
        bubble_bounds: None,
        max_expand_w: 0.0,
        max_expand_h: 0.0,
        created_at_ms: 0,
        last_seen_ms: 0,
        hwnd: 0,
    });
    let bounds = compute_neighbor_bounds(&blocks, 1920.0, 1080.0);
    let a_expanded =
        expand_rect_anchored_clamped(a, bounds[0].0 - a.x, a.height, 1920.0, 1080.0);
    assert!(a_expanded.right() <= b.x - 4.0 + 1e-3);
}

#[test]
fn page_font_ceiling_tracks_source_glyph_height_and_mask_stays_on_translated_union() {
    let font_cap = source_font_size_cap(13.0, 42.0);
    assert!(font_cap <= 13.0 * 1.05);
    assert_eq!(font_cap, 13.65);
    assert_eq!(source_font_size_cap(13.0, 12.0), 12.0);
    assert_eq!(fitted_mask_height(18.0, 92.0, false, 500.0), 18.0);
}

#[test]
fn bubble_expansion_stays_inside_screen_edges_near_corner() {
    // Narrow manga bubble sitting close to the right/bottom edge of a 1920x1080 screen.
    let edge_bubble = RectF::new(1800.0, 960.0, 100.0, 90.0);
    let expanded = expand_rect_centered_clamped(edge_bubble, 240.0, 170.0, 1920.0, 1080.0);
    assert!(expanded.x >= 4.0 && expanded.right() <= 1916.0);
    assert!(expanded.y >= 4.0 && expanded.bottom() <= 1076.0);
    assert!((expanded.width - 240.0).abs() < 1e-3);
    assert!((expanded.height - 170.0).abs() < 1e-3);
}

#[test]
fn small_horizontal_text_stays_anchored_left_top_without_shifting_over_neighbors() {
    let small_line = RectF::new(140.0, 320.0, 110.0, 13.0);
    let expanded = expand_rect_anchored_clamped(small_line, 152.0, 16.0, 1920.0, 1080.0);
    assert!(
        (expanded.x - 140.0).abs() < 1e-3,
        "x must stay anchored at 140.0, got {}",
        expanded.x
    );
    assert!(
        (expanded.y - 320.0).abs() < 1e-3,
        "y must stay anchored at 320.0, got {}",
        expanded.y
    );
    assert!((expanded.width - 152.0).abs() < 1e-3);
}

#[test]
fn precomputed_neighbor_limits_keep_wave1_and_wave2_bounds_identical() {
    let rect_a = RectF::new(180.0, 200.0, 640.0, 56.0);
    let rect_b = RectF::new(180.0, 272.0, 640.0, 56.0);
    let limits = compute_rect_neighbor_limits(&[rect_a, rect_b], 1920.0, 1080.0);

    let block_a = TrackedBlock {
        id: 1,
        scan_id: 0,
        rect: rect_a,
        source_hash: 1,
        source_text: "Paragraph A".to_string(),
        translated_text: "Paragraf A".to_string(),
        bg_color: RgbaColor::DARK_BG,
        fg_color: RgbaColor::LIGHT_TEXT,
        avg_line_height: 18.0,
        bubble_bounds: None,
        max_expand_w: limits[0].0,
        max_expand_h: limits[0].1,
        created_at_ms: 0,
        last_seen_ms: 100,
        hwnd: 0,
    };
    let block_b = TrackedBlock {
        id: 2,
        scan_id: 0,
        rect: rect_b,
        source_hash: 2,
        source_text: "Paragraph B".to_string(),
        translated_text: "Paragraf B".to_string(),
        bg_color: RgbaColor::DARK_BG,
        fg_color: RgbaColor::LIGHT_TEXT,
        avg_line_height: 18.0,
        bubble_bounds: None,
        max_expand_w: limits[1].0,
        max_expand_h: limits[1].1,
        created_at_ms: 0,
        last_seen_ms: 100,
        hwnd: 0,
    };

    let wave1_bounds = compute_neighbor_bounds(std::slice::from_ref(&block_a), 1920.0, 1080.0);
    let wave2_bounds = compute_neighbor_bounds(&[block_a, block_b], 1920.0, 1080.0);
    assert!(
        (wave1_bounds[0].0 - wave2_bounds[0].0).abs() < 1e-4
            && (wave1_bounds[0].1 - wave2_bounds[0].1).abs() < 1e-4,
        "Wave 1 bounds {:?} must match Wave 2 bounds {:?} identically",
        wave1_bounds[0],
        wave2_bounds[0]
    );
    assert!(
        wave1_bounds[0].1 <= rect_b.y - 1.9,
        "Block A must be bounded above Block B even on Wave 1"
    );
}

#[test]
fn horizontal_neighbor_expansion_keeps_four_pixel_gap() {
    let left = RectF::new(100.0, 200.0, 100.0, 24.0);
    let right = RectF::new(220.0, 200.0, 100.0, 24.0);
    let limits = compute_rect_neighbor_limits(&[left, right], 1920.0, 1080.0);
    assert!(left.x + limits[0].0 <= right.x - 4.0 + f32::EPSILON);
}

#[test]
fn opaque_mask_covers_source_and_text_union_with_neighbor_clearance() {
    let source = RectF::new(100.0, 80.0, 140.0, 18.0);
    let text = RectF::new(105.0, 80.0, 185.0, 20.0);
    let mask = opaque_replacement_rect(source, text, 291.0, 800.0, 600.0);
    assert!(mask.x <= source.x && mask.y <= source.y);
    assert!(mask.right() >= source.right() && mask.right() >= text.right());
    assert!(mask.right() <= 291.0);
    assert_eq!(
        opaque_replacement_background(RgbaColor::new(0.05, 0.06, 0.09, 0.2)).a,
        1.0
    );
}

#[test]
fn short_prose_blocks_expand_within_calibrated_budget() {
    let short = RectF::new(100.0, 100.0, 52.0, 13.0);
    let wide = RectF::new(100.0, 200.0, 640.0, 18.0);
    let limits = compute_rect_neighbor_limits(&[short, wide], 1920.0, 1080.0);

    assert!(limits[0].0 >= short.width + 18.0 && limits[0].0 <= short.width + 24.0 + 1e-3);
    assert!(limits[1].0 <= wide.width + 96.0 + 1e-3);
}

#[test]
fn centered_manga_glyph_rect_and_erasure_never_shrink_below_source() {
    let src = RectF::new(100.0, 200.0, 120.0, 40.0);
    let glyph = aligned_glyph_rect(102.0, 201.0, 150.0, 40.0, 80.0, 20.0, true, false, false);
    assert!((glyph.x - 137.0).abs() < 1e-3);
    assert!((glyph.y - 211.0).abs() < 1e-3);
    let mask = opaque_replacement_rect(src.expanded(3.0, 2.5), glyph, 110.0, 1920.0, 1080.0);
    assert!(mask.width >= src.expanded(3.0, 2.5).width - 1e-3);
}

#[test]
fn scroll_offset_hysteresis_suppresses_half_pixel_jitter() {
    assert_eq!(hysteresis_scroll_axis(10.48, 10), 10);
    assert_eq!(hysteresis_scroll_axis(10.52, 10), 10);
    assert_eq!(hysteresis_scroll_axis(10.70, 10), 11);
    assert_eq!(hysteresis_scroll_axis(9.30, 10), 9);
}

#[test]
fn partially_scrolled_top_edge_block_preserves_negative_y_alignment() {
    let scrolled_top = RectF::new(160.0, -24.0, 520.0, 72.0);
    let clamped = clamp_box_to_screen(scrolled_top, 1920.0, 1080.0);
    assert!(
        (clamped.y - (-24.0)).abs() < 1e-3,
        "partially off-top scrolling block must stay locked at y=-24.0, got {}",
        clamped.y
    );
    let expanded = expand_rect_anchored_clamped(clamped, 540.0, 72.0, 1920.0, 1080.0);
    assert!(
        (expanded.y - (-24.0)).abs() < 1e-3,
        "expanded off-top block must stay locked at y=-24.0, got {}",
        expanded.y
    );
}
