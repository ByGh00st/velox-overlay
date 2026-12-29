use super::capture_loop::should_trigger_manga_slide_transition;
use super::context::{
    CLEAN_FRAME_MAJOR_CHANGE_THRESHOLD, CleanFrameSignature, ContextSwitchKind,
    ForegroundContextTracker, capture_belongs_to_host_window,
    is_ignorable_clean_frame_micro_change, is_scan_job_stale, is_transient_system_overlay_window,
    mask_rect_in_bgra, normalize_foreground_title, should_skip_scan_for_foreground,
};
use super::helpers::{
    is_effectively_same_text, is_partial_wide_prose_candidate, normalize_short_comic_retry_hint,
    should_prioritize_rtl_manga_spread, should_retry_unchanged_english_text,
    small_text_rescue_band, sort_nmt_miss_priority, strip_synthetic_retry_period,
};
use crate::ocr::winrt::compute_adaptive_ocr_scale;
use crate::types::RectF;

#[test]
fn clean_frame_signature_ignores_same_pixels_and_detects_page_replacement() {
    let mut before = vec![0u8; 64 * 64 * 4];
    for px in before.as_chunks_mut::<4>().0 {
        px.copy_from_slice(&[20, 20, 20, 255]);
    }
    let unchanged = CleanFrameSignature::from_bgra(64, 64, &before);
    let same = CleanFrameSignature::from_bgra(64, 64, &before);
    assert_eq!(unchanged.changed_fraction(&same), 0.0);

    for y in 0..48usize {
        for x in 0..48usize {
            let i = (y * 64 + x) * 4;
            before[i..i + 4].copy_from_slice(&[230, 230, 230, 255]);
        }
    }
    let replaced = CleanFrameSignature::from_bgra(64, 64, &before);
    assert!(unchanged.changed_fraction(&replaced) > 0.0);
    assert!(unchanged.changed_bounds(&replaced).is_some());
    assert!(unchanged.changed_bounds(&same).is_none());
}

#[test]
fn localized_clean_frame_change_has_a_bounded_rescan_region() {
    let mut before = vec![0u8; 640 * 360 * 4];
    for px in before.as_chunks_mut::<4>().0 {
        px.copy_from_slice(&[20, 20, 20, 255]);
    }
    let prev = CleanFrameSignature::from_bgra(640, 360, &before);
    for y in 120..180usize {
        for x in 280..360usize {
            let i = (y * 640 + x) * 4;
            before[i..i + 4].copy_from_slice(&[230, 230, 230, 255]);
        }
    }
    let curr = CleanFrameSignature::from_bgra(640, 360, &before);
    let fraction = prev.changed_fraction(&curr);
    let bounds = prev.changed_bounds(&curr).expect("localized pixel diff");
    assert!(fraction < CLEAN_FRAME_MAJOR_CHANGE_THRESHOLD);
    assert!(bounds.width < 640.0 && bounds.height < 360.0);
    assert!(prev.has_changes_in_rect(&curr, bounds));
    assert!(!prev.has_changes_in_rect(&curr, RectF::new(0.0, 0.0, 100.0, 100.0)));
}

#[test]
fn clean_frame_grid_detects_small_low_area_text_changes() {
    let mut before = vec![18u8; 640 * 360 * 4];
    for pixel in before.as_chunks_mut::<4>().0 {
        pixel[3] = 255;
    }
    let prev = CleanFrameSignature::from_bgra(640, 360, &before);
    // Simulate a small text glyph inside an otherwise unchanged page region.
    for y in 142..150usize {
        for x in 302..306usize {
            let i = (y * 640 + x) * 4;
            before[i..i + 4].copy_from_slice(&[232, 232, 232, 255]);
        }
    }
    let curr = CleanFrameSignature::from_bgra(640, 360, &before);
    assert!(prev.changed_fraction(&curr) > 0.0);
    let changed = prev.changed_bounds(&curr).expect("small glyph pixel diff");
    assert!(changed.width < 80.0 && changed.height < 80.0);
    assert!(prev.has_changes_in_rect(&curr, RectF::new(290.0, 130.0, 40.0, 40.0)));
}

#[test]
fn micro_clean_frame_change_does_not_retrigger_settled_ocr() {
    assert!(is_ignorable_clean_frame_micro_change(
        0.0005, false, false, false
    ));
    assert!(!is_ignorable_clean_frame_micro_change(
        0.005, false, false, false
    ));
    assert!(!is_ignorable_clean_frame_micro_change(
        0.0005, true, false, false
    ));
    assert!(!is_ignorable_clean_frame_micro_change(
        0.0005, false, true, false
    ));
    assert!(!is_ignorable_clean_frame_micro_change(
        0.0005, false, false, true
    ));
}

#[test]
fn suppresses_unchanged_and_already_target_language_overlays() {
    assert!(is_effectively_same_text("Ayarlar", "ayarlar"));
    assert!(is_effectively_same_text("MediaApp", "MediaApp."));
    assert!(is_effectively_same_text("Velox Overlay!", "velox overlay"));
    assert!(!is_effectively_same_text("Settings", "Ayarlar"));
    assert!(!is_effectively_same_text("Open File", "Dosyayı Aç"));
}

#[test]
fn context_tracker_triggers_instant_clear_on_tab_window_or_viewport_switch() {
    let mut ctx = ForegroundContextTracker::new();
    // Initial observation establishes baseline without spurious clear.
    assert!(!ctx.check_window_switch_at(100, "Example Encyclopedia — Distributed Systems", false, 0));
    // Same window & title -> no clear.
    assert!(!ctx.check_window_switch_at(100, "Example Encyclopedia — Distributed Systems", false, 12));
    // Browser tab switch / URL navigation changes title on same HWND -> INSTANT CLEAR!
    assert!(ctx.check_window_switch_at(100, "Popular Projects on Code Portal", false, 24));
    // Window switch (Alt+Tab) -> INSTANT CLEAR!
    assert!(ctx.check_window_switch_at(200, "Visual Studio Code", false, 36));
    // Window minimized -> INSTANT CLEAR!
    assert!(ctx.check_window_switch_at(200, "Visual Studio Code", true, 48));
}

#[test]
fn browser_title_transient_prefixes_do_not_fake_tab_switches() {
    let mut ctx = ForegroundContextTracker::new();
    assert!(!ctx.check_window_switch_at(100, "Code Portal", false, 0));
    assert!(!ctx.check_window_switch_at(100, "(2) Code Portal", false, 12));
    assert!(!ctx.check_window_switch_at(100, "• Code Portal", false, 24));
    assert!(!ctx.check_window_switch_at(100, "(3) Code Portal", false, 36));
    assert!(!ctx.check_window_switch_at(100, "(2) Code Portal", false, 48));
    assert!(!ctx.check_window_switch_at(100, "· Code Portal", false, 60));
    assert!(ctx.check_window_switch_at(100, "Code Portal — Releases", false, 72));
}

#[test]
fn transient_null_foreground_does_not_clear_or_restart_scan() {
    let mut ctx = ForegroundContextTracker::new();
    assert!(!ctx.check_window_switch_at(100, "Code Portal", false, 0));
    assert!(!ctx.check_window_switch_at(0, "", false, 10));
    assert!(!ctx.check_window_switch_at(0, "", false, 24));
    assert!(!ctx.check_window_switch_at(100, "Code Portal", false, 24));
    assert!(!ctx.check_window_switch_at(0, "", false, 100));
    assert!(!ctx.check_window_switch_at(0, "", false, 249));
    assert!(ctx.check_window_switch_at(0, "", false, 250));
}

#[test]
fn transient_title_prefix_normalization_strips_all_dynamic_badges_and_counters() {
    assert_eq!(normalize_foreground_title("(2) • Code Portal"), "Code Portal");
    assert_eq!(normalize_foreground_title("(3) Code Portal"), "Code Portal");
    assert_eq!(normalize_foreground_title("· Code Portal"), "Code Portal");
    assert_eq!(
        normalize_foreground_title("MangaSite — Chapter 5 Page 12/24"),
        "MangaSite"
    );
}

#[test]
fn host_window_exclusion_uses_capture_context_not_later_foreground() {
    let browser_hwnd = 100;
    let host_hwnd = 200;
    assert!(!capture_belongs_to_host_window(browser_hwnd, host_hwnd));
    assert!(capture_belongs_to_host_window(host_hwnd, host_hwnd));
    assert!(!capture_belongs_to_host_window(0, host_hwnd));
    assert!(!capture_belongs_to_host_window(host_hwnd, 0));
}

#[test]
fn small_serif_partial_line_is_selected_for_a_narrow_2x_rescue_read() {
    let line = crate::types::OcrLine {
        text: "However little known the feelings or views of such a man may be".into(),
        rect: RectF::new(429.5, 54.0, 308.5, 14.5),
        words: Vec::new(),
    };
    assert!(is_partial_wide_prose_candidate(&line, 1920));
    assert!(!is_partial_wide_prose_candidate(&line, 600));
    let (top, height) = small_text_rescue_band(line.rect, 1080).unwrap();
    assert!(top < 54);
    assert!(height < 100);
    assert!(compute_adaptive_ocr_scale(1920, height, 1.0, true, 4096) >= 2.0);
}

#[test]
fn dynamic_reader_title_counters_do_not_trigger_real_switch_but_tab_change_does() {
    let mut ctx = ForegroundContextTracker::new();
    assert_eq!(
        ctx.check_context_switch_at(500, "DocumentReader — Sample Story Page 1/24", false, 0),
        ContextSwitchKind::None
    );
    assert_eq!(
        ctx.check_context_switch_at(500, "DocumentReader — Sample Story Page 2/24", false, 16),
        ContextSwitchKind::DynamicCounterOnly
    );
    assert_eq!(
        ctx.check_context_switch_at(500, "(3) DocumentReader — Sample Story Page 3/24", false, 32),
        ContextSwitchKind::DynamicCounterOnly
    );
    assert_eq!(
        ctx.check_context_switch_at(500, "Code Portal — sample-project", false, 48),
        ContextSwitchKind::RealSwitch
    );
}

#[test]
fn short_unchanged_english_comic_word_triggers_normalized_retry() {
    assert!(should_retry_unchanged_english_text("WAIT", "en", "tr"));
    assert!(!should_retry_unchanged_english_text("https://example.com", "en", "tr"));
    let (hint, added) = normalize_short_comic_retry_hint("WAIT");
    assert_eq!(hint, "Wait.");
    assert!(added);
    assert_eq!(strip_synthetic_retry_period("Bekle.", added), "Bekle");
}

#[test]
fn rtl_double_page_spread_prioritizes_right_page_top_to_bottom() {
    let rects = vec![
        RectF::new(120.0, 100.0, 200.0, 40.0), // left page top (idx 0)
        RectF::new(1200.0, 300.0, 200.0, 40.0), // right page lower (idx 1)
        RectF::new(1200.0, 100.0, 200.0, 40.0), // right page top (idx 2)
    ];
    assert!(should_prioritize_rtl_manga_spread(&rects, 1920.0, "en"));
    let mut misses = vec![(0, "L".into()), (1, "R2".into()), (2, "R1".into())];
    sort_nmt_miss_priority(&mut misses, &rects, 1920.0, 1080.0, true);
    let order: Vec<usize> = misses.into_iter().map(|(i, _)| i).collect();
    assert_eq!(order, vec![2, 1, 0]);
}

#[test]
fn visible_in_capture_present_echo_never_triggers_false_manga_slide_transition() {
    // Overlay Present/cloak echo (`visible_in_capture=true`, `dirty_viewport_frac=1.0`, `dx=0.0`)
    // must NEVER trigger slide transition before clean-frame proof or while settling present.
    assert!(!should_trigger_manga_slide_transition(
        true, false, true, false, true, true, false, false, true, 1.0, 0.0, None
    ));
    assert!(!should_trigger_manga_slide_transition(
        true, false, true, false, true, false, false, false, true, 1.0, 0.0, None
    ));
    assert!(!should_trigger_manga_slide_transition(
        true, false, true, false, true, false, false, false, true, 1.0, 0.0, Some(0.04)
    ));
    // Verified real clean-frame change (>= 0.30) or genuine horizontal slide impulse DOES fire.
    assert!(should_trigger_manga_slide_transition(
        true, false, true, false, true, false, false, false, true, 1.0, 0.0, Some(0.36)
    ));
    assert!(should_trigger_manga_slide_transition(
        true, false, true, false, true, false, false, false, true, 0.0, -32.0, None
    ));
}

#[test]
fn transient_null_hwnd_blip_under_150ms_does_not_abort_active_nmt_wave() {
    let mut ctx = ForegroundContextTracker::new();
    assert_eq!(
        ctx.check_context_switch_at(329834, "Comic Viewer — Google Chrome", false, 0),
        ContextSwitchKind::None
    );
    // Transient `A -> 0 (40ms) -> A` focus blip must NOT fire `RealSwitch`.
    assert_eq!(
        ctx.check_context_switch_at(0, "", false, 16),
        ContextSwitchKind::None
    );
    assert_eq!(
        ctx.check_context_switch_at(0, "", false, 56),
        ContextSwitchKind::None
    );
    assert_eq!(
        ctx.check_context_switch_at(329834, "Comic Viewer — Google Chrome", false, 72),
        ContextSwitchKind::None
    );
    // Genuine `A -> B` window switch still fires immediately (`0 ms`).
    assert_eq!(
        ctx.check_context_switch_at(999111, "Code Portal — Google Chrome", false, 80),
        ContextSwitchKind::RealSwitch
    );
}

#[test]
fn obs_off_present_echo_never_triggers_false_manga_slide_transition() {
    // Primary OBS-off bug: when `visible_in_capture == false`, DWM still notifies DXGI with
    // `desktop_updated = true, dirty_viewport_frac = 1.0` after our DirectComposition Present.
    // Without clean-frame pixel proof (`verified_clean_changed_frac >= 0.30`), slide
    // transition MUST NOT wipe the newly painted manga overlay!
    assert!(!should_trigger_manga_slide_transition(
        true, false, true, false, false, false, false, false, true, 1.0, 0.0, None
    ));
    assert!(!should_trigger_manga_slide_transition(
        true, false, true, false, false, false, false, false, true, 1.0, 0.0, Some(0.05)
    ));
    assert!(should_trigger_manga_slide_transition(
        true, false, true, false, false, false, false, false, true, 1.0, 0.0, Some(0.35)
    ));
}

#[test]
fn normalize_title_strips_browser_suffix_and_in_title_reader_counters() {
    assert_eq!(
        normalize_foreground_title("[#002] Sample Series - Page 3 - Reader App - Google Chrome"),
        "[#002] Sample Series - Reader App"
    );
    assert_eq!(
        normalize_foreground_title("[#002] Sample Series - Page 4 - Reader App - Google Chrome"),
        "[#002] Sample Series - Reader App"
    );
    assert_eq!(
        normalize_foreground_title("Example Story - 12/40 - Reader Hub - Google Chrome"),
        "Example Story - Reader Hub"
    );
    assert_eq!(
        normalize_foreground_title("Example Story - Ch. 105 - Reader Hub - Microsoft Edge"),
        "Example Story - Reader Hub"
    );
    // Genuine tab switch still produces a different base title.
    assert_ne!(
        normalize_foreground_title("Example Story - Page 3 - Reader Hub - Mozilla Firefox"),
        normalize_foreground_title("example-org/sample-repo - Mozilla Firefox")
    );
}

#[test]
fn short_comic_retry_hint_destutters_and_preserves_i_and_ellipsis() {
    let (hint1, added1) = normalize_short_comic_retry_hint("S-STOP..");
    assert_eq!(hint1, "Stop..");
    assert!(!added1);
    assert_eq!(strip_synthetic_retry_period("Dur..", true), "Dur..");

    let (hint2, added2) = normalize_short_comic_retry_hint("I'M READY");
    assert_eq!(hint2, "I'm ready.");
    assert!(added2);

    let (hint3, added3) = normalize_short_comic_retry_hint("W-W-WHAAAAT?!");
    assert_eq!(hint3, "What?!");
    assert!(!added3);

    let (hint4, added4) = normalize_short_comic_retry_hint("NOOOOO!!");
    assert_eq!(hint4, "No!!");
    assert!(!added4);

    assert!(should_retry_unchanged_english_text("WAIT", "auto", "tr"));
    assert!(should_retry_unchanged_english_text("待って", "ja", "tr"));
    assert!(!should_retry_unchanged_english_text("Merhaba", "tr", "tr"));
}

#[test]
fn stale_scan_job_detected_on_epoch_window_change_or_shutdown() {
    // Active matching scan is fresh.
    assert!(!is_scan_job_stale(5, 5, 2163598, 2163598, true));
    // Transient null foreground (0) does not invalidate a matching epoch.
    assert!(!is_scan_job_stale(5, 5, 2163598, 0, true));
    // Epoch bump immediately marks scan stale.
    assert!(is_scan_job_stale(5, 6, 2163598, 2163598, true));
    // Foreground window switch (133206 -> 395346) marks scan stale even before epoch check.
    assert!(is_scan_job_stale(5, 5, 133206, 395346, true));
    // Worker shutdown marks scan stale.
    assert!(is_scan_job_stale(5, 5, 2163598, 2163598, false));
}

#[test]
fn foreground_host_and_system_snipping_overlays_skip_scans() {
    let host_hwnd: isize = 395346;
    let browser_hwnd: isize = 2163598;
    let snip_hwnd: isize = 65738;

    // Control Center foreground -> skip full-screen OCR.
    assert!(should_skip_scan_for_foreground(
        host_hwnd,
        host_hwnd,
        "Velox Overlay",
        "Window Class"
    ));
    // Turkish Windows Snipping Tool overlay -> skip scan & preserve overlay.
    assert!(is_transient_system_overlay_window(
        "Ekran Alıntısı Aracı Katmanı",
        "Windows.UI.Core.CoreWindow"
    ));
    assert!(should_skip_scan_for_foreground(
        snip_hwnd,
        host_hwnd,
        "Ekran Alıntısı Aracı Katmanı",
        "ScreenClippingHost"
    ));
    assert!(is_transient_system_overlay_window(
        "Screen Clipping Host",
        ""
    ));
    // Normal browser tab mentioning "Snipping Tool" must NOT be skipped.
    assert!(!is_transient_system_overlay_window(
        "Snipping Tool Guide - Web Browser",
        "Chrome_WidgetWin_1"
    ));
    assert!(!should_skip_scan_for_foreground(
        browser_hwnd,
        host_hwnd,
        "Sample Classic Book | Online Library - Web Browser",
        "Chrome_WidgetWin_1"
    ));
}

#[test]
fn mask_rect_in_bgra_neutralizes_only_host_region() {
    let (w, h) = (10u32, 10u32);
    let mut bgra = vec![255u8; (w * h * 4) as usize];
    // Mask a 4x4 region in monitor coordinates `(102, 203, 4, 4)` when ROI starts at `(100, 200)`.
    let masked = mask_rect_in_bgra(
        &mut bgra,
        w,
        h,
        100.0,
        200.0,
        RectF::new(102.0, 203.0, 4.0, 4.0),
    );
    assert!(masked);
    // Inside masked region (x=2, y=3): neutral gray [128, 128, 128, 255].
    let inside = ((3 * w + 2) * 4) as usize;
    assert_eq!(&bgra[inside..inside + 4], &[128, 128, 128, 255]);
    // Outside masked region (x=0, y=0): untouched [255, 255, 255, 255].
    assert_eq!(&bgra[0..4], &[255, 255, 255, 255]);
}
