use super::*;

#[test]
fn every_active_replacement_mask_is_opaque() {
    assert_eq!(sampled_background_mask_opacity(1.0, 0.99), 1.0);
    assert_eq!(sampled_background_mask_opacity(1.0, 0.95), 1.0);
    assert_eq!(sampled_background_mask_opacity(1.0, 0.60), 1.0);
    assert_eq!(sampled_background_mask_opacity(1.0, 0.20), 1.0);
    assert_eq!(sampled_background_mask_opacity(0.50, 0.95), 1.0);
}

#[test]
fn scroll_roi_overlaps_the_new_strip_and_revisits_deferred_edge_text() {
    let mut tracker = ScrollTracker::new(1920, 1080, 2.5, 100, 1200, 15_000);
    tracker.camera_y = 300.0;
    tracker.note_clipped_scroll_block(RectF::new(80.0, 950.0, 360.0, 75.0), -40.0);

    let roi = tracker.expand_scroll_scan_roi(RectF::new(0.0, 900.0, 1920.0, 180.0), true);
    assert!(
        roi.y <= 814.0,
        "deferred text must be inside the expanded ROI: {roi:?}"
    );
    assert_eq!(roi.x, 0.0);
    assert_eq!(roi.width, 1920.0);
    assert!(roi.bottom() <= 1080.0);
}

fn mk_block(id: u64, x: f32, y: f32, hash: u64) -> TrackedBlock {
    TrackedBlock {
        id,
        scan_id: 0,
        rect: RectF::new(x, y, 200.0, 40.0),
        source_hash: hash,
        source_text: "Hello".to_string(),
        translated_text: "Merhaba".to_string(),
        bg_color: RgbaColor::DARK_BG,
        fg_color: RgbaColor::LIGHT_TEXT,
        avg_line_height: 20.0,
        bubble_bounds: None,
        max_expand_w: 0.0,
        max_expand_h: 0.0,
        created_at_ms: 100,
        last_seen_ms: 100,
        hwnd: 0,
    }
}

#[test]
fn editable_rect_excludes_intersecting_blocks_and_restores_cached_translation() {
    let mut tracker = ScrollTracker::new(1000, 800, 3.0, 120, 500, 5000);
    tracker.blocks = vec![mk_block(1, 10.0, 20.0, 1), mk_block(2, 400.0, 20.0, 2)];
    assert!(tracker.set_interaction_exclusions(&[RectF::new(40.0, 25.0, 80.0, 28.0)]));
    let visible = tracker.visible_blocks_snapshot();
    assert_eq!(visible.len(), 1);
    assert_eq!(visible[0].id, 2);
    assert_eq!(tracker.blocks().len(), 2, "hidden OCR state remains cached");
    assert!(tracker.set_interaction_exclusions(&[]));
    assert_eq!(tracker.visible_blocks_snapshot().len(), 2);
}

#[test]
fn typing_backspace_and_drag_peek_rects_suppress_only_intersecting_blocks() {
    let mut tracker = ScrollTracker::new(1000, 800, 3.0, 120, 500, 5000);
    tracker.blocks = vec![mk_block(1, 100.0, 100.0, 1), mk_block(2, 500.0, 100.0, 2)];
    // The event adapter uses this same exclusion channel for typing/backspace fallback.
    tracker.set_interaction_exclusions(&[RectF::new(90.0, 96.0, 24.0, 20.0)]);
    assert_eq!(
        tracker
            .visible_blocks_snapshot()
            .iter()
            .map(|b| b.id)
            .collect::<Vec<_>>(),
        [2]
    );
    // Drag/double-click peek is localized to the clicked original text box.
    tracker.set_interaction_exclusions(&[RectF::new(490.0, 110.0, 24.0, 20.0)]);
    assert_eq!(
        tracker
            .visible_blocks_snapshot()
            .iter()
            .map(|b| b.id)
            .collect::<Vec<_>>(),
        [1]
    );
}

#[test]
fn scroll_back_ring_reuses_same_translation_identity_and_fade_state() {
    let mut tracker = ScrollTracker::new(1000, 800, 3.0, 90, 2000, 15_000);
    let mut block = mk_block(41, 100.0, 100.0, 41);
    block.created_at_ms = 17;
    block.translated_text = "cached translation".into();
    tracker.blocks.push(block);
    tracker.sync_doc_y_index();

    tracker.shift_blocks(0.0, -900.0);
    assert!(tracker.visible_blocks_snapshot().is_empty());
    assert_eq!(tracker.blocks().len(), 1, "offscreen history stays in ring");

    tracker.shift_blocks(0.0, 900.0);
    let visible = tracker.visible_blocks_snapshot();
    assert_eq!(visible.len(), 1);
    assert_eq!(visible[0].id, 41);
    assert_eq!(visible[0].created_at_ms, 17);
    assert_eq!(visible[0].translated_text, "cached translation");
}

#[test]
fn scroll_strip_deduplicates_same_text_at_drifted_document_y() {
    let mut tracker = ScrollTracker::new(1000, 800, 3.0, 90, 2000, 15_000);
    let mut original = mk_block(71, 320.0, 500.0, 71);
    original.source_text = "Promethean merged 2 commits into master".into();
    original.translated_text = "Promethean iki commit'i master'a birleştirdi".into();
    original.created_at_ms = 22;
    tracker.blocks.push(original);
    tracker.sync_doc_y_index();

    let mut drifted = mk_block(0, 320.0, 680.0, 71);
    drifted.source_text = "Promethean merged 2 commits into master".into();
    drifted.translated_text = "Promethean iki commit'i master'a birleştirdi".into();
    tracker.append_scroll_strip_blocks(100, vec![drifted]);

    assert_eq!(tracker.blocks().len(), 1);
    assert_eq!(tracker.blocks()[0].id, 71);
    assert_eq!(tracker.blocks()[0].created_at_ms, 22);
    assert!((tracker.blocks()[0].rect.y - 680.0).abs() < 1.0);
    assert_eq!(tracker.doc_y_by_id.get(&71), Some(&680.0));
}

#[test]
fn duplicate_line_with_changed_hash_is_still_reused_across_document_ring() {
    let mut tracker = ScrollTracker::new(1000, 800, 3.0, 90, 2000, 15_000);
    let mut old = mk_block(9, 100.0, 100.0, 9);
    old.source_text = "Promethean merged 2 commits into master".into();
    old.translated_text = "Promethean iki commit'i master'a birleştirdi".into();
    tracker.blocks.push(old);
    tracker.sync_doc_y_index();

    let mut incoming = mk_block(0, 100.0, 280.0, 10);
    incoming.source_text = "Promethean merged 2 commits into master.".into();
    incoming.translated_text = "Promethean iki commit'i master'a birleştirdi.".into();
    tracker.append_scroll_strip_blocks(200, vec![incoming]);
    assert_eq!(tracker.blocks().len(), 1);
    assert_eq!(tracker.blocks()[0].id, 9);
}

#[test]
fn clear_blocks_resets_scrollback_camera_and_pending_scroll_state() {
    let mut tracker = ScrollTracker::new(1000, 800, 3.0, 90, 2000, 15_000);
    tracker.blocks.push(mk_block(5, 30.0, 200.0, 5));
    tracker.sync_doc_y_index();
    tracker.shift_blocks(0.0, -120.0);
    assert_ne!(tracker.camera_y(), 0.0);
    assert!(tracker.doc_y_by_id.contains_key(&5));
    tracker.clear_blocks();
    tracker.force_full_rescan();
    assert!(tracker.blocks().is_empty());
    assert!(tracker.doc_y_by_id.is_empty());
    assert_eq!(tracker.camera_y(), 0.0);
    assert!(!tracker.is_scrolling());
    assert_eq!(
        tracker.on_frame(200, MotionVector::ZERO, &[], false),
        ScanDecision::ScanFull
    );
}

#[test]
fn velocity_gate_pauses_ocr_during_scroll_and_resnaps_midscreen_via_l1_cache() {
    use crate::cache::TranslationCache;
    use crate::error::TranslateError;
    use crate::translate::{CachedTranslator, Translator};
    use crate::types::TelemetryCounters;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};

    struct CountingTranslator(AtomicUsize);
    impl Translator for CountingTranslator {
        fn model_name(&self) -> &str {
            "counting-mock"
        }
        fn translate_one(&self, text: &str) -> Result<String, TranslateError> {
            self.0.fetch_add(1, Ordering::SeqCst);
            Ok(format!("TR:{text}"))
        }
    }

    let mut tracker = ScrollTracker::new(1920, 1080, 2.5, 65, 1500, 15_000);
    let backend = Arc::new(CountingTranslator(AtomicUsize::new(0)));
    let cache = Arc::new(TranslationCache::new(256));
    let telemetry = Arc::new(TelemetryCounters::default());
    let cached = CachedTranslator::new(backend.clone(), cache, telemetry);

    assert_eq!(
        tracker.on_frame(100, MotionVector::ZERO, &[], false),
        ScanDecision::ScanFull
    );

    let initial_tr = cached
        .translate_batch_cached(&["Hello world".to_string()])
        .unwrap();
    assert_eq!(backend.0.load(Ordering::SeqCst), 1);
    let (h, _) = TranslationCache::hash_text("Hello world");
    let mut blk = mk_block(1, 100.0, 300.0, h);
    blk.source_text = "Hello world".to_string();
    blk.translated_text = initial_tr[0].clone();
    tracker.reconcile_scan_results(100, None, vec![blk]);

    let scroll = MotionVector {
        dx: 0.0,
        dy: -60.0,
        confidence: 0.9,
        source: MotionSource::GpuOpticalFlow,
    };
    assert_eq!(
        tracker.on_frame(116, scroll, &[], false),
        ScanDecision::Skip
    );
    assert_eq!(
        tracker.on_frame(132, scroll, &[], false),
        ScanDecision::Skip
    );
    // Slightly drifted estimate (180.0 instead of exact 182.0).
    assert!((tracker.blocks()[0].rect.y - 180.0).abs() < 1e-3);

    // Before settle_delay_ms (65ms): still Skip.
    assert_eq!(
        tracker.on_frame(170, MotionVector::ZERO, &[], false),
        ScanDecision::Skip
    );

    // After settle, only the newly exposed bottom edge is rescanned.
    match tracker.on_frame(205, MotionVector::ZERO, &[], false) {
        ScanDecision::ScanRoi(roi) => {
            assert!(roi.y <= 900.0 && roi.y >= 700.0 && roi.bottom() <= 1080.0);
        }
        other => panic!("expected settled edge strip, got {other:?}"),
    }

    // Re-snap resolves mid-screen block strictly from L1 cache (0 redundant NMT calls!)
    // and snaps its coordinate to exact `182.0` while preserving its block ID.
    let (resolved, misses) = cached.split_cached(&["Hello world".to_string()]);
    assert!(
        misses.is_empty(),
        "mid-screen block must hit L1 cache with zero NMT"
    );
    assert_eq!(backend.0.load(Ordering::SeqCst), 1);

    let mut snapped = mk_block(0, 100.0, 182.0, h);
    snapped.source_text = "Hello world".to_string();
    snapped.translated_text = resolved[0].clone().unwrap();
    tracker.reconcile_scan_results(205, None, vec![snapped]);
    assert_eq!(tracker.blocks().len(), 1);
    assert_eq!(tracker.blocks()[0].id, 1);
    assert!((tracker.blocks()[0].rect.y - 182.0).abs() < 1e-3);
}

#[test]
fn offscreen_blocks_are_hidden_but_retained_in_scrollback_ring() {
    let mut tracker = ScrollTracker::new(1920, 1080, 2.5, 90, 1500, 15_000);
    tracker.on_frame(10, MotionVector::ZERO, &[], false);
    tracker.reconcile_scan_results(10, None, vec![mk_block(1, 100.0, 20.0, 7)]);

    let big_up = MotionVector {
        dx: 0.0,
        dy: -100.0,
        confidence: 1.0,
        source: MotionSource::DwmMoveRect,
    };
    tracker.on_frame(26, big_up, &[], false);
    assert!(tracker.visible_blocks_snapshot().is_empty());
    assert_eq!(tracker.blocks().len(), 1);
}

#[test]
fn translated_blocks_do_not_expire_while_ocr_is_busy() {
    let mut tracker = ScrollTracker::new(1920, 1080, 2.5, 90, 1_500, 100);
    tracker.blocks.push(mk_block(1, 100.0, 200.0, 7));
    tracker.has_unverified_changes = true;

    assert_eq!(
        tracker.on_frame(1_000, MotionVector::ZERO, &[], true),
        ScanDecision::Skip
    );
    assert_eq!(tracker.blocks().len(), 1);

    tracker.set_subtitle_mode(true);
    tracker.blocks.push(mk_block(2, 100.0, 200.0, 8));
    assert_eq!(
        tracker.on_frame(2_000, MotionVector::ZERO, &[], true),
        ScanDecision::Skip
    );
    assert_eq!(tracker.blocks().len(), 1);
}

#[test]
fn visible_blocks_are_not_expired_before_clean_frame_verification() {
    let mut tracker = ScrollTracker::new(1920, 1080, 2.5, 90, 1_500, 100);
    tracker.blocks.push(mk_block(1, 100.0, 200.0, 7));
    tracker.last_scan_ms = 1;
    tracker.last_full_scan_ms = 1;
    tracker.has_unverified_changes = true;

    let _ = tracker.on_frame(1_000, MotionVector::ZERO, &[], false);
    assert_eq!(
        tracker.blocks().len(),
        1,
        "only a verified scan may reconcile or remove visible blocks"
    );
}

#[test]
fn mid_scroll_strip_upsert_preserves_existing_block_id_and_completed_fade() {
    let mut tracker = ScrollTracker::new(1920, 1080, 2.5, 90, 1_500, 100);
    let mut existing = mk_block(71, 320.0, 500.0, 71);
    existing.created_at_ms = 0;
    existing.last_seen_ms = 1_000;
    tracker.blocks.push(existing);

    let scroll = MotionVector {
        dx: 0.0,
        dy: -40.0,
        confidence: 0.95,
        source: MotionSource::GpuOpticalFlow,
    };
    let _ = tracker.on_frame_with_scroll_activity(1_010, scroll, &[], false, true);
    let old_y = tracker.blocks()[0].rect.y;
    let mut strip_block = mk_block(0, 320.0, 900.0, 72);
    strip_block.source_text = "newly exposed line".into();
    strip_block.translated_text = "yeni görünen satır".into();
    strip_block.created_at_ms = 1_020;

    tracker.append_scroll_strip_blocks(1_020, vec![strip_block]);
    assert_eq!(tracker.blocks().len(), 2);
    let preserved = tracker.blocks().iter().find(|b| b.id == 71).unwrap();
    assert_eq!(preserved.rect.y, old_y);
    assert_eq!(preserved.created_at_ms, 0);
    let fade = (0.65 + 0.35 * (1_020u64.saturating_sub(preserved.created_at_ms) as f32 / 80.0))
        .clamp(0.65, 1.0);
    assert_eq!(fade, 1.0);
}

#[test]
fn active_scroll_keeps_subpixel_deceleration_tail_without_deadband() {
    let mut tracker = ScrollTracker::new(1920, 1080, 2.5, 90, 1_500, 15_000);
    tracker.blocks.push(mk_block(1, 100.0, 500.0, 7));
    let deltas = [-5.0, -120.0, -0.4, 0.0];
    for (i, dy) in deltas.into_iter().enumerate() {
        let mv = if dy == 0.0 {
            MotionVector::ZERO
        } else {
            MotionVector {
                dx: 0.0,
                dy,
                confidence: 0.95,
                source: MotionSource::GpuOpticalFlow,
            }
        };
        let _ =
            tracker.on_frame_with_scroll_activity(100 + i as u64 * 16, mv, &[], false, true);
    }
    assert!((tracker.blocks()[0].rect.y - 374.6).abs() < 0.01);
}

#[test]
fn unchanged_clean_frame_preserves_blocks_and_disarms_forced_full_scan_loop() {
    let mut tracker = ScrollTracker::new(1920, 1080, 2.5, 100, 1200, 15_000);
    assert_eq!(
        tracker.on_frame(10, MotionVector::ZERO, &[], false),
        ScanDecision::ScanFull
    );
    tracker.reconcile_scan_results(20, None, vec![mk_block(1, 300.0, 200.0, 1)]);

    tracker.force_full_rescan();
    tracker.discard_pending_dirty_changes(100);

    assert_eq!(tracker.blocks().len(), 1);
    assert_eq!(
        tracker.on_frame(150, MotionVector::ZERO, &[], false),
        ScanDecision::Skip,
        "a clean unchanged frame must settle the tracker until a new real update"
    );
    assert_eq!(tracker.blocks().len(), 1);
}

#[test]
fn subtitle_mode_ignores_camera_motion_and_polls_subtitle_band_rapidly() {
    let mut tracker = ScrollTracker::new(1920, 1080, 2.5, 90, 2000, 15_000);
    tracker.set_subtitle_mode(true);

    let fast_camera_pan = MotionVector {
        dx: 48.0,
        dy: -36.0,
        confidence: 0.95,
        source: MotionSource::GpuOpticalFlow,
    };

    match tracker.on_frame(100, fast_camera_pan, &[], false) {
        ScanDecision::ScanRoi(roi) => {
            assert!(roi.y >= 700.0 && roi.bottom() <= 1080.0);
        }
        other => panic!("expected lower-band ScanRoi in subtitle mode, got {other:?}"),
    }

    tracker.reconcile_scan_results(100, None, vec![mk_block(1, 600.0, 920.0, 99)]);
    assert_eq!(
        tracker.on_frame(180, fast_camera_pan, &[], false),
        ScanDecision::Skip
    );
    assert!((tracker.blocks()[0].rect.x - 600.0).abs() < 1e-3);
    assert!((tracker.blocks()[0].rect.y - 920.0).abs() < 1e-3);

    assert!(matches!(
        tracker.on_frame(305, fast_camera_pan, &[], false),
        ScanDecision::ScanRoi(_)
    ));
}

#[test]
fn transitive_dirty_rect_merge_when_j_lt_idx_never_panics() {
    // Reproduces the exact 2-cluster transitive merge (`idx == 1, j == 0`) that previously
    // caused an out-of-bounds panic when `idx` was not updated after `existing.remove(0)`.
    let mut clusters = vec![
        RectF::new(100.0, 100.0, 40.0, 20.0),
        RectF::new(260.0, 100.0, 40.0, 20.0),
    ];
    // Incoming bridge touches cluster 1 first (if reordered) or expands cluster 1 leftwards
    // to overlap cluster 0's merge halo.
    let bridge = [
        RectF::new(200.0, 100.0, 40.0, 20.0),
        RectF::new(150.0, 100.0, 40.0, 20.0),
    ];
    // Force `merged_idx = Some(1)` then transitive merge with `j = 0`:
    let mut clusters2 = vec![
        RectF::new(100.0, 100.0, 20.0, 20.0),
        RectF::new(200.0, 100.0, 20.0, 20.0),
    ];
    // Bridge lies at x=165..220: doesn't touch [100..120] (gap=45 <= 48? wait use gap=50)
    // Use merge_gap_px = 30.0: cluster 0 [100..120], cluster 1 [200..220].
    // Rect [135..205] has expanded [105..235] which touches cluster 0 first; instead put
    // cluster 0 at [100..120], cluster 1 at [180..200], incoming at [165..175]:
    // expanded [135..205] misses cluster 0 ([100..120], gap 15? no 135>120!) and hits cluster 1!
    // Cluster 1 becomes [165..200], wait expanded [135..230] still misses 120.
    // Incoming [140..175] with merge_gap_px=25: expanded [115..200] -> hits cluster 0 first.
    // Make incoming [160..175] with gap=20: expanded [140..195] misses cluster 0 [100..120],
    // hits cluster 1 [180..200] -> cluster 1 = [160..200]; then add [125..150] which hits
    // cluster 0 or make cluster 0 [100..145], cluster 1 [220..240], gap=30:
    // incoming [176..210]: expanded [146..240] -> misses cluster 0 (146 > 145!), hits cluster 1!
    // Cluster 1 grows to [176..240], probe [146..270] misses 145; wait if cluster 0 is [100..145]
    // and incoming is [175.5..210] with gap=30 -> expanded [145.5..240] misses 145, cluster 1 = [175.5..240].
    // Exact trigger: 3 clusters [0..20], [100..120], [200..220] with gap=30:
    // Step 1: incoming [151..180] (exp [121..210]) misses C1 (121>120), hits C2 -> C2=[151..220].
    // Actually even simpler: cluster 0 [100..120], cluster 1 [160..180], incoming [145..165] with gap=20:
    // expanded [125..185] misses C0 (125>120), hits C1 -> C1 becomes [145..180].
    // Still need probe of C1 to hit C0: C1=[145..180], probe=[125..200] misses 120.
    // Because `probe = existing[idx].expanded(g)` vs `r.expanded(g)`: `r` only makes C1 reach C0
    // if C1 ALREADY extended toward C0? No! If C0 is ABOVE and C1 is RIGHT, `r` spans Y to C1
    // and X to C0? YES! 2D rectangle!
    // C0 = (0, 0, 20, 20), C1 = (60, 60, 20, 20), gap = 20:
    // r = (0, 50, 50, 20): r.expanded(20) = (-20, 30, 90, 60) -> misses C0 (y: 30 > 20!),
    // hits C1 (x: 70 >= 60, y: 90 >= 60)! C1 = C1.union(r) = (0, 50, 80, 30)...
    // To hit C0 after union: C0 = (80, 0, 20, 20), C1 = (0, 60, 20, 20), r = (0, 0, 70, 50)? No.
    // C0 = (80, 0, 20, 20), C1 = (60, 50, 30, 20), r = (10, 25, 50, 35) with gap=15:
    // r.expanded(15) = (-5, 10, 80, 65) -> right=75 < 80 (misses C0!), hits C1 (x:75>=60, y:75>=50)!
    // C1.union(r) = (10, 25, 80, 45) -> right=90, top=25!
    // Now probe = C1.expanded(15) = (-5, 10, 110, 75) -> x:[-5..105], y:[10..85] HITS C0 (80..100, 0..20)!!
    let mut c2d = vec![
        RectF::new(80.0, 0.0, 20.0, 20.0),
        RectF::new(60.0, 50.0, 30.0, 20.0),
    ];
    cluster_dirty_rects(&mut c2d, &[RectF::new(10.0, 25.0, 50.0, 35.0)], 15.0, 12);
    assert_eq!(
        c2d.len(),
        1,
        "2D transitive merge must collapse cleanly into 1 cluster"
    );

    cluster_dirty_rects(&mut clusters, &bridge, 48.0, 12);
    cluster_dirty_rects(&mut clusters2, &bridge, 48.0, 12);
    assert_eq!(clusters.len(), 1);
    assert_eq!(clusters2.len(), 1);
}

#[test]
fn dirty_rect_spatial_clustering_prevents_full_screen_explosion() {
    let mut tracker = ScrollTracker::new(1920, 1080, 2.5, 35, 800, 15_000);
    assert_eq!(
        tracker.on_frame(10, MotionVector::ZERO, &[], false),
        ScanDecision::ScanFull
    );

    // Two distant small rects: caret near top-left + taskbar clock at bottom-right.
    let dirty = [
        RectF::new(120.0, 100.0, 40.0, 24.0),
        RectF::new(1820.0, 1040.0, 80.0, 32.0),
    ];
    match tracker.on_frame(240, MotionVector::ZERO, &dirty, false) {
        ScanDecision::ScanRoi(roi) => {
            assert!(
                roi.area() < 1920.0 * 1080.0 * 0.10,
                "distant dirty rects must NOT merge into full-screen union, got {roi:?}"
            );
        }
        other => panic!("expected localized ScanRoi, got {other:?}"),
    }
}

#[test]
fn static_idle_screen_performs_zero_redundant_scans() {
    let mut tracker = ScrollTracker::new(1920, 1080, 2.5, 35, 800, 15_000);
    assert_eq!(
        tracker.on_frame(10, MotionVector::ZERO, &[], false),
        ScanDecision::ScanFull
    );
    tracker.reconcile_scan_results(10, None, vec![mk_block(1, 200.0, 300.0, 11)]);

    // Simulate 10 seconds of completely static screen reading -> zero OCR scans!
    for step in 1..=100 {
        let t = 10 + step * 100;
        assert_eq!(
            tracker.on_frame(t, MotionVector::ZERO, &[], false),
            ScanDecision::Skip,
            "static screen must not re-OCR at t={t}ms"
        );
    }
    assert_eq!(tracker.blocks().len(), 1);
}

#[test]
fn static_ocr_micro_jitter_is_frozen_without_shifting_or_resizing() {
    let mut tracker = ScrollTracker::new(1920, 1080, 2.5, 65, 1500, 15_000);
    assert_eq!(
        tracker.on_frame(10, MotionVector::ZERO, &[], false),
        ScanDecision::ScanFull
    );
    let mut base = mk_block(1, 300.0, 240.0, 42);
    base.rect = RectF::new(300.0, 240.0, 520.0, 84.0);
    base.avg_line_height = 19.0;
    base.max_expand_w = 560.0;
    base.max_expand_h = 110.0;
    tracker.reconcile_scan_results(10, None, vec![base.clone()]);

    // Simulate a static/dirty re-scan returning ±3 px position jitter and ±4 px size jitter.
    let mut jittered = base.clone();
    jittered.id = 0;
    jittered.rect = RectF::new(303.0, 237.5, 525.0, 87.5);
    jittered.avg_line_height = 20.5;
    jittered.max_expand_w = 566.0;
    jittered.max_expand_h = 114.0;
    tracker.reconcile_scan_results(300, None, vec![jittered]);

    assert_eq!(tracker.blocks().len(), 1);
    let locked = &tracker.blocks()[0];
    assert_eq!(locked.id, 1);
    assert!(
        (locked.rect.x - 300.0).abs() < 1e-4,
        "x must remain locked, got {}",
        locked.rect.x
    );
    assert!(
        (locked.rect.y - 240.0).abs() < 1e-4,
        "y must remain locked, got {}",
        locked.rect.y
    );
    assert!(
        (locked.rect.width - 520.0).abs() < 1e-4,
        "width must remain locked"
    );
    assert!(
        (locked.rect.height - 84.0).abs() < 1e-4,
        "height must remain locked"
    );
    assert!(
        (locked.avg_line_height - 19.0).abs() < 1e-4,
        "avg_line_height must remain locked"
    );
    assert!((locked.max_expand_w - 560.0).abs() < 1e-4);
    assert!((locked.max_expand_h - 110.0).abs() < 1e-4);
}

#[test]
fn dirty_roi_expands_to_enclose_intersected_multiline_block() {
    let mut tracker = ScrollTracker::new(1920, 1080, 2.5, 35, 1500, 15_000);
    assert_eq!(
        tracker.on_frame(10, MotionVector::ZERO, &[], false),
        ScanDecision::ScanFull
    );
    let mut para = mk_block(1, 200.0, 300.0, 77);
    para.rect = RectF::new(200.0, 300.0, 600.0, 140.0);
    tracker.reconcile_scan_results(10, None, vec![para]);

    // Small hover/repaint dirty rect hits only the top-left corner of the 4-line paragraph.
    let small_dirty = [RectF::new(210.0, 305.0, 80.0, 24.0)];
    match tracker.on_frame(240, MotionVector::ZERO, &small_dirty, false) {
        ScanDecision::ScanRoi(roi) => {
            assert!(
                roi.x <= 200.0
                    && roi.y <= 300.0
                    && roi.right() >= 800.0
                    && roi.bottom() >= 440.0,
                "dirty ROI must enclose the entire intersected paragraph instead of slicing it, got {roi:?}"
            );
        }
        other => panic!("expected enclosing ScanRoi, got {other:?}"),
    }
}

#[test]
fn sub_threshold_smooth_scroll_tail_triggers_post_scroll_resnap() {
    let mut tracker = ScrollTracker::new(1920, 1080, 3.5, 90, 2000, 15_000);
    assert_eq!(
        tracker.on_frame(10, MotionVector::ZERO, &[], false),
        ScanDecision::ScanFull
    );
    tracker.reconcile_scan_results(10, None, vec![mk_block(1, 200.0, 300.0, 99)]);

    // Three tiny -1.0px smooth-scroll micro-steps (each below velocity_threshold_px = 3.5).
    let micro = MotionVector {
        dx: 0.0,
        dy: -1.0,
        confidence: 1.0,
        source: MotionSource::GpuOpticalFlow,
    };
    assert_eq!(tracker.on_frame(30, micro, &[], false), ScanDecision::Skip);
    assert_eq!(tracker.on_frame(46, micro, &[], false), ScanDecision::Skip);
    assert_eq!(tracker.on_frame(62, micro, &[], false), ScanDecision::Skip);
    assert!(tracker.has_pending_rescan());

    // Still settling at +50ms -> Skip.
    assert_eq!(
        tracker.on_frame(112, MotionVector::ZERO, &[], false),
        ScanDecision::Skip
    );
    // After settle_delay_ms (90ms), only the newly exposed edge is scanned.
    assert!(matches!(
        tracker.on_frame(160, MotionVector::ZERO, &[], false),
        ScanDecision::ScanRoi(_)
    ));
}

#[test]
fn strict_zombie_eviction_and_duplicate_block_suppression() {
    let mut tracker = ScrollTracker::new(1920, 1080, 2.5, 90, 2000, 15_000);
    let b1 = mk_block(1, 200.0, 200.0, 11);
    let b2 = mk_block(2, 200.0, 400.0, 22);
    tracker.reconcile_scan_results(10, None, vec![b1, b2]);
    assert_eq!(tracker.blocks().len(), 2);

    // Full viewport scan where old block #2 is gone -> immediately evicted (zero zombie!).
    let b1_updated = mk_block(0, 200.0, 200.0, 11);
    // Overlapping duplicate (`IoU > 0.35`) + drifted same-text duplicate must collapse to 1.
    let b1_overlap_dup = mk_block(0, 210.0, 205.0, 11);
    let b1_drifted_dup = mk_block(0, 200.0, 260.0, 11);
    tracker.reconcile_scan_results(200, None, vec![b1_updated, b1_overlap_dup, b1_drifted_dup]);
    assert_eq!(
        tracker.blocks().len(),
        1,
        "gone blocks must evict immediately and duplicates must collapse to 1"
    );
    assert_eq!(tracker.blocks()[0].source_hash, 11);
}

#[test]
fn high_refresh_200hz_smooth_scroll_engages_velocity_gate_and_suppresses_post_scan_churn() {
    let mut tracker = ScrollTracker::new(1920, 1080, 2.5, 105, 1200, 15_000);
    assert_eq!(
        tracker.on_frame(10, MotionVector::ZERO, &[], false),
        ScanDecision::ScanFull
    );
    let mut initial = mk_block(1, 200.0, 300.0, 77);
    initial.rect = RectF::new(200.0, 300.0, 240.0, 20.0);
    initial.bg_color = RgbaColor::new(0.95, 0.95, 0.95, 1.0);
    tracker.reconcile_scan_results_with_comp(20, None, vec![initial], 0.0);

    // 200 Hz (5ms cadence) smooth scroll at -1.2 px/frame (= 240 px/s) must engage velocity gate!
    let step = MotionVector {
        dx: 0.0,
        dy: -1.2,
        confidence: 0.95,
        source: MotionSource::GpuOpticalFlow,
    };
    let scrollbar_dirty = [RectF::new(1900.0, 200.0, 16.0, 240.0)];
    assert_eq!(
        tracker.on_frame(100, step, &scrollbar_dirty, false),
        ScanDecision::Skip
    );
    assert_eq!(
        tracker.on_frame(105, step, &scrollbar_dirty, false),
        ScanDecision::Skip
    );
    assert!(
        tracker.is_scrolling(),
        "200 Hz -1.2px/5ms scroll (240 px/s) must engage velocity gate"
    );
    assert_eq!(
        tracker.on_frame(110, step, &scrollbar_dirty, false),
        ScanDecision::Skip
    );

    // After settle_delay_ms (105ms), fires one newly exposed edge-strip scan.
    assert!(matches!(
        tracker.on_frame(220, MotionVector::ZERO, &[], false),
        ScanDecision::ScanRoi(_)
    ));

    // While OCR is busy, a minor -3.0px smooth-scroll tail + scrollbar fade dirty rect arrive.
    let tail = MotionVector {
        dx: 0.0,
        dy: -3.0,
        confidence: 0.95,
        source: MotionSource::GpuOpticalFlow,
    };
    assert_eq!(
        tracker.on_frame(240, tail, &scrollbar_dirty, true),
        ScanDecision::Skip
    );

    // Scan completes at t=310ms with comp_shift_l1=3.0 already applied and drifted single-line snap
    // (IoU=0.0, cy_diff=28px): must preserve block ID, refresh stale bg_color (jumped > 12px)
    // so brown-desert -> white-bubble re-samples cleanly, AND suppress redundant re-scans!
    let mut snapped = mk_block(0, 200.0, 265.0, 77);
    snapped.rect = RectF::new(200.0, 265.0, 240.0, 20.0);
    tracker.reconcile_scan_results_with_comp(310, None, vec![snapped], 3.0);

    assert_eq!(tracker.blocks().len(), 1);
    assert_eq!(
        tracker.blocks()[0].id,
        1,
        "post-scroll snap must preserve block ID"
    );
    assert_eq!(
        tracker.blocks()[0].bg_color,
        RgbaColor::DARK_BG,
        "post-scroll snap > 12px must invalidate stale bg_color for fresh GPU sampling"
    );
    assert!(
        !tracker.has_pending_rescan(),
        "minor compensated tail must not queue a 2nd ScanFull"
    );

    // Immediately after scan completes (t=315..450ms), zero redundant ScanFull or ScanRoi!
    assert_eq!(
        tracker.on_frame(350, MotionVector::ZERO, &scrollbar_dirty, false),
        ScanDecision::Skip
    );
    assert_eq!(
        tracker.on_frame(450, MotionVector::ZERO, &[], false),
        ScanDecision::Skip
    );
}

#[test]
fn sustained_steady_slow_downward_scroll_engages_scrolling_lock() {
    let mut tracker = ScrollTracker::new(1920, 1080, 2.5, 105, 1200, 15_000);
    assert_eq!(
        tracker.on_frame(10, MotionVector::ZERO, &[], false),
        ScanDecision::ScanFull
    );
    tracker.reconcile_scan_results_with_comp(
        20,
        None,
        vec![mk_block(1, 300.0, 500.0, 55)],
        0.0,
    );

    // Steady slow downward scroll at -0.55 px / 5ms (= 110 px/s, below 0.75px single-frame gate).
    let slow_step = MotionVector {
        dx: 0.0,
        dy: -0.55,
        confidence: 0.95,
        source: MotionSource::GpuOpticalFlow,
    };
    for i in 0..14u64 {
        assert_eq!(
            tracker.on_frame(100 + i * 5, slow_step, &[], false),
            ScanDecision::Skip
        );
    }
    assert!(
        tracker.is_scrolling(),
        "sustained steady slow downward scroll (>= 6px cumulative) must lock is_scrolling=true"
    );

    // Continuing scroll must scan newly exposed edge strips before the user stops scrolling.
    let cruise_step = MotionVector {
        dx: 0.0,
        dy: -1.5, // 300 px/s @ 200 Hz
        confidence: 0.95,
        source: MotionSource::GpuOpticalFlow,
    };
    let mut strip_scans = 0usize;
    for i in 0..200u64 {
        let t = 175 + i * 5;
        if let ScanDecision::ScanRoi(roi) = tracker.on_frame(t, cruise_step, &[], false) {
            strip_scans += 1;
            assert!(roi.height <= 320.0);
            assert!(
                tracker.is_scrolling(),
                "edge-strip scans must keep is_scrolling=true during active scrolling"
            );
        }
    }
    assert!(
        strip_scans >= 1,
        "continuous scroll must translate newly exposed text before motion stops"
    );
}

#[test]
fn ultrawide_windowed_page_flip_during_ocr_busy_retains_dirty_and_fires_immediately() {
    // 21:9 Ultrawide monitor (3440x1440) with a narrow 900x1000 manga/PDF reader window
    // (~18% of monitor area). Must NOT rely on full-monitor percentages!
    let mut tracker = ScrollTracker::new(3440, 1440, 2.5, 105, 1200, 15_000);
    tracker.set_client_viewport_area(900.0 * 1000.0);

    assert_eq!(
        tracker.on_frame(10, MotionVector::ZERO, &[], false),
        ScanDecision::ScanFull
    );
    tracker.reconcile_scan_results_with_comp(
        20,
        None,
        vec![
            mk_block(1, 1300.0, 220.0, 101),
            mk_block(2, 1320.0, 520.0, 102),
            mk_block(3, 1350.0, 760.0, 103),
        ],
        0.0,
    );

    // User left-clicks to turn page while a previous OCR scan is still in flight (`ocr_busy=true`).
    // The dirty rect covers 600x800 (~9.7% of 3440x1440 monitor, but 53% of reader window &
    // 3/3 = 100% of existing blocks!). Must be retained as `pending_dirty_rescan`.
    let page_dirty = [RectF::new(1250.0, 150.0, 600.0, 800.0)];
    assert_eq!(
        tracker.on_frame(40, MotionVector::ZERO, &page_dirty, true),
        ScanDecision::Skip
    );

    // As soon as `ocr_busy` clears 10ms later, `pending_dirty_rescan` must fire IMMEDIATELY
    // with zero 180ms hover debounce!
    assert_eq!(
        tracker.on_frame(50, MotionVector::ZERO, &[], false),
        ScanDecision::ScanFull
    );
}

#[test]
fn post_scroll_full_resnap_triggers_at_500px_or_flow_uncertainty() {
    let mut tracker = ScrollTracker::new(1920, 1080, 2.5, 50, 1500, 15_000);
    let _ = tracker.on_frame(10, MotionVector::ZERO, &[], false);
    tracker.reconcile_scan_results(10, None, vec![mk_block(1, 200.0, 300.0, 1)]);

    // Small clean scroll (~100px) must keep fast edge-strip ScanRoi (Regression Guard #2).
    let small_scroll = MotionVector {
        dx: 0.0,
        dy: -100.0,
        confidence: 0.95,
        source: MotionSource::GpuOpticalFlow,
    };
    let _ = tracker.on_frame(26, small_scroll, &[], false);
    assert!(matches!(
        tracker.on_frame(90, MotionVector::ZERO, &[], false),
        ScanDecision::ScanRoi(_)
    ));

    // Uncertainty flag forces ScanFull even after a short scroll.
    let _ = tracker.on_frame(110, small_scroll, &[], false);
    tracker.note_flow_uncertainty();
    assert_eq!(
        tracker.on_frame(180, MotionVector::ZERO, &[], false),
        ScanDecision::ScanFull
    );
}

#[test]
fn slide_transition_waits_two_stable_frames_before_scanning() {
    let mut tracker = ScrollTracker::new(1920, 1080, 2.5, 50, 1500, 15_000);
    tracker.blocks.push(mk_block(1, 200.0, 300.0, 1));
    tracker.trigger_slide_transition(100);
    assert!(tracker.blocks().is_empty());
    // Still moving -> stay Skip and reset counter.
    assert_eq!(
        tracker.on_frame(116, MotionVector::ZERO, &[RectF::new(0.0, 0.0, 400.0, 400.0)], false),
        ScanDecision::Skip
    );
    // First quiet frame -> Skip.
    assert_eq!(
        tracker.on_frame(132, MotionVector::ZERO, &[], false),
        ScanDecision::Skip
    );
    // Second consecutive quiet frame -> ScanFull.
    assert_eq!(
        tracker.on_frame(148, MotionVector::ZERO, &[], false),
        ScanDecision::ScanFull
    );
}

#[test]
fn translate_by_keeps_bubble_bounds_in_sync_and_strip_append_dedups_fragments() {
    let mut tracker = ScrollTracker::new(1920, 1080, 2.5, 50, 1500, 15_000);
    let mut frag = mk_block(1, 200.0, 500.0, 101);
    frag.rect = RectF::new(200.0, 500.0, 55.0, 24.0);
    frag.source_text = "HE'S".into();
    frag.translated_text = "o zaman".into();
    frag.bubble_bounds = Some(RectF::new(180.0, 480.0, 160.0, 140.0));
    tracker.reconcile_scan_results(10, None, vec![frag]);

    // Scroll shifts BOTH `rect` and `bubble_bounds` atomically by exact `(dx, dy)`.
    let scroll = MotionVector {
        dx: -12.0,
        dy: -85.0,
        confidence: 0.96,
        source: MotionSource::GpuOpticalFlow,
    };
    let _ = tracker.on_frame(26, scroll, &[], false);
    assert!((tracker.blocks()[0].rect.x - 188.0).abs() < 1e-3);
    assert!((tracker.blocks()[0].rect.y - 415.0).abs() < 1e-3);
    let bb = tracker.blocks()[0].bubble_bounds.expect("bubble_bounds retained");
    assert!((bb.x - 168.0).abs() < 1e-3);
    assert!((bb.y - 395.0).abs() < 1e-3);

    // Full bubble arriving on strip replaces the overlapping `"HE'S"` fragment with zero stacking.
    let mut full = mk_block(0, 184.0, 412.0, 202);
    full.scan_id = 2;
    full.rect = RectF::new(184.0, 412.0, 130.0, 96.0);
    full.source_text = "HE'S A LITTLE ON THE OVER-PROTECTIVE SIDE.".into();
    full.translated_text = "O biraz aşırı koruyucu tarafta.".into();
    full.bubble_bounds = Some(RectF::new(168.0, 395.0, 160.0, 140.0));
    tracker.append_scroll_strip_blocks(40, vec![full]);
    assert_eq!(tracker.blocks().len(), 1, "overlapping fragment must be deduplicated");
    assert_eq!(
        tracker.blocks()[0].translated_text,
        "O biraz aşırı koruyucu tarafta."
    );

    // A later clipped fragment overlapping the complete bubble must NOT overwrite or stack on it.
    let mut late_frag = mk_block(0, 186.0, 414.0, 303);
    late_frag.scan_id = 3;
    late_frag.rect = RectF::new(186.0, 414.0, 48.0, 22.0);
    late_frag.source_text = "HE'S".into();
    late_frag.translated_text = "o zaman".into();
    tracker.append_scroll_strip_blocks(56, vec![late_frag]);
    assert_eq!(tracker.blocks().len(), 1);
    assert_eq!(
        tracker.blocks()[0].translated_text,
        "O biraz aşırı koruyucu tarafta."
    );
}

#[test]
fn unscanned_gaps_force_post_scroll_scan_full_and_apply_sampled_colors_updates_stale_color() {
    let mut tracker = ScrollTracker::new(1920, 1080, 2.5, 50, 1500, 15_000);
    let _ = tracker.on_frame(10, MotionVector::ZERO, &[], false);
    let mut blk = mk_block(1, 200.0, 300.0, 11);
    blk.bg_color = RgbaColor::new(0.08, 0.08, 0.08, 1.0); // stale wrong black box
    tracker.reconcile_scan_results(10, None, vec![blk]);

    // Scrolling while `ocr_busy == true` flags `viewport_has_unscanned_gaps`.
    let mv = MotionVector {
        dx: 0.0,
        dy: -120.0,
        confidence: 0.95,
        source: MotionSource::GpuOpticalFlow,
    };
    let _ = tracker.on_frame(26, mv, &[], true);
    assert!(tracker.has_unscanned_gaps());

    // `discard_pending_dirty_changes` must NOT erase the gap flag.
    tracker.discard_pending_dirty_changes(40);
    assert!(tracker.has_unscanned_gaps());

    // Post-scroll settle must force `ScanFull` even though scroll < 500 px.
    let _ = tracker.on_frame(56, mv, &[], true);
    assert_eq!(
        tracker.on_frame(140, MotionVector::ZERO, &[], false),
        ScanDecision::ScanFull
    );
    // Only a completed `ScanFull` clears `viewport_has_unscanned_gaps`.
    tracker.reconcile_scan_results(150, None, vec![mk_block(1, 200.0, 180.0, 11)]);
    assert!(!tracker.has_unscanned_gaps());

    // `apply_sampled_colors` must update an already-colored wrong dark box to fresh white.
    let white = RgbaColor::new(0.97, 0.97, 0.97, 1.0);
    tracker.blocks[0].bg_color = RgbaColor::new(0.08, 0.08, 0.08, 1.0);
    tracker.apply_sampled_colors(&[(white, RgbaColor::DARK_TEXT)], 1.0);
    assert!(
        tracker.blocks[0].bg_color.luminance() > 0.85,
        "rescan color update must replace stale dark bg: {:?}",
        tracker.blocks[0].bg_color
    );
}

#[test]
fn post_scroll_resnap_updates_doc_y_index_and_slide_settle_ignores_caret_noise() {
    let mut tracker = ScrollTracker::new(1920, 1080, 2.5, 50, 1500, 15_000);
    tracker.set_viewport_rect(Some(RectF::new(100.0, 96.0, 1400.0, 920.0)));
    let _ = tracker.on_frame(10, MotionVector::ZERO, &[], false);
    tracker.reconcile_scan_results_full(10, None, true, vec![mk_block(1, 200.0, 300.0, 77)], 0.0);

    // Scroll slightly, then re-snap block 1 to exact y=245.0.
    let mv = MotionVector {
        dx: 0.0,
        dy: -50.0,
        confidence: 0.95,
        source: MotionSource::GpuOpticalFlow,
    };
    let _ = tracker.on_frame(26, mv, &[], false);
    tracker.reconcile_scan_results_full(
        100,
        Some(RectF::new(100.0, 96.0, 1400.0, 920.0)),
        true,
        vec![mk_block(1, 200.0, 245.0, 77)],
        0.0,
    );
    assert!(!tracker.has_unscanned_gaps());

    // Subsequent 10px scroll must shift from snapped 245.0 -> 235.0, NOT old drifted 250.0!
    let small_mv = MotionVector {
        dx: 0.0,
        dy: -10.0,
        confidence: 0.95,
        source: MotionSource::GpuOpticalFlow,
    };
    let _ = tracker.on_frame(116, small_mv, &[], false);
    assert!(
        (tracker.blocks()[0].rect.y - 235.0).abs() < 1e-2,
        "doc_y index must reflect post-scroll snap, got y={}",
        tracker.blocks()[0].rect.y
    );

    // Slide settle must ignore tiny 2x16 blinking cursor dirties and finish in 2 frames.
    tracker.trigger_slide_transition(200);
    assert!(tracker.is_in_slide_settle());
    let caret = [RectF::new(300.0, 300.0, 2.0, 16.0)];
    assert_eq!(
        tracker.on_frame(216, MotionVector::ZERO, &caret, false),
        ScanDecision::Skip
    );
    assert_eq!(
        tracker.on_frame(232, MotionVector::ZERO, &caret, false),
        ScanDecision::ScanFull
    );
    assert!(!tracker.is_in_slide_settle());
}

#[test]
fn full_scan_with_scroll_tail_or_clipped_frontier_preserves_unscanned_gaps() {
    let mut tracker = ScrollTracker::new(1920, 1080, 2.5, 65, 1200, 15_000);
    let _ = tracker.on_frame(10, MotionVector::ZERO, &[], false);

    // Case 1: Significant scroll happened while `ScanFull` was in flight (`comp_shift_l1 = 140`).
    // Reconciling must NOT clear `viewport_has_unscanned_gaps`, and once scroll settles,
    // the tracker must trigger a full follow-up scan to cover the newly exposed half-page!
    tracker.reconcile_scan_results_full(
        120,
        None,
        true,
        vec![mk_block(1, 200.0, 120.0, 11)],
        140.0,
    );
    assert!(tracker.has_unscanned_gaps());
    assert_eq!(
        tracker.on_frame(220, MotionVector::ZERO, &[], false),
        ScanDecision::ScanFull
    );

    // Case 2: Edge-clipped bottom bubble was deferred right before `reconcile_scan_results_full`.
    tracker.note_clipped_scroll_block(RectF::new(200.0, 1065.0, 240.0, 24.0), -12.0);
    tracker.reconcile_scan_results_full(
        300,
        None,
        true,
        vec![mk_block(2, 200.0, 200.0, 22)],
        12.0,
    );
    assert!(tracker.has_unscanned_gaps());
    assert_eq!(
        tracker.on_frame(400, MotionVector::ZERO, &[], false),
        ScanDecision::ScanFull
    );
}
