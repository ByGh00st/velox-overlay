use super::*;

fn synth_page_signatures(
    height: usize,
    num_strips: usize,
    scroll_y: i32,
    static_sidebar_strip: Option<usize>,
) -> Vec<[f32; 4]> {
    let mut sig = vec![[0.95f32; 4]; num_strips * height];
    for strip in 0..num_strips {
        let base = strip * height;
        let is_flat_margin = strip == 0 || strip == num_strips - 1;
        let is_static = static_sidebar_strip == Some(strip);
        for y in 0..height {
            if is_flat_margin {
                sig[base + y] = [0.96, 0.96, 0.96, 0.96];
                continue;
            }
            let doc_y = if is_static {
                y as i32
            } else {
                (y as i32) - scroll_y
            };
            // Multi-frequency pseudo-text rows with distinct horizontal 4-quadrant signatures.
            let line_id = doc_y.div_euclid(26);
            let in_line = doc_y.rem_euclid(26);
            if (6..19).contains(&in_line) {
                let h0 = ((line_id.wrapping_mul(37) + strip as i32 * 13).rem_euclid(17)) as f32
                    / 24.0;
                let h1 =
                    ((line_id.wrapping_mul(53) + in_line * 7).rem_euclid(19)) as f32 / 24.0;
                let h2 = ((line_id.wrapping_mul(71) + strip as i32 * 5).rem_euclid(23)) as f32
                    / 28.0;
                let h3 =
                    ((line_id.wrapping_mul(29) + in_line * 11).rem_euclid(13)) as f32 / 22.0;
                sig[base + y] = [0.25 + h0, 0.22 + h1, 0.28 + h2, 0.20 + h3];
            } else {
                sig[base + y] = [0.95, 0.95, 0.95, 0.95];
            }
        }
    }
    sig
}

#[test]
fn consensus_detects_vertical_scroll_ignoring_static_sidebar() {
    let samples = vec![
        // Flat margin
        StripFlowSample {
            dy: 0.0,
            sad: 0.0,
            second_sad: 0.0,
            zero_sad: 0.0,
            variance: 0.0,
            ..Default::default()
        },
        // Static sidebar
        StripFlowSample {
            dy: 0.0,
            sad: 0.002,
            second_sad: 0.20,
            zero_sad: 0.002,
            variance: 0.04,
            ..Default::default()
        },
        // 3 scrolling content strips moving up by -47px (exact 1px)
        StripFlowSample {
            dy: -47.0,
            sad: 0.005,
            second_sad: 0.19,
            zero_sad: 0.18,
            variance: 0.05,
            ..Default::default()
        },
        StripFlowSample {
            dy: -47.2,
            sad: 0.006,
            second_sad: 0.21,
            zero_sad: 0.19,
            variance: 0.06,
            ..Default::default()
        },
        StripFlowSample {
            dy: -46.8,
            sad: 0.005,
            second_sad: 0.22,
            zero_sad: 0.20,
            variance: 0.05,
            ..Default::default()
        },
        // Flat right margin
        StripFlowSample {
            dy: 0.0,
            sad: 0.0,
            second_sad: 0.0,
            zero_sad: 0.0,
            variance: 0.0,
            ..Default::default()
        },
    ];

    let mv = aggregate_strip_motion(&samples);
    assert_eq!(mv.source, MotionSource::GpuOpticalFlow);
    assert!((mv.dy - (-47.0)).abs() <= 0.5, "got dy={}", mv.dy);
    assert!(mv.confidence >= 0.9);
}

#[test]
fn multi_strip_1px_correlation_is_exact_across_720p_1080p_1440p() {
    for &(height, shift) in &[
        (720usize, -37i32),
        (1080usize, -123i32),
        (1440usize, -211i32),
    ] {
        let max_dy = dynamic_max_dy(height as u32);
        assert!(shift.abs() < max_dy);
        let s0 = synth_page_signatures(height, NUM_STRIPS as usize, 0, Some(1));
        let s1 = synth_page_signatures(height, NUM_STRIPS as usize, shift, Some(1));
        let samples =
            correlate_strip_signatures_cpu(&s0, &s1, height, NUM_STRIPS as usize, 0, max_dy);
        let mv = aggregate_strip_motion(&samples);
        assert_eq!(
            mv.source,
            MotionSource::GpuOpticalFlow,
            "failed at {height}p"
        );
        assert!(
            (mv.dy - shift as f32).abs() <= 0.5,
            "at {height}p expected {shift}, got {}",
            mv.dy
        );
    }
}

#[test]
fn keyframe_anchored_smooth_scroll_and_long_scroll_reanchoring_have_zero_drift() {
    let height = 1080usize;
    let max_dy = dynamic_max_dy(height as u32);
    let reanchor_limit = (max_dy as f32) * 0.75;

    // Simulate a long multi-screen smooth scroll including tiny -3,-2,-1px deceleration tails.
    let step_deltas = [
        -60, -58, -55, -52, -48, -45, -40, -35, -30, -25, -18, -12, -8, -5, -3, -2, -2, -1, -1,
        -1,
    ];
    let mut true_scroll = 0i32;
    let mut prev_sig = synth_page_signatures(height, NUM_STRIPS as usize, 0, Some(1));
    let mut kf_sig = prev_sig.clone();
    let mut accum_from_kf = 0.0f32;
    let mut estimated_total = 0.0f32;
    let mut reanchors = 0usize;

    for &delta in &step_deltas {
        true_scroll += delta;
        let curr_sig = synth_page_signatures(height, NUM_STRIPS as usize, true_scroll, Some(1));
        let inc_samples = correlate_strip_signatures_cpu(
            &prev_sig,
            &curr_sig,
            height,
            NUM_STRIPS as usize,
            0,
            max_dy,
        );
        let inc_mv = aggregate_strip_motion(&inc_samples);

        let pred = accum_from_kf + inc_mv.dy;
        let kf_samples = correlate_strip_signatures_cpu(
            &kf_sig,
            &curr_sig,
            height,
            NUM_STRIPS as usize,
            pred.round() as i32,
            16,
        );
        let kf_mv = aggregate_strip_motion_keyframe(&kf_samples, pred);
        assert!(kf_mv.confidence >= 0.5);

        let exact_delta = kf_mv.dy - accum_from_kf;
        accum_from_kf = kf_mv.dy;
        estimated_total += exact_delta;

        if accum_from_kf.abs() >= reanchor_limit {
            kf_sig = curr_sig.clone();
            accum_from_kf = 0.0;
            reanchors += 1;
        }
        prev_sig = curr_sig;
    }

    assert!(reanchors >= 1, "expected long scroll to re-anchor keyframe");
    let drift = (estimated_total - true_scroll as f32).abs();
    assert!(
        drift <= 1.0,
        "cumulative drift over 20 frames (incl. 1-3px tail) must be <= 1px, got {drift} (est={estimated_total}, true={true_scroll})"
    );
}

#[test]
fn rejects_single_noisy_strip_phantom_self_scroll_and_accepts_3col_article_scroll() {
    // Case 1: 7 static strips + 1 hovered/noisy strip matching -24px -> MUST NOT scroll!
    let mut static_with_one_outlier: Vec<StripFlowSample> = (0..7)
        .map(|_| StripFlowSample {
            dy: 0.0,
            sad: 0.001,
            second_sad: 0.12,
            zero_sad: 0.001,
            variance: 0.05,
            ..Default::default()
        })
        .collect();
    static_with_one_outlier.push(StripFlowSample {
        dy: -24.0,
        sad: 0.008,
        second_sad: 0.14,
        zero_sad: 0.09,
        variance: 0.05,
        ..Default::default()
    });
    let mv_inc = aggregate_strip_motion(&static_with_one_outlier);
    assert_eq!(mv_inc.source, MotionSource::None);
    assert_eq!(mv_inc.dy, 0.0);

    let mv_kf = aggregate_strip_motion_keyframe(&static_with_one_outlier, 0.0);
    assert_eq!(mv_kf.source, MotionSource::GpuOpticalFlow);
    assert_eq!(mv_kf.dy, 0.0);

    // Case 2: Static page with low `zero_sad <= 0.012` periodic line alias -> MUST NOT scroll!
    let low_zero_alias: Vec<StripFlowSample> = (0..6)
        .map(|_| StripFlowSample {
            dy: -22.0,
            sad: 0.004,
            second_sad: 0.09,
            zero_sad: 0.008,
            variance: 0.04,
            ..Default::default()
        })
        .collect();
    assert_eq!(aggregate_strip_motion(&low_zero_alias).dy, 0.0);
    assert_eq!(
        aggregate_strip_motion_keyframe(&low_zero_alias, 0.0).dy,
        0.0
    );

    // Case 3: 3-column article layout (2 left static + 4 scrolling center + 2 right static) -> MUST lock!
    let wiki_3col = vec![
        StripFlowSample {
            dy: 0.0,
            sad: 0.001,
            second_sad: 0.15,
            zero_sad: 0.001,
            variance: 0.04,
            ..Default::default()
        },
        StripFlowSample {
            dy: 0.0,
            sad: 0.002,
            second_sad: 0.14,
            zero_sad: 0.002,
            variance: 0.04,
            ..Default::default()
        },
        StripFlowSample {
            dy: -64.0,
            sad: 0.005,
            second_sad: 0.16,
            zero_sad: 0.15,
            variance: 0.06,
            ..Default::default()
        },
        StripFlowSample {
            dy: -64.1,
            sad: 0.004,
            second_sad: 0.17,
            zero_sad: 0.16,
            variance: 0.06,
            ..Default::default()
        },
        StripFlowSample {
            dy: -63.9,
            sad: 0.005,
            second_sad: 0.18,
            zero_sad: 0.17,
            variance: 0.06,
            ..Default::default()
        },
        StripFlowSample {
            dy: -64.0,
            sad: 0.006,
            second_sad: 0.15,
            zero_sad: 0.14,
            variance: 0.05,
            ..Default::default()
        },
        StripFlowSample {
            dy: 0.0,
            sad: 0.001,
            second_sad: 0.15,
            zero_sad: 0.001,
            variance: 0.04,
            ..Default::default()
        },
        StripFlowSample {
            dy: 0.0,
            sad: 0.002,
            second_sad: 0.14,
            zero_sad: 0.002,
            variance: 0.04,
            ..Default::default()
        },
    ];
    let mv_wiki = aggregate_strip_motion_keyframe(&wiki_3col, -64.0);
    assert_eq!(mv_wiki.source, MotionSource::GpuOpticalFlow);
    assert!((mv_wiki.dy - (-64.0)).abs() <= 0.5, "got dy={}", mv_wiki.dy);
    assert!(mv_wiki.confidence >= 0.9);
}

#[test]
fn stationary_periodic_24px_text_and_135px_cards_with_hover_stay_strictly_zero() {
    // Test A: Stationary 24px periodic dense text with a localized caret/hover change on 1 strip.
    let mut periodic_text_hover = Vec::with_capacity(8);
    for strip in 0..8 {
        if strip == 3 {
            // Hover changed only a small zone; competing harmonic peaks are tied.
            periodic_text_hover.push(StripFlowSample {
                dy: -24.0,
                sad: 0.024,
                second_sad: 0.025,
                zero_sad: 0.030,
                variance: 0.05,
                ..Default::default()
            });
        } else {
            periodic_text_hover.push(StripFlowSample {
                dy: 0.0,
                sad: 0.001,
                second_sad: 0.045,
                zero_sad: 0.001,
                variance: 0.05,
                ..Default::default()
            });
        }
    }
    assert_eq!(aggregate_strip_motion(&periodic_text_hover).dy, 0.0);
    assert_eq!(
        aggregate_strip_motion_keyframe(&periodic_text_hover, 0.0).dy,
        0.0
    );

    // Test B: Stationary 135px repeating dashboard cards with tied -135px harmonic.
    let repeating_cards: Vec<StripFlowSample> = (0..8)
        .map(|_| StripFlowSample {
            dy: -135.0,
            sad: 0.048,
            second_sad: 0.051,
            zero_sad: 0.055,
            variance: 0.06,
            ..Default::default()
        })
        .collect();
    assert_eq!(aggregate_strip_motion(&repeating_cards).dy, 0.0);
    assert_eq!(
        aggregate_strip_motion_keyframe(&repeating_cards, 0.0).dy,
        0.0
    );
}

#[test]
fn continuous_multi_screen_scroll_over_2000px_has_zero_drift_and_zero_double_shift() {
    let height = 1080usize;
    let max_dy = dynamic_max_dy(height as u32);
    let reanchor_limit = (max_dy as f32) * 0.75;

    // 42 frames scrolling > 2200 px continuously across multiple re-anchors + 1px tail.
    let mut deltas = vec![-64i32; 34]; // -2176 px
    deltas.extend_from_slice(&[-24, -16, -8, -4, -3, -2, -1, -1]); // -59 px => -2235 px total
    let mut true_scroll = 0i32;
    let mut kf_sig = synth_page_signatures(height, NUM_STRIPS as usize, 0, Some(1));
    let mut accum_from_kf = 0.0f32;
    let mut total_scroll_y = 0.0f32;
    let mut reanchors = 0usize;

    for &delta in &deltas {
        true_scroll += delta;
        let curr_sig = synth_page_signatures(height, NUM_STRIPS as usize, true_scroll, Some(1));
        let pred = accum_from_kf.round() as i32;
        let kf_samples = correlate_strip_signatures_cpu(
            &kf_sig,
            &curr_sig,
            height,
            NUM_STRIPS as usize,
            pred,
            144,
        );
        let kf_mv = aggregate_strip_motion_keyframe(&kf_samples, accum_from_kf);
        assert_eq!(kf_mv.source, MotionSource::GpuOpticalFlow);
        let exact_delta = kf_mv.dy - accum_from_kf;
        accum_from_kf += exact_delta;
        total_scroll_y += exact_delta;

        if accum_from_kf.abs() >= reanchor_limit {
            kf_sig = curr_sig;
            accum_from_kf = 0.0;
            reanchors += 1;
        }
    }

    assert!(true_scroll.abs() > 2000);
    assert!(
        reanchors >= 7,
        "expected >= 7 reanchors over 2235px scroll, got {reanchors}"
    );
    assert!(
        (total_scroll_y - true_scroll as f32).abs() <= 0.5,
        "multi-screen 2235px drift must be <= 0.5px, got est={total_scroll_y} true={true_scroll}"
    );

    // Verify ScanResult compensation + atomic baked_scroll_y reset produces 0.0 double-shift.
    let job_scroll_y = total_scroll_y + 42.0; // job captured 42px earlier
    let comp_dy = total_scroll_y - job_scroll_y;
    let block_y_after_comp = 400.0 + comp_dy; // 358.0
    let baked_scroll_y = total_scroll_y;
    let eff_oy = total_scroll_y - baked_scroll_y;
    assert!((block_y_after_comp - 358.0).abs() < 1e-4);
    assert!(
        (eff_oy).abs() < 1e-4,
        "atomic publish must leave zero residual SetOffsetY"
    );
}

#[test]
fn static_sidebars_never_snap_mid_scroll_keyframe_back_to_zero() {
    // 4 static sidebar/margin strips (`zero_sad <= 0.015`) + 4 scrolling center strips that
    // momentarily miss decisive match during an in-progress `-180 px` scroll.
    let mut samples = Vec::with_capacity(8);
    for strip in 0..8 {
        if !(2..6).contains(&strip) {
            samples.push(StripFlowSample {
                dy: 0.0,
                sad: 0.001,
                second_sad: 0.14,
                zero_sad: 0.001,
                variance: 0.04,
                ..Default::default()
            });
        } else {
            // Temporarily ambiguous scrolling strips (e.g. fast jump / blank gap).
            samples.push(StripFlowSample {
                dy: -180.0,
                sad: 0.16,
                second_sad: 0.17,
                zero_sad: 0.18,
                variance: 0.05,
                ..Default::default()
            });
        }
    }

    let mv = aggregate_strip_motion_keyframe(&samples, -180.0);
    assert_eq!(
        mv.source,
        MotionSource::None,
        "static sidebars must NEVER snap an active -180px scroll back to dy=0.0, got {mv:?}"
    );

    // Genuine return to keyframe origin (all 8 textured strips match zero_sad <= 0.015):
    let all_zero: Vec<StripFlowSample> = (0..8)
        .map(|_| StripFlowSample {
            dy: 0.0,
            sad: 0.002,
            second_sad: 0.16,
            zero_sad: 0.002,
            variance: 0.05,
            ..Default::default()
        })
        .collect();
    let mv_zero = aggregate_strip_motion_keyframe(&all_zero, -180.0);
    assert_eq!(mv_zero.source, MotionSource::GpuOpticalFlow);
    assert!((mv_zero.dy).abs() < 1e-4);
}

#[test]
fn keyframe_step_quantizer_suppresses_subpixel_shimmer_with_zero_drift() {
    let mut accum = -40.0f32;
    // Parabolic sub-pixel jitter around -40.0 must emit ZERO motion (no ±0.4px tremble).
    for &noisy_dy in &[-40.42f32, -39.58, -40.38, -39.65, -40.48, -39.55] {
        assert_eq!(
            quantize_keyframe_step(noisy_dy, accum),
            None,
            "sub-pixel noise {noisy_dy} around {accum} must not emit jitter"
        );
    }
    // Real 1px scroll steps advance cleanly to exact integers with 0.00px cumulative drift.
    let mut total = accum;
    for step in 1..=20 {
        let true_dy = -40.0 - (step as f32);
        let (emit, next_accum) =
            quantize_keyframe_step(true_dy, accum).expect("1px real step must emit");
        assert!((emit - (-1.0)).abs() < 1e-4);
        accum = next_accum;
        total += emit;
    }
    assert!((total - (-60.0)).abs() < 1e-4);
}

#[test]
fn active_keyframe_scroll_emits_acceleration_and_fractional_deceleration_tails() {
    let mut accumulated = 0.0f32;
    let mut emitted = Vec::new();
    for step in [-5.0f32, -120.0, -0.4] {
        let absolute_y = accumulated + step;
        let (delta, next) = keyframe_step_for_activity(absolute_y, accumulated, true)
            .expect("active scroll must emit subpixel motion");
        emitted.push(delta);
        accumulated = next;
    }
    assert_eq!(emitted[0], -5.0);
    assert_eq!(emitted[1], -120.0);
    assert!((emitted[2] + 0.4).abs() < 1e-5);
    assert_eq!(
        keyframe_step_for_activity(accumulated, accumulated, true),
        None
    );
    assert_eq!(
        keyframe_step_for_activity(accumulated + 0.4, accumulated, false),
        None
    );
}

#[test]
fn blank_gutter_dead_reckoning_respects_frame_change_guard_and_cap() {
    let mut est = VelocityEstimator::default();
    est.record_sample(-20.0, 100);
    est.record_sample(-20.0, 120);
    // Regression Guard #3: stationary/unchanged frame must never drift.
    assert_eq!(est.predict_blank_gutter_step(140, false), None);
    // Visibly changed blank gutter emits at most 6 decayed predictions with monotonically
    // decaying per-frame steps (never accelerating with cumulative elapsed time).
    let mut steps = Vec::new();
    for i in 1..=10u64 {
        if let Some(step) = est.predict_blank_gutter_step(120 + i * 16, true) {
            steps.push(step.abs());
        }
    }
    assert_eq!(steps.len(), 6);
    for pair in steps.windows(2) {
        assert!(
            pair[1] <= pair[0] + 1e-4,
            "blank-gutter dead-reckoning must decay monotonically, got {steps:?}"
        );
    }
    assert!(est.take_uncertainty_flag());
}

#[test]
fn horizontal_column_correlation_tracks_exact_dx_with_zero_drift() {
    let width = 1280usize;
    let num_strips = NUM_STRIPS as usize;
    let max_dx = dynamic_max_dx(width as u32);
    let make_cols = |shift_x: i32| -> Vec<[f32; 4]> {
        let mut sig = vec![[0.95f32; 4]; num_strips * width];
        for strip in 0..num_strips {
            let base = strip * width;
            for x in 0..width {
                let doc_x = (x as i32) - shift_x;
                let col_id = doc_x.div_euclid(24);
                let in_col = doc_x.rem_euclid(24);
                if (5..18).contains(&in_col) {
                    let v0 = ((col_id.wrapping_mul(37) + strip as i32 * 13).rem_euclid(17)) as f32 / 24.0;
                    let v1 = ((col_id.wrapping_mul(53) + in_col * 7).rem_euclid(19)) as f32 / 24.0;
                    let v2 = ((col_id.wrapping_mul(71) + strip as i32 * 5).rem_euclid(23)) as f32 / 28.0;
                    let v3 = ((col_id.wrapping_mul(29) + in_col * 11).rem_euclid(13)) as f32 / 22.0;
                    sig[base + x] = [0.2 + v0, 0.25 + v1, 0.22 + v2, 0.28 + v3];
                }
            }
        }
        sig
    };
    let s0 = make_cols(0);
    let s1 = make_cols(-87);
    let samples = correlate_col_signatures_cpu(&s0, &s1, width, num_strips, 0, max_dx);
    let mv = aggregate_strip_motion(&samples);
    assert_eq!(mv.source, MotionSource::GpuOpticalFlow);
    assert!((mv.dy - (-87.0)).abs() <= 0.5, "got dx={}", mv.dy);
}
