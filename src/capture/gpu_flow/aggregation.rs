use super::StripFlowSample;
#[cfg(test)]
use super::dynamic_vertical_margins;
use crate::types::{MotionSource, MotionVector};

/// Hysteresis-snapped integer scroll step from keyframe displacement `kf_dy` relative to
/// current integer-locked `accum_from_kf`. Requires `|kf_dy - accum_from_kf| >= 0.75 px` to
/// advance to `kf_dy.round()`, suppressing `±0.45 px` parabolic sub-pixel oscillation while
/// keeping cumulative drift strictly `0.00 px` across arbitrary multi-screen scrolls.
#[inline]
pub fn quantize_keyframe_step(kf_dy: f32, accum_from_kf: f32) -> Option<(f32, f32)> {
    let raw_delta = kf_dy - accum_from_kf;
    if raw_delta.abs() < 0.75 {
        return None;
    }
    let target = kf_dy.round();
    let emit = target - accum_from_kf;
    if emit.abs() >= 1.0 {
        Some((emit, target))
    } else {
        None
    }
}

#[inline]
pub(super) fn keyframe_step_for_activity(
    keyframe_y: f32,
    accumulated_y: f32,
    active_scroll: bool,
) -> Option<(f32, f32)> {
    if active_scroll {
        let delta = keyframe_y - accumulated_y;
        (delta.abs() >= 0.01).then_some((delta, keyframe_y))
    } else {
        quantize_keyframe_step(keyframe_y, accumulated_y)
    }
}

/// Returns `true` when a strip sample demonstrates an unmistakable, non-aliased scroll peak:
/// - `zero_sad > 0.015`: strip actually changed at `dy = 0` (strict stationary noise floor),
/// - `sad < 0.55 * zero_sad`: shifted match decisively beats stationary `dy = 0`,
/// - non-adjacent competing peak (`second_sad`) is clearly worse, rejecting periodic `-24 px`
///   dense text harmonics and `-135 px` repeating card-height harmonics.
#[inline]
pub(super) fn is_decisive_strip_match(s: &StripFlowSample) -> bool {
    if s.sad > 0.14 || s.dy.abs() < 0.45 {
        return false;
    }
    let peak_margin = (s.second_sad - s.sad) / s.second_sad.max(1e-4);
    let zero_improvement = s.zero_sad - s.sad;
    // Sparse white manga/webtoon panels have lower `zero_sad` (0.011..0.015) on small 1-3px steps;
    // accept them ONLY when shifted match is razor-sharp (`sad < 0.40 * zero_sad`, `peak_margin >= 0.25`).
    if s.zero_sad <= 0.015 {
        return s.zero_sad > 0.010
            && s.sad < s.zero_sad * 0.40
            && peak_margin >= 0.25
            && zero_improvement > 0.0065;
    }
    if s.sad >= s.zero_sad * 0.55 {
        return false;
    }
    (peak_margin >= 0.14 && zero_improvement > 0.0065)
        || (s.sad <= 0.020 && zero_improvement > 0.0090 && (s.second_sad - s.sad) >= 0.0065)
}

/// Trimmed-median consensus across non-flat, peak-confident moving strips (incremental pass).
/// Enforces static-strip disqualification (`zero_sad > 0.015`, `sad < 0.55 * zero_sad`) and
/// a multi-strip quorum (`inliers >= 2` when `textured >= 3`) so a single hovered link, tooltip,
/// or periodic card/text line can never fabricate phantom self-scroll.
pub fn aggregate_strip_motion(samples: &[StripFlowSample]) -> MotionVector {
    let mut moving: Vec<(f32, f32)> = Vec::new();
    let mut textured = 0usize;

    for s in samples {
        // Reject flat/uniform strips (margins, blank backgrounds) and non-finite outputs.
        if s.variance < 0.0004 || !s.dy.is_finite() {
            continue;
        }
        textured += 1;

        if is_decisive_strip_match(s) {
            let peak_margin = (s.second_sad - s.sad) / s.second_sad.max(1e-4);
            moving.push((s.dy, peak_margin));
        }
    }

    if textured == 0 || moving.is_empty() {
        return MotionVector::ZERO;
    }

    // Trimmed median across moving strips (ignores static sidebars/headers automatically).
    moving.sort_by(|a, b| a.0.total_cmp(&b.0));
    let med_dy = if moving.len() >= 4 {
        let trimmed = &moving[1..moving.len() - 1];
        trimmed[trimmed.len() / 2].0
    } else {
        moving[moving.len() / 2].0
    };

    let min_inliers = if textured >= 3 { 2 } else { 1 };
    let inliers = moving
        .iter()
        .filter(|&&(dy, _)| (dy - med_dy).abs() <= 2.0)
        .count();
    let consensus = (inliers as f32) / (moving.len() as f32);

    if inliers >= min_inliers && consensus >= 0.60 && med_dy.abs() >= 0.45 {
        MotionVector {
            dx: 0.0,
            dy: med_dy,
            confidence: consensus,
            source: MotionSource::GpuOpticalFlow,
        }
    } else {
        MotionVector::ZERO
    }
}

/// Keyframe-anchored consensus returning absolute displacement from keyframe (including exact 0.0).
/// Returns `MotionSource::None` (with `confidence: 0.0`) only when the current frame no longer
/// matches the keyframe (e.g. jump beyond `±max_dy` or tab/window switch).
pub fn aggregate_strip_motion_keyframe(
    samples: &[StripFlowSample],
    expected_dy: f32,
) -> MotionVector {
    let mut textured = 0usize;
    let mut at_zero = 0usize;
    let mut moving: Vec<f32> = Vec::new();

    for s in samples {
        if s.variance < 0.0004 || !s.dy.is_finite() {
            continue;
        }
        textured += 1;

        if is_decisive_strip_match(s) {
            moving.push(s.dy);
        } else if s.zero_sad <= 0.015 {
            at_zero += 1;
        }
    }

    if textured == 0 {
        return MotionVector {
            dx: 0.0,
            dy: 0.0,
            confidence: 0.0,
            source: MotionSource::None,
        };
    }

    let min_inliers = if textured >= 3 { 2 } else { 1 };
    if moving.len() >= min_inliers {
        moving.sort_by(f32::total_cmp);
        let med_dy = if moving.len() >= 4 {
            let trimmed = &moving[1..moving.len() - 1];
            trimmed[trimmed.len() / 2]
        } else {
            moving[moving.len() / 2]
        };
        let inliers = moving
            .iter()
            .filter(|&&d| (d - med_dy).abs() <= 2.0)
            .count();
        let confidence = (inliers as f32) / (moving.len() as f32);
        if inliers >= min_inliers && confidence >= 0.60 {
            return MotionVector {
                dx: 0.0,
                dy: med_dy,
                confidence,
                source: MotionSource::GpuOpticalFlow,
            };
        }
    }

    // Verified static / returned to exact keyframe origin (`dy == 0.0`):
    // - Near origin (`|expected_dy| < 4 px`): standard majority (`>= 50%`).
    // - Mid-scroll (`|expected_dy| >= 4 px`): require decisive supermajority (`>= 80%` and at
    //   most 1 non-zero strip) so static sidebars/margins (e.g. 4 of 8 strips) NEVER falsely
    //   claim a return to `dy == 0.0` and snap the overlay backwards during active scrolling!
    let verified_zero = if expected_dy.abs() < 4.0 {
        at_zero * 2 >= textured
    } else {
        at_zero * 5 >= textured * 4 && at_zero >= textured.saturating_sub(1)
    };
    if verified_zero {
        return MotionVector {
            dx: 0.0,
            dy: 0.0,
            confidence: (at_zero as f32) / (textured as f32),
            source: MotionSource::GpuOpticalFlow,
        };
    }

    MotionVector {
        dx: 0.0,
        dy: 0.0,
        confidence: 0.0,
        source: MotionSource::None,
    }
}

/// Pure CPU reference implementation of the 1px multi-strip correlation & keyframe re-anchoring
/// logic used for deterministic cross-resolution unit tests (720p, 1080p, 1440p) and WARP parity.
#[cfg(test)]
pub fn correlate_strip_signatures_cpu(
    ref_sig: &[[f32; 4]],
    curr_sig: &[[f32; 4]],
    full_height: usize,
    num_strips: usize,
    center_dy: i32,
    radius_dy: i32,
) -> Vec<StripFlowSample> {
    let (mt, mb) = dynamic_vertical_margins(full_height as u32);
    let y_start = (mt as usize).min(full_height.saturating_sub(32));
    let y_end = full_height
        .saturating_sub(mb as usize)
        .max(y_start + 32)
        .min(full_height);
    let mut out = Vec::with_capacity(num_strips);

    let eval_sad = |base: usize, dy: i32| -> f32 {
        let mut sad = 0.0f32;
        let mut count = 0.0f32;
        for y in y_start..y_end {
            let cy = (y as i32) + dy;
            if cy >= 0 && (cy as usize) < full_height {
                let r = ref_sig[base + y];
                let c = curr_sig[base + (cy as usize)];
                sad += ((r[0] - c[0]).abs()
                    + (r[1] - c[1]).abs()
                    + (r[2] - c[2]).abs()
                    + (r[3] - c[3]).abs())
                    * 0.25;
                count += 1.0;
            }
        }
        if count < 24.0 { 999.0 } else { sad / count }
    };

    for strip in 0..num_strips {
        let base = strip * full_height;
        let mut best_sad = 999.0f32;
        let mut best_dy = center_dy;
        for dy in (center_dy - radius_dy)..=(center_dy + radius_dy) {
            let s = eval_sad(base, dy);
            if s < best_sad {
                best_sad = s;
                best_dy = dy;
            }
        }
        let mut second_sad = 999.0f32;
        for dy in (center_dy - radius_dy)..=(center_dy + radius_dy) {
            if (dy - best_dy).abs() >= 6 {
                let s = eval_sad(base, dy);
                if s < second_sad {
                    second_sad = s;
                }
            }
        }
        let mut refined_dy = best_dy as f32;
        if best_dy > center_dy - radius_dy && best_dy < center_dy + radius_dy {
            let sp = eval_sad(base, best_dy - 1);
            let sn = eval_sad(base, best_dy + 1);
            let denom = 2.0 * (sp - 2.0 * best_sad + sn);
            if denom > 1e-5 {
                refined_dy += ((sp - sn) / denom).clamp(-0.5, 0.5);
            }
        }

        let mut sum = 0.0f32;
        let mut sum_sq = 0.0f32;
        let mut vc = 0.0f32;
        for y in (y_start..y_end).step_by(2) {
            let r = ref_sig[base + y];
            let m = (r[0] + r[1] + r[2] + r[3]) * 0.25;
            sum += m;
            sum_sq += m * m;
            vc += 1.0;
        }
        let mean = sum / vc.max(1.0);
        let variance = (sum_sq / vc.max(1.0) - mean * mean).max(0.0);
        let zero_sad = eval_sad(base, 0);

        out.push(StripFlowSample {
            dy: refined_dy,
            sad: best_sad,
            second_sad,
            zero_sad,
            variance,
            valid_rows: (y_end - y_start) as f32,
            pad0: 0.0,
            pad1: 0.0,
        });
    }
    out
}

/// Pure CPU reference implementation of the 1px horizontal column-signature correlation
/// (90-degree twin of `correlate_strip_signatures_cpu`) for deterministic Workstream 6 tests.
#[cfg(test)]
pub fn correlate_col_signatures_cpu(
    ref_sig: &[[f32; 4]],
    curr_sig: &[[f32; 4]],
    full_width: usize,
    num_strips: usize,
    center_dx: i32,
    radius_dx: i32,
) -> Vec<StripFlowSample> {
    let margin_x = ((full_width as f32) * 0.04).round() as usize;
    let x_start = margin_x.min(full_width.saturating_sub(32));
    let x_end = full_width
        .saturating_sub(margin_x)
        .max(x_start + 32)
        .min(full_width);
    let mut out = Vec::with_capacity(num_strips);

    let eval_sad = |base: usize, dx: i32| -> f32 {
        let mut sad = 0.0f32;
        let mut count = 0.0f32;
        for x in x_start..x_end {
            let cx = (x as i32) + dx;
            if cx >= x_start as i32 && cx < x_end as i32 {
                let r = ref_sig[base + x];
                let c = curr_sig[base + (cx as usize)];
                sad += ((r[0] - c[0]).abs()
                    + (r[1] - c[1]).abs()
                    + (r[2] - c[2]).abs()
                    + (r[3] - c[3]).abs())
                    * 0.25;
                count += 1.0;
            }
        }
        if count < 24.0 { 999.0 } else { sad / count }
    };

    for strip in 0..num_strips {
        let base = strip * full_width;
        let mut best_sad = 999.0f32;
        let mut best_dx = center_dx;
        for dx in (center_dx - radius_dx)..=(center_dx + radius_dx) {
            let s = eval_sad(base, dx);
            if s < best_sad {
                best_sad = s;
                best_dx = dx;
            }
        }
        let mut second_sad = 999.0f32;
        for dx in (center_dx - radius_dx)..=(center_dx + radius_dx) {
            if (dx - best_dx).abs() >= 6 {
                let s = eval_sad(base, dx);
                if s < second_sad {
                    second_sad = s;
                }
            }
        }
        let mut refined_dx = best_dx as f32;
        if best_dx > center_dx - radius_dx && best_dx < center_dx + radius_dx {
            let sp = eval_sad(base, best_dx - 1);
            let sn = eval_sad(base, best_dx + 1);
            let denom = 2.0 * (sp - 2.0 * best_sad + sn);
            if denom > 1e-5 {
                refined_dx += ((sp - sn) / denom).clamp(-0.5, 0.5);
            }
        }
        let mut sum = 0.0f32;
        let mut sum_sq = 0.0f32;
        let mut vc = 0.0f32;
        for x in (x_start..x_end).step_by(2) {
            let r = ref_sig[base + x];
            let m = (r[0] + r[1] + r[2] + r[3]) * 0.25;
            sum += m;
            sum_sq += m * m;
            vc += 1.0;
        }
        let mean = sum / vc.max(1.0);
        let variance = (sum_sq / vc.max(1.0) - mean * mean).max(0.0);
        let zero_sad = eval_sad(base, 0);
        out.push(StripFlowSample {
            dy: refined_dx,
            sad: best_sad,
            second_sad,
            zero_sad,
            variance,
            valid_rows: (x_end - x_start) as f32,
            pad0: 0.0,
            pad1: 0.0,
        });
    }
    out
}

