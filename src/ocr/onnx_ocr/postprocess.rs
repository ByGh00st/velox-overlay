use std::collections::VecDeque;

use crate::types::RectF;

/// Stitches horizontal lines spanning across vertical tile seams and deduplicates overlapping
/// detections inside tile overlap margins before SVTR recognition runs.
pub(crate) fn merge_tiled_det_boxes(mut items: Vec<(RectF, usize)>) -> Vec<RectF> {
    if items.len() <= 1 {
        return items.into_iter().map(|(r, _)| r).collect();
    }
    // Sort deterministically top-to-bottom, left-to-right.
    items.sort_by(|a, b| {
        a.0.y
            .total_cmp(&b.0.y)
            .then_with(|| a.0.x.total_cmp(&b.0.x))
    });

    // Pass 1: Stitch horizontal line fragments detected across different overlapping tiles.
    let mut merged: Vec<(RectF, usize)> = Vec::with_capacity(items.len());
    for (rect, tile_idx) in items {
        let mut combined = false;
        for (existing, ex_tile) in &mut merged {
            if *ex_tile == tile_idx {
                continue;
            }
            let min_h = existing.height.min(rect.height).max(1.0);
            let max_h = existing.height.max(rect.height);
            let cy_a = existing.y + existing.height * 0.5;
            let cy_b = rect.y + rect.height * 0.5;
            let same_row = (cy_a - cy_b).abs() <= min_h * 0.45 && max_h <= min_h * 1.65;
            let inter_x = existing.right().min(rect.right()) - existing.x.max(rect.x);
            let inter_y = existing.bottom().min(rect.bottom()) - existing.y.max(rect.y);

            if same_row && inter_x >= 10.0 {
                // Either duplicate detection in overlap band OR two halves of a wide line crossing
                // a vertical seam — unioning reconstructs the full unbroken line box cleanly!
                *existing = existing.union(rect);
                *ex_tile = usize::MAX;
                combined = true;
                break;
            }
            if inter_x > 0.0 && inter_y > 0.0 {
                let inter_area = inter_x * inter_y;
                let min_area = existing.area().min(rect.area()).max(1.0);
                let union_area = (existing.area() + rect.area() - inter_area).max(1.0);
                let iou = inter_area / union_area;
                let minor_cov = inter_area / min_area;
                if iou >= 0.40 || minor_cov >= 0.65 {
                    if max_h <= min_h * 1.45 {
                        *existing = existing.union(rect);
                    } else if rect.area() > existing.area() {
                        *existing = rect;
                    }
                    *ex_tile = usize::MAX;
                    combined = true;
                    break;
                }
            }
        }
        if !combined {
            merged.push((rect, tile_idx));
        }
    }

    // Pass 2: Collapse any transitive overlaps introduced by stitching.
    let mut out: Vec<RectF> = merged.into_iter().map(|(r, _)| r).collect();
    let mut i = 0usize;
    while i < out.len() {
        let mut j = i + 1;
        while j < out.len() {
            let a = out[i];
            let b = out[j];
            let inter_x = a.right().min(b.right()) - a.x.max(b.x);
            let inter_y = a.bottom().min(b.bottom()) - a.y.max(b.y);
            if inter_x > 0.0 && inter_y > 0.0 {
                let inter_area = inter_x * inter_y;
                let min_area = a.area().min(b.area()).max(1.0);
                let union_area = (a.area() + b.area() - inter_area).max(1.0);
                let min_h = a.height.min(b.height).max(1.0);
                let max_h = a.height.max(b.height);
                if inter_area / union_area >= 0.45
                    || (inter_area / min_area >= 0.70 && max_h <= min_h * 1.55)
                {
                    if max_h <= min_h * 1.45 {
                        out[i] = a.union(b);
                    } else if b.area() > a.area() {
                        out[i] = b;
                    }
                    out.remove(j);
                    continue;
                }
            }
            j += 1;
        }
        i += 1;
    }
    out
}


#[inline]
pub(super) fn valid_rec_timesteps(total_timesteps: usize, crop_width: usize, padded_width: usize) -> usize {
    if total_timesteps == 0 || padded_width == 0 {
        return 0;
    }
    total_timesteps
        .saturating_mul(crop_width)
        .div_ceil(padded_width)
        .clamp(1, total_timesteps)
}

#[inline]
pub(super) fn decode_padded_rec_crop(
    logits: &[f32],
    total_timesteps: usize,
    classes: usize,
    crop_width: usize,
    padded_width: usize,
    dict: &[String],
) -> (String, f32) {
    decode_ctc_greedy(
        logits,
        valid_rec_timesteps(total_timesteps, crop_width, padded_width),
        classes,
        dict,
    )
}


/// Connected-component flood-fill extraction over DBNet probability map with unclipping.
pub(crate) fn extract_dbnet_boxes(
    prob: &[f32],
    map_w: usize,
    map_h: usize,
    orig_w: u32,
    orig_h: u32,
    thresh: f32,
) -> Vec<RectF> {
    if prob.len() < map_w * map_h || map_w == 0 || map_h == 0 {
        return Vec::new();
    }

    let mut visited = vec![false; map_w * map_h];
    let mut queue = VecDeque::new();
    let mut boxes = Vec::new();
    let sx = orig_w as f32 / map_w as f32;
    let sy = orig_h as f32 / map_h as f32;

    for y in 0..map_h {
        for x in 0..map_w {
            let start = y * map_w + x;
            if visited[start] || prob[start] < thresh {
                continue;
            }
            visited[start] = true;
            queue.push_back((x, y));

            let (mut min_x, mut max_x) = (x, x);
            let (mut min_y, mut max_y) = (y, y);
            let mut count = 0usize;
            let mut prob_sum = 0.0f32;

            while let Some((cx, cy)) = queue.pop_front() {
                let p = prob[cy * map_w + cx];
                prob_sum += p;
                count += 1;
                min_x = min_x.min(cx);
                max_x = max_x.max(cx);
                min_y = min_y.min(cy);
                max_y = max_y.max(cy);

                let neighbors = [
                    (cx.wrapping_sub(1), cy),
                    (cx + 1, cy),
                    (cx, cy.wrapping_sub(1)),
                    (cx, cy + 1),
                ];
                for (nx, ny) in neighbors {
                    if nx < map_w && ny < map_h {
                        let ni = ny * map_w + nx;
                        if !visited[ni] && prob[ni] >= thresh {
                            visited[ni] = true;
                            queue.push_back((nx, ny));
                        }
                    }
                }
            }

            let bw = (max_x - min_x + 1) as f32;
            let bh = (max_y - min_y + 1) as f32;
            let mean_score = prob_sum / count.max(1) as f32;
            let min_mean_score = (thresh + 0.12).clamp(0.30, 0.46);
            if count < 4 || mean_score < min_mean_score || bw < 2.0 || bh < 2.0 {
                continue;
            }

            // If tight stacked lines (e.g. comic speech bubbles or dense small text) bridged
            // vertically across a 1-2px soft halo, split the component along clear horizontal
            // probability valleys so SVTR always receives crisp single-line strips.
            let y_spans =
                split_stacked_horizontal_valleys(prob, map_w, min_x, max_x, min_y, max_y, thresh);
            for (sy0, sy1) in y_spans {
                // Re-tighten horizontal `[sx0..=sx1]` for this individual line slice.
                let mut sx0 = max_x;
                let mut sx1 = min_x;
                let mut s_count = 0usize;
                let mut s_sum = 0.0f32;
                for y in sy0..=sy1 {
                    let row = y * map_w;
                    for x in min_x..=max_x {
                        let p = prob[row + x];
                        if p >= thresh {
                            sx0 = sx0.min(x);
                            sx1 = sx1.max(x);
                            s_count += 1;
                            s_sum += p;
                        }
                    }
                }
                if s_count < 3 || (s_sum / s_count as f32) < min_mean_score {
                    continue;
                }
                let sbw = (sx1 - sx0 + 1) as f32;
                let sbh = (sy1 - sy0 + 1) as f32;
                if sbw < 2.0 || sbh < 2.0 {
                    continue;
                }
                let db_dist = (sbw * sbh * 1.75) / (2.0 * (sbw + sbh)).max(1.0);
                let pad_x = db_dist.max(sbh * 0.48) + 1.8;
                let pad_y = (db_dist * 0.62).min(sbh * 0.42) + 1.0;
                let rx = ((sx0 as f32 - pad_x) * sx).max(0.0);
                let ry = ((sy0 as f32 - pad_y) * sy).max(0.0);
                let rw = ((sbw + pad_x * 2.0) * sx).min(orig_w as f32 - rx);
                let rh = ((sbh + pad_y * 2.0) * sy).min(orig_h as f32 - ry);

                let rect = RectF::new(rx, ry, rw, rh);
                if rect.width >= 4.0 && rect.height >= 4.0 {
                    boxes.push(rect);
                }
            }
        }
    }

    boxes
}

/// Splits a vertically fused DBNet connected component along clear horizontal probability valleys
/// (e.g. 2–5 tightly stacked lines inside a comic speech bubble). Preserves true vertical CJK
/// columns (narrow width where splitting would produce tall sub-blocks rather than horizontal lines).
fn split_stacked_horizontal_valleys(
    prob: &[f32],
    map_w: usize,
    min_x: usize,
    max_x: usize,
    min_y: usize,
    max_y: usize,
    thresh: f32,
) -> Vec<(usize, usize)> {
    let bw = max_x - min_x + 1;
    let bh = max_y - min_y + 1;
    if bh < 14 || bw < 8 {
        return vec![(min_y, max_y)];
    }
    // Measure each row by the mean of its active (`>= thresh`) pixels weighted gently by active
    // span, so a short top/bottom line inside a wider bridged comic bubble keeps full peak energy
    // instead of being diluted by empty whitespace across `bw` and silently deleted.
    let mut row_activity = vec![0.0f32; bh];
    let mut global_peak = 0.0f32;
    for (dy, slot) in row_activity.iter_mut().enumerate() {
        let row = (min_y + dy) * map_w;
        let mut active_sum = 0.0f32;
        let mut active_cnt = 0usize;
        for x in min_x..=max_x {
            let p = prob[row + x];
            if p >= thresh {
                active_sum += p;
                active_cnt += 1;
            }
        }
        // Require at least 2 active pixels (or >= 12% of width) so a 1px vertical bridge stroke
        // between two lines still registers as a valley.
        let min_bridge_px = (bw / 10).max(2);
        let score = if active_cnt >= min_bridge_px {
            active_sum / active_cnt as f32
        } else {
            active_sum / bw as f32
        };
        *slot = score;
        if score > global_peak {
            global_peak = score;
        }
    }
    if global_peak < 0.25 {
        return vec![(min_y, max_y)];
    }

    let core_cut = (global_peak * 0.52).max(thresh * 0.60);
    let mut bands: Vec<(usize, usize)> = Vec::new();
    let mut in_band: Option<usize> = None;
    for (dy, &val) in row_activity.iter().enumerate() {
        if val >= core_cut {
            if in_band.is_none() {
                in_band = Some(dy);
            }
        } else if let Some(start) = in_band.take()
            && dy - start >= 3
        {
            bands.push((start, dy - 1));
        }
    }
    if let Some(start) = in_band
        && bh - start >= 3
    {
        bands.push((start, bh - 1));
    }

    if bands.len() < 2 {
        return vec![(min_y, max_y)];
    }
    // Only split when the resulting bands look like horizontal text lines (`bw >= avg_band_h * 1.15`)
    // so narrow vertical CJK manga columns (which have character gaps inside a tall narrow strip)
    // remain intact as single vertical columns!
    let avg_band_h =
        bands.iter().map(|&(a, b)| (b - a + 1) as f32).sum::<f32>() / bands.len() as f32;
    if (bw as f32) < avg_band_h * 1.15 {
        return vec![(min_y, max_y)];
    }

    bands
        .into_iter()
        .map(|(a, b)| (min_y + a, min_y + b))
        .collect()
}


/// Short alphabetic comic lettering often has lower CTC confidence because a tiny stroke change
/// flips the whole sequence. Let 2–12 letter crops through at a modest confidence floor; the
/// merger still removes isolated glyph and icon noise.
pub(super) fn is_short_comic_lettering(text: &str) -> bool {
    let letters = text.chars().filter(|c| c.is_alphabetic()).count();
    (2..=12).contains(&letters)
        && text.chars().all(|c| {
            c.is_alphabetic()
                || c.is_whitespace()
                || matches!(c, '.' | '!' | '?' | ',' | '\'' | '’' | '-')
        })
}

/// Greedy CTC decoder collapsing repeated indices and omitting blank token `0`.
pub(super) fn decode_ctc_greedy(
    logits: &[f32],
    timesteps: usize,
    classes: usize,
    dict: &[String],
) -> (String, f32) {
    let mut out = String::new();
    let mut prev_idx = 0usize;
    let mut conf_sum = 0.0f32;
    let mut conf_cnt = 0usize;

    for t in 0..timesteps {
        let base = t * classes;
        if base + classes > logits.len() {
            break;
        }
        let row = &logits[base..base + classes];
        let mut best_i = 0usize;
        let mut best_v = f32::NEG_INFINITY;
        for (i, &v) in row.iter().enumerate() {
            if v > best_v {
                best_v = v;
                best_i = i;
            }
        }
        if best_i != 0
            && best_i != prev_idx
            && let Some(ch) = dict.get(best_i)
        {
            out.push_str(ch);
            conf_sum += best_v.clamp(0.0, 1.0);
            conf_cnt += 1;
        }
        prev_idx = best_i;
    }

    let mean_conf = if conf_cnt == 0 {
        0.0
    } else {
        conf_sum / conf_cnt as f32
    };
    (out, mean_conf)
}

