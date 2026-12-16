// velox-overlay Universal D3D11 Compute Shaders (cs_5_0, vendor-agnostic):
// 1. CS_BuildRowSignatures : 1:1 full-vertical multi-strip 4-quadrant row signatures
// 2. CS_CorrelateStrips    : Exact 1px vertical 1D cross-correlation + parabolic refinement
// 3. CS_SampleBoxColors    : Perimeter background + interior contrast text color sampling

cbuffer FlowParams : register(b0) {
    uint full_width;
    uint full_height;
    uint num_strips;
    int  search_center_dy;
    int  search_radius_dy;
    uint box_count;
    uint y_margin_top;
    uint y_margin_bot;
};

struct StripFlowSample {
    float dy;
    float sad;
    float second_sad;
    float zero_sad;
    float variance;
    float valid_rows;
    float pad0;
    float pad1;
};

struct ColorBoxInput {
    float x;
    float y;
    float width;
    float height;
};

struct ColorBoxOutput {
    float4 bg_rgba;
    float4 fg_rgba;
};

Texture2D<float4> g_curr_bgra : register(t0);
StructuredBuffer<float4> g_ref_sig : register(t1);
StructuredBuffer<float4> g_curr_sig : register(t2);
StructuredBuffer<ColorBoxInput> g_boxes : register(t3);

RWStructuredBuffer<float4> g_out_sig : register(u0);
RWStructuredBuffer<StripFlowSample> g_flow_out : register(u1);
RWStructuredBuffer<ColorBoxOutput> g_color_out : register(u2);

float rgb_to_luma(float3 rgb) {
    return dot(rgb, float3(0.2126f, 0.7152f, 0.0722f));
}

// ---------------------------------------------------------------------------
// Pass 1: 1:1 Full-Vertical Multi-Strip 4-Quadrant Contrast-Aware Row Signature
// Encodes 4 independent horizontal sub-column ink/luma projections `(q0, q1, q2, q3)`
// per strip (32 horizontal spatial columns across the screen). Unlike 2-band `(avg, range)`,
// every line in dense long-text paragraphs (Wikipedia, books, docs) has a unique horizontal
// word/whitespace fingerprint, eliminating ±1/2/3 line-height aliasing while preserving crisp
// 1px strokes across light, dark, and mid-tone themes.
// Dispatch(ceil(full_height / 64), num_strips, 1)
// ---------------------------------------------------------------------------
[numthreads(64, 1, 1)]
void CS_BuildRowSignatures(uint3 tid : SV_DispatchThreadID) {
    uint y = tid.x;
    uint strip = tid.y;
    if (y >= full_height || strip >= num_strips) {
        return;
    }

    // Exclude outer 4% horizontal margins (window chrome & scrollbars).
    float margin_x = float(full_width) * 0.04f;
    float usable_w = max(float(full_width) - 2.0f * margin_x, float(num_strips * 4));
    float strip_w = usable_w / float(num_strips);
    float strip_x0 = margin_x + float(strip) * strip_w;
    float quad_w = strip_w * 0.25f;
    int max_x = int(full_width) - 1;

    float q_out[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
    [unroll]
    for (int qi = 0; qi < 4; ++qi) {
        float acc = 0.0f;
        float lo = 1.0f;
        float hi_l = 0.0f;
        float qx0 = strip_x0 + float(qi) * quad_w;
        [unroll]
        for (int s = 0; s < 6; ++s) {
            float t = (float(s) + 0.5f) / 6.0f;
            int sx = clamp(int(qx0 + quad_w * t), 0, max_x);
            float3 rgb = g_curr_bgra.Load(int3(sx, int(y), 0)).rgb;
            float l = rgb_to_luma(rgb);
            acc += l;
            lo = min(lo, l);
            hi_l = max(hi_l, l);
        }
        float avg = acc / 6.0f;
        // Smooth contrast amplification: highlights dark ink on light backgrounds and light ink
        // on dark backgrounds without any threshold discontinuity on mid-tone images.
        float blend = saturate((avg - 0.35f) / 0.30f);
        float extreme = lerp(hi_l, lo, blend);
        q_out[qi] = 0.55f * avg + 0.45f * extreme;
    }

    g_out_sig[strip * full_height + y] = float4(q_out[0], q_out[1], q_out[2], q_out[3]);
}

// ---------------------------------------------------------------------------
// Pass 2: Parallel 1px Vertical Multi-Strip Row-Signature Correlation
// Dispatch(num_strips, 1, 1) — 128 threads collaboratively scan [center-R..center+R]
// and evaluate fine 1px refinement, zero_sad, and strip variance in parallel (zero
// serial global-memory scans on lane 0).
// ---------------------------------------------------------------------------
groupshared float gs_best_sad[128];
groupshared int   gs_best_dy[128];
groupshared float gs_second_sad[128];
groupshared int   gs_second_dy[128];
groupshared int   gs_coarse_best_dy;
groupshared float gs_fine_sad[9];
groupshared float gs_zero_sad;
groupshared float gs_variance;

float eval_strip_sad(uint strip_base, int y_start, int y_end, int dy, int step) {
    float sad = 0.0f;
    float count = 0.0f;
    for (int y = y_start; y < y_end; y += step) {
        int cy = y + dy;
        // Clamp strictly inside `[y_start, y_end)` so static browser tabs, address bars,
        // and the Windows taskbar NEVER leak into correlation at any non-zero scroll offset.
        if (cy >= y_start && cy < y_end) {
            float4 r = g_ref_sig[strip_base + uint(y)];
            float4 c = g_curr_sig[strip_base + uint(cy)];
            float4 d = abs(r - c);
            sad += (d.x + d.y + d.z + d.w) * 0.25f;
            count += 1.0f;
        }
    }
    if (count < 24.0f) {
        return 999.0f;
    }
    return sad / count;
}

[numthreads(128, 1, 1)]
void CS_CorrelateStrips(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID) {
    uint strip = gid.x;
    uint lane = gtid.x;
    if (strip >= num_strips) {
        return;
    }

    uint strip_base = strip * full_height;
    int h = int(full_height);
    // Exclude top browser chrome/tabs and bottom taskbar from the correlation window.
    int y_start = clamp(int(y_margin_top), 0, max(h - 32, 0));
    int y_end   = clamp(h - int(y_margin_bot), y_start + 32, h);

    int radius = max(search_radius_dy, 1);
    int coarse_step = (radius > 32) ? 2 : 1;
    int row_stride = (radius > 32) ? 2 : 1;
    int total_cands = (2 * radius) / coarse_step + 1;

    float local_best_sad = 999.0f;
    int   local_best_dy = search_center_dy;
    float local_second_sad = 999.0f;
    int   local_second_dy = search_center_dy;

    for (int idx = int(lane); idx < total_cands; idx += 128) {
        int dy = search_center_dy - radius + idx * coarse_step;
        float s = eval_strip_sad(strip_base, y_start, y_end, dy, row_stride);
        if (s < local_best_sad) {
            if (abs(dy - local_best_dy) >= 6) {
                local_second_sad = local_best_sad;
                local_second_dy = local_best_dy;
            }
            local_best_sad = s;
            local_best_dy = dy;
        } else if (s < local_second_sad && abs(dy - local_best_dy) >= 6) {
            local_second_sad = s;
            local_second_dy = dy;
        }
    }

    gs_best_sad[lane] = local_best_sad;
    gs_best_dy[lane] = local_best_dy;
    gs_second_sad[lane] = local_second_sad;
    gs_second_dy[lane] = local_second_dy;
    GroupMemoryBarrierWithGroupSync();

    // Parallel reduction / fast LDS scan for coarse winner (128 LDS floats).
    if (lane == 0) {
        float best_sad = 999.0f;
        int best_dy = search_center_dy;
        for (int i = 0; i < 128; ++i) {
            if (gs_best_sad[i] < best_sad) {
                best_sad = gs_best_sad[i];
                best_dy = gs_best_dy[i];
            }
        }
        gs_coarse_best_dy = best_dy;
    }
    GroupMemoryBarrierWithGroupSync();

    // Phase B: Parallel 1px full-density refinement (9 consecutive offsets [-4..+4] around
    // coarse_best_dy), plus zero_sad (lane 9) and strip variance (lane 10) simultaneously.
    int coarse_dy = gs_coarse_best_dy;
    int min_dy = search_center_dy - radius;
    int max_dy = search_center_dy + radius;
    if (lane < 9u) {
        int dy = coarse_dy + int(lane) - 4;
        if (dy >= min_dy && dy <= max_dy) {
            gs_fine_sad[lane] = eval_strip_sad(strip_base, y_start, y_end, dy, 1);
        } else {
            gs_fine_sad[lane] = 999.0f;
        }
    } else if (lane == 9u) {
        // Evaluate `zero_sad` at exact 1px row density (`step = 1`) matching `fine_best_sad`
        // so thin 1px text strokes never produce artificial `zero_sad > fine_best_sad` bias.
        gs_zero_sad = eval_strip_sad(strip_base, y_start, y_end, 0, 1);
    } else if (lane == 10u) {
        float sum = 0.0f;
        float sum_sq = 0.0f;
        float vcount = 0.0f;
        for (int y = y_start; y < y_end; y += 2) {
            float4 r = g_ref_sig[strip_base + uint(y)];
            float m = (r.x + r.y + r.z + r.w) * 0.25f;
            sum += m;
            sum_sq += m * m;
            vcount += 1.0f;
        }
        float mean = sum / max(vcount, 1.0f);
        gs_variance = max(0.0f, (sum_sq / max(vcount, 1.0f)) - mean * mean);
    }
    GroupMemoryBarrierWithGroupSync();

    if (lane == 0) {
        // Pick exact 1px winner from indices [1..7] so neighbors [idx-1] and [idx+1] are precomputed.
        int best_slot = 4;
        float fine_best_sad = gs_fine_sad[4];
        for (int k = 1; k <= 7; ++k) {
            if (gs_fine_sad[k] < fine_best_sad) {
                fine_best_sad = gs_fine_sad[k];
                best_slot = k;
            }
        }
        int fine_best_dy = coarse_dy + best_slot - 4;

        // Recompute distant second-best peak across all 128 lanes.
        float second_sad = 999.0f;
        for (int j = 0; j < 128; ++j) {
            if (abs(gs_best_dy[j] - fine_best_dy) >= 6 && gs_best_sad[j] < second_sad) {
                second_sad = gs_best_sad[j];
            }
            if (abs(gs_second_dy[j] - fine_best_dy) >= 6 && gs_second_sad[j] < second_sad) {
                second_sad = gs_second_sad[j];
            }
        }

        // 3-point parabolic sub-pixel refinement using precomputed LDS neighbors (zero extra reads).
        float refined_dy = float(fine_best_dy);
        float s_prev = gs_fine_sad[best_slot - 1];
        float s_next = gs_fine_sad[best_slot + 1];
        if (s_prev < 900.0f && s_next < 900.0f) {
            float denom = 2.0f * (s_prev - 2.0f * fine_best_sad + s_next);
            if (denom > 1e-5f) {
                float frac = clamp((s_prev - s_next) / denom, -0.5f, 0.5f);
                refined_dy += frac;
            }
        }

        StripFlowSample out_s;
        out_s.dy = refined_dy;
        out_s.sad = fine_best_sad;
        out_s.second_sad = second_sad;
        out_s.zero_sad = gs_zero_sad;
        out_s.variance = gs_variance;
        out_s.valid_rows = float(y_end - y_start);
        out_s.pad0 = 0.0f;
        out_s.pad1 = 0.0f;
        g_flow_out[strip] = out_s;
    }
}

// ---------------------------------------------------------------------------
// Pass 3: Mode/Histogram Perimeter Background + ClearType-Immune Interior Ink
// 1 thread per active OCR text box.
// - Background: 16-bin luminance histogram mode over 36 perimeter samples so
//   tight adjacent black text on white pages never averages into muddy gray.
// - Foreground: 12x6 interior ink consensus rejecting 1px ClearType RGB fringes
//   and minority accent links/dots; snaps near-neutral text to #111111 / #F3F4F6.
// ---------------------------------------------------------------------------
[numthreads(64, 1, 1)]
void CS_SampleBoxColors(uint3 tid : SV_DispatchThreadID) {
    uint idx = tid.x;
    if (idx >= box_count) {
        return;
    }

    ColorBoxInput box = g_boxes[idx];
    int max_x = int(full_width) - 1;
    int max_y = int(full_height) - 1;

    float bin_count[16];
    float3 bin_rgb[16];
    [unroll]
    for (int b = 0; b < 16; ++b) {
        bin_count[b] = 0.0f;
        bin_rgb[b] = float3(0.0f, 0.0f, 0.0f);
    }

    int top_y = clamp(int(box.y) - 2, 0, max_y);
    int bot_y = clamp(int(box.y + box.height) + 2, 0, max_y);
    int left_x = clamp(int(box.x) - 2, 0, max_x);
    int right_x = clamp(int(box.x + box.width) + 2, 0, max_x);

    // 12 top + 12 bottom perimeter samples
    for (int i = 0; i < 12; ++i) {
        float t = (float(i) + 0.5f) / 12.0f;
        int sx = clamp(int(box.x + box.width * t), 0, max_x);

        float3 ct = g_curr_bgra.Load(int3(sx, top_y, 0)).rgb;
        int bt = clamp(int(rgb_to_luma(ct) * 15.99f), 0, 15);
        bin_count[bt] += 1.0f;
        bin_rgb[bt] += ct;

        float3 cb = g_curr_bgra.Load(int3(sx, bot_y, 0)).rgb;
        int bb = clamp(int(rgb_to_luma(cb) * 15.99f), 0, 15);
        bin_count[bb] += 1.0f;
        bin_rgb[bb] += cb;
    }

    // 4 left + 4 right perimeter samples
    for (int j = 0; j < 4; ++j) {
        float t = (float(j) + 0.5f) / 4.0f;
        int sy = clamp(int(box.y + box.height * t), 0, max_y);

        float3 cl = g_curr_bgra.Load(int3(left_x, sy, 0)).rgb;
        int bl = clamp(int(rgb_to_luma(cl) * 15.99f), 0, 15);
        bin_count[bl] += 1.0f;
        bin_rgb[bl] += cl;

        float3 cr = g_curr_bgra.Load(int3(right_x, sy, 0)).rgb;
        int br = clamp(int(rgb_to_luma(cr) * 15.99f), 0, 15);
        bin_count[br] += 1.0f;
        bin_rgb[br] += cr;
    }

    // 4 corner samples (least likely to hit adjacent vertical text lines)
    int cx[4] = { left_x, right_x, left_x, right_x };
    int cy[4] = { top_y, top_y, bot_y, bot_y };
    [unroll]
    for (int k = 0; k < 4; ++k) {
        float3 cc = g_curr_bgra.Load(int3(cx[k], cy[k], 0)).rgb;
        int bc = clamp(int(rgb_to_luma(cc) * 15.99f), 0, 15);
        bin_count[bc] += 1.0f;
        bin_rgb[bc] += cc;
    }

    // Find dominant 3-bin mode cluster (`[b-1..b+1]`) across the 36 perimeter samples.
    float best_cluster_count = -1.0f;
    float3 best_cluster_rgb = float3(1.0f, 1.0f, 1.0f);
    float light_cluster_count = 0.0f;
    float3 light_cluster_rgb = float3(0.0f, 0.0f, 0.0f);

    [unroll]
    for (int b = 0; b < 16; ++b) {
        if (b >= 12) {
            light_cluster_count += bin_count[b];
            light_cluster_rgb += bin_rgb[b];
        }
        float csum = bin_count[b];
        float3 rsum = bin_rgb[b];
        if (b > 0) {
            csum += bin_count[b - 1];
            rsum += bin_rgb[b - 1];
        }
        if (b < 15) {
            csum += bin_count[b + 1];
            rsum += bin_rgb[b + 1];
        }
        if (csum > best_cluster_count) {
            best_cluster_count = csum;
            best_cluster_rgb = rsum;
        }
    }

    // If a clean light/white paper background (`luma >= 0.75`, bins 12..15) occupies >= 35% of
    // the perimeter, prefer it over any dark adjacent text stroke cluster invading top/bottom.
    float3 bg = (light_cluster_count >= 12.5f)
        ? (light_cluster_rgb / max(light_cluster_count, 1.0f))
        : (best_cluster_rgb / max(best_cluster_count, 1.0f));
    float bg_luma = rgb_to_luma(bg);

    // Interior 12x6 ink consensus: reject 1px ClearType RGB fringes and minority links/dots.
    float3 neutral_default = (bg_luma > 0.5f)
        ? float3(0.0667f, 0.0667f, 0.0667f)   // #111111
        : float3(0.9529f, 0.9569f, 0.9647f);  // #F3F4F6

    float neutral_count = 0.0f;
    float3 neutral_sum = float3(0.0f, 0.0f, 0.0f);
    float colored_count = 0.0f;
    float3 colored_sum = float3(0.0f, 0.0f, 0.0f);

    for (int iy = 0; iy < 6; ++iy) {
        float ty = (float(iy) + 0.5f) / 6.0f;
        int sy = clamp(int(box.y + box.height * ty), 0, max_y);
        for (int ix = 0; ix < 12; ++ix) {
            float tx = (float(ix) + 0.5f) / 12.0f;
            int sx = clamp(int(box.x + box.width * tx), 0, max_x);
            float3 c = g_curr_bgra.Load(int3(sx, sy, 0)).rgb;
            float delta = abs(rgb_to_luma(c) - bg_luma);
            if (delta < 0.18f) {
                continue;
            }
            float cmax = max(c.r, max(c.g, c.b));
            float cmin = min(c.r, min(c.g, c.b));
            float chroma = cmax - cmin;
            if (chroma <= 0.15f) {
                neutral_count += 1.0f;
                neutral_sum += c;
            } else {
                // Verify horizontal neighbor also carries chromatic ink (ClearType RGB fringes
                // are strictly 1px wide horizontally, whereas genuine colored links/headings span
                // adjacent pixels).
                int sx_l = clamp(sx - 1, 0, max_x);
                int sx_r = clamp(sx + 1, 0, max_x);
                float3 cl = g_curr_bgra.Load(int3(sx_l, sy, 0)).rgb;
                float3 cr = g_curr_bgra.Load(int3(sx_r, sy, 0)).rgb;
                float ch_l = max(cl.r, max(cl.g, cl.b)) - min(cl.r, min(cl.g, cl.b));
                float ch_r = max(cr.r, max(cr.g, cr.b)) - min(cr.r, min(cr.g, cr.b));
                if (ch_l > 0.12f || ch_r > 0.12f) {
                    colored_count += 1.0f;
                    colored_sum += c;
                } else {
                    neutral_count += 1.0f;
                    neutral_sum += neutral_default;
                }
            }
        }
    }

    float total_ink = neutral_count + colored_count;
    float3 best_fg = neutral_default;
    if (total_ink >= 1.0f) {
        if (colored_count >= 4.0f && (colored_count / total_ink) >= 0.45f) {
            best_fg = colored_sum / colored_count;
        } else if (neutral_count >= 1.0f) {
            float3 avg_n = neutral_sum / neutral_count;
            float n_luma = rgb_to_luma(avg_n);
            // Keep clean neutral grayscale (eliminates residual ClearType color tint).
            best_fg = (bg_luma > 0.5f)
                ? float3(min(n_luma, 0.16f), min(n_luma, 0.16f), min(n_luma, 0.16f))
                : float3(max(n_luma, 0.88f), max(n_luma, 0.88f), max(n_luma, 0.88f));
        }
    }

    ColorBoxOutput res;
    res.bg_rgba = float4(bg, 1.0f);
    res.fg_rgba = float4(best_fg, 1.0f);
    g_color_out[idx] = res;
}
