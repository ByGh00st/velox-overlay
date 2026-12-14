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
// Pass 1: 1:1 Full-Vertical Multi-Strip Contrast-Aware Row Signature
// Encodes `(avg_left, contrast_left, avg_right, contrast_right)` per strip using
// 12 horizontal taps per half. Preserves razor-sharp 1px ink signatures for both
// small 10px fonts and large headings across light and dark themes.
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
    float half_w = strip_w * 0.5f;
    int max_x = int(full_width) - 1;

    float avg_out[2] = { 0.0f, 0.0f };
    float rng_out[2] = { 0.0f, 0.0f };
    [unroll]
    for (int hi = 0; hi < 2; ++hi) {
        float acc = 0.0f;
        float lo = 1.0f;
        float hi_l = 0.0f;
        float hx0 = strip_x0 + float(hi) * half_w;
        [unroll]
        for (int s = 0; s < 12; ++s) {
            float t = (float(s) + 0.5f) / 12.0f;
            int sx = clamp(int(hx0 + half_w * t), 0, max_x);
            float3 rgb = g_curr_bgra.Load(int3(sx, int(y), 0)).rgb;
            float l = rgb_to_luma(rgb);
            acc += l;
            lo = min(lo, l);
            hi_l = max(hi_l, l);
        }
        avg_out[hi] = acc / 12.0f;
        rng_out[hi] = min((hi_l - lo) * 1.5f, 1.5f);
    }

    g_out_sig[strip * full_height + y] = float4(avg_out[0], rng_out[0], avg_out[1], rng_out[1]);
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
        gs_zero_sad = eval_strip_sad(strip_base, y_start, y_end, 0, 2);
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
// Pass 3: Sample perimeter background color & max-contrast foreground color
// 1 thread per active OCR text box.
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

    float3 bg_sum = float3(0.0f, 0.0f, 0.0f);
    float bg_count = 0.0f;

    // Sample 12 points along top and bottom borders (2px outside the box).
    int top_y = clamp(int(box.y) - 2, 0, max_y);
    int bot_y = clamp(int(box.y + box.height) + 2, 0, max_y);
    for (int i = 0; i < 12; ++i) {
        float t = (float(i) + 0.5f) / 12.0f;
        int sx = clamp(int(box.x + box.width * t), 0, max_x);
        bg_sum += g_curr_bgra.Load(int3(sx, top_y, 0)).rgb;
        bg_sum += g_curr_bgra.Load(int3(sx, bot_y, 0)).rgb;
        bg_count += 2.0f;
    }

    // Sample 4 points along left and right borders.
    int left_x = clamp(int(box.x) - 2, 0, max_x);
    int right_x = clamp(int(box.x + box.width) + 2, 0, max_x);
    for (int j = 0; j < 4; ++j) {
        float t = (float(j) + 0.5f) / 4.0f;
        int sy = clamp(int(box.y + box.height * t), 0, max_y);
        bg_sum += g_curr_bgra.Load(int3(left_x, sy, 0)).rgb;
        bg_sum += g_curr_bgra.Load(int3(right_x, sy, 0)).rgb;
        bg_count += 2.0f;
    }

    float3 bg = bg_sum / max(bg_count, 1.0f);
    float bg_luma = rgb_to_luma(bg);

    // Sample interior grid (8x4) and pick pixels with greatest luminance delta from bg.
    float3 best_fg = (bg_luma > 0.5f) ? float3(0.08f, 0.09f, 0.11f) : float3(0.95f, 0.96f, 0.98f);
    float best_delta = 0.0f;

    for (int iy = 0; iy < 4; ++iy) {
        float ty = (float(iy) + 0.5f) / 4.0f;
        int sy = clamp(int(box.y + box.height * ty), 0, max_y);
        for (int ix = 0; ix < 8; ++ix) {
            float tx = (float(ix) + 0.5f) / 8.0f;
            int sx = clamp(int(box.x + box.width * tx), 0, max_x);
            float3 c = g_curr_bgra.Load(int3(sx, sy, 0)).rgb;
            float delta = abs(rgb_to_luma(c) - bg_luma);
            if (delta > best_delta) {
                best_delta = delta;
                best_fg = c;
            }
        }
    }

    ColorBoxOutput res;
    res.bg_rgba = float4(bg, 1.0f);
    res.fg_rgba = float4(best_fg, 1.0f);
    g_color_out[idx] = res;
}
