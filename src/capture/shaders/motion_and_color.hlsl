// velox-overlay D3D11 Compute Shaders:
// 1. CS_DownsampleLuma : 4x box downsample BGRA -> R8_UNORM luma
// 2. CS_BlockMatchFlow : 16x16 SAD block-matching optical flow for scroll tracking
// 3. CS_SampleBoxColors: Perimeter background + interior contrast text color sampling

cbuffer FlowParams : register(b0) {
    uint full_width;
    uint full_height;
    uint luma_width;
    uint luma_height;
    uint grid_cols;
    uint grid_rows;
    uint box_count;
    uint pad0;
};

struct FlowSample {
    float dx;
    float dy;
    float sad;
    float variance;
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
Texture2D<float>  g_prev_luma : register(t1);
Texture2D<float>  g_curr_luma : register(t2);
StructuredBuffer<ColorBoxInput> g_boxes : register(t3);

RWTexture2D<float> g_out_luma : register(u0);
RWStructuredBuffer<FlowSample> g_flow_out : register(u1);
RWStructuredBuffer<ColorBoxOutput> g_color_out : register(u2);

float rgb_to_luma(float3 rgb) {
    return dot(rgb, float3(0.2126f, 0.7152f, 0.0722f));
}

// ---------------------------------------------------------------------------
// Pass 1: 4x4 Box Downsample to Luma (1920x1080 -> 480x270)
// ---------------------------------------------------------------------------
[numthreads(16, 16, 1)]
void CS_DownsampleLuma(uint3 tid : SV_DispatchThreadID) {
    if (tid.x >= luma_width || tid.y >= luma_height) {
        return;
    }

    uint base_x = tid.x * 4;
    uint base_y = tid.y * 4;
    float acc = 0.0f;

    [unroll]
    for (uint dy = 0; dy < 4; ++dy) {
        [unroll]
        for (uint dx = 0; dx < 4; ++dx) {
            uint sx = min(base_x + dx, full_width - 1);
            uint sy = min(base_y + dy, full_height - 1);
            float4 px = g_curr_bgra.Load(int3(sx, sy, 0));
            acc += rgb_to_luma(px.rgb);
        }
    }

    g_out_luma[tid.xy] = acc * 0.0625f;
}

// ---------------------------------------------------------------------------
// Pass 2: Coarse-to-Fine 16x16 Block Matching on 1/4-Res Luma
// Search range on luma: dx in [-4..4], dy in [-18..18] => full-res +-16px X, +-72px Y
// ---------------------------------------------------------------------------
[numthreads(8, 8, 1)]
void CS_BlockMatchFlow(uint3 tid : SV_DispatchThreadID) {
    if (tid.x >= grid_cols || tid.y >= grid_rows) {
        return;
    }

    const int BLOCK = 16;
    const int MARGIN_X = 6;
    const int MARGIN_Y = 20;

    int bx = MARGIN_X + int(tid.x) * BLOCK;
    int by = MARGIN_Y + int(tid.y) * BLOCK;
    uint out_idx = tid.y * grid_cols + tid.x;

    if (bx + BLOCK + MARGIN_X >= int(luma_width) || by + BLOCK + MARGIN_Y >= int(luma_height)) {
        FlowSample empty_sample;
        empty_sample.dx = 0.0f;
        empty_sample.dy = 0.0f;
        empty_sample.sad = 999.0f;
        empty_sample.variance = 0.0f;
        g_flow_out[out_idx] = empty_sample;
        return;
    }

    // Compute texture variance of the previous block (subsampled 2x2 = 64 taps).
    float sum = 0.0f;
    float sum_sq = 0.0f;
    for (int py = 0; py < BLOCK; py += 2) {
        for (int px = 0; px < BLOCK; px += 2) {
            float v = g_prev_luma.Load(int3(bx + px, by + py, 0));
            sum += v;
            sum_sq += v * v;
        }
    }
    float mean = sum / 64.0f;
    float variance = max(0.0f, (sum_sq / 64.0f) - mean * mean);

    // Flat/uniform regions carry no reliable motion cues.
    if (variance < 0.0008f) {
        FlowSample flat_sample;
        flat_sample.dx = 0.0f;
        flat_sample.dy = 0.0f;
        flat_sample.sad = 0.0f;
        flat_sample.variance = variance;
        g_flow_out[out_idx] = flat_sample;
        return;
    }

    // Zero-motion baseline bias avoids jitter on static text.
    float best_sad = 0.0f;
    for (int py = 0; py < BLOCK; py += 2) {
        for (int px = 0; px < BLOCK; px += 2) {
            float p = g_prev_luma.Load(int3(bx + px, by + py, 0));
            float c = g_curr_luma.Load(int3(bx + px, by + py, 0));
            best_sad += abs(p - c);
        }
    }
    int best_dx = 0;
    int best_dy = 0;

    // Fast exit if the block is virtually identical in place.
    if (best_sad > 0.25f) {
        // Coarse search (step = 2 in luma space -> 8px in full res)
        int coarse_dx = 0;
        int coarse_dy = 0;
        float coarse_sad = best_sad;

        for (int sdy = -18; sdy <= 18; sdy += 2) {
            for (int sdx = -4; sdx <= 4; sdx += 2) {
                if (sdx == 0 && sdy == 0) {
                    continue;
                }
                float sad = 0.0f;
                for (int py = 0; py < BLOCK; py += 2) {
                    for (int px = 0; px < BLOCK; px += 2) {
                        float p = g_prev_luma.Load(int3(bx + px, by + py, 0));
                        float c = g_curr_luma.Load(int3(bx + px + sdx, by + py + sdy, 0));
                        sad += abs(p - c);
                    }
                }
                if (sad + 0.08f < coarse_sad) {
                    coarse_sad = sad;
                    coarse_dx = sdx;
                    coarse_dy = sdy;
                }
            }
        }

        best_dx = coarse_dx;
        best_dy = coarse_dy;
        best_sad = coarse_sad;

        // Fine refinement +-1 luma pixel (4px full res)
        for (int fdy = -1; fdy <= 1; ++fdy) {
            for (int fdx = -1; fdx <= 1; ++fdx) {
                int sdx = clamp(coarse_dx + fdx, -MARGIN_X, MARGIN_X);
                int sdy = clamp(coarse_dy + fdy, -MARGIN_Y, MARGIN_Y);
                float sad = 0.0f;
                for (int py = 0; py < BLOCK; py += 2) {
                    for (int px = 0; px < BLOCK; px += 2) {
                        float p = g_prev_luma.Load(int3(bx + px, by + py, 0));
                        float c = g_curr_luma.Load(int3(bx + px + sdx, by + py + sdy, 0));
                        sad += abs(p - c);
                    }
                }
                if (sad + 0.02f < best_sad) {
                    best_sad = sad;
                    best_dx = sdx;
                    best_dy = sdy;
                }
            }
        }
    }

    FlowSample out_sample;
    out_sample.dx = float(best_dx) * 4.0f;
    out_sample.dy = float(best_dy) * 4.0f;
    out_sample.sad = best_sad / 64.0f;
    out_sample.variance = variance;
    g_flow_out[out_idx] = out_sample;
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
