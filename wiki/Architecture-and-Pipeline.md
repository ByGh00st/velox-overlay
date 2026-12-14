# Architecture & Scroll Pipeline

Velox Overlay separates **high-frequency frame motion tracking** (`60–240+ Hz`), **asynchronous OCR + NMT translation**, and **event-driven DirectComposition rendering** across isolated Rust threads so screen scrolling stays fluid regardless of translation latency.

## 1. Zero Self-Capture Feedback Loop

Traditional screen translators must hide their overlay window before taking a screenshot, causing visible flicker. Velox avoids this completely:

- The click-through overlay HWND calls `SetWindowDisplayAffinity(hwnd, WDA_EXCLUDEFROMCAPTURE)` (`WS_EX_LAYERED | WS_EX_TRANSPARENT | WS_EX_TOPMOST | WS_EX_TOOLWINDOW | WS_EX_NOACTIVATE`).
- Windows DWM displays the translated boxes on the monitor while **DXGI Desktop Duplication** (`IDXGIOutputDuplication`) receives the clean underlying desktop surface without the overlay.

## 2. Universal ≤1-Frame Hardware Scroll Engine

Every component scales dynamically across resolutions (720p, 1080p, 1440p, 4K, ultrawide, portrait), refresh rates (`60–240+ Hz`), and GPU vendors (NVIDIA, AMD, Intel iGPU, or WARP software fallback):

### DXGI Capture Discipline
- `ReleaseFrame()` is called **immediately before** the next `AcquireNextFrame()`, minimizing the unowned-frame window where DWM coalesces or drops desktop updates.
- Native compositor scroll hints (`GetFrameMoveRects`) are accepted only when the moved viewport area covers at least **25%** of the monitor so small animated widgets cannot hijack full-page scroll tracking.
- Staging textures stay persistent across frames (zero periodic reallocation stalls).

### 1px Full-Vertical 8-Strip Keyframe HLSL Correlation (`cs_5_0`)
- Located in `src/capture/shaders/motion_and_color.hlsl` and `src/capture/gpu_flow.rs`.
- Computes **8 vertical strips** at native **1 px vertical resolution** (`frame_height` rows) using contrast-aware 12-tap row signatures `(avg_L, 1.5 * range_L, avg_R, 1.5 * range_R)` so repeating fine-print lines lock accurately.
- Excludes static top browser chrome and bottom taskbar margins strictly via foreground viewport bounds (`cy >= y_start && cy < y_end`).
- Anchors correlation against a **keyframe signature** (`sig_keyframe`) with a focused `±144 px` search window around `accum_from_keyframe`, preventing smooth-scroll tails (`-3, -2, -1 px/frame`) from accumulating quantization drift.
- Automatically re-anchors `sig_keyframe` when `|accum_from_keyframe|` reaches `75%` of the dynamic search budget (`clamp(frame_height * 37 / 100, 256, 768)`), allowing indefinite multi-page scrolling with **0.00 px drift**.
- Filters flat/static strips by variance and requires trimmed-median consensus across moving strips.

### Zero-Redraw DirectComposition Scroll & 2-Visual Clipping
- Located in `src/overlay/renderer.rs`.
- Uses a 2-visual DirectComposition tree:
  1. `dcomp_root_visual` carries a static `IDCompositionRectangleClip` matching the active foreground scrollable content area (below browser tabs/address bar, above taskbar).
  2. `dcomp_visual` holds the `DXGI_SWAP_EFFECT_FLIP_DISCARD` (`BufferCount: 2`) swap chain and translates instantaneously via `SetOffsetX` / `SetOffsetY` + `Commit()` (`< 0.05 ms`, **zero** Direct2D redraws and **zero** `Present()` calls).
- Whenever a fresh scene is rasterized, block coordinates and the new visual offset are committed atomically inside the exact same `IDCompositionDevice::Commit()`, eliminating 1-frame double-shift flicker.
- Subtitle Mode and Live Audio Captions keep visual offset pinned at `0.0` so subtitles never drift.

## 3. Box Stability & Zero Popping

Four coordinated mechanisms prevent overlays from jumping, shrinking, or re-wrapping while reading:

1. **Wave-Invariant Precomputed Neighbor Bounds (`max_expand_w`, `max_expand_h`):** Before Wave 1 (`B = 4` blocks) publishes, `compute_rect_neighbor_limits` computes each block's maximum rightward and downward expansion against *all* detected OCR blocks on screen. Wave 1 and Wave 2+ therefore produce identical box sizes and font sizes.
2. **Hysteresis Deadband (`stabilize_block_geometry`):** On static, hover, or dirty-rect re-scans, micro-jitter (`<= 5 px` position or `<= 8×5 px` size) on an unchanged block freezes its `rect`, `avg_line_height`, and expansion limits completely.
3. **Post-Scroll Single-Snap Alignment:** When scrolling settles (`~110 ms` after motion stops), a full-viewport re-snap pass resolves already-translated blocks from the L1 `xxh3_64` cache (`< 0.01 ms`, zero NMT cost), snapping `(x, y)` to exact `±0 px` while still freezing box dimensions and font size.
4. **Full-Paragraph Enclosing Dirty ROIs:** Spatial dirty-rect clustering (`cluster_dirty_rects`) prevents distant micro-updates (such as a blinking cursor + taskbar clock) from triggering full-screen scans, and automatically expands any localized `ScanRoi` to fully enclose intersected multi-line paragraphs so hover repaints never slice a paragraph in half.

## 4. Zero-Waste Static Idle Behavior

- When no desktop dirty rectangles or motion events occur, the tracker performs **zero** periodic OCR rescans (**0% static idle CPU**).
- DirectComposition rendering is strictly event-driven via a `Condvar`, dropping idle GPU usage to **0.0%**.
