# Architecture & Scroll Pipeline

Velox Overlay separates **high-frequency frame motion tracking** (`60–240+ Hz`), **asynchronous OCR + NMT translation**, and **event-driven DirectComposition rendering** across isolated Rust threads so screen scrolling stays fluid regardless of translation latency.

## 1. Zero Self-Capture Feedback Loop (+ Verified Discord/OBS Cloak)

Traditional screen translators must hide their overlay window before taking a screenshot, causing visible flicker. Velox avoids this completely:

- By default (`visible_in_capture: false`), the click-through overlay HWND calls `SetWindowDisplayAffinity(hwnd, WDA_EXCLUDEFROMCAPTURE)` (`WS_EX_LAYERED | WS_EX_TRANSPARENT | WS_EX_TOPMOST | WS_EX_TOOLWINDOW | WS_EX_NOACTIVATE`).
- Windows DWM displays the translated boxes on the monitor while **DXGI Desktop Duplication** (`IDXGIOutputDuplication`) receives the clean underlying desktop surface without the overlay.
- When **Show Overlay on Screen Share (Discord / OBS)** (`visible_in_capture: true`) is enabled, Velox switches to `WDA_NONE` and performs a fail-closed **2-VSync DWM cloak settle** (`wait_for_dwm_cloak_settle`) around OCR/keyframe refreshes so viewers see live translations without OCR ever self-capturing the overlay.

## 2. Universal ≤1-Frame Jitter-Free Hardware Scroll & Autoscroll Engine

Every component scales dynamically across resolutions (720p, 1080p, 1440p, 4K, ultrawide, portrait), refresh rates (`60–240+ Hz`), and GPU vendors (NVIDIA, AMD, Intel iGPU, or WARP software fallback):

### DXGI Capture Discipline
- `ReleaseFrame()` is called **immediately before** the next `AcquireNextFrame()`, minimizing the unowned-frame window where DWM coalesces or drops desktop updates.
- Native compositor scroll hints (`GetFrameMoveRects`) are accepted only when the moved viewport area covers at least **25%** of the monitor so small animated widgets cannot hijack full-page scroll tracking.
- Staging textures stay persistent across frames (zero periodic reallocation stalls).

### 1px Full-Vertical 8-Strip Keyframe HLSL Correlation (`cs_5_0`)
- Located in `src/capture/shaders/motion_and_color.hlsl` and `src/capture/gpu_flow.rs`.
- Computes **8 vertical strips** at native **1 px vertical resolution** (`frame_height` rows) using contrast-aware 12-tap row signatures `(avg_L, 1.5 * range_L, avg_R, 1.5 * range_R)` so repeating fine-print lines lock accurately.
- Excludes static top browser chrome and bottom taskbar margins strictly via foreground viewport bounds (`cy >= y_start && cy < y_end`), ignores static sidebars (`>= 80%` strips required for a zero snap-back during motion), cross-checks large jumps (`> 48 px`) against repeating-card harmonics, and lowers strip thresholds cleanly on sparse white manga/webtoon panels.
- Anchors correlation against a **keyframe signature** (`sig_keyframe`) with a focused `±144 px` search window around `accum_from_keyframe` and keeps short miss streaks anchored (`< 8` misses) so 200+ Hz `1 px` steps accumulate cleanly.
- Applies **integer-snapped `0.75 px` keyframe step hysteresis** (`quantize_keyframe_step`), snapping emitted deltas strictly to integer pixels with **0.00 px cumulative drift** and eliminating `±0.45 px` sub-pixel parabolic tremble.
- Automatically re-anchors `sig_keyframe` at `60%` of the dynamic search budget (`clamp(frame_height * 37 / 100, 256, 768)`), allowing indefinite multi-page scrolling.

### Middle-Click Autoscroll (`⇕`) & Reading-Speed Cruise-Scan
- **Raw Input Autoscroll State Machine (`src/capture/win_event.rs`):** Detects quick middle-button taps (`< 450 ms`) to arm autoscroll tracking across browsers/readers, and automatically disarms on left/right/second-middle clicks, `Esc`, long-hold release, window focus change, or inactivity.
- **Time-Normalized 60–240+ Hz Velocity Gate (`src/capture/tracker.rs`):** Normalizes scroll velocity by `dt_ms / 16.67` and locks onto sustained slow reading scrolls (`>= 6 px` accumulated within `60 ms` intervals).
- **Cruise-Scan & Edge-Clip Filter:** During steady reading scroll (`<= 420 px/s`), Velox triggers background scans every `>= 240 px` (`>= 350 ms` cadence) while keeping overlays gliding smoothly, tracks scroll even while OCR is in flight (`need_scroll_tracking`), skips half-clipped bubbles touching the incoming viewport edge (`10 px` margin), and aborts stale NMT jobs if cumulative scroll exceeds `45%` of the viewport.

### Zero-Redraw Integer-Snapped DirectComposition Scroll & 2-Visual Clipping
- Located in `src/overlay/renderer.rs`.
- Uses a 2-visual DirectComposition tree:
  1. `dcomp_root_visual` carries a static `IDCompositionRectangleClip` matching the active foreground scrollable content area (below browser tabs/address bar, above taskbar).
  2. `dcomp_visual` holds the `DXGI_SWAP_EFFECT_FLIP_DISCARD` (`BufferCount: 2`) swap chain and translates instantaneously via **integer-snapped** `SetOffsetX` / `SetOffsetY` + `Commit()` (`< 0.05 ms`, **zero** Direct2D redraws, **zero** `Present()` calls, and **zero** fractional-pixel text shimmer).
- Preserves negative-`y` coordinates for partially scrolled top-edge blocks so boxes glide seamlessly out under the clip boundary without snapping back.
- Whenever a fresh scene is rasterized, block coordinates and the new visual offset are committed atomically inside the exact same `IDCompositionDevice::Commit()`, eliminating 1-frame double-shift flicker.
- Subtitle Mode and Live Audio Captions keep visual offset pinned at `0.0` so subtitles never drift.

## 3. ClearType-Free Color Consensus & Box Stability

Five coordinated mechanisms keep overlays color-accurate and rock-solid while reading:

1. **ClearType-Free HLSL Color Consensus (`motion_and_color.hlsl`):** Samples a 36-point perimeter into a 16-bin 3-bin mode cluster (preferring clean white/light paper when `>= 35%` of perimeter is light so neighboring dark text lines never turn boxes muddy gray), then samples a 12×6 interior grid rejecting 1px ClearType RGB fringes and minority footnote links while preserving genuine saturated colored headings (`>= 4.5:1` WCAG contrast).
2. **Wave-Invariant Precomputed Neighbor Bounds (`max_expand_w`, `max_expand_h`):** Before Wave 1 (`B = 4` blocks) publishes, `compute_rect_neighbor_limits` computes each block's maximum rightward and downward expansion against *all* detected OCR blocks on screen. Wave 1 and Wave 2+ therefore produce identical box sizes and font sizes.
3. **Hysteresis Deadband (`stabilize_block_geometry`):** On static, hover, or dirty-rect re-scans, micro-jitter (`<= 5 px` position or `<= 8×5 px` size) on an unchanged block freezes its `rect`, `avg_line_height`, and expansion limits completely.
4. **Post-Scroll Single-Snap Alignment + `< 1.5 px` Settle Deadband:** When scrolling settles (`~110 ms` after motion stops), a full-viewport re-snap pass resolves already-translated blocks from the L1 `xxh3_64` cache (`< 0.01 ms`, zero NMT cost), ignores `< 1.5 px` sub-pixel wobble, and skips redundant follow-up full scans once motion is quiet.
5. **Full-Paragraph Enclosing Dirty ROIs:** Spatial dirty-rect clustering (`cluster_dirty_rects`) prevents distant micro-updates (such as a blinking cursor + taskbar clock) from triggering full-screen scans, and automatically expands any localized `ScanRoi` to fully enclose intersected multi-line paragraphs so hover repaints never slice a paragraph in half.
6. **Incomplete-Wave Completion Recovery & Gap Preservation:** Full-screen clean-frame signatures (`pending_full_clean_sig`) are promoted to `last_full_clean_sig` only after `is_final_wave` completes cleanly with minimal scroll tail (`<= 24 px`) and no dropped edge-clipped blocks. Any interrupted multi-wave scan arms `incomplete_scan_retry`, guaranteeing a page never stalls half-translated.
7. **In-Bubble Oval Manga Masking:** When `manga_mode` measures interior speech-bubble walls (`probe_manga_bubble_bounds`), `DirectCompositionRenderer` draws smooth oval/capsule masks clamped inside the bubble perimeter with `SemiBold` typography so corners never bleed over artwork.

## 4. Zero-Waste Static Idle Behavior

- When no desktop dirty rectangles or motion events occur, the tracker performs **zero** periodic OCR rescans (**0% static idle CPU**).
- DirectComposition rendering is strictly event-driven via a `Condvar`, dropping idle GPU usage to **0.0%**.
