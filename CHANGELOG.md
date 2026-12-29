# Changelog

All notable changes to **Velox Overlay** are documented in this file.

## [1.3.1] - 2026-12-29

### Added
- **Local-Time Structured Logging (`src/logging.rs` & `src-tauri/src/diagnostic_log.rs`):** Switched diagnostic and CLI logs from UTC (`Z`) to local Win32 wall-clock timestamps with UTC offset (`YYYY-MM-DD HH:MM:SS.mmm ±HH:MM`), added session start banners, replaced per-line file open/close with a persistent rotating `File` handle (`4 MB × 3` backups), and silenced noisy third-party `ort::logging` INFO dumps (`ort=warn`) while keeping Velox diagnostics crisp and scannable.

### Improved
- **Modular Rust Architecture:** Split all monolithic 1.8k–5.0k line files into focused, cohesive submodules (`src/app/{mod,capture_loop,worker,context,helpers,tests}.rs`, `src/ocr/merger/{mod,color_probe,filters,tests}.rs`, `src/ocr/onnx_ocr/{mod,preprocess,postprocess,tests}.rs`, `src/capture/tracker/`, `src/capture/gpu_flow/`, `src/overlay/renderer/`, `src/translate/marian_onnx/`, `src/lang_detect/`), updated `docs/CODEBASE_GUIDE.md`, and sanitized unit test fixtures to use generic synthetic strings.
- **Low-RAM PaddleOCR & Lazy Hybrid Mode:** Removed DirectML dynamic-shape shader caching (~800 MB RAM peak) in favor of arena-free low-RAM CPU execution (`with_arena_allocator(false)`, `disable_prepacking=1`, `trim_process_working_set()`), lazy-loaded PaddleOCR inside `HybridOcrBackend`, and skipped redundant PaddleOCR runs whenever WinRT already returns clean lines.
- **PaddleOCR Pre-Filtering & Consolidated SVTR Batching:** Raised DBNet score floors (`0.24 / 0.26 / 0.30`), added a fast pre-SVTR visual contrast/edge signal filter (`crop_has_text_signal`), and widened width-bucketed SVTR batching (`batch_size=24`, `1.65×` intra-bucket bound) to cut wasted low-confidence crops and ONNX batch dispatches.
- **Serif Text & Paragraph Accuracy:** Softened WinRT Hermite sharpening (`0.60 → 0.20`) to eliminate thin serif letter splitting (`w` → `vv`), added indented book paragraph separation in `ocr::merger`, and snapped ClearType RGB subpixel fringes on white backgrounds to neutral dark ink (`#111111`).

### Fixed
- **Early Stale-Scan Cancellation (`src/app/worker.rs`):** Worker now discards stale scans (`is_scan_job_stale`) both before OCR and immediately before merger/NMT whenever `abort_epoch` advances, foreground window switches, or worker shutdown begins; separated clean shutdown logs from mid-run epoch aborts in NMT waves.
- **Control Center & OS Screenshot Overlay Filtering (`src/app/context.rs`):** Skips full-screen/ROI OCR whenever Velox Control Center or transient OS capture/snipping overlays (`ScreenClippingHost`, Snipping Tool / `Ekran Alıntısı Aracı Katmanı`, Task Switcher) are foreground, preventing self-capture OCR loops and preserving the active overlay during screenshots.
- **Scroll Jitter & Mid-Scroll Full-Page Wipes (`src/app/capture_loop.rs`):** Prevented scrolling and post-scroll reconciliation from calling `tracker.clear_blocks()` + empty scene publish before `ScanFull` finishes, eliminated per-block top-edge Direct2D redraw jitter during active scroll, and extended `user_scroll_cloak_hold` (`600 ms → 1500 ms`) to eliminate repeated cloak-toggle stalls between wheel ticks.

## [1.3.0] - 2026-12-29

### Added
- **Universal Series Glossary (`glossary`):** Enforce recurring character names, honorifics, and manga/game terminology consistently across **Offline INT8**, **Ultra-Lite**, and **BYOK / Ollama** via `GlossaryTranslator` and BYOK prompt injection, with an interactive editor in the Desktop Control Center.
- **Manga Sound-Effect (SFX) Toggle (`translate_sfx`):** Toggleable in *Manga & Webtoon Mode* to translate or skip standalone Japanese katakana and Latin comic onomatopoeia (`ゴゴゴ`, `BOOM!!`, etc.) without affecting dialogue bubbles.
- **Complete Codebase & API Documentation:** Added `docs/CODEBASE_GUIDE.md` (module map, 5-thread concurrency diagram, end-to-end frame lifecycle, and contributor edit map) plus 100% public Rust function `///` documentation across all `src/` and `src-tauri/` modules.

### Improved
- **MangaOCR Whole-Bubble Clustering & Aspect Preservation:** Groups adjacent DBNet detections into unified right-to-left speech-bubble crops (`cluster_dbnet_boxes_into_manga_bubbles`, up to 96 bubbles) before `224x224` aspect-preserving ViT letterboxing, matching `manga-ocr-base` training distribution instead of feeding fragmented single lines.
- **PaddleOCR Dark-Bubble Polarity Inversion & Vertical CJK Recovery:** Expands low-confidence retries to medium/large stylized comic lettering (up to 64 crops), automatically detects white-on-black narration boxes for polarity-inverted retries, and retries unrotated orientation on tall vertical CJK strips.
- **In-Bubble Oval Manga Masks & Typography:** Clamps measured speech-bubble masks strictly inside raycasted bubble walls with smooth oval/capsule corner rounding (`manga_oval_corner_radius`) and `SemiBold` DirectWrite typography.
- **Comic OCR Cleanup & Page-Level BYOK Prompting:** Repairs comic `l`→`I` pronouns and ALL-CAPS `0`→`O` swaps, preserves valid unit/chapter tokens (`500yen`, `3am`, `Ch1`), collapses elongated comic cries (`NOOOOO!!` → `No!!`, `W-W-WHAAAAT?!` → `What?!`) during multi-language unchanged-echo retries, strips trailing NMT n-gram repetition loops cleanly, normalizes manga punctuation before SentencePiece encoding, raises NMT sentence split chunks to 260 chars, and adds bounded 12–16 bubble BYOK batching with resilient JSON array/object parsing.

### Fixed
- **Half-Page Translation Stall Elimination (5 State-Machine Fixes):**
  - Deferred `last_full_clean_sig` promotion (`pending_full_clean_sig`) until `is_final_wave` actually completes cleanly so interrupted multi-wave scans never lock a page half-translated.
  - Added automatic `incomplete_scan_retry` recovery whenever an NMT wave aborts mid-page or fails delivery.
  - Upgraded `is_final_wave` channel delivery from a single `250 ms` drop-on-timeout to bounded epoch-checked retries (`10 × 200 ms`).
  - Fixed `ScrollTracker::reconcile_scan_results_full` clearing `viewport_has_unscanned_gaps` even when `comp_shift_l1 > 24 px` or edge-clipped bubbles were deferred during the scan, and tightened post-scroll full re-snap cadence (`500 px` → `360 px`).
  - Increased follow-up Offline NMT wave batch size (`8` → `12`) to reduce multi-wave interruption windows on dense pages.
- **Ultra-Lite HTTP 429 MyMemory Fallback:** Fixed delimiter corruption and hardcoded `"en"` source detection on HTTP 429 by falling back per-item with automatic source-language detection.

## [1.2.0] - 2026-12-16

### Added
- **Per-Application WASAPI Process Loopback Isolation & Audio Output Picker:**
  - Added Windows 10 (Build 19041+) / Windows 11 **Process-Tree Isolated WASAPI Loopback** (`PROCESS_LOOPBACK_MODE_INCLUDE_TARGET_PROCESS_TREE`) capturing audio exclusively from a chosen application/window and its child audio processes (e.g., Chromium Audio Service), preventing Discord voice chat or background apps from bleeding into Whisper-Tiny ONNX live captions.
  - Added selectable Windows audio output device (`audio_device_id`) and active window/app picker (`audio_target_pid`, `audio_target_label`) in *Media, Games & Audio*, plus live Whisper ONNX download progress, spoken language auto-detection propagation, and 1-click Whisper model deletion.
- **Middle-Click Autoscroll (`⇕`) & Reading-Speed Cruise-Scan Engine:**
  - Added a Win32 Raw Input middle-click autoscroll (`⇕`) state machine (`src/capture/win_event.rs`) with automatic disarm on clicks, `Esc`, window focus change, or inactivity.
  - Added continuous reading-speed **cruise-scan** (`<= 420 px/s`, `>= 240 px` stride) so newly scrolling webtoon panels and articles translate smoothly while gliding without stopping the scroll, paired with incoming-edge half-clipped bubble filtering so cut-off text never produces garbled partial boxes.
- **Missing Windows OCR Pack Dashboard Warning Banner:**
  - Added a prominent warning banner at the top of the Desktop Control Center whenever `WinRT OCR` is selected without the matching Windows OCR language pack installed, providing 1-click **Switch to PaddleOCR**, **Copy Admin Install Command**, and **Languages & OCR** actions.

### Improved
- **Jitter-Free Integer-Snapped Scroll Engine (60–240+ Hz):**
  - Eliminated sub-pixel scroll tremble and shimmer by combining **integer-snapped `0.75 px` keyframe step hysteresis** (`quantize_keyframe_step`, `0.00 px` cumulative drift), **integer pixel snapping + dedup** in `IDCompositionVisual::SetOffsetX/Y`, and a **`< 1.5 px` post-scroll settle deadband**.
  - Added **time-normalized velocity gating** (`dt_ms / 16.67`) for 60–240+ Hz monitors, sustained slow-scroll locking, sparse-white-panel strip correlation, large-jump (`> 48 px`) incremental cross-checking against repeating-card harmonics, and static sidebar snap-back immunity.
  - Wired **in-flight OCR scroll tracking** (`need_scroll_tracking` even from empty panels) + **cumulative stale-NMT abort (`> 45%` viewport)** + fail-closed **2-VSync DWM cloak settle** (`wait_for_dwm_cloak_settle`) when `visible_in_capture` (Discord/OBS) is enabled.
- **ClearType-Free HLSL Color Consensus & Crisp Serif SWAR Upscaling:**
  - Upgraded `motion_and_color.hlsl` to a **16-bin 3-bin mode-cluster perimeter sampler** (preferring clean white/light paper over invading adjacent dark text lines) and a **12×6 interior ink consensus** rejecting 1px ClearType RGB fringes and minority footnote links while preserving genuine saturated colored headings (`>= 4.5:1` WCAG).
  - Upgraded the WinRT SWAR upscaler (`src/ocr/winrt.rs`) with **sharpened Hermite S-curve weights** and an **in-place L1 3-tap horizontal unsharp pass (`+0.375` edge boost)** so thin serif stems (`w`, `v`, `n`, `m`) stay sharp, and raised default `mask_opacity` to `1.0`.
- **Manga / Webtoon Speech-Bubble Cohesion & Same-Language Guard:**
  - Automatically detects and normalizes ALL-CAPS comic speech bubbles (tolerating up to 20% lowercase OCR noise & `İ`/`ı`), expands bubble merging up to 8 lines (`1.25×` leading) with neutral grayscale anti-aliasing tolerance, inserts clean spacing around tight em/en-dashes (`BADLANDS—I` → `badlands — I`), and repairs comic `1 → I` pronoun misreads.
  - Strengthened the Turkish-to-Turkish same-language guard (`src/lang_detect.rs`) in explicit `en → tr` mode to block Turkish UI labels, chat, and mixed Turkish+tech titles while still translating English manga words containing isolated `OCR: tr` `İ` glitches.

### Fixed
- Fixed redundant post-scroll `ScanFull` re-translation churn and blank partial-repaint flashes (`dirty_viewport_frac > 0.72`), preserved partially scrolled negative-`y` top-edge overlay boxes during clamping, reset stale `bg_color` when a post-scroll snap corrects `> 12 px`, aligned automatic `ScanRoi` OCR scale with `ScanFull`, and raised the worker result channel capacity (`bounded(16)`) with timeout protection on final waves.

## [1.1.0] - 2026-12-15

### Added
- **Universal Multi-Language Offline INT8 NMT (32 On-Demand Packs + 240 EN-Pivot Pairs = 272 Offline Pairs):**
  - Expanded offline ONNX translation from single-pair `en-tr` to **all 24 verified Firefox Translations / Bergamot Student INT8 SSRU packs** (`~34–56 MB` each: 15 `en → target` + 9 `src → en`) plus **8 compact Xenova Opus-MT INT8 packs** (`~101–110 MB` each: `tr-en`, `ja-en`, `ko-en`, `zh-en`, `ar-en`, `hi-en`, `sv-en`, `en-sv`), all verified against pinned **SHA-256** digests with pure-Rust `SpmUnigramTokenizer` (zero `tokenizer.json` RAM overhead).
  - **Automatic 2-Hop English Pivot (`src → en → dst`):** Automatically chains `X → EN` + `EN → Y` completely locally (e.g. `ja → en → tr` for offline manga, `ko → en → tr` for webtoons, `zh → en → tr`, `de → en → tr`, `ru → en → tr`, `tr → en → de/fr/es/ja/...`) with strictly bounded RAM (**max 1 active ONNX session** for direct 1-hop, **max 2** for 2-hop pivot) and CJK/RTL detokenization hygiene.
  - **1-Click Offline Pack Manager (`Languages & OCR`):** Browse, search (by ISO code, language name, or engine), filter (`All`, `Installed`, `Firefox INT8`, `Opus-MT INT8`, `EN → Target`, `Source → EN`), download with live byte/percentage progress, and remove individual packs on demand.
- **Discord & OBS Screen-Share Visibility Toggle (`visible_in_capture`):**
  - Added an optional toggle in *Settings & Hotkeys* (**Show Overlay on Screen Share (Discord / OBS)**) that switches the overlay window between `WDA_EXCLUDEFROMCAPTURE` (default, private) and `WDA_NONE` (visible to Discord/OBS viewers).
  - Uses an automatic 1-frame OCR cloak handshake (`160 ms` self-dirty suppression) when visible in capture so live OCR never self-captures its own rendered translation overlays.

### Improved
- **3.4×–5.6× Lower Active RAM Footprint:**
  - Enabled `session.use_env_allocators=1`, `session.disable_prepacking=1`, `session.set_denormal_as_zero=1`, zero-copy compact target vocabulary loading, post-load `K32EmptyWorkingSet`, early `ScanJob` frame buffer drop before NMT, and `45s` default `idle_unload_secs` (reclaiming working set to `~0.1 MB` when idle).
  - *Hide to Tray* now closes the Control Center window cleanly (`close()` instead of `hide()`), terminating `msedgewebview2.exe` immediately (~180–260 MB saved) while keeping the native Rust overlay active in the system tray.
  - Measured `--release` active working set dropped from **76.1 MB → 25.2 MB** on `en → tr` (12 blocks in `169 ms`), **21.9–36.5 MB** on multi-pair & 2-hop pivot (`de → en → tr`, `ja → en → tr`), and **114.6 MB** on direct `Opus-MT INT8 (tr → en)`.
- **Pixel-Flush Alignment & Zero-Jitter Box Locking:**
  - Aligned multi-line paragraphs flush to the top (`DWRITE_PARAGRAPH_ALIGNMENT_NEAR`) and single-line blocks centered (`CENTER`), tightened box padding to `(2.0–2.5, 1.0)`, and switched to borderless `0.99`-opaque color-matched fills so overlays blend cleanly over source text.
  - Added fuzzy geometry lock (`IoU >= 0.70` + `>= 80%` text similarity), background/foreground color preservation across rescans, and `180 ms` static dirty-rect debouncing to eliminate flicker and position drift on hover/cursor blinks.
- **Zero-Copy SWAR Bilinear WinRT OCR Upscaling:**
  - Replaced the 18 MB intermediate RGBA upscaling buffer with a direct packed-`u32` SWAR bilinear upscaler writing straight into the locked WinRT `SoftwareBitmap` buffer (`4/4` small 10–12 px lines detected in **27.1 ms**, `±0.5 px` accuracy).
- **License Clarity:**
  - Replaced the boilerplate `Yoyodyne, Inc. (http://example.com)` example notice line in `LICENSE` with the project's canonical `Required Notice`.

### Verified Benchmarks (`--release`, 6-core x86-64 + D3D11 GPU, Windows 11)
| Benchmark | Result |
| :--- | :--- |
| `Firefox INT8 (en → tr)` — 12 blocks | **169 ms** • **25.2 MB** active RAM |
| `Local INT8 Pivot (de → en → tr)` — 2 blocks | **528 ms** • **21.9 MB** active RAM |
| `Opus-MT INT8 (tr → en)` — direct | **114.6 MB** active RAM (SHA-256 verified) |
| `Local INT8 Pivot (ja → en → tr)` — mixed 2-hop | **22.1 MB** active RAM (Opus-MT + Firefox INT8) |
| SWAR Zero-Copy Small-Text OCR (`10–12 px`) | **4/4 lines** in **27.1 ms** (`±0.5 px`) |
| Workspace Quality Gate | **0 clippy warnings**, **66/66 unit + 9/9 live HW tests**, `LEAK_HITS=0` |

## [1.0.0] - 2026-12-14

### Added
- **Universal ≤1-Frame Hardware Scroll Engine (60–240+ Hz):** Dynamic-height 1px full-vertical 8-strip keyframe-anchored HLSL (`cs_5_0`) row-signature correlation with automatic long-scroll re-anchoring and zero-redraw DirectComposition `SetOffsetY` + 2-visual `IDCompositionRectangleClip` viewport clipping.
- **Fast Low-RAM Local INT8 NMT (`firefox-en-tr-int8`):** Switched default offline `EN → TR` backend to SHA-256 verified Firefox Translations / Bergamot Student INT8 SSRU ONNX (`~34.5 MB` download, `~76 MB` active RAM → `~0.1 MB` after 180s idle unload, `129–168 ms` per 12-block screen) with pure-Rust SentencePiece Unigram tokenizer, progressive `B = 4` streaming waves, and automatic long-paragraph sentence splitting.
- **Adaptive Small-Text WinRT OCR & Smart Auto-Language Selection:** Foreground client-area cropping, adaptive `1.45×–2.0×` upscaling + `16 px` edge-replicated padding with exact inverse coordinate mapping (`±0.5 px`), and non-target auto-OCR language prioritization.
- **Universal 19-Language Same-Language Guard (`src/lang_detect.rs`):** Prevents translating text already written in the selected target language across all 19 supported Latin and non-Latin languages while staying resilient to isolated OCR confusables.
- **Box Stability & Hysteresis Lock:** Wave-invariant precomputed neighbor bounds (`max_expand_w`/`max_expand_h`), `±5 px` OCR micro-jitter freezing on static/dirty scans, and full-paragraph enclosing dirty ROIs.
- **Automatic Hardware Profiler (`Auto-Tune for PC`):** Detects real monitor Hz (`EnumDisplaySettings`), physical CPU cores, DXGI GPU tier, and PerMonitorV2 DPI scaling automatically.
- **English Documentation & Wiki:** Complete English `README.md`, refreshed SVG diagrams, and 8-page technical Wiki (`wiki/`).

### Fixed
- Fixed a transitive dirty-rectangle cluster index bug (`cluster_dirty_rects`) that could panic under rapid partial repaints, added `panic = "unwind"` + `crash.log` diagnostics, and ensured duplicate preview ONNX sessions unload when live translation starts.

## [0.5.4] - 2026-12-13

### Added
- Add a searchable, scrollable target-language picker for all supported target languages.
- Explain online vs. offline language support and offer an explicit switch to Ultra-Lite when the selected pair is unsupported offline.

## [0.5.3] - 2026-12-13

### Fixed
- Ask to install a previously selected OCR model when it is missing at startup, and show a direct download action in the warning.
- Explain missing BYOK API keys separately and offer an immediate local EN→TR setup or key-free translator switch.
- Localize the missing PaddleOCR warning and stop asking users to reselect an engine that is already selected.

## [0.5.2] - 2026-12-12

### Fixed
- Report Google Translate HTTP 429 as a rate-limit error with a clear local setup action; surface live OCR and translation failures in the control center.
- Stop silently selecting an unavailable OCR backend: choosing PaddleOCR or MangaOCR prompts before downloading a missing model, then activates it after confirmation.
- Explain that the control-center window is excluded from OCR and provide a one-click hide action while the overlay is running.

### Added
- Add one-click English → Turkish offline setup that downloads English OCR and translation models, configures the matching engines, starts the overlay, and hides the control center.

## [0.5.1] - 2026-12-12

### Fixed
- Keep the selected translator fail-closed: unsupported Offline pairs or unavailable BYOK configuration no longer send text through Ultra-Lite.
- Detect the spoken language when Whisper source language is set to Auto Detect, and drain WASAPI packets while audio captions are disabled.
- Preserve overlay visibility and pause state when settings restart the engine; clear monitor-local capture regions when changing displays.
- Default missing configuration fields, prevent duplicate hotkeys, and serialize settings writes.

### Changed
- Publish releases only from version tags, so ordinary `main` pushes cannot rewrite an existing GitHub release.
- Clarify README setup, release workflow, and network behavior; remove the OPSEC release note.

## [0.5.0] - 2026-12-09

### Added
- **100% Local Live System Audio Captions (`Ctrl + Alt + A` / `--audio-captions`):** Pure-Rust Windows CoreAudio **WASAPI Loopback (`eRender`)** capture + 16 kHz linear resampler + RMS Voice Activity Detector (VAD) + 80-bin Slaney Log-Mel radix-2 FFT + SHA-256 pinned **Whisper-Tiny ONNX** (INT8 encoder + merged Q4 decoder, ~98 MB, 20s idle RAM unload) for real-time translation of subtitle-free movies, anime, and games.
- **Customizable Global Hotkeys & Hard Shutdown (`Ctrl + Alt + X`):** Persisted `hotkeys` config (`toggle`, `region`, `subtitle`, `audio`, `pause`, `rescan`, `quit`, `hard_shutdown`) with modifier-enforced validation, live key-recording buttons in Settings, one-click Reset Defaults, and an instant `< 1 ms` emergency Hard Shutdown kill switch.
- **Launch on Windows Startup (`HKCU\...\Run`):** Zero-admin Windows Startup registry toggle in Settings launching `velox-desktop.exe --minimized` silently in the system tray with zero WebView2 RAM overhead.
- **Redesigned 4-Tab Studio Desktop Control Center (`velox-desktop`):** Reorganized into *Overview*, *Media, Games & Audio*, *Languages & OCR*, and *Settings & Hotkeys* with live-glow hero card, quick active mode pills, 1-click Local Ollama offline presets (`qwen2.5:3b`, `gemma3:4b`, `llama3.2:3b`, `mistral:7b`), and 100% bilingual `Türkçe | English` coverage.
- **Official Windows Installer Bundles (NSIS `.exe` & `.msi`) in Release CI:** Upgraded `.github/workflows/release.yml` to build and publish Tauri NSIS/MSI installers alongside portable binaries and `SHA256SUMS.txt`.
- **Refreshed Studio SVG Assets & `CONTRIBUTING.md`:** Rebuilt `banner.svg`, `ui-preview.svg`, `architecture.svg`, and added `showcase.svg` plus contributor FFI guidelines in `CONTRIBUTING.md`.

### Fixed
- **`WinEventMotionMonitor` Restart State Isolation:** Deterministically resets process-global `ACCUM_DX/DY` and `LAST_HWND/X/Y` state on `start()` and `Drop` to prevent a stale 1-frame jump on Stop → Start restarts.

## [0.4.0] - 2026-12-09

### Added
- **Cinema & Fullscreen Game Subtitle Mode (`Ctrl + Alt + G` / `--subtitle-mode`):** Decouples OCR from continuous video/3D camera motion (`0.0%` HLSL flow GPU usage), polls the lower subtitle band every 200 ms, renders a stable high-contrast cinema backdrop, and merges centered 2-line movie subtitles into cohesive sentences.
- **Fullscreen `HWND_TOPMOST` Z-Order Lock:** Periodically re-asserts `SetWindowPos(HWND_TOPMOST, SWP_NOACTIVATE)` so borderless fullscreen games and video players cannot bury the overlay.
- **Bilingual Desktop UI (`Türkçe | English`) & Dynamic DirectWrite Locale/RTL:** Segmented `TR | EN` switcher, 1-click target language chips across 19 target languages (20 total with Auto Detect), BCP-47 DirectWrite locales (`ja-JP`, `zh-CN`, `zh-TW`, `ko-KR`, `ar-SA`, etc.), and automatic Arabic RTL rendering.
- **Streaming SHA-256 Model Download Verification:** Pinned SHA-256 digests for offline NMT ONNX files and Hugging Face LFS `X-Linked-Etag` SHA-256 checks for PP-OCRv5 & MangaOCR packs.

### Changed & Fixed
- **Conflict-Free Default Hotkeys:** Migrated defaults to `Ctrl + Alt + *` to avoid NVIDIA App / GeForce Experience and AMD Adrenalin `Alt + R` clashes.
- **WebView2 Destroy-on-Close-to-Tray:** Closing Settings while the live overlay runs destroys `msedgewebview2.exe` completely and recreates it on demand from the tray icon.
- **Multi-DPI (`125%` / `150%`) & Dual-Monitor Alignment:** Enforced `PerMonitorAwareV2` + `GetDpiForMonitor` in `list_monitors()`, matched DXGI outputs by physical `DesktopCoordinates`/`DeviceName`, added `Flush()` before `ReleaseFrame()`, full DXGI reset recovery, and overflow-free Turkish Manga/Webtoon bubble auto-expansion.

## [0.3.0] - 2026-12-09

### Added
- **Dedicated MangaOCR Furigana ONNX Engine:** Quantized `ViT (224×224) + 2-layer Japanese BERT` (`onnx-community/manga-ocr-base-ONNX`, ~111 MB) paired with PP-OCRv5 DBNet detection.
- **Interactive Region-Select Capture (`Ctrl + Alt + S`):** Native Win32 dimmed crosshair drag selector locking capture, optical flow, and OCR strictly to a chosen region.
- **Multi-Monitor Enumeration & Selector UI:** `EnumDisplayMonitors` physical coordinate discovery and per-monitor overlay placement.

## [0.2.0] - 2026-12-09

### Added
- **Manga Vertical RTL Mode:** Right-to-left vertical CJK column clustering per speech bubble with automatic horizontal bubble widening.
- **Context-Aware BYOK Translator:** DeepL Free/Pro, Google Gemini (`x-goog-api-key` header), OpenAI-compatible APIs, and local Ollama with 0–12 line rolling dialogue memory and write-only masked secret storage (`secrets.json`).
- **PaddleOCR PP-OCRv5 ONNX Backend:** DBNet detection, automatic 90° CCW vertical rotation, and SVTR greedy CTC decoding.

## [0.1.0] - 2026-12-09

### Added
- **Zero-Feedback In-Place Overlay:** DirectComposition + Direct2D/DirectWrite premultiplied-alpha renderer with `WDA_EXCLUDEFROMCAPTURE`, HLSL perimeter color sampling, WCAG 4.5:1 contrast guard, and binary-search font auto-fit.
- **3-Layer Hybrid Scroll Tracking:** Win32 `SetWinEventHook`, DXGI `GetFrameMoveRects`, and D3D11 HLSL 16×16 SAD optical flow with 95 ms velocity gate.
- **Dual-Engine Low-RAM Translation:** `Ultra-Lite` (~16 MB RAM, 20 languages) and `Offline` ONNX INT8+Q4 (20s idle working-set eviction down to ~0.1 MB).
- **Zero-FPS-Impact Design:** Event-driven dirty rendering (0% idle GPU), Windows EcoQoS, and automatic WARP software fallback.
