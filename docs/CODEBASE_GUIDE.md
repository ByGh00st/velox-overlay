# Velox Overlay — Codebase & Architecture Guide

This guide explains how **Velox Overlay** is organized, how threads and channels cooperate at runtime, how a screen frame turns into a rendered translation overlay, and where to edit when adding features or fixing bugs.

---

## 1. Repository Layout

The workspace has three layers:

1. **Core Rust Library & Headless CLI (`src/`)**: Screen capture, GPU optical flow, OCR, text merging, translation engines, audio captions, and DirectComposition rendering. Builds both the library (`velox_overlay`) and the standalone CLI (`velox-overlay.exe`).
2. **Tauri v2 Desktop Host (`src-tauri/`)**: Thin native wrapper exposing `OverlayController` over Tauri IPC commands, managing the system tray, diagnostic log file toggle, and WebView2 teardown on close.
3. **Desktop Control Center UI (`ui/`)**: React 19 + strict TypeScript + Vite 4-tab settings and telemetry dashboard (bilingual EN/TR).

```text
velox-overlay/
├── src/
│   ├── lib.rs                      # Crate root & module overview
│   ├── main.rs                     # CLI flags (--mode, --from, --to, --subtitle-mode, --check-env)
│   ├── app/                        # 5-thread runtime orchestrator (mod, capture_loop, worker, context, helpers, tests)
│   ├── controller.rs               # Thread-safe OverlayController shared with Tauri IPC
│   ├── config.rs                   # AppConfig, GlossaryEntry, config.json persistence & sanitization
│   ├── cache.rs                    # L1 xxh3_64 whitespace-normalized LRU translation cache
│   ├── types.rs                    # RectF, RgbaColor (WCAG contrast), MotionVector, TextBlock, OverlayScene
│   ├── lang.rs                     # 20-language catalog, Unicode script classifier, DirectWrite locales
│   ├── lang_detect/                # Universal 19-language same-language guard (mod, tables, tests)
│   ├── logging.rs                  # Local Win32 wall-clock timestamp formatter & target-scoped EnvFilter presets
│   ├── hotkeys.rs                  # Global shortcut parsing, normalization, and Ctrl+Alt+* defaults
│   ├── hardware.rs                 # CPU/GPU/RAM/refresh-rate auto-profiler
│   ├── autostart.rs                # HKCU\...\Run Windows startup toggle
│   ├── ort_env.rs                  # Process-wide shared ONNX Runtime environment singleton
│   ├── error.rs                    # Typed error hierarchy (AppError, CaptureError, OcrError, TranslateError, RenderError)
│   ├── capture/
│   │   ├── dxgi.rs                 # IDXGIOutputDuplication capture & persistent CPU staging readback
│   │   ├── gpu_flow/               # D3D11 compute shader host (mod, aggregation, tests)
│   │   ├── shaders/
│   │   │   └── motion_and_color.hlsl # cs_5_0 optical flow & ClearType-free color consensus shaders
│   │   ├── tracker/                # ScrollTracker: document-space block tracking, hysteresis, gap guards (mod, tests)
│   │   ├── win_event.rs            # Raw Input scroll/autoscroll (⇕) & editable focus exclusions
│   │   └── monitors.rs             # Multi-monitor geometry & PerMonitorAwareV2 DPI helpers
│   ├── ocr/
│   │   ├── mod.rs                  # OcrBackend trait contract
│   │   ├── winrt.rs                # Windows WinRT OCR (banded 2.0x SWAR upscale, dark-theme inversion)
│   │   ├── onnx_ocr/               # PaddleOCR PP-OCRv5 ONNX (mod, preprocess, postprocess, tests)
│   │   ├── manga_ocr.rs            # MangaOCR ViT+BERT ONNX (bubble clustering + 224x224 aspect letterbox)
│   │   └── merger/                 # Paragraph/RTL-bubble grouping, color probe, filters (mod, color_probe, filters, tests)
│   ├── translate/
│   │   ├── mod.rs                  # Translator trait, CachedTranslator, GlossaryTranslator
│   │   ├── marian_onnx/            # Local Firefox/Opus-MT INT8 ONNX + 2-hop EN pivot (mod, text, tests)
│   │   ├── ultra_lite.rs           # Low-RAM HTTPS batch translator + MyMemory 429 per-item fallback
│   │   ├── byok.rs                 # DeepL / Gemini / OpenAI / Ollama with page context, glossary & ring buffer
│   │   └── downloader.rs           # Atomic .part model downloads with pinned SHA-256 / LFS ETag checks
│   ├── overlay/
│   │   ├── window.rs               # Transparent click-through HWND + WDA_EXCLUDEFROMCAPTURE / OBS cloak
│   │   ├── renderer/               # DirectComposition 2-visual tree, DirectWrite auto-fit (mod, layout, tests)
│   │   └── region_selector.rs      # Interactive Ctrl+Alt+S screen region picker
│   └── audio/
│       ├── wasapi.rs               # System & per-process-tree WASAPI loopback capture + 16 kHz VAD
│       ├── mel.rs                  # 80-bin Whisper log-mel FFT spectrogram extractor
│       └── whisper_onnx.rs         # Local Whisper-Tiny ONNX encoder/decoder STT
├── src-tauri/
│   ├── src/main.rs                 # Tauri v2 IPC commands, system tray, WebView teardown
│   └── src/diagnostic_log.rs       # Local-time persistent rotating diagnostic log file writer (opt-in)
├── ui/src/
│   ├── App.tsx                     # 4-tab Control Center UI (Live, Languages & OCR, Modes, Settings)
│   ├── types/ipc.ts                # TypeScript mirrors of Rust DTOs and AppConfig
│   ├── lib/ipc.ts                  # Tauri invoke() bridge with browser preview fallback
│   └── lib/browserFallback.ts      # Standalone Vite dev preview mock when outside Tauri
├── tests/
│   └── live_hardware_and_nmt.rs    # Hardware GPU, DirectComposition, OCR, and NMT integration suite
└── wiki/                           # User-facing feature, model, hotkey, and troubleshooting guides
```

---

## 2. Concurrency Model (5-Thread Architecture)

Velox isolates slow OCR/NMT compute from 60–240+ Hz frame tracking and rendering so scrolling stays smooth regardless of translation latency.

```mermaid
flowchart LR
    WE["WinEvent / Raw Input Thread<br/>(capture::win_event)"] -->|scroll delta & focus rects| CAP
    WAS["WASAPI Loopback Thread<br/>(audio::wasapi)"] -->|audio_tx: bounded 2<br/>16 kHz PCM utterances| WRK
    CAP["Capture & Flow Thread<br/>(app::capture_and_track_loop)<br/>DXGI + HLSL Flow + ScrollTracker"] -->|job_tx: bounded 1<br/>ScanJob BGRA| WRK["OCR + NMT + Whisper Worker<br/>(app::ocr_nmt_worker_loop)"]
    WRK -->|res_tx: bounded 16<br/>ScanResult waves| CAP
    WRK -.->|incomplete_scan_retry<br/>AtomicBool| CAP
    CAP -->|scene_slot + scroll_visual_offset<br/>+ Condvar wake| UI["UI / Render Thread<br/>(overlay::window + renderer)<br/>HWND + DirectComposition"]
    WRK -->|audio_caption_slot<br/>+ Condvar wake| UI
```

### Strict Thread-Affinity Rules

- **UI / Render Thread**: Exclusive owner of `OverlayWindow` (`HWND`), `IDCompositionDevice`, `ID2D1DeviceContext`, and `IDWriteFactory`. Never runs OCR, NMT, or network I/O. Sleeps on a `Condvar` when idle (`0.0%` GPU).
- **Capture / Flow Thread**: Exclusive owner of `DxgiDuplicator` and `GpuFlowEngine` (`ID3D11Device`). Runs `ScrollTracker`, clean-frame verification, and OBS/Discord cloak handshakes.
- **OCR / NMT Worker Thread**: Exclusive owner of active `OcrBackend`, `CachedTranslator`, and optional `WhisperOnnxRecognizer`. Unloads idle ONNX sessions after `idle_unload_secs` and trims working-set memory via `K32EmptyWorkingSet`.

---

## 3. End-to-End Frame Lifecycle

### Stage 1: Clean Pixel Capture & Scroll Lock (`capture/`)
1. `DxgiDuplicator::acquire_frame` wakes when DWM updates the desktop.
   - Default mode sets `WDA_EXCLUDEFROMCAPTURE` so the overlay is invisible to DXGI (zero self-capture, zero flicker).
   - OBS/Discord capture mode (`visible_in_capture: true`) uses `WDA_NONE` and performs a 2-VSync fail-closed cloak handshake (`wait_for_dwm_cloak_settle`) right before reading OCR pixels.
2. During active scroll, `GpuFlowEngine` computes 1px 8-strip keyframe-anchored correlation (`motion_and_color.hlsl`) and publishes `(total_scroll_x, total_scroll_y)` to the UI thread, which calls `IDCompositionVisual::SetOffsetX2/Y2` + `Commit()` (`< 0.05 ms`, zero redraws).
3. `ScrollTracker::on_frame_with_scroll_activity` decides `Skip`, `ScanRoi(rect)`, or `ScanFull`.
4. Before dispatching a scan, `CleanFrameSignature` verifies whether the underlying pixels actually changed so DWM `Present()` echoes never trigger redundant OCR loops.

### Stage 2: OCR & Layout Merging (`ocr/`)
1. Selected backend reads physical-pixel lines:
   - **WinRT (`winrt.rs`)**: Banded `2.0x` SWAR Hermite upscaling + `16 px` edge-replicated padding + automatic dark-theme luminance inversion.
   - **PaddleOCR (`onnx_ocr/`)**: Auto-trimmed overlapping high-res DBNet tiles (`det_v5_mobile.onnx` or optional `det_v5.onnx`) + pre-SVTR visual signal filtering + width-bucketed SVTR batching + adaptive retry pass (polarity inversion for white-on-black manga boxes, wider padding for stylized fonts, upright orientation check for vertical CJK).
   - **MangaOCR (`manga_ocr.rs`)**: Clusters adjacent DBNet detections into whole speech-bubble regions (`cluster_dbnet_boxes_into_manga_bubbles`) before `224x224` aspect-preserving ViT + BERT decoding.
   - **Hybrid (`onnx_ocr::HybridOcrBackend`)**: WinRT base pass supplemented with PaddleOCR for small/missed text.
2. `ocr::merger::merge_lines_to_blocks_with_frame_and_sfx_traced` converts raw lines into clean `TextBlock`s:
   - Clusters horizontal paragraphs or right-to-left vertical CJK manga bubbles while respecting visual panel/bubble dividers.
   - Normalizes comic ALL-CAPS, repairs common OCR confusions (`l'm` / `l don't` → `I`, `D0N'T` → `DON'T`, `1 am` → `I am`, Turkish `ı`/`İ` artifacts).
   - Filters already-target-language text (`lang_detect::is_already_target_language`) and optional standalone SFX (`is_standalone_manga_sfx` when `manga_mode && !translate_sfx`).
   - Raycasts interior speech-bubble walls (`probe_manga_bubble_bounds`) and samples clean-frame `(bg_color, fg_color)` directly from the immutable BGRA capture buffer.

### Stage 3: Translation, Glossary & Streaming Waves (`translate/` + `app/worker.rs`)
1. The active backend (`MultiPairOfflineTranslator`, `UltraLiteTranslator`, or `ContextAwareByokTranslator`) is wrapped by:
   - `GlossaryTranslator`: Resolves exact single-bubble glossary matches immediately and enforces series/character terms across all engines (including 100% Offline INT8).
   - `CachedTranslator`: Resolves L1 `xxh3_64` hits in `< 0.01 ms`.
2. Cache misses are prioritized (right-page top-to-bottom in RTL manga spreads; center viewport first on normal pages) and decoded in streaming waves:
   - **Offline**: Wave 1 = `4` blocks (fast first paint), subsequent waves = `12` blocks. Repetition loops are trimmed (`trim_trailing_ngram_repetition`), manga punctuation is normalized before SentencePiece encoding, and long blocks split at `<= 260` chars on sentence boundaries.
   - **UltraLite**: Batched HTTPS with `[[[VX9]]]` delimiter; HTTP 429 falls back per-item to MyMemory with automatic source-language detection.
   - **BYOK / Ollama**: Bounded 12–16 bubble batches with page-level manga prompt, rolling context ring buffer, glossary injection, and resilient JSON array/object parsing.
3. Unchanged echoes are retried once with normalized comic cues (de-stuttering `W-W-WHAAAAT?!` → `What?!`, collapsing `NOOOOO!!` → `No!!`).

### Stage 4: Anti-Half-Page Completion Invariants (`app/capture_loop.rs` + `capture/tracker/`)
To ensure a page never stalls half-translated after Wave 1:
- **Deferred Clean-Signature Promotion**: `pending_full_clean_sig` is promoted to `last_full_clean_sig` **only** when `is_full_viewport_scan && is_final_wave` completes cleanly with minimal scroll tail (`<= 24 px`) and no dropped edge-clipped blocks.
- **Reliable Final-Wave Delivery & Recovery**: `is_final_wave` retries channel delivery up to 2 s (`10 × 200 ms`). If a multi-wave scan is interrupted or fails to deliver its final wave, `incomplete_scan_retry` arms automatically so the capture thread triggers a clean completion pass once idle.
- **Gap Preservation**: `ScrollTracker::reconcile_scan_results_full` keeps `viewport_has_unscanned_gaps = true` whenever `comp_shift_l1 > 24.0` or edge-clipped bubbles (`deferred_bottom_frontier` / `deferred_top_frontier`) were deferred.

### Stage 5: Overlay Rendering (`overlay/renderer/`)
- Two-pass draw order: **all replacement masks first**, then **all translated glyphs** (prevents adjacent boxes from erasing neighboring text).
- When `manga_mode` has measured `bubble_bounds`, masks use smooth oval/capsule rounding (`manga_oval_corner_radius`) clamped strictly inside the bubble walls, paired with `SemiBold` DirectWrite typography and binary-searched auto-fit font sizing.

---

## 4. Quick Map: Where to Edit

| Goal | Primary Files |
| :--- | :--- |
| Fix missed/misread text or adjust OCR preprocessing | `src/ocr/winrt.rs`, `src/ocr/onnx_ocr/`, `src/ocr/manga_ocr.rs` |
| Fix bubble/paragraph grouping, comic OCR repair, or SFX filter | `src/ocr/merger/`, `src/lang_detect/` |
| Improve offline NMT tokenization, chunking, or repetition handling | `src/translate/marian_onnx/`, `src/translate/downloader.rs` |
| Adjust UltraLite batching or BYOK/Ollama prompts & JSON parsing | `src/translate/ultra_lite.rs`, `src/translate/byok.rs`, `src/translate/mod.rs` |
| Fix half-page stops, scroll lag, or rescan timing | `src/app/`, `src/capture/tracker/`, `src/capture/gpu_flow/` |
| Change overlay masks, font weight, or bubble fitting | `src/overlay/renderer/`, `src/overlay/window.rs` |
| Adjust diagnostic logging format, local time, or rotation | `src/logging.rs`, `src-tauri/src/diagnostic_log.rs` |
| Add a new persisted setting or UI control | `src/config.rs` → `src/controller.rs` → `ui/src/types/ipc.ts` → `ui/src/lib/browserFallback.ts` → `ui/src/App.tsx` |

---

## 5. Build, Docs & Verification Commands

```powershell
# Generate and open Rust API documentation
cargo doc --no-deps --lib --open

# Fast compile check across workspace + Tauri desktop host
cargo check --manifest-path src-tauri\Cargo.toml

# Run Rust unit + live OCR/GPU test suite
cargo test --lib

# Typecheck and bundle the React/TypeScript Control Center UI
npm.cmd --prefix ui run build
```
