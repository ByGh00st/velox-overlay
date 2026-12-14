# Changelog

All notable changes to **Velox Overlay** are documented in this file.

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
