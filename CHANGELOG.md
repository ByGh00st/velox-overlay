# Changelog

All notable changes to **Velox Overlay** are documented in this file.

## [0.4.0] - 2026-12-09

### Added
- **Cinema & Fullscreen Game Subtitle Mode (`Ctrl + Alt + G` / `--subtitle-mode`):** Decouples OCR from continuous video/3D camera motion (`0.0%` HLSL flow GPU usage), polls the lower subtitle band (or custom `Ctrl + Alt + S` region) every 200 ms, renders a stable high-contrast dark cinema backdrop, and merges centered 2-line movie subtitles into cohesive sentences.
- **Fullscreen `HWND_TOPMOST` Z-Order Lock:** Periodically re-asserts `SetWindowPos(HWND_TOPMOST, SWP_NOACTIVATE)` so borderless fullscreen games and video players cannot bury the translation overlay without stealing input focus.
- **100% Bilingual Desktop UI (`Türkçe | English`):** Full i18n dictionary across all tabs, BYOK settings, model downloads, system tray menus, and overlay status pills, with a segmented `Türkçe | English` switcher persisted in `config.json` (`ui_lang`).
- **1-Click Multi-Target Language Switching & Dynamic DirectWrite Locale/RTL:** Quick target-language chips across 19 target languages (20 total with Auto Detect), per-language `Set Target` / `Set Source` actions, authentic BCP-47 DirectWrite locales (`ja-JP`, `zh-CN`, `zh-TW`, `ko-KR`, `ar-SA`, `de-DE`, `tr-TR`, etc.), and automatic Arabic RTL layout (`DWRITE_READING_DIRECTION_RIGHT_TO_LEFT`).
- **Streaming SHA-256 Model Download Verification:** Pinned SHA-256 verification for offline ONNX NMT weights and Hugging Face LFS `X-Linked-Etag` SHA-256 verification for PP-OCRv5 & MangaOCR downloads before atomic rename.
- **Automated Windows Release Workflow (`.github/workflows/release.yml`):** Tag-triggered GitHub Actions builder publishing `velox-desktop-windows-x64.exe`, `velox-overlay-cli-windows-x64.exe`, portable `.zip`, and `SHA256SUMS.txt`.

### Changed & Fixed
- **Conflict-Free Global Hotkeys:** Migrated all shortcuts to `Ctrl + Alt + T / S / G / P / R / Q` to eliminate clashes with NVIDIA App / GeForce Experience (`Alt + R`), AMD Adrenalin (`Alt + R`), and application menu accelerators.
- **WebView2 Destroy-on-Close-to-Tray:** Closing the Settings window while the live overlay runs now destroys `msedgewebview2.exe` completely (reclaiming WebView RAM) and recreates it on demand from the tray icon.
- **Multi-DPI (`125%` / `150%`) & Dual-Monitor Alignment:** Enforced `PerMonitorAwareV2` and `GetDpiForMonitor` inside `list_monitors()`, exposed `dpi_scale` in the UI, and matched DXGI outputs by physical `DesktopCoordinates` / `DeviceName` instead of raw GPU port index.
- **DXGI / DirectComposition Driver Synchronization:** Added `ID3D11DeviceContext::Flush()` before `ReleaseFrame()`, full driver reset recovery (`DXGI_ERROR_DEVICE_REMOVED` / `DEVICE_RESET` / `SESSION_DISCONNECTED`), and graceful `DXGI_STATUS_OCCLUDED` / `DXGI_ERROR_WAS_STILL_DRAWING` + `Commit()` handling.
- **Overflow-Free Manga/Webtoon Bubble Fitting:** Long agglutinative translations (e.g. Turkish in narrow speech bubbles) now auto-expand gently within screen bounds when `min_font_size` is reached, preventing clipped lines.
- **Hero Banner & Documentation Sync:** Resolved SVG pill overlap in `banner.svg`, aligned `architecture.svg` with Triple OCR + Triple NMT, fixed README anchor links, and enriched `unsafe` Win32/DXGI/DirectComposition FFI comments.

## [0.3.0] - 2026-12-09

### Added
- **Dedicated MangaOCR Furigana ONNX Engine:** Quantized `ViT (224×224) + 2-layer Japanese BERT` (`onnx-community/manga-ocr-base-ONNX`, ~111 MB) paired with PP-OCRv5 DBNet detection for dense furigana, brush fonts, and screentone manga bubbles.
- **Interactive Region-Select Capture (`Ctrl + Alt + S`, formerly `Alt + S`):** Native Win32 dimmed crosshair drag selector locking capture, optical flow, and OCR strictly to a chosen manga panel or game dialogue box, with one-click reset to full screen.
- **Multi-Monitor Enumeration & Selector UI:** `EnumDisplayMonitors` physical coordinate discovery, per-monitor `OverlayWindow::create_for_monitor`, and visual monitor switcher cards in Tauri v2.

## [0.2.0] - 2026-12-09

### Added
- **Manga Vertical RTL Mode:** Right-to-left vertical CJK column clustering per speech bubble with automatic horizontal bubble widening for readable output.
- **Context-Aware BYOK Translator:** DeepL Free/Pro, Google Gemini (`x-goog-api-key` header), OpenAI-compatible APIs, and local Ollama with configurable 0–12 line rolling dialogue memory and write-only masked secret storage (`secrets.json`).
- **PaddleOCR PP-OCRv5 ONNX Backend:** DBNet detection, automatic 90° CCW vertical rotation, and SVTR greedy CTC decoding with one-click language-pack download.

## [0.1.0] - 2026-12-09

### Added
- **Zero-Feedback In-Place Overlay:** DirectComposition + Direct2D/DirectWrite premultiplied-alpha renderer with `WDA_EXCLUDEFROMCAPTURE`, HLSL perimeter color sampling, WCAG 4.5:1 contrast guard, and binary-search font auto-fit.
- **3-Layer Hybrid Scroll Tracking:** Win32 `SetWinEventHook` foreground window drag tracking, DXGI `GetFrameMoveRects`, and D3D11 HLSL Compute Shader 16×16 SAD optical flow with a 90 ms velocity gate.
- **Dual-Engine Low-RAM Translation:**
  - `Ultra-Lite` mode (~16 MB total RAM, 0% CPU burst, single-request batched keep-alive, 20 languages).
  - `Offline` mode (local ONNX `opus-mt-tc-big-en-tr` INT8 encoder + merged Q4 decoder with disabled memory arena, disabled thread spinning, and 20s idle working-set eviction down to ~0.1 MB).
- **Zero-FPS-Impact Design:** Event-driven dirty rendering (0% GPU when screen is steady), Windows EcoQoS + `THREAD_PRIORITY_BELOW_NORMAL` scheduling, and automatic WARP software fallback for legacy GPUs.
- **Multi-Language Module:** 20-language catalog (19 target languages + Auto Detect), Unicode script-aware filtering (Latin, Cyrillic, Japanese, Chinese, Korean, Arabic, Greek, Devanagari), and Windows WinRT OCR pack detection.
- **Modern Tauri v2 Desktop Control Center (`velox-desktop`):** Clean light/dark UI (Overview, Languages & OCR, Performance & Settings) with strict CSP and least-privilege IPC.
