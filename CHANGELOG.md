# Changelog

## [0.3.0] - 2026-12-09

### Added
- **Dedicated MangaOCR Furigana ONNX Engine:** Quantized `ViT (224×224) + 2-layer Japanese BERT` (`onnx-community/manga-ocr-base-ONNX`, ~111 MB) paired with PP-OCRv5 DBNet detection for dense furigana, brush fonts, and screentone manga bubbles.
- **Interactive Region-Select Capture (`Alt + S`):** Native Win32 dimmed crosshair drag selector locking capture, optical flow, and OCR strictly to a chosen manga panel or game dialogue box, with one-click reset to full screen.
- **Multi-Monitor Enumeration & Selector UI:** `EnumDisplayMonitors` physical coordinate discovery, per-monitor `OverlayWindow::create_for_monitor`, and visual monitor switcher cards in Tauri v2.

## [0.2.0] - 2026-12-09

### Added
- **Manga Vertical RTL Mode:** Right-to-left vertical CJK column clustering per speech bubble with automatic horizontal bubble widening for readable Turkish output.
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
- **Multi-Language Module:** 20-language catalog, Unicode script-aware filtering (Latin, Cyrillic, Japanese, Chinese, Korean, Arabic, Greek, Devanagari), and Windows WinRT OCR pack detection.
- **Modern Tauri v2 Desktop Control Center (`velox-desktop`):** Clean light/dark UI (Overview, Languages & OCR, Performance & Settings) with strict CSP and least-privilege IPC.
