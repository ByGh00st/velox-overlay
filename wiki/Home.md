# Velox Overlay Wiki

Welcome to the official technical documentation for **Velox Overlay** — a hardware-agnostic Windows 10/11 native Rust screen, subtitle, manga, and live local audio translator.

## Wiki Pages

| Guide | What You Will Find |
| :--- | :--- |
| **[Architecture & Pipeline](Architecture-and-Pipeline.md)** | `WDA_EXCLUDEFROMCAPTURE` zero-feedback loop, 1px 8-strip keyframe HLSL flow, zero-redraw DirectComposition hardware scroll, viewport clipping, and hysteresis box locking |
| **[Translation Engines & Models](Translation-Engines-and-Models.md)** | Local-First Firefox/Bergamot INT8 SSRU ONNX (`~76 MB` active RAM), Fast Online Ultra-Lite, Context-Aware BYOK / Local Ollama, SHA-256 verification, and the universal 19-language same-language guard |
| **[OCR & Language Support](OCR-and-Language-Support.md)** | Adaptive small-text WinRT OCR upscaling + `16 px` border padding, PaddleOCR PP-OCRv5 ONNX, MangaOCR ViT+BERT ONNX, and all 20 supported languages (CJK & Arabic RTL) |
| **[Games, Movies & Live Audio](Games-Movies-and-Audio.md)** | Borderless fullscreen `HWND_TOPMOST`, Cinema/Game Subtitle Mode (`Ctrl+Alt+G`), 100% local WASAPI Loopback + Whisper-Tiny ONNX (`Ctrl+Alt+A`), and Manga/Webtoon mode |
| **[Configuration & Hotkeys](Configuration-and-Hotkeys.md)** | Automatic Hardware Profile tuning, complete `config.json` reference, multi-monitor PerMonitorV2 DPI support, and customizable global hotkeys |
| **[Troubleshooting & FAQ](Troubleshooting-and-FAQ.md)** | Installing Windows OCR packs, HTTP 429 rate-limit handling, DRM & exclusive fullscreen guidance, WARP software GPU fallback, and crash diagnostics |

## Quick Links

- **Repository:** [ByGh00st/velox-overlay](https://github.com/ByGh00st/velox-overlay)
- **Latest Releases & Checksums:** [GitHub Releases](https://github.com/ByGh00st/velox-overlay/releases/latest)
- **License:** [PolyForm Noncommercial License 1.0.0](https://github.com/ByGh00st/velox-overlay/blob/main/LICENSE)
