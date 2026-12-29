# Velox Overlay Wiki

Welcome to the official technical documentation for **Velox Overlay** — a hardware-agnostic Windows 10/11 native Rust screen, subtitle, manga, and live local audio translator.

## Wiki Pages

| Guide | What You Will Find |
| :--- | :--- |
| **[Codebase & Architecture Guide](../docs/CODEBASE_GUIDE.md)** | Developer map of every module in `src/`, `src-tauri/`, and `ui/`, 5-thread concurrency diagram, frame lifecycle, and where-to-edit guide |
| **[Architecture & Pipeline](Architecture-and-Pipeline.md)** | `WDA_EXCLUDEFROMCAPTURE` (+ 2-VSync OBS/Discord cloak), 1px 8-strip keyframe HLSL flow with integer-snapped `0.75 px` hysteresis, middle-click autoscroll (`⇕`) & cruise-scan, ClearType-free HLSL color consensus, and hysteresis box locking |
| **[Translation Engines & Models](Translation-Engines-and-Models.md)** | **32 on-demand INT8 ONNX packs** (`24 Firefox INT8` + `8 Opus-MT INT8`) + **240 EN-pivot pairs = 272 offline pairs** (`~22–36 MB` active RAM), Fast Online Ultra-Lite, Context-Aware BYOK / Local Ollama, SHA-256 verification, and strengthened universal 19-language same-language guard |
| **[OCR & Language Support](OCR-and-Language-Support.md)** | Sharpened Hermite + unsharp SWAR WinRT OCR upscaling + `16 px` border padding, missing Windows OCR pack dashboard banner, PaddleOCR PP-OCRv5 ONNX, MangaOCR ViT+BERT ONNX, and all 20 supported languages (CJK & Arabic RTL) |
| **[Games, Movies & Live Audio](Games-Movies-and-Audio.md)** | Borderless fullscreen `HWND_TOPMOST`, Cinema/Game Subtitle Mode (`Ctrl+Alt+G`), **per-application isolated WASAPI Process Loopback** + Whisper-Tiny ONNX (`Ctrl+Alt+A`), and upgraded Manga/Webtoon speech-bubble mode |
| **[Configuration & Hotkeys](Configuration-and-Hotkeys.md)** | Automatic Hardware Profile tuning, complete `config.json` reference (including per-app audio loopback & output device selection), multi-monitor PerMonitorV2 DPI support, and customizable global hotkeys |
| **[Troubleshooting & FAQ](Troubleshooting-and-FAQ.md)** | Missing Windows OCR pack banner & pack installation, HTTP 429 rate-limit handling, DRM & exclusive fullscreen guidance, WARP software GPU fallback, and crash diagnostics |

## Quick Links

- **Repository:** [ByGh00st/velox-overlay](https://github.com/ByGh00st/velox-overlay)
- **Latest Releases & Checksums:** [GitHub Releases](https://github.com/ByGh00st/velox-overlay/releases/latest)
- **License:** [PolyForm Noncommercial License 1.0.0](https://github.com/ByGh00st/velox-overlay/blob/main/LICENSE)
