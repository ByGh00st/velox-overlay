<div align="center">
  <img src="docs/assets/banner.svg" alt="Velox Overlay Banner" width="100%" />

  <br />
  <br />

  ![Platform](https://img.shields.io/badge/Platform-Windows%2010%202004%2B%20%2F%2011-0078D4?style=flat-square&logo=windows)
  ![Rust](https://img.shields.io/badge/Rust-2024%20Edition-DEA584?style=flat-square&logo=rust)
  ![Tauri](https://img.shields.io/badge/UI-Tauri%20v2%20%2B%20React%2019-24C8DB?style=flat-square&logo=tauri)
  ![RAM](https://img.shields.io/badge/RAM%20(Ultra--Lite)-~16%20MB-10B981?style=flat-square)
  ![GPU Idle](https://img.shields.io/badge/Idle%20GPU-0.0%25-2563EB?style=flat-square)
  ![License](https://img.shields.io/badge/License-MIT-6366F1?style=flat-square)

  <p>
    <strong>Velox Overlay</strong> translates on-screen text directly in place—matching the original background and text contrast—while staying locked to scrolling pages and moving windows with near-zero RAM and zero idle FPS impact.
  </p>

  <p>
    <a href="#honest-comparison-with-existing-tools">Honest Comparison</a> •
    <a href="#how-it-works">Architecture</a> •
    <a href="#measured-performance">Benchmarks</a> •
    <a href="#quick-start">Quick Start</a> •
    <a href="#current-limitations-honest-trade-offs">Limitations</a>
  </p>
</div>

---

## Desktop Control Center

Clean, modern Windows 11 desktop interface built with **Tauri v2 + React 19 + strict TypeScript** (light & dark themes), while the actual screen overlay renders natively in **Rust + DirectComposition + Direct2D/DirectWrite** so there is zero WebView overhead on your screen.

<div align="center">
  <img src="docs/assets/ui-preview.svg" alt="Velox Overlay Desktop UI Preview" width="92%" />
</div>

---

## Honest Comparison with Market Alternatives (Paid & Open-Source)

There are both paid commercial and open-source screen translators on Windows. Here is an **honest, no-hype comparison** of where Velox Overlay wins and where existing tools are still stronger:

| Feature / Metric | **Velox Overlay** *(MIT)* | **Gaminik / Screen Translator Pro** *(Paid)* | **Translumo** *(OSS)* | **LunaTranslator** *(OSS)* | **YomiNinja** *(OSS)* | **DeepL Pro Desktop** *(Paid)* |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Price** | **Free / MIT** | Paid / Subscription | Free | Free | Free | Paid / Subscription |
| **Stack** | Rust + D3D11/DComp + Tauri v2 | C++ / .NET / Cloud | C# (.NET) | Python + Qt | Electron + Node | Native / Electron |
| **In-place text replacement** *(paints over text with matched BG)* | **Yes** | Yes *(mostly static/region)* | No *(subtitle box)* | Partial *(floating box)* | Partial *(overlay boxes)* | No *(popup window)* |
| **Scroll-locked motion tracking** *(HLSL flow + DWM + WinEvent)* | **Yes** | No | No | No | No | No |
| **Self-capture loop immunity** (`WDA_EXCLUDEFROMCAPTURE`) | **Yes** *(0 flicker)* | Partial | N/A | N/A | Partial | N/A |
| **Typical RAM footprint** | **~16 MB** *(CLI)* / **~45 MB** *(GUI)* | ~150–400 MB | ~250–900 MB | ~200–700 MB | ~450–950 MB | ~180–350 MB |
| **Idle GPU / Game FPS impact** | **0.0%** *(event-driven + EcoQoS)* | Low–Medium | Low–Medium | Low–Medium | Medium | 0% *(manual trigger)* |
| **100% Offline mode** | **EN → TR** *(0.1 MB idle unload)* | Mostly Cloud / Paid tokens | Local OCR; online NMT | Huge local/offline ecosystem | Local OCR; online/local NMT | Online only |
| **Stylized game fonts / Vertical Manga** | **Very Strong** *(WinRT + PP-OCRv5 + dedicated MangaOCR furigana ONNX + RTL Manga Mode)* | **Strong** *(cloud/custom OCR)* | **Strong** *(Easy/PaddleOCR)* | **Very Strong** *(MangaOCR/hooks)* | **Very Strong** *(Paddle/MangaOCR)* | N/A |
| **Translation prose quality (idioms/context)** | **Very Strong** *(Ultra-Lite + BYOK DeepL/Gemini/OpenAI/Ollama w/ rolling context)* | **Very Strong** *(DeepL/LLM APIs)* | Good–Very Strong *(API keys)* | **Very Strong** *(DeepL/GPT/LLM)* | **Very Strong** *(LLM/DeepL)* | **Best-in-class** |

### Where Competitors Beat Velox Overlay Today (Being 100% Honest)
- **Visual Novel Memory Hooking & Japanese Dictionaries:** **LunaTranslator** and **YomiNinja** (with Yomitan) remain unbeatable for Japanese visual novels with direct engine memory hooks and interactive furigana dictionary popups.
- **Extreme Furigana / Hand-Painted Manga SFX:** While Velox now includes **PaddleOCR PP-OCRv5 ONNX** with automatic 90° vertical column rotation and **Right-to-Left Manga bubble clustering**, dedicated Manga109-trained models (**MangaOCR**) can still outperform general PP-OCRv5 on dense furigana ruby text.
- **100% Offline Multi-Language:** Velox's local ONNX engine currently ships **English → Turkish**; for offline multi-language prose, pair Velox's **BYOK Ollama** mode with a local LLM (e.g., `qwen2.5:3b`) or use `Ultra-Lite` mode.
- **Where Velox Overlay Wins:** **Architecture, resource efficiency, and live scroll UX.** Almost no paid or open-source Windows translator combines **in-place background-matched rendering**, **`WDA_EXCLUDEFROMCAPTURE` zero-flicker capture**, **HLSL GPU optical-flow scroll locking**, **optional PP-OCRv5 ONNX + Manga RTL mode**, **rolling-context BYOK (DeepL/Gemini/OpenAI/Ollama)**, **0.0% idle GPU**, and **~16–45 MB RAM** in a single MIT-licensed native Rust codebase.

---

## How It Works

<div align="center">
  <img src="docs/assets/architecture.svg" alt="Velox Overlay 4-Stage Architecture" width="100%" />
</div>

### Key Engineering Decisions
1. **Zero Self-Capture Feedback Loop:** The transparent click-through overlay HWND calls `SetWindowDisplayAffinity(hwnd, WDA_EXCLUDEFROMCAPTURE)`. You see the translated text on your monitor, while DXGI Desktop Duplication captures the clean original source pixels underneath with zero hide-capture-show flicker.
2. **Decoupled Scroll Tracking:** Re-running OCR at 60 FPS is impossible on normal hardware. Instead, Velox shifts existing translated boxes immediately via **Win32 `SetWinEventHook`** (window drag), **DXGI `GetFrameMoveRects`** (native compositor scroll), and a **D3D11 HLSL Compute Shader** (16×16 SAD block-matching optical flow). A **velocity gate** pauses OCR during fast motion and scans only the newly revealed screen strip ~90 ms after scrolling stops.
3. **Zero-FPS-Impact Low-End PC Engineering:**
   - **Event-Driven Dirty Rendering:** DirectComposition + Direct2D only draws when coordinates/text change or during an 80 ms fade-in. When the screen is steady, GPU usage drops to **0.0%**.
   - **Windows EcoQoS + `THREAD_PRIORITY_BELOW_NORMAL`:** Capture and OCR/translation threads yield immediately to foreground games and apps.
   - **Automatic WARP Fallback:** PCs without DX11 hardware GPU acceleration automatically fall back to Windows WARP software rendering and disable HLSL compute shaders.
   - **Idle Offline RAM Eviction:** In `--mode offline`, ONNX CPU memory arena and thread spinning are disabled; after 20 seconds of idle time, ONNX sessions unload completely and Windows trims the working set (`K32EmptyWorkingSet`) while keeping translated entries in the tiny `xxh3_64` L1 LRU cache (`< 0.01 ms` hit).

---

## Measured Performance

Benchmarked on a **mid-range 6-core x86-64 desktop CPU with a 4 GB Direct3D 11 GPU on Windows 11**:

| Component / Mode | Observed Measurement | Notes |
| :--- | :--- | :--- |
| **CLI (`velox-overlay.exe`, Ultra-Lite)** | **14.8 MB** idle / **16.1–16.2 MB** active | Measured via `K32GetProcessMemoryInfo` |
| **Desktop App (`velox-desktop.exe`, Tauri v2)** | **44.7 MB** resident RAM | Full React 19 UI + tray + controller |
| **Offline ONNX (`--mode offline`, EN → TR)** | **255–591 ms**/sentence → **0.1 MB** after idle unload | `opus-mt-tc-big-en-tr` INT8 + merged Q4 |
| **L1 `xxh3_64` LRU Cache Hit (scroll-back)** | **< 0.01 ms** | Whitespace-normalized key matching |
| **WinRT OCR (`Windows.Media.Ocr`)** | **11–15 ms** | 640×160 ROI crop |
| **HLSL Optical Flow (`CS_BlockMatchFlow`)** | **Exact `-32.0 px`** recovery (`81.6%` consensus) | 1280×720 synthetic scroll test on D3D11 GPU |
| **DirectComposition Overlay Render** | **8–10.5 ms** first frame / **0.0% GPU** idle | 1920×1080 premultiplied alpha + `WDA_EXCLUDEFROMCAPTURE` |

---

## Privacy & Security Architecture

- **Zero Telemetry & Zero Analytics:** No crash reporters, no usage beacons, no account sign-in, and no background updater.
- **100% Local Option (`--mode offline`):** Captures, OCRs, translates, and renders entirely on your local machine with zero network calls once model weights are cached.
- **Hardened Tauri v2 Desktop Shell:** Ships with a strict Content Security Policy (`default-src 'self'; object-src 'none'`), `withGlobalTauri: false`, typed input-validated IPC commands, and least-privilege capabilities (`core:default` only—no shell execution or arbitrary filesystem scope).
- **Safe Asset Downloads:** Offline model weights are downloaded to `.part` temporary files, size-verified, and atomically renamed into `%LOCALAPPDATA%\velox-overlay\models\`.

---

## Configuration (`config.json`)

Settings changed in the Desktop Control Center are automatically saved to `%LOCALAPPDATA%\velox-overlay\config.json` (and can also be edited manually):

```json
{
  "translator_mode": "ultra_lite",
  "source_lang": "auto",
  "target_lang": "tr",
  "settle_delay_ms": 95,
  "idle_unload_secs": 20,
  "enable_gpu_optical_flow": true,
  "low_impact_scheduling": true,
  "mask_opacity": 0.95,
  "min_font_size": 9.5,
  "max_font_size": 42.0
}
```

---

## Quick Start

### 1. Build from Source (Windows 10 2004+ / Windows 11, Rust 2024, Node 20+)

```powershell
# 1. Build the Tauri v2 React + TypeScript frontend
npm --prefix ui install
npm --prefix ui run build

# 2. Build both the Desktop UI and ultra-lightweight CLI binary
cargo build --release --workspace
```

### 2. (Recommended) Install Windows OCR Language Packs

Velox Overlay works immediately with your system's installed Windows OCR language. For best accuracy on English or non-Latin scripts (Japanese, Russian, Chinese, Korean, Arabic), run PowerShell **as Administrator**:

```powershell
# Quick English OCR pack install
.\scripts\install_en_ocr.ps1

# Or install any supported language pack (e.g. ja-JP, ru-RU, de-DE, zh-CN, ko-KR)
.\scripts\install_ocr_pack.ps1 -Lang ja-JP
```

You can also view installed OCR packs and copy one-click PowerShell install commands directly inside the **Diller & OCR** tab of the desktop app.

### 3. Run

```powershell
# Recommended: Launch the modern Tauri v2 Desktop Control Center
.\target\release\velox-desktop.exe

# Or run the standalone ~16 MB headless CLI / tray overlay
.\target\release\velox-overlay.exe

# Multi-language & offline CLI flags
.\target\release\velox-overlay.exe --from ja --to tr
.\target\release\velox-overlay.exe --mode offline --from en --to tr
.\target\release\velox-overlay.exe --translate --from de --to tr "Einstellungen und Anzeigeoptionen"
.\target\release\velox-overlay.exe --check-env
```

---

## Global Hotkeys

| Hotkey | Action |
| :--- | :--- |
| `Alt + T` | Toggle overlay visibility on / off |
| `Alt + S` | Interactive region-select capture (lock to a manga panel or dialogue box) |
| `Alt + P` | Pause / resume screen tracking |
| `Alt + R` | Force immediate full-screen rescan |
| `Alt + Q` | Stop active overlay engine |

---

## Current Limitations (Honest Trade-Offs)

- **Exclusive Fullscreen Games & DRM Video:** True exclusive fullscreen (non-borderless) games and hardware-DRM video streams (Netflix/Widevine) block standard Windows desktop capture by OS design. Switch games to **Borderless Windowed** mode for seamless overlay support.
- **WinRT OCR on Stylized Fonts:** Works cleanly on standard UI, web pages, PDFs, terminals, and crisp game subtitles; decorative/pixel fonts require a future PaddleOCR backend.
- **Windows Only:** Relies deeply on Win32 `WDA_EXCLUDEFROMCAPTURE`, DXGI Desktop Duplication, D3D11 HLSL, DirectComposition, and WinRT OCR (Windows 10 build 19041+ / Windows 11).

---

## Roadmap

- [x] **v0.1.0:** DXGI + HLSL Optical Flow + WinEvent scroll lock, `WDA_EXCLUDEFROMCAPTURE` DirectComposition overlay, 20-language Ultra-Lite mode (~16 MB RAM), Offline EN→TR ONNX INT8+Q4 with idle RAM eviction, EcoQoS/WARP potato-PC support, and modern Tauri v2 desktop UI.
- [x] **v0.2.0:** Right-to-Left vertical **Manga Mode**, optional **PaddleOCR PP-OCRv5 ONNX** backend (DBNet + 90° vertical rotation + SVTR CTC), and **Context-Aware BYOK** engine (DeepL Free/Pro, Google Gemini, OpenAI-compatible, and local Ollama with rolling dialogue memory & masked secret storage).
- [x] **v0.3.0:** Dedicated **MangaOCR furigana ONNX** model (`ViT + 2-layer Japanese BERT`, 111 MB quantized), interactive **`Alt + S` Region-Select Capture**, **Multi-Monitor Enumeration & Selector UI**, **60 / 120 / 144 FPS** Condvar-paced triple-buffered DirectComposition scroll tracking, and automatic **ALL-CAPS comic/webtoon sentence-case normalization**.

## License

Released under the [MIT License](LICENSE).
