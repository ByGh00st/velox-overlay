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
    <a href="#honest-comparison-with-market-alternatives-paid--open-source">Honest Comparison</a> •
    <a href="#how-it-works">Architecture</a> •
    <a href="#measured-performance">Benchmarks</a> •
    <a href="#quick-start">Quick Start</a> •
    <a href="#current-limitations-honest-trade-offs">Limitations</a>
  </p>
</div>

---

## Desktop Control Center

Clean, modern Windows 11 desktop interface built with **Tauri v2 + React 19 + strict TypeScript** (light & dark themes, **bilingual English / Turkish UI**, and 1-click target language switching across 19 target languages *(20 total with Auto Detect)* including automatic DirectWrite CJK locales and Arabic RTL rendering), while the actual screen overlay renders natively in **Rust + DirectComposition + Direct2D/DirectWrite** with zero WebView overhead on your screen.

<div align="center">
  <img src="docs/assets/ui-preview.svg" alt="Velox Overlay Desktop UI Preview" width="92%" />
</div>

---

## Honest Comparison with Market Alternatives (Paid & Open-Source)

There are both paid commercial and open-source screen translators on Windows. Here is an **honest, no-hype comparison** of where Velox Overlay wins and where existing tools are still stronger:

| Feature | **Velox Overlay** | **Gaminik** *(Paid)* | **Translumo** | **LunaTranslator** | **YomiNinja** | **DeepL Pro** *(Paid)* |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **License** | **MIT (Free)** | Paid | MIT | GPL | MIT | Paid |
| **Stack** | Rust / Tauri | C++ / Cloud | C# (.NET) | Python / Qt | Electron | Native / Web |
| **In-Place Overlay** | **✅ Yes** | ✅ Static | ❌ Box | ⚠️ Floating | ⚠️ Boxes | ❌ Popup |
| **Scroll Tracking** | **✅ 144 Hz** | ❌ No | ❌ No | ❌ No | ❌ No | ❌ No |
| **No Self-Capture** | **✅ Yes** | ⚠️ Partial | — | — | ⚠️ Partial | — |
| **Typical RAM** | **16–45 MB** | 150–400 MB | 250–900 MB | 200–700 MB | 450–950 MB | 180–350 MB |
| **Idle GPU** | **0.0%** | Low–Med | Low–Med | Low–Med | Medium | 0.0% |
| **Offline Mode** | **EN→TR / Ollama** | ❌ Cloud | OCR Only | ✅ Plugins | OCR + Local | ❌ Cloud |
| **Games & Movies** | **✅ 200ms Band + Topmost** | ⚠️ Manual Box | ✅ Box Mode | ✅ Hook + Box | ⚠️ Manual Box | ❌ No |
| **Prose Quality** | **✅ BYOK + Lite** | ✅ High | ✅ API | ✅ High | ✅ High | ✅ Best |

### Where Competitors Beat Velox Overlay Today (Being 100% Honest)
- **Visual Novel Memory Hooking & Japanese Dictionaries:** **LunaTranslator** and **YomiNinja** (with Yomitan) remain unbeatable for Japanese visual novels with direct engine memory hooks and interactive furigana dictionary popups.
- **Hand-Painted SFX & Heavily Warped Art Text:** Velox ships three selectable local OCR backends (**WinRT OCR**, **PaddleOCR PP-OCRv5 ONNX** with 90° vertical rotation, and dedicated **MangaOCR ViT+BERT ONNX** for Japanese furigana/vertical bubbles), though heavily warped or hand-painted manga sound effects can still challenge any open-source local OCR compared to frontier vision LLMs.
- **100% Offline Multi-Language:** Velox's local ONNX NMT engine currently ships **English → Turkish**; for offline multi-language prose, pair Velox's **BYOK Ollama** mode with a local LLM (e.g., `qwen2.5:3b`) or use `Ultra-Lite` mode.
- **Where Velox Overlay Wins:** **Architecture, resource efficiency, and live scroll/video UX.** Almost no paid or open-source Windows translator combines **in-place background-matched rendering**, **`WDA_EXCLUDEFROMCAPTURE` zero-flicker capture**, **HLSL GPU optical-flow scroll locking**, **Cinema & Game Subtitle Mode (`Ctrl+Alt+G`)**, **built-in WinRT + PP-OCRv5 + MangaOCR**, **rolling-context BYOK (DeepL/Gemini/OpenAI/Ollama)**, **0.0% idle GPU**, and **~16–45 MB RAM** in a single MIT-licensed native Rust codebase.

---

## How It Works

<div align="center">
  <img src="docs/assets/architecture.svg" alt="Velox Overlay 4-Stage Architecture" width="100%" />
</div>

### Key Engineering Decisions
1. **Zero Self-Capture Feedback Loop:** The transparent click-through overlay HWND calls `SetWindowDisplayAffinity(hwnd, WDA_EXCLUDEFROMCAPTURE)`. You see the translated text on your monitor, while DXGI Desktop Duplication captures the clean original source pixels underneath with zero hide-capture-show flicker.
2. **Decoupled Scroll Tracking:** Re-running OCR at 60 FPS is impossible on normal hardware. Instead, Velox shifts existing translated boxes immediately via **Win32 `SetWinEventHook`** (window drag), **DXGI `GetFrameMoveRects`** (native compositor scroll), and a **D3D11 HLSL Compute Shader** (16×16 SAD block-matching optical flow). A **velocity gate** pauses OCR during fast motion and scans only the newly revealed screen strip ~90 ms after scrolling stops.
3. **Fullscreen Games & Movies — Live Cinema / Game Subtitle Mode (`Ctrl + Alt + G`):**
   - **Topmost Z-Order Lock:** Continuously re-asserts `HWND_TOPMOST` (`SWP_NOACTIVATE`) so borderless fullscreen games and fullscreen video players (YouTube, VLC, MPV, anime streams) never cover the overlay or lose input focus.
   - **Camera-Motion Immunity & 200 ms Subtitle Band:** Disables scroll-velocity suppression and HLSL flow during gameplay/video playback (`0.0%` GPU flow cost), polls the lower subtitle zone (or your custom `Ctrl+Alt+S` dialogue box) every **200 ms**, merges centered 2-line movie subtitles into a single sentence, and renders a stable dark cinema backdrop so moving explosions never cause box-color flicker.
   - **No Subtitles at All (Pure English Audio)?** Press Windows 11's built-in offline **Live Captions (`Win + Ctrl + L`)**, lock Velox onto the caption bar with **`Ctrl + Alt + S`**, and enable **`Ctrl + Alt + G`** for instant live audio → caption → Turkish translation with zero extra Whisper VRAM/RAM overhead.
4. **Zero-FPS-Impact Low-End PC Engineering:**
   - **Event-Driven Dirty Rendering:** DirectComposition + Direct2D only draws when coordinates/text change or during an 80 ms fade-in. When the screen is steady, GPU usage drops to **0.0%**.
   - **Windows EcoQoS + `THREAD_PRIORITY_BELOW_NORMAL`:** Capture and OCR/translation threads yield immediately to foreground games and apps.
   - **Automatic WARP Fallback:** PCs without DX11 hardware GPU acceleration automatically fall back to Windows WARP software rendering and disable HLSL compute shaders.
   - **Idle Offline RAM Eviction:** In `--mode offline`, ONNX CPU memory arena and thread spinning are disabled; after 20 seconds of idle time, ONNX sessions unload completely and Windows trims the working set (`K32EmptyWorkingSet`) while keeping translated entries in the tiny `xxh3_64` L1 LRU cache (`< 0.01 ms` hit).

---

## Measured Performance

Benchmarked on a **mid-range 6-core x86-64 desktop CPU with a 4 GB Direct3D 11 GPU on Windows 11**:

| Component / Mode | Observed Measurement | Notes |
| :--- | :--- | :--- |
| **CLI (`velox-overlay.exe`, Ultra-Lite)** | **14.8 MB** idle / **16.1–16.2 MB** active | Measured via `K32GetProcessMemoryInfo` (zero WebView) |
| **Desktop App (`velox-desktop.exe`, Tauri v2)** | **~30–44 MB** native host *(WebView2 destroyed on close-to-tray)* | Closing settings destroys `msedgewebview2.exe` child RAM completely |
| **Offline ONNX (`--mode offline`, EN → TR)** | **255–591 ms**/sentence → **0.1 MB** after idle unload | `opus-mt-tc-big-en-tr` INT8 + merged Q4 |
| **L1 `xxh3_64` LRU Cache Hit (scroll-back)** | **< 0.01 ms** | Whitespace-normalized key matching |
| **Built-in OCR Engines** | **WinRT:** 11–15 ms • **PP-OCRv5 ONNX** • **MangaOCR ViT+BERT** | Selectable in *Languages & OCR (Diller & OCR)* (WinRT default, 0 extra RAM) |
| **Cinema / Game Subtitle Mode (`Ctrl+Alt+G`)** | **200 ms** subtitle cadence / **0.0%** HLSL flow GPU | Lower-band ROI or custom `Ctrl+Alt+S` box + `HWND_TOPMOST` lock |
| **HLSL Optical Flow (`CS_BlockMatchFlow`)** | **Exact `-32.0 px`** recovery (`81.6%` consensus) | 1280×720 synthetic scroll test on D3D11 GPU |
| **DirectComposition Overlay Render** | **8–10.5 ms** first frame / **0.0% GPU** idle | 1920×1080 premultiplied alpha + `WDA_EXCLUDEFROMCAPTURE` |

---

## Privacy & Security Architecture

- **Zero Telemetry & Zero Analytics:** No crash reporters, no usage beacons, no account sign-in, and no background updater.
- **Transparent Network Behavior by Mode:**
  - **`Ultra-Lite` (Default):** Sends **only** detected OCR text strings (never screenshots or images) over HTTPS to Google Translate's public endpoint (`translate.googleapis.com`) via batched keep-alive requests; repeated lines resolve locally from the `xxh3_64` cache with zero network traffic.
  - **`Offline` (`--mode offline`) & `BYOK Ollama`:** **100% local, zero outbound network traffic** once model weights are downloaded.
  - **`BYOK` (DeepL / Gemini / OpenAI):** Sends OCR text + rolling context directly to your chosen provider using your own key stored locally in `%LOCALAPPDATA%\velox-overlay\secrets.json` (never echoed back over IPC).
- **Hardened Tauri v2 Desktop Shell & WebView2 Memory Hygiene:** Ships with a strict Content Security Policy (`default-src 'self'; object-src 'none'`), `withGlobalTauri: false`, typed input-validated IPC commands, and least-privilege capabilities (`core:default` only). Closing the Control Center window to tray **destroys the WebView2 instance** completely (reclaiming `msedgewebview2.exe` RAM) while keeping the native Rust overlay running; clicking the tray icon recreates the UI on demand.
- **SHA-256 Verified Atomic Asset Downloads:** Model weights download to temporary `.part` files with **streaming SHA-256 verification** (pinned SHA-256 digests for core offline NMT ONNX files and Hugging Face LFS `X-Linked-Etag` SHA-256 verification for OCR packs) before atomic rename into `%LOCALAPPDATA%\velox-overlay\`.

---

## Configuration (`config.json`)

Settings changed in the Desktop Control Center are automatically saved to `%LOCALAPPDATA%\velox-overlay\config.json` (and can also be edited manually):

```json
{
  "translator_mode": "ultra_lite",
  "source_lang": "auto",
  "target_lang": "tr",
  "ui_lang": "tr",
  "subtitle_mode": false,
  "manga_mode": false,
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

### 1. Download Prebuilt Binaries (No Rust Required)

Download the latest SHA-256 checksum-verified Windows release (`velox-desktop.exe` GUI + `velox-overlay.exe` standalone CLI + `SHA256SUMS.txt`) directly from **[GitHub Releases](../../releases)** and run immediately—no Rust or Node.js installation needed.

### 2. Or Build from Source (Windows 10 2004+ / Windows 11, Rust 2024, Node 20+)

```powershell
# 1. Build the Tauri v2 React + TypeScript frontend
npm --prefix ui install
npm --prefix ui run build

# 2. Build both the Desktop UI and ultra-lightweight CLI binary
cargo build --release --workspace
```

### 3. (Recommended) Install Windows OCR Language Packs

Velox Overlay works immediately with your system's installed Windows OCR language. For best accuracy on English or non-Latin scripts (Japanese, Russian, Chinese, Korean, Arabic), run PowerShell **as Administrator**:

```powershell
# Quick English OCR pack install
.\scripts\install_en_ocr.ps1

# Or install any supported language pack (e.g. ja-JP, ru-RU, de-DE, zh-CN, ko-KR)
.\scripts\install_ocr_pack.ps1 -Lang ja-JP
```

You can also view installed OCR packs and copy one-click PowerShell install commands directly inside the **Languages & OCR (Diller & OCR)** tab of the desktop app.

### 4. Run

```powershell
# Recommended: Launch the modern Tauri v2 Desktop Control Center
.\target\release\velox-desktop.exe

# Or run the standalone ~16 MB headless CLI / tray overlay
.\target\release\velox-overlay.exe

# Fullscreen Games & Movies (200 ms Subtitle Band Mode)
.\target\release\velox-overlay.exe --subtitle-mode --from en --to tr

# Multi-language (any-to-any across 20 languages) & offline CLI flags
.\target\release\velox-overlay.exe --from ja --to en
.\target\release\velox-overlay.exe --from en --to de
.\target\release\velox-overlay.exe --from ja --to tr
.\target\release\velox-overlay.exe --mode offline --from en --to tr
.\target\release\velox-overlay.exe --translate --from de --to tr "Einstellungen und Anzeigeoptionen"
.\target\release\velox-overlay.exe --check-env
```

---

## Global Hotkeys

All defaults use conflict-free **`Ctrl + Alt + Key`** combinations (intentionally avoiding bare `Alt + R` which conflicts with NVIDIA App / GeForce Experience and AMD Adrenalin overlays, and bare `Alt + Letter` menu accelerators):

| Hotkey | Action |
| :--- | :--- |
| `Ctrl + Alt + T` | Toggle overlay visibility on / off |
| `Ctrl + Alt + S` | Interactive region-select capture (lock to a manga panel, RPG dialogue box, or Live Captions bar) |
| `Ctrl + Alt + G` | Toggle **Cinema & Game Subtitle Mode** (200 ms subtitle band + camera-motion immunity) |
| `Ctrl + Alt + P` | Pause / resume screen tracking |
| `Ctrl + Alt + R` | Force immediate full-screen rescan |
| `Ctrl + Alt + Q` | Stop active overlay engine |

---

## Current Limitations (Honest Trade-Offs)

- **Exclusive Fullscreen Games & Hardware-DRM Video:** True exclusive fullscreen (non-borderless) games and hardware-DRM streams (Widevine L1 / PlayReady) block standard Windows desktop capture by OS design. Switch games to **Borderless Windowed** mode (and disable browser hardware DRM / use standard players) for seamless `HWND_TOPMOST` overlay translation.
- **Stylized Fonts & OCR Speed Trade-Off:** Default **WinRT OCR** is the fastest (~11–15 ms, 0 MB extra RAM) for UI, web, PDFs, and crisp subtitles. For stylized game fonts, vertical Japanese manga, or dense furigana, switch to the built-in **PaddleOCR PP-OCRv5 ONNX** or **MangaOCR ViT+BERT ONNX** backends inside *Languages & OCR (Diller & OCR)* (higher CPU latency and ~111 MB one-time model download).
- **Windows Only:** Relies deeply on Win32 `WDA_EXCLUDEFROMCAPTURE`, DXGI Desktop Duplication, D3D11 HLSL, DirectComposition, and WinRT OCR (Windows 10 build 19041+ / Windows 11).

---

## License

Released under the [MIT License](LICENSE). See [CHANGELOG.md](CHANGELOG.md) for full release history.
