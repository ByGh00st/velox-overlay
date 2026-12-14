<div align="center">
  <img src="docs/assets/banner.svg" alt="Velox Overlay Banner" width="100%" />

  <br />
  <br />

  ![Platform](https://img.shields.io/badge/Platform-Windows%2010%202004%2B%20%2F%2011-0078D4?style=flat-square&logo=windows)
  ![Rust](https://img.shields.io/badge/Rust-2024%20Edition-DEA584?style=flat-square&logo=rust)
  ![Tauri](https://img.shields.io/badge/UI-Tauri%20v2%20%2B%20React%2019-24C8DB?style=flat-square&logo=tauri)
  ![RAM](https://img.shields.io/badge/RAM%20(Ultra--Lite)-~16%20MB-10B981?style=flat-square)
  ![GPU Idle](https://img.shields.io/badge/Idle%20GPU-0.0%25-2563EB?style=flat-square)
  ![License](https://img.shields.io/badge/License-PolyForm%20Noncommercial%201.0.0-6366F1?style=flat-square)

  <p>
    <strong>Velox Overlay</strong> is a Windows desktop translator. It reads text from a selected monitor, translates it, and draws the result in place. Optional local speech captions use WASAPI and Whisper. A native Rust overlay handles capture and rendering; a Tauri settings window manages languages, engines, regions, and hotkeys.
  </p>

  <p>
    <a href="#quick-start">Install or build</a> •
    <a href="#how-it-works">How it works</a> •
    <a href="#privacy--network-use">Privacy and network use</a> •
    <a href="#current-limitations">Limitations</a>
  </p>
</div>

---

## Desktop Control Center

Clean, modern 4-tab Windows 11 desktop interface built with **Tauri v2 + React 19 + strict TypeScript** (light & dark themes, **100% bilingual English / Turkish UI**, 1-click target language switching across 19 target languages *(20 total with Auto Detect)* with authentic DirectWrite CJK locales & Arabic RTL rendering, interactive custom hotkey recorder, and Windows Startup toggle), while the actual screen overlay renders natively in **Rust + DirectComposition + Direct2D/DirectWrite** with zero WebView overhead on your screen.

<div align="center">
  <img src="docs/assets/ui-preview.svg" alt="Velox Overlay Desktop UI Preview" width="94%" />
</div>

<br />

<div align="center">
  <img src="docs/assets/showcase.svg" alt="Velox Overlay Real-World Overlay Modes" width="96%" />
</div>

---

## Honest Comparison with Market Alternatives (Paid & Open-Source)

There are both paid commercial and open-source screen translators on Windows. Here is an **honest, no-hype comparison** of where Velox Overlay wins and where existing tools are still stronger:

| Feature | **Velox Overlay** | **Gaminik** *(Paid)* | **Translumo** | **LunaTranslator** | **YomiNinja** | **DeepL Pro** *(Paid)* |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **License** | **Noncommercial (Free)** | Paid | MIT | GPL | MIT | Paid |
| **Stack** | Rust / Tauri | C++ / Cloud | C# (.NET) | Python / Qt | Electron | Native / Web |
| **In-Place Overlay** | **✅ Yes** | ✅ Static | ❌ Box | ⚠️ Floating | ⚠️ Boxes | ❌ Popup |
| **Scroll Tracking** | **✅ 144 Hz** | ❌ No | ❌ No | ❌ No | ❌ No | ❌ No |
| **No Self-Capture** | **✅ Yes** | ⚠️ Partial | — | — | ⚠️ Partial | — |
| **Typical RAM** | **16–45 MB** | 150–400 MB | 250–900 MB | 200–700 MB | 450–950 MB | 180–350 MB |
| **Idle GPU** | **0.0%** | Low–Med | Low–Med | Low–Med | Medium | 0.0% |
| **Offline Mode** | **EN→TR / Ollama** | ❌ Cloud | OCR Only | ✅ Plugins | OCR + Local | ❌ Cloud |
| **Games & Audio** | **✅ Sub + WASAPI** | ⚠️ Manual Box | ✅ Box Mode | ✅ Hook + Box | ⚠️ Manual Box | ❌ No |
| **Prose Quality** | **✅ BYOK + Lite** | ✅ High | ✅ API | ✅ High | ✅ High | ✅ Best |

### Where Competitors Beat Velox Overlay Today (Being 100% Honest)
- **Visual Novel Memory Hooking & Japanese Dictionaries:** **LunaTranslator** and **YomiNinja** (with Yomitan) remain unbeatable for Japanese visual novels with direct engine memory hooks and interactive furigana dictionary popups.
- **Hand-Painted SFX & Heavily Warped Art Text:** Velox ships three selectable local OCR backends (**WinRT OCR**, **PaddleOCR PP-OCRv5 ONNX** with 90° vertical rotation, and dedicated **MangaOCR ViT+BERT ONNX** for Japanese furigana/vertical bubbles), though heavily warped or hand-painted manga sound effects can still challenge any local OCR compared to frontier vision LLMs.
- **100% Offline Multi-Language NMT:** Velox's built-in local ONNX NMT engine currently ships **English → Turkish**; for 100% offline multi-language prose, use the **1-click Local Ollama presets** (`qwen2.5:3b`, `gemma3:4b`, `llama3.2:3b`) inside BYOK mode.
- **Where Velox Overlay Wins:** **Native Rust architecture, resource efficiency, live scroll locking, and built-in local audio captions.** Almost no paid or open-source Windows translator combines **in-place background-matched rendering**, **`WDA_EXCLUDEFROMCAPTURE` zero-flicker capture**, **144 Hz HLSL GPU optical-flow scroll locking**, **Cinema & Game Subtitle Mode (`Ctrl+Alt+G`)**, **100% local WASAPI Loopback + Whisper-Tiny ONNX live audio captions (`Ctrl+Alt+A`)**, **Triple Local OCR (WinRT / PP-OCRv5 / MangaOCR)**, **0.0% idle GPU**, and **~16–45 MB RAM** in a single source-available, noncommercial codebase.

---

## How It Works

<div align="center">
  <img src="docs/assets/architecture.svg" alt="Velox Overlay Dual-Lane Visual and Audio Pipeline" width="100%" />
</div>

### Key Engineering Decisions
1. **Zero Self-Capture Feedback Loop:** The transparent click-through overlay HWND calls `SetWindowDisplayAffinity(hwnd, WDA_EXCLUDEFROMCAPTURE)`. You see the translated text on your monitor, while DXGI Desktop Duplication captures the clean original source pixels underneath with zero hide-capture-show flicker.
2. **Decoupled 144 Hz Scroll Tracking:** Re-running OCR at 60–144 FPS is impossible on normal hardware. Instead, Velox shifts existing translated boxes immediately via **Win32 `SetWinEventHook`** (window drag), **DXGI `GetFrameMoveRects`** (native compositor scroll), and a **D3D11 HLSL Compute Shader** (16×16 SAD block-matching optical flow). A **velocity gate** pauses OCR during fast motion and scans only the newly revealed screen strip ~95 ms after scrolling stops.
3. **Fullscreen Games, Movies & Live System Audio (`Ctrl + Alt + G` & `Ctrl + Alt + A`):**
   - **Topmost Z-Order Lock:** Periodically re-asserts `HWND_TOPMOST` (`SWP_NOACTIVATE`) so borderless fullscreen games and video players (YouTube, VLC, MPV) never bury the overlay or lose input focus.
   - **200 ms Subtitle Band (`Ctrl + Alt + G`):** Disables scroll-velocity suppression and HLSL flow (`0.0%` GPU flow cost), polls the lower subtitle zone (or your custom `Ctrl+Alt+S` box) every **200 ms**, merges centered 2-line movie subtitles into a single sentence, and paints a flicker-free dark cinema backdrop.
   - **Subtitle-Free Audio (`Ctrl + Alt + A`):** Captures Windows system audio via **WASAPI Loopback (`eRender`)**, segments speech locally with RMS VAD + 80-bin Log-Mel FFT, and transcribes speech **100% locally** via SHA-256 verified **Whisper-Tiny ONNX** (INT8 encoder + merged Q4 decoder) before translating live into your target language. *(You can also pair Subtitle Mode with Windows 11's built-in `Win + Ctrl + L` Live Captions for zero extra model RAM.)*
4. **Overflow-Free Manga Bubbles & Multi-DPI Precision:**
   - **Dynamic Bubble Auto-Expansion:** Binary-searches the largest readable DirectWrite font size; if a long agglutinative translation (e.g. Turkish inside a narrow Manga/Webtoon bubble) still exceeds the original box at `min_font_size`, the overlay gently expands around the bubble center clamped inside monitor bounds so **zero words are clipped**.
   - **PerMonitorV2 & Multi-Monitor DXGI Sync:** Queries physical pixel coordinates & per-monitor `dpi_scale` (100% / 125% / 150% / 200%), matches DXGI outputs by physical `DesktopCoordinates`/`DeviceName`, calls `Flush()` before `ReleaseFrame()`, and handles DXGI driver resets and `Present()` occlusion gracefully.
5. **Zero-FPS-Impact Low-End PC Engineering:**
   - **Event-Driven Dirty Rendering:** DirectComposition + Direct2D only draws when coordinates/text/audio captions change. When idle, GPU usage drops to **0.0%**.
   - **Windows EcoQoS + `THREAD_PRIORITY_BELOW_NORMAL`:** Background workers yield immediately to foreground games and apps.
   - **Automatic WARP Fallback & Idle ONNX RAM Eviction:** Legacy GPUs fall back to Windows WARP automatically; local ONNX sessions (MarianMT & Whisper) disable CPU memory arenas and thread spinning and unload completely after 20 seconds of idle time (`K32EmptyWorkingSet`).

---

## Measured Performance

Benchmarked on a **mid-range 6-core x86-64 desktop CPU with a 4 GB Direct3D 11 GPU on Windows 11**:

| Component / Mode | Observed Measurement | Notes |
| :--- | :--- | :--- |
| **CLI (`velox-overlay.exe`, Ultra-Lite)** | **14.3–14.8 MB** idle / **16.1–16.2 MB** active | Measured via `K32GetProcessMemoryInfo` (zero WebView) |
| **Desktop App (`velox-desktop.exe`, Tauri v2)** | **~29–44 MB** native host *(WebView2 destroyed on tray)* | Closing settings destroys `msedgewebview2.exe` RAM completely |
| **Offline ONNX NMT (`--mode offline`, EN → TR)** | **255–591 ms**/sentence → **0.1 MB** after idle unload | `opus-mt-tc-big-en-tr` INT8 + merged Q4 (SHA-256 pinned) |
| **Local Live Audio (`WASAPI + Whisper-Tiny ONNX`)** | **100% local** 16 kHz VAD + 80-mel FFT → 20s idle unload | `whisper-tiny-ONNX` INT8 + merged Q4 (~98 MB, SHA-256 pinned) |
| **L1 `xxh3_64` LRU Cache Hit (scroll-back)** | **< 0.01 ms** | Whitespace-normalized key matching |
| **Built-in OCR Engines** | **WinRT:** 11–15 ms • **PP-OCRv5 ONNX** • **MangaOCR ViT+BERT** | Selectable in *Languages & OCR (Diller & OCR)* |
| **Cinema / Game Subtitle Mode (`Ctrl+Alt+G`)** | **200 ms** subtitle cadence / **0.0%** HLSL flow GPU | Lower-band ROI or custom region + `HWND_TOPMOST` lock |
| **HLSL Optical Flow (`CS_BlockMatchFlow`)** | **Exact `-32.0 px`** recovery (`81.6%` consensus) | 1280×720 synthetic scroll test on D3D11 GPU |
| **DirectComposition Overlay Sync** | **24 VSync frames + `Commit()` in 130 ms** / **0.0% idle** | 1920×1080 premultiplied alpha + `WDA_EXCLUDEFROMCAPTURE` |
| **Manga/Webtoon Long Turkish Auto-Fit** | **4/4 narrow/corner bubbles `fits=true` (0 clipping)** | Verified via live Windows DirectWrite `DWRITE_TEXT_METRICS` |

---

## Privacy & Network Use

- **Zero Telemetry & Zero Analytics:** No crash reporters, no usage beacons, no account sign-in, and no background updater.
- **Local capture and transcription:** Screen frames stay on the device. Raw WASAPI audio is processed locally by Whisper and is not uploaded. The resulting transcript is translated using the selected translation mode, so transcript text can leave the device in online modes.
- **Transparent Network Behavior by Mode:**
  - **`Ultra-Lite` (Default):** Sends detected text and speech transcripts over HTTPS to Google Translate at `translate.googleapis.com`; screenshots and raw audio are not sent. It supports the 20 languages in the language catalog, and cached translations avoid repeat requests.
  - **`Offline`:** The bundled ONNX translator supports **English → Turkish only**. Unsupported pairs and missing models stop with an error; the app does not silently switch to an online translator. Select another target using the searchable, scrollable target-language list, then explicitly switch to Ultra-Lite when prompted. Model downloads require a network connection. The **Languages & OCR** page has a one-click setup that downloads the English OCR and translation models, selects the matching local engines, and starts the overlay.
  - If Google Translate returns **HTTP 429**, Ultra-Lite has been rate-limited. Wait before retrying, or use the one-click local English → Turkish setup; the app will show the actionable error instead of silently dropping screen translations.
  - **`BYOK`:** Sends text and rolling context to the configured provider. API keys are stored in `%LOCALAPPDATA%\velox-overlay\secrets.json` as a local JSON file; the app does not encrypt this file, and the UI never reads the plaintext key back over IPC. The default Ollama endpoint is local, but a custom endpoint may be remote.
- **Desktop shell:** The Tauri window uses a Content Security Policy, `withGlobalTauri: false`, and the `core:default` capability set. Closing Settings while the overlay runs closes the WebView window; the tray can recreate it.
- **Model downloads:** Files are downloaded to temporary `.part` files and checked against pinned SHA-256 digests or a Hugging Face SHA-256 LFS header when available, plus a minimum size, before use.

---

## Configuration (`config.json`)

Settings changed in the Desktop Control Center are automatically saved to `%LOCALAPPDATA%\velox-overlay\config.json`:

```json
{
  "translator_mode": "ultra_lite",
  "source_lang": "auto",
  "target_lang": "tr",
  "ui_lang": "tr",
  "subtitle_mode": false,
  "audio_caption_mode": false,
  "manga_mode": false,
  "hotkeys": {
    "toggle": "Ctrl+Alt+T",
    "region": "Ctrl+Alt+S",
    "subtitle": "Ctrl+Alt+G",
    "audio": "Ctrl+Alt+A",
    "pause": "Ctrl+Alt+P",
    "rescan": "Ctrl+Alt+R",
    "quit": "Ctrl+Alt+Q",
    "hard_shutdown": "Ctrl+Alt+X"
  },
  "target_fps": 60,
  "settle_delay_ms": 95,
  "idle_unload_secs": 20,
  "enable_gpu_optical_flow": true,
  "low_impact_scheduling": true,
  "mask_opacity": 0.95
}
```

---

## Quick Start

### 1. Download Prebuilt Windows Installer or Portable Binary (No Rust Required)

Download the Windows installer (`.exe` or `.msi`), portable desktop app, or CLI from [GitHub Releases](https://github.com/ByGh00st/velox-overlay/releases/latest). The release includes `SHA256SUMS.txt`; Rust and Node.js are not required to run a prebuilt binary.

### 2. Or Build from Source (Windows 10 2004+ / Windows 11, Rust 2024, Node 20+)

```powershell
# Build the frontend, desktop app, and CLI for release
.\scripts\build_release_clean.ps1
```

The script builds the frontend itself, so no separate `npm install` or frontend build step is needed. GitHub Actions uses a Windows runner to build the CLI, desktop app, installers, and checksums. Pushes to `main` run CI only; pushing a new `vX.Y.Z` tag builds and publishes one release for that version.

### 3. (Recommended) Install Windows OCR Language Packs

Velox Overlay works immediately with your system's installed Windows OCR language. For best accuracy on English or non-Latin scripts (Japanese, Russian, Chinese, Korean, Arabic), run PowerShell **as Administrator**:

```powershell
# Quick English OCR pack install
.\scripts\install_en_ocr.ps1

# Or install any supported language pack (e.g. ja-JP, ru-RU, de-DE, zh-CN, ko-KR)
.\scripts\install_ocr_pack.ps1 -Lang ja-JP
```

You can also view installed OCR packs and copy one-click PowerShell install commands directly inside the **Languages & OCR (Diller & OCR)** tab of the desktop app.

For English → Turkish, use **One-Click Local English → Turkish Setup** on that tab instead. It downloads the local English OCR and translation models, switches to the matching OCR/translation engines, and starts the overlay without requiring a Windows language-pack install or Google Translate access.

Selecting a missing PP-OCRv5 or MangaOCR engine asks before downloading; confirming downloads and activates it. While the overlay is running, use **Hide Panel & Translate Screen** so Velox can see the application behind its own Control Center. Reopen the Control Center from the Velox system-tray icon.

### 4. Run

```powershell
# Recommended: Launch the modern 4-tab Tauri v2 Desktop Control Center
.\target\release\velox-desktop.exe

# Or run the standalone ~16 MB headless CLI / tray overlay
.\target\release\velox-overlay.exe

# Fullscreen Games & Movies (200 ms Subtitle Band) + Live Local Audio Captions
.\target\release\velox-overlay.exe --subtitle-mode --from en --to tr
.\target\release\velox-overlay.exe --audio-captions --from en --to tr

# Multi-language (any-to-any across 20 languages) & offline CLI flags
.\target\release\velox-overlay.exe --from ja --to en
.\target\release\velox-overlay.exe --from en --to de
.\target\release\velox-overlay.exe --mode offline --from en --to tr
.\target\release\velox-overlay.exe --translate --from de --to tr "Einstellungen und Anzeigeoptionen"
.\target\release\velox-overlay.exe --check-env
```

---

## Global Hotkeys (Fully Customizable in Settings)

All defaults use conflict-free **`Ctrl + Alt + Key`** combinations (avoiding NVIDIA App / GeForce Experience and AMD Adrenalin `Alt + R` clashes), and every binding can be recorded/rebound directly inside **Settings & Hotkeys (Ayarlar & Kısayollar)**:

| Default Hotkey | Action |
| :--- | :--- |
| `Ctrl + Alt + T` | Toggle overlay visibility on / off |
| `Ctrl + Alt + S` | Interactive region-select capture (lock to a manga panel, RPG dialogue box, or caption bar) |
| `Ctrl + Alt + G` | Toggle **Cinema & Game Subtitle Mode** (200 ms subtitle band + camera-motion immunity) |
| `Ctrl + Alt + A` | Toggle **Live System Audio Captions** (100% local WASAPI Loopback + Whisper-Tiny ONNX) |
| `Ctrl + Alt + P` | Pause / resume screen tracking |
| `Ctrl + Alt + R` | Force immediate full-screen rescan |
| `Ctrl + Alt + Q` | Stop active overlay engine (keeps Control Center / tray open) |
| `Ctrl + Alt + X` | **Hard Shutdown** — instantly destroys overlay and terminates the entire process (`< 1 ms`, zero wait) |

---

## Current Limitations

- **Exclusive Fullscreen Games & Hardware-DRM Video:** True exclusive fullscreen (non-borderless) games and hardware-DRM streams (Widevine L1 / PlayReady) block standard Windows desktop capture by OS design. Switch games to **Borderless Windowed** mode for seamless `HWND_TOPMOST` overlay translation — or use **Live System Audio Captions (`Ctrl + Alt + A`)** which captures audio via WASAPI independently of video DRM.
- **Stylized Fonts & OCR Speed Trade-Off:** Default **WinRT OCR** is the fastest (~11–15 ms, 0 MB extra RAM) for UI, web, PDFs, and crisp subtitles. For stylized game fonts, vertical Japanese manga, or dense furigana, switch to the built-in **PaddleOCR PP-OCRv5 ONNX** or **MangaOCR ViT+BERT ONNX** backends inside *Languages & OCR (Diller & OCR)* (higher CPU latency and one-time model download).
- **Windows Only:** Relies deeply on Win32 `WDA_EXCLUDEFROMCAPTURE`, DXGI Desktop Duplication, D3D11 HLSL, DirectComposition, WASAPI Loopback, and WinRT OCR (Windows 10 build 19041+ / Windows 11).

---

## Contributing & License

Contributions and PRs are welcome—see [CONTRIBUTING.md](CONTRIBUTING.md) for architecture notes, unsafe FFI safety conventions, and local test commands.

Released under the [PolyForm Noncommercial License 1.0.0](LICENSE) — free for personal and noncommercial use; selling or commercial use is prohibited without separate written permission. See [CHANGELOG.md](CHANGELOG.md) for full release history.
