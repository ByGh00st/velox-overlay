<div align="center">
  <img src="docs/assets/banner.svg" alt="Velox Overlay Banner" width="100%" />

  <br />
  <br />

  ![Platform](https://img.shields.io/badge/Platform-Windows%2010%202004%2B%20%2F%2011-0078D4?style=flat-square&logo=windows)
  ![Rust](https://img.shields.io/badge/Rust-2024%20Edition-DEA584?style=flat-square&logo=rust)
  ![Tauri](https://img.shields.io/badge/UI-Tauri%20v2%20%2B%20React%2019-24C8DB?style=flat-square&logo=tauri)
  ![Local RAM](https://img.shields.io/badge/Local%20INT8%20RAM-~76%20MB-10B981?style=flat-square)
  ![Lite RAM](https://img.shields.io/badge/Ultra--Lite%20RAM-~16%20MB-059669?style=flat-square)
  ![GPU Idle](https://img.shields.io/badge/Idle%20GPU-0.0%25-2563EB?style=flat-square)
  ![License](https://img.shields.io/badge/License-PolyForm%20Noncommercial%201.0.0-6366F1?style=flat-square)

  <p>
    <strong>Velox Overlay</strong> is a hardware-agnostic Windows desktop translator written in Rust. It captures text from any selected monitor, translates it locally or via your preferred backend, and renders background-matched translations directly in place with zero-redraw hardware scroll locking. Optional local live audio captions use CoreAudio WASAPI Loopback and Whisper-Tiny ONNX.
  </p>

  <p>
    <a href="#quick-start">Quick Start</a> •
    <a href="#how-it-works">Architecture</a> •
    <a href="#measured-performance">Benchmarks</a> •
    <a href="wiki/Home.md">Documentation Wiki</a> •
    <a href="#privacy--network-use">Privacy</a> •
    <a href="#current-limitations">Limitations</a>
  </p>
</div>

---

## Documentation Wiki

Full deep-dive guides, hardware tuning references, engine setup walkthroughs, and troubleshooting live in the **[Velox Overlay Wiki](wiki/Home.md)** (also published on the [GitHub Wiki](https://github.com/ByGh00st/velox-overlay/wiki)):

- **[Architecture & Scroll Pipeline](wiki/Architecture-and-Pipeline.md)** — `WDA_EXCLUDEFROMCAPTURE`, 1px 8-strip keyframe HLSL flow, zero-redraw `IDCompositionVisual::SetOffsetY`, viewport clipping, and hysteresis box locking
- **[Translation Engines & Models](wiki/Translation-Engines-and-Models.md)** — Local-First Firefox/Bergamot INT8 ONNX (`~76 MB` RAM), Ultra-Lite Online, Context-Aware BYOK / Ollama, and universal 19-language same-language guard
- **[OCR & Language Support](wiki/OCR-and-Language-Support.md)** — Adaptive small-text WinRT OCR upscaling, PaddleOCR PP-OCRv5 ONNX, MangaOCR ViT+BERT ONNX, and 20-language CJK/RTL support
- **[Games, Movies & Live Audio](wiki/Games-Movies-and-Audio.md)** — Borderless fullscreen `HWND_TOPMOST`, Cinema/Game Subtitle Mode (`Ctrl+Alt+G`), 100% local WASAPI + Whisper-Tiny captions (`Ctrl+Alt+A`), and Manga/Webtoon mode
- **[Configuration & Hotkeys](wiki/Configuration-and-Hotkeys.md)** — Automatic Hardware Profile tuning, full `config.json` schema, multi-monitor PerMonitorV2 DPI, and custom hotkey bindings
- **[Troubleshooting & FAQ](wiki/Troubleshooting-and-FAQ.md)** — OCR pack installation, rate-limit recovery, DRM/exclusive fullscreen guidance, WARP fallback, and crash logs

---

## Desktop Control Center

A clean 4-tab Windows 11 desktop interface built with **Tauri v2 + React 19 + strict TypeScript** (light & dark themes, **bilingual English / Turkish UI**, searchable 20-language selector across 19 targets + Auto Detect, 1-click **Auto-Tune for PC** hardware profiler, interactive custom hotkey recorder, and Windows Startup toggle). Closing the Control Center destroys the WebView2 process completely while the native **Rust + DirectComposition + Direct2D/DirectWrite** overlay stays active in the system tray with zero WebView overhead.

<div align="center">
  <img src="docs/assets/ui-preview.svg" alt="Velox Overlay Desktop Control Center Preview" width="94%" />
</div>

<br />

<div align="center">
  <img src="docs/assets/showcase.svg" alt="Velox Overlay Real-World Overlay Modes" width="96%" />
</div>

---

## Honest Comparison with Alternatives

| Feature | **Velox Overlay** | **Gaminik** *(Paid)* | **Translumo** | **LunaTranslator** | **YomiNinja** | **DeepL Pro** *(Paid)* |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **License** | **Noncommercial (Free)** | Paid | MIT | GPL | MIT | Paid |
| **Stack** | Rust / Tauri v2 | C++ / Cloud | C# (.NET) | Python / Qt | Electron | Native / Web |
| **In-Place Overlay** | **✅ Yes** | ✅ Static | ❌ Box | ⚠️ Floating | ⚠️ Boxes | ❌ Popup |
| **Hardware Scroll Lock** | **✅ ≤1-Frame (60–240+ Hz)** | ❌ No | ❌ No | ❌ No | ❌ No | ❌ No |
| **No Self-Capture** | **✅ `WDA_EXCLUDEFROMCAPTURE`** | ⚠️ Partial | — | — | ⚠️ Partial | — |
| **Active RAM** | **~16 MB Lite / ~76 MB Local INT8** | 150–400 MB | 250–900 MB | 200–700 MB | 450–950 MB | 180–350 MB |
| **Idle GPU / Static CPU** | **0.0% / 0%** | Low–Med | Low–Med | Low–Med | Medium | 0.0% |
| **Offline Translation** | **INT8 ONNX (EN→TR) / Ollama** | ❌ Cloud | OCR Only | ✅ Plugins | OCR + Local | ❌ Cloud |
| **Games & Live Audio** | **✅ Sub + Local WASAPI** | ⚠️ Manual Box | ✅ Box Mode | ✅ Hook + Box | ⚠️ Manual Box | ❌ No |
| **Same-Language Guard** | **✅ Universal (19 Languages)** | ⚠️ Basic | ❌ No | ⚠️ Partial | ❌ No | ✅ Yes |

### Where Competitors Still Win (100% Transparent)
- **Visual Novel Memory Hooking & Japanese Dictionaries:** **LunaTranslator** and **YomiNinja** (with Yomitan) remain the best choice for Japanese visual novels requiring direct process memory hooks and interactive furigana dictionary popups.
- **Heavily Warped Hand-Painted SFX:** Velox includes three local OCR engines (**WinRT OCR**, **PaddleOCR PP-OCRv5 ONNX**, and **MangaOCR ViT+BERT ONNX**), though heavily stylized hand-lettered comic SFX can still challenge any local OCR compared to large cloud vision models.
- **Built-In Offline Language Coverage:** The bundled 34.5 MB local ONNX INT8 model currently targets **English → Turkish**; for 100% offline multi-language prose across all 20 languages, use the **1-click Local Ollama presets** (`qwen2.5:3b`, `gemma3:4b`, `llama3.2:3b`) in BYOK mode.
- **Where Velox Overlay Leads:** Native Rust performance, hardware-agnostic **≤1-frame zero-redraw scroll locking across 60–240+ Hz**, **~76 MB local INT8 NMT** (`~16 MB` in Ultra-Lite), **0.0% idle GPU & 0% static-page CPU**, **adaptive small-text OCR**, **universal 19-language same-language suppression**, **jitter-free hysteresis box locking**, and **100% local WASAPI + Whisper-Tiny audio captions**.

---

## How It Works

<div align="center">
  <img src="docs/assets/architecture.svg" alt="Velox Overlay Dual-Lane Visual and Local Audio Pipeline Architecture" width="100%" />
</div>

### Core Engineering Architecture
1. **Zero Self-Capture Feedback Loop:** The click-through overlay HWND sets `SetWindowDisplayAffinity(hwnd, WDA_EXCLUDEFROMCAPTURE)`. You see the translated overlays on screen while DXGI Desktop Duplication captures clean underlying source pixels with zero hide-capture-show flicker.
2. **Universal ≤1-Frame Hardware Scroll Engine (60–240+ Hz, Any GPU/Resolution):**
   - **1px Full-Vertical 8-Strip Keyframe Correlation (`cs_5_0` HLSL):** Dynamically scales to any monitor height (720p–4K, ultrawide, portrait), excludes static browser chrome/taskbar margins, uses contrast-aware 12-tap row signatures anchored to a keyframe (with automatic long-scroll re-anchoring), and requires trimmed-median consensus so smooth-scroll tails never accumulate quantization drift.
   - **Zero-Redraw DirectComposition Scroll:** Active scrolling shifts rendered overlays purely via `IDCompositionVisual::SetOffsetY` + `Commit()` (`< 0.05 ms`, zero Direct2D redraws, zero `Present()` calls) inside a static 2-visual `IDCompositionRectangleClip` matching the foreground scrollable viewport so boxes never bleed over browser tabs or the taskbar.
   - **Coordinate-Compensated Waves & Instant Cancel:** Minor scroll tails shift completed scan coordinates seamlessly; large page jumps (`> 35%` viewport) immediately cancel stale in-flight NMT jobs via an `AtomicU64` generation epoch.
3. **Rock-Solid Box Stability (Zero Popping or Grow/Shrink Jitter):**
   - **Wave-Invariant Precomputed Bounds:** Before streaming Wave 1 (`B = 4` micro-batches) publishes, neighbor expansion limits (`max_expand_w`, `max_expand_h`) are computed against *all* detected OCR blocks so early waves never grow and later shrink when neighboring waves arrive.
   - **Hysteresis Deadband & Enclosing Dirty ROIs:** On static/hover/dirty scans, OCR micro-jitter (`<= 5 px` position or `<= 8×5 px` size) is frozen in place, and partial dirty rectangles automatically expand to enclose any intersected multi-line paragraph so paragraphs are never sliced in half. After scrolling stops, a single post-scroll settle pass snaps `(x, y)` to `±0 px` via L1 cache hits (`< 0.01 ms`, zero redundant NMT) while keeping box dimensions and font size locked.
4. **Adaptive Small-Text OCR & Universal 19-Language Guard:**
   - **Never Downscales:** Crops tightly to the foreground client viewport, applies adaptive bilinear upscaling (`1.45×` full viewport on standard DPI, `2.0×` targeted ROIs, `1.0×` native 4K high-DPI) + `16 px` edge-replicated border padding, and inverse-maps bounding boxes back to exact physical pixels (`±0.5 px`).
   - **Smart Auto-OCR Selection:** For `Auto → Target`, WinRT OCR never blindly defaults to `target_lang` when an English/non-target Latin pack is installed.
   - **Universal Same-Language Guard:** Competitive stopword, diacritic, morphological suffix, and Unicode script detection across all 19 supported languages prevents translating text that is already in the user's target language—while staying resilient to isolated OCR confusables on foreign prose/subtitles.
5. **Fast Low-RAM Local NMT + Streaming Waves:**
   - Default local `EN → TR` uses **Firefox Translations / Bergamot Student INT8 SSRU ONNX** (`34.5 MB` total, 6 SHA-256 pinned files, pure-Rust SentencePiece Unigram Viterbi tokenizer, automatic long-paragraph sentence splitting), strict low-RAM ONNX Runtime settings (`arena_allocator = false`, `memory_pattern = false`, `allow_spinning = 0`), progressive `B = 4` center-first streaming waves, and automatic idle session unloading (`180s` default, reclaiming RAM down to `~0.1 MB`).
6. **Hardware Auto-Profiler & Low-Impact Scheduling:**
   - Automatically detects physical CPU cores, monitor refresh rate (`EnumDisplaySettings`), DXGI GPU tier (discrete / iGPU / WARP fallback), and DPI scaling (`PerMonitorV2`) to configure optimal FPS, thread count, and motion backend for any Windows 10/11 PC.

---

## Measured Performance

Measured in `--release` on a **6-core x86-64 desktop CPU + 4 GB Direct3D 11 GPU (Windows 11, 1080p)**:

| Component / Metric | Measured Result | Notes |
| :--- | :--- | :--- |
| **Local INT8 NMT (`firefox-en-tr-int8`, 12 blocks)** | **129–168 ms** / screen (`~12 ms`/block) | Batched `B=4` streaming waves + auto sentence split |
| **Local INT8 Active Working Set RAM** | **76.1 MB** active → **0.1 MB** after idle unload | `arena_allocator=false`, `memory_pattern=false`, 180s idle eviction |
| **CLI Headless RAM (`velox-overlay.exe`, Ultra-Lite)** | **14.3–14.8 MB** idle / **16.1 MB** active | Measured via `K32GetProcessMemoryInfo` (zero WebView) |
| **Desktop Control Center (`velox-desktop.exe`)** | **~29–44 MB** native host | Closing Settings destroys `msedgewebview2.exe` completely |
| **1px 8-Strip HLSL Keyframe Flow** | **794 µs** (720p) • **1,348 µs** (1080p) • **1,437 µs** (1440p) | **0.00 px** drift across multi-step dense-text scroll |
| **Zero-Redraw Hardware Scroll Commit** | **< 0.05 ms** (`SetOffsetY` + `Commit()`) | Zero D2D redraws, zero `Present()`, 2-visual viewport clip |
| **Adaptive Small-Text WinRT OCR (10–12 px text)** | **4/4 lines** detected (`29.5 ms`, `±0.5 px` X accuracy) | `1.45×–2.0×` upscale + `16 px` border pad + exact inverse map |
| **L1 `xxh3_64` LRU Cache Hit (scroll-back & settle)** | **< 0.01 ms** | Zero redundant NMT calls on re-snap |
| **Static Screen Idle CPU / GPU** | **0% CPU / 0.0% GPU** | Spatial dirty-rect clustering + event-driven DirectComposition |
| **Live Local Audio (`WASAPI + Whisper-Tiny ONNX`)** | **100% local** 16 kHz VAD + 80-mel FFT | INT8 encoder + merged Q4 decoder (SHA-256 pinned) |

---

## Privacy & Network Use

- **Zero Telemetry & Zero Accounts:** No analytics, no crash-upload servers, no login walls, and no background auto-updaters.
- **Local Capture & Local Audio Transcription:** Screen frames never leave your PC. Raw WASAPI audio is transcribed locally by Whisper-Tiny ONNX; only resulting text is translated by the selected engine.
- **Transparent Engine Network Behavior:**
  - **`Offline` (Local-First ONNX):** 100% local on-device translation for **English → Turkish** after the one-time 34.5 MB SHA-256 verified model download. Unsupported language pairs stop explicitly or route only when you choose Ultra-Lite/BYOK.
  - **`Ultra-Lite` (Fast Online):** Sends detected text strings (never screenshots or audio) over HTTPS across all 20 languages, with L1 LRU caching and automatic rate-limit reporting.
  - **`BYOK` (Bring Your Own Key / Local Ollama):** Sends text + optional rolling dialogue context (`0–12` lines) to your configured DeepL, Gemini, OpenAI, or local Ollama endpoint (`127.0.0.1:11434`). Keys are stored locally in `%LOCALAPPDATA%\velox-overlay\secrets.json` and never exposed back to the UI over IPC.
- **Model Integrity:** All ONNX downloads stream into `.part` staging files and are verified against pinned SHA-256 digests before activation.

---

## Quick Start

### 1. Download Prebuilt Windows Installer or Portable Binary (No Rust Required)

Download the Windows installer (`.exe` / `.msi`), portable desktop app, or CLI from [GitHub Releases](https://github.com/ByGh00st/velox-overlay/releases/latest) along with `SHA256SUMS.txt`.

### 2. Or Build from Source (Windows 10 2004+ / Windows 11, Rust 2024, Node 20+)

```powershell
# Builds the React/Vite UI (embedded via custom-protocol), CLI, and Tauri desktop app
.\scripts\build_release_clean.ps1
```

### 3. (Recommended) Install Windows OCR Language Packs

Velox works out of the box with your installed Windows OCR pack. For best accuracy on English, Japanese, German, Russian, Chinese, Korean, or Arabic, run PowerShell **as Administrator**:

```powershell
# Install English OCR pack
.\scripts\install_en_ocr.ps1

# Or install any supported language pack (e.g. ja-JP, de-DE, ru-RU, zh-CN, ko-KR)
.\scripts\install_ocr_pack.ps1 -Lang ja-JP
```

You can also use **1-Click Local EN → TR Setup** or download **PaddleOCR PP-OCRv5 / MangaOCR** directly inside the **Languages & OCR** tab.

### 4. Run

```powershell
# Launch the 4-tab Tauri v2 Desktop Control Center (recommended)
.\target\release\velox-desktop.exe

# Or run the headless CLI / tray overlay
.\target\release\velox-overlay.exe

# Cinema / Game Subtitle Mode (200 ms) & Live Local Audio Captions
.\target\release\velox-overlay.exe --subtitle-mode --from en --to tr
.\target\release\velox-overlay.exe --audio-captions --from ja --to en

# Multi-language & Offline CLI examples
.\target\release\velox-overlay.exe --mode offline --from en --to tr
.\target\release\velox-overlay.exe --from de --to en
.\target\release\velox-overlay.exe --translate --from de --to en "Einstellungen und Anzeigeoptionen"
.\target\release\velox-overlay.exe --check-env
```

---

## Global Hotkeys (Fully Customizable)

Defaults use conflict-free **`Ctrl + Alt + Key`** chords (avoiding NVIDIA / AMD overlay conflicts) and can be rebound in **Settings & Hotkeys**:

| Default Hotkey | Action |
| :--- | :--- |
| `Ctrl + Alt + T` | Toggle overlay visibility on / off |
| `Ctrl + Alt + S` | Interactive region-select capture (lock to a manga panel, dialogue box, or caption bar) |
| `Ctrl + Alt + G` | Toggle **Cinema & Game Subtitle Mode** (200 ms lower-band poll + camera-motion immunity) |
| `Ctrl + Alt + A` | Toggle **Live System Audio Captions** (100% local WASAPI Loopback + Whisper-Tiny ONNX) |
| `Ctrl + Alt + P` | Pause / resume screen tracking |
| `Ctrl + Alt + R` | Force immediate full-screen rescan |
| `Ctrl + Alt + Q` | Stop active overlay engine (keeps Control Center / tray open) |
| `Ctrl + Alt + X` | **Hard Shutdown** — instantly destroys overlay and exits (`< 1 ms`) |

---

## Current Limitations

- **Exclusive Fullscreen Games & Hardware-DRM Video:** True exclusive fullscreen games and Widevine L1 / PlayReady DRM streams block Windows desktop capture by OS design. Switch games to **Borderless Windowed** mode, or use **Live System Audio Captions (`Ctrl + Alt + A`)** which captures audio via WASAPI independently of video DRM.
- **Stylized Fonts & OCR Trade-Offs:** Default **WinRT OCR** (with adaptive small-text upscaling) is fastest for browsers, PDFs, UI, and subtitles. For stylized game typography or vertical Japanese manga with furigana, switch to **PaddleOCR PP-OCRv5 ONNX** or **MangaOCR ViT+BERT ONNX** in *Languages & OCR*.
- **Windows Only:** Built specifically around Win32 `WDA_EXCLUDEFROMCAPTURE`, DXGI Desktop Duplication, D3D11 HLSL `cs_5_0`, DirectComposition, WASAPI Loopback, and WinRT OCR (Windows 10 build 19041+ / Windows 11).

---

## Contributing & License

Contributions and pull requests are welcome—see [CONTRIBUTING.md](CONTRIBUTING.md) for architecture conventions, `unsafe` FFI safety rules, and test commands (`cargo test --workspace`).

Released under the [PolyForm Noncommercial License 1.0.0](LICENSE) — free for personal and noncommercial use; selling or commercial use is prohibited without separate written permission. See [CHANGELOG.md](CHANGELOG.md) for release history.
