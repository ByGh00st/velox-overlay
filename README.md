<div align="center">
  <img src="docs/assets/banner.svg" alt="Velox Overlay Banner" width="100%" />

  <br />
  <br />

  ![Platform](https://img.shields.io/badge/Platform-Windows%2010%202004%2B%20%2F%2011-0078D4?style=flat-square&logo=windows)
  ![Rust](https://img.shields.io/badge/Rust-2024%20Edition-DEA584?style=flat-square&logo=rust)
  ![Tauri](https://img.shields.io/badge/UI-Tauri%20v2%20%2B%20React%2019-24C8DB?style=flat-square&logo=tauri)
  ![Local RAM](https://img.shields.io/badge/Local%20INT8%20RAM-~22--36%20MB-10B981?style=flat-square)
  ![Offline Pairs](https://img.shields.io/badge/Offline%20INT8-32%20Packs%20%2F%20272%20Pairs-2563EB?style=flat-square)
  ![Lite RAM](https://img.shields.io/badge/Ultra--Lite%20RAM-~16%20MB-059669?style=flat-square)
  ![GPU Idle](https://img.shields.io/badge/Idle%20GPU-0.0%25-2563EB?style=flat-square)
  ![License](https://img.shields.io/badge/License-PolyForm%20Noncommercial%201.0.0-6366F1?style=flat-square)

  <p>
    <strong>Velox Overlay</strong> is a hardware-agnostic Windows desktop translator written in Rust. It captures text from any selected monitor, translates it locally or via your preferred backend, and renders background-matched translations directly in place with jitter-free hardware scroll &amp; middle-click autoscroll locking. Optional local live audio captions use per-application CoreAudio WASAPI Process Loopback and Whisper-Tiny ONNX.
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

- **[Codebase & Architecture Guide](docs/CODEBASE_GUIDE.md)** — Complete developer walkthrough: file-by-file module map (`src/`, `src-tauri/`, `ui/`), 5-thread concurrency topology, end-to-end frame lifecycle, incomplete-wave recovery invariants, and "where to edit" reference
- **[Architecture & Scroll Pipeline](wiki/Architecture-and-Pipeline.md)** — `WDA_EXCLUDEFROMCAPTURE` (+ verified 2-VSync OBS/Discord cloak), 1px 8-strip keyframe HLSL flow with integer-snapped `0.75 px` hysteresis, middle-click autoscroll (`⇕`) & reading-speed cruise-scan, ClearType-free HLSL color consensus, and hysteresis box locking
- **[Translation Engines & Models](wiki/Translation-Engines-and-Models.md)** — **32 on-demand INT8 ONNX packs** (`24 Firefox INT8` + `8 Opus-MT INT8`) + **240 automatic 2-hop EN pivot pairs = 272 offline pairs** (`~22–36 MB` active RAM on Firefox INT8), Ultra-Lite Online, Context-Aware BYOK / Ollama, and strengthened universal 19-language same-language guard
- **[OCR & Language Support](wiki/OCR-and-Language-Support.md)** — Sharpened Hermite + 3-tap unsharp SWAR small-text WinRT OCR, missing Windows OCR pack dashboard banner, PaddleOCR PP-OCRv5 ONNX, MangaOCR ViT+BERT ONNX, and 20-language CJK/RTL support
- **[Games, Movies & Live Audio](wiki/Games-Movies-and-Audio.md)** — Borderless fullscreen `HWND_TOPMOST`, Cinema/Game Subtitle Mode (`Ctrl+Alt+G`), **per-application isolated WASAPI Process Loopback** + Whisper-Tiny ONNX (`Ctrl+Alt+A`), and upgraded Manga/Webtoon speech-bubble mode
- **[Configuration & Hotkeys](wiki/Configuration-and-Hotkeys.md)** — Automatic Hardware Profile tuning, full `config.json` schema (including per-app audio loopback & output device selection), multi-monitor PerMonitorV2 DPI, and custom hotkey bindings
- **[Troubleshooting & FAQ](wiki/Troubleshooting-and-FAQ.md)** — Missing Windows OCR pack banner & pack installation, rate-limit recovery, DRM/exclusive fullscreen guidance, WARP fallback, and crash logs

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
| **No Self-Capture** | **✅ `WDA_EXCLUDEFROMCAPTURE` (+ OBS/Discord Toggle)** | ⚠️ Partial | — | — | ⚠️ Partial | — |
| **Active RAM** | **~16 MB Lite / ~22–36 MB Firefox INT8** | 150–400 MB | 250–900 MB | 200–700 MB | 450–950 MB | 180–350 MB |
| **Idle GPU / Static CPU** | **0.0% / 0%** | Low–Med | Low–Med | Low–Med | Medium | 0.0% |
| **Offline Translation** | **✅ 32 INT8 Packs (272 Pairs) / Ollama** | ❌ Cloud | OCR Only | ✅ Plugins | OCR + Local | ❌ Cloud |
| **Games & Live Audio** | **✅ Sub + Per-App WASAPI** | ⚠️ Manual Box | ✅ Box Mode | ✅ Hook + Box | ⚠️ Manual Box | ❌ No |
| **Same-Language Guard** | **✅ Universal (19 Languages)** | ⚠️ Basic | ❌ No | ⚠️ Partial | ❌ No | ✅ Yes |

### Where Competitors Still Win (100% Transparent)
- **Visual Novel Memory Hooking & Japanese Dictionaries:** **LunaTranslator** and **YomiNinja** (with Yomitan) remain the best choice for Japanese visual novels requiring direct process memory hooks and interactive furigana dictionary popups.
- **Heavily Warped Hand-Painted SFX:** Velox includes three local OCR engines (**WinRT OCR**, **PaddleOCR PP-OCRv5 ONNX**, and **MangaOCR ViT+BERT ONNX**), though heavily stylized hand-lettered comic SFX can still challenge any local OCR compared to large cloud vision models.
- **Greek (`el`) Offline Pack:** 17 of 18 supported languages (`18/19` codes including `zh-CN`/`zh-TW`) now translate **100% offline in every direction (`272 pairs`)** via 32 on-demand SHA-256 verified INT8 ONNX packs; only Greek (`el`) currently uses Online Fallback or Local Ollama because no compact INT8 ONNX export exists yet.
- **Where Velox Overlay Leads:** Native Rust performance, hardware-agnostic **≤1-frame jitter-free scroll & middle-click autoscroll locking across 60–240+ Hz**, **32 on-demand INT8 packs / 272 offline pairs** at **`~22–36 MB` active RAM** (`~16 MB` in Ultra-Lite), **0.0% idle GPU & 0% static-page CPU**, **sharpened zero-copy SWAR small-text OCR**, **ClearType-free HLSL color consensus**, **universal 19-language same-language suppression**, **pixel-flush hysteresis box locking**, optional **Discord/OBS stream visibility**, and **100% local per-application WASAPI Process Loopback + Whisper-Tiny audio captions**.

---

## How It Works

<div align="center">
  <img src="docs/assets/architecture.svg" alt="Velox Overlay Dual-Lane Visual and Local Audio Pipeline Architecture" width="100%" />
</div>

### Core Engineering Architecture
1. **Zero Self-Capture Feedback Loop (+ Verified Discord/OBS Visibility):** By default, the click-through overlay HWND sets `SetWindowDisplayAffinity(hwnd, WDA_EXCLUDEFROMCAPTURE)` so DXGI Desktop Duplication captures clean underlying source pixels with zero flicker while keeping overlays private. Enabling **Show Overlay on Screen Share (Discord / OBS)** switches to `WDA_NONE` and uses a fail-closed 2-VSync DWM cloak settle handshake (`wait_for_dwm_cloak_settle`) so live OCR and GPU optical flow never self-capture rendered translation overlays.
2. **Universal ≤1-Frame Jitter-Free Hardware Scroll & Middle-Click Autoscroll (`⇕`) Engine (60–240+ Hz):**
   - **1px Full-Vertical 8-Strip Keyframe Correlation (`cs_5_0` HLSL):** Dynamically scales to any monitor height (720p–4K, ultrawide, portrait), excludes static browser chrome/taskbar margins, uses contrast-aware 12-tap row signatures anchored to a keyframe with sparse-white-panel sensitivity, large-jump incremental cross-checking, and **integer-snapped `0.75 px` keyframe hysteresis** (`0.00 px` cumulative drift, zero sub-pixel parabolic tremble).
   - **Zero-Redraw Integer-Snapped DirectComposition Scroll:** Active scrolling shifts rendered overlays purely via integer-snapped `IDCompositionVisual::SetOffsetX/Y` + `Commit()` (`< 0.05 ms`, zero Direct2D redraws, zero `Present()`, zero sub-pixel text shimmer) inside a static 2-visual `IDCompositionRectangleClip` matching the foreground scrollable viewport.
   - **Middle-Click Autoscroll (`⇕`) & Reading-Speed Cruise-Scan:** A Win32 Raw Input state machine tracks browser middle-click autoscroll seamlessly across 60–240+ Hz (time-normalized velocity gate + sustained slow-scroll lock). During steady reading scroll (`<= 420 px/s`), Velox fires cruise-scans every `>= 240 px`, filters half-clipped bubbles entering the viewport edge, compensates in-flight OCR coordinates continuously, and aborts stale NMT jobs if cumulative scroll exceeds `45%` of the viewport.
3. **ClearType-Free Color Consensus, Manga Bubble Cohesion & Box Stability:**
   - **HLSL 16-Bin Mode-Cluster Perimeter & 12×6 Ink Consensus:** Rejects invading neighboring text lines on white/light pages, eliminates 1px ClearType RGB subpixel fringes and minority footnote links, and preserves genuine saturated colored headings (`>= 4.5:1` WCAG contrast) inside full-opacity (`1.0`) borderless fills.
   - **Wave-Invariant Bounds & Post-Scroll Deadband:** Neighbor expansion limits (`max_expand_w`, `max_expand_h`) are precomputed before Wave 1 (`B = 4`) publishes, static/hover rescans freeze micro-jitter (`IoU >= 0.70` + `>= 80%` text similarity, `<= 5 px`), and post-scroll settle ignores `< 1.5 px` sub-pixel wobble.
   - **Manga / Webtoon Speech-Bubble Pipeline:** Automatically detects and normalizes ALL-CAPS comic lettering, repairs common comic OCR misreads (`l'm` / `l don't` → `I`, `D0N'T` → `DON'T`, `1 → I`), clusters whole speech bubbles for MangaOCR ViT+BERT, handles dark narration boxes via polarity-inverted PaddleOCR retries, draws oval/capsule bubble masks clamped inside measured bubble walls with `SemiBold` typography, supports a per-series **Glossary (`Sözlükçe`)** across all engines, and provides a toggleable **SFX filter**.
4. **Sharpened SWAR Small-Text OCR, Missing Pack Guard & Universal 19-Language Filter:**
   - **Sharpened Hermite + 3-Tap Unsharp SWAR Upscaling:** Crops tightly to the foreground client viewport and upscales (`1.45×–2.0×` + `16 px` border pad, `1.0×` on native 4K) directly into the locked WinRT `SoftwareBitmap` using sharpened Hermite S-curve weights + an in-place L1 3-tap horizontal unsharp pass (`+0.375` edge boost) so thin serif glyphs stay razor sharp (`±0.5 px`).
   - **Missing Windows OCR Pack Dashboard Warning:** Automatically detects when WinRT OCR lacks the pack for your selected source language and displays an actionable dashboard banner with 1-click **Switch to PaddleOCR** and **Copy Admin Install Command** buttons.
   - **Strengthened Universal Same-Language Guard:** Competitive stopword, diacritic, morphological suffix, and Unicode script detection across all 19 supported languages—including explicit `src → dst` protection against same-language UI/chat labels while remaining resilient to isolated OCR confusables.
5. **Universal Multi-Language Local INT8 NMT (32 Packs / 272 Pairs, ~22–36 MB RAM):**
   - **24 Firefox Translations / Bergamot Student INT8 SSRU packs** (`~34–56 MB` each) + **8 Xenova Opus-MT INT8 packs** (`~101–110 MB` each: `tr-en`, `ja-en`, `ko-en`, `zh-en`, `ar-en`, `hi-en`, `sv-en`, `en-sv`), all **on-demand 1-click downloadable** in *Languages & OCR* with pinned **SHA-256** verification and pure-Rust SentencePiece Unigram Viterbi tokenization.
   - **Automatic 2-Hop English Pivot (`src → en → dst`):** Combines any `X → EN` + `EN → Y` pack locally (e.g. `JA → EN → TR` for offline manga, `KO → EN → TR` for webtoons, `DE → EN → TR`, `TR → EN → DE`) with strictly bounded RAM (**max 1 active session** for 1-hop, **max 2** for 2-hop).
   - **Aggressive Low-RAM Engine:** Enforces `arena_allocator = false`, `memory_pattern = false`, `session.use_env_allocators = 1`, `session.disable_prepacking = 1`, `session.set_denormal_as_zero = 1`, post-load `K32EmptyWorkingSet`, `45s` default idle unload, and WebView2 teardown on *Hide to Tray*.
6. **Per-Application WASAPI Process Loopback & Hardware Auto-Profiler:**
   - **Isolated App Audio Capture:** Uses Windows 10/11 `PROCESS_LOOPBACK_MODE_INCLUDE_TARGET_PROCESS_TREE` to capture audio exclusively from a chosen browser, video player, or game (including child audio processes like Chromium Audio Service) so Discord voice chat and background notifications never bleed into local Whisper-Tiny ONNX captions. Also supports selecting a specific Windows output device and deleting/redownloading the Whisper model with live progress.
   - **Hardware Auto-Profiler:** Automatically detects physical CPU cores, monitor refresh rate (`EnumDisplaySettings`), DXGI GPU tier (discrete / iGPU / WARP fallback), and DPI scaling (`PerMonitorV2`) to configure optimal FPS, thread count, and motion backend for any Windows 10/11 PC.

---

## Measured Performance

Measured in `--release` on a **6-core x86-64 desktop CPU + 4 GB Direct3D 11 GPU (Windows 11, 1080p)**:

| Component / Metric | Measured Result | Notes |
| :--- | :--- | :--- |
| **Local Firefox INT8 (`en-tr`, 12 blocks)** | **129–169 ms** / screen (`~12 ms`/block) | **25.2 MB** active RAM • `B=4` waves + auto sentence split |
| **Local Multi-Pair & 2-Hop Pivot (`de→en→tr`, `ja→en→tr`)** | **21.9–36.5 MB** active RAM (Firefox / mixed pivot) | `tr→en` Opus-MT INT8: **114.6 MB** active RAM • `45s` idle eviction |
| **CLI Headless RAM (`velox-overlay.exe`, Ultra-Lite)** | **14.3–14.8 MB** idle / **16.1 MB** active | Measured via `K32GetProcessMemoryInfo` (zero WebView) |
| **Desktop Control Center (`velox-desktop.exe`)** | **~29–44 MB** native host | *Hide to Tray* / closing UI destroys `msedgewebview2.exe` completely |
| **1px 8-Strip HLSL Keyframe Flow** | **794 µs** (720p) • **1,348 µs** (1080p) • **1,437 µs** (1440p) | **0.00 px** drift • integer-snapped `0.75 px` hysteresis (zero tremble) |
| **Zero-Redraw Hardware Scroll Commit** | **< 0.05 ms** (integer `SetOffsetX/Y` + `Commit()`) | Zero D2D redraws, zero `Present()`, 2-visual viewport clip |
| **Sharpened SWAR Small-Text WinRT OCR (10–12 px)** | **4/4 lines** detected (**27.1 ms**, `±0.5 px` X accuracy) | Hermite S-curve + L1 3-tap unsharp directly into `SoftwareBitmap` |
| **L1 `xxh3_64` LRU Cache Hit (scroll-back & settle)** | **< 0.01 ms** | Zero redundant NMT calls on re-snap |
| **Static Screen Idle CPU / GPU** | **0% CPU / 0.0% GPU** | Spatial dirty-rect clustering + event-driven DirectComposition |
| **Live Local Audio (`WASAPI + Whisper-Tiny ONNX`)** | **100% local** 16 kHz VAD + 80-mel FFT | Per-app Process Loopback isolation + INT8/Q4 Whisper (SHA-256) |

---

## Privacy & Network Use

- **Zero Telemetry & Zero Accounts:** No analytics, no crash-upload servers, no login walls, and no background auto-updaters.
- **Local Capture & Local Audio Transcription:** Screen frames never leave your PC. Raw WASAPI audio is transcribed locally by Whisper-Tiny ONNX; only resulting text is translated by the selected engine.
- **Transparent Engine Network Behavior:**
  - **`Offline` (Local-First ONNX):** 100% local on-device translation across **32 on-demand SHA-256 verified INT8 packs** (`24 Firefox INT8` + `8 Opus-MT INT8`) and **240 automatic 2-hop English pivot pairs (272 pairs total)**. If a pack is not yet downloaded (or for Greek `el`), Velox seamlessly uses Ultra-Lite online fallback and displays a clear 1-click Download prompt in the UI.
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
