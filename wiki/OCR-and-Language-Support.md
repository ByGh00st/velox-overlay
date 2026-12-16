# OCR & Language Support

Velox Overlay ships **three local OCR backends** (all running on-device) and supports **20 language entries** (`Auto Detect` + 19 target languages) with authentic DirectWrite typography.

## 1. Local OCR Backends

| Backend | Best For | Speed | Model Download |
| :--- | :--- | :--- | :--- |
| **Windows WinRT OCR** *(Default)* | Browsers, PDFs, Office apps, crisp game subtitles | **11–30 ms** | Built into Windows (`0 MB` extra RAM) |
| **PaddleOCR PP-OCRv5 ONNX** | Stylized fonts, low-contrast UI, 90° vertical text, when Windows OCR packs aren't installed | Medium (CPU ONNX) | One-click download in *Languages & OCR* |
| **MangaOCR ViT+BERT ONNX** | Vertical Japanese manga speech bubbles & dense furigana | Medium (CPU ONNX) | One-click download in *Languages & OCR* |

## 2. Adaptive Small-Text WinRT OCR Pipeline

Standard `Windows.Media.Ocr` often misses `10–14 px` dense web paragraphs and small UI labels. Velox solves this hardware-agnostically (`src/ocr/winrt.rs`):

- **Foreground Client-Area Crop:** Excludes Windows taskbar and top browser chrome from full-screen OCR to cut pixel count and latency.
- **Zero Downscaling + Sharpened Hermite SWAR Upscaling:**
  - Targeted region selections & subtitle bands: **2.0×** sharpened SWAR upscale (capped at `OcrEngine::MaxImageDimension`).
  - Standard-DPI (`<= 1.25×` / 1080p) full-viewport and automatic ROI scans: **1.45×** sharpened SWAR upscale written directly into the locked WinRT `SoftwareBitmap` using Hermite S-curve weights + an in-place L1 3-tap horizontal unsharp pass (`+0.375` edge boost) so thin serif stems (`w`, `v`, `n`, `m`) stay sharp with zero intermediate heap allocations.
  - Native 4K / high-DPI full scans: **1.0×** via GPU `IDirect3DSurface` zero-copy interop (with automatic CPU staging fallback if a driver or WARP surface rejects interop).
- **16 px Edge-Replicated Border Padding:** Prevents glyph clipping along ROI edges.
- **Exact Inverse Coordinate Mapping:** Subtracts padding, divides by exact `(scale_x, scale_y)`, and adds `(roi_x, roi_y)` for `±0.5 px` physical pixel alignment across 100%, 125%, 150%, and 200% Windows DPI scaling.

### Smart `Auto → Target` OCR Language Selection & Missing Pack Guard
- When `source_lang == "auto"`, Velox never blindly selects `target_lang` for Windows OCR if a non-target Latin pack (such as `en-US` or `en-GB`) is installed—preventing target-language OCR heuristics from corrupting foreign words.
- Whenever `WinRT OCR` is active and the required Windows OCR pack for your source language is missing, the Desktop Control Center displays a prominent **missing OCR pack warning banner** at the top of the dashboard with 1-click **Switch to PaddleOCR**, **Copy Admin Install Command**, and **Languages & OCR** shortcuts.

## 3. Installing Windows OCR Language Packs

Run PowerShell **as Administrator** to install additional native Windows OCR packs:

```powershell
# English (recommended when reading English pages/games on a non-English Windows install)
.\scripts\install_en_ocr.ps1

# Any other supported BCP-47 tag (e.g., ja-JP, de-DE, fr-FR, ru-RU, zh-CN, ko-KR, ar-SA)
.\scripts\install_ocr_pack.ps1 -Lang ja-JP
```

You can also inspect installed Windows OCR packs and copy the install commands directly inside the **Languages & OCR** tab of the Desktop Control Center.

## 4. Supported Languages (20 Total)

- **Source:** `Auto Detect` (`auto`) plus all 19 languages below.
- **Targets (19):**
  - **Latin:** English (`en`), Turkish (`tr`), German (`de`), French (`fr`), Spanish (`es`), Italian (`it`), Portuguese (`pt`), Dutch (`nl`), Polish (`pl`), Swedish (`sv`)
  - **Cyrillic:** Russian (`ru`), Ukrainian (`uk`)
  - **East Asian (CJK):** Japanese (`ja`), Chinese Simplified (`zh-CN`), Chinese Traditional (`zh-TW`), Korean (`ko`)
  - **RTL & Other Scripts:** Arabic (`ar` — full DirectWrite RTL reading direction & trailing alignment), Greek (`el`), Hindi (`hi`)
