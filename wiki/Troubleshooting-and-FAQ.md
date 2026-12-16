# Troubleshooting & FAQ

## 1. Windows OCR reports a missing language pack or misreads English letters

If your Windows installation only has a non-English OCR pack (e.g. `tr` or `de-DE`), the Desktop Control Center now surfaces a prominent **amber warning banner** at the top of the dashboard when `WinRT OCR` is active, and WinRT OCR may otherwise confuse diacritics on English text.

- **Recommended fix:** Click **Copy Install Cmd** on the dashboard banner or run PowerShell **as Administrator** to install the English OCR pack:
  ```powershell
  .\scripts\install_en_ocr.ps1
  ```
- **Alternative (no Admin required):** Click **Switch to PaddleOCR** right on the dashboard banner (or open **Languages & OCR** and select **PaddleOCR PP-OCRv5 ONNX** / **1-Click Local EN → TR Setup**), which runs completely independently of Windows OCR packs.

## 2. Overlay does not appear on top of a fullscreen game or video

- **Games:** Switch from *Exclusive Fullscreen* to **Borderless Windowed** mode. Exclusive fullscreen bypasses DWM composition and blocks DXGI Desktop Duplication.
- **DRM Video (Netflix / Prime / Disney+):** Hardware DRM (Widevine L1 / PlayReady) masks video frames from desktop capture by OS design. Use **Live Local Audio Captions (`Ctrl + Alt + A`)** instead, which translates audio via WASAPI Loopback independently of DRM.

## 3. Ultra-Lite online mode returns HTTP 429 (Rate Limited)

Public translation endpoints temporarily rate-limit bursts of rapid scrolling.

- Wait briefly before retrying, **or**
- Switch to **Local-First (ONNX)** for 100% offline `EN → TR`, **or**
- Switch to **BYOK** with a local **Ollama** model (`qwen2.5:3b`, `gemma3:4b`) or your own DeepL/Gemini/OpenAI key.

## 4. Running `velox-desktop.exe` shows "localhost refused to connect"

This only happens if `velox-desktop.exe` was compiled with plain `cargo build --release` without Tauri's embedded asset feature (`--features custom-protocol`). Always build release binaries using:

```powershell
.\scripts\build_release_clean.ps1
```

That script builds `ui/dist` and embeds it directly inside `velox-desktop.exe` with zero runtime dependency on `localhost:5173`.

## 5. Legacy GPU or Remote Desktop / VM without Hardware D3D11

Velox automatically falls back to Windows **WARP** software rendering and CPU staging readbacks if hardware DXGI/D3D11 interop is unavailable. If a legacy GPU driver stalls on optical flow, toggle `enable_gpu_optical_flow` off in *Settings & Hotkeys* (or re-run **Auto-Tune for PC**).

## 6. Crash Logs & Diagnostics

- Run `.\target\release\velox-overlay.exe --check-env` to inspect detected monitors, DPI scales, GPU adapter, installed WinRT OCR packs, and local ONNX model readiness.
- If an unexpected panic ever occurs, Velox captures a clean unwind backtrace into:
  ```text
  %LOCALAPPDATA%\velox-overlay\crash.log
  ```
  Attach the relevant excerpt when opening a GitHub Issue.
