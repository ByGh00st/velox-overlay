# Configuration & Hotkeys

All settings changed in the Desktop Control Center are persisted automatically to:

```text
%LOCALAPPDATA%\velox-overlay\config.json
```

## 1. Automatic Hardware Profile (`Auto-Tune for PC`)

Click **Auto-Tune for PC** inside Overview (or *Settings & Hotkeys*) to inspect your machine and configure optimal universal defaults:

- **Monitor Refresh Rate:** Reads real hardware Hz via `EnumDisplaySettings` (`60 / 75 / 120 / 144 / 165 / 240+ Hz`) and locks `target_fps` cleanly without wasting cycles.
- **CPU Topology:** Scales `nmt_intra_threads` dynamically from physical core count (2-core laptops up to 16+ core hybrid Intel and multi-CCD AMD desktops).
- **GPU Adapter Tier:** Detects discrete GPU, integrated GPU, or WARP software rendering via DXGI to tune motion tracking and scheduling safely.
- **Multi-Monitor & PerMonitorV2 DPI:** Matches DXGI outputs by physical `DesktopCoordinates`/`DeviceName` and tracks per-monitor `dpi_scale` (`100%`, `125%`, `150%`, `200%`).

## 2. Example `config.json`

```json
{
  "translator_mode": "offline",
  "ocr_engine": "winrt",
  "source_lang": "auto",
  "target_lang": "tr",
  "ui_lang": "en",
  "subtitle_mode": false,
  "audio_caption_mode": false,
  "audio_device_id": null,
  "audio_target_pid": null,
  "audio_target_label": null,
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
  "settle_delay_ms": 110,
  "idle_unload_secs": 45,
  "nmt_intra_threads": 4,
  "enable_gpu_optical_flow": true,
  "low_impact_scheduling": false,
  "visible_in_capture": false,
  "mask_opacity": 1.0
}
```

### Key Tunable Fields
- `translator_mode`: `"offline"` (Local ONNX), `"ultra_lite"` (Fast Online), or `"byok"` (DeepL / Gemini / OpenAI / Local Ollama).
- `ocr_engine`: `"winrt"`, `"paddle_onnx"`, or `"manga_ocr"`.
- `settle_delay_ms`: Delay after scroll stops before running the L1-cached `±0 px` alignment re-snap (default `110 ms`).
- `idle_unload_secs`: Seconds of inactivity before unloading local ONNX sessions (`MarianMT` / `Whisper`) to reclaim working-set RAM (default `45 s`).
- `low_impact_scheduling`: Enables Windows EcoQoS + `THREAD_PRIORITY_BELOW_NORMAL` for background workers when prioritizing competitive game FPS.
- `audio_device_id`: Optional Windows CoreAudio render endpoint ID (`null` = system default output).
- `audio_target_pid` / `audio_target_label`: Optional target application PID & label for Windows 10/11 WASAPI Process Loopback isolation (`PROCESS_LOOPBACK_MODE_INCLUDE_TARGET_PROCESS_TREE`), capturing only that application's audio tree.
- `visible_in_capture`: When `false` (default), sets `WDA_EXCLUDEFROMCAPTURE` so overlays stay private; set `true` to show translated overlays on Discord/OBS screen share (uses an automatic fail-closed 2-VSync DWM cloak settle handshake).
- `mask_opacity`: Background fill opacity for translated overlays (default `1.0` for clean full-opacity background replacement).

## 3. Global Hotkeys

All shortcuts can be interactively recorded and rebound in **Settings & Hotkeys**:

| Default Chord | Action |
| :--- | :--- |
| `Ctrl + Alt + T` | Toggle overlay visibility on / off |
| `Ctrl + Alt + S` | Draw an interactive capture region box on screen |
| `Ctrl + Alt + G` | Toggle Cinema & Game Subtitle Mode (`200 ms` band) |
| `Ctrl + Alt + A` | Toggle Live Local WASAPI Audio Captions (Whisper ONNX) |
| `Ctrl + Alt + P` | Pause / resume desktop tracking |
| `Ctrl + Alt + R` | Force immediate full-screen rescan |
| `Ctrl + Alt + Q` | Stop active overlay engine (keeps Control Center / tray open) |
| `Ctrl + Alt + X` | **Hard Shutdown** — instant overlay teardown and process exit (`< 1 ms`) |

## 4. CLI Flags (`velox-overlay.exe`)

```powershell
velox-overlay.exe --check-env
velox-overlay.exe --mode offline --from en --to tr
velox-overlay.exe --mode ultra-lite --from ja --to en
velox-overlay.exe --subtitle-mode --from en --to de
velox-overlay.exe --audio-captions --from en --to tr
velox-overlay.exe --translate --from de --to en "Einstellungen speichern"
```
