# Games, Movies & Live Audio

Velox Overlay includes dedicated modes for borderless fullscreen games, movies, subtitle-free videos, and Manga/Webtoons — all toggleable via global hotkeys or the **Media, Games & Audio** tab.

## 1. Cinema & Game Subtitle Mode (`Ctrl + Alt + G`)

Designed for video players (YouTube, VLC, MPV, streaming sites) and dialogue-heavy games:

- **Borderless Fullscreen `HWND_TOPMOST` Lock:** Periodically re-asserts topmost Z-order with `SWP_NOACTIVATE` so fullscreen games and players never cover the overlay or lose keyboard/mouse focus.
- **200 ms Lower-Band Polling:** Focuses OCR strictly on the bottom subtitle band (`68%–98%` screen height) or your custom `Ctrl + Alt + S` region box.
- **Camera-Motion Immunity:** Disables HLSL scroll flow (`0.0%` flow GPU cost) and visual scroll offsets so fast gameplay camera pans never shift subtitles off screen.
- **Centered 2-Line Subtitle Joining:** Automatically merges centered multi-line movie subtitles into one clean sentence for accurate translation, rendered on a high-contrast cinema backdrop.

> **Important:** Games running in **Exclusive Fullscreen** mode block Windows Desktop Duplication by OS design. Switch the game to **Borderless Windowed** mode for seamless overlays.

## 2. 100% Local Live System & Per-App Audio Captions (`Ctrl + Alt + A`)

Translates spoken dialogue in **subtitle-free** movies, livestreams, podcasts, DRM-protected streams, or voice-acted games without sending a single byte of audio off your PC:

1. **Per-Application Process Loopback Isolation (`PROCESS_LOOPBACK_MODE_INCLUDE_TARGET_PROCESS_TREE`):** Pick any active window/application in *Media, Games & Audio* (Windows 10 Build 19041+ / Windows 11) to capture **only** that app and its child audio processes (e.g. Chromium Audio Service)—keeping Discord voice chat, music players, and desktop notifications completely out of Whisper captions. You can also target a specific Windows audio output device (`audio_device_id`) or default system playback (`eRender`).
2. Resamples audio locally to **16 kHz mono** and segments speech with an **RMS Voice Activity Detector (VAD)** + **80-bin Log-Mel FFT**.
3. Transcribes speech **100% locally** using SHA-256 verified **Whisper-Tiny ONNX** (INT8 encoder + merged Q4 decoder, live download progress, 1-click delete, spoken language auto-detection, and automatic idle unload after `idle_unload_secs`).
4. Translates the resulting transcript into your selected target language using your active engine (Offline ONNX, Ultra-Lite, or BYOK/Ollama) and renders a clean lower-screen caption bar.

*(Tip: Because WASAPI captures audio independently of video surfaces, Live Audio Captions work even on hardware-DRM video streams where screen capture is blocked.)*

## 3. Manga & Webtoon Mode

Enable **Manga Mode** from Overview or *Media, Games & Audio*:

- **Vertical RTL Clustering:** Groups vertical Japanese/Korean text columns right-to-left in authentic manga reading order.
- **Cohesive Multi-Line Speech-Bubble Merging:** Merges up to 8 tightly spaced comic bubble lines (`1.25×` leading) with neutral grayscale anti-aliasing tolerance so black-and-white bubbles stay intact instead of splitting into fragments.
- **Automatic ALL-CAPS Comic Normalization & OCR Repair:** Detects ALL-CAPS comic lettering even with up to 20% lowercase OCR noise or `İ`/`ı` diacritics, converts it into natural sentence casing (preserving acronyms and standalone `I`), adds clean spacing around tight em/en-dashes (`BADLANDS—I` → `badlands — I`), and repairs comic `1 → I` pronoun misreads so NMT produces fluent translations.
- **Smooth Middle-Click Autoscroll (`⇕`) & Cruise-Scan:** Read long vertical webtoon chapters continuously with middle-click autoscroll; Velox scans incoming panels every `>= 240 px` while gliding and filters half-clipped bubbles touching the incoming viewport edge.
- **Overflow-Free Dynamic Bubble Expansion:** Binary-searches DirectWrite font size (`DWRITE_TEXT_METRICS`); if an agglutinative translation (e.g. Turkish or German) still exceeds a narrow speech bubble at `min_font_size`, the box expands smoothly around the bubble center clamped strictly within monitor edges so **zero words are clipped**.
- **Best OCR Pairings:** Use **MangaOCR ViT+BERT ONNX** for Japanese vertical furigana bubbles, **PaddleOCR PP-OCRv5 ONNX** for stylized multi-language webtoons, or **WinRT OCR** with the `en-US` pack installed for fast English webtoons.
