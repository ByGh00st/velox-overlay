# Translation Engines & Models

Velox Overlay supports three selectable translation architectures, all fronted by a lock-free **L1 `xxh3_64` whitespace-normalized LRU cache** (`< 0.01 ms` hits on scroll-back and post-scroll re-snaps) and protected by a **universal 19-language same-language guard**.

## 1. Local-First Offline ONNX (`Offline` Mode — 32 Packs / 272 Pairs)

- **24 Firefox Translations / Bergamot Student INT8 SSRU Packs (`~34–56 MB` each):** All 24 verified pairs from `marcosremar2/firefox-translations-ucast-onnx` (MPL-2.0, pinned SHA-256) — 15 `en → target` (`tr, de, fr, es, it, pt, ru, uk, ar, zh, ja, ko, hi, nl, pl`) + 9 `src → en` (`de, fr, es, it, pt, ru, uk, nl, pl`).
- **8 Xenova Opus-MT INT8 Packs (`~101–110 MB` each):** Pinned SHA-256 packs (`tr-en`, `ja-en`, `ko-en`, `zh-en`, `ar-en`, `hi-en`, `sv-en`, `en-sv`) completing bidirectional offline coverage across 17 languages (18 codes including `zh-CN`/`zh-TW`).
- **Automatic 2-Hop English Pivot (`src → en → dst`):** Automatically runs `hop1 (src → en)` + `hop2 (en → dst)` 100% locally (240 pivot combinations, e.g. `ja → en → tr`, `ko → en → tr`, `zh → en → tr`, `de → en → tr`, `tr → en → de`) with strictly bounded RAM (**max 1 active session** for direct, **max 2** for pivot).
- **Pure-Rust SentencePiece Tokenizer:** Built-in protobuf parser + Unigram Viterbi decoder + `<0xXX>` byte fallback (`src/translate/marian_onnx.rs`) for both Firefox INT8 and Opus-MT INT8 (zero `tokenizer.json` overhead).
- **True Batched Decoding + Progressive Streaming Waves:**
  - Sorts cache misses center-viewport top-to-bottom and translates in `B = 4` micro-batch waves with static KV-cache names, length-sorted sub-batches, branchless argmax, and early per-sequence EOS termination.
  - Long multi-sentence paragraphs are automatically split at sentence boundaries (preserving abbreviations like `Mr.`, `Mrs.`, `Dr.`, `St.` and Unicode terminators `。！？؟`) so dense prose never truncates.
- **Measured Release Performance (6-core CPU):**
  - **129–169 ms** for a full 12-block `en → tr` screen (`~12 ms`/block).
  - **25.2 MB** active working set on `en → tr`, **21.9–36.5 MB** on multi-pair & 2-hop pivot (`de → en → tr`, `ja → en → tr`), and **114.6 MB** on direct `Opus-MT INT8 (tr → en)` (`arena_allocator = false`, `memory_pattern = false`, `session.use_env_allocators = 1`, `session.disable_prepacking = 1`, `session.set_denormal_as_zero = 1`, post-load `K32EmptyWorkingSet`).
  - Automatically unloads ONNX sessions after `idle_unload_secs` (default `45s`) and trims the working set back down to **~0.1 MB**.
- **On-Demand Downloads:** Install or remove any of the 32 packs individually inside *Languages & OCR* with live progress and pinned SHA-256 verification. Existing `opus-mt-tc-big-en-tr` directories remain backwards-compatible.

## 2. Fast Online (`Ultra-Lite` Mode)

- Supports all **20 languages** (`19 targets + Auto Detect`) with **~16 MB** CLI working set and zero local model downloads.
- Batches screen blocks over HTTPS (text-only — screenshots and raw audio never leave your PC) with automatic chunking and fallback handling.
- If the remote endpoint returns **HTTP 429** (rate limited), Velox surfaces an explicit actionable warning instead of silently dropping translations.

## 3. Context-Aware BYOK & Local Ollama (`BYOK` Mode)

Connect your own API key or run 100% local multi-language LLMs:

- **Cloud Providers:** DeepL, Google Gemini, OpenAI-compatible endpoints.
- **1-Click Local Ollama Presets:** `qwen2.5:3b`, `gemma3:4b`, `llama3.2:3b` on `http://127.0.0.1:11434` for 100% offline translation across all 20 languages.
- **Rolling Dialogue Context (`0–12` lines) & Page-Level Manga Prompting:** Preserves character pronouns, tone, and continuity across RPG dialogues, visual novels, and manga chapters, automatically repairs minor OCR glitches during translation, and chunks dense pages into bounded 12–16 bubble batches with resilient JSON array/object parsing.
- **Secret Handling:** Keys are stored locally in `%LOCALAPPDATA%\velox-overlay\secrets.json` and are never read back into the WebView UI over IPC.

## 3.5. Universal Series Glossary (`Sözlükçe`) & SFX Toggle

- **Series Glossary (`config.glossary`):** Works uniformly across **Offline INT8**, **Ultra-Lite**, and **BYOK/Ollama** via `GlossaryTranslator` (plus direct prompt injection in BYOK), keeping recurring character names, honorifics, and manga terminology consistent throughout a chapter.
- **SFX Filter (`config.translate_sfx`):** Toggleable in Manga & Webtoon Mode to either translate or skip standalone katakana / comic sound effects so background artwork stays clean.

## 4. Universal 19-Language Same-Language Guard

Located in `src/lang_detect.rs` and wired into `src/ocr/merger.rs`:

- Prevents translating on-screen text that is already written in your selected `target_lang` across **all 19 supported languages** — including explicit `src → dst` mode (e.g. Turkish UI labels, chat, and mixed tech titles when `en → tr` is active):
  - **10 Latin languages** (`en, tr, de, fr, es, it, pt, nl, pl, sv`): Competitive scoring across stopwords, language-specific diacritics, elisions, and morphological suffixes (including ASCII-folded forms).
  - **9 Non-Latin scripts** (`ru, uk, ja, zh-CN, zh-TW, ko, ar, el, hi`): Deterministic Unicode script and character-set separation (e.g. Japanese Kana vs Chinese Han, Ukrainian `і/ї/є/ґ` vs Russian `ы/э/ъ/ё`).
- **OCR Confusable Resilience:** Single-character OCR noise (such as an isolated `ı` or `İ` in `"FİGHT!"` when a Turkish Windows OCR pack reads English comics or subtitles) cannot outscore genuine foreign function words, so foreign sentences and speech bubbles are never mistakenly skipped.

## 5. Model Integrity & Storage

Models download to `%LOCALAPPDATA%\velox-overlay\models\` using temporary `.part` staging files and are verified against pinned **SHA-256** digests (or Hugging Face LFS SHA-256 ETags + minimum byte sizes) before atomic rename.
