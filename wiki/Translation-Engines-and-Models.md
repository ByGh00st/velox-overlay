# Translation Engines & Models

Velox Overlay supports three selectable translation architectures, all fronted by a lock-free **L1 `xxh3_64` whitespace-normalized LRU cache** (`< 0.01 ms` hits on scroll-back and post-scroll re-snaps) and protected by a **universal 19-language same-language guard**.

## 1. Local-First Offline ONNX (`Offline` Mode)

- **Default Model (`EN → TR`):** **Firefox Translations / Bergamot Student INT8 SSRU** (`marcosremar2/firefox-translations-ucast-onnx`, MPL-2.0, `~34.5 MB` total across 6 SHA-256 verified files).
- **Pure-Rust SentencePiece Tokenizer:** Built-in protobuf parser + Unigram Viterbi decoder + `<0xXX>` byte fallback (`src/translate/marian_onnx.rs`).
- **True Batched Decoding + Progressive Streaming Waves:**
  - Sorts cache misses center-viewport top-to-bottom and translates in `B = 4` micro-batch waves with static KV-cache names, length-sorted sub-batches, branchless argmax, and early per-sequence EOS termination.
  - Long multi-sentence paragraphs are automatically split at sentence boundaries (preserving abbreviations like `Mr.`, `Mrs.`, `Dr.`, `St.`) so dense prose never truncates at decoder token limits.
- **Measured Release Performance (6-core CPU):**
  - **129–168 ms** for a full 12-block screen (`~12 ms`/block).
  - **76.1 MB** active working set (`arena_allocator = false`, `memory_pattern = false`, `session.intra_op.allow_spinning = 0`).
  - Automatically unloads ONNX sessions after `idle_unload_secs` (default `180s`) and trims the working set (`K32EmptyWorkingSet`) back down to **~0.1 MB**.
- **Legacy Compatibility:** Existing `opus-mt-tc-big-en-tr` directories continue to load seamlessly if explicitly configured.

## 2. Fast Online (`Ultra-Lite` Mode)

- Supports all **20 languages** (`19 targets + Auto Detect`) with **~16 MB** CLI working set and zero local model downloads.
- Batches screen blocks over HTTPS (text-only — screenshots and raw audio never leave your PC) with automatic chunking and fallback handling.
- If the remote endpoint returns **HTTP 429** (rate limited), Velox surfaces an explicit actionable warning instead of silently dropping translations.

## 3. Context-Aware BYOK & Local Ollama (`BYOK` Mode)

Connect your own API key or run 100% local multi-language LLMs:

- **Cloud Providers:** DeepL, Google Gemini, OpenAI-compatible endpoints.
- **1-Click Local Ollama Presets:** `qwen2.5:3b`, `gemma3:4b`, `llama3.2:3b` on `http://127.0.0.1:11434` for 100% offline translation across all 20 languages.
- **Rolling Dialogue Context (`0–12` lines):** Preserves character pronouns, tone, and continuity across RPG dialogues, visual novels, and manga chapters.
- **Secret Handling:** Keys are stored locally in `%LOCALAPPDATA%\velox-overlay\secrets.json` and are never read back into the WebView UI over IPC.

## 4. Universal 19-Language Same-Language Guard

Located in `src/lang_detect.rs` and wired into `src/ocr/merger.rs`:

- Prevents translating on-screen text that is already written in your selected `target_lang` across **all 19 supported languages**:
  - **10 Latin languages** (`en, tr, de, fr, es, it, pt, nl, pl, sv`): Competitive scoring across stopwords, language-specific diacritics, elisions, and morphological suffixes (including ASCII-folded forms).
  - **9 Non-Latin scripts** (`ru, uk, ja, zh-CN, zh-TW, ko, ar, el, hi`): Deterministic Unicode script and character-set separation (e.g. Japanese Kana vs Chinese Han, Ukrainian `і/ї/є/ґ` vs Russian `ы/э/ъ/ё`).
- **OCR Confusable Resilience:** Single-character OCR noise (such as an isolated `ı` or `İ` when a Turkish Windows OCR pack reads English subtitles) cannot outscore genuine foreign function words, so foreign sentences and subtitles are never mistakenly skipped.

## 5. Model Integrity & Storage

Models download to `%LOCALAPPDATA%\velox-overlay\models\` using temporary `.part` staging files and are verified against pinned **SHA-256** digests (or Hugging Face LFS SHA-256 ETags + minimum byte sizes) before atomic rename.
