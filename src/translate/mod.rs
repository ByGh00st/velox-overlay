//! Translation backends, L1 `xxh3_64` caching, SHA-256 model downloads, and glossary enforcement.
//!
//! Every engine implements [`Translator`]. At runtime, [`crate::app`] wraps the active backend in
//! [`GlossaryTranslator`] (for consistent series/character terminology across all modes) and
//! [`CachedTranslator`] (for `< 0.01 ms` scroll-back and post-scroll cache hits).
//!
//! ## Submodules
//! - [`marian_onnx`]: 100% local INT8 ONNX engine supporting 32 packs / 272 language pairs (24
//!   Firefox/Bergamot SSRU + 8 Opus-MT INT8) with automatic 2-hop English pivot, pure-Rust
//!   SentencePiece Unigram Viterbi tokenizer, repetition trimming, and idle session eviction.
//! - [`ultra_lite`]: Low-RAM (`~16 MB`) HTTPS batch translator with automatic HTTP 429 MyMemory
//!   per-item fallback and language detection.
//! - [`byok`]: Context-aware BYOK (DeepL, Gemini, OpenAI-compatible, local Ollama) with rolling
//!   dialogue history, page-level manga prompting, glossary injection, and resilient JSON parsing.
//! - [`downloader`]: Atomic `.part` download manager with pinned SHA-256 / HF LFS ETag checks.

pub mod byok;
pub mod downloader;
pub mod marian_onnx;
pub mod ultra_lite;

use std::sync::Arc;
use std::time::Instant;

use crate::cache::TranslationCache;
use crate::config::GlossaryEntry;
use crate::error::TranslateError;
use crate::types::TelemetryCounters;

/// Trait for local (ONNX/CTranslate2) or remote translation engines.
pub trait Translator: Send + Sync {
    fn model_name(&self) -> &str;
    fn translate_one(&self, text: &str) -> Result<String, TranslateError>;
    fn translate_batch(&self, texts: &[String]) -> Result<Vec<String>, TranslateError> {
        texts.iter().map(|t| self.translate_one(t)).collect()
    }
}

/// Deterministic series/character Glossary (`Sözlükçe`) wrapper applied uniformly across
/// Offline INT8, UltraLite, and BYOK engines:
/// 1. Exact single-bubble glossary hits resolve instantaneously in < 0.01 ms without calling NMT.
/// 2. Multi-word bubbles replace any untranslated/echoed source glossary terms in the output
///    with the user's exact target term while respecting Latin word boundaries.
pub struct GlossaryTranslator {
    inner: Arc<dyn Translator>,
    entries: Vec<GlossaryEntry>,
}

impl GlossaryTranslator {
    /// Wraps `inner` with deterministic glossary enforcement; returns `inner` unchanged if `entries` is empty.
    pub fn wrap(inner: Arc<dyn Translator>, mut entries: Vec<GlossaryEntry>) -> Arc<dyn Translator> {
        entries.retain(|e| !e.source.trim().is_empty() && !e.target.trim().is_empty());
        if entries.is_empty() {
            return inner;
        }
        // Longer phrases first so `"Dark Knight"` matches before `"Knight"`.
        entries.sort_by_key(|a| std::cmp::Reverse(a.source.len()));
        Arc::new(Self { inner, entries })
    }

    fn exact_match(&self, text: &str) -> Option<String> {
        let trimmed = text.trim();
        let stripped = trimmed
            .trim_matches(|c: char| matches!(c, '!' | '?' | '.' | ',' | '"' | '\'' | '…' | '！' | '？'));
        for entry in &self.entries {
            if trimmed.eq_ignore_ascii_case(&entry.source) {
                return Some(entry.target.clone());
            }
            if !stripped.is_empty() && stripped.eq_ignore_ascii_case(&entry.source) {
                // Preserve outer punctuation (`"Sensei!"` -> `"Usta!"`).
                let prefix_len = trimmed.find(stripped).unwrap_or(0);
                let suffix_start = prefix_len + stripped.len();
                return Some(format!(
                    "{}{}{}",
                    &trimmed[..prefix_len],
                    entry.target,
                    &trimmed[suffix_start..]
                ));
            }
        }
        None
    }

    fn enforce_on_output(&self, src: &str, mut translated: String) -> String {
        for entry in &self.entries {
            if !contains_term_case_insensitive(src, &entry.source) {
                continue;
            }
            if contains_term_case_insensitive(&translated, &entry.target) {
                continue;
            }
            translated = replace_term_case_insensitive(&translated, &entry.source, &entry.target);
        }
        translated
    }
}

fn contains_term_case_insensitive(haystack: &str, needle: &str) -> bool {
    if needle.is_empty() {
        return false;
    }
    if needle.is_ascii() {
        haystack
            .to_ascii_lowercase()
            .contains(&needle.to_ascii_lowercase())
    } else {
        haystack.to_lowercase().contains(&needle.to_lowercase())
    }
}

fn replace_term_case_insensitive(input: &str, source: &str, target: &str) -> String {
    if source.is_empty() || input.is_empty() {
        return input.to_string();
    }
    let is_ascii_word = source.bytes().all(|b| b.is_ascii_alphanumeric() || b == b' ' || b == b'-');
    if !is_ascii_word {
        return input.replace(source, target);
    }
    let lower_in = input.to_ascii_lowercase();
    let lower_src = source.to_ascii_lowercase();
    let src_len = lower_src.len();
    let bytes = input.as_bytes();
    let mut out = String::with_capacity(input.len());
    let mut cursor = 0usize;
    while let Some(rel) = lower_in[cursor..].find(&lower_src) {
        let start = cursor + rel;
        let end = start + src_len;
        let left_ok = start == 0 || !bytes[start - 1].is_ascii_alphanumeric();
        let right_ok = end >= bytes.len() || !bytes[end].is_ascii_alphanumeric();
        if left_ok && right_ok {
            out.push_str(&input[cursor..start]);
            out.push_str(target);
            cursor = end;
        } else {
            out.push_str(&input[cursor..start + 1]);
            cursor = start + 1;
        }
    }
    out.push_str(&input[cursor..]);
    out
}

impl Translator for GlossaryTranslator {
    fn model_name(&self) -> &str {
        self.inner.model_name()
    }

    fn translate_one(&self, text: &str) -> Result<String, TranslateError> {
        if let Some(exact) = self.exact_match(text) {
            return Ok(exact);
        }
        let tr = self.inner.translate_one(text)?;
        Ok(self.enforce_on_output(text, tr))
    }

    fn translate_batch(&self, texts: &[String]) -> Result<Vec<String>, TranslateError> {
        let mut results: Vec<Option<String>> = vec![None; texts.len()];
        let mut pending_idx = Vec::new();
        let mut pending_src = Vec::new();
        for (i, t) in texts.iter().enumerate() {
            if let Some(exact) = self.exact_match(t) {
                results[i] = Some(exact);
            } else {
                pending_idx.push(i);
                pending_src.push(t.clone());
            }
        }
        if !pending_src.is_empty() {
            let translated = self.inner.translate_batch(&pending_src)?;
            for (pos, idx) in pending_idx.into_iter().enumerate() {
                let raw = translated.get(pos).cloned().unwrap_or_default();
                let enforced = self.enforce_on_output(&texts[idx], raw);
                results[idx] = Some(enforced);
            }
        }
        Ok(results.into_iter().map(Option::unwrap_or_default).collect())
    }
}

/// Wraps any `Translator` with the L1 `xxh3_64` LRU cache so scrolling back over
/// previously seen content resolves in < 0.01 ms with zero NMT compute.
pub struct CachedTranslator {
    inner: Arc<dyn Translator>,
    cache: Arc<TranslationCache>,
    telemetry: Arc<TelemetryCounters>,
}

impl CachedTranslator {
    /// Wraps any [`Translator`] with an L1 [`TranslationCache`] and shared telemetry counters.
    pub fn new(
        inner: Arc<dyn Translator>,
        cache: Arc<TranslationCache>,
        telemetry: Arc<TelemetryCounters>,
    ) -> Self {
        Self {
            inner,
            cache,
            telemetry,
        }
    }

    /// Resolves L1 cache hits immediately so caller can paint cached blocks without waiting
    /// for network/NMT round-trips on the remaining cache misses.
    pub fn split_cached(&self, texts: &[String]) -> (Vec<Option<String>>, Vec<(usize, String)>) {
        let mut results: Vec<Option<String>> = vec![None; texts.len()];
        let mut misses: Vec<(usize, String)> = Vec::new();
        for (i, text) in texts.iter().enumerate() {
            if let Some(hit) = self.cache.get(text) {
                results[i] = Some(hit);
            } else {
                misses.push((i, text.clone()));
            }
        }
        (results, misses)
    }

    /// Translates only the missed items returned by `split_cached`, updates L1 cache and
    /// telemetry, and returns the complete aligned translation vector.
    pub fn finish_misses(
        &self,
        mut results: Vec<Option<String>>,
        misses: Vec<(usize, String)>,
    ) -> Result<Vec<String>, TranslateError> {
        if !misses.is_empty() {
            let misses_src: Vec<String> = misses.iter().map(|(_, s)| s.clone()).collect();
            let t0 = Instant::now();
            let translated = self.inner.translate_batch(&misses_src)?;
            let elapsed_ms = t0.elapsed().as_millis() as u64;
            self.telemetry
                .last_nmt_ms
                .store(elapsed_ms, std::sync::atomic::Ordering::Relaxed);
            if translated.len() != misses.len() {
                tracing::warn!(
                    requested = misses.len(),
                    returned = translated.len(),
                    "translator batch returned a mismatched result count; retrying missing entries individually"
                );
            }

            for (position, (idx, src)) in misses.into_iter().enumerate() {
                let mut tr = translated.get(position).cloned().unwrap_or_default();
                if tr.trim().is_empty() {
                    tracing::debug!(
                        input_index = idx,
                        input_chars = src.chars().count(),
                        "translator batch returned empty text; retrying single input"
                    );
                    tr = self.inner.translate_one(&src)?;
                }
                self.cache.insert(&src, tr.clone());
                results[idx] = Some(tr);
            }
        }

        let (hits, miss_count) = self.cache.stats();
        self.telemetry
            .cache_hits
            .store(hits, std::sync::atomic::Ordering::Relaxed);
        self.telemetry
            .cache_misses
            .store(miss_count, std::sync::atomic::Ordering::Relaxed);

        Ok(results
            .into_iter()
            .map(|opt| opt.unwrap_or_default())
            .collect())
    }

    /// Explicitly inserts or overwrites a normalized `src -> translated` entry in the L1 cache.
    pub fn cache_insert(&self, src: &str, translated: String) {
        self.cache.insert(src, translated);
    }

    /// Translates `texts` in batch, resolving L1 cache hits immediately and only invoking the backend on misses.
    pub fn translate_batch_cached(&self, texts: &[String]) -> Result<Vec<String>, TranslateError> {
        let (results, misses) = self.split_cached(texts);
        self.finish_misses(results, misses)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct ShortBatchTranslator;

    impl Translator for ShortBatchTranslator {
        fn model_name(&self) -> &str {
            "short-batch-test"
        }

        fn translate_one(&self, text: &str) -> Result<String, TranslateError> {
            Ok(format!("single:{text}"))
        }

        fn translate_batch(&self, texts: &[String]) -> Result<Vec<String>, TranslateError> {
            Ok(texts
                .first()
                .map(|text| vec![format!("batch:{text}")])
                .unwrap_or_default())
        }
    }

    #[test]
    fn cached_translator_retries_missing_batch_slots_instead_of_dropping_paragraphs() {
        let translator = CachedTranslator::new(
            Arc::new(ShortBatchTranslator),
            Arc::new(TranslationCache::new(32)),
            Arc::new(TelemetryCounters::default()),
        );
        let output = translator
            .translate_batch_cached(&["first paragraph".into(), "second paragraph".into()])
            .unwrap();
        assert_eq!(output, ["batch:first paragraph", "single:second paragraph"]);
    }

    #[test]
    fn glossary_translator_enforces_exact_and_inline_terms_across_engines() {
        struct EchoTranslator;
        impl Translator for EchoTranslator {
            fn model_name(&self) -> &str {
                "echo"
            }
            fn translate_one(&self, text: &str) -> Result<String, TranslateError> {
                Ok(text.to_string())
            }
        }
        let wrapped = GlossaryTranslator::wrap(
            Arc::new(EchoTranslator),
            vec![
                GlossaryEntry {
                    source: "Sensei".into(),
                    target: "Usta".into(),
                },
                GlossaryEntry {
                    source: "Dark Knight".into(),
                    target: "Kara Şövalye".into(),
                },
            ],
        );
        assert_eq!(wrapped.translate_one("Sensei!").unwrap(), "Usta!");
        assert_eq!(
            wrapped
                .translate_one("The Dark Knight warned Sensei.")
                .unwrap(),
            "The Kara Şövalye warned Usta."
        );
    }
}
