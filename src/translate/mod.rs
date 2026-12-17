pub mod byok;
pub mod downloader;
pub mod marian_onnx;
pub mod ultra_lite;

use std::sync::Arc;
use std::time::Instant;

use crate::cache::TranslationCache;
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

/// Wraps any `Translator` with the L1 `xxh3_64` LRU cache so scrolling back over
/// previously seen content resolves in < 0.01 ms with zero NMT compute.
pub struct CachedTranslator {
    inner: Arc<dyn Translator>,
    cache: Arc<TranslationCache>,
    telemetry: Arc<TelemetryCounters>,
}

impl CachedTranslator {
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
}
