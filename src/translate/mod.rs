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

            for ((idx, src), tr) in misses.into_iter().zip(translated) {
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
