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

    pub fn translate_batch_cached(&self, texts: &[String]) -> Result<Vec<String>, TranslateError> {
        let mut results: Vec<Option<String>> = vec![None; texts.len()];
        let mut misses_idx: Vec<usize> = Vec::new();
        let mut misses_src: Vec<String> = Vec::new();

        for (i, text) in texts.iter().enumerate() {
            if let Some(hit) = self.cache.get(text) {
                results[i] = Some(hit);
            } else {
                misses_idx.push(i);
                misses_src.push(text.clone());
            }
        }

        if !misses_src.is_empty() {
            let t0 = Instant::now();
            let translated = self.inner.translate_batch(&misses_src)?;
            let elapsed_ms = t0.elapsed().as_millis() as u64;
            self.telemetry
                .last_nmt_ms
                .store(elapsed_ms, std::sync::atomic::Ordering::Relaxed);

            for (idx, (src, tr)) in misses_idx
                .into_iter()
                .zip(misses_src.into_iter().zip(translated))
            {
                self.cache.insert(&src, tr.clone());
                results[idx] = Some(tr);
            }
        }

        let (hits, misses) = self.cache.stats();
        self.telemetry
            .cache_hits
            .store(hits, std::sync::atomic::Ordering::Relaxed);
        self.telemetry
            .cache_misses
            .store(misses, std::sync::atomic::Ordering::Relaxed);

        Ok(results
            .into_iter()
            .map(|opt| opt.unwrap_or_default())
            .collect())
    }
}
