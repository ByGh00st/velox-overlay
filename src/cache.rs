use std::num::NonZeroUsize;
use std::sync::atomic::{AtomicU64, Ordering};

use lru::LruCache;
use parking_lot::Mutex;
use xxhash_rust::xxh3::xxh3_64;

#[derive(Debug, Clone)]
struct CacheEntry {
    normalized_source: String,
    translated: String,
}

/// High-speed L1 translation cache keyed by xxh3_64 over whitespace-normalized source text.
pub struct TranslationCache {
    inner: Mutex<LruCache<u64, CacheEntry>>,
    hits: AtomicU64,
    misses: AtomicU64,
}

impl TranslationCache {
    /// Creates a bounded LRU translation cache holding up to `capacity` normalized entries.
    pub fn new(capacity: usize) -> Self {
        let cap = NonZeroUsize::new(capacity.max(1)).expect("capacity >= 1");
        Self {
            inner: Mutex::new(LruCache::new(cap)),
            hits: AtomicU64::new(0),
            misses: AtomicU64::new(0),
        }
    }

    /// Normalizes whitespace in `text` and computes its 64-bit `xxh3_64` cache key.
    pub fn hash_text(text: &str) -> (u64, String) {
        let normalized = normalize_cache_key(text);
        let hash = xxh3_64(normalized.as_bytes());
        (hash, normalized)
    }

    /// Looks up a cached translation by whitespace-normalized source text, updating hit/miss telemetry.
    pub fn get(&self, source: &str) -> Option<String> {
        let (hash, normalized) = Self::hash_text(source);
        let mut guard = self.inner.lock();
        if let Some(entry) = guard.get(&hash)
            && entry.normalized_source == normalized
        {
            self.hits.fetch_add(1, Ordering::Relaxed);
            return Some(entry.translated.clone());
        }
        self.misses.fetch_add(1, Ordering::Relaxed);
        None
    }

    /// Inserts or updates a translation entry in the L1 cache and returns its `xxh3_64` key.
    pub fn insert(&self, source: &str, translated: String) -> u64 {
        let (hash, normalized) = Self::hash_text(source);
        let mut guard = self.inner.lock();
        guard.put(
            hash,
            CacheEntry {
                normalized_source: normalized,
                translated,
            },
        );
        hash
    }

    /// Evicts every entry currently stored in the L1 cache.
    pub fn clear(&self) {
        self.inner.lock().clear();
    }

    /// Returns cumulative `(cache_hits, cache_misses)` counters.
    pub fn stats(&self) -> (u64, u64) {
        (
            self.hits.load(Ordering::Relaxed),
            self.misses.load(Ordering::Relaxed),
        )
    }

    /// Returns the number of cached entries currently retained.
    pub fn len(&self) -> usize {
        self.inner.lock().len()
    }

    /// Returns `true` when the cache holds zero entries.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

/// Normalizes whitespace so minor OCR line-wrap jitter still hits the L1 cache.
pub fn normalize_cache_key(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    let mut prev_space = true;
    for ch in input.chars() {
        if ch.is_whitespace() {
            if !prev_space {
                out.push(' ');
                prev_space = true;
            }
        } else {
            out.push(ch);
            prev_space = false;
        }
    }
    if out.ends_with(' ') {
        out.pop();
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn normalizes_whitespace_and_hits_cache() {
        let cache = TranslationCache::new(64);
        cache.insert(
            "Hello   world\nfrom   Rust",
            "Rust'tan merhaba dünya".to_string(),
        );

        let hit = cache.get("  Hello world from Rust  ");
        assert_eq!(hit.as_deref(), Some("Rust'tan merhaba dünya"));
        assert_eq!(cache.stats(), (1, 0));

        assert!(cache.get("Unseen sentence").is_none());
        assert_eq!(cache.stats(), (1, 1));
    }

    #[test]
    fn enforces_lru_eviction_bound() {
        let cache = TranslationCache::new(2);
        cache.insert("one", "bir".to_string());
        cache.insert("two", "iki".to_string());
        assert_eq!(cache.get("one").as_deref(), Some("bir"));
        // "two" is now LRU and should be evicted upon inserting "three".
        cache.insert("three", "üç".to_string());
        assert_eq!(cache.len(), 2);
        assert!(cache.get("two").is_none());
        assert_eq!(cache.get("one").as_deref(), Some("bir"));
        assert_eq!(cache.get("three").as_deref(), Some("üç"));
    }
}
