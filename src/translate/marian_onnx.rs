use std::borrow::Cow;
use std::collections::HashMap;
use std::path::Path;
use std::sync::Arc;
use std::time::{Duration, Instant};

use ndarray::{Array1, Array2, Array4};
use ort::ep;
use ort::session::Session;
use ort::session::builder::GraphOptimizationLevel;
use ort::value::{DynValue, TensorRef};
use parking_lot::Mutex;
use serde::Deserialize;
use tokenizers::pipeline::{EncodeOptions, Tokenizer};

use crate::error::TranslateError;
use crate::ort_env::shared_ort_environment;
use crate::translate::Translator;
use crate::translate::downloader::{
    ModelFormat, ModelPaths, OfflineRoute, ensure_en_tr_model, ensure_firefox_pair_model,
    find_firefox_pair, resolve_offline_route,
};

#[derive(Debug, Deserialize)]
struct ModelConfigJson {
    #[serde(default = "default_decoder_layers")]
    decoder_layers: usize,
    #[serde(default = "default_num_heads")]
    decoder_attention_heads: usize,
    #[serde(default = "default_d_model")]
    d_model: usize,
    #[serde(default = "default_pad_id")]
    pad_token_id: i64,
    #[serde(default = "default_eos_id")]
    eos_token_id: i64,
    #[serde(default = "default_pad_id")]
    decoder_start_token_id: i64,
}

fn default_decoder_layers() -> usize {
    6
}
fn default_num_heads() -> usize {
    16
}
fn default_d_model() -> usize {
    1024
}
fn default_pad_id() -> i64 {
    57059
}
fn default_eos_id() -> i64 {
    43741
}

struct VocabMaps {
    piece_to_model_id: HashMap<String, i64>,
    model_id_to_piece: Vec<String>,
    unk_token_id: i64,
}

/// Pure-Rust SentencePiece Unigram Viterbi tokenizer loaded directly from `source.spm` protobuf
/// with exact `▁` prefixing, whitespace collapsing, and `<0xXX>` UTF-8 byte fallback.
struct SpmUnigramTokenizer {
    pieces: HashMap<String, (i64, f32)>,
    byte_ids: [i64; 256],
    has_byte_fallback: bool,
    unk_id: i64,
    max_piece_bytes: usize,
}

impl SpmUnigramTokenizer {
    fn from_spm_and_vocab(
        spm_path: &Path,
        src_vocab: &HashMap<String, i64>,
        unk_id: i64,
    ) -> Result<Self, TranslateError> {
        let bytes = std::fs::read(spm_path)?;
        let parsed = parse_sentencepiece_proto(&bytes)?;
        let mut pieces = HashMap::with_capacity(parsed.len());
        let mut byte_ids = [-1i64; 256];
        let mut has_byte_fallback = false;
        let mut max_piece_bytes = 1usize;

        for (idx, (piece, score, ptype)) in parsed.into_iter().enumerate() {
            let model_id = if src_vocab.is_empty() {
                idx as i64
            } else if let Some(&id) = src_vocab.get(&piece) {
                id
            } else {
                continue;
            };
            if ptype == 6
                && let Some(b) = parse_byte_piece(&piece)
            {
                byte_ids[b as usize] = model_id;
                has_byte_fallback = true;
                continue;
            }
            // Type 1 = NORMAL, Type 4 = USER_DEFINED (exclude CONTROL/UNKNOWN/UNUSED).
            if (ptype == 1 || ptype == 4) && !piece.is_empty() {
                max_piece_bytes = max_piece_bytes.max(piece.len());
                pieces.insert(piece, (model_id, score));
            }
        }

        pieces.shrink_to_fit();
        Ok(Self {
            pieces,
            byte_ids,
            has_byte_fallback,
            unk_id,
            max_piece_bytes: max_piece_bytes.min(64),
        })
    }

    fn encode(&self, text: &str, eos_id: i64) -> Vec<i64> {
        // Normalize typographic quotes, dashes, ellipsis, PDF ligatures, fullwidth ASCII, and
        // zero-width characters before SentencePiece `nmt_nfkc` normalizer.
        let mut norm = String::with_capacity(text.len() + 8);
        let mut in_ws = false;
        let mut has_any = false;
        let mut push_piece_char = |c: char| {
            if c.is_whitespace() {
                if has_any {
                    in_ws = true;
                }
            } else {
                if !has_any {
                    norm.push('\u{2581}');
                    has_any = true;
                } else if in_ws {
                    norm.push('\u{2581}');
                    in_ws = false;
                }
                norm.push(c);
            }
        };
        for ch in text.chars() {
            match ch {
                '\u{200B}' | '\u{00AD}' | '\u{FEFF}' | '♪' | '♫' | '♥' | '♡' | '★' | '☆' => {}
                '\u{2019}' | '\u{2018}' | '\u{02BC}' => push_piece_char('\''),
                '\u{201C}' | '\u{201D}' | '「' | '」' | '『' | '』' => push_piece_char('"'),
                '【' | '〔' => push_piece_char('['),
                '】' | '〕' => push_piece_char(']'),
                '〜' | '～' => push_piece_char('~'),
                '・' => push_piece_char(' '),
                '‼' => {
                    push_piece_char('!');
                    push_piece_char('!');
                }
                '⁉' => {
                    push_piece_char('!');
                    push_piece_char('?');
                }
                '⁈' => {
                    push_piece_char('?');
                    push_piece_char('!');
                }
                '\u{2011}' | '\u{2212}' => push_piece_char('-'),
                '\u{2026}' => {
                    push_piece_char('.');
                    push_piece_char('.');
                    push_piece_char('.');
                }
                '\u{2014}' | '\u{2013}' => {
                    push_piece_char(' ');
                    push_piece_char('-');
                    push_piece_char(' ');
                }
                '\u{FB00}' => {
                    push_piece_char('f');
                    push_piece_char('f');
                }
                '\u{FB01}' => {
                    push_piece_char('f');
                    push_piece_char('i');
                }
                '\u{FB02}' => {
                    push_piece_char('f');
                    push_piece_char('l');
                }
                '\u{FB03}' => {
                    push_piece_char('f');
                    push_piece_char('f');
                    push_piece_char('i');
                }
                '\u{FB04}' => {
                    push_piece_char('f');
                    push_piece_char('f');
                    push_piece_char('l');
                }
                '\u{FF01}'..='\u{FF5E}' => {
                    if let Some(ascii) = char::from_u32(ch as u32 - 0xFEE0) {
                        push_piece_char(ascii);
                    }
                }
                other => push_piece_char(other),
            }
        }
        if norm.is_empty() {
            return Vec::new();
        }

        let n = norm.len();
        let mut boundaries: Vec<usize> = norm.char_indices().map(|(i, _)| i).collect();
        boundaries.push(n);

        // Viterbi DP maximizing cumulative Unigram log-probability.
        let mut dp = vec![f32::NEG_INFINITY; n + 1];
        let mut back: Vec<(usize, Option<i64>)> = vec![(0, None); n + 1];
        dp[0] = 0.0;

        for (bi, &start) in boundaries[..boundaries.len() - 1].iter().enumerate() {
            let base_score = dp[start];
            if !base_score.is_finite() {
                continue;
            }
            let mut matched_any = false;
            for &end in &boundaries[bi + 1..] {
                if end - start > self.max_piece_bytes {
                    break;
                }
                if let Some(&(id, score)) = self.pieces.get(&norm[start..end]) {
                    let cand = base_score + score;
                    if cand > dp[end] {
                        dp[end] = cand;
                        back[end] = (start, Some(id));
                    }
                    matched_any = true;
                }
            }
            // Byte fallback (or `<unk>`) for unseen Unicode characters.
            let next = boundaries[bi + 1];
            let fallback_score = base_score - if matched_any { 100.0 } else { 20.0 };
            if fallback_score > dp[next] {
                dp[next] = fallback_score;
                back[next] = (start, None);
            }
        }

        // Backtrack spans from `n` to `0`.
        let mut spans: Vec<(usize, usize, Option<i64>)> = Vec::with_capacity(boundaries.len());
        let mut cur = n;
        while cur > 0 {
            let (prev, opt_id) = back[cur];
            if prev >= cur {
                break;
            }
            spans.push((prev, cur, opt_id));
            cur = prev;
        }
        spans.reverse();

        let mut ids: Vec<i64> = Vec::with_capacity(spans.len() + 2);
        for (s, e, opt_id) in spans {
            if let Some(id) = opt_id {
                ids.push(id);
            } else if self.has_byte_fallback {
                for &b in &norm.as_bytes()[s..e] {
                    let bid = self.byte_ids[b as usize];
                    ids.push(if bid >= 0 { bid } else { self.unk_id });
                }
            } else {
                // Without `<0xXX>` byte-fallback pieces, emit a single `<unk>` per unknown char
                // instead of 3-4 consecutive `<unk>` tokens that trigger decoder stalls.
                ids.push(self.unk_id);
            }
        }
        if ids.is_empty() {
            return Vec::new();
        }
        if ids.len() > 255 {
            ids.truncate(255);
        }
        ids.push(eos_id);
        ids
    }
}

enum SourceTokenizer {
    SpmUnigram(Box<SpmUnigramTokenizer>),
    HfTokenizer {
        tokenizer: Tokenizer,
        piece_to_model_id: HashMap<String, i64>,
        unk_token_id: i64,
    },
}

struct ActiveSessions {
    encoder: Session,
    decoder_merged: Session,
    last_used: Instant,
}

struct KvLayerNames {
    past_dec_k: String,
    past_dec_v: String,
    past_enc_k: String,
    past_enc_v: String,
    pres_dec_k: String,
    pres_dec_v: String,
    pres_enc_k: String,
    pres_enc_v: String,
}

impl KvLayerNames {
    fn for_layers(num_layers: usize) -> Vec<Self> {
        (0..num_layers)
            .map(|l| Self {
                past_dec_k: format!("past_key_values.{l}.decoder.key"),
                past_dec_v: format!("past_key_values.{l}.decoder.value"),
                past_enc_k: format!("past_key_values.{l}.encoder.key"),
                past_enc_v: format!("past_key_values.{l}.encoder.value"),
                pres_dec_k: format!("present.{l}.decoder.key"),
                pres_dec_v: format!("present.{l}.decoder.value"),
                pres_enc_k: format!("present.{l}.encoder.key"),
                pres_enc_v: format!("present.{l}.encoder.value"),
            })
            .collect()
    }
}

struct BergamotStateNames {
    past_keys: Vec<String>,
    present_keys: Vec<String>,
}

impl BergamotStateNames {
    fn for_layers(num_layers: usize) -> Self {
        // Layers 0..L-1 are SSRU cell states [1,1,T,dim]; layer L is step counter [1,1,P,1].
        let total = num_layers + 1;
        Self {
            past_keys: (0..total)
                .map(|l| format!("past_key_values.{l}.decoder.key"))
                .collect(),
            present_keys: (0..total)
                .map(|l| format!("present.{l}.decoder.key"))
                .collect(),
        }
    }
}

/// Low-RAM offline ONNX EN->TR translator supporting:
/// 1. **Firefox Translations / Bergamot Student INT8** (default, ~34 MB, 2-layer SSRU decoder,
///    `dim=256`, ~15-30 ms/block, < 150 MB active RAM).
/// 2. **Legacy `opus-mt-tc-big-en-tr`** INT8+Q4 batched decoder (~459 MB).
///
/// Strictly disables ONNX CPU memory arena, memory pattern, and thread spinning so resident
/// working set stays compact across all Windows 10/11 hardware configurations.
pub struct MarianOnnxTranslator {
    format: ModelFormat,
    model_name: String,
    target_lang: String,
    paths: ModelPaths,
    intra_threads: usize,
    source_tokenizer: SourceTokenizer,
    model_id_to_piece: Vec<String>,
    sessions: Mutex<Option<ActiveSessions>>,
    decoder_layers: usize,
    d_model: usize,
    kv_names: Vec<KvLayerNames>,
    bergamot_names: BergamotStateNames,
    num_heads: usize,
    head_dim: usize,
    pad_token_id: i64,
    eos_token_id: i64,
    decoder_start_token_id: i64,
    max_decode_tokens: usize,
}

impl MarianOnnxTranslator {
    /// Verifies/downloads model files and loads only the tiny tokenizer/vocab (~4 MB RAM).
    /// ONNX sessions are loaded lazily on first cache-miss translation and automatically
    /// unloaded after `idle_unload_secs` so idle RAM stays minimal.
    pub fn load(
        model_dir: &Path,
        allow_download: bool,
        intra_threads: usize,
        max_decode_tokens: usize,
    ) -> Result<Self, TranslateError> {
        let paths = ensure_en_tr_model(model_dir, allow_download)?;
        match paths.format {
            ModelFormat::FirefoxBergamotInt8 => {
                Self::load_firefox_bergamot(paths, "en", "tr", intra_threads, max_decode_tokens)
            }
            ModelFormat::OpusMtInt8 => {
                Self::load_opus_mt_int8(paths, "en", "tr", intra_threads, max_decode_tokens)
            }
            ModelFormat::LegacyOpusMtQ4 => {
                Self::load_legacy_opus(paths, intra_threads, max_decode_tokens)
            }
        }
    }

    /// Loads any registered offline INT8 pair (`Firefox INT8 SSRU` or `Opus-MT INT8`) from
    /// `<models_root>/firefox-<pair_id>-int8/` or `<models_root>/opus-<pair_id>-int8/`.
    pub fn load_pair(
        model_dir: &Path,
        pair_id: &str,
        allow_download: bool,
        intra_threads: usize,
        max_decode_tokens: usize,
    ) -> Result<Self, TranslateError> {
        let spec = find_firefox_pair(pair_id).ok_or_else(|| {
            TranslateError::ModelMissing(format!("unsupported offline pair: {pair_id}"))
        })?;
        // Preserve explicit legacy `opus-mt-tc-big-en-tr` directory support for `en-tr`.
        if spec.pair_id == "en-tr" {
            let legacy_probe = ModelPaths::from_dir(model_dir);
            if legacy_probe.format == ModelFormat::LegacyOpusMtQ4 && legacy_probe.all_present() {
                return Self::load_legacy_opus(legacy_probe, intra_threads, max_decode_tokens);
            }
        }
        let paths = ensure_firefox_pair_model(model_dir, spec.pair_id, allow_download, None)?;
        match paths.format {
            ModelFormat::FirefoxBergamotInt8 => Self::load_firefox_bergamot(
                paths,
                spec.src,
                spec.dst,
                intra_threads,
                max_decode_tokens,
            ),
            ModelFormat::OpusMtInt8 => {
                Self::load_opus_mt_int8(paths, spec.src, spec.dst, intra_threads, max_decode_tokens)
            }
            ModelFormat::LegacyOpusMtQ4 => {
                Self::load_legacy_opus(paths, intra_threads, max_decode_tokens)
            }
        }
    }

    fn load_firefox_bergamot(
        paths: ModelPaths,
        src_lang: &str,
        dst_lang: &str,
        intra_threads: usize,
        max_decode_tokens: usize,
    ) -> Result<Self, TranslateError> {
        let yml_raw = std::fs::read_to_string(&paths.config)?;
        let decoder_layers = parse_yml_usize(&yml_raw, "dec-depth").unwrap_or(2).max(1);
        let d_model = parse_yml_usize(&yml_raw, "dim-emb").unwrap_or(256).max(64);
        let num_heads = parse_yml_usize(&yml_raw, "transformer-heads")
            .unwrap_or(8)
            .max(1);
        let head_dim = (d_model / num_heads).max(1);

        let (src_piece_to_id, unk_token_id) = load_piece_to_id(&paths.vocab)?;
        let (mut trg_id_to_piece, eos_token_id, pad_token_id) =
            load_target_vocab_compact(&paths.target_vocab)?;
        trg_id_to_piece.shrink_to_fit();

        let spm = SpmUnigramTokenizer::from_spm_and_vocab(
            &paths.tokenizer,
            &src_piece_to_id,
            unk_token_id,
        )?;
        drop(src_piece_to_id);

        tracing::info!(
            dir = %paths.encoder.parent().unwrap_or(Path::new(".")).display(),
            src = src_lang,
            dst = dst_lang,
            decoder_layers,
            d_model,
            threads = intra_threads,
            "local Firefox Translations / Bergamot Student INT8 SSRU initialized"
        );

        Ok(Self {
            format: ModelFormat::FirefoxBergamotInt8,
            model_name: format!("Firefox INT8 ({src_lang} → {dst_lang})"),
            target_lang: dst_lang.to_ascii_lowercase(),
            paths,
            intra_threads,
            source_tokenizer: SourceTokenizer::SpmUnigram(Box::new(spm)),
            model_id_to_piece: trg_id_to_piece,
            sessions: Mutex::new(None),
            decoder_layers,
            d_model,
            kv_names: Vec::new(),
            bergamot_names: BergamotStateNames::for_layers(decoder_layers),
            num_heads,
            head_dim,
            pad_token_id,
            eos_token_id,
            decoder_start_token_id: pad_token_id,
            max_decode_tokens,
        })
    }

    fn load_opus_mt_int8(
        paths: ModelPaths,
        src_lang: &str,
        dst_lang: &str,
        intra_threads: usize,
        max_decode_tokens: usize,
    ) -> Result<Self, TranslateError> {
        let cfg_raw = std::fs::read_to_string(&paths.config)?;
        let cfg: ModelConfigJson = serde_json::from_str(&cfg_raw)
            .map_err(|e| TranslateError::Tokenizer(format!("invalid config.json: {e}")))?;

        let mut vocab_maps = load_vocab_maps(&paths.vocab)?;
        let spm = SpmUnigramTokenizer::from_spm_and_vocab(
            &paths.tokenizer,
            &vocab_maps.piece_to_model_id,
            vocab_maps.unk_token_id,
        )?;
        // Drop the temporary forward map immediately to keep resident RAM minimal.
        drop(vocab_maps.piece_to_model_id);
        vocab_maps.model_id_to_piece.shrink_to_fit();

        let head_dim = (cfg.d_model / cfg.decoder_attention_heads.max(1)).max(1);
        let kv_names = KvLayerNames::for_layers(cfg.decoder_layers);

        tracing::info!(
            dir = %paths.encoder.parent().unwrap_or(Path::new(".")).display(),
            src = src_lang,
            dst = dst_lang,
            decoder_layers = cfg.decoder_layers,
            d_model = cfg.d_model,
            threads = intra_threads,
            "local Opus-MT INT8 (batched KV-cache) initialized"
        );

        Ok(Self {
            format: ModelFormat::OpusMtInt8,
            model_name: format!("Opus-MT INT8 ({src_lang} → {dst_lang})"),
            target_lang: dst_lang.to_ascii_lowercase(),
            paths,
            intra_threads,
            source_tokenizer: SourceTokenizer::SpmUnigram(Box::new(spm)),
            model_id_to_piece: vocab_maps.model_id_to_piece,
            sessions: Mutex::new(None),
            decoder_layers: cfg.decoder_layers,
            d_model: cfg.d_model,
            kv_names,
            bergamot_names: BergamotStateNames {
                past_keys: Vec::new(),
                present_keys: Vec::new(),
            },
            num_heads: cfg.decoder_attention_heads,
            head_dim,
            pad_token_id: cfg.pad_token_id,
            eos_token_id: cfg.eos_token_id,
            decoder_start_token_id: cfg.decoder_start_token_id,
            max_decode_tokens,
        })
    }

    fn load_legacy_opus(
        paths: ModelPaths,
        intra_threads: usize,
        max_decode_tokens: usize,
    ) -> Result<Self, TranslateError> {
        let cfg_raw = std::fs::read_to_string(&paths.config)?;
        let cfg: ModelConfigJson = serde_json::from_str(&cfg_raw)
            .map_err(|e| TranslateError::Tokenizer(format!("invalid config.json: {e}")))?;

        let tokenizer = load_marian_tokenizer(&paths.tokenizer)?;
        let vocab_maps = load_vocab_maps(&paths.vocab)?;
        let head_dim = (cfg.d_model / cfg.decoder_attention_heads.max(1)).max(1);

        tracing::info!(
            dir = %paths.encoder.parent().unwrap_or(Path::new(".")).display(),
            threads = intra_threads,
            "EN->TR translator initialized (legacy opus-mt-tc-big-en-tr INT8+Q4 Batched)"
        );

        let kv_names = KvLayerNames::for_layers(cfg.decoder_layers);

        Ok(Self {
            format: ModelFormat::LegacyOpusMtQ4,
            model_name: "opus-mt-tc-big-en-tr (ONNX INT8+Q4 Batched)".to_string(),
            target_lang: "tr".to_string(),
            paths,
            intra_threads,
            source_tokenizer: SourceTokenizer::HfTokenizer {
                tokenizer,
                piece_to_model_id: vocab_maps.piece_to_model_id,
                unk_token_id: vocab_maps.unk_token_id,
            },
            model_id_to_piece: vocab_maps.model_id_to_piece,
            sessions: Mutex::new(None),
            decoder_layers: cfg.decoder_layers,
            d_model: cfg.d_model,
            kv_names,
            bergamot_names: BergamotStateNames {
                past_keys: Vec::new(),
                present_keys: Vec::new(),
            },
            num_heads: cfg.decoder_attention_heads,
            head_dim,
            pad_token_id: cfg.pad_token_id,
            eos_token_id: cfg.eos_token_id,
            decoder_start_token_id: cfg.decoder_start_token_id,
            max_decode_tokens,
        })
    }

    /// Returns the underlying ONNX model family (`FirefoxBergamotInt8`, `OpusMtInt8`, or `LegacyOpusMtQ4`).
    pub fn format(&self) -> ModelFormat {
        self.format
    }

    /// Drops loaded ONNX sessions and trims Windows process working set if idle for >= `idle_limit`.
    /// Returns `true` if sessions were unloaded.
    pub fn maybe_unload_if_idle(&self, idle_limit: Duration) -> bool {
        if idle_limit.is_zero() {
            return false;
        }
        let mut guard = self.sessions.lock();
        if let Some(active) = guard.as_ref()
            && active.last_used.elapsed() >= idle_limit
        {
            *guard = None;
            drop(guard);
            trim_process_working_set();
            tracing::info!("unloaded idle ONNX NMT sessions and trimmed process working set");
            return true;
        }
        false
    }

    /// Forces immediate unload of ONNX sessions and trims process working set.
    pub fn unload_now(&self) {
        {
            let mut guard = self.sessions.lock();
            *guard = None;
        }
        trim_process_working_set();
    }

    /// Returns `true` while ONNX encoder/decoder sessions are currently resident in RAM.
    pub fn is_loaded(&self) -> bool {
        self.sessions.lock().is_some()
    }

    /// Pre-warms ONNX encoder/decoder sessions so the first live screen translation
    /// completes immediately instead of paying cold-load latency on the first frame.
    pub fn warmup(&self) {
        let mut guard = self.sessions.lock();
        if guard.is_none() {
            match self.build_low_ram_sessions() {
                Ok(s) => *guard = Some(s),
                Err(err) => tracing::warn!(error = %err, "ONNX warmup skipped"),
            }
        }
    }

    fn build_low_ram_sessions(&self) -> Result<ActiveSessions, TranslateError> {
        let env = shared_ort_environment().map_err(TranslateError::Ort)?;

        // Strictly disable CPU BFC arena, memory pattern, weight prepacking duplication, and
        // thread spinning, while sharing environment allocators so Windows working set stays
        // minimal across all hardware configurations.
        let build_one = |file: &Path| -> Result<Session, TranslateError> {
            let cpu_ep = ep::CPU::default().with_arena_allocator(false).build();
            Session::builder(env)
                .map_err(|e| TranslateError::Ort(e.to_string()))?
                .with_execution_providers([cpu_ep])
                .map_err(|e| TranslateError::Ort(e.to_string()))?
                .with_optimization_level(GraphOptimizationLevel::Level3)
                .map_err(|e| TranslateError::Ort(e.to_string()))?
                .with_memory_pattern(false)
                .map_err(|e| TranslateError::Ort(e.to_string()))?
                .with_config_entry("session.use_env_allocators", "1")
                .map_err(|e| TranslateError::Ort(e.to_string()))?
                .with_config_entry("session.disable_prepacking", "1")
                .map_err(|e| TranslateError::Ort(e.to_string()))?
                .with_config_entry("session.set_denormal_as_zero", "1")
                .map_err(|e| TranslateError::Ort(e.to_string()))?
                .with_config_entry("session.intra_op.allow_spinning", "0")
                .map_err(|e| TranslateError::Ort(e.to_string()))?
                .with_intra_threads(self.intra_threads.max(2))
                .map_err(|e| TranslateError::Ort(e.to_string()))?
                .with_inter_threads(1)
                .map_err(|e| TranslateError::Ort(e.to_string()))?
                .commit_from_file(file)
                .map_err(|e| TranslateError::Ort(e.to_string()))
        };

        tracing::debug!(
            format = ?self.format,
            threads = self.intra_threads,
            "loading ultra-low-RAM ONNX encoder + merged decoder"
        );
        let encoder = build_one(&self.paths.encoder)?;
        let decoder_merged = build_one(&self.paths.decoder_merged)?;
        // Immediately return temporary protobuf-parsing & graph-optimization heap pages to OS.
        trim_process_working_set();

        Ok(ActiveSessions {
            encoder,
            decoder_merged,
            last_used: Instant::now(),
        })
    }

    /// Branchless split-slice argmax skipping `pad_token_id` so LLVM auto-vectorizes across AVX2/NEON.
    fn greedy_next_token(&self, logits: &[f32]) -> i64 {
        greedy_argmax_excluding(logits, self.pad_token_id, self.eos_token_id)
    }

    fn encode_to_model_ids(&self, text: &str) -> Result<Vec<i64>, TranslateError> {
        let trimmed = text.trim();
        if trimmed.is_empty() {
            return Ok(Vec::new());
        }
        match &self.source_tokenizer {
            SourceTokenizer::SpmUnigram(spm) => Ok(spm.encode(trimmed, self.eos_token_id)),
            SourceTokenizer::HfTokenizer {
                tokenizer,
                piece_to_model_id,
                unk_token_id,
            } => {
                let encodings = tokenizer
                    .encode(trimmed, &EncodeOptions::default())
                    .wait()
                    .map_err(|e| TranslateError::Tokenizer(e.to_string()))?;

                let Some(encoding) = encodings.into_iter().next() else {
                    return Ok(Vec::new());
                };
                let mut raw_tok_ids: Vec<u32> = encoding.ids().iter().map(|t| t.id()).collect();
                // Strip the trailing TemplateProcessing `</s>` ID (43741) BEFORE calling `decode_tokens`,
                // because in the alphabetically sorted Unigram table index 43741 collides with `"▁müzik"`.
                if raw_tok_ids.last().copied() == Some(self.eos_token_id as u32) {
                    raw_tok_ids.pop();
                }
                let pieces = tokenizer.decode_tokens(&raw_tok_ids, false);
                let mut src_ids: Vec<i64> = pieces
                    .iter()
                    .map(|p| piece_to_model_id.get(p).copied().unwrap_or(*unk_token_id))
                    .collect();
                if src_ids.is_empty() {
                    return Ok(Vec::new());
                }
                if src_ids.len() > 255 {
                    src_ids.truncate(255);
                }
                src_ids.push(self.eos_token_id);
                Ok(src_ids)
            }
        }
    }

    /// Fast Firefox Translations / Bergamot 2-layer SSRU INT8 decoding (`B=1`, `dim=256`,
    /// ~15-30 ms per sentence on CPU with tiny constant-size SSRU cell state).
    fn translate_bergamot_seq_locked(
        &self,
        sessions: &mut ActiveSessions,
        seq: &[i64],
    ) -> Result<String, TranslateError> {
        sessions.last_used = Instant::now();
        if seq.is_empty() {
            return Ok(String::new());
        }
        let src_len = seq.len();
        let input_ids_arr = Array2::from_shape_vec((1, src_len), seq.to_vec())
            .map_err(|e| TranslateError::InvalidShape(e.to_string()))?;
        let attn_mask_arr = Array2::<i64>::ones((1, src_len));

        // 1. Encoder forward pass -> keep `last_hidden_state` zero-copy as `DynValue`.
        let enc_hidden_val: DynValue = {
            let enc_inputs = ort::inputs![
                "input_ids" => TensorRef::from_array_view(input_ids_arr.view())
                    .map_err(|e| TranslateError::Ort(e.to_string()))?,
                "attention_mask" => TensorRef::from_array_view(attn_mask_arr.view())
                    .map_err(|e| TranslateError::Ort(e.to_string()))?,
            ];
            let mut enc_outputs = sessions
                .encoder
                .run(enc_inputs)
                .map_err(|e| TranslateError::Ort(e.to_string()))?;
            enc_outputs
                .remove("last_hidden_state")
                .ok_or_else(|| TranslateError::Ort("missing encoder last_hidden_state".into()))?
        };

        let empty_ssru = Array4::<f32>::zeros((1, 1, 0, self.d_model));
        let empty_pos = Array4::<f32>::zeros((1, 1, 0, 1));
        let use_cache_false = Array1::from_vec(vec![false]);
        let use_cache_true = Array1::from_vec(vec![true]);
        let mut step_ids = Array2::from_shape_vec((1, 1), vec![self.decoder_start_token_id])
            .map_err(|e| TranslateError::InvalidShape(e.to_string()))?;

        // 2. Step 0 (`input_ids = [[32000]]`, empty SSRU states).
        let (mut next_tok, mut state_kv) = {
            let total_states = self.decoder_layers + 1;
            let mut feed: Vec<(Cow<'_, str>, ort::session::SessionInputValue<'_>)> =
                Vec::with_capacity(4 + total_states);
            feed.push((
                Cow::Borrowed("input_ids"),
                TensorRef::from_array_view(step_ids.view())
                    .map_err(|e| TranslateError::Ort(e.to_string()))?
                    .into(),
            ));
            feed.push((
                Cow::Borrowed("encoder_attention_mask"),
                TensorRef::from_array_view(attn_mask_arr.view())
                    .map_err(|e| TranslateError::Ort(e.to_string()))?
                    .into(),
            ));
            feed.push((
                Cow::Borrowed("encoder_hidden_states"),
                (&enc_hidden_val).into(),
            ));
            feed.push((
                Cow::Borrowed("use_cache_branch"),
                TensorRef::from_array_view(use_cache_false.view())
                    .map_err(|e| TranslateError::Ort(e.to_string()))?
                    .into(),
            ));
            for key in self
                .bergamot_names
                .past_keys
                .iter()
                .take(self.decoder_layers)
            {
                feed.push((
                    Cow::Borrowed(key.as_str()),
                    TensorRef::from_array_view(empty_ssru.view())
                        .map_err(|e| TranslateError::Ort(e.to_string()))?
                        .into(),
                ));
            }
            feed.push((
                Cow::Borrowed(self.bergamot_names.past_keys[self.decoder_layers].as_str()),
                TensorRef::from_array_view(empty_pos.view())
                    .map_err(|e| TranslateError::Ort(e.to_string()))?
                    .into(),
            ));

            let mut out = sessions
                .decoder_merged
                .run(feed)
                .map_err(|e| TranslateError::Ort(e.to_string()))?;

            let tok = {
                let logits_view = out
                    .get("logits")
                    .ok_or_else(|| TranslateError::Ort("missing logits output".into()))?
                    .try_extract_array::<f32>()
                    .map_err(|e| TranslateError::Ort(e.to_string()))?;
                let slice = logits_view
                    .as_slice()
                    .ok_or_else(|| TranslateError::InvalidShape("non-contiguous logits".into()))?;
                self.greedy_next_token(slice)
            };

            let mut states = Vec::with_capacity(total_states);
            for pres_name in &self.bergamot_names.present_keys {
                let st = out
                    .remove(pres_name.as_str())
                    .ok_or_else(|| TranslateError::Ort(format!("missing {pres_name}")))?;
                states.push(st);
            }
            (tok, states)
        };

        let mut generated: Vec<u32> = Vec::with_capacity(32);
        if next_tok == self.eos_token_id {
            sessions.last_used = Instant::now();
            return Ok(String::new());
        }
        generated.push(next_tok as u32);

        let max_steps = self
            .max_decode_tokens
            .min(src_len.saturating_mul(3).saturating_add(16));

        // 3. Steps 1..max_steps (constant-size O(1) SSRU state updates).
        for _step in 1..max_steps {
            step_ids[[0, 0]] = next_tok;
            let total_states = self.decoder_layers + 1;
            let mut feed: Vec<(Cow<'_, str>, ort::session::SessionInputValue<'_>)> =
                Vec::with_capacity(4 + total_states);
            feed.push((
                Cow::Borrowed("input_ids"),
                TensorRef::from_array_view(step_ids.view())
                    .map_err(|e| TranslateError::Ort(e.to_string()))?
                    .into(),
            ));
            feed.push((
                Cow::Borrowed("encoder_attention_mask"),
                TensorRef::from_array_view(attn_mask_arr.view())
                    .map_err(|e| TranslateError::Ort(e.to_string()))?
                    .into(),
            ));
            feed.push((
                Cow::Borrowed("encoder_hidden_states"),
                (&enc_hidden_val).into(),
            ));
            feed.push((
                Cow::Borrowed("use_cache_branch"),
                TensorRef::from_array_view(use_cache_true.view())
                    .map_err(|e| TranslateError::Ort(e.to_string()))?
                    .into(),
            ));
            for (l, past_name) in self.bergamot_names.past_keys.iter().enumerate() {
                feed.push((Cow::Borrowed(past_name.as_str()), (&state_kv[l]).into()));
            }

            let mut out = sessions
                .decoder_merged
                .run(feed)
                .map_err(|e| TranslateError::Ort(e.to_string()))?;

            let tok = {
                let logits_view = out
                    .get("logits")
                    .ok_or_else(|| TranslateError::Ort("missing logits output".into()))?
                    .try_extract_array::<f32>()
                    .map_err(|e| TranslateError::Ort(e.to_string()))?;
                let slice = logits_view
                    .as_slice()
                    .ok_or_else(|| TranslateError::InvalidShape("non-contiguous logits".into()))?;
                self.greedy_next_token(slice)
            };

            if tok == self.eos_token_id {
                break;
            }
            generated.push(tok as u32);
            next_tok = tok;
            if has_trailing_ngram_repetition(&generated) {
                trim_trailing_ngram_repetition(&mut generated);
                break;
            }

            let mut next_states = Vec::with_capacity(total_states);
            for pres_name in &self.bergamot_names.present_keys {
                let st = out
                    .remove(pres_name.as_str())
                    .ok_or_else(|| TranslateError::Ort(format!("missing {pres_name}")))?;
                next_states.push(st);
            }
            state_kv = next_states;
        }

        sessions.last_used = Instant::now();
        Ok(self.decode_model_ids(&generated))
    }

    /// True batched autoregressive decoding for legacy Opus-MT (`batch_size = B`, `1..=8`):
    /// - Single batched encoder pass with zero-copy `DynValue` hidden states.
    /// - Precomputed static KV-cache input/output names (zero per-token `format!` allocations).
    /// - Per-sequence early `EOS` masking and dynamic `max_steps` proportional to batch max length.
    fn translate_micro_batch_locked(
        &self,
        sessions: &mut ActiveSessions,
        token_seqs: &[Vec<i64>],
    ) -> Result<Vec<String>, TranslateError> {
        if self.format == ModelFormat::FirefoxBergamotInt8 {
            let mut out = Vec::with_capacity(token_seqs.len());
            for seq in token_seqs {
                out.push(self.translate_bergamot_seq_locked(sessions, seq)?);
            }
            return Ok(out);
        }

        sessions.last_used = Instant::now();
        let batch_size = token_seqs.len();
        if batch_size == 0 {
            return Ok(Vec::new());
        }
        let max_src_len = token_seqs.iter().map(Vec::len).max().unwrap_or(0);
        if max_src_len == 0 {
            return Ok(vec![String::new(); batch_size]);
        }

        let mut input_ids_flat = vec![self.pad_token_id; batch_size * max_src_len];
        let mut attn_mask_flat = vec![0i64; batch_size * max_src_len];
        for (b, seq) in token_seqs.iter().enumerate() {
            let row = b * max_src_len;
            for (i, &tok) in seq.iter().enumerate() {
                input_ids_flat[row + i] = tok;
                attn_mask_flat[row + i] = 1;
            }
        }

        let input_ids_arr = Array2::from_shape_vec((batch_size, max_src_len), input_ids_flat)
            .map_err(|e| TranslateError::InvalidShape(e.to_string()))?;
        let attn_mask_arr = Array2::from_shape_vec((batch_size, max_src_len), attn_mask_flat)
            .map_err(|e| TranslateError::InvalidShape(e.to_string()))?;

        // 1. Batched Encoder forward pass -> keep `last_hidden_state` zero-copy as `DynValue`.
        let enc_hidden_val: DynValue = {
            let enc_inputs = ort::inputs![
                "input_ids" => TensorRef::from_array_view(input_ids_arr.view())
                    .map_err(|e| TranslateError::Ort(e.to_string()))?,
                "attention_mask" => TensorRef::from_array_view(attn_mask_arr.view())
                    .map_err(|e| TranslateError::Ort(e.to_string()))?,
            ];
            let mut enc_outputs = sessions
                .encoder
                .run(enc_inputs)
                .map_err(|e| TranslateError::Ort(e.to_string()))?;
            enc_outputs
                .remove("last_hidden_state")
                .ok_or_else(|| TranslateError::Ort("missing encoder last_hidden_state".into()))?
        };

        // 2. Batched Decoder step 0 (`use_cache_branch = [false]`).
        let empty_kv = Array4::<f32>::zeros((batch_size, self.num_heads, 0, self.head_dim));
        let use_cache_false = Array1::from_vec(vec![false]);
        let use_cache_true = Array1::from_vec(vec![true]);
        let step0_ids = Array2::from_shape_vec(
            (batch_size, 1),
            vec![self.decoder_start_token_id; batch_size],
        )
        .map_err(|e| TranslateError::InvalidShape(e.to_string()))?;

        let (mut next_tokens, mut dec_kv, enc_kv) = {
            let mut feed: Vec<(Cow<'_, str>, ort::session::SessionInputValue<'_>)> =
                Vec::with_capacity(4 + self.decoder_layers * 4);
            feed.push((
                Cow::Borrowed("encoder_attention_mask"),
                TensorRef::from_array_view(attn_mask_arr.view())
                    .map_err(|e| TranslateError::Ort(e.to_string()))?
                    .into(),
            ));
            feed.push((
                Cow::Borrowed("input_ids"),
                TensorRef::from_array_view(step0_ids.view())
                    .map_err(|e| TranslateError::Ort(e.to_string()))?
                    .into(),
            ));
            feed.push((
                Cow::Borrowed("encoder_hidden_states"),
                (&enc_hidden_val).into(),
            ));
            feed.push((
                Cow::Borrowed("use_cache_branch"),
                TensorRef::from_array_view(use_cache_false.view())
                    .map_err(|e| TranslateError::Ort(e.to_string()))?
                    .into(),
            ));
            for names in &self.kv_names {
                feed.push((
                    Cow::Borrowed(names.past_dec_k.as_str()),
                    TensorRef::from_array_view(empty_kv.view())
                        .map_err(|e| TranslateError::Ort(e.to_string()))?
                        .into(),
                ));
                feed.push((
                    Cow::Borrowed(names.past_dec_v.as_str()),
                    TensorRef::from_array_view(empty_kv.view())
                        .map_err(|e| TranslateError::Ort(e.to_string()))?
                        .into(),
                ));
                feed.push((
                    Cow::Borrowed(names.past_enc_k.as_str()),
                    TensorRef::from_array_view(empty_kv.view())
                        .map_err(|e| TranslateError::Ort(e.to_string()))?
                        .into(),
                ));
                feed.push((
                    Cow::Borrowed(names.past_enc_v.as_str()),
                    TensorRef::from_array_view(empty_kv.view())
                        .map_err(|e| TranslateError::Ort(e.to_string()))?
                        .into(),
                ));
            }

            let mut dec_outputs = sessions
                .decoder_merged
                .run(feed)
                .map_err(|e| TranslateError::Ort(e.to_string()))?;

            let step0_toks = {
                let logits_view = dec_outputs
                    .get("logits")
                    .ok_or_else(|| TranslateError::Ort("missing logits output".into()))?
                    .try_extract_array::<f32>()
                    .map_err(|e| TranslateError::Ort(e.to_string()))?;
                let slice = logits_view
                    .as_slice()
                    .ok_or_else(|| TranslateError::InvalidShape("non-contiguous logits".into()))?;
                let vocab = slice.len() / batch_size;
                (0..batch_size)
                    .map(|b| self.greedy_next_token(&slice[b * vocab..(b + 1) * vocab]))
                    .collect::<Vec<i64>>()
            };

            let mut dec_kv: Vec<(DynValue, DynValue)> = Vec::with_capacity(self.decoder_layers);
            let mut enc_kv: Vec<(DynValue, DynValue)> = Vec::with_capacity(self.decoder_layers);
            for names in &self.kv_names {
                let dk = dec_outputs
                    .remove(names.pres_dec_k.as_str())
                    .ok_or_else(|| TranslateError::Ort(format!("missing {}", names.pres_dec_k)))?;
                let dv = dec_outputs
                    .remove(names.pres_dec_v.as_str())
                    .ok_or_else(|| TranslateError::Ort(format!("missing {}", names.pres_dec_v)))?;
                let ek = dec_outputs
                    .remove(names.pres_enc_k.as_str())
                    .ok_or_else(|| TranslateError::Ort(format!("missing {}", names.pres_enc_k)))?;
                let ev = dec_outputs
                    .remove(names.pres_enc_v.as_str())
                    .ok_or_else(|| TranslateError::Ort(format!("missing {}", names.pres_enc_v)))?;
                dec_kv.push((dk, dv));
                enc_kv.push((ek, ev));
            }
            (step0_toks, dec_kv, enc_kv)
        };

        let mut generated: Vec<Vec<u32>> = vec![Vec::with_capacity(32); batch_size];
        let mut finished = vec![false; batch_size];
        for b in 0..batch_size {
            if next_tokens[b] == self.eos_token_id {
                finished[b] = true;
                next_tokens[b] = self.pad_token_id;
            } else {
                generated[b].push(next_tokens[b] as u32);
            }
        }
        if finished.iter().all(|&f| f) {
            sessions.last_used = Instant::now();
            return Ok(generated.iter().map(|g| self.decode_model_ids(g)).collect());
        }

        let max_steps = self
            .max_decode_tokens
            .min(max_src_len.saturating_mul(3).saturating_add(16));

        // 3. Batched Decoder KV-Cached steps 1..max_steps (`use_cache_branch = [true]`).
        let mut step_ids = Array2::<i64>::zeros((batch_size, 1));
        for _step in 1..max_steps {
            for b in 0..batch_size {
                step_ids[[b, 0]] = next_tokens[b];
            }

            let mut feed: Vec<(Cow<'_, str>, ort::session::SessionInputValue<'_>)> =
                Vec::with_capacity(4 + self.decoder_layers * 4);
            feed.push((
                Cow::Borrowed("encoder_attention_mask"),
                TensorRef::from_array_view(attn_mask_arr.view())
                    .map_err(|e| TranslateError::Ort(e.to_string()))?
                    .into(),
            ));
            feed.push((
                Cow::Borrowed("input_ids"),
                TensorRef::from_array_view(step_ids.view())
                    .map_err(|e| TranslateError::Ort(e.to_string()))?
                    .into(),
            ));
            feed.push((
                Cow::Borrowed("encoder_hidden_states"),
                (&enc_hidden_val).into(),
            ));
            feed.push((
                Cow::Borrowed("use_cache_branch"),
                TensorRef::from_array_view(use_cache_true.view())
                    .map_err(|e| TranslateError::Ort(e.to_string()))?
                    .into(),
            ));

            for (layer, names) in self.kv_names.iter().enumerate() {
                feed.push((
                    Cow::Borrowed(names.past_dec_k.as_str()),
                    (&dec_kv[layer].0).into(),
                ));
                feed.push((
                    Cow::Borrowed(names.past_dec_v.as_str()),
                    (&dec_kv[layer].1).into(),
                ));
                feed.push((
                    Cow::Borrowed(names.past_enc_k.as_str()),
                    (&enc_kv[layer].0).into(),
                ));
                feed.push((
                    Cow::Borrowed(names.past_enc_v.as_str()),
                    (&enc_kv[layer].1).into(),
                ));
            }

            let mut out = sessions
                .decoder_merged
                .run(feed)
                .map_err(|e| TranslateError::Ort(e.to_string()))?;

            {
                let logits_view = out
                    .get("logits")
                    .ok_or_else(|| TranslateError::Ort("missing logits output".into()))?
                    .try_extract_array::<f32>()
                    .map_err(|e| TranslateError::Ort(e.to_string()))?;
                let slice = logits_view
                    .as_slice()
                    .ok_or_else(|| TranslateError::InvalidShape("non-contiguous logits".into()))?;
                let vocab = slice.len() / batch_size;
                for b in 0..batch_size {
                    if finished[b] {
                        next_tokens[b] = self.pad_token_id;
                        continue;
                    }
                    let tok = self.greedy_next_token(&slice[b * vocab..(b + 1) * vocab]);
                    if tok == self.eos_token_id {
                        finished[b] = true;
                        next_tokens[b] = self.pad_token_id;
                    } else {
                        generated[b].push(tok as u32);
                        next_tokens[b] = tok;
                        if has_trailing_ngram_repetition(&generated[b]) {
                            trim_trailing_ngram_repetition(&mut generated[b]);
                            finished[b] = true;
                            next_tokens[b] = self.pad_token_id;
                        }
                    }
                }
            }

            if finished.iter().all(|&f| f) {
                break;
            }

            let mut next_dec_kv: Vec<(DynValue, DynValue)> =
                Vec::with_capacity(self.decoder_layers);
            for names in &self.kv_names {
                let dk = out
                    .remove(names.pres_dec_k.as_str())
                    .ok_or_else(|| TranslateError::Ort(format!("missing {}", names.pres_dec_k)))?;
                let dv = out
                    .remove(names.pres_dec_v.as_str())
                    .ok_or_else(|| TranslateError::Ort(format!("missing {}", names.pres_dec_v)))?;
                next_dec_kv.push((dk, dv));
            }
            dec_kv = next_dec_kv;
        }

        sessions.last_used = Instant::now();
        Ok(generated.iter().map(|g| self.decode_model_ids(g)).collect())
    }

    fn translate_single_locked(
        &self,
        sessions: &mut ActiveSessions,
        text: &str,
    ) -> Result<String, TranslateError> {
        let seq = self.encode_to_model_ids(text)?;
        if seq.is_empty() {
            return Ok(String::new());
        }
        if self.format == ModelFormat::FirefoxBergamotInt8 {
            let chunks = split_source_ids_with_eos(&seq, 112, self.eos_token_id);
            let mut translated = Vec::with_capacity(chunks.len());
            for chunk in chunks {
                let text = self.translate_bergamot_seq_locked(sessions, &chunk)?;
                if !text.trim().is_empty() {
                    translated.push(text);
                }
            }
            return Ok(translated.join(" "));
        }
        let mut out = self.translate_micro_batch_locked(sessions, &[seq])?;
        Ok(out.pop().unwrap_or_default())
    }

    fn decode_model_ids(&self, ids: &[u32]) -> String {
        let mut out = String::with_capacity(ids.len() * 6);
        let mut byte_buf: Vec<u8> = Vec::new();
        let flush_bytes = |buf: &mut Vec<u8>, dst: &mut String| {
            if !buf.is_empty() {
                dst.push_str(&String::from_utf8_lossy(buf));
                buf.clear();
            }
        };

        for &id in ids {
            let id_i64 = i64::from(id);
            if id_i64 == self.eos_token_id || id_i64 == self.pad_token_id {
                continue;
            }
            if let Some(piece) = self.model_id_to_piece.get(id as usize) {
                if piece == "<unk>"
                    || piece == "</s>"
                    || piece == "<pad>"
                    || piece.starts_with("__") && piece.ends_with("__")
                {
                    continue;
                }
                if let Some(b) = parse_byte_piece(piece) {
                    byte_buf.push(b);
                    continue;
                }
                flush_bytes(&mut byte_buf, &mut out);
                for ch in piece.chars() {
                    if ch == '\u{2581}' {
                        out.push(' ');
                    } else {
                        out.push(ch);
                    }
                }
            }
        }
        flush_bytes(&mut byte_buf, &mut out);
        postprocess_decoded_text(&out, &self.target_lang)
    }
}

/// Bounded-RAM multi-pair offline translator supporting:
/// - **1-hop Direct** (`en -> tr`, `de -> en`, `en -> ja`, `en -> ar`, etc.): max 1 active ONNX pair.
/// - **2-hop Automatic English Pivot** (`src -> en -> dst`, e.g. `de -> en -> tr`, `ru -> en -> tr`):
///   max 2 active ONNX pairs (`hop1` + `hop2`), running batched hop-1 followed by batched hop-2
///   100% locally with `enable_cpu_mem_arena(false)` and idle session unloading.
pub struct MultiPairOfflineTranslator {
    route: OfflineRoute,
    model_name: String,
    hop1: Arc<MarianOnnxTranslator>,
    hop2: Option<Arc<MarianOnnxTranslator>>,
}

impl MultiPairOfflineTranslator {
    /// Resolves and initializes a direct 1-hop or automatic 2-hop English pivot offline translator for `source_lang -> target_lang`.
    pub fn load_for_pair(
        model_dir: &Path,
        source_lang: &str,
        target_lang: &str,
        allow_download: bool,
        intra_threads: usize,
        max_decode_tokens: usize,
    ) -> Result<Self, TranslateError> {
        let route = resolve_offline_route(source_lang, target_lang);
        match &route {
            OfflineRoute::Direct { pair } => {
                let hop1 = Arc::new(MarianOnnxTranslator::load_pair(
                    model_dir,
                    pair,
                    allow_download,
                    intra_threads,
                    max_decode_tokens,
                )?);
                let model_name = hop1.model_name().to_string();
                Ok(Self {
                    route,
                    model_name,
                    hop1,
                    hop2: None,
                })
            }
            OfflineRoute::Pivot { hop1, hop2 } => {
                let t1 = Arc::new(MarianOnnxTranslator::load_pair(
                    model_dir,
                    hop1,
                    allow_download,
                    intra_threads,
                    max_decode_tokens,
                )?);
                let t2 = Arc::new(MarianOnnxTranslator::load_pair(
                    model_dir,
                    hop2,
                    allow_download,
                    intra_threads,
                    max_decode_tokens,
                )?);
                let src = hop1.split('-').next().unwrap_or(source_lang);
                let dst = hop2.split('-').nth(1).unwrap_or(target_lang);
                let both_firefox = t1.format() == ModelFormat::FirefoxBergamotInt8
                    && t2.format() == ModelFormat::FirefoxBergamotInt8;
                let model_name = if both_firefox {
                    format!("Firefox INT8 Pivot ({src} → en → {dst})")
                } else {
                    format!("Local INT8 Pivot ({src} → en → {dst})")
                };
                Ok(Self {
                    route,
                    model_name,
                    hop1: t1,
                    hop2: Some(t2),
                })
            }
            OfflineRoute::Unsupported => Err(TranslateError::ModelMissing(format!(
                "offline INT8 route unavailable for {source_lang} -> {target_lang}"
            ))),
        }
    }

    /// Returns the resolved offline routing plan (`Direct`, `Pivot`, or `Unsupported`).
    pub fn route(&self) -> &OfflineRoute {
        &self.route
    }

    /// Returns how many ONNX pair sessions (`0`, `1`, or `2`) are currently loaded in memory.
    pub fn active_pair_count(&self) -> usize {
        let mut n = usize::from(self.hop1.is_loaded());
        if let Some(ref h2) = self.hop2
            && h2.is_loaded()
        {
            n += 1;
        }
        n
    }

    /// Pre-loads hop-1 (and hop-2 for pivot routes) ONNX sessions off the critical path.
    pub fn warmup(&self) {
        self.hop1.warmup();
        if let Some(ref h2) = self.hop2 {
            h2.warmup();
        }
    }

    /// Unloads idle hop-1/hop-2 ONNX sessions and trims Windows working set once `idle_limit` elapses.
    pub fn maybe_unload_if_idle(&self, idle_limit: Duration) -> bool {
        let u1 = self.hop1.maybe_unload_if_idle(idle_limit);
        let u2 = self
            .hop2
            .as_ref()
            .is_some_and(|h| h.maybe_unload_if_idle(idle_limit));
        u1 || u2
    }

    /// Immediately evicts all loaded hop-1/hop-2 ONNX sessions and trims process working set.
    pub fn unload_now(&self) {
        self.hop1.unload_now();
        if let Some(ref h2) = self.hop2 {
            h2.unload_now();
        }
    }
}

impl Translator for MultiPairOfflineTranslator {
    fn model_name(&self) -> &str {
        &self.model_name
    }

    fn translate_one(&self, text: &str) -> Result<String, TranslateError> {
        let first = self.hop1.translate_one(text)?;
        if let Some(ref hop2) = self.hop2 {
            if first.trim().is_empty() {
                return Ok(String::new());
            }
            hop2.translate_one(&first)
        } else {
            Ok(first)
        }
    }

    fn translate_batch(&self, texts: &[String]) -> Result<Vec<String>, TranslateError> {
        let first = self.hop1.translate_batch(texts)?;
        if let Some(ref hop2) = self.hop2 {
            hop2.translate_batch(&first)
        } else {
            Ok(first)
        }
    }
}

/// Cleans SentencePiece detokenization artifacts cleanly per target script:
/// - For Chinese (`zh`) and Japanese (`ja`), removes spurious ASCII spaces between CJK/Kana
///   characters and before fullwidth punctuation while preserving spaces between embedded Latin words.
/// - For Korean (`ko`), Arabic (`ar`), and Latin/Cyrillic/Indic targets, collapses double spaces
///   without disturbing RTL bidi characters or word spacing.
fn postprocess_decoded_text(raw: &str, target_lang: &str) -> String {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return String::new();
    }
    if target_lang == "zh" || target_lang == "ja" {
        return clean_cjk_spacing(trimmed);
    }
    let mut out = String::with_capacity(trimmed.len());
    let mut prev_space = false;
    for ch in trimmed.chars() {
        if ch == ' ' {
            if !prev_space {
                out.push(' ');
                prev_space = true;
            }
        } else {
            out.push(ch);
            prev_space = false;
        }
    }
    out
}

#[inline]
fn is_cjk_or_kana_or_fw_punct(ch: char) -> bool {
    let cp = ch as u32;
    matches!(
        cp,
        0x3000..=0x303F // CJK symbols and punctuation
            | 0x3040..=0x30FF // Hiragana + Katakana
            | 0x3400..=0x4DBF // CJK Unified Ext A
            | 0x4E00..=0x9FFF // CJK Unified Ideographs
            | 0xFF01..=0xFF60 // Fullwidth punctuation/forms
    )
}

fn clean_cjk_spacing(text: &str) -> String {
    let chars: Vec<char> = text.chars().collect();
    let mut out = String::with_capacity(text.len());
    for i in 0..chars.len() {
        let ch = chars[i];
        if ch == ' ' {
            let prev = if i > 0 { Some(chars[i - 1]) } else { None };
            let next = chars.get(i + 1).copied();
            if let (Some(p), Some(n)) = (prev, next)
                && (is_cjk_or_kana_or_fw_punct(p) || is_cjk_or_kana_or_fw_punct(n))
            {
                // Preserve a single space when separating an ASCII/Latin word from CJK?
                // In standard Chinese/Japanese prose, no space is inserted around CJK punctuation
                // or between adjacent CJK/Kana characters.
                if is_cjk_or_kana_or_fw_punct(p) && is_cjk_or_kana_or_fw_punct(n) {
                    continue;
                }
                if matches!(
                    n,
                    '。' | '、' | '，' | '！' | '？' | '：' | '；' | '」' | '』' | '）'
                ) {
                    continue;
                }
                if matches!(p, '「' | '『' | '（') {
                    continue;
                }
            }
            if out.ends_with(' ') {
                continue;
            }
        }
        out.push(ch);
    }
    out.trim().to_string()
}

impl Translator for MarianOnnxTranslator {
    fn model_name(&self) -> &str {
        &self.model_name
    }

    fn translate_one(&self, text: &str) -> Result<String, TranslateError> {
        let chunks = split_text_for_nmt(text, 260);
        if chunks.is_empty() {
            return Ok(String::new());
        }
        let mut guard = self.sessions.lock();
        if guard.is_none() {
            *guard = Some(self.build_low_ram_sessions()?);
        }
        let sessions = guard.as_mut().expect("session initialized");
        if chunks.len() == 1 {
            return self.translate_single_locked(sessions, &chunks[0]);
        }
        let mut out_parts = Vec::with_capacity(chunks.len());
        for chunk in &chunks {
            let tr = self.translate_single_locked(sessions, chunk)?;
            if !tr.trim().is_empty() {
                out_parts.push(tr);
            }
        }
        Ok(out_parts.join(" "))
    }

    fn translate_batch(&self, texts: &[String]) -> Result<Vec<String>, TranslateError> {
        if texts.is_empty() {
            return Ok(Vec::new());
        }
        if texts.len() == 1 {
            return Ok(vec![self.translate_one(&texts[0])?]);
        }

        // Split long multi-sentence paragraphs into sentence-sized chunks (<= 260 chars) so
        // student NMT models keep full speech-bubble context without hitting token truncation.
        let mut chunk_encoded: Vec<(usize, Vec<i64>)> = Vec::with_capacity(texts.len() * 2);
        let mut per_item_parts: Vec<Vec<String>> = vec![Vec::new(); texts.len()];
        for (idx, text) in texts.iter().enumerate() {
            for chunk in split_text_for_nmt(text, 260) {
                let ids = self.encode_to_model_ids(&chunk)?;
                if !ids.is_empty() {
                    chunk_encoded.push((idx, ids));
                }
            }
        }
        if chunk_encoded.is_empty() {
            return Ok(vec![String::new(); texts.len()]);
        }

        let mut guard = self.sessions.lock();
        if guard.is_none() {
            *guard = Some(self.build_low_ram_sessions()?);
        }
        let sessions = guard.as_mut().expect("session initialized");

        if self.format == ModelFormat::FirefoxBergamotInt8 {
            for (orig_idx, ids) in &chunk_encoded {
                for token_chunk in split_source_ids_with_eos(ids, 112, self.eos_token_id) {
                    let tr = self.translate_bergamot_seq_locked(sessions, &token_chunk)?;
                    if !tr.trim().is_empty() {
                        per_item_parts[*orig_idx].push(tr);
                    }
                }
            }
            return Ok(per_item_parts.into_iter().map(|p| p.join(" ")).collect());
        }

        // Legacy Opus-MT: length-sorted micro-batches (up to B=8, max 2.2x length spread)
        // preserving chunk order per original item via intermediate slots.
        let mut chunk_results = vec![String::new(); chunk_encoded.len()];
        let batches = group_length_sorted_batches(&chunk_encoded, 8, 2.2);
        for batch in batches {
            let seqs: Vec<Vec<i64>> = batch.iter().map(|&i| chunk_encoded[i].1.clone()).collect();
            let translated = self.translate_micro_batch_locked(sessions, &seqs)?;
            for (chunk_idx, tr) in batch.into_iter().zip(translated) {
                chunk_results[chunk_idx] = tr;
            }
        }
        for ((orig_idx, _), tr) in chunk_encoded.into_iter().zip(chunk_results) {
            if !tr.trim().is_empty() {
                per_item_parts[orig_idx].push(tr);
            }
        }
        Ok(per_item_parts.into_iter().map(|p| p.join(" ")).collect())
    }
}

/// Breaks 1-gram (6x) and 2..=4-gram (3x) consecutive decoder repetition loops cleanly.
#[inline]
fn has_trailing_ngram_repetition(tokens: &[u32]) -> bool {
    let n = tokens.len();
    if n >= 6 && tokens[n - 6..].iter().all(|&t| t == tokens[n - 1]) {
        return true;
    }
    for gram in 2..=4 {
        if n >= gram * 3 {
            let a = &tokens[n - gram..];
            let b = &tokens[n - gram * 2..n - gram];
            let c = &tokens[n - gram * 3..n - gram * 2];
            if a == b && b == c {
                return true;
            }
        }
    }
    false
}

/// Strips duplicated trailing n-grams down to a single clean occurrence when a decoder
/// repetition loop triggers, preventing garbled `"ve ve ve ve ve ve"` tails in the overlay.
fn trim_trailing_ngram_repetition(tokens: &mut Vec<u32>) {
    let n = tokens.len();
    if n >= 6 && tokens[n - 6..].iter().all(|&t| t == tokens[n - 1]) {
        let rep = tokens[n - 1];
        let mut keep = n;
        while keep > 1 && tokens[keep - 1] == rep && tokens[keep - 2] == rep {
            keep -= 1;
        }
        tokens.truncate(keep);
        return;
    }
    for gram in 2..=4 {
        let len = tokens.len();
        if len >= gram * 3 {
            let a = &tokens[len - gram..];
            let b = &tokens[len - gram * 2..len - gram];
            let c = &tokens[len - gram * 3..len - gram * 2];
            if a == b && b == c {
                tokens.truncate(len - gram * 2);
                return;
            }
        }
    }
}

/// Splits long multi-sentence paragraphs into clean sentence-sized chunks (`<= max_chars` Unicode
/// chars) preserving common English abbreviations (`Mr.`, `Mrs.`, `Dr.`, `St.`, `vs.`, `No.`,
/// `Vol.`, `Ch.`, `Fig.`, `Inc.`, `Ltd.`) and mid-sentence ellipsis (`"I... didn't know!"`).
pub fn split_text_for_nmt(text: &str, max_chars: usize) -> Vec<String> {
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return Vec::new();
    }
    let limit = max_chars.max(60);
    if trimmed.chars().count() <= limit {
        return vec![trimmed.to_string()];
    }

    // Step 1: Split into individual sentences on ASCII (`. `, `! `, `? `, `; `) and Unicode
    // CJK/Arabic terminators (`。`, `！`, `？`, `؟`), preserving abbreviations & mid-sentence `...`.
    let mut sentences: Vec<&str> = Vec::new();
    let mut start = 0usize;
    let mut iter = trimmed.char_indices().peekable();
    while let Some((i, ch)) = iter.next() {
        let is_ascii_term = matches!(ch, '.' | '!' | '?' | ';');
        let is_unicode_term = matches!(ch, '。' | '！' | '？' | '؟');
        if is_ascii_term || is_unicode_term {
            let mut end = i + ch.len_utf8();
            let mut dot_run = usize::from(ch == '.');
            while let Some(&(ni, nch)) = iter.peek() {
                if ch == '.' && nch == '.' {
                    end = ni + nch.len_utf8();
                    dot_run += 1;
                    iter.next();
                } else if matches!(nch, '"' | '\'' | ')' | ']' | '」' | '』' | '）') {
                    end = ni + nch.len_utf8();
                    iter.next();
                } else {
                    break;
                }
            }
            let next_is_ws = iter.peek().is_some_and(|&(_, c)| c.is_whitespace());
            let is_abbrev = ch == '.' && dot_run == 1 && ends_with_common_abbrev(&trimmed[start..=i]);
            // Preserve mid-sentence ellipsis (`"I... didn't know"`) when followed by lowercase.
            let mid_sentence_ellipsis = dot_run >= 2
                && trimmed[end..]
                    .trim_start()
                    .chars()
                    .next()
                    .is_some_and(|c| c.is_lowercase());
            if (is_unicode_term || next_is_ws) && !is_abbrev && !mid_sentence_ellipsis {
                let seg = trimmed[start..end].trim();
                if !seg.is_empty() {
                    sentences.push(seg);
                }
                while let Some(&(_, c)) = iter.peek() {
                    if c.is_whitespace() {
                        iter.next();
                    } else {
                        break;
                    }
                }
                start = iter.peek().map_or(trimmed.len(), |&(ni, _)| ni);
            }
        }
    }
    if start < trimmed.len() {
        let tail = trimmed[start..].trim();
        if !tail.is_empty() {
            sentences.push(tail);
        }
    }

    // Step 2: Pack consecutive short sentences up to `limit` Unicode chars, and split any overly
    // long single sentence cleanly on clause punctuation (`,`, `:`, `—`) or whitespace.
    let mut out: Vec<String> = Vec::new();
    let mut current = String::new();
    let mut current_chars = 0usize;
    for sent in sentences {
        let sent_chars = sent.chars().count();
        if sent_chars > limit {
            if !current.is_empty() {
                out.push(std::mem::take(&mut current));
                current_chars = 0;
            }
            out.extend(split_long_clause(sent, limit));
            continue;
        }
        if !current.is_empty() && current_chars + 1 + sent_chars > limit {
            out.push(std::mem::take(&mut current));
            current_chars = 0;
        }
        if !current.is_empty() {
            current.push(' ');
            current_chars += 1;
        }
        current.push_str(sent);
        current_chars += sent_chars;
    }
    if !current.is_empty() {
        out.push(current);
    }
    out
}

/// Splits an already encoded source sequence without losing content and puts an EOS marker on
/// each independent Firefox Bergamot inference. The model is recurrent and accepts one sequence
/// per call, so bounded token chunks prevent long paragraph tails from monopolizing the worker.
fn split_source_ids_with_eos(ids: &[i64], max_tokens: usize, eos: i64) -> Vec<Vec<i64>> {
    let cap = max_tokens.max(2);
    if ids.len() <= cap {
        return vec![ids.to_vec()];
    }
    let content = ids.strip_suffix(&[eos]).unwrap_or(ids);
    let content_cap = cap - 1;
    let mut chunks: Vec<Vec<i64>> = content
        .chunks(content_cap)
        .map(|part| {
            let mut chunk = Vec::with_capacity(part.len() + 1);
            chunk.extend_from_slice(part);
            chunk.push(eos);
            chunk
        })
        .collect();
    if chunks.is_empty() {
        chunks.push(vec![eos]);
    }
    chunks
}

fn ends_with_common_abbrev(seg: &str) -> bool {
    const ABBREVS: &[&str] = &[
        "Mr.", "Mrs.", "Ms.", "Dr.", "Prof.", "St.", "Jr.", "Sr.", "vs.", "etc.", "e.g.", "i.e.",
        "U.S.", "U.K.", "No.", "Vol.", "Ch.", "Fig.", "Inc.", "Ltd.",
    ];
    ABBREVS.iter().any(|a| seg.ends_with(a))
}

fn split_long_clause(sent: &str, limit: usize) -> Vec<String> {
    let mut parts = Vec::new();
    let mut rest = sent.trim();
    while rest.len() > limit {
        // Find a safe char boundary <= limit.
        let mut bound = limit.min(rest.len());
        while bound > 0 && !rest.is_char_boundary(bound) {
            bound -= 1;
        }
        let window = &rest[..bound];
        let cut = window
            .rfind([',', ':', ';'])
            .filter(|&idx| idx >= limit / 3)
            .map(|idx| idx + 1)
            .or_else(|| window.rfind(|c: char| c.is_whitespace()))
            .filter(|&idx| idx > 0)
            .unwrap_or(bound);
        let piece = rest[..cut].trim();
        if !piece.is_empty() {
            parts.push(piece.to_string());
        }
        rest = rest[cut..].trim();
    }
    if !rest.is_empty() {
        parts.push(rest.to_string());
    }
    parts
}

/// Parses a `<0xHH>` SentencePiece byte-fallback token into its raw byte value.
#[inline]
fn parse_byte_piece(piece: &str) -> Option<u8> {
    let b = piece.as_bytes();
    if b.len() == 6 && b[0] == b'<' && b[1] == b'0' && b[2] == b'x' && b[5] == b'>' {
        u8::from_str_radix(&piece[3..5], 16).ok()
    } else {
        None
    }
}

fn parse_yml_usize(yml: &str, key: &str) -> Option<usize> {
    for line in yml.lines() {
        let trimmed = line.trim();
        if let Some(rest) = trimmed.strip_prefix(key)
            && let Some(val) = rest.trim_start().strip_prefix(':')
        {
            return val.trim().parse::<usize>().ok();
        }
    }
    None
}

fn read_pb_varint(buf: &[u8], pos: &mut usize) -> Option<u64> {
    let mut result = 0u64;
    let mut shift = 0u32;
    while *pos < buf.len() && shift < 64 {
        let b = buf[*pos];
        *pos += 1;
        result |= u64::from(b & 0x7F) << shift;
        if (b & 0x80) == 0 {
            return Some(result);
        }
        shift += 7;
    }
    None
}

/// Zero-dependency wire-format parser extracting `(piece, score, type)` entries from a
/// SentencePiece `ModelProto` (`.spm`) binary file.
fn parse_sentencepiece_proto(buf: &[u8]) -> Result<Vec<(String, f32, u32)>, TranslateError> {
    let mut out = Vec::with_capacity(32_000);
    let mut pos = 0usize;
    while pos < buf.len() {
        let tag = read_pb_varint(buf, &mut pos)
            .ok_or_else(|| TranslateError::Tokenizer("truncated .spm protobuf tag".into()))?;
        let field_num = tag >> 3;
        let wire_type = tag & 7;
        match wire_type {
            0 => {
                let _ = read_pb_varint(buf, &mut pos);
            }
            1 => {
                pos = pos.saturating_add(8);
            }
            2 => {
                let len = read_pb_varint(buf, &mut pos)
                    .and_then(|n| usize::try_from(n).ok())
                    .ok_or_else(|| {
                        TranslateError::Tokenizer("invalid .spm length-delimited field".into())
                    })?;
                let end = pos
                    .checked_add(len)
                    .filter(|&e| e <= buf.len())
                    .ok_or_else(|| {
                        TranslateError::Tokenizer("out-of-bounds .spm submessage".into())
                    })?;
                if field_num == 1 {
                    let sub = &buf[pos..end];
                    let mut sp = 0usize;
                    let mut piece = String::new();
                    let mut score = 0.0f32;
                    let mut ptype = 1u32;
                    while sp < sub.len() {
                        let Some(stag) = read_pb_varint(sub, &mut sp) else {
                            break;
                        };
                        let sfn = stag >> 3;
                        let swt = stag & 7;
                        match swt {
                            0 => {
                                let v = read_pb_varint(sub, &mut sp).unwrap_or(1);
                                if sfn == 3 {
                                    ptype = v as u32;
                                }
                            }
                            1 => sp = sp.saturating_add(8),
                            2 => {
                                let slen = read_pb_varint(sub, &mut sp)
                                    .and_then(|n| usize::try_from(n).ok())
                                    .unwrap_or(0);
                                if let Some(send) = sp.checked_add(slen).filter(|&e| e <= sub.len())
                                {
                                    if sfn == 1 {
                                        piece =
                                            String::from_utf8_lossy(&sub[sp..send]).into_owned();
                                    }
                                    sp = send;
                                } else {
                                    break;
                                }
                            }
                            5 => {
                                if let Some(send) = sp.checked_add(4).filter(|&e| e <= sub.len()) {
                                    if sfn == 2 {
                                        score = f32::from_le_bytes([
                                            sub[sp],
                                            sub[sp + 1],
                                            sub[sp + 2],
                                            sub[sp + 3],
                                        ]);
                                    }
                                    sp = send;
                                } else {
                                    break;
                                }
                            }
                            _ => break,
                        }
                    }
                    out.push((piece, score, ptype));
                }
                pos = end;
            }
            5 => {
                pos = pos.saturating_add(4);
            }
            _ => {
                return Err(TranslateError::Tokenizer(format!(
                    "unsupported .spm wire type {wire_type}"
                )));
            }
        }
    }
    Ok(out)
}

/// Branchless split-slice argmax skipping `pad_id`, enabling LLVM AVX2/NEON vectorization.
#[inline]
pub(crate) fn greedy_argmax_excluding(logits: &[f32], pad_id: i64, fallback_id: i64) -> i64 {
    let mut best_id = fallback_id;
    let mut best_val = f32::NEG_INFINITY;
    let pad_idx = usize::try_from(pad_id).ok().filter(|&p| p < logits.len());

    let scan = |slice: &[f32], base: usize, best_val: &mut f32, best_id: &mut i64| {
        for (offset, &val) in slice.iter().enumerate() {
            if val > *best_val {
                *best_val = val;
                *best_id = (base + offset) as i64;
            }
        }
    };

    if let Some(p) = pad_idx {
        scan(&logits[..p], 0, &mut best_val, &mut best_id);
        scan(&logits[p + 1..], p + 1, &mut best_val, &mut best_id);
    } else {
        scan(logits, 0, &mut best_val, &mut best_id);
    }
    best_id
}

/// Sorts encoded sequence indices by token length and packs them into micro-batches of at most
/// `max_batch` items while bounding padding ratio (`max_len <= min_len * max_ratio`).
pub(crate) fn group_length_sorted_batches<T>(
    items: &[(usize, Vec<T>)],
    max_batch: usize,
    max_ratio: f32,
) -> Vec<Vec<usize>> {
    let mut order: Vec<usize> = (0..items.len()).collect();
    order.sort_by_key(|&i| items[i].1.len());

    let cap = max_batch.max(1);
    let mut groups: Vec<Vec<usize>> = Vec::new();
    let mut current: Vec<usize> = Vec::with_capacity(cap);
    let mut cur_min_len = 0usize;

    for idx in order {
        let len = items[idx].1.len().max(1);
        let effective_min = cur_min_len.max(6);
        let exceeds_ratio =
            !current.is_empty() && (len as f32) > (effective_min as f32) * max_ratio;
        if current.len() >= cap || exceeds_ratio {
            groups.push(std::mem::take(&mut current));
            cur_min_len = len;
        } else if current.is_empty() {
            cur_min_len = len;
        }
        current.push(idx);
    }
    if !current.is_empty() {
        groups.push(current);
    }
    groups
}

/// Asks Windows Memory Manager to trim unused pages from the current process working set.
pub fn trim_process_working_set() {
    // SAFETY: `K32EmptyWorkingSet` on `GetCurrentProcess()` is a standard benign OS memory hint.
    unsafe {
        let proc = windows::Win32::System::Threading::GetCurrentProcess();
        let _ = windows::Win32::System::ProcessStatus::K32EmptyWorkingSet(proc);
    }
}

/// Returns current process resident working set in megabytes (MB).
pub fn current_working_set_mb() -> f64 {
    use windows::Win32::System::ProcessStatus::{K32GetProcessMemoryInfo, PROCESS_MEMORY_COUNTERS};
    let mut pmc = PROCESS_MEMORY_COUNTERS {
        cb: std::mem::size_of::<PROCESS_MEMORY_COUNTERS>() as u32,
        ..Default::default()
    };
    // SAFETY: `pmc` is valid and `cb` matches its exact byte size.
    let ok = unsafe {
        K32GetProcessMemoryInfo(
            windows::Win32::System::Threading::GetCurrentProcess(),
            &mut pmc,
            pmc.cb,
        )
    };
    if ok.as_bool() {
        pmc.WorkingSetSize as f64 / (1024.0 * 1024.0)
    } else {
        0.0
    }
}

/// Loads `vocab.json` into a compact `piece -> model_id` map without cloning an unused reverse table.
fn load_piece_to_id(path: &Path) -> Result<(HashMap<String, i64>, i64), TranslateError> {
    let raw = std::fs::read_to_string(path)?;
    let parsed: HashMap<String, usize> = serde_json::from_str(&raw)
        .map_err(|e| TranslateError::Tokenizer(format!("invalid vocab.json: {e}")))?;
    let mut piece_to_id = HashMap::with_capacity(parsed.len());
    for (piece, id) in parsed {
        piece_to_id.insert(piece, id as i64);
    }
    let unk_id = piece_to_id.get("<unk>").copied().unwrap_or(1);
    Ok((piece_to_id, unk_id))
}

/// Loads `target_vocab.json` into a single `id -> piece` table plus `(eos_id, pad_id)` without
/// keeping a duplicate forward HashMap in RAM.
fn load_target_vocab_compact(path: &Path) -> Result<(Vec<String>, i64, i64), TranslateError> {
    let raw = std::fs::read_to_string(path)?;
    let parsed: HashMap<String, usize> = serde_json::from_str(&raw)
        .map_err(|e| TranslateError::Tokenizer(format!("invalid target_vocab.json: {e}")))?;
    let max_id = parsed.values().copied().max().unwrap_or(0);
    let mut id_to_piece = vec![String::new(); max_id + 1];
    let mut eos_id = 0i64;
    let mut pad_id = 32_000i64;
    for (piece, id) in parsed {
        if piece == "</s>" {
            eos_id = id as i64;
        } else if piece == "<pad>" {
            pad_id = id as i64;
        }
        if id < id_to_piece.len() {
            id_to_piece[id] = piece;
        }
    }
    Ok((id_to_piece, eos_id, pad_id))
}

/// Loads `vocab.json` or `target_vocab.json` (`piece -> true ONNX model ID`) into O(1) lookup tables.
fn load_vocab_maps(path: &Path) -> Result<VocabMaps, TranslateError> {
    let raw = std::fs::read_to_string(path)?;
    let parsed: HashMap<String, usize> = serde_json::from_str(&raw)
        .map_err(|e| TranslateError::Tokenizer(format!("invalid vocab.json: {e}")))?;
    let max_id = parsed.values().copied().max().unwrap_or(0);
    let mut id_to_piece = vec![String::new(); max_id + 1];
    let mut piece_to_id = HashMap::with_capacity(parsed.len());

    for (piece, id) in parsed {
        if id < id_to_piece.len() {
            id_to_piece[id] = piece.clone();
        }
        piece_to_id.insert(piece, id as i64);
    }

    let unk_id = piece_to_id.get("<unk>").copied().unwrap_or(1);
    Ok(VocabMaps {
        piece_to_model_id: piece_to_id,
        model_id_to_piece: id_to_piece,
        unk_token_id: unk_id,
    })
}

/// Loads a Hugging Face Marian `tokenizer.json`, stripping legacy no-op
/// `{"type": "Precompiled", "precompiled_charsmap": null}` normalizer entries
/// without disturbing Unigram vocabulary float precision.
fn load_marian_tokenizer(path: &Path) -> Result<Tokenizer, TranslateError> {
    if let Ok(tok) = tokenizers::from_json_file(path) {
        return Ok(tok);
    }

    let raw = std::fs::read_to_string(path)?;
    let patched = strip_null_precompiled_normalizer(&raw);
    let canonical = tokenizers::canonicalize_str(&patched)
        .map_err(|e| TranslateError::Tokenizer(e.to_string()))?;
    tokenizers::from_json(&canonical).map_err(|e| TranslateError::Tokenizer(e.to_string()))
}

fn strip_null_precompiled_normalizer(json: &str) -> String {
    let Some(key_pos) = json.find("\"normalizer\"") else {
        return json.to_string();
    };
    let rest = &json[key_pos..];
    let Some(brace_rel) = rest.find('{') else {
        return json.to_string();
    };
    let start = key_pos + brace_rel;
    let mut depth = 0usize;
    let mut end = None;
    for (i, ch) in json[start..].char_indices() {
        match ch {
            '{' => depth += 1,
            '}' => {
                depth = depth.saturating_sub(1);
                if depth == 0 {
                    end = Some(start + i + 1);
                    break;
                }
            }
            _ => {}
        }
    }
    if let Some(end_idx) = end {
        let block = &json[start..end_idx];
        if block.contains("\"Precompiled\"") && block.contains("\"precompiled_charsmap\": null") {
            let mut out = String::with_capacity(json.len());
            out.push_str(&json[..start]);
            out.push_str("null");
            out.push_str(&json[end_idx..]);
            return out;
        }
    }
    json.to_string()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn firefox_token_chunks_keep_every_source_id_and_add_terminal_eos() {
        let source: Vec<i64> = (1..=140).collect();
        let mut encoded = source.clone();
        encoded.push(2);
        let chunks = split_source_ids_with_eos(&encoded, 64, 2);
        assert!(chunks.iter().all(|chunk| chunk.len() <= 64));
        assert!(chunks.iter().all(|chunk| chunk.last() == Some(&2)));
        let recovered: Vec<i64> = chunks
            .iter()
            .flat_map(|chunk| chunk[..chunk.len() - 1].iter().copied())
            .collect();
        assert_eq!(recovered, source);
        assert_eq!(chunks.len(), 3);
    }

    #[test]
    fn branchless_argmax_skips_pad_and_length_grouping_isolates_long_paragraphs() {
        let logits = [0.2f32, 9.9, 5.5, 1.0];
        assert_eq!(greedy_argmax_excluding(&logits, 1, 0), 2);
        assert_eq!(greedy_argmax_excluding(&logits, 99, 0), 1);

        let items = vec![
            (0usize, vec![1i64; 4]),
            (1usize, vec![1i64; 40]),
            (2usize, vec![1i64; 6]),
            (3usize, vec![1i64; 5]),
            (4usize, vec![1i64; 45]),
        ];
        let groups = group_length_sorted_batches(&items, 8, 2.2);
        assert_eq!(groups.len(), 2);
        assert_eq!(groups[0].len(), 3);
        assert_eq!(groups[1].len(), 2);
    }

    #[test]
    fn strips_null_precompiled_normalizer_preserving_rest() {
        let input = r#"{"version":"1.0","normalizer": { "type": "Precompiled", "precompiled_charsmap": null },"vocab":[]}"#;
        let out = strip_null_precompiled_normalizer(input);
        assert!(out.contains("\"normalizer\": null"));
        assert!(out.contains("\"vocab\":[]"));
    }

    #[test]
    fn parses_byte_fallback_and_viterbi_unigram() {
        assert_eq!(parse_byte_piece("<0xC3>"), Some(0xC3));
        assert_eq!(parse_byte_piece("<0x00>"), Some(0x00));
        assert_eq!(parse_byte_piece("▁hello"), None);

        let mut pieces = HashMap::new();
        pieces.insert("▁hello".to_string(), (10i64, -2.0f32));
        pieces.insert("▁".to_string(), (11i64, -5.0f32));
        pieces.insert("h".to_string(), (12i64, -6.0f32));
        pieces.insert("ello".to_string(), (13i64, -6.0f32));
        pieces.insert("▁world".to_string(), (20i64, -2.5f32));
        let mut byte_ids = [1i64; 256];
        for (b, slot) in byte_ids.iter_mut().enumerate() {
            *slot = 7 + b as i64;
        }
        let spm = SpmUnigramTokenizer {
            pieces,
            byte_ids,
            has_byte_fallback: true,
            unk_id: 1,
            max_piece_bytes: 16,
        };
        assert_eq!(spm.encode("  hello   world ", 0), vec![10, 20, 0]);
        // Unseen '!' falls back to byte token 7 + 0x21 = 40 cleanly without `<unk>`.
        assert_eq!(spm.encode("hello!", 0), vec![10, 7 + i64::from(b'!'), 0]);
    }

    #[test]
    fn splits_long_gutenberg_paragraphs_cleanly_preserving_abbreviations() {
        let para = "To Mrs. Saville, England. How slowly the time passes here, encompassed as I am by frost and snow! \
            Yet a second step is taken towards my enterprise. I have hired a vessel and am occupied in collecting my sailors; \
            those whom I have already engaged appear to be men on whom I can depend and are certainly possessed of dauntless courage.";
        let chunks = split_text_for_nmt(para, 180);
        assert!(
            chunks.len() >= 2,
            "long paragraph must split into sentence chunks: {chunks:?}"
        );
        assert!(
            chunks[0].starts_with("To Mrs. Saville, England."),
            "Mrs. abbreviation must not split prematurely: {:?}",
            chunks[0]
        );
        assert!(chunks.iter().all(|c| c.len() <= 180));
    }

    #[test]
    fn postprocesses_cjk_spacing_and_preserves_arabic_and_latin() {
        assert_eq!(
            postprocess_decoded_text("これ は テスト です 。", "ja"),
            "これはテストです。"
        );
        assert_eq!(
            postprocess_decoded_text("在 Windows 11 上 运行 良好 。", "zh"),
            "在 Windows 11 上运行良好。"
        );
        assert_eq!(
            postprocess_decoded_text("مرحبا  بكم  في  العالم", "ar"),
            "مرحبا بكم في العالم"
        );
        assert_eq!(
            postprocess_decoded_text("한국어  번역  테스트", "ko"),
            "한국어 번역 테스트"
        );
    }

    #[test]
    fn spm_normalizer_rewrites_smart_quotes_dashes_and_ellipsis() {
        let mut pieces = HashMap::new();
        for (i, p) in ["▁don't", "▁...", "▁", "-", "▁wait"].iter().enumerate() {
            pieces.insert((*p).to_string(), (i as i64 + 1, -1.0));
        }
        let tok = SpmUnigramTokenizer {
            pieces,
            byte_ids: [0; 256],
            has_byte_fallback: false,
            unk_id: 0,
            max_piece_bytes: 16,
        };
        let ids = tok.encode("don\u{2019}t\u{200B} \u{2026}\u{2014}wait", 99);
        assert_eq!(ids.last(), Some(&99));
        assert!(ids.contains(&1), "smart apostrophe must map to ASCII piece: {ids:?}");
    }

    #[test]
    fn repetition_guard_breaks_multigram_loops_and_splitter_keeps_ellipsis_continuations() {
        assert!(has_trailing_ngram_repetition(&[10, 20, 10, 20, 10, 20]));
        assert!(has_trailing_ngram_repetition(&[5, 6, 7, 5, 6, 7, 5, 6, 7]));
        assert!(!has_trailing_ngram_repetition(&[10, 20, 30, 10, 20, 31]));

        let comic = "I... didn't mean to say that at all! Wait for Vol. 2 now.";
        let chunks = split_text_for_nmt(comic, 180);
        assert_eq!(chunks.len(), 1, "short comic sentence with ellipsis must stay intact: {chunks:?}");
        assert_eq!(chunks[0], comic);

        let long_comic = "I... didn't know you were still waiting outside in the pouring rain for Vol. 2 of the manga, honestly! \
            Please come inside before you catch a cold and tell me what happened on the way here.";
        let long_chunks = split_text_for_nmt(long_comic, 120);
        assert!(long_chunks.len() >= 2);
        assert!(
            long_chunks[0].starts_with("I... didn't know"),
            "mid-sentence ellipsis followed by lowercase must not split: {:?}",
            long_chunks[0]
        );
    }
}
