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
use tokenizers::pipeline::EncodeOptions;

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

pub(super) struct VocabMaps {
    pub(super) piece_to_model_id: HashMap<String, i64>,
    pub(super) model_id_to_piece: Vec<String>,
    pub(super) unk_token_id: i64,
}


mod text;
#[cfg(test)]
mod tests;

pub use self::text::split_text_for_nmt;
use self::text::{
    SourceTokenizer, SpmUnigramTokenizer, greedy_argmax_excluding, group_length_sorted_batches,
    has_trailing_ngram_repetition, load_marian_tokenizer, load_piece_to_id,
    load_target_vocab_compact, load_vocab_maps, parse_byte_piece, parse_yml_usize,
    postprocess_decoded_text, split_source_ids_with_eos, trim_trailing_ngram_repetition,
};
#[cfg(test)]
use self::text::strip_null_precompiled_normalizer;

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
    pub(super) model_id_to_piece: Vec<String>,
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

