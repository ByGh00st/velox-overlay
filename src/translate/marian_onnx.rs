use std::borrow::Cow;
use std::collections::HashMap;
use std::path::Path;
use std::time::{Duration, Instant};

use ndarray::{Array1, Array2, Array4, ArrayD};
use ort::environment::Environment;
use ort::ep;
use ort::session::Session;
use ort::session::builder::GraphOptimizationLevel;
use ort::value::{DynValue, TensorRef};
use parking_lot::Mutex;
use serde::Deserialize;
use tokenizers::pipeline::{EncodeOptions, Tokenizer};

use crate::error::TranslateError;
use crate::translate::Translator;
use crate::translate::downloader::{ModelPaths, ensure_en_tr_model};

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

struct ActiveSessions {
    _env: Environment,
    encoder: Session,
    decoder_merged: Session,
    last_used: Instant,
}

/// Ultra-low-RAM offline MarianMT (`onnx-community/opus-mt-tc-big-en-tr`) translator:
/// - Single merged Q4 decoder + INT8 encoder (eliminates 454 MB duplicate weights).
/// - ONNX CPU memory arena disabled + intra-op thread spinning disabled (zero idle CPU/RAM bloat).
/// - Lazy-loaded with automatic idle eviction (`maybe_unload_if_idle`) + Windows Working Set trim,
///   shrinking resident process RAM to ~20-35 MB while reading cached translations or idle.
pub struct MarianOnnxTranslator {
    model_name: String,
    paths: ModelPaths,
    intra_threads: usize,
    tokenizer: Tokenizer,
    piece_to_model_id: HashMap<String, i64>,
    model_id_to_piece: Vec<String>,
    unk_token_id: i64,
    sessions: Mutex<Option<ActiveSessions>>,
    decoder_layers: usize,
    num_heads: usize,
    head_dim: usize,
    pad_token_id: i64,
    eos_token_id: i64,
    decoder_start_token_id: i64,
    max_decode_tokens: usize,
}

impl MarianOnnxTranslator {
    /// Verifies/downloads model files and loads only the tiny tokenizer/vocab (~6 MB RAM).
    /// Heavy ONNX sessions are loaded lazily on first cache-miss translation and automatically
    /// unloaded after `idle_unload_secs` so idle RAM stays minimal.
    pub fn load(
        model_dir: &Path,
        allow_download: bool,
        intra_threads: usize,
        max_decode_tokens: usize,
    ) -> Result<Self, TranslateError> {
        let paths = ensure_en_tr_model(model_dir, allow_download)?;

        let cfg_raw = std::fs::read_to_string(&paths.config)?;
        let cfg: ModelConfigJson = serde_json::from_str(&cfg_raw)
            .map_err(|e| TranslateError::Tokenizer(format!("invalid config.json: {e}")))?;

        let tokenizer = load_marian_tokenizer(&paths.tokenizer)?;
        let vocab_maps = load_vocab_maps(&paths.vocab)?;
        let head_dim = (cfg.d_model / cfg.decoder_attention_heads.max(1)).max(1);

        tracing::info!(
            dir = %model_dir.display(),
            threads = intra_threads,
            "EN->TR translator initialized (lazy merged-Q4 + arena-off low-RAM mode)"
        );

        Ok(Self {
            model_name: "opus-mt-tc-big-en-tr (ONNX INT8+Q4 Low-RAM)".to_string(),
            paths,
            intra_threads,
            tokenizer,
            piece_to_model_id: vocab_maps.piece_to_model_id,
            model_id_to_piece: vocab_maps.model_id_to_piece,
            unk_token_id: vocab_maps.unk_token_id,
            sessions: Mutex::new(None),
            decoder_layers: cfg.decoder_layers,
            num_heads: cfg.decoder_attention_heads,
            head_dim,
            pad_token_id: cfg.pad_token_id,
            eos_token_id: cfg.eos_token_id,
            decoder_start_token_id: cfg.decoder_start_token_id,
            max_decode_tokens,
        })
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

    pub fn is_loaded(&self) -> bool {
        self.sessions.lock().is_some()
    }

    fn build_low_ram_sessions(&self) -> Result<ActiveSessions, TranslateError> {
        let env = ort::init()
            .build()
            .map_err(|e| TranslateError::Ort(e.to_string()))?;

        let build_one = |file: &Path| -> Result<Session, TranslateError> {
            let cpu_ep = ep::CPU::default().with_arena_allocator(false).build();
            Session::builder(&env)
                .map_err(|e| TranslateError::Ort(e.to_string()))?
                .with_execution_providers([cpu_ep])
                .map_err(|e| TranslateError::Ort(e.to_string()))?
                .with_optimization_level(GraphOptimizationLevel::Level3)
                .map_err(|e| TranslateError::Ort(e.to_string()))?
                .with_memory_pattern(false)
                .map_err(|e| TranslateError::Ort(e.to_string()))?
                .with_intra_threads(self.intra_threads)
                .map_err(|e| TranslateError::Ort(e.to_string()))?
                .with_inter_threads(1)
                .map_err(|e| TranslateError::Ort(e.to_string()))?
                .with_config_entry("session.intra_op.allow_spinning", "0")
                .map_err(|e| TranslateError::Ort(e.to_string()))?
                .commit_from_file(file)
                .map_err(|e| TranslateError::Ort(e.to_string()))
        };

        tracing::debug!(threads = self.intra_threads, "loading compact ONNX encoder + merged Q4 decoder");
        let encoder = build_one(&self.paths.encoder)?;
        let decoder_merged = build_one(&self.paths.decoder_merged)?;

        Ok(ActiveSessions {
            _env: env,
            encoder,
            decoder_merged,
            last_used: Instant::now(),
        })
    }

    fn greedy_next_token(&self, logits: &[f32]) -> i64 {
        let mut best_id = self.eos_token_id;
        let mut best_val = f32::NEG_INFINITY;

        for (idx, &val) in logits.iter().enumerate() {
            let id = idx as i64;
            if id == self.pad_token_id {
                continue;
            }
            if val > best_val {
                best_val = val;
                best_id = id;
            }
        }
        best_id
    }

    fn translate_single_locked(
        &self,
        sessions: &mut ActiveSessions,
        text: &str,
    ) -> Result<String, TranslateError> {
        sessions.last_used = Instant::now();
        let trimmed = text.trim();
        if trimmed.is_empty() {
            return Ok(String::new());
        }

        let encodings = self
            .tokenizer
            .encode(trimmed, &EncodeOptions::default())
            .wait()
            .map_err(|e| TranslateError::Tokenizer(e.to_string()))?;

        let Some(encoding) = encodings.into_iter().next() else {
            return Ok(String::new());
        };
        let mut raw_tok_ids: Vec<u32> = encoding.ids().iter().map(|t| t.id()).collect();
        // Strip the trailing TemplateProcessing `</s>` ID (43741) BEFORE calling `decode_tokens`,
        // because in the alphabetically sorted Unigram table index 43741 collides with `"▁müzik"`.
        if raw_tok_ids.last().copied() == Some(self.eos_token_id as u32) {
            raw_tok_ids.pop();
        }
        let pieces = self.tokenizer.decode_tokens(&raw_tok_ids, false);
        let mut src_ids: Vec<i64> = pieces
            .iter()
            .map(|p| {
                self.piece_to_model_id
                    .get(p)
                    .copied()
                    .unwrap_or(self.unk_token_id)
            })
            .collect();
        if src_ids.is_empty() {
            return Ok(String::new());
        }
        if src_ids.len() > 255 {
            src_ids.truncate(255);
        }
        src_ids.push(self.eos_token_id);

        let src_len = src_ids.len();
        let attn_mask_vec = vec![1i64; src_len];
        let input_ids_arr = Array2::from_shape_vec((1, src_len), src_ids)
            .map_err(|e| TranslateError::InvalidShape(e.to_string()))?;
        let attn_mask_arr = Array2::from_shape_vec((1, src_len), attn_mask_vec)
            .map_err(|e| TranslateError::InvalidShape(e.to_string()))?;

        // -------------------------------------------------------------------
        // 1. Encoder forward pass -> `last_hidden_state` [1, src_len, 1024]
        // -------------------------------------------------------------------
        let enc_hidden_owned: ArrayD<f32> = {
            let enc_inputs = ort::inputs![
                "input_ids" => TensorRef::from_array_view(input_ids_arr.view())
                    .map_err(|e| TranslateError::Ort(e.to_string()))?,
                "attention_mask" => TensorRef::from_array_view(attn_mask_arr.view())
                    .map_err(|e| TranslateError::Ort(e.to_string()))?,
            ];
            let enc_outputs = sessions
                .encoder
                .run(enc_inputs)
                .map_err(|e| TranslateError::Ort(e.to_string()))?;
            let view = enc_outputs["last_hidden_state"]
                .try_extract_array::<f32>()
                .map_err(|e| TranslateError::Ort(e.to_string()))?;
            view.to_owned()
        };

        // -------------------------------------------------------------------
        // 2. Merged Decoder step 0 (`use_cache_branch = [false]`)
        //    Feeds empty [1, num_heads, 0, head_dim] past KV tensors and retrieves
        //    initial `present.{0..L}.{decoder,encoder}.{key,value}` KV cache.
        // -------------------------------------------------------------------
        let empty_kv = Array4::<f32>::zeros((1, self.num_heads, 0, self.head_dim));
        let use_cache_false = Array1::from_vec(vec![false]);
        let use_cache_true = Array1::from_vec(vec![true]);
        let step0_ids = Array2::from_shape_vec((1, 1), vec![self.decoder_start_token_id])
            .map_err(|e| TranslateError::InvalidShape(e.to_string()))?;

        let (mut next_token, mut dec_kv, enc_kv) = {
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
                TensorRef::from_array_view(enc_hidden_owned.view())
                    .map_err(|e| TranslateError::Ort(e.to_string()))?
                    .into(),
            ));
            feed.push((
                Cow::Borrowed("use_cache_branch"),
                TensorRef::from_array_view(use_cache_false.view())
                    .map_err(|e| TranslateError::Ort(e.to_string()))?
                    .into(),
            ));
            for layer in 0..self.decoder_layers {
                for kind in ["decoder.key", "decoder.value", "encoder.key", "encoder.value"] {
                    feed.push((
                        Cow::Owned(format!("past_key_values.{layer}.{kind}")),
                        TensorRef::from_array_view(empty_kv.view())
                            .map_err(|e| TranslateError::Ort(e.to_string()))?
                            .into(),
                    ));
                }
            }

            let mut dec_outputs = sessions
                .decoder_merged
                .run(feed)
                .map_err(|e| TranslateError::Ort(e.to_string()))?;

            let next_tok = {
                let logits_view = dec_outputs["logits"]
                    .try_extract_array::<f32>()
                    .map_err(|e| TranslateError::Ort(e.to_string()))?;
                let slice = logits_view
                    .as_slice()
                    .ok_or_else(|| TranslateError::InvalidShape("non-contiguous logits".into()))?;
                self.greedy_next_token(slice)
            };

            let mut dec_kv: Vec<(DynValue, DynValue)> = Vec::with_capacity(self.decoder_layers);
            let mut enc_kv: Vec<(DynValue, DynValue)> = Vec::with_capacity(self.decoder_layers);
            for layer in 0..self.decoder_layers {
                let dk = dec_outputs
                    .remove(format!("present.{layer}.decoder.key"))
                    .ok_or_else(|| {
                        TranslateError::Ort(format!("missing present.{layer}.decoder.key"))
                    })?;
                let dv = dec_outputs
                    .remove(format!("present.{layer}.decoder.value"))
                    .ok_or_else(|| {
                        TranslateError::Ort(format!("missing present.{layer}.decoder.value"))
                    })?;
                let ek = dec_outputs
                    .remove(format!("present.{layer}.encoder.key"))
                    .ok_or_else(|| {
                        TranslateError::Ort(format!("missing present.{layer}.encoder.key"))
                    })?;
                let ev = dec_outputs
                    .remove(format!("present.{layer}.encoder.value"))
                    .ok_or_else(|| {
                        TranslateError::Ort(format!("missing present.{layer}.encoder.value"))
                    })?;
                dec_kv.push((dk, dv));
                enc_kv.push((ek, ev));
            }
            (next_tok, dec_kv, enc_kv)
        };

        let mut generated: Vec<u32> = Vec::with_capacity(32);
        if next_token == self.eos_token_id {
            return Ok(String::new());
        }
        generated.push(next_token as u32);

        let max_steps = self
            .max_decode_tokens
            .min(src_len.saturating_mul(3).saturating_add(16));

        // -------------------------------------------------------------------
        // 3. Merged Decoder KV-Cached steps 1..max_steps (`use_cache_branch = [true]`)
        // -------------------------------------------------------------------
        for _step in 1..max_steps {
            let step_ids = Array2::from_shape_vec((1, 1), vec![next_token])
                .map_err(|e| TranslateError::InvalidShape(e.to_string()))?;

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
                TensorRef::from_array_view(enc_hidden_owned.view())
                    .map_err(|e| TranslateError::Ort(e.to_string()))?
                    .into(),
            ));
            feed.push((
                Cow::Borrowed("use_cache_branch"),
                TensorRef::from_array_view(use_cache_true.view())
                    .map_err(|e| TranslateError::Ort(e.to_string()))?
                    .into(),
            ));

            for layer in 0..self.decoder_layers {
                feed.push((
                    Cow::Owned(format!("past_key_values.{layer}.decoder.key")),
                    (&dec_kv[layer].0).into(),
                ));
                feed.push((
                    Cow::Owned(format!("past_key_values.{layer}.decoder.value")),
                    (&dec_kv[layer].1).into(),
                ));
                feed.push((
                    Cow::Owned(format!("past_key_values.{layer}.encoder.key")),
                    (&enc_kv[layer].0).into(),
                ));
                feed.push((
                    Cow::Owned(format!("past_key_values.{layer}.encoder.value")),
                    (&enc_kv[layer].1).into(),
                ));
            }

            let mut out = sessions
                .decoder_merged
                .run(feed)
                .map_err(|e| TranslateError::Ort(e.to_string()))?;

            let tok = {
                let logits_view = out["logits"]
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
            next_token = tok;

            if generated.len() >= 6 {
                let tail = &generated[generated.len() - 6..];
                if tail.iter().all(|&t| t == tail[0]) {
                    break;
                }
            }

            let mut next_dec_kv: Vec<(DynValue, DynValue)> =
                Vec::with_capacity(self.decoder_layers);
            for layer in 0..self.decoder_layers {
                let dk = out
                    .remove(format!("present.{layer}.decoder.key"))
                    .ok_or_else(|| {
                        TranslateError::Ort(format!("missing present.{layer}.decoder.key"))
                    })?;
                let dv = out
                    .remove(format!("present.{layer}.decoder.value"))
                    .ok_or_else(|| {
                        TranslateError::Ort(format!("missing present.{layer}.decoder.value"))
                    })?;
                next_dec_kv.push((dk, dv));
            }
            dec_kv = next_dec_kv;
        }

        sessions.last_used = Instant::now();
        Ok(self.decode_model_ids(&generated))
    }

    fn decode_model_ids(&self, ids: &[u32]) -> String {
        let mut out = String::with_capacity(ids.len() * 6);
        for &id in ids {
            let id_i64 = i64::from(id);
            if id_i64 == self.eos_token_id || id_i64 == self.pad_token_id {
                continue;
            }
            if let Some(piece) = self.model_id_to_piece.get(id as usize) {
                if piece == "<unk>" || piece == "</s>" || piece == "<pad>" {
                    continue;
                }
                for ch in piece.chars() {
                    if ch == '\u{2581}' {
                        out.push(' ');
                    } else {
                        out.push(ch);
                    }
                }
            }
        }
        out.trim().to_string()
    }
}

impl Translator for MarianOnnxTranslator {
    fn model_name(&self) -> &str {
        &self.model_name
    }

    fn translate_one(&self, text: &str) -> Result<String, TranslateError> {
        let mut guard = self.sessions.lock();
        if guard.is_none() {
            *guard = Some(self.build_low_ram_sessions()?);
        }
        let sessions = guard.as_mut().expect("session initialized");
        self.translate_single_locked(sessions, text)
    }

    fn translate_batch(&self, texts: &[String]) -> Result<Vec<String>, TranslateError> {
        let mut guard = self.sessions.lock();
        if guard.is_none() {
            *guard = Some(self.build_low_ram_sessions()?);
        }
        let sessions = guard.as_mut().expect("session initialized");
        let mut out = Vec::with_capacity(texts.len());
        for text in texts {
            out.push(self.translate_single_locked(sessions, text)?);
        }
        Ok(out)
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
    use windows::Win32::System::ProcessStatus::{
        K32GetProcessMemoryInfo, PROCESS_MEMORY_COUNTERS,
    };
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

/// Loads `vocab.json` (`piece -> true ONNX model ID`) and builds O(1) lookup tables.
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

    let unk_id = piece_to_id.get("<unk>").copied().unwrap_or(52508);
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
    fn strips_null_precompiled_normalizer_preserving_rest() {
        let input = r#"{"version":"1.0","normalizer": { "type": "Precompiled", "precompiled_charsmap": null },"vocab":[]}"#;
        let out = strip_null_precompiled_normalizer(input);
        assert!(out.contains("\"normalizer\": null"));
        assert!(out.contains("\"vocab\":[]"));
    }
}
