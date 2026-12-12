use std::borrow::Cow;
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use ndarray::{Array1, Array2, Array3, Array4, ArrayD};
use ort::ep;
use ort::session::Session;
use ort::session::builder::GraphOptimizationLevel;
use ort::value::TensorRef;
use parking_lot::Mutex;

use crate::audio::mel::{N_FRAMES, N_MELS, WhisperMelExtractor};
use crate::error::AppError;
use crate::translate::downloader::download_verified_atomic;
use crate::translate::marian_onnx::trim_process_working_set;

const HF_WHISPER_BASE: &str = "https://huggingface.co/onnx-community/whisper-tiny-ONNX/resolve/main";

/// Pinned SHA-256 digests verified directly from `onnx-community/whisper-tiny-ONNX`.
const SHA256_WHISPER_ENCODER_INT8: &str =
    "0dcf2b297fcf0b744b36ba44cca118d0b2954d827050625236abf5744b738452";
const SHA256_WHISPER_DECODER_Q4: &str =
    "d2c93cac4c44276d3c346b740d965af93150e27728f37834fd0f597407a247f6";

const DECODER_LAYERS: usize = 4;
const NUM_HEADS: usize = 6;
const HEAD_DIM: usize = 64;
const START_OF_TRANSCRIPT: i64 = 50258;
const TRANSCRIBE_TOKEN: i64 = 50359;
const NO_TIMESTAMPS_TOKEN: i64 = 50363;
const EOS_TOKEN: i64 = 50257;

#[derive(Debug, Clone)]
pub struct WhisperModelPaths {
    pub encoder_onnx: PathBuf,
    pub decoder_merged_onnx: PathBuf,
    pub vocab_json: PathBuf,
}

impl WhisperModelPaths {
    pub fn from_dir(root_dir: &Path) -> Self {
        let dir = root_dir.join("whisper-tiny");
        Self {
            encoder_onnx: dir.join("encoder_model_int8.onnx"),
            decoder_merged_onnx: dir.join("decoder_model_merged_q4.onnx"),
            vocab_json: dir.join("vocab.json"),
        }
    }

    pub fn is_ready(&self) -> bool {
        file_ok(&self.encoder_onnx, 4_000_000)
            && file_ok(&self.decoder_merged_onnx, 20_000_000)
            && file_ok(&self.vocab_json, 100_000)
    }
}

fn file_ok(p: &Path, min_bytes: u64) -> bool {
    std::fs::metadata(p).is_ok_and(|m| m.is_file() && m.len() >= min_bytes)
}

/// Ensures `onnx-community/whisper-tiny-ONNX` (multilingual INT8 encoder + merged Q4 decoder +
/// `vocab.json`, ~98 MB total) is present and SHA-256 verified before atomic rename.
pub fn ensure_whisper_model(
    root_dir: &Path,
    allow_download: bool,
) -> Result<WhisperModelPaths, AppError> {
    let paths = WhisperModelPaths::from_dir(root_dir);
    if paths.is_ready() {
        return Ok(paths);
    }
    if !allow_download {
        return Err(AppError::Config(
            "Whisper ses modeli henüz indirilmedi. Ayarlardan 'Whisper Ses Modelini İndir' butonuna tıklayın.".into(),
        ));
    }

    let target_dir = root_dir.join("whisper-tiny");
    std::fs::create_dir_all(&target_dir)
        .map_err(|e| AppError::Config(format!("failed to create whisper dir: {e}")))?;

    let specs: [(&str, &Path, u64, Option<&str>); 3] = [
        (
            "onnx/encoder_model_int8.onnx",
            &paths.encoder_onnx,
            4_000_000,
            Some(SHA256_WHISPER_ENCODER_INT8),
        ),
        (
            "onnx/decoder_model_merged_q4.onnx",
            &paths.decoder_merged_onnx,
            20_000_000,
            Some(SHA256_WHISPER_DECODER_Q4),
        ),
        ("vocab.json", &paths.vocab_json, 100_000, None),
    ];

    for (rel, dst, min_bytes, pinned_sha256) in specs {
        if file_ok(dst, min_bytes) {
            continue;
        }
        let url = format!("{HF_WHISPER_BASE}/{rel}");
        tracing::info!(file = rel, "downloading Whisper-Tiny ONNX audio model");
        download_verified_atomic(&url, dst, min_bytes, pinned_sha256)
            .map_err(|e| AppError::Config(format!("Whisper download failed ({rel}): {e}")))?;
    }

    Ok(paths)
}

struct ActiveWhisperSessions {
    encoder: Session,
    decoder_merged: Session,
    last_used: Instant,
}

/// Local 100% offline multilingual Whisper-Tiny ONNX speech-to-text engine with lazy loading,
/// disabled CPU arena, and automatic idle working-set eviction.
pub struct WhisperOnnxRecognizer {
    paths: WhisperModelPaths,
    intra_threads: usize,
    mel: WhisperMelExtractor,
    id_to_piece: HashMap<i64, String>,
    byte_decoder: HashMap<char, u8>,
    sessions: Mutex<Option<ActiveWhisperSessions>>,
}

impl WhisperOnnxRecognizer {
    pub fn load(
        root_dir: &Path,
        allow_download: bool,
        intra_threads: usize,
    ) -> Result<Self, AppError> {
        let paths = ensure_whisper_model(root_dir, allow_download)?;
        let raw_vocab = std::fs::read_to_string(&paths.vocab_json)
            .map_err(|e| AppError::Config(format!("failed to read Whisper vocab.json: {e}")))?;
        let token_to_id: HashMap<String, i64> = serde_json::from_str(&raw_vocab)
            .map_err(|e| AppError::Config(format!("invalid Whisper vocab.json: {e}")))?;
        let mut id_to_piece = HashMap::with_capacity(token_to_id.len());
        for (piece, id) in token_to_id {
            id_to_piece.insert(id, piece);
        }

        Ok(Self {
            paths,
            intra_threads: intra_threads.clamp(1, 4),
            mel: WhisperMelExtractor::new(),
            id_to_piece,
            byte_decoder: build_gpt2_byte_decoder(),
            sessions: Mutex::new(None),
        })
    }

    /// Unloads ONNX sessions when no speech has been transcribed for `idle_limit`.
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
            tracing::info!("unloaded idle Whisper ONNX audio sessions");
            return true;
        }
        false
    }

    /// Runs Whisper's initial decoder step without a language hint. Its next token is the
    /// model-selected language token, which is then used in the transcription prompt.
    fn detect_language_token(
        sessions: &mut ActiveWhisperSessions,
        enc_hidden: &ArrayD<f32>,
    ) -> Result<i64, AppError> {
        let prompt_ids = Array2::from_shape_vec((1, 1), vec![START_OF_TRANSCRIPT])
            .map_err(|e| AppError::Config(e.to_string()))?;
        let empty_kv = Array4::<f32>::zeros((1, NUM_HEADS, 0, HEAD_DIM));
        let use_cache_false = Array1::from_vec(vec![false]);
        let mut feed: Vec<(Cow<'_, str>, ort::session::SessionInputValue<'_>)> =
            Vec::with_capacity(3 + DECODER_LAYERS * 4);
        feed.push((
            Cow::Borrowed("input_ids"),
            TensorRef::from_array_view(prompt_ids.view())
                .map_err(|e| AppError::Config(e.to_string()))?
                .into(),
        ));
        feed.push((
            Cow::Borrowed("encoder_hidden_states"),
            TensorRef::from_array_view(enc_hidden.view())
                .map_err(|e| AppError::Config(e.to_string()))?
                .into(),
        ));
        feed.push((
            Cow::Borrowed("use_cache_branch"),
            TensorRef::from_array_view(use_cache_false.view())
                .map_err(|e| AppError::Config(e.to_string()))?
                .into(),
        ));
        for layer in 0..DECODER_LAYERS {
            for kind in ["decoder.key", "decoder.value", "encoder.key", "encoder.value"] {
                feed.push((
                    Cow::Owned(format!("past_key_values.{layer}.{kind}")),
                    TensorRef::from_array_view(empty_kv.view())
                        .map_err(|e| AppError::Config(e.to_string()))?
                        .into(),
                ));
            }
        }

        let out = sessions
            .decoder_merged
            .run(feed)
            .map_err(|e| AppError::Config(format!("Whisper language detection failed: {e}")))?;
        let logits = out["logits"]
            .try_extract_array::<f32>()
            .map_err(|e| AppError::Config(e.to_string()))?;
        argmax_last_token(&logits)
    }

    /// Transcribes a 16 kHz mono f32 speech utterance into clean text in `source_lang`.
    pub fn transcribe_16k(&self, pcm_16k: &[f32], source_lang: &str) -> Result<String, AppError> {
        if pcm_16k.len() < 4_000 {
            return Ok(String::new());
        }

        let mel_flat = self.mel.extract(pcm_16k);
        let mel_arr = Array3::from_shape_vec((1, N_MELS, N_FRAMES), mel_flat)
            .map_err(|e| AppError::Config(format!("invalid mel shape: {e}")))?;

        let mut guard = self.sessions.lock();
        if guard.is_none() {
            *guard = Some(self.build_sessions()?);
        }
        let sessions = guard.as_mut().expect("whisper sessions initialized");
        sessions.last_used = Instant::now();

        // 1. Encoder pass: `[1, 80, 3000]` -> `last_hidden_state` `[1, 1500, 384]`.
        let enc_hidden: ArrayD<f32> = {
            let enc_inputs = ort::inputs![
                "input_features" => TensorRef::from_array_view(mel_arr.view())
                    .map_err(|e| AppError::Config(e.to_string()))?,
            ];
            let enc_out = sessions
                .encoder
                .run(enc_inputs)
                .map_err(|e| AppError::Config(format!("Whisper encoder error: {e}")))?;
            enc_out["last_hidden_state"]
                .try_extract_array::<f32>()
                .map_err(|e| AppError::Config(format!("Whisper hidden extract: {e}")))?
                .to_owned()
        };

        // 2. Decoder prompt: `[<|startoftranscript|>, <|lang|>, <|transcribe|>, <|notimestamps|>]`.
        let lang_tok = if source_lang.eq_ignore_ascii_case("auto") {
            Self::detect_language_token(sessions, &enc_hidden)?
        } else {
            whisper_lang_token_id(source_lang)
        };
        let prompt_ids = Array2::from_shape_vec(
            (1, 4),
            vec![
                START_OF_TRANSCRIPT,
                lang_tok,
                TRANSCRIBE_TOKEN,
                NO_TIMESTAMPS_TOKEN,
            ],
        )
        .map_err(|e| AppError::Config(e.to_string()))?;

        let empty_kv = Array4::<f32>::zeros((1, NUM_HEADS, 0, HEAD_DIM));
        let use_cache_false = Array1::from_vec(vec![false]);
        let use_cache_true = Array1::from_vec(vec![true]);

        // Step 0 (`use_cache_branch = false`): compute initial decoder + cross-attention KV cache.
        let (mut next_token, mut dec_kv, enc_kv) = {
            let mut feed: Vec<(Cow<'_, str>, ort::session::SessionInputValue<'_>)> =
                Vec::with_capacity(3 + DECODER_LAYERS * 4);
            feed.push((
                Cow::Borrowed("input_ids"),
                TensorRef::from_array_view(prompt_ids.view())
                    .map_err(|e| AppError::Config(e.to_string()))?
                    .into(),
            ));
            feed.push((
                Cow::Borrowed("encoder_hidden_states"),
                TensorRef::from_array_view(enc_hidden.view())
                    .map_err(|e| AppError::Config(e.to_string()))?
                    .into(),
            ));
            feed.push((
                Cow::Borrowed("use_cache_branch"),
                TensorRef::from_array_view(use_cache_false.view())
                    .map_err(|e| AppError::Config(e.to_string()))?
                    .into(),
            ));
            for layer in 0..DECODER_LAYERS {
                for kind in ["decoder.key", "decoder.value", "encoder.key", "encoder.value"] {
                    feed.push((
                        Cow::Owned(format!("past_key_values.{layer}.{kind}")),
                        TensorRef::from_array_view(empty_kv.view())
                            .map_err(|e| AppError::Config(e.to_string()))?
                            .into(),
                    ));
                }
            }

            let out = sessions
                .decoder_merged
                .run(feed)
                .map_err(|e| AppError::Config(format!("Whisper decoder step0 error: {e}")))?;
            let logits = out["logits"]
                .try_extract_array::<f32>()
                .map_err(|e| AppError::Config(e.to_string()))?;
            let tok = argmax_last_token(&logits)?;

            let mut dkv = Vec::with_capacity(DECODER_LAYERS * 2);
            let mut ekv = Vec::with_capacity(DECODER_LAYERS * 2);
            for layer in 0..DECODER_LAYERS {
                dkv.push(
                    out[format!("present.{layer}.decoder.key").as_str()]
                        .try_extract_array::<f32>()
                        .map_err(|e| AppError::Config(e.to_string()))?
                        .to_owned(),
                );
                dkv.push(
                    out[format!("present.{layer}.decoder.value").as_str()]
                        .try_extract_array::<f32>()
                        .map_err(|e| AppError::Config(e.to_string()))?
                        .to_owned(),
                );
                ekv.push(
                    out[format!("present.{layer}.encoder.key").as_str()]
                        .try_extract_array::<f32>()
                        .map_err(|e| AppError::Config(e.to_string()))?
                        .to_owned(),
                );
                ekv.push(
                    out[format!("present.{layer}.encoder.value").as_str()]
                        .try_extract_array::<f32>()
                        .map_err(|e| AppError::Config(e.to_string()))?
                        .to_owned(),
                );
            }
            (tok, dkv, ekv)
        };

        // Steps 1..64 (`use_cache_branch = true`): fast autoregressive greedy decoding.
        let mut generated = Vec::with_capacity(64);
        let mut repeat_run = 0usize;
        for _ in 0..64 {
            if next_token == EOS_TOKEN || next_token < 0 {
                break;
            }
            if generated.last().copied() == Some(next_token) {
                repeat_run += 1;
                if repeat_run >= 4 {
                    break;
                }
            } else {
                repeat_run = 0;
            }
            generated.push(next_token);

            let step_id = Array2::from_shape_vec((1, 1), vec![next_token])
                .map_err(|e| AppError::Config(e.to_string()))?;
            let mut feed: Vec<(Cow<'_, str>, ort::session::SessionInputValue<'_>)> =
                Vec::with_capacity(3 + DECODER_LAYERS * 4);
            feed.push((
                Cow::Borrowed("input_ids"),
                TensorRef::from_array_view(step_id.view())
                    .map_err(|e| AppError::Config(e.to_string()))?
                    .into(),
            ));
            feed.push((
                Cow::Borrowed("encoder_hidden_states"),
                TensorRef::from_array_view(enc_hidden.view())
                    .map_err(|e| AppError::Config(e.to_string()))?
                    .into(),
            ));
            feed.push((
                Cow::Borrowed("use_cache_branch"),
                TensorRef::from_array_view(use_cache_true.view())
                    .map_err(|e| AppError::Config(e.to_string()))?
                    .into(),
            ));
            for layer in 0..DECODER_LAYERS {
                feed.push((
                    Cow::Owned(format!("past_key_values.{layer}.decoder.key")),
                    TensorRef::from_array_view(dec_kv[layer * 2].view())
                        .map_err(|e| AppError::Config(e.to_string()))?
                        .into(),
                ));
                feed.push((
                    Cow::Owned(format!("past_key_values.{layer}.decoder.value")),
                    TensorRef::from_array_view(dec_kv[layer * 2 + 1].view())
                        .map_err(|e| AppError::Config(e.to_string()))?
                        .into(),
                ));
                feed.push((
                    Cow::Owned(format!("past_key_values.{layer}.encoder.key")),
                    TensorRef::from_array_view(enc_kv[layer * 2].view())
                        .map_err(|e| AppError::Config(e.to_string()))?
                        .into(),
                ));
                feed.push((
                    Cow::Owned(format!("past_key_values.{layer}.encoder.value")),
                    TensorRef::from_array_view(enc_kv[layer * 2 + 1].view())
                        .map_err(|e| AppError::Config(e.to_string()))?
                        .into(),
                ));
            }

            let out = sessions
                .decoder_merged
                .run(feed)
                .map_err(|e| AppError::Config(format!("Whisper decoder step error: {e}")))?;
            let logits = out["logits"]
                .try_extract_array::<f32>()
                .map_err(|e| AppError::Config(e.to_string()))?;
            next_token = argmax_last_token(&logits)?;

            let mut next_dkv = Vec::with_capacity(DECODER_LAYERS * 2);
            for layer in 0..DECODER_LAYERS {
                next_dkv.push(
                    out[format!("present.{layer}.decoder.key").as_str()]
                        .try_extract_array::<f32>()
                        .map_err(|e| AppError::Config(e.to_string()))?
                        .to_owned(),
                );
                next_dkv.push(
                    out[format!("present.{layer}.decoder.value").as_str()]
                        .try_extract_array::<f32>()
                        .map_err(|e| AppError::Config(e.to_string()))?
                        .to_owned(),
                );
            }
            dec_kv = next_dkv;
        }

        let text = self.decode_tokens(&generated);
        if is_whisper_hallucination(&text) {
            return Ok(String::new());
        }
        Ok(text)
    }

    fn build_sessions(&self) -> Result<ActiveWhisperSessions, AppError> {
        let env = ort::init()
            .build()
            .map_err(|e| AppError::Config(e.to_string()))?;

        let build_one = |file: &Path| -> Result<Session, AppError> {
            let cpu_ep = ep::CPU::default().with_arena_allocator(false).build();
            Session::builder(&env)
                .map_err(|e| AppError::Config(e.to_string()))?
                .with_execution_providers([cpu_ep])
                .map_err(|e| AppError::Config(e.to_string()))?
                .with_optimization_level(GraphOptimizationLevel::Level3)
                .map_err(|e| AppError::Config(e.to_string()))?
                .with_memory_pattern(false)
                .map_err(|e| AppError::Config(e.to_string()))?
                .with_intra_threads(self.intra_threads)
                .map_err(|e| AppError::Config(e.to_string()))?
                .with_inter_threads(1)
                .map_err(|e| AppError::Config(e.to_string()))?
                .with_config_entry("session.intra_op.allow_spinning", "0")
                .map_err(|e| AppError::Config(e.to_string()))?
                .commit_from_file(file)
                .map_err(|e| AppError::Config(format!("failed to load {}: {e}", file.display())))
        };

        Ok(ActiveWhisperSessions {
            encoder: build_one(&self.paths.encoder_onnx)?,
            decoder_merged: build_one(&self.paths.decoder_merged_onnx)?,
            last_used: Instant::now(),
        })
    }

    fn decode_tokens(&self, ids: &[i64]) -> String {
        let mut bytes: Vec<u8> = Vec::with_capacity(ids.len() * 4);
        for &id in ids {
            // Skip Whisper special control/timestamp tokens (`>= 50257`).
            if id >= EOS_TOKEN {
                continue;
            }
            if let Some(piece) = self.id_to_piece.get(&id) {
                for ch in piece.chars() {
                    if let Some(&b) = self.byte_decoder.get(&ch) {
                        bytes.push(b);
                    }
                }
            }
        }
        String::from_utf8_lossy(&bytes).trim().to_string()
    }
}

/// Maps Velox source language codes to verified Whisper language token IDs.
pub fn whisper_lang_token_id(source_lang: &str) -> i64 {
    match source_lang.to_ascii_lowercase().as_str() {
        "en" | "auto" => 50259,
        "zh-cn" | "zh-tw" => 50260,
        "de" => 50261,
        "es" => 50262,
        "ru" => 50263,
        "ko" => 50264,
        "fr" => 50265,
        "ja" => 50266,
        "pt" => 50267,
        "tr" => 50268,
        "pl" => 50269,
        "nl" => 50271,
        "ar" => 50272,
        "sv" => 50273,
        "it" => 50274,
        "hi" => 50276,
        "uk" => 50280,
        "el" => 50281,
        _ => 50259,
    }
}

/// Filters common Whisper silence/music hallucinations (`"[BLANK_AUDIO]"`, `"Thank you."` noise).
fn is_whisper_hallucination(text: &str) -> bool {
    let trimmed = text.trim();
    if trimmed.is_empty() || trimmed.len() <= 1 {
        return true;
    }
    let lower = trimmed.to_ascii_lowercase();
    matches!(
        lower.as_str(),
        "[blank_audio]" | "(music)" | "[music]" | "you" | "..." | "♪" | "♪♪"
    )
}

fn argmax_last_token(logits: &ndarray::ArrayViewD<'_, f32>) -> Result<i64, AppError> {
    let shape = logits.shape();
    if shape.len() != 3 || shape[1] == 0 || shape[2] == 0 {
        return Err(AppError::Config(format!("unexpected logits shape: {shape:?}")));
    }
    let seq_idx = shape[1] - 1;
    let vocab_size = shape[2];
    let mut best_id = 0usize;
    let mut best_val = f32::NEG_INFINITY;
    for v in 0..vocab_size {
        let val = logits[[0, seq_idx, v]];
        if val > best_val {
            best_val = val;
            best_id = v;
        }
    }
    Ok(best_id as i64)
}

/// Reverses GPT-2 / Whisper's `bytes_to_unicode()` bijection for exact UTF-8 BPE decoding.
fn build_gpt2_byte_decoder() -> HashMap<char, u8> {
    let mut bs: Vec<u8> = Vec::with_capacity(256);
    bs.extend(b'!'..=b'~');
    bs.extend(0xA1u8..=0xACu8);
    bs.extend(0xAEu8..=0xFFu8);

    let mut cs: Vec<u32> = bs.iter().map(|&b| u32::from(b)).collect();
    let mut n = 0u32;
    for b in 0u8..=255u8 {
        if !bs.contains(&b) {
            bs.push(b);
            cs.push(256 + n);
            n += 1;
        }
    }

    let mut decoder = HashMap::with_capacity(256);
    for (b, c) in bs.into_iter().zip(cs) {
        if let Some(ch) = char::from_u32(c) {
            decoder.insert(ch, b);
        }
    }
    decoder
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn maps_whisper_language_tokens_and_decodes_gpt2_bpe_bytes() {
        assert_eq!(whisper_lang_token_id("en"), 50259);
        assert_eq!(whisper_lang_token_id("ja"), 50266);
        assert_eq!(whisper_lang_token_id("de"), 50261);
        assert_eq!(whisper_lang_token_id("tr"), 50268);

        let dec = build_gpt2_byte_decoder();
        // GPT-2 represents ASCII space (0x20) as 'Ġ' (U+0120).
        assert_eq!(dec.get(&'Ġ'), Some(&b' '));
        assert_eq!(dec.get(&'A'), Some(&b'A'));
        assert!(is_whisper_hallucination("[BLANK_AUDIO]"));
        assert!(!is_whisper_hallucination("Let's move to the north gate."));
    }
}
