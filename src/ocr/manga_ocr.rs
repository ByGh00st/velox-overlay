use std::fs::{self, File};
use std::io::{self, Write};
use std::path::{Path, PathBuf};

use ndarray::{Array2, Array4, ArrayD};
use ort::environment::Environment;
use ort::ep;
use ort::session::Session;
use ort::session::builder::GraphOptimizationLevel;
use ort::value::TensorRef;
use parking_lot::Mutex;

use crate::error::OcrError;
use crate::ocr::OcrBackend;
use crate::ocr::onnx_ocr::{extract_dbnet_boxes, preprocess_det_bgra};
use crate::types::{OcrLine, RectF};

const HF_MANGA_OCR_ONNX: &str =
    "https://huggingface.co/onnx-community/manga-ocr-base-ONNX/resolve/main";
const HF_MANGA_OCR_VOCAB: &str =
    "https://huggingface.co/kha-white/manga-ocr-base/resolve/main/vocab.txt";
const HF_PPOCR_DET_V5: &str =
    "https://huggingface.co/monkt/paddleocr-onnx/resolve/main/detection/v5/det.onnx";
const CHROME_USER_AGENT: &str =
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36";

const MANGA_CLS_ID: i64 = 2;
const MANGA_SEP_ID: i64 = 3;
const MANGA_PAD_ID: i64 = 0;

#[derive(Debug, Clone)]
pub struct MangaOcrPaths {
    pub det_onnx: PathBuf,
    pub encoder_onnx: PathBuf,
    pub decoder_onnx: PathBuf,
    pub vocab_txt: PathBuf,
}

impl MangaOcrPaths {
    pub fn from_dir(ocr_root: &Path) -> Self {
        let manga_dir = ocr_root.join("manga-ocr");
        Self {
            det_onnx: ocr_root.join("det_v5.onnx"),
            encoder_onnx: manga_dir.join("encoder_model_quantized.onnx"),
            decoder_onnx: manga_dir.join("decoder_model_quantized.onnx"),
            vocab_txt: manga_dir.join("vocab.txt"),
        }
    }

    pub fn is_ready(&self) -> bool {
        fs::metadata(&self.det_onnx)
            .map(|m| m.is_file() && m.len() > 500_000)
            .unwrap_or(false)
            && fs::metadata(&self.encoder_onnx)
                .map(|m| m.is_file() && m.len() > 1_000_000)
                .unwrap_or(false)
            && fs::metadata(&self.decoder_onnx)
                .map(|m| m.is_file() && m.len() > 1_000_000)
                .unwrap_or(false)
            && fs::metadata(&self.vocab_txt)
                .map(|m| m.is_file() && m.len() > 10_000)
                .unwrap_or(false)
    }
}

/// Atomically downloads quantized MangaOCR (82.9 MB ViT encoder + 28.3 MB 2-layer Japanese BERT
/// decoder + 6,144-char `vocab.txt`) plus shared PP-OCRv5 DBNet detector.
pub fn ensure_manga_ocr_model(
    ocr_root: &Path,
    allow_download: bool,
) -> Result<MangaOcrPaths, OcrError> {
    let paths = MangaOcrPaths::from_dir(ocr_root);
    fs::create_dir_all(ocr_root.join("manga-ocr")).map_err(|_| OcrError::NoRecognizerAvailable)?;

    let assets: &[(&str, &Path, u64)] = &[
        (HF_PPOCR_DET_V5, &paths.det_onnx, 500_000),
        (
            &format!("{HF_MANGA_OCR_ONNX}/onnx/encoder_model_quantized.onnx"),
            &paths.encoder_onnx,
            1_000_000,
        ),
        (
            &format!("{HF_MANGA_OCR_ONNX}/onnx/decoder_model_quantized.onnx"),
            &paths.decoder_onnx,
            1_000_000,
        ),
        (HF_MANGA_OCR_VOCAB, &paths.vocab_txt, 10_000),
    ];

    for &(url, dest, min_bytes) in assets {
        let valid = fs::metadata(dest)
            .map(|m| m.is_file() && m.len() >= min_bytes)
            .unwrap_or(false);
        if valid {
            continue;
        }
        if !allow_download {
            return Err(OcrError::NoRecognizerAvailable);
        }
        tracing::info!(file = %dest.display(), "downloading dedicated MangaOCR furigana ONNX asset");
        download_atomic(url, dest, min_bytes)?;
    }

    Ok(paths)
}

fn download_atomic(url: &str, dest: &Path, min_bytes: u64) -> Result<(), OcrError> {
    let part = dest.with_extension("part");
    let cfg = ureq::Agent::config_builder()
        .timeout_global(Some(std::time::Duration::from_secs(240)))
        .user_agent(CHROME_USER_AGENT)
        .build();
    let agent: ureq::Agent = cfg.into();

    let resp = agent
        .get(url)
        .call()
        .map_err(|_| OcrError::NoRecognizerAvailable)?;
    let mut reader = resp.into_body().into_reader();
    let mut file = File::create(&part).map_err(|_| OcrError::NoRecognizerAvailable)?;
    let written = io::copy(&mut reader, &mut file).map_err(|_| OcrError::NoRecognizerAvailable)?;
    let _ = file.flush();
    drop(file);

    if written < min_bytes {
        let _ = fs::remove_file(&part);
        return Err(OcrError::NoRecognizerAvailable);
    }
    if dest.exists() {
        let _ = fs::remove_file(dest);
    }
    fs::rename(&part, dest).map_err(|_| OcrError::NoRecognizerAvailable)?;
    Ok(())
}

struct MangaSessions {
    _env: Environment,
    det: Session,
    encoder: Session,
    decoder: Session,
}

/// Dedicated Japanese MangaOCR furigana ONNX backend (`kha-white/manga-ocr-base` ViT + 2-layer
/// Japanese BERT decoder) paired with PP-OCRv5 DBNet text-region detection.
///
/// Built specifically for raw Japanese vertical/horizontal manga speech bubbles, dense furigana
/// ruby characters, brush fonts, and screentone backgrounds.
pub struct MangaOcrBackend {
    vocab: Vec<String>,
    sessions: Mutex<MangaSessions>,
}

impl MangaOcrBackend {
    pub fn load(
        ocr_root: &Path,
        allow_download: bool,
        intra_threads: usize,
    ) -> Result<Self, OcrError> {
        let paths = ensure_manga_ocr_model(ocr_root, allow_download)?;
        let vocab_raw =
            fs::read_to_string(&paths.vocab_txt).map_err(|_| OcrError::NoRecognizerAvailable)?;
        let vocab: Vec<String> = vocab_raw.lines().map(str::to_string).collect();
        if vocab.len() < 1000 {
            return Err(OcrError::NoRecognizerAvailable);
        }

        let env = ort::init()
            .build()
            .map_err(|_| OcrError::NoRecognizerAvailable)?;

        let build = |file: &Path| -> Result<Session, OcrError> {
            let cpu_ep = ep::CPU::default().with_arena_allocator(false).build();
            Session::builder(&env)
                .map_err(|_| OcrError::NoRecognizerAvailable)?
                .with_execution_providers([cpu_ep])
                .map_err(|_| OcrError::NoRecognizerAvailable)?
                .with_optimization_level(GraphOptimizationLevel::Level3)
                .map_err(|_| OcrError::NoRecognizerAvailable)?
                .with_memory_pattern(false)
                .map_err(|_| OcrError::NoRecognizerAvailable)?
                .with_intra_threads(intra_threads.clamp(1, 4))
                .map_err(|_| OcrError::NoRecognizerAvailable)?
                .with_inter_threads(1)
                .map_err(|_| OcrError::NoRecognizerAvailable)?
                .with_config_entry("session.intra_op.allow_spinning", "0")
                .map_err(|_| OcrError::NoRecognizerAvailable)?
                .commit_from_file(file)
                .map_err(|_| OcrError::NoRecognizerAvailable)
        };

        let det = build(&paths.det_onnx)?;
        let encoder = build(&paths.encoder_onnx)?;
        let decoder = build(&paths.decoder_onnx)?;

        Ok(Self {
            vocab,
            sessions: Mutex::new(MangaSessions {
                _env: env,
                det,
                encoder,
                decoder,
            }),
        })
    }

    fn recognize_crop_locked(
        &self,
        sessions: &mut MangaSessions,
        width: u32,
        height: u32,
        bgra: &[u8],
        rect: RectF,
    ) -> Option<String> {
        let pixel_values = preprocess_manga_vit_crop(width, height, bgra, rect);
        let enc_in_name = sessions
            .encoder
            .inputs()
            .first()
            .map(|i| i.name().to_string())
            .unwrap_or_else(|| "pixel_values".to_string());

        let enc_hidden: ArrayD<f32> = {
            let tensor = TensorRef::from_array_view(pixel_values.view()).ok()?;
            let outputs = sessions
                .encoder
                .run(ort::inputs![enc_in_name.as_str() => tensor])
                .ok()?;
            let first = outputs.values().next()?;
            first.try_extract_array::<f32>().ok()?.to_owned()
        };

        // 2-layer BERT decoder greedy autoregressive loop (`CLS=2` .. `SEP=3`, max 96 tokens).
        let mut token_ids: Vec<i64> = Vec::with_capacity(48);
        token_ids.push(MANGA_CLS_ID);

        for _step in 0..96 {
            let seq_len = token_ids.len();
            let ids_arr = Array2::from_shape_vec((1, seq_len), token_ids.clone()).ok()?;
            let id_ref = TensorRef::from_array_view(ids_arr.view()).ok()?;
            let hid_ref = TensorRef::from_array_view(enc_hidden.view()).ok()?;

            let outputs = sessions
                .decoder
                .run(ort::inputs![
                    "input_ids" => id_ref,
                    "encoder_hidden_states" => hid_ref,
                ])
                .ok()?;

            let logits_view = outputs["logits"].try_extract_array::<f32>().ok()?;
            let shape = logits_view.shape();
            if shape.len() != 3 {
                break;
            }
            let vocab_dim = shape[2];
            let slice = logits_view.as_slice()?;
            let last_offset = (seq_len - 1) * vocab_dim;
            let row = &slice[last_offset..last_offset + vocab_dim];

            let mut best_id = MANGA_SEP_ID;
            let mut best_val = f32::NEG_INFINITY;
            for (i, &v) in row.iter().enumerate() {
                let id = i as i64;
                if id == MANGA_PAD_ID || id == MANGA_CLS_ID {
                    continue;
                }
                if v > best_val {
                    best_val = v;
                    best_id = id;
                }
            }

            if best_id == MANGA_SEP_ID {
                break;
            }
            token_ids.push(best_id);

            // Guard against degenerate character loops on blank/non-text artwork crops.
            if token_ids.len() >= 7 {
                let tail = &token_ids[token_ids.len() - 6..];
                if tail.iter().all(|&t| t == tail[0]) {
                    break;
                }
            }
        }

        let decoded = decode_manga_vocab(&token_ids, &self.vocab);
        if decoded.is_empty() {
            None
        } else {
            Some(decoded)
        }
    }
}

impl OcrBackend for MangaOcrBackend {
    fn language_tag(&self) -> &str {
        "manga-ocr-ja"
    }

    fn recognize_bgra(
        &self,
        width: u32,
        height: u32,
        bgra_pixels: &[u8],
    ) -> Result<Vec<OcrLine>, OcrError> {
        let expected = (width as usize)
            .checked_mul(height as usize)
            .and_then(|px| px.checked_mul(4))
            .ok_or(OcrError::InvalidBufferSize {
                expected: usize::MAX,
                actual: bgra_pixels.len(),
            })?;
        if bgra_pixels.len() != expected {
            return Err(OcrError::InvalidBufferSize {
                expected,
                actual: bgra_pixels.len(),
            });
        }
        if width < 8 || height < 8 {
            return Ok(Vec::new());
        }

        let mut sessions = self.sessions.lock();

        // 1. Locate speech bubbles / text regions via shared DBNet v5 detector.
        let (det_w, det_h, det_input) = preprocess_det_bgra(width, height, bgra_pixels, 960);
        let det_in_name = sessions
            .det
            .inputs()
            .first()
            .map(|i| i.name().to_string())
            .unwrap_or_else(|| "x".to_string());

        let prob_map: Vec<f32> = {
            let tensor = TensorRef::from_array_view(det_input.view())
                .map_err(|_| OcrError::NoRecognizerAvailable)?;
            let outputs = sessions
                .det
                .run(ort::inputs![det_in_name.as_str() => tensor])
                .map_err(|_| OcrError::NoRecognizerAvailable)?;
            let first = outputs
                .values()
                .next()
                .ok_or(OcrError::NoRecognizerAvailable)?;
            let view = first
                .try_extract_array::<f32>()
                .map_err(|_| OcrError::NoRecognizerAvailable)?;
            view.iter().copied().collect()
        };

        let mut boxes = extract_dbnet_boxes(&prob_map, det_w, det_h, width, height, 0.28);

        // If the user selected a focused single-bubble ROI via Alt+S and DBNet returned nothing,
        // feed the entire selected bubble directly into MangaOCR ViT+BERT!
        if boxes.is_empty() && width <= 480 && height <= 480 {
            boxes.push(RectF::new(0.0, 0.0, width as f32, height as f32));
        }

        let mut lines = Vec::with_capacity(boxes.len());
        for rect in boxes.into_iter().take(48) {
            if let Some(text) =
                self.recognize_crop_locked(&mut sessions, width, height, bgra_pixels, rect)
            {
                lines.push(OcrLine {
                    text,
                    rect,
                    words: Vec::new(),
                });
            }
        }

        Ok(lines)
    }
}

/// Preprocesses a BGRA crop into MangaOCR's `224x224` ViT input tensor (`[1, 3, 224, 224]`):
/// converts to Rec.709 grayscale, replicates across RGB channels, and scales to `[-1.0, 1.0]`.
fn preprocess_manga_vit_crop(
    src_w: u32,
    src_h: u32,
    bgra: &[u8],
    rect: RectF,
) -> Array4<f32> {
    const SIZE: usize = 224;
    let x0 = (rect.x.floor().max(0.0) as usize).min(src_w as usize - 1);
    let y0 = (rect.y.floor().max(0.0) as usize).min(src_h as usize - 1);
    let cw = (rect.width.ceil().max(1.0) as usize).min(src_w as usize - x0);
    let ch = (rect.height.ceil().max(1.0) as usize).min(src_h as usize - y0);

    let mut arr = Array4::<f32>::zeros((1, 3, SIZE, SIZE));
    for dy in 0..SIZE {
        let sy = y0 + ((dy as f32 + 0.5) * ch as f32 / SIZE as f32).min((ch - 1) as f32) as usize;
        for dx in 0..SIZE {
            let sx =
                x0 + ((dx as f32 + 0.5) * cw as f32 / SIZE as f32).min((cw - 1) as f32) as usize;
            let idx = (sy * src_w as usize + sx) * 4;
            let b = f32::from(bgra[idx]);
            let g = f32::from(bgra[idx + 1]);
            let r = f32::from(bgra[idx + 2]);
            let gray = (0.299 * r + 0.587 * g + 0.114 * b) / 255.0;
            let norm = (gray - 0.5) / 0.5;
            arr[[0, 0, dy, dx]] = norm;
            arr[[0, 1, dy, dx]] = norm;
            arr[[0, 2, dy, dx]] = norm;
        }
    }
    arr
}

/// Decodes MangaOCR BERT Japanese character token IDs and strips control/subword markers.
fn decode_manga_vocab(ids: &[i64], vocab: &[String]) -> String {
    let mut out = String::with_capacity(ids.len() * 3);
    for &id in ids {
        if id == MANGA_PAD_ID || id == MANGA_CLS_ID || id == MANGA_SEP_ID {
            continue;
        }
        if let Some(tok) = vocab.get(id as usize) {
            if tok.starts_with('[') && tok.ends_with(']') {
                continue;
            }
            let piece = tok.strip_prefix("##").unwrap_or(tok);
            out.push_str(piece);
        }
    }
    normalize_manga_ocr_text(&out)
}

fn normalize_manga_ocr_text(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    for ch in raw.chars() {
        if ch.is_whitespace() || ch == '\u{3000}' {
            continue;
        }
        // Convert full-width ASCII alphanumerics/punctuation to crisp standard equivalents.
        let cp = ch as u32;
        if (0xFF01..=0xFF5E).contains(&cp)
            && let Some(ascii) = char::from_u32(cp - 0xFEE0)
        {
            out.push(ascii);
            continue;
        }
        out.push(ch);
    }
    out.trim().to_string()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decodes_japanese_manga_tokens_and_normalizes_fullwidth() {
        let vocab = vec![
            "[PAD]".into(),
            "[UNK]".into(),
            "[CLS]".into(),
            "[SEP]".into(),
            "お".into(),
            "##前".into(),
            "は".into(),
            "！".into(),
        ];
        let out = decode_manga_vocab(&[2, 4, 5, 6, 7, 3], &vocab);
        assert_eq!(out, "お前は!");
    }

    #[test]
    fn preprocesses_crop_into_224x224_normalized_grayscale_rgb() {
        let bgra = vec![255u8; 32 * 32 * 4]; // pure white
        let tensor = preprocess_manga_vit_crop(32, 32, &bgra, RectF::new(0.0, 0.0, 32.0, 32.0));
        assert_eq!(tensor.shape(), &[1, 3, 224, 224]);
        assert!((tensor[[0, 0, 100, 100]] - 1.0).abs() < 1e-4);
        assert!((tensor[[0, 2, 100, 100]] - 1.0).abs() < 1e-4);
    }
}
