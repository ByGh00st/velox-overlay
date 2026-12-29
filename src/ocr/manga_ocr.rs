use std::fs;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use ndarray::{Array2, Array4, ArrayD};
use ort::ep;
use ort::session::Session;
use ort::session::builder::GraphOptimizationLevel;
use ort::value::TensorRef;
use parking_lot::Mutex;

use crate::error::OcrError;
use crate::ocr::OcrBackend;
use crate::ocr::onnx_ocr::{
    HF_PPOCR_MOBILE_DET_URL, HF_PPOCR_SERVER_DET_URL, MOBILE_DET_FILENAME, SERVER_DET_FILENAME,
    SHA256_PPOCR_V5_MOBILE_DET, extract_dbnet_boxes, find_active_content_bounds,
    merge_tiled_det_boxes, plan_det_tiles, preprocess_det_bgra_tile,
};
use crate::ort_env::shared_ort_environment;
use crate::translate::downloader::download_verified_atomic;
use crate::translate::marian_onnx::trim_process_working_set;
use crate::types::{OcrLine, RectF};

const HF_MANGA_OCR_ONNX: &str =
    "https://huggingface.co/onnx-community/manga-ocr-base-ONNX/resolve/main";
const HF_MANGA_OCR_VOCAB: &str =
    "https://huggingface.co/kha-white/manga-ocr-base/resolve/main/vocab.txt";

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
    /// Resolves MangaOCR model paths under `ocr_root` using the default lightweight mobile DBNet detector.
    pub fn from_dir(ocr_root: &Path) -> Self {
        Self::from_dir_with_det(ocr_root, false)
    }

    /// Resolves MangaOCR model paths under `ocr_root`, choosing mobile (`4.6 MB`) or server (`84 MB`) DBNet detector.
    pub fn from_dir_with_det(ocr_root: &Path, high_accuracy_det: bool) -> Self {
        let manga_dir = ocr_root.join("manga-ocr");
        let mobile_det = ocr_root.join(MOBILE_DET_FILENAME);
        let server_det = ocr_root.join(SERVER_DET_FILENAME);
        let det_onnx = if high_accuracy_det {
            server_det
        } else if mobile_det.is_file() || !server_det.is_file() {
            mobile_det
        } else {
            server_det
        };
        Self {
            det_onnx,
            encoder_onnx: manga_dir.join("encoder_model_quantized.onnx"),
            decoder_onnx: manga_dir.join("decoder_model_quantized.onnx"),
            vocab_txt: manga_dir.join("vocab.txt"),
        }
    }

    /// Returns `true` when DBNet detector, ViT encoder, BERT decoder, and `vocab.txt` are all present on disk.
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
    ensure_manga_ocr_model_with_det(ocr_root, allow_download, false)
}

/// Ensures MangaOCR ONNX assets and the chosen mobile or high-accuracy DBNet detector are present and verified.
pub fn ensure_manga_ocr_model_with_det(
    ocr_root: &Path,
    allow_download: bool,
    high_accuracy_det: bool,
) -> Result<MangaOcrPaths, OcrError> {
    let (det_url, det_sha) = if high_accuracy_det {
        (HF_PPOCR_SERVER_DET_URL, None)
    } else {
        (HF_PPOCR_MOBILE_DET_URL, Some(SHA256_PPOCR_V5_MOBILE_DET))
    };
    let mut paths = MangaOcrPaths::from_dir_with_det(ocr_root, high_accuracy_det);
    if allow_download {
        paths.det_onnx = ocr_root.join(if high_accuracy_det {
            SERVER_DET_FILENAME
        } else {
            MOBILE_DET_FILENAME
        });
    }
    fs::create_dir_all(ocr_root.join("manga-ocr")).map_err(|_| OcrError::NoRecognizerAvailable)?;

    let enc_url = format!("{HF_MANGA_OCR_ONNX}/onnx/encoder_model_quantized.onnx");
    let dec_url = format!("{HF_MANGA_OCR_ONNX}/onnx/decoder_model_quantized.onnx");
    let assets: &[(&str, &Path, u64, Option<&str>)] = &[
        (det_url, &paths.det_onnx, 500_000, det_sha),
        (&enc_url, &paths.encoder_onnx, 1_000_000, None),
        (&dec_url, &paths.decoder_onnx, 1_000_000, None),
        (HF_MANGA_OCR_VOCAB, &paths.vocab_txt, 10_000, None),
    ];

    for &(url, dest, min_bytes, pinned_sha) in assets {
        let valid = fs::metadata(dest)
            .map(|m| m.is_file() && m.len() >= min_bytes)
            .unwrap_or(false);
        if valid {
            continue;
        }
        if !allow_download {
            return Err(OcrError::NoRecognizerAvailable);
        }
        tracing::info!(
            file = %dest.display(),
            "downloading SHA-256 verified MangaOCR furigana ONNX asset"
        );
        download_verified_atomic(url, dest, min_bytes, pinned_sha)?;
    }

    Ok(paths)
}

struct MangaSessions {
    det: Session,
    encoder: Session,
    decoder: Session,
    last_used: Instant,
}

/// Dedicated Japanese MangaOCR furigana ONNX backend (`kha-white/manga-ocr-base` ViT + 2-layer
/// Japanese BERT decoder) paired with lightweight mobile DBNet text-region detection.
///
/// Built specifically for raw Japanese vertical/horizontal manga speech bubbles, dense furigana
/// ruby characters, brush fonts, and screentone backgrounds.
pub struct MangaOcrBackend {
    paths: MangaOcrPaths,
    intra_threads: usize,
    vocab: Vec<String>,
    sessions: Mutex<Option<MangaSessions>>,
}

impl MangaOcrBackend {
    /// Loads MangaOCR ONNX sessions using the default fast mobile DBNet detector.
    pub fn load(
        ocr_root: &Path,
        allow_download: bool,
        intra_threads: usize,
    ) -> Result<Self, OcrError> {
        Self::load_with_det(ocr_root, allow_download, intra_threads, false)
    }

    /// Loads MangaOCR ONNX sessions with selectable mobile or high-accuracy server DBNet detection.
    pub fn load_with_det(
        ocr_root: &Path,
        allow_download: bool,
        intra_threads: usize,
        high_accuracy_det: bool,
    ) -> Result<Self, OcrError> {
        let paths = ensure_manga_ocr_model_with_det(ocr_root, allow_download, high_accuracy_det)?;
        let vocab_raw =
            fs::read_to_string(&paths.vocab_txt).map_err(|_| OcrError::NoRecognizerAvailable)?;
        let vocab: Vec<String> = vocab_raw.lines().map(str::to_string).collect();
        if vocab.len() < 1000 {
            return Err(OcrError::NoRecognizerAvailable);
        }

        let backend = Self {
            paths,
            intra_threads: intra_threads.clamp(1, 4),
            vocab,
            sessions: Mutex::new(None),
        };
        let init = backend.build_sessions()?;
        *backend.sessions.lock() = Some(init);
        Ok(backend)
    }

    fn build_sessions(&self) -> Result<MangaSessions, OcrError> {
        let env = shared_ort_environment().map_err(|_| OcrError::NoRecognizerAvailable)?;

        let build = |file: &Path| -> Result<Session, OcrError> {
            let cpu_ep = ep::CPU::default().with_arena_allocator(false).build();
            Session::builder(env)
                .map_err(|_| OcrError::NoRecognizerAvailable)?
                .with_execution_providers([cpu_ep])
                .map_err(|_| OcrError::NoRecognizerAvailable)?
                .with_optimization_level(GraphOptimizationLevel::Level3)
                .map_err(|_| OcrError::NoRecognizerAvailable)?
                .with_memory_pattern(false)
                .map_err(|_| OcrError::NoRecognizerAvailable)?
                .with_intra_threads(self.intra_threads)
                .map_err(|_| OcrError::NoRecognizerAvailable)?
                .with_inter_threads(1)
                .map_err(|_| OcrError::NoRecognizerAvailable)?
                .with_config_entry("session.intra_op.allow_spinning", "0")
                .map_err(|_| OcrError::NoRecognizerAvailable)?
                .with_config_entry("session.use_env_allocators", "1")
                .map_err(|_| OcrError::NoRecognizerAvailable)?
                .with_config_entry("session.disable_prepacking", "1")
                .map_err(|_| OcrError::NoRecognizerAvailable)?
                .with_config_entry("session.set_denormal_as_zero", "1")
                .map_err(|_| OcrError::NoRecognizerAvailable)?
                .commit_from_file(file)
                .map_err(|_| OcrError::NoRecognizerAvailable)
        };

        let det = build(&self.paths.det_onnx)?;
        let encoder = build(&self.paths.encoder_onnx)?;
        let decoder = build(&self.paths.decoder_onnx)?;
        trim_process_working_set();

        Ok(MangaSessions {
            det,
            encoder,
            decoder,
            last_used: Instant::now(),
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

    fn maybe_unload_if_idle(&self, idle_limit: Duration) -> bool {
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
            tracing::info!("unloaded idle MangaOCR ONNX sessions to reclaim RAM");
            return true;
        }
        false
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

        let mut guard = self.sessions.lock();
        if guard.is_none() {
            *guard = Some(self.build_sessions()?);
        }
        let sessions = guard.as_mut().ok_or(OcrError::NoRecognizerAvailable)?;
        sessions.last_used = Instant::now();

        // 1. Auto-trim uniform reader sidebars & locate speech bubbles via tiled high-res DBNet.
        let (crop_x, crop_y, crop_w, crop_h) =
            find_active_content_bounds(width, height, bgra_pixels);
        let is_server_det = self
            .paths
            .det_onnx
            .file_name()
            .and_then(|n| n.to_str())
            .is_some_and(|n| n == SERVER_DET_FILENAME);
        let det_tiles = plan_det_tiles(crop_x, crop_y, crop_w, crop_h, is_server_det);
        let det_in_name = sessions
            .det
            .inputs()
            .first()
            .map(|i| i.name().to_string())
            .unwrap_or_else(|| "x".to_string());

        let mut tiled_boxes: Vec<(RectF, usize)> = Vec::new();
        for (tile_idx, tile) in det_tiles.iter().enumerate() {
            let (det_w, det_h, det_input) = preprocess_det_bgra_tile(
                width,
                height,
                bgra_pixels,
                tile.x,
                tile.y,
                tile.w,
                tile.h,
                tile.scale,
            );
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
            let det_thresh = if tile.scale >= 2.0 {
                0.18
            } else if tile.scale >= 1.35 {
                0.22
            } else {
                0.24
            };
            let mut tile_boxes =
                extract_dbnet_boxes(&prob_map, det_w, det_h, tile.w, tile.h, det_thresh);
            for b in &mut tile_boxes {
                b.x += tile.x as f32;
                b.y += tile.y as f32;
                tiled_boxes.push((*b, tile_idx));
            }
        }
        let boxes = if det_tiles.len() > 1 {
            merge_tiled_det_boxes(tiled_boxes)
        } else {
            tiled_boxes.into_iter().map(|(r, _)| r).collect()
        };

        // Group fragmented DBNet line boxes into speech-bubble bounding crops BEFORE feeding
        // `kha-white/manga-ocr-base` (ViT 224x224 is trained on complete speech bubbles with
        // multi-column vertical Japanese + furigana, not isolated single-line DBNet strips).
        let mut boxes = cluster_dbnet_boxes_into_manga_bubbles(boxes);

        // If the user selected a focused single-bubble ROI via Ctrl+Alt+S and DBNet returned nothing,
        // feed the entire selected bubble directly into MangaOCR ViT+BERT!
        if boxes.is_empty() && width <= 480 && height <= 480 {
            boxes.push(RectF::new(0.0, 0.0, width as f32, height as f32));
        }

        let mut lines = Vec::with_capacity(boxes.len());
        for rect in boxes.into_iter().take(96) {
            if let Some(text) =
                self.recognize_crop_locked(sessions, width, height, bgra_pixels, rect)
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

/// Clusters adjacent DBNet detections belonging to the same speech bubble into unified bubble
/// crops so `manga-ocr-base` sees all vertical columns + furigana together instead of fragments.
pub(crate) fn cluster_dbnet_boxes_into_manga_bubbles(mut boxes: Vec<RectF>) -> Vec<RectF> {
    if boxes.len() <= 1 {
        return boxes;
    }
    // Sort right-to-left (authentic Japanese manga reading order), then top-to-bottom.
    boxes.sort_by(|a, b| {
        b.right()
            .total_cmp(&a.right())
            .then_with(|| a.y.total_cmp(&b.y))
    });

    let mut bubbles: Vec<RectF> = Vec::with_capacity(boxes.len());
    for rect in boxes {
        if !rect.is_valid() {
            continue;
        }
        let mut merged_idx: Option<usize> = None;
        for (i, b) in bubbles.iter().enumerate() {
            let ref_dim = b
                .width
                .min(b.height)
                .max(rect.width.min(rect.height))
                .clamp(12.0, 48.0);
            let h_gap = (rect.x - b.right()).max(b.x - rect.right());
            let v_gap = (rect.y - b.bottom()).max(b.y - rect.bottom());
            let v_overlap = (rect.bottom().min(b.bottom()) - rect.y.max(b.y)).max(0.0);
            let h_overlap = (rect.right().min(b.right()) - rect.x.max(b.x)).max(0.0);
            let min_h = rect.height.min(b.height).max(1.0);
            let min_w = rect.width.min(b.width).max(1.0);

            // Adjacent vertical columns inside the same bubble (horizontal gap <= 1.25x col width
            // with vertical overlap) OR stacked horizontal lines inside the same bubble.
            let same_vertical_bubble =
                h_gap <= ref_dim * 1.25 && v_overlap / min_h >= 0.25;
            let same_horizontal_bubble =
                v_gap <= ref_dim * 1.15 && h_overlap / min_w >= 0.25;

            if same_vertical_bubble || same_horizontal_bubble {
                let candidate = b.union(rect);
                // Keep bubbles reasonably bounded so distinct neighboring panels don't fuse.
                if candidate.width <= 420.0 && candidate.height <= 480.0 {
                    merged_idx = Some(i);
                    break;
                }
            }
        }
        if let Some(idx) = merged_idx {
            bubbles[idx] = bubbles[idx].union(rect);
        } else {
            bubbles.push(rect);
        }
    }

    // Second pass: collapse any transitive bubble overlaps after unioning.
    let mut i = 0usize;
    while i < bubbles.len() {
        let mut j = i + 1;
        while j < bubbles.len() {
            let a = bubbles[i];
            let b = bubbles[j];
            if a.intersection(b).is_some() {
                let candidate = a.union(b);
                if candidate.width <= 420.0 && candidate.height <= 480.0 {
                    bubbles[i] = candidate;
                    bubbles.remove(j);
                    continue;
                }
            }
            j += 1;
        }
        i += 1;
    }

    bubbles
}

/// Preprocesses a BGRA crop into MangaOCR's `224x224` ViT input tensor (`[1, 3, 224, 224]`):
/// converts to Rec.709 grayscale, applies aspect-preserving white letterboxing whenever non-square
/// (`aspect > 1.35`, preventing Kanji/Kana distortion on tall/wide speech bubbles), adds gentle
/// border margin, and scales to `[-1, 1]`.
fn preprocess_manga_vit_crop(src_w: u32, src_h: u32, bgra: &[u8], rect: RectF) -> Array4<f32> {
    const SIZE: usize = 224;
    let pad = (rect.width.min(rect.height) * 0.12).clamp(3.0, 10.0);
    let x0 = ((rect.x - pad).floor().max(0.0) as usize).min(src_w as usize - 1);
    let y0 = ((rect.y - pad).floor().max(0.0) as usize).min(src_h as usize - 1);
    let x1 = ((rect.right() + pad).ceil() as usize).clamp(x0 + 1, src_w as usize);
    let y1 = ((rect.bottom() + pad).ceil() as usize).clamp(y0 + 1, src_h as usize);
    let cw = x1 - x0;
    let ch = y1 - y0;

    let aspect = (cw.max(ch) as f32) / (cw.min(ch).max(1) as f32);
    let (draw_w, draw_h, off_x, off_y) = if aspect > 1.35 {
        // Aspect-preserving letterbox into the 224x224 canvas while guaranteeing the minor axis
        // stays at least 48px wide so thin single-column Japanese bubbles remain legible to ViT.
        let scale = SIZE as f32 / cw.max(ch) as f32;
        let dw = ((cw as f32 * scale).round() as usize).clamp(48.min(SIZE), SIZE);
        let dh = ((ch as f32 * scale).round() as usize).clamp(48.min(SIZE), SIZE);
        (dw, dh, (SIZE - dw) / 2, (SIZE - dh) / 2)
    } else {
        (SIZE, SIZE, 0, 0)
    };

    // White background (`1.0` in `[-1, 1]`) matches manga speech bubble paper.
    let mut arr = Array4::<f32>::from_elem((1, 3, SIZE, SIZE), 1.0);
    for dy in 0..draw_h {
        let sy = y0 + ((dy as f32 + 0.5) * ch as f32 / draw_h as f32).min((ch - 1) as f32) as usize;
        for dx in 0..draw_w {
            let sx =
                x0 + ((dx as f32 + 0.5) * cw as f32 / draw_w as f32).min((cw - 1) as f32) as usize;
            let idx = (sy * src_w as usize + sx) * 4;
            let b = f32::from(bgra[idx]);
            let g = f32::from(bgra[idx + 1]);
            let r = f32::from(bgra[idx + 2]);
            let gray = (0.299 * r + 0.587 * g + 0.114 * b) / 255.0;
            let norm = (gray - 0.5) / 0.5;
            let py = off_y + dy;
            let px = off_x + dx;
            arr[[0, 0, py, px]] = norm;
            arr[[0, 1, py, px]] = norm;
            arr[[0, 2, py, px]] = norm;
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

    #[test]
    fn clusters_adjacent_vertical_dbnet_columns_into_single_speech_bubble() {
        let boxes = vec![
            RectF::new(100.0, 50.0, 22.0, 120.0), // left column of bubble 1
            RectF::new(128.0, 48.0, 22.0, 124.0), // right column of bubble 1 (6px gap)
            RectF::new(420.0, 60.0, 24.0, 110.0), // separate bubble 2
        ];
        let merged = cluster_dbnet_boxes_into_manga_bubbles(boxes);
        assert_eq!(merged.len(), 2);
        assert!(merged.iter().any(|b| b.x <= 100.0 && b.right() >= 150.0));
        assert!(merged.iter().any(|b| b.x >= 419.0));
    }
}
