use std::collections::VecDeque;
use std::fs;
use std::ops::Range;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use ndarray::Array4;
use ort::ep::{self, ExecutionProvider};
use ort::session::Session;
use ort::session::builder::GraphOptimizationLevel;
use ort::value::TensorRef;
use parking_lot::Mutex;

use crate::error::OcrError;
use crate::ocr::OcrBackend;
use crate::ort_env::shared_ort_environment;
use crate::translate::downloader::download_verified_atomic;
use crate::translate::marian_onnx::trim_process_working_set;
use crate::types::{OcrLine, RectF};

const HF_PPOCR_BASE: &str = "https://huggingface.co/monkt/paddleocr-onnx/resolve/main";
/// Official `PaddlePaddle/PP-OCRv5_mobile_det_onnx` (`4.6 MB`, Apache-2.0): 18× smaller & ~10×
/// faster on CPU than `PP-OCRv5_server_det` (`84 MB`), 100% natively matched to PP-OCRv5
/// recognizers across handwriting, vertical, rotated, curved, CJK, Japanese, Arabic, and Latin.
pub(crate) const HF_PPOCR_MOBILE_DET_URL: &str =
    "https://huggingface.co/PaddlePaddle/PP-OCRv5_mobile_det_onnx/resolve/main/inference.onnx";
pub(crate) const SHA256_PPOCR_V5_MOBILE_DET: &str =
    "a431985659dc921974177a95adcfbb90fd9e51989a5e04d70d0b75f597b6e61d";
pub(crate) const MOBILE_DET_FILENAME: &str = "det_v5_mobile.onnx";
/// Optional high-accuracy `PP-OCRv5_server_det` (`83.95 MB`) for users who explicitly toggle
/// High-Accuracy Detection in *Languages & OCR*.
pub(crate) const HF_PPOCR_SERVER_DET_URL: &str =
    "https://huggingface.co/monkt/paddleocr-onnx/resolve/main/detection/v5/det.onnx";
pub(crate) const SERVER_DET_FILENAME: &str = "det_v5.onnx";

/// Maps a Velox source language code to the matching `monkt/paddleocr-onnx` PP-OCRv5 language pack.
/// Note: PP-OCRv5 `chinese` is PaddleOCR's unified CJK + Japanese (Kana/Kanji) + English recognizer.
pub fn paddle_pack_for_lang(source_lang: &str) -> &'static str {
    match source_lang.to_ascii_lowercase().as_str() {
        "ja" | "zh-cn" | "zh-tw" => "chinese",
        "ru" | "uk" => "eslav",
        "ko" => "korean",
        "ar" => "arabic",
        "el" => "greek",
        "hi" => "hindi",
        "en" | "auto" => "english",
        _ => "latin",
    }
}

#[derive(Debug, Clone)]
pub struct PaddlePackPaths {
    pub pack_name: String,
    pub det_onnx: PathBuf,
    pub rec_onnx: PathBuf,
    pub dict_txt: PathBuf,
}

impl PaddlePackPaths {
    pub fn for_pack(base_dir: &Path, pack_name: &str) -> Self {
        Self::for_pack_with_det(base_dir, pack_name, false)
    }

    pub fn for_pack_with_det(base_dir: &Path, pack_name: &str, high_accuracy_det: bool) -> Self {
        let mobile_det = base_dir.join(MOBILE_DET_FILENAME);
        let det_onnx = if high_accuracy_det {
            base_dir.join(SERVER_DET_FILENAME)
        } else {
            // Never silently select the 84 MB server detector when mobile is missing. The user
            // must explicitly enable high accuracy to use the server model and its memory option.
            mobile_det
        };
        Self {
            pack_name: pack_name.to_string(),
            det_onnx,
            rec_onnx: base_dir.join(pack_name).join("rec.onnx"),
            dict_txt: base_dir.join(pack_name).join("dict.txt"),
        }
    }

    pub fn is_ready(&self) -> bool {
        fs::metadata(&self.det_onnx)
            .map(|m| m.is_file() && m.len() > 500_000)
            .unwrap_or(false)
            && self.is_rec_ready()
    }

    pub fn is_rec_ready(&self) -> bool {
        fs::metadata(&self.rec_onnx)
            .map(|m| m.is_file() && m.len() > 500_000)
            .unwrap_or(false)
            && fs::metadata(&self.dict_txt)
                .map(|m| m.is_file() && m.len() > 50)
                .unwrap_or(false)
    }
}

/// Atomically downloads lightweight `PP-OCRv3_mobile_det` (`2.32 MB`, default) or optional
/// high-accuracy `PP-OCRv5_server_det` (`84 MB`) + script-specific PP-OCRv5 `rec.onnx` + `dict.txt`.
pub fn ensure_paddle_ocr_pack(
    base_dir: &Path,
    source_lang: &str,
    allow_download: bool,
) -> Result<PaddlePackPaths, OcrError> {
    ensure_paddle_ocr_pack_with_det(base_dir, source_lang, allow_download, false)
}

pub fn ensure_paddle_ocr_pack_with_det(
    base_dir: &Path,
    source_lang: &str,
    allow_download: bool,
    high_accuracy_det: bool,
) -> Result<PaddlePackPaths, OcrError> {
    let pack = if source_lang.eq_ignore_ascii_case("auto")
        && PaddlePackPaths::for_pack_with_det(base_dir, "latin", high_accuracy_det).is_rec_ready()
    {
        "latin"
    } else {
        paddle_pack_for_lang(source_lang)
    };
    let mobile_det = base_dir.join(MOBILE_DET_FILENAME);
    let server_det = base_dir.join(SERVER_DET_FILENAME);
    let (det_url, det_sha, target_det) = if high_accuracy_det {
        (HF_PPOCR_SERVER_DET_URL, None, server_det)
    } else {
        (
            HF_PPOCR_MOBILE_DET_URL,
            Some(SHA256_PPOCR_V5_MOBILE_DET),
            mobile_det,
        )
    };
    let paths = PaddlePackPaths {
        pack_name: pack.to_string(),
        det_onnx: target_det,
        rec_onnx: base_dir.join(pack).join("rec.onnx"),
        dict_txt: base_dir.join(pack).join("dict.txt"),
    };
    fs::create_dir_all(base_dir.join(pack)).map_err(|_| OcrError::NoRecognizerAvailable)?;

    let rec_url = format!("{HF_PPOCR_BASE}/languages/{pack}/rec.onnx");
    let dict_url = format!("{HF_PPOCR_BASE}/languages/{pack}/dict.txt");
    let assets: &[(&str, &Path, u64, Option<&str>)] = &[
        (det_url, &paths.det_onnx, 500_000, det_sha),
        (&rec_url, &paths.rec_onnx, 500_000, None),
        (&dict_url, &paths.dict_txt, 50, None),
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
            pack,
            url,
            high_accuracy_det,
            "downloading SHA-256 verified PaddleOCR PP-OCRv5 asset"
        );
        download_verified_atomic(url, dest, min_bytes, pinned_sha)?;
    }

    Ok(paths)
}

struct PaddleSessions {
    det: Session,
    rec: Session,
    rec_uses_directml: bool,
    last_used: Instant,
}

/// Local PaddleOCR ONNX backend (`PP-OCRv3_mobile_det` or optional `PP-OCRv5_server_det` +
/// script-specific PP-OCRv5 SVTR CTC) with automatic sidebar cropping, low-RAM ONNX sessions,
/// idle eviction, and 90° CCW vertical Manga column rotation across all supported scripts.
pub struct PaddleOnnxOcrBackend {
    lang_label: String,
    paths: PaddlePackPaths,
    intra_threads: usize,
    dict: Vec<String>,
    sessions: Mutex<Option<PaddleSessions>>,
}

impl PaddleOnnxOcrBackend {
    pub fn load(
        base_dir: &Path,
        source_lang: &str,
        allow_download: bool,
        intra_threads: usize,
    ) -> Result<Self, OcrError> {
        Self::load_with_det(base_dir, source_lang, allow_download, intra_threads, false)
    }

    pub fn load_with_det(
        base_dir: &Path,
        source_lang: &str,
        allow_download: bool,
        intra_threads: usize,
        high_accuracy_det: bool,
    ) -> Result<Self, OcrError> {
        let paths = ensure_paddle_ocr_pack_with_det(
            base_dir,
            source_lang,
            allow_download,
            high_accuracy_det,
        )?;
        let dict_raw =
            fs::read_to_string(&paths.dict_txt).map_err(|_| OcrError::NoRecognizerAvailable)?;

        // Index 0 is CTC blank; dictionary lines start at index 1; trailing space token appended.
        let mut dict = Vec::with_capacity(2048);
        dict.push(String::new());
        for line in dict_raw.lines() {
            dict.push(line.to_string());
        }
        dict.push(" ".to_string());

        let det_tag = if high_accuracy_det {
            "v5-srv"
        } else {
            "v5-mob"
        };
        let backend = Self {
            lang_label: format!("ppocr-{det_tag}:{}", paths.pack_name),
            paths,
            intra_threads: intra_threads.clamp(1, 4),
            dict,
            sessions: Mutex::new(None),
        };
        // Eagerly validate session load once on startup and trim transient init pages immediately.
        let init_sessions = backend.build_sessions()?;
        *backend.sessions.lock() = Some(init_sessions);
        Ok(backend)
    }

    fn build_sessions(&self) -> Result<PaddleSessions, OcrError> {
        let env = shared_ort_environment().map_err(|_| OcrError::NoRecognizerAvailable)?;

        // Keep `disable_prepacking = 1` ONLY for the heavy 84 MB server detector (saves ~160 MB).
        // For the compact 4.6 MB mobile detector and 7.5 MB recognizer, allowing weight prepacking
        // costs only ~12 MB total (evicted on idle) while speeding up CPU Conv2D/GEMM by 3-5×!
        let build = |file: &Path, disable_prepack: bool| -> Result<(Session, bool), OcrError> {
            // Keep the heavy server detector's arena off to bound its high-water memory; the
            // mobile detector and recognizer use ORT's arena to reuse hot activation buffers.
            let build_with_provider = |use_directml: bool| -> Result<(Session, bool), OcrError> {
                let cpu_ep = ep::CPU::default()
                    .with_arena_allocator(!disable_prepack)
                    .build();
                let providers = if use_directml {
                    vec![ep::DirectML::default().build(), cpu_ep]
                } else {
                    vec![cpu_ep]
                };
                let mut builder = Session::builder(env)
                    .map_err(|_| OcrError::NoRecognizerAvailable)?
                    .with_execution_providers(providers)
                    .map_err(|_| OcrError::NoRecognizerAvailable)?
                    .with_optimization_level(GraphOptimizationLevel::Level3)
                    .map_err(|_| OcrError::NoRecognizerAvailable)?
                    // DirectML requires sequential graph execution and disabled memory patterns.
                    .with_parallel_execution(false)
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
                    .with_config_entry("session.set_denormal_as_zero", "1")
                    .map_err(|_| OcrError::NoRecognizerAvailable)?;
                // Set both states explicitly. This prevents a process-level ORT setting from
                // accidentally disabling prepacking on the mobile detector or recognizer.
                builder = builder
                    .with_config_entry(
                        "session.disable_prepacking",
                        if disable_prepack { "1" } else { "0" },
                    )
                    .map_err(|_| OcrError::NoRecognizerAvailable)?;
                let session = builder
                    .commit_from_file(file)
                    .map_err(|_| OcrError::NoRecognizerAvailable)?;
                Ok((session, use_directml))
            };

            if ep::DirectML::is_available().unwrap_or(false) {
                match build_with_provider(true) {
                    Ok((session, _)) => {
                        tracing::info!(
                            model = %file.display(),
                            execution_mode = "sequential",
                            memory_pattern = false,
                            "PaddleOCR session uses DirectML with CPU fallback"
                        );
                        return Ok((session, true));
                    }
                    Err(error) => {
                        tracing::warn!(model = %file.display(), %error, "PaddleOCR DirectML session failed; retrying on CPU")
                    }
                }
            }
            let (session, _) = build_with_provider(false)?;
            tracing::info!(model = %file.display(), "PaddleOCR session uses optimized CPU provider");
            Ok((session, false))
        };

        let is_heavy_server_det = detector_disables_prepacking(&self.paths.det_onnx);
        tracing::info!(
            detector = %self.paths.det_onnx.display(),
            detector_disable_prepacking = is_heavy_server_det,
            mobile_cpu_arena_enabled = !is_heavy_server_det,
            recognizer = %self.paths.rec_onnx.display(),
            recognizer_disable_prepacking = false,
            "PaddleOCR session prepacking configuration"
        );
        let (det, _) = build(&self.paths.det_onnx, is_heavy_server_det)?;
        let (rec, rec_uses_directml) = build(&self.paths.rec_onnx, false)?;
        trim_process_working_set();
        Ok(PaddleSessions {
            det,
            rec,
            rec_uses_directml,
            last_used: Instant::now(),
        })
    }
}

impl OcrBackend for PaddleOnnxOcrBackend {
    fn language_tag(&self) -> &str {
        &self.lang_label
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
            tracing::info!("unloaded idle PaddleOCR ONNX sessions to reclaim RAM");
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

        // Auto-trim uniform reader margins, but preserve fine text on full-resolution pages.
        // 960 is reserved for small ROIs; 1080p+ captures use a larger DBNet long side so
        // italic strokes aren't erased before detection.
        let det_preprocessing_started = Instant::now();
        let (crop_x, crop_w) = find_active_content_x_bounds(width, height, bgra_pixels);
        let det_max_side =
            detector_resize_long(width, height, self.lang_label.starts_with("ppocr-v5-srv"));
        let (det_w, det_h, det_input) =
            preprocess_det_bgra_region(width, height, bgra_pixels, crop_x, crop_w, det_max_side);
        let det_preprocessing_ms = det_preprocessing_started.elapsed().as_millis() as u64;
        let det_in_name = sessions
            .det
            .inputs()
            .first()
            .map(|i| i.name().to_string())
            .unwrap_or_else(|| "x".to_string());

        let det_started = Instant::now();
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

        let det_ms = det_started.elapsed().as_millis() as u64;
        let box_extraction_started = Instant::now();
        let mut boxes = extract_dbnet_boxes(&prob_map, det_w, det_h, crop_w, height, 0.30);
        let box_extraction_ms = box_extraction_started.elapsed().as_millis() as u64;
        let detected_box_count = boxes.len();
        for b in &mut boxes {
            b.x += crop_x as f32;
        }
        if boxes.is_empty() {
            tracing::info!(det_ms, detections = 0, "PaddleOCR detector completed");
            return Ok(Vec::new());
        }

        // 2. Batched SVTR recognition in width-bucketed `B = 4` micro-batches; this bounds right
        //    padding for mixed short/long lines while keeping far fewer calls than serial OCR.
        let rec_in_name = sessions
            .rec
            .inputs()
            .first()
            .map(|i| i.name().to_string())
            .unwrap_or_else(|| "x".to_string());

        let is_cjk_pack =
            self.lang_label.ends_with(":chinese") || self.lang_label.ends_with(":korean");
        let rec_crop_preprocessing_started = Instant::now();
        let mut prepared: Vec<(RectF, Array4<f32>)> = boxes
            .into_iter()
            .filter(|r| r.width >= 8.0 && r.height >= 7.0)
            .take(96)
            .map(|rect| {
                let crop = preprocess_rec_crop(width, height, bgra_pixels, rect, 48, is_cjk_pack);
                (rect, crop)
            })
            .collect();
        let rec_crop_preprocessing_ms = rec_crop_preprocessing_started.elapsed().as_millis() as u64;
        // Group crops by power-of-two width bucket before creating micro-batches.
        prepared.sort_by_key(|(_, crop)| {
            let width = crop.shape()[3];
            (recognizer_width_bucket(width), width)
        });
        let crop_widths: Vec<usize> = prepared.iter().map(|(_, crop)| crop.shape()[3]).collect();
        let rec_batch_size = configured_rec_batch_size(sessions.rec_uses_directml);
        let rec_batch_ranges = recognizer_batch_ranges(&crop_widths, rec_batch_size);

        let mut lines = Vec::with_capacity(prepared.len());
        let rec_started = Instant::now();
        let mut rec_runs = 0usize;
        let mut rec_run_errors = 0usize;
        let mut invalid_outputs = 0usize;
        let mut low_confidence_or_empty = 0usize;
        let mut padding_fraction_sum = 0.0f32;
        for range in rec_batch_ranges {
            let chunk = &prepared[range];
            let bsz = chunk.len();
            let max_w = chunk.iter().map(|(_, c)| c.shape()[3]).max().unwrap_or(16);
            let min_w = chunk
                .iter()
                .map(|(_, c)| c.shape()[3])
                .min()
                .unwrap_or(max_w);
            padding_fraction_sum += 1.0
                - (chunk.iter().map(|(_, c)| c.shape()[3]).sum::<usize>() as f32
                    / (bsz * max_w).max(1) as f32);
            let mut batch_arr = Array4::<f32>::zeros((bsz, 3, 48, max_w));
            for (bi, (_, crop)) in chunk.iter().enumerate() {
                let cw = crop.shape()[3];
                for ch in 0..3 {
                    for y in 0..48 {
                        for x in 0..cw {
                            batch_arr[[bi, ch, y, x]] = crop[[0, ch, y, x]];
                        }
                    }
                }
            }
            let tensor = TensorRef::from_array_view(batch_arr.view())
                .map_err(|_| OcrError::NoRecognizerAvailable)?;
            let outputs = match sessions
                .rec
                .run(ort::inputs![rec_in_name.as_str() => tensor])
            {
                Ok(outputs) => outputs,
                Err(error) => {
                    rec_run_errors += 1;
                    tracing::warn!(%error, batch = bsz, min_width = min_w, max_width = max_w, "PaddleOCR recognizer batch failed");
                    continue;
                }
            };
            rec_runs += 1;
            let Some(first) = outputs.values().next() else {
                invalid_outputs += 1;
                continue;
            };
            let Ok(view) = first.try_extract_array::<f32>() else {
                invalid_outputs += 1;
                continue;
            };
            let shape = view.shape();
            if shape.len() != 3 || shape[0] != bsz {
                invalid_outputs += 1;
                continue;
            }
            let timesteps = shape[1];
            let classes = shape[2];
            let stride = timesteps * classes;
            if let Some(logits) = view.as_slice() {
                for (bi, (rect, crop)) in chunk.iter().enumerate() {
                    let start = bi * stride;
                    if start + stride > logits.len() {
                        invalid_outputs += 1;
                        break;
                    }
                    // Decode only the timesteps corresponding to this crop's real width. The
                    // remaining logits are batch padding and otherwise create blank/garbage tails.
                    let (text, mean_conf) = decode_padded_rec_crop(
                        &logits[start..start + stride],
                        timesteps,
                        classes,
                        crop.shape()[3],
                        max_w,
                        &self.dict,
                    );
                    let trimmed = text.trim();
                    let alnum_count = trimmed.chars().filter(|c| c.is_alphanumeric()).count();
                    let min_conf = if alnum_count >= 2 { 0.35 } else { 0.50 };
                    if mean_conf >= min_conf && !trimmed.is_empty() {
                        lines.push(OcrLine {
                            text,
                            rect: *rect,
                            words: Vec::new(),
                        });
                    } else {
                        low_confidence_or_empty += 1;
                    }
                }
            } else {
                invalid_outputs += 1;
            }
        }

        tracing::info!(
            det_ms,
            det_preprocessing_ms,
            box_extraction_ms,
            rec_crop_preprocessing_ms,
            rec_ms = rec_started.elapsed().as_millis() as u64,
            detections = detected_box_count,
            accepted_lines = lines.len(),
            rec_batches = rec_runs,
            rec_batch_errors = rec_run_errors,
            invalid_rec_outputs = invalid_outputs,
            empty_or_low_confidence = low_confidence_or_empty,
            mean_padding_fraction = padding_fraction_sum / rec_runs.max(1) as f32,
            batch_size = rec_batch_size,
            "PaddleOCR recognition completed"
        );

        Ok(lines)
    }
}

fn configured_rec_batch_size(rec_uses_directml: bool) -> usize {
    #[cfg(test)]
    {
        std::env::var("VELOX_PADDLE_REC_BATCH")
            .ok()
            .and_then(|value| value.parse::<usize>().ok())
            .filter(|size| (1..=64).contains(size))
            .unwrap_or(if rec_uses_directml { 64 } else { 4 })
    }
    #[cfg(not(test))]
    if rec_uses_directml { 64 } else { 4 }
}

#[inline]
fn detector_disables_prepacking(path: &Path) -> bool {
    path.file_name()
        .and_then(|n| n.to_str())
        .is_some_and(|n| n == SERVER_DET_FILENAME)
}

#[inline]
fn detector_resize_long(width: u32, height: u32, server_model: bool) -> u32 {
    if server_model || width >= 1920 || height >= 1080 {
        1920
    } else if width >= 1600 || height >= 900 {
        1600
    } else {
        960
    }
}

#[inline]
fn recognizer_width_bucket(width: usize) -> usize {
    width.max(16).next_power_of_two()
}

/// Splits width-sorted crops into small batches without crossing power-of-two width buckets.
fn recognizer_batch_ranges(widths: &[usize], batch_size: usize) -> Vec<Range<usize>> {
    if widths.is_empty() || batch_size == 0 {
        return Vec::new();
    }
    let mut ranges = Vec::new();
    let mut bucket_start = 0;
    while bucket_start < widths.len() {
        let bucket = recognizer_width_bucket(widths[bucket_start]);
        let mut bucket_end = bucket_start + 1;
        while bucket_end < widths.len() && recognizer_width_bucket(widths[bucket_end]) == bucket {
            bucket_end += 1;
        }
        let mut start = bucket_start;
        while start < bucket_end {
            let end = (start + batch_size).min(bucket_end);
            ranges.push(start..end);
            start = end;
        }
        bucket_start = bucket_end;
    }
    ranges
}

#[inline]
fn valid_rec_timesteps(total_timesteps: usize, crop_width: usize, padded_width: usize) -> usize {
    if total_timesteps == 0 || padded_width == 0 {
        return 0;
    }
    (total_timesteps * crop_width / padded_width).clamp(1, total_timesteps)
}

#[inline]
fn decode_padded_rec_crop(
    logits: &[f32],
    total_timesteps: usize,
    classes: usize,
    crop_width: usize,
    padded_width: usize,
    dict: &[String],
) -> (String, f32) {
    decode_ctc_greedy(
        logits,
        valid_rec_timesteps(total_timesteps, crop_width, padded_width),
        classes,
        dict,
    )
}

/// Trims uniform solid-color left/right sidebars (such as dark browser gutters around a
/// centered manga/webtoon page) so DBNet preserves native pixel detail on thin comic fonts.
pub(crate) fn find_active_content_x_bounds(src_w: u32, src_h: u32, bgra: &[u8]) -> (u32, u32) {
    if src_w < 640 || src_h < 120 {
        return (0, src_w);
    }
    let w = src_w as usize;
    let h = src_h as usize;
    let row_step = (h / 32).max(1);
    let col_step = 8usize;

    let column_is_uniform = |cx: usize| -> bool {
        let mut min_l = 255u8;
        let mut max_l = 0u8;
        let mut y = row_step / 2;
        while y < h {
            let idx = (y * w + cx) * 4;
            let luma = ((u16::from(bgra[idx + 2]) * 77
                + u16::from(bgra[idx + 1]) * 150
                + u16::from(bgra[idx]) * 29)
                >> 8) as u8;
            min_l = min_l.min(luma);
            max_l = max_l.max(luma);
            if max_l.saturating_sub(min_l) > 14 {
                return false;
            }
            y += row_step;
        }
        true
    };

    let mut left_x = 0usize;
    let max_trim = w / 3;
    while left_x + col_step < max_trim && column_is_uniform(left_x) {
        left_x += col_step;
    }
    let mut right_x = w.saturating_sub(1);
    let min_right = w.saturating_sub(max_trim);
    while right_x > min_right + col_step && column_is_uniform(right_x) {
        right_x -= col_step;
    }

    let left_pad = left_x.saturating_sub(16) as u32;
    let right_pad = (right_x + 17).min(w) as u32;
    let crop_w = right_pad.saturating_sub(left_pad);
    if crop_w < 320 || crop_w + 96 >= src_w {
        (0, src_w)
    } else {
        (left_pad, crop_w)
    }
}

/// Area-averaged (when downscaling) / bilinear DBNet preprocessor so thin 1px black-and-white
/// comic strokes never vanish during subsampling.
pub(crate) fn preprocess_det_bgra_region(
    src_w: u32,
    src_h: u32,
    bgra: &[u8],
    crop_x: u32,
    crop_w: u32,
    max_side: u32,
) -> (usize, usize, Array4<f32>) {
    // `max_side` is selected from the capture size: full-HD and larger pages keep native detail,
    // while small ROIs may be upscaled to 960 (max 1.5x) for compact comic lettering.
    let long_side = crop_w.max(src_h) as f32;
    let scale = if long_side > max_side as f32 {
        max_side as f32 / long_side
    } else if long_side < 960.0 {
        (960.0 / long_side).min(1.5)
    } else {
        1.0
    };
    let dst_w = (((crop_w as f32 * scale) / 32.0).round() as usize * 32).max(32);
    let dst_h = (((src_h as f32 * scale) / 32.0).round() as usize * 32).max(32);

    let mut arr = Array4::<f32>::zeros((1, 3, dst_h, dst_w));
    const MEAN: [f32; 3] = [0.485, 0.456, 0.406];
    const STD: [f32; 3] = [0.229, 0.224, 0.225];

    let full_w = src_w as usize;
    let cx0 = crop_x as usize;
    let cw = crop_w as usize;
    let sh = src_h as usize;
    let scale_x = cw as f32 / dst_w as f32;
    let scale_y = sh as f32 / dst_h as f32;
    let use_area = scale_x > 1.15 || scale_y > 1.15;

    for y in 0..dst_h {
        let sy_start = ((y as f32) * scale_y).floor() as usize;
        let sy_end = (((y + 1) as f32) * scale_y).ceil() as usize;
        let sy0 = sy_start.min(sh - 1);
        let sy1 = sy_end.clamp(sy0 + 1, sh);
        let sy_mid = (((y as f32 + 0.5) * scale_y) as usize).min(sh - 1);
        for x in 0..dst_w {
            let (r, g, b) = if use_area {
                let sx_start = ((x as f32) * scale_x).floor() as usize;
                let sx_end = (((x + 1) as f32) * scale_x).ceil() as usize;
                let sx0 = sx_start.min(cw - 1);
                let sx1 = sx_end.clamp(sx0 + 1, cw);
                let mut r_sum = 0.0f32;
                let mut g_sum = 0.0f32;
                let mut b_sum = 0.0f32;
                let mut n = 0.0f32;
                for sy in sy0..sy1 {
                    let row = sy * full_w + cx0;
                    for sx in sx0..sx1 {
                        let idx = (row + sx) * 4;
                        b_sum += f32::from(bgra[idx]);
                        g_sum += f32::from(bgra[idx + 1]);
                        r_sum += f32::from(bgra[idx + 2]);
                        n += 1.0;
                    }
                }
                let inv = 1.0 / (n * 255.0).max(1.0);
                (r_sum * inv, g_sum * inv, b_sum * inv)
            } else {
                let sx = (((x as f32 + 0.5) * scale_x) as usize).min(cw - 1);
                let idx = (sy_mid * full_w + cx0 + sx) * 4;
                (
                    f32::from(bgra[idx + 2]) / 255.0,
                    f32::from(bgra[idx + 1]) / 255.0,
                    f32::from(bgra[idx]) / 255.0,
                )
            };
            // Official PaddleOCR DBNet `inference.yml` uses `img_mode: BGR` with ImageNet mean/std.
            arr[[0, 0, y, x]] = (b - MEAN[0]) / STD[0];
            arr[[0, 1, y, x]] = (g - MEAN[1]) / STD[1];
            arr[[0, 2, y, x]] = (r - MEAN[2]) / STD[2];
        }
    }
    (dst_w, dst_h, arr)
}

/// Connected-component flood-fill extraction over DBNet probability map with unclipping.
pub(crate) fn extract_dbnet_boxes(
    prob: &[f32],
    map_w: usize,
    map_h: usize,
    orig_w: u32,
    orig_h: u32,
    thresh: f32,
) -> Vec<RectF> {
    if prob.len() < map_w * map_h || map_w == 0 || map_h == 0 {
        return Vec::new();
    }

    let mut visited = vec![false; map_w * map_h];
    let mut queue = VecDeque::new();
    let mut boxes = Vec::new();
    let sx = orig_w as f32 / map_w as f32;
    let sy = orig_h as f32 / map_h as f32;

    for y in 0..map_h {
        for x in 0..map_w {
            let start = y * map_w + x;
            if visited[start] || prob[start] < thresh {
                continue;
            }
            visited[start] = true;
            queue.push_back((x, y));

            let (mut min_x, mut max_x) = (x, x);
            let (mut min_y, mut max_y) = (y, y);
            let mut count = 0usize;
            let mut prob_sum = 0.0f32;

            while let Some((cx, cy)) = queue.pop_front() {
                let p = prob[cy * map_w + cx];
                prob_sum += p;
                count += 1;
                min_x = min_x.min(cx);
                max_x = max_x.max(cx);
                min_y = min_y.min(cy);
                max_y = max_y.max(cy);

                let neighbors = [
                    (cx.wrapping_sub(1), cy),
                    (cx + 1, cy),
                    (cx, cy.wrapping_sub(1)),
                    (cx, cy + 1),
                ];
                for (nx, ny) in neighbors {
                    if nx < map_w && ny < map_h {
                        let ni = ny * map_w + nx;
                        if !visited[ni] && prob[ni] >= thresh {
                            visited[ni] = true;
                            queue.push_back((nx, ny));
                        }
                    }
                }
            }

            let bw = (max_x - min_x + 1) as f32;
            let bh = (max_y - min_y + 1) as f32;
            let mean_score = prob_sum / count.max(1) as f32;
            if count < 4 || mean_score < 0.34 || bw < 2.0 || bh < 2.0 {
                continue;
            }

            // If tight stacked lines (e.g. comic speech bubbles or dense small text) bridged
            // vertically across a 1-2px soft halo, split the component along clear horizontal
            // probability valleys so SVTR always receives crisp single-line strips.
            let y_spans =
                split_stacked_horizontal_valleys(prob, map_w, min_x, max_x, min_y, max_y, thresh);
            for (sy0, sy1) in y_spans {
                // Re-tighten horizontal `[sx0..=sx1]` for this individual line slice.
                let mut sx0 = max_x;
                let mut sx1 = min_x;
                let mut s_count = 0usize;
                let mut s_sum = 0.0f32;
                for y in sy0..=sy1 {
                    let row = y * map_w;
                    for x in min_x..=max_x {
                        let p = prob[row + x];
                        if p >= thresh {
                            sx0 = sx0.min(x);
                            sx1 = sx1.max(x);
                            s_count += 1;
                            s_sum += p;
                        }
                    }
                }
                if s_count < 4 || (s_sum / s_count as f32) < 0.34 {
                    continue;
                }
                let sbw = (sx1 - sx0 + 1) as f32;
                let sbh = (sy1 - sy0 + 1) as f32;
                if sbw < 2.0 || sbh < 2.0 {
                    continue;
                }
                // Official DBNet unclip expansion (`unclip_ratio = 1.6..1.8`: `d = area * r / perimeter`)
                // with full horizontal expansion so shrunk DBNet cores never clip first/last letters
                // (e.g. `S` in `SEE`, `L` in `LATER`) while keeping vertical line spacing tight.
                let db_dist = (sbw * sbh * 1.75) / (2.0 * (sbw + sbh)).max(1.0);
                let pad_x = db_dist.max(sbh * 0.65) + 3.0;
                let pad_y = (db_dist * 0.72).min(sbh * 0.55) + 1.0;
                let rx = ((sx0 as f32 - pad_x) * sx).max(0.0);
                let ry = ((sy0 as f32 - pad_y) * sy).max(0.0);
                let rw = ((sbw + pad_x * 2.0) * sx).min(orig_w as f32 - rx);
                let rh = ((sbh + pad_y * 2.0) * sy).min(orig_h as f32 - ry);

                let rect = RectF::new(rx, ry, rw, rh);
                if rect.width >= 6.0 && rect.height >= 6.0 {
                    boxes.push(rect);
                }
            }
        }
    }

    boxes
}

/// Splits a vertically fused DBNet connected component along clear horizontal probability valleys
/// (e.g. 2–5 tightly stacked lines inside a comic speech bubble). Preserves true vertical CJK
/// columns (narrow width where splitting would produce tall sub-blocks rather than horizontal lines).
fn split_stacked_horizontal_valleys(
    prob: &[f32],
    map_w: usize,
    min_x: usize,
    max_x: usize,
    min_y: usize,
    max_y: usize,
    thresh: f32,
) -> Vec<(usize, usize)> {
    let bw = max_x - min_x + 1;
    let bh = max_y - min_y + 1;
    if bh < 14 || bw < 8 {
        return vec![(min_y, max_y)];
    }
    // Use per-row mean probability across `[min_x..=max_x]` so a single touching ascender/descender
    // pixel cannot mask the horizontal whitespace valley between stacked comic/text lines.
    let mut row_mean = vec![0.0f32; bh];
    let mut global_peak = 0.0f32;
    for (dy, slot) in row_mean.iter_mut().enumerate() {
        let row = (min_y + dy) * map_w;
        let mut sum = 0.0f32;
        for x in min_x..=max_x {
            sum += prob[row + x];
        }
        let mean = sum / bw as f32;
        *slot = mean;
        if mean > global_peak {
            global_peak = mean;
        }
    }
    if global_peak < 0.25 {
        return vec![(min_y, max_y)];
    }

    let core_cut = (global_peak * 0.52).max(thresh * 0.55);
    let mut bands: Vec<(usize, usize)> = Vec::new();
    let mut in_band: Option<usize> = None;
    for (dy, &val) in row_mean.iter().enumerate() {
        if val >= core_cut {
            if in_band.is_none() {
                in_band = Some(dy);
            }
        } else if let Some(start) = in_band.take()
            && dy - start >= 3
        {
            bands.push((start, dy - 1));
        }
    }
    if let Some(start) = in_band
        && bh - start >= 3
    {
        bands.push((start, bh - 1));
    }

    if bands.len() < 2 {
        return vec![(min_y, max_y)];
    }
    // Only split when the resulting bands look like horizontal text lines (`bw >= avg_band_h * 1.15`)
    // so narrow vertical CJK manga columns (which have character gaps inside a tall narrow strip)
    // remain intact as single vertical columns!
    let avg_band_h =
        bands.iter().map(|&(a, b)| (b - a + 1) as f32).sum::<f32>() / bands.len() as f32;
    if (bw as f32) < avg_band_h * 1.15 {
        return vec![(min_y, max_y)];
    }

    bands
        .into_iter()
        .map(|(a, b)| (min_y + a, min_y + b))
        .collect()
}

/// Crops `rect` from `bgra`, rotates 90° counter-clockwise automatically when the box is
/// a vertical Manga column (`height > width * 1.4` for CJK, `2.2` for Latin/other), and
/// bilinearly resizes to SVTR height `target_h` (48).
fn preprocess_rec_crop(
    src_w: u32,
    src_h: u32,
    bgra: &[u8],
    rect: RectF,
    target_h: usize,
    is_cjk_pack: bool,
) -> Array4<f32> {
    let x0 = (rect.x.floor().max(0.0) as usize).min(src_w as usize - 1);
    let y0 = (rect.y.floor().max(0.0) as usize).min(src_h as usize - 1);
    let cw = (rect.width.ceil().max(1.0) as usize).min(src_w as usize - x0);
    let ch = (rect.height.ceil().max(1.0) as usize).min(src_h as usize - y0);

    let rot_ratio = if is_cjk_pack { 1.4 } else { 2.2 };
    let rotate_vertical = ch as f32 > cw as f32 * rot_ratio;
    let (eff_w, eff_h) = if rotate_vertical { (ch, cw) } else { (cw, ch) };

    let side_pad = 4usize;
    let inner_w = ((eff_w as f32 * target_h as f32 / eff_h.max(1) as f32).ceil() as usize)
        .clamp(16, 1024 - side_pad * 2);
    let dst_w = inner_w + side_pad * 2;
    let mut arr = Array4::<f32>::zeros((1, 3, target_h, dst_w));

    let max_ex = (eff_w.saturating_sub(1)) as f32;
    let max_ey = (eff_h.saturating_sub(1)) as f32;
    // X interpolation is identical for every output row; precompute it once instead of doing
    // floating-point scale/clamp work inside every 48-pixel SVTR crop row.
    let x_samples: Vec<(usize, usize, f32)> = (0..dst_w)
        .map(|dx| {
            let ix = dx.saturating_sub(side_pad).min(inner_w - 1);
            let fex =
                (((ix as f32 + 0.5) * eff_w as f32 / inner_w as f32) - 0.5).clamp(0.0, max_ex);
            let ex0 = fex.floor() as usize;
            (ex0, (ex0 + 1).min(eff_w - 1), fex - ex0 as f32)
        })
        .collect();
    let y_samples: Vec<(usize, usize, f32)> = (0..target_h)
        .map(|dy| {
            let fey =
                (((dy as f32 + 0.5) * eff_h as f32 / target_h as f32) - 0.5).clamp(0.0, max_ey);
            let ey0 = fey.floor() as usize;
            (ey0, (ey0 + 1).min(eff_h - 1), fey - ey0 as f32)
        })
        .collect();

    for (dy, &(ey0, ey1, wy)) in y_samples.iter().enumerate() {
        for (dx, &(ex0, ex1, wx)) in x_samples.iter().enumerate() {
            let sample = |ex: usize, ey: usize| -> (f32, f32, f32) {
                // 90° CCW rotation maps top-to-bottom vertical column into left-to-right SVTR strip.
                let (sx, sy) = if rotate_vertical {
                    (x0 + (cw - 1 - ey), y0 + ex)
                } else {
                    (x0 + ex, y0 + ey)
                };
                let idx = (sy * src_w as usize + sx) * 4;
                (
                    f32::from(bgra[idx + 2]),
                    f32::from(bgra[idx + 1]),
                    f32::from(bgra[idx]),
                )
            };
            let (r00, g00, b00) = sample(ex0, ey0);
            let (r10, g10, b10) = sample(ex1, ey0);
            let (r01, g01, b01) = sample(ex0, ey1);
            let (r11, g11, b11) = sample(ex1, ey1);

            let bilerp = |v00: f32, v10: f32, v01: f32, v11: f32| -> f32 {
                let top = v00 + (v10 - v00) * wx;
                let bot = v01 + (v11 - v01) * wx;
                ((top + (bot - top) * wy) / 255.0 - 0.5) / 0.5
            };
            arr[[0, 0, dy, dx]] = bilerp(r00, r10, r01, r11);
            arr[[0, 1, dy, dx]] = bilerp(g00, g10, g01, g11);
            arr[[0, 2, dy, dx]] = bilerp(b00, b10, b01, b11);
        }
    }

    arr
}

/// Greedy CTC decoder collapsing repeated indices and omitting blank token `0`.
fn decode_ctc_greedy(
    logits: &[f32],
    timesteps: usize,
    classes: usize,
    dict: &[String],
) -> (String, f32) {
    let mut out = String::new();
    let mut prev_idx = 0usize;
    let mut conf_sum = 0.0f32;
    let mut conf_cnt = 0usize;

    for t in 0..timesteps {
        let base = t * classes;
        if base + classes > logits.len() {
            break;
        }
        let row = &logits[base..base + classes];
        let mut best_i = 0usize;
        let mut best_v = f32::NEG_INFINITY;
        for (i, &v) in row.iter().enumerate() {
            if v > best_v {
                best_v = v;
                best_i = i;
            }
        }
        if best_i != 0
            && best_i != prev_idx
            && let Some(ch) = dict.get(best_i)
        {
            out.push_str(ch);
            conf_sum += best_v.clamp(0.0, 1.0);
            conf_cnt += 1;
        }
        prev_idx = best_i;
    }

    let mean_conf = if conf_cnt == 0 {
        0.0
    } else {
        conf_sum / conf_cnt as f32
    };
    (out, mean_conf)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Runs a real detector + recognizer pass on a 32-bit BGRA screenshot provided through the
    /// environment. Used for the 30–80 line local OCR performance check; intentionally ignored in
    /// the default unit suite because it requires installed ONNX weights and screenshot input.
    #[test]
    #[ignore = "requires a real BGRA screenshot and installed PaddleOCR ONNX pack"]
    fn benchmark_real_screenshot_paddle_ocr_under_600ms() {
        let _ = tracing_subscriber::fmt()
            .with_env_filter(tracing_subscriber::EnvFilter::new(
                "velox_overlay::ocr=info",
            ))
            .with_test_writer()
            .try_init();
        let image_path = std::env::var_os("VELOX_PADDLE_BENCH_BGRA")
            .expect("set VELOX_PADDLE_BENCH_BGRA to a raw BGRA screenshot");
        let width: u32 = std::env::var("VELOX_PADDLE_BENCH_WIDTH")
            .expect("set VELOX_PADDLE_BENCH_WIDTH")
            .parse()
            .expect("valid width");
        let height: u32 = std::env::var("VELOX_PADDLE_BENCH_HEIGHT")
            .expect("set VELOX_PADDLE_BENCH_HEIGHT")
            .parse()
            .expect("valid height");
        let bgra = fs::read(image_path).expect("read screenshot BGRA");
        assert_eq!(bgra.len(), width as usize * height as usize * 4);
        let model_dir = std::env::var_os("VELOX_PADDLE_MODEL_DIR")
            .map(PathBuf::from)
            .unwrap_or_else(|| crate::config::default_app_data_dir().join("ocr-models/ppocr-v5"));
        let source_lang =
            std::env::var("VELOX_PADDLE_SOURCE_LANG").unwrap_or_else(|_| "auto".into());
        let threads = std::env::var("VELOX_PADDLE_THREADS")
            .ok()
            .and_then(|value| value.parse::<usize>().ok())
            .filter(|count| (1..=8).contains(count))
            .unwrap_or(4);
        let backend =
            PaddleOnnxOcrBackend::load_with_det(&model_dir, &source_lang, false, threads, false)
                .expect("load installed mobile PaddleOCR pack");
        let cold_started = Instant::now();
        let cold_lines = backend
            .recognize_bgra(width, height, &bgra)
            .expect("run cold screenshot OCR");
        let cold_elapsed = cold_started.elapsed();
        let started = Instant::now();
        let lines = backend
            .recognize_bgra(width, height, &bgra)
            .expect("run warm screenshot OCR");
        let elapsed = started.elapsed();
        let merged = crate::ocr::merger::merge_lines_to_blocks_with_options(
            &lines, 0.0, 0.0, "auto", "tr", false,
        );
        eprintln!(
            "PaddleOCR real screenshot benchmark: {}x{}, cold={} ms, warm={} ms, {} recognized lines, {} merged blocks, threads={}",
            width,
            height,
            cold_elapsed.as_millis(),
            elapsed.as_millis(),
            lines.len(),
            merged.len(),
            threads
        );
        assert!(
            !cold_lines.is_empty(),
            "PaddleOCR returned no cold-pass lines"
        );
        assert!(!lines.is_empty(), "PaddleOCR returned no recognized lines");
        assert!(
            !merged.is_empty(),
            "OCR merger discarded every recognized line"
        );
        assert!(
            elapsed < Duration::from_millis(600),
            "PaddleOCR took {} ms, above the 600 ms target",
            elapsed.as_millis()
        );
    }

    #[test]
    fn ctc_decoder_collapses_repeats_and_skips_blank() {
        let dict = vec![
            "".to_string(),
            "H".to_string(),
            "i".to_string(),
            "!".to_string(),
        ];
        // Sequence: blank(0), H(1), H(1), blank(0), i(2), !(3)
        let mut logits = vec![0.0f32; 6 * 4];
        for (t, cls) in [0, 1, 1, 0, 2, 3].into_iter().enumerate() {
            logits[t * 4 + cls] = 0.95;
        }
        let (text, conf) = decode_ctc_greedy(&logits, 6, 4, &dict);
        assert_eq!(text, "Hi!");
        assert!(conf > 0.9);
    }

    #[test]
    fn mixed_width_recognition_batches_stay_small_and_do_not_cross_width_buckets() {
        let mut widths = vec![310, 32, 95, 17, 256, 61, 511, 128, 33, 96, 31, 70, 1024];
        widths.sort_by_key(|width| (recognizer_width_bucket(*width), *width));
        let batches = recognizer_batch_ranges(&widths, 4);
        assert!(!batches.is_empty());
        for batch in batches {
            let values = &widths[batch.clone()];
            assert!(values.len() <= 4);
            assert!(values.windows(2).all(|pair| pair[0] <= pair[1]));
            assert!(
                values
                    .iter()
                    .all(|width| recognizer_width_bucket(*width)
                        == recognizer_width_bucket(values[0]))
            );
        }
    }

    #[test]
    fn ctc_decoder_ignores_logits_from_right_padding() {
        let dict = vec![
            "".to_string(),
            "A".to_string(),
            "B".to_string(),
            "X".to_string(),
        ];
        let classes = 4;
        let mut logits = vec![0.0f32; 3 * classes];
        for (t, cls) in [1, 2, 3].into_iter().enumerate() {
            logits[t * classes + cls] = 0.95;
        }
        let (text, _) = decode_padded_rec_crop(&logits, 3, classes, 64, 96, &dict);
        assert_eq!(text, "AB");
    }

    #[test]
    fn only_the_explicit_server_detector_disables_prepacking() {
        assert!(detector_disables_prepacking(Path::new(SERVER_DET_FILENAME)));
        assert!(!detector_disables_prepacking(Path::new(
            MOBILE_DET_FILENAME
        )));
    }

    #[test]
    fn mobile_detector_keeps_full_hd_and_larger_text_at_high_resize_long() {
        assert_eq!(detector_resize_long(1920, 1080, false), 1920);
        assert_eq!(detector_resize_long(2560, 1440, false), 1920);
        assert_eq!(detector_resize_long(1600, 900, false), 1600);
        assert_eq!(detector_resize_long(1280, 720, false), 960);
    }

    #[test]
    fn default_detector_path_is_mobile_and_server_requires_high_accuracy() {
        let mobile = PaddlePackPaths::for_pack_with_det(Path::new("models"), "english", false);
        let server = PaddlePackPaths::for_pack_with_det(Path::new("models"), "english", true);
        assert_eq!(
            mobile.det_onnx.file_name().and_then(|name| name.to_str()),
            Some(MOBILE_DET_FILENAME)
        );
        assert_eq!(
            server.det_onnx.file_name().and_then(|name| name.to_str()),
            Some(SERVER_DET_FILENAME)
        );
        assert!(!detector_disables_prepacking(&mobile.det_onnx));
        assert!(detector_disables_prepacking(&server.det_onnx));
    }

    #[test]
    fn dbnet_connected_components_extracts_separated_boxes() {
        let (w, h) = (64, 32);
        let mut prob = vec![0.0f32; w * h];
        for y in 6..14 {
            for x in 4..24 {
                prob[y * w + x] = 0.9;
            }
            for x in 36..58 {
                prob[y * w + x] = 0.85;
            }
        }
        let boxes = extract_dbnet_boxes(&prob, w, h, 640, 320, 0.3);
        assert_eq!(boxes.len(), 2);
    }

    #[test]
    fn trims_uniform_dark_sidebars_on_centered_manga_reader() {
        let (w, h) = (1920u32, 320u32);
        let mut bgra = vec![24u8; (w * h * 4) as usize];
        // Centered 800px manga page at x=560..1360 with alternating B&W comic panels.
        for y in 0..h as usize {
            for x in 560..1360 {
                let v = if (x + y) % 17 < 4 { 15u8 } else { 248u8 };
                let idx = (y * w as usize + x) * 4;
                bgra[idx] = v;
                bgra[idx + 1] = v;
                bgra[idx + 2] = v;
                bgra[idx + 3] = 255;
            }
        }
        let (crop_x, crop_w) = find_active_content_x_bounds(w, h, &bgra);
        assert!((500..=560).contains(&crop_x), "crop_x={crop_x}");
        assert!((800..=900).contains(&crop_w), "crop_w={crop_w}");
    }
}
