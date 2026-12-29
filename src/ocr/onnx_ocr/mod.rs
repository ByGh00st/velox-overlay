use std::fs;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use ndarray::Array4;
use ort::ep;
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
    /// Resolves PaddleOCR PP-OCRv5 asset paths for `pack_name` using the default mobile detector.
    pub fn for_pack(base_dir: &Path, pack_name: &str) -> Self {
        Self::for_pack_with_det(base_dir, pack_name, false)
    }

    /// Resolves PaddleOCR PP-OCRv5 asset paths for `pack_name` with mobile (`4.6 MB`) or server (`84 MB`) detector.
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

    /// Returns `true` when both the DBNet detector and the language-specific SVTR recognizer + dictionary exist.
    pub fn is_ready(&self) -> bool {
        fs::metadata(&self.det_onnx)
            .map(|m| m.is_file() && m.len() > 500_000)
            .unwrap_or(false)
            && self.is_rec_ready()
    }

    /// Returns `true` when the language-specific SVTR `rec.onnx` and `dict.txt` files are present on disk.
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

/// Ensures the PaddleOCR PP-OCRv5 pack for `source_lang` and chosen detector tier are present and verified.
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
    /// Loads PaddleOCR PP-OCRv5 sessions for `source_lang` using the default lightweight mobile detector.
    pub fn load(
        base_dir: &Path,
        source_lang: &str,
        allow_download: bool,
        intra_threads: usize,
    ) -> Result<Self, OcrError> {
        Self::load_with_det(base_dir, source_lang, allow_download, intra_threads, false)
    }

    /// Loads PaddleOCR PP-OCRv5 metadata and dictionary without eagerly building ONNX sessions
    /// (`0 MB` ONNX RAM until first fallback call; used by [`HybridOcrBackend`]).
    pub fn load_lazy_with_det(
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
        Ok(Self {
            lang_label: format!("ppocr-{det_tag}:{}", paths.pack_name),
            paths,
            intra_threads: intra_threads.clamp(1, 4),
            dict,
            sessions: Mutex::new(None),
        })
    }

    /// Loads PaddleOCR PP-OCRv5 sessions for `source_lang` with selectable mobile or high-accuracy server detector.
    pub fn load_with_det(
        base_dir: &Path,
        source_lang: &str,
        allow_download: bool,
        intra_threads: usize,
        high_accuracy_det: bool,
    ) -> Result<Self, OcrError> {
        let backend = Self::load_lazy_with_det(
            base_dir,
            source_lang,
            allow_download,
            intra_threads,
            high_accuracy_det,
        )?;
        // Eagerly validate session load once on startup and trim transient init pages immediately.
        let init_sessions = backend.build_sessions()?;
        *backend.sessions.lock() = Some(init_sessions);
        Ok(backend)
    }

    fn build_sessions(&self) -> Result<PaddleSessions, OcrError> {
        let env = shared_ort_environment().map_err(|_| OcrError::NoRecognizerAvailable)?;

        // Always run PaddleOCR on bounded-memory CPU EP (`arena_allocator = false`,
        // `disable_prepacking = 1`, `memory_pattern = false`): DirectML allocates ~650–800 MB of
        // D3D12 shader/operator caches across dynamic `(batch, width)` shapes and stalls on shader
        // compilation, whereas bounded CPU EP stays compact (~45–65 MB) and evicts cleanly on idle.
        let build = |file: &Path| -> Result<(Session, bool), OcrError> {
            let cpu_ep = ep::CPU::default().with_arena_allocator(false).build();
            let session = Session::builder(env)
                .map_err(|_| OcrError::NoRecognizerAvailable)?
                .with_execution_providers([cpu_ep])
                .map_err(|_| OcrError::NoRecognizerAvailable)?
                .with_optimization_level(GraphOptimizationLevel::Level3)
                .map_err(|_| OcrError::NoRecognizerAvailable)?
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
                .map_err(|_| OcrError::NoRecognizerAvailable)?
                .with_config_entry("session.disable_prepacking", "1")
                .map_err(|_| OcrError::NoRecognizerAvailable)?
                .commit_from_file(file)
                .map_err(|_| OcrError::NoRecognizerAvailable)?;
            tracing::info!(model = %file.display(), "PaddleOCR session uses low-RAM CPU provider");
            Ok((session, false))
        };

        let is_heavy_server_det = detector_disables_prepacking(&self.paths.det_onnx);
        tracing::info!(
            detector = %self.paths.det_onnx.display(),
            detector_disable_prepacking = true,
            mobile_cpu_arena_enabled = false,
            is_heavy_server_det,
            recognizer = %self.paths.rec_onnx.display(),
            recognizer_disable_prepacking = true,
            "PaddleOCR low-RAM session configuration"
        );
        let (det, _) = build(&self.paths.det_onnx)?;
        let (rec, rec_uses_directml) = build(&self.paths.rec_onnx)?;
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

        // Auto-trim uniform reader margins, then plan overlapping high-resolution DBNet tiles
        // (~1.75x–2.0x effective scale) so 8–12 px text reaches 16–22 px inside DBNet instead of
        // shrinking below its 0.4-shrunk kernel floor at 1.0x.
        let det_preprocessing_started = Instant::now();
        let (crop_x, crop_y, crop_w, crop_h) =
            find_active_content_bounds(width, height, bgra_pixels);
        let is_server_det = self.lang_label.starts_with("ppocr-v5-srv");
        let det_tiles = plan_det_tiles(crop_x, crop_y, crop_w, crop_h, is_server_det);
        let det_in_name = sessions
            .det
            .inputs()
            .first()
            .map(|i| i.name().to_string())
            .unwrap_or_else(|| "x".to_string());

        let mut det_preprocessing_ms = det_preprocessing_started.elapsed().as_millis() as u64;
        let mut det_ms = 0u64;
        let mut box_extraction_ms = 0u64;
        let mut tiled_boxes: Vec<(RectF, usize)> = Vec::new();
        let det_tile_count = det_tiles.len();

        for (tile_idx, tile) in det_tiles.iter().enumerate() {
            let prep_t0 = Instant::now();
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
            det_preprocessing_ms += prep_t0.elapsed().as_millis() as u64;

            let det_t0 = Instant::now();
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
            det_ms += det_t0.elapsed().as_millis() as u64;

            let ext_t0 = Instant::now();
            // Balanced DBNet threshold across super-resolution scales: preserves crisp 8–11 px
            // text while rejecting faint border/illustration speckles that previously yielded ~50%
            // empty_or_low_confidence crops in SVTR recognition.
            let det_thresh = if tile.scale >= 2.0 {
                0.24
            } else if tile.scale >= 1.35 {
                0.26
            } else {
                0.30
            };
            let mut tile_boxes =
                extract_dbnet_boxes(&prob_map, det_w, det_h, tile.w, tile.h, det_thresh);
            offset_boxes_to_frame(&mut tile_boxes, tile.x, tile.y);
            for rect in tile_boxes {
                tiled_boxes.push((rect, tile_idx));
            }
            box_extraction_ms += ext_t0.elapsed().as_millis() as u64;
        }

        let merge_t0 = Instant::now();
        let boxes = if det_tile_count > 1 {
            merge_tiled_det_boxes(tiled_boxes)
        } else {
            tiled_boxes.into_iter().map(|(r, _)| r).collect()
        };
        box_extraction_ms += merge_t0.elapsed().as_millis() as u64;
        let detected_box_count = boxes.len();
        if boxes.is_empty() {
            tracing::info!(
                det_ms,
                det_tiles = det_tile_count,
                detections = 0,
                "PaddleOCR detector completed"
            );
            return Ok(Vec::new());
        }

        // 2. Batched SVTR recognition in width-bucketed micro-batches; this bounds right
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
        let mut skipped_low_signal_crops = 0usize;
        let mut prepared: Vec<(RectF, Array4<f32>)> = Vec::with_capacity(boxes.len().min(384));
        for rect in boxes
            .into_iter()
            .filter(|r| r.width >= 6.0 && r.height >= 6.0 && r.width * r.height >= 42.0)
            .take(384)
        {
            let small = rect.height < 24.0;
            let (pad_x, pad_y) = if small {
                (
                    (rect.height * 0.26).clamp(2.5, 4.5),
                    (rect.height * 0.14).clamp(1.0, 2.4),
                )
            } else {
                (2.5, 0.8)
            };
            let crop = preprocess_rec_crop(
                width,
                height,
                bgra_pixels,
                rect,
                48,
                is_cjk_pack,
                pad_x,
                pad_y,
                small,
            );
            if !crop_has_text_signal(&crop) {
                skipped_low_signal_crops += 1;
                continue;
            }
            prepared.push((rect, crop));
        }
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
        let mut small_retry_rects = Vec::new();
        let mut padding_fraction_sum = 0.0f32;
        for range in rec_batch_ranges {
            let chunk = &prepared[range];
            let bsz = chunk.len();
            let raw_max_w = chunk.iter().map(|(_, c)| c.shape()[3]).max().unwrap_or(16);
            // Quantize padded width to 32 px multiples so DirectML reuses compiled graph caches
            // instead of recompiling shaders for every unique pixel width (`137`, `143`, `219`...).
            let max_w = raw_max_w.div_ceil(32).saturating_mul(32).max(32);
            let min_w = chunk
                .iter()
                .map(|(_, c)| c.shape()[3])
                .min()
                .unwrap_or(raw_max_w);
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
                        // Edge-replicate rightmost column instead of mid-gray zero padding so
                        // SVTR does not invent trailing garbage or depress short-line confidence.
                        let edge = if cw > 0 {
                            crop[[0, ch, y, cw - 1]]
                        } else {
                            0.0
                        };
                        for x in cw..max_w {
                            batch_arr[[bi, ch, y, x]] = edge;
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
                    let has_cjk = trimmed.chars().any(|c| {
                        ('\u{3040}'..='\u{30FF}').contains(&c)
                            || ('\u{4E00}'..='\u{9FFF}').contains(&c)
                            || ('\u{AC00}'..='\u{D7AF}').contains(&c)
                    });
                    let min_conf = if is_short_comic_lettering(trimmed) {
                        0.20
                    } else if has_cjk && alnum_count >= 1 {
                        0.28
                    } else if rect.height < 18.0 && alnum_count >= 2 {
                        0.24
                    } else if alnum_count >= 2 {
                        0.35
                    } else {
                        0.50
                    };
                    if mean_conf >= min_conf && !trimmed.is_empty() {
                        lines.push(OcrLine {
                            text,
                            rect: *rect,
                            words: Vec::new(),
                        });
                    } else {
                        low_confidence_or_empty += 1;
                        let aspect = rect.width.max(rect.height) / rect.width.min(rect.height).max(1.0);
                        if aspect <= 22.0 {
                            small_retry_rects.push(*rect);
                        }
                    }
                }
            } else {
                invalid_outputs += 1;
            }
        }

        // Stylized comic lettering, dark narration boxes (white text on black), fine print, and
        // upright vertical CJK columns frequently fail Pass 1 (due to tight borders, inverted
        // dark-bubble polarity, or 90°-CCW glyph rotation). Batch up to 64 targeted retries with
        // adaptive polarity inversion (dark bubbles -> black-on-white) + wider margin padding,
        // and try unrotated orientation for tall CJK crops.
        let small_retry_count = small_retry_rects.len().min(64);
        if small_retry_count > 0 {
            let mut retry_prepared: Vec<(RectF, Array4<f32>)> = Vec::with_capacity(small_retry_count);
            for rect in small_retry_rects.into_iter().take(small_retry_count) {
                let dark_bg = crop_has_dark_background(width, height, bgra_pixels, rect);
                let is_tall_cjk = is_cjk_pack && rect.height > rect.width * 1.4;
                let crop = preprocess_rec_crop_ex(
                    width,
                    height,
                    bgra_pixels,
                    rect,
                    48,
                    is_cjk_pack,
                    4.0,
                    2.5,
                    true,
                    dark_bg,
                    is_tall_cjk,
                );
                retry_prepared.push((rect, crop));
            }
            retry_prepared.sort_by_key(|(_, crop)| {
                let w = crop.shape()[3];
                (recognizer_width_bucket(w), w)
            });
            let retry_widths: Vec<usize> =
                retry_prepared.iter().map(|(_, c)| c.shape()[3]).collect();
            let retry_ranges = recognizer_batch_ranges(&retry_widths, rec_batch_size);
            for range in retry_ranges {
                let chunk = &retry_prepared[range];
                let bsz = chunk.len();
                let raw_max_w = chunk.iter().map(|(_, c)| c.shape()[3]).max().unwrap_or(32);
                let max_w = raw_max_w.div_ceil(32).saturating_mul(32).max(32);
                let mut batch_arr = Array4::<f32>::zeros((bsz, 3, 48, max_w));
                for (bi, (_, crop)) in chunk.iter().enumerate() {
                    let cw = crop.shape()[3];
                    for ch in 0..3 {
                        for y in 0..48 {
                            for x in 0..cw {
                                batch_arr[[bi, ch, y, x]] = crop[[0, ch, y, x]];
                            }
                            let edge = if cw > 0 { crop[[0, ch, y, cw - 1]] } else { 0.0 };
                            for x in cw..max_w {
                                batch_arr[[bi, ch, y, x]] = edge;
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
                        tracing::debug!(%error, batch = bsz, "PaddleOCR small crop retry batch failed");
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
                        let (text, confidence) = decode_padded_rec_crop(
                            &logits[start..start + stride],
                            timesteps,
                            classes,
                            crop.shape()[3],
                            max_w,
                            &self.dict,
                        );
                        let trimmed = text.trim();
                        let alnum = trimmed.chars().filter(|c| c.is_alphanumeric()).count();
                        if !trimmed.is_empty() && alnum >= 1 && confidence >= 0.22 {
                            lines.push(OcrLine {
                                text: trimmed.to_string(),
                                rect: *rect,
                                words: Vec::new(),
                            });
                            low_confidence_or_empty = low_confidence_or_empty.saturating_sub(1);
                        }
                    }
                } else {
                    invalid_outputs += 1;
                }
            }
        }

        tracing::info!(
            det_ms,
            det_tiles = det_tile_count,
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
            skipped_low_signal_crops,
            small_crop_retries = small_retry_count,
            mean_padding_fraction = padding_fraction_sum / rec_runs.max(1) as f32,
            batch_size = rec_batch_size,
            "PaddleOCR recognition completed"
        );
        drop(guard);
        trim_process_working_set();

        Ok(lines)
    }
}

/// Fast WinRT pass with on-demand lazy PaddleOCR assistance ONLY when WinRT fails or returns
/// sparse results (e.g. stylized manga, missing Windows OCR packs, or game HUDs).
pub struct HybridOcrBackend {
    winrt: crate::ocr::winrt::WinRtOcrBackend,
    paddle: PaddleOnnxOcrBackend,
}

impl HybridOcrBackend {
    /// Initializes WinRT OCR and lazily validates PaddleOCR PP-OCRv5 (`0 MB` Paddle RAM until needed).
    pub fn load(
        model_dir: &Path,
        source_lang: &str,
        target_lang: &str,
        preferred_ocr_lang: &str,
        intra_threads: usize,
        high_accuracy_det: bool,
    ) -> Result<Self, OcrError> {
        let winrt = crate::ocr::winrt::WinRtOcrBackend::new_for_pair(
            source_lang,
            target_lang,
            preferred_ocr_lang,
        )?;
        let paddle = PaddleOnnxOcrBackend::load_lazy_with_det(
            model_dir,
            source_lang,
            false,
            intra_threads,
            high_accuracy_det,
        )?;
        Ok(Self { winrt, paddle })
    }

    fn recognize_hybrid(
        &self,
        width: u32,
        height: u32,
        pixels: &[u8],
        dpi_scale: f32,
        targeted: bool,
    ) -> Result<Vec<OcrLine>, OcrError> {
        // Run fast native WinRT OCR first (15-35 ms, 0 MB extra RAM).
        let mut lines = self
            .winrt
            .recognize_bgra_adaptive(width, height, pixels, dpi_scale, targeted)?;

        // Only invoke heavy tiled PaddleOCR ONNX when WinRT returned sparse/empty results (< 3
        // substantive lines). On standard web pages, books, and UIs where WinRT already succeeded,
        // skipping PaddleOCR avoids ~2.5 s latency, ~500+ MB memory churn, and sans-serif OCR
        // corrupting thin serif glyphs (`was` -> `vvas`, `who` -> `vho`, `marriage` -> `mamage`).
        let winrt_substantive = lines
            .iter()
            .filter(|l| l.text.chars().filter(|c| c.is_alphanumeric()).count() >= 4)
            .count();
        if winrt_substantive >= 3 {
            return Ok(lines);
        }

        let paddle_lines = self.paddle.recognize_bgra(width, height, pixels)?;
        for candidate in paddle_lines {
            if candidate.text.trim().is_empty() {
                continue;
            }
            let overlapping_idx = lines.iter().position(|existing| {
                existing.rect.intersection(candidate.rect).is_some_and(|i| {
                    let min_area = existing.rect.area().min(candidate.rect.area()).max(1.0);
                    i.area() / min_area >= 0.45
                })
            });
            match overlapping_idx {
                None => lines.push(candidate),
                Some(idx) => {
                    // Never overwrite clean WinRT text (`>= 4` alnum chars); only upgrade tiny
                    // 1-2 character WinRT fragments.
                    let winrt_meaningful = lines[idx]
                        .text
                        .chars()
                        .filter(|c| c.is_alphanumeric())
                        .count();
                    let paddle_meaningful = candidate
                        .text
                        .chars()
                        .filter(|c| c.is_alphanumeric())
                        .count();
                    if winrt_meaningful <= 2 && paddle_meaningful > winrt_meaningful {
                        lines[idx] = candidate;
                    }
                }
            }
        }
        lines.sort_by(|a, b| {
            a.rect
                .y
                .total_cmp(&b.rect.y)
                .then(a.rect.x.total_cmp(&b.rect.x))
        });
        Ok(lines)
    }
}

impl OcrBackend for HybridOcrBackend {
    fn language_tag(&self) -> &str {
        self.winrt.language_tag()
    }

    fn recognize_bgra(
        &self,
        width: u32,
        height: u32,
        pixels: &[u8],
    ) -> Result<Vec<OcrLine>, OcrError> {
        self.recognize_hybrid(width, height, pixels, 1.0, false)
    }

    fn recognize_bgra_adaptive(
        &self,
        width: u32,
        height: u32,
        pixels: &[u8],
        dpi_scale: f32,
        targeted: bool,
    ) -> Result<Vec<OcrLine>, OcrError> {
        self.recognize_hybrid(width, height, pixels, dpi_scale, targeted)
    }

    fn maybe_unload_if_idle(&self, idle_limit: Duration) -> bool {
        self.paddle.maybe_unload_if_idle(idle_limit)
    }
}

fn configured_rec_batch_size(rec_uses_directml: bool) -> usize {
    #[cfg(test)]
    {
        std::env::var("VELOX_PADDLE_REC_BATCH")
            .ok()
            .and_then(|value| value.parse::<usize>().ok())
            .filter(|size| (1..=64).contains(size))
            .unwrap_or(if rec_uses_directml { 64 } else { 24 })
    }
    #[cfg(not(test))]
    if rec_uses_directml { 64 } else { 24 }
}

#[inline]
fn detector_disables_prepacking(path: &Path) -> bool {
    path.file_name()
        .and_then(|n| n.to_str())
        .is_some_and(|n| n == SERVER_DET_FILENAME)
}

#[cfg(test)]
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


mod postprocess;
mod preprocess;
#[cfg(test)]
mod tests;

pub(crate) use self::postprocess::{extract_dbnet_boxes, merge_tiled_det_boxes};
use self::postprocess::{decode_padded_rec_crop, is_short_comic_lettering};
#[cfg(test)]
use self::postprocess::decode_ctc_greedy;
pub(crate) use self::preprocess::{
    find_active_content_bounds, plan_det_tiles, preprocess_det_bgra_tile,
};
use self::preprocess::{
    crop_has_dark_background, crop_has_text_signal, offset_boxes_to_frame, preprocess_rec_crop,
    preprocess_rec_crop_ex, recognizer_batch_ranges, recognizer_width_bucket,
};
#[cfg(test)]
use self::preprocess::find_active_content_x_bounds;
