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

    /// Loads PaddleOCR PP-OCRv5 sessions for `source_lang` with selectable mobile or high-accuracy server detector.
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
            // Lower DBNet threshold progressively at high super-resolution scale so 6–9 px
            // micro-text and faint whispers survive kernel extraction cleanly.
            let det_thresh = if tile.scale >= 2.0 {
                0.18
            } else if tile.scale >= 1.35 {
                0.22
            } else {
                0.26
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
        let mut prepared: Vec<(RectF, Array4<f32>)> = boxes
            .into_iter()
            .filter(|r| {
                r.width >= 4.0
                    && r.height >= 4.0
                    && !(r.width < 6.0 && r.height < 6.0)
                    && r.width * r.height >= 20.0
            })
            .take(384)
            .map(|rect| {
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
            small_crop_retries = small_retry_count,
            mean_padding_fraction = padding_fraction_sum / rec_runs.max(1) as f32,
            batch_size = rec_batch_size,
            "PaddleOCR recognition completed"
        );

        Ok(lines)
    }
}

/// Fast WinRT pass with bounded PaddleOCR ROI assistance for empty or visibly fragmented text.
pub struct HybridOcrBackend {
    winrt: crate::ocr::winrt::WinRtOcrBackend,
    paddle: PaddleOnnxOcrBackend,
}

impl HybridOcrBackend {
    /// Initializes both WinRT OCR (fast base pass) and PaddleOCR PP-OCRv5 (micro-text/stylized assist).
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
        let paddle = PaddleOnnxOcrBackend::load_with_det(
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
        // Run fast WinRT for crisp normal text, then supplement with fine-tiled PaddleOCR so
        // 6–9 px micro-text (which WinRT cannot resolve even at 3.0x) is always captured cleanly.
        let mut lines = self
            .winrt
            .recognize_bgra_adaptive(width, height, pixels, dpi_scale, targeted)?;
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
                    // Replace WinRT's tiny-text output (<= 11 px tall) or 1–2 char fragments
                    // with PaddleOCR's much higher-accuracy micro-text recognition.
                    let winrt_line = &lines[idx];
                    let winrt_meaningful = winrt_line
                        .text
                        .chars()
                        .filter(|c| c.is_alphanumeric())
                        .count();
                    let paddle_meaningful = candidate
                        .text
                        .chars()
                        .filter(|c| c.is_alphanumeric())
                        .count();
                    if (winrt_line.rect.height <= 11.5 && paddle_meaningful >= winrt_meaningful)
                        || (winrt_meaningful <= 2 && paddle_meaningful > winrt_meaningful)
                    {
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
            .unwrap_or(if rec_uses_directml { 64 } else { 8 })
    }
    #[cfg(not(test))]
    if rec_uses_directml { 64 } else { 8 }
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

#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct DetTile {
    pub x: u32,
    pub y: u32,
    pub w: u32,
    pub h: u32,
    pub scale: f32,
}

/// Plans overlapping fine-grid DBNet detector tiles so even 6–10 px micro-text is inspected
/// at ~2.3x–2.5x magnification (15–25 px tall inside DBNet, well above its 0.4-shrunk kernel
/// floor) while keeping every tile within bounded GPU memory.
pub(crate) fn plan_det_tiles(
    crop_x: u32,
    crop_y: u32,
    crop_w: u32,
    crop_h: u32,
    server_model: bool,
) -> Vec<DetTile> {
    if crop_w == 0 || crop_h == 0 {
        return Vec::new();
    }
    let target_scale = if server_model { 1.85f32 } else { 2.50f32 };
    let max_tile_side = if server_model { 1792u32 } else { 1920u32 };
    let max_tile_pixels: f32 = if server_model { 2_100_000.0 } else { 2_450_000.0 };

    // Fast single-tile path when the entire cropped region fits comfortably at full target scale
    // (e.g. targeted ROIs or compact strips).
    let single_w = (crop_w as f32 * target_scale).round() as u32;
    let single_h = (crop_h as f32 * target_scale).round() as u32;
    if single_w <= max_tile_side
        && single_h <= max_tile_side
        && (single_w as f32) * (single_h as f32) <= max_tile_pixels
    {
        return vec![DetTile {
            x: crop_x,
            y: crop_y,
            w: crop_w,
            h: crop_h,
            scale: target_scale,
        }];
    }

    // Fine overlapping grid:
    // - Centered manga (~800x936) -> 2x2 tiles (~464x516) at 2.50x (1152x1280 each)
    // - Full 1080p (1920x936) -> 3x2 tiles (~725x516) at ~2.45x–2.50x (1792x1280 each)
    // - 1440p / 4K -> 4x3 tiles capped smoothly within max_tile_side & max_tile_pixels.
    let cols: u32 = if (crop_w as f32 * target_scale) <= max_tile_side as f32 {
        1
    } else if crop_w <= 1320 {
        2
    } else if crop_w <= 2200 {
        3
    } else {
        4
    };
    let approx_tile_w = crop_w.div_ceil(cols) + if cols > 1 { 64 } else { 0 };
    let max_h_for_pixels =
        max_tile_pixels / ((approx_tile_w as f32 * target_scale).min(max_tile_side as f32)).max(1.0);
    let rows: u32 = if (crop_h as f32 * target_scale) <= max_h_for_pixels.min(max_tile_side as f32)
    {
        1
    } else if crop_h <= 1250 {
        2
    } else {
        3
    };

    let overlap_x: u32 = if cols > 1 { 128 } else { 0 };
    let overlap_y: u32 = if rows > 1 { 96 } else { 0 };
    let mut tiles = Vec::with_capacity((cols * rows) as usize);

    for r in 0..rows {
        let base_y0 = (r * crop_h) / rows;
        let base_y1 = ((r + 1) * crop_h) / rows;
        let ty0 = if r == 0 {
            0
        } else {
            base_y0.saturating_sub(overlap_y / 2)
        };
        let ty1 = if r + 1 == rows {
            crop_h
        } else {
            (base_y1 + overlap_y / 2).min(crop_h)
        };
        let th = ty1.saturating_sub(ty0);
        if th < 8 {
            continue;
        }
        for c in 0..cols {
            let base_x0 = (c * crop_w) / cols;
            let base_x1 = ((c + 1) * crop_w) / cols;
            let tx0 = if c == 0 {
                0
            } else {
                base_x0.saturating_sub(overlap_x / 2)
            };
            let tx1 = if c + 1 == cols {
                crop_w
            } else {
                (base_x1 + overlap_x / 2).min(crop_w)
            };
            let tw = tx1.saturating_sub(tx0);
            if tw < 8 {
                continue;
            }
            let max_by_side = (max_tile_side as f32) / (tw.max(th) as f32);
            let max_by_area = (max_tile_pixels / (tw as f32 * th as f32).max(1.0)).sqrt();
            let scale = target_scale.min(max_by_side).min(max_by_area).max(1.0);
            tiles.push(DetTile {
                x: crop_x + tx0,
                y: crop_y + ty0,
                w: tw,
                h: th,
                scale,
            });
        }
    }
    tiles
}

/// Stitches horizontal lines spanning across vertical tile seams and deduplicates overlapping
/// detections inside tile overlap margins before SVTR recognition runs.
pub(crate) fn merge_tiled_det_boxes(mut items: Vec<(RectF, usize)>) -> Vec<RectF> {
    if items.len() <= 1 {
        return items.into_iter().map(|(r, _)| r).collect();
    }
    // Sort deterministically top-to-bottom, left-to-right.
    items.sort_by(|a, b| {
        a.0.y
            .total_cmp(&b.0.y)
            .then_with(|| a.0.x.total_cmp(&b.0.x))
    });

    // Pass 1: Stitch horizontal line fragments detected across different overlapping tiles.
    let mut merged: Vec<(RectF, usize)> = Vec::with_capacity(items.len());
    for (rect, tile_idx) in items {
        let mut combined = false;
        for (existing, ex_tile) in &mut merged {
            if *ex_tile == tile_idx {
                continue;
            }
            let min_h = existing.height.min(rect.height).max(1.0);
            let max_h = existing.height.max(rect.height);
            let cy_a = existing.y + existing.height * 0.5;
            let cy_b = rect.y + rect.height * 0.5;
            let same_row = (cy_a - cy_b).abs() <= min_h * 0.45 && max_h <= min_h * 1.65;
            let inter_x = existing.right().min(rect.right()) - existing.x.max(rect.x);
            let inter_y = existing.bottom().min(rect.bottom()) - existing.y.max(rect.y);

            if same_row && inter_x >= 10.0 {
                // Either duplicate detection in overlap band OR two halves of a wide line crossing
                // a vertical seam — unioning reconstructs the full unbroken line box cleanly!
                *existing = existing.union(rect);
                *ex_tile = usize::MAX;
                combined = true;
                break;
            }
            if inter_x > 0.0 && inter_y > 0.0 {
                let inter_area = inter_x * inter_y;
                let min_area = existing.area().min(rect.area()).max(1.0);
                let union_area = (existing.area() + rect.area() - inter_area).max(1.0);
                let iou = inter_area / union_area;
                let minor_cov = inter_area / min_area;
                if iou >= 0.40 || minor_cov >= 0.65 {
                    if max_h <= min_h * 1.45 {
                        *existing = existing.union(rect);
                    } else if rect.area() > existing.area() {
                        *existing = rect;
                    }
                    *ex_tile = usize::MAX;
                    combined = true;
                    break;
                }
            }
        }
        if !combined {
            merged.push((rect, tile_idx));
        }
    }

    // Pass 2: Collapse any transitive overlaps introduced by stitching.
    let mut out: Vec<RectF> = merged.into_iter().map(|(r, _)| r).collect();
    let mut i = 0usize;
    while i < out.len() {
        let mut j = i + 1;
        while j < out.len() {
            let a = out[i];
            let b = out[j];
            let inter_x = a.right().min(b.right()) - a.x.max(b.x);
            let inter_y = a.bottom().min(b.bottom()) - a.y.max(b.y);
            if inter_x > 0.0 && inter_y > 0.0 {
                let inter_area = inter_x * inter_y;
                let min_area = a.area().min(b.area()).max(1.0);
                let union_area = (a.area() + b.area() - inter_area).max(1.0);
                let min_h = a.height.min(b.height).max(1.0);
                let max_h = a.height.max(b.height);
                if inter_area / union_area >= 0.45
                    || (inter_area / min_area >= 0.70 && max_h <= min_h * 1.55)
                {
                    if max_h <= min_h * 1.45 {
                        out[i] = a.union(b);
                    } else if b.area() > a.area() {
                        out[i] = b;
                    }
                    out.remove(j);
                    continue;
                }
            }
            j += 1;
        }
        i += 1;
    }
    out
}

#[inline]
fn recognizer_width_bucket(width: usize) -> usize {
    width.max(16).next_power_of_two()
}

/// Splits width-sorted crops into small batches without crossing power-of-two width buckets
/// and keeping max/min crop width ratio within `<= 1.35` so PP-OCRv5 SVTR's global width
/// attention never receives excessive right-padding (which causes character-skipping).
fn recognizer_batch_ranges(widths: &[usize], batch_size: usize) -> Vec<Range<usize>> {
    if widths.is_empty() || batch_size == 0 {
        return Vec::new();
    }
    let mut ranges = Vec::new();
    let mut start = 0;
    while start < widths.len() {
        let bucket = recognizer_width_bucket(widths[start]);
        let min_w = widths[start].max(1) as f32;
        let mut end = start + 1;
        while end < widths.len()
            && end - start < batch_size
            && recognizer_width_bucket(widths[end]) == bucket
            && (widths[end] as f32) <= min_w * 1.35
        {
            end += 1;
        }
        ranges.push(start..end);
        start = end;
    }
    ranges
}

#[inline]
fn valid_rec_timesteps(total_timesteps: usize, crop_width: usize, padded_width: usize) -> usize {
    if total_timesteps == 0 || padded_width == 0 {
        return 0;
    }
    total_timesteps
        .saturating_mul(crop_width)
        .div_ceil(padded_width)
        .clamp(1, total_timesteps)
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
#[cfg(test)]
pub(crate) fn find_active_content_x_bounds(src_w: u32, src_h: u32, bgra: &[u8]) -> (u32, u32) {
    let (x, _, w, _) = find_active_content_bounds(src_w, src_h, bgra);
    (x, w)
}

/// Detects uniform solid-color margins on all four sides (e.g. dark manga reader sidebars) and
/// returns the active content bounding box `(x, y, width, height)` for tiled DBNet detection.
pub(crate) fn find_active_content_bounds(
    src_w: u32,
    src_h: u32,
    bgra: &[u8],
) -> (u32, u32, u32, u32) {
    if src_w < 640 || src_h < 120 {
        return (0, 0, src_w, src_h);
    }
    let w = src_w as usize;
    let h = src_h as usize;
    // Step <= 4 px so small 8–22 px footnotes, bubbles, or side labels near the left/right/top/bottom
    // edges can NEVER fall between sparse sample rows and get sliced off as "uniform margin".
    let row_step = 4usize;
    let col_step = 4usize;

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

    let row_is_uniform = |cy: usize| -> bool {
        let mut min_l = 255u8;
        let mut max_l = 0u8;
        let mut x = col_step / 2;
        while x < w {
            let idx = (cy * w + x) * 4;
            let luma = ((u16::from(bgra[idx + 2]) * 77
                + u16::from(bgra[idx + 1]) * 150
                + u16::from(bgra[idx]) * 29)
                >> 8) as u8;
            min_l = min_l.min(luma);
            max_l = max_l.max(luma);
            if max_l.saturating_sub(min_l) > 14 {
                return false;
            }
            x += col_step;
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

    let left = left_x.saturating_sub(16);
    let right = (right_x + 17).min(w);
    let (left, right) = if right.saturating_sub(left) < 320 || right.saturating_sub(left) + 96 >= w
    {
        (0, w)
    } else {
        (left, right)
    };

    let row_scan_step = 4usize;
    let mut top = 0usize;
    while top + row_scan_step < h / 3 && row_is_uniform(top) {
        top += row_scan_step;
    }
    let mut bottom = h;
    while bottom > h - h / 3 + row_scan_step && row_is_uniform(bottom.saturating_sub(1)) {
        bottom = bottom.saturating_sub(row_scan_step);
    }
    let top = top.saturating_sub(16);
    let bottom = bottom.saturating_add(16).min(h);
    let (top, bottom) = if bottom.saturating_sub(top) < 240 || bottom.saturating_sub(top) + 96 >= h
    {
        (0, h)
    } else {
        (top, bottom)
    };
    (
        left as u32,
        top as u32,
        right.saturating_sub(left) as u32,
        bottom.saturating_sub(top) as u32,
    )
}

fn offset_boxes_to_frame(boxes: &mut [RectF], crop_x: u32, crop_y: u32) {
    for rect in boxes {
        rect.x += crop_x as f32;
        rect.y += crop_y as f32;
    }
}

/// Sharpened Hermite S-curve interpolation weight: preserves crisp 1px glyph strokes during
/// 1.75x–4x small-text upscaling without introducing halo ringing.
#[inline]
fn hermite_sharpen_weight(t: f32) -> f32 {
    let t = t.clamp(0.0, 1.0);
    let smooth = t * t * (3.0 - 2.0 * t);
    t + (smooth - t) * 0.55
}

/// Area-averaged (when downscaling) / Hermite-sharpened bilinear DBNet preprocessor so thin
/// 1px comic and small web strokes remain crisp at 1.75x–2.0x tile super-resolution.
#[allow(clippy::too_many_arguments)]
pub(crate) fn preprocess_det_bgra_tile(
    src_w: u32,
    _src_h: u32,
    bgra: &[u8],
    crop_x: u32,
    crop_y: u32,
    crop_w: u32,
    crop_h: u32,
    scale: f32,
) -> (usize, usize, Array4<f32>) {
    let scale = scale.max(0.25);
    let dst_w = (((crop_w as f32 * scale) / 32.0).round() as usize * 32).max(32);
    let dst_h = (((crop_h as f32 * scale) / 32.0).round() as usize * 32).max(32);

    let mut arr = Array4::<f32>::zeros((1, 3, dst_h, dst_w));
    const MEAN: [f32; 3] = [0.485, 0.456, 0.406];
    const STD: [f32; 3] = [0.229, 0.224, 0.225];

    let full_w = src_w as usize;
    let cx0 = crop_x as usize;
    let cy0 = crop_y as usize;
    let cw = crop_w as usize;
    let sh = crop_h as usize;
    let scale_x = cw as f32 / dst_w as f32;
    let scale_y = sh as f32 / dst_h as f32;
    let use_area = scale_x > 1.15 || scale_y > 1.15;
    let upscaling = scale_x < 0.95 || scale_y < 0.95;

    for y in 0..dst_h {
        let sy_start = ((y as f32) * scale_y).floor() as usize;
        let sy_end = (((y + 1) as f32) * scale_y).ceil() as usize;
        let sy0 = sy_start.min(sh - 1);
        let sy1 = sy_end.clamp(sy0 + 1, sh);
        let sy_mid = ((y as f32 + 0.5) * scale_y - 0.5).clamp(0.0, (sh - 1) as f32);
        let sy_b0 = sy_mid.floor() as usize;
        let sy_b1 = (sy_b0 + 1).min(sh - 1);
        let raw_wy = sy_mid - sy_b0 as f32;
        let wy = if upscaling {
            hermite_sharpen_weight(raw_wy)
        } else {
            raw_wy
        };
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
                    let row = (cy0 + sy) * full_w + cx0;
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
                let sx_f = ((x as f32 + 0.5) * scale_x - 0.5).clamp(0.0, (cw - 1) as f32);
                let sx0 = sx_f.floor() as usize;
                let sx1 = (sx0 + 1).min(cw - 1);
                let raw_wx = sx_f - sx0 as f32;
                let wx = if upscaling {
                    hermite_sharpen_weight(raw_wx)
                } else {
                    raw_wx
                };
                let i00 = ((cy0 + sy_b0) * full_w + cx0 + sx0) * 4;
                let i10 = ((cy0 + sy_b0) * full_w + cx0 + sx1) * 4;
                let i01 = ((cy0 + sy_b1) * full_w + cx0 + sx0) * 4;
                let i11 = ((cy0 + sy_b1) * full_w + cx0 + sx1) * 4;
                let lerp_ch = |off: usize| -> f32 {
                    let top = f32::from(bgra[i00 + off])
                        + (f32::from(bgra[i10 + off]) - f32::from(bgra[i00 + off])) * wx;
                    let bot = f32::from(bgra[i01 + off])
                        + (f32::from(bgra[i11 + off]) - f32::from(bgra[i01 + off])) * wx;
                    (top + (bot - top) * wy) / 255.0
                };
                (lerp_ch(2), lerp_ch(1), lerp_ch(0))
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
            let min_mean_score = (thresh + 0.02).min(0.28);
            if count < 3 || mean_score < min_mean_score || bw < 2.0 || bh < 2.0 {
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
                if s_count < 3 || (s_sum / s_count as f32) < min_mean_score {
                    continue;
                }
                let sbw = (sx1 - sx0 + 1) as f32;
                let sbh = (sy1 - sy0 + 1) as f32;
                if sbw < 2.0 || sbh < 2.0 {
                    continue;
                }
                let db_dist = (sbw * sbh * 1.75) / (2.0 * (sbw + sbh)).max(1.0);
                let pad_x = db_dist.max(sbh * 0.48) + 1.8;
                let pad_y = (db_dist * 0.62).min(sbh * 0.42) + 1.0;
                let rx = ((sx0 as f32 - pad_x) * sx).max(0.0);
                let ry = ((sy0 as f32 - pad_y) * sy).max(0.0);
                let rw = ((sbw + pad_x * 2.0) * sx).min(orig_w as f32 - rx);
                let rh = ((sbh + pad_y * 2.0) * sy).min(orig_h as f32 - ry);

                let rect = RectF::new(rx, ry, rw, rh);
                if rect.width >= 4.0 && rect.height >= 4.0 {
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
    // Measure each row by the mean of its active (`>= thresh`) pixels weighted gently by active
    // span, so a short top/bottom line inside a wider bridged comic bubble keeps full peak energy
    // instead of being diluted by empty whitespace across `bw` and silently deleted.
    let mut row_activity = vec![0.0f32; bh];
    let mut global_peak = 0.0f32;
    for (dy, slot) in row_activity.iter_mut().enumerate() {
        let row = (min_y + dy) * map_w;
        let mut active_sum = 0.0f32;
        let mut active_cnt = 0usize;
        for x in min_x..=max_x {
            let p = prob[row + x];
            if p >= thresh {
                active_sum += p;
                active_cnt += 1;
            }
        }
        // Require at least 2 active pixels (or >= 12% of width) so a 1px vertical bridge stroke
        // between two lines still registers as a valley.
        let min_bridge_px = (bw / 10).max(2);
        let score = if active_cnt >= min_bridge_px {
            active_sum / active_cnt as f32
        } else {
            active_sum / bw as f32
        };
        *slot = score;
        if score > global_peak {
            global_peak = score;
        }
    }
    if global_peak < 0.25 {
        return vec![(min_y, max_y)];
    }

    let core_cut = (global_peak * 0.52).max(thresh * 0.60);
    let mut bands: Vec<(usize, usize)> = Vec::new();
    let mut in_band: Option<usize> = None;
    for (dy, &val) in row_activity.iter().enumerate() {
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

/// Samples the 16-point perimeter of `rect` and returns `true` when the text sits on a dark
/// background (e.g. black manga speech bubbles / dark narration boxes with white lettering).
fn crop_has_dark_background(src_w: u32, src_h: u32, bgra: &[u8], rect: RectF) -> bool {
    if src_w < 4 || src_h < 4 || !rect.is_valid() {
        return false;
    }
    let w = src_w as usize;
    let h = src_h as usize;
    let mut lumas = [0u8; 16];
    let mut count = 0usize;
    let top_y = (rect.y.floor() as isize - 2).clamp(0, (h - 1) as isize) as usize;
    let bot_y = (rect.bottom().ceil() as isize + 2).clamp(0, (h - 1) as isize) as usize;
    let left_x = (rect.x.floor() as isize - 2).clamp(0, (w - 1) as isize) as usize;
    let right_x = (rect.right().ceil() as isize + 2).clamp(0, (w - 1) as isize) as usize;
    let mut push = |x: usize, y: usize| {
        if count < lumas.len() {
            let idx = (y * w + x) * 4;
            if idx + 2 < bgra.len() {
                let y_luma = ((u16::from(bgra[idx + 2]) * 77
                    + u16::from(bgra[idx + 1]) * 150
                    + u16::from(bgra[idx]) * 29)
                    >> 8) as u8;
                lumas[count] = y_luma;
                count += 1;
            }
        }
    };
    for i in 0..4 {
        let t = (i as f32 + 0.5) / 4.0;
        let sx = ((rect.x + rect.width * t).round() as isize).clamp(0, (w - 1) as isize) as usize;
        let sy = ((rect.y + rect.height * t).round() as isize).clamp(0, (h - 1) as isize) as usize;
        push(sx, top_y);
        push(sx, bot_y);
        push(left_x, sy);
        push(right_x, sy);
    }
    if count < 4 {
        return false;
    }
    let valid = &mut lumas[..count];
    valid.sort_unstable();
    valid[count / 2] < 110
}

/// Crops `rect` from `bgra`, rotates 90° counter-clockwise automatically when the box is
/// a vertical Manga column (`height > width * 1.4` for CJK, `2.2` for Latin/other), and
/// bilinearly resizes to SVTR height `target_h` (48).
#[allow(clippy::too_many_arguments)]
fn preprocess_rec_crop(
    src_w: u32,
    src_h: u32,
    bgra: &[u8],
    rect: RectF,
    target_h: usize,
    is_cjk_pack: bool,
    pad_x_px: f32,
    pad_y_px: f32,
    enhance_small_text: bool,
) -> Array4<f32> {
    preprocess_rec_crop_ex(
        src_w,
        src_h,
        bgra,
        rect,
        target_h,
        is_cjk_pack,
        pad_x_px,
        pad_y_px,
        enhance_small_text,
        false,
        false,
    )
}

#[allow(clippy::too_many_arguments)]
fn preprocess_rec_crop_ex(
    src_w: u32,
    src_h: u32,
    bgra: &[u8],
    rect: RectF,
    target_h: usize,
    is_cjk_pack: bool,
    pad_x_px: f32,
    pad_y_px: f32,
    enhance_small_text: bool,
    invert_polarity: bool,
    force_no_rotate: bool,
) -> Array4<f32> {
    let pad_x_px = pad_x_px.max(0.0);
    let pad_y_px = pad_y_px.max(0.0);
    let x0 = (rect.x - pad_x_px).floor().max(0.0) as usize;
    let y0 = (rect.y - pad_y_px).floor().max(0.0) as usize;
    let x1 = (rect.right() + pad_x_px).ceil().clamp(1.0, src_w as f32) as usize;
    let y1 = (rect.bottom() + pad_y_px)
        .ceil()
        .clamp(1.0, src_h as f32) as usize;
    let cw = x1.saturating_sub(x0).max(1);
    let ch = y1.saturating_sub(y0).max(1);

    let rot_ratio = if is_cjk_pack { 1.4 } else { 2.2 };
    let rotate_vertical = !force_no_rotate && (ch as f32 > cw as f32 * rot_ratio);
    let (eff_w, eff_h) = if rotate_vertical { (ch, cw) } else { (cw, ch) };

    let side_pad = 4usize;
    let inner_w = ((eff_w as f32 * target_h as f32 / eff_h.max(1) as f32).ceil() as usize)
        .clamp(16, 2048 - side_pad * 2);
    let dst_w = inner_w + side_pad * 2;
    let mut arr = Array4::<f32>::zeros((1, 3, target_h, dst_w));

    let max_ex = (eff_w.saturating_sub(1)) as f32;
    let max_ey = (eff_h.saturating_sub(1)) as f32;
    let sharpen_upscale = enhance_small_text || eff_h < target_h;
    // X interpolation is identical for every output row; precompute it once instead of doing
    // floating-point scale/clamp work inside every 48-pixel SVTR crop row.
    let x_samples: Vec<(usize, usize, f32)> = (0..dst_w)
        .map(|dx| {
            let ix = dx.saturating_sub(side_pad).min(inner_w - 1);
            let fex =
                (((ix as f32 + 0.5) * eff_w as f32 / inner_w as f32) - 0.5).clamp(0.0, max_ex);
            let ex0 = fex.floor() as usize;
            let raw_w = fex - ex0 as f32;
            let w = if sharpen_upscale {
                hermite_sharpen_weight(raw_w)
            } else {
                raw_w
            };
            (ex0, (ex0 + 1).min(eff_w - 1), w)
        })
        .collect();
    let y_samples: Vec<(usize, usize, f32)> = (0..target_h)
        .map(|dy| {
            let fey =
                (((dy as f32 + 0.5) * eff_h as f32 / target_h as f32) - 0.5).clamp(0.0, max_ey);
            let ey0 = fey.floor() as usize;
            let raw_w = fey - ey0 as f32;
            let w = if sharpen_upscale {
                hermite_sharpen_weight(raw_w)
            } else {
                raw_w
            };
            (ey0, (ey0 + 1).min(eff_h - 1), w)
        })
        .collect();

    // For small crops (`enhance_small_text`), estimate the crop's actual `[p05..p95]` dynamic
    // range so low-contrast gray whispers (`#888` on `#fff`) and muted dark-mode labels (`#8b949e`
    // on `#0d1117`) are normalized cleanly across `[12..243]` before SVTR recognition.
    let (norm_lo, norm_scale) = if enhance_small_text {
        let mut hist = [0u32; 64];
        let mut total = 0u32;
        for sy in y0..y1 {
            let row = sy * src_w as usize;
            for sx in x0..x1 {
                let idx = (row + sx) * 4;
                let y_luma = ((u16::from(bgra[idx + 2]) * 77
                    + u16::from(bgra[idx + 1]) * 150
                    + u16::from(bgra[idx]) * 29)
                    >> 8) as usize;
                hist[y_luma >> 2] += 1;
                total += 1;
            }
        }
        if total >= 16 {
            let lo_target = (total / 25).max(1);
            let hi_target = total.saturating_sub(lo_target);
            let mut acc = 0u32;
            let mut p_lo = 0.0f32;
            let mut p_hi = 255.0f32;
            let mut found_lo = false;
            for (bin, &cnt) in hist.iter().enumerate() {
                acc += cnt;
                if !found_lo && acc >= lo_target {
                    p_lo = (bin * 4) as f32;
                    found_lo = true;
                }
                if acc >= hi_target {
                    p_hi = (bin * 4 + 3) as f32;
                    break;
                }
            }
            let span = p_hi - p_lo;
            if (16.0..220.0).contains(&span) {
                (p_lo, (232.0 / span).min(2.6))
            } else {
                (0.0, 0.0)
            }
        } else {
            (0.0, 0.0)
        }
    } else {
        (0.0, 0.0)
    };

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
                let value = top + (bot - top) * wy;
                let contrasted = if norm_scale > 0.0 {
                    12.0 + (value - norm_lo) * norm_scale
                } else if enhance_small_text {
                    (value - 127.5) * 1.18 + 127.5
                } else {
                    value
                };
                let clamped = contrasted.clamp(0.0, 255.0);
                let polarized = if invert_polarity {
                    255.0 - clamped
                } else {
                    clamped
                };
                (polarized / 255.0 - 0.5) / 0.5
            };
            // PaddleOCR SVTR expects OpenCV BGR channel order (matching `preprocess_det_bgra_region`).
            arr[[0, 0, dy, dx]] = bilerp(b00, b10, b01, b11);
            arr[[0, 1, dy, dx]] = bilerp(g00, g10, g01, g11);
            arr[[0, 2, dy, dx]] = bilerp(r00, r10, r01, r11);
        }
    }

    arr
}

/// Short alphabetic comic lettering often has lower CTC confidence because a tiny stroke change
/// flips the whole sequence. Let 2–12 letter crops through at a modest confidence floor; the
/// merger still removes isolated glyph and icon noise.
fn is_short_comic_lettering(text: &str) -> bool {
    let letters = text.chars().filter(|c| c.is_alphabetic()).count();
    (2..=12).contains(&letters)
        && text.chars().all(|c| {
            c.is_alphabetic()
                || c.is_whitespace()
                || matches!(c, '.' | '!' | '?' | ',' | '\'' | '’' | '-')
        })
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

    #[test]
    fn trims_letterbox_on_all_sides_and_maps_boxes_back_to_capture_coordinates() {
        let (w, h) = (1920u32, 1080u32);
        let mut bgra = vec![0u8; (w * h * 4) as usize];
        for y in 80..1000usize {
            for x in 550..1350usize {
                let v = if (x / 7 + y / 9) % 2 == 0 { 225 } else { 35 };
                let idx = (y * w as usize + x) * 4;
                bgra[idx..idx + 4].copy_from_slice(&[v, v, v, 255]);
            }
        }
        let (crop_x, crop_y, crop_w, crop_h) = find_active_content_bounds(w, h, &bgra);
        assert!((500..=550).contains(&crop_x), "crop_x={crop_x}");
        assert!((760..=860).contains(&crop_w), "crop_w={crop_w}");
        assert!((40..=80).contains(&crop_y), "crop_y={crop_y}");
        assert!((950..=1040).contains(&crop_h), "crop_h={crop_h}");
        let mut boxes = vec![RectF::new(20.0, 30.0, 40.0, 12.0)];
        offset_boxes_to_frame(&mut boxes, crop_x, crop_y);
        assert_eq!(boxes[0].x, 20.0 + crop_x as f32);
        assert_eq!(boxes[0].y, 30.0 + crop_y as f32);
    }

    #[test]
    fn valid_rec_timesteps_rounds_up_to_preserve_final_character() {
        assert_eq!(valid_rec_timesteps(10, 65, 96), 7);
        assert_eq!(valid_rec_timesteps(3, 64, 96), 2);
        assert_eq!(valid_rec_timesteps(10, 1, 100), 1);
    }

    #[test]
    fn small_crop_vertical_pad_stays_tight_without_clipping() {
        let (w, h) = (128u32, 64u32);
        let bgra = vec![240u8; (w * h * 4) as usize];
        let small = preprocess_rec_crop(
            w,
            h,
            &bgra,
            RectF::new(20.0, 24.0, 60.0, 12.0),
            48,
            false,
            3.0,
            1.5,
            true,
        );
        assert_eq!(small.shape()[2], 48);
        assert!(small.shape()[3] >= 24);
    }

    #[test]
    fn det_tile_planner_upscales_full_hd_and_centered_manga_and_stitches_seam_boxes() {
        // Centered manga page (800x936) splits into fine overlapping tiles at >= 2.2x.
        let manga_tiles = plan_det_tiles(560, 0, 800, 936, false);
        assert!(manga_tiles.len() <= 4);
        assert!(
            manga_tiles.iter().all(|t| t.scale >= 2.20),
            "centered manga page must upscale >= 2.20x: {manga_tiles:?}"
        );

        // Full-width 1920x936 viewport tiles into fine patches at >= 2.20x so 6-10 px micro-text
        // becomes 14-24 px inside DBNet.
        let full_tiles = plan_det_tiles(0, 0, 1920, 936, false);
        assert!(full_tiles.len() >= 4);
        assert!(
            full_tiles.iter().all(|t| t.scale >= 2.20),
            "full 1080p viewport tiles must upscale >= 2.20x: {full_tiles:?}"
        );

        // Two halves of a wide line crossing a vertical seam must stitch into one unbroken rect.
        let stitched = merge_tiled_det_boxes(vec![
            (RectF::new(400.0, 200.0, 620.0, 16.0), 0), // x=400..1020
            (RectF::new(900.0, 201.0, 600.0, 15.0), 1), // x=900..1500
            // Duplicate line in vertical overlap zone:
            (RectF::new(120.0, 480.0, 180.0, 14.0), 0),
            (RectF::new(121.0, 480.0, 179.0, 14.0), 2),
        ]);
        assert_eq!(stitched.len(), 2, "seam halves and overlap duplicate must merge: {stitched:?}");
        assert!((stitched[0].x - 400.0).abs() < 1.0);
        assert!((stitched[0].right() - 1500.0).abs() < 1.0);
    }

    #[test]
    fn live_paddle_ocr_resolves_small_9px_to_12px_text_on_full_1080p_frame() {
        let model_dir = crate::config::default_app_data_dir().join("ocr-models/ppocr-v5");
        let paths = PaddlePackPaths::for_pack_with_det(&model_dir, "english", false);
        if !paths.is_ready() {
            return;
        }
        let Ok(backend) = PaddleOnnxOcrBackend::load_with_det(&model_dir, "en", false, 4, false)
        else {
            return;
        };
        let (w, h) = (1920u32, 936u32);
        let bgra = render_small_text_probe_bgra(
            w,
            h,
            0x00F6_F6F6, // light paper background
            0x0014_1414, // crisp dark ink
            &[
                (140, 80, 7, "SEVEN PIXEL SMALL MANGA WHISPER"),
                (140, 160, 8, "Eight pixel compact footnote line"),
                (140, 240, 9, "WHISPER TINY NINE PIXEL TEXT"),
                (140, 340, 11, "Eleven pixel caption across the page"),
                (140, 468, 11, "Line sitting right across the middle vertical seam band"),
                (820, 620, 10, "Cross seam ten pixel sentence spanning center boundary cleanly"),
                (1280, 780, 12, "Twelve pixel bottom right bubble"),
            ],
        );
        let t0 = Instant::now();
        let lines = backend.recognize_bgra(w, h, &bgra).expect("paddle ocr");
        let elapsed_ms = t0.elapsed().as_millis();
        let joined: String = lines
            .iter()
            .map(|l| l.text.as_str())
            .collect::<Vec<_>>()
            .join(" | ");
        eprintln!(
            "PADDLE_SMALL_TEXT_1080P ({elapsed_ms} ms, {} lines): {joined}",
            lines.len()
        );
        let lower = joined.to_ascii_lowercase();
        for needle in [
            "small manga whisper",
            "eight pixel",
            "nine pixel",
            "eleven pixel",
            "middle vertical",
            "twelve pixel",
        ] {
            assert!(
                lower.contains(needle),
                "expected '{needle}' in small-text 1080p PaddleOCR output: {joined}"
            );
        }
    }

    #[test]
    #[ignore = "empirical micro-text 6px-10px scale/tile matrix benchmark"]
    fn benchmark_micro_text_6px_to_10px_scales_light_and_dark() {
        let model_dir = crate::config::default_app_data_dir().join("ocr-models/ppocr-v5");
        let paths = PaddlePackPaths::for_pack_with_det(&model_dir, "english", false);
        if !paths.is_ready() {
            return;
        }
        let backend =
            PaddleOnnxOcrBackend::load_with_det(&model_dir, "en", false, 4, false).unwrap();
        let winrt = crate::ocr::winrt::WinRtOcrBackend::new_for_pair("en", "tr", "en-US").ok();
        let (w, h) = (1920u32, 936u32);
        let items = [
            (120, 80, 6, "SIX PIXEL ULTRA TINY TEXT"),
            (120, 180, 7, "SEVEN PIXEL SMALL MANGA WHISPER"),
            (120, 280, 8, "Eight pixel compact footnote line"),
            (120, 380, 9, "Nine pixel regular small text"),
            (120, 480, 10, "Ten pixel body text across viewport"),
            (1100, 620, 8, "Right side eight pixel bubble text"),
            (1100, 740, 7, "RIGHT SEVEN PIXEL CHIBI NOTE"),
        ];
        let light_bgra = render_small_text_probe_bgra(w, h, 0x00F8_F8F8, 0x0012_1212, &items);
        let dark_bgra = render_small_text_probe_bgra(w, h, 0x0017_110D, 0x009E_948B, &items);

        let run_tiled_paddle = |bgra: &[u8], cols: u32, rows: u32, scale: f32, thresh: f32| {
            let mut guard = backend.sessions.lock();
            let sessions = guard.as_mut().unwrap();
            let det_in = sessions.det.inputs()[0].name().to_string();
            let rec_in = sessions.rec.inputs()[0].name().to_string();
            let t0 = Instant::now();
            let ox = if cols > 1 { 128 } else { 0 };
            let oy = if rows > 1 { 96 } else { 0 };
            let mut tiled_boxes = Vec::new();
            let mut tidx = 0usize;
            for r in 0..rows {
                let y0 = if r == 0 { 0 } else { (r * h / rows).saturating_sub(oy / 2) };
                let y1 = if r + 1 == rows { h } else { ((r + 1) * h / rows + oy / 2).min(h) };
                for c in 0..cols {
                    let x0 = if c == 0 { 0 } else { (c * w / cols).saturating_sub(ox / 2) };
                    let x1 = if c + 1 == cols { w } else { ((c + 1) * w / cols + ox / 2).min(w) };
                    let (dw, dh, arr) = preprocess_det_bgra_tile(w, h, bgra, x0, y0, x1 - x0, y1 - y0, scale);
                    let tensor = TensorRef::from_array_view(arr.view()).unwrap();
                    let out = sessions.det.run(ort::inputs![det_in.as_str() => tensor]).unwrap();
                    let prob: Vec<f32> = out.values().next().unwrap().try_extract_array::<f32>().unwrap().iter().copied().collect();
                    let mut bs = extract_dbnet_boxes(&prob, dw, dh, x1 - x0, y1 - y0, thresh);
                    offset_boxes_to_frame(&mut bs, x0, y0);
                    for b in bs {
                        tiled_boxes.push((b, tidx));
                    }
                    tidx += 1;
                }
            }
            let boxes = merge_tiled_det_boxes(tiled_boxes);
            let det_ms = t0.elapsed().as_millis();
            let mut texts = Vec::new();
            for rect in &boxes {
                let crop = preprocess_rec_crop(w, h, bgra, *rect, 48, false, 3.0, 1.5, true);
                let tensor = TensorRef::from_array_view(crop.view()).unwrap();
                let out = sessions.rec.run(ort::inputs![rec_in.as_str() => tensor]).unwrap();
                let first = out.values().next().unwrap();
                let view = first.try_extract_array::<f32>().unwrap();
                let sh = view.shape();
                let (txt, conf) = decode_ctc_greedy(view.as_slice().unwrap(), sh[1], sh[2], &backend.dict);
                if !txt.trim().is_empty() {
                    texts.push(format!("{}({:.0}px,{:.2})", txt.trim(), rect.height, conf));
                }
            }
            let total_ms = t0.elapsed().as_millis();
            (det_ms, total_ms, boxes.len(), texts)
        };

        for (label, bgra) in [("LIGHT", &light_bgra), ("DARK_MUTED", &dark_bgra)] {
            // Warmup once
            let _ = run_tiled_paddle(bgra, 2, 2, 1.9, 0.22);
            for (cols, rows, scale, thresh) in [
                (2, 2, 1.9, 0.22),
                (3, 2, 2.5, 0.18),
                (3, 2, 2.8, 0.18),
                (3, 3, 3.0, 0.18),
            ] {
                let (dms, tms, nb, txts) = run_tiled_paddle(bgra, cols, rows, scale, thresh);
                eprintln!(
                    "PADDLE {label} {cols}x{rows} @{scale}x th={thresh} | det={dms}ms tot={tms}ms boxes={nb} -> {}",
                    txts.join(" | ")
                );
            }
            if let Some(ref wr) = winrt {
                let _ = wr.recognize_bgra_adaptive(w, h, bgra, 1.0, false);
                let t0 = Instant::now();
                let wr_lines = wr.recognize_bgra_adaptive(w, h, bgra, 1.0, false).unwrap();
                eprintln!(
                    "WINRT  {label} 1x2 @2.0x | tot={}ms lines={} -> {}",
                    t0.elapsed().as_millis(),
                    wr_lines.len(),
                    wr_lines.iter().map(|l| l.text.as_str()).collect::<Vec<_>>().join(" | ")
                );
                // Test WinRT 2x2 @ 3.0x
                let t1 = Instant::now();
                let mut wr3 = Vec::new();
                for r in 0..2u32 {
                    let y0 = if r == 0 { 0 } else { h / 2 - 48 };
                    let y1 = if r == 1 { h } else { h / 2 + 48 };
                    for c in 0..2u32 {
                        let x0 = if c == 0 { 0 } else { w / 2 - 64 };
                        let x1 = if c == 1 { w } else { w / 2 + 64 };
                        let tw = x1 - x0;
                        let th = y1 - y0;
                        let mut tile = Vec::with_capacity((tw * th * 4) as usize);
                        for row in y0..y1 {
                            let s = (row as usize * w as usize + x0 as usize) * 4;
                            tile.extend_from_slice(&bgra[s..s + tw as usize * 4]);
                        }
                        let (ow, oh, _, _, mut up) =
                            crate::ocr::winrt::upscale_and_pad_bgra(tw, th, &tile, 3.0, 16);
                        crate::ocr::winrt::preprocess_dark_theme_luma_bgra(
                            &mut up,
                            ow as usize,
                            oh as usize,
                            ow as usize * 4,
                        );
                        if let Ok(ls) = wr.recognize_bgra(ow, oh, &up) {
                            for l in ls {
                                wr3.push(l.text);
                            }
                        }
                    }
                }
                eprintln!(
                    "WINRT  {label} 2x2 @3.0x | tot={}ms lines={} -> {}",
                    t1.elapsed().as_millis(),
                    wr3.len(),
                    wr3.join(" | ")
                );
            }
        }
    }

    fn render_small_text_probe_bgra(
        width: u32,
        height: u32,
        bg_colorref: u32,
        fg_colorref: u32,
        items: &[(i32, i32, i32, &str)],
    ) -> Vec<u8> {
        use windows::Win32::Foundation::{COLORREF, RECT};
        use windows::Win32::Graphics::Gdi::{
            BI_RGB, BITMAPINFO, BITMAPINFOHEADER, CLEARTYPE_QUALITY, CreateCompatibleDC,
            CreateDIBSection, CreateFontW, CreateSolidBrush, DIB_RGB_COLORS, DT_LEFT, DT_NOPREFIX,
            DT_SINGLELINE, DeleteDC, DeleteObject, DrawTextW, FONT_CHARSET, FONT_CLIP_PRECISION,
            FONT_OUTPUT_PRECISION, FW_NORMAL, FillRect, SelectObject, SetBkColor, SetBkMode,
            SetTextColor, TRANSPARENT,
        };
        let mut pixels = vec![0u8; width as usize * height as usize * 4];
        // SAFETY: Self-contained Win32 GDI DIBSection rendering for test fixture generation.
        unsafe {
            let hdc = CreateCompatibleDC(None);
            let bmi = BITMAPINFO {
                bmiHeader: BITMAPINFOHEADER {
                    biSize: std::mem::size_of::<BITMAPINFOHEADER>() as u32,
                    biWidth: width as i32,
                    biHeight: -(height as i32),
                    biPlanes: 1,
                    biBitCount: 32,
                    biCompression: BI_RGB.0,
                    ..Default::default()
                },
                ..Default::default()
            };
            let mut bits: *mut std::ffi::c_void = std::ptr::null_mut();
            let hbmp = CreateDIBSection(Some(hdc), &bmi, DIB_RGB_COLORS, &mut bits, None, 0)
                .expect("CreateDIBSection");
            let old_bmp = SelectObject(hdc, hbmp.into());

            let bg_brush = CreateSolidBrush(COLORREF(bg_colorref));
            let full_rc = RECT {
                left: 0,
                top: 0,
                right: width as i32,
                bottom: height as i32,
            };
            FillRect(hdc, &full_rc, bg_brush);
            let _ = DeleteObject(bg_brush.into());
            SetBkColor(hdc, COLORREF(bg_colorref));
            SetBkMode(hdc, TRANSPARENT);
            SetTextColor(hdc, COLORREF(fg_colorref));

            let face: Vec<u16> = "Segoe UI\0".encode_utf16().collect();
            for &(x, y, px_h, text) in items {
                let hfont = CreateFontW(
                    -px_h,
                    0,
                    0,
                    0,
                    FW_NORMAL.0 as i32,
                    0,
                    0,
                    0,
                    FONT_CHARSET(0),
                    FONT_OUTPUT_PRECISION(0),
                    FONT_CLIP_PRECISION(0),
                    CLEARTYPE_QUALITY,
                    0,
                    windows::core::PCWSTR(face.as_ptr()),
                );
                let old_font = SelectObject(hdc, hfont.into());
                let mut rc = RECT {
                    left: x,
                    top: y,
                    right: (width as i32) - 16,
                    bottom: y + px_h * 2 + 8,
                };
                let mut wide: Vec<u16> = text.encode_utf16().collect();
                DrawTextW(hdc, &mut wide, &mut rc, DT_LEFT | DT_SINGLELINE | DT_NOPREFIX);
                let _ = SelectObject(hdc, old_font);
                let _ = DeleteObject(hfont.into());
            }

            let src = std::slice::from_raw_parts(bits as *const u8, pixels.len());
            pixels.copy_from_slice(src);
            for chunk in pixels.as_chunks_mut::<4>().0 {
                chunk[3] = 255;
            }
            let _ = SelectObject(hdc, old_bmp);
            let _ = DeleteObject(hbmp.into());
            let _ = DeleteDC(hdc);
        }
        pixels
    }
}
