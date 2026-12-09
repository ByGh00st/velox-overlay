use std::collections::VecDeque;
use std::fs::{self, File};
use std::io::{self, Write};
use std::path::{Path, PathBuf};

use ndarray::Array4;
use ort::environment::Environment;
use ort::ep;
use ort::session::Session;
use ort::session::builder::GraphOptimizationLevel;
use ort::value::TensorRef;
use parking_lot::Mutex;

use crate::error::OcrError;
use crate::ocr::OcrBackend;
use crate::types::{OcrLine, RectF};

const HF_PPOCR_BASE: &str = "https://huggingface.co/monkt/paddleocr-onnx/resolve/main";
const CHROME_USER_AGENT: &str =
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36";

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
        Self {
            pack_name: pack_name.to_string(),
            det_onnx: base_dir.join("det_v5.onnx"),
            rec_onnx: base_dir.join(pack_name).join("rec.onnx"),
            dict_txt: base_dir.join(pack_name).join("dict.txt"),
        }
    }

    pub fn is_ready(&self) -> bool {
        fs::metadata(&self.det_onnx)
            .map(|m| m.is_file() && m.len() > 500_000)
            .unwrap_or(false)
            && fs::metadata(&self.rec_onnx)
                .map(|m| m.is_file() && m.len() > 500_000)
                .unwrap_or(false)
            && fs::metadata(&self.dict_txt)
                .map(|m| m.is_file() && m.len() > 50)
                .unwrap_or(false)
    }
}

/// Atomically downloads PP-OCRv5 `det.onnx` + script-specific `rec.onnx` + `dict.txt` from HuggingFace.
pub fn ensure_paddle_ocr_pack(
    base_dir: &Path,
    source_lang: &str,
    allow_download: bool,
) -> Result<PaddlePackPaths, OcrError> {
    let pack = paddle_pack_for_lang(source_lang);
    let paths = PaddlePackPaths::for_pack(base_dir, pack);
    fs::create_dir_all(base_dir.join(pack)).map_err(|_| OcrError::NoRecognizerAvailable)?;

    let assets: &[(&str, &Path, u64)] = &[
        ("detection/v5/det.onnx", &paths.det_onnx, 500_000),
        (&format!("languages/{pack}/rec.onnx"), &paths.rec_onnx, 500_000),
        (&format!("languages/{pack}/dict.txt"), &paths.dict_txt, 50),
    ];

    for &(rel, dest, min_bytes) in assets {
        let valid = fs::metadata(dest)
            .map(|m| m.is_file() && m.len() >= min_bytes)
            .unwrap_or(false);
        if valid {
            continue;
        }
        if !allow_download {
            return Err(OcrError::NoRecognizerAvailable);
        }
        let url = format!("{HF_PPOCR_BASE}/{rel}");
        tracing::info!(pack, file = rel, "downloading PaddleOCR PP-OCRv5 ONNX asset");
        download_asset_atomic(&url, dest, min_bytes)?;
    }

    Ok(paths)
}

fn download_asset_atomic(url: &str, dest: &Path, min_bytes: u64) -> Result<(), OcrError> {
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

struct PaddleSessions {
    _env: Environment,
    det: Session,
    rec: Session,
}

/// Local PaddleOCR PP-OCRv5 ONNX backend (DBNet text detection + SVTR CTC recognition)
/// with automatic 90° counter-clockwise rotation for vertical Manga speech columns.
pub struct PaddleOnnxOcrBackend {
    lang_label: String,
    dict: Vec<String>,
    sessions: Mutex<PaddleSessions>,
}

impl PaddleOnnxOcrBackend {
    pub fn load(
        base_dir: &Path,
        source_lang: &str,
        allow_download: bool,
        intra_threads: usize,
    ) -> Result<Self, OcrError> {
        let paths = ensure_paddle_ocr_pack(base_dir, source_lang, allow_download)?;
        let dict_raw =
            fs::read_to_string(&paths.dict_txt).map_err(|_| OcrError::NoRecognizerAvailable)?;

        // Index 0 is CTC blank; dictionary lines start at index 1; trailing space token appended.
        let mut dict = Vec::with_capacity(2048);
        dict.push(String::new());
        for line in dict_raw.lines() {
            dict.push(line.to_string());
        }
        dict.push(" ".to_string());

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
        let rec = build(&paths.rec_onnx)?;

        Ok(Self {
            lang_label: format!("ppocr-v5:{}", paths.pack_name),
            dict,
            sessions: Mutex::new(PaddleSessions {
                _env: env,
                det,
                rec,
            }),
        })
    }
}

impl OcrBackend for PaddleOnnxOcrBackend {
    fn language_tag(&self) -> &str {
        &self.lang_label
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

        // 1. DBNet Detection pass (max side 960px, 32-aligned)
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

        let boxes = extract_dbnet_boxes(&prob_map, det_w, det_h, width, height, 0.30);
        if boxes.is_empty() {
            return Ok(Vec::new());
        }

        // 2. SVTR Recognition pass per detected box (auto-rotates vertical Manga columns 90° CCW)
        let rec_in_name = sessions
            .rec
            .inputs()
            .first()
            .map(|i| i.name().to_string())
            .unwrap_or_else(|| "x".to_string());

        let mut lines = Vec::with_capacity(boxes.len());
        for rect in boxes.into_iter().take(64) {
            let rec_input = preprocess_rec_crop(width, height, bgra_pixels, rect, 48);
            let tensor = TensorRef::from_array_view(rec_input.view())
                .map_err(|_| OcrError::NoRecognizerAvailable)?;
            let Ok(outputs) = sessions
                .rec
                .run(ort::inputs![rec_in_name.as_str() => tensor])
            else {
                continue;
            };
            let Some(first) = outputs.values().next() else {
                continue;
            };
            let Ok(view) = first.try_extract_array::<f32>() else {
                continue;
            };
            let shape = view.shape();
            if shape.len() != 3 {
                continue;
            }
            let timesteps = shape[1];
            let classes = shape[2];
            if let Some(logits) = view.as_slice() {
                let (text, mean_conf) = decode_ctc_greedy(logits, timesteps, classes, &self.dict);
                if mean_conf >= 0.45 && !text.trim().is_empty() {
                    lines.push(OcrLine {
                        text,
                        rect,
                        words: Vec::new(),
                    });
                }
            }
        }

        Ok(lines)
    }
}

pub(crate) fn preprocess_det_bgra(
    src_w: u32,
    src_h: u32,
    bgra: &[u8],
    max_side: u32,
) -> (usize, usize, Array4<f32>) {
    let scale = if src_w.max(src_h) > max_side {
        max_side as f32 / src_w.max(src_h) as f32
    } else {
        1.0
    };
    let dst_w = (((src_w as f32 * scale) / 32.0).round() as usize * 32).max(32);
    let dst_h = (((src_h as f32 * scale) / 32.0).round() as usize * 32).max(32);

    let mut arr = Array4::<f32>::zeros((1, 3, dst_h, dst_w));
    const MEAN: [f32; 3] = [0.485, 0.456, 0.406];
    const STD: [f32; 3] = [0.229, 0.224, 0.225];

    for y in 0..dst_h {
        let sy = ((y as f32 + 0.5) * src_h as f32 / dst_h as f32) as usize;
        let sy = sy.min(src_h as usize - 1);
        for x in 0..dst_w {
            let sx = ((x as f32 + 0.5) * src_w as f32 / dst_w as f32) as usize;
            let sx = sx.min(src_w as usize - 1);
            let idx = (sy * src_w as usize + sx) * 4;
            let b = f32::from(bgra[idx]) / 255.0;
            let g = f32::from(bgra[idx + 1]) / 255.0;
            let r = f32::from(bgra[idx + 2]) / 255.0;
            arr[[0, 0, y, x]] = (r - MEAN[0]) / STD[0];
            arr[[0, 1, y, x]] = (g - MEAN[1]) / STD[1];
            arr[[0, 2, y, x]] = (b - MEAN[2]) / STD[2];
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
            if count < 6 || mean_score < 0.45 || bw < 3.0 || bh < 3.0 {
                continue;
            }

            // Standard DBNet unclip expansion restores shrunk text border (~1.4x short side).
            let pad = bw.min(bh) * 0.35;
            let rx = ((min_x as f32 - pad) * sx).max(0.0);
            let ry = ((min_y as f32 - pad) * sy).max(0.0);
            let rw = ((bw + pad * 2.0) * sx).min(orig_w as f32 - rx);
            let rh = ((bh + pad * 2.0) * sy).min(orig_h as f32 - ry);

            let rect = RectF::new(rx, ry, rw, rh);
            if rect.width >= 6.0 && rect.height >= 6.0 {
                boxes.push(rect);
            }
        }
    }

    boxes
}

/// Crops `rect` from `bgra`, rotates 90° counter-clockwise automatically when the box is
/// a vertical Manga column (`height > width * 1.4`), and resizes to SVTR height `target_h` (48).
fn preprocess_rec_crop(
    src_w: u32,
    src_h: u32,
    bgra: &[u8],
    rect: RectF,
    target_h: usize,
) -> Array4<f32> {
    let x0 = (rect.x.floor().max(0.0) as usize).min(src_w as usize - 1);
    let y0 = (rect.y.floor().max(0.0) as usize).min(src_h as usize - 1);
    let cw = (rect.width.ceil().max(1.0) as usize).min(src_w as usize - x0);
    let ch = (rect.height.ceil().max(1.0) as usize).min(src_h as usize - y0);

    let rotate_vertical = ch as f32 > cw as f32 * 1.4;
    let (eff_w, eff_h) = if rotate_vertical { (ch, cw) } else { (cw, ch) };

    let dst_w = ((eff_w as f32 * target_h as f32 / eff_h.max(1) as f32).ceil() as usize)
        .clamp(16, 1024);
    let mut arr = Array4::<f32>::zeros((1, 3, target_h, dst_w));

    for dy in 0..target_h {
        let ey = ((dy as f32 + 0.5) * eff_h as f32 / target_h as f32) as usize;
        let ey = ey.min(eff_h - 1);
        for dx in 0..dst_w {
            let ex = ((dx as f32 + 0.5) * eff_w as f32 / dst_w as f32) as usize;
            let ex = ex.min(eff_w - 1);

            // 90° CCW rotation maps top-to-bottom vertical column into left-to-right SVTR strip.
            let (sx, sy) = if rotate_vertical {
                (x0 + (cw - 1 - ey), y0 + ex)
            } else {
                (x0 + ex, y0 + ey)
            };
            let idx = (sy * src_w as usize + sx) * 4;
            let b = (f32::from(bgra[idx]) / 255.0 - 0.5) / 0.5;
            let g = (f32::from(bgra[idx + 1]) / 255.0 - 0.5) / 0.5;
            let r = (f32::from(bgra[idx + 2]) / 255.0 - 0.5) / 0.5;
            arr[[0, 0, dy, dx]] = r;
            arr[[0, 1, dy, dx]] = g;
            arr[[0, 2, dy, dx]] = b;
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
}
