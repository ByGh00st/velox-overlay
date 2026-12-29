use super::*;
use super::postprocess::valid_rec_timesteps;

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

#[test]
fn crop_has_text_signal_rejects_flat_and_accepts_text_strokes() {
    let flat = Array4::<f32>::from_elem((1, 3, 48, 96), 0.92);
    assert!(
        !crop_has_text_signal(&flat),
        "uniform white/border patch must be skipped before SVTR"
    );

    let mut strokes = Array4::<f32>::from_elem((1, 3, 48, 96), 0.95);
    for y in 12..36 {
        for x in (10..84).step_by(6) {
            strokes[[0, 0, y, x]] = -0.85;
            strokes[[0, 1, y, x]] = -0.85;
            strokes[[0, 2, y, x]] = -0.85;
        }
    }
    assert!(
        crop_has_text_signal(&strokes),
        "high-contrast text strokes must pass pre-SVTR filter"
    );
}

#[test]
fn recognizer_batch_ranges_consolidates_width_buckets_into_fewer_batches() {
    // Representative 48-line page width distribution spanning short headings to wide book lines.
    let mut widths = vec![
        68, 72, 84, 96, 110, 120, 132, 148, 160, 175, 190, 210, 224, 240, 250, 260, 280, 300,
        320, 340, 360, 380, 400, 420, 440, 460, 480, 500, 520, 540, 560, 580, 600, 620, 640,
        660, 680, 700, 720, 740, 760, 780, 800, 820, 840, 860, 880, 900,
    ];
    widths.sort_by_key(|w| (recognizer_width_bucket(*w), *w));
    let batches = recognizer_batch_ranges(&widths, 24);
    assert!(
        batches.len() <= 8,
        "expected <= 8 consolidated batches for 48 lines across 4 width octaves (down from 11+ at 1.35x/B=8), got {}",
        batches.len()
    );
    for range in batches {
        let slice = &widths[range];
        assert!(slice.len() <= 24);
        assert!(
            slice
                .iter()
                .all(|&w| recognizer_width_bucket(w) == recognizer_width_bucket(slice[0]))
        );
        assert!((*slice.last().unwrap() as f32) <= (slice[0] as f32) * 1.65 + 1e-3);
    }
}
