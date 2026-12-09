use std::time::Instant;

use windows::Win32::Graphics::Direct2D::Common::{
    D2D_RECT_F, D2D1_ALPHA_MODE_PREMULTIPLIED, D2D1_COLOR_F, D2D1_PIXEL_FORMAT,
};
use windows::Win32::Graphics::Direct2D::{
    D2D1_BITMAP_OPTIONS_CANNOT_DRAW, D2D1_BITMAP_OPTIONS_TARGET, D2D1_BITMAP_PROPERTIES1,
    D2D1_DEVICE_CONTEXT_OPTIONS_NONE, D2D1_DRAW_TEXT_OPTIONS_NONE,
    D2D1_FACTORY_TYPE_SINGLE_THREADED, D2D1CreateFactory, ID2D1Factory1,
};
use windows::Win32::Graphics::Direct3D::{
    D3D_DRIVER_TYPE_HARDWARE, D3D_FEATURE_LEVEL_11_0, D3D_FEATURE_LEVEL_11_1,
};
use windows::Win32::Graphics::Direct3D11::{
    D3D11_BIND_RENDER_TARGET, D3D11_BIND_SHADER_RESOURCE, D3D11_CPU_ACCESS_READ,
    D3D11_CREATE_DEVICE_BGRA_SUPPORT, D3D11_MAP_READ, D3D11_MAPPED_SUBRESOURCE, D3D11_SDK_VERSION,
    D3D11_TEXTURE2D_DESC, D3D11_USAGE_DEFAULT, D3D11_USAGE_STAGING, D3D11CreateDevice,
    ID3D11Device, ID3D11DeviceContext,
};
use windows::Win32::Graphics::DirectWrite::{
    DWRITE_FACTORY_TYPE_SHARED, DWRITE_FONT_STRETCH_NORMAL, DWRITE_FONT_STYLE_NORMAL,
    DWRITE_FONT_WEIGHT_BOLD, DWriteCreateFactory, IDWriteFactory,
};
use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_B8G8R8A8_UNORM, DXGI_SAMPLE_DESC};
use windows::Win32::Graphics::Dxgi::{IDXGIDevice, IDXGISurface};
use windows::core::{Interface, w};
use windows_numerics::Vector2;

use velox_overlay::capture::gpu_flow::GpuFlowEngine;
use velox_overlay::config::AppConfig;
use velox_overlay::ocr::OcrBackend;
use velox_overlay::ocr::winrt::WinRtOcrBackend;
use velox_overlay::overlay::renderer::DirectCompositionRenderer;
use velox_overlay::overlay::window::OverlayWindow;
use velox_overlay::translate::Translator;
use velox_overlay::translate::marian_onnx::{MarianOnnxTranslator, current_working_set_mb};
use velox_overlay::types::{MotionSource, OverlayScene, RectF, RgbaColor, TrackedBlock};

fn create_d3d11_device() -> (ID3D11Device, ID3D11DeviceContext) {
    let feature_levels = [D3D_FEATURE_LEVEL_11_1, D3D_FEATURE_LEVEL_11_0];
    let mut device = None;
    let mut context = None;
    // SAFETY: Standard hardware D3D11 device creation for GPU tests.
    unsafe {
        D3D11CreateDevice(
            None,
            D3D_DRIVER_TYPE_HARDWARE,
            windows::Win32::Foundation::HMODULE::default(),
            D3D11_CREATE_DEVICE_BGRA_SUPPORT,
            Some(&feature_levels),
            D3D11_SDK_VERSION,
            Some(&mut device),
            None,
            Some(&mut context),
        )
        .expect("D3D11CreateDevice failed");
    }
    (device.unwrap(), context.unwrap())
}

/// Deterministic GPU hardware verification on Direct3D 11 hardware:
/// Uploads Frame 0 and Frame 1 (scrolled up by -32 px) directly to VRAM and verifies
/// the HLSL Block-Matching Optical Flow Compute Shader recovers `dy == -32.0` and
/// the HLSL Color Sampler measures exact perimeter BG & interior FG colors.
#[test]
fn live_hlsl_optical_flow_and_color_sampler_on_gpu() {
    let (w, h) = (1280u32, 720u32);
    let (device, context) = create_d3d11_device();

    let desc = D3D11_TEXTURE2D_DESC {
        Width: w,
        Height: h,
        MipLevels: 1,
        ArraySize: 1,
        Format: DXGI_FORMAT_B8G8R8A8_UNORM,
        SampleDesc: DXGI_SAMPLE_DESC {
            Count: 1,
            Quality: 0,
        },
        Usage: D3D11_USAGE_DEFAULT,
        BindFlags: D3D11_BIND_SHADER_RESOURCE.0 as u32,
        CPUAccessFlags: 0,
        MiscFlags: 0,
    };
    let mut tex = None;
    // SAFETY: Valid default BGRA GPU texture descriptor.
    unsafe {
        device
            .CreateTexture2D(&desc, None, Some(&mut tex))
            .expect("CreateTexture2D failed");
    }
    let tex = tex.unwrap();

    let mut flow =
        GpuFlowEngine::new(device, context.clone(), &tex, w, h).expect("GpuFlowEngine init failed");

    // Helper to synthesize a richly textured document page scrolled vertically by `scroll_y`.
    let make_frame = |scroll_y: i32| -> Vec<u8> {
        let mut buf = vec![0u8; (w * h * 4) as usize];
        for y in 0..h as i32 {
            let doc_y = y - scroll_y;
            for x in 0..w as i32 {
                // Dark slate background (RGB ~ 25, 30, 40)
                let (mut r, mut g, mut b) = (25u8, 30u8, 40u8);
                // High-contrast pseudo-text bars across the page
                if (120..1160).contains(&x) && doc_y >= 0 {
                    let row_mod = doc_y % 48;
                    let col_hash = ((x / 12) * 31 + (doc_y / 48) * 17) & 7;
                    if (12..=28).contains(&row_mod) && col_hash != 0 {
                        r = 235;
                        g = 240;
                        b = 245;
                    }
                }
                let idx = ((y as u32 * w + x as u32) * 4) as usize;
                buf[idx] = b;
                buf[idx + 1] = g;
                buf[idx + 2] = r;
                buf[idx + 3] = 255;
            }
        }
        buf
    };

    let row_pitch = w * 4;
    let frame0 = make_frame(0);
    // SAFETY: `frame0` has exact size `w * h * 4`.
    unsafe {
        context.UpdateSubresource(
            &tex,
            0,
            None,
            frame0.as_ptr().cast(),
            row_pitch,
            row_pitch * h,
        );
    }
    let mv0 = flow.compute_motion().expect("frame 0 flow failed");
    assert_eq!(mv0.source, MotionSource::None);

    // Frame 1: content scrolled UP by -32 px!
    let frame1 = make_frame(-32);
    // SAFETY: `frame1` has exact size `w * h * 4`.
    unsafe {
        context.UpdateSubresource(
            &tex,
            0,
            None,
            frame1.as_ptr().cast(),
            row_pitch,
            row_pitch * h,
        );
    }
    let t0 = Instant::now();
    let mv1 = flow.compute_motion().expect("frame 1 flow failed");
    let flow_us = t0.elapsed().as_micros();
    eprintln!("[GPU LIVE] HLSL optical flow latency={flow_us}us result={mv1:?}");

    assert_eq!(mv1.source, MotionSource::GpuOpticalFlow);
    assert!(
        (mv1.dy - (-32.0)).abs() <= 4.0,
        "expected dy ~= -32.0, got {}",
        mv1.dy
    );
    assert!(mv1.dx.abs() <= 4.0, "expected dx ~= 0.0, got {}", mv1.dx);

    // Verify GPU Color Sampler on a text bar box (bar sits at y=124..=140 after -32px scroll).
    let box_rect = RectF::new(140.0, 124.0, 200.0, 17.0);
    let colors = flow
        .sample_box_colors(&[box_rect])
        .expect("sample_box_colors failed");
    let (bg, fg) = colors[0];
    eprintln!("[GPU LIVE] sampled bg={bg:?} fg={fg:?}");
    assert!(bg.luminance() < 0.15, "expected dark background luminance");
    assert!(fg.luminance() > 0.50, "expected bright interior text luminance");
}

/// Renders crisp English text into a D2D1/DirectWrite GPU texture, reads it back to BGRA8,
/// and verifies Windows.Media.Ocr extracts the English words accurately.
#[test]
fn live_winrt_ocr_recognizes_rendered_english_text() {
    let (w, h) = (640u32, 160u32);
    let (device, context) = create_d3d11_device();
    let dxgi_device: IDXGIDevice = device.cast().unwrap();

    let desc = D3D11_TEXTURE2D_DESC {
        Width: w,
        Height: h,
        MipLevels: 1,
        ArraySize: 1,
        Format: DXGI_FORMAT_B8G8R8A8_UNORM,
        SampleDesc: DXGI_SAMPLE_DESC {
            Count: 1,
            Quality: 0,
        },
        Usage: D3D11_USAGE_DEFAULT,
        BindFlags: (D3D11_BIND_RENDER_TARGET.0 | D3D11_BIND_SHADER_RESOURCE.0) as u32,
        CPUAccessFlags: 0,
        MiscFlags: 0,
    };
    let staging_desc = D3D11_TEXTURE2D_DESC {
        Usage: D3D11_USAGE_STAGING,
        BindFlags: 0,
        CPUAccessFlags: D3D11_CPU_ACCESS_READ.0 as u32,
        ..desc
    };

    let bgra = unsafe {
        let mut rt_tex = None;
        device.CreateTexture2D(&desc, None, Some(&mut rt_tex)).unwrap();
        let rt_tex = rt_tex.unwrap();
        let mut stg_tex = None;
        device
            .CreateTexture2D(&staging_desc, None, Some(&mut stg_tex))
            .unwrap();
        let stg_tex = stg_tex.unwrap();

        let d2d_factory: ID2D1Factory1 =
            D2D1CreateFactory(D2D1_FACTORY_TYPE_SINGLE_THREADED, None).unwrap();
        let d2d_device = d2d_factory.CreateDevice(&dxgi_device).unwrap();
        let d2d_ctx = d2d_device
            .CreateDeviceContext(D2D1_DEVICE_CONTEXT_OPTIONS_NONE)
            .unwrap();
        let surface: IDXGISurface = rt_tex.cast().unwrap();
        let props = D2D1_BITMAP_PROPERTIES1 {
            pixelFormat: D2D1_PIXEL_FORMAT {
                format: DXGI_FORMAT_B8G8R8A8_UNORM,
                alphaMode: D2D1_ALPHA_MODE_PREMULTIPLIED,
            },
            dpiX: 96.0,
            dpiY: 96.0,
            bitmapOptions: D2D1_BITMAP_OPTIONS_TARGET | D2D1_BITMAP_OPTIONS_CANNOT_DRAW,
            ..Default::default()
        };
        let bmp = d2d_ctx
            .CreateBitmapFromDxgiSurface(&surface, Some(&props))
            .unwrap();
        d2d_ctx.SetTarget(&bmp);

        let dwrite: IDWriteFactory = DWriteCreateFactory(DWRITE_FACTORY_TYPE_SHARED).unwrap();
        let fmt = dwrite
            .CreateTextFormat(
                w!("Segoe UI"),
                None,
                DWRITE_FONT_WEIGHT_BOLD,
                DWRITE_FONT_STYLE_NORMAL,
                DWRITE_FONT_STRETCH_NORMAL,
                32.0,
                w!("en-US"),
            )
            .unwrap();
        let sample: Vec<u16> = "Hello world from Windows".encode_utf16().collect();
        let layout = dwrite
            .CreateTextLayout(&sample, &fmt, (w - 40) as f32, (h - 20) as f32)
            .unwrap();
        let brush = d2d_ctx
            .CreateSolidColorBrush(
                &D2D1_COLOR_F {
                    r: 0.05,
                    g: 0.05,
                    b: 0.05,
                    a: 1.0,
                },
                None,
            )
            .unwrap();

        d2d_ctx.BeginDraw();
        d2d_ctx.Clear(Some(&D2D1_COLOR_F {
            r: 1.0,
            g: 1.0,
            b: 1.0,
            a: 1.0,
        }));
        d2d_ctx.DrawTextLayout(
            Vector2 { x: 20.0, y: 48.0 },
            &layout,
            &brush,
            D2D1_DRAW_TEXT_OPTIONS_NONE,
        );
        d2d_ctx.EndDraw(None, None).unwrap();

        context.CopyResource(&stg_tex, &rt_tex);
        let mut mapped = D3D11_MAPPED_SUBRESOURCE::default();
        context
            .Map(&stg_tex, 0, D3D11_MAP_READ, 0, Some(&mut mapped))
            .unwrap();
        let row_bytes = (w * 4) as usize;
        let mut out = vec![0u8; row_bytes * h as usize];
        let src_ptr = mapped.pData as *const u8;
        for row in 0..h as usize {
            let src = std::slice::from_raw_parts(src_ptr.add(row * mapped.RowPitch as usize), row_bytes);
            out[row * row_bytes..(row + 1) * row_bytes].copy_from_slice(src);
        }
        context.Unmap(&stg_tex, 0);
        out
    };

    let ocr = WinRtOcrBackend::new("en-US").expect("WinRT OCR init failed");
    let t0 = Instant::now();
    let lines = ocr.recognize_bgra(w, h, &bgra).expect("OCR failed");
    let ocr_ms = t0.elapsed().as_millis();
    let full_text: String = lines
        .iter()
        .map(|l| l.text.as_str())
        .collect::<Vec<_>>()
        .join(" ");
    eprintln!(
        "[OCR LIVE] lang={} latency={}ms text={:?}",
        ocr.language_tag(),
        ocr_ms,
        full_text
    );
    let lower = full_text.to_lowercase();
    assert!(
        lower.contains("hello") && lower.contains("world"),
        "expected OCR to read rendered English text, got: {full_text:?}"
    );
}

/// Verifies OverlayWindow (`WDA_EXCLUDEFROMCAPTURE`) + DirectComposition + Direct2D/DirectWrite
/// initialize cleanly and render Turkish auto-fit overlays on Windows 11.
#[test]
fn live_overlay_window_and_dcomp_render() {
    let win = OverlayWindow::create_primary().expect("OverlayWindow + WDA_EXCLUDEFROMCAPTURE failed");
    let (ow, oh) = win.dimensions();
    let renderer = DirectCompositionRenderer::new(win.hwnd(), ow, oh, 9.5, 42.0, 80)
        .expect("DirectCompositionRenderer init failed");

    let scene = OverlayScene {
        generation: 1,
        enabled: true,
        paused: false,
        screen_width: ow,
        screen_height: oh,
        now_ms: 200,
        blocks: vec![TrackedBlock {
            id: 1,
            rect: RectF::new(80.0, 80.0, 360.0, 36.0),
            source_hash: 1,
            source_text: "Real-time translation active".to_string(),
            translated_text: "Gerçek zamanlı çeviri aktif".to_string(),
            bg_color: RgbaColor::DARK_BG,
            fg_color: RgbaColor::LIGHT_TEXT,
            avg_line_height: 22.0,
            created_at_ms: 0,
            last_seen_ms: 200,
            hwnd: 0,
        }],
    };
    let t0 = Instant::now();
    renderer
        .render(&scene, 200)
        .expect("DirectComposition render frame failed");
    eprintln!(
        "[DCOMP LIVE] rendered {}x{} overlay with WDA_EXCLUDEFROMCAPTURE in {}us",
        ow,
        oh,
        t0.elapsed().as_micros()
    );

    // CRITICAL CLICK-THROUGH PROOF: Verify Win32 `WindowFromPoint` at screen center does NOT
    // hit our topmost 1920x1080 overlay HWND (clicks must pass straight through to apps below!).
    let hit = unsafe {
        windows::Win32::UI::WindowsAndMessaging::WindowFromPoint(
            windows::Win32::Foundation::POINT {
                x: (ow / 2) as i32,
                y: (oh / 2) as i32,
            },
        )
    };
    eprintln!(
        "[CLICK-THROUGH LIVE] overlay_hwnd={:?} window_from_point={:?}",
        win.hwnd(),
        hit
    );
    assert_ne!(
        hit,
        win.hwnd(),
        "Overlay HWND intercepted WindowFromPoint hit-test! Mouse clicks would be blocked!"
    );
    let _ = D2D_RECT_F::default();
}

/// Live DirectWrite verification on narrow Manga/Webtoon speech bubbles with long
/// agglutinative Turkish translations — proves zero text clipping and edge-safe clamping.
#[test]
fn live_manga_webtoon_long_turkish_bubble_fits_without_overflow() {
    let win = OverlayWindow::create_primary().expect("OverlayWindow init failed");
    let (ow, oh) = win.dimensions();
    let renderer = DirectCompositionRenderer::new_for_locale(
        win.hwnd(),
        ow,
        oh,
        9.5,
        42.0,
        80,
        "tr-TR",
        false,
        "tr",
        "Ctrl+Alt+P",
    )
    .expect("DirectCompositionRenderer init failed");

    let cases = [
        (
            "Webtoon narration box",
            RectF::new(420.0, 220.0, 145.0, 115.0),
            "Işık zerresi sessizlik içinde yükseldi ve karanlık girdabı delip geçti; kızgın yağa soğuk su dökülmüşçesine girdap hemen köpürüp şiddetle patladı,",
        ),
        (
            "Narrow vertical manga bubble",
            RectF::new(780.0, 180.0, 92.0, 150.0),
            "Eğer hemen şimdi buradan uzaklaşmazsak karanlık ruhlar hepimizi yutacak, kimse sağ çıkamayacak!",
        ),
        (
            "Screen-corner tight speech bubble",
            RectF::new((ow as f32 - 110.0).max(20.0), (oh as f32 - 110.0).max(20.0), 96.0, 88.0),
            "Dur! O kapıyı açarsan mühür kırılır ve tüm şehir yok olur!",
        ),
        (
            "Standard 2-line movie subtitle",
            RectF::new(360.0, (oh as f32 - 140.0).max(40.0), 760.0, 68.0),
            "Bekle! Gün doğmadan önce tahliye noktasına ulaşmamız gerekiyor, yoksa her şey biter.",
        ),
    ];

    for (label, bubble, tr_text) in cases {
        let m = renderer
            .measure_fitted_block(tr_text, bubble, 20.0, ow as f32, oh as f32)
            .expect("DirectWrite measurement failed");
        eprintln!(
            "[BUBBLE LIVE] {label}: orig={:.0}x{:.0} -> final={:.0}x{:.0} font={:.1}pt text={:.1}x{:.1} fits={}",
            bubble.width,
            bubble.height,
            m.rendered_box.width,
            m.rendered_box.height,
            m.font_size,
            m.text_width,
            m.text_height,
            m.fits_without_clipping
        );
        assert!(
            m.fits_without_clipping,
            "{label} overflowed: text={:.1}x{:.1} in box={:.1}x{:.1}",
            m.text_width, m.text_height, m.rendered_box.width, m.rendered_box.height
        );
        assert!(
            m.rendered_box.x >= 0.0
                && m.rendered_box.y >= 0.0
                && m.rendered_box.right() <= ow as f32
                && m.rendered_box.bottom() <= oh as f32,
            "{label} expanded outside monitor bounds ({ow}x{oh}): {:?}",
            m.rendered_box
        );
    }
}

/// Stress-tests DXGI SwapChain + DirectComposition VSync synchronization across 24 consecutive
/// frames (scrolling boxes, paused pill, clear frame, topmost assertion) to catch driver sync stalls.
#[test]
fn live_dcomp_vsync_multi_frame_sync_stress() {
    let win = OverlayWindow::create_primary().expect("OverlayWindow init failed");
    let (ow, oh) = win.dimensions();
    let renderer = DirectCompositionRenderer::new(win.hwnd(), ow, oh, 9.5, 42.0, 80)
        .expect("DirectCompositionRenderer init failed");

    let t0 = Instant::now();
    for frame in 0..24u64 {
        if frame % 6 == 0 {
            win.assert_topmost();
        }
        let blocks = if frame == 23 {
            Vec::new()
        } else {
            vec![TrackedBlock {
                id: 1,
                rect: RectF::new(120.0, 120.0 + (frame as f32 * 6.0), 420.0, 44.0),
                source_hash: 7,
                source_text: "Frame sync verification".to_string(),
                translated_text: format!("DirectComposition kare senkronizasyonu #{frame}"),
                bg_color: RgbaColor::DARK_BG,
                fg_color: RgbaColor::LIGHT_TEXT,
                avg_line_height: 22.0,
                created_at_ms: 0,
                last_seen_ms: frame * 16,
                hwnd: 0,
            }]
        };
        let scene = OverlayScene {
            generation: frame + 1,
            enabled: true,
            paused: frame == 12,
            screen_width: ow,
            screen_height: oh,
            now_ms: frame * 16,
            blocks,
        };
        renderer
            .render(&scene, frame * 16)
            .expect("DirectComposition multi-frame VSync render failed");
    }
    let elapsed_ms = t0.elapsed().as_millis();
    eprintln!("[SYNC LIVE] 24 DirectComposition VSync frames + Commit() completed in {elapsed_ms}ms");
}

/// Verifies live PerMonitorV2 physical pixel agreement between `list_monitors()` and `OverlayWindow`.
#[test]
fn live_dpi_and_monitor_enumeration_invariants() {
    let monitors = velox_overlay::capture::monitors::list_monitors();
    assert!(!monitors.is_empty());
    let primary = &monitors[0];
    let win = OverlayWindow::create_for_monitor(primary.index)
        .expect("OverlayWindow::create_for_monitor failed");
    let (ow, oh) = win.dimensions();
    eprintln!(
        "[DPI LIVE] monitor[0]={} {}x{} dpi_scale={:.2} overlay={}x{}",
        primary.device_name, primary.width, primary.height, primary.dpi_scale, ow, oh
    );
    assert_eq!((ow, oh), (primary.width, primary.height));
    assert!(primary.dpi_scale >= 0.75 && primary.dpi_scale <= 4.0);
}

/// Live offline ONNX INT8 EN->TR translation benchmark (run with `-- --ignored --nocapture`).
#[test]
#[ignore]
fn live_onnx_int8_en_to_tr_benchmark() {
    let cfg = AppConfig::default();
    let translator = MarianOnnxTranslator::load(
        &cfg.model_dir,
        true,
        cfg.nmt_intra_threads,
        cfg.max_decode_tokens,
    )
    .expect("failed to load ONNX INT8 EN->TR model");

    let samples = [
        "Hardware accelerated screen translation runs completely offline.",
        "Scroll down to read the next paragraph.",
        "File not found. Please check the directory path and try again.",
        "Settings and display options",
        "Welcome back, your system is ready.",
    ];

    for sentence in samples {
        let t0 = Instant::now();
        let tr = translator
            .translate_one(sentence)
            .expect("translation failed");
        let ms = t0.elapsed().as_millis();
        eprintln!("[NMT {ms}ms] {sentence}  ==>  {tr}");
        assert!(!tr.trim().is_empty(), "empty translation for: {sentence}");
        assert!(
            !tr.to_lowercase().contains("müzik"),
            "EOS token collision regression detected in: {tr}"
        );
    }

    let active_mb = current_working_set_mb();
    translator.unload_now();
    let idle_mb = current_working_set_mb();
    eprintln!("[RAM LIVE] active_working_set={active_mb:.1} MB -> post_idle_unload={idle_mb:.1} MB");
    assert!(
        idle_mb < 64.0,
        "expected idle RAM < 64 MB after unload, got {idle_mb:.1} MB"
    );
}
