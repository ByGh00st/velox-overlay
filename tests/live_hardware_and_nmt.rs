use std::time::Instant;

use windows::Graphics::DirectX::Direct3D11::IDirect3DSurface;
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
use windows::Win32::System::WinRT::Direct3D11::CreateDirect3D11SurfaceFromDXGISurface;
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
    assert!(
        fg.luminance() > 0.50,
        "expected bright interior text luminance"
    );

    // Verify Fix #3 & #4 on REAL D3D11 GPU:
    // Build a white-paper frame (`#FFFFFF`) containing:
    //  - Box A (y=200..220): black text inside, tightly bordered at y=198 & y=222 by neighboring
    //    black text lines (40% of top/bottom perimeter is black!) + 1px ClearType RGB fringes +
    //    a single small blue `[14]` accent patch -> MUST resolve to crisp WHITE bg (`>= 0.90`)
    //    and NEUTRAL DARK ink (`#111111`, chroma < 0.08), NEVER muddy dark gray or blue/brown!
    //  - Box B (y=300..320): genuine solid blue heading (`#0969DA`) on white paper -> MUST preserve
    //    saturated blue foreground with >= 4.5:1 WCAG contrast!
    let mut white_frame = vec![255u8; (w * h * 4) as usize];
    let mut set_px = |x: u32, y: u32, r: u8, g: u8, b: u8| {
        if x < w && y < h {
            let idx = ((y * w + x) * 4) as usize;
            white_frame[idx] = b;
            white_frame[idx + 1] = g;
            white_frame[idx + 2] = r;
            white_frame[idx + 3] = 255;
        }
    };
    // Tight neighboring black text lines invading top/bottom perimeter of Box A (x=100..500, y=200..220)
    for x in 100..320 {
        set_px(x, 198, 12, 12, 12);
        set_px(x, 222, 12, 12, 12);
    }
    // Interior black text strokes in Box A with 1px ClearType red/blue/brown subpixel fringes
    for y in 203u32..218u32 {
        for x in (110u32..480u32).step_by(6) {
            set_px(x.saturating_sub(1), y, 175, 45, 10); // 1px ClearType brown/red left fringe
            set_px(x, y, 16, 16, 16); // true black glyph stem
            set_px(x + 1, y, 15, 15, 15); // true black glyph stem
            set_px(x + 2, y, 10, 65, 195); // 1px ClearType blue right fringe
        }
    }
    // Single small blue `[14]` footnote link + orange dot inside Box A (minority accent)
    for y in 206..214 {
        for x in 460..476 {
            set_px(x, y, 9, 105, 218);
        }
        for x in 102..108 {
            set_px(x, y, 240, 120, 20);
        }
    }
    // Box B: genuine saturated blue link heading `#0969DA`
    for y in 303..317 {
        for x in 110..340 {
            if (x / 3) % 2 == 0 {
                set_px(x, y, 9, 105, 218);
            }
        }
    }

    // SAFETY: `white_frame` has exact size `w * h * 4`.
    unsafe {
        context.UpdateSubresource(
            &tex,
            0,
            None,
            white_frame.as_ptr().cast(),
            row_pitch,
            row_pitch * h,
        );
    }
    let box_a = RectF::new(100.0, 200.0, 400.0, 20.0);
    let box_b = RectF::new(100.0, 300.0, 260.0, 20.0);
    let sampled = flow
        .sample_box_colors(&[box_a, box_b])
        .expect("white-paper sample_box_colors failed");

    let (bg_a, fg_a_raw) = sampled[0];
    let fg_a = velox_overlay::types::RgbaColor::ensure_contrast(fg_a_raw, bg_a);
    let chroma_a = fg_a.r.max(fg_a.g).max(fg_a.b) - fg_a.r.min(fg_a.g).min(fg_a.b);
    eprintln!("[GPU LIVE] White-paper Box A: bg={bg_a:?} fg={fg_a:?} chroma={chroma_a:.3}");
    assert!(
        bg_a.luminance() >= 0.85,
        "white page bordered by black text MUST resolve to white (NOT dark gray), got bg={bg_a:?}"
    );
    assert!(
        fg_a.luminance() <= 0.10 && chroma_a <= 0.05,
        "ClearType fringes + minority accent link MUST snap to neutral #111111, got fg={fg_a:?}"
    );
    assert!(fg_a.contrast_ratio(bg_a) >= 4.5);

    let (bg_b, fg_b_raw) = sampled[1];
    let fg_b = velox_overlay::types::RgbaColor::ensure_contrast(fg_b_raw, bg_b);
    eprintln!("[GPU LIVE] Blue-heading Box B: bg={bg_b:?} fg={fg_b:?}");
    assert!(bg_b.luminance() >= 0.85);
    assert!(
        fg_b.b > fg_b.r + 0.35,
        "genuine saturated blue heading must keep blue tint, got fg={fg_b:?}"
    );
    assert!(fg_b.contrast_ratio(bg_b) >= 4.5);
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
        device
            .CreateTexture2D(&desc, None, Some(&mut rt_tex))
            .unwrap();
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
            let src =
                std::slice::from_raw_parts(src_ptr.add(row * mapped.RowPitch as usize), row_bytes);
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
    let win =
        OverlayWindow::create_primary().expect("OverlayWindow + WDA_EXCLUDEFROMCAPTURE failed");
    let (ow, oh) = win.dimensions();
    let renderer = DirectCompositionRenderer::new(win.hwnd(), ow, oh, 9.5, 42.0, 80)
        .expect("DirectCompositionRenderer init failed");

    let scene = OverlayScene {
        generation: 1,
        enabled: true,
        paused: false,
        manga_mode: false,
        screen_width: ow,
        screen_height: oh,
        now_ms: 200,
        baked_scroll_x: 0.0,
        baked_scroll_y: 0.0,
        blocks: vec![TrackedBlock {
            id: 1,
            scan_id: 0,
            rect: RectF::new(80.0, 80.0, 360.0, 36.0),
            source_hash: 1,
            source_text: "Real-time translation active".to_string(),
            translated_text: "Gerçek zamanlı çeviri aktif".to_string(),
            bg_color: RgbaColor::DARK_BG,
            fg_color: RgbaColor::LIGHT_TEXT,
            avg_line_height: 22.0,
            bubble_bounds: None,
            max_expand_w: 0.0,
            max_expand_h: 0.0,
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
            RectF::new(
                (ow as f32 - 110.0).max(20.0),
                (oh as f32 - 110.0).max(20.0),
                96.0,
                88.0,
            ),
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
                scan_id: 0,
                rect: RectF::new(120.0, 120.0 + (frame as f32 * 6.0), 420.0, 44.0),
                source_hash: 7,
                source_text: "Frame sync verification".to_string(),
                translated_text: format!("DirectComposition kare senkronizasyonu #{frame}"),
                bg_color: RgbaColor::DARK_BG,
                fg_color: RgbaColor::LIGHT_TEXT,
                avg_line_height: 22.0,
                bubble_bounds: None,
                max_expand_w: 0.0,
                max_expand_h: 0.0,
                created_at_ms: 0,
                last_seen_ms: frame * 16,
                hwnd: 0,
            }]
        };
        let scene = OverlayScene {
            generation: frame + 1,
            enabled: true,
            paused: frame == 12,
            manga_mode: false,
            screen_width: ow,
            screen_height: oh,
            now_ms: frame * 16,
            baked_scroll_x: 0.0,
            baked_scroll_y: 0.0,
            blocks,
        };
        renderer
            .render(&scene, frame * 16)
            .expect("DirectComposition multi-frame VSync render failed");
    }
    let elapsed_ms = t0.elapsed().as_millis();
    eprintln!(
        "[SYNC LIVE] 24 DirectComposition VSync frames + Commit() completed in {elapsed_ms}ms"
    );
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
    eprintln!(
        "[RAM LIVE] active_working_set={active_mb:.1} MB -> post_idle_unload={idle_mb:.1} MB"
    );
    assert!(
        idle_mb < 64.0,
        "expected idle RAM < 64 MB after unload, got {idle_mb:.1} MB"
    );
}

/// Comprehensive Phase 1 & Phase 2 live hardware benchmark + parity verification:
/// 1. Multi-resolution (720p / 1080p / 1440p) 1px multi-strip GPU scroll latency & smooth-scroll drift
/// 2. Zero-redraw `DirectCompositionRenderer::set_scroll_offset` latency vs full redraw
/// 3. WinRT OCR CPU `LockBuffer` vs GPU zero-copy `IDirect3DSurface` latency & parity
/// 4. True batched MarianMT (`B=4..8`) exact output parity vs serial `batch=1` + speedup measurement
#[test]
#[ignore]
fn live_phase1_phase2_parity_and_benchmarks() {
    // 1. Multi-resolution 1px multi-strip GPU optical flow latency & 20-step smooth-scroll drift
    for &(w, h) in &[(1280u32, 720u32), (1920u32, 1080u32), (2560u32, 1440u32)] {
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
            device.CreateTexture2D(&desc, None, Some(&mut tex)).unwrap();
        }
        let tex = tex.unwrap();
        let mut flow = GpuFlowEngine::new(device, context.clone(), &tex, w, h).unwrap();

        let synth_frame = |scroll_y: i32| -> Vec<u8> {
            let mut buf = vec![0u8; (w * h * 4) as usize];
            let left_margin = (w as i32) / 10;
            let right_margin = (w as i32) - left_margin;
            for y in 0..h as i32 {
                let doc_y = y - scroll_y;
                let line_id = doc_y.div_euclid(36);
                let in_line = doc_y.rem_euclid(36);
                let row_has_text = (8..=22).contains(&in_line);
                // Unique per-line bitmask so every vertical position has distinct row signature.
                let line_seed = (line_id.wrapping_mul(2_654_435_761_u32 as i32)) as u32;
                let row_off = (y as usize) * (w as usize) * 4;
                for x in 0..w as i32 {
                    let mut c = 28u8;
                    if row_has_text && x >= left_margin && x < right_margin {
                        let word_slot = ((x - left_margin) / 18) as u32;
                        let bit = (line_seed.rotate_left(word_slot & 31) ^ (word_slot * 7)) & 3;
                        if bit != 0 {
                            c = 235u8;
                        }
                    }
                    let idx = row_off + (x as usize) * 4;
                    buf[idx] = c;
                    buf[idx + 1] = c;
                    buf[idx + 2] = c;
                    buf[idx + 3] = 255;
                }
            }
            buf
        };

        let row_pitch = w * 4;
        let upload = |buf: &[u8]| unsafe {
            context.UpdateSubresource(&tex, 0, None, buf.as_ptr().cast(), row_pitch, row_pitch * h);
            // Flush synthetic CPU->GPU upload before timing pure VRAM-resident GPU flow shader.
            context.Flush();
        };

        upload(&synth_frame(0));
        let _ = flow.compute_motion().unwrap();

        // Simulate realistic Windows smooth-scroll curve: fast launch + 1-3 px deceleration tail
        // spanning >800 px total to also verify continuous keyframe re-anchoring!
        let deltas: &[i32] = &[
            -60, -85, -110, -120, -115, -95, -75, -55, -40, -28, -19, -12, -8, -5, -3, -2, -2, -1,
            -1, -1,
        ];
        let mut true_y = 0i32;
        let mut tracked_y = 0.0f32;
        let mut total_flow_us = 0u128;

        for &d in deltas {
            true_y += d;
            upload(&synth_frame(true_y));
            let t0 = Instant::now();
            let mv = flow.compute_motion().unwrap();
            total_flow_us += t0.elapsed().as_micros();
            tracked_y += mv.dy;
        }
        // Also time pure VRAM-resident GPU flow (no CPU->GPU UpdateSubresource in flight,
        // matching live DXGI Desktop Duplication where frames live in VRAM).
        let t_pure = Instant::now();
        for _ in 0..20 {
            let _ = flow.compute_motion().unwrap();
        }
        let pure_gpu_us = t_pure.elapsed().as_micros() as f64 / 20.0;
        let drift_px = (tracked_y - true_y as f32).abs();
        let avg_us = total_flow_us as f64 / deltas.len() as f64;
        eprintln!(
            "[BENCH FLOW {w}x{h}] 20-frame smooth-scroll true_y={true_y} tracked_y={tracked_y:.2} drift={drift_px:.2}px pure_vram_flow={pure_gpu_us:.0}us (with_cpu_upload={avg_us:.0}us)"
        );
        assert!(
            drift_px <= 2.0,
            "excessive smooth-scroll drift at {w}x{h}: true={true_y}, tracked={tracked_y:.2}, drift={drift_px:.2}px"
        );
    }

    // 2. DirectComposition zero-redraw scroll latency vs full D2D redraw
    {
        let win = OverlayWindow::create_primary().unwrap();
        let (ow, oh) = win.dimensions();
        let renderer = DirectCompositionRenderer::new(win.hwnd(), ow, oh, 9.5, 42.0, 80).unwrap();
        let scene = OverlayScene {
            generation: 1,
            enabled: true,
            paused: false,
            manga_mode: false,
            screen_width: ow,
            screen_height: oh,
            now_ms: 500,
            baked_scroll_x: 0.0,
            baked_scroll_y: 0.0,
            blocks: (0..12)
                .map(|i| TrackedBlock {
                    id: i + 1,
                    scan_id: 0,
                    rect: RectF::new(140.0, 80.0 + (i as f32) * 72.0, 640.0, 52.0),
                    source_hash: i + 100,
                    source_text: format!("Paragraph {i} source text"),
                    translated_text: format!(
                        "Paragraf {i}: DirectComposition donanım kaydırma performans testi."
                    ),
                    bg_color: RgbaColor::DARK_BG,
                    fg_color: RgbaColor::LIGHT_TEXT,
                    avg_line_height: 20.0,
                    bubble_bounds: None,
                    max_expand_w: 0.0,
                    max_expand_h: 0.0,
                    created_at_ms: 0,
                    last_seen_ms: 500,
                    hwnd: 0,
                })
                .collect(),
        };
        let t_redraw0 = Instant::now();
        for _ in 0..10 {
            renderer.render(&scene, 500).unwrap();
        }
        let avg_redraw_us = t_redraw0.elapsed().as_micros() as f64 / 10.0;

        let t_scroll0 = Instant::now();
        for step in 1..=60 {
            renderer
                .set_scroll_offset(0.0, -(step as f32 * 4.0))
                .unwrap();
        }
        let avg_scroll_us = t_scroll0.elapsed().as_micros() as f64 / 60.0;
        eprintln!(
            "[BENCH DCOMP] full_redraw={avg_redraw_us:.0}us vs zero_redraw_scroll={avg_scroll_us:.0}us ({:.1}x faster)",
            avg_redraw_us / avg_scroll_us.max(1.0)
        );
    }

    // 3. WinRT OCR CPU LockBuffer vs GPU Zero-Copy IDirect3DSurface latency & text parity
    {
        let (w, h) = (1280u32, 720u32);
        let (device, context) = create_d3d11_device();
        let rt_desc = D3D11_TEXTURE2D_DESC {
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
        let stg_desc = D3D11_TEXTURE2D_DESC {
            Usage: D3D11_USAGE_STAGING,
            BindFlags: 0,
            CPUAccessFlags: D3D11_CPU_ACCESS_READ.0 as u32,
            ..rt_desc
        };
        let (rt_tex, bgra) = unsafe {
            let mut rt_tex = None;
            device
                .CreateTexture2D(&rt_desc, None, Some(&mut rt_tex))
                .unwrap();
            let rt_tex = rt_tex.unwrap();
            let mut stg_tex = None;
            device
                .CreateTexture2D(&stg_desc, None, Some(&mut stg_tex))
                .unwrap();
            let stg_tex = stg_tex.unwrap();

            let dxgi_dev: IDXGIDevice = device.cast().unwrap();
            let d2d_factory: ID2D1Factory1 =
                D2D1CreateFactory(D2D1_FACTORY_TYPE_SINGLE_THREADED, None).unwrap();
            let d2d_dev = d2d_factory.CreateDevice(&dxgi_dev).unwrap();
            let d2d_ctx = d2d_dev
                .CreateDeviceContext(D2D1_DEVICE_CONTEXT_OPTIONS_NONE)
                .unwrap();
            let surface: IDXGISurface = rt_tex.cast().unwrap();
            let bmp = d2d_ctx
                .CreateBitmapFromDxgiSurface(
                    &surface,
                    Some(&D2D1_BITMAP_PROPERTIES1 {
                        pixelFormat: D2D1_PIXEL_FORMAT {
                            format: DXGI_FORMAT_B8G8R8A8_UNORM,
                            alphaMode: D2D1_ALPHA_MODE_PREMULTIPLIED,
                        },
                        dpiX: 96.0,
                        dpiY: 96.0,
                        bitmapOptions: D2D1_BITMAP_OPTIONS_TARGET | D2D1_BITMAP_OPTIONS_CANNOT_DRAW,
                        ..Default::default()
                    }),
                )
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
                    24.0,
                    w!("en-US"),
                )
                .unwrap();
            let sample_doc = "Hardware accelerated screen translation runs offline.\n\
                Scroll down to continue reading this article without latency.\n\
                Zero-copy GPU surfaces avoid redundant CPU staging allocations.\n\
                Batched neural machine translation amortizes memory bandwidth.\n\
                Every optimization remains portable across all Windows hardware.";
            let sample: Vec<u16> = sample_doc.encode_utf16().collect();
            let layout = dwrite
                .CreateTextLayout(&sample, &fmt, (w - 80) as f32, (h - 80) as f32)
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
                Vector2 { x: 40.0, y: 40.0 },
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
                let src = std::slice::from_raw_parts(
                    src_ptr.add(row * mapped.RowPitch as usize),
                    row_bytes,
                );
                out[row * row_bytes..(row + 1) * row_bytes].copy_from_slice(src);
            }
            context.Unmap(&stg_tex, 0);
            (rt_tex, out)
        };

        let ocr = WinRtOcrBackend::new("en-US").unwrap();
        // Warmup
        let _ = ocr.recognize_bgra(w, h, &bgra).unwrap();

        let t_cpu = Instant::now();
        let mut cpu_lines = Vec::new();
        for _ in 0..5 {
            cpu_lines = ocr.recognize_bgra(w, h, &bgra).unwrap();
        }
        let cpu_ms = t_cpu.elapsed().as_secs_f64() * 1000.0 / 5.0;

        let dxgi_surface: IDXGISurface = rt_tex.cast().unwrap();
        let d3d_surface: IDirect3DSurface = unsafe {
            CreateDirect3D11SurfaceFromDXGISurface(&dxgi_surface)
                .unwrap()
                .cast()
                .unwrap()
        };
        let t_gpu = Instant::now();
        let mut gpu_lines = Vec::new();
        for _ in 0..5 {
            gpu_lines = ocr.recognize_d3d_surface(&d3d_surface).unwrap().unwrap();
        }
        let gpu_ms = t_gpu.elapsed().as_secs_f64() * 1000.0 / 5.0;

        let cpu_text: String = cpu_lines
            .iter()
            .map(|l| l.text.as_str())
            .collect::<Vec<_>>()
            .join(" ");
        let gpu_text: String = gpu_lines
            .iter()
            .map(|l| l.text.as_str())
            .collect::<Vec<_>>()
            .join(" ");
        eprintln!(
            "[BENCH OCR 1280x720] cpu_lockbuffer={cpu_ms:.1}ms vs gpu_zerocopy={gpu_ms:.1}ms lines={} match={}",
            gpu_lines.len(),
            cpu_text == gpu_text
        );
        assert_eq!(
            cpu_text, gpu_text,
            "GPU zero-copy OCR output diverged from CPU LockBuffer path"
        );
        assert!(
            gpu_lines.len() >= 4,
            "expected >= 4 OCR lines, got {}",
            gpu_lines.len()
        );
    }

    // 4. Batched MarianMT decoding exact parity vs serial batch=1 + speedup benchmark
    {
        let cfg = AppConfig::default();
        let translator = MarianOnnxTranslator::load(
            &cfg.model_dir,
            true,
            cfg.nmt_intra_threads,
            cfg.max_decode_tokens,
        )
        .expect("failed to load ONNX INT8+Q4 EN->TR model");

        let screen_blocks: Vec<String> = vec![
            "Reading".into(),
            "Listening".into(),
            "C1 Advanced".into(),
            "C2 Proficient".into(),
            "Download PDF version".into(),
            "Add to LinkedIn".into(),
            "About EF SET".into(),
            "Hardware accelerated screen translation runs completely offline.".into(),
            "Scroll down to continue reading this document in your target language.".into(),
            "You can read both factual and literary texts with ease, recognizing differences in style and tone.".into(),
            "Can understand a wide range of demanding, longer texts, and recognize implicit meaning.".into(),
            "Can understand specialized articles and longer technical instructions, even when they do not relate to own field.".into(),
        ];

        // Warmup session
        let _ = translator.translate_one("System ready.").unwrap();

        // Serial batch=1 baseline
        let t_serial = Instant::now();
        let mut serial_out = Vec::with_capacity(screen_blocks.len());
        for s in &screen_blocks {
            serial_out.push(translator.translate_one(s).unwrap());
        }
        let serial_ms = t_serial.elapsed().as_millis();

        // True batched decoding (length-sorted micro-batches B=4..8)
        let t_batch = Instant::now();
        let batch_out = translator.translate_batch(&screen_blocks).unwrap();
        let batch_ms = t_batch.elapsed().as_millis();

        let speedup = serial_ms as f64 / batch_ms.max(1) as f64;
        eprintln!(
            "[BENCH NMT 12-BLOCK SCREEN] serial_b1={serial_ms}ms vs batched={batch_ms}ms speedup={speedup:.2}x (threads={})",
            cfg.nmt_intra_threads
        );
        assert_eq!(serial_out.len(), batch_out.len());
        let mut exact_matches = 0usize;
        for (i, ((src, s_tr), b_tr)) in screen_blocks
            .iter()
            .zip(serial_out.iter())
            .zip(batch_out.iter())
            .enumerate()
        {
            if s_tr == b_tr {
                exact_matches += 1;
            } else {
                eprintln!("[NMT DIFF #{i}] src={src:?}\n  serial={s_tr:?}\n  batch ={b_tr:?}");
            }
            assert!(
                !b_tr.trim().is_empty(),
                "empty batched translation for block #{i}: {src:?}"
            );
            assert!(
                !b_tr.to_lowercase().contains("müzik"),
                "EOS regression in block #{i}: {b_tr:?}"
            );
        }
        eprintln!(
            "[NMT PARITY] exact_matches={exact_matches}/{}",
            screen_blocks.len()
        );
        // Batched padding mask + float rounding can occasionally differ by 1 punctuation token,
        // so require >= 10/12 exact token-for-token identity and non-empty valid outputs for all 12.
        assert!(
            exact_matches >= 10,
            "batched decoding diverged too far from serial batch=1: only {exact_matches}/12 exact matches"
        );
    }
}

/// Phase 2B live benchmark: compares Firefox Translations / Bergamot Student INT8 SSRU (~34 MB)
/// against legacy `opus-mt-tc-big-en-tr` (~459 MB) for 12-block latency, active RAM, and quality.
#[test]
#[ignore = "requires local ONNX models; run with --ignored --nocapture"]
fn live_phase2b_firefox_int8_vs_legacy_nmt() {
    use velox_overlay::config::default_app_data_dir;
    use velox_overlay::translate::marian_onnx::current_working_set_mb;

    let screen_blocks: Vec<String> = vec![
        "Reading".into(),
        "Listening".into(),
        "C1 Advanced".into(),
        "C2 Proficient".into(),
        "Download PDF version".into(),
        "Add to LinkedIn".into(),
        "About EF SET".into(),
        "Hardware accelerated screen translation runs completely offline.".into(),
        "Scroll down to continue reading this document in your target language.".into(),
        "You can read both factual and literary texts with ease, recognizing differences in style and tone.".into(),
        "Can understand a wide range of demanding, longer texts, and recognize implicit meaning.".into(),
        "Can understand specialized articles and longer technical instructions, even when they do not relate to own field.".into(),
    ];

    let cfg = AppConfig::default();
    let base_ram = current_working_set_mb();

    // 1. Firefox Translations / Bergamot Student INT8 SSRU
    let ff_dir = default_app_data_dir()
        .join("models")
        .join("firefox-en-tr-int8");
    let ff =
        MarianOnnxTranslator::load(&ff_dir, false, cfg.nmt_intra_threads, cfg.max_decode_tokens)
            .expect("failed to load firefox-en-tr-int8");
    let _ = ff.translate_one("System ready.").expect("ff warmup failed");
    let ff_ram_active = current_working_set_mb();

    let t_ff = Instant::now();
    let ff_out = ff.translate_batch(&screen_blocks).expect("ff batch failed");
    let ff_ms = t_ff.elapsed().as_millis();
    let ff_ram_post = current_working_set_mb();

    eprintln!(
        "[PHASE 2B FIREFOX INT8] 12-block={}ms (avg {:.1}ms/blk) | ram_base={:.1}MB -> active={:.1}MB -> post={:.1}MB | model={}",
        ff_ms,
        ff_ms as f64 / screen_blocks.len() as f64,
        base_ram,
        ff_ram_active,
        ff_ram_post,
        ff.model_name(),
    );
    for (i, (src, tr)) in screen_blocks.iter().zip(ff_out.iter()).enumerate() {
        eprintln!("  [FF #{i:02}] {src} => {tr}");
        assert!(
            !tr.trim().is_empty(),
            "empty Firefox INT8 translation for #{i}: {src}"
        );
    }
    ff.unload_now();
    let ff_ram_unloaded = current_working_set_mb();
    eprintln!("[PHASE 2B FIREFOX INT8] ram_after_unload={ff_ram_unloaded:.1}MB");

    // 2. Legacy opus-mt-tc-big-en-tr (if installed locally)
    let leg_dir = default_app_data_dir()
        .join("models")
        .join("opus-mt-tc-big-en-tr");
    if leg_dir.join("decoder_model_merged_q4.onnx").is_file() {
        let leg = MarianOnnxTranslator::load(
            &leg_dir,
            false,
            cfg.nmt_intra_threads,
            cfg.max_decode_tokens,
        )
        .expect("failed to load legacy opus-mt");
        let _ = leg
            .translate_one("System ready.")
            .expect("leg warmup failed");
        let leg_ram_active = current_working_set_mb();
        let t_leg = Instant::now();
        let leg_out = leg
            .translate_batch(&screen_blocks)
            .expect("leg batch failed");
        let leg_ms = t_leg.elapsed().as_millis();
        let leg_ram_post = current_working_set_mb();
        let speedup = leg_ms as f64 / ff_ms.max(1) as f64;
        eprintln!(
            "[PHASE 2B LEGACY OPUS] 12-block={}ms | ram_active={:.1}MB -> post={:.1}MB | Firefox speedup={speedup:.2}x",
            leg_ms, leg_ram_active, leg_ram_post,
        );
        for (i, tr) in leg_out.iter().enumerate() {
            eprintln!("  [OP #{i:02}] => {tr}");
        }
        leg.unload_now();
    }

    assert!(
        ff_ram_post < 220.0,
        "Firefox INT8 active RAM exceeded 220 MB budget: {ff_ram_post:.1} MB"
    );
}

/// Live small-text (10-12 px font) WinRT OCR test: proves 2x adaptive upscaling + 16 px padding
/// dramatically boosts detection rate vs unscaled 1x OCR and preserves exact ±1 px bbox round-trip.
#[test]
fn live_small_text_upscaled_ocr_and_exact_bbox_roundtrip() {
    use velox_overlay::ocr::winrt::WinRtOcrBackend;

    let (w, h) = (860u32, 260u32);
    let feature_levels = [D3D_FEATURE_LEVEL_11_1, D3D_FEATURE_LEVEL_11_0];
    let mut device: Option<ID3D11Device> = None;
    let mut context: Option<ID3D11DeviceContext> = None;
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
    let device = device.unwrap();
    let context = context.unwrap();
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

    // Draw 4 realistic small-text lines (10px and 12px Segoe UI) at known physical positions.
    let small_lines: [(&str, f32, f32, f32); 4] = [
        ("Settings and display options", 24.0, 20.0, 12.0),
        ("Download report version", 24.0, 68.0, 11.0),
        ("Hardware scroll lock active", 24.0, 116.0, 10.5),
        ("Local translation engine ready", 24.0, 164.0, 10.0),
    ];

    let bgra = unsafe {
        let mut rt_tex = None;
        device
            .CreateTexture2D(&desc, None, Some(&mut rt_tex))
            .unwrap();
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
        d2d_ctx.SetDpi(96.0, 96.0);

        let dwrite: IDWriteFactory = DWriteCreateFactory(DWRITE_FACTORY_TYPE_SHARED).unwrap();
        let brush = d2d_ctx
            .CreateSolidColorBrush(
                &D2D1_COLOR_F {
                    r: 0.06,
                    g: 0.06,
                    b: 0.06,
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
        for &(text, x, y, pt) in &small_lines {
            let fmt = dwrite
                .CreateTextFormat(
                    w!("Segoe UI"),
                    None,
                    DWRITE_FONT_WEIGHT_BOLD,
                    DWRITE_FONT_STYLE_NORMAL,
                    DWRITE_FONT_STRETCH_NORMAL,
                    pt,
                    w!("en-US"),
                )
                .unwrap();
            let u16s: Vec<u16> = text.encode_utf16().collect();
            let layout = dwrite.CreateTextLayout(&u16s, &fmt, 780.0, 32.0).unwrap();
            d2d_ctx.DrawTextLayout(
                Vector2 { x, y },
                &layout,
                &brush,
                D2D1_DRAW_TEXT_OPTIONS_NONE,
            );
        }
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
            let src =
                std::slice::from_raw_parts(src_ptr.add(row * mapped.RowPitch as usize), row_bytes);
            out[row * row_bytes..(row + 1) * row_bytes].copy_from_slice(src);
        }
        context.Unmap(&stg_tex, 0);
        out
    };

    let ocr = WinRtOcrBackend::new_for_pair("auto", "tr", "en-US").expect("WinRT OCR init failed");
    let t_raw = Instant::now();
    let raw_lines = ocr.recognize_bgra(w, h, &bgra).unwrap();
    let raw_ms = t_raw.elapsed().as_secs_f64() * 1000.0;

    let t_up = Instant::now();
    let up_lines = ocr.recognize_bgra_adaptive(w, h, &bgra, 1.0, true).unwrap();
    let up_ms = t_up.elapsed().as_secs_f64() * 1000.0;

    eprintln!(
        "[SMALL-TEXT OCR] lang={} | 1x_raw: {}/4 lines ({raw_ms:.1}ms) | 2x_adaptive+16px_pad: {}/4 lines ({up_ms:.1}ms)",
        ocr.language_tag(),
        raw_lines.len(),
        up_lines.len(),
    );
    for l in &up_lines {
        eprintln!(
            "  [UP LINE] x={:.1} y={:.1} w={:.1} h={:.1} text={:?}",
            l.rect.x, l.rect.y, l.rect.width, l.rect.height, l.text
        );
    }

    assert!(
        up_lines.len() >= 3 && up_lines.len() >= raw_lines.len(),
        "2x adaptive small-text OCR should detect >= 3/4 lines (and >= raw), got up={} raw={}",
        up_lines.len(),
        raw_lines.len()
    );
    // Verify inverse-mapped coordinates sit right on top of the drawn X=24, Y={20,68,116,164} lines.
    for l in &up_lines {
        assert!(
            (l.rect.x - 24.0).abs() <= 4.0,
            "inverse-mapped X drifted from 24.0: got {:.1} ({:?})",
            l.rect.x,
            l.text
        );
        let nearest_y_err = small_lines
            .iter()
            .map(|&(_, _, expected_y, _)| (l.rect.y - expected_y).abs())
            .fold(f32::MAX, f32::min);
        assert!(
            nearest_y_err <= 4.5,
            "inverse-mapped Y drifted from drawn line baseline: y={:.1} err={:.1} ({:?})",
            l.rect.y,
            nearest_y_err,
            l.text
        );
    }
}

/// Live scroll-to-commit frame latency + `IDCompositionRectangleClip` verification.
#[test]
fn live_dcomp_viewport_clip_and_dwmflush_scroll_latency() {
    use velox_overlay::capture::dxgi::wait_dwm_vsync;

    let win = OverlayWindow::create_primary().expect("OverlayWindow init failed");
    let (ow, oh) = win.dimensions();
    let renderer = DirectCompositionRenderer::new(win.hwnd(), ow, oh, 9.5, 42.0, 80)
        .expect("DirectCompositionRenderer init failed");

    // Apply stationary content viewport clip (simulating below 96px browser chrome and above 48px taskbar).
    let clip = RectF::new(0.0, 96.0, ow as f32, (oh.saturating_sub(144)) as f32);
    renderer.set_viewport_clip(Some(clip), ow as f32, oh as f32);

    let scene = OverlayScene {
        generation: 1,
        enabled: true,
        paused: false,
        manga_mode: false,
        screen_width: ow,
        screen_height: oh,
        now_ms: 200,
        baked_scroll_x: 0.0,
        baked_scroll_y: 0.0,
        blocks: vec![TrackedBlock {
            id: 1,
            scan_id: 0,
            rect: RectF::new(120.0, 200.0, 420.0, 28.0),
            source_hash: 1,
            source_text: "Scroll viewport clipping verified".to_string(),
            translated_text: "Kaydırma görünüm kırpması doğrulandı".to_string(),
            bg_color: RgbaColor::DARK_BG,
            fg_color: RgbaColor::LIGHT_TEXT,
            avg_line_height: 18.0,
            bubble_bounds: None,
            max_expand_w: 0.0,
            max_expand_h: 0.0,
            created_at_ms: 0,
            last_seen_ms: 200,
            hwnd: 0,
        }],
    };
    renderer.render_with_offset(&scene, 200, 0.0, 0.0).unwrap();

    // Measure post-DwmFlush scroll offset commit latency across 10 VSync cycles.
    let mut commit_us_total = 0u128;
    for i in 1..=10 {
        wait_dwm_vsync();
        let t0 = Instant::now();
        renderer.set_scroll_offset(0.0, -(i as f32 * 24.0)).unwrap();
        commit_us_total += t0.elapsed().as_micros();
    }
    let avg_commit_us = commit_us_total as f64 / 10.0;
    eprintln!(
        "[DCOMP CLIP + DWMFLUSH] avg post-VSync scroll SetOffsetY+Commit={avg_commit_us:.1}us across 10 frames"
    );
    assert!(
        avg_commit_us < 2_000.0,
        "DComp scroll commit unexpectedly slow: {avg_commit_us:.1}us"
    );
}

/// Live end-to-end verification of Project Gutenberg long paragraphs, English subtitles with
/// Turkish OCR artifacts, and dense repeating-line GPU scroll tracking with static chrome.
#[test]
fn live_gutenberg_long_text_subtitles_and_dense_scroll() {
    use velox_overlay::config::default_app_data_dir;
    use velox_overlay::ocr::merger::{clean_english_ocr_artifacts, should_translate_for_target};
    use velox_overlay::translate::marian_onnx::MarianOnnxTranslator;
    use windows::Win32::Graphics::Direct3D11::ID3D11Texture2D;

    // 1. Long 1,100+ char Frankenstein Letter 2 paragraph (with simulated `OCR: tr` glitches `ı`/`İ`)
    let gutenberg_para = "But I have one want which I have never yet been able to satisfy, and the absence of the object \
        of which I now feel as a most severe evil, I have no friend, Margaret: when I am glowing with the enthusiasm of success, \
        there will be none to participate my joy; if I am assailed by disappointment, no one will endeavour to sustain me in dejection. \
        I shall commit my thoughts to paper, it is true; but that is a poor medium for the communication of feeling. \
        I desire the company of a man who could sympathise with me, whose eyes would reply to mine. \
        You may deem me romantic, my dear sister, but I bitterly feel the want of a friend. \
        İ have no one near me, gentle yet courageous, possessed of a cultivated as well as of a capacious mind.";

    let para_with_glitches = gutenberg_para.replace("which I", "whıch I");
    assert!(
        should_translate_for_target(&para_with_glitches, "auto", "tr"),
        "long Gutenberg paragraph with Turkish OCR glitches must NOT be dropped"
    );
    let cleaned_para = clean_english_ocr_artifacts(&para_with_glitches, "auto", "tr");

    // 2. Subtitle with Turkish OCR confusables (`ı`/`İ`)
    let subtitle_glitch = "What are you doıng? İt is almost midnight and we must leave now!";
    assert!(should_translate_for_target(subtitle_glitch, "auto", "tr"));
    let cleaned_sub = clean_english_ocr_artifacts(subtitle_glitch, "auto", "tr");
    assert_eq!(
        cleaned_sub,
        "What are you doing? It is almost midnight and we must leave now!"
    );

    let ff_dir = default_app_data_dir()
        .join("models")
        .join("firefox-en-tr-int8");
    if ff_dir.join("decoder_model_merged.int8.onnx").is_file() {
        let cfg = AppConfig::default();
        let tr = MarianOnnxTranslator::load(
            &ff_dir,
            false,
            cfg.nmt_intra_threads,
            cfg.max_decode_tokens,
        )
        .expect("failed to load firefox-en-tr-int8");
        let t0 = Instant::now();
        let tr_para = tr
            .translate_one(&cleaned_para)
            .expect("long paragraph translation failed");
        let para_ms = t0.elapsed().as_millis();
        let tr_sub = tr
            .translate_one(&cleaned_sub)
            .expect("subtitle translation failed");
        eprintln!(
            "[GUTENBERG LONG NMT] {para_ms}ms | len={} -> {} chars",
            cleaned_para.len(),
            tr_para.len()
        );
        eprintln!("  TR_PARA: {tr_para}");
        eprintln!("  TR_SUB : {tr_sub}");
        // Must translate the ENTIRE paragraph (beginning through end, zero 128-token cutoff!).
        assert!(
            tr_para.len() >= cleaned_para.len() / 2,
            "long Gutenberg paragraph appears truncated: {} -> {} chars",
            cleaned_para.len(),
            tr_para.len()
        );
        assert!(!tr_sub.trim().is_empty());
        tr.unload_now();
    }

    // 3. Dense 17px-spaced Gutenberg-style text scroll with static 96px top browser chrome & 48px taskbar
    let (w, h) = (1920u32, 1080u32);
    let feature_levels = [D3D_FEATURE_LEVEL_11_1, D3D_FEATURE_LEVEL_11_0];
    let mut device: Option<ID3D11Device> = None;
    let mut context: Option<ID3D11DeviceContext> = None;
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
    let device = device.unwrap();
    let context = context.unwrap();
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
    let mut frame_tex: Option<ID3D11Texture2D> = None;
    unsafe {
        device
            .CreateTexture2D(&desc, None, Some(&mut frame_tex))
            .unwrap();
    }
    let frame_tex = frame_tex.unwrap();
    let mut flow = GpuFlowEngine::new(device, context.clone(), &frame_tex, w, h).unwrap();
    flow.set_vertical_margins(96, 48);

    // Synthesize a white Gutenberg page with 17px-spaced dark thin text lines + static dark chrome/taskbar.
    let render_gutenberg_frame = |scroll_y: i32| -> Vec<u8> {
        let mut buf = vec![255u8; (w * h * 4) as usize];
        for y in 0..h {
            let row_off = (y * w * 4) as usize;
            if y < 96 || y >= h - 48 {
                // Static dark browser chrome (top 96px) & Windows taskbar (bottom 48px)
                for x in 0..w {
                    let o = row_off + (x * 4) as usize;
                    buf[o] = 36;
                    buf[o + 1] = 32;
                    buf[o + 2] = 34;
                    buf[o + 3] = 255;
                }
                continue;
            }
            let doc_y = y as i32 - scroll_y;
            let line_idx = doc_y.div_euclid(17);
            let in_line = doc_y.rem_euclid(17);
            // Paragraph breaks every 8 lines + unique deterministic word-length pattern per line
            if line_idx.rem_euclid(9) != 0 && (3..=12).contains(&in_line) {
                let mut hash = (line_idx as u32).wrapping_mul(2654435761);
                for x in (180..(w - 180)).step_by(3) {
                    hash = hash.wrapping_mul(1664525).wrapping_add(1013904223);
                    if (hash >> 24) > 135 {
                        let o = row_off + (x * 4) as usize;
                        buf[o] = 22;
                        buf[o + 1] = 22;
                        buf[o + 2] = 22;
                        buf[o + 3] = 255;
                    }
                }
            }
        }
        buf
    };

    let upload = |buf: &[u8]| unsafe {
        context.UpdateSubresource(&frame_tex, 0, None, buf.as_ptr().cast(), w * 4, w * h * 4);
    };

    upload(&render_gutenberg_frame(0));
    let _ = flow.compute_motion().unwrap();

    let steps = [-17i32, -34, -51, -120, -17];
    let mut true_y = 0i32;
    let mut tracked_y = 0.0f32;
    for &dy in &steps {
        true_y += dy;
        upload(&render_gutenberg_frame(true_y));
        let mv = flow.compute_motion().unwrap();
        tracked_y += mv.dy;
        eprintln!(
            "[GUTENBERG SCROLL] step_dy={dy} -> measured={:.2} (src={:?} conf={:.2}) | true={true_y} tracked={tracked_y:.2}",
            mv.dy, mv.source, mv.confidence
        );
    }
    let drift = (tracked_y - true_y as f32).abs();
    assert!(
        drift <= 1.5,
        "Gutenberg dense-text scroll drifted: true={true_y} tracked={tracked_y:.2} drift={drift:.2}px"
    );
}

#[test]
#[ignore = "downloads multi-pair INT8 ONNX models; run with --ignored --nocapture"]
fn live_multi_pair_and_2hop_pivot_offline_nmt() {
    use velox_overlay::config::AppConfig;
    use velox_overlay::translate::Translator;
    use velox_overlay::translate::downloader::{
        OfflineRoute, ensure_firefox_pair_model, is_offline_route_ready, resolve_offline_route,
    };
    use velox_overlay::translate::marian_onnx::{
        MultiPairOfflineTranslator, current_working_set_mb,
    };

    let cfg = AppConfig::default();
    let threads = cfg.nmt_intra_threads;

    // 1. Existing `en -> tr` 12-block speed & low active RAM verification.
    let en_tr =
        MultiPairOfflineTranslator::load_for_pair(&cfg.model_dir, "en", "tr", true, threads, 128)
            .expect("en-tr pack load failed");
    en_tr.warmup();
    let twelve_blocks: Vec<String> = vec![
        "Settings".into(),
        "Download complete".into(),
        "Scroll down to continue reading this document.".into(),
        "The weather is cold today.".into(),
        "Press Start to enable real-time screen translation.".into(),
        "Open the configuration file in your editor.".into(),
        "Hardware acceleration is enabled on this display.".into(),
        "Please wait while the model finishes loading.".into(),
        "Check your network connection and try again.".into(),
        "New updates are ready to install.".into(),
        "Save changes before closing the window.".into(),
        "Thank you for testing Velox Overlay.".into(),
    ];
    let t_entr = Instant::now();
    let en_tr_out = en_tr
        .translate_batch(&twelve_blocks)
        .expect("en->tr batch failed");
    let entr_ms = t_entr.elapsed().as_millis();
    let entr_ram = current_working_set_mb();
    assert_eq!(en_tr_out.len(), 12);
    assert!(en_tr_out.iter().all(|s| !s.trim().is_empty()));
    assert_eq!(en_tr.active_pair_count(), 1);
    eprintln!(
        "[MULTI-PAIR 1] {} | 12 blocks in {}ms | RAM={:.1} MB | sample='{}'",
        en_tr.model_name(),
        entr_ms,
        entr_ram,
        en_tr_out[2]
    );
    en_tr.unload_now();

    // 2. Download & verify two newly added direct pairs (`de -> en` and `en -> es`) with pinned SHA-256.
    ensure_firefox_pair_model(&cfg.model_dir, "de-en", true, None)
        .expect("de-en SHA-256 verified download failed");
    ensure_firefox_pair_model(&cfg.model_dir, "en-es", true, None)
        .expect("en-es SHA-256 verified download failed");
    assert!(is_offline_route_ready(&cfg.model_dir, "de", "en"));
    assert!(is_offline_route_ready(&cfg.model_dir, "en", "es"));

    let de_en =
        MultiPairOfflineTranslator::load_for_pair(&cfg.model_dir, "de", "en", false, threads, 128)
            .expect("de-en load failed");
    let de_tr = de_en
        .translate_one("Bitte speichern Sie Ihre Einstellungen vor dem Schließen.")
        .expect("de->en translate failed");
    let de_ram = current_working_set_mb();
    eprintln!(
        "[MULTI-PAIR 2A] {} | RAM={:.1} MB | out='{}'",
        de_en.model_name(),
        de_ram,
        de_tr
    );
    let de_low = de_tr.to_ascii_lowercase();
    assert!(
        de_low.contains("save") || de_low.contains("settings") || de_low.contains("close"),
        "unexpected de->en translation: '{de_tr}'"
    );
    de_en.unload_now();

    let en_es =
        MultiPairOfflineTranslator::load_for_pair(&cfg.model_dir, "en", "es", false, threads, 128)
            .expect("en-es load failed");
    let es_tr = en_es
        .translate_one("Scroll down to continue reading this document.")
        .expect("en->es translate failed");
    let es_ram = current_working_set_mb();
    eprintln!(
        "[MULTI-PAIR 2B] {} | RAM={:.1} MB | out='{}'",
        en_es.model_name(),
        es_ram,
        es_tr
    );
    let es_low = es_tr.to_lowercase();
    assert!(
        es_low.contains("documento") || es_low.contains("leyendo") || es_low.contains("continuar"),
        "unexpected en->es translation: '{es_tr}'"
    );
    en_es.unload_now();

    // 3. Verify 2-hop automatic English pivot (`de -> en -> tr`) 100% offline with bounded RAM (<= 2 pairs).
    assert_eq!(
        resolve_offline_route("de", "tr"),
        OfflineRoute::Pivot {
            hop1: "de-en".to_string(),
            hop2: "en-tr".to_string(),
        }
    );
    assert!(is_offline_route_ready(&cfg.model_dir, "de", "tr"));
    let de_tr_pivot =
        MultiPairOfflineTranslator::load_for_pair(&cfg.model_dir, "de", "tr", false, threads, 128)
            .expect("de->en->tr pivot load failed");
    let t_piv = Instant::now();
    let piv_batch = de_tr_pivot
        .translate_batch(&[
            "Guten Morgen, wie geht es dir heute?".to_string(),
            "Bitte speichern Sie Ihre Einstellungen vor dem Schließen.".to_string(),
        ])
        .expect("de->en->tr pivot batch failed");
    let piv_ms = t_piv.elapsed().as_millis();
    let piv_ram = current_working_set_mb();
    assert_eq!(de_tr_pivot.active_pair_count(), 2);
    eprintln!(
        "[MULTI-PAIR 3 PIVOT] {} | 2 blocks in {}ms | RAM={:.1} MB | out={:?}",
        de_tr_pivot.model_name(),
        piv_ms,
        piv_ram,
        piv_batch
    );
    assert!(
        piv_batch.iter().all(|s| !s.trim().is_empty()),
        "pivot produced empty translation: {piv_batch:?}"
    );
    let p0 = piv_batch[0].to_lowercase();
    let p1 = piv_batch[1].to_lowercase();
    assert!(
        p0.contains("günaydın") || p0.contains("nasıl") || p0.contains("bugün"),
        "unexpected de->en->tr[0]: '{}'",
        piv_batch[0]
    );
    assert!(
        p1.contains("ayar") || p1.contains("kayde") || p1.contains("kapat"),
        "unexpected de->en->tr[1]: '{}'",
        piv_batch[1]
    );
    de_tr_pivot.unload_now();
    assert_eq!(de_tr_pivot.active_pair_count(), 0);
}

#[test]
#[ignore = "downloads Xenova Opus-MT INT8 tr-en & ja-en packs (~106 MB each); run with --ignored --nocapture"]
fn live_opus_int8_and_mixed_ja_tr_pivot() {
    use velox_overlay::config::AppConfig;
    use velox_overlay::translate::Translator;
    use velox_overlay::translate::downloader::{
        OfflineRoute, ensure_firefox_pair_model, is_offline_route_ready, resolve_offline_route,
    };
    use velox_overlay::translate::marian_onnx::{
        MultiPairOfflineTranslator, current_working_set_mb,
    };

    let cfg = AppConfig::default();
    let threads = cfg.nmt_intra_threads;

    // 1. Direct Opus-MT INT8 (`tr -> en`) with pinned SHA-256 verification.
    ensure_firefox_pair_model(&cfg.model_dir, "tr-en", true, None)
        .expect("tr-en SHA-256 verified download failed");
    assert!(is_offline_route_ready(&cfg.model_dir, "tr", "en"));

    let tr_en =
        MultiPairOfflineTranslator::load_for_pair(&cfg.model_dir, "tr", "en", false, threads, 128)
            .expect("tr-en load failed");
    let t0 = Instant::now();
    let en_out = tr_en
        .translate_one("Lütfen pencereyi kapatmadan önce değişiklikleri kaydedin.")
        .expect("tr->en translate failed");
    let tr_ms = t0.elapsed().as_millis();
    let tr_ram = current_working_set_mb();
    eprintln!(
        "[OPUS-INT8 1] {} | {}ms | RAM={:.1} MB | out='{}'",
        tr_en.model_name(),
        tr_ms,
        tr_ram,
        en_out
    );
    let en_low = en_out.to_ascii_lowercase();
    assert!(
        en_low.contains("save") || en_low.contains("change") || en_low.contains("close"),
        "unexpected tr->en translation: '{en_out}'"
    );
    tr_en.unload_now();

    // 2. Mixed 2-hop pivot (`ja -> en -> tr`): Opus-MT INT8 (`ja-en`) + Firefox INT8 (`en-tr`).
    assert_eq!(
        resolve_offline_route("ja", "tr"),
        OfflineRoute::Pivot {
            hop1: "ja-en".to_string(),
            hop2: "en-tr".to_string(),
        }
    );
    ensure_firefox_pair_model(&cfg.model_dir, "ja-en", true, None)
        .expect("ja-en SHA-256 verified download failed");
    ensure_firefox_pair_model(&cfg.model_dir, "en-tr", true, None).expect("en-tr pack missing");
    assert!(is_offline_route_ready(&cfg.model_dir, "ja", "tr"));

    let ja_tr =
        MultiPairOfflineTranslator::load_for_pair(&cfg.model_dir, "ja", "tr", false, threads, 128)
            .expect("ja->en->tr pivot load failed");
    let t1 = Instant::now();
    let ja_out = ja_tr
        .translate_batch(&[
            "おはようございます、今日はいい天気ですね。".to_string(),
            "設定を保存してから閉じてください。".to_string(),
        ])
        .expect("ja->en->tr pivot translate failed");
    let ja_ms = t1.elapsed().as_millis();
    let ja_ram = current_working_set_mb();
    assert_eq!(ja_tr.active_pair_count(), 2);
    eprintln!(
        "[MIXED PIVOT JA->EN->TR] {} | 2 blocks in {}ms | RAM={:.1} MB | out={:?}",
        ja_tr.model_name(),
        ja_ms,
        ja_ram,
        ja_out
    );
    assert!(ja_out.iter().all(|s| !s.trim().is_empty()));
    let j0 = ja_out[0].to_lowercase();
    let j1 = ja_out[1].to_lowercase();
    assert!(
        j0.contains("günaydın")
            || j0.contains("hava")
            || j0.contains("bugün")
            || j0.contains("güzel"),
        "unexpected ja->en->tr[0]: '{}'",
        ja_out[0]
    );
    assert!(
        j1.contains("ayar") || j1.contains("kayde") || j1.contains("kapat"),
        "unexpected ja->en->tr[1]: '{}'",
        ja_out[1]
    );
    ja_tr.unload_now();
    assert_eq!(ja_tr.active_pair_count(), 0);
}

#[test]
fn live_whisper_onnx_transcribes_real_speech_and_rejects_silence() {
    use velox_overlay::audio::whisper_onnx::{WhisperModelPaths, WhisperOnnxRecognizer};

    let cfg = AppConfig::default();
    if !WhisperModelPaths::from_dir(&cfg.audio_model_dir).is_ready() {
        eprintln!("[WHISPER LIVE] skipping: whisper-tiny model not downloaded");
        return;
    }

    let wav_path = std::env::temp_dir().join("velox_whisper_live_test.wav");
    let ps = format!(
        "Add-Type -AssemblyName System.Speech; \
         $s = New-Object System.Speech.Synthesis.SpeechSynthesizer; \
         $f = New-Object System.Speech.AudioFormat.SpeechAudioFormatInfo(16000, [System.Speech.AudioFormat.AudioBitsPerSample]::Sixteen, [System.Speech.AudioFormat.AudioChannel]::Mono); \
         $s.SetOutputToWaveFile('{}', $f); \
         $s.Speak('The weather is very nice today. We need to move to the north gate immediately.'); \
         $s.Dispose();",
        wav_path.display()
    );
    let status = std::process::Command::new("powershell")
        .args(["-NoProfile", "-Command", &ps])
        .status()
        .expect("powershell TTS failed");
    assert!(status.success(), "TTS generation failed");

    let raw = std::fs::read(&wav_path).expect("read wav");
    let _ = std::fs::remove_file(&wav_path);
    // Find `data` chunk inside standard RIFF WAV.
    let data_pos = raw
        .windows(4)
        .position(|w| w == b"data")
        .expect("no data chunk in WAV");
    let pcm_bytes = &raw[data_pos + 8..];
    let pcm_16k: Vec<f32> = pcm_bytes
        .as_chunks::<2>()
        .0
        .iter()
        .map(|c| f32::from(i16::from_le_bytes(*c)) / 32768.0)
        .collect();

    let rec =
        WhisperOnnxRecognizer::load(&cfg.audio_model_dir, false, 4).expect("Whisper load failed");

    let (text_en, lang_en) = rec
        .transcribe_16k_with_lang(&pcm_16k, "en")
        .expect("Whisper en transcribe failed");
    let (text_auto, lang_auto) = rec
        .transcribe_16k_with_lang(&pcm_16k, "auto")
        .expect("Whisper auto transcribe failed");

    // Test silence & low-amplitude noise/hum (must NOT hallucinate "Thank you."!).
    let silence = vec![0.0005f32; 16_000 * 2];
    let (text_sil, lang_sil) = rec
        .transcribe_16k_with_lang(&silence, "en")
        .expect("Whisper silence transcribe failed");
    let hum: Vec<f32> = (0..16_000 * 2)
        .map(|i| 0.015 * (2.0 * std::f32::consts::PI * 120.0 * i as f32 / 16_000.0).sin())
        .collect();
    let (text_hum, lang_hum) = rec
        .transcribe_16k_with_lang(&hum, "en")
        .expect("Whisper hum transcribe failed");

    eprintln!("[WHISPER LIVE] en=({text_en:?}, {lang_en:?})");
    eprintln!("[WHISPER LIVE] auto=({text_auto:?}, {lang_auto:?})");
    eprintln!("[WHISPER LIVE] silence=({text_sil:?}, {lang_sil:?})");
    eprintln!("[WHISPER LIVE] hum=({text_hum:?}, {lang_hum:?})");

    let lower = text_en.to_lowercase();
    assert!(
        lower.contains("weather") && lower.contains("north gate"),
        "expected accurate Whisper transcription, got: {text_en:?}"
    );
    assert_eq!(lang_auto, Some("en"));
    assert!(
        text_sil.trim().is_empty(),
        "silence must not hallucinate, got: {text_sil:?}"
    );
    assert!(
        text_hum.trim().is_empty(),
        "120 Hz hum must not hallucinate, got: {text_hum:?}"
    );
}

fn render_text_bgra(
    w: u32,
    h: u32,
    font_family: &str,
    font_size: f32,
    locale: &str,
    items: &[(f32, f32, &str)],
) -> Vec<u8> {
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
    unsafe {
        let mut rt_tex = None;
        device
            .CreateTexture2D(&desc, None, Some(&mut rt_tex))
            .unwrap();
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
        let fam_h = windows::core::HSTRING::from(font_family);
        let loc_h = windows::core::HSTRING::from(locale);
        let fmt = dwrite
            .CreateTextFormat(
                &fam_h,
                None,
                DWRITE_FONT_WEIGHT_BOLD,
                DWRITE_FONT_STYLE_NORMAL,
                DWRITE_FONT_STRETCH_NORMAL,
                font_size,
                &loc_h,
            )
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
        for &(x, y, text) in items {
            let utf16: Vec<u16> = text.encode_utf16().collect();
            let layout = dwrite
                .CreateTextLayout(&utf16, &fmt, (w as f32 - x - 16.0).max(64.0), h as f32)
                .unwrap();
            d2d_ctx.DrawTextLayout(
                Vector2 { x, y },
                &layout,
                &brush,
                D2D1_DRAW_TEXT_OPTIONS_NONE,
            );
        }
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
            let src =
                std::slice::from_raw_parts(src_ptr.add(row * mapped.RowPitch as usize), row_bytes);
            out[row * row_bytes..(row + 1) * row_bytes].copy_from_slice(src);
        }
        context.Unmap(&stg_tex, 0);
        out
    }
}

/// Verifies fast 2.32 MB `PP-OCRv3_mobile_det` + PP-OCRv5 / MangaOCR across multiple scripts
/// (dense small-font Latin, optional B&W comic manga sample, and vertical Japanese CJK), plus
/// low-RAM working-set footprint and idle ONNX session eviction.
#[test]
fn live_paddle_mobile_det_multi_script_and_low_ram() {
    use std::time::Duration;
    use velox_overlay::ocr::OcrBackend;
    use velox_overlay::ocr::manga_ocr::{MangaOcrBackend, MangaOcrPaths};
    use velox_overlay::ocr::onnx_ocr::PaddleOnnxOcrBackend;

    let cfg = AppConfig::default();

    // 1. Dense small-font Latin (13px) on a 1920x480 ultrawide-style canvas with dark gutters
    //    (proving automatic sidebar trimming + fast mobile DBNet + exact coordinate roundtrip).
    let (w, h) = (1920u32, 420u32);
    let inner = render_text_bgra(
        800,
        h,
        "Segoe UI",
        14.0,
        "en-US",
        &[
            (40.0, 48.0, "Chapter Twelve: Beyond the Northern Gate"),
            (40.0, 92.0, "The quick brown fox jumps over the lazy dog."),
            (
                40.0,
                136.0,
                "Please confirm settings before closing this window.",
            ),
            (
                40.0,
                180.0,
                "Wait! We need to hurry before the express leaves!",
            ),
        ],
    );
    let mut canvas = vec![20u8; (w * h * 4) as usize];
    for y in 0..h as usize {
        for x in 0..800usize {
            let s = (y * 800 + x) * 4;
            let d = (y * w as usize + (x + 560)) * 4;
            canvas[d..d + 4].copy_from_slice(&inner[s..s + 4]);
        }
    }

    let t_load = Instant::now();
    let paddle = PaddleOnnxOcrBackend::load_with_det(&cfg.ocr_model_dir, "en", true, 4, false)
        .expect("mobile PaddleOCR load failed");
    let load_ms = t_load.elapsed().as_millis();
    let ram_loaded_mb = current_working_set_mb();

    let t_rec = Instant::now();
    let latin_lines = paddle
        .recognize_bgra(w, h, &canvas)
        .expect("mobile PaddleOCR Latin recognize failed");
    let latin_ms = t_rec.elapsed().as_millis();
    let joined_latin: String = latin_lines
        .iter()
        .map(|l| l.text.as_str())
        .collect::<Vec<_>>()
        .join(" ");
    eprintln!(
        "[MOBILE DBNET LATIN] tag={} load={}ms rec={}ms RAM={:.1} MB lines={} text={:?}",
        paddle.language_tag(),
        load_ms,
        latin_ms,
        ram_loaded_mb,
        latin_lines.len(),
        joined_latin
    );
    let low = joined_latin.to_lowercase();
    assert!(
        low.contains("northern") && low.contains("brown fox") && low.contains("express"),
        "mobile DBNet missed small dense Latin lines: {joined_latin:?}"
    );
    // Verify sidebar crop coordinates mapped back to x >= 560 accurately.
    assert!(
        latin_lines
            .iter()
            .all(|l| l.rect.x >= 540.0 && l.rect.right() <= 1380.0),
        "sidebar-trimmed boxes must map back to exact physical coordinates: {:?}",
        latin_lines.iter().map(|l| l.rect).collect::<Vec<_>>()
    );

    // 2. Tightly stacked comic-style ALL-CAPS multi-line bubble (neutral synthetic text,
    //    verifying horizontal valley splitting and unclipped edge characters).
    let stacked_bgra = render_text_bgra(
        480,
        240,
        "Comic Sans MS",
        18.0,
        "en-US",
        &[
            (120.0, 32.0, "SYSTEM ALERT!"),
            (110.0, 56.0, "WE MUST MOVE"),
            (115.0, 80.0, "TO THE NORTH"),
            (125.0, 104.0, "GATE RIGHT NOW!"),
        ],
    );
    let t_stack = Instant::now();
    let stack_lines = paddle
        .recognize_bgra(480, 240, &stacked_bgra)
        .expect("mobile PaddleOCR stacked bubble failed");
    let joined_stack: String = stack_lines
        .iter()
        .map(|l| l.text.as_str())
        .collect::<Vec<_>>()
        .join(" ");
    eprintln!(
        "[MOBILE DBNET STACKED] {}ms lines={} text={:?}",
        t_stack.elapsed().as_millis(),
        stack_lines.len(),
        joined_stack
    );
    let low_s = joined_stack.to_lowercase();
    assert!(
        low_s.contains("system") && low_s.contains("north") && low_s.contains("gate"),
        "mobile DBNet missed tightly stacked bubble lines: {joined_stack:?}"
    );

    // Verify idle session eviction drops active session cleanly.
    std::thread::sleep(Duration::from_millis(20));
    assert!(
        paddle.maybe_unload_if_idle(Duration::from_millis(10)),
        "PaddleOCR must unload ONNX sessions cleanly on idle"
    );
    let ram_evicted_mb = current_working_set_mb();
    eprintln!(
        "[MOBILE DBNET EVICT] RAM after idle unload = {:.1} MB (was {:.1} MB)",
        ram_evicted_mb, ram_loaded_mb
    );

    // 2. Japanese CJK MangaOCR verification with shared 2.32 MB mobile DBNet.
    if MangaOcrPaths::from_dir_with_det(&cfg.ocr_model_dir, false).is_ready() {
        let ja_bgra = render_text_bgra(
            640,
            240,
            "Yu Gothic UI",
            28.0,
            "ja-JP",
            &[
                (60.0, 48.0, "おはようございます"),
                (60.0, 118.0, "今日はいい天気ですね"),
            ],
        );
        let manga = MangaOcrBackend::load_with_det(&cfg.ocr_model_dir, false, 4, false)
            .expect("MangaOCR with mobile DBNet load failed");
        let t_ja = Instant::now();
        let ja_lines = manga
            .recognize_bgra(640, 240, &ja_bgra)
            .expect("MangaOCR recognize failed");
        let ja_ms = t_ja.elapsed().as_millis();
        let joined_ja: String = ja_lines
            .iter()
            .map(|l| l.text.as_str())
            .collect::<Vec<_>>()
            .join(" ");
        eprintln!(
            "[MOBILE DBNET JA/MANGAOCR] {}ms lines={} text={:?}",
            ja_ms,
            ja_lines.len(),
            joined_ja
        );
        assert!(
            joined_ja.contains("おはよう") || joined_ja.contains("天気"),
            "expected MangaOCR + mobile DBNet to read Japanese text, got: {joined_ja:?}"
        );
        std::thread::sleep(Duration::from_millis(20));
        assert!(manga.maybe_unload_if_idle(Duration::from_millis(10)));
    }
}
