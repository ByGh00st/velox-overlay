use std::cell::RefCell;
use std::collections::HashMap;
use std::num::NonZeroUsize;

use lru::LruCache;
use windows::Win32::Foundation::HWND;
use windows::Win32::Graphics::Direct2D::Common::{
    D2D_RECT_F, D2D1_ALPHA_MODE_PREMULTIPLIED, D2D1_COLOR_F, D2D1_PIXEL_FORMAT,
};
use windows::Win32::Graphics::Direct2D::{
    D2D1_BITMAP_OPTIONS_CANNOT_DRAW, D2D1_BITMAP_OPTIONS_TARGET, D2D1_BITMAP_PROPERTIES1,
    D2D1_DEVICE_CONTEXT_OPTIONS_NONE, D2D1_DRAW_TEXT_OPTIONS_CLIP,
    D2D1_FACTORY_TYPE_SINGLE_THREADED, D2D1_ROUNDED_RECT, D2D1CreateFactory, ID2D1DeviceContext,
    ID2D1Factory1, ID2D1SolidColorBrush,
};
use windows::Win32::Graphics::Direct3D::{
    D3D_DRIVER_TYPE_HARDWARE, D3D_DRIVER_TYPE_WARP, D3D_FEATURE_LEVEL_11_0, D3D_FEATURE_LEVEL_11_1,
};
use windows::Win32::Graphics::Direct3D11::{
    D3D11_CREATE_DEVICE_BGRA_SUPPORT, D3D11_SDK_VERSION, D3D11CreateDevice, ID3D11Device,
};
use windows::Win32::Graphics::DirectComposition::{
    DCompositionCreateDevice, IDCompositionDevice, IDCompositionRectangleClip, IDCompositionTarget,
    IDCompositionVisual,
};
use windows::Win32::Graphics::DirectWrite::{
    DWRITE_FACTORY_TYPE_SHARED, DWRITE_FONT_STRETCH_NORMAL, DWRITE_FONT_STYLE_NORMAL,
    DWRITE_FONT_WEIGHT_MEDIUM, DWRITE_FONT_WEIGHT_SEMI_BOLD, DWRITE_PARAGRAPH_ALIGNMENT_CENTER,
    DWRITE_PARAGRAPH_ALIGNMENT_NEAR, DWRITE_READING_DIRECTION_LEFT_TO_RIGHT,
    DWRITE_READING_DIRECTION_RIGHT_TO_LEFT, DWRITE_TEXT_ALIGNMENT_LEADING,
    DWRITE_TEXT_ALIGNMENT_TRAILING, DWRITE_TEXT_METRICS, DWRITE_WORD_WRAPPING_WRAP,
    DWriteCreateFactory, IDWriteFactory, IDWriteTextFormat, IDWriteTextLayout,
};
use windows::Win32::Graphics::Dxgi::Common::{
    DXGI_ALPHA_MODE_PREMULTIPLIED, DXGI_FORMAT_B8G8R8A8_UNORM, DXGI_SAMPLE_DESC,
};
use windows::Win32::Graphics::Dxgi::{
    CreateDXGIFactory2, DXGI_CREATE_FACTORY_FLAGS, DXGI_ERROR_WAS_STILL_DRAWING, DXGI_PRESENT,
    DXGI_SCALING_STRETCH, DXGI_SWAP_CHAIN_DESC1, DXGI_SWAP_CHAIN_FLAG,
    DXGI_SWAP_EFFECT_FLIP_DISCARD, DXGI_USAGE_RENDER_TARGET_OUTPUT, IDXGIDevice, IDXGIFactory2,
    IDXGISurface, IDXGISwapChain1,
};
use windows::core::{HRESULT, Interface, PCWSTR, w};
use windows_numerics::Vector2;
use xxhash_rust::xxh3::xxh3_64;

use crate::error::RenderError;
use crate::types::{OverlayScene, RectF, RgbaColor, TrackedBlock};

/// Standard Win32 DXGI non-fatal status (`0x087A0001`) returned by `Present()` when the target
/// output is temporarily occluded (e.g. UAC secure desktop, display sleep, or exclusive switch).
const DXGI_STATUS_OCCLUDED: HRESULT = HRESULT(0x087A_0001);

/// Measured layout dimensions returned by `DirectCompositionRenderer::measure_fitted_block`
/// for empirical verification of long Turkish translations inside narrow Manga/Webtoon bubbles.
#[derive(Debug, Clone, Copy)]
pub struct FittedBlockMetrics {
    pub rendered_box: RectF,
    pub font_size: f32,
    pub text_width: f32,
    pub text_height: f32,
    pub fits_without_clipping: bool,
}

/// Hardware-accelerated DirectComposition + Direct2D + DirectWrite transparent overlay renderer.
///
/// Thread affinity: all D2D1/DirectComposition calls run strictly on the single Win32 UI thread
/// owning the overlay `HWND`. Setting D2D1 DPI to `(96.0, 96.0)` while the process declares
/// `PerMonitorAwareV2` ensures 1 DIP == 1 physical pixel across 100%, 125%, 150%, and 200% displays.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct LayoutCacheKey {
    text_hash: u64,
    text_len: u32,
    raw_w_q2: u32,
    raw_h_q2: u32,
    line_h_q1: u32,
    screen_w: u32,
    screen_h: u32,
}

#[derive(Clone)]
struct CachedBlockLayout {
    box_width: f32,
    box_height: f32,
    center_expand: bool,
    layout: IDWriteTextLayout,
}

pub struct DirectCompositionRenderer {
    _d3d_device: ID3D11Device,
    dcomp_device: IDCompositionDevice,
    _dcomp_target: IDCompositionTarget,
    /// Stationary root visual holding the static `IDCompositionRectangleClip` for the active
    /// scrollable content viewport so scrolling boxes never bleed over browser chrome or taskbar.
    dcomp_root_visual: IDCompositionVisual,
    dcomp_clip: IDCompositionRectangleClip,
    /// Child visual holding the swap chain and receiving zero-redraw `SetOffsetX/Y` translations.
    dcomp_visual: IDCompositionVisual,
    last_clip: RefCell<Option<RectF>>,
    /// Last integer pixel offset committed to `dcomp_visual` to avoid redundant Commits and
    /// sub-pixel DirectComposition resampling shimmer on DirectWrite text.
    last_offset_px: RefCell<(i32, i32)>,
    swap_chain: IDXGISwapChain1,
    d2d_ctx: ID2D1DeviceContext,
    dwrite: IDWriteFactory,
    brush: ID2D1SolidColorBrush,
    min_font_size: f32,
    max_font_size: f32,
    fade_in_ms: u64,
    target_locale_utf16: Vec<u16>,
    is_rtl: bool,
    paused_label: String,
    format_cache: RefCell<HashMap<(u32, bool, bool), IDWriteTextFormat>>,
    layout_cache: RefCell<LruCache<LayoutCacheKey, CachedBlockLayout>>,
}

impl DirectCompositionRenderer {
    pub fn new(
        hwnd: HWND,
        width: u32,
        height: u32,
        min_font_size: f32,
        max_font_size: f32,
        fade_in_ms: u64,
    ) -> Result<Self, RenderError> {
        Self::new_for_locale(
            hwnd,
            width,
            height,
            min_font_size,
            max_font_size,
            fade_in_ms,
            "tr-TR",
            false,
            "tr",
            "Ctrl+Alt+P",
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn new_for_locale(
        hwnd: HWND,
        width: u32,
        height: u32,
        min_font_size: f32,
        max_font_size: f32,
        fade_in_ms: u64,
        target_locale: &str,
        is_rtl: bool,
        ui_lang: &str,
        pause_hotkey: &str,
    ) -> Result<Self, RenderError> {
        let feature_levels = [D3D_FEATURE_LEVEL_11_1, D3D_FEATURE_LEVEL_11_0];
        let mut d3d_device: Option<ID3D11Device> = None;

        // SAFETY: Standard D3D11 BGRA-capable device with automatic WARP fallback for old GPUs.
        let hw = unsafe {
            D3D11CreateDevice(
                None,
                D3D_DRIVER_TYPE_HARDWARE,
                windows::Win32::Foundation::HMODULE::default(),
                D3D11_CREATE_DEVICE_BGRA_SUPPORT,
                Some(&feature_levels),
                D3D11_SDK_VERSION,
                Some(&mut d3d_device),
                None,
                None,
            )
        };
        if hw.is_err() || d3d_device.is_none() {
            // SAFETY: Software WARP fallback allows Direct2D/DirectComposition on any Windows 10/11 PC.
            unsafe {
                D3D11CreateDevice(
                    None,
                    D3D_DRIVER_TYPE_WARP,
                    windows::Win32::Foundation::HMODULE::default(),
                    D3D11_CREATE_DEVICE_BGRA_SUPPORT,
                    Some(&feature_levels),
                    D3D11_SDK_VERSION,
                    Some(&mut d3d_device),
                    None,
                    None,
                )?;
            }
        }
        let d3d_device = d3d_device.ok_or_else(|| {
            RenderError::Win32(windows::core::Error::from_hresult(
                windows::Win32::Foundation::E_FAIL,
            ))
        })?;

        let dxgi_device: IDXGIDevice = d3d_device.cast()?;
        // SAFETY: Creates DXGI factory and premultiplied-alpha composition swap chain
        // mounted under a 2-visual DirectComposition tree (`root[static clip] -> scroll[offset]`).
        let (
            dxgi_factory,
            swap_chain,
            dcomp_device,
            dcomp_target,
            dcomp_root_visual,
            dcomp_clip,
            dcomp_visual,
        ) = unsafe {
            let factory: IDXGIFactory2 = CreateDXGIFactory2(DXGI_CREATE_FACTORY_FLAGS(0))?;
            let swap_desc = DXGI_SWAP_CHAIN_DESC1 {
                Width: width.max(1),
                Height: height.max(1),
                Format: DXGI_FORMAT_B8G8R8A8_UNORM,
                Stereo: false.into(),
                SampleDesc: DXGI_SAMPLE_DESC {
                    Count: 1,
                    Quality: 0,
                },
                BufferUsage: DXGI_USAGE_RENDER_TARGET_OUTPUT,
                BufferCount: 2,
                Scaling: DXGI_SCALING_STRETCH,
                SwapEffect: DXGI_SWAP_EFFECT_FLIP_DISCARD,
                AlphaMode: DXGI_ALPHA_MODE_PREMULTIPLIED,
                Flags: DXGI_SWAP_CHAIN_FLAG(0).0 as u32,
            };
            let swap_chain =
                factory.CreateSwapChainForComposition(&dxgi_device, &swap_desc, None)?;

            let dcomp_device: IDCompositionDevice = DCompositionCreateDevice(&dxgi_device)?;
            let dcomp_target = dcomp_device.CreateTargetForHwnd(hwnd, true)?;
            let dcomp_root_visual = dcomp_device.CreateVisual()?;
            let dcomp_clip = dcomp_device.CreateRectangleClip()?;
            dcomp_clip.SetLeft2(0.0)?;
            dcomp_clip.SetTop2(0.0)?;
            dcomp_clip.SetRight2(width.max(1) as f32)?;
            dcomp_clip.SetBottom2(height.max(1) as f32)?;
            dcomp_root_visual.SetClip(&dcomp_clip)?;

            let dcomp_visual = dcomp_device.CreateVisual()?;
            dcomp_visual.SetContent(&swap_chain)?;
            dcomp_root_visual.AddVisual(&dcomp_visual, false, None)?;
            dcomp_target.SetRoot(&dcomp_root_visual)?;
            dcomp_device.Commit()?;
            (
                factory,
                swap_chain,
                dcomp_device,
                dcomp_target,
                dcomp_root_visual,
                dcomp_clip,
                dcomp_visual,
            )
        };
        let _ = dxgi_factory;

        // Direct2D 1.1 device context bound to the composition swap chain backbuffer.
        // SAFETY: Standard D2D1 & DirectWrite factory initialization and backbuffer binding.
        let (d2d_ctx, dwrite, brush) = unsafe {
            let d2d_factory: ID2D1Factory1 =
                D2D1CreateFactory(D2D1_FACTORY_TYPE_SINGLE_THREADED, None)?;
            let d2d_device = d2d_factory.CreateDevice(&dxgi_device)?;
            let d2d_ctx = d2d_device.CreateDeviceContext(D2D1_DEVICE_CONTEXT_OPTIONS_NONE)?;

            let surface: IDXGISurface = swap_chain.GetBuffer(0)?;
            let bmp_props = D2D1_BITMAP_PROPERTIES1 {
                pixelFormat: D2D1_PIXEL_FORMAT {
                    format: DXGI_FORMAT_B8G8R8A8_UNORM,
                    alphaMode: D2D1_ALPHA_MODE_PREMULTIPLIED,
                },
                dpiX: 96.0,
                dpiY: 96.0,
                bitmapOptions: D2D1_BITMAP_OPTIONS_TARGET | D2D1_BITMAP_OPTIONS_CANNOT_DRAW,
                ..Default::default()
            };
            let target_bmp = d2d_ctx.CreateBitmapFromDxgiSurface(&surface, Some(&bmp_props))?;
            d2d_ctx.SetTarget(&target_bmp);
            d2d_ctx.SetDpi(96.0, 96.0);

            let dwrite: IDWriteFactory = DWriteCreateFactory(DWRITE_FACTORY_TYPE_SHARED)?;
            let brush = d2d_ctx.CreateSolidColorBrush(
                &D2D1_COLOR_F {
                    r: 1.0,
                    g: 1.0,
                    b: 1.0,
                    a: 1.0,
                },
                None,
            )?;
            (d2d_ctx, dwrite, brush)
        };

        let mut target_locale_utf16: Vec<u16> = target_locale.encode_utf16().collect();
        target_locale_utf16.push(0);
        let paused_label = if ui_lang.eq_ignore_ascii_case("en") {
            format!("VELOX PAUSED ({pause_hotkey})")
        } else {
            format!("VELOX DURAKLATILDI ({pause_hotkey})")
        };

        Ok(Self {
            _d3d_device: d3d_device,
            dcomp_device,
            _dcomp_target: dcomp_target,
            dcomp_root_visual,
            dcomp_clip,
            dcomp_visual,
            last_clip: RefCell::new(None),
            last_offset_px: RefCell::new((0, 0)),
            swap_chain,
            d2d_ctx,
            dwrite,
            brush,
            min_font_size,
            max_font_size,
            fade_in_ms: fade_in_ms.max(1),
            target_locale_utf16,
            is_rtl,
            paused_label,
            format_cache: RefCell::new(HashMap::with_capacity(32)),
            layout_cache: RefCell::new(LruCache::new(NonZeroUsize::new(256).expect("non-zero"))),
        })
    }

    /// Updates the stationary parent `IDCompositionRectangleClip` so scrolling overlay boxes
    /// clip cleanly at the foreground window's scrollable content viewport (never bleeding over
    /// browser tabs/address bar or Windows taskbar). Applied atomically on the next `Commit()`.
    pub fn set_viewport_clip(&self, clip: Option<RectF>, screen_w: f32, screen_h: f32) {
        let effective = clip.unwrap_or_else(|| RectF::new(0.0, 0.0, screen_w, screen_h));
        let mut guard = self.last_clip.borrow_mut();
        if *guard == Some(effective) {
            return;
        }
        // SAFETY: Valid `IDCompositionRectangleClip` & root visual on the owning UI render thread.
        unsafe {
            let _ = self.dcomp_clip.SetLeft2(effective.x.clamp(0.0, screen_w));
            let _ = self.dcomp_clip.SetTop2(effective.y.clamp(0.0, screen_h));
            let _ = self
                .dcomp_clip
                .SetRight2(effective.right().clamp(0.0, screen_w));
            let _ = self
                .dcomp_clip
                .SetBottom2(effective.bottom().clamp(0.0, screen_h));
            let _ = self.dcomp_root_visual.SetClip(&self.dcomp_clip);
        }
        *guard = Some(effective);
    }

    /// Zero-redraw hardware scroll: shifts the already-composited overlay visual on the GPU
    /// via integer-pixel-snapped `IDCompositionVisual::SetOffsetX/Y` + `Commit()` in < 0.05 ms
    /// with ZERO D2D redraws, ZERO `Present()` calls, and ZERO fractional-pixel resampling shimmer.
    pub fn set_scroll_offset(&self, dx: f32, dy: f32) -> Result<(), RenderError> {
        let sx = dx.round();
        let sy = dy.round();
        let key = (sx as i32, sy as i32);
        {
            let prev = self.last_offset_px.borrow();
            if *prev == key {
                return Ok(());
            }
        }
        // SAFETY: Valid DirectComposition visual & device owned by the UI render thread.
        unsafe {
            self.dcomp_visual.SetOffsetX2(sx)?;
            self.dcomp_visual.SetOffsetY2(sy)?;
            self.dcomp_device.Commit()?;
        }
        *self.last_offset_px.borrow_mut() = key;
        Ok(())
    }

    /// Renders the current immutable `OverlayScene` snapshot and atomically resets visual scroll
    /// offset to `(0.0, 0.0)` inside the same `IDCompositionDevice::Commit()` to prevent double-shift flicker.
    pub fn render(&self, scene: &OverlayScene, now_ms: u64) -> Result<(), RenderError> {
        self.render_with_offset(scene, now_ms, 0.0, 0.0)
    }

    /// Renders `scene` and atomically applies `(offset_x, offset_y)` in the exact same
    /// `IDCompositionDevice::Commit()`, eliminating any 1-frame double-shift or dropped-scroll race.
    pub fn render_with_offset(
        &self,
        scene: &OverlayScene,
        now_ms: u64,
        offset_x: f32,
        offset_y: f32,
    ) -> Result<(), RenderError> {
        let screen_w = scene.screen_width.max(1) as f32;
        let screen_h = scene.screen_height.max(1) as f32;

        // SAFETY: All Direct2D drawing commands occur between matched `BeginDraw` / `EndDraw`
        // calls on the single UI thread owning the DirectComposition visual tree.
        unsafe {
            self.d2d_ctx.BeginDraw();
            self.d2d_ctx.Clear(Some(&D2D1_COLOR_F {
                r: 0.0,
                g: 0.0,
                b: 0.0,
                a: 0.0,
            }));

            if scene.enabled {
                let bounds = compute_neighbor_bounds(&scene.blocks, screen_w, screen_h);
                for (block, &(max_right, max_bottom)) in scene.blocks.iter().zip(bounds.iter()) {
                    self.draw_block(block, now_ms, screen_w, screen_h, max_right, max_bottom);
                }
            }

            if scene.paused && scene.enabled {
                self.draw_status_pill(screen_w, &self.paused_label);
            }

            self.d2d_ctx.EndDraw(None, None)?;

            // DirectComposition swap chains are always composited tear-free by DWM;
            // `Present(0, 0)` avoids extra VSync queue latency across 60-240+ Hz monitors.
            let present_hr = self.swap_chain.Present(0, DXGI_PRESENT(0));
            if present_hr != DXGI_STATUS_OCCLUDED && present_hr != DXGI_ERROR_WAS_STILL_DRAWING {
                present_hr.ok()?;
            }
            // Atomically set integer-snapped hardware scroll offset in the same Commit() as the
            // fresh frame so DirectWrite glyphs stay razor-sharp with zero half-pixel shimmer.
            let sx = offset_x.round();
            let sy = offset_y.round();
            self.dcomp_visual.SetOffsetX2(sx)?;
            self.dcomp_visual.SetOffsetY2(sy)?;
            self.dcomp_device.Commit()?;
            *self.last_offset_px.borrow_mut() = (sx as i32, sy as i32);
        }
        Ok(())
    }

    /// Computes and measures the auto-fitted DirectWrite layout and dynamically expanded
    /// bubble rectangle for `text` inside `rect` clamped to `(screen_w, screen_h)`.
    pub fn measure_fitted_block(
        &self,
        text: &str,
        rect: RectF,
        avg_line_height: f32,
        screen_w: f32,
        screen_h: f32,
    ) -> Result<FittedBlockMetrics, RenderError> {
        let (rendered_box, font_size, layout) =
            self.fit_text_and_box(text, rect, avg_line_height, screen_w, screen_h)?;
        let (text_w, text_h) = measure_layout_extents(&layout);
        let (pad_x, pad_y) = box_padding_for_height(rect.height);
        let avail_w = (rendered_box.width - pad_x * 2.0).max(16.0);
        let avail_h = (rendered_box.height - pad_y * 2.0).max(12.0);
        Ok(FittedBlockMetrics {
            rendered_box,
            font_size,
            text_width: text_w,
            text_height: text_h,
            fits_without_clipping: text_h <= avail_h + 2.0 && text_w <= avail_w + 4.0,
        })
    }

    unsafe fn draw_block(
        &self,
        block: &TrackedBlock,
        now_ms: u64,
        screen_w: f32,
        screen_h: f32,
        max_right: f32,
        max_bottom: f32,
    ) {
        if block.translated_text.is_empty() || !block.rect.is_valid() {
            return;
        }

        // Dedicated centered cinema-subtitle pill for Live Local Audio Captions (`id >= 900_000`)
        // so spoken subtitles sit snugly centered at the bottom instead of top-left in a wide box.
        if block.id >= 900_000 {
            let max_text_w = (block.rect.width - 40.0).max(240.0);
            let max_text_h = (block.rect.height.max(88.0) - 16.0).max(48.0);
            let mut chosen_layout = None;
            for sz in [24.0f32, 21.0, 18.0, 15.5] {
                if let Ok(lay) = self.create_text_layout(
                    &block.translated_text,
                    max_text_w,
                    max_text_h,
                    sz,
                    true,
                    false,
                ) {
                    let (_, mh) = measure_layout_extents(&lay);
                    chosen_layout = Some(lay);
                    if mh <= max_text_h {
                        break;
                    }
                }
            }
            if let Some(layout) = chosen_layout {
                let (mw, mh) = measure_layout_extents(&layout);
                let pad_x = 22.0f32;
                let pad_y = 10.0f32;
                let pill_w = (mw + pad_x * 2.0).clamp(180.0, block.rect.width);
                let pill_h = (mh + pad_y * 2.0).clamp(40.0, max_text_h + pad_y * 2.0);
                let cx = block.rect.x + block.rect.width * 0.5;
                let left = (cx - pill_w * 0.5)
                    .clamp(8.0, (screen_w - pill_w - 8.0).max(8.0))
                    .round();
                let bottom = (block.rect.y + block.rect.height)
                    .min(screen_h - 16.0)
                    .round();
                let top = (bottom - pill_h).max(8.0).round();
                let bg_rect = D2D_RECT_F {
                    left,
                    top,
                    right: left + pill_w.round(),
                    bottom: top + pill_h.round(),
                };
                let rounded = D2D1_ROUNDED_RECT {
                    rect: bg_rect,
                    radiusX: 10.0,
                    radiusY: 10.0,
                };
                let bg = to_d2d_color(RgbaColor::new(0.05, 0.06, 0.09, 0.88), 1.0);
                let fg = to_d2d_color(block.fg_color, 1.0);
                // SAFETY: Caller guarantees active `BeginDraw` / `EndDraw` block on UI thread.
                unsafe {
                    self.brush.SetColor(&bg);
                    self.d2d_ctx.FillRoundedRectangle(&rounded, &self.brush);
                    self.brush.SetColor(&D2D1_COLOR_F {
                        r: 1.0,
                        g: 1.0,
                        b: 1.0,
                        a: 0.14,
                    });
                    self.d2d_ctx
                        .DrawRoundedRectangle(&rounded, &self.brush, 1.0, None);
                    self.brush.SetColor(&fg);
                    // Re-center `layout` (whose maxWidth is `max_text_w`) horizontally inside `pill_w`.
                    let text_origin_x = left + (pill_w - max_text_w) * 0.5;
                    let text_origin_y = top + (pill_h - max_text_h) * 0.5;
                    self.d2d_ctx.DrawTextLayout(
                        Vector2 {
                            x: text_origin_x,
                            y: text_origin_y,
                        },
                        &layout,
                        &self.brush,
                        D2D1_DRAW_TEXT_OPTIONS_CLIP,
                    );
                }
            }
            return;
        }

        let age_ms = now_ms.saturating_sub(block.created_at_ms);
        let fade = (0.65 + 0.35 * (age_ms as f32 / self.fade_in_ms as f32)).clamp(0.65, 1.0);

        let (fitted_rect, layout) = match self.get_or_fit_cached_layout(
            &block.translated_text,
            block.rect,
            block.avg_line_height,
            screen_w,
            screen_h,
            max_right,
            max_bottom,
        ) {
            Ok(result) => result,
            Err(error) => {
                tracing::warn!(
                    block_id = block.id,
                    text_len = block.translated_text.len(),
                    width = block.rect.width,
                    height = block.rect.height,
                    %error,
                    "overlay block text layout failed"
                );
                return;
            }
        };

        let bg_rect = D2D_RECT_F {
            left: fitted_rect.x.round(),
            top: fitted_rect.y.round(),
            right: fitted_rect.right().round(),
            bottom: fitted_rect.bottom().round(),
        };
        let (pad_x, pad_y) = box_padding_for_height(block.rect.height);
        let rounded = D2D1_ROUNDED_RECT {
            rect: bg_rect,
            radiusX: 2.0,
            radiusY: 2.0,
        };

        // 1. Full 1.00 (255) opaque background inpaint for in-place text replacement (`a >= 0.85`)
        // so original source glyphs NEVER ghost through underneath (even during initial fade-in).
        let is_solid_inpaint = block.bg_color.a >= 0.85;
        let effective_bg = if is_solid_inpaint {
            RgbaColor::new(block.bg_color.r, block.bg_color.g, block.bg_color.b, 1.0)
        } else {
            block.bg_color
        };
        let bg = to_d2d_color(effective_bg, if is_solid_inpaint { 1.0 } else { fade });
        // SAFETY: Caller guarantees active `BeginDraw` / `EndDraw` block on UI thread.
        unsafe {
            self.brush.SetColor(&bg);
            self.d2d_ctx.FillRoundedRectangle(&rounded, &self.brush);

            // Ultra-subtle hairline only on semi-transparent video/game backdrops; keep solid web
            // and document masks borderless so translations sit flush like native page text.
            if block.bg_color.a < 0.92 {
                let border_color = D2D1_COLOR_F {
                    r: block.fg_color.r,
                    g: block.fg_color.g,
                    b: block.fg_color.b,
                    a: 0.10 * fade,
                };
                self.brush.SetColor(&border_color);
                self.d2d_ctx
                    .DrawRoundedRectangle(&rounded, &self.brush, 1.0, None);
            }

            // 2. Render overflow-free auto-fitted DirectWrite text centered inside the bubble box.
            let fg = to_d2d_color(block.fg_color, fade);
            self.brush.SetColor(&fg);
            self.d2d_ctx.DrawTextLayout(
                Vector2 {
                    x: bg_rect.left + pad_x,
                    y: bg_rect.top + pad_y,
                },
                &layout,
                &self.brush,
                D2D1_DRAW_TEXT_OPTIONS_CLIP,
            );
        }
    }

    unsafe fn draw_status_pill(&self, screen_w: f32, label: &str) {
        let pill_w = 248.0f32;
        let pill_h = 28.0f32;
        let rect = D2D_RECT_F {
            left: (screen_w - pill_w - 18.0).max(8.0),
            top: 14.0,
            right: (screen_w - 18.0).max(pill_w + 8.0),
            bottom: 14.0 + pill_h,
        };
        let rounded = D2D1_ROUNDED_RECT {
            rect,
            radiusX: 14.0,
            radiusY: 14.0,
        };

        // SAFETY: Caller guarantees active BeginDraw/EndDraw block.
        unsafe {
            self.brush.SetColor(&D2D1_COLOR_F {
                r: 0.08,
                g: 0.09,
                b: 0.12,
                a: 0.90,
            });
            self.d2d_ctx.FillRoundedRectangle(&rounded, &self.brush);

            if let Ok(layout) =
                self.create_text_layout(label, pill_w - 12.0, pill_h, 12.0, true, false)
            {
                self.brush.SetColor(&D2D1_COLOR_F {
                    r: 0.98,
                    g: 0.78,
                    b: 0.25,
                    a: 1.0,
                });
                self.d2d_ctx.DrawTextLayout(
                    Vector2 {
                        x: rect.left + 10.0,
                        y: rect.top,
                    },
                    &layout,
                    &self.brush,
                    D2D1_DRAW_TEXT_OPTIONS_CLIP,
                );
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn get_or_fit_cached_layout(
        &self,
        text: &str,
        raw_rect: RectF,
        avg_line_height: f32,
        screen_w: f32,
        screen_h: f32,
        max_right: f32,
        max_bottom: f32,
    ) -> Result<(RectF, IDWriteTextLayout), RenderError> {
        let avail_w_q = ((max_right - raw_rect.x).max(16.0) / 4.0).round() as u32;
        let avail_h_q = ((max_bottom - raw_rect.y).max(12.0) / 4.0).round() as u32;
        let key = LayoutCacheKey {
            text_hash: xxh3_64(text.as_bytes()),
            text_len: text.len() as u32,
            raw_w_q2: (raw_rect.width / 2.0).round().max(0.0) as u32,
            raw_h_q2: (raw_rect.height / 2.0).round().max(0.0) as u32,
            line_h_q1: avg_line_height.round().max(0.0) as u32,
            screen_w: avail_w_q,
            screen_h: avail_h_q,
        };

        if let Some(cached) = self.layout_cache.borrow_mut().get(&key).cloned() {
            let (pad_x, pad_y) = box_padding_for_height(raw_rect.height);
            let base_box = clamp_box_to_screen(raw_rect.expanded(pad_x, pad_y), screen_w, screen_h);
            let placed = if cached.center_expand {
                expand_rect_centered_clamped(
                    base_box,
                    cached.box_width,
                    cached.box_height,
                    screen_w,
                    screen_h,
                )
            } else {
                expand_rect_anchored_clamped(
                    base_box,
                    cached
                        .box_width
                        .min((max_right - base_box.x).max(base_box.width)),
                    cached
                        .box_height
                        .min((max_bottom - base_box.y).max(base_box.height)),
                    screen_w,
                    screen_h,
                )
            };
            return Ok((placed, cached.layout));
        }

        let is_narrow_bubble = raw_rect.width < raw_rect.height * 1.4;
        let (fitted_rect, _font_size, layout) = self.fit_text_and_box_bounded(
            text,
            raw_rect,
            avg_line_height,
            screen_w,
            screen_h,
            max_right,
            max_bottom,
        )?;
        self.layout_cache.borrow_mut().put(
            key,
            CachedBlockLayout {
                box_width: fitted_rect.width,
                box_height: fitted_rect.height,
                center_expand: is_narrow_bubble,
                layout: layout.clone(),
            },
        );
        Ok((fitted_rect, layout))
    }

    fn fit_text_and_box(
        &self,
        text: &str,
        raw_rect: RectF,
        avg_line_height: f32,
        screen_w: f32,
        screen_h: f32,
    ) -> Result<(RectF, f32, IDWriteTextLayout), RenderError> {
        self.fit_text_and_box_bounded(
            text,
            raw_rect,
            avg_line_height,
            screen_w,
            screen_h,
            screen_w - 2.0,
            screen_h - 2.0,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn fit_text_and_box_bounded(
        &self,
        text: &str,
        raw_rect: RectF,
        avg_line_height: f32,
        screen_w: f32,
        screen_h: f32,
        max_right: f32,
        max_bottom: f32,
    ) -> Result<(RectF, f32, IDWriteTextLayout), RenderError> {
        let (pad_x, pad_y) = box_padding_for_height(raw_rect.height);
        let mut base_box = clamp_box_to_screen(raw_rect.expanded(pad_x, pad_y), screen_w, screen_h);
        // Never allow vertical padding to bleed into a lower neighboring box.
        let allowed_h_cap = (max_bottom - base_box.y).max(raw_rect.height.max(10.0));
        if base_box.height > allowed_h_cap {
            base_box.height = allowed_h_cap;
        }
        let box_w = (base_box.width - pad_x * 2.0).max(16.0);
        let box_h = (base_box.height - pad_y * 2.0).max(10.0);
        // Align multi-line paragraphs to the top of line 1 (`NEAR`) so line 1 sits flush over the
        // original paragraph's first line; keep single-line UI labels vertically centered (`CENTER`).
        let is_multiline = raw_rect.height > avg_line_height * 1.55;
        // Match the browser/app's native glyph height (`0.90 * ocr_line_height`), shrinking down to
        // `effective_min` inside the exact original rect BEFORE ever expanding box dimensions.
        let font_cap = source_font_size_cap(avg_line_height, self.max_font_size);
        let effective_min = (avg_line_height * 0.68)
            .max(1.0)
            .min(self.min_font_size)
            .min(font_cap);
        let initial_size = (avg_line_height * 0.90).max(effective_min).min(font_cap);

        let (font_size, layout) = self.fit_text_layout_with_min(
            text,
            box_w,
            box_h,
            effective_min,
            initial_size,
            is_multiline,
        )?;
        if layout_fits(&layout, box_w, box_h) {
            return Ok((base_box, font_size, layout));
        }

        let is_narrow_bubble = raw_rect.width < raw_rect.height * 1.4;
        if !is_narrow_bubble {
            // Horizontal web/UI line or paragraph: anchor strictly to `(base_box.x, base_box.y)`,
            // bound rightward expansion by `max_right` and downward expansion by `max_bottom` so
            // adjacent paragraphs & side-by-side columns NEVER overlap!
            let max_avail_w = (max_right - base_box.x)
                .min(screen_w - base_box.x - 4.0)
                .max(base_box.width);
            let target_w = max_avail_w.max(base_box.width);
            let probe_w = (target_w - pad_x * 2.0).max(16.0);
            // A single source line must never create a tall empty mask just because its
            // translation wraps. Expand horizontally within the neighbor budget instead.
            let probe_h = box_h;
            let (fit_sz, probe_layout) = self.fit_text_layout_with_min(
                text,
                probe_w,
                probe_h,
                effective_min,
                initial_size,
                is_multiline,
            )?;
            let (measured_w, measured_h) = measure_layout_extents(&probe_layout);
            let final_w = (measured_w + pad_x * 2.0 + 3.0)
                .max(base_box.width)
                .min(target_w);
            let final_h = fitted_mask_height(base_box.height, measured_h, false, base_box.height);
            let expanded_box =
                expand_rect_anchored_clamped(base_box, final_w, final_h, screen_w, screen_h);
            let final_layout = self.create_text_layout(
                text,
                (expanded_box.width - pad_x * 2.0).max(16.0),
                (expanded_box.height - pad_y * 2.0).max(10.0),
                fit_sz,
                false,
                is_multiline,
            )?;
            return Ok((expanded_box, fit_sz, final_layout));
        }

        // Narrow vertical/square Manga/Webtoon speech bubble: widen cleanly around bubble center.
        let target_w = (base_box.width * 1.55)
            .max(240.0)
            .min((screen_w - 16.0).max(64.0))
            .max(base_box.width);
        let probe_text_w = (target_w - pad_x * 2.0).max(16.0);
        let probe_layout = self.create_text_layout(
            text,
            probe_text_w,
            (screen_h - 16.0).max(box_h),
            font_cap,
            false,
            false,
        )?;
        let (measured_w, measured_h) = measure_layout_extents(&probe_layout);
        let final_w = (measured_w + pad_x * 2.0 + 4.0)
            .max(base_box.width)
            .min(target_w);
        let final_h = fitted_mask_height(
            base_box.height,
            measured_h + pad_y * 2.0 + 4.0,
            true,
            (screen_h - 12.0).max(base_box.height),
        );

        let expanded_box =
            expand_rect_centered_clamped(base_box, final_w, final_h, screen_w, screen_h);
        let final_layout = self.create_text_layout(
            text,
            (expanded_box.width - pad_x * 2.0).max(16.0),
            (expanded_box.height - pad_y * 2.0).max(10.0),
            font_cap,
            false,
            false,
        )?;
        Ok((expanded_box, font_cap, final_layout))
    }

    /// Binary searches the largest readable font size in `[min_size, initial_size]`
    /// whose DirectWrite layout fits inside `(max_w, max_h)`.
    fn fit_text_layout_with_min(
        &self,
        text: &str,
        max_w: f32,
        max_h: f32,
        min_size: f32,
        initial_size: f32,
        is_multiline: bool,
    ) -> Result<(f32, IDWriteTextLayout), RenderError> {
        let layout =
            self.create_text_layout(text, max_w, max_h, initial_size, false, is_multiline)?;
        if layout_fits(&layout, max_w, max_h) {
            return Ok((initial_size, layout));
        }

        let mut lo = min_size;
        let mut hi = initial_size;
        let mut best_size = lo;

        // 6 binary-search iterations give ~0.2pt precision in < 40 microseconds.
        for _ in 0..6 {
            let mid = 0.5 * (lo + hi);
            let candidate =
                self.create_text_layout(text, max_w, max_h, mid, false, is_multiline)?;
            if layout_fits(&candidate, max_w, max_h) {
                best_size = mid;
                lo = mid;
            } else {
                hi = mid;
            }
        }

        let final_layout =
            self.create_text_layout(text, max_w, max_h, best_size, false, is_multiline)?;
        Ok((best_size, final_layout))
    }

    fn create_text_layout(
        &self,
        text: &str,
        max_w: f32,
        max_h: f32,
        font_size: f32,
        semi_bold: bool,
        is_multiline: bool,
    ) -> Result<IDWriteTextLayout, RenderError> {
        let quantized_size_x2 = (font_size * 2.0).floor().max(1.0) as u32;
        let actual_size = (quantized_size_x2 as f32) * 0.5;
        let fmt_key = (quantized_size_x2, semi_bold, is_multiline);

        let format = if let Some(cached) = self.format_cache.borrow().get(&fmt_key).cloned() {
            cached
        } else {
            let weight = if semi_bold {
                DWRITE_FONT_WEIGHT_SEMI_BOLD
            } else {
                DWRITE_FONT_WEIGHT_MEDIUM
            };
            // SAFETY: Valid NUL-terminated locale buffer and DirectWrite COM factory.
            let created = unsafe {
                let locale = if semi_bold {
                    w!("en-US")
                } else {
                    PCWSTR(self.target_locale_utf16.as_ptr())
                };
                let format = self.dwrite.CreateTextFormat(
                    w!("Segoe UI"),
                    None,
                    weight,
                    DWRITE_FONT_STYLE_NORMAL,
                    DWRITE_FONT_STRETCH_NORMAL,
                    actual_size,
                    locale,
                )?;
                format.SetWordWrapping(DWRITE_WORD_WRAPPING_WRAP)?;
                if !semi_bold && self.is_rtl {
                    format.SetReadingDirection(DWRITE_READING_DIRECTION_RIGHT_TO_LEFT)?;
                    format.SetTextAlignment(DWRITE_TEXT_ALIGNMENT_TRAILING)?;
                } else {
                    format.SetReadingDirection(DWRITE_READING_DIRECTION_LEFT_TO_RIGHT)?;
                    format.SetTextAlignment(DWRITE_TEXT_ALIGNMENT_LEADING)?;
                }
                if is_multiline {
                    format.SetParagraphAlignment(DWRITE_PARAGRAPH_ALIGNMENT_NEAR)?;
                } else {
                    format.SetParagraphAlignment(DWRITE_PARAGRAPH_ALIGNMENT_CENTER)?;
                }
                format
            };
            self.format_cache
                .borrow_mut()
                .insert(fmt_key, created.clone());
            created
        };

        let utf16: Vec<u16> = text.encode_utf16().collect();
        // SAFETY: Valid UTF-16 slice and cached `IDWriteTextFormat`.
        unsafe {
            let layout = self
                .dwrite
                .CreateTextLayout(&utf16, &format, max_w, max_h)?;
            Ok(layout)
        }
    }
}

/// Precomputes scroll-invariant `(max_expand_w, max_expand_h)` expansion budgets for every OCR
/// rectangle against ALL detected rectangles in the current scan (before streaming Wave 1
/// publishes), so Wave 1 and Wave 2+ render every block with bit-identical box size and font size.
pub(crate) fn compute_rect_neighbor_limits(
    rects: &[RectF],
    screen_w: f32,
    screen_h: f32,
) -> Vec<(f32, f32)> {
    let mut out = Vec::with_capacity(rects.len());
    for (i, &a) in rects.iter().enumerate() {
        if !a.is_valid() {
            out.push((0.0, 0.0));
            continue;
        }
        let mut max_right = (screen_w - 2.0).max(a.right());
        let mut max_bottom = (screen_h - 2.0).max(a.bottom());
        for (j, &b) in rects.iter().enumerate() {
            if i == j || !b.is_valid() {
                continue;
            }
            let horiz_overlap = a.x < b.right() - 2.0 && b.x < a.right() - 2.0;
            if horiz_overlap && b.y > a.y + 4.0 {
                let candidate_bot = (b.y - 2.0).max(a.bottom());
                if candidate_bot < max_bottom {
                    max_bottom = candidate_bot;
                }
            }
            let vert_overlap = a.y < b.bottom() - 2.0 && b.y < a.bottom() - 2.0;
            if vert_overlap && b.x > a.x + 8.0 {
                let candidate_right = (b.x - 4.0).max(a.right());
                if candidate_right < max_right {
                    max_right = candidate_right;
                }
            }
        }
        let is_narrow_bubble = a.width < a.height * 1.4;
        let w_ceiling = if is_narrow_bubble {
            (a.width * 1.7).max(280.0)
        } else {
            (a.width * 1.45).max(a.width + 80.0)
        };
        let h_ceiling = (a.height * 2.4).max(a.height + 72.0);
        let max_expand_w = (max_right - a.x).max(a.width).min(w_ceiling);
        let max_expand_h = (max_bottom - a.y).max(a.height).min(h_ceiling);
        out.push((max_expand_w, max_expand_h));
    }
    out
}

/// Computes non-overlapping `(max_right, max_bottom)` expansion limits for every block against
/// all neighboring blocks AND any precomputed full-scan `max_expand_w/h` budget so dense
/// paragraphs & side-by-side columns never draw over each other or pop across streaming waves.
pub(crate) fn compute_neighbor_bounds(
    blocks: &[TrackedBlock],
    screen_w: f32,
    screen_h: f32,
) -> Vec<(f32, f32)> {
    let mut out = Vec::with_capacity(blocks.len());
    for (i, a) in blocks.iter().enumerate() {
        let mut max_right = screen_w - 2.0;
        let mut max_bottom = screen_h - 2.0;
        if a.max_expand_w > 0.0 && a.max_expand_w.is_finite() {
            max_right = max_right.min((a.rect.x + a.max_expand_w).max(a.rect.right()));
        }
        if a.max_expand_h > 0.0 && a.max_expand_h.is_finite() {
            max_bottom = max_bottom.min((a.rect.y + a.max_expand_h).max(a.rect.bottom()));
        }
        for (j, b) in blocks.iter().enumerate() {
            if i == j || b.translated_text.is_empty() || !b.rect.is_valid() {
                continue;
            }
            // Horizontal overlap check -> cap vertical expansion above lower neighbor `b`.
            let horiz_overlap = a.rect.x < b.rect.right() - 2.0 && b.rect.x < a.rect.right() - 2.0;
            if horiz_overlap && b.rect.y > a.rect.y + 4.0 {
                let candidate_bot = (b.rect.y - 2.0).max(a.rect.bottom());
                if candidate_bot < max_bottom {
                    max_bottom = candidate_bot;
                }
            }
            // Vertical overlap check -> cap rightward expansion before right-side neighbor `b`.
            let vert_overlap = a.rect.y < b.rect.bottom() - 2.0 && b.rect.y < a.rect.bottom() - 2.0;
            if vert_overlap && b.rect.x > a.rect.x + 8.0 {
                let candidate_right = (b.rect.x - 4.0).max(a.rect.right());
                if candidate_right < max_right {
                    max_right = candidate_right;
                }
            }
        }
        out.push((max_right, max_bottom));
    }
    out
}

#[inline]
fn box_padding_for_height(raw_h: f32) -> (f32, f32) {
    if raw_h < 20.0 { (2.0, 1.0) } else { (2.5, 1.0) }
}

#[inline]
fn source_font_size_cap(source_line_height: f32, configured_max: f32) -> f32 {
    configured_max.min(source_line_height.max(1.0) * 1.05)
}

#[inline]
fn fitted_mask_height(
    source_union_height: f32,
    translated_layout_height: f32,
    allow_expand: bool,
    max: f32,
) -> f32 {
    if allow_expand {
        source_union_height.max(translated_layout_height).min(max)
    } else {
        source_union_height
    }
}

fn measure_layout_extents(layout: &IDWriteTextLayout) -> (f32, f32) {
    let mut metrics = DWRITE_TEXT_METRICS::default();
    // SAFETY: `metrics` is a valid out-parameter struct for DirectWrite layout measurement.
    if unsafe { layout.GetMetrics(&mut metrics) }.is_err() {
        return (0.0, 0.0);
    }
    (metrics.widthIncludingTrailingWhitespace, metrics.height)
}

fn layout_fits(layout: &IDWriteTextLayout, max_w: f32, max_h: f32) -> bool {
    let (w, h) = measure_layout_extents(layout);
    h <= max_h + 2.0 && w <= max_w + 4.0
}

fn clamp_box_to_screen(rect: RectF, screen_w: f32, screen_h: f32) -> RectF {
    let x = rect.x.clamp(2.0, (screen_w - 20.0).max(2.0));
    let w = rect.width.min((screen_w - x - 2.0).max(16.0)).max(16.0);
    // Preserve negative `y` for blocks partially scrolled past the top edge so they remain
    // pixel-locked to underlying text and clip cleanly against `IDCompositionRectangleClip`.
    let (y, h) = if rect.y < 2.0 {
        let h = rect.height.min((screen_h - 4.0).max(12.0)).max(12.0);
        (rect.y.max(-h), h)
    } else {
        let y = rect.y.min((screen_h - 16.0).max(2.0));
        let h = rect.height.min((screen_h - y - 2.0).max(12.0)).max(12.0);
        (y, h)
    };
    RectF::new(x, y, w, h)
}

/// Anchors horizontal text strictly at `(base.x, base.y)` and expands rightward/downward
/// within screen bounds so small web/UI lines never jump left or creep over lines above.
pub(crate) fn expand_rect_anchored_clamped(
    base: RectF,
    new_w: f32,
    new_h: f32,
    screen_w: f32,
    screen_h: f32,
) -> RectF {
    let w = new_w.min((screen_w - 8.0).max(16.0)).max(16.0);
    let h = new_h.min((screen_h - 8.0).max(10.0)).max(10.0);
    let x = base.x.clamp(2.0, (screen_w - w - 2.0).max(2.0));
    let y = if base.y < 2.0 {
        base.y.max(-h)
    } else {
        base.y.clamp(2.0, (screen_h - h - 2.0).max(2.0))
    };
    RectF::new(x, y, w, h)
}

/// Expands `base` to `(new_w, new_h)` around its center while keeping all four edges
/// strictly inside `[4..screen_w-4, 4..screen_h-4]` (preventing off-edge clipping on manga panels).
pub(crate) fn expand_rect_centered_clamped(
    base: RectF,
    new_w: f32,
    new_h: f32,
    screen_w: f32,
    screen_h: f32,
) -> RectF {
    let w = new_w.min((screen_w - 8.0).max(16.0)).max(16.0);
    let h = new_h.min((screen_h - 8.0).max(12.0)).max(12.0);
    let cx = base.x + base.width * 0.5;
    let cy = base.y + base.height * 0.5;
    let x = (cx - w * 0.5).clamp(4.0, (screen_w - w - 4.0).max(4.0));
    let y = (cy - h * 0.5).clamp(4.0, (screen_h - h - 4.0).max(4.0));
    RectF::new(x, y, w, h)
}

#[inline]
fn to_d2d_color(c: RgbaColor, fade: f32) -> D2D1_COLOR_F {
    D2D1_COLOR_F {
        r: c.r.clamp(0.0, 1.0),
        g: c.g.clamp(0.0, 1.0),
        b: c.b.clamp(0.0, 1.0),
        a: (c.a * fade).clamp(0.0, 1.0),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn page_font_ceiling_tracks_source_glyph_height_and_mask_stays_on_translated_union() {
        let font_cap = source_font_size_cap(13.0, 42.0);
        assert!(font_cap <= 13.0 * 1.05);
        assert_eq!(font_cap, 13.65);
        assert_eq!(source_font_size_cap(13.0, 12.0), 12.0);
        assert_eq!(fitted_mask_height(18.0, 92.0, false, 500.0), 18.0);
    }

    #[test]
    fn bubble_expansion_stays_inside_screen_edges_near_corner() {
        // Narrow manga bubble sitting close to the right/bottom edge of a 1920x1080 screen.
        let edge_bubble = RectF::new(1800.0, 960.0, 100.0, 90.0);
        let expanded = expand_rect_centered_clamped(edge_bubble, 240.0, 170.0, 1920.0, 1080.0);
        assert!(expanded.x >= 4.0 && expanded.right() <= 1916.0);
        assert!(expanded.y >= 4.0 && expanded.bottom() <= 1076.0);
        assert!((expanded.width - 240.0).abs() < 1e-3);
        assert!((expanded.height - 170.0).abs() < 1e-3);
    }

    #[test]
    fn small_horizontal_text_stays_anchored_left_top_without_shifting_over_neighbors() {
        let small_line = RectF::new(140.0, 320.0, 110.0, 13.0);
        let expanded = expand_rect_anchored_clamped(small_line, 152.0, 16.0, 1920.0, 1080.0);
        assert!(
            (expanded.x - 140.0).abs() < 1e-3,
            "x must stay anchored at 140.0, got {}",
            expanded.x
        );
        assert!(
            (expanded.y - 320.0).abs() < 1e-3,
            "y must stay anchored at 320.0, got {}",
            expanded.y
        );
        assert!((expanded.width - 152.0).abs() < 1e-3);
    }

    #[test]
    fn precomputed_neighbor_limits_keep_wave1_and_wave2_bounds_identical() {
        let rect_a = RectF::new(180.0, 200.0, 640.0, 56.0);
        let rect_b = RectF::new(180.0, 272.0, 640.0, 56.0);
        let limits = compute_rect_neighbor_limits(&[rect_a, rect_b], 1920.0, 1080.0);

        let block_a = TrackedBlock {
            id: 1,
            rect: rect_a,
            source_hash: 1,
            source_text: "Paragraph A".to_string(),
            translated_text: "Paragraf A".to_string(),
            bg_color: RgbaColor::DARK_BG,
            fg_color: RgbaColor::LIGHT_TEXT,
            avg_line_height: 18.0,
            max_expand_w: limits[0].0,
            max_expand_h: limits[0].1,
            created_at_ms: 0,
            last_seen_ms: 100,
            hwnd: 0,
        };
        let block_b = TrackedBlock {
            id: 2,
            rect: rect_b,
            source_hash: 2,
            source_text: "Paragraph B".to_string(),
            translated_text: "Paragraf B".to_string(),
            bg_color: RgbaColor::DARK_BG,
            fg_color: RgbaColor::LIGHT_TEXT,
            avg_line_height: 18.0,
            max_expand_w: limits[1].0,
            max_expand_h: limits[1].1,
            created_at_ms: 0,
            last_seen_ms: 100,
            hwnd: 0,
        };

        let wave1_bounds = compute_neighbor_bounds(std::slice::from_ref(&block_a), 1920.0, 1080.0);
        let wave2_bounds = compute_neighbor_bounds(&[block_a, block_b], 1920.0, 1080.0);
        assert!(
            (wave1_bounds[0].0 - wave2_bounds[0].0).abs() < 1e-4
                && (wave1_bounds[0].1 - wave2_bounds[0].1).abs() < 1e-4,
            "Wave 1 bounds {:?} must match Wave 2 bounds {:?} identically",
            wave1_bounds[0],
            wave2_bounds[0]
        );
        assert!(
            wave1_bounds[0].1 <= rect_b.y - 1.9,
            "Block A must be bounded above Block B even on Wave 1"
        );
    }

    #[test]
    fn horizontal_neighbor_expansion_keeps_four_pixel_gap() {
        let left = RectF::new(100.0, 200.0, 100.0, 24.0);
        let right = RectF::new(220.0, 200.0, 100.0, 24.0);
        let limits = compute_rect_neighbor_limits(&[left, right], 1920.0, 1080.0);
        assert!(left.x + limits[0].0 <= right.x - 4.0 + f32::EPSILON);
    }

    #[test]
    fn partially_scrolled_top_edge_block_preserves_negative_y_alignment() {
        let scrolled_top = RectF::new(160.0, -24.0, 520.0, 72.0);
        let clamped = clamp_box_to_screen(scrolled_top, 1920.0, 1080.0);
        assert!(
            (clamped.y - (-24.0)).abs() < 1e-3,
            "partially off-top scrolling block must stay locked at y=-24.0, got {}",
            clamped.y
        );
        let expanded = expand_rect_anchored_clamped(clamped, 540.0, 72.0, 1920.0, 1080.0);
        assert!(
            (expanded.y - (-24.0)).abs() < 1e-3,
            "expanded off-top block must stay locked at y=-24.0, got {}",
            expanded.y
        );
    }
}
