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
    DWRITE_FONT_WEIGHT_NORMAL, DWRITE_FONT_WEIGHT_SEMI_BOLD, DWRITE_PARAGRAPH_ALIGNMENT_CENTER,
    DWRITE_PARAGRAPH_ALIGNMENT_NEAR, DWRITE_READING_DIRECTION_LEFT_TO_RIGHT,
    DWRITE_READING_DIRECTION_RIGHT_TO_LEFT, DWRITE_TEXT_ALIGNMENT_CENTER,
    DWRITE_TEXT_ALIGNMENT_LEADING, DWRITE_TEXT_ALIGNMENT_TRAILING, DWRITE_TEXT_METRICS,
    DWRITE_WORD_WRAPPING_WHOLE_WORD, DWRITE_WORD_WRAPPING_WRAP, DWriteCreateFactory,
    IDWriteFactory, IDWriteTextFormat, IDWriteTextLayout,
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
    raw_w_q1: u32,
    raw_h_q1: u32,
    line_h_q1: u32,
    avail_w_q1: u32,
    avail_h_q1: u32,
    bubble_w_q1: u32,
    bubble_h_q1: u32,
    manga_mode: bool,
}

type FormatCacheKey = (u32, bool, bool, bool, bool);

#[derive(Clone)]
struct CachedBlockLayout {
    box_width: f32,
    box_height: f32,
    center_expand: bool,
    force_char_wrap: bool,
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
    format_cache: RefCell<HashMap<FormatCacheKey, IDWriteTextFormat>>,
    layout_cache: RefCell<LruCache<LayoutCacheKey, CachedBlockLayout>>,
}

impl DirectCompositionRenderer {
    /// Creates a DirectComposition + Direct2D + DirectWrite renderer using default Turkish (`tr-TR`) locale settings.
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

    /// Creates a DirectComposition + Direct2D + DirectWrite renderer configured for `target_locale` and RTL direction.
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
            fade_in_ms,
            target_locale_utf16,
            is_rtl,
            paused_label,
            format_cache: RefCell::new(HashMap::with_capacity(32)),
            layout_cache: RefCell::new(LruCache::new(NonZeroUsize::new(256).expect("non-zero"))),
        })
    }

    /// Updates the stationary parent `IDCompositionRectangleClip` so scrolling overlay boxes
    /// clip cleanly at the foreground window's scrollable content viewport (never bleeding over
    /// browser tabs/address bar or Windows taskbar). Returns `true` when the clip rect changed.
    pub fn set_viewport_clip(&self, clip: Option<RectF>, screen_w: f32, screen_h: f32) -> bool {
        let effective = clip.unwrap_or_else(|| RectF::new(0.0, 0.0, screen_w, screen_h));
        let mut guard = self.last_clip.borrow_mut();
        if *guard == Some(effective) {
            return false;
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
        true
    }

    /// Commits pending DirectComposition tree mutations (such as viewport clip changes while idle).
    pub fn commit_composition(&self) -> Result<(), RenderError> {
        // SAFETY: Valid DirectComposition device owned by the UI render thread.
        unsafe {
            self.dcomp_device.Commit()?;
        }
        Ok(())
    }

    /// Zero-redraw hardware scroll with 0.65px integer hysteresis so values oscillating around
    /// `.5` never flicker ±1 px across frames.
    pub fn set_scroll_offset(&self, dx: f32, dy: f32) -> Result<(), RenderError> {
        let prev = *self.last_offset_px.borrow();
        let next_x = hysteresis_scroll_axis(dx, prev.0);
        let next_y = hysteresis_scroll_axis(dy, prev.1);
        let key = (next_x, next_y);
        if prev == key {
            return Ok(());
        }
        // SAFETY: Valid DirectComposition visual & device owned by the UI render thread.
        unsafe {
            self.dcomp_visual.SetOffsetX2(next_x as f32)?;
            self.dcomp_visual.SetOffsetY2(next_y as f32)?;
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
                // Paint every replacement mask first, then all translated glyphs. A later large
                // or noisy box can no longer erase an earlier clean translation.
                for (index, paint_mask) in render_pass_order(scene.blocks.len()) {
                    let block = &scene.blocks[index];
                    let (max_right, max_bottom) = bounds[index];
                    self.draw_block(
                        block,
                        now_ms,
                        screen_w,
                        screen_h,
                        max_right,
                        max_bottom,
                        scene.manga_mode,
                        paint_mask,
                    );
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
        self.measure_fitted_block_for_mode(text, rect, avg_line_height, screen_w, screen_h, false)
    }

    fn measure_fitted_block_for_mode(
        &self,
        text: &str,
        rect: RectF,
        avg_line_height: f32,
        screen_w: f32,
        screen_h: f32,
        manga_mode: bool,
    ) -> Result<FittedBlockMetrics, RenderError> {
        let (rendered_box, font_size, layout) = self.fit_text_and_box(
            text,
            rect,
            avg_line_height,
            None,
            screen_w,
            screen_h,
            manga_mode,
        )?;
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

    #[allow(clippy::too_many_arguments)]
    unsafe fn draw_block(
        &self,
        block: &TrackedBlock,
        now_ms: u64,
        screen_w: f32,
        screen_h: f32,
        max_right: f32,
        max_bottom: f32,
        manga_mode: bool,
        paint_mask: bool,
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
                    false,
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
                let bg = to_d2d_color(RgbaColor::new(0.05, 0.06, 0.09, 1.0), 1.0);
                let fg = to_d2d_color(block.fg_color, 1.0);
                // SAFETY: Caller guarantees active `BeginDraw` / `EndDraw` block on UI thread.
                unsafe {
                    if paint_mask {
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
                    } else {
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
            }
            return;
        }

        let age_ms = now_ms.saturating_sub(block.created_at_ms);
        let fade = if self.fade_in_ms == 0 {
            1.0
        } else {
            (0.65 + 0.35 * (age_ms as f32 / self.fade_in_ms as f32)).clamp(0.65, 1.0)
        };

        let (fitted_rect, layout) = match self.get_or_fit_cached_layout(
            &block.translated_text,
            block.rect,
            block.avg_line_height,
            block.bubble_bounds,
            screen_w,
            screen_h,
            max_right,
            max_bottom,
            manga_mode,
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

        let (pad_x, pad_y) = box_padding_for_height(block.rect.height);
        let avail_w = (fitted_rect.width - pad_x * 2.0).max(16.0);
        let avail_h = (fitted_rect.height - pad_y * 2.0).max(10.0);
        let (measured_w, measured_h) = measure_layout_extents(&layout);
        // Never silently drop a translated block just because layout slightly overflows; only skip
        // genuinely empty geometry and log any residual overflow once per frame (glyph pass only).
        if measured_w <= 0.0 || measured_h <= 0.0 {
            return;
        }
        if !paint_mask && !layout_fits(&layout, avail_w, avail_h) {
            tracing::debug!(
                block_id = block.id,
                measured_w,
                measured_h,
                avail_w,
                avail_h,
                "drawing best-fit translated block with minor overflow"
            );
        }

        let is_centered_bubble =
            block.rect.width < block.rect.height * 1.4 || (manga_mode && block.bubble_bounds.is_some());
        let is_multiline = !is_centered_bubble && block.rect.height > block.avg_line_height * 1.55;
        let draw_x = (fitted_rect.x + pad_x).round();
        let draw_y = (fitted_rect.y + pad_y).round();
        let glyph_rect = aligned_glyph_rect(
            draw_x,
            draw_y,
            avail_w,
            avail_h,
            measured_w,
            measured_h,
            manga_mode,
            self.is_rtl,
            is_multiline,
        );

        let erase_source_rect = block
            .rect
            .expanded(3.0, 2.5)
            .clamp_to_bounds(screen_w, screen_h)
            .unwrap_or(block.rect);
        let effective_max_right = if is_centered_bubble {
            max_right.max(glyph_rect.right() + pad_x + 2.0)
        } else {
            max_right
        };
        let mut replacement_rect = opaque_replacement_rect(
            erase_source_rect,
            glyph_rect.expanded(pad_x + 1.0, pad_y + 1.0),
            effective_max_right,
            screen_w - 1.0,
            screen_h - 1.0,
        );
        let has_measured_bubble = manga_mode && block.bubble_bounds.is_some();
        let radius = if has_measured_bubble {
            manga_oval_corner_radius(replacement_rect.width, replacement_rect.height)
        } else if manga_mode {
            manga_corner_radius(replacement_rect.width, replacement_rect.height)
        } else {
            0.0
        };
        if has_measured_bubble {
            // Keep smooth oval/capsule speech-bubble masks strictly inside the detected bubble
            // walls (MangaSumi-style in-bubble replacement) so corners never bleed over linework.
            if let Some(bb) = block.bubble_bounds {
                replacement_rect = replacement_rect
                    .intersection(bb.expanded(1.0, 1.0))
                    .unwrap_or(replacement_rect);
            }
        } else if manga_mode && radius > 0.0 {
            let corner_bleed = (radius * 0.35).ceil();
            replacement_rect = replacement_rect
                .expanded(corner_bleed, corner_bleed)
                .clamp_to_bounds(screen_w, screen_h)
                .unwrap_or(replacement_rect);
        }
        let bg_rect = D2D_RECT_F {
            left: replacement_rect.x.round(),
            top: replacement_rect.y.round(),
            right: replacement_rect.right().round(),
            bottom: replacement_rect.bottom().round(),
        };
        // Replacement masks are always fully opaque so the source glyphs cannot ghost through.
        let (manga_bg, manga_fg) = manga_contrast_colors(block.bg_color, block.fg_color);
        let effective_bg =
            opaque_replacement_background(if manga_mode { manga_bg } else { block.bg_color });
        let bg = to_d2d_color(effective_bg, 1.0);
        // SAFETY: Caller guarantees active `BeginDraw` / `EndDraw` block on UI thread.
        unsafe {
            if paint_mask {
                self.brush.SetColor(&bg);
                if manga_mode {
                    self.d2d_ctx.FillRoundedRectangle(
                        &D2D1_ROUNDED_RECT {
                            rect: bg_rect,
                            radiusX: radius,
                            radiusY: radius,
                        },
                        &self.brush,
                    );
                } else {
                    self.d2d_ctx.FillRectangle(&bg_rect, &self.brush);
                }
            }

            if paint_mask && block.bg_color.a < 0.92 {
                let border_fg = RgbaColor::ensure_contrast(
                    if manga_mode { manga_fg } else { block.fg_color },
                    effective_bg,
                );
                let border_color = D2D1_COLOR_F {
                    r: border_fg.r,
                    g: border_fg.g,
                    b: border_fg.b,
                    a: 0.10 * fade,
                };
                self.brush.SetColor(&border_color);
                self.d2d_ctx.DrawRoundedRectangle(
                    &D2D1_ROUNDED_RECT {
                        rect: bg_rect,
                        radiusX: 2.0,
                        radiusY: 2.0,
                    },
                    &self.brush,
                    1.0,
                    None,
                );
            }

            if !paint_mask {
                let requested_fg = if manga_mode { manga_fg } else { block.fg_color };
                let fg = to_d2d_color(RgbaColor::ensure_contrast(requested_fg, effective_bg), fade);
                self.brush.SetColor(&fg);
                self.d2d_ctx.DrawTextLayout(
                    Vector2 {
                        x: draw_x,
                        y: draw_y,
                    },
                    &layout,
                    &self.brush,
                    D2D1_DRAW_TEXT_OPTIONS_CLIP,
                );
            }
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

            if let Ok(layout) = self.create_text_layout(
                label,
                pill_w - 12.0,
                pill_h,
                12.0,
                true,
                false,
                false,
                false,
            ) {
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
        bubble_bounds: Option<RectF>,
        screen_w: f32,
        screen_h: f32,
        max_right: f32,
        max_bottom: f32,
        manga_mode: bool,
    ) -> Result<(RectF, IDWriteTextLayout), RenderError> {
        let avail_w_q1 = (max_right - raw_rect.x).max(16.0).round() as u32;
        let avail_h_q1 = (max_bottom - raw_rect.y).max(12.0).round() as u32;
        let (bubble_w_q1, bubble_h_q1) = bubble_bounds.map_or((0, 0), |b| {
            (b.width.round().max(0.0) as u32, b.height.round().max(0.0) as u32)
        });
        let key = LayoutCacheKey {
            text_hash: xxh3_64(text.as_bytes()),
            text_len: text.len() as u32,
            raw_w_q1: raw_rect.width.round().max(0.0) as u32,
            raw_h_q1: raw_rect.height.round().max(0.0) as u32,
            line_h_q1: avg_line_height.round().max(0.0) as u32,
            avail_w_q1,
            avail_h_q1,
            bubble_w_q1,
            bubble_h_q1,
            manga_mode,
        };

        if let Some(cached) = self.layout_cache.borrow_mut().get(&key).cloned() {
            let (pad_x, pad_y) = box_padding_for_height(raw_rect.height);
            let base_box = clamp_box_to_screen(raw_rect.expanded(pad_x, pad_y), screen_w, screen_h);
            let _ = cached.force_char_wrap;
            let placed = if cached.center_expand {
                // Match `fit_text_and_box_bounded`: center on `bubble_bounds` when available so
                // Pass 1 (mask) and Pass 2 (glyphs) never diverge on cache hit.
                let anchor = if manga_mode {
                    bubble_bounds.unwrap_or(base_box)
                } else {
                    base_box
                };
                expand_rect_centered_clamped(
                    anchor,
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
            let placed_w_ok = (placed.width - cached.box_width).abs() <= 2.0;
            let placed_h_ok = (placed.height - cached.box_height).abs() <= 2.0;
            if placed_w_ok && placed_h_ok {
                return Ok((placed, cached.layout));
            }
        }

        let is_centered_bubble =
            raw_rect.width < raw_rect.height * 1.4 || (manga_mode && bubble_bounds.is_some());
        let (fitted_rect, _font_size, force_char_wrap, layout) = self.fit_text_and_box_bounded(
            text,
            raw_rect,
            avg_line_height,
            bubble_bounds,
            screen_w,
            screen_h,
            max_right,
            max_bottom,
            manga_mode,
        )?;
        self.layout_cache.borrow_mut().put(
            key,
            CachedBlockLayout {
                box_width: fitted_rect.width,
                box_height: fitted_rect.height,
                center_expand: is_centered_bubble,
                force_char_wrap,
                layout: layout.clone(),
            },
        );
        Ok((fitted_rect, layout))
    }

    #[allow(clippy::too_many_arguments)]
    fn fit_text_and_box(
        &self,
        text: &str,
        raw_rect: RectF,
        avg_line_height: f32,
        bubble_bounds: Option<RectF>,
        screen_w: f32,
        screen_h: f32,
        manga_mode: bool,
    ) -> Result<(RectF, f32, IDWriteTextLayout), RenderError> {
        let (r, sz, _wrap, lay) = self.fit_text_and_box_bounded(
            text,
            raw_rect,
            avg_line_height,
            bubble_bounds,
            screen_w,
            screen_h,
            screen_w - 2.0,
            screen_h - 2.0,
            manga_mode,
        )?;
        Ok((r, sz, lay))
    }

    #[allow(clippy::too_many_arguments)]
    fn fit_text_and_box_bounded(
        &self,
        text: &str,
        raw_rect: RectF,
        avg_line_height: f32,
        bubble_bounds: Option<RectF>,
        screen_w: f32,
        screen_h: f32,
        max_right: f32,
        max_bottom: f32,
        manga_mode: bool,
    ) -> Result<(RectF, f32, bool, IDWriteTextLayout), RenderError> {
        let (pad_x, pad_y) = box_padding_for_height(raw_rect.height);
        let mut base_box = clamp_box_to_screen(raw_rect.expanded(pad_x, pad_y), screen_w, screen_h);
        let allowed_h_cap = (max_bottom - base_box.y).max(raw_rect.height.max(10.0));
        if base_box.height > allowed_h_cap {
            base_box.height = allowed_h_cap;
        }
        let box_w = (base_box.width - pad_x * 2.0).max(16.0);
        let box_h = (base_box.height - pad_y * 2.0).max(10.0);
        let is_multiline = raw_rect.height > avg_line_height * 1.55;
        let font_cap = source_font_size_cap(avg_line_height, self.max_font_size);
        // Allow compact boxes to shrink temporarily down to 6.5pt before ever clipping/dropping.
        let effective_min = (avg_line_height * 0.58)
            .clamp(6.5, self.min_font_size.max(6.5))
            .min(font_cap);
        let initial_size = (avg_line_height * 0.90).max(effective_min).min(font_cap);

        let (font_size, layout) = self.fit_text_layout_with_min(
            text,
            box_w,
            box_h,
            effective_min,
            initial_size,
            is_multiline,
            manga_mode,
            false,
        )?;
        if layout_fits(&layout, box_w, box_h) {
            return Ok((base_box, font_size, false, layout));
        }

        // Use centered bubble fitting whenever the box is narrow OR we have explicit interior
        // `bubble_bounds` in manga mode (so wide oval bubbles utilize their full left/top margin).
        let is_centered_bubble =
            raw_rect.width < raw_rect.height * 1.4 || (manga_mode && bubble_bounds.is_some());
        if !is_centered_bubble {
            let mut max_avail_w = (max_right - base_box.x)
                .min(screen_w - base_box.x - 4.0)
                .max(base_box.width);
            if manga_mode {
                max_avail_w = max_avail_w.min((base_box.width * 1.6).max(160.0));
            }
            let target_w = max_avail_w.max(base_box.width);
            let probe_w = (target_w - pad_x * 2.0).max(16.0);
            let max_avail_h = (max_bottom - base_box.y)
                .min(screen_h - base_box.y - 4.0)
                .max(base_box.height);

            let (fit_sz, probe_layout) = self.fit_text_layout_with_min(
                text,
                probe_w,
                box_h,
                effective_min,
                initial_size,
                is_multiline,
                manga_mode,
                false,
            )?;
            let fits_single_h = layout_fits(&probe_layout, probe_w, box_h);
            let (mut final_sz, mut final_wrap, mut chosen_probe) = if fits_single_h {
                (fit_sz, false, probe_layout)
            } else if max_avail_h <= base_box.height + 2.0 {
                // Neighbor sits right below: try last-resort 6.0pt floor & char-wrap (manga)
                // before accepting hard clipping on ultra-small 6–9 px text boxes.
                let emergency_min = effective_min.min(6.0);
                let (sz_em, lay_em) = self.fit_text_layout_with_min(
                    text,
                    probe_w,
                    box_h,
                    emergency_min,
                    fit_sz,
                    is_multiline,
                    manga_mode,
                    manga_mode,
                )?;
                (sz_em, manga_mode, lay_em)
            } else {
                let probe_h = (max_avail_h - pad_y * 2.0).max(box_h);
                let (sz2, lay2) = self.fit_text_layout_with_min(
                    text,
                    probe_w,
                    probe_h,
                    effective_min,
                    initial_size,
                    true,
                    manga_mode,
                    false,
                )?;
                if layout_fits(&lay2, probe_w, probe_h) {
                    (sz2, false, lay2)
                } else {
                    let emergency_min = effective_min.min(6.0);
                    let (sz3, lay3) = self.fit_text_layout_with_min(
                        text,
                        probe_w,
                        probe_h,
                        emergency_min,
                        sz2,
                        true,
                        manga_mode,
                        manga_mode,
                    )?;
                    (sz3, manga_mode, lay3)
                }
            };
            if !layout_fits(&chosen_probe, probe_w, (max_avail_h - pad_y * 2.0).max(box_h))
                && final_sz > 6.0
            {
                let (sz4, lay4) = self.fit_text_layout_with_min(
                    text,
                    probe_w,
                    (max_avail_h - pad_y * 2.0).max(box_h),
                    6.5,
                    final_sz,
                    is_multiline || max_avail_h > base_box.height + 2.0,
                    manga_mode,
                    final_wrap || manga_mode,
                )?;
                final_sz = sz4;
                final_wrap = final_wrap || manga_mode;
                chosen_probe = lay4;
            }
            let (measured_w, measured_h) = measure_layout_extents(&chosen_probe);
            let final_w = (measured_w + pad_x * 2.0 + 3.0)
                .max(base_box.width)
                .min(target_w);
            let allow_h_expand = !fits_single_h && max_avail_h > base_box.height + 2.0;
            let final_h = fitted_mask_height(
                base_box.height,
                measured_h + pad_y * 2.0 + 2.0,
                allow_h_expand,
                max_avail_h,
            );
            let expanded_box =
                expand_rect_anchored_clamped(base_box, final_w, final_h, screen_w, screen_h);
            let final_layout = self.create_text_layout(
                text,
                (expanded_box.width - pad_x * 2.0).max(16.0),
                (expanded_box.height - pad_y * 2.0).max(10.0),
                final_sz,
                false,
                is_multiline || allow_h_expand,
                manga_mode,
                final_wrap,
            )?;
            return Ok((expanded_box, final_sz, final_wrap, final_layout));
        }

        // Centered speech bubble (narrow vertical/square OR any manga block with `bubble_bounds`):
        // constrain to measured interior `bubble_bounds` when available and binary-search font size.
        let (target_w, target_h) = if let Some(bb) = bubble_bounds {
            (
                bb.width.max(base_box.width).min((screen_w - 8.0).max(64.0)),
                bb.height
                    .max(base_box.height)
                    .min((screen_h - 8.0).max(48.0)),
            )
        } else if manga_mode {
            (
                manga_centered_width_limit(base_box, max_right, screen_w),
                (max_bottom - base_box.y)
                    .min(screen_h - 12.0)
                    .max(base_box.height),
            )
        } else {
            (
                (base_box.width * 1.55)
                    .max(240.0)
                    .min((max_right - base_box.x).max(base_box.width))
                    .min((screen_w - 16.0).max(64.0))
                    .max(base_box.width),
                (max_bottom - base_box.y)
                    .min(screen_h - 12.0)
                    .max(base_box.height),
            )
        };
        let probe_text_w = (target_w - pad_x * 2.0).max(16.0);
        let probe_text_h = (target_h - pad_y * 2.0).max(12.0);
        let (mut fit_sz, mut probe_layout) = self.fit_text_layout_with_min(
            text,
            probe_text_w,
            probe_text_h,
            effective_min,
            initial_size.min(font_cap),
            false,
            manga_mode,
            false,
        )?;
        let mut force_char_wrap = false;
        if !layout_fits(&probe_layout, probe_text_w, probe_text_h) {
            let emergency_min = effective_min.min(6.5);
            let (sz_w, lay_w) = self.fit_text_layout_with_min(
                text,
                probe_text_w,
                probe_text_h,
                emergency_min,
                fit_sz,
                false,
                manga_mode,
                manga_mode,
            )?;
            fit_sz = sz_w;
            probe_layout = lay_w;
            force_char_wrap = manga_mode;
        }
        let (measured_w, measured_h) = measure_layout_extents(&probe_layout);
        let final_w = (measured_w + pad_x * 2.0 + 4.0)
            .max(base_box.width)
            .min(target_w);
        let final_h = fitted_mask_height(
            base_box.height,
            measured_h + pad_y * 2.0 + 4.0,
            true,
            target_h,
        );

        let expanded_box = if let Some(bb) = bubble_bounds.filter(|_| manga_mode) {
            expand_rect_centered_clamped(bb, final_w, final_h, screen_w, screen_h)
        } else {
            expand_rect_centered_clamped(base_box, final_w, final_h, screen_w, screen_h)
        };
        let final_layout = self.create_text_layout(
            text,
            (expanded_box.width - pad_x * 2.0).max(16.0),
            (expanded_box.height - pad_y * 2.0).max(10.0),
            fit_sz,
            false,
            false,
            manga_mode,
            force_char_wrap,
        )?;
        Ok((expanded_box, fit_sz, force_char_wrap, final_layout))
    }

    /// Binary searches the largest readable font size in `[min_size, initial_size]`
    /// whose DirectWrite layout fits inside `(max_w, max_h)`.
    #[allow(clippy::too_many_arguments)]
    fn fit_text_layout_with_min(
        &self,
        text: &str,
        max_w: f32,
        max_h: f32,
        min_size: f32,
        initial_size: f32,
        is_multiline: bool,
        manga_mode: bool,
        force_char_wrap: bool,
    ) -> Result<(f32, IDWriteTextLayout), RenderError> {
        let layout = self.create_text_layout(
            text,
            max_w,
            max_h,
            initial_size,
            false,
            is_multiline,
            manga_mode,
            force_char_wrap,
        )?;
        if layout_fits(&layout, max_w, max_h) {
            return Ok((initial_size, layout));
        }

        let mut lo = min_size;
        let mut hi = initial_size;
        let mut best_size = lo;

        for _ in 0..6 {
            let mid = 0.5 * (lo + hi);
            let candidate = self.create_text_layout(
                text,
                max_w,
                max_h,
                mid,
                false,
                is_multiline,
                manga_mode,
                force_char_wrap,
            )?;
            if layout_fits(&candidate, max_w, max_h) {
                best_size = mid;
                lo = mid;
            } else {
                hi = mid;
            }
        }

        let final_layout = self.create_text_layout(
            text,
            max_w,
            max_h,
            best_size,
            false,
            is_multiline,
            manga_mode,
            force_char_wrap,
        )?;
        Ok((best_size, final_layout))
    }

    #[allow(clippy::too_many_arguments)]
    fn create_text_layout(
        &self,
        text: &str,
        max_w: f32,
        max_h: f32,
        font_size: f32,
        semi_bold: bool,
        is_multiline: bool,
        manga_mode: bool,
        force_char_wrap: bool,
    ) -> Result<IDWriteTextLayout, RenderError> {
        let quantized_size_x2 = (font_size * 2.0).floor().max(1.0) as u32;
        let actual_size = (quantized_size_x2 as f32) * 0.5;
        let fmt_key = (
            quantized_size_x2,
            semi_bold,
            is_multiline,
            manga_mode,
            force_char_wrap,
        );

        let format = if let Some(cached) = self.format_cache.borrow().get(&fmt_key).cloned() {
            cached
        } else {
            let weight = if semi_bold || manga_mode {
                DWRITE_FONT_WEIGHT_SEMI_BOLD
            } else {
                DWRITE_FONT_WEIGHT_NORMAL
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
                let wrapping = if force_char_wrap {
                    DWRITE_WORD_WRAPPING_WRAP
                } else {
                    word_wrapping_for_mode(manga_mode)
                };
                format.SetWordWrapping(wrapping)?;
                if !semi_bold && self.is_rtl {
                    format.SetReadingDirection(DWRITE_READING_DIRECTION_RIGHT_TO_LEFT)?;
                    format.SetTextAlignment(text_alignment_for_mode(manga_mode, true))?;
                } else {
                    format.SetReadingDirection(DWRITE_READING_DIRECTION_LEFT_TO_RIGHT)?;
                    format.SetTextAlignment(text_alignment_for_mode(manga_mode, false))?;
                }
                format.SetParagraphAlignment(paragraph_alignment_for_mode(
                    manga_mode,
                    is_multiline,
                ))?;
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
            // OCR rectangles on prose are often only as wide as a short recognized fragment.
            // The previous `+80 px` floor let a 40–60 px fragment paint a long opaque streak
            // through the surrounding paragraph. Give translation a small breathing margin;
            // font fitting handles the rest inside the measured source bounds.
            a.width + (a.width * 0.45).clamp(18.0, 96.0)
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

/// Opaque replacement geometry covers the original source pixels and the measured DirectWrite
/// glyph extent. Horizontal expansion stops cleanly at neighboring columns without shrinking
/// below `source` itself.
fn opaque_replacement_rect(
    source: RectF,
    text: RectF,
    max_right: f32,
    screen_w: f32,
    screen_h: f32,
) -> RectF {
    let mut union = source.union(text);
    let right_limit = max_right.min(screen_w - 1.0).max(source.right());
    union.width = (union.right().min(right_limit) - union.x).max(source.width.max(1.0));
    union.x = union.x.max(0.0);
    union.y = union.y.max(0.0);
    union.width = union.width.min((screen_w - union.x).max(1.0));
    union.height = union.height.min((screen_h - union.y).max(1.0));
    union
}

#[allow(clippy::too_many_arguments)]
fn aligned_glyph_rect(
    draw_x: f32,
    draw_y: f32,
    avail_w: f32,
    avail_h: f32,
    measured_w: f32,
    measured_h: f32,
    manga_mode: bool,
    is_rtl: bool,
    is_multiline: bool,
) -> RectF {
    let gx = if manga_mode {
        draw_x + ((avail_w - measured_w) * 0.5).max(0.0)
    } else if is_rtl {
        draw_x + (avail_w - measured_w).max(0.0)
    } else {
        draw_x
    };
    let gy = if manga_mode || !is_multiline {
        draw_y + ((avail_h - measured_h) * 0.5).max(0.0)
    } else {
        draw_y
    };
    RectF::new(gx, gy, measured_w.max(0.0), measured_h.max(0.0))
}

#[inline]
fn hysteresis_scroll_axis(target: f32, prev: i32) -> i32 {
    if (target - prev as f32).abs() < 0.65 {
        prev
    } else {
        target.round() as i32
    }
}

#[inline]
fn opaque_replacement_background(color: RgbaColor) -> RgbaColor {
    RgbaColor::new(color.r, color.g, color.b, 1.0)
}

fn manga_contrast_colors(bg: RgbaColor, _fg: RgbaColor) -> (RgbaColor, RgbaColor) {
    let luminance = 0.2126 * bg.r + 0.7152 * bg.g + 0.0722 * bg.b;
    if luminance < 0.28 {
        (
            RgbaColor::new(0.08, 0.08, 0.08, 1.0),
            RgbaColor::new(1.0, 1.0, 1.0, 1.0),
        )
    } else if luminance <= 0.70 {
        (
            RgbaColor::new(0.95, 0.95, 0.95, 1.0),
            RgbaColor::new(0.0, 0.0, 0.0, 1.0),
        )
    } else {
        (bg, RgbaColor::new(0.0, 0.0, 0.0, 1.0))
    }
}

fn manga_corner_radius(width: f32, height: f32) -> f32 {
    (width.min(height) * 0.12).clamp(2.0, 6.0)
}

/// Smooth oval/capsule corner radius for speech bubbles whose interior walls were measured by
/// raycasting, preventing rectangular corners from poking outside curved manga balloons.
fn manga_oval_corner_radius(width: f32, height: f32) -> f32 {
    (width.min(height) * 0.34).clamp(6.0, 28.0)
}

fn manga_centered_width_limit(base: RectF, max_right: f32, screen_w: f32) -> f32 {
    let center_x = base.x + base.width * 0.5;
    let right_barrier = ((max_right - center_x) * 2.0).max(base.width);
    let left_screen_barrier = ((center_x - 4.0) * 2.0).max(base.width);
    (base.width * 1.6)
        .max(160.0)
        .min(right_barrier)
        .min(left_screen_barrier)
        .min((screen_w - 16.0).max(64.0))
        .max(base.width)
}

fn text_alignment_for_mode(
    manga_mode: bool,
    is_rtl: bool,
) -> windows::Win32::Graphics::DirectWrite::DWRITE_TEXT_ALIGNMENT {
    if manga_mode {
        DWRITE_TEXT_ALIGNMENT_CENTER
    } else if is_rtl {
        DWRITE_TEXT_ALIGNMENT_TRAILING
    } else {
        DWRITE_TEXT_ALIGNMENT_LEADING
    }
}

fn paragraph_alignment_for_mode(
    manga_mode: bool,
    is_multiline: bool,
) -> windows::Win32::Graphics::DirectWrite::DWRITE_PARAGRAPH_ALIGNMENT {
    if manga_mode || !is_multiline {
        DWRITE_PARAGRAPH_ALIGNMENT_CENTER
    } else {
        DWRITE_PARAGRAPH_ALIGNMENT_NEAR
    }
}

fn word_wrapping_for_mode(
    manga_mode: bool,
) -> windows::Win32::Graphics::DirectWrite::DWRITE_WORD_WRAPPING {
    if manga_mode {
        DWRITE_WORD_WRAPPING_WHOLE_WORD
    } else {
        DWRITE_WORD_WRAPPING_WRAP
    }
}

fn render_pass_order(block_count: usize) -> Vec<(usize, bool)> {
    (0..block_count)
        .map(|index| (index, true))
        .chain((0..block_count).map(|index| (index, false)))
        .collect()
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
    let raw_y = cy - h * 0.5;
    // Preserve negative off-top scroll coordinates so partially scrolled manga bubbles glide off
    // smoothly under the viewport clip instead of detaching and piling up at `y = 4.0`.
    let y = if raw_y < 4.0 && base.y < 4.0 {
        raw_y.max(-h)
    } else {
        raw_y.clamp(4.0, (screen_h - h - 4.0).max(4.0))
    };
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
    fn manga_uses_centered_whole_word_layout_and_rounded_opaque_masks() {
        assert_eq!(
            text_alignment_for_mode(true, false),
            DWRITE_TEXT_ALIGNMENT_CENTER
        );
        assert_eq!(
            text_alignment_for_mode(true, true),
            DWRITE_TEXT_ALIGNMENT_CENTER
        );
        assert_eq!(
            paragraph_alignment_for_mode(true, true),
            DWRITE_PARAGRAPH_ALIGNMENT_CENTER
        );
        assert_eq!(
            word_wrapping_for_mode(true),
            DWRITE_WORD_WRAPPING_WHOLE_WORD
        );
        assert!((manga_corner_radius(80.0, 40.0) - 4.8).abs() < 1e-4);
        let (gray_mask, text) =
            manga_contrast_colors(RgbaColor::new(0.40, 0.40, 0.40, 0.4), RgbaColor::LIGHT_TEXT);
        assert_eq!(gray_mask.a, 1.0);
        assert!(
            gray_mask.r >= 0.90,
            "mid-gray bubble bleed (0.40) must stay off-white, not black: {gray_mask:?}"
        );
        assert!(gray_mask.contrast_ratio(text) >= 7.0);
        let (dark_mask, dark_text) =
            manga_contrast_colors(RgbaColor::new(0.18, 0.18, 0.18, 1.0), RgbaColor::DARK_TEXT);
        assert!(dark_mask.r <= 0.12 && dark_text.r >= 0.95);
    }

    #[test]
    fn manga_box_expansion_stops_at_neighbor_and_screen_barriers() {
        let base = RectF::new(1200.0, 250.0, 120.0, 48.0);
        let width = manga_centered_width_limit(base, 1340.0, 1920.0);
        let expanded = expand_rect_centered_clamped(base, width, 70.0, 1920.0, 1080.0);
        assert!(expanded.right() <= 1340.0 + 1e-3);
        assert!(expanded.x >= 4.0);
    }

    #[test]
    fn collision_render_order_paints_all_masks_before_any_label() {
        let order = render_pass_order(3);
        assert_eq!(
            order,
            vec![
                (0, true),
                (1, true),
                (2, true),
                (0, false),
                (1, false),
                (2, false)
            ]
        );
    }

    #[test]
    fn whole_word_wrapping_keeps_turkish_suffixes_and_punctuation_attached() {
        assert_eq!(
            word_wrapping_for_mode(true),
            DWRITE_WORD_WRAPPING_WHOLE_WORD
        );
        assert_eq!(
            "Tüm durak lambalarını izleyin!".split_whitespace().nth(2),
            Some("lambalarını")
        );
        assert_eq!(
            "Gerçekten, dikkatli ol, tamam mı?"
                .split_whitespace()
                .next(),
            Some("Gerçekten,")
        );
    }

    #[test]
    fn neighbor_collision_limits_keep_expanded_masks_out_of_adjacent_boxes() {
        let a = RectF::new(100.0, 100.0, 180.0, 40.0);
        let b = RectF::new(350.0, 110.0, 90.0, 32.0);
        let blocks = [a, b].map(|rect| TrackedBlock {
            id: 1,
            scan_id: 1,
            rect,
            source_hash: 1,
            source_text: String::new(),
            translated_text: "translation".into(),
            bg_color: RgbaColor::DARK_BG,
            fg_color: RgbaColor::LIGHT_TEXT,
            avg_line_height: 18.0,
            bubble_bounds: None,
            max_expand_w: 0.0,
            max_expand_h: 0.0,
            created_at_ms: 0,
            last_seen_ms: 0,
            hwnd: 0,
        });
        let bounds = compute_neighbor_bounds(&blocks, 1920.0, 1080.0);
        let a_expanded =
            expand_rect_anchored_clamped(a, bounds[0].0 - a.x, a.height, 1920.0, 1080.0);
        assert!(a_expanded.right() <= b.x - 4.0 + 1e-3);
    }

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
            scan_id: 0,
            rect: rect_a,
            source_hash: 1,
            source_text: "Paragraph A".to_string(),
            translated_text: "Paragraf A".to_string(),
            bg_color: RgbaColor::DARK_BG,
            fg_color: RgbaColor::LIGHT_TEXT,
            avg_line_height: 18.0,
            bubble_bounds: None,
            max_expand_w: limits[0].0,
            max_expand_h: limits[0].1,
            created_at_ms: 0,
            last_seen_ms: 100,
            hwnd: 0,
        };
        let block_b = TrackedBlock {
            id: 2,
            scan_id: 0,
            rect: rect_b,
            source_hash: 2,
            source_text: "Paragraph B".to_string(),
            translated_text: "Paragraf B".to_string(),
            bg_color: RgbaColor::DARK_BG,
            fg_color: RgbaColor::LIGHT_TEXT,
            avg_line_height: 18.0,
            bubble_bounds: None,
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
    fn opaque_mask_covers_source_and_text_union_with_neighbor_clearance() {
        let source = RectF::new(100.0, 80.0, 140.0, 18.0);
        let text = RectF::new(105.0, 80.0, 185.0, 20.0);
        let mask = opaque_replacement_rect(source, text, 291.0, 800.0, 600.0);
        assert!(mask.x <= source.x && mask.y <= source.y);
        assert!(mask.right() >= source.right() && mask.right() >= text.right());
        assert!(mask.right() <= 291.0);
        assert_eq!(
            opaque_replacement_background(RgbaColor::new(0.05, 0.06, 0.09, 0.2)).a,
            1.0
        );
    }

    #[test]
    fn short_prose_blocks_expand_within_calibrated_budget() {
        let short = RectF::new(100.0, 100.0, 52.0, 13.0);
        let wide = RectF::new(100.0, 200.0, 640.0, 18.0);
        let limits = compute_rect_neighbor_limits(&[short, wide], 1920.0, 1080.0);

        assert!(limits[0].0 >= short.width + 18.0 && limits[0].0 <= short.width + 24.0 + 1e-3);
        assert!(limits[1].0 <= wide.width + 96.0 + 1e-3);
    }

    #[test]
    fn centered_manga_glyph_rect_and_erasure_never_shrink_below_source() {
        let src = RectF::new(100.0, 200.0, 120.0, 40.0);
        let glyph = aligned_glyph_rect(102.0, 201.0, 150.0, 40.0, 80.0, 20.0, true, false, false);
        assert!((glyph.x - 137.0).abs() < 1e-3);
        assert!((glyph.y - 211.0).abs() < 1e-3);
        let mask = opaque_replacement_rect(src.expanded(3.0, 2.5), glyph, 110.0, 1920.0, 1080.0);
        assert!(mask.width >= src.expanded(3.0, 2.5).width - 1e-3);
    }

    #[test]
    fn scroll_offset_hysteresis_suppresses_half_pixel_jitter() {
        assert_eq!(hysteresis_scroll_axis(10.48, 10), 10);
        assert_eq!(hysteresis_scroll_axis(10.52, 10), 10);
        assert_eq!(hysteresis_scroll_axis(10.70, 10), 11);
        assert_eq!(hysteresis_scroll_axis(9.30, 10), 9);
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
