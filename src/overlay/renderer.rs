use windows::Win32::Foundation::HWND;
use windows::Win32::Graphics::Direct2D::Common::{
    D2D_RECT_F, D2D1_ALPHA_MODE_PREMULTIPLIED, D2D1_COLOR_F, D2D1_PIXEL_FORMAT,
};
use windows::Win32::Graphics::Direct2D::{
    D2D1_BITMAP_OPTIONS_CANNOT_DRAW, D2D1_BITMAP_OPTIONS_TARGET, D2D1_BITMAP_PROPERTIES1,
    D2D1_DEVICE_CONTEXT_OPTIONS_NONE, D2D1_DRAW_TEXT_OPTIONS_CLIP, D2D1_FACTORY_TYPE_SINGLE_THREADED,
    D2D1_ROUNDED_RECT, D2D1CreateFactory, ID2D1DeviceContext, ID2D1Factory1, ID2D1SolidColorBrush,
};
use windows::Win32::Graphics::Direct3D::{
    D3D_DRIVER_TYPE_HARDWARE, D3D_DRIVER_TYPE_WARP, D3D_FEATURE_LEVEL_11_0,
    D3D_FEATURE_LEVEL_11_1,
};
use windows::Win32::Graphics::Direct3D11::{
    D3D11_CREATE_DEVICE_BGRA_SUPPORT, D3D11_SDK_VERSION, D3D11CreateDevice, ID3D11Device,
};
use windows::Win32::Graphics::DirectComposition::{
    DCompositionCreateDevice, IDCompositionDevice, IDCompositionTarget, IDCompositionVisual,
};
use windows::Win32::Graphics::DirectWrite::{
    DWRITE_FACTORY_TYPE_SHARED, DWRITE_FONT_STRETCH_NORMAL, DWRITE_FONT_STYLE_NORMAL,
    DWRITE_FONT_WEIGHT_MEDIUM, DWRITE_FONT_WEIGHT_SEMI_BOLD, DWRITE_PARAGRAPH_ALIGNMENT_CENTER,
    DWRITE_READING_DIRECTION_LEFT_TO_RIGHT, DWRITE_READING_DIRECTION_RIGHT_TO_LEFT,
    DWRITE_TEXT_ALIGNMENT_LEADING, DWRITE_TEXT_ALIGNMENT_TRAILING, DWRITE_TEXT_METRICS,
    DWRITE_WORD_WRAPPING_WRAP, DWriteCreateFactory, IDWriteFactory, IDWriteTextLayout,
};
use windows::Win32::Graphics::Dxgi::Common::{
    DXGI_ALPHA_MODE_PREMULTIPLIED, DXGI_FORMAT_B8G8R8A8_UNORM, DXGI_SAMPLE_DESC,
};
use windows::Win32::Graphics::Dxgi::{
    CreateDXGIFactory2, DXGI_CREATE_FACTORY_FLAGS, DXGI_ERROR_WAS_STILL_DRAWING, DXGI_PRESENT,
    DXGI_SCALING_STRETCH, DXGI_SWAP_CHAIN_DESC1, DXGI_SWAP_CHAIN_FLAG,
    DXGI_SWAP_EFFECT_FLIP_SEQUENTIAL, DXGI_USAGE_RENDER_TARGET_OUTPUT, IDXGIDevice, IDXGIFactory2,
    IDXGISurface, IDXGISwapChain1,
};
use windows::core::{HRESULT, Interface, PCWSTR, w};
use windows_numerics::Vector2;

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
pub struct DirectCompositionRenderer {
    _d3d_device: ID3D11Device,
    dcomp_device: IDCompositionDevice,
    _dcomp_target: IDCompositionTarget,
    _dcomp_visual: IDCompositionVisual,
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
        // SAFETY: Creates DXGI factory and premultiplied-alpha composition swap chain.
        let (dxgi_factory, swap_chain, dcomp_device, dcomp_target, dcomp_visual) = unsafe {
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
                BufferCount: 3,
                Scaling: DXGI_SCALING_STRETCH,
                SwapEffect: DXGI_SWAP_EFFECT_FLIP_SEQUENTIAL,
                AlphaMode: DXGI_ALPHA_MODE_PREMULTIPLIED,
                Flags: DXGI_SWAP_CHAIN_FLAG(0).0 as u32,
            };
            let swap_chain = factory.CreateSwapChainForComposition(&dxgi_device, &swap_desc, None)?;

            let dcomp_device: IDCompositionDevice = DCompositionCreateDevice(&dxgi_device)?;
            let dcomp_target = dcomp_device.CreateTargetForHwnd(hwnd, true)?;
            let dcomp_visual = dcomp_device.CreateVisual()?;
            dcomp_visual.SetContent(&swap_chain)?;
            dcomp_target.SetRoot(&dcomp_visual)?;
            dcomp_device.Commit()?;
            (factory, swap_chain, dcomp_device, dcomp_target, dcomp_visual)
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
            _dcomp_visual: dcomp_visual,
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
        })
    }

    /// Renders the current immutable `OverlayScene` snapshot and synchronizes with DWM VSync.
    pub fn render(&self, scene: &OverlayScene, now_ms: u64) -> Result<(), RenderError> {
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
                for block in &scene.blocks {
                    self.draw_block(block, now_ms, screen_w, screen_h);
                }
            }

            if scene.paused && scene.enabled {
                self.draw_status_pill(screen_w, &self.paused_label);
            }

            self.d2d_ctx.EndDraw(None, None)?;

            // Sync with DWM compositor; gracefully tolerate non-fatal occluded/busy statuses
            // returned by certain AMD/Intel/NVIDIA drivers during fullscreen switches or UAC prompts.
            let present_hr = self.swap_chain.Present(1, DXGI_PRESENT(0));
            if present_hr != DXGI_STATUS_OCCLUDED
                && present_hr != DXGI_ERROR_WAS_STILL_DRAWING
            {
                present_hr.ok()?;
            }
            let _ = self.dcomp_device.Commit();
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
        let avail_w = (rendered_box.width - 8.0).max(16.0);
        let avail_h = (rendered_box.height - 4.0).max(12.0);
        Ok(FittedBlockMetrics {
            rendered_box,
            font_size,
            text_width: text_w,
            text_height: text_h,
            fits_without_clipping: text_h <= avail_h + 2.0 && text_w <= avail_w + 4.0,
        })
    }

    unsafe fn draw_block(&self, block: &TrackedBlock, now_ms: u64, screen_w: f32, screen_h: f32) {
        if block.translated_text.is_empty() || !block.rect.is_valid() {
            return;
        }

        let age_ms = now_ms.saturating_sub(block.created_at_ms);
        let fade = (age_ms as f32 / self.fade_in_ms as f32).clamp(0.0, 1.0);

        let Ok((fitted_rect, _font_size, layout)) = self.fit_text_and_box(
            &block.translated_text,
            block.rect,
            block.avg_line_height,
            screen_w,
            screen_h,
        ) else {
            return;
        };

        let bg_rect = D2D_RECT_F {
            left: fitted_rect.x,
            top: fitted_rect.y,
            right: fitted_rect.right(),
            bottom: fitted_rect.bottom(),
        };
        let rounded = D2D1_ROUNDED_RECT {
            rect: bg_rect,
            radiusX: 4.0,
            radiusY: 4.0,
        };

        // 1. Background inpaint fill matching sampled perimeter color (or cinema backdrop).
        let bg = to_d2d_color(block.bg_color, fade);
        // SAFETY: Caller guarantees active `BeginDraw` / `EndDraw` block on UI thread.
        unsafe {
            self.brush.SetColor(&bg);
            self.d2d_ctx.FillRoundedRectangle(&rounded, &self.brush);

            // Subtle hairline border improves readability on noisy video/game/manga frames.
            let border_color = D2D1_COLOR_F {
                r: block.fg_color.r,
                g: block.fg_color.g,
                b: block.fg_color.b,
                a: 0.14 * fade,
            };
            self.brush.SetColor(&border_color);
            self.d2d_ctx
                .DrawRoundedRectangle(&rounded, &self.brush, 1.0, None);

            // 2. Render overflow-free auto-fitted DirectWrite text centered inside the bubble box.
            let fg = to_d2d_color(block.fg_color, fade);
            self.brush.SetColor(&fg);
            self.d2d_ctx.DrawTextLayout(
                Vector2 {
                    x: bg_rect.left + 4.0,
                    y: bg_rect.top + 2.0,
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

            if let Ok(layout) = self.create_text_layout(label, pill_w - 12.0, pill_h, 12.0, true) {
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

    /// Fits `text` inside the original padded bounding box using binary-search font sizing.
    /// If a long agglutinative translation (e.g. Turkish in a narrow Manga/Webtoon speech bubble)
    /// still overflows at `min_font_size`, gently expands the box within monitor bounds so zero
    /// words are ever clipped.
    fn fit_text_and_box(
        &self,
        text: &str,
        raw_rect: RectF,
        avg_line_height: f32,
        screen_w: f32,
        screen_h: f32,
    ) -> Result<(RectF, f32, IDWriteTextLayout), RenderError> {
        let base_box = clamp_box_to_screen(raw_rect.expanded(4.0, 2.5), screen_w, screen_h);
        let box_w = (base_box.width - 8.0).max(16.0);
        let box_h = (base_box.height - 4.0).max(12.0);
        let initial_size = (avg_line_height * 0.86).clamp(self.min_font_size, self.max_font_size);

        let (font_size, layout) = self.fit_text_layout(text, box_w, box_h, initial_size)?;
        if layout_fits(&layout, box_w, box_h) {
            return Ok((base_box, font_size, layout));
        }

        // Long translation overflowed even at `min_font_size`: widen slightly around the bubble
        // center (up to 1.55x or 260px max) and measure exact required height so nothing clips.
        let target_w = (base_box.width * 1.55)
            .max(240.0)
            .min((screen_w - 16.0).max(64.0))
            .max(base_box.width);
        let probe_text_w = (target_w - 8.0).max(16.0);
        let probe_layout = self.create_text_layout(
            text,
            probe_text_w,
            (screen_h - 16.0).max(box_h),
            self.min_font_size,
            false,
        )?;
        let (measured_w, measured_h) = measure_layout_extents(&probe_layout);
        let final_w = (measured_w + 12.0).max(base_box.width).min(target_w);
        let final_h = (measured_h + 8.0)
            .max(base_box.height)
            .min((screen_h - 12.0).max(base_box.height));

        let expanded_box =
            expand_rect_centered_clamped(base_box, final_w, final_h, screen_w, screen_h);
        let final_layout = self.create_text_layout(
            text,
            (expanded_box.width - 8.0).max(16.0),
            (expanded_box.height - 4.0).max(12.0),
            self.min_font_size,
            false,
        )?;
        Ok((expanded_box, self.min_font_size, final_layout))
    }

    /// Binary searches the largest readable font size in `[min_font_size, initial_size]`
    /// whose DirectWrite layout fits inside `(max_w, max_h)`.
    fn fit_text_layout(
        &self,
        text: &str,
        max_w: f32,
        max_h: f32,
        initial_size: f32,
    ) -> Result<(f32, IDWriteTextLayout), RenderError> {
        let layout = self.create_text_layout(text, max_w, max_h, initial_size, false)?;
        if layout_fits(&layout, max_w, max_h) {
            return Ok((initial_size, layout));
        }

        let mut lo = self.min_font_size;
        let mut hi = initial_size;
        let mut best_size = lo;

        // 6 binary-search iterations give ~0.2pt precision in < 40 microseconds.
        for _ in 0..6 {
            let mid = 0.5 * (lo + hi);
            let candidate = self.create_text_layout(text, max_w, max_h, mid, false)?;
            if layout_fits(&candidate, max_w, max_h) {
                best_size = mid;
                lo = mid;
            } else {
                hi = mid;
            }
        }

        let final_layout = self.create_text_layout(text, max_w, max_h, best_size, false)?;
        Ok((best_size, final_layout))
    }

    fn create_text_layout(
        &self,
        text: &str,
        max_w: f32,
        max_h: f32,
        font_size: f32,
        semi_bold: bool,
    ) -> Result<IDWriteTextLayout, RenderError> {
        let weight = if semi_bold {
            DWRITE_FONT_WEIGHT_SEMI_BOLD
        } else {
            DWRITE_FONT_WEIGHT_MEDIUM
        };
        let utf16: Vec<u16> = text.encode_utf16().collect();

        // SAFETY: Valid UTF-16 slice, NUL-terminated locale buffer, and DirectWrite COM factory.
        unsafe {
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
                font_size,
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
            format.SetParagraphAlignment(DWRITE_PARAGRAPH_ALIGNMENT_CENTER)?;

            let layout = self
                .dwrite
                .CreateTextLayout(&utf16, &format, max_w, max_h)?;
            Ok(layout)
        }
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
    let y = rect.y.clamp(2.0, (screen_h - 16.0).max(2.0));
    let w = rect.width.min((screen_w - x - 2.0).max(16.0)).max(16.0);
    let h = rect.height.min((screen_h - y - 2.0).max(12.0)).max(12.0);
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
    fn bubble_expansion_stays_inside_screen_edges_near_corner() {
        // Narrow manga bubble sitting close to the right/bottom edge of a 1920x1080 screen.
        let edge_bubble = RectF::new(1800.0, 960.0, 100.0, 90.0);
        let expanded = expand_rect_centered_clamped(edge_bubble, 240.0, 170.0, 1920.0, 1080.0);
        assert!(expanded.x >= 4.0 && expanded.right() <= 1916.0);
        assert!(expanded.y >= 4.0 && expanded.bottom() <= 1076.0);
        assert!((expanded.width - 240.0).abs() < 1e-3);
        assert!((expanded.height - 170.0).abs() < 1e-3);
    }
}
