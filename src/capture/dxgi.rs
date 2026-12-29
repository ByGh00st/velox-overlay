use std::ffi::c_void;

use windows::Graphics::DirectX::Direct3D11::IDirect3DSurface;
use windows::Win32::Foundation::{E_ACCESSDENIED, RECT};
use windows::Win32::Graphics::Direct3D::{
    D3D_DRIVER_TYPE_HARDWARE, D3D_DRIVER_TYPE_WARP, D3D_FEATURE_LEVEL_11_0, D3D_FEATURE_LEVEL_11_1,
};
use windows::Win32::Graphics::Direct3D11::{
    D3D11_BIND_SHADER_RESOURCE, D3D11_BOX, D3D11_CPU_ACCESS_READ, D3D11_CREATE_DEVICE_BGRA_SUPPORT,
    D3D11_MAP_READ, D3D11_MAPPED_SUBRESOURCE, D3D11_SDK_VERSION, D3D11_TEXTURE2D_DESC,
    D3D11_USAGE_DEFAULT, D3D11_USAGE_STAGING, D3D11CreateDevice, ID3D11Device, ID3D11DeviceContext,
    ID3D11Multithread, ID3D11Texture2D,
};
use windows::Win32::Graphics::Dwm::DwmFlush;
use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_B8G8R8A8_UNORM, DXGI_SAMPLE_DESC};
use windows::Win32::Graphics::Dxgi::{
    DXGI_ERROR_ACCESS_LOST, DXGI_ERROR_DEVICE_REMOVED, DXGI_ERROR_DEVICE_RESET,
    DXGI_ERROR_SESSION_DISCONNECTED, DXGI_ERROR_UNSUPPORTED, DXGI_ERROR_WAIT_TIMEOUT,
    DXGI_OUTDUPL_FRAME_INFO, DXGI_OUTDUPL_MOVE_RECT, IDXGIDevice, IDXGIOutput, IDXGIOutput1,
    IDXGIOutputDuplication, IDXGISurface,
};
use windows::Win32::Graphics::Gdi::{
    BI_RGB, BITMAPINFO, BITMAPINFOHEADER, BitBlt, CreateCompatibleDC, CreateDIBSection,
    DIB_RGB_COLORS, DeleteDC, DeleteObject, GetDC, HBITMAP, HDC, HGDIOBJ, ReleaseDC, SRCCOPY,
    SelectObject,
};
use windows::Win32::System::WinRT::Direct3D11::CreateDirect3D11SurfaceFromDXGISurface;
use windows::Win32::UI::HiDpi::{
    DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2, SetProcessDpiAwarenessContext,
};
use windows::core::Interface;

use crate::capture::monitors::list_monitors;
use crate::error::CaptureError;
use crate::types::{MotionSource, MotionVector, RectF};

#[derive(Debug, Clone)]
pub struct AcquiredFrameMeta {
    pub width: u32,
    pub height: u32,
    pub dwm_motion: Option<MotionVector>,
    pub dirty_rects: Vec<RectF>,
    pub desktop_updated: bool,
}

enum CaptureBackend {
    Dxgi(IDXGIOutputDuplication),
    /// Automatic fallback when DXGI Desktop Duplication returns E_ACCESSDENIED
    /// (e.g., GPU Instant Replay lock, RDP, or restricted session). Still honors
    /// `WDA_EXCLUDEFROMCAPTURE` on Windows 11 and feeds the same D3D11 GPU texture.
    GdiFallback(GdiDesktopMirror),
}

struct GdiDesktopMirror {
    origin_x: i32,
    origin_y: i32,
    width: u32,
    height: u32,
    mem_dc: HDC,
    dib: HBITMAP,
    old_obj: HGDIOBJ,
    bits_ptr: *const u8,
}

// SAFETY: `GdiDesktopMirror` is exclusively owned and accessed by the single capture thread.
unsafe impl Send for GdiDesktopMirror {}

impl GdiDesktopMirror {
    fn new(origin_x: i32, origin_y: i32, width: u32, height: u32) -> Result<Self, CaptureError> {
        // SAFETY: Creates an offscreen top-down 32-bit BGRA DIB section matching monitor bounds.
        unsafe {
            let screen_dc = GetDC(None);
            let mem_dc = CreateCompatibleDC(Some(screen_dc));
            if screen_dc.is_invalid() || mem_dc.is_invalid() {
                return Err(CaptureError::Win32(windows::core::Error::from_thread()));
            }
            let bmi = BITMAPINFO {
                bmiHeader: BITMAPINFOHEADER {
                    biSize: std::mem::size_of::<BITMAPINFOHEADER>() as u32,
                    biWidth: width as i32,
                    biHeight: -(height as i32), // top-down BGRA
                    biPlanes: 1,
                    biBitCount: 32,
                    biCompression: BI_RGB.0,
                    ..Default::default()
                },
                ..Default::default()
            };
            let mut bits: *mut c_void = std::ptr::null_mut();
            let dib = CreateDIBSection(Some(mem_dc), &bmi, DIB_RGB_COLORS, &mut bits, None, 0)?;
            let _ = ReleaseDC(None, screen_dc);
            if bits.is_null() {
                let _ = DeleteDC(mem_dc);
                return Err(CaptureError::InvalidDimensions { width, height });
            }
            let old_obj = SelectObject(mem_dc, HGDIOBJ(dib.0));
            if old_obj.is_invalid() {
                let _ = DeleteObject(HGDIOBJ(dib.0));
                let _ = DeleteDC(mem_dc);
                return Err(CaptureError::Win32(windows::core::Error::from_thread()));
            }
            Ok(Self {
                origin_x,
                origin_y,
                width,
                height,
                mem_dc,
                dib,
                old_obj,
                bits_ptr: bits as *const u8,
            })
        }
    }

    fn capture_into_texture(
        &self,
        context: &ID3D11DeviceContext,
        dst_texture: &ID3D11Texture2D,
    ) -> Result<(), CaptureError> {
        let row_pitch = self.width * 4;
        // SAFETY: Captures primary desktop DC (excluding `WDA_EXCLUDEFROMCAPTURE` HWNDs)
        // into our owned top-down BGRA DIB and uploads it directly into GPU VRAM.
        unsafe {
            let screen_dc = GetDC(None);
            if screen_dc.is_invalid() {
                return Err(CaptureError::Win32(windows::core::Error::from_thread()));
            }
            let blt_res = BitBlt(
                self.mem_dc,
                0,
                0,
                self.width as i32,
                self.height as i32,
                Some(screen_dc),
                self.origin_x,
                self.origin_y,
                SRCCOPY,
            );
            let _ = ReleaseDC(None, screen_dc);
            blt_res?;

            context.UpdateSubresource(
                dst_texture,
                0,
                None,
                self.bits_ptr as *const c_void,
                row_pitch,
                row_pitch * self.height,
            );
        }
        Ok(())
    }
}

impl Drop for GdiDesktopMirror {
    fn drop(&mut self) {
        // SAFETY: Releases GDI objects owned by this struct in reverse creation order.
        unsafe {
            let _ = SelectObject(self.mem_dc, self.old_obj);
            let _ = DeleteObject(HGDIOBJ(self.dib.0));
            let _ = DeleteDC(self.mem_dc);
        }
    }
}

/// Zero-copy DXGI 1.2 Desktop Duplication wrapper keeping captured frames in GPU VRAM,
/// with automatic GDI-to-VRAM fallback if DXGI duplication is blocked by the session/driver.
pub struct DxgiDuplicator {
    device: ID3D11Device,
    context: ID3D11DeviceContext,
    is_hardware_gpu: bool,
    backend: CaptureBackend,
    /// Persistent GPU copy of the latest desktop frame (so `ReleaseFrame` can happen immediately).
    frame_texture: ID3D11Texture2D,
    width: u32,
    height: u32,
    monitor_index: u32,
    move_buf: Vec<DXGI_OUTDUPL_MOVE_RECT>,
    dirty_buf: Vec<RECT>,
    /// Reusable CPU staging texture for localized ROI OCR reads.
    staging_tex: Option<(u32, u32, ID3D11Texture2D)>,
    /// Tracks whether a DXGI duplication frame is currently held so `ReleaseFrame()` is invoked
    /// immediately before the next `AcquireNextFrame()` (MSDN low-latency best practice).
    has_acquired_frame: bool,
}

impl DxgiDuplicator {
    /// Initializes DXGI Desktop Duplication (or GDI-to-VRAM fallback) for `monitor_index`.
    pub fn new(monitor_index: u32) -> Result<Self, CaptureError> {
        // DXGI DuplicateOutput requires Per-Monitor DPI awareness v2 on scaled displays.
        // SAFETY: Process-wide DPI awareness declaration; safe to call before DXGI init.
        unsafe {
            let _ = SetProcessDpiAwarenessContext(DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2);
        }

        let feature_levels = [D3D_FEATURE_LEVEL_11_1, D3D_FEATURE_LEVEL_11_0];
        let mut device: Option<ID3D11Device> = None;
        let mut context: Option<ID3D11DeviceContext> = None;
        let mut is_hardware_gpu = true;

        // Try hardware D3D11 first; gracefully fall back to WARP software device on ancient PCs.
        // SAFETY: Standard D3D11 device creation with BGRA support.
        let hw_res = unsafe {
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
        };
        if hw_res.is_err() || device.is_none() {
            is_hardware_gpu = false;
            tracing::warn!(
                "hardware D3D11 unavailable; falling back to low-spec WARP software adapter"
            );
            // SAFETY: Software WARP D3D11 fallback for legacy PCs without DX11 hardware GPU.
            unsafe {
                D3D11CreateDevice(
                    None,
                    D3D_DRIVER_TYPE_WARP,
                    windows::Win32::Foundation::HMODULE::default(),
                    D3D11_CREATE_DEVICE_BGRA_SUPPORT,
                    Some(&feature_levels),
                    D3D11_SDK_VERSION,
                    Some(&mut device),
                    None,
                    Some(&mut context),
                )?;
            }
        }

        let device = device.ok_or(CaptureError::OutputNotFound(monitor_index))?;
        let context = context.ok_or(CaptureError::OutputNotFound(monitor_index))?;
        if let Ok(mt) = device.cast::<ID3D11Multithread>() {
            // SAFETY: Enables D3D11 internal critical-section synchronization so the capture
            // thread and WinRT OCR worker thread can safely share GPU surfaces across threads.
            unsafe {
                let _ = mt.SetMultithreadProtected(true);
            }
        }
        let (backend, width, height) = Self::create_backend(&device, monitor_index)?;
        let frame_texture = Self::create_gpu_frame_texture(&device, width, height)?;

        Ok(Self {
            device,
            context,
            is_hardware_gpu,
            backend,
            frame_texture,
            width,
            height,
            monitor_index,
            move_buf: Vec::with_capacity(64),
            dirty_buf: Vec::with_capacity(128),
            staging_tex: None,
            has_acquired_frame: false,
        })
    }

    fn create_backend(
        device: &ID3D11Device,
        monitor_index: u32,
    ) -> Result<(CaptureBackend, u32, u32), CaptureError> {
        let dxgi_device: IDXGIDevice = device.cast()?;
        let target_mon = list_monitors()
            .into_iter()
            .find(|m| m.index == monitor_index);

        // SAFETY: Valid COM interface traversal `IDXGIDevice -> IDXGIAdapter -> IDXGIOutput1`.
        // Outputs are matched by Windows physical `DesktopCoordinates` / `DeviceName` first so
        // dual-monitor port enumeration order on AMD/NVIDIA/Intel GPUs never mismatches the UI.
        unsafe {
            let adapter = dxgi_device.GetAdapter()?;
            let mut matched_output: Option<IDXGIOutput> = None;

            if let Some(ref wanted) = target_mon {
                let mut i = 0u32;
                while let Ok(candidate) = adapter.EnumOutputs(i) {
                    if let Ok(desc) = candidate.GetDesc() {
                        let rc = desc.DesktopCoordinates;
                        let nul = desc
                            .DeviceName
                            .iter()
                            .position(|&c| c == 0)
                            .unwrap_or(desc.DeviceName.len());
                        let dev_name = String::from_utf16_lossy(&desc.DeviceName[..nul]);
                        let coords_match = rc.left == wanted.left
                            && rc.top == wanted.top
                            && (rc.right - rc.left) as u32 == wanted.width
                            && (rc.bottom - rc.top) as u32 == wanted.height;
                        if coords_match || dev_name.eq_ignore_ascii_case(&wanted.device_name) {
                            matched_output = Some(candidate);
                            break;
                        }
                    }
                    i += 1;
                }
            }

            let output = match matched_output {
                Some(out) => out,
                None => adapter
                    .EnumOutputs(monitor_index)
                    .map_err(|_| CaptureError::OutputNotFound(monitor_index))?,
            };
            let desc = output.GetDesc()?;
            let origin_x = desc.DesktopCoordinates.left;
            let origin_y = desc.DesktopCoordinates.top;
            let width = (desc.DesktopCoordinates.right - origin_x) as u32;
            let height = (desc.DesktopCoordinates.bottom - origin_y) as u32;
            if width == 0 || height == 0 {
                return Err(CaptureError::InvalidDimensions { width, height });
            }

            let output1: IDXGIOutput1 = output.cast()?;
            match output1.DuplicateOutput(device) {
                Ok(duplication) => {
                    tracing::info!(
                        monitor_index,
                        origin_x,
                        origin_y,
                        width,
                        height,
                        "capture backend: DXGI Desktop Duplication (zero-copy VRAM)"
                    );
                    Ok((CaptureBackend::Dxgi(duplication), width, height))
                }
                Err(err)
                    if err.code() == E_ACCESSDENIED || err.code() == DXGI_ERROR_UNSUPPORTED =>
                {
                    tracing::warn!(
                        error = %err,
                        "DXGI Desktop Duplication unavailable; activating GDI-to-VRAM GPU mirror fallback"
                    );
                    let mirror = GdiDesktopMirror::new(origin_x, origin_y, width, height)?;
                    Ok((CaptureBackend::GdiFallback(mirror), width, height))
                }
                Err(err) => Err(CaptureError::Win32(err)),
            }
        }
    }

    fn create_gpu_frame_texture(
        device: &ID3D11Device,
        width: u32,
        height: u32,
    ) -> Result<ID3D11Texture2D, CaptureError> {
        let desc = D3D11_TEXTURE2D_DESC {
            Width: width,
            Height: height,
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
        let mut tex: Option<ID3D11Texture2D> = None;
        // SAFETY: `desc` describes a valid default GPU texture with SRV bind flag.
        unsafe {
            device.CreateTexture2D(&desc, None, Some(&mut tex))?;
        }
        tex.ok_or(CaptureError::InvalidDimensions { width, height })
    }

    /// Recreates the DXGI output duplicator after `DXGI_ERROR_ACCESS_LOST` or display mode changes.
    pub fn recreate(&mut self) -> Result<(), CaptureError> {
        self.release_held_frame();
        let (backend, width, height) = Self::create_backend(&self.device, self.monitor_index)?;
        if width != self.width || height != self.height {
            self.frame_texture = Self::create_gpu_frame_texture(&self.device, width, height)?;
            self.staging_tex = None;
            self.width = width;
            self.height = height;
        }
        self.backend = backend;
        Ok(())
    }

    /// Explicitly releases any currently held DXGI duplication frame (called before sleeping/pausing
    /// or immediately before `AcquireNextFrame` to minimize the unowned-frame gap).
    pub fn release_held_frame(&mut self) {
        if self.has_acquired_frame {
            if let CaptureBackend::Dxgi(ref dup) = self.backend {
                // SAFETY: Matches the prior successful `AcquireNextFrame` tracked by `has_acquired_frame`.
                unsafe {
                    let _ = dup.ReleaseFrame();
                }
            }
            self.has_acquired_frame = false;
        }
    }

    /// Returns the human-readable name of the active capture backend (`DXGI` or `GDI Fallback`).
    pub fn backend_name(&self) -> &'static str {
        match self.backend {
            CaptureBackend::Dxgi(_) => "DXGI Desktop Duplication",
            CaptureBackend::GdiFallback(_) => "GDI-to-VRAM GPU Mirror",
        }
    }

    /// Returns `true` when backed by a hardware D3D11 GPU rather than software WARP.
    pub fn is_hardware_gpu(&self) -> bool {
        self.is_hardware_gpu
    }

    /// Releases the reusable CPU readback staging texture when idle to reclaim VRAM/RAM.
    pub fn release_staging_buffer(&mut self) {
        self.staging_tex = None;
    }

    /// Returns the underlying D3D11 device shared with [`crate::capture::gpu_flow::GpuFlowEngine`].
    pub fn device(&self) -> &ID3D11Device {
        &self.device
    }

    /// Returns the immediate D3D11 device context used for GPU frame copies and staging readback.
    pub fn context(&self) -> &ID3D11DeviceContext {
        &self.context
    }

    /// Returns the persistent GPU VRAM texture containing the latest acquired desktop frame.
    pub fn frame_texture(&self) -> &ID3D11Texture2D {
        &self.frame_texture
    }

    /// Returns the captured monitor's physical `(width, height)` pixel dimensions.
    pub fn dimensions(&self) -> (u32, u32) {
        (self.width, self.height)
    }

    /// Acquires the latest desktop frame directly into GPU VRAM and extracts DWM Move/Dirty rects.
    /// Returns `Ok(None)` on timeout (no visual desktop change within `timeout_ms`).
    pub fn acquire_frame(
        &mut self,
        timeout_ms: u32,
    ) -> Result<Option<AcquiredFrameMeta>, CaptureError> {
        match &self.backend {
            CaptureBackend::GdiFallback(mirror) => {
                mirror.capture_into_texture(&self.context, &self.frame_texture)?;
                return Ok(Some(AcquiredFrameMeta {
                    width: self.width,
                    height: self.height,
                    dwm_motion: None,
                    dirty_rects: Vec::new(),
                    desktop_updated: true,
                }));
            }
            CaptureBackend::Dxgi(_) => {}
        }

        // MSDN best practice: release the previously held frame immediately BEFORE calling
        // `AcquireNextFrame()` so the unowned-frame gap where DWM may drop/coalesce scroll frames
        // is reduced to sub-microseconds.
        self.release_held_frame();

        let mut frame_info = DXGI_OUTDUPL_FRAME_INFO::default();
        let mut resource = None;

        // SAFETY: Acquires next DXGI desktop duplication frame; released before next acquire or on Drop.
        let hr = {
            let CaptureBackend::Dxgi(ref dup) = self.backend else {
                unreachable!()
            };
            unsafe { dup.AcquireNextFrame(timeout_ms, &mut frame_info, &mut resource) }
        };

        if let Err(err) = hr {
            if err.code() == DXGI_ERROR_WAIT_TIMEOUT {
                return Ok(None);
            }
            if is_recoverable_dxgi_reset(err.code()) {
                return Err(CaptureError::AccessLost);
            }
            return Err(CaptureError::Win32(err));
        }

        self.has_acquired_frame = true;

        let result = (|| -> Result<AcquiredFrameMeta, CaptureError> {
            let desktop_updated = frame_info.LastPresentTime != 0;

            if desktop_updated && let Some(res) = resource {
                let src_tex: ID3D11Texture2D = res.cast()?;
                // SAFETY: Both textures share identical dimensions, `DXGI_FORMAT_B8G8R8A8_UNORM`,
                // and owning D3D11 device. Calling `Flush()` submits the VRAM copy promptly.
                unsafe {
                    self.context.CopyResource(&self.frame_texture, &src_tex);
                    self.context.Flush();
                }
            }

            let dwm_motion = self.extract_move_rects(&frame_info);
            let dirty_rects = self.extract_dirty_rects(&frame_info);

            Ok(AcquiredFrameMeta {
                width: self.width,
                height: self.height,
                dwm_motion,
                dirty_rects,
                desktop_updated,
            })
        })();

        if result.is_err() {
            self.release_held_frame();
        }

        result.map(Some)
    }

    fn extract_move_rects(&mut self, info: &DXGI_OUTDUPL_FRAME_INFO) -> Option<MotionVector> {
        let CaptureBackend::Dxgi(ref dup) = self.backend else {
            return None;
        };
        if info.TotalMetadataBufferSize == 0 {
            return None;
        }
        let item_size = std::mem::size_of::<DXGI_OUTDUPL_MOVE_RECT>();
        let needed = (info.TotalMetadataBufferSize as usize / item_size).max(1);
        if self.move_buf.len() < needed {
            self.move_buf
                .resize(needed, DXGI_OUTDUPL_MOVE_RECT::default());
        }
        let mut buf_size = 0u32;
        let byte_cap = (self.move_buf.len() * item_size) as u32;
        // SAFETY: `self.move_buf` is allocated with `byte_cap` bytes of `DXGI_OUTDUPL_MOVE_RECT`.
        let res =
            unsafe { dup.GetFrameMoveRects(byte_cap, self.move_buf.as_mut_ptr(), &mut buf_size) };
        if res.is_err() || buf_size == 0 {
            return None;
        }

        let count = (buf_size as usize) / item_size;
        let mut best_area = 0i64;
        let mut best_dx = 0i32;
        let mut best_dy = 0i32;

        for m in &self.move_buf[..count] {
            let w = i64::from(m.DestinationRect.right - m.DestinationRect.left).max(0);
            let h = i64::from(m.DestinationRect.bottom - m.DestinationRect.top).max(0);
            let area = w * h;
            let dx = m.DestinationRect.left - m.SourcePoint.x;
            let dy = m.DestinationRect.top - m.SourcePoint.y;
            if area > best_area && (dx != 0 || dy != 0) {
                best_area = area;
                best_dx = dx;
                best_dy = dy;
            }
        }

        // Only trust DWM MoveRect when the moved surface covers a major viewport area (>= 25% of
        // the monitor), so tiny animated widgets or scrollbar thumbs never hijack GPU scroll flow.
        let min_viewport_area = ((i64::from(self.width) * i64::from(self.height)) / 4).max(65_536);
        if best_area >= min_viewport_area {
            Some(MotionVector {
                dx: best_dx as f32,
                dy: best_dy as f32,
                confidence: 1.0,
                source: MotionSource::DwmMoveRect,
            })
        } else {
            None
        }
    }

    fn extract_dirty_rects(&mut self, info: &DXGI_OUTDUPL_FRAME_INFO) -> Vec<RectF> {
        let CaptureBackend::Dxgi(ref dup) = self.backend else {
            return Vec::new();
        };
        if info.TotalMetadataBufferSize == 0 {
            return Vec::new();
        }
        let item_size = std::mem::size_of::<RECT>();
        let needed = (info.TotalMetadataBufferSize as usize / item_size).max(1);
        if self.dirty_buf.len() < needed {
            self.dirty_buf.resize(needed, RECT::default());
        }
        let mut buf_size = 0u32;
        let byte_cap = (self.dirty_buf.len() * item_size) as u32;
        // SAFETY: `self.dirty_buf` is allocated with `byte_cap` bytes of `RECT`.
        let res =
            unsafe { dup.GetFrameDirtyRects(byte_cap, self.dirty_buf.as_mut_ptr(), &mut buf_size) };
        if res.is_err() || buf_size == 0 {
            return Vec::new();
        }

        let count = (buf_size as usize) / item_size;
        self.dirty_buf[..count]
            .iter()
            .filter_map(|r| {
                let w = (r.right - r.left) as f32;
                let h = (r.bottom - r.top) as f32;
                let rf = RectF::new(r.left as f32, r.top as f32, w, h);
                rf.is_valid().then_some(rf)
            })
            .collect()
    }

    /// Copies only the requested `roi` sub-rectangle from VRAM to CPU BGRA8 bytes for OCR.
    pub fn read_roi_bgra(&mut self, roi: RectF) -> Result<(u32, u32, Vec<u8>), CaptureError> {
        let clamped = roi
            .clamp_to_bounds(self.width as f32, self.height as f32)
            .ok_or(CaptureError::InvalidDimensions {
                width: 0,
                height: 0,
            })?;

        let x = clamped.x.floor().max(0.0) as u32;
        let y = clamped.y.floor().max(0.0) as u32;
        let w = (clamped.width.ceil() as u32).clamp(1, self.width.saturating_sub(x));
        let h = (clamped.height.ceil() as u32).clamp(1, self.height.saturating_sub(y));

        // Reuse staging texture if large enough, else allocate exact size.
        let need_alloc = match &self.staging_tex {
            Some((sw, sh, _)) => *sw < w || *sh < h,
            None => true,
        };
        if need_alloc {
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
                Usage: D3D11_USAGE_STAGING,
                BindFlags: 0,
                CPUAccessFlags: D3D11_CPU_ACCESS_READ.0 as u32,
                MiscFlags: 0,
            };
            let mut tex = None;
            // SAFETY: Valid staging texture descriptor for CPU readback.
            unsafe {
                self.device.CreateTexture2D(&desc, None, Some(&mut tex))?;
            }
            let tex = tex.ok_or(CaptureError::InvalidDimensions {
                width: w,
                height: h,
            })?;
            self.staging_tex = Some((w, h, tex));
        }

        let (_, _, staging) = self
            .staging_tex
            .as_ref()
            .expect("staging texture initialized");

        let src_box = D3D11_BOX {
            left: x,
            top: y,
            front: 0,
            right: x + w,
            bottom: y + h,
            back: 1,
        };

        let mut mapped = D3D11_MAPPED_SUBRESOURCE::default();
        let row_bytes = (w as usize) * 4;
        let mut out = vec![0u8; row_bytes * (h as usize)];

        // SAFETY: `src_box` is clamped within `[0..width, 0..height]` and fits inside `staging`.
        unsafe {
            self.context.CopySubresourceRegion(
                staging,
                0,
                0,
                0,
                0,
                &self.frame_texture,
                0,
                Some(&src_box),
            );
            self.context
                .Map(staging, 0, D3D11_MAP_READ, 0, Some(&mut mapped))?;

            let src_ptr = mapped.pData as *const u8;
            let src_pitch = mapped.RowPitch as usize;
            for row in 0..(h as usize) {
                let src_row = std::slice::from_raw_parts(src_ptr.add(row * src_pitch), row_bytes);
                let dst_row = &mut out[row * row_bytes..(row + 1) * row_bytes];
                dst_row.copy_from_slice(src_row);
            }

            self.context.Unmap(staging, 0);
        }

        Ok((w, h, out))
    }

    /// GPU-to-GPU zero-copy ROI extraction into a WinRT `IDirect3DSurface` for `WinRtOcrBackend`.
    /// Eliminates CPU staging `Map`/`Unmap` and intermediate `Vec<u8>` copies on hardware GPUs.
    pub fn copy_roi_to_d3d_surface(
        &mut self,
        roi: RectF,
    ) -> Result<(u32, u32, IDirect3DSurface), CaptureError> {
        let clamped = roi
            .clamp_to_bounds(self.width as f32, self.height as f32)
            .ok_or(CaptureError::InvalidDimensions {
                width: 0,
                height: 0,
            })?;

        let x = clamped.x.floor().max(0.0) as u32;
        let y = clamped.y.floor().max(0.0) as u32;
        let w = (clamped.width.ceil() as u32).clamp(1, self.width.saturating_sub(x));
        let h = (clamped.height.ceil() as u32).clamp(1, self.height.saturating_sub(y));

        // Exact-sized GPU texture avoids exposing uninitialized padding to WinRT OCR
        // and prevents aliasing if the capture thread runs concurrently with OCR.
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
        let mut roi_tex: Option<ID3D11Texture2D> = None;
        // SAFETY: Valid exact-sized BGRA8 GPU texture descriptor and clamped `src_box`.
        unsafe {
            self.device
                .CreateTexture2D(&desc, None, Some(&mut roi_tex))?;
        }
        let roi_tex = roi_tex.ok_or(CaptureError::InvalidDimensions {
            width: w,
            height: h,
        })?;

        let src_box = D3D11_BOX {
            left: x,
            top: y,
            front: 0,
            right: x + w,
            bottom: y + h,
            back: 1,
        };
        // SAFETY: `src_box` is clamped within `[0..self.width, 0..self.height]` and matches `roi_tex`.
        unsafe {
            self.context.CopySubresourceRegion(
                &roi_tex,
                0,
                0,
                0,
                0,
                &self.frame_texture,
                0,
                Some(&src_box),
            );
            self.context.Flush();
        }

        let dxgi_surface: IDXGISurface = roi_tex.cast()?;
        // SAFETY: Wraps a valid `IDXGISurface` in a WinRT `IDirect3DSurface` inspectable object.
        let inspectable = unsafe { CreateDirect3D11SurfaceFromDXGISurface(&dxgi_surface)? };
        let d3d_surface: IDirect3DSurface = inspectable.cast()?;
        Ok((w, h, d3d_surface))
    }
}

impl Drop for DxgiDuplicator {
    fn drop(&mut self) {
        self.release_held_frame();
    }
}

/// Synchronizes cleanly with the next DWM composition VSync boundary (`DwmFlush`) so active
/// scroll motion frames are acquired, correlated, and committed in the exact same VSync cycle
/// across 60-240+ Hz monitors.
#[inline]
pub fn wait_dwm_vsync() {
    // SAFETY: Standard read-only DWM VSync synchronization call; gracefully ignored if unavailable.
    unsafe {
        let _ = DwmFlush();
    }
}

/// Classifies DXGI Desktop Duplication HRESULTs that require clean output/device recreation
/// (display mode switch, UAC secure desktop, GPU driver TDR reset, or RDP session switch).
#[inline]
pub(crate) fn is_recoverable_dxgi_reset(code: windows::core::HRESULT) -> bool {
    code == DXGI_ERROR_ACCESS_LOST
        || code == DXGI_ERROR_DEVICE_REMOVED
        || code == DXGI_ERROR_DEVICE_RESET
        || code == DXGI_ERROR_SESSION_DISCONNECTED
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn classifies_dxgi_driver_reset_and_session_switch_errors() {
        assert!(is_recoverable_dxgi_reset(DXGI_ERROR_ACCESS_LOST));
        assert!(is_recoverable_dxgi_reset(DXGI_ERROR_DEVICE_REMOVED));
        assert!(is_recoverable_dxgi_reset(DXGI_ERROR_DEVICE_RESET));
        assert!(is_recoverable_dxgi_reset(DXGI_ERROR_SESSION_DISCONNECTED));
        assert!(!is_recoverable_dxgi_reset(DXGI_ERROR_WAIT_TIMEOUT));
        assert!(!is_recoverable_dxgi_reset(E_ACCESSDENIED));
    }
}
