use std::mem::size_of;

use windows::Win32::Graphics::Direct3D::Fxc::{D3DCOMPILE_OPTIMIZATION_LEVEL3, D3DCompile};
use windows::Win32::Graphics::Direct3D11::{
    D3D11_BIND_CONSTANT_BUFFER, D3D11_BIND_SHADER_RESOURCE, D3D11_BIND_UNORDERED_ACCESS,
    D3D11_BUFFER_DESC, D3D11_CPU_ACCESS_READ, D3D11_CPU_ACCESS_WRITE, D3D11_MAP_READ,
    D3D11_MAP_WRITE_DISCARD, D3D11_MAPPED_SUBRESOURCE, D3D11_RESOURCE_MISC_BUFFER_STRUCTURED,
    D3D11_TEXTURE2D_DESC, D3D11_USAGE_DEFAULT, D3D11_USAGE_DYNAMIC, D3D11_USAGE_STAGING,
    ID3D11Buffer, ID3D11ComputeShader, ID3D11Device, ID3D11DeviceContext,
    ID3D11ShaderResourceView, ID3D11Texture2D, ID3D11UnorderedAccessView,
};
use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_R8_UNORM, DXGI_SAMPLE_DESC};
use windows::core::PCSTR;

use crate::error::CaptureError;
use crate::types::{MotionSource, MotionVector, RectF, RgbaColor};

const HLSL_SOURCE: &str = include_str!("shaders/motion_and_color.hlsl");
const MAX_COLOR_BOXES: usize = 256;

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
struct FlowParamsCBuffer {
    full_width: u32,
    full_height: u32,
    luma_width: u32,
    luma_height: u32,
    grid_cols: u32,
    grid_rows: u32,
    box_count: u32,
    pad0: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
struct FlowSample {
    dx: f32,
    dy: f32,
    sad: f32,
    variance: f32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
struct ColorBoxInput {
    x: f32,
    y: f32,
    width: f32,
    height: f32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
struct ColorBoxOutput {
    bg_rgba: [f32; 4],
    fg_rgba: [f32; 4],
}

/// D3D11 Compute-Shader optical flow & perimeter color sampler running directly on GPU VRAM.
pub struct GpuFlowEngine {
    device: ID3D11Device,
    context: ID3D11DeviceContext,

    cs_downsample: ID3D11ComputeShader,
    cs_flow: ID3D11ComputeShader,
    cs_colors: ID3D11ComputeShader,

    cbuffer: ID3D11Buffer,

    full_w: u32,
    full_h: u32,
    luma_w: u32,
    luma_h: u32,
    grid_cols: u32,
    grid_rows: u32,

    frame_srv: ID3D11ShaderResourceView,
    _luma_tex: [ID3D11Texture2D; 2],
    luma_srv: [ID3D11ShaderResourceView; 2],
    luma_uav: [ID3D11UnorderedAccessView; 2],
    curr_luma_idx: usize,
    has_prev_frame: bool,

    flow_buf: ID3D11Buffer,
    flow_uav: ID3D11UnorderedAccessView,
    flow_staging: ID3D11Buffer,

    box_in_buf: ID3D11Buffer,
    box_in_srv: ID3D11ShaderResourceView,
    color_out_buf: ID3D11Buffer,
    color_out_uav: ID3D11UnorderedAccessView,
    color_staging: ID3D11Buffer,
}

impl GpuFlowEngine {
    pub fn new(
        device: ID3D11Device,
        context: ID3D11DeviceContext,
        frame_texture: &ID3D11Texture2D,
        full_w: u32,
        full_h: u32,
    ) -> Result<Self, CaptureError> {
        let cs_downsample = compile_cs(&device, "CS_DownsampleLuma\0")?;
        let cs_flow = compile_cs(&device, "CS_BlockMatchFlow\0")?;
        let cs_colors = compile_cs(&device, "CS_SampleBoxColors\0")?;

        let luma_w = (full_w / 4).max(32);
        let luma_h = (full_h / 4).max(32);
        let grid_cols = luma_w.saturating_sub(12) / 16;
        let grid_rows = luma_h.saturating_sub(40) / 16;
        let grid_total = (grid_cols * grid_rows).max(1);

        let cbuffer = create_cbuffer(&device)?;

        let mut frame_srv = None;
        // SAFETY: `frame_texture` was created with `D3D11_BIND_SHADER_RESOURCE`.
        unsafe {
            device.CreateShaderResourceView(frame_texture, None, Some(&mut frame_srv))?;
        }
        let frame_srv = frame_srv.ok_or(CaptureError::InvalidDimensions {
            width: full_w,
            height: full_h,
        })?;

        let (lt0, ls0, lu0) = create_luma_target(&device, luma_w, luma_h)?;
        let (lt1, ls1, lu1) = create_luma_target(&device, luma_w, luma_h)?;

        let (flow_buf, flow_uav, flow_staging) =
            create_structured_rw_and_staging::<FlowSample>(&device, grid_total as usize)?;

        let (box_in_buf, box_in_srv) =
            create_dynamic_structured_input::<ColorBoxInput>(&device, MAX_COLOR_BOXES)?;
        let (color_out_buf, color_out_uav, color_staging) =
            create_structured_rw_and_staging::<ColorBoxOutput>(&device, MAX_COLOR_BOXES)?;

        Ok(Self {
            device,
            context,
            cs_downsample,
            cs_flow,
            cs_colors,
            cbuffer,
            full_w,
            full_h,
            luma_w,
            luma_h,
            grid_cols: grid_cols.max(1),
            grid_rows: grid_rows.max(1),
            frame_srv,
            _luma_tex: [lt0, lt1],
            luma_srv: [ls0, ls1],
            luma_uav: [lu0, lu1],
            curr_luma_idx: 0,
            has_prev_frame: false,
            flow_buf,
            flow_uav,
            flow_staging,
            box_in_buf,
            box_in_srv,
            color_out_buf,
            color_out_uav,
            color_staging,
        })
    }

    pub fn rebind_frame_texture(
        &mut self,
        frame_texture: &ID3D11Texture2D,
        full_w: u32,
        full_h: u32,
    ) -> Result<(), CaptureError> {
        *self = Self::new(
            self.device.clone(),
            self.context.clone(),
            frame_texture,
            full_w,
            full_h,
        )?;
        Ok(())
    }

    /// Computes dominant global scroll/pan motion vector `(dx, dy)` on GPU in < 0.5 ms.
    pub fn compute_motion(&mut self) -> Result<MotionVector, CaptureError> {
        let next_idx = 1 - self.curr_luma_idx;
        self.upload_cbuffer(0)?;

        // SAFETY: All SRVs/UAVs/CBuffers are bound and unbound cleanly around each compute dispatch.
        unsafe {
            let cbs = [Some(self.cbuffer.clone())];
            self.context.CSSetConstantBuffers(0, Some(&cbs));

            // Pass 1: Downsample latest captured BGRA frame -> luma[next_idx].
            self.context.CSSetShader(&self.cs_downsample, None);
            let srvs = [Some(self.frame_srv.clone())];
            let uavs = [Some(self.luma_uav[next_idx].clone())];
            self.context.CSSetShaderResources(0, Some(&srvs));
            self.context.CSSetUnorderedAccessViews(0, 1, Some(uavs.as_ptr()), None);
            self.context
                .Dispatch(self.luma_w.div_ceil(16), self.luma_h.div_ceil(16), 1);

            // Unbind UAV before reading luma[next_idx] as SRV in Pass 2.
            let null_uav: [Option<ID3D11UnorderedAccessView>; 1] = [None];
            self.context
                .CSSetUnorderedAccessViews(0, 1, Some(null_uav.as_ptr()), None);

            if !self.has_prev_frame {
                self.curr_luma_idx = next_idx;
                self.has_prev_frame = true;
                return Ok(MotionVector::ZERO);
            }

            // Pass 2: Block-matching optical flow between prev=luma[curr_luma_idx] and curr=luma[next_idx].
            self.context.CSSetShader(&self.cs_flow, None);
            let flow_srvs = [
                None,
                Some(self.luma_srv[self.curr_luma_idx].clone()),
                Some(self.luma_srv[next_idx].clone()),
            ];
            let flow_uavs = [None, Some(self.flow_uav.clone())];
            self.context.CSSetShaderResources(0, Some(&flow_srvs));
            self.context
                .CSSetUnorderedAccessViews(0, 2, Some(flow_uavs.as_ptr()), None);
            self.context
                .Dispatch(self.grid_cols.div_ceil(8), self.grid_rows.div_ceil(8), 1);

            let null_uavs: [Option<ID3D11UnorderedAccessView>; 2] = [None, None];
            let null_srvs: [Option<ID3D11ShaderResourceView>; 3] = [None, None, None];
            self.context
                .CSSetUnorderedAccessViews(0, 2, Some(null_uavs.as_ptr()), None);
            self.context.CSSetShaderResources(0, Some(&null_srvs));

            // Copy compact structured buffer (~grid_cols * grid_rows * 16 bytes, ~6 KB) to staging.
            self.context.CopyResource(&self.flow_staging, &self.flow_buf);
        }

        self.curr_luma_idx = next_idx;

        let count = (self.grid_cols * self.grid_rows) as usize;
        let samples = self.read_flow_samples(count)?;
        Ok(aggregate_dominant_motion(&samples))
    }

    /// Samples perimeter background and max-contrast interior foreground colors for up to 256 boxes.
    pub fn sample_box_colors(
        &self,
        rects: &[RectF],
    ) -> Result<Vec<(RgbaColor, RgbaColor)>, CaptureError> {
        let count = rects.len().min(MAX_COLOR_BOXES);
        if count == 0 {
            return Ok(Vec::new());
        }

        self.upload_cbuffer(count as u32)?;

        // SAFETY: Dynamic structured buffer is mapped with WRITE_DISCARD for exactly `count` items.
        unsafe {
            let mut mapped = D3D11_MAPPED_SUBRESOURCE::default();
            self.context.Map(
                &self.box_in_buf,
                0,
                D3D11_MAP_WRITE_DISCARD,
                0,
                Some(&mut mapped),
            )?;
            let dst = std::slice::from_raw_parts_mut(mapped.pData as *mut ColorBoxInput, count);
            for (slot, r) in dst.iter_mut().zip(rects.iter().take(count)) {
                *slot = ColorBoxInput {
                    x: r.x,
                    y: r.y,
                    width: r.width,
                    height: r.height,
                };
            }
            self.context.Unmap(&self.box_in_buf, 0);

            let cbs = [Some(self.cbuffer.clone())];
            self.context.CSSetConstantBuffers(0, Some(&cbs));
            self.context.CSSetShader(&self.cs_colors, None);

            let srvs = [
                Some(self.frame_srv.clone()),
                None,
                None,
                Some(self.box_in_srv.clone()),
            ];
            let uavs = [None, None, Some(self.color_out_uav.clone())];
            self.context.CSSetShaderResources(0, Some(&srvs));
            self.context
                .CSSetUnorderedAccessViews(0, 3, Some(uavs.as_ptr()), None);
            self.context.Dispatch((count as u32).div_ceil(64), 1, 1);

            let null_uavs: [Option<ID3D11UnorderedAccessView>; 3] = [None, None, None];
            let null_srvs: [Option<ID3D11ShaderResourceView>; 4] = [None, None, None, None];
            self.context
                .CSSetUnorderedAccessViews(0, 3, Some(null_uavs.as_ptr()), None);
            self.context.CSSetShaderResources(0, Some(&null_srvs));

            self.context
                .CopyResource(&self.color_staging, &self.color_out_buf);

            let mut read_map = D3D11_MAPPED_SUBRESOURCE::default();
            self.context
                .Map(&self.color_staging, 0, D3D11_MAP_READ, 0, Some(&mut read_map))?;
            let out_slice =
                std::slice::from_raw_parts(read_map.pData as *const ColorBoxOutput, count);
            let mut results = Vec::with_capacity(count);
            for item in out_slice {
                results.push((
                    RgbaColor::new(item.bg_rgba[0], item.bg_rgba[1], item.bg_rgba[2], 1.0),
                    RgbaColor::new(item.fg_rgba[0], item.fg_rgba[1], item.fg_rgba[2], 1.0),
                ));
            }
            self.context.Unmap(&self.color_staging, 0);
            Ok(results)
        }
    }

    fn upload_cbuffer(&self, box_count: u32) -> Result<(), CaptureError> {
        let params = FlowParamsCBuffer {
            full_width: self.full_w,
            full_height: self.full_h,
            luma_width: self.luma_w,
            luma_height: self.luma_h,
            grid_cols: self.grid_cols,
            grid_rows: self.grid_rows,
            box_count,
            pad0: 0,
        };
        // SAFETY: Dynamic constant buffer mapped with WRITE_DISCARD for single `FlowParamsCBuffer`.
        unsafe {
            let mut mapped = D3D11_MAPPED_SUBRESOURCE::default();
            self.context.Map(
                &self.cbuffer,
                0,
                D3D11_MAP_WRITE_DISCARD,
                0,
                Some(&mut mapped),
            )?;
            std::ptr::write(mapped.pData as *mut FlowParamsCBuffer, params);
            self.context.Unmap(&self.cbuffer, 0);
        }
        Ok(())
    }

    fn read_flow_samples(&self, count: usize) -> Result<Vec<FlowSample>, CaptureError> {
        // SAFETY: `self.flow_staging` was allocated for `count` elements of `FlowSample`.
        unsafe {
            let mut mapped = D3D11_MAPPED_SUBRESOURCE::default();
            self.context
                .Map(&self.flow_staging, 0, D3D11_MAP_READ, 0, Some(&mut mapped))?;
            let slice = std::slice::from_raw_parts(mapped.pData as *const FlowSample, count);
            let out = slice.to_vec();
            self.context.Unmap(&self.flow_staging, 0);
            Ok(out)
        }
    }
}

/// Robust consensus estimator over GPU block-matching samples:
/// filters flat blocks and high-SAD mismatches, then extracts the modal non-zero scroll vector
/// if a coherent scroll cluster (>= 20% of textured blocks) agrees.
fn aggregate_dominant_motion(samples: &[FlowSample]) -> MotionVector {
    let mut textured = 0usize;
    let mut moving: Vec<(f32, f32)> = Vec::new();

    for s in samples {
        if s.variance < 0.0008 || s.sad > 0.14 {
            continue;
        }
        textured += 1;
        if s.dx.abs() >= 1.0 || s.dy.abs() >= 1.0 {
            moving.push((s.dx, s.dy));
        }
    }

    if textured < 4 || moving.len() * 5 < textured {
        return MotionVector::ZERO;
    }

    // Compute median of moving vectors (robust against static taskbar / sidebar outliers).
    let mut dxs: Vec<f32> = moving.iter().map(|v| v.0).collect();
    let mut dys: Vec<f32> = moving.iter().map(|v| v.1).collect();
    dxs.sort_by(f32::total_cmp);
    dys.sort_by(f32::total_cmp);
    let med_dx = dxs[dxs.len() / 2];
    let med_dy = dys[dys.len() / 2];

    // Verify inlier consensus within +-4px around median.
    let inliers = moving
        .iter()
        .filter(|&&(x, y)| (x - med_dx).abs() <= 4.0 && (y - med_dy).abs() <= 4.0)
        .count();
    let confidence = (inliers as f32) / (moving.len() as f32);

    if confidence >= 0.45 && (med_dx.abs() >= 1.0 || med_dy.abs() >= 1.0) {
        MotionVector {
            dx: med_dx,
            dy: med_dy,
            confidence,
            source: MotionSource::GpuOpticalFlow,
        }
    } else {
        MotionVector::ZERO
    }
}

fn compile_cs(
    device: &ID3D11Device,
    entry_nul: &'static str,
) -> Result<ID3D11ComputeShader, CaptureError> {
    let mut code = None;
    let mut errors = None;

    // SAFETY: `HLSL_SOURCE` is valid UTF-8 ASCII HLSL, `entry_nul` is NUL-terminated.
    let hr = unsafe {
        D3DCompile(
            HLSL_SOURCE.as_ptr() as *const _,
            HLSL_SOURCE.len(),
            PCSTR::null(),
            None,
            None,
            PCSTR::from_raw(entry_nul.as_ptr()),
            PCSTR::from_raw(c"cs_5_0".as_ptr().cast()),
            D3DCOMPILE_OPTIMIZATION_LEVEL3,
            0,
            &mut code,
            Some(&mut errors),
        )
    };

    if hr.is_err() {
        let msg = errors
            .map(|blob| {
                // SAFETY: `ID3DBlob` returns a valid pointer and size for compiler error text.
                unsafe {
                    let bytes = std::slice::from_raw_parts(
                        blob.GetBufferPointer() as *const u8,
                        blob.GetBufferSize(),
                    );
                    String::from_utf8_lossy(bytes).trim().to_string()
                }
            })
            .unwrap_or_else(|| "unknown D3DCompile error".to_string());
        return Err(CaptureError::ShaderCompile {
            entry: entry_nul.trim_end_matches('\0'),
            message: msg,
        });
    }

    let blob = code.ok_or(CaptureError::ShaderCompile {
        entry: entry_nul.trim_end_matches('\0'),
        message: "empty shader bytecode".to_string(),
    })?;

    let mut shader = None;
    // SAFETY: `blob` contains validated cs_5_0 bytecode from `D3DCompile`.
    unsafe {
        let bytecode = std::slice::from_raw_parts(
            blob.GetBufferPointer() as *const u8,
            blob.GetBufferSize(),
        );
        device.CreateComputeShader(bytecode, None, Some(&mut shader))?;
    }

    shader.ok_or(CaptureError::ShaderCompile {
        entry: entry_nul.trim_end_matches('\0'),
        message: "CreateComputeShader returned null".to_string(),
    })
}

fn create_cbuffer(device: &ID3D11Device) -> Result<ID3D11Buffer, CaptureError> {
    let desc = D3D11_BUFFER_DESC {
        ByteWidth: size_of::<FlowParamsCBuffer>() as u32,
        Usage: D3D11_USAGE_DYNAMIC,
        BindFlags: D3D11_BIND_CONSTANT_BUFFER.0 as u32,
        CPUAccessFlags: D3D11_CPU_ACCESS_WRITE.0 as u32,
        MiscFlags: 0,
        StructureByteStride: 0,
    };
    let mut buf = None;
    // SAFETY: `FlowParamsCBuffer` size is 32 bytes (16-byte aligned).
    unsafe {
        device.CreateBuffer(&desc, None, Some(&mut buf))?;
    }
    buf.ok_or(CaptureError::InvalidDimensions {
        width: 0,
        height: 0,
    })
}

fn create_luma_target(
    device: &ID3D11Device,
    w: u32,
    h: u32,
) -> Result<(ID3D11Texture2D, ID3D11ShaderResourceView, ID3D11UnorderedAccessView), CaptureError> {
    let desc = D3D11_TEXTURE2D_DESC {
        Width: w,
        Height: h,
        MipLevels: 1,
        ArraySize: 1,
        Format: DXGI_FORMAT_R8_UNORM,
        SampleDesc: DXGI_SAMPLE_DESC {
            Count: 1,
            Quality: 0,
        },
        Usage: D3D11_USAGE_DEFAULT,
        BindFlags: (D3D11_BIND_SHADER_RESOURCE.0 | D3D11_BIND_UNORDERED_ACCESS.0) as u32,
        CPUAccessFlags: 0,
        MiscFlags: 0,
    };
    let mut tex = None;
    let mut srv = None;
    let mut uav = None;
    // SAFETY: Standard R8_UNORM SRV+UAV GPU texture creation.
    unsafe {
        device.CreateTexture2D(&desc, None, Some(&mut tex))?;
        let tex = tex.ok_or(CaptureError::InvalidDimensions { width: w, height: h })?;
        device.CreateShaderResourceView(&tex, None, Some(&mut srv))?;
        device.CreateUnorderedAccessView(&tex, None, Some(&mut uav))?;
        Ok((
            tex,
            srv.ok_or(CaptureError::InvalidDimensions { width: w, height: h })?,
            uav.ok_or(CaptureError::InvalidDimensions { width: w, height: h })?,
        ))
    }
}

fn create_structured_rw_and_staging<T>(
    device: &ID3D11Device,
    count: usize,
) -> Result<(ID3D11Buffer, ID3D11UnorderedAccessView, ID3D11Buffer), CaptureError> {
    let stride = size_of::<T>() as u32;
    let byte_width = stride * (count as u32);

    let gpu_desc = D3D11_BUFFER_DESC {
        ByteWidth: byte_width,
        Usage: D3D11_USAGE_DEFAULT,
        BindFlags: D3D11_BIND_UNORDERED_ACCESS.0 as u32,
        CPUAccessFlags: 0,
        MiscFlags: D3D11_RESOURCE_MISC_BUFFER_STRUCTURED.0 as u32,
        StructureByteStride: stride,
    };
    let staging_desc = D3D11_BUFFER_DESC {
        ByteWidth: byte_width,
        Usage: D3D11_USAGE_STAGING,
        BindFlags: 0,
        CPUAccessFlags: D3D11_CPU_ACCESS_READ.0 as u32,
        MiscFlags: 0,
        StructureByteStride: 0,
    };

    let mut gpu_buf = None;
    let mut uav = None;
    let mut staging_buf = None;
    // SAFETY: Creates matching GPU structured UAV buffer and CPU-readable staging mirror.
    unsafe {
        device.CreateBuffer(&gpu_desc, None, Some(&mut gpu_buf))?;
        let gpu_buf = gpu_buf.ok_or(CaptureError::InvalidDimensions {
            width: count as u32,
            height: 1,
        })?;
        device.CreateUnorderedAccessView(&gpu_buf, None, Some(&mut uav))?;
        device.CreateBuffer(&staging_desc, None, Some(&mut staging_buf))?;
        Ok((
            gpu_buf,
            uav.ok_or(CaptureError::InvalidDimensions {
                width: count as u32,
                height: 1,
            })?,
            staging_buf.ok_or(CaptureError::InvalidDimensions {
                width: count as u32,
                height: 1,
            })?,
        ))
    }
}

fn create_dynamic_structured_input<T>(
    device: &ID3D11Device,
    count: usize,
) -> Result<(ID3D11Buffer, ID3D11ShaderResourceView), CaptureError> {
    let stride = size_of::<T>() as u32;
    let desc = D3D11_BUFFER_DESC {
        ByteWidth: stride * (count as u32),
        Usage: D3D11_USAGE_DYNAMIC,
        BindFlags: D3D11_BIND_SHADER_RESOURCE.0 as u32,
        CPUAccessFlags: D3D11_CPU_ACCESS_WRITE.0 as u32,
        MiscFlags: D3D11_RESOURCE_MISC_BUFFER_STRUCTURED.0 as u32,
        StructureByteStride: stride,
    };
    let mut buf = None;
    let mut srv = None;
    // SAFETY: Creates dynamic CPU-writable structured buffer + SRV.
    unsafe {
        device.CreateBuffer(&desc, None, Some(&mut buf))?;
        let buf = buf.ok_or(CaptureError::InvalidDimensions {
            width: count as u32,
            height: 1,
        })?;
        device.CreateShaderResourceView(&buf, None, Some(&mut srv))?;
        Ok((
            buf,
            srv.ok_or(CaptureError::InvalidDimensions {
                width: count as u32,
                height: 1,
            })?,
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn consensus_detects_vertical_scroll_ignoring_static_sidebar() {
        let mut samples = Vec::new();
        // 10 static sidebar blocks
        for _ in 0..10 {
            samples.push(FlowSample {
                dx: 0.0,
                dy: 0.0,
                sad: 0.01,
                variance: 0.02,
            });
        }
        // 20 scrolling content blocks moving up by -32px
        for _ in 0..20 {
            samples.push(FlowSample {
                dx: 0.0,
                dy: -32.0,
                sad: 0.02,
                variance: 0.04,
            });
        }
        // 30 flat background blocks (ignored)
        for _ in 0..30 {
            samples.push(FlowSample {
                dx: 0.0,
                dy: 0.0,
                sad: 0.0,
                variance: 0.0001,
            });
        }

        let mv = aggregate_dominant_motion(&samples);
        assert_eq!(mv.source, MotionSource::GpuOpticalFlow);
        assert!((mv.dy - (-32.0)).abs() < 1e-3);
        assert!(mv.confidence > 0.9);
    }
}
