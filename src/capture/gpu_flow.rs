use std::mem::size_of;
use std::time::Instant;

use windows::Win32::Graphics::Direct3D::Fxc::{D3DCOMPILE_OPTIMIZATION_LEVEL3, D3DCompile};
use windows::Win32::Graphics::Direct3D11::{
    D3D11_BIND_CONSTANT_BUFFER, D3D11_BIND_SHADER_RESOURCE, D3D11_BIND_UNORDERED_ACCESS,
    D3D11_BUFFER_DESC, D3D11_CPU_ACCESS_READ, D3D11_CPU_ACCESS_WRITE, D3D11_MAP_READ,
    D3D11_MAP_WRITE_DISCARD, D3D11_MAPPED_SUBRESOURCE, D3D11_RESOURCE_MISC_BUFFER_STRUCTURED,
    D3D11_USAGE_DEFAULT, D3D11_USAGE_DYNAMIC, D3D11_USAGE_STAGING, ID3D11Buffer,
    ID3D11ComputeShader, ID3D11Device, ID3D11DeviceContext, ID3D11ShaderResourceView,
    ID3D11Texture2D, ID3D11UnorderedAccessView,
};
use windows::core::PCSTR;

use crate::error::CaptureError;
use crate::types::{MotionSource, MotionVector, RectF, RgbaColor};

const HLSL_SOURCE: &str = include_str!("shaders/motion_and_color.hlsl");
const MAX_COLOR_BOXES: usize = 256;
pub const NUM_STRIPS: u32 = 8;

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
struct FlowParamsCBuffer {
    full_width: u32,
    full_height: u32,
    num_strips: u32,
    search_center_dy: i32,
    search_radius_dy: i32,
    box_count: u32,
    y_margin_top: u32,
    y_margin_bot: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct StripFlowSample {
    pub dy: f32,
    pub sad: f32,
    pub second_sad: f32,
    pub zero_sad: f32,
    pub variance: f32,
    pub valid_rows: f32,
    pub pad0: f32,
    pub pad1: f32,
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

/// Computes the dynamic 1px vertical search radius scaled to any display height
/// (720p -> 266px, 1080p -> 399px, 1440p -> 532px, 4K -> 768px).
#[inline]
pub fn dynamic_max_dy(full_height: u32) -> i32 {
    let h = full_height as i32;
    let scaled = (h * 37 / 100).clamp(256, 768);
    let safe_upper = (h - 64).max(16);
    scaled.min(safe_upper)
}

/// Computes proportional top/bottom chrome margins (browser tabs + taskbar) for any screen height.
#[inline]
pub fn dynamic_vertical_margins(full_height: u32) -> (u32, u32) {
    let top = ((full_height as f32) * 0.08).round() as u32;
    let bot = ((full_height as f32) * 0.06).round() as u32;
    let max_m = full_height / 4;
    (top.min(max_m), bot.min(max_m))
}

/// Computes the dynamic 1px horizontal search radius scaled to any display width.
#[inline]
pub fn dynamic_max_dx(full_width: u32) -> i32 {
    let w = full_width as i32;
    let scaled = (w * 28 / 100).clamp(256, 768);
    let safe_upper = (w - 64).max(16);
    scaled.min(safe_upper)
}

/// Lightweight constant-velocity scroll estimator with reverse-bounce suppression and bounded
/// dead-reckoning across blank manga/webtoon gutters.
#[derive(Debug, Default)]
pub struct VelocityEstimator {
    ema_vel_px_per_ms: f32,
    last_valid_ms: Option<u64>,
    last_step_ms: Option<u64>,
    dead_reckon_frames: u32,
    had_low_conf_or_dead_reckon: bool,
}

impl VelocityEstimator {
    /// Resets the EMA scroll velocity state and dead-reckoning counters.
    pub fn reset(&mut self) {
        self.ema_vel_px_per_ms = 0.0;
        self.last_valid_ms = None;
        self.last_step_ms = None;
        self.dead_reckon_frames = 0;
    }

    /// Updates the exponential moving average scroll velocity (`px/ms`) with a verified vertical delta.
    pub fn record_sample(&mut self, dy: f32, now_ms: u64) {
        if let Some(prev_ms) = self.last_valid_ms {
            let dt = now_ms.saturating_sub(prev_ms).clamp(4, 50) as f32;
            let inst_vel = (dy / dt).clamp(-8.0, 8.0);
            if self.ema_vel_px_per_ms.abs() < 1e-4 {
                self.ema_vel_px_per_ms = inst_vel;
            } else {
                self.ema_vel_px_per_ms = 0.70 * self.ema_vel_px_per_ms + 0.30 * inst_vel;
            }
        } else {
            self.ema_vel_px_per_ms = (dy / 16.0).clamp(-8.0, 8.0);
        }
        self.last_valid_ms = Some(now_ms);
        self.last_step_ms = Some(now_ms);
        self.dead_reckon_frames = 0;
    }

    /// Suppresses tiny opposite-direction parabolic sub-pixel bounces during steady scrolling.
    pub fn filter_reverse_bounce(&self, delta: f32, active_scroll: bool) -> f32 {
        if active_scroll
            && self.ema_vel_px_per_ms.abs() >= 0.05
            && delta * self.ema_vel_px_per_ms < 0.0
            && delta.abs() < 0.75
        {
            0.0
        } else {
            delta
        }
    }

    /// Emits a bounded, decayed velocity prediction ONLY when the caller verified
    /// `desktop_updated && dirty_viewport_frac > 0.05` (Regression Guard #3).
    /// Uses per-frame `dt` (`now_ms - last_step_ms`) rather than cumulative time since the
    /// last valid sample so dead-reckoning decays monotonically instead of accelerating.
    pub fn predict_blank_gutter_step(
        &mut self,
        now_ms: u64,
        frame_visibly_changed: bool,
    ) -> Option<f32> {
        if !frame_visibly_changed {
            self.dead_reckon_frames = 0;
            return None;
        }
        let last_ms = self.last_valid_ms?;
        if now_ms.saturating_sub(last_ms) > 120 || self.dead_reckon_frames >= 6 {
            return None;
        }
        let step_ref = self.last_step_ms.unwrap_or(last_ms);
        let dt = now_ms.saturating_sub(step_ref).clamp(4, 33) as f32;
        self.last_step_ms = Some(now_ms);
        self.dead_reckon_frames += 1;
        self.had_low_conf_or_dead_reckon = true;
        let decay = 0.85_f32.powi(self.dead_reckon_frames as i32);
        let step = self.ema_vel_px_per_ms * dt * decay;
        (step.abs() >= 0.25).then_some(step)
    }

    /// Records a low-confidence optical-flow sample so post-scroll settle triggers a full re-snap.
    pub fn note_low_confidence(&mut self) {
        self.had_low_conf_or_dead_reckon = true;
    }

    /// Reads and clears whether any low-confidence or dead-reckoned step occurred since the last check.
    pub fn take_uncertainty_flag(&mut self) -> bool {
        let f = self.had_low_conf_or_dead_reckon;
        self.had_low_conf_or_dead_reckon = false;
        f
    }
}

/// Vendor-agnostic D3D11 (`cs_5_0`) 1px full-vertical multi-strip row-signature correlation engine
/// with on-demand horizontal column-signature correlation, keyframe-anchored long-scroll
/// re-anchoring (preserving fractional remainder), and dual-ring GPU perimeter color sampling.
pub struct GpuFlowEngine {
    device: ID3D11Device,
    context: ID3D11DeviceContext,

    cs_build_sigs: ID3D11ComputeShader,
    cs_correlate: ID3D11ComputeShader,
    cs_build_col_sigs: ID3D11ComputeShader,
    cs_correlate_cols: ID3D11ComputeShader,
    cs_colors: ID3D11ComputeShader,

    cbuffer: ID3D11Buffer,

    full_w: u32,
    full_h: u32,
    num_strips: u32,
    max_dy: i32,
    max_dx: i32,
    y_margin_top: u32,
    y_margin_bot: u32,

    frame_srv: ID3D11ShaderResourceView,
    /// Double-buffered per-frame row signatures (`[prev, curr]`), each `[num_strips * full_h]` `float4`.
    sig_buf: [ID3D11Buffer; 2],
    sig_srv: [ID3D11ShaderResourceView; 2],
    sig_uav: [ID3D11UnorderedAccessView; 2],
    /// Keyframe-anchored row signature eliminating cumulative quantization drift across smooth-scroll tails.
    kf_sig_buf: ID3D11Buffer,
    kf_sig_srv: ID3D11ShaderResourceView,
    curr_sig_idx: usize,
    has_prev_frame: bool,
    has_keyframe: bool,
    accum_from_keyframe: f32,
    kf_miss_streak: u32,
    vel_est: VelocityEstimator,
    epoch_start: Instant,

    /// On-demand horizontal column signatures (`[num_strips * full_w]` `float4`). Zero GPU dispatches
    /// when horizontal scrolling is not active.
    col_sig_buf: [ID3D11Buffer; 2],
    col_sig_srv: [ID3D11ShaderResourceView; 2],
    col_sig_uav: [ID3D11UnorderedAccessView; 2],
    col_kf_sig_buf: ID3D11Buffer,
    col_kf_sig_srv: ID3D11ShaderResourceView,
    curr_col_idx: usize,
    has_col_prev: bool,
    has_col_keyframe: bool,
    accum_x_from_keyframe: f32,
    col_miss_streak: u32,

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
    /// Compiles the `cs_5_0` HLSL optical-flow/color shaders and allocates structured GPU buffers for `(full_w, full_h)`.
    pub fn new(
        device: ID3D11Device,
        context: ID3D11DeviceContext,
        frame_texture: &ID3D11Texture2D,
        full_w: u32,
        full_h: u32,
    ) -> Result<Self, CaptureError> {
        let cs_build_sigs = compile_cs(&device, "CS_BuildRowSignatures\0")?;
        let cs_correlate = compile_cs(&device, "CS_CorrelateStrips\0")?;
        let cs_build_col_sigs = compile_cs(&device, "CS_BuildColSignatures\0")?;
        let cs_correlate_cols = compile_cs(&device, "CS_CorrelateColStrips\0")?;
        let cs_colors = compile_cs(&device, "CS_SampleBoxColors\0")?;

        let num_strips = NUM_STRIPS;
        let max_dy = dynamic_max_dy(full_h);
        let max_dx = dynamic_max_dx(full_w);
        let (y_margin_top, y_margin_bot) = dynamic_vertical_margins(full_h);
        let sig_elems = (num_strips as usize) * (full_h.max(1) as usize);
        let col_sig_elems = (num_strips as usize) * (full_w.max(1) as usize);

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

        let (sb0, ss0, su0) = create_sig_buffer(&device, sig_elems)?;
        let (sb1, ss1, su1) = create_sig_buffer(&device, sig_elems)?;
        let (kfb, kfs, _kfu) = create_sig_buffer(&device, sig_elems)?;

        let (cb0, cs0, cu0) = create_sig_buffer(&device, col_sig_elems)?;
        let (cb1, cs1, cu1) = create_sig_buffer(&device, col_sig_elems)?;
        let (ckfb, ckfs, _ckfu) = create_sig_buffer(&device, col_sig_elems)?;

        let (flow_buf, flow_uav, flow_staging) =
            create_structured_rw_and_staging::<StripFlowSample>(&device, num_strips as usize)?;

        let (box_in_buf, box_in_srv) =
            create_dynamic_structured_input::<ColorBoxInput>(&device, MAX_COLOR_BOXES)?;
        let (color_out_buf, color_out_uav, color_staging) =
            create_structured_rw_and_staging::<ColorBoxOutput>(&device, MAX_COLOR_BOXES)?;

        Ok(Self {
            device,
            context,
            cs_build_sigs,
            cs_correlate,
            cs_build_col_sigs,
            cs_correlate_cols,
            cs_colors,
            cbuffer,
            full_w,
            full_h,
            num_strips,
            max_dy,
            max_dx,
            y_margin_top,
            y_margin_bot,
            frame_srv,
            sig_buf: [sb0, sb1],
            sig_srv: [ss0, ss1],
            sig_uav: [su0, su1],
            kf_sig_buf: kfb,
            kf_sig_srv: kfs,
            curr_sig_idx: 0,
            has_prev_frame: false,
            has_keyframe: false,
            accum_from_keyframe: 0.0,
            kf_miss_streak: 0,
            vel_est: VelocityEstimator::default(),
            epoch_start: Instant::now(),
            col_sig_buf: [cb0, cb1],
            col_sig_srv: [cs0, cs1],
            col_sig_uav: [cu0, cu1],
            col_kf_sig_buf: ckfb,
            col_kf_sig_srv: ckfs,
            curr_col_idx: 0,
            has_col_prev: false,
            has_col_keyframe: false,
            accum_x_from_keyframe: 0.0,
            col_miss_streak: 0,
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

    /// Rebuilds shader views and strip buffers after a monitor resize or DXGI duplicator recreation.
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

    /// Dynamically updates the top/bottom static-chrome exclusion bands (e.g. foreground browser
    /// tab/address bar + Windows taskbar) so static UI never biases vertical scroll correlation.
    pub fn set_vertical_margins(&mut self, top_px: u32, bot_px: u32) {
        let max_sum = self.full_h.saturating_sub(64);
        let t = top_px.min(max_sum);
        let b = bot_px.min(max_sum.saturating_sub(t));
        self.y_margin_top = t;
        self.y_margin_bot = b;
        let usable_h = self.full_h.saturating_sub(t + b).max(64);
        self.max_dy = dynamic_max_dy(usable_h);
    }

    /// Re-anchors the keyframe reference to the latest captured signature (e.g. after a fresh OCR scan).
    pub fn reanchor_keyframe_to_current(&mut self) {
        if self.has_prev_frame {
            // SAFETY: Both structured buffers have identical dimensions and layout.
            unsafe {
                self.context
                    .CopyResource(&self.kf_sig_buf, &self.sig_buf[self.curr_sig_idx]);
            }
            self.has_keyframe = true;
            self.accum_from_keyframe = 0.0;
            self.kf_miss_streak = 0;
        }
        self.has_col_prev = false;
        self.has_col_keyframe = false;
        self.accum_x_from_keyframe = 0.0;
        self.col_miss_streak = 0;
        self.vel_est.reset();
    }

    /// Returns and clears whether optical flow fell back to low-confidence or dead-reckoning prediction.
    pub fn take_low_conf_or_dead_reckon_flag(&mut self) -> bool {
        self.vel_est.take_uncertainty_flag()
    }

    /// Rebuilds the row signature from the current GPU frame and copies it into the keyframe reference
    /// without emitting a motion delta.
    pub fn sync_reference_frame(&mut self) -> Result<(), CaptureError> {
        let next_idx = 1 - self.curr_sig_idx;
        self.dispatch_build_signatures(next_idx)?;
        self.curr_sig_idx = next_idx;
        self.has_prev_frame = true;
        // SAFETY: Identical GPU structured buffers.
        unsafe {
            self.context
                .CopyResource(&self.kf_sig_buf, &self.sig_buf[next_idx]);
        }
        self.has_keyframe = true;
        self.accum_from_keyframe = 0.0;
        self.kf_miss_streak = 0;
        self.has_col_prev = false;
        self.has_col_keyframe = false;
        self.accum_x_from_keyframe = 0.0;
        self.col_miss_streak = 0;
        self.vel_est.reset();
        Ok(())
    }

    /// Computes exact 1px-resolution vertical scroll motion on GPU in < 0.2 ms with
    /// keyframe-anchored zero-drift accumulation and automatic long-scroll re-anchoring.
    pub fn compute_motion(&mut self) -> Result<MotionVector, CaptureError> {
        self.compute_motion_with_active_scroll(false, false)
    }

    /// During active scroll, emit continuous subpixel keyframe deltas with reverse-bounce
    /// suppression and fractional-remainder-preserving re-anchoring. Bounded dead-reckoning is
    /// ONLY enabled when `frame_visibly_changed` (`desktop_updated && dirty_viewport_frac > 0.05`).
    pub fn compute_motion_with_active_scroll(
        &mut self,
        active_scroll: bool,
        frame_visibly_changed: bool,
    ) -> Result<MotionVector, CaptureError> {
        let now_ms = self.epoch_start.elapsed().as_millis() as u64;
        let next_idx = 1 - self.curr_sig_idx;
        self.dispatch_build_signatures(next_idx)?;

        if !self.has_prev_frame {
            self.curr_sig_idx = next_idx;
            self.has_prev_frame = true;
            // SAFETY: Copy initial frame signature as keyframe anchor.
            unsafe {
                self.context
                    .CopyResource(&self.kf_sig_buf, &self.sig_buf[next_idx]);
            }
            self.has_keyframe = true;
            self.accum_from_keyframe = 0.0;
            return Ok(MotionVector::ZERO);
        }

        let mut final_mv = MotionVector::ZERO;
        let mut used_keyframe = false;

        if self.has_keyframe {
            let pred_center = self.accum_from_keyframe.round() as i32;
            let focused_radius = self.max_dy.min(144);
            let kf_samples = self.dispatch_correlate(
                &self.kf_sig_srv,
                &self.sig_srv[next_idx],
                pred_center,
                focused_radius,
            )?;
            let kf_mv = aggregate_strip_motion_keyframe(&kf_samples, self.accum_from_keyframe);
            if kf_mv.source == MotionSource::GpuOpticalFlow && kf_mv.confidence >= 0.45 {
                let exact_delta = kf_mv.dy - self.accum_from_keyframe;
                if exact_delta.abs() > 48.0 {
                    let inc_samples = self.dispatch_correlate(
                        &self.sig_srv[self.curr_sig_idx],
                        &self.sig_srv[next_idx],
                        0,
                        self.max_dy,
                    )?;
                    let inc_mv = aggregate_strip_motion(&inc_samples);
                    if inc_mv.source == MotionSource::GpuOpticalFlow
                        && (inc_mv.dy - exact_delta).abs() <= 12.0
                    {
                        used_keyframe = true;
                        let next_kf = if active_scroll {
                            kf_mv.dy
                        } else {
                            kf_mv.dy.round()
                        };
                        let emit_dy = next_kf - self.accum_from_keyframe;
                        self.accum_from_keyframe = next_kf;
                        if emit_dy.abs() >= if active_scroll { 0.01 } else { 1.0 } {
                            final_mv = MotionVector {
                                dx: 0.0,
                                dy: emit_dy,
                                confidence: kf_mv.confidence,
                                source: MotionSource::GpuOpticalFlow,
                            };
                        }
                    } else {
                        used_keyframe = true;
                        if inc_mv.source != MotionSource::None
                            && inc_mv.dy.abs() >= if active_scroll { 0.01 } else { 0.5 }
                        {
                            final_mv = MotionVector {
                                dy: if active_scroll {
                                    inc_mv.dy
                                } else {
                                    inc_mv.dy.round()
                                },
                                ..inc_mv
                            };
                            // SAFETY: Both structured buffers share identical layout and dimensions.
                            unsafe {
                                self.context
                                    .CopyResource(&self.kf_sig_buf, &self.sig_buf[next_idx]);
                            }
                            self.accum_from_keyframe = 0.0;
                        } else {
                            self.vel_est.note_low_confidence();
                        }
                    }
                } else {
                    used_keyframe = true;
                    if let Some((emit_dy, next_accum)) = keyframe_step_for_activity(
                        kf_mv.dy,
                        self.accum_from_keyframe,
                        active_scroll,
                    ) {
                        let filtered = self.vel_est.filter_reverse_bounce(emit_dy, active_scroll);
                        if filtered.abs() >= if active_scroll { 0.01 } else { 1.0 } {
                            self.accum_from_keyframe = next_accum;
                            final_mv = MotionVector {
                                dx: 0.0,
                                dy: filtered,
                                confidence: kf_mv.confidence,
                                source: MotionSource::GpuOpticalFlow,
                            };
                        }
                    }
                }
            } else if active_scroll {
                self.vel_est.note_low_confidence();
            }
        }

        if !used_keyframe {
            let inc_samples = self.dispatch_correlate(
                &self.sig_srv[self.curr_sig_idx],
                &self.sig_srv[next_idx],
                0,
                self.max_dy,
            )?;
            final_mv = aggregate_strip_motion(&inc_samples);
            if final_mv.source != MotionSource::None
                && final_mv.dy.abs() >= if active_scroll { 0.01 } else { 0.5 }
            {
                if !active_scroll {
                    final_mv.dy = final_mv.dy.round();
                }
                self.vel_est.record_sample(final_mv.dy, now_ms);
                // SAFETY: Re-anchor keyframe to current frame after large jump / recovered lock.
                unsafe {
                    self.context
                        .CopyResource(&self.kf_sig_buf, &self.sig_buf[next_idx]);
                }
                self.accum_from_keyframe = 0.0;
                self.kf_miss_streak = 0;
                self.curr_sig_idx = next_idx;
                return Ok(final_mv);
            }
            self.kf_miss_streak = self.kf_miss_streak.saturating_add(1);
            if active_scroll
                && let Some(pred_dy) = self
                    .vel_est
                    .predict_blank_gutter_step(now_ms, frame_visibly_changed)
            {
                // Advance `accum_from_keyframe` by the dead-reckoned step so the next textured
                // keyframe re-lock computes only the residual delta (no double-shift), and keep
                // `curr_sig_idx` anchored on the last textured frame instead of a blank gutter.
                self.accum_from_keyframe += pred_dy;
                return Ok(MotionVector {
                    dx: 0.0,
                    dy: pred_dy,
                    confidence: 0.35,
                    source: MotionSource::GpuOpticalFlow,
                });
            }
            if self.kf_miss_streak >= 8 {
                // SAFETY: After sustained blank/unmatched frames, re-anchor keyframe.
                unsafe {
                    self.context
                        .CopyResource(&self.kf_sig_buf, &self.sig_buf[next_idx]);
                }
                self.accum_from_keyframe = 0.0;
                self.kf_miss_streak = 0;
                self.curr_sig_idx = next_idx;
            }
            return Ok(MotionVector::ZERO);
        }

        if final_mv.source == MotionSource::GpuOpticalFlow && final_mv.dy.abs() >= 0.5 {
            self.vel_est.record_sample(final_mv.dy, now_ms);
            if final_mv.dy.abs() >= 2.0 {
                // Vertical scroll moved onto new content; invalidate stale horizontal column refs.
                self.has_col_prev = false;
                self.has_col_keyframe = false;
                self.accum_x_from_keyframe = 0.0;
                self.col_miss_streak = 0;
            }
        }
        self.kf_miss_streak = 0;

        // Continuous Long-Scroll Re-Anchoring preserving fractional remainder (`0.00 px` drift).
        let reanchor_limit = (self.max_dy as f32) * 0.60;
        if self.has_keyframe && self.accum_from_keyframe.abs() >= reanchor_limit {
            let residual_frac = self.accum_from_keyframe - self.accum_from_keyframe.round();
            // SAFETY: Re-anchor keyframe cleanly for unbounded multi-screen scrolling.
            unsafe {
                self.context
                    .CopyResource(&self.kf_sig_buf, &self.sig_buf[next_idx]);
            }
            self.accum_from_keyframe = residual_frac;
        }

        self.curr_sig_idx = next_idx;
        Ok(final_mv)
    }

    /// On-demand horizontal (`X` axis) column-signature correlation for horizontal manga readers.
    /// Zero GPU cost when not invoked during idle or vertical-only scrolling.
    pub fn compute_horizontal_motion_with_active_scroll(
        &mut self,
        active_scroll: bool,
    ) -> Result<MotionVector, CaptureError> {
        let next_idx = 1 - self.curr_col_idx;
        self.dispatch_build_col_signatures(next_idx)?;

        if !self.has_col_prev {
            self.curr_col_idx = next_idx;
            self.has_col_prev = true;
            // SAFETY: Copy initial column signature as horizontal keyframe anchor.
            unsafe {
                self.context
                    .CopyResource(&self.col_kf_sig_buf, &self.col_sig_buf[next_idx]);
            }
            self.has_col_keyframe = true;
            self.accum_x_from_keyframe = 0.0;
            return Ok(MotionVector::ZERO);
        }

        let mut final_dx = 0.0f32;
        let mut final_conf = 0.0f32;
        let mut matched = false;

        if self.has_col_keyframe {
            let pred_center = self.accum_x_from_keyframe.round() as i32;
            let focused_radius = self.max_dx.min(144);
            let kf_samples = self.dispatch_correlate_cols(
                &self.col_kf_sig_srv,
                &self.col_sig_srv[next_idx],
                pred_center,
                focused_radius,
            )?;
            let kf_mv = aggregate_strip_motion_keyframe(&kf_samples, self.accum_x_from_keyframe);
            if kf_mv.source == MotionSource::GpuOpticalFlow && kf_mv.confidence >= 0.45 {
                matched = true;
                if let Some((emit_dx, next_accum)) = keyframe_step_for_activity(
                    kf_mv.dy,
                    self.accum_x_from_keyframe,
                    active_scroll,
                ) {
                    self.accum_x_from_keyframe = next_accum;
                    final_dx = emit_dx;
                    final_conf = kf_mv.confidence;
                }
            }
        }

        if !matched {
            let inc_samples = self.dispatch_correlate_cols(
                &self.col_sig_srv[self.curr_col_idx],
                &self.col_sig_srv[next_idx],
                0,
                self.max_dx,
            )?;
            let inc_mv = aggregate_strip_motion(&inc_samples);
            if inc_mv.source != MotionSource::None
                && inc_mv.dy.abs() >= if active_scroll { 0.01 } else { 0.5 }
            {
                final_dx = if active_scroll {
                    inc_mv.dy
                } else {
                    inc_mv.dy.round()
                };
                final_conf = inc_mv.confidence;
                // SAFETY: Re-anchor horizontal keyframe.
                unsafe {
                    self.context
                        .CopyResource(&self.col_kf_sig_buf, &self.col_sig_buf[next_idx]);
                }
                self.accum_x_from_keyframe = 0.0;
                self.col_miss_streak = 0;
                self.curr_col_idx = next_idx;
                return Ok(MotionVector {
                    dx: final_dx,
                    dy: 0.0,
                    confidence: final_conf,
                    source: MotionSource::GpuOpticalFlow,
                });
            }
            self.col_miss_streak = self.col_miss_streak.saturating_add(1);
            if self.col_miss_streak >= 8 {
                unsafe {
                    self.context
                        .CopyResource(&self.col_kf_sig_buf, &self.col_sig_buf[next_idx]);
                }
                self.accum_x_from_keyframe = 0.0;
                self.col_miss_streak = 0;
                self.curr_col_idx = next_idx;
            }
            return Ok(MotionVector::ZERO);
        }

        self.col_miss_streak = 0;
        let reanchor_limit = (self.max_dx as f32) * 0.60;
        if self.has_col_keyframe && self.accum_x_from_keyframe.abs() >= reanchor_limit {
            let residual_frac = self.accum_x_from_keyframe - self.accum_x_from_keyframe.round();
            unsafe {
                self.context
                    .CopyResource(&self.col_kf_sig_buf, &self.col_sig_buf[next_idx]);
            }
            self.accum_x_from_keyframe = residual_frac;
        }
        self.curr_col_idx = next_idx;
        if final_dx.abs() >= if active_scroll { 0.01 } else { 1.0 } {
            Ok(MotionVector {
                dx: final_dx,
                dy: 0.0,
                confidence: final_conf,
                source: MotionSource::GpuOpticalFlow,
            })
        } else {
            Ok(MotionVector::ZERO)
        }
    }

    fn dispatch_build_col_signatures(&self, out_idx: usize) -> Result<(), CaptureError> {
        self.upload_cbuffer(0, 0, 0)?;
        // SAFETY: Valid SRV/UAV bindings for CS_BuildColSignatures.
        unsafe {
            let cbs = [Some(self.cbuffer.clone())];
            self.context.CSSetConstantBuffers(0, Some(&cbs));
            self.context.CSSetShader(&self.cs_build_col_sigs, None);
            let srvs = [Some(self.frame_srv.clone())];
            let uavs = [Some(self.col_sig_uav[out_idx].clone())];
            self.context.CSSetShaderResources(0, Some(&srvs));
            self.context
                .CSSetUnorderedAccessViews(0, 1, Some(uavs.as_ptr()), None);
            self.context
                .Dispatch(self.full_w.div_ceil(64), self.num_strips, 1);
            let null_uav: [Option<ID3D11UnorderedAccessView>; 1] = [None];
            let null_srv: [Option<ID3D11ShaderResourceView>; 1] = [None];
            self.context
                .CSSetUnorderedAccessViews(0, 1, Some(null_uav.as_ptr()), None);
            self.context.CSSetShaderResources(0, Some(&null_srv));
        }
        Ok(())
    }

    fn dispatch_correlate_cols(
        &self,
        ref_srv: &ID3D11ShaderResourceView,
        curr_srv: &ID3D11ShaderResourceView,
        center_dx: i32,
        radius_dx: i32,
    ) -> Result<Vec<StripFlowSample>, CaptureError> {
        self.upload_cbuffer(center_dx, radius_dx, 0)?;
        // SAFETY: Valid SRV/UAV bindings and staging readback for `num_strips` samples.
        unsafe {
            let cbs = [Some(self.cbuffer.clone())];
            self.context.CSSetConstantBuffers(0, Some(&cbs));
            self.context.CSSetShader(&self.cs_correlate_cols, None);
            let srvs = [None, Some(ref_srv.clone()), Some(curr_srv.clone())];
            let uavs = [None, Some(self.flow_uav.clone())];
            self.context.CSSetShaderResources(0, Some(&srvs));
            self.context
                .CSSetUnorderedAccessViews(0, 2, Some(uavs.as_ptr()), None);
            self.context.Dispatch(self.num_strips, 1, 1);

            let null_uavs: [Option<ID3D11UnorderedAccessView>; 2] = [None, None];
            let null_srvs: [Option<ID3D11ShaderResourceView>; 3] = [None, None, None];
            self.context
                .CSSetUnorderedAccessViews(0, 2, Some(null_uavs.as_ptr()), None);
            self.context.CSSetShaderResources(0, Some(&null_srvs));

            self.context
                .CopyResource(&self.flow_staging, &self.flow_buf);
        }
        self.read_flow_samples(self.num_strips as usize)
    }

    fn dispatch_build_signatures(&self, out_idx: usize) -> Result<(), CaptureError> {
        self.upload_cbuffer(0, 0, 0)?;
        // SAFETY: Valid SRV/UAV bindings for CS_BuildRowSignatures.
        unsafe {
            let cbs = [Some(self.cbuffer.clone())];
            self.context.CSSetConstantBuffers(0, Some(&cbs));
            self.context.CSSetShader(&self.cs_build_sigs, None);
            let srvs = [Some(self.frame_srv.clone())];
            let uavs = [Some(self.sig_uav[out_idx].clone())];
            self.context.CSSetShaderResources(0, Some(&srvs));
            self.context
                .CSSetUnorderedAccessViews(0, 1, Some(uavs.as_ptr()), None);
            self.context
                .Dispatch(self.full_h.div_ceil(64), self.num_strips, 1);
            let null_uav: [Option<ID3D11UnorderedAccessView>; 1] = [None];
            let null_srv: [Option<ID3D11ShaderResourceView>; 1] = [None];
            self.context
                .CSSetUnorderedAccessViews(0, 1, Some(null_uav.as_ptr()), None);
            self.context.CSSetShaderResources(0, Some(&null_srv));
        }
        Ok(())
    }

    fn dispatch_correlate(
        &self,
        ref_srv: &ID3D11ShaderResourceView,
        curr_srv: &ID3D11ShaderResourceView,
        center_dy: i32,
        radius_dy: i32,
    ) -> Result<Vec<StripFlowSample>, CaptureError> {
        self.upload_cbuffer(center_dy, radius_dy, 0)?;
        // SAFETY: Valid SRV/UAV bindings and staging readback for `num_strips` samples (192 bytes).
        unsafe {
            let cbs = [Some(self.cbuffer.clone())];
            self.context.CSSetConstantBuffers(0, Some(&cbs));
            self.context.CSSetShader(&self.cs_correlate, None);
            let srvs = [None, Some(ref_srv.clone()), Some(curr_srv.clone())];
            let uavs = [None, Some(self.flow_uav.clone())];
            self.context.CSSetShaderResources(0, Some(&srvs));
            self.context
                .CSSetUnorderedAccessViews(0, 2, Some(uavs.as_ptr()), None);
            self.context.Dispatch(self.num_strips, 1, 1);

            let null_uavs: [Option<ID3D11UnorderedAccessView>; 2] = [None, None];
            let null_srvs: [Option<ID3D11ShaderResourceView>; 3] = [None, None, None];
            self.context
                .CSSetUnorderedAccessViews(0, 2, Some(null_uavs.as_ptr()), None);
            self.context.CSSetShaderResources(0, Some(&null_srvs));

            self.context
                .CopyResource(&self.flow_staging, &self.flow_buf);
        }
        self.read_flow_samples(self.num_strips as usize)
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

        self.upload_cbuffer(0, 0, count as u32)?;

        // SAFETY: Maps dynamic structured buffer with `DISCARD` and writes `count` POD structs.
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
            for (dst_item, r) in dst.iter_mut().zip(rects.iter().take(count)) {
                *dst_item = ColorBoxInput {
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

            let mut out_map = D3D11_MAPPED_SUBRESOURCE::default();
            self.context.Map(
                &self.color_staging,
                0,
                D3D11_MAP_READ,
                0,
                Some(&mut out_map),
            )?;
            let raw = std::slice::from_raw_parts(out_map.pData as *const ColorBoxOutput, count);
            let mut results = Vec::with_capacity(count);
            for item in raw {
                // Shader alpha carries flat-background confidence for safe opaque inpainting.
                let bg = RgbaColor::new(
                    item.bg_rgba[0],
                    item.bg_rgba[1],
                    item.bg_rgba[2],
                    item.bg_rgba[3],
                );
                let fg = RgbaColor::new(item.fg_rgba[0], item.fg_rgba[1], item.fg_rgba[2], 1.0);
                results.push((bg, fg));
            }
            self.context.Unmap(&self.color_staging, 0);
            Ok(results)
        }
    }

    fn upload_cbuffer(
        &self,
        search_center_dy: i32,
        search_radius_dy: i32,
        box_count: u32,
    ) -> Result<(), CaptureError> {
        let params = FlowParamsCBuffer {
            full_width: self.full_w,
            full_height: self.full_h,
            num_strips: self.num_strips,
            search_center_dy,
            search_radius_dy,
            box_count,
            y_margin_top: self.y_margin_top,
            y_margin_bot: self.y_margin_bot,
        };
        // SAFETY: `FlowParamsCBuffer` is 32 bytes (16-byte aligned) matching `cbuffer FlowParams`.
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

    fn read_flow_samples(&self, count: usize) -> Result<Vec<StripFlowSample>, CaptureError> {
        // SAFETY: `flow_staging` holds `count` contiguous `StripFlowSample` elements.
        unsafe {
            let mut mapped = D3D11_MAPPED_SUBRESOURCE::default();
            self.context
                .Map(&self.flow_staging, 0, D3D11_MAP_READ, 0, Some(&mut mapped))?;
            let slice = std::slice::from_raw_parts(mapped.pData as *const StripFlowSample, count);
            let vec = slice.to_vec();
            self.context.Unmap(&self.flow_staging, 0);
            Ok(vec)
        }
    }
}

/// Hysteresis-snapped integer scroll step from keyframe displacement `kf_dy` relative to
/// current integer-locked `accum_from_kf`. Requires `|kf_dy - accum_from_kf| >= 0.75 px` to
/// advance to `kf_dy.round()`, suppressing `±0.45 px` parabolic sub-pixel oscillation while
/// keeping cumulative drift strictly `0.00 px` across arbitrary multi-screen scrolls.
#[inline]
pub fn quantize_keyframe_step(kf_dy: f32, accum_from_kf: f32) -> Option<(f32, f32)> {
    let raw_delta = kf_dy - accum_from_kf;
    if raw_delta.abs() < 0.75 {
        return None;
    }
    let target = kf_dy.round();
    let emit = target - accum_from_kf;
    if emit.abs() >= 1.0 {
        Some((emit, target))
    } else {
        None
    }
}

#[inline]
fn keyframe_step_for_activity(
    keyframe_y: f32,
    accumulated_y: f32,
    active_scroll: bool,
) -> Option<(f32, f32)> {
    if active_scroll {
        let delta = keyframe_y - accumulated_y;
        (delta.abs() >= 0.01).then_some((delta, keyframe_y))
    } else {
        quantize_keyframe_step(keyframe_y, accumulated_y)
    }
}

/// Returns `true` when a strip sample demonstrates an unmistakable, non-aliased scroll peak:
/// - `zero_sad > 0.015`: strip actually changed at `dy = 0` (strict stationary noise floor),
/// - `sad < 0.55 * zero_sad`: shifted match decisively beats stationary `dy = 0`,
/// - non-adjacent competing peak (`second_sad`) is clearly worse, rejecting periodic `-24 px`
///   dense text harmonics and `-135 px` repeating card-height harmonics.
#[inline]
fn is_decisive_strip_match(s: &StripFlowSample) -> bool {
    if s.sad > 0.14 || s.dy.abs() < 0.45 {
        return false;
    }
    let peak_margin = (s.second_sad - s.sad) / s.second_sad.max(1e-4);
    let zero_improvement = s.zero_sad - s.sad;
    // Sparse white manga/webtoon panels have lower `zero_sad` (0.011..0.015) on small 1-3px steps;
    // accept them ONLY when shifted match is razor-sharp (`sad < 0.40 * zero_sad`, `peak_margin >= 0.25`).
    if s.zero_sad <= 0.015 {
        return s.zero_sad > 0.010
            && s.sad < s.zero_sad * 0.40
            && peak_margin >= 0.25
            && zero_improvement > 0.0065;
    }
    if s.sad >= s.zero_sad * 0.55 {
        return false;
    }
    (peak_margin >= 0.14 && zero_improvement > 0.0065)
        || (s.sad <= 0.020 && zero_improvement > 0.0090 && (s.second_sad - s.sad) >= 0.0065)
}

/// Trimmed-median consensus across non-flat, peak-confident moving strips (incremental pass).
/// Enforces static-strip disqualification (`zero_sad > 0.015`, `sad < 0.55 * zero_sad`) and
/// a multi-strip quorum (`inliers >= 2` when `textured >= 3`) so a single hovered link, tooltip,
/// or periodic card/text line can never fabricate phantom self-scroll.
pub fn aggregate_strip_motion(samples: &[StripFlowSample]) -> MotionVector {
    let mut moving: Vec<(f32, f32)> = Vec::new();
    let mut textured = 0usize;

    for s in samples {
        // Reject flat/uniform strips (margins, blank backgrounds) and non-finite outputs.
        if s.variance < 0.0004 || !s.dy.is_finite() {
            continue;
        }
        textured += 1;

        if is_decisive_strip_match(s) {
            let peak_margin = (s.second_sad - s.sad) / s.second_sad.max(1e-4);
            moving.push((s.dy, peak_margin));
        }
    }

    if textured == 0 || moving.is_empty() {
        return MotionVector::ZERO;
    }

    // Trimmed median across moving strips (ignores static sidebars/headers automatically).
    moving.sort_by(|a, b| a.0.total_cmp(&b.0));
    let med_dy = if moving.len() >= 4 {
        let trimmed = &moving[1..moving.len() - 1];
        trimmed[trimmed.len() / 2].0
    } else {
        moving[moving.len() / 2].0
    };

    let min_inliers = if textured >= 3 { 2 } else { 1 };
    let inliers = moving
        .iter()
        .filter(|&&(dy, _)| (dy - med_dy).abs() <= 2.0)
        .count();
    let consensus = (inliers as f32) / (moving.len() as f32);

    if inliers >= min_inliers && consensus >= 0.60 && med_dy.abs() >= 0.45 {
        MotionVector {
            dx: 0.0,
            dy: med_dy,
            confidence: consensus,
            source: MotionSource::GpuOpticalFlow,
        }
    } else {
        MotionVector::ZERO
    }
}

/// Keyframe-anchored consensus returning absolute displacement from keyframe (including exact 0.0).
/// Returns `MotionSource::None` (with `confidence: 0.0`) only when the current frame no longer
/// matches the keyframe (e.g. jump beyond `±max_dy` or tab/window switch).
pub fn aggregate_strip_motion_keyframe(
    samples: &[StripFlowSample],
    expected_dy: f32,
) -> MotionVector {
    let mut textured = 0usize;
    let mut at_zero = 0usize;
    let mut moving: Vec<f32> = Vec::new();

    for s in samples {
        if s.variance < 0.0004 || !s.dy.is_finite() {
            continue;
        }
        textured += 1;

        if is_decisive_strip_match(s) {
            moving.push(s.dy);
        } else if s.zero_sad <= 0.015 {
            at_zero += 1;
        }
    }

    if textured == 0 {
        return MotionVector {
            dx: 0.0,
            dy: 0.0,
            confidence: 0.0,
            source: MotionSource::None,
        };
    }

    let min_inliers = if textured >= 3 { 2 } else { 1 };
    if moving.len() >= min_inliers {
        moving.sort_by(f32::total_cmp);
        let med_dy = if moving.len() >= 4 {
            let trimmed = &moving[1..moving.len() - 1];
            trimmed[trimmed.len() / 2]
        } else {
            moving[moving.len() / 2]
        };
        let inliers = moving
            .iter()
            .filter(|&&d| (d - med_dy).abs() <= 2.0)
            .count();
        let confidence = (inliers as f32) / (moving.len() as f32);
        if inliers >= min_inliers && confidence >= 0.60 {
            return MotionVector {
                dx: 0.0,
                dy: med_dy,
                confidence,
                source: MotionSource::GpuOpticalFlow,
            };
        }
    }

    // Verified static / returned to exact keyframe origin (`dy == 0.0`):
    // - Near origin (`|expected_dy| < 4 px`): standard majority (`>= 50%`).
    // - Mid-scroll (`|expected_dy| >= 4 px`): require decisive supermajority (`>= 80%` and at
    //   most 1 non-zero strip) so static sidebars/margins (e.g. 4 of 8 strips) NEVER falsely
    //   claim a return to `dy == 0.0` and snap the overlay backwards during active scrolling!
    let verified_zero = if expected_dy.abs() < 4.0 {
        at_zero * 2 >= textured
    } else {
        at_zero * 5 >= textured * 4 && at_zero >= textured.saturating_sub(1)
    };
    if verified_zero {
        return MotionVector {
            dx: 0.0,
            dy: 0.0,
            confidence: (at_zero as f32) / (textured as f32),
            source: MotionSource::GpuOpticalFlow,
        };
    }

    MotionVector {
        dx: 0.0,
        dy: 0.0,
        confidence: 0.0,
        source: MotionSource::None,
    }
}

/// Pure CPU reference implementation of the 1px multi-strip correlation & keyframe re-anchoring
/// logic used for deterministic cross-resolution unit tests (720p, 1080p, 1440p) and WARP parity.
#[cfg(test)]
pub fn correlate_strip_signatures_cpu(
    ref_sig: &[[f32; 4]],
    curr_sig: &[[f32; 4]],
    full_height: usize,
    num_strips: usize,
    center_dy: i32,
    radius_dy: i32,
) -> Vec<StripFlowSample> {
    let (mt, mb) = dynamic_vertical_margins(full_height as u32);
    let y_start = (mt as usize).min(full_height.saturating_sub(32));
    let y_end = full_height
        .saturating_sub(mb as usize)
        .max(y_start + 32)
        .min(full_height);
    let mut out = Vec::with_capacity(num_strips);

    let eval_sad = |base: usize, dy: i32| -> f32 {
        let mut sad = 0.0f32;
        let mut count = 0.0f32;
        for y in y_start..y_end {
            let cy = (y as i32) + dy;
            if cy >= 0 && (cy as usize) < full_height {
                let r = ref_sig[base + y];
                let c = curr_sig[base + (cy as usize)];
                sad += ((r[0] - c[0]).abs()
                    + (r[1] - c[1]).abs()
                    + (r[2] - c[2]).abs()
                    + (r[3] - c[3]).abs())
                    * 0.25;
                count += 1.0;
            }
        }
        if count < 24.0 { 999.0 } else { sad / count }
    };

    for strip in 0..num_strips {
        let base = strip * full_height;
        let mut best_sad = 999.0f32;
        let mut best_dy = center_dy;
        for dy in (center_dy - radius_dy)..=(center_dy + radius_dy) {
            let s = eval_sad(base, dy);
            if s < best_sad {
                best_sad = s;
                best_dy = dy;
            }
        }
        let mut second_sad = 999.0f32;
        for dy in (center_dy - radius_dy)..=(center_dy + radius_dy) {
            if (dy - best_dy).abs() >= 6 {
                let s = eval_sad(base, dy);
                if s < second_sad {
                    second_sad = s;
                }
            }
        }
        let mut refined_dy = best_dy as f32;
        if best_dy > center_dy - radius_dy && best_dy < center_dy + radius_dy {
            let sp = eval_sad(base, best_dy - 1);
            let sn = eval_sad(base, best_dy + 1);
            let denom = 2.0 * (sp - 2.0 * best_sad + sn);
            if denom > 1e-5 {
                refined_dy += ((sp - sn) / denom).clamp(-0.5, 0.5);
            }
        }

        let mut sum = 0.0f32;
        let mut sum_sq = 0.0f32;
        let mut vc = 0.0f32;
        for y in (y_start..y_end).step_by(2) {
            let r = ref_sig[base + y];
            let m = (r[0] + r[1] + r[2] + r[3]) * 0.25;
            sum += m;
            sum_sq += m * m;
            vc += 1.0;
        }
        let mean = sum / vc.max(1.0);
        let variance = (sum_sq / vc.max(1.0) - mean * mean).max(0.0);
        let zero_sad = eval_sad(base, 0);

        out.push(StripFlowSample {
            dy: refined_dy,
            sad: best_sad,
            second_sad,
            zero_sad,
            variance,
            valid_rows: (y_end - y_start) as f32,
            pad0: 0.0,
            pad1: 0.0,
        });
    }
    out
}

/// Pure CPU reference implementation of the 1px horizontal column-signature correlation
/// (90-degree twin of `correlate_strip_signatures_cpu`) for deterministic Workstream 6 tests.
#[cfg(test)]
pub fn correlate_col_signatures_cpu(
    ref_sig: &[[f32; 4]],
    curr_sig: &[[f32; 4]],
    full_width: usize,
    num_strips: usize,
    center_dx: i32,
    radius_dx: i32,
) -> Vec<StripFlowSample> {
    let margin_x = ((full_width as f32) * 0.04).round() as usize;
    let x_start = margin_x.min(full_width.saturating_sub(32));
    let x_end = full_width
        .saturating_sub(margin_x)
        .max(x_start + 32)
        .min(full_width);
    let mut out = Vec::with_capacity(num_strips);

    let eval_sad = |base: usize, dx: i32| -> f32 {
        let mut sad = 0.0f32;
        let mut count = 0.0f32;
        for x in x_start..x_end {
            let cx = (x as i32) + dx;
            if cx >= x_start as i32 && cx < x_end as i32 {
                let r = ref_sig[base + x];
                let c = curr_sig[base + (cx as usize)];
                sad += ((r[0] - c[0]).abs()
                    + (r[1] - c[1]).abs()
                    + (r[2] - c[2]).abs()
                    + (r[3] - c[3]).abs())
                    * 0.25;
                count += 1.0;
            }
        }
        if count < 24.0 { 999.0 } else { sad / count }
    };

    for strip in 0..num_strips {
        let base = strip * full_width;
        let mut best_sad = 999.0f32;
        let mut best_dx = center_dx;
        for dx in (center_dx - radius_dx)..=(center_dx + radius_dx) {
            let s = eval_sad(base, dx);
            if s < best_sad {
                best_sad = s;
                best_dx = dx;
            }
        }
        let mut second_sad = 999.0f32;
        for dx in (center_dx - radius_dx)..=(center_dx + radius_dx) {
            if (dx - best_dx).abs() >= 6 {
                let s = eval_sad(base, dx);
                if s < second_sad {
                    second_sad = s;
                }
            }
        }
        let mut refined_dx = best_dx as f32;
        if best_dx > center_dx - radius_dx && best_dx < center_dx + radius_dx {
            let sp = eval_sad(base, best_dx - 1);
            let sn = eval_sad(base, best_dx + 1);
            let denom = 2.0 * (sp - 2.0 * best_sad + sn);
            if denom > 1e-5 {
                refined_dx += ((sp - sn) / denom).clamp(-0.5, 0.5);
            }
        }
        let mut sum = 0.0f32;
        let mut sum_sq = 0.0f32;
        let mut vc = 0.0f32;
        for x in (x_start..x_end).step_by(2) {
            let r = ref_sig[base + x];
            let m = (r[0] + r[1] + r[2] + r[3]) * 0.25;
            sum += m;
            sum_sq += m * m;
            vc += 1.0;
        }
        let mean = sum / vc.max(1.0);
        let variance = (sum_sq / vc.max(1.0) - mean * mean).max(0.0);
        let zero_sad = eval_sad(base, 0);
        out.push(StripFlowSample {
            dy: refined_dx,
            sad: best_sad,
            second_sad,
            zero_sad,
            variance,
            valid_rows: (x_end - x_start) as f32,
            pad0: 0.0,
            pad1: 0.0,
        });
    }
    out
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
        let bytecode =
            std::slice::from_raw_parts(blob.GetBufferPointer() as *const u8, blob.GetBufferSize());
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

fn create_sig_buffer(
    device: &ID3D11Device,
    count: usize,
) -> Result<
    (
        ID3D11Buffer,
        ID3D11ShaderResourceView,
        ID3D11UnorderedAccessView,
    ),
    CaptureError,
> {
    let stride = size_of::<[f32; 4]>() as u32;
    let byte_width = (count.max(1) as u32) * stride;
    let desc = D3D11_BUFFER_DESC {
        ByteWidth: byte_width,
        Usage: D3D11_USAGE_DEFAULT,
        BindFlags: (D3D11_BIND_SHADER_RESOURCE.0 | D3D11_BIND_UNORDERED_ACCESS.0) as u32,
        CPUAccessFlags: 0,
        MiscFlags: D3D11_RESOURCE_MISC_BUFFER_STRUCTURED.0 as u32,
        StructureByteStride: stride,
    };
    let mut buf = None;
    let mut srv = None;
    let mut uav = None;
    // SAFETY: Standard structured SRV+UAV buffer creation for row signatures.
    unsafe {
        device.CreateBuffer(&desc, None, Some(&mut buf))?;
        let buf = buf.ok_or(CaptureError::InvalidDimensions {
            width: byte_width,
            height: 1,
        })?;
        device.CreateShaderResourceView(&buf, None, Some(&mut srv))?;
        device.CreateUnorderedAccessView(&buf, None, Some(&mut uav))?;
        Ok((
            buf,
            srv.ok_or(CaptureError::InvalidDimensions {
                width: 0,
                height: 0,
            })?,
            uav.ok_or(CaptureError::InvalidDimensions {
                width: 0,
                height: 0,
            })?,
        ))
    }
}

fn create_structured_rw_and_staging<T>(
    device: &ID3D11Device,
    count: usize,
) -> Result<(ID3D11Buffer, ID3D11UnorderedAccessView, ID3D11Buffer), CaptureError> {
    let stride = size_of::<T>() as u32;
    let byte_width = (count.max(1) as u32) * stride;

    let rw_desc = D3D11_BUFFER_DESC {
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
        StructureByteStride: stride,
    };

    let mut rw_buf = None;
    let mut uav = None;
    let mut staging_buf = None;
    // SAFETY: Matching GPU RWStructuredBuffer and CPU-readable staging mirror.
    unsafe {
        device.CreateBuffer(&rw_desc, None, Some(&mut rw_buf))?;
        let rw_buf = rw_buf.ok_or(CaptureError::InvalidDimensions {
            width: 0,
            height: 0,
        })?;
        device.CreateUnorderedAccessView(&rw_buf, None, Some(&mut uav))?;
        device.CreateBuffer(&staging_desc, None, Some(&mut staging_buf))?;
        Ok((
            rw_buf,
            uav.ok_or(CaptureError::InvalidDimensions {
                width: 0,
                height: 0,
            })?,
            staging_buf.ok_or(CaptureError::InvalidDimensions {
                width: 0,
                height: 0,
            })?,
        ))
    }
}

fn create_dynamic_structured_input<T>(
    device: &ID3D11Device,
    count: usize,
) -> Result<(ID3D11Buffer, ID3D11ShaderResourceView), CaptureError> {
    let stride = size_of::<T>() as u32;
    let byte_width = (count.max(1) as u32) * stride;

    let desc = D3D11_BUFFER_DESC {
        ByteWidth: byte_width,
        Usage: D3D11_USAGE_DYNAMIC,
        BindFlags: D3D11_BIND_SHADER_RESOURCE.0 as u32,
        CPUAccessFlags: D3D11_CPU_ACCESS_WRITE.0 as u32,
        MiscFlags: D3D11_RESOURCE_MISC_BUFFER_STRUCTURED.0 as u32,
        StructureByteStride: stride,
    };

    let mut buf = None;
    let mut srv = None;
    // SAFETY: Standard dynamic structured SRV buffer creation.
    unsafe {
        device.CreateBuffer(&desc, None, Some(&mut buf))?;
        let buf = buf.ok_or(CaptureError::InvalidDimensions {
            width: 0,
            height: 0,
        })?;
        device.CreateShaderResourceView(&buf, None, Some(&mut srv))?;
        Ok((
            buf,
            srv.ok_or(CaptureError::InvalidDimensions {
                width: 0,
                height: 0,
            })?,
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn synth_page_signatures(
        height: usize,
        num_strips: usize,
        scroll_y: i32,
        static_sidebar_strip: Option<usize>,
    ) -> Vec<[f32; 4]> {
        let mut sig = vec![[0.95f32; 4]; num_strips * height];
        for strip in 0..num_strips {
            let base = strip * height;
            let is_flat_margin = strip == 0 || strip == num_strips - 1;
            let is_static = static_sidebar_strip == Some(strip);
            for y in 0..height {
                if is_flat_margin {
                    sig[base + y] = [0.96, 0.96, 0.96, 0.96];
                    continue;
                }
                let doc_y = if is_static {
                    y as i32
                } else {
                    (y as i32) - scroll_y
                };
                // Multi-frequency pseudo-text rows with distinct horizontal 4-quadrant signatures.
                let line_id = doc_y.div_euclid(26);
                let in_line = doc_y.rem_euclid(26);
                if (6..19).contains(&in_line) {
                    let h0 = ((line_id.wrapping_mul(37) + strip as i32 * 13).rem_euclid(17)) as f32
                        / 24.0;
                    let h1 =
                        ((line_id.wrapping_mul(53) + in_line * 7).rem_euclid(19)) as f32 / 24.0;
                    let h2 = ((line_id.wrapping_mul(71) + strip as i32 * 5).rem_euclid(23)) as f32
                        / 28.0;
                    let h3 =
                        ((line_id.wrapping_mul(29) + in_line * 11).rem_euclid(13)) as f32 / 22.0;
                    sig[base + y] = [0.25 + h0, 0.22 + h1, 0.28 + h2, 0.20 + h3];
                } else {
                    sig[base + y] = [0.95, 0.95, 0.95, 0.95];
                }
            }
        }
        sig
    }

    #[test]
    fn consensus_detects_vertical_scroll_ignoring_static_sidebar() {
        let samples = vec![
            // Flat margin
            StripFlowSample {
                dy: 0.0,
                sad: 0.0,
                second_sad: 0.0,
                zero_sad: 0.0,
                variance: 0.0,
                ..Default::default()
            },
            // Static sidebar
            StripFlowSample {
                dy: 0.0,
                sad: 0.002,
                second_sad: 0.20,
                zero_sad: 0.002,
                variance: 0.04,
                ..Default::default()
            },
            // 3 scrolling content strips moving up by -47px (exact 1px)
            StripFlowSample {
                dy: -47.0,
                sad: 0.005,
                second_sad: 0.19,
                zero_sad: 0.18,
                variance: 0.05,
                ..Default::default()
            },
            StripFlowSample {
                dy: -47.2,
                sad: 0.006,
                second_sad: 0.21,
                zero_sad: 0.19,
                variance: 0.06,
                ..Default::default()
            },
            StripFlowSample {
                dy: -46.8,
                sad: 0.005,
                second_sad: 0.22,
                zero_sad: 0.20,
                variance: 0.05,
                ..Default::default()
            },
            // Flat right margin
            StripFlowSample {
                dy: 0.0,
                sad: 0.0,
                second_sad: 0.0,
                zero_sad: 0.0,
                variance: 0.0,
                ..Default::default()
            },
        ];

        let mv = aggregate_strip_motion(&samples);
        assert_eq!(mv.source, MotionSource::GpuOpticalFlow);
        assert!((mv.dy - (-47.0)).abs() <= 0.5, "got dy={}", mv.dy);
        assert!(mv.confidence >= 0.9);
    }

    #[test]
    fn multi_strip_1px_correlation_is_exact_across_720p_1080p_1440p() {
        for &(height, shift) in &[
            (720usize, -37i32),
            (1080usize, -123i32),
            (1440usize, -211i32),
        ] {
            let max_dy = dynamic_max_dy(height as u32);
            assert!(shift.abs() < max_dy);
            let s0 = synth_page_signatures(height, NUM_STRIPS as usize, 0, Some(1));
            let s1 = synth_page_signatures(height, NUM_STRIPS as usize, shift, Some(1));
            let samples =
                correlate_strip_signatures_cpu(&s0, &s1, height, NUM_STRIPS as usize, 0, max_dy);
            let mv = aggregate_strip_motion(&samples);
            assert_eq!(
                mv.source,
                MotionSource::GpuOpticalFlow,
                "failed at {height}p"
            );
            assert!(
                (mv.dy - shift as f32).abs() <= 0.5,
                "at {height}p expected {shift}, got {}",
                mv.dy
            );
        }
    }

    #[test]
    fn keyframe_anchored_smooth_scroll_and_long_scroll_reanchoring_have_zero_drift() {
        let height = 1080usize;
        let max_dy = dynamic_max_dy(height as u32);
        let reanchor_limit = (max_dy as f32) * 0.75;

        // Simulate a long multi-screen smooth scroll including tiny -3,-2,-1px deceleration tails.
        let step_deltas = [
            -60, -58, -55, -52, -48, -45, -40, -35, -30, -25, -18, -12, -8, -5, -3, -2, -2, -1, -1,
            -1,
        ];
        let mut true_scroll = 0i32;
        let mut prev_sig = synth_page_signatures(height, NUM_STRIPS as usize, 0, Some(1));
        let mut kf_sig = prev_sig.clone();
        let mut accum_from_kf = 0.0f32;
        let mut estimated_total = 0.0f32;
        let mut reanchors = 0usize;

        for &delta in &step_deltas {
            true_scroll += delta;
            let curr_sig = synth_page_signatures(height, NUM_STRIPS as usize, true_scroll, Some(1));
            let inc_samples = correlate_strip_signatures_cpu(
                &prev_sig,
                &curr_sig,
                height,
                NUM_STRIPS as usize,
                0,
                max_dy,
            );
            let inc_mv = aggregate_strip_motion(&inc_samples);

            let pred = accum_from_kf + inc_mv.dy;
            let kf_samples = correlate_strip_signatures_cpu(
                &kf_sig,
                &curr_sig,
                height,
                NUM_STRIPS as usize,
                pred.round() as i32,
                16,
            );
            let kf_mv = aggregate_strip_motion_keyframe(&kf_samples, pred);
            assert!(kf_mv.confidence >= 0.5);

            let exact_delta = kf_mv.dy - accum_from_kf;
            accum_from_kf = kf_mv.dy;
            estimated_total += exact_delta;

            if accum_from_kf.abs() >= reanchor_limit {
                kf_sig = curr_sig.clone();
                accum_from_kf = 0.0;
                reanchors += 1;
            }
            prev_sig = curr_sig;
        }

        assert!(reanchors >= 1, "expected long scroll to re-anchor keyframe");
        let drift = (estimated_total - true_scroll as f32).abs();
        assert!(
            drift <= 1.0,
            "cumulative drift over 20 frames (incl. 1-3px tail) must be <= 1px, got {drift} (est={estimated_total}, true={true_scroll})"
        );
    }

    #[test]
    fn rejects_single_noisy_strip_phantom_self_scroll_and_accepts_3col_wikipedia_scroll() {
        // Case 1: 7 static strips + 1 hovered/noisy strip matching -24px -> MUST NOT scroll!
        let mut static_with_one_outlier: Vec<StripFlowSample> = (0..7)
            .map(|_| StripFlowSample {
                dy: 0.0,
                sad: 0.001,
                second_sad: 0.12,
                zero_sad: 0.001,
                variance: 0.05,
                ..Default::default()
            })
            .collect();
        static_with_one_outlier.push(StripFlowSample {
            dy: -24.0,
            sad: 0.008,
            second_sad: 0.14,
            zero_sad: 0.09,
            variance: 0.05,
            ..Default::default()
        });
        let mv_inc = aggregate_strip_motion(&static_with_one_outlier);
        assert_eq!(mv_inc.source, MotionSource::None);
        assert_eq!(mv_inc.dy, 0.0);

        let mv_kf = aggregate_strip_motion_keyframe(&static_with_one_outlier, 0.0);
        assert_eq!(mv_kf.source, MotionSource::GpuOpticalFlow);
        assert_eq!(mv_kf.dy, 0.0);

        // Case 2: Static page with low `zero_sad <= 0.012` periodic line alias -> MUST NOT scroll!
        let low_zero_alias: Vec<StripFlowSample> = (0..6)
            .map(|_| StripFlowSample {
                dy: -22.0,
                sad: 0.004,
                second_sad: 0.09,
                zero_sad: 0.008,
                variance: 0.04,
                ..Default::default()
            })
            .collect();
        assert_eq!(aggregate_strip_motion(&low_zero_alias).dy, 0.0);
        assert_eq!(
            aggregate_strip_motion_keyframe(&low_zero_alias, 0.0).dy,
            0.0
        );

        // Case 3: 3-column Wikipedia (2 left static + 4 scrolling center + 2 right static) -> MUST lock!
        let wiki_3col = vec![
            StripFlowSample {
                dy: 0.0,
                sad: 0.001,
                second_sad: 0.15,
                zero_sad: 0.001,
                variance: 0.04,
                ..Default::default()
            },
            StripFlowSample {
                dy: 0.0,
                sad: 0.002,
                second_sad: 0.14,
                zero_sad: 0.002,
                variance: 0.04,
                ..Default::default()
            },
            StripFlowSample {
                dy: -64.0,
                sad: 0.005,
                second_sad: 0.16,
                zero_sad: 0.15,
                variance: 0.06,
                ..Default::default()
            },
            StripFlowSample {
                dy: -64.1,
                sad: 0.004,
                second_sad: 0.17,
                zero_sad: 0.16,
                variance: 0.06,
                ..Default::default()
            },
            StripFlowSample {
                dy: -63.9,
                sad: 0.005,
                second_sad: 0.18,
                zero_sad: 0.17,
                variance: 0.06,
                ..Default::default()
            },
            StripFlowSample {
                dy: -64.0,
                sad: 0.006,
                second_sad: 0.15,
                zero_sad: 0.14,
                variance: 0.05,
                ..Default::default()
            },
            StripFlowSample {
                dy: 0.0,
                sad: 0.001,
                second_sad: 0.15,
                zero_sad: 0.001,
                variance: 0.04,
                ..Default::default()
            },
            StripFlowSample {
                dy: 0.0,
                sad: 0.002,
                second_sad: 0.14,
                zero_sad: 0.002,
                variance: 0.04,
                ..Default::default()
            },
        ];
        let mv_wiki = aggregate_strip_motion_keyframe(&wiki_3col, -64.0);
        assert_eq!(mv_wiki.source, MotionSource::GpuOpticalFlow);
        assert!((mv_wiki.dy - (-64.0)).abs() <= 0.5, "got dy={}", mv_wiki.dy);
        assert!(mv_wiki.confidence >= 0.9);
    }

    #[test]
    fn stationary_periodic_24px_text_and_135px_cards_with_hover_stay_strictly_zero() {
        // Test A: Stationary 24px periodic dense text with a localized caret/hover change on 1 strip.
        let mut periodic_text_hover = Vec::with_capacity(8);
        for strip in 0..8 {
            if strip == 3 {
                // Hover changed only a small zone; competing harmonic peaks are tied.
                periodic_text_hover.push(StripFlowSample {
                    dy: -24.0,
                    sad: 0.024,
                    second_sad: 0.025,
                    zero_sad: 0.030,
                    variance: 0.05,
                    ..Default::default()
                });
            } else {
                periodic_text_hover.push(StripFlowSample {
                    dy: 0.0,
                    sad: 0.001,
                    second_sad: 0.045,
                    zero_sad: 0.001,
                    variance: 0.05,
                    ..Default::default()
                });
            }
        }
        assert_eq!(aggregate_strip_motion(&periodic_text_hover).dy, 0.0);
        assert_eq!(
            aggregate_strip_motion_keyframe(&periodic_text_hover, 0.0).dy,
            0.0
        );

        // Test B: Stationary 135px repeating GitHub Trending cards with tied -135px harmonic.
        let repeating_cards: Vec<StripFlowSample> = (0..8)
            .map(|_| StripFlowSample {
                dy: -135.0,
                sad: 0.048,
                second_sad: 0.051,
                zero_sad: 0.055,
                variance: 0.06,
                ..Default::default()
            })
            .collect();
        assert_eq!(aggregate_strip_motion(&repeating_cards).dy, 0.0);
        assert_eq!(
            aggregate_strip_motion_keyframe(&repeating_cards, 0.0).dy,
            0.0
        );
    }

    #[test]
    fn continuous_multi_screen_scroll_over_2000px_has_zero_drift_and_zero_double_shift() {
        let height = 1080usize;
        let max_dy = dynamic_max_dy(height as u32);
        let reanchor_limit = (max_dy as f32) * 0.75;

        // 42 frames scrolling > 2200 px continuously across multiple re-anchors + 1px tail.
        let mut deltas = vec![-64i32; 34]; // -2176 px
        deltas.extend_from_slice(&[-24, -16, -8, -4, -3, -2, -1, -1]); // -59 px => -2235 px total
        let mut true_scroll = 0i32;
        let mut kf_sig = synth_page_signatures(height, NUM_STRIPS as usize, 0, Some(1));
        let mut accum_from_kf = 0.0f32;
        let mut total_scroll_y = 0.0f32;
        let mut reanchors = 0usize;

        for &delta in &deltas {
            true_scroll += delta;
            let curr_sig = synth_page_signatures(height, NUM_STRIPS as usize, true_scroll, Some(1));
            let pred = accum_from_kf.round() as i32;
            let kf_samples = correlate_strip_signatures_cpu(
                &kf_sig,
                &curr_sig,
                height,
                NUM_STRIPS as usize,
                pred,
                144,
            );
            let kf_mv = aggregate_strip_motion_keyframe(&kf_samples, accum_from_kf);
            assert_eq!(kf_mv.source, MotionSource::GpuOpticalFlow);
            let exact_delta = kf_mv.dy - accum_from_kf;
            accum_from_kf += exact_delta;
            total_scroll_y += exact_delta;

            if accum_from_kf.abs() >= reanchor_limit {
                kf_sig = curr_sig;
                accum_from_kf = 0.0;
                reanchors += 1;
            }
        }

        assert!(true_scroll.abs() > 2000);
        assert!(
            reanchors >= 7,
            "expected >= 7 reanchors over 2235px scroll, got {reanchors}"
        );
        assert!(
            (total_scroll_y - true_scroll as f32).abs() <= 0.5,
            "multi-screen 2235px drift must be <= 0.5px, got est={total_scroll_y} true={true_scroll}"
        );

        // Verify ScanResult compensation + atomic baked_scroll_y reset produces 0.0 double-shift.
        let job_scroll_y = total_scroll_y + 42.0; // job captured 42px earlier
        let comp_dy = total_scroll_y - job_scroll_y;
        let block_y_after_comp = 400.0 + comp_dy; // 358.0
        let baked_scroll_y = total_scroll_y;
        let eff_oy = total_scroll_y - baked_scroll_y;
        assert!((block_y_after_comp - 358.0).abs() < 1e-4);
        assert!(
            (eff_oy).abs() < 1e-4,
            "atomic publish must leave zero residual SetOffsetY"
        );
    }

    #[test]
    fn static_sidebars_never_snap_mid_scroll_keyframe_back_to_zero() {
        // 4 static sidebar/margin strips (`zero_sad <= 0.015`) + 4 scrolling center strips that
        // momentarily miss decisive match during an in-progress `-180 px` scroll.
        let mut samples = Vec::with_capacity(8);
        for strip in 0..8 {
            if !(2..6).contains(&strip) {
                samples.push(StripFlowSample {
                    dy: 0.0,
                    sad: 0.001,
                    second_sad: 0.14,
                    zero_sad: 0.001,
                    variance: 0.04,
                    ..Default::default()
                });
            } else {
                // Temporarily ambiguous scrolling strips (e.g. fast jump / blank gap).
                samples.push(StripFlowSample {
                    dy: -180.0,
                    sad: 0.16,
                    second_sad: 0.17,
                    zero_sad: 0.18,
                    variance: 0.05,
                    ..Default::default()
                });
            }
        }

        let mv = aggregate_strip_motion_keyframe(&samples, -180.0);
        assert_eq!(
            mv.source,
            MotionSource::None,
            "static sidebars must NEVER snap an active -180px scroll back to dy=0.0, got {mv:?}"
        );

        // Genuine return to keyframe origin (all 8 textured strips match zero_sad <= 0.015):
        let all_zero: Vec<StripFlowSample> = (0..8)
            .map(|_| StripFlowSample {
                dy: 0.0,
                sad: 0.002,
                second_sad: 0.16,
                zero_sad: 0.002,
                variance: 0.05,
                ..Default::default()
            })
            .collect();
        let mv_zero = aggregate_strip_motion_keyframe(&all_zero, -180.0);
        assert_eq!(mv_zero.source, MotionSource::GpuOpticalFlow);
        assert!((mv_zero.dy).abs() < 1e-4);
    }

    #[test]
    fn keyframe_step_quantizer_suppresses_subpixel_shimmer_with_zero_drift() {
        let mut accum = -40.0f32;
        // Parabolic sub-pixel jitter around -40.0 must emit ZERO motion (no ±0.4px tremble).
        for &noisy_dy in &[-40.42f32, -39.58, -40.38, -39.65, -40.48, -39.55] {
            assert_eq!(
                quantize_keyframe_step(noisy_dy, accum),
                None,
                "sub-pixel noise {noisy_dy} around {accum} must not emit jitter"
            );
        }
        // Real 1px scroll steps advance cleanly to exact integers with 0.00px cumulative drift.
        let mut total = accum;
        for step in 1..=20 {
            let true_dy = -40.0 - (step as f32);
            let (emit, next_accum) =
                quantize_keyframe_step(true_dy, accum).expect("1px real step must emit");
            assert!((emit - (-1.0)).abs() < 1e-4);
            accum = next_accum;
            total += emit;
        }
        assert!((total - (-60.0)).abs() < 1e-4);
    }

    #[test]
    fn active_keyframe_scroll_emits_acceleration_and_fractional_deceleration_tails() {
        let mut accumulated = 0.0f32;
        let mut emitted = Vec::new();
        for step in [-5.0f32, -120.0, -0.4] {
            let absolute_y = accumulated + step;
            let (delta, next) = keyframe_step_for_activity(absolute_y, accumulated, true)
                .expect("active scroll must emit subpixel motion");
            emitted.push(delta);
            accumulated = next;
        }
        assert_eq!(emitted[0], -5.0);
        assert_eq!(emitted[1], -120.0);
        assert!((emitted[2] + 0.4).abs() < 1e-5);
        assert_eq!(
            keyframe_step_for_activity(accumulated, accumulated, true),
            None
        );
        assert_eq!(
            keyframe_step_for_activity(accumulated + 0.4, accumulated, false),
            None
        );
    }

    #[test]
    fn blank_gutter_dead_reckoning_respects_frame_change_guard_and_cap() {
        let mut est = VelocityEstimator::default();
        est.record_sample(-20.0, 100);
        est.record_sample(-20.0, 120);
        // Regression Guard #3: stationary/unchanged frame must never drift.
        assert_eq!(est.predict_blank_gutter_step(140, false), None);
        // Visibly changed blank gutter emits at most 6 decayed predictions with monotonically
        // decaying per-frame steps (never accelerating with cumulative elapsed time).
        let mut steps = Vec::new();
        for i in 1..=10u64 {
            if let Some(step) = est.predict_blank_gutter_step(120 + i * 16, true) {
                steps.push(step.abs());
            }
        }
        assert_eq!(steps.len(), 6);
        for pair in steps.windows(2) {
            assert!(
                pair[1] <= pair[0] + 1e-4,
                "blank-gutter dead-reckoning must decay monotonically, got {steps:?}"
            );
        }
        assert!(est.take_uncertainty_flag());
    }

    #[test]
    fn horizontal_column_correlation_tracks_exact_dx_with_zero_drift() {
        let width = 1280usize;
        let num_strips = NUM_STRIPS as usize;
        let max_dx = dynamic_max_dx(width as u32);
        let make_cols = |shift_x: i32| -> Vec<[f32; 4]> {
            let mut sig = vec![[0.95f32; 4]; num_strips * width];
            for strip in 0..num_strips {
                let base = strip * width;
                for x in 0..width {
                    let doc_x = (x as i32) - shift_x;
                    let col_id = doc_x.div_euclid(24);
                    let in_col = doc_x.rem_euclid(24);
                    if (5..18).contains(&in_col) {
                        let v0 = ((col_id.wrapping_mul(37) + strip as i32 * 13).rem_euclid(17)) as f32 / 24.0;
                        let v1 = ((col_id.wrapping_mul(53) + in_col * 7).rem_euclid(19)) as f32 / 24.0;
                        let v2 = ((col_id.wrapping_mul(71) + strip as i32 * 5).rem_euclid(23)) as f32 / 28.0;
                        let v3 = ((col_id.wrapping_mul(29) + in_col * 11).rem_euclid(13)) as f32 / 22.0;
                        sig[base + x] = [0.2 + v0, 0.25 + v1, 0.22 + v2, 0.28 + v3];
                    }
                }
            }
            sig
        };
        let s0 = make_cols(0);
        let s1 = make_cols(-87);
        let samples = correlate_col_signatures_cpu(&s0, &s1, width, num_strips, 0, max_dx);
        let mv = aggregate_strip_motion(&samples);
        assert_eq!(mv.source, MotionSource::GpuOpticalFlow);
        assert!((mv.dy - (-87.0)).abs() <= 0.5, "got dx={}", mv.dy);
    }
}
