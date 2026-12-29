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

const HLSL_SOURCE: &str = include_str!("../shaders/motion_and_color.hlsl");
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


mod aggregation;
#[cfg(test)]
mod tests;

pub use self::aggregation::{
    aggregate_strip_motion, aggregate_strip_motion_keyframe, quantize_keyframe_step,
};
use self::aggregation::*;
#[cfg(test)]
pub use self::aggregation::{correlate_col_signatures_cpu, correlate_strip_signatures_cpu};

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

