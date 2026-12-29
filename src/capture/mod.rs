//! Screen capture, hardware scroll tracking, and viewport motion reconciliation.
//!
//! All DXGI Desktop Duplication (`dxgi`) and D3D11 compute shader (`gpu_flow`) calls run on the
//! single capture thread. Motion vectors and dirty rectangles feed [`tracker::ScrollTracker`],
//! which decides between skipping idle frames, scanning localized dirty/scroll ROIs, or firing a
//! full-viewport scan (`ScanFull`).
//!
//! ## Submodules
//! - [`dxgi`]: Zero-flicker `IDXGIOutputDuplication` wrapper with persistent staging textures.
//! - [`gpu_flow`]: 1px 8-strip keyframe-anchored HLSL (`cs_5_0`) optical flow and color sampling.
//! - [`monitors`]: Per-monitor geometry and `PerMonitorAwareV2` DPI enumeration.
//! - [`tracker`]: Document-space block tracking, geometry hysteresis, and gap/frontier reconciliation.
//! - [`win_event`]: Win32 Raw Input wheel/autoscroll (`⇕`) monitor and editable-field exclusions.

pub mod dxgi;
pub mod gpu_flow;
pub mod monitors;
pub mod tracker;
pub mod win_event;
