//! DirectComposition click-through overlay window, renderer, and interactive region selector.
//!
//! ## Thread-Affinity & DPI Invariants
//! - Every Win32 `HWND`, DirectComposition, Direct2D, and DirectWrite object in this module is
//!   created and used strictly on the dedicated UI/render thread.
//! - Direct2D DPI is fixed at `(96.0, 96.0)` while the process runs `PerMonitorAwareV2`, guaranteeing
//!   `1 DIP == 1 physical pixel` across 100%, 125%, 150%, and 200% displays.
//! - Active scrolling shifts the child visual via integer-snapped `SetOffsetX/Y` + `Commit()`
//!   (`< 0.05 ms`, zero Direct2D redraws, zero `Present()` calls).
//!
//! ## Submodules
//! - [`window`]: Transparent click-through topmost `HWND` with `WDA_EXCLUDEFROMCAPTURE` / OBS cloak toggle.
//! - [`renderer`]: Two-visual DirectComposition tree (`root[clip] -> child[scroll]`), DirectWrite auto-fit,
//!   and oval/capsule manga speech-bubble masks.
//! - [`region_selector`]: Interactive `Ctrl+Alt+S` rubber-band monitor region picker.

pub mod region_selector;
pub mod renderer;
pub mod window;
