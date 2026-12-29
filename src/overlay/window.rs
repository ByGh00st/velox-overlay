use windows::Win32::Foundation::{COLORREF, HWND, LPARAM, LRESULT, WPARAM};
use windows::Win32::System::LibraryLoader::GetModuleHandleW;
use windows::Win32::UI::HiDpi::{
    DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2, SetProcessDpiAwarenessContext,
};
use windows::Win32::UI::WindowsAndMessaging::{
    CreateWindowExW, DefWindowProcW, DestroyWindow, DispatchMessageW, HTTRANSPARENT, HWND_TOPMOST,
    LWA_ALPHA, MA_NOACTIVATE, MSG, PM_REMOVE, PeekMessageW, PostQuitMessage, RegisterClassExW,
    SW_SHOWNOACTIVATE, SWP_NOACTIVATE, SWP_NOMOVE, SWP_NOOWNERZORDER, SWP_NOSIZE,
    SetLayeredWindowAttributes, SetWindowDisplayAffinity, SetWindowPos, ShowWindow,
    TranslateMessage, WDA_EXCLUDEFROMCAPTURE, WDA_NONE, WM_DESTROY, WM_MOUSEACTIVATE, WM_NCHITTEST,
    WM_QUIT, WNDCLASSEXW, WS_EX_LAYERED, WS_EX_NOACTIVATE, WS_EX_TOOLWINDOW, WS_EX_TOPMOST,
    WS_EX_TRANSPARENT, WS_POPUP, WS_VISIBLE,
};
use windows::core::w;

use crate::capture::monitors::monitor_rect_for_index;
use crate::error::RenderError;

/// Transparent, click-through, topmost Win32 overlay window isolated from screen capture
/// via `WDA_EXCLUDEFROMCAPTURE` so DXGI Desktop Duplication never captures our own Turkish text.
pub struct OverlayWindow {
    hwnd: HWND,
    width: u32,
    height: u32,
}

impl OverlayWindow {
    /// Creates a transparent click-through overlay window covering the primary monitor (`index = 0`).
    pub fn create_primary() -> Result<Self, RenderError> {
        Self::create_for_monitor(0)
    }

    /// Creates a PerMonitorV2-aligned, click-through topmost `HWND` covering `monitor_index` with `WDA_EXCLUDEFROMCAPTURE`.
    pub fn create_for_monitor(monitor_index: u32) -> Result<Self, RenderError> {
        // Ensure 1:1 physical pixel alignment with DXGI Desktop Duplication on 125%/150%/200%
        // scaled displays and mixed-DPI dual-monitor desktops.
        // SAFETY: Process-wide idempotent DPI awareness declaration; safe to call before HWND creation.
        unsafe {
            let _ = SetProcessDpiAwarenessContext(DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2);
        }

        let monitor_rect = monitor_rect_for_index(monitor_index);
        let x = monitor_rect.left;
        let y = monitor_rect.top;
        let width = (monitor_rect.right - monitor_rect.left).max(1);
        let height = (monitor_rect.bottom - monitor_rect.top).max(1);

        let class_name = w!("VeloxOverlayWindowClass");
        // SAFETY: Registers a standard Win32 window class with our static WndProc.
        let hinstance = unsafe { GetModuleHandleW(None)? };
        let wc = WNDCLASSEXW {
            cbSize: std::mem::size_of::<WNDCLASSEXW>() as u32,
            lpfnWndProc: Some(overlay_wnd_proc),
            hInstance: hinstance.into(),
            lpszClassName: class_name,
            ..Default::default()
        };
        // SAFETY: `wc` is properly sized and initialized; duplicate registration is benign.
        unsafe {
            let _ = RegisterClassExW(&wc);
        }

        // Extended styles:
        // - `WS_EX_LAYERED | WS_EX_TRANSPARENT`: REQUIRED pair on Windows 10/11 for true kernel-level
        //   mouse click-through. `SetLayeredWindowAttributes(..., 255, LWA_ALPHA)` MUST be called
        //   immediately after creation; otherwise Windows leaves layered windows at alpha=0 (invisible)!
        // - `WS_EX_NOACTIVATE | WS_EX_TOPMOST | WS_EX_TOOLWINDOW`: never steals focus, stays above
        //   borderless fullscreen windows, and stays hidden from Alt+Tab.
        let ex_style =
            WS_EX_LAYERED | WS_EX_TRANSPARENT | WS_EX_TOPMOST | WS_EX_NOACTIVATE | WS_EX_TOOLWINDOW;

        // SAFETY: Creates a borderless click-through topmost HWND covering `monitor_index`'s physical rect.
        // Ownership transfers to `OverlayWindow` and is deterministically destroyed in `Drop`.
        let hwnd = unsafe {
            CreateWindowExW(
                ex_style,
                class_name,
                w!("Velox Overlay"),
                WS_POPUP | WS_VISIBLE,
                x,
                y,
                width,
                height,
                None,
                None,
                Some(hinstance.into()),
                None,
            )?
        };

        // CRITICAL INVARIANT 1: Make the layered window opaque to DWM composition (`alpha = 255`)
        // so DirectComposition premultiplied-alpha pixels render visibly while staying click-through.
        // CRITICAL INVARIANT 2: Exclude this overlay HWND from DXGI/WGC capture to prevent
        // self-OCR feedback loops and flicker.
        // SAFETY: `hwnd` is a valid top-level window owned by the current process.
        unsafe {
            SetLayeredWindowAttributes(hwnd, COLORREF(0), 255, LWA_ALPHA)?;
            SetWindowDisplayAffinity(hwnd, WDA_EXCLUDEFROMCAPTURE)
                .map_err(RenderError::ExcludeFromCaptureFailed)?;
            let _ = ShowWindow(hwnd, SW_SHOWNOACTIVATE);
        }

        tracing::info!(
            width,
            height,
            "overlay HWND created with WDA_EXCLUDEFROMCAPTURE active"
        );

        Ok(Self {
            hwnd,
            width: width as u32,
            height: height as u32,
        })
    }

    /// Returns the native Win32 window handle owned by this overlay.
    pub fn hwnd(&self) -> HWND {
        self.hwnd
    }

    /// Returns the physical `(width, height)` pixel dimensions of the overlay window.
    pub fn dimensions(&self) -> (u32, u32) {
        (self.width, self.height)
    }

    /// Toggles Windows display affinity between `WDA_NONE` (visible in Discord, OBS, and
    /// screenshots) and `WDA_EXCLUDEFROMCAPTURE` (hidden from capture, visible only on monitor).
    /// Returns `true` iff `SetWindowDisplayAffinity` succeeded.
    pub fn set_capture_visible(&self, visible_in_capture: bool) -> bool {
        if self.hwnd.0.is_null() {
            return false;
        }
        let affinity = if visible_in_capture {
            WDA_NONE
        } else {
            WDA_EXCLUDEFROMCAPTURE
        };
        // SAFETY: `self.hwnd` is a valid top-level window owned by the calling UI thread.
        unsafe {
            match SetWindowDisplayAffinity(self.hwnd, affinity) {
                Ok(()) => true,
                Err(err) => {
                    tracing::warn!(
                        visible_in_capture,
                        error = %err,
                        "SetWindowDisplayAffinity update failed"
                    );
                    false
                }
            }
        }
    }

    /// Re-asserts `HWND_TOPMOST` z-order without stealing focus so borderless fullscreen
    /// games and fullscreen video players cannot push the translation overlay behind them.
    pub fn assert_topmost(&self) {
        if self.hwnd.0.is_null() {
            return;
        }
        // SAFETY: Valid owned top-level overlay HWND; `SWP_NOACTIVATE` prevents focus theft.
        unsafe {
            let _ = SetWindowPos(
                self.hwnd,
                Some(HWND_TOPMOST),
                0,
                0,
                0,
                0,
                SWP_NOMOVE | SWP_NOSIZE | SWP_NOACTIVATE | SWP_NOOWNERZORDER,
            );
        }
    }

    /// Drains pending Win32 messages without blocking the VSync render loop.
    /// Returns `false` when `WM_QUIT` has been received.
    pub fn pump_messages(&self) -> bool {
        let mut msg = MSG::default();
        loop {
            // SAFETY: Standard non-blocking Win32 message dispatch.
            let has_msg = unsafe { PeekMessageW(&mut msg, None, 0, 0, PM_REMOVE) };
            if !has_msg.as_bool() {
                return true;
            }
            if msg.message == WM_QUIT {
                return false;
            }
            // SAFETY: Dispatches retrieved message to its registered window procedure.
            unsafe {
                let _ = TranslateMessage(&msg);
                DispatchMessageW(&msg);
            }
        }
    }
}

impl Drop for OverlayWindow {
    fn drop(&mut self) {
        if !self.hwnd.0.is_null() {
            // SAFETY: Destroys the owned overlay HWND on teardown.
            unsafe {
                let _ = DestroyWindow(self.hwnd);
            }
        }
    }
}

unsafe extern "system" fn overlay_wnd_proc(
    hwnd: HWND,
    msg: u32,
    wparam: WPARAM,
    lparam: LPARAM,
) -> LRESULT {
    match msg {
        WM_NCHITTEST => LRESULT(HTTRANSPARENT as isize),
        WM_MOUSEACTIVATE => LRESULT(MA_NOACTIVATE as isize),
        WM_DESTROY => {
            // SAFETY: Signals the UI thread message loop to exit cleanly.
            unsafe { PostQuitMessage(0) };
            LRESULT(0)
        }
        _ => {
            // SAFETY: Standard default window procedure forwarding.
            unsafe { DefWindowProcW(hwnd, msg, wparam, lparam) }
        }
    }
}
