use std::sync::atomic::{AtomicBool, AtomicI32, Ordering};

use windows::Win32::Foundation::{COLORREF, HWND, LPARAM, LRESULT, WPARAM};
use windows::Win32::Graphics::Gdi::{
    BeginPaint, CreatePen, CreateSolidBrush, DeleteObject, EndPaint, FillRect, HGDIOBJ,
    InvalidateRect, PS_SOLID, Rectangle, SelectObject,
};
use windows::Win32::System::LibraryLoader::GetModuleHandleW;
use windows::Win32::UI::HiDpi::{
    DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2, SetProcessDpiAwarenessContext,
};
use windows::Win32::UI::Input::KeyboardAndMouse::{ReleaseCapture, SetCapture, VK_ESCAPE};
use windows::Win32::UI::WindowsAndMessaging::{
    CreateWindowExW, DefWindowProcW, DestroyWindow, DispatchMessageW, GetMessageW, IDC_CROSS,
    LWA_ALPHA, LoadCursorW, MSG, PostQuitMessage, RegisterClassExW, SW_SHOW,
    SetLayeredWindowAttributes, SetWindowDisplayAffinity, ShowWindow, TranslateMessage,
    WDA_EXCLUDEFROMCAPTURE, WM_DESTROY, WM_KEYDOWN, WM_LBUTTONDOWN, WM_LBUTTONUP, WM_MOUSEMOVE,
    WM_PAINT, WM_RBUTTONDOWN, WNDCLASSEXW, WS_EX_LAYERED, WS_EX_TOOLWINDOW, WS_EX_TOPMOST,
    WS_POPUP, WS_VISIBLE,
};
use windows::core::w;

use crate::capture::monitors::monitor_rect_for_index;
use crate::error::RenderError;
use crate::types::RectF;

static DRAGGING: AtomicBool = AtomicBool::new(false);
static CONFIRMED: AtomicBool = AtomicBool::new(false);
static START_X: AtomicI32 = AtomicI32::new(0);
static START_Y: AtomicI32 = AtomicI32::new(0);
static CURR_X: AtomicI32 = AtomicI32::new(0);
static CURR_Y: AtomicI32 = AtomicI32::new(0);

/// Opens an interactive full-monitor dimmed selection overlay allowing the user to click-and-drag
/// a custom capture ROI (e.g. a manga panel or game dialogue box). Press Esc or right-click to cancel.
/// Returns coordinates relative to `monitor_index`'s physical top-left origin.
pub fn select_screen_region(monitor_index: u32) -> Result<Option<RectF>, RenderError> {
    // SAFETY: Ensures 1:1 physical pixel alignment with DXGI Desktop Duplication.
    unsafe {
        let _ = SetProcessDpiAwarenessContext(DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2);
    }

    DRAGGING.store(false, Ordering::Release);
    CONFIRMED.store(false, Ordering::Release);
    START_X.store(0, Ordering::Release);
    START_Y.store(0, Ordering::Release);
    CURR_X.store(0, Ordering::Release);
    CURR_Y.store(0, Ordering::Release);

    let mon = monitor_rect_for_index(monitor_index);
    let mon_w = (mon.right - mon.left).max(1);
    let mon_h = (mon.bottom - mon.top).max(1);

    let class_name = w!("VeloxRegionSelectorClass");
    // SAFETY: Registers a standard Win32 window class with a crosshair cursor.
    let hinstance = unsafe { GetModuleHandleW(None)? };
    let cursor = unsafe { LoadCursorW(None, IDC_CROSS)? };
    let wc = WNDCLASSEXW {
        cbSize: std::mem::size_of::<WNDCLASSEXW>() as u32,
        lpfnWndProc: Some(selector_wnd_proc),
        hInstance: hinstance.into(),
        hCursor: cursor,
        lpszClassName: class_name,
        ..Default::default()
    };
    // SAFETY: Duplicate class registration is benign.
    unsafe {
        let _ = RegisterClassExW(&wc);
    }

    // SAFETY: Creates a topmost dimmed selection window spanning `monitor_index`.
    let hwnd = unsafe {
        CreateWindowExW(
            WS_EX_LAYERED | WS_EX_TOPMOST | WS_EX_TOOLWINDOW,
            class_name,
            w!("Velox Bölge Seçici"),
            WS_POPUP | WS_VISIBLE,
            mon.left,
            mon.top,
            mon_w,
            mon_h,
            None,
            None,
            Some(hinstance.into()),
            None,
        )?
    };

    // SAFETY: Exclude selector window from DXGI capture and set subtle 42% dark scrim opacity.
    unsafe {
        let _ = SetWindowDisplayAffinity(hwnd, WDA_EXCLUDEFROMCAPTURE);
        SetLayeredWindowAttributes(hwnd, COLORREF(0), 110, LWA_ALPHA)?;
        let _ = ShowWindow(hwnd, SW_SHOW);
    }

    let mut msg = MSG::default();
    // SAFETY: Standard modal Win32 message loop until drag completes or Esc/right-click cancels.
    unsafe {
        while GetMessageW(&mut msg, None, 0, 0).0 > 0 {
            let _ = TranslateMessage(&msg);
            DispatchMessageW(&msg);
        }
    }

    if !CONFIRMED.load(Ordering::Acquire) {
        return Ok(None);
    }

    let x0 = START_X
        .load(Ordering::Acquire)
        .min(CURR_X.load(Ordering::Acquire));
    let y0 = START_Y
        .load(Ordering::Acquire)
        .min(CURR_Y.load(Ordering::Acquire));
    let x1 = START_X
        .load(Ordering::Acquire)
        .max(CURR_X.load(Ordering::Acquire));
    let y1 = START_Y
        .load(Ordering::Acquire)
        .max(CURR_Y.load(Ordering::Acquire));

    let rect = RectF::new(
        x0.max(0) as f32,
        y0.max(0) as f32,
        (x1 - x0).max(0) as f32,
        (y1 - y0).max(0) as f32,
    );

    if rect.width >= 24.0 && rect.height >= 24.0 {
        Ok(rect.clamp_to_bounds(mon_w as f32, mon_h as f32))
    } else {
        Ok(None)
    }
}

#[inline]
fn loword_i32(lparam: LPARAM) -> i32 {
    (lparam.0 as i16) as i32
}

#[inline]
fn hiword_i32(lparam: LPARAM) -> i32 {
    ((lparam.0 >> 16) as i16) as i32
}

unsafe extern "system" fn selector_wnd_proc(
    hwnd: HWND,
    msg: u32,
    wparam: WPARAM,
    lparam: LPARAM,
) -> LRESULT {
    match msg {
        WM_LBUTTONDOWN => {
            let x = loword_i32(lparam);
            let y = hiword_i32(lparam);
            START_X.store(x, Ordering::Release);
            START_Y.store(y, Ordering::Release);
            CURR_X.store(x, Ordering::Release);
            CURR_Y.store(y, Ordering::Release);
            DRAGGING.store(true, Ordering::Release);
            // SAFETY: Captures mouse so drag stays smooth even near monitor edges.
            unsafe {
                let _ = SetCapture(hwnd);
                let _ = InvalidateRect(Some(hwnd), None, false);
            }
            LRESULT(0)
        }
        WM_MOUSEMOVE => {
            if DRAGGING.load(Ordering::Acquire) {
                CURR_X.store(loword_i32(lparam), Ordering::Release);
                CURR_Y.store(hiword_i32(lparam), Ordering::Release);
                // SAFETY: Triggers repaint of selection rectangle.
                unsafe {
                    let _ = InvalidateRect(Some(hwnd), None, false);
                }
            }
            LRESULT(0)
        }
        WM_LBUTTONUP => {
            if DRAGGING.swap(false, Ordering::AcqRel) {
                CURR_X.store(loword_i32(lparam), Ordering::Release);
                CURR_Y.store(hiword_i32(lparam), Ordering::Release);
                CONFIRMED.store(true, Ordering::Release);
                // SAFETY: Releases capture and closes selector modal cleanly.
                unsafe {
                    let _ = ReleaseCapture();
                    let _ = DestroyWindow(hwnd);
                }
            }
            LRESULT(0)
        }
        WM_RBUTTONDOWN => {
            CONFIRMED.store(false, Ordering::Release);
            // SAFETY: Cancels region selection cleanly.
            unsafe {
                let _ = ReleaseCapture();
                let _ = DestroyWindow(hwnd);
            }
            LRESULT(0)
        }
        WM_KEYDOWN => {
            if wparam.0 as u16 == VK_ESCAPE.0 {
                CONFIRMED.store(false, Ordering::Release);
                // SAFETY: Esc cancels region selection cleanly.
                unsafe {
                    let _ = ReleaseCapture();
                    let _ = DestroyWindow(hwnd);
                }
            }
            LRESULT(0)
        }
        WM_PAINT => {
            // SAFETY: Standard GDI BeginPaint/EndPaint drawing dimmed backdrop + blue selection rect.
            unsafe {
                let mut ps = windows::Win32::Graphics::Gdi::PAINTSTRUCT::default();
                let hdc = BeginPaint(hwnd, &mut ps);

                let bg_brush = CreateSolidBrush(COLORREF(0x001E170F)); // deep slate
                FillRect(hdc, &ps.rcPaint, bg_brush);
                let _ = DeleteObject(HGDIOBJ(bg_brush.0));

                if DRAGGING.load(Ordering::Acquire) {
                    let x0 = START_X
                        .load(Ordering::Acquire)
                        .min(CURR_X.load(Ordering::Acquire));
                    let y0 = START_Y
                        .load(Ordering::Acquire)
                        .min(CURR_Y.load(Ordering::Acquire));
                    let x1 = START_X
                        .load(Ordering::Acquire)
                        .max(CURR_X.load(Ordering::Acquire));
                    let y1 = START_Y
                        .load(Ordering::Acquire)
                        .max(CURR_Y.load(Ordering::Acquire));

                    // Royal blue border (#3B82F6 -> BGR 0x00F6823B) with bright tint fill
                    let pen = CreatePen(PS_SOLID, 3, COLORREF(0x00F6823B));
                    let fill = CreateSolidBrush(COLORREF(0x007A4A28));
                    let old_pen = SelectObject(hdc, HGDIOBJ(pen.0));
                    let old_brush = SelectObject(hdc, HGDIOBJ(fill.0));
                    let _ = Rectangle(hdc, x0, y0, x1, y1);
                    let _ = SelectObject(hdc, old_pen);
                    let _ = SelectObject(hdc, old_brush);
                    let _ = DeleteObject(HGDIOBJ(pen.0));
                    let _ = DeleteObject(HGDIOBJ(fill.0));
                }

                let _ = EndPaint(hwnd, &ps);
            }
            LRESULT(0)
        }
        WM_DESTROY => {
            // SAFETY: Exits the modal selector message pump cleanly.
            unsafe { PostQuitMessage(0) };
            LRESULT(0)
        }
        _ => {
            // SAFETY: Default Win32 message handler forwarding.
            unsafe { DefWindowProcW(hwnd, msg, wparam, lparam) }
        }
    }
}
