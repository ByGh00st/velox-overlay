use std::mem::size_of;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicI32, AtomicIsize, AtomicU64, Ordering};
use std::thread::{self, JoinHandle};

use windows::Win32::Foundation::{HWND, LPARAM, LRESULT, RECT, WPARAM};
use windows::Win32::Graphics::Gdi::ClientToScreen;
use windows::Win32::System::Com::{
    CLSCTX_INPROC_SERVER, COINIT_APARTMENTTHREADED, CoCreateInstance, CoInitializeEx,
    CoUninitialize,
};
use windows::Win32::System::LibraryLoader::GetModuleHandleW;
use windows::Win32::System::SystemInformation::GetTickCount64;
use windows::Win32::UI::Accessibility::{
    CUIAutomation, HWINEVENTHOOK, IUIAutomation, IUIAutomationValuePattern, SetWinEventHook,
    UIA_DocumentControlTypeId as UIA_DOCUMENT_CONTROL_TYPE_ID,
    UIA_EditControlTypeId as UIA_EDIT_CONTROL_TYPE_ID, UIA_TextPatternId,
    UIA_ValueIsReadOnlyPropertyId, UIA_ValuePatternId, UnhookWinEvent,
};
use windows::Win32::UI::Input::KeyboardAndMouse::{
    GetAsyncKeyState, VK_DOWN, VK_END, VK_ESCAPE, VK_HOME, VK_LBUTTON, VK_LEFT, VK_MBUTTON,
    VK_NEXT, VK_PRIOR, VK_RIGHT, VK_SHIFT, VK_SPACE, VK_UP,
};
use windows::Win32::UI::Input::{
    GetRawInputData, HRAWINPUT, RAWINPUT, RAWINPUTDEVICE, RAWINPUTHEADER, RID_INPUT,
    RIDEV_INPUTSINK, RIM_TYPEKEYBOARD, RIM_TYPEMOUSE, RegisterRawInputDevices,
};
use windows::Win32::UI::WindowsAndMessaging::{
    CreateWindowExW, DefWindowProcW, DestroyWindow, DispatchMessageW, EVENT_OBJECT_FOCUS,
    EVENT_OBJECT_LOCATIONCHANGE, EVENT_SYSTEM_SCROLLINGEND, EVENT_SYSTEM_SCROLLINGSTART,
    GUITHREADINFO, GetCursorPos, GetForegroundWindow, GetGUIThreadInfo, GetMessageW, GetWindowRect,
    GetWindowThreadProcessId, HWND_MESSAGE, KillTimer, MSG, OBJID_WINDOW, PostThreadMessageW,
    RI_MOUSE_HWHEEL, RI_MOUSE_LEFT_BUTTON_DOWN, RI_MOUSE_LEFT_BUTTON_UP,
    RI_MOUSE_MIDDLE_BUTTON_DOWN, RI_MOUSE_MIDDLE_BUTTON_UP, RI_MOUSE_RIGHT_BUTTON_DOWN,
    RI_MOUSE_WHEEL, RegisterClassW, SetTimer, TranslateMessage, WINDOW_EX_STYLE, WINDOW_STYLE,
    WINEVENT_OUTOFCONTEXT, WINEVENT_SKIPOWNPROCESS, WM_INPUT, WM_QUIT, WM_TIMER, WNDCLASSW,
};
use windows::core::w;

use crate::types::{MotionSource, MotionVector};

static ACCUM_DX: AtomicI32 = AtomicI32::new(0);
static ACCUM_DY: AtomicI32 = AtomicI32::new(0);
static LAST_HWND: AtomicIsize = AtomicIsize::new(0);
static LAST_X: AtomicI32 = AtomicI32::new(i32::MIN);
static LAST_Y: AtomicI32 = AtomicI32::new(i32::MIN);
/// Monotonic `GetTickCount64()` timestamp of the last real user scroll input (mouse wheel,
/// Precision Touchpad scroll, scrollbar thumb drag, or PageUp/PageDown/Arrow/Space key).
static LAST_SCROLL_INPUT_TICK: AtomicU64 = AtomicU64::new(0);
static LAST_HSCROLL_INPUT_TICK: AtomicU64 = AtomicU64::new(0);
static RAW_INPUT_ACTIVE: AtomicBool = AtomicBool::new(false);
/// Browser middle-click autoscroll (`⇕`) state machine: armed on quick middle-button tap,
/// sustained while motion continues, and disarmed immediately on L/R/2nd-M click, Esc,
/// long-hold release, window switch, or prolonged inactivity.
static AUTOSCROLL_ARMED: AtomicBool = AtomicBool::new(false);
static AUTOSCROLL_DOWN_TICK: AtomicU64 = AtomicU64::new(0);
static LAST_AUTOSCROLL_ACTIVITY_TICK: AtomicU64 = AtomicU64::new(0);

const HID_USAGE_PAGE_GENERIC: u16 = 0x01;
const HID_USAGE_GENERIC_MOUSE: u16 = 0x02;
const HID_USAGE_GENERIC_KEYBOARD: u16 = 0x06;
const EDIT_PEEK_TIMER: usize = 0x5645;
const EDIT_PEEK_MS: u32 = 2_800;

static INTERACTION_VERSION: AtomicU64 = AtomicU64::new(0);
static FOCUS_RECT_ACTIVE: AtomicBool = AtomicBool::new(false);
static FOCUS_RECT: [AtomicI32; 4] = [
    AtomicI32::new(0),
    AtomicI32::new(0),
    AtomicI32::new(0),
    AtomicI32::new(0),
];
static TRANSIENT_RECT_ACTIVE: AtomicBool = AtomicBool::new(false);
static TRANSIENT_RECT: [AtomicI32; 4] = [
    AtomicI32::new(0),
    AtomicI32::new(0),
    AtomicI32::new(0),
    AtomicI32::new(0),
];
static FOCUS_REFRESH_PENDING: AtomicBool = AtomicBool::new(false);
static LAST_CLICK_X: AtomicI32 = AtomicI32::new(i32::MIN);
static LAST_CLICK_Y: AtomicI32 = AtomicI32::new(i32::MIN);
static LEFT_DOWN_X: AtomicI32 = AtomicI32::new(i32::MIN);
static LEFT_DOWN_Y: AtomicI32 = AtomicI32::new(i32::MIN);
static LEFT_DOWN_ACTIVE: AtomicBool = AtomicBool::new(false);
static LAST_CLICK_TICK: AtomicU64 = AtomicU64::new(0);

/// Listens to Win32 `EVENT_OBJECT_LOCATIONCHANGE` events (foreground window dragging) and
/// passive Win32 Raw Input `RI_MOUSE_WHEEL` / `RI_MOUSE_HWHEEL` events (zero global hooks,
/// zero cursor latency) so overlay tracking responds instantly to real user motion while
/// eliminating self-scroll feedback loops in `visible_in_capture` mode.
pub struct WinEventMotionMonitor {
    thread_id: u32,
    handle: Option<JoinHandle<()>>,
    running: Arc<AtomicBool>,
}

/// Resets process-global foreground motion state so Stop -> Start restarts never carry a
/// stale 1-frame jump delta from a previous overlay session.
fn reset_motion_state() {
    ACCUM_DX.store(0, Ordering::Release);
    ACCUM_DY.store(0, Ordering::Release);
    LAST_HWND.store(0, Ordering::Release);
    LAST_X.store(i32::MIN, Ordering::Release);
    LAST_Y.store(i32::MIN, Ordering::Release);
    LAST_SCROLL_INPUT_TICK.store(0, Ordering::Release);
    LAST_HSCROLL_INPUT_TICK.store(0, Ordering::Release);
    RAW_INPUT_ACTIVE.store(false, Ordering::Release);
    AUTOSCROLL_ARMED.store(false, Ordering::Release);
    AUTOSCROLL_DOWN_TICK.store(0, Ordering::Release);
    LAST_AUTOSCROLL_ACTIVITY_TICK.store(0, Ordering::Release);
    clear_interaction_state();
    LAST_CLICK_X.store(i32::MIN, Ordering::Release);
    LAST_CLICK_Y.store(i32::MIN, Ordering::Release);
    LEFT_DOWN_ACTIVE.store(false, Ordering::Release);
    LAST_CLICK_TICK.store(0, Ordering::Release);
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct InteractionSnapshot {
    pub version: u64,
    pub rects: [(i32, i32, i32, i32); 2],
    pub active: [bool; 2],
}

/// Reads the latest lock-free snapshot of focused editable/selection exclusion rectangles from the WinEvent thread.
pub fn interaction_snapshot() -> InteractionSnapshot {
    InteractionSnapshot {
        version: INTERACTION_VERSION.load(Ordering::Acquire),
        rects: std::array::from_fn(|i| {
            let src = if i == 0 { &FOCUS_RECT } else { &TRANSIENT_RECT };
            (
                src[0].load(Ordering::Acquire),
                src[1].load(Ordering::Acquire),
                src[2].load(Ordering::Acquire),
                src[3].load(Ordering::Acquire),
            )
        }),
        active: [
            FOCUS_RECT_ACTIVE.load(Ordering::Acquire),
            TRANSIENT_RECT_ACTIVE.load(Ordering::Acquire),
        ],
    }
}

fn store_interaction_rect(dst: &[AtomicI32; 4], active: &AtomicBool, rect: Option<RECT>) {
    let values = rect.map(|r| (r.left, r.top, r.right, r.bottom));
    let old = (
        dst[0].load(Ordering::Acquire),
        dst[1].load(Ordering::Acquire),
        dst[2].load(Ordering::Acquire),
        dst[3].load(Ordering::Acquire),
    );
    let was_active = active.load(Ordering::Acquire);
    if values.is_some_and(|v| v.0 < v.2 && v.1 < v.3) {
        let (l, t, r, b) = values.unwrap();
        for (slot, value) in dst.iter().zip([l, t, r, b]) {
            slot.store(value, Ordering::Release);
        }
        active.store(true, Ordering::Release);
        if !was_active || old != (l, t, r, b) {
            INTERACTION_VERSION.fetch_add(1, Ordering::AcqRel);
        }
    } else if was_active {
        active.store(false, Ordering::Release);
        INTERACTION_VERSION.fetch_add(1, Ordering::AcqRel);
    }
}

fn clear_interaction_state() {
    store_interaction_rect(&FOCUS_RECT, &FOCUS_RECT_ACTIVE, None);
    store_interaction_rect(&TRANSIENT_RECT, &TRANSIENT_RECT_ACTIVE, None);
}

fn rect_around(x: i32, y: i32, half_w: i32, half_h: i32) -> RECT {
    RECT {
        left: x - half_w,
        top: y - half_h,
        right: x + half_w,
        bottom: y + half_h,
    }
}

fn set_transient_peek(x: i32, y: i32, half_w: i32, half_h: i32, hwnd: HWND) {
    store_interaction_rect(
        &TRANSIENT_RECT,
        &TRANSIENT_RECT_ACTIVE,
        Some(rect_around(x, y, half_w, half_h)),
    );
    // One-shot timeout: there is no timer/polling while the desktop is idle.
    unsafe {
        let _ = SetTimer(Some(hwnd), EDIT_PEEK_TIMER, EDIT_PEEK_MS, None);
    }
}

/// Pure deterministic middle-click autoscroll state transition driven by raw mouse button flags.
fn handle_raw_mouse_button_flags(btn_flags: u16, now_tick: u64) {
    let wheel_mask = (RI_MOUSE_WHEEL | RI_MOUSE_HWHEEL) as u16;
    if (btn_flags & wheel_mask) != 0 {
        LAST_SCROLL_INPUT_TICK.store(now_tick, Ordering::Release);
    }
    // SAFETY: Read-only Win32 key-state query; MSB (`0x8000`) indicates Shift is held.
    let shift_held =
        (unsafe { GetAsyncKeyState(i32::from(VK_SHIFT.0)) } as u16 & 0x8000) != 0;
    if (btn_flags & RI_MOUSE_HWHEEL as u16) != 0
        || ((btn_flags & RI_MOUSE_WHEEL as u16) != 0 && shift_held)
    {
        LAST_HSCROLL_INPUT_TICK.store(now_tick, Ordering::Release);
    }

    let mdown = (btn_flags & RI_MOUSE_MIDDLE_BUTTON_DOWN as u16) != 0;
    let mup = (btn_flags & RI_MOUSE_MIDDLE_BUTTON_UP as u16) != 0;
    let cancel_click =
        (btn_flags & (RI_MOUSE_LEFT_BUTTON_DOWN | RI_MOUSE_RIGHT_BUTTON_DOWN) as u16) != 0;

    if cancel_click {
        AUTOSCROLL_ARMED.store(false, Ordering::Release);
    } else if mdown {
        let was_armed = AUTOSCROLL_ARMED.load(Ordering::Acquire);
        if was_armed {
            // Second middle click dismisses browser autoscroll.
            AUTOSCROLL_ARMED.store(false, Ordering::Release);
        } else {
            AUTOSCROLL_DOWN_TICK.store(now_tick, Ordering::Release);
            LAST_AUTOSCROLL_ACTIVITY_TICK.store(now_tick, Ordering::Release);
            AUTOSCROLL_ARMED.store(true, Ordering::Release);
            LAST_SCROLL_INPUT_TICK.store(now_tick, Ordering::Release);
        }
    } else if mup && AUTOSCROLL_ARMED.load(Ordering::Acquire) {
        // Hold-and-drag middle autoscroll (>= 450 ms hold) ends when the button is released;
        // a quick tap (< 450 ms) keeps toggle-autoscroll active until clicked/escaped.
        let down_at = AUTOSCROLL_DOWN_TICK.load(Ordering::Acquire);
        if down_at != 0 && now_tick.saturating_sub(down_at) >= 450 {
            AUTOSCROLL_ARMED.store(false, Ordering::Release);
        }
    }
}

#[inline]
fn record_scroll_input_now() {
    // SAFETY: `GetTickCount64` is a thread-safe monotonic Win32 millisecond timer.
    let now = unsafe { GetTickCount64() };
    LAST_SCROLL_INPUT_TICK.store(now, Ordering::Release);
}

fn is_editing_key(vk: u16) -> bool {
    matches!(vk, 0x08 | 0x20 | 0x2E | 0x30..=0x5A | 0x60..=0x69 | 0xBA..=0xE2)
}

fn is_drag_selection(start_x: i32, start_y: i32, x: i32, y: i32) -> bool {
    start_x.abs_diff(x) > 6 || start_y.abs_diff(y) > 6
}

fn focused_editable_rect(automation: &IUIAutomation) -> Option<RECT> {
    // UIA is queried only after a click, keyboard edit, or focus-change event.
    unsafe {
        let element = automation.GetFocusedElement().ok()?;
        let control_type = element.CurrentControlType().ok()?;
        let focusable = element.CurrentIsKeyboardFocusable().ok()?.as_bool();
        if !focusable {
            return None;
        }

        let value_read_only = element
            .GetCurrentPatternAs::<IUIAutomationValuePattern>(UIA_ValuePatternId)
            .ok()
            .and_then(|pattern| pattern.CurrentIsReadOnly().ok())
            .map(|ro| ro.as_bool());
        let editable = match control_type {
            UIA_EDIT_CONTROL_TYPE_ID => value_read_only != Some(true),
            UIA_DOCUMENT_CONTROL_TYPE_ID => {
                let read_only = element
                    .GetCurrentPropertyValue(UIA_ValueIsReadOnlyPropertyId)
                    .ok()
                    .and_then(|v| {
                        // SAFETY: The property is UIA_IsReadOnly and the returned VARIANT is
                        // consumed only when its tag identifies VT_BOOL.
                        let inner = &*v.Anonymous.Anonymous;
                        (inner.vt == windows::Win32::System::Variant::VT_BOOL)
                            .then_some(inner.Anonymous.boolVal.0 != 0)
                    });
                read_only == Some(false) && element.GetCurrentPattern(UIA_TextPatternId).is_ok()
            }
            _ => value_read_only == Some(false),
        };
        if !editable {
            return None;
        }
        let rect = element.CurrentBoundingRectangle().ok()?;
        (rect.left < rect.right && rect.top < rect.bottom).then_some(rect)
    }
}

fn focused_caret_rect() -> Option<RECT> {
    unsafe {
        let fg = GetForegroundWindow();
        if fg.0.is_null() {
            return None;
        }
        let thread_id = GetWindowThreadProcessId(fg, None);
        if thread_id == 0 {
            return None;
        }
        let mut info = GUITHREADINFO {
            cbSize: size_of::<GUITHREADINFO>() as u32,
            ..Default::default()
        };
        GetGUIThreadInfo(thread_id, &mut info).ok()?;
        if info.hwndCaret.0.is_null()
            || info.rcCaret.left == info.rcCaret.right
            || info.rcCaret.top == info.rcCaret.bottom
        {
            return None;
        }
        let mut top_left = windows::Win32::Foundation::POINT {
            x: info.rcCaret.left,
            y: info.rcCaret.top,
        };
        let mut bottom_right = windows::Win32::Foundation::POINT {
            x: info.rcCaret.right,
            y: info.rcCaret.bottom,
        };
        ClientToScreen(info.hwndCaret, &mut top_left)
            .as_bool()
            .then_some(())?;
        ClientToScreen(info.hwndCaret, &mut bottom_right)
            .as_bool()
            .then_some(())?;
        Some(RECT {
            left: top_left.x,
            top: top_left.y,
            right: bottom_right.x,
            bottom: bottom_right.y,
        })
    }
}

fn refresh_focus_state(automation: Option<&IUIAutomation>, sink_hwnd: HWND) {
    let rect = automation.and_then(focused_editable_rect);
    store_interaction_rect(&FOCUS_RECT, &FOCUS_RECT_ACTIVE, rect);
    if rect.is_none() {
        // Non-UIA canvas/editor fallback: keep the click/caret neighborhood briefly visible.
        if let Some(caret) = focused_caret_rect() {
            let x = (caret.left + caret.right) / 2;
            let y = (caret.top + caret.bottom) / 2;
            set_transient_peek(x, y, 180, 52, sink_hwnd);
        }
    }
}

#[inline]
fn any_scroll_key_or_drag_pressed() -> bool {
    const KEYS: [u16; 9] = [
        VK_LBUTTON.0,
        VK_MBUTTON.0,
        VK_PRIOR.0,
        VK_NEXT.0,
        VK_UP.0,
        VK_DOWN.0,
        VK_HOME.0,
        VK_END.0,
        VK_SPACE.0,
    ];
    for vk in KEYS {
        // SAFETY: Read-only Win32 key-state query; MSB (`0x8000`) indicates currently pressed.
        if (unsafe { GetAsyncKeyState(i32::from(vk)) } as u16 & 0x8000) != 0 {
            return true;
        }
    }
    false
}

unsafe extern "system" fn raw_input_wnd_proc(
    hwnd: HWND,
    msg: u32,
    wparam: WPARAM,
    lparam: LPARAM,
) -> LRESULT {
    if msg == WM_TIMER && wparam.0 == EDIT_PEEK_TIMER {
        unsafe {
            let _ = KillTimer(Some(hwnd), EDIT_PEEK_TIMER);
        }
        store_interaction_rect(&TRANSIENT_RECT, &TRANSIENT_RECT_ACTIVE, None);
        return LRESULT(0);
    }
    if msg == WM_INPUT {
        let mut buf = [0u8; 64];
        let mut size = buf.len() as u32;
        // SAFETY: Reads fixed-size mouse RAWINPUT struct into a stack buffer.
        let read = unsafe {
            GetRawInputData(
                HRAWINPUT(lparam.0 as *mut core::ffi::c_void),
                RID_INPUT,
                Some(buf.as_mut_ptr().cast()),
                &mut size,
                size_of::<RAWINPUTHEADER>() as u32,
            )
        };
        if read != u32::MAX && (read as usize) >= size_of::<RAWINPUTHEADER>() {
            // SAFETY: `read` bytes were populated by `GetRawInputData` with valid `RAWINPUT`.
            let raw = unsafe { std::ptr::read_unaligned(buf.as_ptr().cast::<RAWINPUT>()) };
            if raw.header.dwType == RIM_TYPEMOUSE.0 {
                // SAFETY: `dwType == RIM_TYPEMOUSE` guarantees `raw.data.mouse` is active.
                let btn_flags = unsafe { raw.data.mouse.Anonymous.Anonymous.usButtonFlags };
                // SAFETY: Thread-safe monotonic Win32 millisecond timer.
                let now_tick = unsafe { GetTickCount64() };
                if btn_flags != 0 {
                    handle_raw_mouse_button_flags(btn_flags, now_tick);
                }
                let left_down = btn_flags & RI_MOUSE_LEFT_BUTTON_DOWN as u16 != 0;
                let left_up = btn_flags & RI_MOUSE_LEFT_BUTTON_UP as u16 != 0;
                if left_down || left_up || LEFT_DOWN_ACTIVE.load(Ordering::Acquire) {
                    let mut point = windows::Win32::Foundation::POINT::default();
                    if unsafe { GetCursorPos(&mut point) }.is_ok() {
                        if left_down {
                            let prev_x = LAST_CLICK_X.load(Ordering::Acquire);
                            let prev_y = LAST_CLICK_Y.load(Ordering::Acquire);
                            let prev_tick = LAST_CLICK_TICK.load(Ordering::Acquire);
                            let double_click = prev_tick != 0
                                && now_tick.saturating_sub(prev_tick) <= 500
                                && prev_x.abs_diff(point.x) <= 6
                                && prev_y.abs_diff(point.y) <= 6;
                            LEFT_DOWN_X.store(point.x, Ordering::Release);
                            LEFT_DOWN_Y.store(point.y, Ordering::Release);
                            LEFT_DOWN_ACTIVE.store(true, Ordering::Release);
                            LAST_CLICK_X.store(point.x, Ordering::Release);
                            LAST_CLICK_Y.store(point.y, Ordering::Release);
                            LAST_CLICK_TICK.store(now_tick, Ordering::Release);
                            FOCUS_REFRESH_PENDING.store(true, Ordering::Release);
                            store_interaction_rect(&TRANSIENT_RECT, &TRANSIENT_RECT_ACTIVE, None);
                            if double_click {
                                set_transient_peek(point.x, point.y, 12, 12, hwnd);
                            }
                        }
                        let down_x = LEFT_DOWN_X.load(Ordering::Acquire);
                        let down_y = LEFT_DOWN_Y.load(Ordering::Acquire);
                        if LEFT_DOWN_ACTIVE.load(Ordering::Acquire)
                            && down_x != i32::MIN
                            && is_drag_selection(down_x, down_y, point.x, point.y)
                        {
                            if down_x.abs_diff(point.x) > down_y.abs_diff(point.y) {
                                LAST_HSCROLL_INPUT_TICK.store(now_tick, Ordering::Release);
                            }
                            set_transient_peek(down_x, down_y, 12, 12, hwnd);
                        }
                        if left_up {
                            LEFT_DOWN_ACTIVE.store(false, Ordering::Release);
                        }
                    }
                }
            } else if raw.header.dwType == RIM_TYPEKEYBOARD.0 {
                // SAFETY: `dwType == RIM_TYPEKEYBOARD` guarantees the RAWKEYBOARD union member.
                let key = unsafe { raw.data.keyboard };
                if key.Flags & 0x0001 == 0
                    && (key.VKey == VK_LEFT.0 || key.VKey == VK_RIGHT.0)
                {
                    // SAFETY: Thread-safe monotonic Win32 millisecond timer.
                    let now_tick = unsafe { GetTickCount64() };
                    LAST_HSCROLL_INPUT_TICK.store(now_tick, Ordering::Release);
                    LAST_SCROLL_INPUT_TICK.store(now_tick, Ordering::Release);
                }
                if key.Flags & 0x0001 == 0 && is_editing_key(key.VKey) {
                    let mut point = windows::Win32::Foundation::POINT::default();
                    let mut x = LAST_CLICK_X.load(Ordering::Acquire);
                    let mut y = LAST_CLICK_Y.load(Ordering::Acquire);
                    if (x == i32::MIN || y == i32::MIN)
                        && unsafe { GetCursorPos(&mut point) }.is_ok()
                    {
                        x = point.x;
                        y = point.y;
                    }
                    if x != i32::MIN && y != i32::MIN {
                        set_transient_peek(x, y, 180, 52, hwnd);
                    }
                    FOCUS_REFRESH_PENDING.store(true, Ordering::Release);
                }
            }
        }
        return LRESULT(0);
    }
    // SAFETY: Standard fallback message handler for our message-only window.
    unsafe { DefWindowProcW(hwnd, msg, wparam, lparam) }
}

fn create_raw_input_sink_window() -> Option<HWND> {
    // SAFETY: Registers a lightweight process-local message-only window class and subscribes
    // passively to mouse and keyboard Raw Input (`RIDEV_INPUTSINK`).
    unsafe {
        let hinstance = GetModuleHandleW(None).ok()?;
        let class_name = w!("VeloxRawScrollSink");
        let wc = WNDCLASSW {
            lpfnWndProc: Some(raw_input_wnd_proc),
            hInstance: hinstance.into(),
            lpszClassName: class_name,
            ..Default::default()
        };
        let _ = RegisterClassW(&wc);
        let hwnd = CreateWindowExW(
            WINDOW_EX_STYLE(0),
            class_name,
            w!(""),
            WINDOW_STYLE(0),
            0,
            0,
            0,
            0,
            Some(HWND_MESSAGE),
            None,
            Some(hinstance.into()),
            None,
        )
        .ok()?;

        let devices = [
            RAWINPUTDEVICE {
                usUsagePage: HID_USAGE_PAGE_GENERIC,
                usUsage: HID_USAGE_GENERIC_MOUSE,
                dwFlags: RIDEV_INPUTSINK,
                hwndTarget: hwnd,
            },
            RAWINPUTDEVICE {
                usUsagePage: HID_USAGE_PAGE_GENERIC,
                usUsage: HID_USAGE_GENERIC_KEYBOARD,
                dwFlags: RIDEV_INPUTSINK,
                hwndTarget: hwnd,
            },
        ];
        if RegisterRawInputDevices(&devices, size_of::<RAWINPUTDEVICE>() as u32).is_err() {
            let _ = DestroyWindow(hwnd);
            return None;
        }
        RAW_INPUT_ACTIVE.store(true, Ordering::Release);
        Some(hwnd)
    }
}

impl WinEventMotionMonitor {
    /// Spawns the background WinEvent / Raw Input message pump monitoring scroll wheels, autoscroll, and focus rects.
    pub fn start(running: Arc<AtomicBool>) -> Self {
        reset_motion_state();
        let (tx, rx) = crossbeam_channel::bounded::<u32>(1);
        let run_clone = Arc::clone(&running);

        let handle = thread::Builder::new()
            .name("velox-winevent".to_string())
            .spawn(move || {
                // Initialize COM once on the event thread. UIA calls only happen in response to
                // input/focus events; the thread blocks in GetMessage while idle.
                let com_initialized =
                    unsafe { CoInitializeEx(None, COINIT_APARTMENTTHREADED) }.is_ok();
                let automation: Option<IUIAutomation> =
                    unsafe { CoCreateInstance(&CUIAutomation, None, CLSCTX_INPROC_SERVER).ok() };
                // SAFETY: GetCurrentThreadId is always safe to call.
                let tid = unsafe { windows::Win32::System::Threading::GetCurrentThreadId() };
                let _ = tx.send(tid);

                let raw_hwnd = create_raw_input_sink_window();
                if raw_hwnd.is_none() {
                    tracing::warn!(
                        "passive Raw Input scroll sink unavailable; falling back to optical flow"
                    );
                }

                // SAFETY: Installs out-of-context WinEvent hooks for window drag and native
                // scrollbar scrolling (`EVENT_SYSTEM_SCROLLINGSTART..END`), skipping our own process.
                let hook: HWINEVENTHOOK = unsafe {
                    SetWinEventHook(
                        EVENT_OBJECT_LOCATIONCHANGE,
                        EVENT_OBJECT_LOCATIONCHANGE,
                        None,
                        Some(win_event_proc),
                        0,
                        0,
                        WINEVENT_OUTOFCONTEXT | WINEVENT_SKIPOWNPROCESS,
                    )
                };
                let scroll_hook: HWINEVENTHOOK = unsafe {
                    SetWinEventHook(
                        EVENT_SYSTEM_SCROLLINGSTART,
                        EVENT_SYSTEM_SCROLLINGEND,
                        None,
                        Some(scroll_event_proc),
                        0,
                        0,
                        WINEVENT_OUTOFCONTEXT | WINEVENT_SKIPOWNPROCESS,
                    )
                };
                let focus_hook: HWINEVENTHOOK = unsafe {
                    SetWinEventHook(
                        EVENT_OBJECT_FOCUS,
                        EVENT_OBJECT_FOCUS,
                        None,
                        Some(focus_event_proc),
                        0,
                        0,
                        WINEVENT_OUTOFCONTEXT | WINEVENT_SKIPOWNPROCESS,
                    )
                };

                if hook.is_invalid()
                    && scroll_hook.is_invalid()
                    && focus_hook.is_invalid()
                    && raw_hwnd.is_none()
                {
                    tracing::warn!("SetWinEventHook failed; relying on DXGI + GPU optical flow");
                    return;
                }

                let mut msg = MSG::default();
                while run_clone.load(Ordering::Acquire) {
                    // SAFETY: Standard Win32 message pump for WinEvent + WM_INPUT delivery.
                    let ret = unsafe { GetMessageW(&mut msg, None, 0, 0) };
                    if ret.0 <= 0 {
                        break;
                    }
                    // SAFETY: Dispatches WM_INPUT to `raw_input_wnd_proc`.
                    unsafe {
                        let _ = TranslateMessage(&msg);
                        DispatchMessageW(&msg);
                    }
                    if FOCUS_REFRESH_PENDING.swap(false, Ordering::AcqRel) {
                        refresh_focus_state(automation.as_ref(), raw_hwnd.unwrap_or_default());
                    }
                }

                if !hook.is_invalid() {
                    // SAFETY: `hook` was validated non-invalid above and is unhooked on the same thread.
                    unsafe {
                        let _ = UnhookWinEvent(hook);
                    }
                }
                if !scroll_hook.is_invalid() {
                    // SAFETY: `scroll_hook` was validated non-invalid above and is unhooked on the same thread.
                    unsafe {
                        let _ = UnhookWinEvent(scroll_hook);
                    }
                }
                if !focus_hook.is_invalid() {
                    unsafe {
                        let _ = UnhookWinEvent(focus_hook);
                    }
                }
                if let Some(hwnd) = raw_hwnd {
                    RAW_INPUT_ACTIVE.store(false, Ordering::Release);
                    // SAFETY: `hwnd` was created on this thread above.
                    unsafe {
                        let _ = DestroyWindow(hwnd);
                    }
                }
                if com_initialized {
                    unsafe {
                        CoUninitialize();
                    }
                }
            })
            .ok();

        let thread_id = rx.recv().unwrap_or(0);
        Self {
            thread_id,
            handle,
            running,
        }
    }

    /// Consumes and resets accumulated foreground-window drag delta since last frame.
    pub fn take_delta(&self) -> Option<MotionVector> {
        let dx = ACCUM_DX.swap(0, Ordering::AcqRel);
        let dy = ACCUM_DY.swap(0, Ordering::AcqRel);
        if dx == 0 && dy == 0 {
            return None;
        }
        Some(MotionVector {
            dx: dx as f32,
            dy: dy as f32,
            confidence: 1.0,
            source: MotionSource::WinEventHook,
        })
    }

    /// Returns `true` when the user actively scrolled (mouse wheel, Precision Touchpad,
    /// scrollbar drag, middle-click autoscroll, or PageUp/PageDown/Arrow/Space keys) within `window_ms`.
    /// Fails open (`true`) if passive Raw Input registration was unavailable.
    pub fn is_user_scrolling_recently(&self, window_ms: u64) -> bool {
        if !RAW_INPUT_ACTIVE.load(Ordering::Acquire) {
            return true;
        }
        if any_scroll_key_or_drag_pressed() {
            record_scroll_input_now();
            return true;
        }
        let last = LAST_SCROLL_INPUT_TICK.load(Ordering::Acquire);
        if last == 0 {
            return false;
        }
        // SAFETY: Thread-safe monotonic Win32 millisecond timer.
        let now = unsafe { GetTickCount64() };
        now.saturating_sub(last) <= window_ms
    }

    /// Returns `true` when the user actively scrolled horizontally (`WM_MOUSEHWHEEL`,
    /// `Shift+Wheel`, Left/Right arrow keys, or horizontal drag) within `window_ms`.
    pub fn is_user_hscrolling_recently(&self, window_ms: u64) -> bool {
        if !RAW_INPUT_ACTIVE.load(Ordering::Acquire) {
            return false;
        }
        let last = LAST_HSCROLL_INPUT_TICK.load(Ordering::Acquire);
        if last == 0 {
            return false;
        }
        // SAFETY: Thread-safe monotonic Win32 millisecond timer.
        let now = unsafe { GetTickCount64() };
        now.saturating_sub(last) <= window_ms
    }

    /// Returns `true` when browser middle-click autoscroll (`⇕`) is armed and has not been
    /// dismissed by Esc, mouse click, window switch, or prolonged inactivity (> 15 s).
    pub fn is_autoscroll_active(&self) -> bool {
        if !AUTOSCROLL_ARMED.load(Ordering::Acquire) {
            return false;
        }
        // SAFETY: Read-only Win32 key-state query; Esc cancels browser autoscroll immediately.
        if (unsafe { GetAsyncKeyState(i32::from(VK_ESCAPE.0)) } as u16 & 0x8000) != 0 {
            AUTOSCROLL_ARMED.store(false, Ordering::Release);
            return false;
        }
        let last = LAST_AUTOSCROLL_ACTIVITY_TICK.load(Ordering::Acquire);
        // SAFETY: Thread-safe monotonic Win32 millisecond timer.
        let now = unsafe { GetTickCount64() };
        if last == 0 || now.saturating_sub(last) > 15_000 {
            AUTOSCROLL_ARMED.store(false, Ordering::Release);
            return false;
        }
        true
    }

    /// Refreshes autoscroll activity timestamp whenever real desktop scroll motion is observed.
    pub fn touch_autoscroll_activity(&self) {
        if AUTOSCROLL_ARMED.load(Ordering::Acquire) {
            // SAFETY: Thread-safe monotonic Win32 millisecond timer.
            let now = unsafe { GetTickCount64() };
            LAST_AUTOSCROLL_ACTIVITY_TICK.store(now, Ordering::Release);
            LAST_SCROLL_INPUT_TICK.store(now, Ordering::Release);
        }
    }

    /// Disarms middle-click autoscroll state (e.g. on foreground window/tab switch or pause).
    pub fn disarm_autoscroll(&self) {
        AUTOSCROLL_ARMED.store(false, Ordering::Release);
    }

    /// Returns the monotonic Win32 system tick count in milliseconds (`GetTickCount64`).
    #[inline]
    #[allow(dead_code)]
    pub fn current_tick_ms() -> u64 {
        // SAFETY: Thread-safe monotonic Win32 millisecond timer.
        unsafe { GetTickCount64() }
    }
}

impl Drop for WinEventMotionMonitor {
    fn drop(&mut self) {
        self.running.store(false, Ordering::Release);
        if self.thread_id != 0 {
            // SAFETY: Posting WM_QUIT wakes GetMessageW cleanly so the hook unregisters.
            unsafe {
                let _ = PostThreadMessageW(
                    self.thread_id,
                    WM_QUIT,
                    windows::Win32::Foundation::WPARAM(0),
                    windows::Win32::Foundation::LPARAM(0),
                );
            }
        }
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
        reset_motion_state();
    }
}

unsafe extern "system" fn scroll_event_proc(
    _hook: HWINEVENTHOOK,
    _event: u32,
    _hwnd: HWND,
    _id_object: i32,
    _id_child: i32,
    _event_thread: u32,
    _event_time: u32,
) {
    record_scroll_input_now();
}

unsafe extern "system" fn focus_event_proc(
    _hook: HWINEVENTHOOK,
    _event: u32,
    _hwnd: HWND,
    _id_object: i32,
    _id_child: i32,
    _event_thread: u32,
    _event_time: u32,
) {
    FOCUS_REFRESH_PENDING.store(true, Ordering::Release);
}

unsafe extern "system" fn win_event_proc(
    _hook: HWINEVENTHOOK,
    _event: u32,
    hwnd: HWND,
    id_object: i32,
    id_child: i32,
    _event_thread: u32,
    _event_time: u32,
) {
    if id_object != OBJID_WINDOW.0 || id_child != 0 || hwnd.0.is_null() {
        return;
    }

    // Only track movement of the active foreground window.
    // SAFETY: GetForegroundWindow and GetWindowRect are read-only Win32 queries.
    let fg = unsafe { GetForegroundWindow() };
    if fg != hwnd {
        return;
    }

    let mut rect = RECT::default();
    // SAFETY: `rect` is a valid stack allocation.
    if unsafe { GetWindowRect(hwnd, &mut rect) }.is_err() {
        return;
    }

    let hwnd_val = hwnd.0 as isize;
    let prev_hwnd = LAST_HWND.swap(hwnd_val, Ordering::AcqRel);
    let prev_x = LAST_X.swap(rect.left, Ordering::AcqRel);
    let prev_y = LAST_Y.swap(rect.top, Ordering::AcqRel);

    if prev_hwnd == hwnd_val && prev_x != i32::MIN && prev_y != i32::MIN {
        let dx = rect.left.saturating_sub(prev_x);
        let dy = rect.top.saturating_sub(prev_y);
        // Ignore teleport jumps (e.g. monitor maximize/minimize) and let OCR rescan.
        if dx.abs() <= 400 && dy.abs() <= 400 && (dx != 0 || dy != 0) {
            ACCUM_DX.fetch_add(dx, Ordering::AcqRel);
            ACCUM_DY.fetch_add(dy, Ordering::AcqRel);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn raw_input_recognizes_text_edit_keys_and_backspace_but_not_navigation_only() {
        assert!(is_editing_key(0x08)); // Backspace
        assert!(is_editing_key(0x2E)); // Delete
        assert!(is_editing_key(b'A' as u16));
        assert!(is_editing_key(b'7' as u16));
        assert!(!is_editing_key(0x25)); // Left arrow
        assert!(!is_editing_key(VK_ESCAPE.0));
    }

    #[test]
    fn drag_peek_only_activates_after_six_pixel_selection_threshold() {
        assert!(!is_drag_selection(100, 100, 106, 100));
        assert!(is_drag_selection(100, 100, 107, 100));
        assert!(is_drag_selection(100, 100, 100, 107));
        let peek = rect_around(100, 100, 12, 12);
        assert!(peek.left < 100 && peek.right > 100);
    }

    #[test]
    fn resets_motion_accumulators_on_restart() {
        ACCUM_DX.store(42, Ordering::Release);
        ACCUM_DY.store(-18, Ordering::Release);
        LAST_HWND.store(1234, Ordering::Release);
        LAST_X.store(500, Ordering::Release);
        LAST_Y.store(300, Ordering::Release);

        reset_motion_state();
        assert_eq!(ACCUM_DX.load(Ordering::Acquire), 0);
        assert_eq!(ACCUM_DY.load(Ordering::Acquire), 0);
        assert_eq!(LAST_HWND.load(Ordering::Acquire), 0);
        assert_eq!(LAST_X.load(Ordering::Acquire), i32::MIN);
        assert_eq!(LAST_Y.load(Ordering::Acquire), i32::MIN);
    }

    #[test]
    fn middle_click_autoscroll_state_machine_arms_on_tap_and_disarms_on_click_or_long_hold() {
        reset_motion_state();
        // Quick tap (< 450 ms) arms toggle-autoscroll and stays armed on release.
        handle_raw_mouse_button_flags(RI_MOUSE_MIDDLE_BUTTON_DOWN as u16, 1_000);
        assert!(AUTOSCROLL_ARMED.load(Ordering::Acquire));
        handle_raw_mouse_button_flags(RI_MOUSE_MIDDLE_BUTTON_UP as u16, 1_120);
        assert!(AUTOSCROLL_ARMED.load(Ordering::Acquire));

        // Left click cancels autoscroll immediately.
        handle_raw_mouse_button_flags(RI_MOUSE_LEFT_BUTTON_DOWN as u16, 2_000);
        assert!(!AUTOSCROLL_ARMED.load(Ordering::Acquire));

        // Second tap + second middle click toggles off.
        handle_raw_mouse_button_flags(RI_MOUSE_MIDDLE_BUTTON_DOWN as u16, 3_000);
        assert!(AUTOSCROLL_ARMED.load(Ordering::Acquire));
        handle_raw_mouse_button_flags(RI_MOUSE_MIDDLE_BUTTON_DOWN as u16, 4_000);
        assert!(!AUTOSCROLL_ARMED.load(Ordering::Acquire));

        // Long hold-and-drag (>= 450 ms) disarms cleanly on middle button release.
        handle_raw_mouse_button_flags(RI_MOUSE_MIDDLE_BUTTON_DOWN as u16, 5_000);
        assert!(AUTOSCROLL_ARMED.load(Ordering::Acquire));
        handle_raw_mouse_button_flags(RI_MOUSE_MIDDLE_BUTTON_UP as u16, 5_600);
        assert!(!AUTOSCROLL_ARMED.load(Ordering::Acquire));
        reset_motion_state();
    }
}
