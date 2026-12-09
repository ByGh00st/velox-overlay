use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicI32, AtomicIsize, Ordering};
use std::thread::{self, JoinHandle};

use windows::Win32::Foundation::{HWND, RECT};
use windows::Win32::UI::Accessibility::{HWINEVENTHOOK, SetWinEventHook, UnhookWinEvent};
use windows::Win32::UI::WindowsAndMessaging::{
    EVENT_OBJECT_LOCATIONCHANGE, GetForegroundWindow, GetMessageW, GetWindowRect, MSG,
    OBJID_WINDOW, PostThreadMessageW, WINEVENT_OUTOFCONTEXT, WINEVENT_SKIPOWNPROCESS, WM_QUIT,
};

use crate::types::{MotionSource, MotionVector};

static ACCUM_DX: AtomicI32 = AtomicI32::new(0);
static ACCUM_DY: AtomicI32 = AtomicI32::new(0);
static LAST_HWND: AtomicIsize = AtomicIsize::new(0);
static LAST_X: AtomicI32 = AtomicI32::new(i32::MIN);
static LAST_Y: AtomicI32 = AtomicI32::new(i32::MIN);

/// Listens to Win32 `EVENT_OBJECT_LOCATIONCHANGE` events so dragging a foreground window
/// shifts overlay blocks instantaneously with zero optical-flow latency.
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
}

impl WinEventMotionMonitor {
    pub fn start(running: Arc<AtomicBool>) -> Self {
        reset_motion_state();
        let (tx, rx) = crossbeam_channel::bounded::<u32>(1);
        let run_clone = Arc::clone(&running);

        let handle = thread::Builder::new()
            .name("velox-winevent".to_string())
            .spawn(move || {
                // SAFETY: GetCurrentThreadId is always safe to call.
                let tid = unsafe { windows::Win32::System::Threading::GetCurrentThreadId() };
                let _ = tx.send(tid);

                // SAFETY: Installs an out-of-context WinEvent hook skipping our own process.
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

                if hook.is_invalid() {
                    tracing::warn!("SetWinEventHook failed; relying on DXGI + GPU optical flow");
                    return;
                }

                let mut msg = MSG::default();
                while run_clone.load(Ordering::Acquire) {
                    // SAFETY: Standard Win32 message pump for out-of-context WinEvent delivery.
                    let ret = unsafe { GetMessageW(&mut msg, None, 0, 0) };
                    if ret.0 <= 0 {
                        break;
                    }
                }

                // SAFETY: `hook` was validated non-invalid above and is unhooked on the same thread.
                unsafe {
                    let _ = UnhookWinEvent(hook);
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
}
