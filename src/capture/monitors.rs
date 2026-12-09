use serde::Serialize;
use windows::Win32::Foundation::{LPARAM, RECT};
use windows::Win32::Graphics::Gdi::{
    EnumDisplayMonitors, GetMonitorInfoW, HDC, HMONITOR, MONITORINFOEXW,
};
use windows::core::BOOL;

const MONITORINFOF_PRIMARY: u32 = 1;

#[derive(Debug, Clone, Serialize)]
pub struct MonitorDescriptor {
    pub index: u32,
    pub device_name: String,
    pub left: i32,
    pub top: i32,
    pub width: u32,
    pub height: u32,
    pub is_primary: bool,
}

/// Enumerates all active Windows display monitors in deterministic order (primary first,
/// then left-to-right) matching physical pixel desktop coordinates.
pub fn list_monitors() -> Vec<MonitorDescriptor> {
    let mut raw: Vec<MonitorDescriptor> = Vec::new();
    let ptr = &raw mut raw;

    // SAFETY: `ptr` points to a valid local Vec for the synchronous duration of `EnumDisplayMonitors`.
    unsafe {
        let _ = EnumDisplayMonitors(
            Some(HDC::default()),
            None,
            Some(enum_monitor_proc),
            LPARAM(ptr as isize),
        );
    }

    // Place primary monitor at index 0 to match DXGI default output 0, then sort left-to-right.
    raw.sort_by(|a, b| {
        b.is_primary
            .cmp(&a.is_primary)
            .then_with(|| a.left.cmp(&b.left))
            .then_with(|| a.top.cmp(&b.top))
    });

    for (idx, m) in raw.iter_mut().enumerate() {
        m.index = idx as u32;
    }
    raw
}

/// Returns the physical desktop rectangle of `monitor_index`, falling back to primary or 1920x1080.
pub fn monitor_rect_for_index(monitor_index: u32) -> RECT {
    let monitors = list_monitors();
    let chosen = monitors
        .iter()
        .find(|m| m.index == monitor_index)
        .or_else(|| monitors.first());

    if let Some(m) = chosen {
        RECT {
            left: m.left,
            top: m.top,
            right: m.left + m.width as i32,
            bottom: m.top + m.height as i32,
        }
    } else {
        RECT {
            left: 0,
            top: 0,
            right: 1920,
            bottom: 1080,
        }
    }
}

unsafe extern "system" fn enum_monitor_proc(
    hmon: HMONITOR,
    _hdc: HDC,
    _rc: *mut RECT,
    lparam: LPARAM,
) -> BOOL {
    if lparam.0 == 0 {
        return BOOL(0);
    }
    let mut info = MONITORINFOEXW::default();
    info.monitorInfo.cbSize = std::mem::size_of::<MONITORINFOEXW>() as u32;

    // SAFETY: `info` has `cbSize` set accurately for `MONITORINFOEXW` cast to `MONITORINFO`.
    let ok = unsafe {
        GetMonitorInfoW(
            hmon,
            (&raw mut info.monitorInfo),
        )
    };
    if ok.as_bool() {
        let rc = info.monitorInfo.rcMonitor;
        let width = (rc.right - rc.left).max(1) as u32;
        let height = (rc.bottom - rc.top).max(1) as u32;
        let is_primary = (info.monitorInfo.dwFlags & MONITORINFOF_PRIMARY) != 0;

        let nul_pos = info
            .szDevice
            .iter()
            .position(|&c| c == 0)
            .unwrap_or(info.szDevice.len());
        let device_name = String::from_utf16_lossy(&info.szDevice[..nul_pos]);

        // SAFETY: `lparam` was created from `&raw mut raw` in `list_monitors`.
        let list = unsafe { &mut *(lparam.0 as *mut Vec<MonitorDescriptor>) };
        list.push(MonitorDescriptor {
            index: 0,
            device_name,
            left: rc.left,
            top: rc.top,
            width,
            height,
            is_primary,
        });
    }
    BOOL(1)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn enumerates_at_least_one_monitor_with_valid_dimensions() {
        let monitors = list_monitors();
        assert!(!monitors.is_empty(), "expected at least one display monitor");
        assert!(monitors[0].width >= 640 && monitors[0].height >= 480);
    }
}
