use serde::Serialize;
use windows::Win32::Foundation::{LPARAM, RECT};
use windows::Win32::Graphics::Gdi::{
    EnumDisplayMonitors, GetMonitorInfoW, HDC, HMONITOR, MONITORINFOEXW,
};
use windows::Win32::UI::HiDpi::{
    DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2, GetDpiForMonitor, MDT_EFFECTIVE_DPI,
    SetProcessDpiAwarenessContext,
};
use windows::core::BOOL;

use crate::types::RectF;

const MONITORINFOF_PRIMARY: u32 = 1;

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct MonitorDescriptor {
    pub index: u32,
    pub device_name: String,
    pub left: i32,
    pub top: i32,
    pub width: u32,
    pub height: u32,
    pub is_primary: bool,
    /// Effective Windows display scaling factor (e.g. `1.0` = 100%, `1.25` = 125%, `1.5` = 150%).
    pub dpi_scale: f32,
}

/// Enumerates all active Windows display monitors in deterministic order (primary first,
/// then left-to-right) matching **physical pixel** desktop coordinates regardless of 125%/150% DPI.
pub fn list_monitors() -> Vec<MonitorDescriptor> {
    // Declare Per-Monitor DPI Awareness v2 before querying GDI monitor rectangles so
    // `MONITORINFOEXW::rcMonitor` always returns unscaled physical pixels matching DXGI outputs.
    // SAFETY: Process-wide idempotent DPI awareness declaration; safe to invoke repeatedly.
    unsafe {
        let _ = SetProcessDpiAwarenessContext(DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2);
    }

    let mut raw: Vec<MonitorDescriptor> = Vec::new();
    let ptr = &raw mut raw;

    // SAFETY: `EnumDisplayMonitors` invokes `enum_monitor_proc` synchronously on the calling
    // thread before returning, so `&raw mut raw` stays valid and uniquely aliased throughout.
    unsafe {
        let _ = EnumDisplayMonitors(
            Some(HDC::default()),
            None,
            Some(enum_monitor_proc),
            LPARAM(ptr as isize),
        );
    }

    normalize_monitor_list(&mut raw);
    raw
}

/// Sorts monitors deterministically (primary = index 0, then left-to-right, top-to-bottom)
/// and assigns stable sequential indices even when a secondary monitor sits at negative X/Y.
pub fn normalize_monitor_list(list: &mut [MonitorDescriptor]) {
    list.sort_by(|a, b| {
        b.is_primary
            .cmp(&a.is_primary)
            .then_with(|| a.left.cmp(&b.left))
            .then_with(|| a.top.cmp(&b.top))
    });

    for (idx, m) in list.iter_mut().enumerate() {
        m.index = idx as u32;
    }
}

/// Converts a virtual-desktop physical rectangle (which may have negative `left`/`top` on
/// secondary monitors positioned left of or above the primary monitor) into monitor-local
/// `[0..width, 0..height]` coordinates clamped to the target monitor bounds.
pub fn desktop_rect_to_monitor_local(rect: RectF, monitor: &MonitorDescriptor) -> Option<RectF> {
    let local = rect.translated(-(monitor.left as f32), -(monitor.top as f32));
    local.clamp_to_bounds(monitor.width as f32, monitor.height as f32)
}

/// Converts a logical DIP rectangle measured at `dpi_scale` (e.g. `1.25` or `1.5`) into
/// physical monitor-local pixels matching DXGI Desktop Duplication & DirectComposition (96 DPI).
pub fn logical_dip_to_physical(rect: RectF, dpi_scale: f32) -> RectF {
    let s = dpi_scale.clamp(0.5, 4.0);
    RectF::new(rect.x * s, rect.y * s, rect.width * s, rect.height * s)
}

/// Returns the monitor descriptor matching `monitor_index`, falling back to primary.
pub fn monitor_descriptor_for_index(monitor_index: u32) -> Option<MonitorDescriptor> {
    let monitors = list_monitors();
    monitors
        .iter()
        .find(|m| m.index == monitor_index)
        .or_else(|| monitors.first())
        .cloned()
}

/// Returns the monitor-local physical work area (excluding the Windows taskbar) for `monitor_index`.
pub fn monitor_work_area_local(monitor_index: u32) -> Option<RectF> {
    let mon = monitor_descriptor_for_index(monitor_index)?;
    let mut best: Option<RectF> = None;
    let target_left = mon.left;
    let target_top = mon.top;
    let mut found_work: Option<RECT> = None;
    let mut ctx = (target_left, target_top, &mut found_work);
    // SAFETY: `EnumDisplayMonitors` invokes `enum_work_proc` synchronously on this thread.
    unsafe {
        let _ = EnumDisplayMonitors(
            Some(HDC::default()),
            None,
            Some(enum_work_proc),
            LPARAM((&raw mut ctx) as isize),
        );
    }
    if let Some(work) = found_work {
        let local = RectF::new(
            (work.left - mon.left) as f32,
            (work.top - mon.top) as f32,
            (work.right - work.left).max(1) as f32,
            (work.bottom - work.top).max(1) as f32,
        );
        best = local.clamp_to_bounds(mon.width as f32, mon.height as f32);
    }
    best.or_else(|| Some(RectF::new(0.0, 0.0, mon.width as f32, mon.height as f32)))
}

unsafe extern "system" fn enum_work_proc(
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
    // SAFETY: Valid `MONITORINFOEXW` struct passed to `GetMonitorInfoW`.
    if unsafe { GetMonitorInfoW(hmon, &raw mut info.monitorInfo) }.as_bool() {
        let rc = info.monitorInfo.rcMonitor;
        // SAFETY: `lparam` points to the stack tuple in `monitor_work_area_local`.
        let (want_l, want_t, out) =
            unsafe { &mut *(lparam.0 as *mut (i32, i32, &mut Option<RECT>)) };
        if rc.left == *want_l && rc.top == *want_t {
            **out = Some(info.monitorInfo.rcWork);
            return BOOL(0);
        }
    }
    BOOL(1)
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

        // Query per-monitor effective DPI (96 = 100%, 120 = 125%, 144 = 150%, 192 = 200%).
        let mut dpi_x = 96u32;
        let mut dpi_y = 96u32;
        // SAFETY: `hmon` is a live `HMONITOR` handle passed by `EnumDisplayMonitors`.
        let dpi_scale = if unsafe {
            GetDpiForMonitor(hmon, MDT_EFFECTIVE_DPI, &mut dpi_x, &mut dpi_y)
        }
        .is_ok()
            && dpi_x >= 48
        {
            (dpi_x as f32 / 96.0).clamp(0.5, 4.0)
        } else {
            1.0
        };

        // SAFETY: `lparam` was created from `&raw mut raw` in `list_monitors` on this stack.
        let list = unsafe { &mut *(lparam.0 as *mut Vec<MonitorDescriptor>) };
        list.push(MonitorDescriptor {
            index: 0,
            device_name,
            left: rc.left,
            top: rc.top,
            width,
            height,
            is_primary,
            dpi_scale,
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
        assert!(monitors[0].dpi_scale >= 0.75 && monitors[0].dpi_scale <= 4.0);
    }

    #[test]
    fn handles_dual_monitor_negative_coords_and_125_150_dpi_scaling() {
        // Dual-monitor workstation:
        // - Secondary 2560x1440 @ 125% DPI positioned LEFT of primary (-2560, 0)
        // - Primary 3840x2160 @ 150% DPI positioned at (0, 0)
        let mut monitors = vec![
            MonitorDescriptor {
                index: 9,
                device_name: r"\\.\DISPLAY2".to_string(),
                left: -2560,
                top: 0,
                width: 2560,
                height: 1440,
                is_primary: false,
                dpi_scale: 1.25,
            },
            MonitorDescriptor {
                index: 4,
                device_name: r"\\.\DISPLAY1".to_string(),
                left: 0,
                top: 0,
                width: 3840,
                height: 2160,
                is_primary: true,
                dpi_scale: 1.50,
            },
        ];

        normalize_monitor_list(&mut monitors);
        assert_eq!(monitors[0].index, 0);
        assert!(monitors[0].is_primary);
        assert_eq!(monitors[1].index, 1);
        assert_eq!(monitors[1].left, -2560);

        // Verify negative virtual-desktop coordinates translate cleanly to local [0..2560].
        let global_bubble = RectF::new(-2400.0, 200.0, 400.0, 120.0);
        let local = desktop_rect_to_monitor_local(global_bubble, &monitors[1])
            .expect("bubble on left secondary monitor must map cleanly");
        assert!((local.x - 160.0).abs() < 1e-3);
        assert!((local.y - 200.0).abs() < 1e-3);
        assert!((local.width - 400.0).abs() < 1e-3);

        // Verify logical DIP -> physical conversion at 125% and 150% scaling.
        let dip_box = RectF::new(100.0, 200.0, 320.0, 80.0);
        let phys_125 = logical_dip_to_physical(dip_box, 1.25);
        assert!((phys_125.x - 125.0).abs() < 1e-3);
        assert!((phys_125.width - 400.0).abs() < 1e-3);

        let phys_150 = logical_dip_to_physical(dip_box, 1.50);
        assert!((phys_150.x - 150.0).abs() < 1e-3);
        assert!((phys_150.y - 300.0).abs() < 1e-3);
        assert!((phys_150.width - 480.0).abs() < 1e-3);
        assert!((phys_150.height - 120.0).abs() < 1e-3);
    }
}
