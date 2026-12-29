use windows::Win32::Foundation::{HWND, POINT, RECT};
use windows::Win32::Graphics::Gdi::ClientToScreen;
use windows::Win32::UI::WindowsAndMessaging::{
    GetClassNameW, GetClientRect, GetForegroundWindow, GetWindowRect, GetWindowTextW, IsIconic,
    IsWindowVisible,
};

use crate::capture::monitors::{monitor_rect_for_index, monitor_work_area_local};
use crate::types::RectF;

/// Tracks active foreground window HWND & title (which changes immediately on browser tab switch
/// or page navigation) plus major viewport visual replacement (`> 35%` dirty coverage) to trigger
/// instant overlay clearing with zero stale/zombie residue.
/// Distinguishes dynamic same-tab title counters (`Page 3`, `(2)`, `12/34`) from genuine
/// foreground tab/window switches so reader page indicators never abort live NMT waves.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ContextSwitchKind {
    None,
    DynamicCounterOnly,
    RealSwitch,
}

#[derive(Debug, Default)]
pub(crate) struct ForegroundContextTracker {
    pub(super) last_hwnd: isize,
    last_title: String,
    pub(super) last_raw_title: String,
    initialized: bool,
    null_hwnd_since_ms: Option<u64>,
}

impl ForegroundContextTracker {
    /// Creates an uninitialized foreground window/title tracker.
    pub(crate) fn new() -> Self {
        Self::default()
    }

    /// Evaluates whether the foreground HWND or normalized base title switched (tab/app change),
    /// only updated a dynamic reader counter (`Page 3`, `(2)`), or stayed unchanged.
    pub(crate) fn check_context_switch_at(
        &mut self,
        hwnd: isize,
        title: &str,
        minimized: bool,
        now_ms: u64,
    ) -> ContextSwitchKind {
        let base_title = normalize_foreground_title(title);
        if !self.initialized {
            if hwnd == 0 && !minimized {
                return ContextSwitchKind::None;
            }
            self.last_hwnd = hwnd;
            self.last_title.clear();
            self.last_title.push_str(&base_title);
            self.last_raw_title.clear();
            self.last_raw_title.push_str(title.trim());
            self.initialized = true;
            return ContextSwitchKind::None;
        }
        if hwnd == 0 && !minimized {
            let since = *self.null_hwnd_since_ms.get_or_insert(now_ms);
            if now_ms.saturating_sub(since) < FOREGROUND_NULL_HWND_DEBOUNCE_MS {
                return ContextSwitchKind::None;
            }
        } else {
            self.null_hwnd_since_ms = None;
        }
        if minimized || hwnd == 0 {
            let changed = self.last_hwnd != 0 || !self.last_title.is_empty();
            self.last_hwnd = 0;
            self.last_title.clear();
            self.last_raw_title.clear();
            return if changed {
                ContextSwitchKind::RealSwitch
            } else {
                ContextSwitchKind::None
            };
        }
        let raw_trimmed = title.trim();
        if hwnd != self.last_hwnd || base_title != self.last_title {
            self.last_hwnd = hwnd;
            self.last_title.clear();
            self.last_title.push_str(&base_title);
            self.last_raw_title.clear();
            self.last_raw_title.push_str(raw_trimmed);
            ContextSwitchKind::RealSwitch
        } else if raw_trimmed != self.last_raw_title {
            self.last_raw_title.clear();
            self.last_raw_title.push_str(raw_trimmed);
            ContextSwitchKind::DynamicCounterOnly
        } else {
            ContextSwitchKind::None
        }
    }

    /// Returns `true` when the active window or its normalized base title changed (tab/URL switch),
    /// or it was minimized / lost focus.
    #[cfg(test)]
    pub(crate) fn check_window_switch_at(
        &mut self,
        hwnd: isize,
        title: &str,
        minimized: bool,
        now_ms: u64,
    ) -> bool {
        self.check_context_switch_at(hwnd, title, minimized, now_ms)
            == ContextSwitchKind::RealSwitch
    }
}

const FOREGROUND_NULL_HWND_DEBOUNCE_MS: u64 = 150;

#[inline]
pub(super) fn is_ignorable_clean_frame_micro_change(
    changed_fraction: f32,
    context_reconciliation: bool,
    is_scrolling: bool,
    active_typing: bool,
) -> bool {
    changed_fraction < CLEAN_FRAME_NOISE_THRESHOLD
        && !context_reconciliation
        && !is_scrolling
        && !active_typing
}

pub(super) fn normalize_foreground_title(title: &str) -> String {
    let mut s = title.trim();
    // Strip leading notification badges/dots (`(2) `, `(14) `, `• `, `· `, `● `).
    loop {
        if let Some(rest) = s
            .strip_prefix('•')
            .or_else(|| s.strip_prefix('·'))
            .or_else(|| s.strip_prefix('●'))
        {
            s = rest.trim_start();
            continue;
        }
        if let Some(after_open) = s.strip_prefix('(')
            && let Some(close_idx) = after_open.find(')')
            && close_idx > 0
            && after_open[..close_idx].bytes().all(|b| b.is_ascii_digit())
        {
            s = after_open[close_idx + 1..].trim_start();
            continue;
        }
        break;
    }
    // Strip trailing browser application branding (`- Google Chrome`, `- Microsoft Edge`,
    // `— Mozilla Firefox`, etc.) so dynamic page/chapter counters placed right before the browser
    // suffix (`Reader - Page 3 - Browser`) are recognized and stripped consistently.
    const BROWSER_SUFFIXES: &[&str] = &[
        " - brave",
        " — brave",
        " - google chrome",
        " — google chrome",
        " - microsoft edge",
        " — microsoft edge",
        " - mozilla firefox",
        " — mozilla firefox",
        " - opera",
        " - opera gx",
        " - vivaldi",
        " - waterfox",
        " - floorp",
        " - arc",
        " - chromium",
    ];
    let mut base = s.to_string();
    loop {
        let lower = base.to_ascii_lowercase();
        let mut stripped = false;
        for suf in BROWSER_SUFFIXES {
            if lower.ends_with(suf) && base.len() > suf.len() {
                base.truncate(base.len() - suf.len());
                base = base.trim_end().to_string();
                stripped = true;
                break;
            }
        }
        if !stripped {
            break;
        }
    }
    // Remove embedded dynamic reader counter segments (` - Page 12/40 - `, ` | 12/40 | `, ` - Ch. 5`)
    // while keeping genuine site/series/tab names intact.
    let mut segments: Vec<String> = Vec::new();
    for seg in base.split(" - ") {
        let seg_t = seg.trim();
        if seg_t.is_empty() || is_dynamic_reader_counter_segment(seg_t) {
            continue;
        }
        let mut cleaned = seg_t.to_string();
        loop {
            let next = strip_trailing_reader_counter(cleaned.trim_end());
            if next.len() == cleaned.len() {
                break;
            }
            cleaned = next
                .trim_end_matches([' ', '-', '–', '—', '|', '·', '•'])
                .to_string();
        }
        if !cleaned.is_empty() {
            segments.push(cleaned);
        }
    }
    if segments.is_empty() {
        base
    } else {
        segments.join(" - ")
    }
}

fn is_dynamic_reader_counter_segment(seg: &str) -> bool {
    let trimmed = seg.trim();
    if trimmed.is_empty() {
        return false;
    }
    let no_ws: String = trimmed.chars().filter(|c| !c.is_whitespace()).collect();
    if let Some((a, b)) = no_ws.split_once('/')
        && !a.is_empty()
        && !b.is_empty()
        && a.bytes().all(|x| x.is_ascii_digit())
        && b.bytes().all(|x| x.is_ascii_digit())
    {
        return true;
    }
    let low = trimmed.to_ascii_lowercase();
    for prefix in [
        "page ", "page", "pg. ", "pg ", "p. ", "ch. ", "ch ", "chapter ", "ep. ", "ep ",
        "episode ",
    ] {
        if let Some(rest) = low.strip_prefix(prefix) {
            let rest_clean: String = rest.chars().filter(|c| !c.is_whitespace()).collect();
            if !rest_clean.is_empty()
                && rest_clean
                    .bytes()
                    .all(|x| x.is_ascii_digit() || matches!(x, b'/' | b'-' | b'.'))
            {
                return true;
            }
        }
    }
    false
}

fn strip_trailing_reader_counter(s: &str) -> &str {
    // Strip trailing `12/40`, `12 / 40`, `Page 12`, `Ch. 5`, `Chapter 5`, or lone `Page`.
    if let Some((prefix, _)) = s.rsplit_once([' ', '-', '|', '—', '–']) {
        let tail = s[prefix.len() + 1..].trim();
        let tail_no_ws: String = tail.chars().filter(|c| !c.is_whitespace()).collect();
        let low = tail.to_ascii_lowercase();
        if matches!(low.as_str(), "page" | "p." | "ch" | "ch." | "chapter" | "pg" | "pg.") {
            return prefix;
        }
        if let Some((a, b)) = tail_no_ws.split_once('/')
            && !a.is_empty()
            && !b.is_empty()
            && a.bytes().all(|x| x.is_ascii_digit())
            && b.bytes().all(|x| x.is_ascii_digit())
        {
            return prefix;
        }
        if low.bytes().all(|x| x.is_ascii_digit())
            && let Some((before_kw, kw)) = prefix.trim_end().rsplit_once(' ')
        {
            let kw_low = kw.to_ascii_lowercase();
            if matches!(kw_low.as_str(), "page" | "p." | "ch" | "ch." | "chapter" | "pg" | "pg.") {
                return before_kw;
            }
        }
        if let Some(num) = low
            .strip_prefix("page")
            .or_else(|| low.strip_prefix("ch."))
            .or_else(|| low.strip_prefix("chapter"))
            .map(str::trim)
            && !num.is_empty()
            && num.bytes().all(|x| x.is_ascii_digit() || x == b'/')
        {
            return prefix;
        }
    }
    s
}

pub(super) fn read_foreground_window_context() -> (isize, String, String, bool) {
    // SAFETY: Read-only Win32 foreground window, title, and class queries.
    unsafe {
        let fg = GetForegroundWindow();
        if fg.0.is_null() {
            // Transient null foreground during focus transitions / Snipping / Alt+Tab:
            // report `minimized = false` so the 150 ms debounce absorbs brief `A -> 0 -> A` blips.
            return (0, String::new(), String::new(), false);
        }
        if IsIconic(fg).as_bool() {
            return (0, String::new(), String::new(), true);
        }
        if !IsWindowVisible(fg).as_bool() {
            return (0, String::new(), String::new(), false);
        }
        let mut title_buf = [0u16; 256];
        let len = GetWindowTextW(fg, &mut title_buf).max(0) as usize;
        let title = String::from_utf16_lossy(&title_buf[..len.min(title_buf.len())]);
        let mut class_buf = [0u16; 128];
        let class_len = GetClassNameW(fg, &mut class_buf).max(0) as usize;
        let class_name = String::from_utf16_lossy(&class_buf[..class_len.min(class_buf.len())]);
        (fg.0 as isize, title, class_name, false)
    }
}

/// Detects transient OS screenshot/snipping/task-switcher overlay windows (such as Windows
/// Snipping Tool `Ekran Alıntısı Aracı Katmanı` / `ScreenClippingHost`, Alt+Tab switcher,
/// and shell trays) that freeze the desktop bitmap and would otherwise cause self-capture OCR
/// over our own translated overlay.
pub(super) fn is_transient_system_overlay_window(title: &str, class_name: &str) -> bool {
    let class_lower = class_name.trim().to_ascii_lowercase();
    if matches!(
        class_lower.as_str(),
        "screenclippinghost"
            | "microsoft-windows-snippertoolbar"
            | "microsoft-windows-tablet-snippereditor"
            | "multitaskingviewframe"
            | "taskswitcherwnd"
            | "foregroundstaging"
            | "shell_traywnd"
            | "shell_secondarytraywnd"
            | "notifyiconoverflowwindow"
    ) {
        return true;
    }

    // Never misclassify regular web browser or file explorer windows whose tab title happens
    // to mention "Snipping Tool" or "Screen Clipping".
    if matches!(
        class_lower.as_str(),
        "chrome_widgetwin_1"
            | "mozillawindowclass"
            | "operawindowclass"
            | "cabinetwclass"
            | "explorewclass"
    ) {
        return false;
    }

    let title_lower = title.trim().to_lowercase();
    if title_lower.is_empty() {
        return false;
    }
    const SYSTEM_OVERLAY_TITLE_TOKENS: &[&str] = &[
        "ekran alıntısı aracı",
        "ekran alintisi araci",
        "ekran alıntısı",
        "ekran alintisi",
        "screen clipping",
        "snipping tool",
        "snip & sketch",
        "screen sketch",
        "task switching",
        "görev değiştirme",
        "gorev degistirme",
        "windows shell experience host",
    ];
    SYSTEM_OVERLAY_TITLE_TOKENS
        .iter()
        .any(|token| title_lower.contains(token))
}

/// Returns `true` when launching a screen OCR scan should be skipped because either Velox's
/// own Control Center window or a transient OS screenshot/snipping overlay is foreground.
pub(super) fn should_skip_scan_for_foreground(
    captured_fg_hwnd: isize,
    host_hwnd: isize,
    fg_title: &str,
    fg_class: &str,
) -> bool {
    capture_belongs_to_host_window(captured_fg_hwnd, host_hwnd)
        || is_transient_system_overlay_window(fg_title, fg_class)
}

/// Returns `true` when an in-flight `ScanJob` is already stale due to worker shutdown, a newer
/// `abort_epoch`, or a verified foreground window change away from `captured_fg_hwnd`.
#[inline]
pub(super) fn is_scan_job_stale(
    job_epoch: u64,
    current_epoch: u64,
    captured_fg_hwnd: isize,
    current_fg_hwnd: isize,
    worker_running: bool,
) -> bool {
    if !worker_running || job_epoch != current_epoch {
        return true;
    }
    captured_fg_hwnd != 0 && current_fg_hwnd != 0 && captured_fg_hwnd != current_fg_hwnd
}

/// Neutralizes pixels inside `mask_rect` (in monitor-local coordinates) within a BGRA capture
/// buffer shifted by `(offset_x, offset_y)` so OCR detectors see zero edges inside a masked
/// host/UI rectangle. Returns `true` if any pixels were masked.
pub(super) fn mask_rect_in_bgra(
    bgra: &mut [u8],
    width: u32,
    height: u32,
    offset_x: f32,
    offset_y: f32,
    mask_rect: RectF,
) -> bool {
    if width == 0 || height == 0 || bgra.len() < (width as usize) * (height as usize) * 4 {
        return false;
    }
    let x0 = (mask_rect.x - offset_x).floor().clamp(0.0, width as f32) as usize;
    let y0 = (mask_rect.y - offset_y).floor().clamp(0.0, height as f32) as usize;
    let x1 = (mask_rect.right() - offset_x)
        .ceil()
        .clamp(0.0, width as f32) as usize;
    let y1 = (mask_rect.bottom() - offset_y)
        .ceil()
        .clamp(0.0, height as f32) as usize;
    if x1 <= x0 || y1 <= y0 {
        return false;
    }
    let stride = (width as usize) * 4;
    for y in y0..y1 {
        let row = &mut bgra[y * stride..y * stride + stride];
        for px in row[x0 * 4..x1 * 4].as_chunks_mut::<4>().0 {
            px[0] = 128;
            px[1] = 128;
            px[2] = 128;
            px[3] = 255;
        }
    }
    true
}

#[inline]
pub(super) fn compute_dirty_coverage_fraction(dirty_rects: &[RectF], viewport_area: f32) -> f32 {
    if dirty_rects.is_empty() || viewport_area <= 1.0 {
        return 0.0;
    }
    let total: f32 = dirty_rects.iter().map(|r| r.area()).sum();
    (total / viewport_area).clamp(0.0, 1.0)
}

// A 96×54 grid samples at roughly 20 px on a 1080p monitor. The old 48×27 grid averaged
// over 40×40 px cells and missed localized text/layout changes on low-contrast pages.
const CLEAN_FRAME_GRID_W: usize = 96;
const CLEAN_FRAME_GRID_H: usize = 54;
pub(super) const CLEAN_FRAME_NOISE_THRESHOLD: f32 = 0.005;
pub(super) const CLEAN_FRAME_MAJOR_CHANGE_THRESHOLD: f32 = 0.40;

#[derive(Clone, Debug)]
pub(super) struct CleanFrameSignature {
    width: u32,
    height: u32,
    luma_grid: Vec<u8>,
}

impl CleanFrameSignature {
    pub(super) fn from_bgra(width: u32, height: u32, bgra: &[u8]) -> Self {
        let mut luma_grid = vec![0; CLEAN_FRAME_GRID_W * CLEAN_FRAME_GRID_H];
        if width == 0 || height == 0 || bgra.len() < (width as usize) * (height as usize) * 4 {
            return Self {
                width,
                height,
                luma_grid,
            };
        }

        for gy in 0..CLEAN_FRAME_GRID_H {
            for gx in 0..CLEAN_FRAME_GRID_W {
                let x0 = gx * width as usize / CLEAN_FRAME_GRID_W;
                let x1 = ((gx + 1) * width as usize / CLEAN_FRAME_GRID_W).max(x0 + 1);
                let y0 = gy * height as usize / CLEAN_FRAME_GRID_H;
                let y1 = ((gy + 1) * height as usize / CLEAN_FRAME_GRID_H).max(y0 + 1);
                let mut sum = 0u64;
                let mut samples = 0u64;
                let step_x = ((x1 - x0) / 4).max(1);
                let step_y = ((y1 - y0) / 4).max(1);
                for y in (y0..y1.min(height as usize)).step_by(step_y) {
                    for x in (x0..x1.min(width as usize)).step_by(step_x) {
                        let i = (y * width as usize + x) * 4;
                        let b = bgra[i] as u64;
                        let g = bgra[i + 1] as u64;
                        let r = bgra[i + 2] as u64;
                        sum += (29 * b + 150 * g + 77 * r) >> 8;
                        samples += 1;
                    }
                }
                luma_grid[gy * CLEAN_FRAME_GRID_W + gx] = (sum / samples.max(1)).min(255) as u8;
            }
        }
        Self {
            width,
            height,
            luma_grid,
        }
    }

    pub(super) fn changed_fraction(&self, other: &Self) -> f32 {
        if self.width != other.width || self.height != other.height {
            return 1.0;
        }
        let changed = self
            .luma_grid
            .iter()
            .zip(&other.luma_grid)
            .filter(|(a, b)| a.abs_diff(**b) >= 12)
            .count();
        changed as f32 / self.luma_grid.len().max(1) as f32
    }

    pub(super) fn changed_bounds(&self, other: &Self) -> Option<RectF> {
        if self.width != other.width || self.height != other.height {
            return Some(RectF::new(
                0.0,
                0.0,
                self.width.min(other.width) as f32,
                self.height.min(other.height) as f32,
            ));
        }
        let (mut min_x, mut min_y) = (CLEAN_FRAME_GRID_W, CLEAN_FRAME_GRID_H);
        let (mut max_x, mut max_y) = (0usize, 0usize);
        for (index, (before, after)) in self.luma_grid.iter().zip(&other.luma_grid).enumerate() {
            if before.abs_diff(*after) >= 12 {
                let x = index % CLEAN_FRAME_GRID_W;
                let y = index / CLEAN_FRAME_GRID_W;
                min_x = min_x.min(x);
                min_y = min_y.min(y);
                max_x = max_x.max(x + 1);
                max_y = max_y.max(y + 1);
            }
        }
        if max_x == 0 || max_y == 0 {
            return None;
        }
        let cell_w = self.width as f32 / CLEAN_FRAME_GRID_W as f32;
        let cell_h = self.height as f32 / CLEAN_FRAME_GRID_H as f32;
        RectF::new(
            min_x as f32 * cell_w,
            min_y as f32 * cell_h,
            (max_x - min_x) as f32 * cell_w,
            (max_y - min_y) as f32 * cell_h,
        )
        .expanded(cell_w, cell_h)
        .clamp_to_bounds(self.width as f32, self.height as f32)
    }

    pub(super) fn has_changes_in_rect(&self, other: &Self, rect: RectF) -> bool {
        if self.width != other.width || self.height != other.height {
            return true;
        }
        self.luma_grid
            .iter()
            .zip(&other.luma_grid)
            .enumerate()
            .any(|(index, (before, after))| {
                if before.abs_diff(*after) < 12 {
                    return false;
                }
                let x = index % CLEAN_FRAME_GRID_W;
                let y = index / CLEAN_FRAME_GRID_W;
                let cell = RectF::new(
                    x as f32 * self.width as f32 / CLEAN_FRAME_GRID_W as f32,
                    y as f32 * self.height as f32 / CLEAN_FRAME_GRID_H as f32,
                    self.width as f32 / CLEAN_FRAME_GRID_W as f32,
                    self.height as f32 / CLEAN_FRAME_GRID_H as f32,
                );
                cell.intersection(rect).is_some()
            })
    }
}


/// Computes the monitor-local physical scrollable content viewport for the active foreground
/// window, excluding the Windows taskbar (`rcWork`) and top browser chrome (tabs/URL bar) so
/// OCR, GPU scroll strip correlation, and `IDCompositionRectangleClip` stay tightly focused.
pub(super) fn foreground_content_viewport_rect(
    monitor_index: u32,
    excluded_host_hwnd: isize,
    screen_w: u32,
    screen_h: u32,
    dpi_scale: f32,
) -> Option<RectF> {
    let sw = screen_w as f32;
    let sh = screen_h as f32;
    let work_area =
        monitor_work_area_local(monitor_index).unwrap_or_else(|| RectF::new(0.0, 0.0, sw, sh));
    let mon = monitor_rect_for_index(monitor_index);

    // SAFETY: Read-only Win32 foreground window & client geometry inspection.
    let fg = unsafe { GetForegroundWindow() };
    if fg.0.is_null() || (excluded_host_hwnd != 0 && fg.0 as isize == excluded_host_hwnd) {
        return Some(work_area);
    }

    let mut client = RECT::default();
    let mut origin = POINT { x: 0, y: 0 };
    let mut class_buf = [0u16; 64];
    // SAFETY: Read-only Win32 window visibility/client/class queries on valid `fg` HWND.
    let (ok, class_len) = unsafe {
        let valid = IsWindowVisible(fg).as_bool()
            && !IsIconic(fg).as_bool()
            && GetClientRect(fg, &mut client).is_ok()
            && ClientToScreen(fg, &mut origin).as_bool();
        let len = if valid {
            GetClassNameW(fg, &mut class_buf) as usize
        } else {
            0
        };
        (valid, len)
    };
    if !ok {
        return Some(work_area);
    }

    let cw = (client.right - client.left) as f32;
    let ch = (client.bottom - client.top) as f32;
    if cw < 160.0 || ch < 120.0 {
        return Some(work_area);
    }

    let mut local = RectF::new(
        (origin.x - mon.left) as f32,
        (origin.y - mon.top) as f32,
        cw,
        ch,
    );
    let class_name = String::from_utf16_lossy(&class_buf[..class_len.min(class_buf.len())]);
    let is_browser = class_name == "Chrome_WidgetWin_1"
        || class_name == "MozillaWindowClass"
        || class_name == "ApplicationFrameWindow";

    let is_fullscreen_window = local.x <= 1.0
        && local.y <= 1.0
        && local.width >= sw - 2.0
        && local.height >= sh - 2.0;

    // Exclude static browser top chrome (tabs + address bar ~96px @ 100% DPI) when window is
    // large and NOT in F11 borderless fullscreen mode.
    if is_browser && !is_fullscreen_window && local.height > 260.0 * dpi_scale {
        let chrome_top = (96.0 * dpi_scale).round().min(local.height * 0.25);
        local.y += chrome_top;
        local.height -= chrome_top;
    }

    let clamp_bounds = if is_fullscreen_window {
        RectF::new(0.0, 0.0, sw, sh)
    } else {
        work_area
    };

    local
        .intersection(clamp_bounds)
        .filter(|r| r.width >= 160.0 && r.height >= 120.0)
        .or(Some(work_area))
}

/// Returns the monitor-local physical rectangle of the non-minimized host Control Center HWND.
pub(super) fn host_window_local_rect(raw_hwnd: isize, monitor_index: u32) -> Option<RectF> {
    if raw_hwnd == 0 {
        return None;
    }
    let hwnd = HWND(raw_hwnd as *mut core::ffi::c_void);
    let mut rc = RECT::default();
    // SAFETY: Read-only Win32 visibility, iconic state, and bounds query on a host window handle.
    let valid = unsafe {
        IsWindowVisible(hwnd).as_bool()
            && !IsIconic(hwnd).as_bool()
            && GetWindowRect(hwnd, &mut rc).is_ok()
    };
    if !valid {
        return None;
    }
    let mon = monitor_rect_for_index(monitor_index);
    let w = (rc.right - rc.left) as f32;
    let h = (rc.bottom - rc.top) as f32;
    let local = RectF::new((rc.left - mon.left) as f32, (rc.top - mon.top) as f32, w, h);
    local.is_valid().then_some(local)
}

/// Suppress OCR only when the Control Center is the foreground window at scan completion.
/// `WindowFromPoint` is unsuitable here: the full-monitor click-through overlay can be returned
/// for points over translated content and make unrelated foreground pages look like our UI.
pub(super) fn is_block_on_visible_host_window(
    host_was_foreground: bool,
    host_local_rect: Option<RectF>,
    inner: RectF,
) -> bool {
    if !host_was_foreground {
        return false;
    }
    let Some(container) = host_local_rect else {
        return false;
    };
    rect_center_inside(inner, container)
}

#[inline]
pub(super) fn capture_belongs_to_host_window(captured_hwnd: isize, host_hwnd: isize) -> bool {
    host_hwnd != 0 && captured_hwnd == host_hwnd
}

#[inline]
fn rect_center_inside(inner: RectF, container: RectF) -> bool {
    let cx = inner.x + inner.width * 0.5;
    let cy = inner.y + inner.height * 0.5;
    cx >= container.x && cx <= container.right() && cy >= container.y && cy <= container.bottom()
}

