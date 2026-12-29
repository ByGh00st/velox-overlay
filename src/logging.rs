//! Local-time structured logging utilities shared by the CLI (`velox-overlay`) and Tauri
//! Control Center (`velox-desktop`).
//!
//! - Emits local wall-clock timestamps (`YYYY-MM-DD HH:MM:SS.mmm ±HH:MM`) via Win32
//!   `GetLocalTime` + `GetSystemTime` instead of confusing UTC `Z` stamps.
//! - Provides target-scoped `EnvFilter` presets that silence noisy third-party crate logs
//!   (such as `ort::logging` session dumps and HTTP/UI internals) while preserving high-signal
//!   Velox diagnostics.

use std::fmt;

use tracing_subscriber::EnvFilter;
use tracing_subscriber::fmt::format::Writer;
use tracing_subscriber::fmt::time::FormatTime;
use windows::Win32::Foundation::SYSTEMTIME;
use windows::Win32::System::SystemInformation::{GetLocalTime, GetSystemTime};

/// `tracing_subscriber` timestamp formatter printing local Win32 wall-clock time with UTC offset
/// (`YYYY-MM-DD HH:MM:SS.mmm ±HH:MM`).
#[derive(Clone, Copy, Debug, Default)]
pub struct LocalWin32Timer;

impl FormatTime for LocalWin32Timer {
    fn format_time(&self, w: &mut Writer<'_>) -> fmt::Result {
        write!(w, "{}", format_local_timestamp_now())
    }
}

/// Formats the current local Win32 timestamp as `YYYY-MM-DD HH:MM:SS.mmm ±HH:MM`.
pub fn format_local_timestamp_now() -> String {
    // SAFETY: Read-only Win32 system/local clock queries writing into stack-owned `SYSTEMTIME`.
    let (local, utc) = unsafe { (GetLocalTime(), GetSystemTime()) };
    format_system_time_with_offset(local, utc)
}

/// Computes the signed UTC offset in minutes between `local` and `utc` `SYSTEMTIME` readings
/// and formats `YYYY-MM-DD HH:MM:SS.mmm ±HH:MM`.
fn format_system_time_with_offset(local: SYSTEMTIME, utc: SYSTEMTIME) -> String {
    let offset_min = compute_utc_offset_minutes(local, utc);
    let sign = if offset_min < 0 { '-' } else { '+' };
    let abs_min = offset_min.unsigned_abs();
    let off_h = abs_min / 60;
    let off_m = abs_min % 60;
    format!(
        "{:04}-{:02}-{:02} {:02}:{:02}:{:02}.{:03} {}{:02}:{:02}",
        local.wYear,
        local.wMonth,
        local.wDay,
        local.wHour,
        local.wMinute,
        local.wSecond,
        local.wMilliseconds,
        sign,
        off_h,
        off_m
    )
}

/// Computes `(local - utc)` rounded to the nearest 15-minute timezone increment using day-of-week
/// modular arithmetic (handles midnight, month-end, and year-end rollovers cleanly).
fn compute_utc_offset_minutes(local: SYSTEMTIME, utc: SYSTEMTIME) -> i32 {
    let local_min = (local.wDayOfWeek as i32) * 1440
        + (local.wHour as i32) * 60
        + (local.wMinute as i32);
    let utc_min =
        (utc.wDayOfWeek as i32) * 1440 + (utc.wHour as i32) * 60 + (utc.wMinute as i32);
    let mut diff = local_min - utc_min;
    const WEEK_MIN: i32 = 7 * 1440;
    if diff > WEEK_MIN / 2 {
        diff -= WEEK_MIN;
    } else if diff < -WEEK_MIN / 2 {
        diff += WEEK_MIN;
    }
    // Round to nearest 15 minutes to absorb any sub-second boundary tick between the two calls.
    let rounded = if diff >= 0 {
        ((diff + 7) / 15) * 15
    } else {
        ((diff - 7) / 15) * 15
    };
    rounded.clamp(-12 * 60, 14 * 60)
}

/// Builds the scoped `EnvFilter` directive string for desktop file diagnostics.
///
/// Silences noisy third-party crate chatter (`ort=warn`, HTTP/WebView internals) while keeping
/// clean Velox `debug`/`info`/`warn`/`error` diagnostics when enabled.
pub fn diagnostic_filter_directive(enabled: bool) -> &'static str {
    if enabled {
        "warn,velox_overlay=debug,velox_desktop=debug,ort=warn"
    } else {
        "warn,velox_overlay=warn,velox_desktop=warn,ort=error"
    }
}

/// Constructs the runtime `EnvFilter` for the Tauri desktop diagnostic log.
pub fn build_diagnostic_filter(enabled: bool) -> EnvFilter {
    EnvFilter::new(diagnostic_filter_directive(enabled))
}

/// Constructs the CLI `EnvFilter`, honoring `RUST_LOG` when set and otherwise defaulting to
/// concise warning-only output with `ort=error`.
pub fn build_cli_log_filter() -> EnvFilter {
    EnvFilter::try_from_default_env()
        .unwrap_or_else(|_| EnvFilter::new("warn,velox_overlay=info,ort=error"))
}

/// Formats a single-line human-readable session separator written when diagnostics start.
pub fn format_session_banner(version: &str, label: &str) -> String {
    format!(
        "=== velox-overlay v{version} [{label}] session started at {} ===\n",
        format_local_timestamp_now()
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn local_timestamp_formats_with_valid_date_time_and_offset() {
        let ts = format_local_timestamp_now();
        // Example: "2026-12-29 07:05:12.345 +03:00" (30 chars)
        assert_eq!(ts.len(), 30, "unexpected timestamp format: {ts}");
        assert_eq!(&ts[4..5], "-");
        assert_eq!(&ts[7..8], "-");
        assert_eq!(&ts[10..11], " ");
        assert_eq!(&ts[13..14], ":");
        assert_eq!(&ts[16..17], ":");
        assert_eq!(&ts[19..20], ".");
        assert_eq!(&ts[23..24], " ");
        assert!(matches!(&ts[24..25], "+" | "-"));
        assert_eq!(&ts[27..28], ":");
    }

    #[test]
    fn utc_offset_handles_midnight_and_week_wraparound() {
        let utc = SYSTEMTIME {
            wYear: 2026,
            wMonth: 12,
            wDayOfWeek: 6,
            wDay: 31,
            wHour: 22,
            wMinute: 15,
            wSecond: 0,
            wMilliseconds: 0,
        };
        let local = SYSTEMTIME {
            wYear: 2027,
            wMonth: 1,
            wDayOfWeek: 0,
            wDay: 1,
            wHour: 1,
            wMinute: 15,
            wSecond: 0,
            wMilliseconds: 0,
        };
        assert_eq!(compute_utc_offset_minutes(local, utc), 180);
        let formatted = format_system_time_with_offset(local, utc);
        assert!(formatted.ends_with(" +03:00"), "got: {formatted}");
    }

    #[test]
    fn diagnostic_filter_silences_ort_info_noise_and_keeps_velox_debug() {
        let on = diagnostic_filter_directive(true);
        assert!(on.contains("velox_overlay=debug"));
        assert!(on.contains("ort=warn"));
        let off = diagnostic_filter_directive(false);
        assert!(off.contains("velox_overlay=warn"));
        assert!(off.contains("ort=error"));
        // Verify both directives parse cleanly as EnvFilter.
        let _ = build_diagnostic_filter(true);
        let _ = build_diagnostic_filter(false);
    }
}
