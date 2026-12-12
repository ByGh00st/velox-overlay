use std::path::Path;

use windows::Win32::System::Registry::{
    HKEY, HKEY_CURRENT_USER, KEY_QUERY_VALUE, KEY_SET_VALUE, REG_SZ, RegCloseKey, RegDeleteValueW,
    RegOpenKeyExW, RegQueryValueExW, RegSetValueExW,
};
use windows::core::w;

use crate::error::AppError;

const RUN_KEY: windows::core::PCWSTR = w!("Software\\Microsoft\\Windows\\CurrentVersion\\Run");
const VALUE_NAME: windows::core::PCWSTR = w!("VeloxOverlay");

/// Formats the quoted HKCU Run command line with `--minimized` so Velox starts quietly in tray.
pub fn format_autostart_command(exe_path: &Path) -> String {
    format!("\"{}\" --minimized", exe_path.display())
}

/// Checks whether Velox Overlay is currently registered in the current user's Windows Startup key.
pub fn is_autostart_enabled() -> bool {
    let mut hkey = HKEY::default();
    // SAFETY: Standard read-only registry open on `HKCU\...\Run`; handle closed before return.
    unsafe {
        if RegOpenKeyExW(
            HKEY_CURRENT_USER,
            RUN_KEY,
            Some(0),
            KEY_QUERY_VALUE,
            &mut hkey,
        )
        .is_err()
        {
            return false;
        }
        let exists = RegQueryValueExW(hkey, VALUE_NAME, None, None, None, None).is_ok();
        let _ = RegCloseKey(hkey);
        exists
    }
}

/// Enables or disables automatic launch on Windows sign-in (`HKCU\...\Run`, no Admin required).
pub fn set_autostart_enabled(enabled: bool) -> Result<bool, AppError> {
    let command = if enabled {
        let exe = std::env::current_exe()
            .map_err(|e| AppError::Config(format!("failed to resolve current exe path: {e}")))?;
        format_autostart_command(&exe)
    } else {
        String::new()
    };

    let mut hkey = HKEY::default();
    // SAFETY: Opens current user's Run key with `KEY_SET_VALUE`; closed deterministically below.
    unsafe {
        RegOpenKeyExW(
            HKEY_CURRENT_USER,
            RUN_KEY,
            Some(0),
            KEY_SET_VALUE,
            &mut hkey,
        )
        .ok()
        .map_err(|e| AppError::Config(format!("failed to open Startup registry key: {e}")))?;
    }

    let result = if enabled {
        let mut wide: Vec<u16> = command.encode_utf16().collect();
        wide.push(0);
        let byte_len = wide.len() * std::mem::size_of::<u16>();
        // SAFETY: `wide` is NUL-terminated UTF-16 and `bytes` borrows it for `RegSetValueExW`.
        let set_res = unsafe {
            let bytes = std::slice::from_raw_parts(wide.as_ptr().cast::<u8>(), byte_len);
            RegSetValueExW(hkey, VALUE_NAME, Some(0), REG_SZ, Some(bytes))
        };
        set_res
            .ok()
            .map_err(|e| AppError::Config(format!("failed to write Startup value: {e}")))
            .map(|()| true)
    } else {
        // SAFETY: Deleting a missing value is benign; report disabled cleanly.
        unsafe {
            let _ = RegDeleteValueW(hkey, VALUE_NAME);
        }
        Ok(false)
    };

    // SAFETY: Matches successful `RegOpenKeyExW` above.
    unsafe {
        let _ = RegCloseKey(hkey);
    }
    result
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    #[test]
    fn formats_quoted_autostart_command_for_paths_with_spaces() {
        let p = PathBuf::from(r"C:\Program Files\Velox Overlay\velox-desktop.exe");
        assert_eq!(
            format_autostart_command(&p),
            "\"C:\\Program Files\\Velox Overlay\\velox-desktop.exe\" --minimized"
        );
    }
}
