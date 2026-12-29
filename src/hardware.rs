use serde::Serialize;
use windows::Win32::Graphics::Dxgi::{
    CreateDXGIFactory1, DXGI_ADAPTER_FLAG_SOFTWARE, IDXGIFactory1,
};
use windows::Win32::Graphics::Gdi::{DEVMODEW, ENUM_CURRENT_SETTINGS, EnumDisplaySettingsW};
use windows::Win32::System::SystemInformation::{
    GetLogicalProcessorInformationEx, GlobalMemoryStatusEx, MEMORYSTATUSEX, RelationProcessorCore,
    SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX,
};
use windows::core::PCWSTR;

use crate::capture::monitors::list_monitors;
use crate::config::AppConfig;

#[derive(Debug, Clone, Serialize)]
pub struct HardwareProfile {
    pub cpu_logical_cores: u32,
    pub total_ram_gb: f32,
    pub gpu_name: String,
    pub gpu_vram_mb: u64,
    pub is_discrete_gpu: bool,
    pub monitor_refresh_hz: u32,
    pub tier: String,
    pub recommended_fps: u32,
    pub recommended_nmt_threads: usize,
    pub recommended_gpu_flow: bool,
    pub recommended_low_impact: bool,
    pub recommended_settle_ms: u64,
    pub recommended_idle_rescan_ms: u64,
    pub recommended_cache_capacity: usize,
    pub recommended_idle_unload_secs: u64,
}

/// Probes real Windows hardware telemetry (monitor refresh rate via `EnumDisplaySettingsW`,
/// DXGI adapter VRAM, physical RAM via `GlobalMemoryStatusEx`, and logical CPU threads)
/// and synthesizes an optimal, lag-free `HardwareProfile`.
pub fn detect_hardware_profile(monitor_index: u32) -> HardwareProfile {
    let cpu_logical_cores = std::thread::available_parallelism()
        .map(|n| n.get() as u32)
        .unwrap_or(4);
    let cpu_physical_cores = query_physical_core_count(cpu_logical_cores);
    let total_ram_gb = query_total_ram_gb();
    let (gpu_name, gpu_vram_mb, is_discrete_gpu) = query_primary_gpu();
    let monitor_refresh_hz = query_monitor_refresh_hz(monitor_index);

    build_profile_from_metrics_with_topology(
        cpu_physical_cores,
        cpu_logical_cores,
        total_ram_gb,
        gpu_name,
        gpu_vram_mb,
        is_discrete_gpu,
        monitor_refresh_hz,
    )
}

/// Builds a [`HardwareProfile`] from raw metrics, approximating physical core count from logical threads.
pub fn build_profile_from_metrics(
    cpu_logical_cores: u32,
    total_ram_gb: f32,
    gpu_name: String,
    gpu_vram_mb: u64,
    is_discrete_gpu: bool,
    monitor_refresh_hz: u32,
) -> HardwareProfile {
    let approx_physical = (cpu_logical_cores / 2).max(cpu_logical_cores.min(2)).max(1);
    build_profile_from_metrics_with_topology(
        approx_physical,
        cpu_logical_cores,
        total_ram_gb,
        gpu_name,
        gpu_vram_mb,
        is_discrete_gpu,
        monitor_refresh_hz,
    )
}

/// Builds a recommended [`HardwareProfile`] (`high`, `balanced`, or `lite`) from exact CPU topology,
/// RAM, GPU tier, and monitor refresh rate.
pub fn build_profile_from_metrics_with_topology(
    cpu_physical_cores: u32,
    cpu_logical_cores: u32,
    total_ram_gb: f32,
    gpu_name: String,
    gpu_vram_mb: u64,
    is_discrete_gpu: bool,
    monitor_refresh_hz: u32,
) -> HardwareProfile {
    let clamped_hz = monitor_refresh_hz.clamp(30, 240);

    let tier = if is_discrete_gpu && cpu_logical_cores >= 8 && total_ram_gb >= 14.0 {
        "high"
    } else if cpu_logical_cores >= 4 && total_ram_gb >= 7.5 {
        "balanced"
    } else {
        "lite"
    };

    // Match capture cadence exactly to the physical monitor refresh rate (never waste 144 FPS on 60 Hz).
    let recommended_fps = match tier {
        "lite" => clamped_hz.min(60),
        _ => clamped_hz,
    };

    // Portable physical-core scaling: avoids SMT/cross-CCD oversubscription across 2-core laptops,
    // Intel hybrid P/E CPUs, and AMD multi-CCD desktops without hardcoding any single CPU model.
    let recommended_nmt_threads = match cpu_physical_cores {
        0..=2 => cpu_logical_cores.clamp(1, 2) as usize,
        3..=4 => 3,
        5..=8 => 4,
        9..=12 => 6,
        _ => 8,
    };

    // Discrete GPU (>= 1.5 GB VRAM) handles full 1px multi-strip correlation in <0.2ms;
    // weak iGPU/WARP uses lightweight DWM motion tracking.
    let recommended_gpu_flow = is_discrete_gpu || gpu_vram_mb >= 1024;

    // Normal priority by default so translation and scroll-tracking stay snappy with zero EcoQoS lag.
    let recommended_low_impact = false;

    let (recommended_settle_ms, recommended_idle_rescan_ms) = match tier {
        "high" => (105, 1200),
        "balanced" => (115, 1500),
        _ => (130, 2000),
    };

    // Firefox INT8 reloads in ~90-140ms, so 45-60s idle eviction keeps active reading instant
    // while dropping resident RAM down to ~14-22 MB whenever idle.
    let (recommended_cache_capacity, recommended_idle_unload_secs) = if total_ram_gb >= 15.0 {
        (8_192, 60)
    } else if total_ram_gb >= 7.5 {
        (4_096, 45)
    } else {
        (2_048, 30)
    };

    HardwareProfile {
        cpu_logical_cores,
        total_ram_gb: (total_ram_gb * 10.0).round() / 10.0,
        gpu_name,
        gpu_vram_mb,
        is_discrete_gpu,
        monitor_refresh_hz: clamped_hz,
        tier: tier.to_string(),
        recommended_fps,
        recommended_nmt_threads,
        recommended_gpu_flow,
        recommended_low_impact,
        recommended_settle_ms,
        recommended_idle_rescan_ms,
        recommended_cache_capacity,
        recommended_idle_unload_secs,
    }
}

/// Applies all hardware-tuned parameters to `cfg` cleanly.
pub fn apply_hardware_profile(cfg: &mut AppConfig, profile: &HardwareProfile) {
    cfg.target_fps = profile.recommended_fps;
    cfg.nmt_intra_threads = profile.recommended_nmt_threads;
    cfg.enable_gpu_optical_flow = profile.recommended_gpu_flow;
    cfg.low_impact_scheduling = profile.recommended_low_impact;
    cfg.settle_delay_ms = profile.recommended_settle_ms;
    cfg.idle_rescan_ms = profile.recommended_idle_rescan_ms;
    cfg.cache_capacity = profile.recommended_cache_capacity;
    cfg.idle_unload_secs = profile.recommended_idle_unload_secs;
}

/// Queries real physical CPU core count via Win32 `GetLogicalProcessorInformationEx(RelationProcessorCore)`,
/// scaling portably across 2-core laptops, Intel hybrid P/E CPUs, and AMD multi-CCD desktops.
pub fn query_physical_core_count(logical_fallback: u32) -> u32 {
    let mut len = 0u32;
    // SAFETY: Standard Win32 two-call buffer sizing query.
    unsafe {
        let _ = GetLogicalProcessorInformationEx(RelationProcessorCore, None, &mut len);
    }
    if len == 0 {
        return (logical_fallback / 2).max(1);
    }
    let mut buf = vec![0u8; len as usize];
    // SAFETY: `buf` is allocated to exact `len` bytes returned by the first call.
    let ok = unsafe {
        GetLogicalProcessorInformationEx(
            RelationProcessorCore,
            Some(buf.as_mut_ptr() as *mut SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX),
            &mut len,
        )
        .is_ok()
    };
    if !ok {
        return (logical_fallback / 2).max(1);
    }

    let mut cores = 0u32;
    let mut offset = 0usize;
    let limit = (len as usize).min(buf.len());
    while offset + std::mem::size_of::<u32>() * 2 <= limit {
        // SAFETY: `buf[offset..]` holds a `SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX` record whose
        // `Size` field guarantees aligned advancement to the next entry.
        let entry = unsafe {
            &*(buf.as_ptr().add(offset) as *const SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX)
        };
        if entry.Size == 0 {
            break;
        }
        cores = cores.saturating_add(1);
        offset = offset.saturating_add(entry.Size as usize);
    }
    if cores > 0 {
        cores
    } else {
        (logical_fallback / 2).max(1)
    }
}

fn query_total_ram_gb() -> f32 {
    let mut status = MEMORYSTATUSEX {
        dwLength: std::mem::size_of::<MEMORYSTATUSEX>() as u32,
        ..Default::default()
    };
    // SAFETY: Properly sized `MEMORYSTATUSEX` struct for read-only Win32 memory query.
    let ok = unsafe { GlobalMemoryStatusEx(&mut status).is_ok() };
    if ok && status.ullTotalPhys > 0 {
        (status.ullTotalPhys as f64 / (1024.0 * 1024.0 * 1024.0)) as f32
    } else {
        8.0
    }
}

fn query_primary_gpu() -> (String, u64, bool) {
    // SAFETY: Standard read-only DXGI 1.1 adapter enumeration.
    let factory: IDXGIFactory1 = match unsafe { CreateDXGIFactory1() } {
        Ok(f) => f,
        Err(_) => return ("Software / Unknown GPU".to_string(), 0, false),
    };

    let mut best_name = "Integrated / Basic GPU".to_string();
    let mut best_vram_mb = 0u64;
    let mut found_hw = false;

    for idx in 0..16u32 {
        // SAFETY: Enumerates DXGI adapter descriptors until DXGI_ERROR_NOT_FOUND.
        let Ok(adapter) = (unsafe { factory.EnumAdapters1(idx) }) else {
            break;
        };
        let Ok(desc) = (unsafe { adapter.GetDesc1() }) else {
            continue;
        };
        if (desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE.0 as u32) != 0 {
            continue;
        }
        let nul_pos = desc
            .Description
            .iter()
            .position(|&c| c == 0)
            .unwrap_or(desc.Description.len());
        let name = String::from_utf16_lossy(&desc.Description[..nul_pos])
            .trim()
            .to_string();
        let vram_mb = (desc.DedicatedVideoMemory as u64) / (1024 * 1024);
        if !found_hw || vram_mb > best_vram_mb {
            found_hw = true;
            best_vram_mb = vram_mb;
            if !name.is_empty() {
                best_name = name;
            }
        }
    }

    let is_discrete = found_hw && best_vram_mb >= 1536;
    (best_name, best_vram_mb, is_discrete)
}

fn query_monitor_refresh_hz(monitor_index: u32) -> u32 {
    let monitors = list_monitors();
    let target = monitors
        .iter()
        .find(|m| m.index == monitor_index)
        .or_else(|| monitors.first());

    let mut dm = DEVMODEW {
        dmSize: std::mem::size_of::<DEVMODEW>() as u16,
        ..Default::default()
    };

    let ok = if let Some(mon) = target {
        let wide: Vec<u16> = mon
            .device_name
            .encode_utf16()
            .chain(std::iter::once(0))
            .collect();
        // SAFETY: NUL-terminated UTF-16 display device name and properly sized `DEVMODEW`.
        unsafe {
            EnumDisplaySettingsW(PCWSTR(wide.as_ptr()), ENUM_CURRENT_SETTINGS, &mut dm).as_bool()
        }
    } else {
        // SAFETY: NULL device name queries the primary display device settings.
        unsafe { EnumDisplaySettingsW(PCWSTR::null(), ENUM_CURRENT_SETTINGS, &mut dm).as_bool() }
    };

    if ok && (30..=360).contains(&dm.dmDisplayFrequency) {
        dm.dmDisplayFrequency
    } else {
        60
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn locks_fps_to_real_monitor_hz_and_scales_threads() {
        let p60 = build_profile_from_metrics(
            12,
            16.0,
            "Radeon RX 570 Series".to_string(),
            4074,
            true,
            60,
        );
        assert_eq!(p60.tier, "high");
        assert_eq!(p60.recommended_fps, 60);
        assert_eq!(p60.recommended_nmt_threads, 4);
        assert!(p60.recommended_gpu_flow);
        assert!(!p60.recommended_low_impact);

        let p144 = build_profile_from_metrics(
            12,
            16.0,
            "Radeon RX 570 Series".to_string(),
            4074,
            true,
            144,
        );
        assert_eq!(p144.recommended_fps, 144);

        let lite = build_profile_from_metrics(4, 6.0, "Intel UHD".to_string(), 128, false, 120);
        assert_eq!(lite.tier, "lite");
        assert_eq!(lite.recommended_fps, 60);
        assert!(!lite.recommended_gpu_flow);
        assert_eq!(lite.recommended_nmt_threads, 2);
    }
}
