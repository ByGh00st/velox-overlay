#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use serde::Serialize;
use tauri::menu::{Menu, MenuItem};
use tauri::tray::{MouseButton, MouseButtonState, TrayIconBuilder, TrayIconEvent};
use tauri::{AppHandle, Emitter, Manager, RunEvent, State, WebviewWindowBuilder};
mod diagnostic_log;

use velox_overlay::audio::wasapi::{AudioDeviceInfo, AudioTargetWindow};
use velox_overlay::capture::monitors::MonitorDescriptor;
use velox_overlay::config::{AppConfig, ByokProvider, CaptureRegion};
use velox_overlay::controller::{EngineStatusDto, OverlayController, PreviewTranslationDto};
use velox_overlay::hardware::HardwareProfile;
use velox_overlay::lang::{
    LanguageInfo, SUPPORTED_LANGUAGES, is_valid_source_lang, is_valid_target_lang,
};
use velox_overlay::ocr::winrt::{InstalledOcrLanguage, list_installed_ocr_languages};
use velox_overlay::translate::byok::ByokKeyStatus;
use velox_overlay::translate::downloader::{DownloadProgressEvent, OfflinePairInfo};

#[derive(Debug, Clone, Serialize)]
struct LanguageCatalogEntry {
    #[serde(flatten)]
    info: LanguageInfo,
    ocr_installed: bool,
}

#[derive(Debug, Clone, Serialize)]
struct LanguageCatalogDto {
    languages: Vec<LanguageCatalogEntry>,
    installed_ocr: Vec<InstalledOcrLanguage>,
}

struct ManagedController(Arc<OverlayController>);

#[tauri::command]
fn get_status(state: State<'_, ManagedController>) -> EngineStatusDto {
    state.0.status()
}

#[tauri::command]
fn get_config(state: State<'_, ManagedController>) -> AppConfig {
    state.0.config()
}

#[tauri::command]
async fn save_config(
    state: State<'_, ManagedController>,
    config: AppConfig,
) -> Result<AppConfig, String> {
    if !is_valid_source_lang(&config.source_lang) {
        return Err(format!("geçersiz kaynak dil: {}", config.source_lang));
    }
    if !is_valid_target_lang(&config.target_lang) {
        return Err(format!("geçersiz hedef dil: {}", config.target_lang));
    }
    let diagnostics_enabled = config.diagnostic_logs_enabled;
    let ctrl = Arc::clone(&state.0);
    let previous_diagnostics = ctrl.config().diagnostic_logs_enabled;
    // Apply diagnostic log gate BEFORE `update_config` so any engine restart immediately logs
    // its startup/capture telemetry instead of losing startup traces when toggling logs ON.
    diagnostic_log::set_enabled(diagnostics_enabled);
    let result = tauri::async_runtime::spawn_blocking(move || {
        ctrl.update_config(config).map_err(|e| e.to_string())
    })
    .await
    .map_err(|e| format!("save_config join error: {e}"));
    match result {
        Ok(Ok(saved)) => Ok(saved),
        Ok(Err(err)) => {
            diagnostic_log::set_enabled(previous_diagnostics);
            Err(err)
        }
        Err(err) => {
            diagnostic_log::set_enabled(previous_diagnostics);
            Err(err)
        }
    }
}

#[tauri::command]
async fn start_overlay(
    app: AppHandle,
    state: State<'_, ManagedController>,
) -> Result<EngineStatusDto, String> {
    register_host_window_hwnd(&app, &state.0);
    let ctrl = Arc::clone(&state.0);
    tauri::async_runtime::spawn_blocking(move || {
        ctrl.start().map_err(|e| e.to_string())?;
        Ok(ctrl.status())
    })
    .await
    .map_err(|e| format!("start_overlay join error: {e}"))?
}

#[tauri::command]
async fn stop_overlay(state: State<'_, ManagedController>) -> Result<EngineStatusDto, String> {
    let ctrl = Arc::clone(&state.0);
    tauri::async_runtime::spawn_blocking(move || {
        ctrl.stop();
        ctrl.status()
    })
    .await
    .map_err(|e| format!("stop_overlay join error: {e}"))
}

#[tauri::command]
async fn use_online_fallback_for_session(
    state: State<'_, ManagedController>,
) -> Result<EngineStatusDto, String> {
    let ctrl = Arc::clone(&state.0);
    tauri::async_runtime::spawn_blocking(move || {
        ctrl.use_online_fallback_for_session()
            .map_err(|e| e.to_string())?;
        Ok(ctrl.status())
    })
    .await
    .map_err(|e| format!("online fallback selection join error: {e}"))?
}

#[tauri::command]
fn toggle_visible(state: State<'_, ManagedController>) -> EngineStatusDto {
    state.0.toggle_visible();
    state.0.status()
}

#[tauri::command]
fn toggle_paused(state: State<'_, ManagedController>) -> EngineStatusDto {
    state.0.toggle_paused();
    state.0.status()
}

#[tauri::command]
fn force_rescan(state: State<'_, ManagedController>) -> EngineStatusDto {
    state.0.request_rescan();
    state.0.status()
}

#[tauri::command]
fn get_languages() -> LanguageCatalogDto {
    let installed_ocr = list_installed_ocr_languages();
    let installed_prefixes: Vec<String> = installed_ocr
        .iter()
        .map(|l| {
            l.tag
                .split('-')
                .next()
                .unwrap_or(&l.tag)
                .to_ascii_lowercase()
        })
        .collect();

    let languages = SUPPORTED_LANGUAGES
        .iter()
        .copied()
        .map(|info| {
            let tag_prefix = info
                .ocr_tag
                .split('-')
                .next()
                .unwrap_or(info.ocr_tag)
                .to_ascii_lowercase();
            let ocr_installed = installed_ocr
                .iter()
                .any(|o| o.tag.eq_ignore_ascii_case(info.ocr_tag))
                || installed_prefixes.iter().any(|p| p == &tag_prefix);
            LanguageCatalogEntry {
                info,
                ocr_installed,
            }
        })
        .collect();

    LanguageCatalogDto {
        languages,
        installed_ocr,
    }
}

#[tauri::command]
async fn translate_preview(
    state: State<'_, ManagedController>,
    text: String,
    source_lang: Option<String>,
    target_lang: Option<String>,
) -> Result<PreviewTranslationDto, String> {
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return Err("Çevrilecek metin boş olamaz.".to_string());
    }
    if trimmed.chars().count() > 2000 {
        return Err("Önizleme metni en fazla 2000 karakter olabilir.".to_string());
    }
    if let Some(ref s) = source_lang
        && !is_valid_source_lang(s)
    {
        return Err(format!("Geçersiz kaynak dil: {s}"));
    }
    if let Some(ref t) = target_lang
        && !is_valid_target_lang(t)
    {
        return Err(format!("Geçersiz hedef dil: {t}"));
    }

    let ctrl = Arc::clone(&state.0);
    let owned_text = trimmed.to_string();
    tauri::async_runtime::spawn_blocking(move || {
        ctrl.translate_preview(&owned_text, source_lang.as_deref(), target_lang.as_deref())
            .map_err(|e| e.to_string())
    })
    .await
    .map_err(|e| format!("worker join error: {e}"))?
}

#[tauri::command]
async fn download_offline_model(
    app: AppHandle,
    state: State<'_, ManagedController>,
) -> Result<String, String> {
    let ctrl = Arc::clone(&state.0);
    tauri::async_runtime::spawn_blocking(move || {
        let emitter = move |ev: DownloadProgressEvent| {
            let _ = app.emit("offline-pack-progress", &ev);
        };
        ctrl.download_active_offline_route(Some(&emitter))
            .map(|pairs| pairs.join(", "))
            .map_err(|e| e.to_string())
    })
    .await
    .map_err(|e| format!("download worker join error: {e}"))?
}

#[tauri::command]
fn list_offline_pairs(state: State<'_, ManagedController>) -> Vec<OfflinePairInfo> {
    state.0.list_offline_pairs()
}

#[tauri::command]
async fn download_offline_pair(
    app: AppHandle,
    state: State<'_, ManagedController>,
    pair_id: String,
) -> Result<OfflinePairInfo, String> {
    let ctrl = Arc::clone(&state.0);
    tauri::async_runtime::spawn_blocking(move || {
        let emitter = move |ev: DownloadProgressEvent| {
            let _ = app.emit("offline-pack-progress", &ev);
        };
        ctrl.download_offline_pair(&pair_id, Some(&emitter))
            .map_err(|e| e.to_string())
    })
    .await
    .map_err(|e| format!("offline pair download join error: {e}"))?
}

#[tauri::command]
async fn delete_offline_pair(
    state: State<'_, ManagedController>,
    pair_id: String,
) -> Result<bool, String> {
    let ctrl = Arc::clone(&state.0);
    tauri::async_runtime::spawn_blocking(move || {
        ctrl.delete_offline_pair(&pair_id)
            .map_err(|e| e.to_string())
    })
    .await
    .map_err(|e| format!("offline pair delete join error: {e}"))?
}

#[tauri::command]
async fn setup_local_english_to_turkish(
    state: State<'_, ManagedController>,
) -> Result<EngineStatusDto, String> {
    let ctrl = Arc::clone(&state.0);
    tauri::async_runtime::spawn_blocking(move || {
        ctrl.setup_local_english_to_turkish()
            .map_err(|e| e.to_string())
    })
    .await
    .map_err(|e| format!("local setup worker join error: {e}"))?
}

#[tauri::command]
async fn download_paddle_ocr(state: State<'_, ManagedController>) -> Result<String, String> {
    let ctrl = Arc::clone(&state.0);
    tauri::async_runtime::spawn_blocking(move || {
        ctrl.download_paddle_ocr_pack().map_err(|e| e.to_string())
    })
    .await
    .map_err(|e| format!("paddle download join error: {e}"))?
}

#[tauri::command]
async fn install_language_pack(
    state: State<'_, ManagedController>,
    lang_code: String,
) -> Result<String, String> {
    if !is_valid_source_lang(&lang_code) {
        return Err(format!("Geçersiz dil kodu: {lang_code}"));
    }
    let ctrl = Arc::clone(&state.0);
    tauri::async_runtime::spawn_blocking(move || {
        ctrl.install_language_pack(&lang_code)
            .map_err(|e| e.to_string())
    })
    .await
    .map_err(|e| format!("language pack install join error: {e}"))?
}

#[tauri::command]
async fn download_manga_ocr(state: State<'_, ManagedController>) -> Result<String, String> {
    let ctrl = Arc::clone(&state.0);
    tauri::async_runtime::spawn_blocking(move || {
        ctrl.download_manga_ocr_model().map_err(|e| e.to_string())
    })
    .await
    .map_err(|e| format!("manga-ocr download join error: {e}"))?
}

#[tauri::command]
async fn download_whisper_model(
    app: tauri::AppHandle,
    state: State<'_, ManagedController>,
) -> Result<String, String> {
    let ctrl = Arc::clone(&state.0);
    tauri::async_runtime::spawn_blocking(move || {
        let cb = move |ev: velox_overlay::translate::downloader::DownloadProgressEvent| {
            let _ = app.emit("offline-pack-progress", &ev);
        };
        ctrl.download_whisper_model(Some(&cb))
            .map_err(|e| e.to_string())
    })
    .await
    .map_err(|e| format!("whisper download join error: {e}"))?
}

#[tauri::command]
async fn delete_whisper_model(state: State<'_, ManagedController>) -> Result<bool, String> {
    let ctrl = Arc::clone(&state.0);
    tauri::async_runtime::spawn_blocking(move || {
        ctrl.delete_whisper_model().map_err(|e| e.to_string())
    })
    .await
    .map_err(|e| format!("whisper delete join error: {e}"))?
}

#[tauri::command]
fn get_audio_devices(state: State<'_, ManagedController>) -> Vec<AudioDeviceInfo> {
    state.0.list_audio_devices()
}

#[tauri::command]
fn get_audio_windows(state: State<'_, ManagedController>) -> Vec<AudioTargetWindow> {
    state.0.list_audio_windows()
}

#[tauri::command]
fn set_autostart(state: State<'_, ManagedController>, enabled: bool) -> Result<bool, String> {
    state.0.set_autostart(enabled).map_err(|e| e.to_string())
}

#[tauri::command]
fn get_monitors(state: State<'_, ManagedController>) -> Vec<MonitorDescriptor> {
    state.0.list_monitors()
}

#[derive(Debug, Clone, Serialize)]
struct AutoTuneResultDto {
    config: AppConfig,
    profile: HardwareProfile,
}

#[tauri::command]
fn get_hardware_profile(state: State<'_, ManagedController>) -> HardwareProfile {
    state.0.hardware_profile()
}

#[tauri::command]
async fn auto_tune_hardware(
    state: State<'_, ManagedController>,
) -> Result<AutoTuneResultDto, String> {
    let ctrl = Arc::clone(&state.0);
    tauri::async_runtime::spawn_blocking(move || {
        ctrl.auto_tune_hardware()
            .map(|(config, profile)| AutoTuneResultDto { config, profile })
            .map_err(|e| e.to_string())
    })
    .await
    .map_err(|e| format!("auto_tune_hardware join error: {e}"))?
}

#[tauri::command]
async fn select_capture_region(
    app: tauri::AppHandle,
    state: State<'_, ManagedController>,
) -> Result<Option<CaptureRegion>, String> {
    if let Some(win) = app.get_webview_window("main") {
        let _ = win.hide();
    }
    let ctrl = Arc::clone(&state.0);
    let result = tauri::async_runtime::spawn_blocking(move || {
        // Give DWM 120ms to hide the settings window cleanly before dimming the screen.
        std::thread::sleep(std::time::Duration::from_millis(120));
        ctrl.select_region_interactive().map_err(|e| e.to_string())
    })
    .await
    .map_err(|e| format!("region selector join error: {e}"))?;

    if let Some(win) = app.get_webview_window("main") {
        let _ = win.show();
        let _ = win.set_focus();
    }
    result
}

#[tauri::command]
fn clear_capture_region(state: State<'_, ManagedController>) -> Result<AppConfig, String> {
    state.0.clear_region().map_err(|e| e.to_string())
}

#[tauri::command]
fn get_byok_status(state: State<'_, ManagedController>, provider: ByokProvider) -> ByokKeyStatus {
    state.0.get_byok_status(provider)
}

#[tauri::command]
fn save_byok_key(
    state: State<'_, ManagedController>,
    provider: ByokProvider,
    api_key: String,
) -> Result<ByokKeyStatus, String> {
    if api_key.chars().count() > 512 {
        return Err("API anahtarı çok uzun.".to_string());
    }
    state
        .0
        .save_byok_key(provider, &api_key)
        .map_err(|e| e.to_string())
}

/// Registers the main Control Center window's Win32 HWND with `OverlayController` so the
/// live OCR worker never self-captures or paints translation boxes over Velox's own UI.
fn register_host_window_hwnd(app: &AppHandle, ctrl: &OverlayController) {
    if let Some(win) = app.get_webview_window("main")
        && let Ok(hwnd) = win.hwnd()
    {
        ctrl.set_excluded_host_hwnd(hwnd.0 as isize);
    }
}

/// Opens or recreates the main settings WebView window on demand so closing to tray
/// completely destroys `msedgewebview2.exe` child processes and reclaims 100% of WebView RAM.
fn show_or_recreate_main_window(app: &AppHandle) {
    if let Some(win) = app.get_webview_window("main") {
        let _ = win.show();
        let _ = win.set_focus();
        register_host_window_hwnd(app, &app.state::<ManagedController>().0);
        return;
    }
    if let Some(win_cfg) = app.config().app.windows.first()
        && let Ok(win) = WebviewWindowBuilder::from_config(app, win_cfg).and_then(|b| b.build())
    {
        let _ = win.show();
        let _ = win.set_focus();
        register_host_window_hwnd(app, &app.state::<ManagedController>().0);
    }
}

fn main() {
    // Runtime logs default to WARN and produce no files unless Diagnostics is enabled in Settings.
    diagnostic_log::initialize();

    let controller = Arc::new(OverlayController::new());
    diagnostic_log::set_enabled(controller.config().diagnostic_logs_enabled);
    std::panic::set_hook(Box::new(|info| {
        if diagnostic_log::is_enabled() {
            tracing::error!(panic = %info, "application panic");
        }
    }));
    let start_minimized = std::env::args().any(|a| a == "--minimized");
    let explicit_quit = Arc::new(AtomicBool::new(false));
    let quit_flag_menu = Arc::clone(&explicit_quit);
    let quit_flag_run = Arc::clone(&explicit_quit);
    let ctrl_run = Arc::clone(&controller);

    let app = tauri::Builder::default()
        .manage(ManagedController(Arc::clone(&controller)))
        .setup(move |app| {
            let is_en = app
                .state::<ManagedController>()
                .0
                .config()
                .ui_lang
                .eq_ignore_ascii_case("en");
            let show_item = MenuItem::with_id(
                app,
                "show",
                if is_en {
                    "Open Control Center"
                } else {
                    "Kontrol Panelini Aç"
                },
                true,
                None::<&str>,
            )?;
            let toggle_item = MenuItem::with_id(
                app,
                "toggle",
                if is_en {
                    "Toggle Overlay (Ctrl+Alt+T)"
                } else {
                    "Çeviri Katmanını Aç / Kapat (Ctrl+Alt+T)"
                },
                true,
                None::<&str>,
            )?;
            let quit_item = MenuItem::with_id(
                app,
                "quit",
                if is_en { "Quit" } else { "Çıkış" },
                true,
                None::<&str>,
            )?;
            let menu = Menu::with_items(app, &[&show_item, &toggle_item, &quit_item])?;

            let mut tray_builder = TrayIconBuilder::new()
                .menu(&menu)
                .tooltip("Velox Overlay — Real-Time Screen Translator");

            if let Some(icon) = app.default_window_icon().cloned() {
                tray_builder = tray_builder.icon(icon);
            }

            let qf = Arc::clone(&quit_flag_menu);
            tray_builder
                .on_menu_event(move |app, event| match event.id.as_ref() {
                    "show" => show_or_recreate_main_window(app),
                    "toggle" => {
                        let ctrl = app.state::<ManagedController>();
                        if ctrl.0.is_running() {
                            ctrl.0.toggle_visible();
                        } else {
                            let _ = ctrl.0.start();
                        }
                    }
                    "quit" => {
                        qf.store(true, Ordering::Release);
                        let ctrl = app.state::<ManagedController>();
                        ctrl.0.stop();
                        app.exit(0);
                    }
                    _ => {}
                })
                .on_tray_icon_event(|tray, event| {
                    if let TrayIconEvent::Click {
                        button: MouseButton::Left,
                        button_state: MouseButtonState::Up,
                        ..
                    } = event
                    {
                        show_or_recreate_main_window(tray.app_handle());
                    }
                })
                .build(app)?;

            // Register initial Settings HWND so live OCR never self-captures our own UI.
            register_host_window_hwnd(app.handle(), &app.state::<ManagedController>().0);

            // When launched via Windows Startup (`--minimized`), immediately start the live
            // overlay and close the initial WebView2 settings window so RAM stays minimal in tray.
            if start_minimized {
                let ctrl = app.state::<ManagedController>();
                ctrl.0.set_excluded_host_hwnd(0);
                let _ = ctrl.0.start();
                if let Some(win) = app.get_webview_window("main") {
                    let _ = win.close();
                }
            }

            Ok(())
        })
        .invoke_handler(tauri::generate_handler![
            get_status,
            get_config,
            save_config,
            start_overlay,
            stop_overlay,
            use_online_fallback_for_session,
            toggle_visible,
            toggle_paused,
            force_rescan,
            get_languages,
            translate_preview,
            download_offline_model,
            list_offline_pairs,
            download_offline_pair,
            delete_offline_pair,
            setup_local_english_to_turkish,
            download_paddle_ocr,
            install_language_pack,
            download_manga_ocr,
            download_whisper_model,
            delete_whisper_model,
            get_audio_devices,
            get_audio_windows,
            set_autostart,
            get_monitors,
            get_hardware_profile,
            auto_tune_hardware,
            select_capture_region,
            clear_capture_region,
            get_byok_status,
            save_byok_key,
        ])
        .build(tauri::generate_context!())
        .expect("failed to build Velox Overlay desktop app");

    app.run(move |_app_handle, event| {
        // When the user closes the Settings window while the live overlay is running,
        // let the WebView2 window destroy completely (reclaiming 100% of msedgewebview2.exe RAM!)
        // while keeping the tray + native DirectComposition overlay alive in the background.
        if let RunEvent::ExitRequested { api, .. } = event
            && !quit_flag_run.load(Ordering::Acquire)
            && ctrl_run.is_running()
        {
            api.prevent_exit();
            ctrl_run.set_excluded_host_hwnd(0);
            velox_overlay::translate::marian_onnx::trim_process_working_set();
        }
    });
}
