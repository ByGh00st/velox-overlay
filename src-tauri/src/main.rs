#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

use std::sync::Arc;

use serde::Serialize;
use tauri::menu::{Menu, MenuItem};
use tauri::tray::{MouseButton, MouseButtonState, TrayIconBuilder, TrayIconEvent};
use tauri::{Manager, State, WindowEvent};
use tracing_subscriber::EnvFilter;

use velox_overlay::capture::monitors::MonitorDescriptor;
use velox_overlay::config::{AppConfig, ByokProvider, CaptureRegion};
use velox_overlay::controller::{EngineStatusDto, OverlayController, PreviewTranslationDto};
use velox_overlay::lang::{
    LanguageInfo, SUPPORTED_LANGUAGES, is_valid_source_lang, is_valid_target_lang,
};
use velox_overlay::ocr::winrt::{InstalledOcrLanguage, list_installed_ocr_languages};
use velox_overlay::translate::byok::ByokKeyStatus;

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
fn save_config(
    state: State<'_, ManagedController>,
    config: AppConfig,
) -> Result<AppConfig, String> {
    if !is_valid_source_lang(&config.source_lang) {
        return Err(format!("geçersiz kaynak dil: {}", config.source_lang));
    }
    if !is_valid_target_lang(&config.target_lang) {
        return Err(format!("geçersiz hedef dil: {}", config.target_lang));
    }
    state.0.update_config(config).map_err(|e| e.to_string())
}

#[tauri::command]
fn start_overlay(state: State<'_, ManagedController>) -> Result<EngineStatusDto, String> {
    state.0.start().map_err(|e| e.to_string())?;
    Ok(state.0.status())
}

#[tauri::command]
fn stop_overlay(state: State<'_, ManagedController>) -> EngineStatusDto {
    state.0.stop();
    state.0.status()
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
        ctrl.translate_preview(
            &owned_text,
            source_lang.as_deref(),
            target_lang.as_deref(),
        )
        .map_err(|e| e.to_string())
    })
    .await
    .map_err(|e| format!("worker join error: {e}"))?
}

#[tauri::command]
async fn download_offline_model(state: State<'_, ManagedController>) -> Result<String, String> {
    let ctrl = Arc::clone(&state.0);
    tauri::async_runtime::spawn_blocking(move || {
        ctrl.download_offline_model().map_err(|e| e.to_string())
    })
    .await
    .map_err(|e| format!("download worker join error: {e}"))?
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
async fn download_manga_ocr(state: State<'_, ManagedController>) -> Result<String, String> {
    let ctrl = Arc::clone(&state.0);
    tauri::async_runtime::spawn_blocking(move || {
        ctrl.download_manga_ocr_model().map_err(|e| e.to_string())
    })
    .await
    .map_err(|e| format!("manga-ocr download join error: {e}"))?
}

#[tauri::command]
fn get_monitors(state: State<'_, ManagedController>) -> Vec<MonitorDescriptor> {
    state.0.list_monitors()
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
fn get_byok_status(
    state: State<'_, ManagedController>,
    provider: ByokProvider,
) -> ByokKeyStatus {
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

fn main() {
    tracing_subscriber::fmt()
        .with_env_filter(
            EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new("info")),
        )
        .init();

    let controller = Arc::new(OverlayController::new());

    tauri::Builder::default()
        .manage(ManagedController(Arc::clone(&controller)))
        .setup(|app| {
            let show_item = MenuItem::with_id(app, "show", "Kontrol Panelini Aç", true, None::<&str>)?;
            let toggle_item = MenuItem::with_id(app, "toggle", "Çeviri Katmanını Aç / Kapat", true, None::<&str>)?;
            let quit_item = MenuItem::with_id(app, "quit", "Çıkış", true, None::<&str>)?;
            let menu = Menu::with_items(app, &[&show_item, &toggle_item, &quit_item])?;

            let mut tray_builder = TrayIconBuilder::new()
                .menu(&menu)
                .tooltip("Velox Overlay — Çoklu Dil Ekran Çeviri");

            if let Some(icon) = app.default_window_icon().cloned() {
                tray_builder = tray_builder.icon(icon);
            }

            tray_builder
                .on_menu_event(|app, event| match event.id.as_ref() {
                    "show" => {
                        if let Some(win) = app.get_webview_window("main") {
                            let _ = win.show();
                            let _ = win.set_focus();
                        }
                    }
                    "toggle" => {
                        let ctrl = app.state::<ManagedController>();
                        if ctrl.0.status().running {
                            ctrl.0.toggle_visible();
                        } else {
                            let _ = ctrl.0.start();
                        }
                    }
                    "quit" => {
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
                        && let Some(win) = tray.app_handle().get_webview_window("main")
                    {
                        let _ = win.show();
                        let _ = win.set_focus();
                    }
                })
                .build(app)?;

            Ok(())
        })
        .on_window_event(|window, event| {
            // If the live overlay is running, closing the control window hides it to tray
            // instead of terminating the active translation session.
            if let WindowEvent::CloseRequested { api, .. } = event {
                let ctrl = window.app_handle().state::<ManagedController>();
                if ctrl.0.status().running {
                    api.prevent_close();
                    let _ = window.hide();
                }
            }
        })
        .invoke_handler(tauri::generate_handler![
            get_status,
            get_config,
            save_config,
            start_overlay,
            stop_overlay,
            toggle_visible,
            toggle_paused,
            force_rescan,
            get_languages,
            translate_preview,
            download_offline_model,
            download_paddle_ocr,
            download_manga_ocr,
            get_monitors,
            select_capture_region,
            clear_capture_region,
            get_byok_status,
            save_byok_key,
        ])
        .run(tauri::generate_context!())
        .expect("failed to launch Velox Overlay desktop app");
}
