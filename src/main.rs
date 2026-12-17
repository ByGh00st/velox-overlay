use std::time::Instant;

use tracing_subscriber::EnvFilter;
use velox_overlay::app::run_overlay_app;
use velox_overlay::config::{AppConfig, TranslatorMode};
use velox_overlay::lang::is_offline_pair_supported;
use velox_overlay::ocr::OcrBackend;
use velox_overlay::ocr::winrt::WinRtOcrBackend;
use velox_overlay::translate::Translator;
use velox_overlay::translate::byok::{ByokSecretStore, ContextAwareByokTranslator};
use velox_overlay::translate::downloader::{ensure_en_tr_model, is_offline_route_ready};
use velox_overlay::translate::marian_onnx::{MarianOnnxTranslator, current_working_set_mb};
use velox_overlay::translate::ultra_lite::UltraLiteTranslator;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    tracing_subscriber::fmt()
        .with_env_filter(
            EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new("warn")),
        )
        .init();

    let mut cfg = AppConfig::load_or_default()?;
    let args: Vec<String> = std::env::args().skip(1).collect();

    // Parse optional `--mode ultra-lite|offline`, `--from LANG`, `--to LANG` flags.
    let mut positional: Vec<String> = Vec::new();
    let mut i = 0;
    while i < args.len() {
        if args[i] == "--mode" && i + 1 < args.len() {
            match args[i + 1].as_str() {
                "ultra-lite" | "ultra_lite" | "lite" => {
                    cfg.translator_mode = TranslatorMode::UltraLite;
                }
                "offline" | "local" => {
                    cfg.translator_mode = TranslatorMode::Offline;
                }
                other => {
                    eprintln!("Unknown mode '{other}'. Use --mode ultra-lite or --mode offline.");
                    std::process::exit(2);
                }
            }
            i += 2;
        } else if args[i] == "--from" && i + 1 < args.len() {
            cfg.source_lang = args[i + 1].clone();
            i += 2;
        } else if args[i] == "--to" && i + 1 < args.len() {
            cfg.target_lang = args[i + 1].clone();
            i += 2;
        } else if args[i] == "--subtitle-mode" || args[i] == "--game-mode" {
            cfg.subtitle_mode = true;
            i += 1;
        } else if args[i] == "--visible-in-capture" {
            cfg.visible_in_capture = true;
            i += 1;
        } else if args[i] == "--audio-captions" || args[i] == "--whisper" {
            cfg.audio_caption_mode = true;
            i += 1;
        } else {
            positional.push(args[i].clone());
            i += 1;
        }
    }
    cfg.sanitize();

    match positional.first().map(String::as_str) {
        Some("--help" | "-h") => {
            println!(
                "velox-overlay v{}\n\
                 Ultra-lightweight Windows 10/11 real-time screen translation overlay (20 languages)\n\n\
                 USAGE:\n\
                   velox-overlay [--from auto|en|ja|...] [--to tr|en|de|...] [--mode ultra-lite|offline] [--subtitle-mode]\n\
                   velox-overlay --download-model                 Download offline ONNX INT8+Q4 model (EN->TR)\n\
                   velox-overlay --translate [--from ..] [--to ..] TEXT   Translate text & report latency + RAM\n\
                   velox-overlay --check-env                      Inspect WinRT OCR & mode readiness\n\n\
                 MODES:\n\
                   ultra-lite       Default. < 25 MB RAM always, 0% CPU burst, 0 FPS game impact (20 languages)\n\
                   offline          100% internet-free local ONNX model (EN->TR) with 20s idle RAM auto-unload\n\
                   --subtitle-mode   Fast 200ms Cinema & Fullscreen Game subtitle band mode\n\
                   --audio-captions  100% local WASAPI Loopback + Whisper-Tiny ONNX live speech captions\n\n\
                 HOTKEYS (Customizable, Default Conflict-Free Ctrl+Alt):\n\
                   Ctrl+Alt+T  Toggle overlay visibility\n\
                   Ctrl+Alt+S  Interactive region-select capture\n\
                   Ctrl+Alt+G  Toggle Cinema & Game Subtitle Mode\n\
                   Ctrl+Alt+A  Toggle Live System Audio Captions (WASAPI + Whisper)\n\
                   Ctrl+Alt+P  Pause / resume tracking\n\
                   Ctrl+Alt+R  Force immediate full-screen rescan\n\
                   Ctrl+Alt+Q  Stop active overlay engine\n\
                   Ctrl+Alt+X  Hard shutdown (instant emergency process exit)",
                env!("CARGO_PKG_VERSION")
            );
            Ok(())
        }
        Some("--download-model") => {
            let paths = ensure_en_tr_model(&cfg.model_dir, true)?;
            println!("Offline model ready at: {}", cfg.model_dir.display());
            println!("  encoder: {}", paths.encoder.display());
            println!("  decoder_merged: {}", paths.decoder_merged.display());
            Ok(())
        }
        Some("--check-env") => {
            let ocr = WinRtOcrBackend::new(&cfg.preferred_ocr_lang)?;
            let model_paths =
                velox_overlay::translate::downloader::ModelPaths::from_dir(&cfg.model_dir);
            println!("Active translator mode    : {:?}", cfg.translator_mode);
            println!("WinRT OCR active language : {}", ocr.language_tag());
            println!(
                "Preferred en-US installed : {}",
                ocr.is_preferred_installed()
            );
            println!("Model directory           : {}", cfg.model_dir.display());
            println!("Offline ONNX model ready  : {}", model_paths.all_present());
            println!("Idle RAM unload (offline) : {}s", cfg.idle_unload_secs);
            println!(
                "Current process RAM       : {:.1} MB",
                current_working_set_mb()
            );
            Ok(())
        }
        Some("--translate") => {
            let text = positional[1..].join(" ");
            if text.trim().is_empty() {
                eprintln!("Usage: velox-overlay --translate [--mode ultra-lite|offline] \"Text\"");
                std::process::exit(2);
            }
            match cfg.translator_mode {
                TranslatorMode::UltraLite => {
                    let translator = UltraLiteTranslator::new(&cfg.source_lang, &cfg.target_lang);
                    let t_inf = Instant::now();
                    let translated = translator.translate_one(&text)?;
                    let inf_ms = t_inf.elapsed().as_millis();
                    let ram = current_working_set_mb();
                    println!("[{} -> {}] SRC: {text}", cfg.source_lang, cfg.target_lang);
                    println!(
                        "[{} -> {}] OUT: {translated}",
                        cfg.source_lang, cfg.target_lang
                    );
                    println!(
                        "(mode: ultra-lite | inference: {inf_ms} ms | total RAM: {ram:.1} MB)"
                    );
                }
                TranslatorMode::Byok => {
                    let key = ByokSecretStore::get_key(cfg.byok_provider);
                    let translator = ContextAwareByokTranslator::new(
                        cfg.byok_provider,
                        key,
                        cfg.byok_endpoint.clone(),
                        cfg.byok_model.clone(),
                        cfg.source_lang.clone(),
                        cfg.target_lang.clone(),
                        cfg.manga_mode,
                        cfg.byok_context_window,
                    )?;
                    let t_inf = Instant::now();
                    let translated = translator.translate_one(&text)?;
                    let inf_ms = t_inf.elapsed().as_millis();
                    let ram = current_working_set_mb();
                    println!("[{} -> {}] SRC: {text}", cfg.source_lang, cfg.target_lang);
                    println!(
                        "[{} -> {}] OUT: {translated}",
                        cfg.source_lang, cfg.target_lang
                    );
                    println!(
                        "(mode: {} | inference: {inf_ms} ms | total RAM: {ram:.1} MB)",
                        translator.model_name()
                    );
                }
                TranslatorMode::Offline => {
                    if !is_offline_pair_supported(&cfg.source_lang, &cfg.target_lang) {
                        return Err(format!(
                            "Offline translation supports English -> Turkish only; selected pair is {} -> {}.",
                            cfg.source_lang, cfg.target_lang
                        )
                        .into());
                    }
                    let t_load = Instant::now();
                    let translator = MarianOnnxTranslator::load(
                        &cfg.model_dir,
                        cfg.auto_download_model,
                        cfg.nmt_intra_threads,
                        cfg.max_decode_tokens,
                    )?;
                    let load_ms = t_load.elapsed().as_millis();

                    let t_inf = Instant::now();
                    let translated = translator.translate_one(&text)?;
                    let inf_ms = t_inf.elapsed().as_millis();
                    let active_ram = current_working_set_mb();
                    translator.unload_now();
                    let idle_ram = current_working_set_mb();

                    println!("EN: {text}");
                    println!("TR: {translated}");
                    println!(
                        "(mode: offline | init: {load_ms} ms | inference: {inf_ms} ms | active RAM: {active_ram:.1} MB | idle RAM: {idle_ram:.1} MB)"
                    );
                }
            }
            Ok(())
        }
        _ => {
            if cfg.translator_mode == TranslatorMode::Offline {
                let supported = is_offline_pair_supported(&cfg.source_lang, &cfg.target_lang);
                let installed =
                    is_offline_route_ready(&cfg.model_dir, &cfg.source_lang, &cfg.target_lang);
                if !supported {
                    eprintln!(
                        "Offline translation is unavailable for {} -> {}. No text will be sent online automatically; choose Ultra-Lite or BYOK Ollama in the Control Center.",
                        cfg.source_lang, cfg.target_lang
                    );
                } else if !installed && !cfg.auto_download_model {
                    eprintln!(
                        "Offline model for {} -> {} is missing. Download it in the Control Center, explicitly enable auto-download, or choose `--mode ultra-lite`.",
                        cfg.source_lang, cfg.target_lang
                    );
                }
            }
            run_overlay_app(cfg)?;
            Ok(())
        }
    }
}
