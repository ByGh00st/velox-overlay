use std::collections::HashSet;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicIsize, AtomicU64, Ordering};
use std::thread;
use std::time::{Duration, Instant};

use crossbeam_channel::{Receiver, Sender, select};
use parking_lot::{Condvar, Mutex, RwLock};
use windows::Win32::UI::WindowsAndMessaging::GetForegroundWindow;

use super::context::{
    capture_belongs_to_host_window, host_window_local_rect, is_block_on_visible_host_window,
    is_scan_job_stale, is_transient_system_overlay_window, mask_rect_in_bgra,
    read_foreground_window_context,
};
use super::helpers::{
    is_effectively_same_text, normalize_short_comic_retry_hint, rescue_partial_wide_viewport_lines,
    sample_line_ink_colors_bgra, should_prioritize_rtl_manga_spread,
    should_retry_unchanged_english_text, sort_nmt_miss_priority, strip_synthetic_retry_period,
};
use super::{DisabledTranslator, ScanJob, ScanResult, apply_low_impact_thread_qos};
use crate::audio::whisper_onnx::{WhisperModelPaths, WhisperOnnxRecognizer};
use crate::cache::TranslationCache;
use crate::config::{AppConfig, OcrEngineMode, TranslatorMode};
use crate::error::TranslateError;
use crate::lang_detect::is_already_target_language;
use crate::ocr::OcrBackend;
use crate::ocr::manga_ocr::MangaOcrBackend;
use crate::ocr::merger::merge_lines_to_blocks_with_frame_and_sfx_traced;
use crate::ocr::onnx_ocr::PaddleOnnxOcrBackend;
use crate::ocr::winrt::WinRtOcrBackend;
use crate::overlay::renderer::compute_rect_neighbor_limits;
use crate::translate::byok::{ByokSecretStore, ContextAwareByokTranslator};
use crate::translate::downloader::{is_offline_route_ready, resolve_offline_route};
use crate::translate::marian_onnx::{MultiPairOfflineTranslator, trim_process_working_set};
use crate::translate::ultra_lite::UltraLiteTranslator;
use crate::translate::{CachedTranslator, Translator};
use crate::types::{RectF, RgbaColor, TelemetryCounters, TrackedBlock};

#[allow(clippy::too_many_arguments)]
pub(super) fn ocr_nmt_worker_loop(
    cfg: AppConfig,
    running: Arc<AtomicBool>,
    audio_caption_mode: Arc<AtomicBool>,
    excluded_host_hwnd: Arc<AtomicIsize>,
    audio_caption_slot: Arc<RwLock<Option<TrackedBlock>>>,
    render_wake: Arc<(Mutex<u64>, Condvar)>,
    ocr_busy: Arc<AtomicBool>,
    abort_epoch: Arc<AtomicU64>,
    incomplete_scan_retry: Arc<AtomicBool>,
    telemetry: Arc<TelemetryCounters>,
    active_ocr_lang: Arc<RwLock<String>>,
    active_engine: Arc<RwLock<String>>,
    last_error: Arc<RwLock<Option<String>>>,
    job_rx: Receiver<ScanJob>,
    audio_rx: Receiver<Vec<f32>>,
    res_tx: Sender<ScanResult>,
    win_w: u32,
    win_h: u32,
    start_instant: Instant,
) {
    if cfg.low_impact_scheduling {
        apply_low_impact_thread_qos();
    }

    let ocr: Box<dyn OcrBackend> = match cfg.ocr_engine {
        OcrEngineMode::Hybrid => {
            match crate::ocr::onnx_ocr::HybridOcrBackend::load(
                &cfg.ocr_model_dir,
                &cfg.source_lang,
                &cfg.target_lang,
                &cfg.preferred_ocr_lang,
                cfg.nmt_intra_threads,
                cfg.paddle_high_accuracy_det,
            ) {
                Ok(backend) => Box::new(backend),
                Err(err) => {
                    tracing::warn!(error = %err, "hybrid OCR pack unavailable; falling back to WinRT OCR");
                    match WinRtOcrBackend::new_for_pair(
                        &cfg.source_lang,
                        &cfg.target_lang,
                        &cfg.preferred_ocr_lang,
                    ) {
                        Ok(backend) => {
                            *last_error.write() = Some(format!(
                                "Hybrid OCR requires the PaddleOCR mobile pack ({err}); continuing with Windows OCR ({}) until it is installed.",
                                backend.language_tag()
                            ));
                            Box::new(backend)
                        }
                        Err(winrt_err) => {
                            *last_error.write() = Some(format!(
                                "Hybrid OCR could not start ({err}) and Windows OCR fallback failed ({winrt_err})."
                            ));
                            return;
                        }
                    }
                }
            }
        }
        OcrEngineMode::PaddleOnnx => {
            // When a recognizer pack exists but its default 4.6 MB mobile detector is missing,
            // auto-fetch the mobile asset only with opt-in. Never silently select the 84 MB server
            // detector; it is reserved for the explicit high-accuracy setting.
            let rec_ready = crate::ocr::onnx_ocr::PaddlePackPaths::for_pack_with_det(
                &cfg.ocr_model_dir,
                crate::ocr::onnx_ocr::paddle_pack_for_lang(&cfg.source_lang),
                cfg.paddle_high_accuracy_det,
            )
            .is_rec_ready();
            let allow_det_upgrade =
                rec_ready && cfg.auto_download_model && !cfg.paddle_high_accuracy_det;
            match PaddleOnnxOcrBackend::load_with_det(
                &cfg.ocr_model_dir,
                &cfg.source_lang,
                allow_det_upgrade,
                cfg.nmt_intra_threads,
                cfg.paddle_high_accuracy_det,
            )
            .or_else(|_| {
                PaddleOnnxOcrBackend::load_with_det(
                    &cfg.ocr_model_dir,
                    &cfg.source_lang,
                    false,
                    cfg.nmt_intra_threads,
                    cfg.paddle_high_accuracy_det,
                )
            }) {
                Ok(p) => Box::new(p),
                Err(err) => {
                    tracing::warn!(error = %err, "PaddleOCR ONNX pack not ready; falling back to WinRT OCR");
                    match WinRtOcrBackend::new_for_pair(
                        &cfg.source_lang,
                        &cfg.target_lang,
                        &cfg.preferred_ocr_lang,
                    ) {
                        Ok(o) => {
                            *last_error.write() = Some(format!(
                                "PaddleOCR model is unavailable ({err}); using Windows OCR ({}) instead. Open Languages & OCR to download PaddleOCR or use the one-click local setup.",
                                o.language_tag()
                            ));
                            Box::new(o)
                        }
                        Err(e) => {
                            let message = format!(
                                "PaddleOCR model is unavailable ({err}) and the Windows OCR fallback could not start ({e})."
                            );
                            *last_error.write() = Some(message);
                            tracing::error!(error = %e, paddle_error = %err, "OCR initialization failed");
                            return;
                        }
                    }
                }
            }
        }
        OcrEngineMode::MangaOcr => {
            match MangaOcrBackend::load_with_det(
                &cfg.ocr_model_dir,
                false,
                cfg.nmt_intra_threads,
                cfg.paddle_high_accuracy_det,
            ) {
                Ok(m) => Box::new(m),
                Err(err) => {
                    tracing::warn!(error = %err, "MangaOCR ONNX model not ready; falling back to WinRT OCR");
                    match WinRtOcrBackend::new_for_pair(
                        &cfg.source_lang,
                        &cfg.target_lang,
                        &cfg.preferred_ocr_lang,
                    ) {
                        Ok(o) => {
                            *last_error.write() = Some(format!(
                                "MangaOCR model is unavailable ({err}); using Windows OCR ({}) instead. Open Languages & OCR to download MangaOCR.",
                                o.language_tag()
                            ));
                            Box::new(o)
                        }
                        Err(e) => {
                            let message = format!(
                                "MangaOCR model is unavailable ({err}) and the Windows OCR fallback could not start ({e})."
                            );
                            *last_error.write() = Some(message);
                            tracing::error!(error = %e, manga_error = %err, "OCR initialization failed");
                            return;
                        }
                    }
                }
            }
        }
        OcrEngineMode::WinRt => {
            match WinRtOcrBackend::new_for_pair(
                &cfg.source_lang,
                &cfg.target_lang,
                &cfg.preferred_ocr_lang,
            ) {
                Ok(o) => {
                    if !o.is_preferred_installed() {
                        tracing::info!(
                            source = %cfg.source_lang,
                            target = %cfg.target_lang,
                            active = %o.language_tag(),
                            "using installed Windows OCR language pack as automatic fallback"
                        );
                    }
                    Box::new(o)
                }
                Err(err) => {
                    *last_error.write() = Some(format!(
                        "Windows OCR could not start for {} -> {}: {err}. Install a Windows OCR pack or select PaddleOCR.",
                        cfg.source_lang, cfg.target_lang
                    ));
                    tracing::error!(error = %err, "WinRT OCR initialization failed");
                    return;
                }
            }
        }
    };
    *active_ocr_lang.write() = ocr.language_tag().to_string();

    let mut offline_translator: Option<Arc<MultiPairOfflineTranslator>> = None;
    let active_backend: Arc<dyn Translator> = match cfg.translator_mode {
        TranslatorMode::Offline => {
            let route = resolve_offline_route(&cfg.source_lang, &cfg.target_lang);
            let route_ready =
                is_offline_route_ready(&cfg.model_dir, &cfg.source_lang, &cfg.target_lang);
            if !route.is_supported() {
                let reason = format!(
                    "No offline translation pack supports {} -> {}. Choose Ultra-Lite or BYOK Ollama in the Control Center.",
                    cfg.source_lang, cfg.target_lang
                );
                *last_error.write() = Some(reason.clone());
                tracing::warn!(
                    src = %cfg.source_lang,
                    dst = %cfg.target_lang,
                    supported = false,
                    "offline route unsupported; waiting for an explicit translator choice"
                );
                Arc::new(DisabledTranslator {
                    label: "offline route unavailable",
                    reason,
                })
            } else {
                if !route_ready && !cfg.auto_download_model {
                    tracing::warn!(
                        src = %cfg.source_lang,
                        dst = %cfg.target_lang,
                        "offline route pack missing; download consent is required before translation"
                    );
                }
                tracing::info!(
                    src = %cfg.source_lang,
                    dst = %cfg.target_lang,
                    ready = route_ready,
                    auto_download = cfg.auto_download_model,
                    "initializing selected offline translation route"
                );
                match MultiPairOfflineTranslator::load_for_pair(
                    &cfg.model_dir,
                    &cfg.source_lang,
                    &cfg.target_lang,
                    cfg.auto_download_model,
                    cfg.nmt_intra_threads,
                    cfg.max_decode_tokens,
                ) {
                    Ok(local) => {
                        let local = Arc::new(local);
                        let warmup_ref = Arc::clone(&local);
                        let _ = thread::Builder::new()
                            .name("velox-onnx-warmup".to_string())
                            .spawn(move || warmup_ref.warmup());
                        offline_translator = Some(Arc::clone(&local));
                        local
                    }
                    Err(err) => {
                        let reason = format!("Offline translation is unavailable: {err}");
                        *last_error.write() = Some(reason.clone());
                        tracing::error!(%err, auto_download = cfg.auto_download_model, "offline translator initialization failed");
                        Arc::new(DisabledTranslator {
                            label: "offline model unavailable",
                            reason,
                        })
                    }
                }
            }
        }
        TranslatorMode::Byok => {
            let key = ByokSecretStore::get_key(cfg.byok_provider);
            match ContextAwareByokTranslator::new_with_options(
                cfg.byok_provider,
                key,
                cfg.byok_endpoint.clone(),
                cfg.byok_model.clone(),
                cfg.source_lang.clone(),
                cfg.target_lang.clone(),
                cfg.manga_mode,
                cfg.translate_sfx,
                cfg.glossary.clone(),
                cfg.byok_context_window,
            ) {
                Ok(byok) => Arc::new(byok),
                Err(err) => {
                    let reason = format!("Selected BYOK translator is unavailable: {err}");
                    tracing::warn!(%err, "BYOK translator initialization failed");
                    Arc::new(DisabledTranslator {
                        label: "BYOK translator unavailable",
                        reason,
                    })
                }
            }
        }
        TranslatorMode::UltraLite => {
            Arc::new(UltraLiteTranslator::new(&cfg.source_lang, &cfg.target_lang))
        }
    };
    let active_backend =
        crate::translate::GlossaryTranslator::wrap(active_backend, cfg.glossary.clone());
    *active_engine.write() = active_backend.model_name().to_string();

    let cache = Arc::new(TranslationCache::new(cfg.cache_capacity));
    let translator = CachedTranslator::new(active_backend, cache, Arc::clone(&telemetry));
    let idle_unload = Duration::from_secs(cfg.idle_unload_secs);
    let mut whisper_recognizer: Option<WhisperOnnxRecognizer> = None;
    let mut audio_pair_translator: Option<(String, MultiPairOfflineTranslator)> = None;
    let mut audio_caption_seq = 900_000u64;
    let mut unchanged_prose_retry_hashes = HashSet::new();
    let mut last_scan_finished: Option<Instant> = None;
    let mut trimmed_after_scan = true;
    let mut reported_missing_whisper = false;
    let mut next_scan_id = 0u64;

    tracing::info!(
        ocr_lang = ocr.language_tag(),
        mode = ?cfg.translator_mode,
        idle_unload_secs = cfg.idle_unload_secs,
        "OCR + Audio Whisper + Low-RAM translation worker ready"
    );

    let whisper_missing_msg = if cfg.ui_lang == "en" {
        "Live Audio Captions requires the Whisper-Tiny ONNX model (~93 MB). Click 'Download Whisper' to install."
    } else {
        "Canlı Sesli Altyazı için Whisper-Tiny ONNX modeli (~93 MB) indirilmeli. 'Whisper İndir' butonuna tıklayın."
    };

    while running.load(Ordering::Acquire) {
        let is_audio = audio_caption_mode.load(Ordering::Acquire);
        if is_audio {
            if whisper_recognizer.is_none() {
                if WhisperModelPaths::from_dir(&cfg.audio_model_dir).is_ready() {
                    match WhisperOnnxRecognizer::load(
                        &cfg.audio_model_dir,
                        false,
                        cfg.nmt_intra_threads,
                    ) {
                        Ok(w) => {
                            whisper_recognizer = Some(w);
                            if reported_missing_whisper {
                                *last_error.write() = None;
                                reported_missing_whisper = false;
                            }
                        }
                        Err(err) => {
                            *last_error.write() = Some(format!("Whisper yüklenemedi: {err}"));
                            tracing::warn!(error = %err, "failed to load Whisper ONNX recognizer");
                        }
                    }
                } else if !reported_missing_whisper {
                    *last_error.write() = Some(whisper_missing_msg.to_string());
                    reported_missing_whisper = true;
                }
            }
        } else if reported_missing_whisper {
            *last_error.write() = None;
            reported_missing_whisper = false;
        }

        // Wait reactively on BOTH `audio_rx` (sub-millisecond wakeup for live speech) and `job_rx`
        // (screen OCR) without stalling audio captions behind a 120 ms OCR timeout.
        enum WorkerEvent {
            Audio(Vec<f32>),
            Ocr(ScanJob),
            Idle,
            Closed,
        }
        let event = select! {
            recv(audio_rx) -> msg => match msg {
                Ok(pcm) => WorkerEvent::Audio(pcm),
                Err(_) => WorkerEvent::Idle,
            },
            recv(job_rx) -> msg => match msg {
                Ok(j) => WorkerEvent::Ocr(j),
                Err(_) => WorkerEvent::Closed,
            },
            default(Duration::from_millis(120)) => WorkerEvent::Idle,
        };

        let job = match event {
            WorkerEvent::Audio(utterance_16k) => {
                if !audio_caption_mode.load(Ordering::Acquire) {
                    continue;
                }
                if let Some(ref recognizer) = whisper_recognizer {
                    let stt_t0 = Instant::now();
                    match recognizer.transcribe_16k_with_lang(&utterance_16k, &cfg.source_lang) {
                        Ok((spoken, detected_lang)) if !spoken.trim().is_empty() => {
                            let stt_ms = stt_t0.elapsed().as_millis() as u64;
                            telemetry.last_ocr_ms.store(stt_ms, Ordering::Relaxed);
                            let eff_src = detected_lang.unwrap_or(cfg.source_lang.as_str());
                            let already_target = eff_src.eq_ignore_ascii_case(&cfg.target_lang)
                                || is_already_target_language(&spoken, eff_src, &cfg.target_lang);
                            let lang_diverged = !(eff_src.eq_ignore_ascii_case("auto")
                                || eff_src.eq_ignore_ascii_case(&cfg.source_lang)
                                || (cfg.source_lang.eq_ignore_ascii_case("auto")
                                    && eff_src.eq_ignore_ascii_case("en")));

                            let translated_opt = if already_target {
                                Some(spoken.clone())
                            } else if lang_diverged
                                && cfg.translator_mode == TranslatorMode::Offline
                            {
                                // Speech was detected in a language different from the primary
                                // offline translator's configured source (e.g. Italian/Japanese
                                // film while `source_lang` was `"auto"` or `"en"`): reuse a cached
                                // local offline pair if installed, else route cleanly online.
                                if is_offline_route_ready(&cfg.model_dir, eff_src, &cfg.target_lang)
                                {
                                    let needs_load = audio_pair_translator
                                        .as_ref()
                                        .is_none_or(|(k, _)| !k.eq_ignore_ascii_case(eff_src));
                                    if needs_load {
                                        audio_pair_translator =
                                            MultiPairOfflineTranslator::load_for_pair(
                                                &cfg.model_dir,
                                                eff_src,
                                                &cfg.target_lang,
                                                false,
                                                cfg.nmt_intra_threads,
                                                cfg.max_decode_tokens,
                                            )
                                            .ok()
                                            .map(|tr| (eff_src.to_string(), tr));
                                    }
                                    audio_pair_translator.as_ref().and_then(|(_, pair_tr)| {
                                        pair_tr.translate_one(&spoken).ok()
                                    })
                                } else {
                                    UltraLiteTranslator::new(eff_src, &cfg.target_lang)
                                        .translate_one(&spoken)
                                        .ok()
                                }
                            } else if lang_diverged
                                && cfg.translator_mode == TranslatorMode::UltraLite
                            {
                                UltraLiteTranslator::new(eff_src, &cfg.target_lang)
                                    .translate_one(&spoken)
                                    .ok()
                            } else {
                                translator
                                    .translate_batch_cached(std::slice::from_ref(&spoken))
                                    .ok()
                                    .and_then(|v| v.into_iter().next())
                            };

                            if let Some(tr) = translated_opt
                                && !tr.trim().is_empty()
                            {
                                let now_ms = start_instant.elapsed().as_millis() as u64;
                                audio_caption_seq = audio_caption_seq.wrapping_add(1);
                                let cap_w = (win_w as f32 * 0.72).clamp(320.0, 1280.0);
                                let cap_h = (win_h as f32 * 0.085).clamp(52.0, 96.0);
                                let cap_x = ((win_w as f32 - cap_w) * 0.5).max(8.0);
                                let cap_y = (win_h as f32 * 0.85)
                                    .min(win_h as f32 - cap_h - 16.0)
                                    .max(8.0);
                                let (src_hash, norm) = TranslationCache::hash_text(&spoken);
                                *audio_caption_slot.write() = Some(TrackedBlock {
                                    id: audio_caption_seq,
                                    scan_id: 0,
                                    rect: RectF::new(cap_x, cap_y, cap_w, cap_h),
                                    source_hash: src_hash,
                                    source_text: norm,
                                    translated_text: tr,
                                    bg_color: RgbaColor::new(0.05, 0.06, 0.09, 0.92),
                                    fg_color: RgbaColor::LIGHT_TEXT,
                                    avg_line_height: 24.0,
                                    bubble_bounds: None,
                                    max_expand_w: 0.0,
                                    max_expand_h: 0.0,
                                    created_at_ms: now_ms,
                                    last_seen_ms: now_ms,
                                    hwnd: 0,
                                });
                                let (lock, cvar) = &*render_wake;
                                let mut g = lock.lock();
                                *g = g.wrapping_add(1);
                                cvar.notify_one();
                                last_scan_finished = Some(Instant::now());
                                trimmed_after_scan = false;
                            }
                        }
                        Ok(_) => {}
                        Err(err) => {
                            *last_error.write() = Some(format!("Whisper hatası: {err}"));
                            tracing::warn!(error = %err, "Whisper audio transcription failed");
                        }
                    }
                }
                continue;
            }
            WorkerEvent::Ocr(j) => {
                if audio_caption_mode.load(Ordering::Acquire) {
                    ocr_busy.store(false, Ordering::Release);
                    continue;
                }
                j
            }
            WorkerEvent::Idle => {
                if !trimmed_after_scan
                    && last_scan_finished.is_some_and(|t| t.elapsed() >= Duration::from_secs(3))
                {
                    trim_process_working_set();
                    trimmed_after_scan = true;
                }
                if let Some(ref local) = offline_translator {
                    local.maybe_unload_if_idle(idle_unload);
                }
                ocr.maybe_unload_if_idle(idle_unload);
                if let Some(ref w) = whisper_recognizer {
                    w.maybe_unload_if_idle(idle_unload);
                }
                if let Some((_, ref pair_tr)) = audio_pair_translator {
                    pair_tr.maybe_unload_if_idle(idle_unload);
                }
                continue;
            }
            WorkerEvent::Closed => break,
        };

        ocr_busy.store(true, Ordering::Release);
        next_scan_id = next_scan_id.wrapping_add(1);
        let scan_id = next_scan_id;

        let ScanJob {
            roi: job_roi,
            is_full_viewport_scan,
            scroll_x: job_scroll_x,
            scroll_y: job_scroll_y,
            abort_epoch: job_abort_epoch,
            captured_foreground_hwnd,
            host_local_rect: captured_host_rect,
            offset_x: job_offset_x,
            offset_y: job_offset_y,
            width: job_width,
            height: job_height,
            dpi_scale: job_dpi_scale,
            is_targeted_roi: job_is_targeted_roi,
            latency_reason,
            latency_started_at,
            capture_queued_at,
            capture_ms,
            cloak_wait_ms,
            mut bgra,
        } = job;

        let queue_wait_ms = capture_queued_at.elapsed().as_millis() as u64;
        let (pre_fg_hwnd, pre_fg_title, pre_fg_class, _) = read_foreground_window_context();
        let pre_effective_fg = if is_transient_system_overlay_window(&pre_fg_title, &pre_fg_class) {
            0
        } else {
            pre_fg_hwnd
        };
        let pre_epoch = abort_epoch.load(Ordering::Acquire);
        if is_scan_job_stale(
            job_abort_epoch,
            pre_epoch,
            captured_foreground_hwnd,
            pre_effective_fg,
            running.load(Ordering::Acquire),
        ) {
            drop(bgra);
            tracing::debug!(
                scan_id,
                job_epoch = job_abort_epoch,
                current_epoch = pre_epoch,
                captured_foreground_hwnd,
                current_foreground_hwnd = pre_fg_hwnd,
                "discarded stale scan job before OCR"
            );
            ocr_busy.store(false, Ordering::Release);
            continue;
        }
        let host_hwnd_pre = excluded_host_hwnd.load(Ordering::Acquire);
        if capture_belongs_to_host_window(captured_foreground_hwnd, host_hwnd_pre)
            && let Some(hr) = captured_host_rect
                .or_else(|| host_window_local_rect(host_hwnd_pre, cfg.monitor_index))
        {
            let _ = mask_rect_in_bgra(
                &mut bgra,
                job_width,
                job_height,
                job_offset_x,
                job_offset_y,
                hr,
            );
        }
        let needs_small_text_rescue = cfg.ocr_engine == OcrEngineMode::WinRt
            && !cfg.manga_mode
            && (cfg.source_lang.eq_ignore_ascii_case("en")
                || cfg.source_lang.eq_ignore_ascii_case("auto"))
            && !cfg.target_lang.eq_ignore_ascii_case("en")
            && !job_is_targeted_roi
            && (1400..=2048).contains(&job_width)
            && job_height >= 700;
        let ocr_t0 = Instant::now();
        let mut ocr_res = ocr.recognize_bgra_adaptive(
            job_width,
            job_height,
            &bgra,
            job_dpi_scale,
            job_is_targeted_roi,
        );
        let (post_fg_hwnd, post_fg_title, post_fg_class, _) = read_foreground_window_context();
        let post_effective_fg =
            if is_transient_system_overlay_window(&post_fg_title, &post_fg_class) {
                0
            } else {
                post_fg_hwnd
            };
        let post_epoch = abort_epoch.load(Ordering::Acquire);
        if is_scan_job_stale(
            job_abort_epoch,
            post_epoch,
            captured_foreground_hwnd,
            post_effective_fg,
            running.load(Ordering::Acquire),
        ) {
            drop(bgra);
            tracing::debug!(
                scan_id,
                job_epoch = job_abort_epoch,
                current_epoch = post_epoch,
                captured_foreground_hwnd,
                current_foreground_hwnd = post_fg_hwnd,
                ocr_ms = ocr_t0.elapsed().as_millis() as u64,
                "discarded stale scan result before merger and NMT"
            );
            ocr_busy.store(false, Ordering::Release);
            continue;
        }
        if needs_small_text_rescue
            && !job_is_targeted_roi
            && let Ok(lines) = &mut ocr_res
        {
            match rescue_partial_wide_viewport_lines(
                ocr.as_ref(),
                lines,
                &bgra,
                job_width,
                job_height,
                job_dpi_scale,
            ) {
                Ok(rescued) if rescued > 0 => tracing::debug!(
                    scan_id,
                    rescued_partial_lines = rescued,
                    "re-read clipped Web & Reading text rows at 2x ROI scale"
                ),
                Ok(_) => {}
                Err(error) => tracing::debug!(
                    scan_id,
                    %error,
                    "small-text OCR rescue failed; keeping initial full-frame OCR"
                ),
            }
        }
        // Sample per-line foreground ink colors from CPU BGRA before merger; keep `bgra`
        // alive across `merge_lines_to_blocks_with_frame_traced` so manga bubble borders and
        // panel dividers can be probed at zero extra copy cost, then drop immediately before NMT.
        let line_colors: Option<Vec<Option<RgbaColor>>> = match &ocr_res {
            Ok(lines) if !lines.is_empty() => Some(sample_line_ink_colors_bgra(
                &bgra,
                job_width,
                job_height,
                lines,
            )),
            _ => None,
        };
        let ocr_ms = ocr_t0.elapsed().as_millis() as u64;
        telemetry.last_ocr_ms.store(ocr_ms, Ordering::Relaxed);

        match ocr_res {
            Ok(lines) => {
                tracing::debug!(
                    visible_in_capture = cfg.visible_in_capture,
                    ocr_lines = lines.len(),
                    ocr_engine = ?cfg.ocr_engine,
                    "live trace: OCR completed"
                );
                let host_hwnd = excluded_host_hwnd.load(Ordering::Acquire);
                let host_rect = captured_host_rect
                    .or_else(|| host_window_local_rect(host_hwnd, cfg.monitor_index));
                let host_was_foreground =
                    capture_belongs_to_host_window(captured_foreground_hwnd, host_hwnd);
                tracing::debug!(
                    scan_id,
                    captured_foreground_hwnd,
                    current_foreground_hwnd = unsafe { GetForegroundWindow().0 as isize },
                    host_hwnd,
                    host_was_foreground,
                    host_rect = ?host_rect,
                    "capture-time host-window OCR exclusion decision"
                );
                let merged_candidates = merge_lines_to_blocks_with_frame_and_sfx_traced(
                    &lines,
                    line_colors.as_deref(),
                    job_offset_x,
                    job_offset_y,
                    &cfg.source_lang,
                    &cfg.target_lang,
                    cfg.manga_mode,
                    cfg.translate_sfx,
                    Some((bgra.as_slice(), job_width, job_height)),
                    scan_id,
                );
                // Release full-screen BGRA immediately BEFORE NMT allocates decode tensors!
                drop(bgra);
                let merged_candidate_count = merged_candidates.len();
                let merged: Vec<_> = merged_candidates
                    .into_iter()
                    .filter(|blk| {
                        // Only suppress OCR blocks actually visible on our host Control Center window
                        // (respecting Win32 Z-order so a foreground browser/game over a maximized
                        // Control Center is NEVER suppressed!).
                        !is_block_on_visible_host_window(host_was_foreground, host_rect, blk.rect)
                    })
                    .collect();
                let host_window_suppressed = merged_candidate_count.saturating_sub(merged.len());
                if host_window_suppressed > 0 {
                    tracing::debug!(
                        scan_id,
                        host_was_foreground,
                        host_rect = ?host_rect,
                        host_window_suppressed,
                        "OCR candidates suppressed because the Control Center was foreground"
                    );
                }
                let sources: Vec<String> = merged.iter().map(|b| b.source_text.clone()).collect();
                tracing::debug!(
                    visible_in_capture = cfg.visible_in_capture,
                    ocr_lines = lines.len(),
                    merger_candidates = merged_candidate_count,
                    merged_blocks = merged.len(),
                    host_window_suppressed,
                    "live trace: OCR merged blocks"
                );
                // Precompute scroll-invariant neighbor expansion limits against ALL detected OCR
                // blocks before streaming Wave 1 so early waves never grow and then shrink when
                // neighboring waves arrive 50 ms later.
                let merged_rects: Vec<RectF> = merged.iter().map(|b| b.rect).collect();
                let precomputed_limits = compute_rect_neighbor_limits(
                    &merged_rects,
                    win_w.max(1) as f32,
                    win_h.max(1) as f32,
                );

                if !sources.is_empty() {
                    let (mut resolved, mut misses) = translator.split_cached(&sources);
                    // A verbatim batch result can be cached by L1. Retry an eligible English
                    // paragraph at most once per source hash, including on later cache hits.
                    for (idx, cached) in resolved.iter_mut().enumerate() {
                        if cached.as_deref().is_some_and(|translated| {
                            is_effectively_same_text(&sources[idx], translated)
                                && should_retry_unchanged_english_text(
                                    &sources[idx],
                                    &cfg.source_lang,
                                    &cfg.target_lang,
                                )
                        }) {
                            let hash = merged[idx].source_hash;
                            // Do not insert into `unchanged_prose_retry_hashes` yet; the
                            // single-item normalized retry block below consumes the slot once
                            // it actually runs, preventing cached unchanged hits from skipping
                            // the normalized retry.
                            if !unchanged_prose_retry_hashes.contains(&hash) {
                                *cached = None;
                                misses.push((idx, sources[idx].clone()));
                                tracing::debug!(
                                    scan_id,
                                    source_bbox = ?merged[idx].rect,
                                    source_chars = sources[idx].chars().count(),
                                    "cached NMT output matches English prose; scheduling one retry"
                                );
                            }
                        }
                    }
                    if unchanged_prose_retry_hashes.len() > 16_384 {
                        unchanged_prose_retry_hashes.clear();
                    }
                    let mut published_wave = 0u32;
                    let mut final_wave_delivered = false;
                    let mut publish_current =
                        |resolved_slice: &[Option<String>],
                         is_final_wave: bool,
                         wave_started_at: Instant| -> bool {
                            if abort_epoch.load(Ordering::Acquire) != job_abort_epoch {
                                tracing::debug!(
                                    job_epoch = job_abort_epoch,
                                    current_epoch = abort_epoch.load(Ordering::Acquire),
                                    "stale translation wave rejected before publish"
                                );
                                return false;
                            }
                            published_wave += 1;
                            let now_ms = start_instant.elapsed().as_millis() as u64;
                            let mut missing_nmt_outputs = 0usize;
                            let mut same_text_outputs = 0usize;
                            let blocks: Vec<TrackedBlock> = merged
                                .iter()
                                .enumerate()
                                .zip(resolved_slice.iter())
                                .filter_map(|((idx, blk), opt_tr)| {
                                    let Some(tr) = opt_tr.as_deref() else {
                                        missing_nmt_outputs += 1;
                                        tracing::debug!(
                                            scan_id,
                                            source_bbox = ?blk.rect,
                                            source_chars = blk.source_text.chars().count(),
                                            reason = "missing_nmt_output",
                                            "translation candidate omitted"
                                        );
                                        return None;
                                    };
                                    let tr = tr.trim();
                                    if tr.is_empty() {
                                        missing_nmt_outputs += 1;
                                        tracing::debug!(
                                            scan_id,
                                            source_bbox = ?blk.rect,
                                            source_chars = blk.source_text.chars().count(),
                                            reason = "empty_nmt_output",
                                            "translation candidate omitted"
                                        );
                                        return None;
                                    }
                                    if is_effectively_same_text(&blk.source_text, tr) {
                                        same_text_outputs += 1;
                                        tracing::debug!(
                                            scan_id,
                                            source_bbox = ?blk.rect,
                                            source_text = %blk.source_text,
                                            translated = %tr,
                                            source_chars = blk.source_text.chars().count(),
                                            reason = "nmt_same_as_source",
                                            "translation candidate omitted"
                                        );
                                        return None;
                                    }
                                    let (max_expand_w, max_expand_h) =
                                        precomputed_limits.get(idx).copied().unwrap_or((0.0, 0.0));
                                    let (bg_color, fg_color) = blk
                                        .sampled_colors
                                        .unwrap_or((RgbaColor::DARK_BG, RgbaColor::LIGHT_TEXT));
                                    Some(TrackedBlock {
                                        id: 0,
                                        scan_id,
                                        rect: blk.rect,
                                        source_hash: blk.source_hash,
                                        source_text: blk.source_text.clone(),
                                        translated_text: tr.to_string(),
                                        bg_color,
                                        fg_color,
                                        avg_line_height: blk.avg_line_height,
                                        bubble_bounds: blk.bubble_bounds,
                                        max_expand_w,
                                        max_expand_h,
                                        created_at_ms: now_ms,
                                        last_seen_ms: now_ms,
                                        hwnd: 0,
                                    })
                                })
                                .collect();
                            tracing::debug!(
                                visible_in_capture = cfg.visible_in_capture,
                                source_blocks = merged.len(),
                                translated_blocks = blocks.len(),
                                missing_nmt_outputs,
                                same_text_outputs,
                                final_wave = is_final_wave,
                                "live trace: translation results"
                            );
                            if blocks.is_empty() && is_final_wave {
                                tracing::warn!(
                                    source_blocks = merged.len(),
                                    "empty final translation wave dropped; keeping current overlay"
                                );
                                return true;
                            }
                            if let Some(first) = blocks.first() {
                                tracing::info!(
                                    latency_reason,
                                    wave = published_wave,
                                    request_to_wave_ms =
                                        latency_started_at.elapsed().as_millis() as u64,
                                    cloak_wait_ms,
                                    capture_ms,
                                    queue_wait_ms,
                                    ocr_ms,
                                    nmt_wave_ms = wave_started_at.elapsed().as_millis() as u64,
                                    nmt_ms = telemetry.last_nmt_ms.load(Ordering::Relaxed),
                                    configured_settle_delay_ms = cfg.settle_delay_ms,
                                    blocks = blocks.len(),
                                    is_final_wave,
                                    x = first.rect.x,
                                    y = first.rect.y,
                                    "live latency: translated wave ready for rendering"
                                );
                            }
                            let mut scan_result = ScanResult {
                                scan_id,
                                roi: job_roi,
                                is_full_viewport_scan,
                                scroll_x: job_scroll_x,
                                scroll_y: job_scroll_y,
                                abort_epoch: job_abort_epoch,
                                is_final_wave,
                                needs_gpu_color_sampling: false,
                                blocks,
                            };
                            if is_final_wave {
                                // Never silently drop the authoritative final wave on a brief
                                // 250ms capture-thread stall (e.g. DXGI recreate / DWM cloak):
                                // retry boundedly while this job epoch is still live.
                                for _ in 0..10 {
                                    if !running.load(Ordering::Acquire)
                                        || abort_epoch.load(Ordering::Acquire) != job_abort_epoch
                                    {
                                        return false;
                                    }
                                    match res_tx
                                        .send_timeout(scan_result, Duration::from_millis(200))
                                    {
                                        Ok(()) => return true,
                                        Err(crossbeam_channel::SendTimeoutError::Timeout(
                                            returned,
                                        )) => {
                                            scan_result = returned;
                                        }
                                        Err(
                                            crossbeam_channel::SendTimeoutError::Disconnected(_),
                                        ) => return false,
                                    }
                                }
                                tracing::warn!(
                                    scan_id,
                                    "final translation wave delivery timed out after 2s; arming automatic recovery"
                                );
                                false
                            } else {
                                res_tx.try_send(scan_result).is_ok()
                            }
                        };

                    if misses.is_empty() {
                        // All blocks resolved from L1 cache (< 1 ms) -> single final snap wave!
                        final_wave_delivered = publish_current(&resolved, true, Instant::now());
                    } else if resolved.iter().any(Option::is_some) {
                        // Publish L1 cache hits immediately without erasing remaining visible blocks.
                        let _ = publish_current(&resolved, false, Instant::now());
                    }

                    if !misses.is_empty() {
                        // Priority-order cache misses: central viewport reading band top-to-bottom
                        // first, then outer chrome/margins, streaming in B=4 first wave for instant
                        // first paint followed by B=12 waves so full pages finish quickly with
                        // minimal interruption windows.
                        let mut ordered_misses = misses;
                        let vh = win_h.max(1) as f32;
                        let vw = win_w.max(1) as f32;
                        let spread_rects: Vec<RectF> = merged.iter().map(|b| b.rect).collect();
                        let rtl_manga_priority = cfg.manga_mode
                            && should_prioritize_rtl_manga_spread(&spread_rects, vw, &cfg.source_lang);
                        sort_nmt_miss_priority(
                            &mut ordered_misses,
                            &spread_rects,
                            vw,
                            vh,
                            rtl_manga_priority,
                        );

                        let mut offset = 0usize;
                        let mut failed_err: Option<TranslateError> = None;
                        while offset < ordered_misses.len() {
                            if !running.load(Ordering::Acquire) {
                                tracing::debug!(
                                    scan_id,
                                    completed_misses = offset,
                                    total_misses = ordered_misses.len(),
                                    pending_misses = ordered_misses.len().saturating_sub(offset),
                                    "NMT waves stopped cleanly during worker shutdown"
                                );
                                break;
                            }
                            if abort_epoch.load(Ordering::Acquire) != job_abort_epoch {
                                tracing::debug!(
                                    scan_id,
                                    completed_misses = offset,
                                    total_misses = ordered_misses.len(),
                                    pending_misses = ordered_misses.len().saturating_sub(offset),
                                    job_epoch = job_abort_epoch,
                                    current_epoch = abort_epoch.load(Ordering::Acquire),
                                    "NMT waves aborted by newer scan epoch"
                                );
                                break;
                            }
                            let batch_cap = if cfg.translator_mode == TranslatorMode::Offline {
                                // Fast 4-block first paint, then 12-block follow-up waves so a
                                // dense page completes in 2 waves instead of getting interrupted.
                                if offset == 0 { 4 } else { 12 }
                            } else {
                                ordered_misses.len()
                            };
                            let end = (offset + batch_cap).min(ordered_misses.len());
                            let miss_chunk = &ordered_misses[offset..end];
                            offset = end;

                            let chunk_vec = miss_chunk.to_vec();
                            let chunk_len = chunk_vec.len();
                            let chunk_inputs: Vec<String> =
                                chunk_vec.iter().map(|(_, s)| s.clone()).collect();
                            let empty_slots = vec![None; chunk_len];
                            let rel_misses: Vec<(usize, String)> =
                                chunk_inputs.into_iter().enumerate().collect();
                            let nmt_wave_started_at = Instant::now();
                            match translator.finish_misses(empty_slots, rel_misses) {
                                Ok(chunk_out) => {
                                    *last_error.write() = None;
                                    for ((orig_idx, input), tr) in
                                        chunk_vec.into_iter().zip(chunk_out)
                                    {
                                        let mut final_text = tr;
                                        if is_effectively_same_text(&input, &final_text)
                                            && should_retry_unchanged_english_text(
                                                &input,
                                                &cfg.source_lang,
                                                &cfg.target_lang,
                                            )
                                            && unchanged_prose_retry_hashes
                                                .insert(merged[orig_idx].source_hash)
                                        {
                                            let (retry_input, added_period) =
                                                normalize_short_comic_retry_hint(&input);
                                            tracing::debug!(
                                                scan_id,
                                                source_bbox = ?merged[orig_idx].rect,
                                                source_chars = input.chars().count(),
                                                source_text = %input,
                                                "NMT returned unchanged English text; retrying with normalized hint"
                                            );
                                            match translator.finish_misses(
                                                vec![None],
                                                vec![(0, retry_input)],
                                            ) {
                                                Ok(retry)
                                                    if retry.first().is_some_and(|text| {
                                                        let cleaned =
                                                            strip_synthetic_retry_period(
                                                                text,
                                                                added_period,
                                                            );
                                                        !is_effectively_same_text(&input, cleaned)
                                                            && !cleaned.trim().is_empty()
                                                    }) =>
                                                {
                                                    final_text = strip_synthetic_retry_period(
                                                        &retry[0],
                                                        added_period,
                                                    )
                                                    .to_string();
                                                    // Overwrite any verbatim L1 cache entry under
                                                    // the original source key so future scans hit
                                                    // the healed translation immediately.
                                                    translator
                                                        .cache_insert(&input, final_text.clone());
                                                }
                                                Ok(_) => {
                                                    tracing::debug!(
                                                        scan_id,
                                                        source_bbox = ?merged[orig_idx].rect,
                                                        "single-item NMT retry also returned unchanged text"
                                                    );
                                                }
                                                Err(error) => {
                                                    tracing::warn!(
                                                        scan_id,
                                                        source_bbox = ?merged[orig_idx].rect,
                                                        %error,
                                                        "single-item NMT retry failed for unchanged text"
                                                    );
                                                }
                                            }
                                        }
                                        resolved[orig_idx] = Some(final_text);
                                    }
                                    if abort_epoch.load(Ordering::Acquire) == job_abort_epoch {
                                        let is_final = offset >= ordered_misses.len();
                                        let sent =
                                            publish_current(&resolved, is_final, nmt_wave_started_at);
                                        if is_final && sent {
                                            final_wave_delivered = true;
                                        }
                                    }
                                }
                                Err(err) => {
                                    tracing::warn!(
                                        visible_in_capture = cfg.visible_in_capture,
                                        translation_inputs = chunk_len,
                                        translations_returned = 0,
                                        error = %err,
                                        "live trace: NMT batch failed; retrying items individually"
                                    );
                                    let mut item_errors = Vec::new();
                                    for (orig_idx, input) in chunk_vec {
                                        if !running.load(Ordering::Acquire)
                                            || abort_epoch.load(Ordering::Acquire)
                                                != job_abort_epoch
                                        {
                                            break;
                                        }
                                        match translator.finish_misses(vec![None], vec![(0, input)])
                                        {
                                            Ok(mut one) if !one.is_empty() => {
                                                resolved[orig_idx] =
                                                    Some(one.pop().unwrap_or_default());
                                            }
                                            Ok(_) => {
                                                item_errors.push("empty item result".to_string())
                                            }
                                            Err(item_err) => item_errors.push(item_err.to_string()),
                                        }
                                    }
                                    if !item_errors.is_empty() {
                                        failed_err = Some(TranslateError::Ort(format!(
                                            "batch failed ({err}); {} individual retries failed",
                                            item_errors.len()
                                        )));
                                    } else {
                                        *last_error.write() = None;
                                    }
                                    if abort_epoch.load(Ordering::Acquire) == job_abort_epoch {
                                        let is_final = offset >= ordered_misses.len();
                                        let sent =
                                            publish_current(&resolved, is_final, nmt_wave_started_at);
                                        if is_final && sent {
                                            final_wave_delivered = true;
                                        }
                                    }
                                }
                            }
                        }
                        if let Some(err) = failed_err {
                            *last_error.write() = Some(err.to_string());
                            tracing::warn!(error = %err, "NMT batch translation failed");
                        }
                    }
                    // If Wave 1 (or cache hits) rendered only part of the page and the final wave
                    // was interrupted or failed to deliver, arm automatic completion retry so the
                    // overlay never stops half-translated on a static page.
                    if !final_wave_delivered && running.load(Ordering::Acquire) {
                        incomplete_scan_retry.store(true, Ordering::Release);
                    }
                } else if lines.is_empty() {
                    // A genuine no-text OCR pass may clear stale text after a page replacement.
                    let _ = res_tx.send_timeout(
                        ScanResult {
                            scan_id,
                            roi: job_roi,
                            is_full_viewport_scan,
                            scroll_x: job_scroll_x,
                            scroll_y: job_scroll_y,
                            abort_epoch: job_abort_epoch,
                            is_final_wave: true,
                            needs_gpu_color_sampling: false,
                            blocks: Vec::new(),
                        },
                        Duration::from_millis(250),
                    );
                } else if host_window_suppressed > 0 && host_was_foreground {
                    tracing::debug!(
                        ocr_lines = lines.len(),
                        host_window_suppressed,
                        "all OCR lines belonged to foreground Control Center; keeping current overlay"
                    );
                } else {
                    // OCR did see lines, but the merger guard removed every candidate. This
                    // is not reliable evidence that the underlying page is blank; don't publish
                    // an empty final wave that erases the currently visible translations.
                    tracing::warn!(
                        ocr_lines = lines.len(),
                        source_lang = %cfg.source_lang,
                        target_lang = %cfg.target_lang,
                        "all OCR lines were filtered; keeping current overlay"
                    );
                }
            }
            Err(err) => {
                *last_error.write() = Some(err.to_string());
                tracing::warn!(error = %err, "WinRT OCR recognition error");
            }
        }

        last_scan_finished = Some(Instant::now());
        trimmed_after_scan = false;
        ocr_busy.store(false, Ordering::Release);
    }
}

