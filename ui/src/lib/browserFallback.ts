import type {
  AppConfig,
  AudioDeviceInfo,
  AudioTargetWindow,
  AutoTuneResult,
  ByokKeyStatus,
  ByokProvider,
  CaptureRegion,
  EngineStatus,
  HardwareProfile,
  LanguageCatalog,
  LanguageEntry,
  MonitorDescriptor,
  OfflinePairInfo,
  PreviewTranslation,
} from "../types/ipc";

const STORAGE_CFG_KEY = "velox-browser-config-v1";
const STORAGE_KEYS_KEY = "velox-browser-byok-v1";

const DEFAULT_LANGUAGES: LanguageEntry[] = [
  { code: "auto", name_en: "Auto Detect", name_tr: "Otomatik Algıla", native_name: "Auto", ocr_tag: "en-US", ocr_capability: "Language.OCR~~~en-US~0.0.1.0", script: "auto", selectable_as_target: false, ocr_installed: true },
  { code: "tr", name_en: "Turkish", name_tr: "Türkçe", native_name: "Türkçe", ocr_tag: "tr", ocr_capability: "Language.OCR~~~tr-TR~0.0.1.0", script: "latin", selectable_as_target: true, ocr_installed: true },
  { code: "en", name_en: "English", name_tr: "İngilizce", native_name: "English", ocr_tag: "en-US", ocr_capability: "Language.OCR~~~en-US~0.0.1.0", script: "latin", selectable_as_target: true, ocr_installed: true },
  { code: "de", name_en: "German", name_tr: "Almanca", native_name: "Deutsch", ocr_tag: "de-DE", ocr_capability: "Language.OCR~~~de-DE~0.0.1.0", script: "latin", selectable_as_target: true, ocr_installed: false },
  { code: "fr", name_en: "French", name_tr: "Fransızca", native_name: "Français", ocr_tag: "fr-FR", ocr_capability: "Language.OCR~~~fr-FR~0.0.1.0", script: "latin", selectable_as_target: true, ocr_installed: false },
  { code: "es", name_en: "Spanish", name_tr: "İspanyolca", native_name: "Español", ocr_tag: "es-ES", ocr_capability: "Language.OCR~~~es-ES~0.0.1.0", script: "latin", selectable_as_target: true, ocr_installed: false },
  { code: "it", name_en: "Italian", name_tr: "İtalyanca", native_name: "Italiano", ocr_tag: "it-IT", ocr_capability: "Language.OCR~~~it-IT~0.0.1.0", script: "latin", selectable_as_target: true, ocr_installed: false },
  { code: "pt", name_en: "Portuguese", name_tr: "Portekizce", native_name: "Português", ocr_tag: "pt-BR", ocr_capability: "Language.OCR~~~pt-BR~0.0.1.0", script: "latin", selectable_as_target: true, ocr_installed: false },
  { code: "ru", name_en: "Russian", name_tr: "Rusça", native_name: "Русский", ocr_tag: "ru", ocr_capability: "Language.OCR~~~ru-RU~0.0.1.0", script: "cyrillic", selectable_as_target: true, ocr_installed: false },
  { code: "uk", name_en: "Ukrainian", name_tr: "Ukraynaca", native_name: "Українська", ocr_tag: "uk", ocr_capability: "Language.OCR~~~uk-UA~0.0.1.0", script: "cyrillic", selectable_as_target: true, ocr_installed: false },
  { code: "ja", name_en: "Japanese", name_tr: "Japonca", native_name: "日本語", ocr_tag: "ja", ocr_capability: "Language.OCR~~~ja-JP~0.0.1.0", script: "japanese", selectable_as_target: true, ocr_installed: false },
  { code: "zh-CN", name_en: "Chinese (Simplified)", name_tr: "Çince (Basitleştirilmiş)", native_name: "简体中文", ocr_tag: "zh-Hans-CN", ocr_capability: "Language.OCR~~~zh-CN~0.0.1.0", script: "chinese", selectable_as_target: true, ocr_installed: false },
  { code: "zh-TW", name_en: "Chinese (Traditional)", name_tr: "Çince (Geleneksel)", native_name: "繁體中文", ocr_tag: "zh-Hant-TW", ocr_capability: "Language.OCR~~~zh-TW~0.0.1.0", script: "chinese", selectable_as_target: true, ocr_installed: false },
  { code: "ko", name_en: "Korean", name_tr: "Korece", native_name: "한국어", ocr_tag: "ko", ocr_capability: "Language.OCR~~~ko-KR~0.0.1.0", script: "korean", selectable_as_target: true, ocr_installed: false },
  { code: "ar", name_en: "Arabic", name_tr: "Arapça", native_name: "العربية", ocr_tag: "ar-SA", ocr_capability: "Language.OCR~~~ar-SA~0.0.1.0", script: "arabic", selectable_as_target: true, ocr_installed: false },
  { code: "nl", name_en: "Dutch", name_tr: "Felemenkçe", native_name: "Nederlands", ocr_tag: "nl-NL", ocr_capability: "Language.OCR~~~nl-NL~0.0.1.0", script: "latin", selectable_as_target: true, ocr_installed: false },
  { code: "pl", name_en: "Polish", name_tr: "Lehçe", native_name: "Polski", ocr_tag: "pl", ocr_capability: "Language.OCR~~~pl-PL~0.0.1.0", script: "latin", selectable_as_target: true, ocr_installed: false },
  { code: "sv", name_en: "Swedish", name_tr: "İsveççe", native_name: "Svenska", ocr_tag: "sv-SE", ocr_capability: "Language.OCR~~~sv-SE~0.0.1.0", script: "latin", selectable_as_target: true, ocr_installed: false },
  { code: "el", name_en: "Greek", name_tr: "Yunanca", native_name: "Ελληνικά", ocr_tag: "el", ocr_capability: "Language.OCR~~~el-GR~0.0.1.0", script: "greek", selectable_as_target: true, ocr_installed: false },
  { code: "hi", name_en: "Hindi", name_tr: "Hintçe", native_name: "हिन्दी", ocr_tag: "hi", ocr_capability: "Language.OCR~~~hi-IN~0.0.1.0", script: "devanagari", selectable_as_target: true, ocr_installed: false },
];

function defaultBrowserConfig(): AppConfig {
  return {
    translator_mode: "offline",
    ocr_engine: "win_rt",
    paddle_high_accuracy_det: false,
    manga_mode: false,
    translate_sfx: true,
    glossary: [],
    subtitle_mode: false,
    audio_caption_mode: false,
    audio_device_id: null,
    audio_target_pid: null,
    audio_target_label: null,
    hotkeys: {
      toggle: "Ctrl+Alt+T",
      region: "Ctrl+Alt+S",
      subtitle: "Ctrl+Alt+G",
      audio: "Ctrl+Alt+A",
      pause: "Ctrl+Alt+P",
      rescan: "Ctrl+Alt+R",
      quit: "Ctrl+Alt+Q",
      hard_shutdown: "Ctrl+Alt+X",
    },
    source_lang: "auto",
    target_lang: "tr",
    ui_lang: "tr",
    byok_provider: "deepl_free",
    byok_model: "gemini-2.5-flash-lite",
    byok_endpoint: "https://api-free.deepl.com/v2/translate",
    byok_context_window: 4,
    monitor_index: 0,
    capture_region: null,
    target_fps: 60,
    scroll_velocity_threshold_px: 2.5,
    settle_delay_ms: 65,
    idle_rescan_ms: 2000,
    cache_capacity: 4096,
    max_decode_tokens: 128,
    nmt_intra_threads: 2,
    idle_unload_secs: 20,
    enable_gpu_optical_flow: true,
    low_impact_scheduling: true,
    visible_in_capture: false,
    min_font_size: 9.5,
    max_font_size: 42,
    mask_opacity: 0.95,
    fade_in_ms: 80,
    model_dir: "%LOCALAPPDATA%/velox-overlay/models/opus-mt-tc-big-en-tr",
    ocr_model_dir: "%LOCALAPPDATA%/velox-overlay/ocr-models",
    audio_model_dir: "%LOCALAPPDATA%/velox-overlay/audio-models",
    auto_download_model: false,
    diagnostic_logs_enabled: false,
    preferred_ocr_lang: "en-US",
    block_ttl_ms: 15000,
  };
}

const runtimeState = {
  running: false,
  visible: true,
  paused: false,
  sessionOnlineFallback: false,
  lastNmtMs: 0,
  cacheHits: 0,
  cacheMisses: 0,
  offlineReady: true,
  paddleReady: true,
  mangaReady: false,
  whisperReady: false,
  autostart: false,
};

function loadConfig(): AppConfig {
  try {
    const raw = window.localStorage.getItem(STORAGE_CFG_KEY);
    if (raw) {
      return { ...defaultBrowserConfig(), ...(JSON.parse(raw) as Partial<AppConfig>) };
    }
  } catch (err: unknown) {
    console.warn("Browser preview config parse fallback:", err);
  }
  return defaultBrowserConfig();
}

function saveConfigLocal(cfg: AppConfig): AppConfig {
  const previous = loadConfig();
  if (
    cfg.translator_mode !== previous.translator_mode ||
    cfg.source_lang !== previous.source_lang ||
    cfg.target_lang !== previous.target_lang
  ) {
    runtimeState.sessionOnlineFallback = false;
  }
  try {
    window.localStorage.setItem(STORAGE_CFG_KEY, JSON.stringify(cfg));
  } catch (err: unknown) {
    console.warn("Browser preview config save warning:", err);
  }
  return cfg;
}

function loadByokKeys(): Record<string, string> {
  try {
    const raw = window.localStorage.getItem(STORAGE_KEYS_KEY);
    if (raw) return JSON.parse(raw) as Record<string, string>;
  } catch (err: unknown) {
    console.warn("Browser preview BYOK storage warning:", err);
  }
  return {};
}

function byokStatusFor(provider: ByokProvider): ByokKeyStatus {
  const keys = loadByokKeys();
  const val = (keys[provider] ?? "").trim();
  return {
    provider,
    has_key: val.length > 0,
    masked_hint: val.length > 4 ? `••••${val.slice(-4)}` : val.length > 0 ? "••••" : null,
    key_required: provider !== "ollama",
  };
}

const browserOfflinePairs: OfflinePairInfo[] = [
  { pair_id: "en-tr", src: "en", dst: "tr", engine: "firefox_int8", approx_mb: 34.0, installed: true, disk_bytes: 35_651_584 },
  { pair_id: "en-es", src: "en", dst: "es", engine: "firefox_int8", approx_mb: 55.7, installed: false, disk_bytes: 0 },
  { pair_id: "en-de", src: "en", dst: "de", engine: "firefox_int8", approx_mb: 55.6, installed: false, disk_bytes: 0 },
  { pair_id: "en-fr", src: "en", dst: "fr", engine: "firefox_int8", approx_mb: 55.7, installed: false, disk_bytes: 0 },
  { pair_id: "en-it", src: "en", dst: "it", engine: "firefox_int8", approx_mb: 55.6, installed: false, disk_bytes: 0 },
  { pair_id: "en-pt", src: "en", dst: "pt", engine: "firefox_int8", approx_mb: 55.7, installed: false, disk_bytes: 0 },
  { pair_id: "en-ru", src: "en", dst: "ru", engine: "firefox_int8", approx_mb: 55.9, installed: false, disk_bytes: 0 },
  { pair_id: "en-uk", src: "en", dst: "uk", engine: "firefox_int8", approx_mb: 56.0, installed: false, disk_bytes: 0 },
  { pair_id: "en-ar", src: "en", dst: "ar", engine: "firefox_int8", approx_mb: 55.8, installed: false, disk_bytes: 0 },
  { pair_id: "en-zh", src: "en", dst: "zh", engine: "firefox_int8", approx_mb: 55.6, installed: false, disk_bytes: 0 },
  { pair_id: "en-ja", src: "en", dst: "ja", engine: "firefox_int8", approx_mb: 55.6, installed: false, disk_bytes: 0 },
  { pair_id: "en-ko", src: "en", dst: "ko", engine: "firefox_int8", approx_mb: 55.6, installed: false, disk_bytes: 0 },
  { pair_id: "en-hi", src: "en", dst: "hi", engine: "firefox_int8", approx_mb: 34.4, installed: false, disk_bytes: 0 },
  { pair_id: "en-nl", src: "en", dst: "nl", engine: "firefox_int8", approx_mb: 55.6, installed: false, disk_bytes: 0 },
  { pair_id: "en-pl", src: "en", dst: "pl", engine: "firefox_int8", approx_mb: 55.7, installed: false, disk_bytes: 0 },
  { pair_id: "en-sv", src: "en", dst: "sv", engine: "opus_int8", approx_mb: 101.2, installed: false, disk_bytes: 0 },
  { pair_id: "de-en", src: "de", dst: "en", engine: "firefox_int8", approx_mb: 55.6, installed: false, disk_bytes: 0 },
  { pair_id: "fr-en", src: "fr", dst: "en", engine: "firefox_int8", approx_mb: 55.7, installed: false, disk_bytes: 0 },
  { pair_id: "es-en", src: "es", dst: "en", engine: "firefox_int8", approx_mb: 55.7, installed: false, disk_bytes: 0 },
  { pair_id: "it-en", src: "it", dst: "en", engine: "firefox_int8", approx_mb: 55.6, installed: false, disk_bytes: 0 },
  { pair_id: "pt-en", src: "pt", dst: "en", engine: "firefox_int8", approx_mb: 55.7, installed: false, disk_bytes: 0 },
  { pair_id: "ru-en", src: "ru", dst: "en", engine: "firefox_int8", approx_mb: 56.0, installed: false, disk_bytes: 0 },
  { pair_id: "uk-en", src: "uk", dst: "en", engine: "firefox_int8", approx_mb: 34.3, installed: false, disk_bytes: 0 },
  { pair_id: "nl-en", src: "nl", dst: "en", engine: "firefox_int8", approx_mb: 55.6, installed: false, disk_bytes: 0 },
  { pair_id: "pl-en", src: "pl", dst: "en", engine: "firefox_int8", approx_mb: 55.7, installed: false, disk_bytes: 0 },
  { pair_id: "tr-en", src: "tr", dst: "en", engine: "opus_int8", approx_mb: 107.4, installed: false, disk_bytes: 0 },
  { pair_id: "ja-en", src: "ja", dst: "en", engine: "opus_int8", approx_mb: 105.6, installed: false, disk_bytes: 0 },
  { pair_id: "ko-en", src: "ko", dst: "en", engine: "opus_int8", approx_mb: 110.1, installed: false, disk_bytes: 0 },
  { pair_id: "zh-en", src: "zh", dst: "en", engine: "opus_int8", approx_mb: 110.0, installed: false, disk_bytes: 0 },
  { pair_id: "ar-en", src: "ar", dst: "en", engine: "opus_int8", approx_mb: 108.4, installed: false, disk_bytes: 0 },
  { pair_id: "hi-en", src: "hi", dst: "en", engine: "opus_int8", approx_mb: 106.8, installed: false, disk_bytes: 0 },
  { pair_id: "sv-en", src: "sv", dst: "en", engine: "opus_int8", approx_mb: 101.2, installed: false, disk_bytes: 0 },
];

function buildStatus(cfg: AppConfig): EngineStatus {
  const src = cfg.source_lang === "auto" ? "en" : cfg.source_lang.toLowerCase();
  const dst = cfg.target_lang.toLowerCase().startsWith("zh") ? "zh" : cfg.target_lang.toLowerCase();
  const direct = browserOfflinePairs.find((p) => p.pair_id === `${src}-${dst}`);
  const hop1 = src !== "en" && dst !== "en" ? browserOfflinePairs.find((p) => p.pair_id === `${src}-en`) : undefined;
  const hop2 = src !== "en" && dst !== "en" ? browserOfflinePairs.find((p) => p.pair_id === `en-${dst}`) : undefined;
  const routeKind = direct ? "direct" : hop1 && hop2 ? "pivot" : "unsupported";
  const missing = direct
    ? direct.installed ? [] : [direct.pair_id]
    : hop1 && hop2
      ? [hop1, hop2].filter((h) => !h.installed).map((h) => h.pair_id)
      : [];
  const routeReady = routeKind !== "unsupported" && missing.length === 0;
  const routeLabel = direct
    ? `Firefox INT8 (${src} → ${dst})`
    : hop1 && hop2
      ? `Firefox INT8 Pivot (${src} → en → ${dst})`
      : "Online Fallback";
  return {
    running: runtimeState.running,
    visible: runtimeState.visible,
    paused: runtimeState.paused,
    subtitle_mode: cfg.subtitle_mode,
    audio_caption_mode: cfg.audio_caption_mode,
    ram_mb: runtimeState.running ? 21.4 : 14.2,
    active_blocks: runtimeState.running && !runtimeState.paused ? 3 : 0,
    cache_hits: runtimeState.cacheHits,
    cache_misses: runtimeState.cacheMisses,
    last_ocr_ms: runtimeState.running ? 12 : 0,
    last_nmt_ms: runtimeState.lastNmtMs,
    last_flow_us: runtimeState.running ? 420 : 0,
    render_fps: runtimeState.running ? 60 : 0,
    active_ocr_lang: cfg.preferred_ocr_lang || "en-US",
    active_engine: runtimeState.running
      ? runtimeState.sessionOnlineFallback && cfg.translator_mode === "offline"
        ? `ultra-lite (${cfg.source_lang}->${cfg.target_lang})`
        : cfg.translator_mode === "ultra_lite"
        ? `ultra-lite (${cfg.source_lang}->${cfg.target_lang})`
        : cfg.translator_mode === "offline"
          ? routeReady
            ? routeLabel
            : `ultra-lite (${cfg.source_lang}->${cfg.target_lang})`
          : `BYOK (${cfg.byok_provider})`
      : "Beklemede",
    offline_model_ready: routeReady,
    offline_pair_supported: routeKind !== "unsupported",
    session_online_fallback: runtimeState.sessionOnlineFallback,
    offline_route_kind: routeKind,
    offline_route_label: routeLabel,
    offline_missing_pairs: missing,
    paddle_ocr_ready: runtimeState.paddleReady,
    paddle_ocr_pack: cfg.source_lang === "ja" ? "japanese" : "english",
    manga_ocr_ready: runtimeState.mangaReady,
    whisper_model_ready: runtimeState.whisperReady,
    autostart_enabled: runtimeState.autostart,
    active_region: cfg.capture_region,
    byok_key_status: byokStatusFor(cfg.byok_provider),
    last_error: null,
  };
}

export const browserFallbackApi = {
  getStatus: async (): Promise<EngineStatus> => buildStatus(loadConfig()),
  getConfig: async (): Promise<AppConfig> => loadConfig(),
  saveConfig: async (config: AppConfig): Promise<AppConfig> => saveConfigLocal(config),
  startOverlay: async (): Promise<EngineStatus> => {
    runtimeState.running = true;
    runtimeState.paused = false;
    runtimeState.visible = true;
    return buildStatus(loadConfig());
  },
  stopOverlay: async (): Promise<EngineStatus> => {
    runtimeState.running = false;
    runtimeState.sessionOnlineFallback = false;
    return buildStatus(loadConfig());
  },
  useOnlineFallbackForSession: async (): Promise<EngineStatus> => {
    runtimeState.sessionOnlineFallback = true;
    return buildStatus(loadConfig());
  },
  toggleVisible: async (): Promise<EngineStatus> => {
    runtimeState.visible = !runtimeState.visible;
    return buildStatus(loadConfig());
  },
  togglePaused: async (): Promise<EngineStatus> => {
    runtimeState.paused = !runtimeState.paused;
    return buildStatus(loadConfig());
  },
  forceRescan: async (): Promise<EngineStatus> => buildStatus(loadConfig()),
  getLanguages: async (): Promise<LanguageCatalog> => ({
    languages: DEFAULT_LANGUAGES,
    installed_ocr: [
      { tag: "en-US", display_name: "English (United States)" },
      { tag: "tr-TR", display_name: "Türkçe (Türkiye)" },
    ],
  }),
  translatePreview: async (
    text: string,
    sourceLang?: string,
    targetLang?: string,
  ): Promise<PreviewTranslation> => {
    const cfg = loadConfig();
    const src = sourceLang ?? cfg.source_lang;
    const dst = targetLang ?? cfg.target_lang;
    const t0 = performance.now();

    if (cfg.translator_mode === "offline" && !runtimeState.sessionOnlineFallback) {
      const pairReady = browserOfflinePairs.some(
        (pair) => pair.pair_id === `${src}-${dst}` && pair.installed,
      );
      if (!pairReady) {
        throw new Error(
          "Offline model missing. Choose Ultra-Lite or BYOK in the Control Center before using online translation.",
        );
      }
      throw new Error("Browser preview cannot run local ONNX models; use the desktop app.");
    }

    try {
      const url = `/__velox_translate?client=gtx&sl=${encodeURIComponent(src)}&tl=${encodeURIComponent(dst)}&dt=t`;
      const resp = await fetch(url, {
        method: "POST",
        headers: { "Content-Type": "application/x-www-form-urlencoded;charset=UTF-8" },
        body: `q=${encodeURIComponent(text)}`,
        signal: AbortSignal.timeout(3500),
      });
      if (resp.ok) {
        const json = (await resp.json()) as unknown[];
        const segs = Array.isArray(json[0]) ? (json[0] as unknown[][]) : [];
        const translated = segs.map((s) => (typeof s[0] === "string" ? s[0] : "")).join("").trim();
        if (translated) {
          const ms = Math.max(1, Math.round(performance.now() - t0));
          runtimeState.lastNmtMs = ms;
          runtimeState.cacheMisses += 1;
          return {
            source: text,
            translated,
            latency_ms: ms,
            engine: `ultra-lite-web (${src}→${dst})`,
            ram_mb: 18.2,
          };
        }
      }
    } catch (err: unknown) {
      console.warn("Primary web translation proxy failed, trying MyMemory fallback:", err);
    }

    try {
      const mmSrc = src === "auto" ? "en" : src;
      const mmUrl = `/__velox_mymemory?q=${encodeURIComponent(text)}&langpair=${encodeURIComponent(`${mmSrc}|${dst}`)}`;
      const mmResp = await fetch(mmUrl, { signal: AbortSignal.timeout(4500) });
      if (mmResp.ok) {
        const mmJson = (await mmResp.json()) as {
          responseData?: { translatedText?: string };
        };
        const translated = mmJson.responseData?.translatedText?.trim();
        if (translated) {
          const ms = Math.max(1, Math.round(performance.now() - t0));
          runtimeState.lastNmtMs = ms;
          runtimeState.cacheMisses += 1;
          return {
            source: text,
            translated,
            latency_ms: ms,
            engine: `ultra-lite-fallback (${mmSrc}→${dst})`,
            ram_mb: 18.2,
          };
        }
      }
    } catch (err: unknown) {
      console.warn("MyMemory web translation fallback failed:", err);
    }

    throw new Error(
      "Tarayıcı önizlemesinde çeviri servisine ulaşılamadı. Masaüstü (Tauri) uygulamasında veya aktif internet bağlantısı ile tekrar deneyin.",
    );
  },
  downloadOfflineModel: async (): Promise<string> => {
    runtimeState.offlineReady = true;
    const enTr = browserOfflinePairs.find((p) => p.pair_id === "en-tr");
    if (enTr) {
      enTr.installed = true;
      enTr.disk_bytes = Math.round(enTr.approx_mb * 1024 * 1024);
    }
    return "en-tr";
  },
  listOfflinePairs: async (): Promise<OfflinePairInfo[]> =>
    browserOfflinePairs.map((p) => ({ ...p })),
  downloadOfflinePair: async (pairId: string): Promise<OfflinePairInfo> => {
    const found = browserOfflinePairs.find((p) => p.pair_id === pairId);
    if (!found) throw new Error(`Unknown pair: ${pairId}`);
    found.installed = true;
    found.disk_bytes = Math.round(found.approx_mb * 1024 * 1024);
    return { ...found };
  },
  deleteOfflinePair: async (pairId: string): Promise<boolean> => {
    const found = browserOfflinePairs.find((p) => p.pair_id === pairId);
    if (!found) return false;
    found.installed = false;
    found.disk_bytes = 0;
    return true;
  },
  setupLocalEnglishToTurkish: async (): Promise<EngineStatus> => {
    runtimeState.offlineReady = true;
    runtimeState.paddleReady = true;
    const cfg = saveConfigLocal({
      ...loadConfig(),
      source_lang: "en",
      target_lang: "tr",
      translator_mode: "offline",
      ocr_engine: "paddle_onnx",
      preferred_ocr_lang: "en-US",
    });
    runtimeState.running = true;
    return buildStatus(cfg);
  },
  downloadPaddleOcr: async (): Promise<string> => {
    runtimeState.paddleReady = true;
    return "english";
  },
  installLanguagePack: async (langCode: string): Promise<string> => {
    const entry = DEFAULT_LANGUAGES.find((l) => l.code === langCode);
    if (entry) {
      entry.ocr_installed = true;
    }
    runtimeState.paddleReady = true;
    return langCode;
  },
  downloadMangaOcr: async (): Promise<string> => {
    runtimeState.mangaReady = true;
    return "manga-ocr";
  },
  downloadWhisperModel: async (): Promise<string> => {
    runtimeState.whisperReady = true;
    return "whisper-tiny";
  },
  deleteWhisperModel: async (): Promise<boolean> => {
    runtimeState.whisperReady = false;
    return true;
  },
  getAudioDevices: async (): Promise<AudioDeviceInfo[]> => [
    {
      id: "default-preview",
      name: "Default Audio Output (Preview)",
      is_default: true,
    },
  ],
  getAudioWindows: async (): Promise<AudioTargetWindow[]> => [
    {
      pid: 4242,
      hwnd: 1001,
      process_name: "brave",
      title: "YouTube — Preview Video",
    },
  ],
  setAutostart: async (enabled: boolean): Promise<boolean> => {
    runtimeState.autostart = enabled;
    return enabled;
  },
  getMonitors: async (): Promise<MonitorDescriptor[]> => [
    {
      index: 0,
      device_name: "\\\\.\\DISPLAY1 (Browser Preview)",
      left: 0,
      top: 0,
      width: window.screen.width || 1920,
      height: window.screen.height || 1080,
      is_primary: true,
      dpi_scale: window.devicePixelRatio || 1,
    },
  ],
  getHardwareProfile: async (): Promise<HardwareProfile> => {
    const cores = navigator.hardwareConcurrency || 8;
    return {
      cpu_logical_cores: cores,
      total_ram_gb: 16,
      gpu_name: "Desktop Hardware GPU (Web Preview)",
      gpu_vram_mb: 4096,
      is_discrete_gpu: true,
      monitor_refresh_hz: 60,
      tier: cores >= 8 ? "high" : "balanced",
      recommended_fps: 60,
      recommended_nmt_threads: cores >= 10 ? 4 : 3,
      recommended_gpu_flow: true,
      recommended_low_impact: false,
      recommended_settle_ms: 35,
      recommended_idle_rescan_ms: 800,
      recommended_cache_capacity: 8192,
      recommended_idle_unload_secs: 45,
    };
  },
  autoTuneHardware: async (): Promise<AutoTuneResult> => {
    const profile = await browserFallbackApi.getHardwareProfile();
    const cfg = saveConfigLocal({
      ...loadConfig(),
      target_fps: profile.recommended_fps,
      nmt_intra_threads: profile.recommended_nmt_threads,
      enable_gpu_optical_flow: profile.recommended_gpu_flow,
      low_impact_scheduling: profile.recommended_low_impact,
      settle_delay_ms: profile.recommended_settle_ms,
      idle_rescan_ms: profile.recommended_idle_rescan_ms,
      cache_capacity: profile.recommended_cache_capacity,
      idle_unload_secs: profile.recommended_idle_unload_secs,
    });
    return { config: cfg, profile };
  },
  selectCaptureRegion: async (): Promise<CaptureRegion | null> => {
    const region: CaptureRegion = { x: 160, y: 180, width: 960, height: 540 };
    const cfg = loadConfig();
    saveConfigLocal({ ...cfg, capture_region: region });
    return region;
  },
  clearCaptureRegion: async (): Promise<AppConfig> => {
    const cfg = loadConfig();
    return saveConfigLocal({ ...cfg, capture_region: null });
  },
  getByokStatus: async (provider: ByokProvider): Promise<ByokKeyStatus> => byokStatusFor(provider),
  saveByokKey: async (provider: ByokProvider, apiKey: string): Promise<ByokKeyStatus> => {
    const keys = loadByokKeys();
    if (apiKey.trim()) keys[provider] = apiKey.trim();
    else delete keys[provider];
    window.localStorage.setItem(STORAGE_KEYS_KEY, JSON.stringify(keys));
    return byokStatusFor(provider);
  },
};
