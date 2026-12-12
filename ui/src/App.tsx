import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  ArrowLeftRight,
  BookOpen,
  Check,
  Copy,
  Crop,
  Download,
  Eye,
  EyeOff,
  Film,
  Globe,
  Headphones,
  Info,
  KeyRound,
  Keyboard,
  Languages,
  LayoutDashboard,
  Maximize2,
  Monitor,
  Moon,
  Pause,
  Play,
  RefreshCw,
  RotateCcw,
  ShieldCheck,
  SlidersHorizontal,
  Sparkles,
  Square,
  Sun,
} from "lucide-react";
import { getCurrentWindow } from "@tauri-apps/api/window";
import { LanguagePicker } from "./components/LanguagePicker";
import { getUiStrings, QUICK_TARGET_CODES, type UiLang } from "./i18n";
import { veloxApi } from "./lib/ipc";
import type {
  AppConfig,
  ByokProvider,
  EngineStatus,
  HotkeyConfig,
  LanguageCatalog,
  MonitorDescriptor,
  OcrEngineMode,
  PreviewTranslation,
  TranslatorMode,
} from "./types/ipc";

type NavTab = "overview" | "media" | "languages" | "settings";
type ThemeMode = "light" | "dark";
type HotkeyField = keyof HotkeyConfig;

const DEFAULT_HOTKEYS: HotkeyConfig = {
  toggle: "Ctrl+Alt+T",
  region: "Ctrl+Alt+S",
  subtitle: "Ctrl+Alt+G",
  audio: "Ctrl+Alt+A",
  pause: "Ctrl+Alt+P",
  rescan: "Ctrl+Alt+R",
  quit: "Ctrl+Alt+Q",
  hard_shutdown: "Ctrl+Alt+X",
};

const INITIAL_STATUS: EngineStatus = {
  running: false,
  visible: true,
  paused: false,
  subtitle_mode: false,
  audio_caption_mode: false,
  ram_mb: 0,
  active_blocks: 0,
  cache_hits: 0,
  cache_misses: 0,
  last_ocr_ms: 0,
  last_nmt_ms: 0,
  last_flow_us: 0,
  render_fps: 0,
  active_ocr_lang: "—",
  active_engine: "Idle",
  offline_model_ready: false,
  offline_pair_supported: true,
  paddle_ocr_ready: false,
  paddle_ocr_pack: "english",
  manga_ocr_ready: false,
  whisper_model_ready: false,
  autostart_enabled: false,
  active_region: null,
  byok_key_status: {
    provider: "deepl_free",
    has_key: false,
    masked_hint: null,
    key_required: true,
  },
  last_error: null,
};

const BYOK_DEFAULTS: Record<ByokProvider, { model: string; endpoint: string }> = {
  deepl_free: { model: "deepl-free", endpoint: "https://api-free.deepl.com/v2/translate" },
  deepl_pro: { model: "deepl-pro", endpoint: "https://api.deepl.com/v2/translate" },
  gemini: { model: "gemini-2.5-flash-lite", endpoint: "" },
  open_ai_compatible: {
    model: "gpt-4o-mini",
    endpoint: "https://api.openai.com/v1/chat/completions",
  },
  ollama: {
    model: "qwen2.5:3b",
    endpoint: "http://localhost:11434/v1/chat/completions",
  },
};

const OLLAMA_PRESETS = ["qwen2.5:3b", "gemma3:4b", "llama3.2:3b", "mistral:7b"] as const;

function formatRecordedHotkey(e: KeyboardEvent): string | null {
  const key = e.key;
  if (key === "Control" || key === "Alt" || key === "Shift" || key === "Meta") {
    return null;
  }
  const mods: string[] = [];
  if (e.ctrlKey) mods.push("Ctrl");
  if (e.altKey) mods.push("Alt");
  if (e.shiftKey) mods.push("Shift");
  if (mods.length === 0) return "NEED_MOD";

  let normalizedKey: string | null = null;
  if (/^[a-zA-Z0-9]$/.test(key)) {
    normalizedKey = key.toUpperCase();
  } else if (/^F([1-9]|1[0-2])$/i.test(key)) {
    normalizedKey = key.toUpperCase();
  } else if (key === "End" || key === "Delete" || key === "Backspace" || key === "Pause") {
    normalizedKey = key;
  }
  if (!normalizedKey) return null;
  return [...mods, normalizedKey].join("+");
}

export default function App() {
  const [tab, setTab] = useState<NavTab>("overview");
  const [theme, setTheme] = useState<ThemeMode>(() => {
    const saved = window.localStorage.getItem("velox-theme");
    return saved === "dark" ? "dark" : "light";
  });
  const [localUiLang, setLocalUiLang] = useState<UiLang>(() => {
    const saved = window.localStorage.getItem("velox-ui-lang");
    return saved === "en" ? "en" : "tr";
  });

  const [config, setConfig] = useState<AppConfig | null>(null);
  const configSaveQueue = useRef<Promise<void>>(Promise.resolve());
  const configSaveRevision = useRef(0);
  const [status, setStatus] = useState<EngineStatus>(INITIAL_STATUS);
  const [catalog, setCatalog] = useState<LanguageCatalog | null>(null);
  const [monitors, setMonitors] = useState<MonitorDescriptor[]>([]);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [busyAction, setBusyAction] = useState(false);

  const [previewInput, setPreviewInput] = useState(
    "Scroll down to continue reading this document in your target language.",
  );
  const [previewResult, setPreviewResult] = useState<PreviewTranslation | null>(null);
  const [previewBusy, setPreviewBusy] = useState(false);

  const [langQuery, setLangQuery] = useState("");
  const [copiedCode, setCopiedCode] = useState<string | null>(null);
  const [downloadingModel, setDownloadingModel] = useState(false);
  const [downloadingPaddle, setDownloadingPaddle] = useState(false);
  const [downloadingManga, setDownloadingManga] = useState(false);
  const [downloadingLocalSetup, setDownloadingLocalSetup] = useState(false);
  const [pendingOcrEngine, setPendingOcrEngine] = useState<OcrEngineMode | null>(null);
  const [downloadingWhisper, setDownloadingWhisper] = useState(false);
  const [selectingRegion, setSelectingRegion] = useState(false);
  const [togglingAutostart, setTogglingAutostart] = useState(false);
  const [recordingHotkey, setRecordingHotkey] = useState<HotkeyField | null>(null);

  // Write-only BYOK API key draft (never loaded in plaintext from backend).
  const [apiKeyDraft, setApiKeyDraft] = useState("");
  const [savingKey, setSavingKey] = useState(false);
  const [keySavedNotice, setKeySavedNotice] = useState<string | null>(null);

  useEffect(() => {
    document.documentElement.setAttribute("data-theme", theme);
    window.localStorage.setItem("velox-theme", theme);
  }, [theme]);

  useEffect(() => {
    let active = true;
    void Promise.all([
      veloxApi.getConfig(),
      veloxApi.getStatus(),
      veloxApi.getLanguages(),
      veloxApi.getMonitors(),
    ])
      .then(([cfg, st, langs, mons]) => {
        if (!active) return;
        setConfig(cfg);
        setLocalUiLang(cfg.ui_lang === "en" ? "en" : "tr");
        setStatus(st);
        setCatalog(langs);
        setMonitors(mons);
        // A saved OCR choice can outlive its model files (for example after a reinstall).
        // Ask on startup too; only prompting on a fresh click leaves this broken state silent.
        if (cfg.ocr_engine === "paddle_onnx" && !st.paddle_ocr_ready) {
          setPendingOcrEngine("paddle_onnx");
        } else if (cfg.ocr_engine === "manga_ocr" && !st.manga_ocr_ready) {
          setPendingOcrEngine("manga_ocr");
        }
      })
      .catch((err: unknown) => {
        if (!active) return;
        setErrorMsg(err instanceof Error ? err.message : String(err));
      });
    return () => {
      active = false;
    };
  }, []);

  useEffect(() => {
    let mounted = true;
    const timer = window.setInterval(() => {
      if (document.hidden) return;
      void veloxApi
        .getStatus()
        .then((st) => {
          if (mounted) setStatus(st);
        })
        .catch(() => {
          // Keep last known snapshot on transient poll errors.
        });
    }, 1200);
    return () => {
      mounted = false;
      window.clearInterval(timer);
    };
  }, []);

  const persistConfig = useCallback(async (next: AppConfig) => {
    const revision = ++configSaveRevision.current;
    setErrorMsg(null);
    setConfig(next);
    const save = configSaveQueue.current.then(async () => {
      const saved = await veloxApi.saveConfig(next);
      if (revision === configSaveRevision.current) setConfig(saved);
      const st = await veloxApi.getStatus();
      if (revision === configSaveRevision.current) setStatus(st);
    });
    configSaveQueue.current = save.catch((err: unknown) => {
      if (revision === configSaveRevision.current) {
        setErrorMsg(err instanceof Error ? err.message : String(err));
      }
    });
    await configSaveQueue.current;
  }, []);

  const uiLang: UiLang = config ? (config.ui_lang === "en" ? "en" : "tr") : localUiLang;
  const t = useMemo(() => getUiStrings(uiLang), [uiLang]);

  const handleSetUiLang = useCallback(
    (nextLang: UiLang) => {
      setLocalUiLang(nextLang);
      window.localStorage.setItem("velox-ui-lang", nextLang);
      if (config && config.ui_lang !== nextLang) {
        void persistConfig({ ...config, ui_lang: nextLang });
      }
    },
    [config, persistConfig],
  );

  // Interactive global hotkey recorder listener when user clicks a shortcut pill.
  useEffect(() => {
    if (!recordingHotkey || !config) return;
    const onKeyDown = (e: KeyboardEvent) => {
      e.preventDefault();
      e.stopPropagation();
      if (e.key === "Escape") {
        setRecordingHotkey(null);
        return;
      }
      const combo = formatRecordedHotkey(e);
      if (combo === null) return;
      if (combo === "NEED_MOD") {
        setErrorMsg(t.hotkeyNeedMod);
        return;
      }
      setRecordingHotkey(null);
      void persistConfig({
        ...config,
        hotkeys: {
          ...config.hotkeys,
          [recordingHotkey]: combo,
        },
      });
    };
    window.addEventListener("keydown", onKeyDown, true);
    return () => window.removeEventListener("keydown", onKeyDown, true);
  }, [config, persistConfig, recordingHotkey, t.hotkeyNeedMod]);

  const handleStartStop = useCallback(async () => {
    setBusyAction(true);
    setErrorMsg(null);
    try {
      const nextStatus = status.running
        ? await veloxApi.stopOverlay()
        : await veloxApi.startOverlay();
      setStatus(nextStatus);
    } catch (err: unknown) {
      setErrorMsg(err instanceof Error ? err.message : String(err));
    } finally {
      setBusyAction(false);
    }
  }, [status.running]);

  const handleHideControlCenter = useCallback(async () => {
    try {
      await getCurrentWindow().hide();
    } catch (err: unknown) {
      setErrorMsg(err instanceof Error ? err.message : String(err));
    }
  }, []);

  const handleToggleVisible = useCallback(async () => {
    try {
      setStatus(await veloxApi.toggleVisible());
    } catch (err: unknown) {
      setErrorMsg(err instanceof Error ? err.message : String(err));
    }
  }, []);

  const handleTogglePause = useCallback(async () => {
    try {
      setStatus(await veloxApi.togglePaused());
    } catch (err: unknown) {
      setErrorMsg(err instanceof Error ? err.message : String(err));
    }
  }, []);

  const handleRescan = useCallback(async () => {
    try {
      setStatus(await veloxApi.forceRescan());
    } catch (err: unknown) {
      setErrorMsg(err instanceof Error ? err.message : String(err));
    }
  }, []);

  const handleSwapLanguages = useCallback(() => {
    if (!config || config.source_lang === "auto") return;
    void persistConfig({
      ...config,
      source_lang: config.target_lang,
      target_lang: config.source_lang,
    });
  }, [config, persistConfig]);

  const handlePreviewTranslate = useCallback(async () => {
    if (!previewInput.trim() || !config) return;
    setPreviewBusy(true);
    setErrorMsg(null);
    try {
      const res = await veloxApi.translatePreview(
        previewInput,
        config.source_lang,
        config.target_lang,
      );
      setPreviewResult(res);
    } catch (err: unknown) {
      const message = err instanceof Error ? err.message : String(err);
      setErrorMsg(message.includes("RATE_LIMITED") ? t.rateLimitedError : message);
    } finally {
      setPreviewBusy(false);
    }
  }, [config, previewInput, t.rateLimitedError]);

  const handleCopyOcrCmd = useCallback(
    async (code: string, capability: string) => {
      const cmd = `Add-WindowsCapability -Online -Name ${capability}`;
      try {
        await navigator.clipboard.writeText(cmd);
        setCopiedCode(code);
        window.setTimeout(() => {
          setCopiedCode((curr) => (curr === code ? null : curr));
        }, 2000);
      } catch {
        setErrorMsg(t.clipboardError);
      }
    },
    [t.clipboardError],
  );

  const handleDownloadOffline = useCallback(async () => {
    setDownloadingModel(true);
    setErrorMsg(null);
    try {
      await veloxApi.downloadOfflineModel();
      setStatus(await veloxApi.getStatus());
    } catch (err: unknown) {
      setErrorMsg(err instanceof Error ? err.message : String(err));
    } finally {
      setDownloadingModel(false);
    }
  }, []);

  const downloadAndActivateOcrEngine = useCallback(
    async (engine: OcrEngineMode): Promise<boolean> => {
      if (!config) return false;
      setDownloadingPaddle(engine === "paddle_onnx");
      setDownloadingManga(engine === "manga_ocr");
      setErrorMsg(null);
      try {
        if (engine === "paddle_onnx") await veloxApi.downloadPaddleOcr();
        if (engine === "manga_ocr") await veloxApi.downloadMangaOcr();
        await configSaveQueue.current;
        const latestConfig = await veloxApi.getConfig();
        await persistConfig({ ...latestConfig, ocr_engine: engine });
        setStatus(await veloxApi.getStatus());
        return true;
      } catch (err: unknown) {
        setErrorMsg(err instanceof Error ? err.message : String(err));
        return false;
      } finally {
        setDownloadingPaddle(false);
        setDownloadingManga(false);
      }
    },
    [config, persistConfig],
  );

  const handleActivateOcrEngine = useCallback(
    (engine: OcrEngineMode) => {
      if (!config) return;
      const needsDownload =
        (engine === "paddle_onnx" && !status.paddle_ocr_ready) ||
        (engine === "manga_ocr" && !status.manga_ocr_ready);
      if (needsDownload) {
        setPendingOcrEngine(engine);
        return;
      }
      void persistConfig({ ...config, ocr_engine: engine });
    },
    [config, persistConfig, status.manga_ocr_ready, status.paddle_ocr_ready],
  );

  const handleDownloadPaddle = useCallback(
    () => void downloadAndActivateOcrEngine("paddle_onnx"),
    [downloadAndActivateOcrEngine],
  );

  const handleDownloadMangaOcr = useCallback(
    () => void downloadAndActivateOcrEngine("manga_ocr"),
    [downloadAndActivateOcrEngine],
  );

  const handleConfirmOcrDownload = useCallback(async () => {
    if (!pendingOcrEngine) return;
    await downloadAndActivateOcrEngine(pendingOcrEngine);
    setPendingOcrEngine(null);
  }, [downloadAndActivateOcrEngine, pendingOcrEngine]);

  const handleLocalEnglishToTurkishSetup = useCallback(async () => {
    setDownloadingLocalSetup(true);
    setErrorMsg(null);
    try {
      setStatus(await veloxApi.setupLocalEnglishToTurkish());
      setConfig(await veloxApi.getConfig());
      setPreviewResult(null);
      await getCurrentWindow().hide();
    } catch (err: unknown) {
      setErrorMsg(err instanceof Error ? err.message : String(err));
    } finally {
      setDownloadingLocalSetup(false);
    }
  }, []);

  const handleDownloadWhisper = useCallback(async () => {
    setDownloadingWhisper(true);
    setErrorMsg(null);
    try {
      await veloxApi.downloadWhisperModel();
      setStatus(await veloxApi.getStatus());
    } catch (err: unknown) {
      setErrorMsg(err instanceof Error ? err.message : String(err));
    } finally {
      setDownloadingWhisper(false);
    }
  }, []);

  const handleToggleAutostart = useCallback(async () => {
    setTogglingAutostart(true);
    setErrorMsg(null);
    try {
      await veloxApi.setAutostart(!status.autostart_enabled);
      setStatus(await veloxApi.getStatus());
    } catch (err: unknown) {
      setErrorMsg(err instanceof Error ? err.message : String(err));
    } finally {
      setTogglingAutostart(false);
    }
  }, [status.autostart_enabled]);

  const handleSelectRegion = useCallback(async () => {
    setSelectingRegion(true);
    setErrorMsg(null);
    try {
      await veloxApi.selectCaptureRegion();
      const [cfg, st] = await Promise.all([veloxApi.getConfig(), veloxApi.getStatus()]);
      setConfig(cfg);
      setStatus(st);
    } catch (err: unknown) {
      setErrorMsg(err instanceof Error ? err.message : String(err));
    } finally {
      setSelectingRegion(false);
    }
  }, []);

  const handleClearRegion = useCallback(async () => {
    setErrorMsg(null);
    try {
      const cfg = await veloxApi.clearCaptureRegion();
      setConfig(cfg);
      setStatus(await veloxApi.getStatus());
    } catch (err: unknown) {
      setErrorMsg(err instanceof Error ? err.message : String(err));
    }
  }, []);

  const handleSaveByokKey = useCallback(async () => {
    if (!config) return;
    setSavingKey(true);
    setErrorMsg(null);
    setKeySavedNotice(null);
    try {
      await veloxApi.saveByokKey(config.byok_provider, apiKeyDraft);
      setApiKeyDraft("");
      setStatus(await veloxApi.getStatus());
      setKeySavedNotice(t.keySavedNotice);
      window.setTimeout(() => setKeySavedNotice(null), 2500);
    } catch (err: unknown) {
      setErrorMsg(err instanceof Error ? err.message : String(err));
    } finally {
      setSavingKey(false);
    }
  }, [apiKeyDraft, config, t.keySavedNotice]);

  const targetLanguages = useMemo(
    () => (catalog?.languages ?? []).filter((l) => l.selectable_as_target),
    [catalog],
  );

  const quickTargetLanguages = useMemo(() => {
    const byCode = new Map(targetLanguages.map((l) => [l.code, l]));
    return QUICK_TARGET_CODES.map((c) => byCode.get(c)).filter(
      (l): l is NonNullable<typeof l> => Boolean(l),
    );
  }, [targetLanguages]);

  const filteredLanguages = useMemo(() => {
    const list = (catalog?.languages ?? []).filter((l) => l.code !== "auto");
    const q = langQuery.trim().toLowerCase();
    if (!q) return list;
    return list.filter(
      (l) =>
        l.name_tr.toLowerCase().includes(q) ||
        l.name_en.toLowerCase().includes(q) ||
        l.native_name.toLowerCase().includes(q) ||
        l.code.toLowerCase().includes(q),
    );
  }, [catalog, langQuery]);

  const cacheHitRate = useMemo(() => {
    const total = status.cache_hits + status.cache_misses;
    if (total === 0) return "—";
    return `${Math.round((status.cache_hits / total) * 100)}%`;
  }, [status.cache_hits, status.cache_misses]);

  const statusLabel = status.running
    ? status.paused
      ? t.statusPaused
      : status.visible
        ? t.statusRunning
        : t.statusHidden
    : t.statusReady;

  const modeBadgeLabel = (mode: TranslatorMode): string => {
    switch (mode) {
      case "ultra_lite":
        return t.badgeUltraLite;
      case "offline":
        return t.badgeOffline;
      case "byok":
        return t.badgeByok;
    }
  };

  const setTranslatorMode = (mode: TranslatorMode) => {
    if (!config) return;
    void persistConfig({ ...config, translator_mode: mode });
  };

  const setOcrEngine = (engine: OcrEngineMode) => {
    void handleActivateOcrEngine(engine);
  };

  const handleProviderChange = (provider: ByokProvider) => {
    if (!config) return;
    const preset = BYOK_DEFAULTS[provider];
    void persistConfig({
      ...config,
      byok_provider: provider,
      byok_model: preset.model,
      byok_endpoint: preset.endpoint,
    });
  };

  const activeHotkeys = config?.hotkeys ?? DEFAULT_HOTKEYS;

  const hotkeyRows: { field: HotkeyField; label: string }[] = [
    { field: "toggle", label: t.hkToggle },
    { field: "region", label: t.hkRegion },
    { field: "subtitle", label: t.hkSubtitle },
    { field: "audio", label: t.hkAudio },
    { field: "pause", label: t.hkPause },
    { field: "rescan", label: t.hkRescan },
    { field: "quit", label: t.hkQuit },
    { field: "hard_shutdown", label: t.hkHardShutdown },
  ];

  const pendingOcrLabel =
    pendingOcrEngine === "manga_ocr"
      ? "MangaOCR (~111 MB)"
      : `PP-OCRv5 (${status.paddle_ocr_pack})`;
  const currentError = errorMsg ?? status.last_error;
  const paddleModelMissing = currentError?.includes("PaddleOCR model is unavailable") ?? false;
  const byokKeyMissing = Boolean(
    config?.translator_mode === "byok" &&
      status.byok_key_status.key_required &&
      !status.byok_key_status.has_key,
  );

  return (
    <div className="app-shell">
      {/* Left Navigation Sidebar */}
      <aside className="sidebar" aria-label="Main navigation">
        <div>
          <div className="brand">
            <div className="brand-mark" aria-hidden="true">
              V
            </div>
            <div>
              <div className="brand-title">Velox Overlay</div>
              <div className="brand-sub">{t.brandSub}</div>
            </div>
          </div>

          <nav className="nav-list">
            <button
              type="button"
              className={`nav-btn ${tab === "overview" ? "active" : ""}`}
              onClick={() => setTab("overview")}
            >
              <LayoutDashboard size={17} />
              <span>{t.navOverview}</span>
            </button>
            <button
              type="button"
              className={`nav-btn ${tab === "media" ? "active" : ""}`}
              onClick={() => setTab("media")}
            >
              <Film size={17} />
              <span>{t.navMedia}</span>
            </button>
            <button
              type="button"
              className={`nav-btn ${tab === "languages" ? "active" : ""}`}
              onClick={() => setTab("languages")}
            >
              <Globe size={17} />
              <span>{t.navLanguages}</span>
            </button>
            <button
              type="button"
              className={`nav-btn ${tab === "settings" ? "active" : ""}`}
              onClick={() => setTab("settings")}
            >
              <SlidersHorizontal size={17} />
              <span>{t.navSettings}</span>
            </button>
          </nav>
        </div>

        <div className="sidebar-footer">
          <div className="status-chip">
            <span
              className={`dot ${
                status.running ? (status.paused ? "paused" : "running") : ""
              }`}
            />
            <span>{statusLabel}</span>
          </div>

          <div className="lang-segment" role="group" aria-label={t.uiLangLabel}>
            <button
              type="button"
              className={`lang-segment-btn ${uiLang === "tr" ? "active" : ""}`}
              onClick={() => handleSetUiLang("tr")}
              aria-pressed={uiLang === "tr"}
            >
              <Languages size={13} />
              <span>Türkçe</span>
            </button>
            <button
              type="button"
              className={`lang-segment-btn ${uiLang === "en" ? "active" : ""}`}
              onClick={() => handleSetUiLang("en")}
              aria-pressed={uiLang === "en"}
            >
              <span>English</span>
            </button>
          </div>

          <button
            type="button"
            className="nav-btn"
            onClick={() => setTheme((curr) => (curr === "light" ? "dark" : "light"))}
            aria-label="Tema / Theme"
          >
            {theme === "light" ? <Moon size={16} /> : <Sun size={16} />}
            <span>{theme === "light" ? t.themeDark : t.themeLight}</span>
          </button>

          <div className="sidebar-version">v0.5.4 • Rust + DComp</div>
        </div>
      </aside>

      {/* Main Scrollable Workspace */}
      <main className="content">
        {(currentError || byokKeyMissing) && (
          <div className="alert alert-error" role="alert" style={{ marginBottom: 14 }}>
            <Info size={16} />
            <span style={{ flex: 1 }}>
              {paddleModelMissing
                ? t.paddleModelUnavailable
                : currentError?.includes("RATE_LIMITED")
                ? t.rateLimitedError
                : currentError}
            </span>
            {byokKeyMissing && <span style={{ flex: 1 }}>{t.byokMissingKeyError}</span>}
            {paddleModelMissing && (
              <button
                type="button"
                className="btn"
                disabled={downloadingPaddle}
                onClick={handleDownloadPaddle}
              >
                <Download size={14} />
                {downloadingPaddle ? t.dlPaddleBusy : t.confirmDownload}
              </button>
            )}
            {byokKeyMissing && (
              <>
                <button
                  type="button"
                  className="btn btn-primary"
                  disabled={downloadingLocalSetup}
                  onClick={() => void handleLocalEnglishToTurkishSetup()}
                >
                  <Download size={14} />
                  {downloadingLocalSetup ? t.localSetupBusy : t.localSetupAction}
                </button>
                <button
                  type="button"
                  className="btn"
                  onClick={() => setTranslatorMode("ultra_lite")}
                >
                  {t.useUltraLite}
                </button>
              </>
            )}
          </div>
        )}

        {pendingOcrEngine && (
          <div className="confirm-backdrop">
            <section
              className="confirm-dialog"
              role="dialog"
              aria-modal="true"
              aria-labelledby="ocr-download-title"
              aria-describedby="ocr-download-description"
            >
              <div className="confirm-icon">
                <Download size={20} />
              </div>
              <h2 id="ocr-download-title">{pendingOcrLabel}</h2>
              <p id="ocr-download-description">{t.ocrDownloadPrompt(pendingOcrLabel)}</p>
              <div className="btn-row confirm-actions">
                <button
                  type="button"
                  className="btn"
                  disabled={downloadingPaddle || downloadingManga}
                  onClick={() => setPendingOcrEngine(null)}
                >
                  {t.cancel}
                </button>
                <button
                  type="button"
                  className="btn btn-primary"
                  disabled={downloadingPaddle || downloadingManga}
                  onClick={() => void handleConfirmOcrDownload()}
                >
                  <Download size={14} />
                  <span>
                    {downloadingPaddle || downloadingManga
                      ? pendingOcrEngine === "manga_ocr"
                        ? t.dlMangaBusy
                        : t.dlPaddleBusy
                      : t.confirmDownload}
                  </span>
                </button>
              </div>
            </section>
          </div>
        )}

        {/* TAB 1: OVERVIEW */}
        {tab === "overview" && config && (
          <div className="stack">
            <header className="page-header">
              <div>
                <h1>{t.overviewTitle}</h1>
                <p>{t.overviewSub}</p>
              </div>
              <div className="btn-row">
                {(config.audio_caption_mode || status.audio_caption_mode) && (
                  <span className="badge badge-success">
                    <Headphones size={12} />
                    <span>{t.badgeAudioMode}</span>
                  </span>
                )}
                {(config.subtitle_mode || status.subtitle_mode) && (
                  <span className="badge badge-success">
                    <Film size={12} />
                    <span>{t.badgeSubtitleMode}</span>
                  </span>
                )}
                {config.manga_mode && (
                  <span className="badge badge-success">
                    <BookOpen size={12} />
                    <span>{t.badgeMangaMode}</span>
                  </span>
                )}
                <span className="badge badge-accent">
                  {modeBadgeLabel(config.translator_mode)}
                </span>
              </div>
            </header>

            <section className={`card hero-bar ${status.running ? "live" : ""}`}>
              <div className="hero-meta">
                <div className={`hero-icon ${status.running ? "active" : ""}`}>
                  <Sparkles size={20} />
                </div>
                <div>
                  <div className="hero-heading">{statusLabel}</div>
                  <div className="hero-desc">
                    {status.running
                      ? `${status.active_engine} • OCR: ${status.active_ocr_lang}`
                      : t.heroStoppedDesc}
                  </div>
                </div>
              </div>

              <div className="btn-row">
                <button
                  type="button"
                  className="btn"
                  disabled={selectingRegion}
                  onClick={() => void handleSelectRegion()}
                  title={`${t.regionSelectTitle} (${activeHotkeys.region})`}
                >
                  <Crop size={14} />
                  <span>
                    {selectingRegion
                      ? t.regionSelecting
                      : status.active_region
                        ? `${Math.round(status.active_region.width)}×${Math.round(status.active_region.height)}`
                        : `${(t.hkRegion.split("(")[0] ?? t.regionSelectBtn).trim()} (${activeHotkeys.region})`}
                  </span>
                </button>

                {status.active_region && (
                  <button
                    type="button"
                    className="btn btn-icon"
                    onClick={() => void handleClearRegion()}
                    aria-label={t.regionClearTitle}
                    title={t.regionClearTitle}
                  >
                    <Maximize2 size={15} />
                  </button>
                )}

                {status.running && (
                  <>
                    <button
                      type="button"
                      className="btn"
                      onClick={() => void handleHideControlCenter()}
                      title={t.hidePanelHint}
                    >
                      <EyeOff size={15} />
                      <span>{t.hideControlCenter}</span>
                    </button>
                    <button
                      type="button"
                      className="btn btn-icon"
                      onClick={() => void handleToggleVisible()}
                      aria-label={t.hkToggle}
                      title={`${t.hkToggle} (${activeHotkeys.toggle})`}
                    >
                      {status.visible ? <Eye size={16} /> : <EyeOff size={16} />}
                    </button>
                    <button
                      type="button"
                      className="btn btn-icon"
                      onClick={() => void handleTogglePause()}
                      aria-label={t.hkPause}
                      title={`${t.hkPause} (${activeHotkeys.pause})`}
                    >
                      {status.paused ? <Play size={16} /> : <Pause size={16} />}
                    </button>
                    <button
                      type="button"
                      className="btn btn-icon"
                      onClick={() => void handleRescan()}
                      aria-label={t.hkRescan}
                      title={`${t.hkRescan} (${activeHotkeys.rescan})`}
                    >
                      <RefreshCw size={16} />
                    </button>
                  </>
                )}

                <button
                  type="button"
                  disabled={busyAction}
                  className={`btn ${status.running ? "btn-danger" : "btn-primary"}`}
                  onClick={() => void handleStartStop()}
                >
                  {status.running ? (
                    <>
                      <Square size={14} />
                      <span>{t.btnStop}</span>
                    </>
                  ) : (
                    <>
                      <Play size={14} />
                      <span>{t.btnStart}</span>
                    </>
                  )}
                </button>
              </div>
            </section>

            {status.running && (
              <div className="alert alert-info" role="status">
                <Info size={15} />
                <span>{t.hidePanelHint}</span>
              </div>
            )}

            {/* Language Pair + Quick Target Chips + Quick Mode Pills */}
            <section className="card">
              <h2 className="card-title">
                <span>{t.langPairTitle}</span>
              </h2>
              <p className="language-mode-note">{t.translationModesNote}</p>
              {config.translator_mode === "offline" && !status.offline_pair_supported && (
                <div className="alert alert-info language-mode-warning" role="status">
                  <Info size={15} />
                  <span>{t.offlinePairWarn}</span>
                  <button
                    type="button"
                    className="btn"
                    onClick={() => setTranslatorMode("ultra_lite")}
                  >
                    {t.switchToOnline}
                  </button>
                </div>
              )}

              <div className="lang-pair-grid">
                <div>
                  <label className="field-label" htmlFor="source-lang">
                    {t.sourceLangLabel}
                  </label>
                  <select
                    id="source-lang"
                    className="select-input"
                    value={config.source_lang}
                    onChange={(e) =>
                      void persistConfig({ ...config, source_lang: e.target.value })
                    }
                  >
                    {(catalog?.languages ?? []).map((lang) => (
                      <option key={lang.code} value={lang.code}>
                        {uiLang === "en" ? lang.name_en : lang.name_tr} ({lang.native_name})
                      </option>
                    ))}
                  </select>
                </div>

                <button
                  type="button"
                  className="btn btn-icon"
                  disabled={config.source_lang === "auto"}
                  onClick={handleSwapLanguages}
                  aria-label={t.swapLangTitle}
                  title={t.swapLangTitle}
                >
                  <ArrowLeftRight size={16} />
                </button>

                <div>
                  <label className="field-label" htmlFor="target-lang">
                    {t.targetLangLabel}
                  </label>
                  <LanguagePicker
                    id="target-lang"
                    value={config.target_lang}
                    languages={targetLanguages}
                    uiLang={uiLang}
                    searchPlaceholder={t.searchLangPlaceholder}
                    noResultsLabel={t.noLanguageResults}
                    onSelect={(code) =>
                      void persistConfig({ ...config, target_lang: code })
                    }
                  />
                </div>
              </div>

              <div className="quick-target-bar">
                <span className="field-label" style={{ marginBottom: 0 }}>
                  {t.quickTargetsLabel}
                </span>
                <div className="chip-row" role="group" aria-label={t.targetLangLabel}>
                  {quickTargetLanguages.map((lang) => (
                    <button
                      key={lang.code}
                      type="button"
                      className={`chip-btn ${
                        config.target_lang === lang.code ? "active" : ""
                      }`}
                      onClick={() =>
                        void persistConfig({ ...config, target_lang: lang.code })
                      }
                    >
                      {lang.native_name} ({lang.code.toUpperCase()})
                    </button>
                  ))}
                </div>
              </div>

              {/* 1-Click Quick Active Mode Pills */}
              <div className="quick-mode-pills" role="group" aria-label={t.quickModeBarTitle}>
                <button
                  type="button"
                  className={`mode-pill ${config.subtitle_mode ? "on" : ""}`}
                  onClick={() =>
                    void persistConfig({ ...config, subtitle_mode: !config.subtitle_mode })
                  }
                >
                  <Film size={14} />
                  <span>{t.badgeSubtitleMode}</span>
                  <kbd>{activeHotkeys.subtitle}</kbd>
                </button>
                <button
                  type="button"
                  className={`mode-pill ${config.audio_caption_mode ? "on" : ""}`}
                  onClick={() =>
                    void persistConfig({
                      ...config,
                      audio_caption_mode: !config.audio_caption_mode,
                    })
                  }
                >
                  <Headphones size={14} />
                  <span>{t.badgeAudioMode}</span>
                  <kbd>{activeHotkeys.audio}</kbd>
                </button>
                <button
                  type="button"
                  className={`mode-pill ${config.manga_mode ? "on" : ""}`}
                  onClick={() =>
                    void persistConfig({ ...config, manga_mode: !config.manga_mode })
                  }
                >
                  <BookOpen size={14} />
                  <span>{t.badgeMangaMode}</span>
                </button>
              </div>
            </section>

            {/* Live Metrics */}
            <section className="metrics-grid" aria-label="Live telemetry">
              <div className="metric-card">
                <div className="metric-label">{t.metricRam}</div>
                <div className="metric-value">{status.ram_mb.toFixed(1)} MB</div>
                <div className="metric-sub">{t.metricRamSub}</div>
              </div>
              <div className="metric-card">
                <div className="metric-label">{t.metricBlocks}</div>
                <div className="metric-value">{status.active_blocks}</div>
                <div className="metric-sub">{t.metricBlocksSub}</div>
              </div>
              <div className="metric-card">
                <div className="metric-label">{t.metricCache}</div>
                <div className="metric-value">{cacheHitRate}</div>
                <div className="metric-sub">
                  {t.metricCacheSub(status.cache_hits, status.cache_misses)}
                </div>
              </div>
              <div className="metric-card">
                <div className="metric-label">{t.metricOcrNmt}</div>
                <div className="metric-value">
                  {status.last_ocr_ms}ms / {status.last_nmt_ms}ms
                </div>
                <div className="metric-sub">OCR: {status.active_ocr_lang}</div>
              </div>
            </section>

            {/* Instant Preview Translator */}
            <section className="card">
              <h2 className="card-title">
                <span>{t.previewTitle}</span>
                <span className="badge">
                  {config.source_lang.toUpperCase()} → {config.target_lang.toUpperCase()}
                </span>
              </h2>
              <textarea
                className="textarea-input"
                value={previewInput}
                onChange={(e) => setPreviewInput(e.target.value)}
                onKeyDown={(e) => {
                  if (e.key === "Enter" && (e.ctrlKey || e.metaKey)) {
                    void handlePreviewTranslate();
                  }
                }}
                placeholder={t.previewPlaceholder}
              />
              <div
                style={{
                  display: "flex",
                  justifyContent: "space-between",
                  alignItems: "center",
                  marginTop: 10,
                }}
              >
                <span className="hero-desc">{t.previewShortcut}</span>
                <button
                  type="button"
                  className="btn btn-primary"
                  disabled={previewBusy || !previewInput.trim()}
                  onClick={() => void handlePreviewTranslate()}
                >
                  {previewBusy ? t.previewBusy : t.previewRun}
                </button>
              </div>

              {previewResult && (
                <div className="preview-output">
                  <div className="preview-text">{previewResult.translated}</div>
                  <div className="preview-foot">
                    {previewResult.latency_ms} ms • {previewResult.engine} •{" "}
                    {previewResult.ram_mb.toFixed(1)} MB RAM
                  </div>
                </div>
              )}
            </section>
          </div>
        )}

        {/* TAB 2: MOVIES, GAMES & LIVE AUDIO */}
        {tab === "media" && config && (
          <div className="stack">
            <header className="page-header">
              <div>
                <h1>{t.mediaPageTitle}</h1>
                <p>{t.mediaPageSub}</p>
              </div>
              <span className="badge badge-success">
                <ShieldCheck size={12} />
                <span>{t.audioLocalBadge}</span>
              </span>
            </header>

            {/* Live WASAPI Audio Loopback + Whisper ONNX Card */}
            <section className="card">
              <h2 className="card-title">
                <span style={{ display: "inline-flex", alignItems: "center", gap: 8 }}>
                  <Headphones size={16} />
                  <span>{t.audioModeTitle}</span>
                </span>
                <span
                  className={`badge ${
                    status.whisper_model_ready ? "badge-success" : "badge-warning"
                  }`}
                >
                  Whisper-Tiny: {status.whisper_model_ready ? t.ready : t.missing}
                </span>
              </h2>

              <div className="toggle-row" style={{ paddingTop: 0 }}>
                <div>
                  <div className="toggle-title">
                    {t.badgeAudioMode} ({activeHotkeys.audio})
                  </div>
                  <div className="toggle-desc">{t.audioModeDesc}</div>
                </div>
                <button
                  type="button"
                  role="switch"
                  aria-checked={config.audio_caption_mode}
                  aria-label={t.audioModeTitle}
                  className={`switch ${config.audio_caption_mode ? "on" : ""}`}
                  onClick={() =>
                    void persistConfig({
                      ...config,
                      audio_caption_mode: !config.audio_caption_mode,
                    })
                  }
                />
              </div>

              <div className="btn-row" style={{ marginTop: 12 }}>
                <button
                  type="button"
                  className="btn btn-primary"
                  disabled={downloadingWhisper || status.whisper_model_ready}
                  onClick={() => void handleDownloadWhisper()}
                >
                  <Download size={15} />
                  <span>
                    {status.whisper_model_ready
                      ? t.dlWhisperReady
                      : downloadingWhisper
                        ? t.dlWhisperBusy
                        : t.dlWhisperAction}
                  </span>
                </button>
              </div>
            </section>

            {/* Fullscreen Game/Movie Subtitle Mode + Manga RTL Mode */}
            <section className="card">
              <div className="toggle-row" style={{ paddingTop: 0 }}>
                <div>
                  <div className="toggle-title">
                    {t.subtitleModeTitle} ({activeHotkeys.subtitle})
                  </div>
                  <div className="toggle-desc">{t.subtitleModeDesc}</div>
                </div>
                <button
                  type="button"
                  role="switch"
                  aria-checked={config.subtitle_mode}
                  aria-label={t.subtitleModeTitle}
                  className={`switch ${config.subtitle_mode ? "on" : ""}`}
                  onClick={() =>
                    void persistConfig({ ...config, subtitle_mode: !config.subtitle_mode })
                  }
                />
              </div>

              <div className="toggle-row" style={{ paddingBottom: 0 }}>
                <div>
                  <div className="toggle-title">{t.mangaModeTitle}</div>
                  <div className="toggle-desc">{t.mangaModeDesc}</div>
                </div>
                <button
                  type="button"
                  role="switch"
                  aria-checked={config.manga_mode}
                  aria-label={t.mangaModeTitle}
                  className={`switch ${config.manga_mode ? "on" : ""}`}
                  onClick={() =>
                    void persistConfig({ ...config, manga_mode: !config.manga_mode })
                  }
                />
              </div>
            </section>

            {/* Multi-Monitor & Region Selector Card */}
            <section className="card">
              <h2 className="card-title">
                <span>{t.monitorsTitle}</span>
                <span className="badge">{t.monitorsDetected(monitors.length)}</span>
              </h2>
              <div className="mode-grid-2">
                {monitors.map((mon) => (
                  <button
                    key={mon.index}
                    type="button"
                    className={`mode-option ${
                      config.monitor_index === mon.index ? "selected" : ""
                    }`}
                    onClick={() =>
                      void persistConfig({
                        ...config,
                        monitor_index: mon.index,
                        capture_region: null,
                      })
                    }
                  >
                    <div className="mode-title">
                      <span style={{ display: "inline-flex", alignItems: "center", gap: 6 }}>
                        <Monitor size={15} />
                        <span>Monitor {mon.index + 1}</span>
                      </span>
                      {mon.is_primary && (
                        <span className="badge badge-success">{t.primaryBadge}</span>
                      )}
                    </div>
                    <div className="mode-desc">
                      {mon.width} × {mon.height} px • {Math.round((mon.dpi_scale || 1) * 100)}% DPI
                      {" • "}({mon.left}, {mon.top})
                    </div>
                  </button>
                ))}
              </div>
              <div className="btn-row" style={{ marginTop: 12 }}>
                <button
                  type="button"
                  className="btn"
                  disabled={selectingRegion}
                  onClick={() => void handleSelectRegion()}
                >
                  <Crop size={14} />
                  <span>
                    {t.regionSelectBtn.replace("Ctrl+Alt+S", activeHotkeys.region)}
                  </span>
                </button>
                {status.active_region && (
                  <button
                    type="button"
                    className="btn"
                    onClick={() => void handleClearRegion()}
                  >
                    <Maximize2 size={14} />
                    <span>
                      {t.resetFullscreen} ({Math.round(status.active_region.width)}×
                      {Math.round(status.active_region.height)})
                    </span>
                  </button>
                )}
              </div>
            </section>
          </div>
        )}

        {/* TAB 3: LANGUAGES & OCR */}
        {tab === "languages" && config && (
          <div className="stack">
            <header className="page-header">
              <div>
                <h1>{t.langsPageTitle}</h1>
                <p>{t.langsPageSub}</p>
              </div>
              <span className="badge badge-success">
                {t.winrtInstalledCount(catalog?.installed_ocr.length ?? 0)}
              </span>
            </header>

            {/* OCR Engine Selector Card */}
            <section className="card">
              <h2 className="card-title">
                <span>{t.ocrEngineTitle}</span>
                <div className="btn-row">
                  <span
                    className={`badge ${
                      status.paddle_ocr_ready ? "badge-success" : "badge-warning"
                    }`}
                  >
                    PP-OCRv5 ({status.paddle_ocr_pack}):{" "}
                    {status.paddle_ocr_ready ? t.ready : t.missing}
                  </span>
                  <span
                    className={`badge ${
                      status.manga_ocr_ready ? "badge-success" : "badge-warning"
                    }`}
                  >
                    MangaOCR: {status.manga_ocr_ready ? t.ready : t.missing}
                  </span>
                </div>
              </h2>
              <div className="mode-grid">
                <button
                  type="button"
                  className={`mode-option ${
                    config.ocr_engine === "win_rt" ? "selected" : ""
                  }`}
                  disabled={downloadingPaddle || downloadingManga || downloadingLocalSetup}
                  onClick={() => setOcrEngine("win_rt")}
                >
                  <div className="mode-title">
                    <span>Windows WinRT</span>
                    <span className="badge badge-success">11 ms</span>
                  </div>
                  <div className="mode-desc">{t.winrtDesc}</div>
                </button>

                <button
                  type="button"
                  className={`mode-option ${
                    config.ocr_engine === "paddle_onnx" ? "selected" : ""
                  }`}
                  disabled={downloadingPaddle || downloadingManga || downloadingLocalSetup}
                  onClick={() => setOcrEngine("paddle_onnx")}
                >
                  <div className="mode-title">
                    <span>PaddleOCR v5</span>
                    <span className="badge badge-accent">ONNX</span>
                  </div>
                  <div className="mode-desc">{t.paddleDesc}</div>
                </button>

                <button
                  type="button"
                  className={`mode-option ${
                    config.ocr_engine === "manga_ocr" ? "selected" : ""
                  }`}
                  disabled={downloadingPaddle || downloadingManga || downloadingLocalSetup}
                  onClick={() => setOcrEngine("manga_ocr")}
                >
                  <div className="mode-title">
                    <span>MangaOCR</span>
                    <span className="badge badge-accent">Furigana JP</span>
                  </div>
                  <div className="mode-desc">{t.mangaOcrDesc}</div>
                </button>
              </div>

              <div className="btn-row" style={{ marginTop: 12, flexWrap: "wrap" }}>
                <button
                  type="button"
                  className="btn"
                  disabled={downloadingPaddle || downloadingLocalSetup || status.paddle_ocr_ready}
                  onClick={() => void handleDownloadPaddle()}
                >
                  <Download size={15} />
                  <span>
                    {status.paddle_ocr_ready
                      ? t.dlPaddleReady(status.paddle_ocr_pack)
                      : downloadingPaddle
                        ? t.dlPaddleBusy
                        : t.dlPaddleAction(status.paddle_ocr_pack)}
                  </span>
                </button>

                <button
                  type="button"
                  className="btn"
                  disabled={downloadingManga || downloadingLocalSetup || status.manga_ocr_ready}
                  onClick={() => void handleDownloadMangaOcr()}
                >
                  <Download size={15} />
                  <span>
                    {status.manga_ocr_ready
                      ? t.dlMangaReady
                      : downloadingManga
                        ? t.dlMangaBusy
                        : t.dlMangaAction}
                  </span>
                </button>

                <button
                  type="button"
                  className="btn"
                  disabled={downloadingModel || downloadingLocalSetup || status.offline_model_ready}
                  onClick={() => void handleDownloadOffline()}
                >
                  <Download size={15} />
                  <span>
                    {status.offline_model_ready
                      ? t.dlOfflineReady
                      : downloadingModel
                        ? t.dlOfflineBusy
                        : t.dlOfflineAction}
                  </span>
                </button>
              </div>

              <div style={{ marginTop: 18, paddingTop: 16, borderTop: "1px solid var(--border)" }}>
                <h3 style={{ margin: "0 0 6px" }}>{t.localSetupTitle}</h3>
                <p className="hero-desc" style={{ margin: "0 0 12px" }}>
                  {t.localSetupDesc}
                </p>
                <button
                  type="button"
                  className="btn btn-primary"
                  disabled={downloadingLocalSetup || downloadingPaddle || downloadingManga}
                  onClick={() => void handleLocalEnglishToTurkishSetup()}
                >
                  <Download size={15} />
                  <span>{downloadingLocalSetup ? t.localSetupBusy : t.localSetupAction}</span>
                </button>
              </div>
            </section>

            {/* Supported Languages Grid */}
            <section className="card">
              <div className="card-title">
                <span>{t.supportedLangsTitle(filteredLanguages.length)}</span>
                <input
                  type="search"
                  className="text-input"
                  style={{ maxWidth: 260 }}
                  placeholder={t.searchLangPlaceholder}
                  value={langQuery}
                  onChange={(e) => setLangQuery(e.target.value)}
                />
              </div>

              <div className="lang-cards">
                {filteredLanguages.map((lang) => {
                  const isTarget = config.target_lang === lang.code;
                  const isSource = config.source_lang === lang.code;
                  return (
                    <div key={lang.code} className="lang-tile">
                      <div className="lang-tile-top">
                        <div>
                          <div className="lang-native">{lang.native_name}</div>
                          <div className="lang-tr">
                            {uiLang === "en" ? lang.name_en : lang.name_tr} • {lang.code}
                          </div>
                        </div>
                        <span
                          className={`badge ${lang.ocr_installed ? "badge-success" : ""}`}
                        >
                          {lang.ocr_installed ? t.winrtInstalled : t.winrtMissing}
                        </span>
                      </div>

                      <div className="lang-actions">
                        {lang.selectable_as_target && (
                          <button
                            type="button"
                            className={`chip-btn ${isTarget ? "active" : ""}`}
                            onClick={() =>
                              void persistConfig({ ...config, target_lang: lang.code })
                            }
                          >
                            {isTarget ? `✓ ${t.activeTarget}` : t.setAsTarget}
                          </button>
                        )}
                        <button
                          type="button"
                          className={`chip-btn ${isSource ? "active" : ""}`}
                          onClick={() =>
                            void persistConfig({ ...config, source_lang: lang.code })
                          }
                        >
                          {isSource ? `✓ ${t.activeSource}` : t.setAsSource}
                        </button>
                      </div>

                      {!lang.ocr_installed && (
                        <button
                          type="button"
                          className="btn"
                          style={{ padding: "6px 10px", fontSize: 12 }}
                          onClick={() =>
                            void handleCopyOcrCmd(lang.code, lang.ocr_capability)
                          }
                        >
                          {copiedCode === lang.code ? (
                            <>
                              <Check size={13} />
                              <span>{t.copyCmdCopied}</span>
                            </>
                          ) : (
                            <>
                              <Copy size={13} />
                              <span>{t.copyCmd}</span>
                            </>
                          )}
                        </button>
                      )}
                    </div>
                  );
                })}
              </div>
            </section>
          </div>
        )}

        {/* TAB 4: SETTINGS & HOTKEYS */}
        {tab === "settings" && config && (
          <div className="stack">
            <header className="page-header">
              <div>
                <h1>{t.settingsTitle}</h1>
                <p>{t.settingsSub}</p>
              </div>
            </header>

            {/* Interface Language & Windows Startup Card */}
            <section className="card">
              <h2 className="card-title">
                <span>{t.interfaceLangTitle}</span>
                <span className="badge badge-accent">
                  {uiLang === "tr" ? "Türkçe (TR)" : "English (EN)"}
                </span>
              </h2>
              <p className="hero-desc" style={{ marginBottom: 12 }}>
                {t.interfaceLangDesc}
              </p>
              <div className="mode-grid-2">
                <button
                  type="button"
                  className={`mode-option ${uiLang === "tr" ? "selected" : ""}`}
                  onClick={() => handleSetUiLang("tr")}
                >
                  <div className="mode-title">
                    <span>Türkçe</span>
                    <span className="badge">TR</span>
                  </div>
                  <div className="mode-desc">
                    Türkçe arayüz, sistem tepsisi ve overlay durum bildirimleri.
                  </div>
                </button>
                <button
                  type="button"
                  className={`mode-option ${uiLang === "en" ? "selected" : ""}`}
                  onClick={() => handleSetUiLang("en")}
                >
                  <div className="mode-title">
                    <span>English</span>
                    <span className="badge">EN</span>
                  </div>
                  <div className="mode-desc">
                    English Control Center UI, system tray, and overlay status badges.
                  </div>
                </button>
              </div>

              <div className="toggle-row" style={{ marginTop: 14, paddingBottom: 0 }}>
                <div>
                  <div className="toggle-title">{t.autostartTitle}</div>
                  <div className="toggle-desc">{t.autostartDesc}</div>
                </div>
                <button
                  type="button"
                  role="switch"
                  disabled={togglingAutostart}
                  aria-checked={status.autostart_enabled}
                  aria-label={t.autostartTitle}
                  className={`switch ${status.autostart_enabled ? "on" : ""}`}
                  onClick={() => void handleToggleAutostart()}
                />
              </div>
            </section>

            {/* Translation Engine Profile */}
            <section className="card">
              <h2 className="card-title">
                <span>{t.translatorProfileTitle}</span>
              </h2>
              <div className="mode-grid">
                <button
                  type="button"
                  className={`mode-option ${
                    config.translator_mode === "ultra_lite" ? "selected" : ""
                  }`}
                  onClick={() => setTranslatorMode("ultra_lite")}
                >
                  <div className="mode-title">
                    <span>Ultra-Lite</span>
                    <span className="badge badge-success">~16 MB</span>
                  </div>
                  <div className="mode-desc">{t.ultraLiteDesc}</div>
                </button>

                <button
                  type="button"
                  className={`mode-option ${
                    config.translator_mode === "byok" ? "selected" : ""
                  }`}
                  onClick={() => setTranslatorMode("byok")}
                >
                  <div className="mode-title">
                    <span>{t.badgeByok}</span>
                    <span className="badge badge-accent">Manga / RPG</span>
                  </div>
                  <div className="mode-desc">{t.byokDesc}</div>
                </button>

                <button
                  type="button"
                  className={`mode-option ${
                    config.translator_mode === "offline" ? "selected" : ""
                  }`}
                  onClick={() => setTranslatorMode("offline")}
                >
                  <div className="mode-title">
                    <span>{t.badgeOffline}</span>
                    <span className="badge">EN → TR</span>
                  </div>
                  <div className="mode-desc">{t.offlineDesc}</div>
                </button>
              </div>
            </section>

            {/* BYOK Context-Aware Settings Card */}
            {config.translator_mode === "byok" && (
              <section className="card">
                <h2 className="card-title">
                  <span>{t.byokTitle}</span>
                  <span
                    className={`badge ${
                      status.byok_key_status.has_key || !status.byok_key_status.key_required
                        ? "badge-success"
                        : "badge-warning"
                    }`}
                  >
                    {!status.byok_key_status.key_required
                      ? t.byokOllamaBadge
                      : status.byok_key_status.has_key
                        ? t.byokKeySavedBadge(status.byok_key_status.masked_hint ?? "••••")
                        : t.byokKeyRequiredBadge}
                  </span>
                </h2>

                <div className="settings-grid">
                  <div>
                    <label className="field-label" htmlFor="byok-provider">
                      {t.byokProviderLabel}
                    </label>
                    <select
                      id="byok-provider"
                      className="select-input"
                      value={config.byok_provider}
                      onChange={(e) => handleProviderChange(e.target.value as ByokProvider)}
                    >
                      <option value="deepl_free">DeepL Free API</option>
                      <option value="deepl_pro">DeepL Pro API</option>
                      <option value="gemini">Google Gemini API</option>
                      <option value="open_ai_compatible">
                        OpenAI / OpenRouter / Groq
                      </option>
                      <option value="ollama">{t.byokOllamaOption}</option>
                    </select>
                  </div>

                  <div>
                    <label className="field-label" htmlFor="byok-model">
                      {t.byokModelLabel}
                    </label>
                    <input
                      id="byok-model"
                      className="text-input"
                      disabled={
                        config.byok_provider === "deepl_free" ||
                        config.byok_provider === "deepl_pro"
                      }
                      value={config.byok_model}
                      onChange={(e) =>
                        void persistConfig({ ...config, byok_model: e.target.value })
                      }
                      placeholder="gemini-2.5-flash-lite / gpt-4o-mini / qwen2.5:3b"
                    />
                  </div>

                  {config.byok_provider === "ollama" && (
                    <div style={{ gridColumn: "1 / -1" }}>
                      <span className="field-label">{t.ollamaPresetsLabel}</span>
                      <div className="chip-row">
                        {OLLAMA_PRESETS.map((model) => (
                          <button
                            key={model}
                            type="button"
                            className={`chip-btn ${config.byok_model === model ? "active" : ""}`}
                            onClick={() =>
                              void persistConfig({
                                ...config,
                                byok_provider: "ollama",
                                byok_model: model,
                                byok_endpoint: "http://localhost:11434/v1/chat/completions",
                              })
                            }
                          >
                            {model}
                          </button>
                        ))}
                      </div>
                    </div>
                  )}

                  {(config.byok_provider === "open_ai_compatible" ||
                    config.byok_provider === "ollama") && (
                    <div style={{ gridColumn: "1 / -1" }}>
                      <label className="field-label" htmlFor="byok-endpoint">
                        API Endpoint URL
                      </label>
                      <input
                        id="byok-endpoint"
                        className="text-input"
                        value={config.byok_endpoint}
                        onChange={(e) =>
                          void persistConfig({ ...config, byok_endpoint: e.target.value })
                        }
                        placeholder="http://localhost:11434/v1/chat/completions"
                      />
                    </div>
                  )}

                  {config.byok_provider !== "ollama" && (
                    <div style={{ gridColumn: "1 / -1" }}>
                      <label className="field-label" htmlFor="byok-key">
                        {t.byokKeyLabel}
                      </label>
                      <div className="btn-row">
                        <input
                          id="byok-key"
                          type="password"
                          className="text-input"
                          value={apiKeyDraft}
                          onChange={(e) => setApiKeyDraft(e.target.value)}
                          placeholder={
                            status.byok_key_status.has_key
                              ? t.byokKeyExistingPlaceholder(
                                  status.byok_key_status.masked_hint ?? "••••",
                                )
                              : t.byokKeyPlaceholder
                          }
                        />
                        <button
                          type="button"
                          className="btn btn-primary"
                          disabled={savingKey || !apiKeyDraft.trim()}
                          onClick={() => void handleSaveByokKey()}
                        >
                          <KeyRound size={14} />
                          <span>{savingKey ? t.btnSaving : t.btnSave}</span>
                        </button>
                      </div>
                      {keySavedNotice && (
                        <div className="hero-desc" style={{ marginTop: 6, color: "var(--success)" }}>
                          {keySavedNotice}
                        </div>
                      )}
                    </div>
                  )}

                  <div className="slider-row" style={{ gridColumn: "1 / -1" }}>
                    <div className="slider-header">
                      <span>{t.byokContextLabel}</span>
                      <strong>
                        {config.byok_context_window === 0
                          ? t.offLabel
                          : t.byokContextLines(config.byok_context_window)}
                      </strong>
                    </div>
                    <input
                      type="range"
                      min={0}
                      max={12}
                      step={1}
                      value={config.byok_context_window}
                      onChange={(e) =>
                        void persistConfig({
                          ...config,
                          byok_context_window: Number(e.target.value),
                        })
                      }
                    />
                  </div>
                </div>
              </section>
            )}

            {/* FPS Target Card */}
            <section className="card">
              <h2 className="card-title">
                <span>{t.fpsTitle}</span>
                <span className="badge badge-accent">{config.target_fps} FPS</span>
              </h2>
              <div className="mode-grid">
                {[
                  { fps: 60, title: "60 FPS", tag: t.fps60Tag, desc: t.fps60Desc },
                  { fps: 120, title: "120 FPS", tag: t.fps120Tag, desc: t.fps120Desc },
                  { fps: 144, title: "144 FPS", tag: t.fps144Tag, desc: t.fps144Desc },
                ].map((opt) => (
                  <button
                    key={opt.fps}
                    type="button"
                    className={`mode-option ${
                      config.target_fps === opt.fps ? "selected" : ""
                    }`}
                    onClick={() => void persistConfig({ ...config, target_fps: opt.fps })}
                  >
                    <div className="mode-title">
                      <span>{opt.title}</span>
                      <span className="badge">{opt.tag}</span>
                    </div>
                    <div className="mode-desc">{opt.desc}</div>
                  </button>
                ))}
              </div>
            </section>

            {/* Appearance & Low-End PC Tuning */}
            <section className="card">
              <h2 className="card-title">
                <span>{t.tuningTitle}</span>
              </h2>
              <div className="settings-grid">
                <div className="slider-row">
                  <div className="slider-header">
                    <span>{t.maskOpacity}</span>
                    <strong>{Math.round(config.mask_opacity * 100)}%</strong>
                  </div>
                  <input
                    type="range"
                    min={0.4}
                    max={1.0}
                    step={0.01}
                    value={config.mask_opacity}
                    onChange={(e) =>
                      void persistConfig({
                        ...config,
                        mask_opacity: Number(e.target.value),
                      })
                    }
                  />
                </div>

                <div className="slider-row">
                  <div className="slider-header">
                    <span>{t.settleDelay}</span>
                    <strong>{config.settle_delay_ms} ms</strong>
                  </div>
                  <input
                    type="range"
                    min={40}
                    max={300}
                    step={10}
                    value={config.settle_delay_ms}
                    onChange={(e) =>
                      void persistConfig({
                        ...config,
                        settle_delay_ms: Number(e.target.value),
                      })
                    }
                  />
                </div>

                <div className="slider-row">
                  <div className="slider-header">
                    <span>{t.minFontSize}</span>
                    <strong>{config.min_font_size.toFixed(1)} px</strong>
                  </div>
                  <input
                    type="range"
                    min={8}
                    max={18}
                    step={0.5}
                    value={config.min_font_size}
                    onChange={(e) =>
                      void persistConfig({
                        ...config,
                        min_font_size: Number(e.target.value),
                      })
                    }
                  />
                </div>

                <div className="slider-row">
                  <div className="slider-header">
                    <span>{t.idleUnload}</span>
                    <strong>
                      {config.idle_unload_secs === 0
                        ? t.offLabel
                        : `${config.idle_unload_secs} s`}
                    </strong>
                  </div>
                  <input
                    type="range"
                    min={0}
                    max={120}
                    step={5}
                    value={config.idle_unload_secs}
                    onChange={(e) =>
                      void persistConfig({
                        ...config,
                        idle_unload_secs: Number(e.target.value),
                      })
                    }
                  />
                </div>
              </div>

              <div style={{ marginTop: 14 }}>
                <div className="toggle-row">
                  <div>
                    <div className="toggle-title">{t.ecoQosTitle}</div>
                    <div className="toggle-desc">{t.ecoQosDesc}</div>
                  </div>
                  <button
                    type="button"
                    role="switch"
                    aria-checked={config.low_impact_scheduling}
                    aria-label={t.ecoQosTitle}
                    className={`switch ${config.low_impact_scheduling ? "on" : ""}`}
                    onClick={() =>
                      void persistConfig({
                        ...config,
                        low_impact_scheduling: !config.low_impact_scheduling,
                      })
                    }
                  />
                </div>

                <div className="toggle-row" style={{ paddingBottom: 0 }}>
                  <div>
                    <div className="toggle-title">{t.gpuFlowTitle}</div>
                    <div className="toggle-desc">{t.gpuFlowDesc}</div>
                  </div>
                  <button
                    type="button"
                    role="switch"
                    aria-checked={config.enable_gpu_optical_flow}
                    aria-label={t.gpuFlowTitle}
                    className={`switch ${config.enable_gpu_optical_flow ? "on" : ""}`}
                    onClick={() =>
                      void persistConfig({
                        ...config,
                        enable_gpu_optical_flow: !config.enable_gpu_optical_flow,
                      })
                    }
                  />
                </div>
              </div>
            </section>

            {/* Interactive Customizable Hotkey Recorder Card */}
            <section className="card">
              <h2 className="card-title">
                <span style={{ display: "inline-flex", alignItems: "center", gap: 8 }}>
                  <Keyboard size={16} />
                  <span>{t.hotkeysTitle}</span>
                </span>
                <button
                  type="button"
                  className="btn"
                  style={{ padding: "5px 10px", fontSize: 12 }}
                  onClick={() => {
                    setRecordingHotkey(null);
                    void persistConfig({ ...config, hotkeys: { ...DEFAULT_HOTKEYS } });
                  }}
                >
                  <RotateCcw size={13} />
                  <span>{t.hotkeyResetBtn}</span>
                </button>
              </h2>
              <p className="hero-desc" style={{ marginBottom: 12 }}>
                {t.hotkeyRecordHint}
              </p>
              <div className="kbd-grid">
                {hotkeyRows.map(({ field, label }) => {
                  const isRec = recordingHotkey === field;
                  return (
                    <div key={field} className="kbd-item">
                      <span>{label}</span>
                      <button
                        type="button"
                        className={`kbd-btn ${isRec ? "recording" : ""}`}
                        onClick={() => setRecordingHotkey(isRec ? null : field)}
                      >
                        {isRec ? t.hotkeyListening : activeHotkeys[field]}
                      </button>
                    </div>
                  );
                })}
              </div>
            </section>
          </div>
        )}
      </main>
    </div>
  );
}
