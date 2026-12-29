import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  AlertTriangle,
  ArrowLeftRight,
  BookOpen,
  Check,
  Copy,
  Cpu,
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
  Trash2,
} from "lucide-react";
import { getCurrentWindow } from "@tauri-apps/api/window";
import { LanguagePicker } from "./components/LanguagePicker";
import { QUICK_TARGET_CODES, type UiLang } from "./i18n";
import { isTauriRuntime, veloxApi } from "./lib/ipc";
import type {
  AppConfig,
  AudioDeviceInfo,
  AudioTargetWindow,
  ByokProvider,
  DownloadProgressEvent,
  EngineStatus,
  HardwareProfile,
  HotkeyConfig,
  LanguageCatalog,
  MonitorDescriptor,
  OcrEngineMode,
  OfflinePairInfo,
  PreviewTranslation,
  TranslatorMode,
} from "./types/ipc";

type NavTab = "overview" | "media" | "languages" | "settings";
type ThemeMode = "light" | "dark";
type HotkeyField = keyof HotkeyConfig;
type ReadingProfile = "web" | "manga" | "subtitle" | "audio";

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
  active_engine: "Beklemede",
  offline_model_ready: false,
  offline_pair_supported: true,
  session_online_fallback: false,
  offline_route_kind: "direct",
  offline_route_label: "Firefox INT8 (en → tr)",
  offline_missing_pairs: [],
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

function readingProfileFor(config: AppConfig): ReadingProfile {
  if (config.audio_caption_mode) return "audio";
  if (config.subtitle_mode) return "subtitle";
  if (config.manga_mode) return "manga";
  return "web";
}

function ReadingModeSelector({
  value,
  isEn,
  onChange,
}: {
  value: ReadingProfile;
  isEn: boolean;
  onChange: (profile: ReadingProfile) => void;
}) {
  const profiles: { id: ReadingProfile; en: string; tr: string }[] = [
    { id: "web", en: "Web & Reading", tr: "Web & Okuma" },
    { id: "manga", en: "Manga / Comic", tr: "Manga & Çizgi Roman" },
    { id: "subtitle", en: "Subtitles", tr: "Altyazı" },
    { id: "audio", en: "Audio Captions", tr: "Sesli Altyazı" },
  ];
  return (
    <div className="quick-mode-pills" role="radiogroup" aria-label={isEn ? "Reading mode" : "Okuma modu"}>
      {profiles.map((profile) => (
        <button
          key={profile.id}
          type="button"
          role="radio"
          aria-checked={value === profile.id}
          className={`mode-pill ${value === profile.id ? "on" : ""}`}
          onClick={() => onChange(profile.id)}
        >
          <span>{isEn ? profile.en : profile.tr}</span>
        </button>
      ))}
    </div>
  );
}

function formatRecordedHotkey(e: KeyboardEvent): string | null {
  const key = e.key;
  if (key === "Control" || key === "Alt" || key === "Shift" || key === "Meta") return null;
  const mods: string[] = [];
  if (e.ctrlKey) mods.push("Ctrl");
  if (e.altKey) mods.push("Alt");
  if (e.shiftKey) mods.push("Shift");
  if (mods.length === 0) return "NEED_MOD";

  let normalized: string | null = null;
  if (/^[a-zA-Z0-9]$/.test(key)) normalized = key.toUpperCase();
  else if (/^F([1-9]|1[0-2])$/i.test(key)) normalized = key.toUpperCase();
  else if (key === "End" || key === "Delete" || key === "Backspace" || key === "Pause") normalized = key;
  return normalized ? [...mods, normalized].join("+") : null;
}

export default function App() {
  const [tab, setTab] = useState<NavTab>("overview");
  const [theme, setTheme] = useState<ThemeMode>(() =>
    window.localStorage.getItem("velox-theme") === "dark" ? "dark" : "light",
  );
  const [localUiLang, setLocalUiLang] = useState<UiLang>(() =>
    window.localStorage.getItem("velox-ui-lang") === "en" ? "en" : "tr",
  );

  const [config, setConfig] = useState<AppConfig | null>(null);
  const configSaveQueue = useRef<Promise<void>>(Promise.resolve());
  const configSaveRevision = useRef(0);
  const configDebounceTimer = useRef<number | null>(null);
  const lastCommittedConfig = useRef<AppConfig | null>(null);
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
  const [installingLang, setInstallingLang] = useState<string | null>(null);
  const [downloadingModel, setDownloadingModel] = useState(false);
  const [choosingOnlineFallback, setChoosingOnlineFallback] = useState(false);
  const [downloadingPairId, setDownloadingPairId] = useState<string | null>(null);
  const [deletingPairId, setDeletingPairId] = useState<string | null>(null);
  const [offlinePairs, setOfflinePairs] = useState<OfflinePairInfo[]>([]);
  const [packFilter, setPackFilter] = useState<
    "all" | "installed" | "firefox" | "opus" | "from_en" | "to_en"
  >("all");
  const [packSearch, setPackSearch] = useState("");
  const [packProgress, setPackProgress] = useState<DownloadProgressEvent | null>(null);
  const [downloadingLocalSetup, setDownloadingLocalSetup] = useState(false);
  const [downloadingOcr, setDownloadingOcr] = useState(false);
  const [downloadingWhisper, setDownloadingWhisper] = useState(false);
  const [deletingWhisper, setDeletingWhisper] = useState(false);
  const [audioDevices, setAudioDevices] = useState<AudioDeviceInfo[]>([]);
  const [audioWindows, setAudioWindows] = useState<AudioTargetWindow[]>([]);
  const [refreshingWindows, setRefreshingWindows] = useState(false);
  const [selectingRegion, setSelectingRegion] = useState(false);
  const [togglingAutostart, setTogglingAutostart] = useState(false);
  const [recordingHotkey, setRecordingHotkey] = useState<HotkeyField | null>(null);

  const [apiKeyDraft, setApiKeyDraft] = useState("");
  const [savingKey, setSavingKey] = useState(false);
  const [keySavedNotice, setKeySavedNotice] = useState<string | null>(null);
  const [glossarySource, setGlossarySource] = useState("");
  const [glossaryTarget, setGlossaryTarget] = useState("");
  const [hardware, setHardware] = useState<HardwareProfile | null>(null);
  const [tuningHardware, setTuningHardware] = useState(false);
  const [autoTuneNotice, setAutoTuneNotice] = useState<string | null>(null);

  const inDesktop = isTauriRuntime();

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
      veloxApi.getHardwareProfile(),
      veloxApi.listOfflinePairs(),
      veloxApi.getAudioDevices(),
      veloxApi.getAudioWindows(),
    ])
      .then(([cfg, st, langs, mons, hw, pairs, audioDevs, audioWins]) => {
        if (!active) return;
        lastCommittedConfig.current = cfg;
        setConfig(cfg);
        setLocalUiLang(cfg.ui_lang === "en" ? "en" : "tr");
        setStatus(st);
        setCatalog(langs);
        setMonitors(mons);
        setHardware(hw);
        setOfflinePairs(pairs);
        setAudioDevices(audioDevs);
        setAudioWindows(audioWins);
      })
      .catch((err: unknown) => {
        if (!active) return;
        setErrorMsg(err instanceof Error ? err.message : String(err));
      });
    let unlisten: (() => void) | null = null;
    void veloxApi
      .onOfflinePackProgress((ev) => {
        if (active) setPackProgress(ev);
      })
      .then((fn) => {
        unlisten = fn;
      });
    return () => {
      active = false;
      if (unlisten) unlisten();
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
        .catch((err: unknown) => {
          console.warn("Status poll warning:", err);
        });
    }, 1200);
    return () => {
      mounted = false;
      window.clearInterval(timer);
    };
  }, []);

  const persistConfig = useCallback(async (next: AppConfig) => {
    if (configDebounceTimer.current !== null) {
      window.clearTimeout(configDebounceTimer.current);
      configDebounceTimer.current = null;
    }
    const revision = ++configSaveRevision.current;
    setErrorMsg(null);
    setConfig(next);
    const save = configSaveQueue.current.then(async () => {
      const saved = await veloxApi.saveConfig(next);
      lastCommittedConfig.current = saved;
      if (revision === configSaveRevision.current) setConfig(saved);
      const st = await veloxApi.getStatus();
      if (revision === configSaveRevision.current) setStatus(st);
    });
    configSaveQueue.current = save.catch((err: unknown) => {
      if (revision === configSaveRevision.current) {
        if (lastCommittedConfig.current) setConfig(lastCommittedConfig.current);
        setErrorMsg(err instanceof Error ? err.message : String(err));
      }
    });
    await configSaveQueue.current;
  }, []);

  const persistConfigDebounced = useCallback(
    (next: AppConfig, delayMs = 320) => {
      setErrorMsg(null);
      setConfig(next);
      if (configDebounceTimer.current !== null) {
        window.clearTimeout(configDebounceTimer.current);
      }
      configDebounceTimer.current = window.setTimeout(() => {
        configDebounceTimer.current = null;
        void persistConfig(next);
      }, delayMs);
    },
    [persistConfig],
  );

  useEffect(() => {
    return () => {
      if (configDebounceTimer.current !== null) {
        window.clearTimeout(configDebounceTimer.current);
      }
    };
  }, []);

  const uiLang: UiLang = config ? (config.ui_lang === "en" ? "en" : "tr") : localUiLang;
  const isEn = uiLang === "en";
  const readingProfile = config ? readingProfileFor(config) : "web";

  const selectReadingProfile = useCallback(
    async (profile: ReadingProfile) => {
      if (!config) return;
      const shared = { ...config, manga_mode: false, subtitle_mode: false, audio_caption_mode: false };
      switch (profile) {
        case "web":
          void persistConfig({
            ...shared,
            ocr_engine: status.paddle_ocr_ready ? "hybrid" : "win_rt",
          });
          break;
        case "manga": {
          const targetEngine: OcrEngineMode =
            config.ocr_engine === "manga_ocr"
              ? "manga_ocr"
              : status.paddle_ocr_ready
                ? "paddle_onnx"
                : "paddle_onnx";
          if (targetEngine === "paddle_onnx" && !status.paddle_ocr_ready) {
            setDownloadingOcr(true);
            try {
              await veloxApi.downloadPaddleOcr();
            } catch (err: unknown) {
              setErrorMsg(err instanceof Error ? err.message : String(err));
              setDownloadingOcr(false);
              // Fall back cleanly to WinRT Manga Mode instead of selecting an uninstalled pack.
              void persistConfig({ ...shared, manga_mode: true, ocr_engine: "win_rt" });
              return;
            }
            setDownloadingOcr(false);
          }
          void persistConfig({
            ...shared,
            manga_mode: true,
            ocr_engine: targetEngine,
          });
          break;
        }
        case "subtitle":
          void persistConfig({ ...shared, subtitle_mode: true, ocr_engine: "win_rt" });
          break;
        case "audio":
          void persistConfig({ ...shared, audio_caption_mode: true, ocr_engine: "win_rt" });
          break;
      }
    },
    [config, persistConfig, status.paddle_ocr_ready],
  );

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
        setErrorMsg(isEn ? "Use Ctrl, Alt, or Shift with a key." : "Ctrl, Alt veya Shift ile bir tuş seçin.");
        return;
      }
      setRecordingHotkey(null);
      void persistConfig({
        ...config,
        hotkeys: { ...config.hotkeys, [recordingHotkey]: combo },
      });
    };
    window.addEventListener("keydown", onKeyDown, true);
    return () => window.removeEventListener("keydown", onKeyDown, true);
  }, [config, isEn, persistConfig, recordingHotkey]);

  const handleStartStop = useCallback(async () => {
    setBusyAction(true);
    setErrorMsg(null);
    try {
      const next = status.running ? await veloxApi.stopOverlay() : await veloxApi.startOverlay();
      setStatus(next);
    } catch (err: unknown) {
      setErrorMsg(err instanceof Error ? err.message : String(err));
    } finally {
      setBusyAction(false);
    }
  }, [status.running]);

  const handlePreviewTranslate = useCallback(async () => {
    if (!previewInput.trim() || !config) return;
    setPreviewBusy(true);
    setErrorMsg(null);
    try {
      const res = await veloxApi.translatePreview(previewInput, config.source_lang, config.target_lang);
      setPreviewResult(res);
    } catch (err: unknown) {
      setErrorMsg(err instanceof Error ? err.message : String(err));
    } finally {
      setPreviewBusy(false);
    }
  }, [config, previewInput]);

  const handleSelectRegion = useCallback(async () => {
    setSelectingRegion(true);
    setErrorMsg(null);
    try {
      const region = await veloxApi.selectCaptureRegion();
      if (region) {
        const [cfg, st] = await Promise.all([veloxApi.getConfig(), veloxApi.getStatus()]);
        setConfig(cfg);
        setStatus(st);
      }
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
    if (!config || !apiKeyDraft.trim()) return;
    setSavingKey(true);
    setErrorMsg(null);
    try {
      await veloxApi.saveByokKey(config.byok_provider, apiKeyDraft.trim());
      setApiKeyDraft("");
      setStatus(await veloxApi.getStatus());
      setKeySavedNotice(isEn ? "API key saved securely." : "API anahtarı güvenle kaydedildi.");
      window.setTimeout(() => setKeySavedNotice(null), 2500);
    } catch (err: unknown) {
      setErrorMsg(err instanceof Error ? err.message : String(err));
    } finally {
      setSavingKey(false);
    }
  }, [apiKeyDraft, config, isEn]);

  const handleCopyOcrCmd = useCallback(async (code: string, capability: string) => {
    const cmd = `Add-WindowsCapability -Online -Name ${capability}`;
    try {
      await navigator.clipboard.writeText(cmd);
      setCopiedCode(code);
      window.setTimeout(() => setCopiedCode((curr) => (curr === code ? null : curr)), 2000);
    } catch (err: unknown) {
      setErrorMsg(err instanceof Error ? err.message : String(err));
    }
  }, []);

  const handleInstallLanguagePack = useCallback(async (code: string) => {
    setInstallingLang(code);
    setErrorMsg(null);
    try {
      await veloxApi.installLanguagePack(code);
      const [langs, st] = await Promise.all([veloxApi.getLanguages(), veloxApi.getStatus()]);
      setCatalog(langs);
      setStatus(st);
    } catch (err: unknown) {
      setErrorMsg(err instanceof Error ? err.message : String(err));
    } finally {
      setInstallingLang(null);
    }
  }, []);

  const handleOcrEngineSelect = useCallback(
    async (engine: OcrEngineMode) => {
      if (!config) return;
      if ((engine === "paddle_onnx" || engine === "hybrid") && !status.paddle_ocr_ready) {
        setDownloadingOcr(true);
        try {
          await veloxApi.downloadPaddleOcr();
        } catch (err: unknown) {
          setErrorMsg(err instanceof Error ? err.message : String(err));
          setDownloadingOcr(false);
          return;
        }
        setDownloadingOcr(false);
      } else if (engine === "manga_ocr" && !status.manga_ocr_ready) {
        setDownloadingOcr(true);
        try {
          await veloxApi.downloadMangaOcr();
        } catch (err: unknown) {
          setErrorMsg(err instanceof Error ? err.message : String(err));
          setDownloadingOcr(false);
          return;
        }
        setDownloadingOcr(false);
      }
      void persistConfig({
        ...config,
        ocr_engine: engine,
        manga_mode: engine === "manga_ocr" ? true : config.manga_mode,
        subtitle_mode: false,
        audio_caption_mode: false,
      });
    },
    [config, persistConfig, status.manga_ocr_ready, status.paddle_ocr_ready],
  );

  const handleSetupLocalEnTr = useCallback(async () => {
    setDownloadingLocalSetup(true);
    setErrorMsg(null);
    try {
      const nextStatus = await veloxApi.setupLocalEnglishToTurkish();
      const [cfg, pairs] = await Promise.all([veloxApi.getConfig(), veloxApi.listOfflinePairs()]);
      setConfig(cfg);
      setOfflinePairs(pairs);
      setStatus(nextStatus);
    } catch (err: unknown) {
      setErrorMsg(err instanceof Error ? err.message : String(err));
    } finally {
      setDownloadingLocalSetup(false);
    }
  }, []);

  const handleDownloadOfflinePair = useCallback(async (pairId: string) => {
    setDownloadingPairId(pairId);
    setPackProgress(null);
    setErrorMsg(null);
    try {
      await veloxApi.downloadOfflinePair(pairId);
      const [pairs, st] = await Promise.all([veloxApi.listOfflinePairs(), veloxApi.getStatus()]);
      setOfflinePairs(pairs);
      setStatus(st);
    } catch (err: unknown) {
      setErrorMsg(err instanceof Error ? err.message : String(err));
    } finally {
      setDownloadingPairId(null);
      setPackProgress(null);
    }
  }, []);

  const handleDownloadOfflineRoute = useCallback(async () => {
    setDownloadingModel(true);
    setPackProgress(null);
    setErrorMsg(null);
    try {
      await veloxApi.downloadOfflineModel();
      const [pairs, st] = await Promise.all([veloxApi.listOfflinePairs(), veloxApi.getStatus()]);
      setOfflinePairs(pairs);
      setStatus(st);
    } catch (err: unknown) {
      setErrorMsg(err instanceof Error ? err.message : String(err));
    } finally {
      setDownloadingModel(false);
      setPackProgress(null);
    }
  }, []);

  const handleUseOnlineFallbackForSession = useCallback(async () => {
    setChoosingOnlineFallback(true);
    setErrorMsg(null);
    try {
      setStatus(await veloxApi.useOnlineFallbackForSession());
    } catch (err: unknown) {
      setErrorMsg(err instanceof Error ? err.message : String(err));
    } finally {
      setChoosingOnlineFallback(false);
    }
  }, []);

  const handleSwitchToUltraLite = useCallback(() => {
    if (config) void persistConfig({ ...config, translator_mode: "ultra_lite" });
  }, [config, persistConfig]);

  const handleSwitchToOllama = useCallback(() => {
    if (!config) return;
    void persistConfig({
      ...config,
      translator_mode: "byok",
      byok_provider: "ollama",
      byok_model: BYOK_DEFAULTS.ollama.model,
      byok_endpoint: BYOK_DEFAULTS.ollama.endpoint,
    });
  }, [config, persistConfig]);

  const handleDeleteOfflinePair = useCallback(async (pairId: string) => {
    setDeletingPairId(pairId);
    setErrorMsg(null);
    try {
      await veloxApi.deleteOfflinePair(pairId);
      const [pairs, st] = await Promise.all([veloxApi.listOfflinePairs(), veloxApi.getStatus()]);
      setOfflinePairs(pairs);
      setStatus(st);
    } catch (err: unknown) {
      setErrorMsg(err instanceof Error ? err.message : String(err));
    } finally {
      setDeletingPairId(null);
    }
  }, []);

  const handleDownloadWhisper = useCallback(async () => {
    setDownloadingWhisper(true);
    setErrorMsg(null);
    setPackProgress(null);
    try {
      await veloxApi.downloadWhisperModel();
      setStatus(await veloxApi.getStatus());
    } catch (err: unknown) {
      setErrorMsg(err instanceof Error ? err.message : String(err));
    } finally {
      setDownloadingWhisper(false);
      setPackProgress(null);
    }
  }, []);

  const handleDeleteWhisper = useCallback(async () => {
    setDeletingWhisper(true);
    setErrorMsg(null);
    try {
      await veloxApi.deleteWhisperModel();
      setStatus(await veloxApi.getStatus());
    } catch (err: unknown) {
      setErrorMsg(err instanceof Error ? err.message : String(err));
    } finally {
      setDeletingWhisper(false);
    }
  }, []);

  const handleRefreshAudioWindows = useCallback(async () => {
    setRefreshingWindows(true);
    try {
      const [wins, devs] = await Promise.all([
        veloxApi.getAudioWindows(),
        veloxApi.getAudioDevices(),
      ]);
      setAudioWindows(wins);
      setAudioDevices(devs);
    } catch (err: unknown) {
      setErrorMsg(err instanceof Error ? err.message : String(err));
    } finally {
      setRefreshingWindows(false);
    }
  }, []);

  const handleSelectAudioWindow = useCallback(
    (rawPid: string) => {
      if (!config) return;
      if (!rawPid) {
        void persistConfig({ ...config, audio_target_pid: null, audio_target_label: null });
        return;
      }
      const pid = Number(rawPid);
      const found = audioWindows.find((w) => w.pid === pid);
      const label = found ? `${found.process_name} — ${found.title.slice(0, 60)}` : null;
      void persistConfig({ ...config, audio_target_pid: pid, audio_target_label: label });
    },
    [audioWindows, config, persistConfig],
  );

  const handleAutoTuneHardware = useCallback(async () => {
    setTuningHardware(true);
    setErrorMsg(null);
    setAutoTuneNotice(null);
    try {
      const res = await veloxApi.autoTuneHardware();
      setConfig(res.config);
      setHardware(res.profile);
      setStatus(await veloxApi.getStatus());
      setAutoTuneNotice(
        isEn
          ? `Tuned for ${res.profile.monitor_refresh_hz} Hz • ${res.profile.gpu_name} • ${res.profile.recommended_nmt_threads} threads`
          : `${res.profile.monitor_refresh_hz} Hz • ${res.profile.gpu_name} • ${res.profile.recommended_nmt_threads} thread için optimize edildi ✓`,
      );
      window.setTimeout(() => setAutoTuneNotice(null), 5000);
    } catch (err: unknown) {
      setErrorMsg(err instanceof Error ? err.message : String(err));
    } finally {
      setTuningHardware(false);
    }
  }, [isEn]);

  const sourceLangs = useMemo(() => catalog?.languages ?? [], [catalog]);
  const targetLangs = useMemo(
    () => (catalog?.languages ?? []).filter((l) => l.selectable_as_target),
    [catalog],
  );
  const filteredLanguages = useMemo(() => {
    const all = catalog?.languages ?? [];
    const q = langQuery.trim().toLowerCase();
    if (!q) return all;
    return all.filter(
      (l) =>
        l.name_en.toLowerCase().includes(q) ||
        l.name_tr.toLowerCase().includes(q) ||
        l.native_name.toLowerCase().includes(q) ||
        l.code.toLowerCase().includes(q),
    );
  }, [catalog, langQuery]);

  const statusTone = !status.running
    ? "idle"
    : status.paused
      ? "paused"
      : !status.visible
        ? "hidden"
        : "live";

  const statusText = !status.running
    ? isEn
      ? "Ready"
      : "Hazır"
    : status.paused
      ? isEn
        ? "Paused"
        : "Duraklatıldı"
      : !status.visible
        ? isEn
          ? "Hidden"
          : "Gizli"
        : isEn
          ? "Live Translating"
          : "Canlı Çeviri Aktif";

  const visibleError = errorMsg ?? status.last_error;
  const offlineMissingMb = status.offline_missing_pairs.reduce(
    (sum, pairId) =>
      sum + (offlinePairs.find((pair) => pair.pair_id === pairId)?.approx_mb ?? 0),
    0,
  );
  const needsOfflineRouteChoice = Boolean(
    config?.translator_mode === "offline" &&
      !status.offline_model_ready &&
      !status.offline_pair_supported &&
      !status.session_online_fallback,
  );
  const needsOfflineDownloadChoice = Boolean(
    config?.translator_mode === "offline" &&
      !status.offline_model_ready &&
      status.offline_pair_supported &&
      !status.session_online_fallback &&
      !config.auto_download_model,
  );

  const missingWinRtOcr = useMemo(() => {
    if (!config || config.ocr_engine !== "win_rt" || config.audio_caption_mode || !catalog) {
      return null;
    }
    const desiredCode =
      config.source_lang === "auto"
        ? config.target_lang === "en"
          ? null
          : "en"
        : config.source_lang;
    if (!desiredCode) {
      return null;
    }
    const entry = catalog.languages.find(
      (l) => l.code.toLowerCase() === desiredCode.toLowerCase(),
    );
    if (!entry || entry.ocr_installed) {
      return null;
    }
    return entry;
  }, [catalog, config]);

  const hotkeyRows: Array<{ field: HotkeyField; label: string }> = [
    { field: "toggle", label: isEn ? "Show / Hide Overlay" : "Katmanı Göster / Gizle" },
    { field: "region", label: isEn ? "Select Capture Region" : "Ekran Bölgesi Seç" },
    { field: "subtitle", label: isEn ? "Subtitle Mode" : "Altyazı Modu" },
    { field: "audio", label: isEn ? "Audio Captions" : "Sesli Altyazı" },
    { field: "pause", label: isEn ? "Pause / Resume" : "Duraklat / Devam Et" },
    { field: "rescan", label: isEn ? "Force Rescan" : "Ekranı Yeniden Tara" },
    { field: "quit", label: isEn ? "Graceful Quit" : "Güvenli Çıkış" },
    { field: "hard_shutdown", label: isEn ? "Emergency Exit" : "Acil Kapatma" },
  ];

  return (
    <div className="app-shell">
      <aside className="sidebar">
        <div>
          <div className="brand">
            <div className="brand-mark">V</div>
            <div>
              <div className="brand-title">Velox Overlay</div>
              <div className="brand-sub">
                {inDesktop
                  ? isEn
                    ? "Control Center"
                    : "Kontrol Merkezi"
                  : isEn
                    ? "Web Preview"
                    : "Web Önizleme"}
              </div>
            </div>
          </div>

          <nav className="nav-list" aria-label="Main navigation">
            <button
              type="button"
              className={`nav-btn ${tab === "overview" ? "active" : ""}`}
              onClick={() => setTab("overview")}
            >
              <LayoutDashboard size={17} />
              <span>{isEn ? "Overview" : "Genel Bakış"}</span>
            </button>
            <button
              type="button"
              className={`nav-btn ${tab === "media" ? "active" : ""}`}
              onClick={() => setTab("media")}
            >
              <Film size={17} />
              <span>{isEn ? "Media, Games & Audio" : "Film, Oyun & Ses"}</span>
            </button>
            <button
              type="button"
              className={`nav-btn ${tab === "languages" ? "active" : ""}`}
              onClick={() => setTab("languages")}
            >
              <Languages size={17} />
              <span>{isEn ? "Languages & OCR" : "Diller & OCR"}</span>
            </button>
            <button
              type="button"
              className={`nav-btn ${tab === "settings" ? "active" : ""}`}
              onClick={() => setTab("settings")}
            >
              <SlidersHorizontal size={17} />
              <span>{isEn ? "Settings" : "Ayarlar"}</span>
            </button>
          </nav>
        </div>

        <div className="sidebar-footer">
          <div className="status-chip">
            <span className={`dot ${statusTone}`} />
            <span>{statusText}</span>
          </div>

          <div className="sidebar-prefs">
            <button
              type="button"
              className="btn-ghost-sm"
              onClick={() => setTheme((prev) => (prev === "dark" ? "light" : "dark"))}
            >
              {theme === "dark" ? <Sun size={15} /> : <Moon size={15} />}
              <span>{theme === "dark" ? (isEn ? "Light" : "Açık") : isEn ? "Dark" : "Koyu"}</span>
            </button>
            <button
              type="button"
              className="btn-ghost-sm"
              onClick={() => handleSetUiLang(uiLang === "tr" ? "en" : "tr")}
            >
              <span>{uiLang.toUpperCase()}</span>
            </button>
          </div>
          <div className="sidebar-version">v1.2.0 • Local-First</div>
        </div>
      </aside>

      <main className="main-pane">
        {visibleError && (
          <div className="alert-banner" role="alert">
            <span>{visibleError}</span>
            <button type="button" className="btn-ghost-sm" onClick={() => setErrorMsg(null)}>
              ✕
            </button>
          </div>
        )}

        {needsOfflineDownloadChoice && (
          <div className="warn-banner" role="alert">
            <div className="warn-banner-body">
              <AlertTriangle size={17} className="warn-banner-icon" />
              <div>
                <strong>
                  {isEn
                    ? `${config!.source_lang.toUpperCase()} → ${config!.target_lang.toUpperCase()} offline model is missing (${offlineMissingMb > 0 ? `~${offlineMissingMb.toFixed(0)} MB` : "size unavailable"}). Would you like me to download it?`
                    : `${config!.source_lang.toUpperCase()} → ${config!.target_lang.toUpperCase()} için çevrimdışı model yüklü değil (${offlineMissingMb > 0 ? `~${offlineMissingMb.toFixed(0)} MB` : "boyut bilinmiyor"}). İndirmemi ister misin?`}
                </strong>
                {packProgress && (
                  <div className="warn-banner-sub">
                    {packProgress.pair_id}: {packProgress.file_name} ({Math.round(packProgress.percent)}%)
                  </div>
                )}
              </div>
            </div>
            <div className="warn-banner-actions">
              <button
                type="button"
                className="btn-primary"
                disabled={downloadingModel || downloadingPairId !== null}
                onClick={() => void handleDownloadOfflineRoute()}
              >
                <Download size={14} />
                <span>
                  {downloadingModel
                    ? isEn
                      ? "Downloading..."
                      : "İndiriliyor..."
                    : isEn
                      ? "Download Model"
                      : "Modeli İndir"}
                </span>
              </button>
              <button
                type="button"
                className="btn-secondary"
                disabled={choosingOnlineFallback}
                onClick={() => void handleUseOnlineFallbackForSession()}
              >
                {choosingOnlineFallback
                  ? "..."
                  : isEn
                    ? "Continue Online"
                    : "Çevrimiçi Devam Et"}
              </button>
            </div>
          </div>
        )}

        {needsOfflineRouteChoice && (
          <div className="warn-banner" role="alert">
            <div className="warn-banner-body">
              <AlertTriangle size={17} className="warn-banner-icon" />
              <div>
                <strong>
                  {isEn
                    ? `No offline pack supports ${config!.source_lang.toUpperCase()} → ${config!.target_lang.toUpperCase()}. Choose a translation method.`
                    : `${config!.source_lang.toUpperCase()} → ${config!.target_lang.toUpperCase()} çifti için çevrimdışı model paketi yok. Bir yöntem seçin.`}
                </strong>
              </div>
            </div>
            <div className="warn-banner-actions">
              <button type="button" className="btn-secondary" onClick={handleSwitchToUltraLite}>
                {isEn ? "Use Ultra-Lite" : "Ultra-Lite Kullan"}
              </button>
              <button type="button" className="btn-secondary" onClick={handleSwitchToOllama}>
                {isEn ? "Use BYOK Ollama" : "BYOK Ollama Kullan"}
              </button>
            </div>
          </div>
        )}

        {config?.translator_mode === "offline" && status.session_online_fallback && (
          <div className="info-banner" role="status">
            <Info size={16} />
            <span>
              {isEn
                ? "Ultra-Lite online translation was chosen for this session. Your saved Local-First / Offline preference is unchanged."
                : "Bu oturum için Ultra-Lite çevrimiçi çeviri seçildi. Kayıtlı Yerel Öncelikli / Çevrimdışı tercihin değişmedi."}
            </span>
          </div>
        )}

        {missingWinRtOcr && (
          <div className="warn-banner" role="status">
            <div className="warn-banner-body">
              <AlertTriangle size={17} className="warn-banner-icon" />
              <div>
                <strong>
                  {isEn
                    ? `Missing Windows OCR pack: ${missingWinRtOcr.ocr_tag} (${missingWinRtOcr.name_en})`
                    : `Eksik Windows OCR paketi: ${missingWinRtOcr.ocr_tag} (${missingWinRtOcr.name_tr})`}
                </strong>
                <div className="warn-banner-sub">
                  {isEn
                    ? `Currently falling back to '${status.active_ocr_lang}' OCR, which can misread characters. Install ${missingWinRtOcr.ocr_tag} or switch to PaddleOCR for clean recognition.`
                    : `Şu an yedek olarak '${status.active_ocr_lang}' OCR kullanılıyor; bu yüzden İngilizce/manga harflerinde hata olabilir. ${missingWinRtOcr.ocr_tag} paketini kurun veya PaddleOCR'a geçin.`}
                </div>
              </div>
            </div>
            <div className="warn-banner-actions">
              <button
                type="button"
                className="btn-secondary"
                disabled={downloadingOcr}
                onClick={() => void handleOcrEngineSelect("paddle_onnx")}
              >
                <Download size={14} />
                <span>
                  {downloadingOcr
                    ? "..."
                    : isEn
                      ? "Switch to PaddleOCR"
                      : "PaddleOCR'a Geç"}
                </span>
              </button>
              <button
                type="button"
                className="btn-ghost-sm"
                onClick={() =>
                  void handleCopyOcrCmd(missingWinRtOcr.code, missingWinRtOcr.ocr_capability)
                }
              >
                {copiedCode === missingWinRtOcr.code ? <Check size={14} /> : <Copy size={14} />}
                <span>
                  {copiedCode === missingWinRtOcr.code
                    ? isEn
                      ? "Copied"
                      : "Kopyalandı"
                    : isEn
                      ? "Copy Install Cmd"
                      : "Kurulum Komutu"}
                </span>
              </button>
              {tab !== "languages" && (
                <button
                  type="button"
                  className="btn-ghost-sm"
                  onClick={() => setTab("languages")}
                >
                  {isEn ? "Languages & OCR" : "Diller & OCR"}
                </button>
              )}
            </div>
          </div>
        )}

        {!config ? (
          <section className="card">
            <p className="hero-desc">{isEn ? "Loading configuration..." : "Ayarlar yükleniyor..."}</p>
          </section>
        ) : (
          <>
            {tab === "overview" && (
              <div className="stack">
                <section className={`card hero-bar ${status.running ? "live" : ""}`}>
                  <div className="hero-main">
                    <div>
                      <div className="hero-title-row">
                        <h1 className="page-title" style={{ margin: 0 }}>
                          {statusText}
                        </h1>
                        {!inDesktop && (
                          <span className="web-badge">
                            {isEn ? "Browser Test Mode" : "Tarayıcı Test Modu"}
                          </span>
                        )}
                        <span className="engine-pill">
                          {config.translator_mode === "offline"
                            ? isEn
                              ? "Local ONNX"
                              : "Yerel ONNX"
                            : config.translator_mode === "ultra_lite"
                              ? "Ultra-Lite"
                              : "BYOK API"}
                        </span>
                      </div>
                      <p className="hero-desc">
                        {status.running
                          ? config.audio_caption_mode
                            ? `${status.active_engine} • ${
                                config.audio_target_pid
                                  ? `${isEn ? "Isolated App" : "İzole Pencere"}: ${
                                      config.audio_target_label ?? `PID ${config.audio_target_pid}`
                                    }`
                                  : isEn
                                    ? "Live Audio Captions (All System Audio)"
                                    : "Canlı Sesli Altyazı (Tüm Sistem Sesi)"
                              }`
                            : `${status.active_engine} • OCR: ${status.active_ocr_lang}`
                          : config.translator_mode === "offline"
                            ? status.offline_model_ready
                              ? `${status.offline_route_label} • ${
                                  status.offline_route_kind === "pivot"
                                    ? isEn
                                      ? "2-Hop Offline (via EN)"
                                      : "2 Adımlı Çevrimdışı (EN üzerinden)"
                                    : isEn
                                      ? "1-Hop Offline"
                                      : "Doğrudan Çevrimdışı"
                                }`
                              : status.offline_pair_supported
                                ? isEn
                                  ? `${status.offline_route_label} is missing; choose whether to download or go online.`
                                  : `${status.offline_route_label} eksik; indirme veya çevrimiçi devam seçimini yapın.`
                                : isEn
                                  ? "No offline route. Choose Ultra-Lite or BYOK Ollama above."
                                  : "Çevrimdışı rota yok. Yukarıdan Ultra-Lite veya BYOK Ollama seçin."
                            : isEn
                              ? "Pick your languages and press Start."
                              : "Dilleri seçip Başlat'a basın."}
                      </p>
                    </div>

                    <div className="hero-actions">
                      <button
                        type="button"
                        className={`btn-primary ${status.running ? "danger" : ""}`}
                        disabled={busyAction}
                        onClick={() => void handleStartStop()}
                      >
                        {status.running ? <Square size={16} /> : <Play size={16} />}
                        <span>{status.running ? (isEn ? "Stop" : "Durdur") : isEn ? "Start" : "Başlat"}</span>
                      </button>

                      {status.running && (
                        <>
                          <button
                            type="button"
                            className="btn-secondary"
                            onClick={() => void veloxApi.toggleVisible().then(setStatus)}
                            title={isEn ? "Show / Hide Overlay" : "Göster / Gizle"}
                          >
                            {status.visible ? <EyeOff size={16} /> : <Eye size={16} />}
                          </button>
                          <button
                            type="button"
                            className="btn-secondary"
                            onClick={() => void veloxApi.togglePaused().then(setStatus)}
                            title={isEn ? "Pause / Resume" : "Duraklat / Devam"}
                          >
                            <Pause size={16} />
                          </button>
                          <button
                            type="button"
                            className="btn-secondary"
                            onClick={() => void veloxApi.forceRescan().then(setStatus)}
                            title={isEn ? "Force Rescan" : "Yeniden Tara"}
                          >
                            <RefreshCw size={16} />
                          </button>
                        </>
                      )}

                      <button
                        type="button"
                        className="btn-secondary"
                        disabled={selectingRegion}
                        onClick={() => void handleSelectRegion()}
                      >
                        <Crop size={16} />
                        <span>
                          {config.capture_region
                            ? `${Math.round(config.capture_region.width)}×${Math.round(config.capture_region.height)}`
                            : isEn
                              ? "Select Region"
                              : "Bölge Seç"}
                        </span>
                      </button>

                      {config.capture_region && (
                        <button
                          type="button"
                          className="btn-ghost-sm"
                          onClick={() => void handleClearRegion()}
                          title={isEn ? "Reset Region" : "Tam Ekrana Dön"}
                        >
                          <RotateCcw size={15} />
                        </button>
                      )}

                      {inDesktop && status.running && (
                        <button
                          type="button"
                          className="btn-ghost-sm"
                          onClick={() => void getCurrentWindow().close()}
                        >
                          {isEn ? "Hide to Tray" : "Tepsiye Al"}
                        </button>
                      )}
                    </div>
                  </div>
                </section>

                <section className="card">
                  <div className="card-header-row">
                    <span className="card-title">
                      <Globe size={16} />
                      {isEn ? "Languages & Quick Modes" : "Dil Çifti ve Hızlı Modlar"}
                    </span>
                    <span className="hero-desc">
                      {config.source_lang.toUpperCase()} → {config.target_lang.toUpperCase()}
                    </span>
                  </div>

                  <div className="lang-row">
                    <div className="field">
                      <label htmlFor="src-lang">{isEn ? "Source Language" : "Kaynak Dil"}</label>
                      <LanguagePicker
                        id="src-lang"
                        value={config.source_lang}
                        languages={sourceLangs}
                        uiLang={uiLang}
                        searchPlaceholder={isEn ? "Search language..." : "Dil ara..."}
                        noResultsLabel={isEn ? "No results" : "Sonuç yok"}
                        onSelect={(code) => void persistConfig({ ...config, source_lang: code })}
                      />
                    </div>

                    <button
                      type="button"
                      className="btn-icon swap-btn"
                      disabled={config.source_lang === "auto"}
                      onClick={() =>
                        void persistConfig({
                          ...config,
                          source_lang: config.target_lang,
                          target_lang: config.source_lang,
                        })
                      }
                      title={isEn ? "Swap Languages" : "Dilleri Değiştir"}
                    >
                      <ArrowLeftRight size={16} />
                    </button>

                    <div className="field">
                      <label htmlFor="dst-lang">{isEn ? "Target Language" : "Hedef Dil"}</label>
                      <LanguagePicker
                        id="dst-lang"
                        value={config.target_lang}
                        languages={targetLangs}
                        uiLang={uiLang}
                        searchPlaceholder={isEn ? "Search language..." : "Dil ara..."}
                        noResultsLabel={isEn ? "No results" : "Sonuç yok"}
                        onSelect={(code) => void persistConfig({ ...config, target_lang: code })}
                      />
                    </div>
                  </div>

                  <div className="quick-pills" style={{ marginTop: 12 }}>
                    {QUICK_TARGET_CODES.map((code) => (
                      <button
                        key={code}
                        type="button"
                        className={`pill-btn ${config.target_lang === code ? "active" : ""}`}
                        onClick={() => void persistConfig({ ...config, target_lang: code })}
                      >
                        {code.toUpperCase()}
                      </button>
                    ))}
                  </div>

                  <ReadingModeSelector
                    value={readingProfile}
                    isEn={isEn}
                    onChange={selectReadingProfile}
                  />

                  {config.audio_caption_mode && (
                    <div className="field" style={{ marginTop: 12 }}>
                      <label htmlFor="overview-audio-win">
                        {isEn
                          ? "Target App / Window (Audio Isolation — mutes Discord & other apps)"
                          : "Hedef Pencere / Uygulama (Ses İzolasyonu — Discord ve diğer sesler karışmaz)"}
                      </label>
                      <div className="inline-input-row">
                        <select
                          id="overview-audio-win"
                          className="select-input"
                          style={{ flex: 1 }}
                          value={config.audio_target_pid ? String(config.audio_target_pid) : ""}
                          onChange={(e) => handleSelectAudioWindow(e.target.value)}
                        >
                          <option value="">
                            {isEn
                              ? "All System Audio (Mixed — Discord/Music included)"
                              : "Tüm Sistem Sesi (Karışık — Discord/Müzik dahil)"}
                          </option>
                          {config.audio_target_pid &&
                            !audioWindows.some((w) => w.pid === config.audio_target_pid) && (
                              <option value={String(config.audio_target_pid)}>
                                {config.audio_target_label ?? `PID ${config.audio_target_pid}`}
                              </option>
                            )}
                          {audioWindows.map((w) => (
                            <option key={w.pid} value={String(w.pid)}>
                              [{w.process_name}] {w.title.slice(0, 72)}
                            </option>
                          ))}
                        </select>
                        <button
                          type="button"
                          className="btn-secondary"
                          disabled={refreshingWindows}
                          onClick={() => void handleRefreshAudioWindows()}
                          title={isEn ? "Refresh open windows" : "Açık pencereleri yenile"}
                        >
                          <RefreshCw size={14} />
                        </button>
                      </div>
                    </div>
                  )}

                  {config.audio_caption_mode && !status.whisper_model_ready && (
                    <div
                      className="error-banner"
                      style={{ marginTop: 12, marginBottom: 0, alignItems: "center" }}
                    >
                      <span>
                        {isEn
                          ? "Whisper-Tiny ONNX (~93 MB) is required for Live Audio Captions (screen OCR is paused while Audio Captions is active)."
                          : "Canlı Sesli Altyazı için Whisper-Tiny ONNX (~93 MB) modeli gerekli (Sesli Altyazı açıkken ekran OCR otomatik duraklatılır)."}
                      </span>
                      <button
                        type="button"
                        className="btn-primary"
                        style={{ padding: "6px 12px", fontSize: 12, whiteSpace: "nowrap" }}
                        disabled={downloadingWhisper}
                        onClick={() => void handleDownloadWhisper()}
                      >
                        <Download size={14} />
                        <span>
                          {downloadingWhisper
                            ? packProgress?.pair_id === "whisper-tiny"
                              ? `${Math.round(packProgress.percent)}%`
                              : "..."
                            : isEn
                              ? "Download Whisper (~93 MB)"
                              : "Whisper İndir (~93 MB)"}
                        </span>
                      </button>
                    </div>
                  )}
                </section>

                <section className="card">
                  <div className="card-header-row">
                    <span className="card-title">
                      <Cpu size={16} />
                      {isEn ? "Translation Engine (Local-First)" : "Çeviri Motoru (Önce Yerel)"}
                    </span>
                    <div className="inline-input-row">
                      <button
                        type="button"
                        className="btn-ghost-sm"
                        disabled={tuningHardware}
                        onClick={() => void handleAutoTuneHardware()}
                      >
                        <Sparkles size={14} />
                        <span>
                          {tuningHardware
                            ? isEn
                              ? "Tuning..."
                              : "Ayarlanıyor..."
                            : isEn
                              ? "Auto-Tune for PC"
                              : "PC'ye Göre Ayarla"}
                        </span>
                      </button>
                      <button
                        type="button"
                        className="btn-ghost-sm"
                        disabled={downloadingLocalSetup}
                        onClick={() => void handleSetupLocalEnTr()}
                      >
                        <ShieldCheck size={14} />
                        <span>
                          {downloadingLocalSetup
                            ? isEn
                              ? "Setting up..."
                              : "Kuruluyor..."
                            : isEn
                              ? "1-Click Local EN→TR"
                              : "Tek Tık Yerel EN→TR"}
                        </span>
                      </button>
                    </div>
                  </div>
                  {autoTuneNotice && (
                    <div className="info-banner" style={{ marginBottom: 12 }}>
                      <Check size={16} />
                      <span>{autoTuneNotice}</span>
                    </div>
                  )}

                  <div className="mode-cards-3">
                    {(
                      [
                        {
                          id: "offline" as TranslatorMode,
                          title: isEn ? "Local-First (ONNX)" : "Yerel Öncelikli (ONNX)",
                          desc: status.offline_model_ready
                            ? `${status.offline_route_label} • ${
                                status.offline_route_kind === "pivot"
                                  ? isEn
                                    ? "2-Hop Local"
                                    : "2 Adımlı Yerel"
                                  : isEn
                                    ? "1-Hop Local"
                                    : "Doğrudan Yerel"
                              }`
                            : status.offline_pair_supported
                              ? isEn
                                ? `${status.offline_route_label} • model download requires your choice`
                                : `${status.offline_route_label} • model indirmek için seçimin gerekir`
                              : isEn
                                ? "32 packs • 272 supported translation pairs"
                                : "32 paket • 272 desteklenen çeviri çifti",
                        },
                        {
                          id: "ultra_lite" as TranslatorMode,
                          title: isEn ? "Ultra-Lite Online" : "Hızlı Çevrimiçi",
                          desc: isEn
                            ? "20+ languages • ~20–40 MB RAM • auto fallback"
                            : "20+ dil • ~20–40 MB RAM • otomatik yedekli",
                        },
                        {
                          id: "byok" as TranslatorMode,
                          title: isEn ? "BYOK (Own API Key)" : "BYOK (Kendi API Anahtarın)",
                          desc: isEn
                            ? "DeepL, Gemini, OpenAI or local Ollama"
                            : "DeepL, Gemini, OpenAI veya yerel Ollama",
                        },
                      ] as const
                    ).map((mode) => (
                      <button
                        key={mode.id}
                        type="button"
                        className={`mode-card ${config.translator_mode === mode.id ? "active" : ""}`}
                        onClick={() => void persistConfig({ ...config, translator_mode: mode.id })}
                      >
                        <div className="mode-card-title">{mode.title}</div>
                        <div className="mode-card-desc">{mode.desc}</div>
                      </button>
                    ))}
                  </div>

                  {config.translator_mode === "offline" &&
                    status.offline_pair_supported &&
                    !status.offline_model_ready && (
                      <div className="inline-callout" style={{ marginTop: 12 }}>
                        <span>
                          {packProgress
                            ? `${packProgress.pair_id}: ${packProgress.file_name} (${Math.round(packProgress.percent)}%)`
                            : isEn
                              ? `Missing offline pack: ${status.offline_missing_pairs.join(" + ")}. Choose Download Model above or enable automatic downloads.`
                              : `Eksik çevrimdışı paket: ${status.offline_missing_pairs.join(" + ")}. Yukarıdan Modeli İndir'i seç veya otomatik indirmeyi aç.`}
                        </span>
                        <button
                          type="button"
                          className="btn-secondary"
                          disabled={downloadingModel || downloadingPairId !== null}
                          onClick={() => {
                            setDownloadingModel(true);
                            setPackProgress(null);
                            void veloxApi
                              .downloadOfflineModel()
                              .then(() =>
                                Promise.all([veloxApi.listOfflinePairs(), veloxApi.getStatus()]),
                              )
                              .then(([pairs, st]) => {
                                setOfflinePairs(pairs);
                                setStatus(st);
                              })
                              .catch((err: unknown) =>
                                setErrorMsg(err instanceof Error ? err.message : String(err)),
                              )
                              .finally(() => {
                                setDownloadingModel(false);
                                setPackProgress(null);
                              });
                          }}
                        >
                          <Download size={15} />
                          <span>
                            {downloadingModel
                              ? isEn
                                ? "Downloading..."
                                : "İndiriliyor..."
                              : isEn
                                ? `Download ${status.offline_missing_pairs.join(" + ")}`
                                : `İndir (${status.offline_missing_pairs.join(" + ")})`}
                          </span>
                        </button>
                      </div>
                    )}

                  {config.translator_mode === "offline" && !status.offline_pair_supported && (
                    <div className="info-banner" style={{ marginTop: 12 }}>
                      <Info size={16} />
                      <span>
                        {isEn
                          ? `No offline route exists for ${config.source_lang.toUpperCase()} → ${config.target_lang.toUpperCase()}. Choose Ultra-Lite or BYOK Ollama in the banner above.`
                          : `${config.source_lang.toUpperCase()} → ${config.target_lang.toUpperCase()} çifti için çevrimdışı rota yok. Yukarıdaki banttan Ultra-Lite veya BYOK Ollama seç.`}
                      </span>
                    </div>
                  )}

                  {config.translator_mode === "byok" && (
                    <div className="byok-panel" style={{ marginTop: 14 }}>
                      <div className="settings-grid">
                        <div className="field">
                          <label htmlFor="byok-provider">{isEn ? "Provider" : "Sağlayıcı"}</label>
                          <select
                            id="byok-provider"
                            className="select-input"
                            value={config.byok_provider}
                            onChange={(e) => {
                              const prov = e.target.value as ByokProvider;
                              const defs = BYOK_DEFAULTS[prov];
                              void persistConfig({
                                ...config,
                                byok_provider: prov,
                                byok_model: defs.model,
                                byok_endpoint: defs.endpoint,
                              });
                            }}
                          >
                            <option value="deepl_free">DeepL Free</option>
                            <option value="deepl_pro">DeepL Pro</option>
                            <option value="gemini">Google Gemini</option>
                            <option value="open_ai_compatible">OpenAI / Compatible</option>
                            <option value="ollama">Ollama (Local)</option>
                          </select>
                        </div>

                        {config.byok_provider !== "ollama" && (
                          <div className="field">
                            <label htmlFor="byok-key">
                              <KeyRound size={13} style={{ verticalAlign: "middle", marginRight: 4 }} />
                              {status.byok_key_status.has_key
                                ? `${isEn ? "Saved:" : "Kayıtlı:"} ${status.byok_key_status.masked_hint ?? "••••"}`
                                : isEn
                                  ? "API Key"
                                  : "API Anahtarı"}
                            </label>
                            <div className="inline-input-row">
                              <input
                                id="byok-key"
                                type="password"
                                className="text-input"
                                placeholder={isEn ? "Paste API key..." : "API anahtarını yapıştırın..."}
                                value={apiKeyDraft}
                                onChange={(e) => setApiKeyDraft(e.target.value)}
                              />
                              <button
                                type="button"
                                className="btn-secondary"
                                disabled={savingKey || !apiKeyDraft.trim()}
                                onClick={() => void handleSaveByokKey()}
                              >
                                {savingKey ? "..." : isEn ? "Save" : "Kaydet"}
                              </button>
                            </div>
                            {keySavedNotice && <span className="helper-ok">{keySavedNotice}</span>}
                          </div>
                        )}

                        {(config.byok_provider === "gemini" ||
                          config.byok_provider === "open_ai_compatible" ||
                          config.byok_provider === "ollama") && (
                          <div className="field">
                            <label htmlFor="byok-model">{isEn ? "Model Name" : "Model Adı"}</label>
                            <input
                              id="byok-model"
                              type="text"
                              className="text-input"
                              value={config.byok_model}
                              onChange={(e) =>
                                persistConfigDebounced({ ...config, byok_model: e.target.value })
                              }
                            />
                            {config.byok_provider === "ollama" && (
                              <div className="quick-pills" style={{ marginTop: 6 }}>
                                {OLLAMA_PRESETS.map((preset) => (
                                  <button
                                    key={preset}
                                    type="button"
                                    className={`pill-btn ${config.byok_model === preset ? "active" : ""}`}
                                    onClick={() =>
                                      void persistConfig({ ...config, byok_model: preset })
                                    }
                                  >
                                    {preset}
                                  </button>
                                ))}
                              </div>
                            )}
                          </div>
                        )}

                        {(config.byok_provider === "open_ai_compatible" ||
                          config.byok_provider === "ollama") && (
                          <div className="field">
                            <label htmlFor="byok-endpoint">{isEn ? "Endpoint URL" : "Endpoint Adresi"}</label>
                            <input
                              id="byok-endpoint"
                              type="url"
                              className="text-input"
                              value={config.byok_endpoint}
                              onChange={(e) =>
                                persistConfigDebounced({ ...config, byok_endpoint: e.target.value })
                              }
                            />
                          </div>
                        )}

                        <div className="field">
                          <label htmlFor="byok-ctx">
                            {isEn ? "Dialogue Context Window" : "Bağlam Hafızası"}:{" "}
                            {config.byok_context_window}
                          </label>
                          <input
                            id="byok-ctx"
                            type="range"
                            min={0}
                            max={12}
                            step={1}
                            value={config.byok_context_window}
                            onChange={(e) =>
                              persistConfigDebounced({
                                ...config,
                                byok_context_window: Number(e.target.value),
                              })
                            }
                          />
                        </div>
                      </div>
                    </div>
                  )}
                </section>

                <section className="metrics-grid" aria-label="Live telemetry">
                  <div className="metric-card">
                    <span className="metric-label">{isEn ? "Memory (RAM)" : "Bellek (RAM)"}</span>
                    <strong className="metric-value">{status.ram_mb.toFixed(1)} MB</strong>
                    <span className="metric-sub">
                      {config.translator_mode === "offline"
                        ? isEn
                          ? "Local ONNX + Host"
                          : "Yerel ONNX + Ana Süreç"
                        : isEn
                          ? "Native Host Working Set"
                          : "Aktif Süreç Kullanımı"}
                    </span>
                  </div>
                  <div className="metric-card">
                    <span className="metric-label">{isEn ? "OCR / NMT Speed" : "OCR / Çeviri Hızı"}</span>
                    <strong className="metric-value">
                      {status.last_ocr_ms} / {status.last_nmt_ms} ms
                    </strong>
                    <span className="metric-sub">Flow: {status.last_flow_us} µs</span>
                  </div>
                  <div className="metric-card">
                    <span className="metric-label">{isEn ? "L1 Cache" : "L1 Önbellek"}</span>
                    <strong className="metric-value">
                      {status.cache_hits} / {status.cache_misses}
                    </strong>
                    <span className="metric-sub">Hit / Miss</span>
                  </div>
                  <div className="metric-card">
                    <span className="metric-label">{isEn ? "Render & Blocks" : "Render & Kutular"}</span>
                    <strong className="metric-value">
                      {Math.round(status.render_fps)} FPS • {status.active_blocks}
                    </strong>
                    <span className="metric-sub">DirectComposition</span>
                  </div>
                </section>

                <section className="card">
                  <div className="card-header-row">
                    <span className="card-title">
                      <Sparkles size={16} />
                      {isEn ? "Instant Translation Test" : "Anlık Çeviri Önizleme"}
                    </span>
                    <span className="hero-desc">Ctrl + Enter</span>
                  </div>
                  <textarea
                    className="preview-textarea"
                    rows={3}
                    value={previewInput}
                    onChange={(e) => setPreviewInput(e.target.value)}
                    onKeyDown={(e) => {
                      if ((e.ctrlKey || e.metaKey) && e.key === "Enter") {
                        e.preventDefault();
                        void handlePreviewTranslate();
                      }
                    }}
                    placeholder={
                      isEn ? "Enter text to test active translator..." : "Aktif motoru test etmek için metin yazın..."
                    }
                  />
                  <div className="preview-actions">
                    <button
                      type="button"
                      className="btn-primary"
                      disabled={previewBusy || !previewInput.trim()}
                      onClick={() => void handlePreviewTranslate()}
                    >
                      {previewBusy
                        ? isEn
                          ? "Translating..."
                          : "Çevriliyor..."
                        : isEn
                          ? "Translate Now"
                          : "Şimdi Çevir"}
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

            {tab === "media" && (
              <div className="stack">
                <section className="card">
                  <h2 className="section-title">{isEn ? "Cinema, Game & Manga Modes" : "Sinema, Oyun ve Manga Modları"}</h2>
                  <div className="toggle-list">
                    <label className="toggle-row">
                      <div>
                        <div className="toggle-title">
                          <Film size={16} />{" "}
                          {isEn ? "Cinema & Game Subtitle Mode" : "Oyun & Film Altyazı Modu"}
                        </div>
                        <div className="toggle-desc">
                          {isEn
                            ? "Polls lower subtitle band every 200 ms with high-contrast backdrop."
                            : "Alt yazı bandını 200 ms aralıkla tarar ve yüksek kontrastlı arka plan çizer."}
                        </div>
                      </div>
                      <input
                        type="checkbox"
                        checked={config.subtitle_mode}
                        onChange={(e) => selectReadingProfile(e.target.checked ? "subtitle" : "web")}
                      />
                    </label>

                    <label className="toggle-row">
                      <div>
                        <div className="toggle-title">
                          <Headphones size={16} />{" "}
                          {isEn ? "Live Audio Captions (WASAPI + Whisper)" : "Canlı Sesli Altyazı (WASAPI + Whisper)"}
                        </div>
                        <div className="toggle-desc">
                          {isEn
                            ? "Transcribes and translates system audio locally without internet."
                            : "Sistem sesini yerel olarak yazıya döker ve anlık çeviri altyazısı üretir."}
                        </div>
                      </div>
                      <div className="inline-input-row">
                        {!status.whisper_model_ready && (
                          <button
                            type="button"
                            className="btn-secondary"
                            disabled={downloadingWhisper}
                            onClick={() => void handleDownloadWhisper()}
                          >
                            <Download size={14} />
                            <span>
                              {downloadingWhisper
                                ? packProgress?.pair_id === "whisper-tiny"
                                  ? `${Math.round(packProgress.percent)}%`
                                  : "..."
                                : isEn
                                  ? "Download Whisper (~93 MB)"
                                  : "Whisper İndir (~93 MB)"}
                            </span>
                          </button>
                        )}
                        <input
                          type="checkbox"
                          checked={config.audio_caption_mode}
                          onChange={(e) => selectReadingProfile(e.target.checked ? "audio" : "web")}
                        />
                      </div>
                    </label>

                    <div className="field" style={{ marginTop: 10 }}>
                      <label htmlFor="media-audio-win">
                        {isEn
                          ? "Target App / Window (Per-Process Isolation — ignores Discord & other apps)"
                          : "Hedef Pencere / Uygulama (Uygulama Bazlı İzolasyon — Discord sesini ayırır)"}
                      </label>
                      <div className="inline-input-row">
                        <select
                          id="media-audio-win"
                          className="select-input"
                          style={{ flex: 1 }}
                          value={config.audio_target_pid ? String(config.audio_target_pid) : ""}
                          onChange={(e) => handleSelectAudioWindow(e.target.value)}
                        >
                          <option value="">
                            {isEn
                              ? "All System Audio (Mixed)"
                              : "Tüm Sistem Sesi (Karışık)"}
                          </option>
                          {config.audio_target_pid &&
                            !audioWindows.some((w) => w.pid === config.audio_target_pid) && (
                              <option value={String(config.audio_target_pid)}>
                                {config.audio_target_label ?? `PID ${config.audio_target_pid}`}
                              </option>
                            )}
                          {audioWindows.map((w) => (
                            <option key={w.pid} value={String(w.pid)}>
                              [{w.process_name}] {w.title.slice(0, 72)}
                            </option>
                          ))}
                        </select>
                        <button
                          type="button"
                          className="btn-secondary"
                          disabled={refreshingWindows}
                          onClick={() => void handleRefreshAudioWindows()}
                          title={isEn ? "Refresh open windows" : "Açık pencereleri yenile"}
                        >
                          <RefreshCw size={14} />
                        </button>
                      </div>
                    </div>

                    <div className="field" style={{ marginTop: 10 }}>
                      <label htmlFor="audio-device-select">
                        {isEn
                          ? "Audio Output Device (WASAPI Loopback)"
                          : "Ses Çıkış Cihazı (WASAPI Loopback)"}
                      </label>
                      <select
                        id="audio-device-select"
                        className="select-input"
                        value={config.audio_device_id ?? ""}
                        onChange={(e) =>
                          void persistConfig({
                            ...config,
                            audio_device_id: e.target.value ? e.target.value : null,
                          })
                        }
                      >
                        <option value="">
                          {isEn ? "Windows Default Output (Recommended)" : "Windows Varsayılan Çıkışı (Önerilen)"}
                        </option>
                        {audioDevices.map((dev) => (
                          <option key={dev.id} value={dev.id}>
                            {dev.name}
                            {dev.is_default ? (isEn ? " (Default)" : " (Varsayılan)") : ""}
                          </option>
                        ))}
                      </select>
                    </div>

                    <label className="toggle-row">
                      <div>
                        <div className="toggle-title">
                          <BookOpen size={16} /> {isEn ? "Manga & Webtoon Mode" : "Manga & Webtoon Modu"}
                        </div>
                        <div className="toggle-desc">
                          {isEn
                            ? "Right-to-left vertical speech-bubble grouping, oval bubble masks, and widening."
                            : "Sağdan sola dikey konuşma balonu gruplama, oval balon maskesi ve genişletme."}
                        </div>
                      </div>
                      <input
                        type="checkbox"
                        checked={config.manga_mode}
                        onChange={(e) => selectReadingProfile(e.target.checked ? "manga" : "web")}
                      />
                    </label>

                    <label className="toggle-row">
                      <div>
                        <div className="toggle-title">
                          <Sparkles size={16} />{" "}
                          {isEn ? "Translate Sound Effects (SFX)" : "Ses Efektlerini (SFX) Çevir"}
                        </div>
                        <div className="toggle-desc">
                          {isEn
                            ? "Disable to keep background katakana / comic SFX clean on manga artwork."
                            : "Kapalıyken arka plan katakana / çizgi roman ses efektleri atlanır, çizim temiz kalır."}
                        </div>
                      </div>
                      <input
                        type="checkbox"
                        checked={config.translate_sfx ?? true}
                        onChange={(e) =>
                          void persistConfig({ ...config, translate_sfx: e.target.checked })
                        }
                      />
                    </label>
                  </div>
                </section>

                <section className="card">
                  <h2 className="section-title">
                    <BookOpen size={16} />{" "}
                    {isEn ? "Series Glossary (Character Names & Terms)" : "Seri Sözlükçesi (Karakter & Terimler)"}
                  </h2>
                  <p className="muted" style={{ marginTop: 0, marginBottom: 12 }}>
                    {isEn
                      ? "Enforced across Offline, Ultra-Lite, and BYOK so recurring names and manga terms never drift."
                      : "Çevrimdışı, Ultra-Lite ve BYOK motorlarında karakter adları ve manga terimleri hep aynı kalır."}
                  </p>
                  <div style={{ display: "flex", gap: 8, marginBottom: 10, flexWrap: "wrap" }}>
                    <input
                      type="text"
                      className="input"
                      style={{ flex: "1 1 160px" }}
                      placeholder={isEn ? "Source term (e.g. Sensei)" : "Kaynak terim (örn. Sensei)"}
                      value={glossarySource}
                      onChange={(e) => setGlossarySource(e.target.value)}
                    />
                    <input
                      type="text"
                      className="input"
                      style={{ flex: "1 1 160px" }}
                      placeholder={isEn ? "Target translation (e.g. Usta)" : "Hedef çeviri (örn. Usta)"}
                      value={glossaryTarget}
                      onChange={(e) => setGlossaryTarget(e.target.value)}
                    />
                    <button
                      type="button"
                      className="btn-primary"
                      disabled={!glossarySource.trim() || !glossaryTarget.trim()}
                      onClick={() => {
                        const src = glossarySource.trim();
                        const dst = glossaryTarget.trim();
                        if (!src || !dst) return;
                        const existing = (config.glossary ?? []).filter(
                          (item) => item.source.toLowerCase() !== src.toLowerCase(),
                        );
                        void persistConfig({
                          ...config,
                          glossary: [...existing, { source: src, target: dst }],
                        });
                        setGlossarySource("");
                        setGlossaryTarget("");
                      }}
                    >
                      {isEn ? "Add" : "Ekle"}
                    </button>
                  </div>
                  {(config.glossary ?? []).length > 0 && (
                    <div style={{ display: "flex", flexWrap: "wrap", gap: 6 }}>
                      {(config.glossary ?? []).map((entry) => (
                        <span
                          key={entry.source}
                          className="chip"
                          style={{ display: "inline-flex", alignItems: "center", gap: 6 }}
                        >
                          <span>
                            {entry.source} → {entry.target}
                          </span>
                          <button
                            type="button"
                            className="btn-ghost"
                            style={{ padding: "0 4px", minHeight: 0, lineHeight: 1 }}
                            aria-label={`Remove ${entry.source}`}
                            onClick={() => {
                              const next = (config.glossary ?? []).filter(
                                (item) => item.source !== entry.source,
                              );
                              void persistConfig({ ...config, glossary: next });
                            }}
                          >
                            ×
                          </button>
                        </span>
                      ))}
                    </div>
                  )}
                </section>

                <section className="card">
                  <h2 className="section-title">{isEn ? "OCR Engine" : "Metin Tanıma (OCR) Motoru"}</h2>
                  <div className="mode-cards-3">
                    {(
                      [
                        {
                          id: "win_rt" as OcrEngineMode,
                          title: "Windows OCR (WinRT)",
                          desc: isEn ? "12 ms, native Windows engine" : "12 ms, yerleşik Windows motoru",
                          ready: true,
                        },
                        {
                          id: "paddle_onnx" as OcrEngineMode,
                          title: "PaddleOCR PP-OCRv5",
                          desc: isEn ? "Stylized game & UI fonts" : "Stilize oyun ve arayüz fontları",
                          ready: status.paddle_ocr_ready,
                        },
                        {
                          id: "manga_ocr" as OcrEngineMode,
                          title: "MangaOCR (ViT+BERT)",
                          desc: isEn ? "Japanese vertical bubbles" : "Japonca dikey manga balonları",
                          ready: status.manga_ocr_ready,
                        },
                        {
                          id: "hybrid" as OcrEngineMode,
                          title: isEn ? "Auto / Hybrid" : "Otomatik / Hibrit",
                          desc: isEn ? "WinRT fast pass + PaddleOCR assist" : "Hızlı WinRT + gerektiğinde PaddleOCR",
                          ready: status.paddle_ocr_ready,
                        },
                      ] as const
                    ).map((eng) => (
                      <button
                        key={eng.id}
                        type="button"
                        disabled={downloadingOcr}
                        className={`mode-card ${config.ocr_engine === eng.id ? "active" : ""}`}
                        onClick={() => void handleOcrEngineSelect(eng.id)}
                      >
                        <div className="mode-card-title">
                          {eng.title} {eng.ready ? <Check size={14} /> : <Download size={14} />}
                        </div>
                        <div className="mode-card-desc">
                          {downloadingOcr && config.ocr_engine !== eng.id ? "..." : eng.desc}
                        </div>
                      </button>
                    ))}
                  </div>
                </section>
              </div>
            )}

            {tab === "languages" && (
              <div className="stack">
                <section className="card">
                  <div className="card-header-row">
                    <h2 className="section-title" style={{ margin: 0 }}>
                      <Download size={16} />{" "}
                      {isEn ? "Model & Pack Download Center" : "Model ve Dil Paketi İndirme Merkezi"}
                    </h2>
                    <button
                      type="button"
                      className="btn-primary"
                      disabled={downloadingLocalSetup}
                      onClick={() => void handleSetupLocalEnTr()}
                    >
                      <ShieldCheck size={15} />
                      <span>
                        {downloadingLocalSetup
                          ? isEn
                            ? "Installing..."
                            : "Kuruluyor..."
                          : isEn
                            ? "1-Click Full Local Setup"
                            : "Tek Tık Tam Yerel Kurulum"}
                      </span>
                    </button>
                  </div>

                  <div className="lang-table">
                    <div className="lang-table-row">
                      <div>
                        <strong>
                          {isEn
                            ? `Active Offline Route: ${status.offline_route_label}`
                            : `Aktif Çevrimdışı Rota: ${status.offline_route_label}`}
                        </strong>
                        <div className="hero-desc">
                          {status.offline_route_kind === "direct"
                            ? isEn
                              ? "1-Hop Offline (Firefox INT8 SSRU • max 1 loaded session)"
                              : "1 Adımlı Çevrimdışı (Firefox INT8 SSRU • tek aktif oturum)"
                            : status.offline_route_kind === "pivot"
                              ? isEn
                                ? "2-Hop Offline via English (bounded max 2 loaded sessions)"
                                : "İngilizce Üzerinden 2 Adımlı Çevrimdışı (en fazla 2 oturum)"
                              : isEn
                                ? "Online Fallback (pair not covered by local INT8 packs)"
                                : "Çevrimiçi Yedek (bu çift yerel INT8 paketleri dışında)"}
                        </div>
                      </div>
                      {status.offline_model_ready ? (
                        <span className="ocr-badge ok">
                          {status.offline_route_kind === "pivot"
                            ? isEn
                              ? "2-Hop Ready ✓"
                              : "2 Adımlı Hazır ✓"
                            : isEn
                              ? "1-Hop Ready ✓"
                              : "Doğrudan Hazır ✓"}
                        </span>
                      ) : status.offline_pair_supported ? (
                        <button
                          type="button"
                          className="btn-secondary"
                          disabled={downloadingModel || downloadingPairId !== null}
                          onClick={() => {
                            setDownloadingModel(true);
                            setPackProgress(null);
                            void veloxApi
                              .downloadOfflineModel()
                              .then(() =>
                                Promise.all([veloxApi.listOfflinePairs(), veloxApi.getStatus()]),
                              )
                              .then(([pairs, st]) => {
                                setOfflinePairs(pairs);
                                setStatus(st);
                              })
                              .catch((err: unknown) =>
                                setErrorMsg(err instanceof Error ? err.message : String(err)),
                              )
                              .finally(() => {
                                setDownloadingModel(false);
                                setPackProgress(null);
                              });
                          }}
                        >
                          <Download size={14} />
                          <span>
                            {downloadingModel
                              ? packProgress
                                ? `${Math.round(packProgress.percent)}%`
                                : "..."
                              : isEn
                                ? `Download (${status.offline_missing_pairs.join(" + ")})`
                                : `İndir (${status.offline_missing_pairs.join(" + ")})`}
                          </span>
                        </button>
                      ) : (
                        <span className="ocr-badge missing">
                          {isEn ? "Online Fallback" : "Çevrimiçi Yedek"}
                        </span>
                      )}
                    </div>

                    <div className="lang-table-row">
                      <div>
                        <strong>PaddleOCR PP-OCRv5 ({status.paddle_ocr_pack})</strong>
                        <div className="hero-desc">
                          {isEn
                            ? config.paddle_high_accuracy_det
                              ? "High-accuracy PP-OCRv5 server detector (84 MB) + multi-script recognizer"
                              : "Official PP-OCRv5 mobile detector (4.6 MB, low RAM, 10× faster) + multi-script recognizer"
                            : config.paddle_high_accuracy_det
                              ? "Yüksek doğruluklu PP-OCRv5 sunucu algılayıcı (84 MB) + çok dilli tanıyıcı"
                              : "Resmi PP-OCRv5 mobil algılayıcı (4.6 MB, düşük RAM, 10× hızlı) + çok dilli tanıyıcı"}
                        </div>
                      </div>
                      {status.paddle_ocr_ready ? (
                        <span className="ocr-badge ok">{isEn ? "Ready ✓" : "Kurulu ✓"}</span>
                      ) : (
                        <button
                          type="button"
                          className="btn-secondary"
                          disabled={downloadingOcr}
                          onClick={() => {
                            setDownloadingOcr(true);
                            void veloxApi
                              .downloadPaddleOcr()
                              .then(() => veloxApi.getStatus().then(setStatus))
                              .catch((err: unknown) =>
                                setErrorMsg(err instanceof Error ? err.message : String(err)),
                              )
                              .finally(() => setDownloadingOcr(false));
                          }}
                        >
                          <Download size={14} />
                          <span>{downloadingOcr ? "..." : isEn ? "Download" : "İndir"}</span>
                        </button>
                      )}
                    </div>

                    <div className="lang-table-row">
                      <div>
                        <strong>
                          {isEn
                            ? "High-Accuracy Detection (PP-OCRv5 Server, 84 MB)"
                            : "Yüksek Doğruluklu Algılama (PP-OCRv5 Server, 84 MB)"}
                        </strong>
                        <div className="hero-desc">
                          {isEn
                            ? "Off (Recommended): official 4.6 MB PP-OCRv5 mobile DBNet across all scripts (handwriting, vertical, CJK, Latin, Arabic). On: heavier 84 MB server DBNet."
                            : "Kapalı (Önerilen): tüm dillerde resmi 4.6 MB PP-OCRv5 mobil DBNet (el yazısı, dikey, CJK, Latin, Arapça). Açık: 84 MB ağır sunucu modeli."}
                        </div>
                      </div>
                      <label className="switch-row" style={{ margin: 0 }}>
                        <input
                          type="checkbox"
                          checked={Boolean(config.paddle_high_accuracy_det)}
                          onChange={(e) => {
                            const nextVal = e.target.checked;
                            void persistConfig({
                              ...config,
                              paddle_high_accuracy_det: nextVal,
                            }).then(() => veloxApi.getStatus().then(setStatus));
                          }}
                        />
                      </label>
                    </div>

                    <div className="lang-table-row">
                      <div>
                        <strong>MangaOCR (ViT+BERT)</strong>
                        <div className="hero-desc">
                          {isEn ? "Japanese vertical speech-bubble OCR" : "Japonca dikey manga balonu OCR modeli"}
                        </div>
                      </div>
                      {status.manga_ocr_ready ? (
                        <span className="ocr-badge ok">{isEn ? "Ready ✓" : "Kurulu ✓"}</span>
                      ) : (
                        <button
                          type="button"
                          className="btn-secondary"
                          disabled={downloadingOcr}
                          onClick={() => {
                            setDownloadingOcr(true);
                            void veloxApi
                              .downloadMangaOcr()
                              .then(() => veloxApi.getStatus().then(setStatus))
                              .catch((err: unknown) =>
                                setErrorMsg(err instanceof Error ? err.message : String(err)),
                              )
                              .finally(() => setDownloadingOcr(false));
                          }}
                        >
                          <Download size={14} />
                          <span>{downloadingOcr ? "..." : isEn ? "Download" : "İndir"}</span>
                        </button>
                      )}
                    </div>

                    <div className="lang-table-row">
                      <div>
                        <strong>Whisper-Tiny ONNX (~93 MB)</strong>
                        <div className="hero-desc">
                          {isEn
                            ? "Live system audio speech-to-text captions (SHA-256 verified)"
                            : "Canlı sistem sesi konuşma tanıma altyazısı (SHA-256 doğrulamalı)"}
                        </div>
                      </div>
                      {status.whisper_model_ready ? (
                        <div className="inline-input-row">
                          <span className="ocr-badge ok">{isEn ? "Ready ✓" : "Kurulu ✓"}</span>
                          <button
                            type="button"
                            className="btn-ghost-sm"
                            disabled={deletingWhisper}
                            onClick={() => void handleDeleteWhisper()}
                          >
                            {deletingWhisper ? "..." : isEn ? "Remove" : "Sil"}
                          </button>
                        </div>
                      ) : (
                        <button
                          type="button"
                          className="btn-secondary"
                          disabled={downloadingWhisper}
                          onClick={() => void handleDownloadWhisper()}
                        >
                          <Download size={14} />
                          <span>
                            {downloadingWhisper
                              ? packProgress?.pair_id === "whisper-tiny"
                                ? `${Math.round(packProgress.percent)}%`
                                : "..."
                              : isEn
                                ? "Download"
                                : "İndir"}
                          </span>
                        </button>
                      )}
                    </div>
                  </div>
                </section>

                <section className="card">
                  <div className="card-header-row" style={{ flexWrap: "wrap", gap: 10 }}>
                    <div>
                      <h2 className="section-title" style={{ margin: 0 }}>
                        {isEn
                          ? `Offline Language Packs (${offlinePairs.filter((p) => p.installed).length}/${offlinePairs.length} installed)`
                          : `Çevrimdışı Dil Paketleri (${offlinePairs.filter((p) => p.installed).length}/${offlinePairs.length} kurulu)`}
                      </h2>
                      <div className="hero-desc" style={{ marginTop: 4 }}>
                        {isEn
                          ? "24 Firefox INT8 (~34–56 MB) + 8 Opus-MT INT8 (~101–110 MB) SHA-256 verified packs = 272 offline pairs via automatic 2-hop EN pivot (e.g. JA→EN→TR, KO→EN→TR, TR→EN→DE)."
                          : "24 Firefox INT8 (~34–56 MB) + 8 Opus-MT INT8 (~101–110 MB) SHA-256 doğrulamalı paket = otomatik 2 adımlı EN köprüsüyle 272 çevrimdışı çift (ör. JA→EN→TR, KO→EN→TR, TR→EN→DE)."}
                      </div>
                    </div>
                    <input
                      type="text"
                      className="text-input"
                      style={{ maxWidth: 210 }}
                      value={packSearch}
                      onChange={(e) => setPackSearch(e.target.value)}
                      placeholder={
                        isEn ? "Filter (ja, tr, firefox...)" : "Ara (ja, tr, Japonca, firefox...)"
                      }
                    />
                  </div>

                  <div className="quick-pills" style={{ marginBottom: 12 }}>
                    {(
                      [
                        { id: "all", en: `All (${offlinePairs.length})`, tr: `Tümü (${offlinePairs.length})` },
                        {
                          id: "installed",
                          en: `Installed (${offlinePairs.filter((p) => p.installed).length})`,
                          tr: `Kurulu (${offlinePairs.filter((p) => p.installed).length})`,
                        },
                        {
                          id: "firefox",
                          en: `Firefox INT8 (${offlinePairs.filter((p) => p.engine === "firefox_int8").length})`,
                          tr: `Firefox INT8 (${offlinePairs.filter((p) => p.engine === "firefox_int8").length})`,
                        },
                        {
                          id: "opus",
                          en: `Opus-MT INT8 (${offlinePairs.filter((p) => p.engine === "opus_int8").length})`,
                          tr: `Opus-MT INT8 (${offlinePairs.filter((p) => p.engine === "opus_int8").length})`,
                        },
                        { id: "from_en", en: "EN → Target", tr: "EN → Hedef" },
                        { id: "to_en", en: "Source → EN", tr: "Kaynak → EN" },
                      ] as const
                    ).map((f) => (
                      <button
                        key={f.id}
                        type="button"
                        className={`pill-btn ${packFilter === f.id ? "active" : ""}`}
                        onClick={() => setPackFilter(f.id)}
                      >
                        {isEn ? f.en : f.tr}
                      </button>
                    ))}
                  </div>

                  {packProgress && (
                    <div className="info-banner" style={{ marginBottom: 12 }}>
                      <Download size={15} />
                      <span>
                        {packProgress.pair_id.toUpperCase()} • {packProgress.file_name} (
                        {packProgress.file_index}/{packProgress.total_files}) —{" "}
                        {Math.round(packProgress.percent)}%
                      </span>
                    </div>
                  )}

                  <div className="lang-table" style={{ maxHeight: 380, overflowY: "auto" }}>
                    {offlinePairs
                      .filter((p) => {
                        if (packFilter === "installed" && !p.installed) return false;
                        if (packFilter === "firefox" && p.engine !== "firefox_int8") return false;
                        if (packFilter === "opus" && p.engine !== "opus_int8") return false;
                        if (packFilter === "from_en" && p.src !== "en") return false;
                        if (packFilter === "to_en" && p.dst !== "en") return false;
                        const q = packSearch.trim().toLowerCase();
                        if (!q) return true;
                        const langName = (code: string): string => {
                          const found = catalog?.languages.find(
                            (l) =>
                              l.code.toLowerCase() === code ||
                              (code === "zh" && l.code.toLowerCase() === "zh-cn"),
                          );
                          return found ? `${found.name_tr} ${found.name_en} ${found.native_name}` : code;
                        };
                        const haystack =
                          `${p.pair_id} ${p.src} ${p.dst} ${p.engine} ${langName(p.src)} ${langName(p.dst)}`.toLowerCase();
                        return haystack.includes(q);
                      })
                      .map((p) => {
                        const isBusy =
                          downloadingPairId === p.pair_id || deletingPairId === p.pair_id;
                        const sizeLabel =
                          p.installed && p.disk_bytes > 0
                            ? `${(p.disk_bytes / (1024 * 1024)).toFixed(1)} MB`
                            : `~${p.approx_mb.toFixed(1)} MB`;
                        const langLabel = (code: string): string => {
                          const found = catalog?.languages.find(
                            (l) =>
                              l.code.toLowerCase() === code ||
                              (code === "zh" && l.code.toLowerCase() === "zh-cn"),
                          );
                          if (!found) return code.toUpperCase();
                          return isEn ? found.name_en.replace(" (Simplified)", "") : found.name_tr.replace(" (Basitleştirilmiş)", "");
                        };
                        const isFirefox = p.engine === "firefox_int8";
                        return (
                          <div key={p.pair_id} className="lang-table-row">
                            <div>
                              <strong>
                                {p.src.toUpperCase()} → {p.dst.toUpperCase()}
                              </strong>{" "}
                              <span className="hero-desc">
                                {langLabel(p.src)} → {langLabel(p.dst)} •{" "}
                                <code>{isFirefox ? "Firefox INT8" : "Opus-MT INT8"}</code> • {sizeLabel}
                              </span>
                            </div>
                            <div className="inline-input-row">
                              {p.installed ? (
                                <>
                                  <span className="ocr-badge ok">
                                    {isEn ? "Installed ✓" : "Kurulu ✓"}
                                  </span>
                                  <button
                                    type="button"
                                    className="btn-ghost-sm"
                                    disabled={isBusy || downloadingPairId !== null}
                                    onClick={() => void handleDeleteOfflinePair(p.pair_id)}
                                    title={isEn ? "Remove pack" : "Paketi sil"}
                                  >
                                    <Trash2 size={14} />
                                    <span>{isEn ? "Remove" : "Sil"}</span>
                                  </button>
                                </>
                              ) : (
                                <button
                                  type="button"
                                  className="btn-secondary"
                                  disabled={downloadingPairId !== null || downloadingModel}
                                  onClick={() => void handleDownloadOfflinePair(p.pair_id)}
                                >
                                  <Download size={14} />
                                  <span>
                                    {downloadingPairId === p.pair_id
                                      ? packProgress && packProgress.pair_id === p.pair_id
                                        ? `${Math.round(packProgress.percent)}%`
                                        : "..."
                                      : isEn
                                        ? "Download"
                                        : "İndir"}
                                  </span>
                                </button>
                              )}
                            </div>
                          </div>
                        );
                      })}
                  </div>
                </section>

                <section className="card">
                  <div className="card-header-row">
                    <h2 className="section-title" style={{ margin: 0 }}>
                      {isEn
                        ? `All ${catalog?.languages.length ?? 20} Languages — 1-Click Install`
                        : `Tüm ${catalog?.languages.length ?? 20} Dil — Tek Tıkla Kurulum & OCR`}
                    </h2>
                    <input
                      type="search"
                      className="text-input"
                      style={{ maxWidth: 240 }}
                      placeholder={isEn ? "Filter languages..." : "Dil filtrele..."}
                      value={langQuery}
                      onChange={(e) => setLangQuery(e.target.value)}
                    />
                  </div>

                  <div className="lang-table">
                    {filteredLanguages.map((lang) => (
                      <div key={lang.code} className="lang-table-row">
                        <div>
                          <strong>{isEn ? lang.name_en : lang.name_tr}</strong>{" "}
                          <span className="hero-desc">
                            ({lang.native_name}) • <code>{lang.code}</code>
                          </span>
                        </div>
                        <div className="inline-input-row">
                          <span className={`ocr-badge ${lang.ocr_installed ? "ok" : "missing"}`}>
                            {lang.ocr_installed
                              ? isEn
                                ? "Ready ✓"
                                : "Kurulu ✓"
                              : isEn
                                ? "Not Installed"
                                : "Kurulu Değil"}
                          </span>
                          <button
                            type="button"
                            className="btn-secondary"
                            disabled={installingLang === lang.code}
                            onClick={() => void handleInstallLanguagePack(lang.code)}
                          >
                            <Download size={14} />
                            <span>
                              {installingLang === lang.code
                                ? isEn
                                  ? "Installing..."
                                  : "İndiriliyor..."
                                : lang.ocr_installed
                                  ? isEn
                                    ? "Update Pack"
                                    : "Paketi Güncelle"
                                  : isEn
                                    ? "1-Click Install"
                                    : "Tek Tıkla İndir"}
                            </span>
                          </button>
                          <button
                            type="button"
                            className="btn-ghost-sm"
                            onClick={() => void handleCopyOcrCmd(lang.code, lang.ocr_capability)}
                            title="Add-WindowsCapability"
                          >
                            {copiedCode === lang.code ? <Check size={14} /> : <Copy size={14} />}
                          </button>
                        </div>
                      </div>
                    ))}
                  </div>
                </section>
              </div>
            )}

            {tab === "settings" && (
              <div className="stack">
                <section className="card">
                  <h2 className="section-title">{isEn ? "Reading Mode" : "Okuma Modu"}</h2>
                  <p className="hero-desc">
                    {isEn
                      ? "Choose a profile; OCR and layout behavior update together. Web & Reading is the default."
                      : "Bir profil seçin; OCR ve yerleşim ayarları birlikte değişir. Varsayılan profil Web & Okuma'dır."}
                  </p>
                  <ReadingModeSelector
                    value={readingProfile}
                    isEn={isEn}
                    onChange={selectReadingProfile}
                  />
                </section>
                <section className="card">
                  <h2 className="section-title">
                    {isEn ? "Offline Model Downloads" : "Çevrimdışı Model İndirmeleri"}
                  </h2>
                  {config.translator_mode === "offline" ? (
                    <label className="toggle-row toggle-row--choice">
                      <input
                        type="checkbox"
                        checked={config.auto_download_model}
                        onChange={(e) =>
                          void persistConfig({ ...config, auto_download_model: e.target.checked })
                        }
                      />
                      <span className="toggle-copy">
                        <strong>
                          {isEn
                            ? "Automatically download missing offline models"
                            : "Eksik çevrimdışı modelleri otomatik indir"}
                        </strong>
                        <span className="helper-text">
                          {isEn
                            ? "When enabled, supported missing packs download when the overlay starts."
                            : "Açıldığında desteklenen eksik paketler katman başlarken indirilir."}
                        </span>
                      </span>
                    </label>
                  ) : (
                    <p className="hero-desc">
                      {isEn
                        ? "Select Local-First / Offline mode to configure automatic model downloads."
                        : "Otomatik model indirme ayarını görmek için Yerel Öncelikli / Çevrimdışı modu seçin."}
                    </p>
                  )}
                </section>

                <section className="card">
                  <h2 className="section-title">
                    {isEn ? "Diagnostics" : "Tanılama"}
                  </h2>
                  <label className="toggle-row toggle-row--choice">
                    <input
                      type="checkbox"
                      checked={config.diagnostic_logs_enabled}
                      onChange={(e) =>
                        void persistConfig({ ...config, diagnostic_logs_enabled: e.target.checked })
                      }
                    />
                    <span className="toggle-copy">
                      <strong>{isEn ? "Diagnostic Logs" : "Tanılama Logları"}</strong>
                      <span className="helper-text">
                        {isEn
                          ? "Off by default. When enabled, detailed logs are written to %LOCALAPPDATA%\\velox-overlay\\velox.log and rotated when they reach 4 MB (3 backups)."
                          : "Varsayılan olarak kapalıdır. Açıldığında ayrıntılı kayıtlar %LOCALAPPDATA%\\velox-overlay\\velox.log dosyasına yazılır; 4 MB olunca döndürülür (3 yedek)."}
                      </span>
                    </span>
                  </label>
                </section>

                <section className="card">
                  <div className="card-header-row">
                    <div>
                      <h2 className="section-title" style={{ margin: 0 }}>
                        <Cpu size={16} />{" "}
                        {isEn ? "Auto-Tune for This PC" : "PC'ye Göre Otomatik Ayarla"}
                      </h2>
                      <p className="hero-desc">
                        {isEn
                          ? "Detects real monitor Hz, GPU VRAM, CPU cores, and RAM to set zero-lag defaults automatically."
                          : "Gerçek monitör Hz, GPU VRAM, CPU çekirdek ve RAM'i algılayarak takılmasız en iyi ayarları otomatik uygular."}
                      </p>
                    </div>
                    <button
                      type="button"
                      className="btn-primary"
                      disabled={tuningHardware}
                      onClick={() => void handleAutoTuneHardware()}
                    >
                      <Sparkles size={15} />
                      <span>
                        {tuningHardware
                          ? isEn
                            ? "Optimizing..."
                            : "Optimize Ediliyor..."
                          : isEn
                            ? "Auto-Tune Now"
                            : "PC'ye Göre Otomatik Ayarla"}
                      </span>
                    </button>
                  </div>

                  {autoTuneNotice && (
                    <div className="info-banner" style={{ marginBottom: 12 }}>
                      <Check size={16} />
                      <span>{autoTuneNotice}</span>
                    </div>
                  )}

                  {hardware && (
                    <div className="metrics-grid">
                      <div className="metric-card">
                        <span className="metric-label">{isEn ? "Monitor Refresh" : "Monitör Yenileme"}</span>
                        <strong className="metric-value">{hardware.monitor_refresh_hz} Hz</strong>
                        <span className="metric-sub">
                          {isEn ? `Target FPS: ${hardware.recommended_fps}` : `Önerilen FPS: ${hardware.recommended_fps}`}
                        </span>
                      </div>
                      <div className="metric-card">
                        <span className="metric-label">GPU / VRAM</span>
                        <strong className="metric-value" style={{ fontSize: 14 }}>
                          {hardware.gpu_name}
                        </strong>
                        <span className="metric-sub">
                          {hardware.gpu_vram_mb} MB •{" "}
                          {hardware.recommended_gpu_flow
                            ? isEn
                              ? "HLSL ±176px On"
                              : "HLSL ±176px Açık"
                            : isEn
                              ? "Light DWM Mode"
                              : "Hafif DWM Modu"}
                        </span>
                      </div>
                      <div className="metric-card">
                        <span className="metric-label">{isEn ? "CPU Threads" : "CPU İşlemci"}</span>
                        <strong className="metric-value">{hardware.cpu_logical_cores} Thread</strong>
                        <span className="metric-sub">
                          ONNX: {hardware.recommended_nmt_threads} thread
                        </span>
                      </div>
                      <div className="metric-card">
                        <span className="metric-label">{isEn ? "Memory & Profile" : "RAM ve Profil"}</span>
                        <strong className="metric-value">{hardware.total_ram_gb} GB</strong>
                        <span className="metric-sub">
                          {hardware.tier === "high"
                            ? isEn
                              ? "High Performance"
                              : "Yüksek Performans"
                            : hardware.tier === "balanced"
                              ? isEn
                                ? "Balanced"
                                : "Dengeli"
                              : isEn
                                ? "Lite / Low-Power"
                                : "Hafif / Düşük Güç"}
                        </span>
                      </div>
                    </div>
                  )}
                </section>

                <section className="card">
                  <h2 className="section-title">
                    <Monitor size={16} /> {isEn ? "Display, Region & Startup" : "Ekran, Bölge ve Başlangıç"}
                  </h2>
                  <div className="settings-grid">
                    <div className="field">
                      <label htmlFor="monitor-select">{isEn ? "Target Monitor" : "Hedef Monitör"}</label>
                      <select
                        id="monitor-select"
                        className="select-input"
                        value={config.monitor_index}
                        onChange={(e) =>
                          void persistConfig({ ...config, monitor_index: Number(e.target.value) })
                        }
                      >
                        {monitors.map((m) => (
                          <option key={m.index} value={m.index}>
                            #{m.index + 1} — {m.width}×{m.height} ({Math.round(m.dpi_scale * 100)}% DPI)
                            {m.is_primary ? " ★" : ""}
                          </option>
                        ))}
                      </select>
                    </div>

                    <div className="field">
                      <label htmlFor="opacity-range">
                        {isEn ? "Overlay Backdrop Opacity" : "Katman Arka Plan Opaklığı"}:{" "}
                        {Math.round(config.mask_opacity * 100)}%
                      </label>
                      <input
                        id="opacity-range"
                        type="range"
                        min={0.5}
                        max={1}
                        step={0.05}
                        value={config.mask_opacity}
                        onChange={(e) =>
                          persistConfigDebounced({ ...config, mask_opacity: Number(e.target.value) })
                        }
                      />
                    </div>

                    <div className="field">
                      <label htmlFor="min-font">
                        {isEn ? "Min Font Size (DIP)" : "Min Yazı Boyutu (DIP)"}: {config.min_font_size}
                      </label>
                      <input
                        id="min-font"
                        type="range"
                        min={7}
                        max={20}
                        step={0.5}
                        value={config.min_font_size}
                        onChange={(e) =>
                          persistConfigDebounced({ ...config, min_font_size: Number(e.target.value) })
                        }
                      />
                    </div>

                    <div className="field">
                      <label htmlFor="max-font">
                        {isEn ? "Max Font Size (DIP)" : "Maks Yazı Boyutu (DIP)"}: {config.max_font_size}
                      </label>
                      <input
                        id="max-font"
                        type="range"
                        min={18}
                        max={72}
                        step={1}
                        value={config.max_font_size}
                        onChange={(e) =>
                          persistConfigDebounced({ ...config, max_font_size: Number(e.target.value) })
                        }
                      />
                    </div>
                  </div>

                  <label className="toggle-row" style={{ marginTop: 14 }}>
                    <div>
                      <div className="toggle-title">
                        {isEn ? "Start with Windows" : "Windows ile Otomatik Başlat"}
                      </div>
                      <div className="toggle-desc">
                        {isEn
                          ? "Starts minimized in the system tray with minimal RAM."
                          : "Sistem tepsisinde düşük RAM ile küçültülmüş başlar."}
                      </div>
                    </div>
                    <input
                      type="checkbox"
                      disabled={togglingAutostart}
                      checked={status.autostart_enabled}
                      onChange={(e) => {
                        setTogglingAutostart(true);
                        void veloxApi
                          .setAutostart(e.target.checked)
                          .then(() => veloxApi.getStatus().then(setStatus))
                          .catch((err: unknown) =>
                            setErrorMsg(err instanceof Error ? err.message : String(err)),
                          )
                          .finally(() => setTogglingAutostart(false));
                      }}
                    />
                  </label>

                  <label className="toggle-row" style={{ marginTop: 10 }}>
                    <div>
                      <div className="toggle-title">
                        {isEn
                          ? "Show Overlay in Discord / OBS / Screen Share"
                          : "Discord / OBS / Ekran Paylaşımında Göster"}
                      </div>
                      <div className="toggle-desc">
                        {isEn
                          ? "Allows translated boxes to appear on Discord streams, OBS, and screenshots (off = visible only on your monitor)."
                          : "Çeviri kutularının Discord yayınında, OBS'te ve ekran görüntülerinde görünmesini sağlar (kapalıyken sadece kendi ekranında görünür)."}
                      </div>
                    </div>
                    <input
                      type="checkbox"
                      checked={Boolean(config.visible_in_capture)}
                      onChange={(e) =>
                        void persistConfig({
                          ...config,
                          visible_in_capture: e.target.checked,
                        })
                      }
                    />
                  </label>
                </section>

                <section className="card">
                  <div className="card-header-row">
                    <h2 className="section-title" style={{ margin: 0 }}>
                      <Keyboard size={16} /> {isEn ? "Global Hotkeys" : "Global Kısayol Tuşları"}
                    </h2>
                    <button
                      type="button"
                      className="btn-ghost-sm"
                      onClick={() => void persistConfig({ ...config, hotkeys: DEFAULT_HOTKEYS })}
                    >
                      <RotateCcw size={14} /> {isEn ? "Reset Defaults" : "Varsayılana Sıfırla"}
                    </button>
                  </div>
                  <div className="hotkey-grid">
                    {hotkeyRows.map(({ field, label }) => (
                      <div key={field} className="hotkey-row">
                        <span>{label}</span>
                        <button
                          type="button"
                          className={`hotkey-pill ${recordingHotkey === field ? "recording" : ""}`}
                          onClick={() => setRecordingHotkey(field)}
                        >
                          {recordingHotkey === field
                            ? isEn
                              ? "Press keys..."
                              : "Tuşlara basın..."
                            : config.hotkeys[field]}
                        </button>
                      </div>
                    ))}
                  </div>
                </section>

                <section className="card">
                  <h2 className="section-title">
                    {isEn ? "Performance & Engine Tuning" : "Performans ve Motor Ayarları"}
                  </h2>
                  <div className="settings-grid">
                    <div className="field">
                      <label htmlFor="target-fps">{isEn ? "Target FPS" : "Hedef FPS"}</label>
                      <input
                        id="target-fps"
                        type="number"
                        className="text-input"
                        min={30}
                        max={240}
                        value={config.target_fps}
                        onChange={(e) =>
                          persistConfigDebounced({ ...config, target_fps: Number(e.target.value) || 60 })
                        }
                      />
                    </div>

                    <div className="field">
                      <label htmlFor="settle-ms">{isEn ? "Settle Delay (ms)" : "Yerleşme Gecikmesi (ms)"}</label>
                      <input
                        id="settle-ms"
                        type="number"
                        className="text-input"
                        min={30}
                        max={500}
                        value={config.settle_delay_ms}
                        onChange={(e) =>
                          persistConfigDebounced({
                            ...config,
                            settle_delay_ms: Number(e.target.value) || 95,
                          })
                        }
                      />
                    </div>

                    <div className="field">
                      <label htmlFor="idle-rescan">{isEn ? "Idle Rescan (ms)" : "Boşta Tarama (ms)"}</label>
                      <input
                        id="idle-rescan"
                        type="number"
                        className="text-input"
                        min={300}
                        max={10000}
                        value={config.idle_rescan_ms}
                        onChange={(e) =>
                          persistConfigDebounced({
                            ...config,
                            idle_rescan_ms: Number(e.target.value) || 2000,
                          })
                        }
                      />
                    </div>

                    <div className="field">
                      <label htmlFor="nmt-threads">
                        {isEn ? "ONNX CPU Threads" : "ONNX CPU Thread"}: {config.nmt_intra_threads}
                      </label>
                      <input
                        id="nmt-threads"
                        type="range"
                        min={1}
                        max={8}
                        step={1}
                        value={config.nmt_intra_threads}
                        onChange={(e) =>
                          persistConfigDebounced({
                            ...config,
                            nmt_intra_threads: Number(e.target.value),
                          })
                        }
                      />
                    </div>

                    <label className="toggle-row">
                      <span>{isEn ? "GPU HLSL Optical Flow" : "GPU HLSL Optik Akış"}</span>
                      <input
                        type="checkbox"
                        checked={config.enable_gpu_optical_flow}
                        onChange={(e) =>
                          void persistConfig({
                            ...config,
                            enable_gpu_optical_flow: e.target.checked,
                          })
                        }
                      />
                    </label>

                    <label className="toggle-row">
                      <div>
                        <div className="toggle-title">
                          {isEn ? "Game / Low-Power Mode (EcoQoS)" : "Oyun / Düşük Güç Modu (EcoQoS)"}
                        </div>
                        <div className="toggle-desc">
                          {isEn
                            ? "Off by default (Normal priority for lowest latency). Enable only when saving battery or gaming."
                            : "Varsayılan kapalıdır (gecikmesiz Normal öncelik). Yalnızca pil/oyun modunda açın."}
                        </div>
                      </div>
                      <input
                        type="checkbox"
                        checked={config.low_impact_scheduling}
                        onChange={(e) =>
                          void persistConfig({
                            ...config,
                            low_impact_scheduling: e.target.checked,
                          })
                        }
                      />
                    </label>
                  </div>
                </section>
              </div>
            )}
          </>
        )}
      </main>
    </div>
  );
}
