import { useCallback, useEffect, useMemo, useState } from "react";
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
  Info,
  KeyRound,
  LayoutDashboard,
  Maximize2,
  Monitor,
  Moon,
  Pause,
  Play,
  RefreshCw,
  SlidersHorizontal,
  Sparkles,
  Square,
  Sun,
} from "lucide-react";
import { veloxApi } from "./lib/ipc";
import type {
  AppConfig,
  ByokProvider,
  EngineStatus,
  LanguageCatalog,
  MonitorDescriptor,
  OcrEngineMode,
  PreviewTranslation,
  TranslatorMode,
} from "./types/ipc";

type NavTab = "overview" | "languages" | "settings";
type ThemeMode = "light" | "dark";

const INITIAL_STATUS: EngineStatus = {
  running: false,
  visible: true,
  paused: false,
  subtitle_mode: false,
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
  paddle_ocr_ready: false,
  paddle_ocr_pack: "english",
  manga_ocr_ready: false,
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

export default function App() {
  const [tab, setTab] = useState<NavTab>("overview");
  const [theme, setTheme] = useState<ThemeMode>(() => {
    const saved = window.localStorage.getItem("velox-theme");
    return saved === "dark" ? "dark" : "light";
  });

  const [config, setConfig] = useState<AppConfig | null>(null);
  const [status, setStatus] = useState<EngineStatus>(INITIAL_STATUS);
  const [catalog, setCatalog] = useState<LanguageCatalog | null>(null);
  const [monitors, setMonitors] = useState<MonitorDescriptor[]>([]);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [busyAction, setBusyAction] = useState(false);

  const [previewInput, setPreviewInput] = useState(
    "Scroll down to continue reading this document in Turkish.",
  );
  const [previewResult, setPreviewResult] = useState<PreviewTranslation | null>(null);
  const [previewBusy, setPreviewBusy] = useState(false);

  const [langQuery, setLangQuery] = useState("");
  const [copiedCode, setCopiedCode] = useState<string | null>(null);
  const [downloadingModel, setDownloadingModel] = useState(false);
  const [downloadingPaddle, setDownloadingPaddle] = useState(false);
  const [downloadingManga, setDownloadingManga] = useState(false);
  const [selectingRegion, setSelectingRegion] = useState(false);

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
        setStatus(st);
        setCatalog(langs);
        setMonitors(mons);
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
    setErrorMsg(null);
    setConfig(next);
    try {
      const saved = await veloxApi.saveConfig(next);
      setConfig(saved);
      const st = await veloxApi.getStatus();
      setStatus(st);
    } catch (err: unknown) {
      setErrorMsg(err instanceof Error ? err.message : String(err));
    }
  }, []);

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
      setErrorMsg(err instanceof Error ? err.message : String(err));
    } finally {
      setPreviewBusy(false);
    }
  }, [config, previewInput]);

  const handleCopyOcrCmd = useCallback(async (code: string, capability: string) => {
    const cmd = `Add-WindowsCapability -Online -Name ${capability}`;
    try {
      await navigator.clipboard.writeText(cmd);
      setCopiedCode(code);
      window.setTimeout(() => {
        setCopiedCode((curr) => (curr === code ? null : curr));
      }, 2000);
    } catch {
      setErrorMsg("Pano erişimi başarısız oldu; komutu manuel kopyalayabilirsiniz.");
    }
  }, []);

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

  const handleDownloadPaddle = useCallback(async () => {
    setDownloadingPaddle(true);
    setErrorMsg(null);
    try {
      await veloxApi.downloadPaddleOcr();
      setStatus(await veloxApi.getStatus());
    } catch (err: unknown) {
      setErrorMsg(err instanceof Error ? err.message : String(err));
    } finally {
      setDownloadingPaddle(false);
    }
  }, []);

  const handleDownloadMangaOcr = useCallback(async () => {
    setDownloadingManga(true);
    setErrorMsg(null);
    try {
      await veloxApi.downloadMangaOcr();
      setStatus(await veloxApi.getStatus());
    } catch (err: unknown) {
      setErrorMsg(err instanceof Error ? err.message : String(err));
    } finally {
      setDownloadingManga(false);
    }
  }, []);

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
      setKeySavedNotice("Anahtar güvenli yerel depoya kaydedildi.");
      window.setTimeout(() => setKeySavedNotice(null), 2500);
    } catch (err: unknown) {
      setErrorMsg(err instanceof Error ? err.message : String(err));
    } finally {
      setSavingKey(false);
    }
  }, [apiKeyDraft, config]);

  const targetLanguages = useMemo(
    () => (catalog?.languages ?? []).filter((l) => l.selectable_as_target),
    [catalog],
  );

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
      ? "Duraklatıldı"
      : status.visible
        ? "Canlı Çeviri Aktif"
        : "Katman Gizli"
    : "Hazır";

  const modeBadgeLabel = (mode: TranslatorMode): string => {
    switch (mode) {
      case "ultra_lite":
        return "Ultra-Lite (<25 MB)";
      case "offline":
        return "Çevrimdışı ONNX";
      case "byok":
        return "Bağlamlı BYOK";
    }
  };

  const setTranslatorMode = (mode: TranslatorMode) => {
    if (!config) return;
    void persistConfig({ ...config, translator_mode: mode });
  };

  const setOcrEngine = (engine: OcrEngineMode) => {
    if (!config) return;
    void persistConfig({ ...config, ocr_engine: engine });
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

  return (
    <div className="app-shell">
      {/* Left Navigation Sidebar */}
      <aside className="sidebar" aria-label="Ana menü">
        <div>
          <div className="brand">
            <div className="brand-mark" aria-hidden="true">
              V
            </div>
            <div>
              <div className="brand-title">Velox Overlay</div>
              <div className="brand-sub">Çoklu Dil Ekran Çeviri</div>
            </div>
          </div>

          <nav className="nav-list">
            <button
              type="button"
              className={`nav-btn ${tab === "overview" ? "active" : ""}`}
              onClick={() => setTab("overview")}
            >
              <LayoutDashboard size={17} />
              <span>Genel Bakış</span>
            </button>
            <button
              type="button"
              className={`nav-btn ${tab === "languages" ? "active" : ""}`}
              onClick={() => setTab("languages")}
            >
              <Globe size={17} />
              <span>Diller &amp; OCR</span>
            </button>
            <button
              type="button"
              className={`nav-btn ${tab === "settings" ? "active" : ""}`}
              onClick={() => setTab("settings")}
            >
              <SlidersHorizontal size={17} />
              <span>Performans &amp; Ayarlar</span>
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

          <button
            type="button"
            className="nav-btn"
            onClick={() => setTheme((t) => (t === "light" ? "dark" : "light"))}
            aria-label="Tema değiştir"
          >
            {theme === "light" ? <Moon size={16} /> : <Sun size={16} />}
            <span>{theme === "light" ? "Koyu Tema" : "Açık Tema"}</span>
          </button>
        </div>
      </aside>

      {/* Main Scrollable Workspace */}
      <main className="content">
        {(errorMsg || status.last_error) && (
          <div className="alert alert-error" role="alert" style={{ marginBottom: 14 }}>
            <Info size={16} />
            <span>{errorMsg ?? status.last_error}</span>
          </div>
        )}

        {/* TAB 1: OVERVIEW */}
        {tab === "overview" && config && (
          <div className="stack">
            <header className="page-header">
              <div>
                <h1>Genel Bakış</h1>
                <p>
                  Ekrandaki metinleri orijinal konumuna sabitleyerek gerçek zamanlı çevirin.
                </p>
              </div>
              <div className="btn-row">
                {(config.subtitle_mode || status.subtitle_mode) && (
                  <span className="badge badge-success">
                    <Film size={12} />
                    <span>Film &amp; Oyun Altyazı Modu</span>
                  </span>
                )}
                {config.manga_mode && (
                  <span className="badge badge-success">
                    <BookOpen size={12} />
                    <span>Manga Dikey Modu</span>
                  </span>
                )}
                <span className="badge badge-accent">
                  {modeBadgeLabel(config.translator_mode)}
                </span>
              </div>
            </header>

            <section className="card hero-bar">
              <div className="hero-meta">
                <div className={`hero-icon ${status.running ? "active" : ""}`}>
                  <Sparkles size={20} />
                </div>
                <div>
                  <div className="hero-heading">{statusLabel}</div>
                  <div className="hero-desc">
                    {status.running
                      ? `Motor: ${status.active_engine} • OCR: ${status.active_ocr_lang}`
                      : "Başlattığınızda pencereyi kapatsanız bile sistem tepsisinde çalışır."}
                  </div>
                </div>
              </div>

              <div className="btn-row">
                <button
                  type="button"
                  className="btn"
                  disabled={selectingRegion}
                  onClick={() => void handleSelectRegion()}
                  title="Ekranda çevrilecek özel dikdörtgen bölge seçin (Ctrl+Alt+S)"
                >
                  <Crop size={14} />
                  <span>
                    {selectingRegion
                      ? "Bölge Seçiliyor..."
                      : status.active_region
                        ? `Bölge: ${Math.round(status.active_region.width)}×${Math.round(status.active_region.height)}`
                        : "Bölge Seç (Ctrl+Alt+S)"}
                  </span>
                </button>

                {status.active_region && (
                  <button
                    type="button"
                    className="btn btn-icon"
                    onClick={() => void handleClearRegion()}
                    aria-label="Tam ekrana sıfırla"
                    title="Tam Ekrana Dön"
                  >
                    <Maximize2 size={15} />
                  </button>
                )}

                {status.running && (
                  <>
                    <button
                      type="button"
                      className="btn btn-icon"
                      onClick={() => void handleToggleVisible()}
                      aria-label={status.visible ? "Katmanı gizle" : "Katmanı göster"}
                      title="Katmanı Göster / Gizle (Ctrl+Alt+T)"
                    >
                      {status.visible ? <Eye size={16} /> : <EyeOff size={16} />}
                    </button>
                    <button
                      type="button"
                      className="btn btn-icon"
                      onClick={() => void handleTogglePause()}
                      aria-label={status.paused ? "Devam ettir" : "Duraklat"}
                      title="Duraklat / Devam Et (Ctrl+Alt+P)"
                    >
                      {status.paused ? <Play size={16} /> : <Pause size={16} />}
                    </button>
                    <button
                      type="button"
                      className="btn btn-icon"
                      onClick={() => void handleRescan()}
                      aria-label="Ekranı yeniden tara"
                      title="Yeniden Tara (Ctrl+Alt+R)"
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
                      <span>Durdur</span>
                    </>
                  ) : (
                    <>
                      <Play size={14} />
                      <span>Canlı Çeviriyi Başlat</span>
                    </>
                  )}
                </button>
              </div>
            </section>

            {/* Language Pair + Manga Mode Quick Toggle */}
            <section className="card">
              <h2 className="card-title">
                <span>Dil Çifti</span>
                {config.translator_mode === "offline" && !status.offline_pair_supported && (
                  <span className="badge badge-warning">
                    Yerel ONNX yalnızca EN → TR içindir; bu çift Ultra-Lite kullanır
                  </span>
                )}
              </h2>

              <div className="lang-pair-grid">
                <div>
                  <label className="field-label" htmlFor="source-lang">
                    Kaynak Dil (Ekrandaki Dil)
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
                        {lang.name_tr} ({lang.native_name})
                      </option>
                    ))}
                  </select>
                </div>

                <button
                  type="button"
                  className="btn btn-icon"
                  disabled={config.source_lang === "auto"}
                  onClick={handleSwapLanguages}
                  aria-label="Dilleri değiştir"
                  title="Kaynak ve hedef dili yer değiştir"
                >
                  <ArrowLeftRight size={16} />
                </button>

                <div>
                  <label className="field-label" htmlFor="target-lang">
                    Hedef Dil (Çevrilecek Dil)
                  </label>
                  <select
                    id="target-lang"
                    className="select-input"
                    value={config.target_lang}
                    onChange={(e) =>
                      void persistConfig({ ...config, target_lang: e.target.value })
                    }
                  >
                    {targetLanguages.map((lang) => (
                      <option key={lang.code} value={lang.code}>
                        {lang.name_tr} ({lang.native_name})
                      </option>
                    ))}
                  </select>
                </div>
              </div>

              <div className="toggle-row" style={{ marginTop: 14 }}>
                <div>
                  <div className="toggle-title">
                    Film &amp; Tam Ekran Oyun Altyazı Modu (Ctrl+Alt+G)
                  </div>
                  <div className="toggle-desc">
                    Alt altyazı bandını 200 ms hızla tarar, kamera hareketinde takibi durdurmaz
                    ve koyu sinema altlığı çizer. Altyazısız İngilizce video/oyunlarda Windows
                    Canlı Altyazı (Win+Ctrl+L) ile birlikte kullanabilirsiniz.
                  </div>
                </div>
                <button
                  type="button"
                  role="switch"
                  aria-checked={config.subtitle_mode}
                  aria-label="Film ve oyun altyazı modu"
                  className={`switch ${config.subtitle_mode ? "on" : ""}`}
                  onClick={() =>
                    void persistConfig({ ...config, subtitle_mode: !config.subtitle_mode })
                  }
                />
              </div>

              <div className="toggle-row" style={{ paddingBottom: 0 }}>
                <div>
                  <div className="toggle-title">
                    Manga &amp; Çizgi Roman Dikey Okuma Modu (Sağdan Sola)
                  </div>
                  <div className="toggle-desc">
                    Dikey Japonca/Çince konuşma balonlarını sağdan sola birleştirir ve Türkçe
                    metin için balonu yatay olarak okunaklı genişletir.
                  </div>
                </div>
                <button
                  type="button"
                  role="switch"
                  aria-checked={config.manga_mode}
                  aria-label="Manga dikey modu"
                  className={`switch ${config.manga_mode ? "on" : ""}`}
                  onClick={() =>
                    void persistConfig({ ...config, manga_mode: !config.manga_mode })
                  }
                />
              </div>
            </section>

            {/* Live Metrics */}
            <section className="metrics-grid" aria-label="Canlı performans metrikleri">
              <div className="metric-card">
                <div className="metric-label">Bellek (RAM)</div>
                <div className="metric-value">{status.ram_mb.toFixed(1)} MB</div>
                <div className="metric-sub">Çalışma kümesi</div>
              </div>
              <div className="metric-card">
                <div className="metric-label">Aktif Metin Kutusu</div>
                <div className="metric-value">{status.active_blocks}</div>
                <div className="metric-sub">Ekrana kilitli</div>
              </div>
              <div className="metric-card">
                <div className="metric-label">Önbellek İsabeti</div>
                <div className="metric-value">{cacheHitRate}</div>
                <div className="metric-sub">
                  {status.cache_hits} isabet / {status.cache_misses} yeni
                </div>
              </div>
              <div className="metric-card">
                <div className="metric-label">OCR / Çeviri</div>
                <div className="metric-value">
                  {status.last_ocr_ms}ms / {status.last_nmt_ms}ms
                </div>
                <div className="metric-sub">OCR: {status.active_ocr_lang}</div>
              </div>
            </section>

            {/* Instant Preview Translator */}
            <section className="card">
              <h2 className="card-title">
                <span>Hızlı Çeviri Testi</span>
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
                placeholder="Denemek istediğiniz herhangi bir dilde metin yazın..."
              />
              <div
                style={{
                  display: "flex",
                  justifyContent: "space-between",
                  alignItems: "center",
                  marginTop: 10,
                }}
              >
                <span className="hero-desc">Kısayol: Ctrl + Enter</span>
                <button
                  type="button"
                  className="btn btn-primary"
                  disabled={previewBusy || !previewInput.trim()}
                  onClick={() => void handlePreviewTranslate()}
                >
                  {previewBusy ? "Çevriliyor..." : "Şimdi Çevir"}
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

        {/* TAB 2: LANGUAGES & OCR */}
        {tab === "languages" && config && (
          <div className="stack">
            <header className="page-header">
              <div>
                <h1>Diller &amp; OCR Motorları</h1>
                <p>
                  Standart uygulamalar için 11 ms WinRT OCR veya stilize oyun &amp; manga
                  fontları için yerel PaddleOCR PP-OCRv5 ONNX seçin.
                </p>
              </div>
              <span className="badge badge-success">
                {catalog?.installed_ocr.length ?? 0} WinRT OCR Kurulu
              </span>
            </header>

            {/* OCR Engine Selector Card */}
            <section className="card">
              <h2 className="card-title">
                <span>OCR Motoru Seçimi</span>
                <div className="btn-row">
                  <span
                    className={`badge ${
                      status.paddle_ocr_ready ? "badge-success" : "badge-warning"
                    }`}
                  >
                    PP-OCRv5 ({status.paddle_ocr_pack}):{" "}
                    {status.paddle_ocr_ready ? "Hazır" : "Yok"}
                  </span>
                  <span
                    className={`badge ${
                      status.manga_ocr_ready ? "badge-success" : "badge-warning"
                    }`}
                  >
                    MangaOCR: {status.manga_ocr_ready ? "Hazır" : "Yok"}
                  </span>
                </div>
              </h2>
              <div className="mode-grid">
                <button
                  type="button"
                  className={`mode-option ${
                    config.ocr_engine === "win_rt" ? "selected" : ""
                  }`}
                  onClick={() => setOcrEngine("win_rt")}
                >
                  <div className="mode-title">
                    <span>Windows WinRT</span>
                    <span className="badge badge-success">11 ms</span>
                  </div>
                  <div className="mode-desc">
                    Web, PDF, IDE ve standart uygulamalar için 0 MB ek bellekli en hızlı
                    motor.
                  </div>
                </button>

                <button
                  type="button"
                  className={`mode-option ${
                    config.ocr_engine === "paddle_onnx" ? "selected" : ""
                  }`}
                  onClick={() => setOcrEngine("paddle_onnx")}
                >
                  <div className="mode-title">
                    <span>PaddleOCR v5</span>
                    <span className="badge badge-accent">Oyun / Çoklu Dil</span>
                  </div>
                  <div className="mode-desc">
                    Stilize oyun fontları ve çoklu alfabe için DBNet + SVTR ONNX motoru.
                  </div>
                </button>

                <button
                  type="button"
                  className={`mode-option ${
                    config.ocr_engine === "manga_ocr" ? "selected" : ""
                  }`}
                  onClick={() => setOcrEngine("manga_ocr")}
                >
                  <div className="mode-title">
                    <span>MangaOCR</span>
                    <span className="badge badge-accent">Furigana JP</span>
                  </div>
                  <div className="mode-desc">
                    Japonca manga balonları, yoğun furigana, fırça fontları ve screentone
                    için özel ViT+BERT modeli (111 MB).
                  </div>
                </button>
              </div>

              <div className="btn-row" style={{ marginTop: 12, flexWrap: "wrap" }}>
                <button
                  type="button"
                  className="btn"
                  disabled={downloadingPaddle || status.paddle_ocr_ready}
                  onClick={() => void handleDownloadPaddle()}
                >
                  <Download size={15} />
                  <span>
                    {status.paddle_ocr_ready
                      ? `PP-OCRv5 (${status.paddle_ocr_pack}) Kurulu`
                      : downloadingPaddle
                        ? "PP-OCRv5 İndiriliyor..."
                        : `PP-OCRv5 (${status.paddle_ocr_pack}) İndir`}
                  </span>
                </button>

                <button
                  type="button"
                  className="btn"
                  disabled={downloadingManga || status.manga_ocr_ready}
                  onClick={() => void handleDownloadMangaOcr()}
                >
                  <Download size={15} />
                  <span>
                    {status.manga_ocr_ready
                      ? "MangaOCR Furigana Kurulu"
                      : downloadingManga
                        ? "MangaOCR İndiriliyor (~111 MB)..."
                        : "MangaOCR Modelini İndir (~111 MB)"}
                  </span>
                </button>

                <button
                  type="button"
                  className="btn"
                  disabled={downloadingModel || status.offline_model_ready}
                  onClick={() => void handleDownloadOffline()}
                >
                  <Download size={15} />
                  <span>
                    {status.offline_model_ready
                      ? "Çevrimdışı EN→TR Hazır"
                      : downloadingModel
                        ? "Model İndiriliyor..."
                        : "Çevrimdışı EN→TR İndir"}
                  </span>
                </button>
              </div>
            </section>

            {/* Supported Languages Grid */}
            <section className="card">
              <div className="card-title">
                <span>Desteklenen Diller ({filteredLanguages.length})</span>
                <input
                  type="search"
                  className="text-input"
                  style={{ maxWidth: 240 }}
                  placeholder="Dil ara (ör. Japonca, Rusça)..."
                  value={langQuery}
                  onChange={(e) => setLangQuery(e.target.value)}
                />
              </div>

              <div className="lang-cards">
                {filteredLanguages.map((lang) => (
                  <div key={lang.code} className="lang-tile">
                    <div className="lang-tile-top">
                      <div>
                        <div className="lang-native">{lang.native_name}</div>
                        <div className="lang-tr">
                          {lang.name_tr} • {lang.code}
                        </div>
                      </div>
                      <span
                        className={`badge ${lang.ocr_installed ? "badge-success" : ""}`}
                      >
                        {lang.ocr_installed ? "WinRT Kurulu" : "WinRT Yok"}
                      </span>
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
                            <span>PowerShell Komutu Kopyalandı</span>
                          </>
                        ) : (
                          <>
                            <Copy size={13} />
                            <span>WinRT Kurulum Komutunu Kopyala</span>
                          </>
                        )}
                      </button>
                    )}
                  </div>
                ))}
              </div>
            </section>
          </div>
        )}

        {/* TAB 3: PERFORMANCE & SETTINGS */}
        {tab === "settings" && config && (
          <div className="stack">
            <header className="page-header">
              <div>
                <h1>Performans &amp; Ayarlar</h1>
                <p>
                  En düşük donanımlı PC&apos;den yüksek doğruluklu Manga/RPG çevirisine kadar
                  esnek motor profilleri.
                </p>
              </div>
            </header>

            <section className="card">
              <h2 className="card-title">
                <span>Çeviri Motoru Profili</span>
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
                  <div className="mode-desc">
                    %0 CPU yükü, 0 FPS kaybı, 20 dilde otomatik algılama.
                  </div>
                </button>

                <button
                  type="button"
                  className={`mode-option ${
                    config.translator_mode === "byok" ? "selected" : ""
                  }`}
                  onClick={() => setTranslatorMode("byok")}
                >
                  <div className="mode-title">
                    <span>Bağlamlı BYOK</span>
                    <span className="badge badge-accent">Manga / RPG</span>
                  </div>
                  <div className="mode-desc">
                    DeepL, Gemini, OpenAI veya yerel Ollama — son 5 diyaloğu hatırlayarak
                    en yüksek doğruluk.
                  </div>
                </button>

                <button
                  type="button"
                  className={`mode-option ${
                    config.translator_mode === "offline" ? "selected" : ""
                  }`}
                  onClick={() => setTranslatorMode("offline")}
                >
                  <div className="mode-title">
                    <span>Çevrimdışı ONNX</span>
                    <span className="badge">İnternetsiz</span>
                  </div>
                  <div className="mode-desc">
                    %100 yerel EN → TR modeli. Boşta RAM&apos;i otomatik boşaltır.
                  </div>
                </button>
              </div>
            </section>

            {/* BYOK Context-Aware Settings Card */}
            {config.translator_mode === "byok" && (
              <section className="card">
                <h2 className="card-title">
                  <span>Bağlamlı BYOK Yapılandırması</span>
                  <span
                    className={`badge ${
                      status.byok_key_status.has_key || !status.byok_key_status.key_required
                        ? "badge-success"
                        : "badge-warning"
                    }`}
                  >
                    {!status.byok_key_status.key_required
                      ? "Yerel Ollama (Anahtar Gerekmez)"
                      : status.byok_key_status.has_key
                        ? `Anahtar Kayıtlı (${status.byok_key_status.masked_hint ?? "••••"})`
                        : "API Anahtarı Gerekli"}
                  </span>
                </h2>

                <div className="settings-grid">
                  <div>
                    <label className="field-label" htmlFor="byok-provider">
                      Sağlayıcı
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
                      <option value="ollama">Yerel Ollama (Ücretsiz &amp; Offline)</option>
                    </select>
                  </div>

                  <div>
                    <label className="field-label" htmlFor="byok-model">
                      Model Adı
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
                        API Anahtarı (Yalnızca yerel secrets.json içine yazılır, arayüze geri
                        okunmaz)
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
                              ? `Mevcut anahtar: ${status.byok_key_status.masked_hint ?? "••••"} (değiştirmek için yenisini yazın)`
                              : "API anahtarınızı yapıştırın..."
                          }
                        />
                        <button
                          type="button"
                          className="btn btn-primary"
                          disabled={savingKey || !apiKeyDraft.trim()}
                          onClick={() => void handleSaveByokKey()}
                        >
                          <KeyRound size={14} />
                          <span>{savingKey ? "Kaydediliyor..." : "Kaydet"}</span>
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
                      <span>Diyalog Bağlam Penceresi (Manga/RPG Özne &amp; Ton Hafızası)</span>
                      <strong>
                        {config.byok_context_window === 0
                          ? "Kapalı"
                          : `Son ${config.byok_context_window} satır`}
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

            <section className="card">
              <h2 className="card-title">
                <span>Takip &amp; Yenileme Hızı (FPS Hedefi)</span>
                <span className="badge badge-accent">{config.target_fps} FPS</span>
              </h2>
              <div className="mode-grid">
                {[
                  {
                    fps: 60,
                    title: "60 FPS",
                    tag: "Tasarruf",
                    desc: "Standart 60 Hz monitörler ve eski/dahili GPU sistemler için dengeli takip.",
                  },
                  {
                    fps: 120,
                    title: "120 FPS",
                    tag: "Akıcı",
                    desc: "120 Hz ekranlarda yüksek akıcılıkla kaydırma kilidi.",
                  },
                  {
                    fps: 144,
                    title: "144 FPS",
                    tag: "Ultra Akıcı",
                    desc: "144 Hz oyun monitörlerinde sıfır gecikmeli Condvar uyandırmalı takip.",
                  },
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

            <section className="card">
              <h2 className="card-title">
                <span>Görünüm &amp; Takip İnce Ayarı</span>
              </h2>
              <div className="settings-grid">
                <div className="slider-row">
                  <div className="slider-header">
                    <span>Arka Plan Maske Opaklığı</span>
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
                    <span>Scroll Sonrası Tarama Beklemesi</span>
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
                    <span>Minimum Yazı Boyutu</span>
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
                    <span>Boşta ONNX Bellek Boşaltma</span>
                    <strong>
                      {config.idle_unload_secs === 0
                        ? "Kapalı"
                        : `${config.idle_unload_secs} sn`}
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
                    <div className="toggle-title">
                      Oyun / Düşük Donanım Önceliği (EcoQoS)
                    </div>
                    <div className="toggle-desc">
                      Arka plan iş parçacıklarını düşük öncelikte çalıştırarak FPS
                      düşüşünü önler.
                    </div>
                  </div>
                  <button
                    type="button"
                    role="switch"
                    aria-checked={config.low_impact_scheduling}
                    aria-label="EcoQoS düşük öncelik"
                    className={`switch ${config.low_impact_scheduling ? "on" : ""}`}
                    onClick={() =>
                      void persistConfig({
                        ...config,
                        low_impact_scheduling: !config.low_impact_scheduling,
                      })
                    }
                  />
                </div>

                <div className="toggle-row">
                  <div>
                    <div className="toggle-title">GPU Optik Akış Scroll Takibi</div>
                    <div className="toggle-desc">
                      Çok eski/dahili GPU&apos;larda kapatarak yalnızca DWM + pencere
                      takibini kullanabilirsiniz.
                    </div>
                  </div>
                  <button
                    type="button"
                    role="switch"
                    aria-checked={config.enable_gpu_optical_flow}
                    aria-label="GPU optik akış"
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

            {/* Multi-Monitor & Region Selector Card */}
            <section className="card">
              <h2 className="card-title">
                <span>Ekran (Monitör) &amp; Bölge Yakalama</span>
                <span className="badge">
                  {monitors.length} Monitör Algılandı
                </span>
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
                        <span>Monitör {mon.index + 1}</span>
                      </span>
                      {mon.is_primary && (
                        <span className="badge badge-success">Birincil</span>
                      )}
                    </div>
                    <div className="mode-desc">
                      {mon.width} × {mon.height} px • Konum ({mon.left}, {mon.top})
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
                  <span>Özel Bölge Seç (Ctrl+Alt+S)</span>
                </button>
                {status.active_region && (
                  <button
                    type="button"
                    className="btn"
                    onClick={() => void handleClearRegion()}
                  >
                    <Maximize2 size={14} />
                    <span>
                      Tam Ekrana Sıfırla ({Math.round(status.active_region.width)}×
                      {Math.round(status.active_region.height)})
                    </span>
                  </button>
                )}
              </div>
            </section>

            <section className="card">
              <h2 className="card-title">
                <span>Genel Klavye Kısayolları (Çakışmasız Ctrl+Alt)</span>
              </h2>
              <div className="kbd-grid">
                <div className="kbd-item">
                  <span>Çeviri Katmanını Aç / Kapat</span>
                  <kbd>Ctrl + Alt + T</kbd>
                </div>
                <div className="kbd-item">
                  <span>Özel Bölge Seç (Manga / Diyalog / Canlı Altyazı)</span>
                  <kbd>Ctrl + Alt + S</kbd>
                </div>
                <div className="kbd-item">
                  <span>Film &amp; Oyun Altyazı Modunu Aç / Kapat</span>
                  <kbd>Ctrl + Alt + G</kbd>
                </div>
                <div className="kbd-item">
                  <span>Takibi Duraklat / Devam Et</span>
                  <kbd>Ctrl + Alt + P</kbd>
                </div>
                <div className="kbd-item">
                  <span>Ekranı Zorla Yeniden Tara</span>
                  <kbd>Ctrl + Alt + R</kbd>
                </div>
                <div className="kbd-item">
                  <span>Çeviri Motorunu Durdur</span>
                  <kbd>Ctrl + Alt + Q</kbd>
                </div>
              </div>
            </section>
          </div>
        )}
      </main>
    </div>
  );
}
