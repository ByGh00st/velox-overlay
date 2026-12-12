export type UiLang = "tr" | "en";

export interface UiStrings {
  brandSub: string;
  navOverview: string;
  navMedia: string;
  navLanguages: string;
  navSettings: string;
  themeDark: string;
  themeLight: string;
  uiLangToggle: string;
  statusReady: string;
  statusRunning: string;
  statusHidden: string;
  statusPaused: string;
  overviewTitle: string;
  overviewSub: string;
  badgeSubtitleMode: string;
  badgeMangaMode: string;
  badgeUltraLite: string;
  badgeOffline: string;
  badgeByok: string;
  heroStoppedDesc: string;
  regionSelecting: string;
  regionSelectBtn: string;
  regionSelectTitle: string;
  regionClearTitle: string;
  btnStart: string;
  btnStop: string;
  langPairTitle: string;
  offlinePairWarn: string;
  translationModesNote: string;
  switchToOnline: string;
  noLanguageResults: string;
  sourceLangLabel: string;
  targetLangLabel: string;
  swapLangTitle: string;
  quickTargetsLabel: string;
  subtitleModeTitle: string;
  subtitleModeDesc: string;
  mangaModeTitle: string;
  mangaModeDesc: string;
  metricRam: string;
  metricRamSub: string;
  metricBlocks: string;
  metricBlocksSub: string;
  metricCache: string;
  metricCacheSub: (hits: number, misses: number) => string;
  metricOcrNmt: string;
  previewTitle: string;
  previewPlaceholder: string;
  previewShortcut: string;
  previewBusy: string;
  previewRun: string;
  langsPageTitle: string;
  langsPageSub: string;
  winrtInstalledCount: (n: number) => string;
  ocrEngineTitle: string;
  ready: string;
  missing: string;
  winrtDesc: string;
  paddleDesc: string;
  mangaOcrDesc: string;
  supportedLangsTitle: (n: number) => string;
  searchLangPlaceholder: string;
  winrtInstalled: string;
  winrtMissing: string;
  setAsTarget: string;
  activeTarget: string;
  setAsSource: string;
  activeSource: string;
  copyCmdCopied: string;
  copyCmd: string;
  settingsTitle: string;
  settingsSub: string;
  interfaceLangTitle: string;
  interfaceLangDesc: string;
  translatorProfileTitle: string;
  ultraLiteDesc: string;
  byokDesc: string;
  offlineDesc: string;
  fpsTitle: string;
  tuningTitle: string;
  maskOpacity: string;
  settleDelay: string;
  minFontSize: string;
  idleUnload: string;
  offLabel: string;
  ecoQosTitle: string;
  ecoQosDesc: string;
  gpuFlowTitle: string;
  gpuFlowDesc: string;
  monitorsTitle: string;
  monitorsDetected: (n: number) => string;
  primaryBadge: string;
  resetFullscreen: string;
  hotkeysTitle: string;
  hkToggle: string;
  hkRegion: string;
  hkSubtitle: string;
  hkPause: string;
  hkRescan: string;
  hkQuit: string;
  hkHardShutdown: string;
  clipboardError: string;
  keySavedNotice: string;
  dlPaddleReady: (pack: string) => string;
  dlPaddleBusy: string;
  dlPaddleAction: (pack: string) => string;
  dlMangaReady: string;
  dlMangaBusy: string;
  dlMangaAction: string;
  dlOfflineReady: string;
  dlOfflineBusy: string;
  dlOfflineAction: string;
  localSetupTitle: string;
  localSetupDesc: string;
  localSetupAction: string;
  localSetupBusy: string;
  rateLimitedError: string;
  paddleModelUnavailable: string;
  byokMissingKeyError: string;
  useUltraLite: string;
  hideControlCenter: string;
  hidePanelHint: string;
  ocrDownloadPrompt: (engine: string) => string;
  confirmDownload: string;
  cancel: string;
  byokTitle: string;
  byokOllamaBadge: string;
  byokKeySavedBadge: (hint: string) => string;
  byokKeyRequiredBadge: string;
  byokProviderLabel: string;
  byokOllamaOption: string;
  byokModelLabel: string;
  byokKeyLabel: string;
  byokKeyExistingPlaceholder: (hint: string) => string;
  byokKeyPlaceholder: string;
  btnSaving: string;
  btnSave: string;
  byokContextLabel: string;
  byokContextLines: (n: number) => string;
  fps60Tag: string;
  fps60Desc: string;
  fps120Tag: string;
  fps120Desc: string;
  fps144Tag: string;
  fps144Desc: string;
  uiLangLabel: string;
  mediaPageTitle: string;
  mediaPageSub: string;
  audioModeTitle: string;
  audioModeDesc: string;
  audioLocalBadge: string;
  badgeAudioMode: string;
  dlWhisperReady: string;
  dlWhisperBusy: string;
  dlWhisperAction: string;
  autostartTitle: string;
  autostartDesc: string;
  hotkeyRecordHint: string;
  hotkeyListening: string;
  hotkeyResetBtn: string;
  hotkeyNeedMod: string;
  hkAudio: string;
  ollamaPresetsLabel: string;
  quickModeBarTitle: string;
}

const TR: UiStrings = {
  brandSub: "Çoklu Dil Ekran Çeviri",
  navOverview: "Genel Bakış",
  navMedia: "Film, Oyun & Ses",
  navLanguages: "Diller & OCR",
  navSettings: "Ayarlar & Kısayollar",
  themeDark: "Koyu Tema",
  themeLight: "Açık Tema",
  uiLangToggle: "Interface: English",
  statusReady: "Hazır",
  statusRunning: "Canlı Çeviri Aktif",
  statusHidden: "Katman Gizli",
  statusPaused: "Duraklatıldı",
  overviewTitle: "Genel Bakış",
  overviewSub:
    "Ekrandaki metinleri orijinal konumuna sabitleyerek seçtiğiniz hedef dile gerçek zamanlı çevirin.",
  badgeSubtitleMode: "Film & Oyun Altyazı Modu",
  badgeMangaMode: "Manga Dikey Modu",
  badgeUltraLite: "Ultra-Lite (<25 MB)",
  badgeOffline: "Çevrimdışı ONNX",
  badgeByok: "Bağlamlı BYOK",
  heroStoppedDesc:
    "Başlattığınızda pencereyi kapatsanız bile sistem tepsisinde WebView olmadan çalışır.",
  regionSelecting: "Bölge Seçiliyor...",
  regionSelectBtn: "Bölge Seç (Ctrl+Alt+S)",
  regionSelectTitle: "Ekranda çevrilecek özel dikdörtgen bölge seçin (Ctrl+Alt+S)",
  regionClearTitle: "Tam Ekrana Dön",
  btnStart: "Canlı Çeviriyi Başlat",
  btnStop: "Durdur",
  langPairTitle: "Dil Çifti (20 Dil — İstediğiniz Hedef Dili Seçin)",
  offlinePairWarn: "Çevrimdışı motor yalnızca İngilizce → Türkçe destekler. Seçtiğiniz dil için internetli çeviriye geçebilirsiniz.",
  translationModesNote: "Ultra-Lite internet bağlantısıyla 20 dili çevirir. Çevrimdışı ONNX yalnızca İngilizce → Türkçe çalışır. Hedef dili aşağıdan arayıp seçin.",
  switchToOnline: "İnternetli çeviriye geç",
  noLanguageResults: "Eşleşen dil bulunamadı.",
  sourceLangLabel: "Kaynak Dil (Ekrandaki Dil)",
  targetLangLabel: "Hedef Dil (Çevrilecek Dil)",
  swapLangTitle: "Kaynak ve hedef dili yer değiştir",
  quickTargetsLabel: "Hızlı Hedef Dil Seçimi:",
  subtitleModeTitle: "Film & Tam Ekran Oyun Altyazı Modu (Ctrl+Alt+G)",
  subtitleModeDesc:
    "Alt altyazı bandını 200 ms hızla tarar, kamera hareketinde takibi durdurmaz ve koyu sinema altlığı çizer. Altyazısız İngilizce video/oyunlarda Windows Canlı Altyazı (Win+Ctrl+L) ile birlikte kullanabilirsiniz.",
  mangaModeTitle: "Manga & Çizgi Roman Dikey Okuma Modu (Sağdan Sola)",
  mangaModeDesc:
    "Dikey Japonca/Çince konuşma balonlarını sağdan sola birleştirir ve hedef dildeki çeviri için balonu yatay olarak okunaklı genişletir.",
  metricRam: "Bellek (RAM)",
  metricRamSub: "Çalışma kümesi",
  metricBlocks: "Aktif Metin Kutusu",
  metricBlocksSub: "Ekrana kilitli",
  metricCache: "Önbellek İsabeti",
  metricCacheSub: (h, m) => `${h} isabet / ${m} yeni`,
  metricOcrNmt: "OCR / Çeviri",
  previewTitle: "Hızlı Çeviri Testi",
  previewPlaceholder: "Denemek istediğiniz herhangi bir dilde metin yazın...",
  previewShortcut: "Kısayol: Ctrl + Enter",
  previewBusy: "Çevriliyor...",
  previewRun: "Şimdi Çevir",
  langsPageTitle: "Diller & OCR Motorları",
  langsPageSub:
    "İstediğiniz herhangi bir dili kaynak veya hedef dil olarak tek tıkla seçin; standart uygulamalar için 11 ms WinRT OCR veya stilize oyun/manga fontları için PP-OCRv5 / MangaOCR kullanın.",
  winrtInstalledCount: (n) => `${n} WinRT OCR Kurulu`,
  ocrEngineTitle: "OCR Motoru Seçimi",
  ready: "Hazır",
  missing: "Yok",
  winrtDesc: "Web, PDF, IDE ve standart uygulamalar için 0 MB ek bellekli en hızlı motor.",
  paddleDesc:
    "Stilize oyun fontları ve çoklu alfabe için DBNet + SVTR ONNX. Model yoksa seçtiğinizde indirme onayı çıkar.",
  mangaOcrDesc:
    "Japonca manga balonları, yoğun furigana, fırça fontları ve screentone için özel ViT+BERT modeli (111 MB). Model yoksa seçtiğinizde indirme onayı çıkar.",
  supportedLangsTitle: (n) => `Desteklenen Diller (${n})`,
  searchLangPlaceholder: "Dil ara (ör. İngilizce, Almanca, Japonca)...",
  winrtInstalled: "WinRT Kurulu",
  winrtMissing: "WinRT Yok",
  setAsTarget: "Hedef Dil Yap",
  activeTarget: "Aktif Hedef",
  setAsSource: "Kaynak Yap",
  activeSource: "Aktif Kaynak",
  copyCmdCopied: "PowerShell Komutu Kopyalandı",
  copyCmd: "WinRT Kurulum Komutu",
  settingsTitle: "Performans & Ayarlar",
  settingsSub:
    "Uygulama dili, çeviri motoru, FPS hedefi ve düşük donanım optimizasyonlarını buradan yönetin.",
  interfaceLangTitle: "Uygulama Arayüz Dili",
  interfaceLangDesc:
    "Kontrol paneli menüleri ve overlay durum etiketlerinin görüntüleneceği dil (çeviri hedef dilinden bağımsızdır).",
  translatorProfileTitle: "Çeviri Motoru Profili",
  ultraLiteDesc: "%0 CPU yükü, 0 FPS kaybı, 20 dilde otomatik algılama ve hedef dil çevirisi.",
  byokDesc:
    "DeepL, Gemini, OpenAI veya yerel Ollama — son 5 diyaloğu hatırlayarak 20+ dilde en yüksek doğruluk.",
  offlineDesc: "%100 yerel EN → TR modeli. Boşta RAM'i otomatik boşaltır.",
  fpsTitle: "Takip & Yenileme Hızı (FPS Hedefi)",
  tuningTitle: "Görünüm & Takip İnce Ayarı",
  maskOpacity: "Arka Plan Maske Opaklığı",
  settleDelay: "Scroll Sonrası Tarama Beklemesi",
  minFontSize: "Minimum Yazı Boyutu",
  idleUnload: "Boşta ONNX Bellek Boşaltma",
  offLabel: "Kapalı",
  ecoQosTitle: "Oyun / Düşük Donanım Önceliği (EcoQoS)",
  ecoQosDesc:
    "Arka plan iş parçacıklarını düşük öncelikte çalıştırarak FPS düşüşünü önler.",
  gpuFlowTitle: "GPU Optik Akış Scroll Takibi",
  gpuFlowDesc:
    "Çok eski/dahili GPU'larda kapatarak yalnızca DWM + pencere takibini kullanabilirsiniz.",
  monitorsTitle: "Ekran (Monitör) & Bölge Yakalama",
  monitorsDetected: (n) => `${n} Monitör Algılandı`,
  primaryBadge: "Birincil",
  resetFullscreen: "Tam Ekrana Sıfırla",
  hotkeysTitle: "Genel Klavye Kısayolları (Çakışmasız Ctrl+Alt)",
  hkToggle: "Çeviri Katmanını Aç / Kapat",
  hkRegion: "Özel Bölge Seç (Manga / Diyalog / Canlı Altyazı)",
  hkSubtitle: "Film & Oyun Altyazı Modunu Aç / Kapat",
  hkPause: "Takibi Duraklat / Devam Et",
  hkRescan: "Ekranı Zorla Yeniden Tara",
  hkQuit: "Çeviri Motorunu Durdur",
  hkHardShutdown: "Acil Kapatma — Hard Shutdown (Anında Çıkış)",
  clipboardError: "Pano erişimi başarısız oldu; komutu manuel kopyalayabilirsiniz.",
  keySavedNotice: "Anahtar yerel dosyaya kaydedildi.",
  dlPaddleReady: (pack) => `PP-OCRv5 (${pack}) Kurulu`,
  dlPaddleBusy: "PP-OCRv5 İndiriliyor...",
  dlPaddleAction: (pack) => `PP-OCRv5 (${pack}) İndir ve Kullan`,
  dlMangaReady: "MangaOCR Furigana Kurulu",
  dlMangaBusy: "MangaOCR İndiriliyor (~111 MB)...",
  dlMangaAction: "MangaOCR İndir ve Kullan (~111 MB)",
  dlOfflineReady: "Çevrimdışı EN→TR Hazır",
  dlOfflineBusy: "Model İndiriliyor...",
  dlOfflineAction: "Çevrimdışı EN→TR İndir",
  localSetupTitle: "Tek Tık Yerel İngilizce → Türkçe Kurulum",
  localSetupDesc:
    "İngilizce OCR ve EN→TR çeviri modellerini indirir, eşleşen motorları seçer, katmanı başlatır ve bu paneli gizleyerek hedef ekranı açar. Google kotasına bağlı değildir.",
  localSetupAction: "Yerel Kur ve Başlat",
  localSetupBusy: "OCR ve çeviri modelleri indiriliyor...",
  rateLimitedError:
    "Google Translate istek sınırına ulaştı (HTTP 429). Biraz bekleyin veya bu sayfadaki tek tık yerel EN→TR kurulumunu kullanın.",
  paddleModelUnavailable:
    "PaddleOCR modeli kurulu değil; şu anda Windows OCR kullanılıyor. Modeli indirip etkinleştirin.",
  byokMissingKeyError:
    "BYOK çevirisi için API anahtarı gerekli. Anahtar girin veya anahtarsız Ultra-Lite çevirisine geçin.",
  useUltraLite: "Anahtarsız çeviriye geç",
  hideControlCenter: "Paneli Gizle ve Ekranı Çevir",
  hidePanelHint:
    "Kontrol paneli açıkken kendi penceresindeki yazılar taranmaz. Paneli gizleyin; tepsideki Velox simgesine tıklayarak geri açabilirsiniz.",
  ocrDownloadPrompt: (engine) => `${engine} bu cihazda kurulu değil. Model dosyalarını indirip bu OCR motorunu etkinleştireyim mi?`,
  confirmDownload: "İndir ve Etkinleştir",
  cancel: "Vazgeç",
  byokTitle: "Bağlamlı BYOK Yapılandırması",
  byokOllamaBadge: "Yerel Ollama (Anahtar Gerekmez)",
  byokKeySavedBadge: (hint) => `Anahtar Kayıtlı (${hint})`,
  byokKeyRequiredBadge: "API Anahtarı Gerekli",
  byokProviderLabel: "Sağlayıcı",
  byokOllamaOption: "Yerel Ollama (Ücretsiz & Offline)",
  byokModelLabel: "Model Adı",
  byokKeyLabel: "API Anahtarı (Yalnızca yerel secrets.json içine yazılır, arayüze geri okunmaz)",
  byokKeyExistingPlaceholder: (hint) => `Mevcut anahtar: ${hint} (değiştirmek için yenisini yazın)`,
  byokKeyPlaceholder: "API anahtarınızı yapıştırın...",
  btnSaving: "Kaydediliyor...",
  btnSave: "Kaydet",
  byokContextLabel: "Diyalog Bağlam Penceresi (Manga/RPG Özne & Ton Hafızası)",
  byokContextLines: (n) => `Son ${n} satır`,
  fps60Tag: "Tasarruf",
  fps60Desc: "Standart 60 Hz monitörler ve eski/dahili GPU sistemler için dengeli takip.",
  fps120Tag: "Akıcı",
  fps120Desc: "120 Hz ekranlarda yüksek akıcılıkla kaydırma kilidi.",
  fps144Tag: "Ultra Akıcı",
  fps144Desc: "144 Hz oyun monitörlerinde sıfır gecikmeli Condvar uyandırmalı takip.",
  uiLangLabel: "Arayüz Dili",
  mediaPageTitle: "Film, Oyun & Canlı Ses Çevirisi",
  mediaPageSub:
    "Tam ekran oyun altyazıları, altyazısız videolar için %100 yerel WASAPI + Whisper canlı ses yakalama, Manga dikey modu ve çoklu monitör kontrolleri.",
  audioModeTitle: "Canlı Sistem Sesi Altyazısı (WASAPI Loopback + Whisper ONNX)",
  audioModeDesc:
    "Hiç altyazısı olmayan İngilizce/Japonca/Almanca film, anime ve oyunların sistem sesini %100 yerel olarak yakalayıp anında seçili hedef dile çevirir. Ses bilgisayarınızdan asla dışarı çıkmaz.",
  audioLocalBadge: "%100 Yerel Ses STT (SHA-256)",
  badgeAudioMode: "Canlı Ses Çevirisi",
  dlWhisperReady: "Whisper-Tiny ONNX Kurulu (~98 MB)",
  dlWhisperBusy: "Whisper Ses Modeli İndiriliyor (~98 MB)...",
  dlWhisperAction: "Whisper Ses Modelini İndir (~98 MB)",
  autostartTitle: "Windows Açılışında Otomatik Başlat",
  autostartDesc:
    "Oturum açıldığında WebView açmadan sessizce sistem tepsisinde (--minimized) başlar ve canlı katmanı hazır tutar.",
  hotkeyRecordHint: "Değiştirmek için herhangi bir kısayol kutusuna tıklayıp yeni tuş kombinasyonuna basın.",
  hotkeyListening: "Tuşa basın (Ctrl/Alt/Shift + Harf)...",
  hotkeyResetBtn: "Varsayılanlara Sıfırla",
  hotkeyNeedMod: "Kısayol en az bir değiştirici tuş (Ctrl, Alt veya Shift) içermelidir.",
  hkAudio: "Canlı Sistem Sesi Altyazısını Aç / Kapat (WASAPI)",
  ollamaPresetsLabel: "1-Tık Yerel Ollama Offline Modelleri:",
  quickModeBarTitle: "Aktif Modlar",
};

const EN: UiStrings = {
  brandSub: "Multi-Language Screen Translator",
  navOverview: "Overview",
  navMedia: "Media, Games & Audio",
  navLanguages: "Languages & OCR",
  navSettings: "Settings & Hotkeys",
  themeDark: "Dark Theme",
  themeLight: "Light Theme",
  uiLangToggle: "Arayüz: Türkçe",
  statusReady: "Ready",
  statusRunning: "Live Overlay Active",
  statusHidden: "Overlay Hidden",
  statusPaused: "Paused",
  overviewTitle: "Overview",
  overviewSub:
    "Translate on-screen text directly in place into any of 19 target languages while locked to scrolling.",
  badgeSubtitleMode: "Movie & Game Subtitle Mode",
  badgeMangaMode: "Manga Vertical Mode",
  badgeUltraLite: "Ultra-Lite (<25 MB)",
  badgeOffline: "Offline ONNX",
  badgeByok: "Context BYOK",
  heroStoppedDesc:
    "Closing this window while running destroys WebView2 and keeps the native overlay in the system tray.",
  regionSelecting: "Selecting Region...",
  regionSelectBtn: "Select Region (Ctrl+Alt+S)",
  regionSelectTitle: "Select a custom screen region to translate (Ctrl+Alt+S)",
  regionClearTitle: "Reset to Full Screen",
  btnStart: "Start Live Overlay",
  btnStop: "Stop",
  langPairTitle: "Language Pair (20 Languages — Pick Any Target Language)",
  offlinePairWarn: "Offline mode only supports English → Turkish. You can switch to online translation for this language pair.",
  translationModesNote: "Ultra-Lite translates 20 languages with an internet connection. Offline ONNX supports English → Turkish only. Search or scroll below to choose a target language.",
  switchToOnline: "Switch to online translation",
  noLanguageResults: "No matching language found.",
  sourceLangLabel: "Source Language (On Screen)",
  targetLangLabel: "Target Language (Translate Into)",
  swapLangTitle: "Swap source and target languages",
  quickTargetsLabel: "Quick Target Language:",
  subtitleModeTitle: "Movie & Fullscreen Game Subtitle Mode (Ctrl+Alt+G)",
  subtitleModeDesc:
    "Polls the lower subtitle band every 200 ms, ignores camera pans, and uses a stable dark cinema backdrop. Pair with Windows Live Captions (Win+Ctrl+L) for subtitle-free audio.",
  mangaModeTitle: "Manga & Comic Vertical Reading Mode (Right-to-Left)",
  mangaModeDesc:
    "Clusters vertical Japanese/Chinese speech bubbles right-to-left and widens bubbles horizontally for readable translations.",
  metricRam: "Memory (RAM)",
  metricRamSub: "Working set",
  metricBlocks: "Active Text Boxes",
  metricBlocksSub: "Locked on screen",
  metricCache: "Cache Hit Rate",
  metricCacheSub: (h, m) => `${h} hits / ${m} new`,
  metricOcrNmt: "OCR / Translate",
  previewTitle: "Quick Translation Preview",
  previewPlaceholder: "Type text in any language to test your selected target language...",
  previewShortcut: "Shortcut: Ctrl + Enter",
  previewBusy: "Translating...",
  previewRun: "Translate Now",
  langsPageTitle: "Languages & OCR Engines",
  langsPageSub:
    "Pick any language as Source or Target in one click; choose 11 ms WinRT OCR for standard apps or PP-OCRv5 / MangaOCR for stylized game fonts and Japanese manga.",
  winrtInstalledCount: (n) => `${n} WinRT OCR Installed`,
  ocrEngineTitle: "OCR Engine Selection",
  ready: "Ready",
  missing: "Not Downloaded",
  winrtDesc: "Fastest 0 MB extra-RAM engine for web, PDFs, IDEs, and crisp subtitles.",
  paddleDesc:
    "Local DBNet + SVTR ONNX for stylized game fonts and multiple scripts. If missing, selecting it asks before downloading.",
  mangaOcrDesc:
    "Dedicated ViT+BERT model trained for Japanese manga furigana, brush fonts, and screentones (111 MB). If missing, selecting it asks before downloading.",
  supportedLangsTitle: (n) => `Supported Languages (${n})`,
  searchLangPlaceholder: "Search language (e.g. English, German, Japanese)...",
  winrtInstalled: "WinRT Ready",
  winrtMissing: "WinRT Missing",
  setAsTarget: "Set Target",
  activeTarget: "Active Target",
  setAsSource: "Set Source",
  activeSource: "Active Source",
  copyCmdCopied: "PowerShell Command Copied",
  copyCmd: "Copy WinRT Install Cmd",
  settingsTitle: "Performance & Settings",
  settingsSub:
    "Configure app interface language, translation engine, FPS target, and low-spec PC optimizations.",
  interfaceLangTitle: "Application Interface Language",
  interfaceLangDesc:
    "Display language for the Control Center UI and overlay status pills (independent from your translation target language).",
  translatorProfileTitle: "Translation Engine Profile",
  ultraLiteDesc: "0% CPU burst, 0 FPS loss, 20-language auto-detect and any-to-any translation.",
  byokDesc:
    "DeepL, Gemini, OpenAI, or local Ollama — remembers prior dialogue lines for highest prose quality.",
  offlineDesc: "100% local EN → TR ONNX model with automatic idle RAM unload.",
  fpsTitle: "Tracking & Refresh Rate (Target FPS)",
  tuningTitle: "Appearance & Tracking Fine-Tuning",
  maskOpacity: "Backdrop Mask Opacity",
  settleDelay: "Post-Scroll Scan Settle Delay",
  minFontSize: "Minimum Font Size",
  idleUnload: "Idle ONNX RAM Auto-Unload",
  offLabel: "Off",
  ecoQosTitle: "Game / Low-Spec Priority (EcoQoS)",
  ecoQosDesc:
    "Runs background worker threads at BELOW_NORMAL EcoQoS to protect game FPS.",
  gpuFlowTitle: "GPU Optical Flow Scroll Tracking",
  gpuFlowDesc:
    "Disable on very old/integrated GPUs to rely strictly on DWM and WinEvent tracking.",
  monitorsTitle: "Display (Monitor) & Region Capture",
  monitorsDetected: (n) => `${n} Monitor(s) Detected`,
  primaryBadge: "Primary",
  resetFullscreen: "Reset to Full Screen",
  hotkeysTitle: "Global Keyboard Shortcuts (Conflict-Free Ctrl+Alt)",
  hkToggle: "Toggle Overlay Visibility",
  hkRegion: "Select Custom Region (Manga / Dialogue / Live Captions)",
  hkSubtitle: "Toggle Movie & Game Subtitle Mode",
  hkPause: "Pause / Resume Tracking",
  hkRescan: "Force Full-Screen Rescan",
  hkQuit: "Stop Overlay Engine",
  hkHardShutdown: "Hard Shutdown (Instant Emergency Exit)",
  clipboardError: "Clipboard access failed; you can copy the command manually.",
  keySavedNotice: "API key saved to the local file.",
  dlPaddleReady: (pack) => `PP-OCRv5 (${pack}) Installed`,
  dlPaddleBusy: "Downloading PP-OCRv5...",
  dlPaddleAction: (pack) => `Download & Use PP-OCRv5 (${pack})`,
  dlMangaReady: "MangaOCR Furigana Installed",
  dlMangaBusy: "Downloading MangaOCR (~111 MB)...",
  dlMangaAction: "Download & Use MangaOCR (~111 MB)",
  dlOfflineReady: "Offline EN→TR Ready",
  dlOfflineBusy: "Downloading Model...",
  dlOfflineAction: "Download Offline EN→TR",
  localSetupTitle: "One-Click Local English → Turkish Setup",
  localSetupDesc:
    "Downloads English OCR and EN→TR models, selects the matching local engines, starts the overlay, and hides this panel to expose the screen. No Google Translate quota required.",
  localSetupAction: "Set Up Locally & Start",
  localSetupBusy: "Downloading OCR and translation models...",
  rateLimitedError:
    "Google Translate rate-limited this request (HTTP 429). Wait a moment or use the one-click local EN→TR setup on this page.",
  paddleModelUnavailable:
    "The PaddleOCR model is not installed; Windows OCR is active as a fallback. Download and enable the model.",
  byokMissingKeyError:
    "BYOK translation needs an API key. Enter one or switch to key-free Ultra-Lite translation.",
  useUltraLite: "Switch to key-free translation",
  hideControlCenter: "Hide Panel & Translate Screen",
  hidePanelHint:
    "Text inside the Control Center is excluded from capture. Hide this panel; click the Velox tray icon to reopen it.",
  ocrDownloadPrompt: (engine) => `${engine} is not installed. Download the model files and enable this OCR engine?`,
  confirmDownload: "Download & Enable",
  cancel: "Cancel",
  byokTitle: "Context-Aware BYOK Configuration",
  byokOllamaBadge: "Local Ollama (No Key Required)",
  byokKeySavedBadge: (hint) => `Key Saved (${hint})`,
  byokKeyRequiredBadge: "API Key Required",
  byokProviderLabel: "Provider",
  byokOllamaOption: "Local Ollama (Free & Offline)",
  byokModelLabel: "Model Name",
  byokKeyLabel: "API Key (Write-only into local secrets.json; never echoed back over IPC)",
  byokKeyExistingPlaceholder: (hint) => `Saved key: ${hint} (type a new key to replace)`,
  byokKeyPlaceholder: "Paste your API key...",
  btnSaving: "Saving...",
  btnSave: "Save",
  byokContextLabel: "Rolling Dialogue Context Window (Manga/RPG Pronoun & Tone Memory)",
  byokContextLines: (n) => `Last ${n} lines`,
  fps60Tag: "Balanced",
  fps60Desc: "Balanced scroll tracking for 60 Hz monitors and integrated/older GPUs.",
  fps120Tag: "Smooth",
  fps120Desc: "High-fluidity scroll locking tuned for 120 Hz displays.",
  fps144Tag: "Ultra Smooth",
  fps144Desc: "Zero-latency Condvar-driven tracking for 144 Hz gaming monitors.",
  uiLangLabel: "UI Language",
  mediaPageTitle: "Movies, Games & Live Audio",
  mediaPageSub:
    "Fullscreen game/movie subtitle band tracking, 100% local WASAPI + Whisper live system audio captions, Manga vertical RTL mode, and multi-monitor region lock.",
  audioModeTitle: "Live System Audio Captions (WASAPI Loopback + Whisper ONNX)",
  audioModeDesc:
    "Captures desktop audio from subtitle-free movies, anime, or games 100% locally via WASAPI Loopback + Whisper-Tiny ONNX and translates speech into your target language in real time.",
  audioLocalBadge: "100% Local Audio STT (SHA-256)",
  badgeAudioMode: "Live Audio Captions",
  dlWhisperReady: "Whisper-Tiny ONNX Installed (~98 MB)",
  dlWhisperBusy: "Downloading Whisper Model (~98 MB)...",
  dlWhisperAction: "Download Whisper Model (~98 MB)",
  autostartTitle: "Launch on Windows Startup",
  autostartDesc:
    "Starts silently in the system tray (--minimized, zero WebView RAM) when you sign in to Windows.",
  hotkeyRecordHint: "Click any shortcut pill and press a new modifier + key combination to rebind.",
  hotkeyListening: "Press keys (Ctrl/Alt/Shift + Key)...",
  hotkeyResetBtn: "Reset Defaults",
  hotkeyNeedMod: "Shortcuts must include at least one modifier (Ctrl, Alt, or Shift).",
  hkAudio: "Toggle Live System Audio Captions (WASAPI)",
  ollamaPresetsLabel: "1-Click Local Offline Ollama Presets:",
  quickModeBarTitle: "Active Modes",
};

export function getUiStrings(lang: UiLang): UiStrings {
  return lang === "en" ? EN : TR;
}

export const QUICK_TARGET_CODES: readonly string[] = [
  "tr",
  "en",
  "de",
  "es",
  "fr",
  "ja",
  "ru",
  "ko",
  "zh-CN",
  "ar",
];
