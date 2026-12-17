import { invoke } from "@tauri-apps/api/core";
import { listen, type UnlistenFn } from "@tauri-apps/api/event";
import type {
  AppConfig,
  AudioDeviceInfo,
  AudioTargetWindow,
  AutoTuneResult,
  ByokKeyStatus,
  ByokProvider,
  CaptureRegion,
  DownloadProgressEvent,
  EngineStatus,
  HardwareProfile,
  LanguageCatalog,
  MonitorDescriptor,
  OfflinePairInfo,
  PreviewTranslation,
} from "../types/ipc";
import { browserFallbackApi } from "./browserFallback";

export function isTauriRuntime(): boolean {
  return typeof window !== "undefined" && "__TAURI_INTERNALS__" in window;
}

function formatError(err: unknown): Error {
  if (err instanceof Error) return err;
  if (typeof err === "string") return new Error(err);
  return new Error("Beklenmeyen bir IPC hatası oluştu.");
}

async function call<T>(cmd: string, args?: Record<string, unknown>): Promise<T> {
  try {
    return await invoke<T>(cmd, args);
  } catch (err: unknown) {
    throw formatError(err);
  }
}

export const veloxApi = {
  getStatus: (): Promise<EngineStatus> =>
    isTauriRuntime() ? call<EngineStatus>("get_status") : browserFallbackApi.getStatus(),
  getConfig: (): Promise<AppConfig> =>
    isTauriRuntime() ? call<AppConfig>("get_config") : browserFallbackApi.getConfig(),
  saveConfig: (config: AppConfig): Promise<AppConfig> =>
    isTauriRuntime() ? call<AppConfig>("save_config", { config }) : browserFallbackApi.saveConfig(config),
  startOverlay: (): Promise<EngineStatus> =>
    isTauriRuntime() ? call<EngineStatus>("start_overlay") : browserFallbackApi.startOverlay(),
  stopOverlay: (): Promise<EngineStatus> =>
    isTauriRuntime() ? call<EngineStatus>("stop_overlay") : browserFallbackApi.stopOverlay(),
  useOnlineFallbackForSession: (): Promise<EngineStatus> =>
    isTauriRuntime()
      ? call<EngineStatus>("use_online_fallback_for_session")
      : browserFallbackApi.useOnlineFallbackForSession(),
  toggleVisible: (): Promise<EngineStatus> =>
    isTauriRuntime() ? call<EngineStatus>("toggle_visible") : browserFallbackApi.toggleVisible(),
  togglePaused: (): Promise<EngineStatus> =>
    isTauriRuntime() ? call<EngineStatus>("toggle_paused") : browserFallbackApi.togglePaused(),
  forceRescan: (): Promise<EngineStatus> =>
    isTauriRuntime() ? call<EngineStatus>("force_rescan") : browserFallbackApi.forceRescan(),
  getLanguages: (): Promise<LanguageCatalog> =>
    isTauriRuntime() ? call<LanguageCatalog>("get_languages") : browserFallbackApi.getLanguages(),
  translatePreview: (
    text: string,
    sourceLang?: string,
    targetLang?: string,
  ): Promise<PreviewTranslation> =>
    isTauriRuntime()
      ? call<PreviewTranslation>("translate_preview", {
          text,
          sourceLang: sourceLang ?? null,
          targetLang: targetLang ?? null,
        })
      : browserFallbackApi.translatePreview(text, sourceLang, targetLang),
  downloadOfflineModel: (): Promise<string> =>
    isTauriRuntime()
      ? call<string>("download_offline_model")
      : browserFallbackApi.downloadOfflineModel(),
  listOfflinePairs: (): Promise<OfflinePairInfo[]> =>
    isTauriRuntime()
      ? call<OfflinePairInfo[]>("list_offline_pairs")
      : browserFallbackApi.listOfflinePairs(),
  downloadOfflinePair: (pairId: string): Promise<OfflinePairInfo> =>
    isTauriRuntime()
      ? call<OfflinePairInfo>("download_offline_pair", { pairId })
      : browserFallbackApi.downloadOfflinePair(pairId),
  deleteOfflinePair: (pairId: string): Promise<boolean> =>
    isTauriRuntime()
      ? call<boolean>("delete_offline_pair", { pairId })
      : browserFallbackApi.deleteOfflinePair(pairId),
  onOfflinePackProgress: (
    handler: (ev: DownloadProgressEvent) => void,
  ): Promise<UnlistenFn> => {
    if (!isTauriRuntime()) {
      return Promise.resolve(() => {});
    }
    return listen<DownloadProgressEvent>("offline-pack-progress", (e) => {
      handler(e.payload);
    });
  },
  setupLocalEnglishToTurkish: (): Promise<EngineStatus> =>
    isTauriRuntime()
      ? call<EngineStatus>("setup_local_english_to_turkish")
      : browserFallbackApi.setupLocalEnglishToTurkish(),
  downloadPaddleOcr: (): Promise<string> =>
    isTauriRuntime() ? call<string>("download_paddle_ocr") : browserFallbackApi.downloadPaddleOcr(),
  installLanguagePack: (langCode: string): Promise<string> =>
    isTauriRuntime()
      ? call<string>("install_language_pack", { langCode })
      : browserFallbackApi.installLanguagePack(langCode),
  downloadMangaOcr: (): Promise<string> =>
    isTauriRuntime() ? call<string>("download_manga_ocr") : browserFallbackApi.downloadMangaOcr(),
  downloadWhisperModel: (): Promise<string> =>
    isTauriRuntime()
      ? call<string>("download_whisper_model")
      : browserFallbackApi.downloadWhisperModel(),
  deleteWhisperModel: (): Promise<boolean> =>
    isTauriRuntime()
      ? call<boolean>("delete_whisper_model")
      : browserFallbackApi.deleteWhisperModel(),
  getAudioDevices: (): Promise<AudioDeviceInfo[]> =>
    isTauriRuntime()
      ? call<AudioDeviceInfo[]>("get_audio_devices")
      : browserFallbackApi.getAudioDevices(),
  getAudioWindows: (): Promise<AudioTargetWindow[]> =>
    isTauriRuntime()
      ? call<AudioTargetWindow[]>("get_audio_windows")
      : browserFallbackApi.getAudioWindows(),
  setAutostart: (enabled: boolean): Promise<boolean> =>
    isTauriRuntime()
      ? call<boolean>("set_autostart", { enabled })
      : browserFallbackApi.setAutostart(enabled),
  getMonitors: (): Promise<MonitorDescriptor[]> =>
    isTauriRuntime() ? call<MonitorDescriptor[]>("get_monitors") : browserFallbackApi.getMonitors(),
  getHardwareProfile: (): Promise<HardwareProfile> =>
    isTauriRuntime()
      ? call<HardwareProfile>("get_hardware_profile")
      : browserFallbackApi.getHardwareProfile(),
  autoTuneHardware: (): Promise<AutoTuneResult> =>
    isTauriRuntime()
      ? call<AutoTuneResult>("auto_tune_hardware")
      : browserFallbackApi.autoTuneHardware(),
  selectCaptureRegion: (): Promise<CaptureRegion | null> =>
    isTauriRuntime()
      ? call<CaptureRegion | null>("select_capture_region")
      : browserFallbackApi.selectCaptureRegion(),
  clearCaptureRegion: (): Promise<AppConfig> =>
    isTauriRuntime()
      ? call<AppConfig>("clear_capture_region")
      : browserFallbackApi.clearCaptureRegion(),
  getByokStatus: (provider: ByokProvider): Promise<ByokKeyStatus> =>
    isTauriRuntime()
      ? call<ByokKeyStatus>("get_byok_status", { provider })
      : browserFallbackApi.getByokStatus(provider),
  saveByokKey: (provider: ByokProvider, apiKey: string): Promise<ByokKeyStatus> =>
    isTauriRuntime()
      ? call<ByokKeyStatus>("save_byok_key", { provider, apiKey })
      : browserFallbackApi.saveByokKey(provider, apiKey),
};
