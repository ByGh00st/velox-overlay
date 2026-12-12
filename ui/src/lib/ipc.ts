import { invoke } from "@tauri-apps/api/core";
import type {
  AppConfig,
  ByokKeyStatus,
  ByokProvider,
  CaptureRegion,
  EngineStatus,
  LanguageCatalog,
  MonitorDescriptor,
  PreviewTranslation,
} from "../types/ipc";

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
  getStatus: (): Promise<EngineStatus> => call<EngineStatus>("get_status"),
  getConfig: (): Promise<AppConfig> => call<AppConfig>("get_config"),
  saveConfig: (config: AppConfig): Promise<AppConfig> =>
    call<AppConfig>("save_config", { config }),
  startOverlay: (): Promise<EngineStatus> => call<EngineStatus>("start_overlay"),
  stopOverlay: (): Promise<EngineStatus> => call<EngineStatus>("stop_overlay"),
  toggleVisible: (): Promise<EngineStatus> => call<EngineStatus>("toggle_visible"),
  togglePaused: (): Promise<EngineStatus> => call<EngineStatus>("toggle_paused"),
  forceRescan: (): Promise<EngineStatus> => call<EngineStatus>("force_rescan"),
  getLanguages: (): Promise<LanguageCatalog> => call<LanguageCatalog>("get_languages"),
  translatePreview: (
    text: string,
    sourceLang?: string,
    targetLang?: string,
  ): Promise<PreviewTranslation> =>
    call<PreviewTranslation>("translate_preview", {
      text,
      sourceLang: sourceLang ?? null,
      targetLang: targetLang ?? null,
    }),
  downloadOfflineModel: (): Promise<string> =>
    call<string>("download_offline_model"),
  setupLocalEnglishToTurkish: (): Promise<EngineStatus> =>
    call<EngineStatus>("setup_local_english_to_turkish"),
  downloadPaddleOcr: (): Promise<string> => call<string>("download_paddle_ocr"),
  downloadMangaOcr: (): Promise<string> => call<string>("download_manga_ocr"),
  downloadWhisperModel: (): Promise<string> => call<string>("download_whisper_model"),
  setAutostart: (enabled: boolean): Promise<boolean> =>
    call<boolean>("set_autostart", { enabled }),
  getMonitors: (): Promise<MonitorDescriptor[]> =>
    call<MonitorDescriptor[]>("get_monitors"),
  selectCaptureRegion: (): Promise<CaptureRegion | null> =>
    call<CaptureRegion | null>("select_capture_region"),
  clearCaptureRegion: (): Promise<AppConfig> =>
    call<AppConfig>("clear_capture_region"),
  getByokStatus: (provider: ByokProvider): Promise<ByokKeyStatus> =>
    call<ByokKeyStatus>("get_byok_status", { provider }),
  saveByokKey: (provider: ByokProvider, apiKey: string): Promise<ByokKeyStatus> =>
    call<ByokKeyStatus>("save_byok_key", { provider, apiKey }),
};
