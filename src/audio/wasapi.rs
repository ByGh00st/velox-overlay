use std::collections::HashMap;
use std::mem::{ManuallyDrop, size_of};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::thread;
use std::time::Duration;

use crossbeam_channel::{Sender, bounded};
use serde::Serialize;
use windows::Win32::Foundation::{CloseHandle, HWND, LPARAM, PROPERTYKEY};
use windows::Win32::Media::Audio::{
    AUDCLNT_BUFFERFLAGS_SILENT, AUDCLNT_SHAREMODE_SHARED, AUDCLNT_STREAMFLAGS_AUTOCONVERTPCM,
    AUDCLNT_STREAMFLAGS_LOOPBACK, AUDCLNT_STREAMFLAGS_SRC_DEFAULT_QUALITY,
    AUDIOCLIENT_ACTIVATION_PARAMS, AUDIOCLIENT_ACTIVATION_PARAMS_0,
    AUDIOCLIENT_ACTIVATION_TYPE_PROCESS_LOOPBACK, AUDIOCLIENT_PROCESS_LOOPBACK_PARAMS,
    ActivateAudioInterfaceAsync, DEVICE_STATE_ACTIVE, IActivateAudioInterfaceAsyncOperation,
    IActivateAudioInterfaceCompletionHandler, IActivateAudioInterfaceCompletionHandler_Impl,
    IAudioCaptureClient, IAudioClient, IMMDevice, IMMDeviceEnumerator, MMDeviceEnumerator,
    PROCESS_LOOPBACK_MODE_INCLUDE_TARGET_PROCESS_TREE, VIRTUAL_AUDIO_DEVICE_PROCESS_LOOPBACK,
    WAVEFORMATEX, WAVEFORMATEXTENSIBLE, eConsole, eRender,
};
use windows::Win32::System::Com::StructuredStorage::{
    PROPVARIANT, PROPVARIANT_0, PROPVARIANT_0_0, PROPVARIANT_0_0_0,
};
use windows::Win32::System::Com::{
    BLOB, CLSCTX_ALL, COINIT_MULTITHREADED, CoCreateInstance, CoInitializeEx, CoTaskMemFree,
    CoUninitialize, IAgileObject, IAgileObject_Impl, STGM_READ,
};
use windows::Win32::System::Threading::{
    GetCurrentProcessId, OpenProcess, PROCESS_NAME_WIN32, PROCESS_QUERY_LIMITED_INFORMATION,
    QueryFullProcessImageNameW,
};
use windows::Win32::System::Variant::VT_BLOB;
use windows::Win32::UI::WindowsAndMessaging::{
    EnumWindows, GetClassNameW, GetWindowTextW, GetWindowThreadProcessId, IsWindowVisible,
};
use windows::core::{BOOL, GUID, HSTRING, Interface, PWSTR, Ref, implement};

use crate::audio::mel::{SAMPLE_RATE, compute_rms, downsample_to_16k_mono};
use crate::error::AppError;

/// Standard `PKEY_Device_FriendlyName` (`{A45C254E-DF1C-4EFD-8020-67D146A850E0}`, pid `14`).
const PKEY_DEVICE_FRIENDLY_NAME: PROPERTYKEY = PROPERTYKEY {
    fmtid: GUID::from_u128(0xa45c254e_df1c_4efd_8020_67d146a850e0),
    pid: 14,
};

#[derive(Debug, Clone, Serialize)]
pub struct AudioTargetWindow {
    pub pid: u32,
    pub hwnd: isize,
    pub process_name: String,
    pub title: String,
}

/// Enumerates visible, titled desktop windows (excluding Velox itself and shell chrome) grouped
/// cleanly by PID so users can isolate live audio captions to a single browser, media player,
/// or game while completely muting Discord and other background apps.
pub fn list_audio_target_windows() -> Vec<AudioTargetWindow> {
    struct EnumCtx {
        self_pid: u32,
        by_pid: HashMap<u32, AudioTargetWindow>,
    }

    unsafe extern "system" fn enum_proc(hwnd: HWND, lparam: LPARAM) -> BOOL {
        // SAFETY: `lparam` points to the stack-pinned `EnumCtx` for the duration of `EnumWindows`.
        let ctx = unsafe { &mut *(lparam.0 as *mut EnumCtx) };
        // SAFETY: Read-only Win32 window queries on enumerated `hwnd`.
        unsafe {
            if !IsWindowVisible(hwnd).as_bool() {
                return BOOL(1);
            }
            let mut pid = 0u32;
            GetWindowThreadProcessId(hwnd, Some(&mut pid));
            if pid == 0 || pid == ctx.self_pid {
                return BOOL(1);
            }
            let mut title_buf = [0u16; 256];
            let title_len = GetWindowTextW(hwnd, &mut title_buf).max(0) as usize;
            if title_len == 0 {
                return BOOL(1);
            }
            let title = String::from_utf16_lossy(&title_buf[..title_len.min(title_buf.len())])
                .trim()
                .to_string();
            if title.is_empty() || title.eq_ignore_ascii_case("Velox Overlay") {
                return BOOL(1);
            }
            let mut class_buf = [0u16; 64];
            let class_len = GetClassNameW(hwnd, &mut class_buf).max(0) as usize;
            let class_name = String::from_utf16_lossy(&class_buf[..class_len.min(class_buf.len())]);
            if matches!(
                class_name.as_str(),
                "Progman" | "WorkerW" | "Shell_TrayWnd" | "Shell_SecondaryTrayWnd"
            ) {
                return BOOL(1);
            }
            let process_name = query_process_basename(pid).unwrap_or_else(|| format!("PID {pid}"));
            let replace = ctx
                .by_pid
                .get(&pid)
                .is_none_or(|prev| title.len() > prev.title.len());
            if replace {
                ctx.by_pid.insert(
                    pid,
                    AudioTargetWindow {
                        pid,
                        hwnd: hwnd.0 as isize,
                        process_name,
                        title,
                    },
                );
            }
        }
        BOOL(1)
    }

    // SAFETY: `GetCurrentProcessId` is always safe; `ctx` outlives `EnumWindows`.
    let self_pid = unsafe { GetCurrentProcessId() };
    let mut ctx = EnumCtx {
        self_pid,
        by_pid: HashMap::new(),
    };
    // SAFETY: Synchronous callback with valid pointer to `ctx`.
    unsafe {
        let _ = EnumWindows(Some(enum_proc), LPARAM((&mut ctx as *mut EnumCtx) as isize));
    }

    let mut windows_list: Vec<AudioTargetWindow> = ctx.by_pid.into_values().collect();
    windows_list.sort_by(|a, b| {
        a.process_name
            .to_ascii_lowercase()
            .cmp(&b.process_name.to_ascii_lowercase())
            .then_with(|| a.title.cmp(&b.title))
    });
    windows_list
}

fn query_process_basename(pid: u32) -> Option<String> {
    // SAFETY: Read-only limited process query with deterministic `CloseHandle`.
    unsafe {
        let handle = OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, false, pid).ok()?;
        let mut buf = [0u16; 260];
        let mut len = buf.len() as u32;
        let ok = QueryFullProcessImageNameW(
            handle,
            PROCESS_NAME_WIN32,
            PWSTR(buf.as_mut_ptr()),
            &mut len,
        )
        .is_ok();
        let _ = CloseHandle(handle);
        if !ok || len == 0 {
            return None;
        }
        let full = String::from_utf16_lossy(&buf[..(len as usize).min(buf.len())]);
        let base = full.rsplit(['\\', '/']).next().unwrap_or(&full);
        let stem = base
            .strip_suffix(".exe")
            .or_else(|| base.strip_suffix(".EXE"))
            .unwrap_or(base);
        Some(stem.to_string())
    }
}

#[implement(IActivateAudioInterfaceCompletionHandler, IAgileObject)]
struct ProcessLoopbackHandler {
    done_tx: Sender<()>,
}

impl IAgileObject_Impl for ProcessLoopbackHandler_Impl {}

impl IActivateAudioInterfaceCompletionHandler_Impl for ProcessLoopbackHandler_Impl {
    fn ActivateCompleted(
        &self,
        _activateoperation: Ref<IActivateAudioInterfaceAsyncOperation>,
    ) -> windows::core::Result<()> {
        let _ = self.done_tx.try_send(());
        Ok(())
    }
}

/// Activates a Windows 10 (Build 19041+) / Windows 11 **Process-Tree Isolated** WASAPI loopback
/// client (`PROCESS_LOOPBACK_MODE_INCLUDE_TARGET_PROCESS_TREE`) capturing ONLY `target_pid` and
/// its child audio processes (e.g. Chromium Audio Service) directly as 16 kHz mono float32.
unsafe fn activate_process_loopback_client(
    target_pid: u32,
) -> Result<(IAudioClient, IAudioCaptureClient, usize, u32, SampleFormat), AppError> {
    let mut act_params = AUDIOCLIENT_ACTIVATION_PARAMS {
        ActivationType: AUDIOCLIENT_ACTIVATION_TYPE_PROCESS_LOOPBACK,
        Anonymous: AUDIOCLIENT_ACTIVATION_PARAMS_0 {
            ProcessLoopbackParams: AUDIOCLIENT_PROCESS_LOOPBACK_PARAMS {
                TargetProcessId: target_pid,
                ProcessLoopbackMode: PROCESS_LOOPBACK_MODE_INCLUDE_TARGET_PROCESS_TREE,
            },
        },
    };
    // Wrap in `ManuallyDrop` so `PROPVARIANT::drop` never invokes `PropVariantClear` /
    // `CoTaskMemFree` on our stack-pinned `act_params` pointer.
    let prop = ManuallyDrop::new(PROPVARIANT {
        Anonymous: PROPVARIANT_0 {
            Anonymous: ManuallyDrop::new(PROPVARIANT_0_0 {
                vt: VT_BLOB,
                wReserved1: 0,
                wReserved2: 0,
                wReserved3: 0,
                Anonymous: PROPVARIANT_0_0_0 {
                    blob: BLOB {
                        cbSize: size_of::<AUDIOCLIENT_ACTIVATION_PARAMS>() as u32,
                        pBlobData: (&mut act_params as *mut AUDIOCLIENT_ACTIVATION_PARAMS).cast(),
                    },
                },
            }),
        },
    });

    let (done_tx, done_rx) = bounded::<()>(1);
    let handler: IActivateAudioInterfaceCompletionHandler =
        ProcessLoopbackHandler { done_tx }.into();

    // SAFETY: `prop` and `act_params` remain alive until `done_rx.recv_timeout` completes and `op`
    // returns its result; `handler` implements `IActivateAudioInterfaceCompletionHandler` + `IAgileObject`.
    let op = unsafe {
        ActivateAudioInterfaceAsync(
            VIRTUAL_AUDIO_DEVICE_PROCESS_LOOPBACK,
            &IAudioClient::IID,
            Some(&*prop as *const PROPVARIANT),
            &handler,
        )
        .map_err(|e| AppError::Config(format!("ActivateAudioInterfaceAsync failed: {e}")))?
    };

    done_rx
        .recv_timeout(Duration::from_secs(5))
        .map_err(|_| AppError::Config("Process loopback activation timed out".into()))?;

    let mut activate_hr = windows::core::HRESULT(0);
    let mut activated_iface = None;
    // SAFETY: `op` has completed as signaled by `ActivateCompleted`.
    unsafe {
        op.GetActivateResult(&mut activate_hr, &mut activated_iface)
            .map_err(|e| AppError::Config(format!("GetActivateResult failed: {e}")))?;
    }
    if activate_hr.is_err() {
        return Err(AppError::Config(format!(
            "Process loopback activation HRESULT: {activate_hr:?}"
        )));
    }
    let audio_client: IAudioClient = activated_iface
        .ok_or_else(|| AppError::Config("Process loopback returned null interface".into()))?
        .cast()
        .map_err(|e| AppError::Config(format!("IAudioClient cast failed: {e}")))?;

    // `VIRTUAL_AUDIO_DEVICE_PROCESS_LOOPBACK` does not support `GetMixFormat()`; request
    // native 16 kHz mono IEEE Float32 directly via CoreAudio AUTOCONVERTPCM for Whisper.
    let wf = WAVEFORMATEX {
        wFormatTag: WAVE_FORMAT_IEEE_FLOAT,
        nChannels: 1,
        nSamplesPerSec: SAMPLE_RATE as u32,
        nAvgBytesPerSec: (SAMPLE_RATE as u32) * 4,
        nBlockAlign: 4,
        wBitsPerSample: 32,
        cbSize: 0,
    };

    // SAFETY: `audio_client` is a valid activated process-loopback `IAudioClient` and `wf` is a
    // valid 16 kHz mono IEEE Float32 format with `AUTOCONVERTPCM | SRC_DEFAULT_QUALITY`.
    unsafe {
        audio_client
            .Initialize(
                AUDCLNT_SHAREMODE_SHARED,
                AUDCLNT_STREAMFLAGS_LOOPBACK
                    | AUDCLNT_STREAMFLAGS_AUTOCONVERTPCM
                    | AUDCLNT_STREAMFLAGS_SRC_DEFAULT_QUALITY,
                1_000_000, // 100 ms buffer
                0,
                &wf,
                None,
            )
            .map_err(|e| AppError::Config(format!("Process loopback Initialize failed: {e}")))?;
        let capture_client: IAudioCaptureClient = audio_client
            .GetService()
            .map_err(|e| AppError::Config(format!("Process loopback GetService failed: {e}")))?;
        audio_client
            .Start()
            .map_err(|e| AppError::Config(format!("Process loopback Start failed: {e}")))?;
        Ok((
            audio_client,
            capture_client,
            1usize,
            SAMPLE_RATE as u32,
            SampleFormat::Float32,
        ))
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct AudioDeviceInfo {
    pub id: String,
    pub name: String,
    pub is_default: bool,
}

/// Enumerates all active Windows audio output (`eRender`) endpoints for WASAPI loopback capture.
pub fn list_render_audio_devices() -> Vec<AudioDeviceInfo> {
    // SAFETY: Standard read-only CoreAudio endpoint enumeration with balanced COM init.
    unsafe {
        let com_hr = CoInitializeEx(None, COINIT_MULTITHREADED);
        let need_uninit = com_hr.is_ok();
        let devices = list_render_audio_devices_inner();
        if need_uninit {
            CoUninitialize();
        }
        devices
    }
}

unsafe fn read_device_id(dev: &IMMDevice) -> Option<String> {
    // SAFETY: Caller holds a valid `IMMDevice`; returned PWSTR is freed via `CoTaskMemFree`.
    unsafe {
        let pwstr = dev.GetId().ok()?;
        let id = pwstr.to_string().ok();
        CoTaskMemFree(Some(pwstr.0.cast()));
        id
    }
}

unsafe fn read_device_friendly_name(dev: &IMMDevice) -> Option<String> {
    // SAFETY: Read-only property store query for `PKEY_Device_FriendlyName` on valid `IMMDevice`.
    unsafe {
        let store = dev.OpenPropertyStore(STGM_READ).ok()?;
        let prop = store.GetValue(&PKEY_DEVICE_FRIENDLY_NAME).ok()?;
        let name = prop.to_string();
        let trimmed = name.trim();
        if trimmed.is_empty() {
            None
        } else {
            Some(trimmed.to_string())
        }
    }
}

unsafe fn list_render_audio_devices_inner() -> Vec<AudioDeviceInfo> {
    // SAFETY: Caller initialized COM on this thread; CoreAudio read-only endpoint queries.
    unsafe {
        let Ok(enumerator): Result<IMMDeviceEnumerator, _> =
            CoCreateInstance(&MMDeviceEnumerator, None, CLSCTX_ALL)
        else {
            return Vec::new();
        };
        let default_id = enumerator
            .GetDefaultAudioEndpoint(eRender, eConsole)
            .ok()
            .and_then(|d| read_device_id(&d));
        let Ok(collection) = enumerator.EnumAudioEndpoints(eRender, DEVICE_STATE_ACTIVE) else {
            return Vec::new();
        };
        let count = collection.GetCount().unwrap_or(0);
        let mut out = Vec::with_capacity(count as usize);
        for idx in 0..count {
            let Ok(dev) = collection.Item(idx) else {
                continue;
            };
            let Some(id) = read_device_id(&dev) else {
                continue;
            };
            let name = read_device_friendly_name(&dev)
                .unwrap_or_else(|| format!("Audio Output #{}", idx + 1));
            let is_default = default_id.as_deref() == Some(id.as_str());
            out.push(AudioDeviceInfo {
                id,
                name,
                is_default,
            });
        }
        out.sort_by(|a, b| {
            b.is_default
                .cmp(&a.is_default)
                .then_with(|| a.name.cmp(&b.name))
        });
        out
    }
}

const WAVE_FORMAT_PCM: u16 = 0x0001;
const WAVE_FORMAT_IEEE_FLOAT: u16 = 0x0003;
const WAVE_FORMAT_EXTENSIBLE: u16 = 0xFFFE;

/// Standard `KSDATAFORMAT_SUBTYPE_PCM` GUID `{00000001-0000-0010-8000-00AA00389B71}`.
const SUBTYPE_PCM: GUID = GUID::from_u128(0x00000001_0000_0010_8000_00aa00389b71);
/// Standard `KSDATAFORMAT_SUBTYPE_IEEE_FLOAT` GUID `{00000003-0000-0010-8000-00AA00389B71}`.
const SUBTYPE_IEEE_FLOAT: GUID = GUID::from_u128(0x00000003_0000_0010_8000_00aa00389b71);

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SampleFormat {
    Float32,
    Int16,
    Int32,
}

/// Adaptive RMS-energy Voice Activity Detector (VAD) with a 200 ms pre-roll ring buffer and
/// noise-floor tracking that segments continuous 16 kHz mono system audio into clean speech
/// utterances without clipping opening syllables or spamming hallucinations on movie music.
pub struct VadChunker {
    speech_rms_threshold: f32,
    noise_floor_rms: f32,
    min_utterance_samples: usize,
    min_voiced_samples: usize,
    max_utterance_samples: usize,
    silence_flush_samples: usize,
    pre_roll_cap: usize,
    pre_roll: Vec<f32>,
    buffer: Vec<f32>,
    in_speech: bool,
    voiced_samples: usize,
    trailing_silence_samples: usize,
}

impl VadChunker {
    /// Initializes an adaptive voice-activity chunker with dynamic noise-floor tracking and 200 ms pre-roll.
    pub fn new() -> Self {
        Self {
            // Base 0.010 RMS (~ -40 dBFS) floor; dynamically raised above ambient movie soundtracks
            // via `noise_floor_rms` so background hum doesn't block pause detection.
            speech_rms_threshold: 0.010,
            noise_floor_rms: 0.004,
            min_utterance_samples: SAMPLE_RATE * 45 / 100, // 0.45 s total utterance minimum
            min_voiced_samples: SAMPLE_RATE * 30 / 100,    // 0.30 s actual voiced speech minimum
            max_utterance_samples: SAMPLE_RATE * 55 / 10,  // 5.5 s streaming cap
            silence_flush_samples: SAMPLE_RATE * 45 / 100, // 0.45 s pause flush
            pre_roll_cap: SAMPLE_RATE / 5, // 200 ms pre-roll protects opening syllable
            pre_roll: Vec::with_capacity(SAMPLE_RATE / 4),
            buffer: Vec::with_capacity(SAMPLE_RATE * 6),
            in_speech: false,
            voiced_samples: 0,
            trailing_silence_samples: 0,
        }
    }

    /// Feeds a freshly resampled 16 kHz mono audio block. Returns `Some(utterance)` when a
    /// spoken phrase finishes or hits the max streaming duration cap.
    pub fn push(&mut self, samples_16k: &[f32]) -> Option<Vec<f32>> {
        if samples_16k.is_empty() {
            return None;
        }
        let rms = compute_rms(samples_16k);
        // Adaptive speech threshold: stays responsive on quiet speech while adapting gently
        // above steady movie background hum/music (clamped so loud dialogue never deafens VAD).
        let dyn_threshold = self
            .speech_rms_threshold
            .max((self.noise_floor_rms * 2.2).min(0.045));
        let is_voice = rms >= dyn_threshold;

        if is_voice {
            if !self.in_speech {
                self.in_speech = true;
                self.voiced_samples = 0;
                self.trailing_silence_samples = 0;
                if !self.pre_roll.is_empty() {
                    self.buffer.extend_from_slice(&self.pre_roll);
                    self.pre_roll.clear();
                }
            }
            self.trailing_silence_samples = 0;
            self.voiced_samples += samples_16k.len();
            self.buffer.extend_from_slice(samples_16k);
            // Very slow upward drift during continuous music so 4-5s sustained background music
            // eventually lets softer dips flush cleanly instead of sticking forever.
            if self.buffer.len() > SAMPLE_RATE * 2 {
                self.noise_floor_rms = (self.noise_floor_rms * 0.995 + rms * 0.005).min(0.025);
            }
            if self.buffer.len() >= self.max_utterance_samples {
                return self.take_if_valid();
            }
            return None;
        }

        // Update noise floor estimate during non-speech segments (faster decay downward).
        let alpha = if rms < self.noise_floor_rms {
            0.12
        } else {
            0.03
        };
        self.noise_floor_rms =
            (self.noise_floor_rms * (1.0 - alpha) + rms * alpha).clamp(0.002, 0.025);

        if self.in_speech {
            self.buffer.extend_from_slice(samples_16k);
            self.trailing_silence_samples += samples_16k.len();
            if self.trailing_silence_samples >= self.silence_flush_samples {
                return self.take_if_valid();
            }
        } else {
            self.pre_roll.extend_from_slice(samples_16k);
            if self.pre_roll.len() > self.pre_roll_cap {
                let excess = self.pre_roll.len() - self.pre_roll_cap;
                self.pre_roll.drain(..excess);
            }
        }
        None
    }

    fn reset(&mut self) {
        self.buffer.clear();
        self.pre_roll.clear();
        self.in_speech = false;
        self.voiced_samples = 0;
        self.trailing_silence_samples = 0;
    }

    fn take_if_valid(&mut self) -> Option<Vec<f32>> {
        self.in_speech = false;
        self.trailing_silence_samples = 0;
        let voiced = self.voiced_samples;
        self.voiced_samples = 0;
        if self.buffer.len() >= self.min_utterance_samples && voiced >= self.min_voiced_samples {
            let out = std::mem::take(&mut self.buffer);
            self.buffer.reserve(SAMPLE_RATE * 2);
            Some(out)
        } else {
            self.buffer.clear();
            None
        }
    }
}

impl Default for VadChunker {
    fn default() -> Self {
        Self::new()
    }
}

/// Captures live Windows desktop audio via either:
/// - **Per-Process Tree Loopback** (`target_pid = Some(pid)`, Windows 10 2004+ / Windows 11):
///   isolates ONLY the selected window/application's audio tree so Discord/Spotify never bleed in, or
/// - **System Device Loopback** (`target_pid = None` or fallback): captures `device_id` / default output.
///
/// 100% local: audio stays strictly inside RAM and never leaves the machine.
pub fn run_wasapi_loopback_capture(
    running: Arc<AtomicBool>,
    active: Arc<AtomicBool>,
    device_id: Option<String>,
    target_pid: Option<u32>,
    utterance_tx: Sender<Vec<f32>>,
) -> Result<(), AppError> {
    // SAFETY: Standard MTA COM initialization for CoreAudio WASAPI on this dedicated worker thread.
    let com_hr = unsafe { CoInitializeEx(None, COINIT_MULTITHREADED) };
    let need_uninit = com_hr.is_ok();

    let res = capture_loop_inner(
        &running,
        &active,
        device_id.as_deref(),
        target_pid,
        &utterance_tx,
    );

    if need_uninit {
        // SAFETY: Balances successful `CoInitializeEx` on the same thread.
        unsafe { CoUninitialize() };
    }
    res
}

fn capture_loop_inner(
    running: &AtomicBool,
    active: &AtomicBool,
    device_id: Option<&str>,
    target_pid: Option<u32>,
    utterance_tx: &Sender<Vec<f32>>,
) -> Result<(), AppError> {
    // 1. Prefer Windows 10/11 Process-Tree Isolated Loopback whenever the user selected a target app.
    let process_isolated = if let Some(pid) = target_pid.filter(|&p| p > 0) {
        // SAFETY: COM is initialized in MTA on this thread.
        match unsafe { activate_process_loopback_client(pid) } {
            Ok(tuple) => {
                tracing::info!(
                    target_pid = pid,
                    "WASAPI Process-Tree Isolated Loopback started (Discord/other apps muted)"
                );
                Some(tuple)
            }
            Err(err) => {
                tracing::warn!(
                    target_pid = pid,
                    error = %err,
                    "process-isolated WASAPI loopback unavailable; falling back to device loopback"
                );
                None
            }
        }
    } else {
        None
    };

    // 2. Device-wide loopback fallback (or default when no target window is locked).
    let (audio_client, capture_client, channels, sample_rate, sample_fmt) = if let Some(iso) =
        process_isolated
    {
        iso
    } else {
        // SAFETY: Standard WASAPI loopback initialization on the selected (or default) render device.
        unsafe {
            let enumerator: IMMDeviceEnumerator =
                CoCreateInstance(&MMDeviceEnumerator, None, CLSCTX_ALL)
                    .map_err(|e| AppError::Config(format!("WASAPI enumerator failed: {e}")))?;
            let device = if let Some(id) = device_id.filter(|s| !s.trim().is_empty()) {
                let wid = HSTRING::from(id);
                match enumerator.GetDevice(&wid) {
                    Ok(dev) => dev,
                    Err(err) => {
                        tracing::warn!(
                            error = %err,
                            "selected WASAPI audio device unavailable; falling back to default output"
                        );
                        enumerator
                            .GetDefaultAudioEndpoint(eRender, eConsole)
                            .map_err(|e| {
                                AppError::Config(format!("no default audio output device: {e}"))
                            })?
                    }
                }
            } else {
                enumerator
                    .GetDefaultAudioEndpoint(eRender, eConsole)
                    .map_err(|e| AppError::Config(format!("no default audio output device: {e}")))?
            };
            let audio_client: IAudioClient = device
                .Activate(CLSCTX_ALL, None)
                .map_err(|e| AppError::Config(format!("IAudioClient activate failed: {e}")))?;

            let mix_ptr = audio_client
                .GetMixFormat()
                .map_err(|e| AppError::Config(format!("GetMixFormat failed: {e}")))?;
            if mix_ptr.is_null() {
                return Err(AppError::Config("WASAPI GetMixFormat returned null".into()));
            }

            let wf: WAVEFORMATEX = *mix_ptr;
            let channels = wf.nChannels.max(1) as usize;
            let sample_rate = wf.nSamplesPerSec.max(8_000);
            let sample_fmt = detect_sample_format(mix_ptr, &wf);

            // 100 ms ring buffer (in 100-nanosecond REFERENCE_TIME units: 1_000_000 = 100 ms).
            let init_res = audio_client.Initialize(
                AUDCLNT_SHAREMODE_SHARED,
                AUDCLNT_STREAMFLAGS_LOOPBACK,
                1_000_000,
                0,
                mix_ptr,
                None,
            );
            CoTaskMemFree(Some(mix_ptr.cast()));
            init_res.map_err(|e| AppError::Config(format!("WASAPI loopback init failed: {e}")))?;
            let format_tag = wf.wFormatTag;
            let bits_per_sample = wf.wBitsPerSample;
            let sample_fmt = sample_fmt.ok_or_else(|| {
                AppError::Config(format!(
                    "unsupported WASAPI format: tag={}, bits_per_sample={}",
                    format_tag, bits_per_sample
                ))
            })?;

            let capture_client: IAudioCaptureClient = audio_client
                .GetService()
                .map_err(|e| AppError::Config(format!("IAudioCaptureClient failed: {e}")))?;
            audio_client
                .Start()
                .map_err(|e| AppError::Config(format!("WASAPI Start failed: {e}")))?;

            (
                audio_client,
                capture_client,
                channels,
                sample_rate,
                sample_fmt,
            )
        }
    };

    tracing::info!(
        channels,
        sample_rate,
        ?sample_fmt,
        "WASAPI system audio loopback capture started"
    );

    let mut vad = VadChunker::new();
    let mut f32_scratch: Vec<f32> = Vec::with_capacity(4096);

    while running.load(Ordering::Acquire) {
        let is_active = active.load(Ordering::Acquire);
        if !is_active {
            // Keep the loopback buffer drained while captions are disabled so re-enabling
            // captions cannot replay stale audio or leave WASAPI packets outstanding.
            vad.reset();
        }

        // SAFETY: Drains available WASAPI loopback packets cleanly with matched `ReleaseBuffer`.
        unsafe {
            loop {
                let packet_frames = match capture_client.GetNextPacketSize() {
                    Ok(n) => n,
                    Err(_) => break,
                };
                if packet_frames == 0 {
                    break;
                }

                let mut data_ptr: *mut u8 = std::ptr::null_mut();
                let mut num_frames = 0u32;
                let mut flags = 0u32;
                if capture_client
                    .GetBuffer(&mut data_ptr, &mut num_frames, &mut flags, None, None)
                    .is_err()
                {
                    break;
                }

                if !is_active {
                    let _ = capture_client.ReleaseBuffer(num_frames);
                    continue;
                }

                let total_samples = (num_frames as usize) * channels;
                f32_scratch.clear();
                if (flags & AUDCLNT_BUFFERFLAGS_SILENT.0 as u32) != 0 || data_ptr.is_null() {
                    f32_scratch.resize(total_samples, 0.0);
                } else {
                    match sample_fmt {
                        SampleFormat::Float32 => {
                            let src =
                                std::slice::from_raw_parts(data_ptr as *const f32, total_samples);
                            f32_scratch.extend_from_slice(src);
                        }
                        SampleFormat::Int16 => {
                            let src =
                                std::slice::from_raw_parts(data_ptr as *const i16, total_samples);
                            f32_scratch.extend(src.iter().map(|&s| f32::from(s) / 32768.0));
                        }
                        SampleFormat::Int32 => {
                            let src =
                                std::slice::from_raw_parts(data_ptr as *const i32, total_samples);
                            f32_scratch
                                .extend(src.iter().map(|&s| (s as f64 / 2_147_483_648.0) as f32));
                        }
                    }
                }

                let _ = capture_client.ReleaseBuffer(num_frames);

                let mono_16k = downsample_to_16k_mono(&f32_scratch, channels, sample_rate);
                if let Some(utterance) = vad.push(&mono_16k) {
                    let _ = utterance_tx.try_send(utterance);
                }
            }
        }

        thread::sleep(Duration::from_millis(25));
    }

    // SAFETY: Stops the WASAPI audio client cleanly on exit.
    unsafe {
        let _ = audio_client.Stop();
    }
    Ok(())
}

/// Inspects `WAVEFORMATEX` / `WAVEFORMATEXTENSIBLE` and rejects layouts this reader cannot decode.
unsafe fn detect_sample_format(
    mix_ptr: *const WAVEFORMATEX,
    wf: &WAVEFORMATEX,
) -> Option<SampleFormat> {
    if wf.wFormatTag == WAVE_FORMAT_IEEE_FLOAT && wf.wBitsPerSample == 32 {
        return Some(SampleFormat::Float32);
    }
    if wf.wFormatTag == WAVE_FORMAT_PCM {
        return match wf.wBitsPerSample {
            16 => Some(SampleFormat::Int16),
            32 => Some(SampleFormat::Int32),
            _ => None,
        };
    }
    if wf.wFormatTag == WAVE_FORMAT_EXTENSIBLE && wf.cbSize >= 22 {
        // SAFETY: `cbSize >= 22` guarantees `mix_ptr` points to a full `WAVEFORMATEXTENSIBLE`.
        let ext = unsafe { &*(mix_ptr as *const WAVEFORMATEXTENSIBLE) };
        let sub_format = ext.SubFormat;
        if sub_format == SUBTYPE_IEEE_FLOAT && wf.wBitsPerSample == 32 {
            return Some(SampleFormat::Float32);
        }
        if sub_format == SUBTYPE_PCM {
            return match wf.wBitsPerSample {
                16 => Some(SampleFormat::Int16),
                32 => Some(SampleFormat::Int32),
                _ => None,
            };
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vad_chunker_ignores_silence_and_flushes_speech_on_pause() {
        let mut vad = VadChunker::new();
        let silence = vec![0.001f32; SAMPLE_RATE / 5]; // 200 ms quiet
        let speech = vec![0.15f32; SAMPLE_RATE / 5]; // 200 ms speech

        // Pure silence produces nothing.
        assert!(vad.push(&silence).is_none());
        assert!(vad.push(&silence).is_none());

        // 600 ms of speech accumulates without premature flush.
        assert!(vad.push(&speech).is_none());
        assert!(vad.push(&speech).is_none());
        assert!(vad.push(&speech).is_none());

        // 600 ms trailing pause flushes the complete utterance.
        assert!(vad.push(&silence).is_none());
        assert!(vad.push(&silence).is_none());
        let flushed = vad
            .push(&silence)
            .expect("expected VAD flush after trailing pause");
        assert!(flushed.len() >= SAMPLE_RATE);
    }

    #[test]
    fn vad_chunker_streams_long_monologues_at_max_cap() {
        let mut vad = VadChunker::new();
        let chunk = vec![0.2f32; SAMPLE_RATE]; // 1 second speech
        let mut flushed = None;
        for _ in 0..7 {
            if let Some(u) = vad.push(&chunk) {
                flushed = Some(u);
                break;
            }
        }
        let u = flushed.expect("expected streaming flush at 5.5s cap");
        assert!(u.len() >= SAMPLE_RATE * 5 && u.len() <= SAMPLE_RATE * 6);
    }

    #[test]
    fn enumerates_active_render_audio_devices_cleanly() {
        let devices = list_render_audio_devices();
        // On any desktop Windows workstation with audio output, at least 1 default render device exists.
        if !devices.is_empty() {
            assert!(devices[0].is_default, "default device must sort first");
            assert!(!devices[0].id.is_empty());
            assert!(!devices[0].name.is_empty());
        }
    }

    #[test]
    fn enumerates_target_windows_and_activates_process_isolated_loopback() {
        let windows = list_audio_target_windows();
        // Verify process-tree isolated WASAPI activation on this Windows 10/11 workstation.
        let target_pid = windows.first().map(|w| w.pid).unwrap_or_else(|| {
            // SAFETY: `GetCurrentProcessId` is always safe.
            unsafe { GetCurrentProcessId() }
        });
        // SAFETY: Balanced COM init/uninit for live WASAPI Process Loopback activation test.
        unsafe {
            let hr = CoInitializeEx(None, COINIT_MULTITHREADED);
            let need_uninit = hr.is_ok();
            let res = activate_process_loopback_client(target_pid);
            if let Ok((client, _cap, ch, sr, fmt)) = res {
                assert_eq!(ch, 1);
                assert_eq!(sr, SAMPLE_RATE as u32);
                assert_eq!(fmt, SampleFormat::Float32);
                let _ = client.Stop();
            } else {
                panic!(
                    "process-isolated WASAPI loopback activation failed: {:?}",
                    res.err()
                );
            }
            if need_uninit {
                CoUninitialize();
            }
        }
    }
}
