use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::thread;
use std::time::Duration;

use crossbeam_channel::Sender;
use windows::Win32::Media::Audio::{
    AUDCLNT_BUFFERFLAGS_SILENT, AUDCLNT_SHAREMODE_SHARED, AUDCLNT_STREAMFLAGS_LOOPBACK,
    IAudioCaptureClient, IAudioClient, IMMDeviceEnumerator, MMDeviceEnumerator, WAVEFORMATEX,
    WAVEFORMATEXTENSIBLE, eConsole, eRender,
};
use windows::Win32::System::Com::{
    CLSCTX_ALL, COINIT_MULTITHREADED, CoCreateInstance, CoInitializeEx, CoTaskMemFree,
    CoUninitialize,
};
use windows::core::GUID;

use crate::audio::mel::{SAMPLE_RATE, compute_rms, downsample_to_16k_mono};
use crate::error::AppError;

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

/// Lightweight RMS-energy Voice Activity Detector (VAD) that segments continuous 16 kHz mono
/// system audio into clean speech utterances for low-latency live subtitle transcription.
pub struct VadChunker {
    speech_rms_threshold: f32,
    min_utterance_samples: usize,
    max_utterance_samples: usize,
    silence_flush_samples: usize,
    buffer: Vec<f32>,
    in_speech: bool,
    trailing_silence_samples: usize,
}

impl VadChunker {
    pub fn new() -> Self {
        Self {
            speech_rms_threshold: 0.012,
            min_utterance_samples: SAMPLE_RATE * 45 / 100, // 0.45 s
            max_utterance_samples: SAMPLE_RATE * 6,        // 6.0 s streaming cap
            silence_flush_samples: SAMPLE_RATE * 55 / 100, // 0.55 s pause flush
            buffer: Vec::with_capacity(SAMPLE_RATE * 6),
            in_speech: false,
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
        let is_voice = rms >= self.speech_rms_threshold;

        if is_voice {
            self.in_speech = true;
            self.trailing_silence_samples = 0;
            self.buffer.extend_from_slice(samples_16k);
            if self.buffer.len() >= self.max_utterance_samples {
                return self.take_if_valid();
            }
            return None;
        }

        if self.in_speech {
            self.buffer.extend_from_slice(samples_16k);
            self.trailing_silence_samples += samples_16k.len();
            if self.trailing_silence_samples >= self.silence_flush_samples {
                return self.take_if_valid();
            }
        }
        None
    }

    fn reset(&mut self) {
        self.buffer.clear();
        self.in_speech = false;
        self.trailing_silence_samples = 0;
    }

    fn take_if_valid(&mut self) -> Option<Vec<f32>> {
        self.in_speech = false;
        self.trailing_silence_samples = 0;
        if self.buffer.len() >= self.min_utterance_samples {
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

/// Captures live Windows desktop audio via WASAPI Loopback (`eRender` default endpoint) and
/// pushes 16 kHz mono VAD-segmented speech utterances into `utterance_tx`.
///
/// 100% local: audio stays strictly inside RAM and never leaves the machine.
pub fn run_wasapi_loopback_capture(
    running: Arc<AtomicBool>,
    active: Arc<AtomicBool>,
    utterance_tx: Sender<Vec<f32>>,
) -> Result<(), AppError> {
    // SAFETY: Standard MTA COM initialization for CoreAudio WASAPI on this dedicated worker thread.
    let com_hr = unsafe { CoInitializeEx(None, COINIT_MULTITHREADED) };
    let need_uninit = com_hr.is_ok();

    let res = capture_loop_inner(&running, &active, &utterance_tx);

    if need_uninit {
        // SAFETY: Balances successful `CoInitializeEx` on the same thread.
        unsafe { CoUninitialize() };
    }
    res
}

fn capture_loop_inner(
    running: &AtomicBool,
    active: &AtomicBool,
    utterance_tx: &Sender<Vec<f32>>,
) -> Result<(), AppError> {
    // SAFETY: Standard WASAPI loopback initialization on the default render audio device.
    let (audio_client, capture_client, channels, sample_rate, sample_fmt) = unsafe {
        let enumerator: IMMDeviceEnumerator =
            CoCreateInstance(&MMDeviceEnumerator, None, CLSCTX_ALL)
                .map_err(|e| AppError::Config(format!("WASAPI enumerator failed: {e}")))?;
        let device = enumerator
            .GetDefaultAudioEndpoint(eRender, eConsole)
            .map_err(|e| AppError::Config(format!("no default audio output device: {e}")))?;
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

        (audio_client, capture_client, channels, sample_rate, sample_fmt)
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
                            f32_scratch.extend(
                                src.iter().map(|&s| (s as f64 / 2_147_483_648.0) as f32),
                            );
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
        let u = flushed.expect("expected streaming flush at 6s cap");
        assert_eq!(u.len(), SAMPLE_RATE * 6);
    }
}
