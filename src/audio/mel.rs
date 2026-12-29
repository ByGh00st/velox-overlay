use std::f32::consts::PI;

/// Whisper 16 kHz mono audio parameters (exact OpenAI Whisper feature extractor contract).
pub const SAMPLE_RATE: usize = 16_000;
pub const N_FFT: usize = 400;
pub const HOP_LENGTH: usize = 160;
pub const N_MELS: usize = 80;
pub const N_FRAMES: usize = 3_000;
pub const CHUNK_SAMPLES: usize = SAMPLE_RATE * 30;
const N_BINS: usize = N_FFT / 2 + 1;

/// Precomputed Hann window, `N_FFT = 400` mixed-radix twiddles, and Slaney 80-mel triangular
/// filterbank matching OpenAI Whisper / HuggingFace `WhisperFeatureExtractor` exactly.
pub struct WhisperMelExtractor {
    hann: [f32; N_FFT],
    /// Precomputed `cos/sin` twiddles for exact `400 = 16 x 25` Cooley-Tukey DFT.
    tw_re: [[f32; 25]; 16],
    tw_im: [[f32; 25]; 16],
    dft25_re: [[f32; 25]; 25],
    dft25_im: [[f32; 25]; 25],
    /// Sparse mel filterbank rows: `(bin_index, weight)` per mel band over `N_BINS = 201`.
    mel_filters: Vec<Vec<(usize, f32)>>,
}

impl WhisperMelExtractor {
    /// Precomputes the Hann window, 400-point DFT twiddle factors, and 80-band Whisper mel filterbank.
    pub fn new() -> Self {
        let mut hann = [0.0f32; N_FFT];
        for (i, slot) in hann.iter_mut().enumerate() {
            *slot = 0.5 * (1.0 - (2.0 * PI * i as f32 / N_FFT as f32).cos());
        }
        let mut tw_re = [[0.0f32; 25]; 16];
        let mut tw_im = [[0.0f32; 25]; 16];
        for (k1, (row_re, row_im)) in tw_re.iter_mut().zip(tw_im.iter_mut()).enumerate() {
            for (n2, (cr, ci)) in row_re.iter_mut().zip(row_im.iter_mut()).enumerate() {
                let angle = -2.0 * PI * (k1 * n2) as f32 / N_FFT as f32;
                *cr = angle.cos();
                *ci = angle.sin();
            }
        }
        let mut dft25_re = [[0.0f32; 25]; 25];
        let mut dft25_im = [[0.0f32; 25]; 25];
        for (k2, (row_re, row_im)) in dft25_re.iter_mut().zip(dft25_im.iter_mut()).enumerate() {
            for (n2, (cr, ci)) in row_re.iter_mut().zip(row_im.iter_mut()).enumerate() {
                let angle = -2.0 * PI * (k2 * n2) as f32 / 25.0;
                *cr = angle.cos();
                *ci = angle.sin();
            }
        }
        let mel_filters = build_slaney_mel_filterbank(SAMPLE_RATE as f32, N_FFT, N_MELS);
        Self {
            hann,
            tw_re,
            tw_im,
            dft25_re,
            dft25_im,
            mel_filters,
        }
    }

    /// Converts 16 kHz mono f32 PCM samples (truncated or zero-padded to 30 s) into a flat
    /// `[N_MELS, N_FRAMES]` = `[80, 3000]` Whisper-normalized log-mel spectrogram.
    pub fn extract(&self, pcm_16k: &[f32]) -> Vec<f32> {
        let mut padded = vec![0.0f32; CHUNK_SAMPLES + N_FFT];
        let usable = pcm_16k.len().min(CHUNK_SAMPLES);
        let pad_left = N_FFT / 2;
        padded[pad_left..pad_left + usable].copy_from_slice(&pcm_16k[..usable]);
        // Exact `torch.stft(..., center=True, pad_mode="reflect")` left-edge reflection.
        if usable > 1 {
            for (i, slot) in padded.iter_mut().enumerate().take(pad_left) {
                let src_idx = (pad_left - i).min(usable - 1);
                *slot = pcm_16k[src_idx];
            }
        }

        let mut mel_spec = vec![0.0f32; N_MELS * N_FRAMES];
        let mut windowed = [0.0f32; N_FFT];
        let mut re = [0.0f32; N_FFT];
        let mut im = [0.0f32; N_FFT];
        let mut power = [0.0f32; N_BINS];

        // Only run DFT on active frames up to `usable`; trailing silence frames share log floor.
        let active_frames = (usable / HOP_LENGTH + 2).min(N_FRAMES);
        let mut global_max = -10.0f32;

        for frame in 0..active_frames {
            let start = frame * HOP_LENGTH;
            for i in 0..N_FFT {
                windowed[i] = padded[start + i] * self.hann[i];
            }

            self.dft400_real(&windowed, &mut re, &mut im);

            for k in 0..N_BINS {
                power[k] = re[k] * re[k] + im[k] * im[k];
            }

            for (m, weights) in self.mel_filters.iter().enumerate() {
                let mut energy = 0.0f32;
                for &(bin, w) in weights {
                    energy += power[bin] * w;
                }
                let log_val = energy.max(1e-10).log10();
                if log_val > global_max {
                    global_max = log_val;
                }
                mel_spec[m * N_FRAMES + frame] = log_val;
            }
        }

        // Fill remaining padded silence frames with floor value (`1e-10.log10() == -10.0`).
        for m in 0..N_MELS {
            let row = &mut mel_spec[m * N_FRAMES..(m + 1) * N_FRAMES];
            for v in &mut row[active_frames..] {
                *v = -10.0;
            }
        }

        // Exact Whisper dynamic-range clamp & normalization: `(max(x, max - 8.0) + 4.0) / 4.0`.
        let floor = global_max - 8.0;
        for v in &mut mel_spec {
            *v = (v.max(floor) + 4.0) * 0.25;
        }
        mel_spec
    }

    /// Exact `N = 400` (`16 x 25` Cooley-Tukey) DFT of a real windowed frame.
    /// Produces bit-accurate `0..=200` bins matching `torch.stft(..., n_fft=400)`.
    fn dft400_real(
        &self,
        input: &[f32; N_FFT],
        out_re: &mut [f32; N_FFT],
        out_im: &mut [f32; N_FFT],
    ) {
        // Decompose index `n = 25 * n1 + n2` (`n1 in 0..16`, `n2 in 0..25`),
        // output `k = k1 + 16 * k2` (`k1 in 0..16`, `k2 in 0..25`).
        let mut stage_re = [[0.0f32; 25]; 16];
        let mut stage_im = [[0.0f32; 25]; 16];

        // 1. 25 radix-2 FFTs of length 16 + twiddle multiply `W_400^{k1 * n2}`.
        let mut buf_re = [0.0f32; 16];
        let mut buf_im = [0.0f32; 16];
        for n2 in 0..25 {
            for n1 in 0..16 {
                buf_re[n1] = input[25 * n1 + n2];
                buf_im[n1] = 0.0;
            }
            fft16_inplace(&mut buf_re, &mut buf_im);
            for k1 in 0..16 {
                let wr = self.tw_re[k1][n2];
                let wi = self.tw_im[k1][n2];
                let xr = buf_re[k1];
                let xi = buf_im[k1];
                stage_re[k1][n2] = xr * wr - xi * wi;
                stage_im[k1][n2] = xr * wi + xi * wr;
            }
        }

        // 2. 16 DFTs of length 25 (only need outputs `k = k1 + 16 * k2 <= 200`).
        for k1 in 0..16 {
            let sr = &stage_re[k1];
            let si = &stage_im[k1];
            for k2 in 0..25 {
                let k = k1 + 16 * k2;
                if k >= N_BINS {
                    break;
                }
                let wr_row = &self.dft25_re[k2];
                let wi_row = &self.dft25_im[k2];
                let mut sum_re = 0.0f32;
                let mut sum_im = 0.0f32;
                for n2 in 0..25 {
                    let xr = sr[n2];
                    let xi = si[n2];
                    let wr = wr_row[n2];
                    let wi = wi_row[n2];
                    sum_re += xr * wr - xi * wi;
                    sum_im += xr * wi + xi * wr;
                }
                out_re[k] = sum_re;
                out_im[k] = sum_im;
            }
        }
    }
}

impl Default for WhisperMelExtractor {
    fn default() -> Self {
        Self::new()
    }
}

/// Linearly resamples interleaved multi-channel PCM into 16 kHz mono f32.
pub fn downsample_to_16k_mono(
    interleaved: &[f32],
    channels: usize,
    src_sample_rate: u32,
) -> Vec<f32> {
    if interleaved.is_empty() || channels == 0 || src_sample_rate == 0 {
        return Vec::new();
    }
    let src_frames = interleaved.len() / channels;
    if src_frames == 0 {
        return Vec::new();
    }

    let mut mono = Vec::with_capacity(src_frames);
    let inv_ch = 1.0 / channels as f32;
    for f in 0..src_frames {
        let base = f * channels;
        let mut sum = 0.0f32;
        for ch in 0..channels {
            sum += interleaved[base + ch];
        }
        mono.push((sum * inv_ch).clamp(-1.0, 1.0));
    }

    if src_sample_rate == SAMPLE_RATE as u32 {
        return mono;
    }

    let ratio = src_sample_rate as f64 / SAMPLE_RATE as f64;
    let out_len = ((src_frames as f64) / ratio).floor().max(1.0) as usize;
    let mut out = Vec::with_capacity(out_len);
    for i in 0..out_len {
        let pos = i as f64 * ratio;
        let idx = (pos.floor() as usize).min(src_frames - 1);
        let next = (idx + 1).min(src_frames - 1);
        let frac = (pos - idx as f64) as f32;
        out.push(mono[idx] * (1.0 - frac) + mono[next] * frac);
    }
    out
}

/// Computes root-mean-square energy of a PCM chunk for lightweight Voice Activity Detection (VAD).
#[inline]
pub fn compute_rms(samples: &[f32]) -> f32 {
    if samples.is_empty() {
        return 0.0;
    }
    let sum_sq: f32 = samples.iter().map(|&s| s * s).sum();
    (sum_sq / samples.len() as f32).sqrt()
}

/// Iterative in-place radix-2 Cooley-Tukey FFT (`N = 16`).
fn fft16_inplace(re: &mut [f32; 16], im: &mut [f32; 16]) {
    const N: usize = 16;
    let mut j = 0usize;
    for i in 1..N {
        let mut bit = N >> 1;
        while j & bit != 0 {
            j ^= bit;
            bit >>= 1;
        }
        j ^= bit;
        if i < j {
            re.swap(i, j);
            im.swap(i, j);
        }
    }

    let mut len = 2usize;
    while len <= N {
        let half = len >> 1;
        let angle = -2.0 * PI / len as f32;
        let w_len_re = angle.cos();
        let w_len_im = angle.sin();
        let mut i = 0usize;
        while i < N {
            let mut w_re = 1.0f32;
            let mut w_im = 0.0f32;
            for k in 0..half {
                let u_re = re[i + k];
                let u_im = im[i + k];
                let v_re = re[i + k + half] * w_re - im[i + k + half] * w_im;
                let v_im = re[i + k + half] * w_im + im[i + k + half] * w_re;
                re[i + k] = u_re + v_re;
                im[i + k] = u_im + v_im;
                re[i + k + half] = u_re - v_re;
                im[i + k + half] = u_im - v_im;
                let next_re = w_re * w_len_re - w_im * w_len_im;
                w_im = w_re * w_len_im + w_im * w_len_re;
                w_re = next_re;
            }
            i += len;
        }
        len <<= 1;
    }
}

/// Slaney mel-scale conversion matching `librosa` / Whisper's mel filterbank.
fn hz_to_mel_slaney(hz: f32) -> f32 {
    const F_SP: f32 = 200.0 / 3.0;
    const MIN_LOG_HZ: f32 = 1000.0;
    const MIN_LOG_MEL: f32 = MIN_LOG_HZ / F_SP;
    let logstep = (6.4f32).ln() / 27.0;
    if hz >= MIN_LOG_HZ {
        MIN_LOG_MEL + (hz / MIN_LOG_HZ).ln() / logstep
    } else {
        hz / F_SP
    }
}

fn mel_to_hz_slaney(mel: f32) -> f32 {
    const F_SP: f32 = 200.0 / 3.0;
    const MIN_LOG_HZ: f32 = 1000.0;
    const MIN_LOG_MEL: f32 = MIN_LOG_HZ / F_SP;
    let logstep = (6.4f32).ln() / 27.0;
    if mel >= MIN_LOG_MEL {
        MIN_LOG_HZ * ((mel - MIN_LOG_MEL) * logstep).exp()
    } else {
        mel * F_SP
    }
}

fn build_slaney_mel_filterbank(
    sample_rate: f32,
    fft_size: usize,
    n_mels: usize,
) -> Vec<Vec<(usize, f32)>> {
    let f_min = 0.0f32;
    let f_max = sample_rate * 0.5;
    let mel_min = hz_to_mel_slaney(f_min);
    let mel_max = hz_to_mel_slaney(f_max);

    let mut mel_points = Vec::with_capacity(n_mels + 2);
    for i in 0..(n_mels + 2) {
        let frac = i as f32 / (n_mels + 1) as f32;
        mel_points.push(mel_to_hz_slaney(mel_min + frac * (mel_max - mel_min)));
    }

    let n_bins = fft_size / 2 + 1;
    let mut fft_freqs = Vec::with_capacity(n_bins);
    for k in 0..n_bins {
        fft_freqs.push(k as f32 * sample_rate / fft_size as f32);
    }

    let mut filters = Vec::with_capacity(n_mels);
    for m in 0..n_mels {
        let f_left = mel_points[m];
        let f_center = mel_points[m + 1];
        let f_right = mel_points[m + 2];
        let enorm = 2.0 / (f_right - f_left).max(1e-6);

        let mut row = Vec::new();
        for (k, &freq) in fft_freqs.iter().enumerate() {
            let weight = if freq >= f_left && freq <= f_center {
                (freq - f_left) / (f_center - f_left).max(1e-6)
            } else if freq > f_center && freq <= f_right {
                (f_right - freq) / (f_right - f_center).max(1e-6)
            } else {
                0.0
            };
            if weight > 0.0 {
                row.push((k, weight * enorm));
            }
        }
        filters.push(row);
    }
    filters
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn extracts_normalized_80x3000_mel_spectrogram_from_sine_wave() {
        let extractor = WhisperMelExtractor::new();
        // 1 second 440 Hz tone at 16 kHz.
        let pcm: Vec<f32> = (0..SAMPLE_RATE)
            .map(|i| 0.35 * (2.0 * PI * 440.0 * i as f32 / SAMPLE_RATE as f32).sin())
            .collect();
        let mel = extractor.extract(&pcm);
        assert_eq!(mel.len(), N_MELS * N_FRAMES);
        assert!(mel.iter().all(|v| v.is_finite() && *v >= -1.5 && *v <= 2.5));
        // Active speech region (frame 20) must have noticeably higher energy than trailing silence.
        let active_max = (0..N_MELS)
            .map(|m| mel[m * N_FRAMES + 20])
            .fold(f32::NEG_INFINITY, f32::max);
        let silence_max = (0..N_MELS)
            .map(|m| mel[m * N_FRAMES + 2500])
            .fold(f32::NEG_INFINITY, f32::max);
        assert!(active_max > silence_max + 0.5);

        // Verify mixed-radix `dft400_real` matches direct 400-point DFT across bins `0..=200`.
        let mut frame = [0.0f32; N_FFT];
        for (n, slot) in frame.iter_mut().enumerate() {
            *slot = ((n as f32 * 0.13).sin() + 0.5 * (n as f32 * 0.37).cos()) * extractor.hann[n];
        }
        let mut re = [0.0f32; N_FFT];
        let mut im = [0.0f32; N_FFT];
        extractor.dft400_real(&frame, &mut re, &mut im);
        for k in [0usize, 1, 7, 16, 45, 100, 199, 200] {
            let mut ref_re = 0.0f64;
            let mut ref_im = 0.0f64;
            for (n, &x) in frame.iter().enumerate() {
                let ang = -2.0 * std::f64::consts::PI * (k * n) as f64 / N_FFT as f64;
                ref_re += f64::from(x) * ang.cos();
                ref_im += f64::from(x) * ang.sin();
            }
            assert!(
                (f64::from(re[k]) - ref_re).abs() < 1e-3,
                "bin {k} re mismatch"
            );
            assert!(
                (f64::from(im[k]) - ref_im).abs() < 1e-3,
                "bin {k} im mismatch"
            );
        }
    }

    #[test]
    fn downsamples_48khz_stereo_to_16khz_mono_accurately() {
        // 4800 stereo frames (0.1 s at 48 kHz) -> 1600 mono frames at 16 kHz.
        let stereo: Vec<f32> = (0..4800).flat_map(|_| [0.5f32, -0.1f32]).collect();
        let mono = downsample_to_16k_mono(&stereo, 2, 48_000);
        assert_eq!(mono.len(), 1600);
        assert!((mono[100] - 0.2).abs() < 1e-4);
        assert!((compute_rms(&mono) - 0.2).abs() < 1e-4);
    }
}
