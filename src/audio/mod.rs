//! 100% local live audio captioning pipeline (`Ctrl+Alt+A`).
//!
//! Captures either default Windows render output or an isolated single application process tree
//! (`PROCESS_LOOPBACK_MODE_INCLUDE_TARGET_PROCESS_TREE`), resamples to 16 kHz mono with VAD
//! utterance chunking, computes 80-bin log-mel spectrograms, and transcribes locally using
//! quantized Whisper-Tiny ONNX weights (SHA-256 verified).
//!
//! ## Submodules
//! - [`wasapi`]: CoreAudio system & per-process WASAPI loopback capture + VAD chunker.
//! - [`mel`]: 80-bin Whisper-compatible FFT log-mel spectrogram extractor.
//! - [`whisper_onnx`]: Local ONNX encoder/decoder Whisper-Tiny recognizer with idle RAM eviction.

pub mod mel;
pub mod wasapi;
pub mod whisper_onnx;
