//! Local on-device OCR backends and speech-bubble / paragraph layout merging.
//!
//! All backends implement [`OcrBackend`], returning physical-pixel [`crate::types::OcrLine`] boxes
//! that [`merger`] clusters into coherent paragraphs or right-to-left manga speech bubbles.
//!
//! ## Backends
//! - [`winrt`]: Default Windows `Windows.Media.Ocr` (`11-30 ms`, `0 MB` extra RAM) with banded
//!   `2.0x` SWAR upscaling, `16 px` border padding, and homogeneous dark-theme luma inversion.
//! - [`onnx_ocr`]: Local PaddleOCR PP-OCRv5 ONNX (`det_v5_mobile.onnx` + script-specific SVTR)
//!   with tiled high-res detection, dark-bubble polarity-inverted retries, vertical CJK handling,
//!   and [`onnx_ocr::HybridOcrBackend`] (WinRT + PaddleOCR micro-text assist).
//! - [`manga_ocr`]: Dedicated Japanese `kha-white/manga-ocr-base` (ViT + BERT) ONNX paired with
//!   speech-bubble DBNet clustering for vertical Japanese manga + furigana.
//! - [`merger`]: Horizontal paragraph & RTL vertical bubble grouping, comic ALL-CAPS / OCR typo
//!   repair, optional SFX filtering, bubble-wall raycasting, and clean-frame color sampling.

pub mod manga_ocr;
pub mod merger;
pub mod onnx_ocr;
pub mod winrt;

use std::time::Duration;

use windows::Graphics::DirectX::Direct3D11::IDirect3DSurface;

use crate::error::OcrError;
use crate::types::OcrLine;

/// Trait abstracting OCR engines so WinRT OCR and PaddleOCR/MangaOCR ONNX backends
/// share the exact same pipeline contract.
pub trait OcrBackend: Send + Sync {
    /// Returns the active BCP-47 language tag (e.g. `"en-US"` or `"tr"`).
    fn language_tag(&self) -> &str;

    /// Optional GPU-to-GPU zero-copy surface recognition (supported by WinRT OCR on hardware GPUs).
    /// Returns `None` when the backend requires CPU BGRA bytes.
    fn recognize_d3d_surface(
        &self,
        _surface: &IDirect3DSurface,
    ) -> Option<Result<Vec<OcrLine>, OcrError>> {
        None
    }

    /// Recognizes text lines from a tightly-packed BGRA8 (4 bytes/pixel) image slice.
    fn recognize_bgra(
        &self,
        width: u32,
        height: u32,
        bgra_pixels: &[u8],
    ) -> Result<Vec<OcrLine>, OcrError>;

    /// Adaptive small-text recognition: applies safe upscaling + edge-replicated border padding
    /// on standard-DPI / targeted ROI crops (where `Windows.Media.Ocr` otherwise misses 10-14px text)
    /// and maps returned bounding boxes back to exact source physical pixels.
    fn recognize_bgra_adaptive(
        &self,
        width: u32,
        height: u32,
        bgra_pixels: &[u8],
        _dpi_scale: f32,
        _is_targeted_roi: bool,
    ) -> Result<Vec<OcrLine>, OcrError> {
        self.recognize_bgra(width, height, bgra_pixels)
    }

    /// Optional idle session eviction for local ONNX OCR engines (PaddleOCR / MangaOCR)
    /// to reclaim working-set RAM during long reading pauses.
    fn maybe_unload_if_idle(&self, _idle_limit: Duration) -> bool {
        false
    }
}
