pub mod manga_ocr;
pub mod merger;
pub mod onnx_ocr;
pub mod winrt;

use crate::error::OcrError;
use crate::types::OcrLine;

/// Trait abstracting OCR engines so WinRT OCR and future PaddleOCR ONNX backends
/// share the exact same pipeline contract.
pub trait OcrBackend: Send + Sync {
    /// Returns the active BCP-47 language tag (e.g. `"en-US"` or `"tr"`).
    fn language_tag(&self) -> &str;

    /// Recognizes text lines from a tightly-packed BGRA8 (4 bytes/pixel) image slice.
    fn recognize_bgra(
        &self,
        width: u32,
        height: u32,
        bgra_pixels: &[u8],
    ) -> Result<Vec<OcrLine>, OcrError>;
}
