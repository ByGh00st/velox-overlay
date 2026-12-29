use thiserror::Error;

#[derive(Debug, Error)]
pub enum CaptureError {
    #[error("DXGI output duplication lost access and must be recreated")]
    AccessLost,
    #[error("no active display output found at index {0}")]
    OutputNotFound(u32),
    #[error("HLSL shader compilation failed ({entry}): {message}")]
    ShaderCompile {
        entry: &'static str,
        message: String,
    },
    #[error("D3D11/DXGI API error: {0}")]
    Win32(#[from] windows::core::Error),
    #[error("invalid capture dimensions: {width}x{height}")]
    InvalidDimensions { width: u32, height: u32 },
}

#[derive(Debug, Error)]
pub enum OcrError {
    #[error("OCR recognizer or model is unavailable or incomplete")]
    NoRecognizerAvailable,
    #[error("no Windows OCR language pack is installed on this system")]
    NoWindowsLanguagePack,
    #[error("OCR model download failed: {0}")]
    ModelDownload(#[from] TranslateError),
    #[error("invalid pixel buffer length: expected {expected} bytes, got {actual}")]
    InvalidBufferSize { expected: usize, actual: usize },
    #[error("Windows OCR {operation} timed out after {timeout_ms} ms")]
    WinRtTimeout {
        operation: &'static str,
        timeout_ms: u64,
    },
    #[error("WinRT OCR error: {0}")]
    WinRt(#[from] windows::core::Error),
}

#[derive(Debug, Error)]
pub enum TranslateError {
    #[error("model file missing: {0}")]
    ModelMissing(String),
    #[error("failed to download model asset {url}: {reason}")]
    DownloadFailed { url: String, reason: String },
    #[error(
        "RATE_LIMITED: Google Translate returned HTTP 429; wait briefly or use the one-click offline English → Turkish setup"
    )]
    RateLimited,
    #[error("ONNX Runtime error: {0}")]
    Ort(String),
    #[error("tokenizer error: {0}")]
    Tokenizer(String),
    #[error("invalid tensor shape: {0}")]
    InvalidShape(String),
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
}

#[derive(Debug, Error)]
pub enum RenderError {
    #[error("failed to isolate overlay from screen capture (WDA_EXCLUDEFROMCAPTURE): {0}")]
    ExcludeFromCaptureFailed(windows::core::Error),
    #[error("Direct2D/DirectComposition error: {0}")]
    Win32(#[from] windows::core::Error),
}

#[derive(Debug, Error)]
pub enum AppError {
    #[error("capture error: {0}")]
    Capture(#[from] CaptureError),
    #[error("OCR error: {0}")]
    Ocr(#[from] OcrError),
    #[error("translation error: {0}")]
    Translate(#[from] TranslateError),
    #[error("renderer error: {0}")]
    Render(#[from] RenderError),
    #[error("configuration error: {0}")]
    Config(String),
    #[error("OS error: {0}")]
    Win32(#[from] windows::core::Error),
}
