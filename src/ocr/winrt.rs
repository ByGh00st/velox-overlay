use serde::Serialize;
use windows::Globalization::Language;
use windows::Graphics::Imaging::{BitmapPixelFormat, SoftwareBitmap};
use windows::Media::Ocr::OcrEngine;
use windows::Storage::Streams::DataWriter;
use windows::core::HSTRING;

use crate::error::OcrError;
use crate::ocr::OcrBackend;
use crate::types::{OcrLine, OcrWord, RectF};

#[derive(Debug, Clone, Serialize)]
pub struct InstalledOcrLanguage {
    pub tag: String,
    pub display_name: String,
}

/// Enumerates all Windows WinRT OCR language packs currently installed on the machine.
pub fn list_installed_ocr_languages() -> Vec<InstalledOcrLanguage> {
    let Ok(list) = OcrEngine::AvailableRecognizerLanguages() else {
        return Vec::new();
    };
    let Ok(size) = list.Size() else {
        return Vec::new();
    };
    let mut out = Vec::with_capacity(size as usize);
    for i in 0..size {
        if let Ok(lang) = list.GetAt(i) {
            let tag = lang
                .LanguageTag()
                .map(|s| s.to_string_lossy())
                .unwrap_or_default();
            let display_name = lang
                .DisplayName()
                .map(|s| s.to_string_lossy())
                .unwrap_or_else(|_| tag.clone());
            if !tag.is_empty() {
                out.push(InstalledOcrLanguage { tag, display_name });
            }
        }
    }
    out
}

/// Windows 10/11 native WinRT OCR backend (`Windows.Media.Ocr`).
///
/// Prefers `preferred_lang` (e.g. `"en-US"`) when installed, automatically falling back
/// to the user's Windows profile OCR languages if the preferred pack is absent.
pub struct WinRtOcrBackend {
    engine: OcrEngine,
    active_lang: String,
    preferred_installed: bool,
}

// SAFETY: `OcrEngine` is an agile WinRT COM object (`MarshalingType.Agile`) whose
// `RecognizeAsync` method is safe to invoke across threads on MTA/STA apartments.
unsafe impl Send for WinRtOcrBackend {}
unsafe impl Sync for WinRtOcrBackend {}

impl WinRtOcrBackend {
    pub fn new(preferred_lang: &str) -> Result<Self, OcrError> {
        let mut preferred_installed = false;

        // 1. Exact BCP-47 match (e.g. "en-US", "ja", "ru", "zh-Hans-CN").
        if let Ok(lang) = Language::CreateLanguage(&HSTRING::from(preferred_lang))
            && OcrEngine::IsLanguageSupported(&lang).unwrap_or(false)
            && let Ok(engine) = OcrEngine::TryCreateFromLanguage(&lang)
        {
            let tag = engine
                .RecognizerLanguage()
                .and_then(|l| l.LanguageTag())
                .map(|s| s.to_string_lossy())
                .unwrap_or_else(|_| preferred_lang.to_string());
            preferred_installed = true;
            tracing::info!(ocr_lang = %tag, "WinRT OCR initialized with preferred language");
            return Ok(Self {
                engine,
                active_lang: tag,
                preferred_installed,
            });
        }

        // 2. Prefix match across installed packs (e.g. "en-US" matches "en-GB", "de-DE" matches "de").
        let pref_prefix = preferred_lang
            .split('-')
            .next()
            .unwrap_or(preferred_lang)
            .to_ascii_lowercase();
        for installed in list_installed_ocr_languages() {
            let inst_prefix = installed
                .tag
                .split('-')
                .next()
                .unwrap_or(&installed.tag)
                .to_ascii_lowercase();
            if inst_prefix == pref_prefix
                && let Ok(lang) = Language::CreateLanguage(&HSTRING::from(installed.tag.as_str()))
                && let Ok(engine) = OcrEngine::TryCreateFromLanguage(&lang)
            {
                preferred_installed = true;
                tracing::info!(ocr_lang = %installed.tag, "WinRT OCR initialized via prefix match");
                return Ok(Self {
                    engine,
                    active_lang: installed.tag,
                    preferred_installed,
                });
            }
        }

        let engine = OcrEngine::TryCreateFromUserProfileLanguages()
            .map_err(|_| OcrError::NoRecognizerAvailable)?;
        let tag = engine
            .RecognizerLanguage()
            .and_then(|l| l.LanguageTag())
            .map(|s| s.to_string_lossy())
            .unwrap_or_else(|_| "unknown".to_string());

        tracing::warn!(
            preferred = preferred_lang,
            fallback = %tag,
            "preferred WinRT OCR language pack is not installed; using fallback language (run scripts/install_en_ocr.ps1 as Administrator for optimal English accuracy)"
        );

        Ok(Self {
            engine,
            active_lang: tag,
            preferred_installed,
        })
    }

    pub fn is_preferred_installed(&self) -> bool {
        self.preferred_installed
    }
}

impl OcrBackend for WinRtOcrBackend {
    fn language_tag(&self) -> &str {
        &self.active_lang
    }

    fn recognize_bgra(
        &self,
        width: u32,
        height: u32,
        bgra_pixels: &[u8],
    ) -> Result<Vec<OcrLine>, OcrError> {
        let expected = (width as usize)
            .checked_mul(height as usize)
            .and_then(|px| px.checked_mul(4))
            .ok_or(OcrError::InvalidBufferSize {
                expected: usize::MAX,
                actual: bgra_pixels.len(),
            })?;
        if bgra_pixels.len() != expected {
            return Err(OcrError::InvalidBufferSize {
                expected,
                actual: bgra_pixels.len(),
            });
        }
        if width == 0 || height == 0 {
            return Ok(Vec::new());
        }

        let writer = DataWriter::new()?;
        writer.WriteBytes(bgra_pixels)?;
        let ibuffer = writer.DetachBuffer()?;

        let w_i32 = i32::try_from(width).map_err(|_| OcrError::InvalidBufferSize {
            expected,
            actual: bgra_pixels.len(),
        })?;
        let h_i32 = i32::try_from(height).map_err(|_| OcrError::InvalidBufferSize {
            expected,
            actual: bgra_pixels.len(),
        })?;

        let bitmap = SoftwareBitmap::CreateCopyFromBuffer(
            &ibuffer,
            BitmapPixelFormat::Bgra8,
            w_i32,
            h_i32,
        )?;

        let result = self.engine.RecognizeAsync(&bitmap)?.join()?;
        let lines = result.Lines()?;
        let line_count = lines.Size()?;
        let mut out = Vec::with_capacity(line_count as usize);

        for i in 0..line_count {
            let line = lines.GetAt(i)?;
            let text = line.Text()?.to_string_lossy();
            let words_vec = line.Words()?;
            let word_count = words_vec.Size()?;

            let mut words = Vec::with_capacity(word_count as usize);
            let mut line_rect: Option<RectF> = None;

            for j in 0..word_count {
                let w = words_vec.GetAt(j)?;
                let br = w.BoundingRect()?;
                let r = RectF::new(br.X, br.Y, br.Width, br.Height);
                if r.is_valid() {
                    line_rect = Some(match line_rect {
                        Some(acc) => acc.union(r),
                        None => r,
                    });
                }
                words.push(OcrWord {
                    text: w.Text()?.to_string_lossy(),
                    rect: r,
                });
            }

            if let Some(rect) = line_rect {
                out.push(OcrLine { text, rect, words });
            }
        }

        Ok(out)
    }
}
