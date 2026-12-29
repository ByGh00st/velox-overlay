use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ScriptFamily {
    Auto,
    Latin,
    Cyrillic,
    Japanese,
    Chinese,
    Korean,
    Arabic,
    Greek,
    Devanagari,
}

#[derive(Debug, Clone, Copy, Serialize)]
pub struct LanguageInfo {
    pub code: &'static str,
    pub name_en: &'static str,
    pub name_tr: &'static str,
    pub native_name: &'static str,
    /// Recommended Windows WinRT OCR BCP-47 language tag (empty for `auto`).
    pub ocr_tag: &'static str,
    /// Windows Capability name for `Add-WindowsCapability -Online -Name ...`
    pub ocr_capability: &'static str,
    pub script: ScriptFamily,
    pub selectable_as_target: bool,
}

pub const SUPPORTED_LANGUAGES: &[LanguageInfo] = &[
    LanguageInfo {
        code: "auto",
        name_en: "Auto Detect",
        name_tr: "Otomatik Algıla",
        native_name: "Auto",
        ocr_tag: "en-US",
        ocr_capability: "Language.OCR~~~en-US~0.0.1.0",
        script: ScriptFamily::Auto,
        selectable_as_target: false,
    },
    LanguageInfo {
        code: "tr",
        name_en: "Turkish",
        name_tr: "Türkçe",
        native_name: "Türkçe",
        ocr_tag: "tr",
        ocr_capability: "Language.OCR~~~tr-TR~0.0.1.0",
        script: ScriptFamily::Latin,
        selectable_as_target: true,
    },
    LanguageInfo {
        code: "en",
        name_en: "English",
        name_tr: "İngilizce",
        native_name: "English",
        ocr_tag: "en-US",
        ocr_capability: "Language.OCR~~~en-US~0.0.1.0",
        script: ScriptFamily::Latin,
        selectable_as_target: true,
    },
    LanguageInfo {
        code: "de",
        name_en: "German",
        name_tr: "Almanca",
        native_name: "Deutsch",
        ocr_tag: "de-DE",
        ocr_capability: "Language.OCR~~~de-DE~0.0.1.0",
        script: ScriptFamily::Latin,
        selectable_as_target: true,
    },
    LanguageInfo {
        code: "fr",
        name_en: "French",
        name_tr: "Fransızca",
        native_name: "Français",
        ocr_tag: "fr-FR",
        ocr_capability: "Language.OCR~~~fr-FR~0.0.1.0",
        script: ScriptFamily::Latin,
        selectable_as_target: true,
    },
    LanguageInfo {
        code: "es",
        name_en: "Spanish",
        name_tr: "İspanyolca",
        native_name: "Español",
        ocr_tag: "es-ES",
        ocr_capability: "Language.OCR~~~es-ES~0.0.1.0",
        script: ScriptFamily::Latin,
        selectable_as_target: true,
    },
    LanguageInfo {
        code: "it",
        name_en: "Italian",
        name_tr: "İtalyanca",
        native_name: "Italiano",
        ocr_tag: "it-IT",
        ocr_capability: "Language.OCR~~~it-IT~0.0.1.0",
        script: ScriptFamily::Latin,
        selectable_as_target: true,
    },
    LanguageInfo {
        code: "pt",
        name_en: "Portuguese",
        name_tr: "Portekizce",
        native_name: "Português",
        ocr_tag: "pt-BR",
        ocr_capability: "Language.OCR~~~pt-BR~0.0.1.0",
        script: ScriptFamily::Latin,
        selectable_as_target: true,
    },
    LanguageInfo {
        code: "ru",
        name_en: "Russian",
        name_tr: "Rusça",
        native_name: "Русский",
        ocr_tag: "ru",
        ocr_capability: "Language.OCR~~~ru-RU~0.0.1.0",
        script: ScriptFamily::Cyrillic,
        selectable_as_target: true,
    },
    LanguageInfo {
        code: "uk",
        name_en: "Ukrainian",
        name_tr: "Ukraynaca",
        native_name: "Українська",
        ocr_tag: "uk",
        ocr_capability: "Language.OCR~~~uk-UA~0.0.1.0",
        script: ScriptFamily::Cyrillic,
        selectable_as_target: true,
    },
    LanguageInfo {
        code: "ja",
        name_en: "Japanese",
        name_tr: "Japonca",
        native_name: "日本語",
        ocr_tag: "ja",
        ocr_capability: "Language.OCR~~~ja-JP~0.0.1.0",
        script: ScriptFamily::Japanese,
        selectable_as_target: true,
    },
    LanguageInfo {
        code: "zh-CN",
        name_en: "Chinese (Simplified)",
        name_tr: "Çince (Basitleştirilmiş)",
        native_name: "简体中文",
        ocr_tag: "zh-Hans-CN",
        ocr_capability: "Language.OCR~~~zh-CN~0.0.1.0",
        script: ScriptFamily::Chinese,
        selectable_as_target: true,
    },
    LanguageInfo {
        code: "zh-TW",
        name_en: "Chinese (Traditional)",
        name_tr: "Çince (Geleneksel)",
        native_name: "繁體中文",
        ocr_tag: "zh-Hant-TW",
        ocr_capability: "Language.OCR~~~zh-TW~0.0.1.0",
        script: ScriptFamily::Chinese,
        selectable_as_target: true,
    },
    LanguageInfo {
        code: "ko",
        name_en: "Korean",
        name_tr: "Korece",
        native_name: "한국어",
        ocr_tag: "ko",
        ocr_capability: "Language.OCR~~~ko-KR~0.0.1.0",
        script: ScriptFamily::Korean,
        selectable_as_target: true,
    },
    LanguageInfo {
        code: "ar",
        name_en: "Arabic",
        name_tr: "Arapça",
        native_name: "العربية",
        ocr_tag: "ar-SA",
        ocr_capability: "Language.OCR~~~ar-SA~0.0.1.0",
        script: ScriptFamily::Arabic,
        selectable_as_target: true,
    },
    LanguageInfo {
        code: "nl",
        name_en: "Dutch",
        name_tr: "Felemenkçe",
        native_name: "Nederlands",
        ocr_tag: "nl-NL",
        ocr_capability: "Language.OCR~~~nl-NL~0.0.1.0",
        script: ScriptFamily::Latin,
        selectable_as_target: true,
    },
    LanguageInfo {
        code: "pl",
        name_en: "Polish",
        name_tr: "Lehçe",
        native_name: "Polski",
        ocr_tag: "pl",
        ocr_capability: "Language.OCR~~~pl-PL~0.0.1.0",
        script: ScriptFamily::Latin,
        selectable_as_target: true,
    },
    LanguageInfo {
        code: "sv",
        name_en: "Swedish",
        name_tr: "İsveççe",
        native_name: "Svenska",
        ocr_tag: "sv-SE",
        ocr_capability: "Language.OCR~~~sv-SE~0.0.1.0",
        script: ScriptFamily::Latin,
        selectable_as_target: true,
    },
    LanguageInfo {
        code: "el",
        name_en: "Greek",
        name_tr: "Yunanca",
        native_name: "Ελληνικά",
        ocr_tag: "el",
        ocr_capability: "Language.OCR~~~el-GR~0.0.1.0",
        script: ScriptFamily::Greek,
        selectable_as_target: true,
    },
    LanguageInfo {
        code: "hi",
        name_en: "Hindi",
        name_tr: "Hintçe",
        native_name: "हिन्दी",
        ocr_tag: "hi",
        ocr_capability: "Language.OCR~~~hi-IN~0.0.1.0",
        script: ScriptFamily::Devanagari,
        selectable_as_target: true,
    },
];

/// Looks up metadata for a supported language code (case-insensitive, e.g. `"tr"`, `"zh-CN"`, `"auto"`).
pub fn find_language(code: &str) -> Option<&'static LanguageInfo> {
    SUPPORTED_LANGUAGES
        .iter()
        .find(|l| l.code.eq_ignore_ascii_case(code))
}

/// Returns `true` if `code` is a valid source language (including `"auto"`).
pub fn is_valid_source_lang(code: &str) -> bool {
    find_language(code).is_some()
}

/// Returns `true` if `code` is a valid translation target language (excludes `"auto"`).
pub fn is_valid_target_lang(code: &str) -> bool {
    find_language(code).is_some_and(|l| l.selectable_as_target)
}

/// Returns the DirectWrite BCP-47 locale tag for rendering `target_lang` text with authentic
/// regional glyph forms (e.g. `ja-JP` vs `zh-CN` vs `zh-TW` Han unification, `ar-SA`, `tr-TR`).
pub fn dwrite_locale_for_target(target_lang: &str) -> &'static str {
    match target_lang.to_ascii_lowercase().as_str() {
        "tr" => "tr-TR",
        "en" => "en-US",
        "de" => "de-DE",
        "fr" => "fr-FR",
        "es" => "es-ES",
        "it" => "it-IT",
        "pt" => "pt-BR",
        "ru" => "ru-RU",
        "uk" => "uk-UA",
        "ja" => "ja-JP",
        "zh-cn" => "zh-CN",
        "zh-tw" => "zh-TW",
        "ko" => "ko-KR",
        "ar" => "ar-SA",
        "nl" => "nl-NL",
        "pl" => "pl-PL",
        "sv" => "sv-SE",
        "el" => "el-GR",
        "hi" => "hi-IN",
        _ => "en-US",
    }
}

/// Returns `true` when `target_lang` is written right-to-left (Arabic).
pub fn is_rtl_language(code: &str) -> bool {
    find_language(code).is_some_and(|l| l.script == ScriptFamily::Arabic)
}

/// Returns the best WinRT OCR BCP-47 tag for the given source language code.
pub fn recommended_ocr_tag(source_lang: &str, preferred_fallback: &str) -> String {
    if source_lang.eq_ignore_ascii_case("auto") {
        return preferred_fallback.to_string();
    }
    find_language(source_lang)
        .map(|l| l.ocr_tag.to_string())
        .unwrap_or_else(|| preferred_fallback.to_string())
}

/// Returns whether the local offline Firefox INT8 SSRU registry supports this language pair
/// either directly (1-hop) or via automatic 2-hop English pivot (`src -> en -> dst`).
pub fn is_offline_pair_supported(source_lang: &str, target_lang: &str) -> bool {
    crate::translate::downloader::resolve_offline_route(source_lang, target_lang).is_supported()
}

/// Classifies the dominant script of a character for multi-language text filtering.
#[inline]
pub fn char_script(ch: char) -> Option<ScriptFamily> {
    let cp = ch as u32;
    match cp {
        0x0041..=0x005A | 0x0061..=0x007A | 0x00C0..=0x024F => Some(ScriptFamily::Latin),
        0x0400..=0x04FF => Some(ScriptFamily::Cyrillic),
        0x3040..=0x30FF => Some(ScriptFamily::Japanese),
        0x4E00..=0x9FFF | 0x3400..=0x4DBF => Some(ScriptFamily::Chinese),
        0xAC00..=0xD7AF | 0x1100..=0x11FF => Some(ScriptFamily::Korean),
        0x0600..=0x06FF | 0x0750..=0x077F => Some(ScriptFamily::Arabic),
        0x0370..=0x03FF => Some(ScriptFamily::Greek),
        0x0900..=0x097F => Some(ScriptFamily::Devanagari),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn validates_language_catalog_and_offline_pairs() {
        assert!(is_valid_source_lang("auto"));
        assert!(!is_valid_target_lang("auto"));
        assert!(is_valid_target_lang("tr"));
        assert!(is_valid_source_lang("ja"));
        assert!(is_valid_source_lang("ru"));

        assert!(is_offline_pair_supported("en", "tr"));
        assert!(is_offline_pair_supported("auto", "tr"));
        assert!(is_offline_pair_supported("de", "en"));
        assert!(is_offline_pair_supported("de", "tr"));
        assert!(is_offline_pair_supported("ru", "tr"));
        assert!(is_offline_pair_supported("en", "zh-CN"));
        assert!(is_offline_pair_supported("ja", "tr"));
        assert!(is_offline_pair_supported("ko", "tr"));
        assert!(is_offline_pair_supported("zh-CN", "tr"));
        assert!(is_offline_pair_supported("tr", "en"));
        assert!(is_offline_pair_supported("tr", "de"));
        assert!(is_offline_pair_supported("sv", "tr"));
        assert!(!is_offline_pair_supported("el", "en"));
        assert!(!is_offline_pair_supported("el", "tr"));
    }

    #[test]
    fn classifies_unicode_scripts_accurately() {
        assert_eq!(char_script('あ'), Some(ScriptFamily::Japanese));
        assert_eq!(char_script('汉'), Some(ScriptFamily::Chinese));
        assert_eq!(char_script('한'), Some(ScriptFamily::Korean));
        assert_eq!(char_script('Д'), Some(ScriptFamily::Cyrillic));
        assert_eq!(char_script('ع'), Some(ScriptFamily::Arabic));
        assert_eq!(char_script('Ω'), Some(ScriptFamily::Greek));
        assert_eq!(char_script('ş'), Some(ScriptFamily::Latin));
    }

    #[test]
    fn maps_target_locales_and_rtl_flags() {
        assert_eq!(dwrite_locale_for_target("tr"), "tr-TR");
        assert_eq!(dwrite_locale_for_target("en"), "en-US");
        assert_eq!(dwrite_locale_for_target("ja"), "ja-JP");
        assert_eq!(dwrite_locale_for_target("zh-CN"), "zh-CN");
        assert_eq!(dwrite_locale_for_target("ar"), "ar-SA");
        assert!(is_rtl_language("ar"));
        assert!(!is_rtl_language("en"));
        assert!(!is_rtl_language("tr"));
    }
}
