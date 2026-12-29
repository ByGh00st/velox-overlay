use crate::lang::{ScriptFamily, char_script};
use crate::lang_detect::is_already_target_language;

/// Skips source-code lines before paragraph merging so code syntax cannot be fed to language
/// detection/NMT and then hidden under an opaque translated mask.
pub fn is_source_code_line(text: &str) -> bool {
    let line = text.trim();
    if line.is_empty() {
        return false;
    }
    let starts_code = [
        "fn ", "let ", "use ", "impl ", "pub ", "struct ", "enum ", "trait ", "mod ", "const ",
        "static ", "import ", "from ", "class ", "def ",
    ]
    .iter()
    .any(|prefix| line.starts_with(prefix));
    let strong_syntax = ["::", "->", "println!", "();", "=>", "!=", "==", "&&", "||"]
        .iter()
        .filter(|marker| line.contains(**marker))
        .count();
    let punctuation = line
        .chars()
        .filter(|c| matches!(c, '{' | '}' | '(' | ')' | ';' | '=' | '<' | '>'))
        .count();
    starts_code
        || strong_syntax >= 2
        || (line.ends_with(';') && punctuation >= 2)
        || (line.starts_with('{') && line.ends_with('}'))
}

pub(super) fn is_garbled_mixed_alphanumeric_sfx(text: &str) -> bool {
    let token = text.trim();
    if token.is_empty()
        || token.len() > 10
        || token.chars().any(|ch| !ch.is_ascii_alphanumeric())
        || ["3D", "B2B", "COVID19", "R2D2", "B52", "K9"]
            .iter()
            .any(|known| token.eq_ignore_ascii_case(known))
    {
        return false;
    }
    let lower = token.to_ascii_lowercase();
    // Preserve ordinals (`1st`, `2nd`, `3rd`, `4th`..), multipliers (`2x`, `10x`),
    // currency/time/unit expressions (`500yen`, `3am`, `10pm`, `24h`, `10km`, `50kg`),
    // and common game/manga labels (`LV99`, `HP50`, `MP10`, `Ch1`, `Ep2`, `Vol3`, `No1`).
    for suffix in [
        "st", "nd", "rd", "th", "x", "yen", "am", "pm", "km", "kg", "cm", "mm", "hr", "hrs",
        "min", "sec", "pts", "pt", "px", "mb", "gb", "fps", "hz", "h", "m", "s", "k",
    ] {
        if let Some(prefix) = lower.strip_suffix(suffix)
            && !prefix.is_empty()
            && prefix.bytes().all(|b| b.is_ascii_digit())
        {
            return false;
        }
    }
    for tag in [
        "lv", "lvl", "hp", "mp", "sp", "xp", "ch", "ep", "vol", "no", "s", "f", "b", "g", "v",
        "p",
    ] {
        if let Some(rest) = lower.strip_prefix(tag)
            && !rest.is_empty()
            && rest.bytes().all(|b| b.is_ascii_digit())
        {
            return false;
        }
    }
    token.bytes().any(|b| b.is_ascii_alphabetic()) && token.bytes().any(|b| b.is_ascii_digit())
}

/// Detects standalone manga sound-effect (SFX) onomatopoeia when the user explicitly disables
/// SFX translation so background artwork stays uncluttered
/// while real dialogue bubbles remain untouched.
pub fn is_standalone_manga_sfx(text: &str) -> bool {
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return false;
    }
    // Pure Japanese katakana onomatopoeia (1-6 chars, e.g. ドン, ゴゴゴ, バキッ, ザッ, ドキドキ)
    // without kanji or hiragana grammatical particles.
    let jp_core: Vec<char> = trimmed
        .chars()
        .filter(|c| !c.is_whitespace() && !matches!(c, '!' | '?' | '！' | '？' | '…' | '・' | 'ー' | '〜' | '~'))
        .collect();
    if !jp_core.is_empty()
        && jp_core.len() <= 6
        && jp_core.iter().all(|&c| ('\u{30A0}'..='\u{30FF}').contains(&c))
    {
        return true;
    }
    // Single-token Latin comic onomatopoeia (e.g. "BOOM!", "BAM!!", "WHOOSH", "CRACK!", "SLASH!").
    if trimmed.split_whitespace().count() == 1 {
        let lower = trimmed
            .trim_matches(|c: char| !c.is_ascii_alphabetic())
            .to_ascii_lowercase();
        const LATIN_SFX: &[&str] = &[
            "bam", "bang", "boom", "kaboom", "pow", "wham", "whack", "smack", "slap", "thud",
            "thump", "crash", "smash", "crack", "snap", "slash", "swish", "whoosh", "woosh",
            "swoosh", "zoom", "vroom", "zapp", "zap", "bzz", "bzzz", "buzz", "hiss", "roar",
            "growl", "rumble", "clank", "clang", "clatter", "click", "clack", "tick", "tock",
            "drip", "drop", "splash", "splat", "squish", "crunch", "chomp", "gulp", "gasp",
            "pant", "huff", "puff", "sob", "sniff", "fwoosh", "shing", "ting", "ding", "ring",
            "blam", "baam", "booom", "krrk", "grrr", "arggh", "fwip", "whip", "poof", "pop",
            "plop", "bonk", "boing", "sizzle", "crackle", "creak", "squeak", "rustle", "flutter",
            "tap", "pat", "step", "stomp", "throb", "ba-dump", "badump", "doki",
        ];
        if LATIN_SFX.contains(&lower.as_str()) {
            return true;
        }
    }
    false
}

pub(super) fn is_short_sidebar_label(text: &str) -> bool {
    let trimmed = text.trim().trim_end_matches(['.', ':']);
    const LABELS: &[&str] = &[
        "home",
        "search",
        "explore",
        "history",
        "my apps",
        "gallery",
        "settings",
        "library",
        "profile",
        "account",
        "bookmarks",
        "downloads",
        "collections",
    ];
    LABELS
        .iter()
        .any(|label| trimmed.eq_ignore_ascii_case(label))
}


#[inline]
pub(super) fn looks_like_comic_all_caps(s: &str) -> bool {
    let mut upper = 0usize;
    let mut lower = 0usize;
    for ch in s.chars() {
        if ch.is_ascii_uppercase() || ch == 'İ' {
            upper += 1;
        } else if ch.is_ascii_lowercase() || ch == 'ı' {
            lower += 1;
        }
    }
    (upper >= 2 && lower == 0) || (upper >= 4 && upper >= lower.saturating_mul(4))
}

fn is_known_camelcase_brand(word: &str) -> bool {
    let trimmed = word.trim_matches(|c: char| !c.is_ascii_alphanumeric());
    matches!(
        trimmed,
        "GitHub"
            | "YouTube"
            | "JavaScript"
            | "TypeScript"
            | "DirectX"
            | "Direct2D"
            | "Direct3D"
            | "DirectComposition"
            | "DirectWrite"
            | "WebView"
            | "WebView2"
            | "OpenAI"
            | "DeepL"
            | "PlayStation"
            | "iPhone"
            | "iPad"
            | "macOS"
            | "iOS"
            | "eBay"
            | "PayPal"
            | "LinkedIn"
            | "WhatsApp"
            | "TikTok"
            | "PowerShell"
            | "OneDrive"
            | "AppData"
            | "MacBook"
            | "SteamOS"
            | "WinRT"
            | "PaddleOCR"
            | "MangaOCR"
            | "McDonald"
            | "McDonalds"
    )
}

fn is_erratic_mixed_case_word(word: &str) -> bool {
    let alpha: Vec<char> = word.chars().filter(|c| c.is_ascii_alphabetic()).collect();
    if alpha.len() < 3 || is_known_camelcase_brand(word) {
        return false;
    }
    let has_upper = alpha.iter().any(|c| c.is_ascii_uppercase());
    let has_lower = alpha.iter().any(|c| c.is_ascii_lowercase());
    if !has_upper || !has_lower {
        return false;
    }
    // Preserve plural acronyms (`APIs`, `PDFs`, `URLs`, `NPCs`, `GPUs`, `CPUs`).
    if alpha.len() >= 3
        && alpha[..alpha.len() - 1].iter().all(|c| c.is_ascii_uppercase())
        && *alpha.last().unwrap_or(&' ') == 's'
    {
        return false;
    }
    // Normal `Titlecase`: 1st char uppercase, rest lowercase -> NOT erratic.
    if alpha[0].is_ascii_uppercase() && alpha[1..].iter().all(|c| c.is_ascii_lowercase()) {
        return false;
    }
    // Everything else mixing upper & lower inside a single non-brand word (`SeveN`, `PIXel`,
    // `maNGa`, `tExt`, `WHISpEr`, `SmALL`, `piXel`) is micro-font OCR casing noise.
    true
}

/// Repairs erratic mid-word capitalization produced by 6–8 px micro-text OCR
/// (`"SeveN PIXel small maNGa WhIsper"` -> `"Seven pixel small manga whisper"`)
/// so case-sensitive SentencePiece tokenizers in Marian/Firefox NMT translate it cleanly.
pub(crate) fn normalize_erratic_mixed_case_ocr(input: &str) -> String {
    if !input.split_whitespace().any(is_erratic_mixed_case_word) {
        return input.to_string();
    }
    let mut out = String::with_capacity(input.len());
    let mut start_of_sentence = true;
    for token in input.split_inclusive(|c: char| c.is_whitespace()) {
        let word_end = token
            .find(|c: char| c.is_whitespace())
            .unwrap_or(token.len());
        let (word, ws) = token.split_at(word_end);
        if is_erratic_mixed_case_word(word) {
            let mut cap_next = start_of_sentence;
            for ch in word.chars() {
                if ch.is_ascii_alphabetic() {
                    if cap_next {
                        out.push(ch.to_ascii_uppercase());
                        cap_next = false;
                    } else {
                        out.push(ch.to_ascii_lowercase());
                    }
                } else {
                    out.push(ch);
                }
            }
        } else {
            out.push_str(word);
        }
        let trimmed_word = word.trim_end_matches(['"', '\'', ')', ']', '”', '’']);
        start_of_sentence = trimmed_word.ends_with(['.', '!', '?']);
        out.push_str(ws);
    }
    out
}

/// Converts ALL-CAPS comic/webtoon lettering (e.g. `"THE SPECK OF LIGHT ROSE..."`) into
/// natural sentence case before NMT so translators do not misclassify words as acronyms.
/// Also repairs erratic mid-word capitalization on 6–8 px micro-text OCR so SentencePiece
/// never shatters words into untranslatable subwords.
/// Preserves standalone English `"I"` pronouns (`I`, `I'm`, `I'll`, `I've`, `I'd`) and common
/// short UI/gaming abbreviations (`HP`, `MP`, `XP`, `NPC`, `FPS`, `OK`, `AI`, `UI`).
pub fn normalize_comic_all_caps(input: &str) -> String {
    if !looks_like_comic_all_caps(input) {
        return normalize_erratic_mixed_case_ocr(input);
    }

    const KEEP_UPPER: &[&str] = &[
        "HP", "MP", "XP", "SP", "LV", "LVL", "NPC", "FPS", "OK", "AI", "UI", "UX", "ID", "URL",
        "PDF", "CPU", "GPU", "RAM", "USB", "API", "FAQ", "USA", "UK", "EU", "TV", "PC",
    ];

    // Normalize tight comic em/en dashes (`BADLANDS—I DIDN'T` -> `BADLANDS — I DIDN'T`) before
    // tokenizing so pronouns (`I`, `I'm`) and compound words on either side stay distinct for NMT.
    let spaced_dashes = input.replace('—', " — ").replace('–', " – ");
    let mut out = String::with_capacity(spaced_dashes.len());
    let mut start_of_sentence = true;

    for token in spaced_dashes.split_inclusive(|c: char| c.is_whitespace()) {
        let word_end = token
            .find(|c: char| c.is_whitespace())
            .unwrap_or(token.len());
        let (word, ws) = token.split_at(word_end);

        let alpha_only: String = word.chars().filter(|c| c.is_ascii_alphabetic()).collect();
        let is_kept_acronym = KEEP_UPPER.contains(&alpha_only.as_str());
        let is_i_pronoun = matches!(
            word.trim_matches(|c: char| !c.is_ascii_alphabetic() && c != '\'' && c != '’')
                .replace('’', "'")
                .as_str(),
            "I" | "I'M" | "I'LL" | "I'VE" | "I'D"
        );

        if is_kept_acronym {
            out.push_str(word);
        } else if is_i_pronoun {
            let mut first_alpha = true;
            for ch in word.chars() {
                if ch.is_ascii_alphabetic() {
                    if first_alpha {
                        out.push('I');
                        first_alpha = false;
                    } else {
                        out.push(ch.to_ascii_lowercase());
                    }
                } else {
                    out.push(ch);
                }
            }
        } else {
            let mut capitalize_next = start_of_sentence;
            for ch in word.chars() {
                if ch.is_ascii_alphabetic() {
                    if capitalize_next {
                        out.push(ch.to_ascii_uppercase());
                        capitalize_next = false;
                    } else {
                        out.push(ch.to_ascii_lowercase());
                    }
                } else {
                    out.push(ch);
                }
            }
        }

        // Update sentence-start tracker based on trailing punctuation of `word`.
        let trimmed_word = word.trim_end_matches(['"', '\'', ')', ']', '”', '’']);
        start_of_sentence = trimmed_word.ends_with(['.', '!', '?']);
        out.push_str(ws);
    }

    out
}

/// Filters out pure numbers, timestamps, URLs, short symbols, and text already in Turkish.
pub fn should_translate_text(text: &str) -> bool {
    should_translate_for_target(text, "auto", "tr")
}

/// Multi-script filter supporting Latin, Cyrillic, Japanese, Chinese, Korean, Arabic, Greek,
/// and Devanagari while skipping bare URLs, numbers, and text already written in `target_lang`.
pub fn should_translate_for_target(text: &str, source_lang: &str, target_lang: &str) -> bool {
    should_translate_for_mode(text, source_lang, target_lang, false)
}

/// Multi-script filter supporting Latin, Cyrillic, Japanese, Chinese, Korean, Arabic, Greek,
/// and Devanagari while skipping bare URLs, numbers, and text already written in `target_lang`.
pub fn should_translate_for_mode(
    text: &str,
    source_lang: &str,
    target_lang: &str,
    manga_mode: bool,
) -> bool {
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return false;
    }

    if !manga_mode && is_code_or_repo_identifier(trimmed) {
        return false;
    }

    if trimmed.starts_with("http://")
        || trimmed.starts_with("https://")
        || trimmed.starts_with("C:\\")
        || trimmed.starts_with("c:\\")
    {
        return false;
    }

    let mut total_letters = 0usize;
    let mut cjk_or_non_latin = 0usize;

    for ch in trimmed.chars() {
        if ch.is_alphabetic() {
            total_letters += 1;
            if let Some(sc) = char_script(ch)
                && sc != ScriptFamily::Latin
            {
                cjk_or_non_latin += 1;
            }
        }
    }

    let is_single_valid_comic_word = manga_mode
        && matches!(
            trimmed
                .trim_matches(|c: char| matches!(c, '!' | '?' | '.' | ',' | '"' | '\'' | '’' | '…'))
                .to_ascii_lowercase()
                .as_str(),
            "i" | "a" | "o"
        );
    let min_letters = if cjk_or_non_latin > 0 || is_single_valid_comic_word {
        1
    } else {
        2
    };
    if total_letters < min_letters {
        return false;
    }

    let non_ws = trimmed
        .chars()
        .filter(|c| !c.is_whitespace())
        .count()
        .max(1);
    if (total_letters as f32 / non_ws as f32) < 0.20 {
        return false;
    }

    if cjk_or_non_latin == 0 && is_isolated_ui_icon_garbage(trimmed) {
        return false;
    }

    if is_already_target_language(trimmed, source_lang, target_lang) {
        return false;
    }

    true
}

pub(super) fn should_keep_or_translate(
    text: &str,
    source_lang: &str,
    target_lang: &str,
    manga_mode: bool,
) -> bool {
    should_translate_for_mode(text.trim(), source_lang, target_lang, manga_mode)
}

/// Strips leading OCR-misread UI radio/checkbox/bullet icon prefixes (`"O Standard"`, `"C) Large"`,
/// `"ç; Settings"`) so clean labels translate without stray glyph prefixes.
pub fn strip_ui_icon_prefixes(input: &str) -> String {
    strip_ui_icon_prefixes_with_flag(input).0
}

pub(super) fn strip_ui_icon_prefixes_with_flag(input: &str) -> (String, bool) {
    let mut s = input.trim();
    let mut stripped_any = false;
    loop {
        let next = if let Some(rest) = s
            .strip_prefix("C) ")
            .or_else(|| s.strip_prefix("c) "))
            .or_else(|| s.strip_prefix("O) "))
            .or_else(|| s.strip_prefix("o) "))
            .or_else(|| s.strip_prefix("() "))
            .or_else(|| s.strip_prefix("ç; "))
            .or_else(|| s.strip_prefix("c; "))
        {
            rest.trim_start()
        } else if let Some(rest) = s.strip_prefix("O ").or_else(|| s.strip_prefix("o ")) {
            // Only strip standalone leading `O ` / `o ` when followed by a capitalized label/lang
            // (radio button dot or GitHub language circle), preserving normal prose.
            let next_starts_upper = rest.chars().next().is_some_and(char::is_uppercase);
            if next_starts_upper {
                rest.trim_start()
            } else {
                break;
            }
        } else {
            break;
        };
        if next.len() == s.len() {
            break;
        }
        stripped_any = true;
        s = next;
    }
    (s.to_string(), stripped_any)
}

pub(super) fn is_icon_plus_metric(trimmed: &str) -> bool {
    let mut parts = trimmed.split_whitespace();
    if let (Some(first), Some(second), None) = (parts.next(), parts.next(), parts.next()) {
        let first_is_icon = first.chars().count() <= 2
            && first.chars().all(|c| {
                matches!(
                    c,
                    'O' | 'o'
                        | 'C'
                        | 'c'
                        | 'Y'
                        | 'v'
                        | 'V'
                        | 'ç'
                        | ';'
                        | ')'
                        | '*'
                        | '•'
                        | '☆'
                        | '★'
                )
            });
        let second_is_metric = second
            .chars()
            .all(|c| c.is_ascii_digit() || matches!(c, ',' | '.' | 'k' | 'K' | 'm' | 'M' | '+'));
        return first_is_icon && second_is_metric;
    }
    false
}

pub(super) fn is_browser_zoom_widget(trimmed: &str) -> bool {
    // Rejects browser/reader zoom controls like `Q 1.0x`, `Q 1.0x Q`, `1.0x α`, `100%`.
    let tokens: Vec<&str> = trimmed.split_whitespace().collect();
    if tokens.is_empty() || tokens.len() > 3 {
        return false;
    }
    let has_zoom = tokens.iter().any(|t| {
        let lower = t.to_ascii_lowercase();
        lower.ends_with('x')
            && lower.len() >= 2
            && lower[..lower.len() - 1]
                .chars()
                .all(|c| c.is_ascii_digit() || c == '.')
            && lower[..lower.len() - 1].chars().any(|c| c.is_ascii_digit())
    });
    has_zoom
        && tokens.iter().all(|t| {
            let lower = t.to_ascii_lowercase();
            (lower.ends_with('x')
                && lower[..lower.len() - 1]
                    .chars()
                    .all(|c| c.is_ascii_digit() || c == '.'))
                || t.chars().count() == 1
        })
}

/// Detects isolated UI icon OCR noise (`ç;`, `O`, `C)`, `Y`, `Y 1,234`, `Q 1.0x`, `12k`, etc.)
/// that should never be rendered as a translated box.
pub fn is_isolated_ui_icon_garbage(trimmed: &str) -> bool {
    if is_browser_zoom_widget(trimmed) {
        return true;
    }
    let core = trimmed
        .trim_matches(|c: char| {
            matches!(
                c,
                '!' | '?' | '.' | ',' | '"' | '\'' | '’' | '‘' | '“' | '”' | '…' | ':' | ';'
            )
        })
        .trim();
    let core_len = core.chars().count();
    if core_len == 0 {
        return true;
    }
    if core_len <= 2 && trimmed.chars().count() <= 4 {
        // Allow genuine short 1-2 letter words even with outer punctuation (`I?`, `No!`, `Ah!`).
        const SHORT_WORDS: &[&str] = &[
            "i", "a", "ok", "no", "go", "up", "in", "on", "to", "by", "or", "at", "of", "as", "if",
            "is", "it", "we", "me", "my", "he", "be", "do", "so", "us", "hi", "ah", "oh", "eh",
            "ha", "uh", "um", "ow", "yo", "ai", "ui", "ux", "id", "en", "tr", "de", "fr", "es",
            "ja", "ko", "ru", "ar", "zh", "am", "an", "ex", "hm", "mm", "ya", "ye", "mr", "ms",
            "dr", "st", "vs", "ma", "pa", "ho", "aw", "ew", "sh",
        ];
        let lower = core.to_ascii_lowercase();
        if SHORT_WORDS.contains(&lower.as_str()) {
            return false;
        }
        return true;
    }

    is_icon_plus_metric(trimmed)
}

fn is_comic_stammer_token(parts: &[&str]) -> bool {
    if parts.len() < 2 {
        return false;
    }
    let prefix_short = parts[..parts.len() - 1]
        .iter()
        .all(|p| !p.is_empty() && p.len() <= 2 && p.bytes().all(|b| b.is_ascii_alphabetic()));
    let all_alpha = parts
        .iter()
        .all(|p| !p.is_empty() && p.bytes().all(|b| b.is_ascii_alphabetic()));
    let repeated_same = parts.windows(2).any(|w| w[0].eq_ignore_ascii_case(w[1]));
    let matching_initial = parts[0].as_bytes().first().is_some_and(|first| {
        parts[1..].iter().all(|p| {
            p.as_bytes()
                .first()
                .is_some_and(|b| b.eq_ignore_ascii_case(first))
        })
    });
    all_alpha && prefix_short && (repeated_same || matching_initial)
}

/// Detects code identifiers, repository slugs (`username / repo-name`, `owner/repo`), `snake_case`,
/// and source file paths that must stay untranslated.
pub fn is_code_or_repo_identifier(trimmed: &str) -> bool {
    let token = trimmed.trim();
    if !token.is_empty() && !token.contains(char::is_whitespace) {
        let lower = token.to_ascii_lowercase();
        // GitHub names and technical badges are labels, not prose. Keep this deliberately
        // narrow so ordinary short UI words such as About, Fork, and yesterday remain eligible.
        if matches!(
            lower.as_str(),
            "dxgi" | "onnx" | "overlay" | "wasapi" | "tauri" | "xgi" | "directcomposition"
        ) {
            return true;
        }
        if token.starts_with('.') && !token[1..].contains('.') {
            return true; // `.cargo`, `.gitignore`, `.github`
        }
        if let Some(version) = lower.strip_prefix('v')
            && version.split('.').count() >= 2
            && version
                .split('.')
                .all(|part| !part.is_empty() && part.chars().all(|c| c.is_ascii_digit()))
        {
            return true; // standalone semantic version such as `v0.5.0`
        }
        if token.contains('-')
            && token
                .chars()
                .all(|c| c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.'))
            && token.chars().any(|c| c.is_ascii_alphabetic())
        {
            let parts: Vec<&str> = token.split('-').filter(|part| !part.is_empty()).collect();
            let known_project_slug = matches!(
                lower.as_str(),
                "velox-overlay" | "src-tauri" | "direct-composition" | "high-dpi"
            );
            // A single hyphen is common in ordinary prose (well-known, hard-working, two-faced).
            // Keep those translatable; retain only strong package/repository signals here.
            if !is_comic_stammer_token(&parts)
                && (known_project_slug
                    || token.chars().any(|c| c.is_ascii_digit())
                    || token.matches('-').count() >= 2
                    || parts.iter().any(|part| {
                        matches!(
                            part.to_ascii_lowercase().as_str(),
                            "src"
                                | "test"
                                | "tests"
                                | "tauri"
                                | "cargo"
                                | "overlay"
                                | "ocr"
                                | "onnx"
                                | "wasapi"
                        )
                    }))
            {
                return true;
            }
        }
    }

    // 1. Repository slug or path (`owner/repo`, `src/app.rs`, or explicit hyphenated/versioned
    // GitHub breadcrumb `openai / whisper-tiny`). Never reject spaced plain-word UI labels such
    // as `"OCR / Çeviri"`, `"OCR / qeviri"`, `"Games / Movies"`, or `"On / Off"`.
    if let Some((left, right)) = trimmed.split_once('/') {
        let is_contiguous = !trimmed.contains(char::is_whitespace);
        let l = left.trim();
        let r = right.trim();
        let is_slug_seg = |seg: &str| -> bool {
            !seg.is_empty()
                && !seg.contains(char::is_whitespace)
                && seg
                    .chars()
                    .all(|c| c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.'))
                && seg.chars().any(|c| c.is_ascii_alphanumeric())
        };
        if is_slug_seg(l) && is_slug_seg(r) {
            let has_explicit_code_punct_or_digit = l.contains(['-', '_', '.'])
                || r.contains(['-', '_', '.'])
                || l.chars().any(|c| c.is_ascii_digit())
                || r.chars().any(|c| c.is_ascii_digit());
            let contiguous_looks_code = is_contiguous
                && (has_explicit_code_punct_or_digit
                    || (r.chars().next().is_some_and(|c| c.is_ascii_lowercase()) && r.len() >= 3)
                    || (l.chars().skip(1).any(|c| c.is_ascii_uppercase())
                        && l.chars().any(|c| c.is_ascii_lowercase())));
            if contiguous_looks_code || (!is_contiguous && has_explicit_code_punct_or_digit) {
                return true;
            }
        }
    }

    // 2. Single-token code identifier (`snake_case`, `kebab-case-pkg`, `file.rs`, `foo::bar`).
    if !trimmed.contains(char::is_whitespace) {
        if trimmed.contains('_') || trimmed.contains("::") || trimmed.starts_with("--") {
            return true;
        }
        if let Some((stem, ext)) = trimmed.rsplit_once('.')
            && !stem.is_empty()
            && matches!(
                ext.to_ascii_lowercase().as_str(),
                "rs" | "ts"
                    | "tsx"
                    | "js"
                    | "jsx"
                    | "py"
                    | "go"
                    | "cpp"
                    | "hpp"
                    | "c"
                    | "h"
                    | "json"
                    | "toml"
                    | "yaml"
                    | "yml"
                    | "md"
                    | "hlsl"
                    | "onnx"
                    | "exe"
                    | "dll"
            )
        {
            return true;
        }
    }
    false
}

/// Detects GitHub/dashboard card metadata footers (e.g. `Python 12,345 1,234`, `1,200 stars today`,
/// `Built by`) so they stay separate from card body descriptions above them.
pub(super) fn is_card_metadata_row(trimmed: &str) -> bool {
    let lower = trimmed.to_ascii_lowercase();
    if lower.contains("stars today")
        || lower.contains("stars this week")
        || lower.contains("stars this month")
        || lower.starts_with("built by")
    {
        return true;
    }
    let tokens: Vec<&str> = trimmed.split_whitespace().collect();
    if tokens.len() >= 2 && tokens.len() <= 6 {
        let numeric_tokens = tokens
            .iter()
            .filter(|t| {
                t.chars().any(|c| c.is_ascii_digit())
                    && t.chars().all(|c| {
                        c.is_ascii_digit() || matches!(c, ',' | '.' | 'k' | 'K' | 'm' | 'M' | '+')
                    })
            })
            .count();
        if numeric_tokens >= 2 {
            return true;
        }
    }
    false
}

/// Repairs isolated Turkish-OCR confusable artifacts (`ı` -> `i`, `İ` -> `I`) and common comic
/// font `1` -> `I` pronoun misreads (`"1 am "`, `"1'm"`, `"1 was "`, `"1 didn't"`, etc.) inside
/// already-verified English/non-Turkish text.
pub fn clean_english_ocr_artifacts(text: &str, source_lang: &str, target_lang: &str) -> String {
    let mut base = if !target_lang.eq_ignore_ascii_case("tr")
        || source_lang.eq_ignore_ascii_case("tr")
        || !text.contains(['ı', 'İ'])
    {
        text.to_string()
    } else {
        let mut out = String::with_capacity(text.len());
        for ch in text.chars() {
            match ch {
                'ı' => out.push('i'),
                'İ' => out.push('I'),
                other => out.push(other),
            }
        }
        out
    };

    if matches!(
        source_lang.to_ascii_lowercase().as_str(),
        "en" | "en-us" | "en-gb" | "auto"
    ) && !target_lang.eq_ignore_ascii_case("en")
        && base.contains('1')
    {
        base = repair_comic_one_as_i_pronoun(&base);
    }
    if matches!(
        source_lang.to_ascii_lowercase().as_str(),
        "en" | "en-us" | "en-gb" | "auto"
    ) && !target_lang.eq_ignore_ascii_case("en")
    {
        base = repair_small_english_ocr_confusions(&base);
    }
    base
}

fn repair_small_english_ocr_confusions(input: &str) -> String {
    let mut output = input
        .replace("t'm", "I'm")
        .replace("l'm", "I'm")
        .replace("l'll", "I'll")
        .replace("l've", "I've")
        .replace("l'd", "I'd")
        .replace("T'M", "I'm")
        .replace("L'M", "I'm")
        .replace("H0OD", "HOOD")
        .replace("H0od", "Hood")
        .replace("h0od", "hood");
    // A lone OCR vertical stroke is a pronoun only when followed by a common first-person
    // predicate/contraction; digits and identifiers are deliberately left alone.
    for suffix in [
        " am", "'m", " will", "'ll", " have", "'ve", " was", " did", " don't", " can",
    ] {
        output = output.replace(&format!("|{suffix}"), &format!("I{suffix}"));
    }

    // Repair standalone lowercase `l` misread for uppercase comic pronoun `I` (`"l don't know"`,
    // `"l was there"`) and digit `0` inside ALL-CAPS comic words (`"Y0U"`, `"D0N'T"`, `"ST0P"`)
    // without touching real numbers or alphanumeric identifiers (`B2B`, `007`, `S01`, `C4`).
    const AFTER_L_PRONOUN_WORDS: &[&str] = &[
        "am", "was", "have", "had", "will", "would", "can", "could", "should", "must", "shall",
        "do", "did", "don't", "didn't", "can't", "won't", "haven't", "just", "only", "never",
        "always", "think", "thought", "know", "knew", "see", "saw", "want", "need", "hope",
        "guess", "swear", "promise", "got", "came", "went", "feel", "felt", "mean", "meant",
    ];
    const SHORT_ZERO_CAPS_WORDS: &[&str] = &["N0", "S0", "T0", "G0", "0H", "0K", "D0", "0N", "0R"];

    let tokens: Vec<&str> = output.split_inclusive(|c: char| c.is_whitespace()).collect();
    let mut rebuilt = String::with_capacity(output.len());
    for (idx, &tok) in tokens.iter().enumerate() {
        let word_end = tok.find(|c: char| c.is_whitespace()).unwrap_or(tok.len());
        let (word, ws) = tok.split_at(word_end);

        // 1. Standalone lowercase `l` followed by an English first-person verb.
        if word == "l" {
            let next_word = tokens
                .get(idx + 1)
                .map(|nt| {
                    nt.trim()
                        .trim_matches(|c: char| !c.is_ascii_alphabetic() && c != '\'' && c != '’')
                        .replace('’', "'")
                        .to_ascii_lowercase()
                })
                .unwrap_or_default();
            if AFTER_L_PRONOUN_WORDS.contains(&next_word.as_str()) {
                rebuilt.push('I');
                rebuilt.push_str(ws);
                continue;
            }
        }

        // 2. Digit `0` inside an ALL-CAPS alphabetic comic word (no other digits 1..9, no lowercase).
        if word.contains('0')
            && !word.bytes().any(|b| b.is_ascii_lowercase() || (b'1'..=b'9').contains(&b))
        {
            let core = word.trim_matches(|c: char| !c.is_ascii_alphanumeric());
            let upper_letters = core.bytes().filter(|b| b.is_ascii_uppercase()).count();
            let zero_count = core.bytes().filter(|&b| b == b'0').count();
            let is_caps_word_with_zero = (upper_letters >= 2 && zero_count >= 1)
                || SHORT_ZERO_CAPS_WORDS.contains(&core);
            if is_caps_word_with_zero {
                for ch in word.chars() {
                    rebuilt.push(if ch == '0' { 'O' } else { ch });
                }
                rebuilt.push_str(ws);
                continue;
            }
        }

        rebuilt.push_str(word);
        rebuilt.push_str(ws);
    }
    rebuilt
}

/// Repairs stylized comic-font OCR misreads where uppercase `"I"` is read as `"1"` before common
/// English verbs/contractions (`1'm`, `1'll`, `1've`, `1'd`, `1 am`, `1 was`, `1 have`, `1 didn't`,
/// `1 don't`, `1 can`, `1 will`, `1 just`, `1 snatched`, etc.) without touching real numbers.
fn repair_comic_one_as_i_pronoun(input: &str) -> String {
    const AFTER_I_WORDS: &[&str] = &[
        "am", "was", "have", "had", "will", "would", "can", "could", "should", "must", "shall",
        "do", "did", "don't", "didn't", "can't", "won't", "haven't", "just", "only", "never",
        "always", "think", "thought", "know", "knew", "see", "saw", "want", "need", "hope",
        "guess", "swear", "promise", "snatched", "took", "found", "got", "came", "went",
    ];
    let tokens: Vec<&str> = input.split_inclusive(|c: char| c.is_whitespace()).collect();
    let mut out = String::with_capacity(input.len());
    for (idx, &tok) in tokens.iter().enumerate() {
        let word_end = tok.find(|c: char| c.is_whitespace()).unwrap_or(tok.len());
        let (word, ws) = tok.split_at(word_end);
        let low = word.to_ascii_lowercase();
        let replaced: Option<&str> = match low.as_str() {
            "1'm" | "1m" => Some("I'm"),
            "1'll" => Some("I'll"),
            "1've" => Some("I've"),
            "1'd" => Some("I'd"),
            "1" => {
                let next_word = tokens
                    .get(idx + 1)
                    .map(|nt| {
                        nt.trim()
                            .trim_matches(|c: char| !c.is_ascii_alphabetic() && c != '\'')
                            .to_ascii_lowercase()
                    })
                    .unwrap_or_default();
                if AFTER_I_WORDS.contains(&next_word.as_str()) {
                    Some("I")
                } else {
                    None
                }
            }
            _ => None,
        };
        if let Some(r) = replaced {
            out.push_str(r);
        } else {
            out.push_str(word);
        }
        out.push_str(ws);
    }
    out
}

