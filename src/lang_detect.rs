use crate::lang::{ScriptFamily, char_script, find_language};

/// Latin-script languages supported by the universal same-language guard.
const LATIN_LANGS: [&str; 10] = ["en", "tr", "de", "fr", "es", "it", "pt", "nl", "pl", "sv"];

/// Returns `true` when `text` is already written in `target_lang`, so the overlay never
/// wastes NMT compute or hallucinates translations by translating a language into itself
/// (e.g. Turkish UI/prose when `target_lang == "tr"`, English when `target_lang == "en"`,
/// German when `target_lang == "de"`, Japanese when `target_lang == "ja"`, etc.).
///
/// Designed to be resilient against single-dot `ı`/`İ` confusables when Windows `OCR: tr`
/// reads English text or subtitles: English function words easily outscore isolated OCR noise.
pub fn is_already_target_language(text: &str, source_lang: &str, target_lang: &str) -> bool {
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return false;
    }

    let target = normalize_lang_code(target_lang);
    let source = normalize_lang_code(source_lang);
    if source == target {
        return true;
    }

    // Auto-source pages are otherwise vulnerable to false target-language matches when OCR
    // misses punctuation or sees a few short shared words. If independent language detection is
    // confident that the text is another supported language, never suppress it as target text.
    // This is especially important for long English prose being read with an English WinRT pack.
    if source == "auto"
        && let Some(detected) = detect_language(trimmed)
        && normalize_lang_code(detected) != target
    {
        return false;
    }

    // 1. Non-Latin script detection (deterministic across CJK, Korean, Arabic, Cyrillic, Greek, Hindi).
    let target_script = find_language(target_lang).map(|l| l.script);
    if let Some(ts) = target_script
        && ts != ScriptFamily::Latin
        && ts != ScriptFamily::Auto
    {
        return matches_non_latin_target(trimmed, target, ts);
    }

    // 2. Latin-script multi-language competitive scoring across all 10 supported Latin languages.
    let Some(target_idx) = LATIN_LANGS.iter().position(|&l| l == target) else {
        return false;
    };

    let (scores, word_count, total_letters, tr_unambig_count) = score_latin_languages(trimmed);
    if total_letters < 2 {
        return false;
    }

    let target_score = scores[target_idx];
    let best_other_score = scores
        .iter()
        .enumerate()
        .filter(|&(i, _)| i != target_idx)
        .map(|(_, &s)| s)
        .fold(0.0f32, f32::max);

    // English is the common source for GitHub prose. OCR can turn one Latin glyph into `ı` or
    // expose technical identifiers that accidentally score as Turkish; require multiple
    // independent Turkish signals before suppressing an explicitly English source line.
    if source == "en" && target == "tr" {
        // This must be a terminal decision. Falling through to the generic Turkish score guard
        // below reclassified ordinary English paragraphs as Turkish despite the explicit source
        // language (seen on Gutenberg: 483, 295, and 215 character paragraphs were dropped).
        return has_strong_turkish_evidence(trimmed, target_score, scores[0], best_other_score);
    }

    // When targeting Turkish (`tr`), short Turkish UI labels / chat phrases with zero competing
    // language hits (e.g. `"Masaüstü"`, `"dosyayı derle"`, `"Bilgisayar Tarihini Güncelle"`) OR
    // mixed Turkish+tech titles carrying >= 2 unambiguous Turkish diacritics (`ğ, ş, ç, ö, ü`)
    // must never be fed into EN->TR NMT even when `source_lang == "en"`.
    if target == "tr" {
        if best_other_score <= 0.01
            && (target_score >= 2.0 || (tr_unambig_count >= 1 && target_score >= 1.4))
        {
            return true;
        }
        if tr_unambig_count >= 2 && target_score >= 3.0 && target_score > best_other_score * 1.15 {
            return true;
        }
    }

    // Extra guard when user explicitly selected a specific source language (e.g. `en -> tr`):
    // require a slightly stronger margin for `target` over `source` so mixed phrases still translate,
    // while clearly already-Turkish chrome/comments on screen are skipped cleanly.
    let margin = if source != "auto" { 1.40 } else { 1.30 };
    let min_score = if word_count <= 3 { 2.0 } else { 3.0 };

    target_score >= min_score && target_score > best_other_score * margin
}

fn has_strong_turkish_evidence(
    text: &str,
    target_score: f32,
    en_score: f32,
    best_other_score: f32,
) -> bool {
    let lower = lowercase_turkish_aware(text);
    let tokens: Vec<String> = lower
        .split(|c: char| !c.is_alphabetic())
        .filter(|word| !word.is_empty())
        .map(str::to_owned)
        .collect();
    // Exclude high-frequency ASCII words that collide with common English prose/names (`her`,
    // `ben`, `var`, `sen`, `ama`, `hem`, `ara`) from standalone Turkish lexical counting so
    // pure English like `"She told her mother and her sister"` is never misclassified as Turkish.
    const ENGLISH_AMBIGUOUS_TR: &[&str] = &["her", "var", "ben", "sen", "ama", "hem", "ara", "bul"];
    let turkish_lexical_words = tokens
        .iter()
        .filter(|word| {
            let ascii = fold_turkish_ascii(word);
            if ENGLISH_AMBIGUOUS_TR.contains(&ascii.as_str()) {
                return false;
            }
            let accusative_stem = ["yi", "yu", "ya", "ye"]
                .iter()
                .find_map(|suffix| ascii.strip_suffix(suffix));
            TR_WORDS.contains(&word.as_str())
                || TR_ASCII_WORDS.contains(&ascii.as_str())
                || accusative_stem
                    .is_some_and(|stem| TR_WORDS.contains(&stem) || TR_ASCII_WORDS.contains(&stem))
        })
        .count();
    let morphology_signals = tokens
        .iter()
        .filter(|word| {
            let ascii = fold_turkish_ascii(word);
            // Skip English `-ince` words (`since`, `prince`, `convince`, `province`).
            if ascii.ends_with("ince") && !word.chars().any(|c| matches!(c, 'ı' | 'İ' | 'ğ' | 'ş' | 'ç' | 'ö' | 'ü')) {
                return false;
            }
            word.chars().count() >= 5
                && TR_SUFFIXES.iter().any(|suffix| {
                    word.ends_with(suffix) || ascii.ends_with(suffix)
                })
        })
        .count();
    let exclusive_diacritics = text
        .chars()
        .filter(|c| matches!(c, 'ğ' | 'Ğ' | 'ş' | 'Ş'))
        .count();
    let shared_diacritics = text
        .chars()
        .filter(|c| matches!(c, 'ç' | 'Ç' | 'ö' | 'Ö' | 'ü' | 'Ü'))
        .count();

    let min_exclusive = if tokens.len() <= 2
        && turkish_lexical_words == 0
        && morphology_signals == 0
    {
        2
    } else {
        1
    };

    if exclusive_diacritics >= min_exclusive {
        return true;
    }
    // Single unambiguous Turkish UI word (`"Masaüstü"`, `"Türkçe"`, `"Sıfırla"`, `"Ayarlar"`),
    // or 2-word Turkish auxiliary verb phrase (`"Dikkat et"`, `"Devam et"`, `"Kabul et"`,
    // `"Kontrol et"`) where `et`/`ol`/`yap` collides with French `"et"` but English score is 0.
    if tokens.len() == 1
        && (shared_diacritics >= 1 && target_score >= 2.5
            || (turkish_lexical_words >= 1 && best_other_score <= 0.01 && target_score >= 2.0))
    {
        return true;
    }
    if tokens.len() == 2
        && turkish_lexical_words >= 1
        && en_score <= 0.01
        && matches!(
            tokens[1].as_str(),
            "et" | "ol" | "yap" | "ver" | "al" | "kal" | "edin" | "ediniz"
        )
    {
        return true;
    }
    let tr_dominates = best_other_score <= 0.01 || target_score > best_other_score * 1.25;
    tr_dominates
        && (turkish_lexical_words >= 2
            || morphology_signals >= 2
            || (shared_diacritics >= 2 && target_score >= 3.0))
}

/// Identifies the most likely language code among the 19 supported languages for `text`,
/// returning `None` when the text is too short or ambiguous.
pub fn detect_language(text: &str) -> Option<&'static str> {
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return None;
    }

    let mut counts = [0usize; 9];
    let mut total_alpha = 0usize;
    let mut uk_chars = 0usize;
    let mut ru_chars = 0usize;

    for ch in trimmed.chars() {
        if !ch.is_alphabetic() {
            continue;
        }
        total_alpha += 1;
        if let Some(sc) = char_script(ch) {
            counts[script_idx(sc)] += 1;
            if sc == ScriptFamily::Cyrillic {
                if matches!(ch, 'і' | 'І' | 'ї' | 'Ї' | 'є' | 'Є' | 'ґ' | 'Ґ') {
                    uk_chars += 1;
                } else if matches!(ch, 'ы' | 'Ы' | 'э' | 'Э' | 'ъ' | 'Ъ' | 'ё' | 'Ё') {
                    ru_chars += 1;
                }
            }
        }
    }
    if total_alpha == 0 {
        return None;
    }

    let ja = counts[script_idx(ScriptFamily::Japanese)];
    let zh = counts[script_idx(ScriptFamily::Chinese)];
    let ko = counts[script_idx(ScriptFamily::Korean)];
    let ar = counts[script_idx(ScriptFamily::Arabic)];
    let el = counts[script_idx(ScriptFamily::Greek)];
    let hi = counts[script_idx(ScriptFamily::Devanagari)];
    let cyr = counts[script_idx(ScriptFamily::Cyrillic)];

    if ja > 0 && (ja + zh) * 2 >= total_alpha {
        return Some("ja");
    }
    if zh * 3 >= total_alpha * 2 {
        return Some("zh-cn");
    }
    if ko * 3 >= total_alpha * 2 {
        return Some("ko");
    }
    if ar * 3 >= total_alpha * 2 {
        return Some("ar");
    }
    if el * 3 >= total_alpha * 2 {
        return Some("el");
    }
    if hi * 3 >= total_alpha * 2 {
        return Some("hi");
    }
    if cyr * 3 >= total_alpha * 2 {
        if uk_chars > ru_chars {
            return Some("uk");
        }
        return Some("ru");
    }

    let (scores, word_count, _, _) = score_latin_languages(trimmed);
    let mut best_idx = 0usize;
    let mut best = 0.0f32;
    let mut second = 0.0f32;
    for (i, &s) in scores.iter().enumerate() {
        if s > best {
            second = best;
            best = s;
            best_idx = i;
        } else if s > second {
            second = s;
        }
    }
    let min_score = if word_count <= 3 { 2.0 } else { 3.5 };
    if best >= min_score && best > second * 1.25 {
        Some(LATIN_LANGS[best_idx])
    } else {
        None
    }
}

fn matches_non_latin_target(text: &str, target: &str, target_script: ScriptFamily) -> bool {
    let mut total_alpha = 0usize;
    let mut target_hits = 0usize;
    let mut ja_kana = 0usize;
    let mut zh_han = 0usize;
    let mut uk_chars = 0usize;
    let mut ru_chars = 0usize;

    for ch in text.chars() {
        if !ch.is_alphabetic() {
            continue;
        }
        total_alpha += 1;
        if let Some(sc) = char_script(ch) {
            if sc == target_script {
                target_hits += 1;
            }
            if sc == ScriptFamily::Japanese {
                ja_kana += 1;
            } else if sc == ScriptFamily::Chinese {
                zh_han += 1;
            } else if sc == ScriptFamily::Cyrillic {
                if matches!(ch, 'і' | 'І' | 'ї' | 'Ї' | 'є' | 'Є' | 'ґ' | 'Ґ') {
                    uk_chars += 1;
                } else if matches!(ch, 'ы' | 'Ы' | 'э' | 'Э' | 'ъ' | 'Ъ' | 'ё' | 'Ё') {
                    ru_chars += 1;
                }
            }
        }
    }
    if total_alpha == 0 {
        return false;
    }

    match target {
        "ja" => ja_kana > 0 && (ja_kana + zh_han) * 4 >= total_alpha * 3,
        "zh-cn" | "zh-tw" => ja_kana == 0 && zh_han * 4 >= total_alpha * 3,
        "uk" => {
            target_hits * 4 >= total_alpha * 3
                && (uk_chars > 0 || (ru_chars == 0 && has_word_hit(text, UK_STOPWORDS)))
        }
        "ru" => {
            target_hits * 4 >= total_alpha * 3
                && uk_chars == 0
                && (ru_chars > 0 || !has_word_hit(text, UK_STOPWORDS))
        }
        _ => target_hits * 4 >= total_alpha * 3,
    }
}

fn has_word_hit(text: &str, list: &[&str]) -> bool {
    text.split(|c: char| !c.is_alphabetic()).any(|w| {
        if w.is_empty() {
            return false;
        }
        let low = w.to_lowercase();
        list.contains(&low.as_str())
    })
}

fn score_latin_languages(text: &str) -> ([f32; 10], usize, usize, usize) {
    // Index order matches `LATIN_LANGS`:
    // 0:en, 1:tr, 2:de, 3:fr, 4:es, 5:it, 6:pt, 7:nl, 8:pl, 9:sv
    let mut scores = [0.0f32; 10];
    let mut total_letters = 0usize;
    let mut tr_idot_count = 0usize;
    let mut tr_unambig_count = 0usize;

    // Character-level diacritic signals (language-specific orthography).
    for ch in text.chars() {
        if ch.is_alphabetic() {
            total_letters += 1;
        }
        match ch {
            // Turkish-exclusive (`ğ`, `ş`) vs shared (`ç`, `ö`, `ü`) vs OCR-confusable (`ı`, `İ`)
            'ğ' | 'Ğ' | 'ş' | 'Ş' => {
                scores[1] += 2.6;
                tr_unambig_count += 1;
            }
            'ç' | 'Ç' => {
                scores[1] += 1.6;
                scores[3] += 1.2;
                scores[6] += 1.2;
                tr_unambig_count += 1;
            }
            'ö' | 'Ö' => {
                scores[1] += 1.4;
                scores[2] += 1.2;
                scores[9] += 1.2;
                tr_unambig_count += 1;
            }
            'ü' | 'Ü' => {
                scores[1] += 1.4;
                scores[2] += 1.2;
                tr_unambig_count += 1;
            }
            'ı' | 'İ' => {
                // Weak per-char bonus so 1-2 `OCR: tr` glitches on English sentences cannot win.
                tr_idot_count += 1;
            }
            // German
            'ß' => scores[2] += 4.5,
            'ä' | 'Ä' => {
                scores[2] += 1.6;
                scores[9] += 1.6;
            }
            // French
            'œ' | 'Œ' => scores[3] += 4.5,
            'ê' | 'Ê' | 'î' | 'Î' | 'ô' | 'Ô' | 'û' | 'Û' => {
                scores[3] += 1.4;
                scores[6] += 0.8;
            }
            'é' | 'É' => {
                scores[3] += 1.1;
                scores[4] += 0.9;
                scores[5] += 0.7;
                scores[6] += 0.9;
            }
            'è' | 'È' => {
                scores[3] += 1.3;
                scores[5] += 1.3;
            }
            'à' | 'À' | 'ù' | 'Ù' => {
                scores[3] += 1.2;
                scores[5] += 1.2;
            }
            'ì' | 'Ì' | 'ò' | 'Ò' => scores[5] += 1.8,
            // Spanish
            'ñ' | 'Ñ' | '¿' | '¡' => scores[4] += 4.5,
            'á' | 'Á' | 'í' | 'Í' | 'ú' | 'Ú' => {
                scores[4] += 0.9;
                scores[6] += 0.9;
            }
            // Portuguese
            'ã' | 'Ã' | 'õ' | 'Õ' => scores[6] += 4.5,
            // Polish
            'ą' | 'Ą' | 'ć' | 'Ć' | 'ę' | 'Ę' | 'ł' | 'Ł' | 'ń' | 'Ń' | 'ś' | 'Ś' | 'ź' | 'Ź'
            | 'ż' | 'Ż' => scores[8] += 3.6,
            'ó' | 'Ó' => {
                scores[8] += 1.1;
                scores[4] += 0.8;
                scores[6] += 0.8;
            }
            // Swedish
            'å' | 'Å' => scores[9] += 4.5,
            _ => {}
        }
    }

    // Only credit `ı`/`İ` heavily when accompanied by real Turkish letters or multiple occurrences
    // (`>= 2` and >= 7% density) so a single `OCR: tr` glitch on short English comic words (`FİGHT!`)
    // never masquerades as Turkish.
    if tr_idot_count > 0 && total_letters > 0 {
        let dense = tr_idot_count >= 2 && tr_idot_count * 100 >= total_letters * 7;
        if tr_unambig_count > 0 || dense {
            scores[1] += (tr_idot_count as f32) * 1.4;
        } else {
            scores[1] += (tr_idot_count as f32) * 0.25;
        }
    }

    // French elision prefixes (`l'`, `d'`, `qu'`, `c'`, `n'`, `j'`, `s'`) and Italian (`l'`, `dell'`, `un'`).
    let lower_full = lowercase_turkish_aware(text);
    for pat in [" l'", " d'", " qu'", " c'", " n'", " j'"] {
        if lower_full.contains(pat) {
            scores[3] += 1.8;
        }
    }
    if lower_full.contains(" dell'") || lower_full.contains(" un'") {
        scores[5] += 1.6;
    }

    // Word-level stopword + morphological suffix scoring.
    let mut word_count = 0usize;
    for raw in text.split(|c: char| !c.is_alphabetic()) {
        if raw.len() < 2 {
            continue;
        }
        word_count += 1;
        let w = lowercase_turkish_aware(raw);
        let ws = w.as_str();
        let w_ascii = fold_turkish_ascii(ws);
        let wa = w_ascii.as_str();

        if EN_WORDS.contains(&ws) {
            scores[0] += 2.2;
        }
        if TR_WORDS.contains(&ws) || TR_ASCII_WORDS.contains(&wa) {
            // Avoid letting English-ambiguous ASCII words (`her`, `var`, `ben`) outscore English
            // in English prose like `"The prince tried to convince her"`.
            let tr_weight = if matches!(wa, "her" | "var" | "ben") {
                1.0
            } else {
                2.5
            };
            scores[1] += tr_weight;
        }
        if DE_WORDS.contains(&ws) {
            scores[2] += 2.3;
        }
        if FR_WORDS.contains(&ws) {
            scores[3] += 2.3;
        }
        if ES_WORDS.contains(&ws) {
            scores[4] += 2.3;
        }
        if IT_WORDS.contains(&ws) {
            scores[5] += 2.3;
        }
        if PT_WORDS.contains(&ws) {
            scores[6] += 2.3;
        }
        if NL_WORDS.contains(&ws) {
            scores[7] += 2.3;
        }
        if PL_WORDS.contains(&ws) {
            scores[8] += 2.3;
        }
        if SV_WORDS.contains(&ws) {
            scores[9] += 2.3;
        }

        // High-precision morphological suffixes (require length >= 5 to avoid short-word noise).
        if raw.chars().count() >= 5 {
            let is_english_ince_false_friend = matches!(
                wa,
                "since" | "prince" | "convince" | "province" | "evince" | "mince" | "wince" | "quince"
            );
            if !is_english_ince_false_friend
                && TR_SUFFIXES
                    .iter()
                    .any(|suf| ws.ends_with(suf) || wa.ends_with(suf))
            {
                scores[1] += 1.7;
            }
            if DE_SUFFIXES.iter().any(|suf| ws.ends_with(suf)) {
                scores[2] += 1.4;
            }
            if ES_SUFFIXES.iter().any(|suf| ws.ends_with(suf)) {
                scores[4] += 1.3;
            }
            if IT_SUFFIXES.iter().any(|suf| ws.ends_with(suf)) {
                scores[5] += 1.3;
            }
            if PT_SUFFIXES.iter().any(|suf| ws.ends_with(suf)) {
                scores[6] += 1.5;
            }
            if NL_SUFFIXES.iter().any(|suf| ws.ends_with(suf)) || ws.contains("ij") {
                scores[7] += 1.3;
            }
            if PL_DIGRAPHS.iter().any(|dg| ws.contains(dg)) {
                scores[8] += 1.2;
            }
            if SV_SUFFIXES.iter().any(|suf| ws.ends_with(suf)) {
                scores[9] += 1.3;
            }
        }
    }

    (scores, word_count, total_letters, tr_unambig_count)
}

fn lowercase_turkish_aware(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            'İ' => out.push('i'),
            'I' => out.push('i'),
            other => {
                for lc in other.to_lowercase() {
                    out.push(lc);
                }
            }
        }
    }
    out
}

fn fold_turkish_ascii(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            'ğ' => out.push('g'),
            'ş' => out.push('s'),
            'ı' => out.push('i'),
            'ö' => out.push('o'),
            'ü' => out.push('u'),
            'ç' => out.push('c'),
            other => out.push(other),
        }
    }
    out
}

fn normalize_lang_code(code: &str) -> &'static str {
    match code.to_ascii_lowercase().as_str() {
        "auto" => "auto",
        "en" | "en-us" | "en-gb" => "en",
        "tr" | "tr-tr" => "tr",
        "de" | "de-de" => "de",
        "fr" | "fr-fr" => "fr",
        "es" | "es-es" => "es",
        "it" | "it-it" => "it",
        "pt" | "pt-br" | "pt-pt" => "pt",
        "nl" | "nl-nl" => "nl",
        "pl" | "pl-pl" => "pl",
        "sv" | "sv-se" => "sv",
        "ru" | "ru-ru" => "ru",
        "uk" | "uk-ua" => "uk",
        "ja" | "ja-jp" => "ja",
        "zh-cn" | "zh-hans" | "zh-hans-cn" => "zh-cn",
        "zh-tw" | "zh-hant" | "zh-hant-tw" => "zh-tw",
        "ko" | "ko-kr" => "ko",
        "ar" | "ar-sa" => "ar",
        "el" | "el-gr" => "el",
        "hi" | "hi-in" => "hi",
        _ => "other",
    }
}

#[inline]
fn script_idx(sc: ScriptFamily) -> usize {
    match sc {
        ScriptFamily::Auto => 0,
        ScriptFamily::Latin => 1,
        ScriptFamily::Cyrillic => 2,
        ScriptFamily::Japanese => 3,
        ScriptFamily::Chinese => 4,
        ScriptFamily::Korean => 5,
        ScriptFamily::Arabic => 6,
        ScriptFamily::Greek => 7,
        ScriptFamily::Devanagari => 8,
    }
}

const EN_WORDS: &[&str] = &[
    "the", "and", "that", "have", "for", "not", "with", "you", "this", "but", "his", "from",
    "they", "say", "her", "she", "will", "one", "all", "would", "there", "their", "what", "out",
    "about", "who", "get", "which", "when", "make", "can", "like", "time", "just", "him", "know",
    "take", "into", "your", "some", "could", "them", "see", "other", "than", "then", "now", "only",
    "come", "its", "over", "also", "back", "after", "use", "how", "our", "work", "first", "well",
    "way", "even", "new", "want", "because", "any", "these", "give", "most", "are", "was", "were",
    "been", "being", "does", "did", "has", "had", "should", "must", "where", "while", "before",
    "through", "between", "without", "settings", "download", "search", "continue", "reading",
    "document", "language", "version", "open", "close", "save", "cancel", "submit", "next",
    "previous", "account", "sign", "login", "home", "help", "support", "privacy", "terms",
];

const TR_WORDS: &[&str] = &[
    "bir",
    "ve",
    "bu",
    "için",
    "ile",
    "olarak",
    "daha",
    "çok",
    "olan",
    "gibi",
    "kadar",
    "sonra",
    "önce",
    "ama",
    "fakat",
    "ancak",
    "veya",
    "ya",
    "hem",
    "ise",
    "tüm",
    "her",
    "bütün",
    "diğer",
    "şimdi",
    "burada",
    "nasıl",
    "neden",
    "nedir",
    "değil",
    "var",
    "yok",
    "oldu",
    "olur",
    "olacak",
    "etmek",
    "yapmak",
    "göre",
    "üzerinde",
    "arasında",
    "tarafından",
    "hakkında",
    "karşı",
    "doğru",
    "büyük",
    "küçük",
    "yeni",
    "eski",
    "iyi",
    "kötü",
    "ben",
    "sen",
    "biz",
    "siz",
    "onlar",
    "kendi",
    "ayrıca",
    "sadece",
    "yalnızca",
    "çünkü",
    "eğer",
    "zaman",
    "gün",
    "yıl",
    "saat",
    "dakika",
    "saniye",
    "lütfen",
    "teşekkürler",
    "merhaba",
    "hoş",
    "geldiniz",
    "tamam",
    "iptal",
    "kapat",
    "aç",
    "kaydet",
    "sil",
    "düzenle",
    "ekle",
    "kaldır",
    "devam",
    "dikkat",
    "geri",
    "ileri",
    "önceki",
    "sonraki",
    "ara",
    "arama",
    "bul",
    "seç",
    "tümü",
    "ayarlar",
    "hesap",
    "profil",
    "çıkış",
    "giriş",
    "kayıt",
    "şifre",
    "parola",
    "bildirim",
    "bildirimler",
    "yorum",
    "yorumlar",
    "beğen",
    "paylaş",
    "abone",
    "izle",
    "indir",
    "yükle",
    "gönder",
    "göster",
    "gizle",
    "bölüm",
    "sayfa",
    "başlık",
    "içerik",
    "detay",
    "detaylar",
    "özet",
    "kaynak",
    "hedef",
    "çeviri",
    "dil",
    "diller",
    "masaüstü",
    "bilgisayar",
    "dosya",
    "dosyalar",
    "dosyaları",
    "ekran",
    "pencere",
    "sistem",
    "uygulama",
    "proje",
    "projeler",
    "klasör",
    "inceleme",
    "analiz",
    "strateji",
    "yıldız",
    "artırma",
    "dönüşüm",
    "dönüşümü",
    "kaydırma",
    "hizalama",
    "çevir",
    "çevirme",
    "çeviriyor",
    "türkçe",
    "türkçeyi",
    "ingilizce",
    "yazı",
    "yazılar",
    "yazıları",
    "satır",
    "kutu",
    "derle",
    "çalıştır",
    "çalıştı",
    "çalışıyor",
    "temiz",
    "şekilde",
    "doğrulama",
    "geçti",
    "tamamlandı",
    "hazır",
    "hata",
    "çözüm",
    "sorun",
    "tarih",
    "tarihini",
    "anahtar",
    "gerçek",
    "zamanlı",
    "ikili",
    "ikilisi",
    "ikilileri",
    "doğrudan",
    "kurulu",
    "sürüm",
    "aşağı",
    "aşağıya",
    "yukarı",
    "sabit",
    "bazı",
    "yine",
    "tekrar",
    "araştır",
    "çöz",
    "oturmuyor",
    "beğendim",
    "haberin",
    "olsun",
    "istersen",
    "şimdi",
    "şu",
    "anda",
    "önce",
    "sonra",
    "hiç",
    "bazen",
];

const TR_ASCII_WORDS: &[&str] = &[
    "anasayfa",
    "kurumsal",
    "mevzuat",
    "kamuoyu",
    "duyurusu",
    "duyuru",
    "bildirimi",
    "ihlali",
    "sorumlusu",
    "ayarlar",
    "hesabim",
    "giris",
    "kayit",
    "iletisim",
    "hakkinda",
    "kvkk",
    "gizlilik",
    "politikasi",
    "kullanici",
    "sozlesmesi",
    "haberler",
    "yayinlar",
    "basvuru",
    "sorgulama",
    "destek",
    "yardim",
    "arama",
    "sonuclar",
    "detay",
    "devami",
    "sayfa",
    "turkiye",
    "cumhuriyeti",
    "bakanligi",
    "kurumu",
    "kurulu",
    "yorum",
    "begen",
    "paylas",
    "abone",
    "izle",
    "indir",
    "yukle",
    "gonder",
    "goster",
    "gizle",
    "bolum",
    "onceki",
    "sonraki",
    "tamam",
    "iptal",
    "kapat",
    "kaydet",
    "duzenle",
    "kaldir",
    "devam",
    "sifre",
    "bildirimler",
    "icerik",
    "baslik",
    "ceviri",
    "cikis",
    "degil",
    "icin",
    "olarak",
    "daha",
    "kadar",
    "sonra",
    "once",
    "ancak",
    "veya",
    "butun",
    "diger",
    "simdi",
    "burada",
    "nasil",
    "neden",
    "nedir",
    "uzerinde",
    "arasinda",
    "tarafindan",
    "karsi",
    "dogru",
    "buyuk",
    "kucuk",
    "ayrica",
    "sadece",
    "cunku",
    "eger",
    "dakika",
    "saniye",
    "lutfen",
    "merhaba",
    "geldiniz",
    "masaustu",
    "bilgisayar",
    "dosya",
    "dosyalar",
    "dosyalari",
    "ekran",
    "pencere",
    "sistem",
    "uygulama",
    "proje",
    "projeler",
    "klasor",
    "inceleme",
    "analiz",
    "strateji",
    "yildiz",
    "artirma",
    "donusum",
    "donusumu",
    "kaydirma",
    "kaydir",
    "hizalama",
    "cevir",
    "cevirme",
    "ceviriyor",
    "turkce",
    "turkceyi",
    "turkceye",
    "ingilizce",
    "yazi",
    "yazilar",
    "yazilari",
    "satir",
    "kutu",
    "derle",
    "derlendi",
    "calistir",
    "calisti",
    "calisiyor",
    "calistirdigin",
    "temiz",
    "sekilde",
    "dogrulama",
    "gecti",
    "tamamlandi",
    "hazir",
    "hata",
    "cozum",
    "sorun",
    "tarih",
    "tarihini",
    "anahtar",
    "gercek",
    "zamanli",
    "ikili",
    "ikilisi",
    "ikilileri",
    "dogrudan",
    "surum",
    "asagi",
    "asagiya",
    "yukari",
    "sabit",
    "bazi",
    "yine",
    "tekrar",
    "arastir",
    "coz",
    "oturmuyor",
    "begendim",
    "haberin",
    "olsun",
    "istersen",
    "anda",
    "birde",
    "degistirildi",
    "saniyede",
    "paylasacagim",
    "edebilirsin",
    "silinip",
    "gelmesi",
    "yakalama",
    "kotucul",
    "saldiri",
    "satilmis",
    "rehber",
    "oyunu",
    "acik",
    "kapali",
    "yeniden",
    "uzerine",
    "calistirip",
    "basarili",
    "uyari",
    "bilgi",
];

const TR_SUFFIXES: &[&str] = &[
    "ları",
    "leri",
    "lari",
    "ması",
    "mesi",
    "masi",
    "iyor",
    "ıyor",
    "uyor",
    "üyor",
    "dir",
    "dır",
    "tır",
    "tir",
    "dür",
    "tür",
    "lık",
    "lik",
    "luk",
    "lük",
    "sız",
    "siz",
    "suz",
    "süz",
    "nın",
    "nin",
    "nun",
    "nün",
    "dığı",
    "diği",
    "duğu",
    "düğü",
    "tığı",
    "tiği",
    "tuğu",
    "tüğü",
    "digi",
    "tigi",
    "dugu",
    "tugu",
    "mış",
    "miş",
    "muş",
    "müş",
    "arak",
    "erek",
    "acak",
    "ecek",
    "ında",
    "inde",
    "inda",
    "ından",
    "inden",
    "indan",
    "ımız",
    "imiz",
    "umuz",
    "ümüz",
    "ınız",
    "iniz",
    "unuz",
    "ünüz",
    "larım",
    "lerim",
    "larim",
    "ların",
    "lerin",
    "larin",
    "yordu",
    "cılık",
    "cilik",
    "landı",
    "lendi",
    "landi",
    "miyor",
    "mıyor",
    "muyor",
    "müyor",
    "ebilir",
    "abilir",
    "meden",
    "madan",
    "ınca",
    "ince",
    "unca",
    "ünce",
    "inca",
    "dığım",
    "diğim",
    "duğum",
    "düğüm",
    "digim",
    "dugum",
    "tığım",
    "tiğim",
    "tuğum",
    "tüğüm",
    "tigim",
    "tugum",
    "sini",
    "sını",
    "sına",
    "sinin",
    "sının",
    "lığı",
    "liği",
    "luğu",
    "lüğü",
    "ligi",
    "lugu",
    "lığını",
    "liğini",
    "ligini",
    "yüzü",
    "yuzu",
    "diler",
    "tiler",
];

const DE_WORDS: &[&str] = &[
    "der",
    "die",
    "das",
    "und",
    "ist",
    "nicht",
    "mit",
    "für",
    "auf",
    "ein",
    "eine",
    "von",
    "den",
    "des",
    "dem",
    "sich",
    "werden",
    "auch",
    "als",
    "nach",
    "bei",
    "oder",
    "wir",
    "sie",
    "ich",
    "aber",
    "aus",
    "noch",
    "wie",
    "über",
    "mehr",
    "wenn",
    "kann",
    "sind",
    "war",
    "hat",
    "haben",
    "einstellungen",
    "öffnen",
    "schließen",
    "speichern",
    "abbrechen",
    "weiter",
    "zurück",
    "suche",
    "suchen",
    "hilfe",
    "konto",
    "anmelden",
    "abmelden",
    "datenschutz",
    "anzeigeoptionen",
];

const DE_SUFFIXES: &[&str] = &["ung", "keit", "heit", "schaft", "lich", "isch"];

const FR_WORDS: &[&str] = &[
    "le",
    "la",
    "les",
    "de",
    "des",
    "du",
    "un",
    "une",
    "et",
    "est",
    "dans",
    "pour",
    "pas",
    "que",
    "qui",
    "sur",
    "avec",
    "plus",
    "vous",
    "nous",
    "sont",
    "mais",
    "cette",
    "tout",
    "tous",
    "comme",
    "être",
    "avoir",
    "fait",
    "faire",
    "aussi",
    "sans",
    "très",
    "bien",
    "où",
    "donc",
    "peut",
    "paramètres",
    "ouvrir",
    "fermer",
    "enregistrer",
    "annuler",
    "suivant",
    "précédent",
    "rechercher",
    "accueil",
    "aide",
    "compte",
    "connexion",
    "confidentialité",
];

const ES_WORDS: &[&str] = &[
    "el",
    "la",
    "los",
    "las",
    "de",
    "del",
    "en",
    "que",
    "es",
    "por",
    "para",
    "con",
    "una",
    "uno",
    "como",
    "más",
    "pero",
    "sus",
    "sobre",
    "este",
    "esta",
    "entre",
    "cuando",
    "todo",
    "todos",
    "también",
    "son",
    "fue",
    "ser",
    "tiene",
    "puede",
    "hacer",
    "donde",
    "desde",
    "muy",
    "sin",
    "configuración",
    "abrir",
    "cerrar",
    "guardar",
    "cancelar",
    "siguiente",
    "anterior",
    "buscar",
    "inicio",
    "ayuda",
    "cuenta",
    "iniciar",
    "sesión",
    "privacidad",
];

const ES_SUFFIXES: &[&str] = &["ción", "sión", "mente", "dad"];

const IT_WORDS: &[&str] = &[
    "il",
    "lo",
    "la",
    "gli",
    "le",
    "di",
    "del",
    "della",
    "dei",
    "che",
    "non",
    "per",
    "con",
    "una",
    "sono",
    "come",
    "più",
    "anche",
    "questo",
    "questa",
    "tutto",
    "tutti",
    "alla",
    "dalla",
    "nella",
    "essere",
    "avere",
    "fatto",
    "può",
    "dove",
    "senza",
    "molto",
    "solo",
    "sempre",
    "impostazioni",
    "apri",
    "chiudi",
    "salva",
    "annulla",
    "avanti",
    "indietro",
    "cerca",
    "aiuto",
    "account",
];

const IT_SUFFIXES: &[&str] = &["zione", "mento", "ità"];

const PT_WORDS: &[&str] = &[
    "os",
    "as",
    "de",
    "do",
    "da",
    "dos",
    "das",
    "em",
    "no",
    "na",
    "que",
    "não",
    "para",
    "com",
    "uma",
    "por",
    "mais",
    "como",
    "mas",
    "foi",
    "são",
    "seu",
    "sua",
    "sobre",
    "entre",
    "quando",
    "muito",
    "também",
    "pode",
    "fazer",
    "tudo",
    "todos",
    "ainda",
    "sem",
    "configurações",
    "abrir",
    "fechar",
    "salvar",
    "cancelar",
    "próximo",
    "anterior",
    "pesquisar",
    "início",
    "ajuda",
    "conta",
];

const PT_SUFFIXES: &[&str] = &["ção", "ções", "mente", "dade"];

const NL_WORDS: &[&str] = &[
    "de",
    "het",
    "een",
    "van",
    "en",
    "in",
    "is",
    "op",
    "te",
    "dat",
    "die",
    "voor",
    "met",
    "niet",
    "aan",
    "zijn",
    "ook",
    "als",
    "maar",
    "om",
    "naar",
    "dan",
    "nog",
    "wel",
    "kan",
    "wordt",
    "door",
    "over",
    "uit",
    "bij",
    "instellingen",
    "openen",
    "sluiten",
    "opslaan",
    "annuleren",
    "volgende",
    "vorige",
    "zoeken",
    "hulp",
    "account",
];

const NL_SUFFIXES: &[&str] = &["heid", "lijk", "baar"];

const PL_WORDS: &[&str] = &[
    "na",
    "do",
    "nie",
    "się",
    "że",
    "to",
    "jest",
    "za",
    "po",
    "od",
    "przez",
    "jako",
    "dla",
    "ale",
    "czy",
    "już",
    "tylko",
    "może",
    "bardzo",
    "wszystko",
    "gdzie",
    "kiedy",
    "tego",
    "tym",
    "oraz",
    "ustawienia",
    "otwórz",
    "zamknij",
    "zapisz",
    "anuluj",
    "dalej",
    "wstecz",
    "szukaj",
    "pomoc",
];

const PL_DIGRAPHS: &[&str] = &["cz", "sz", "rz", "dz"];

const SV_WORDS: &[&str] = &[
    "och",
    "att",
    "det",
    "som",
    "en",
    "på",
    "är",
    "av",
    "för",
    "med",
    "till",
    "den",
    "har",
    "inte",
    "om",
    "ett",
    "men",
    "var",
    "jag",
    "från",
    "kan",
    "alla",
    "eller",
    "här",
    "när",
    "också",
    "inställningar",
    "öppna",
    "stäng",
    "spara",
    "avbryt",
    "nästa",
    "föregående",
    "sök",
    "hjälp",
];

const SV_SUFFIXES: &[&str] = &["het", "ning", "skap"];

const UK_STOPWORDS: &[&str] = &[
    "що",
    "це",
    "для",
    "про",
    "але",
    "або",
    "також",
    "налаштування",
    "відкрити",
    "закрити",
    "зберегти",
    "пошук",
    "допомога",
    "україна",
];

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prevents_turkish_to_turkish_on_both_diacritic_and_ascii_turkish() {
        assert!(is_already_target_language(
            "Daha fazla göster",
            "auto",
            "tr"
        ));
        assert!(is_already_target_language(
            "Bu video 5 dakika önce yayınlandı",
            "auto",
            "tr"
        ));
        assert!(is_already_target_language(
            "Anasayfa Kurumsal Mevzuat",
            "auto",
            "tr"
        ));
        assert!(is_already_target_language(
            "Yorum yaz veya abone ol",
            "auto",
            "tr"
        ));
        assert!(is_already_target_language(
            "Ayarlar ve Görünüm Değiştir",
            "auto",
            "tr"
        ));
        assert!(is_already_target_language(
            "Kullanicilarin bildirimleri",
            "auto",
            "tr"
        ));
        assert!(is_already_target_language("Bölüm 1", "auto", "tr"));
        assert!(is_already_target_language("Tamam", "auto", "tr"));
        assert!(is_already_target_language("İptal", "auto", "tr"));
        // Explicit `en -> tr` must still block Turkish UI labels, chat, and mixed Turkish+tech titles.
        assert!(is_already_target_language("Masaüstü", "en", "tr"));
        assert!(is_already_target_language("dosyayı derle", "en", "tr"));
        assert!(is_already_target_language(
            "Bilgisayar Tarihini Güncelle",
            "en",
            "tr"
        ));
        assert!(is_already_target_language(
            "GitHub Proje İnceleme Rehberi",
            "en",
            "tr"
        ));
        assert!(is_already_target_language(
            "Markdown Dosyaları İnceleme",
            "en",
            "tr"
        ));
        assert!(is_already_target_language(
            "türkceyi türkceye ceviriyor",
            "en",
            "tr"
        ));
        assert!(is_already_target_language(
            "Ön yüz 1.39 saniyede derlendi; şimdi ikililer derleniyor.",
            "en",
            "tr"
        ));
        // Short English manga words with single `OCR: tr` `İ` glitch MUST still translate!
        assert!(!is_already_target_language("FİGHT!", "en", "tr"));
        assert!(!is_already_target_language(
            "YOUNG MASTER YUN, WE FOUND IT FIRST, AND NONE OF US SAW YOU FİGHT IT.",
            "en",
            "tr"
        ));
    }

    #[test]
    fn translates_english_even_with_turkish_ocr_glitches() {
        assert!(!is_already_target_language(
            "What are you doıng? İt is almost midnight and we must leave now!",
            "auto",
            "tr"
        ));
        assert!(!is_already_target_language(
            "Settings and Display Options",
            "auto",
            "tr"
        ));
        assert!(!is_already_target_language(
            "Scroll down to continue reading this document in your target language.",
            "auto",
            "tr"
        ));
        assert!(!is_already_target_language("Open File", "auto", "tr"));
        assert!(!is_already_target_language(
            "The characteristics of Miss Austen's humour are so subtle and delicate that they are, perhaps, at all times easier to apprehend than to express, and at any particular time likely to be differently apprehended by different persons.",
            "auto",
            "tr"
        ));
    }

    #[test]
    fn explicit_english_prose_with_inline_identifiers_is_not_guarded_as_turkish() {
        for text in [
            "The ZipFileEntry::with_reader helper checks enforce_header_consistency(true) before returning a valid entry.",
            "GitHub accepted the patch, but the exact-length read still needs a regression test.",
            "Unsupported values should remain unchanged until the parser validates the record.",
        ] {
            assert!(
                !is_already_target_language(text, "en", "tr"),
                "English source must be translated: {text}"
            );
            assert!(
                !is_already_target_language(text, "auto", "tr"),
                "auto-source English must be translated: {text}"
            );
        }
        assert!(is_already_target_language("Masaüstü", "en", "tr"));
        assert!(is_already_target_language("dosyayı derle", "en", "tr"));
    }

    #[test]
    fn universally_prevents_same_language_across_all_major_languages() {
        // English -> English blocked, but English -> Turkish allowed
        assert!(is_already_target_language(
            "Settings and Display Options",
            "auto",
            "en"
        ));
        assert!(is_already_target_language(
            "You can read both factual and literary texts with ease.",
            "auto",
            "en"
        ));
        // German -> German blocked, German -> English allowed
        assert!(is_already_target_language(
            "Einstellungen und Anzeigeoptionen",
            "auto",
            "de"
        ));
        assert!(!is_already_target_language(
            "Einstellungen und Anzeigeoptionen",
            "auto",
            "en"
        ));
        // French -> French blocked, French -> Turkish allowed
        assert!(is_already_target_language(
            "Ouvrir les paramètres pour enregistrer",
            "auto",
            "fr"
        ));
        assert!(!is_already_target_language(
            "Ouvrir les paramètres pour enregistrer",
            "auto",
            "tr"
        ));
        // Spanish -> Spanish blocked
        assert!(is_already_target_language(
            "Configuración para guardar este documento",
            "auto",
            "es"
        ));
        // Italian -> Italian blocked
        assert!(is_already_target_language(
            "Apri le impostazioni per questo account",
            "auto",
            "it"
        ));
        // Portuguese -> Portuguese blocked
        assert!(is_already_target_language(
            "Configurações para salvar não cancelar",
            "auto",
            "pt"
        ));
        // Dutch, Polish, Swedish blocked when already target
        assert!(is_already_target_language(
            "Instellingen openen en opslaan voor dit account",
            "auto",
            "nl"
        ));
        assert!(is_already_target_language(
            "Otwórz ustawienia i zapisz wszystko",
            "auto",
            "pl"
        ));
        assert!(is_already_target_language(
            "Öppna inställningar och spara för alla",
            "auto",
            "sv"
        ));
        // Non-Latin scripts: Russian, Ukrainian, Japanese, Chinese, Korean, Arabic, Greek, Hindi
        assert!(is_already_target_language(
            "Привет мир, как дела сегодня?",
            "auto",
            "ru"
        ));
        assert!(is_already_target_language(
            "Налаштування та допомога для України",
            "auto",
            "uk"
        ));
        assert!(!is_already_target_language(
            "Налаштування та допомога для України",
            "auto",
            "ru"
        ));
        assert!(is_already_target_language(
            "設定を開くことができます",
            "auto",
            "ja"
        ));
        assert!(!is_already_target_language(
            "設定を開くことができます",
            "auto",
            "zh-CN"
        ));
        assert!(is_already_target_language(
            "打开设置并保存当前文档",
            "auto",
            "zh-CN"
        ));
        assert!(is_already_target_language(
            "설정을 열고 문서를 저장하세요",
            "auto",
            "ko"
        ));
        assert!(is_already_target_language(
            "افتح الإعدادات لحفظ المستند",
            "auto",
            "ar"
        ));
        assert!(is_already_target_language(
            "Άνοιγμα ρυθμίσεων για αποθήκευση",
            "auto",
            "el"
        ));
        assert!(is_already_target_language(
            "सेटिंग्स खोलें और दस्तावेज़ सहेजें",
            "auto",
            "hi"
        ));
    }

    #[test]
    fn english_manga_sentences_with_her_or_since_are_not_misclassified_as_turkish() {
        assert!(!is_already_target_language(
            "Tell her I gave her the book since yesterday",
            "auto",
            "tr"
        ));
        assert!(!is_already_target_language(
            "The prince tried to convince her",
            "auto",
            "tr"
        ));
        // Real Turkish UI words and sentences remain accurately detected.
        assert!(is_already_target_language("Masaüstü", "auto", "tr"));
        assert!(is_already_target_language("Türkçe", "auto", "tr"));
        assert!(is_already_target_language("Sıfırla", "auto", "tr"));
    }
}
