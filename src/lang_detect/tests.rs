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
    assert!(is_already_target_language("projeyi derle", "en", "tr"));
    assert!(is_already_target_language(
        "Dil ve Görünüm Ayarları",
        "en",
        "tr"
    ));
    assert!(is_already_target_language(
        "Yazılım Proje İnceleme Rehberi",
        "en",
        "tr"
    ));
    assert!(is_already_target_language(
        "Markdown Dosyaları İnceleme",
        "en",
        "tr"
    ));
    assert!(is_already_target_language(
        "metni tekrar ayni dile ceviriyor",
        "en",
        "tr"
    ));
    assert!(is_already_target_language(
        "Arayüz 1.39 saniyede derlendi; şimdi paketler hazırlanıyor.",
        "en",
        "tr"
    ));
    // Short English manga words with single `OCR: tr` `İ` glitch MUST still translate!
    assert!(!is_already_target_language("FİGHT!", "en", "tr"));
    assert!(!is_already_target_language(
        "CAPTAIN, WE FOUND THIS AREA FIRST, AND NONE OF US SAW YOU FİGHT IT.",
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
        "The characteristics of this technical specification are so detailed and precise that they are, perhaps, at all times easier to verify in code than to summarize, and at any particular stage likely to be interpreted carefully by different engineers.",
        "auto",
        "tr"
    ));
}

#[test]
fn explicit_english_prose_with_inline_identifiers_is_not_guarded_as_turkish() {
    for text in [
        "The ZipFileEntry::with_reader helper checks enforce_header_consistency(true) before returning a valid entry.",
        "The reviewer accepted the patch, but the exact-length read still needs a regression test.",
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
    assert!(is_already_target_language("projeyi derle", "en", "tr"));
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
