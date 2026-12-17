# Velox Overlay — Hata Analizi, Local-First Mimari ve Kontrol Merkezi Rehberi

## 1. Tespit Edilen Kök Nedenler (Çeviri Yapmama & Gecikme)

### 1.1. Local-First (Önce Yerel) Çeviri Düzeltmesi (`src/config.rs`, `src/lang.rs`, `src/app.rs`, `src/controller.rs`)
- **Varsayılan Motor (`TranslatorMode::Offline`):** Uygulama artık varsayılan olarak yerel ONNX (`opus-mt-tc-big-en-tr`) modelini ilk tercih olarak kullanır.
- **`auto -> tr` Yerel Desteği (`src/lang.rs`):** `is_offline_pair_supported` fonksiyonu `auto -> tr` ve `en -> tr` çiftlerinin ikisini de destekleyecek şekilde güncellendi (daha önce `source_lang: "auto"` olduğunda yerel model reddediliyor ve `DisabledTranslator` devreye giriyordu).
- **Akıllı Fallback:** `Offline` modda yerel modelin kapsamadığı bir dil çifti (`ja -> tr` vb.) seçilirse kilitlenmek yerine otomatik olarak `UltraLiteTranslator`'a düşer.

### 1.2. `UltraLiteTranslator` (`src/translate/ultra_lite.rs`)
- **Erken Boş Dönüş Hatası (`auto -> target`):** `parse_gtx_response` içinde yanlış dil algılamasında boş string döndüren erken çıkış kaldırıldı (aynı metin elemesi `src/app.rs` içinde yapılıyor).
- **POST + Binary Split + HTTP 429 Fallback:** Toplu istekler `POST` gövdesine taşındı, `split_batch_tolerant` eklendi, ayırıcı bozulmalarında seri istek yerine **binary split** (`flush_chunk_recursive`) kullanıldı ve Google GTX `429 Rate Limited` döndüğünde otomatik `api.mymemory.translated.net` yedeğine geçildi.

### 1.3. Önizleme & Önbellek Hızlandırması (`src/controller.rs`, `src/translate/mod.rs`, `src/app.rs`)
- **Offline Önizleme Önbelleği:** `OverlayController::translate_preview` artık `preview_offline_cache` ile yerel ONNX oturumunu yeniden kullanır.
- **Aşamalı Önbellek Yayını:** `CachedTranslator::split_cached` + `finish_misses` sayesinde önbellekte hazır olan bloklar ağ/NMT cevabını beklemeden anında katmana iletilir.

### 1.4. Tarayıcı (`npm run dev`) Çalışma Desteği (`ui/src/lib/ipc.ts`, `ui/src/lib/browserFallback.ts`)
- `isTauriRuntime()` denetimi, tarayıcı durum köprüsü ve Vite dev proxy (`/__velox_translate` + `/__velox_mymemory`) ile tarayıcıda tam etkileşimli test sağlandı.

---

## 2. Kontrol Merkezi Arayüzü (`ui/src/App.tsx`)

1. **Genel Bakış (`overview`):** Başlat/Durdur, Bölge Seç, Kaynak ⇄ Hedef Dil, hızlı mod pilleri, Local-First motor seçici (`Yerel Çevrimdışı ONNX` + tek tıkla kurulum, `Hızlı Çevrimiçi`, `BYOK` model/endpoint/bağlam ayarları), 4'lü canlı telemetri kartları ve Anlık Çeviri Önizleme (`Ctrl + Enter`).
2. **Medya & OCR (`media`):** Altyazı Modu, Canlı Sesli Altyazı (WASAPI + Whisper), Manga Modu ve OCR Motoru seçimi (`Windows OCR`, `PaddleOCR PP-OCRv5`, `MangaOCR`).
3. **Diller & OCR (`languages`):** 20 desteklenen dilin arama/filtreleme listesi, Windows OCR kurulum durumu ve tek tıkla `Add-WindowsCapability` komutu kopyalama.
4. **Ayarlar (`settings`):** Monitör/DPI seçimi, katman opaklığı, min/maks yazı boyutu, otomatik başlatma, 8 global kısayol (tıkla-kaydet) ve performans/motor ayarları (`target_fps`, `settle_delay_ms`, `idle_rescan_ms`, ONNX thread, GPU Optik Akış, EcoQoS).

---

## 3. Geliştirme ve Test Komutları

### Rust Çekirdek ve Yerel ONNX Testleri
```powershell
cargo test
cargo test --test live_hardware_and_nmt live_onnx_int8_en_to_tr_benchmark -- --ignored --nocapture
```

### Tarayıcıda UI Geliştirme Sunucusu (`npm`)
```powershell
cd ui
npm run typecheck
npm run dev
```

### Masaüstü (Tauri v2) Geliştirme Modu
```powershell
cargo tauri dev
```
