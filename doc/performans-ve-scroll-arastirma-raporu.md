# Velox Overlay — Scroll Senkronizasyonu, NMT/OCR Gecikme ve DMA / Zero-Copy Araştırma Raporu

Hedef Donanım: **AMD Ryzen 5 3600** (6C/12T, 2×3-core Zen 2 CCX, 32 MB L3, ~35–42 GB/s DDR4) + **AMD Radeon RX 570 4GB** (Polaris / GCN 4.0, 224 GB/s VRAM, DP4a/WMMA yok), **Windows 11 1920×1080**.

---

## 1. "DMA Yoluyla Veri Aktarsak Hızlanır mı?" — Kesin Mühendislik Cevabı

**Kısa cevap: Hayır, harici/kernel DMA bu gecikmeyi çözmez — çünkü PCIe DMA zaten aktif ve toplam sürenin yalnızca `%0.5`'ini tutuyor.**

- `src/capture/dxgi.rs:632-641` (`CopySubresourceRegion` → `D3D11_USAGE_STAGING`) zaten RX 570'in donanımsal **SDMA motoru** ile PCIe 3.0 x16 üzerinden çalışır.
- Tam 1080p BGRA (`7.91 MiB`) transferi **~0.7 ms** sürer.
- Cache-miss olan çok bloklu bir ekranda (`~1000 ms`) gerçek zaman dağılımı:

| Aşama | Süre | Pay |
| :--- | :---: | :---: |
| DXGI VRAM kopyası + PCIe DMA + 3× 8.3 MB CPU kopyası | `3–7 ms` | `%0.5` |
| WinRT OCR (tam 1080p CPU) | `40–110 ms` | `%5–10` |
| **Yerel ONNX NMT (`opus-mt-tc-big-en-tr`)** | **`400–2,000+ ms`** | **`%85–94`** |
| DirectWrite Layout + DirectComposition Present/VSync | `1–17 ms` | `%1–2` |

**Veri aktarımında gerçekten kazanç sağlayan yöntem:** Harici DMA değil, **Zero-Copy GPU-to-GPU** (`IDirect3DSurface` → `SoftwareBitmap::CreateCopyFromSurfaceAsync` ile 3× 8.3 MB = `24.9 MB` gereksiz CPU kopyasını sıfırlamak) ve staging buffer'ı 3 saniyede bir serbest bırakmamak (`app.rs:635-638`).

---

## 2. Çeviri Neden Bu Kadar Yavaş (`400–2300 ms`)? — Adli Protobuf Kanıtı

1. **#1 Kök Neden — Quantize Edilmemiş `233.72 MB` FP32 `lm_head`:**
   - Diskteki `decoder_model_merged_q4.onnx` (`302.17 MB`) dosyasının **%77'si** quantize edilmemiş **FP32 `model.shared.weight_merged_0 [57060, 1024]` (`233.72 MB`)**!
   - Üstelik `If` alt-grafiği içinde her token adımında `Transpose` + ham FP32 `lm_head` MatMul çalışıyor.
   - Her üretilen **tek bir token** için CPU, DDR4 RAM'den **~282 MB** okuyor (`233.72 MB` FP32 + `48 MB` Q4 katmanlar = Ryzen 5 3600 L3 önbelleğinin **7.3 katı** → %100 L3 miss → fiziksel RAM bant genişliği tabanı `9.4–20 ms/token`).
2. **`batch_size = 1` Seri Döngü (`marian_onnx.rs:540-551`):**
   - 8–10 blok tek tek çevrildiği için 282 MB ağırlık her token adımında 8–10 kez baştan RAM'den okunuyor. `B = 4..8` gerçek batching tek başına **3×–4.5×** hız kazandırır.
3. **Zen 2 CCX Çekişmesi & 20s Idle Unload:**
   - `nmt_intra_threads = 6`, 2×3-core CCX arasında her token'da yüzlerce Infinity Fabric senkronizasyonu üretiyor; `batch=1` için `3–4` thread daha verimli.
4. **Boşa Tam-Ekran OCR (`tracker.rs:150-157, 228-231`):**
   - Ekran hiç değişmese bile her `800 ms`'de bir tam `1920×1080` OCR dönüyor; ayrıca `dirty_rects` tek bir `union` kutusunda birleştiği için yanıp sönen imleç + saat tüm ekranı `%85` dirty yapıp `ScanFull` tetikliyor.
5. **RX 570 DirectML Uyarısı:**
   - Mevcut `If` + `MatMulNBits` (Q4) dosyasında RX 570 (Polaris/GCN4, DP4a/WMMA yok) üzerinde DirectML açmak CPU-GPU ping-pong yüzünden **daha yavaş** çalışır. DirectML yalnızca split FP16 + `IOBinding` veya CNN/ViT OCR (`PaddleOCR`/`MangaOCR`) için uygundur.

### NMT & OCR Hızlandırma Hedefleri
| Aşama | Yöntem | Hedef Gecikme |
| :--- | :--- | :---: |
| **Hızlı Kazanç (Mevcut Altyapı)** | Gerçek Batched Decoding (`B=4..8`) + statik KV isimleri + statik ekranda idle OCR'ı durdur + `SoftwareBitmap::LockBuffer` / `IDirect3DSurface` + 0.7× GPU downscale | **~300–550 ms/ekran** (ve boşta `%0` CPU) |
| **Nihai Mimari (8×–20× Hız)** | `opus-mt-tc-big-en-tr` FP32-`lm_head` yerine **Firefox/Bergamot `en-tr` student (INT8 + lexical shortlist)** veya **CTranslate2 INT8 + batched + vmap shortlist** | **25–150 ms/ekran** (%100 yerel CPU) |

---

## 3. Scroll Neden Geç Kaydırıyor ve Yazının Üzerine Oturmuyor?

HLSL shader'daki işaret (`sign`) ters değil — gerçek 4 kök neden şunlar:

1. **4 px Kuantalama + Smooth-Scroll Deadzone + Step=4 Metin Aliasing (`motion_and_color.hlsl`):**
   - `1920×1080 → 480×270` (4×4) indirgeme nedeniyle her hareket `4 px` katına yuvarlanıyor; `best_sad > 0.25f` eşiği Chromium/Brave'in yumuşak kaydırma (smooth-scroll) kuyruğundaki `-3, -2, -1 px/kare` hareketlerini `0 px` yapıp her tekerlek çevirmede **10–20+ px kümülatif sapma** bırakıyor.
   - `sdy += 4` (16 px) kaba arama + 2×2 örnekleme, `14–16 px` web yazısını atlayıp ya `0`'da kalıyor ya da alt satıra (harmonic) kilitleniyor.
2. **3–4 Kare (33–67 ms) Render/VSync Gecikmesi + Her Karede 200+ DirectWrite Layout İnşası (`renderer.rs`):**
   - `BufferCount: 3`, `FLIP_SEQUENTIAL` (FIFO), `Present(1, 0)` + `Commit()` ve `app.rs:475` 15.6 ms timer `cvar.wait_for` uyumasından dolayı overlay Brave'in **2–4 kare (`~75 px`) gerisinden** geliyor.
   - Her scroll karesinde sadece `(x,y)` değişse bile 25–35 blok için **200–300+ kez** `CreateTextFormat` + `CreateTextLayout` COM çağrısı yapılıyor (`3–12 ms/kare`).
3. **Eski Kutuların Düzeltilmemesi & `scroll_epoch` Çöpe Atması (`tracker.rs`, `app.rs`):**
   - `compute_post_scroll_roi()` yalnızca alt şeridi tarayıp ortadaki kaymış kutuları `idle_rescan_ms` gelene kadar düzeltmiyor; `settle_delay_ms = 35 ms` smooth-scroll kuyruğunda erken tarama başlatıp `scroll_epoch` değişince 300–500 ms'lik sonucu çöpe atıyor.
4. **Ghost Block Hatası (`app.rs:791`):** Son blok ekran dışına kaydığında `!tracker.blocks().is_empty()` false olduğu için son boş sahne yayınlanmıyor.

### Kesin Scroll Çözüm Mimarisi (Sıfır Kayma, ≤1 Kare Gecikme)
1. **1px Tam-Dikey Çoklu-Şerit Satır İmza Korelasyonu (`K=4..8` şerit, `1080` tam dikey satır, `dy ∈ [-400..+400]` px, 1px adım + Keyframe-Anchored `sig_keyframe`):** 4px kuantalama ve kümülatif drift **0 px**'e iner (`< 0.15 ms` GPU), sabit header/sidebar şeritleri kaydırılmaz.
2. **Sıfır-Redraw Scroll (`IDCompositionVisual::SetOffsetY(accum_dy)` + `Commit()`):** Kaydırma sırasında D2D yeniden çizimi veya `Present()` yapılmaz (< 0.05 ms); swap chain `FLIP_DISCARD`, `BufferCount: 2`, `Present(0, 0)` olur ve `IDWriteTextLayout` blok bazlı önbelleklenir.
3. **Koordinat Telafili `ScanResult` + `AtomicU64` İptal:** Küçük kaymalarda sonucu çöpe atmak yerine `(total_dy - job_scroll_y)` farkıyla kaydırıp anında oturt; büyük sıçramalarda NMT worker'ı hemen iptal et.

---

## 4. Faz 1 & Faz 2 Uygulama Sonrası Ölçülen Benchmark Sonuçları (Evrensel Donanım Bağımsız)

`cargo test --release --test live_hardware_and_nmt live_phase1_phase2_parity_and_benchmarks -- --ignored --nocapture` ile gerçek donanımda doğrulanan öncesi/sonrası sonuçlar:

| Metrik | Önceki Durum (Baseline) | Faz 1 + Faz 2 Sonrası | İyileşme / Doğrulama |
| :--- | :---: | :---: | :--- |
| **Scroll GPU Optik Akış (`1280×720`)** | 4×4 SAD + 4 px kuantalama | **969 µs (`0.97 ms`)** | 20 kare smooth-scroll (`-837 px`) → **`0.00 px` sapma** |
| **Scroll GPU Optik Akış (`1920×1080`)** | 4×4 SAD + 10–20+ px drift | **1634 µs (`1.63 ms`)** | 20 kare smooth-scroll (`-837 px`) → **`0.00 px` sapma** |
| **Scroll GPU Optik Akış (`2560×1440`)** | 1080p varsayımı / kuantalama | **2301 µs (`2.30 ms`)** | 20 kare smooth-scroll (`-837 px`) → **`0.00 px` sapma** |
| **Overlay Scroll Render Gecikmesi** | `2668–12000 µs` + 15.6 ms sleep + 3-buffer FIFO (`33–67 ms`) | **`4 µs` (`0.004 ms`)** (`SetOffsetX/Y + Commit`) | **`755×` daha hızlı**, sıfır D2D redraw, ≤1 kare (`1.64 ms` toplam @ 1080p) |
| **Statik Ekranda Boşta OCR Taraması** | Her `800 ms`'de tam ekran kör tarama | **0 tarama / `%0` CPU** | `static_idle_screen_performs_zero_redundant_scans` + uzamsal dirty-rect kümeleme |
| **WinRT OCR (`1280×720`, 5 satır)** | `81–94 ms` (`DataWriter` + `w.Text()` COM döngüsü) | **`26.0 ms`** (CPU `LockBuffer`) / **`32.3 ms`** (GPU `IDirect3DSurface`) | **~3.2× daha hızlı**, CPU & GPU yolları %100 metin eşleşmesi (`match=true`) |
| **Yerel ONNX NMT (`opus-mt-tc-big-en-tr`, 12 blok ekran)** | **`3822 ms`** (`batch=1` seri döngü) | **`1517 ms`** (gerçek `B=4..8` length-sorted batch) | **`2.52×` hızlanma**, **`12/12` (%100) birebir token eşitliği** |
| **Faz 2B Değerlendirmesi (Hafif INT8 + Shortlist Model)** | Mevcut model `lm_head`: 233.7 MB FP32 | Batched ile `1.52 s/ekran` | `150–300 ms/ekran` hedefi için Faz 2B (INT8 + lexical shortlist) hâlâ ek **5×–8×** kazanç sağlar |
