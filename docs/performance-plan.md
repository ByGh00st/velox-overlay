# Velox Overlay hız ve bellek iyileştirme planı

Bu plan, yeni çeviri kutularının daha erken görünmesi, taramanın daha az kaynak kullanması ve RAM göstergesinin doğru bilgi vermesi için hazırlanmıştır. Öncelik sırası, önce doğru çalışma koşullarını sağlamak, sonra darboğazları ölçmek ve en son performans değişikliklerini karşılaştırmaktır.

## Mevcut durum ve ölçüm

13 Aralık 2026 tarihinde Tauri geliştirme uygulamasında İngilizce IANA “Example Domains” sayfası tam ekran taramayla denendi.

| Ölçüm | Gözlem |
| --- | ---: |
| Canlı çeviri kutusu | 18 |
| OCR süresi | 119 ms |
| Çeviri süresi | 1228 ms |
| Ana uygulama sürecinin çalışma kümesi | 120,1 MB |
| Önbellek isabeti | %98 |
| Çeviri isteği | HTTP 200 |

Bunlar tek bir canlı çalıştırmanın değerleridir; p50/p95 veya tekrarlanabilir benchmark sonucu değildir. RAM değeri `GetCurrentProcess()` ile ölçüldüğü için yalnızca `velox-desktop.exe` sürecini kapsar; WebView2 gibi alt süreçleri kapsamaz. Arayüzdeki “Ultra-Lite <25 MB” ifadesi bu nedenle toplam uygulama RAM’i olarak sunulmamalıdır.

Testte İngilizce Windows OCR dil paketi kurulu değildi. WinRT OCR, kurulu Türkçe pakete düştü ve sayfayı okuyabildi. Testin ilk aşamasında seçili 534×77 özel tarama alanı sayfanın çoğunu kapsamıyordu; tam ekran tarama ve İngilizce kaynakla kutular oluştu. Çevrimdışı çeviri motoru `Auto → Türkçe` çiftini desteklemediği için o çiftte çalışmadı.

Çevrimdışı EN→TR çeviri dosyaları diskte mevcut, ancak yerel PaddleOCR paket dizini boştu. Bu yüzden çeviri modelinin dosya boyutları RAM kullanımı olarak yorumlanmamalıdır. Çevrimdışı ONNX çalışma RAM’i bu testte ölçülmedi.

## Hedefler

1. Yeni içerik için ilk çeviri kutusunu, tüm ekranın çevirisi bitmeden göstermek.
2. OCR’ı ekranın tamamında gereksiz yere çalıştırmadan, değişen ve kullanıcı tarafından seçilen bölgeleri taramak.
3. Çevrimdışı modun desteklemediği dil çiftinde sessizce sürekli hata üretmesini önlemek.
4. Çeviri modeli, OCR modeli ve Windows OCR dil paketi durumlarını birbirinden ayırmak.
5. Motor RAM’ini, ana uygulama RAM’ini ve uygulama ailesinin toplam RAM’ini ayrı ve doğru göstermek.
6. İyileştirmeleri aynı sayfa ve aynı donanım üzerinde tekrarlı ölçümle doğrulamak.

## Aşama 0 — Çalışma koşullarını doğru hâle getirme

Performans ölçümünden önce kullanıcı ayarları ve seçili motor çeviri yapabilir durumda olmalıdır.

- Çevrimdışı profil seçildiğinde kaynak `Auto` ise kullanıcıya `English → Türkçe` seçtirmek veya bunu açık bir onayla otomatik ayarlamak.
- Offline modda desteklenmeyen dil çiftiyle canlı çeviri başlatılmasını engellemek. Tekrarlanan tarama başına aynı hata kaydını üretmek yerine bir kez, anlaşılır bir durum göstermek.
- `Yerel Kur ve Başlat` akışında PaddleOCR ve EN→TR model indirmelerini ayrı aşamalar hâlinde göstermek: indirilen dosya, tamamlanan bayt/yüzde, toplam boyut, hız, hata ve yeniden deneme durumu.
- İndirme başarısız olursa OCR/çeviri motorunu seçilmiş gibi göstermemek; eski WinRT hatasını yeni indirme sonucuyla karıştırmamak.
- Tam ekran ve özel ROI seçimini görünür kılmak. Seçili alanı uygulama başlatılmadan önce önizlemek ve “Tam ekranı tara” seçeneğini kolay erişilir tutmak.

**Çıkış ölçütü:** İngilizce kaynak, Türkçe hedef, aktif OCR motoru ve aktif çeviri motoru arayüzde açıkça görünür; desteklenmeyen dil çiftinde tarama başlamaz; eksik model indirmesi gerçek hata ve ilerleme durumu verir.

## Aşama 1 — Uçtan uca gecikmeyi ölçmek

Mevcut telemetri OCR ve çeviri sürelerini gösteriyor; fakat ekran görüntüsünün alınmasından ilk kutunun çizilmesine kadar geçen süreyi ve kuyruk beklemesini göstermiyor.

Her taramaya bir `scan_id` ve yakalama zamanı ekleyip şu aşamaları ölçelim:

1. DXGI kare alımı ve ROI kopyası.
2. Tarama kararında bekleme ve OCR kuyruğu.
3. OCR çalışma süresi ve bulunan satır sayısı.
4. Satırları metin bloklarına birleştirme süresi.
5. Önbellek araması, isabet/miss ve yeni metin sayısı.
6. Yerel model yükleme süresi veya ağ isteği ve yanıt süresi.
7. Çevirinin tamamlanmasından DirectComposition sahne güncellemesine kadar geçen süre.
8. İlk yeni kutunun yakalamadan itibaren görünme süresi.

Anlık değerlerin yanında kayan p50/p95, düşen/iptal edilen tarama sayısı, HTTP 429 sayısı ve ekranın kaç pikselinin OCR’a gönderildiği gösterilsin. Hata logları her karede tekrar edilmesin; aynı hata için aralıklı özet ve sayaç kullanılsın.

**Çıkış ölçütü:** Bir yavaş kutunun OCR’dan mı, yerel model yüklemesinden mi, internetten mi, yoksa çizim kuyruğundan mı geciktiği tek oturum telemetrisinden anlaşılabilsin.

## Aşama 2 — İlk kutuyu daha erken göstermek

Render döngüsü sahne değişmedikçe bekleyen olay tabanlı bir yapıda. Yeni kutuların gecikmesi büyük ölçüde OCR ve çevirinin sonuç üretmesini beklemekten kaynaklanıyor.

- Önceki taramadan kalan geçerli çeviri kutularını hareket sırasında hemen kaydırmaya devam et; yeni OCR tamamlanana kadar bunları kaldırma.
- Yeni OCR sonuçlarını bloklara ayırıp ilk görünmesi gereken parçaları önceliklendir. Örneğin kullanıcının seçtiği ROI içindeki metin, kısa başlıklar ve ekranda yeni beliren satırlar önce ele alınsın.
- Online motorda tek dev isteği bekletmek yerine, toplam metin uzunluğunu ve blok sayısını dikkate alan küçük öncelikli paketleri sırayla gönder. Aynı anda en fazla sınırlı sayıda istek çalıştır; 429 yanıtında artan bekleme uygula.
- Her paket döndüğünde yalnızca o paketin kutularını sahneye ekle. Kalan bloklar çevrilirken hazır kutular görünür kalsın.
- Offline modda önce kutu başına çeviri süresini ölç. Model tek thread ve sıralı çözümleme yapıyorsa kullanıcıya en yararlı blokları önce ver; aynı ONNX oturumunu paralel işlerle kilitlemekten kaçın.

**Risk:** Online istekleri çok küçük paketlere bölmek ağ gidiş-dönüş sayısını ve 429 riskini artırabilir. Paket boyutu gerçek sayfa ölçümleriyle ayarlanmalı.

## Aşama 3 — OCR işini azaltmak

[Tarama takipçisi](../src/capture/tracker.rs) kaydırma ve DXGI dirty rect bilgilerini kullanıyor. Bu temeli koruyup daha küçük alanları hedefleyelim.

- Dirty rect’leri tek geniş dikdörtgende birleştirmek yerine birbirine yakın kümeler hâlinde tut. Uzak köşelerdeki iki küçük değişiklik tüm arayı OCR’a sokmasın.
- Her değişen kümeyi küçük bir kenar payıyla OCR’a gönder; büyük alanlarda tam ekran yerine birden fazla ROI çalıştır.
- Kaydırmada sadece yeni açılan şerit ve az miktarda örtüşme tara. Sayfa atlama veya sekme değişiminde tam taramaya dön.
- Kullanıcının özel ROI’sini tarama sınırı olarak uygula; arayüzde alanı önizle ve boş/yanlış bölgeyi kolayca sıfırlat.
- Temiz web, PDF ve standart arayüz metinleri için WinRT OCR’ı koru. Uygun Windows OCR dil paketi kurulmadıysa bunu açıkça bildir. Stilize oyun/manga metni için PaddleOCR seçimini ayrı tut.
- `settle_delay_ms` değerini içerik profiline göre ayarlanabilir yap: statik web metninde daha kısa, video/oyun hareketinde daha uzun bekleme. Tarama hızını hedef FPS ile karıştırma; 144 FPS OCR’ın saniyede 144 kez çalışacağı anlamına gelmemeli.

**Çıkış ölçütü:** Aynı sayfada OCR’a gönderilen piksel alanı ve OCR p95 süresi azalırken yeni metinlerin kaçırılma oranı artmamalı.

## Aşama 4 — Çeviri motorlarını hızlandırmak

### İnternetli Ultra-Lite

[Ultra-Lite çeviri kodu](../src/translate/ultra_lite.rs) metinleri karakter sınırına göre paketliyor. Canlı testte 18 kutulu ekran için çeviri 1228 ms sürdü.

- Önbelleğe girmeyen metinleri normalize edip tekrarları tek kez gönder.
- İlk görünen/kısa metinleri öncelikli paketle; diğerlerini devamında çevir.
- Paket sayısını ve karakter sınırını ölçümle ayarla. Aynı ekrandaki metinleri tek istekte tutmak gecikmeyi azaltabilir; çok uzun tek istek ise ilk kutuyu geciktirebilir.
- 429 durumunda istekleri hızlandırmaya çalışmak yerine backoff uygula ve kullanıcıya bekleme/yerel moda geçiş durumu göster.
- İnternet çevirisini kullanırken hangi metnin dış servise gönderildiği ve yerel mod farkı arayüzde açık olsun.

### Çevrimdışı ONNX

[Marian ONNX batch uygulaması](../src/translate/marian_onnx.rs) oturumları ilk kullanımda yüklüyor ve batch içindeki metinleri sırayla çözümlüyor. Bu, özellikle ilk kullanım ve çok sayıda yeni blokta gecikme yaratabilir.

- İlk taramadan önce veya arka planda model oturumunu yükle; yükleme bitmeden “hazır” gösterme.
- Canlı çeviri açıkken 20 saniyelik idle unload ayarının ilk kutuya etkisini ölç. Hız profilinde oturum açık kalsın; bellek profili daha erken boşaltsın.
- ONNX için thread sayısını 1/2/3 gibi değerlerde benchmark et. Daha fazla thread’in her işlemcide daha hızlı olacağını varsayma.
- Sonraki aşamada, bellek sınırını koruyarak encoder ve decoder tarafında güvenli çoklu metin batch’ini araştır. Mevcut sıralı çözümlemeyi paralel çağırmak oturum kilidine takılabilir ve RAM/CPU kullanımını büyütebilir.
- Model yükleme, ilk çözümleme ve sıcak çözümleme sürelerini ayrı ölç; yalnızca sıcak çeviri süresine bakarak başarı ilan etme.

## Aşama 5 — RAM ve kullanıcı profilleri

- Ana uygulama sürecinin çalışma kümesi, uygulama ailesindeki tüm süreçlerin toplamı ve çeviri motorunun ek RAM’i ayrı gösterilsin.
- “Ultra-Lite” etiketindeki `<25 MB` iddiası, hangi bileşeni kapsadığı netleşene kadar toplam uygulama RAM’i gibi gösterilmesin.
- Çevrimdışı ONNX için en az iki davranış profili sun:
  - **Hız:** canlı çeviri boyunca oturumları sıcak tut.
  - **Bellek tasarrufu:** uzun boşta kalınca oturumları boşalt; sonraki ilk kutunun daha geç gelebileceğini belirt.
- WebView2 kontrol merkezini kapatıp tepside çalıştırma ve kontrol merkezi açıkken çalışma için ayrı bellek ölçümü al.
- En yüksek RAM, boşta RAM ve ilk çevrimdışı model yükleme sonrası RAM değerlerini kaydet.

**Çıkış ölçütü:** Her RAM sayısının neyi ölçtüğü belli; 120,1 MB gibi gerçek bir süreç ölçümü `<25 MB` motor etiketiyle çelişmeden sunuluyor.

## Aşama 6 — Karşılaştırmalı doğrulama

Aynı bilgisayar ve aynı test sayfalarıyla değişiklik öncesi/sonrası ölçüm al:

1. Statik İngilizce web sayfası: ilk açılış, 18 civarı blok.
2. Uzun sayfada aşağı kaydırma: yeni açılan satırlar ve mevcut kutuların takibi.
3. Hızlı sekme/sayfa değişimi: tam tarama ve eski kutuların temizlenmesi.
4. Küçük özel ROI ve tam ekran taraması.
5. Online modda sıcak bağlantı, 429 ve çevrimdışı model senaryoları.
6. Offline modda ilk soğuk yükleme, sıcak çeviri ve idle unload sonrası ilk çeviri.

Her senaryoda en az 20 tekrar alıp p50/p95 ilk kutu gecikmesi, OCR süresi, çeviri süresi, 429 sayısı, önbellek isabeti, aktif kutu sayısı, düşen tarama ve RAM’i karşılaştır. Önce kutuların doğru metni ve doğru konumu koruduğunu doğrula; hız artışı OCR doğruluğunu veya kutu yerleşimini bozuyorsa değişikliği kabul etme.

## Uygulama sırası

1. Offline `Auto` kaynak hatasını ve indirme durum/progress arayüzünü düzelt.
2. Uçtan uca gecikme ve süreç ailesi RAM telemetrisini ekle.
3. Dirty rect kümeleri ve ROI taramasıyla OCR alanını azalt.
4. Online modda ilk kutuyu önce gösteren sınırlı paketleme akışını ölç.
5. Offline model ısınması, idle unload profilleri ve batch çıkarımını benchmark et.
6. 20 tekrar üzerinden p50/p95 ve doğruluk sonuçlarını karşılaştır; ancak ölçüm kazancı varsa renderer tarafını değiştir.

DirectComposition renderer şu an yalnızca sahne değişince çizim yapacak şekilde tasarlanmış. Ölçüm çizim süresinin anlamlı darboğaz olduğunu göstermedikçe ilk optimizasyon hedefi render döngüsü değil, OCR ve çeviriden ilk kutuya kadar geçen süredir.
