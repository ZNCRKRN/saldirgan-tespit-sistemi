# Kişi odaklı bölgesel analiz deneyi

Bu araç yalnızca çevrimdışı ölçüm yapar. Canlı alarm yolu, veritabanı, model
ağırlıkları ve eşikler değişmez. Fiziksel kameraya bağlanmaz.

Kişi çiftini seçen kod `backend/offline_person_focus.py` içinde tutulur.
Bu sayfadaki sonuçlar `8fc8f9f` sürümüne aittir. Daha sonraki canlı zamanlama
düzeltmesi, tam sınırdaki karelerin hangi pencerede işlendiğini değiştirebilir.
Önceki sonuçları aynen yeniden üretmek için bu sürümün kodunu kullanın.

## Çalıştırma

Uygulamanın Python ortamını kullanın. R3D-18 ağırlığı backend/models/ubi_r3d18.pt
konumunda, torchvision Keypoint R-CNN ağırlığı yerel Torch önbelleğinde olmalıdır.
Torchvision ağırlığı bulunmazsa indirmeyi deneyebilir.

Projenin kök dizininde aşağıdaki PowerShell komutları çalışır. Kaynak dizinini
yerel arşivin konumuna göre ayarlayın. Her deneme için yeni bir çıktı adı seçin.

```powershell
$base = 'video-testleri/coklu-kamera/degerlendirme'
$logs = Join-Path $base 'dis-test-102-20261222'
$run = Join-Path $base 'dinamik-152-20261222'
$archive = 'deneyler/ortam-testi'
python -B backend/compare_person_focus.py $logs $archive "$run/tekrar102.json"
python -B backend/compare_person_focus.py $run $archive "$run/tekrar50.json" --native
```

İlk komut, airStable.json ve rwfFinal.json kayıtlarındaki gerçek kare
indeksleri ve zamanlarıyla 102 klibi tekrar işler. AIRTLab dosyaları için
uygulamanın eşlenmiş kayıt kataloğunu, RWF için rwf50.json listesini kullanır.
Pencerelere gelen kareler önceki JPEG ayarlarıyla yeniden oluşturulur.
Her klipte original ile decisions.full alanları ve score_delta denetlenebilir.
RF10 kaydında yetecek kadar kesintisiz kare alınamadığı için karar yoktur.
Bu klip kaçan olaylara dahildir.

İkinci komut fresh50.json listesindeki yeni 50 farklı kaynaktan gelen 10 Hz
klipleri özgün zamanlarıyla kullanır. Bu grup önceki RWF kayıtlarıyla aynı
kaynak gruplarını veya dosya özetlerini paylaşmaz. Her iki RWF grubu
yayıncının eğitim arşivinden, bu projenin eğitim ve doğrulaması dışından
seçildi. AIRTLab'ın 52 klibinden 12'si eğitimde, 2'si doğrulamada kullanıldı.
Bu koşular birbirine eklenerek tek bir saha doğruluğu hesaplanmamalıdır.

## Hesaplama

- Pencere süresi 1,6 sn, adım 0,8 sn. Her pencerede 16 kare değerlendirilir.
- Keypoint R-CNN kişi eşiği 0,70. Dedektörün kısa kenar hedefi 360 ve
  uzun kenar sınırı 640 pikseldir. Pencere bitişinden 1,2 ve 0,4 sn önceki
  iki ana en yakın kareler kullanılır. Ortak kareler tekrar hesaplanmaz.
- Benzer ölçekteki yakın kişi çiftleri hareket, yakınlık, kişi güveni ve
  yaklaşmaya göre sıralanır. Yakın kutu eşlemesi kalıcı bir kimlik takibi
  sağlamaz. En iyi çiftin çevresi tüm pencere boyunca sabit tutulur.
  Çift yoksa yalnızca tam kare kararı korunur.
- R3D-18 alarm eşiği 0,82. Tam kare, sabit bölgelerden en az iki oy,
  tam kare veya tek dinamik pencere, tam kare veya ardışık iki dinamik
  pencere ve tam kare veya aynı pencerede dinamik ve sabit onay incelenir.
  Ardışık iki pencere en fazla 1,01 sn arayla bitmelidir.
- Sabit onay kuralı ilk RWF sonuçları incelendikten sonra eklendi. İlk
  102 klip için aynı pencerelerin kaydedilen skorlarından hesaplandı.
  Yeni 50 klipte diğer yöntemlerle birlikte sınandı.
- extra_ms kişi tespitini, kırpım seçimini ve varsa ek model hesabını
  kapsar. Tam kare, sabit bölgeler, dosya okuma ve arayüz süreleri dahil
  değildir. Süreler çevrimdışı ölçüldü.

## Bulgular

| Grup | Tam kare | Sabit | Tek dinamik | Ardışık | Sabit onaylı |
|---|---:|---:|---:|---:|---:|
| Yeni RWF, 50 | %80 | %76 | %78 | %78 | %82 |
| Önceki RWF, 50 | %84 | %84 | %80 | %82 | %86 |
| AIRTLab, 52 | %92,31 | %76,92 | %76,92 | %82,69 | %78,85 |

Yeni grupta tek dinamik pencere iki ek kavga ve üç ek yanlış alarm
getirdi. Sabit onay bir ek kavga yakaladı, yanlış alarmlar altıda kaldı.
Aynı onay AIRTLab'da yedi yeni yanlış alarma neden oldu. Bu nedenle
uygulamanın varsayılan alarmı korunmuştur.
