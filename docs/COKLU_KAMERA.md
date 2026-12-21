# İki kamera ile R3D-18 gösterimi

Windows'ta `coklu_kamera.bat` dosyasını çalıştırın. Model yüklendikten sonra
[Çoklu Kamera](http://127.0.0.1:8020/multiview) sayfası açılır. Bir çift seçip
**Analizi başlat** düğmesine basın. Bir zaman düğmesine tıklayarak biten veya
durdurulan akışın o andaki iki karesini ve karar gerekçelerini inceleyebilirsiniz.
Kararları indir düğmesi son 60 pencerenin skorlarını, gerekçelerini, zamanını
ve eşleme farkını JSON olarak verir. Görüntüler dışa aktarılmaz. Kamera
testleri olay arşivine kaydedilmez. Tarayıcı geçmişi sayfadan ayrılınca silinir.

## Kurulum

Mevcut [Canlı Test](CANLI_TEST.md) ortamı ve `backend/models/ubi_r3d18.pt`
ağırlığı kullanılır. Dosyalar, kayıt listesi ve sonuçlar yereldir.
Tek kamera ekranı ayrı çalışır. Aynı kamerayı iki ekranda aynı anda açmayın.

## Karar

Her kameraya ayrı 1,6 saniyelik tampon verilir. Aynı R3D-18 ağırlıkları
kullanılarak yaklaşık 0,8 saniyede bir tam kare, sol, orta ve sağ skorları
alınır. Her kamera aşağıdaki koşullardan biri sağlandığında sinyal verir.

- Tam kare en az %82.
- Herhangi bir görünüm %90 üzerinde.
- Aynı pencerede iki farklı görünümden biri en az %85, diğeri en az %82.
- Aynı pencerede en az üç görünüm %77 üzerinde.
- Aynı görünüm art arda iki pencerede %80 üzerinde.

İki açı da aynı pencerede sinyal verirse ortak alarm, bir açı sinyal
verirse inceleme uyarısı gösterilir. Kişi kimliği eşleştirilmez. İki ayrı
olayın aynı anda görünmesi de ortak alarm verebilir. Kutucuklar pencere
sayısını gösterir. Art arda gelen uyarılar aynı olaya ait olabilir.
Modelin yüksek skoru bir kişinin saldırgan olduğuna dair kanıt değildir.

## Çift kayıtlar

`video-testleri/coklu-kamera/pairs.json` dosyası bir JSON dizisidir. Örnek kayıt

```json
[{"id":"P01","title":"Örnek çift","files":["a.mp4","b.mp4"],"offset":[0,3],"group":"Deneme","label":0}]
```

Kayıtlar bu klasörde yer almalı. Başlangıç kaydırmaları kare cinsindendir.
Sistem ilk kamera için 0, ikinci kamera için 3 kare atlayarak saniyede 10
ortak örnekle iki dosyayı kısa olanın sonuna kadar okur. Hesaplama yavaşsa
oynatma süresi uzayabilir. Skorlar video zamanına göre hesaplanır.
`backend` içinde `python -B pair_test.py` çalıştırmak aynı kodla toplu sonuç
üretir. Etiket normal için 0, şiddet için 1 olmalıdır. Etiket ve dosya adı
modele verilmez. Aynı anda iki sinyal, tek kamera ve herhangi bir kamera
kararları kaynak grubuna göre ayrı hesaplanır.

- [AIRTLab](https://github.com/airtlab/A-Dataset-for-Automatic-Violence-Detection-in-Videos)
  için iki kamera dizininde aynı sınıf ve dosya numarası aynı canlandırmayı
  gösterir. Kesitlerin başlangıcı ortak kabul edilir. Donanımsal eşzamanlılık
  doğrulanmamıştır. Bazı canlandırmalar fiziksel şiddet içerir.
- [CAVIAR](https://homepages.inf.ed.ac.uk/rbf/CAVIARDATA1/), EC Funded CAVIAR
  Project / IST 2001 37540, Lizbon serisi. Ön kamera kaydı, görüntü üzerindeki
  saate göre kırpılır. Görüş alanları kısmen örtüşür.

## İki canlı kaynak

Kameralar ekranında aynı alanı gören iki farklı kaynağı etkinleştirin.
İkisine de aynı boş olmayan bölge adını verin. Yerel cihaz için sayısal
indeks, ağ kamerası için RTSP veya HTTP akışı kullanın. **İki canlı kamera**
seçeneğiyle iki kaynağı belirleyin. Yalnızca izinli görüntüleri kullanın.

Eşleme sunucunun kareyi aldığı zamana dayanır. Birbirinden 200 ms'den uzak
ya da 400 ms'den eski kareler birleştirilmez. Yeterli güncel çift gelmezse
test durur. Ağ ve cihaz tamponları nedeniyle gerçek çekim zamanları farklı
olabilir. Bu prototip fiziksel olarak eşzamanlı kayıt garantisi vermez.

## Öğrenilmiş karar katmanı

Ekrandaki **Deneysel model** iki kameranın bölgesel skorlarını birlikte
değerlendirir. Bu gösterge ortak alarmı bastırmaz. Her karar penceresinde
iki kameranın tam kare skorları ve büyüklük sırasına dizilmiş üçer bölge
skoru kullanılır. Her sıradaki iki değer küçükten büyüğe dizilir. Böylece
kameraların veya sol ve sağ bölgelerin yer değiştirmesi modeli etkilemez.
Girdiler 0,001 ile 0,999 arasına sınırlandırılıp logit dönüşümünden geçirilir.
Model, sekiz özellik üzerinde negatif olmayan ağırlıklı lojistik bir
sınıflandırıcıdır. Yüzde olarak gösterilen skor kalibre edilmiş risk olasılığı
değildir. Bir kişinin kimliğini veya suçunu belirlemez.

R3D-18 sabittir. Eğitimde her sahnenin tüm zaman pencereleri aynı örnekte
tutulur. Kayıp için pencere değerleri yumuşak maksimumla birleştirilir.
Sınıflar eşit ağırlık alır. Düzenlileştirme katsayısı ve eşik, geliştirme
verisindeki beş katlı doğrulamada duyarlılık ve özgüllük ortalamasına göre
seçilir. Çalışma sırasında yalnızca mevcut pencere kullanılır.

Masaüstü kopyasındaki `backend/models/pair_fusion.json` dosyası bu deneyin katsayılarını tutar. Dosya yoksa yalnızca kural tabanlı sonuç gösterilir. Videolar,
yerel skorlar ve temel R3D-18 ağırlıkları depoda tutulmaz. Ek testler için
`video-testleri/coklu-kamera/degerlendirme` altında `split.json`,
`scores/<kimlik>.json` ve test videolarına işaret eden `kayitlar.json`
gereklidir. `split.json` dosyasında her çiftin benzersiz kimliği, farklı
görüntü yolları, etiketi ve dev veya test grubu bulunur. Pencere skorları
`pair_test.score` fonksiyonundan alınır. Masaüstündeki test paketinde
skorlar hazırdır. Aynı sonuçları üretmek için backend klasöründe çalıştırın.

```powershell
python -B train_pair_fusion.py ../video-testleri/coklu-kamera/degerlendirme ../video-testleri/coklu-kamera/tekrar.json
python -B evaluate_fusion.py
python -B check_pair_blocks.py
python -B pair_test.py --split test
```

İlk komut karşılaştırma için ayrı bir model üretir. Sonraki komutlar sırasıyla
uygulamaya eklenen modeli ayrılmış skorlar üzerinde değerlendirir, beş ayrı
sahne grubuyla yeniden eğitim denetimi yapar ve test videolarından skorları
yeniden çıkarır. `pair_test.py` varsayılan olarak yalnızca ilk deneme grubunu
işler. Tekrarlanan denemeler aynı kayıtları kullandığından bağımsız yeni saha
ölçümü sayılmaz.

Ekranda oturum boyunca ilk uyarı zamanları tutulur. Son 60 pencereyi içeren
JSON dosyasında oturum özeti ve her pencerenin model önerisi bulunur.
Oynatma sonundaki durum, son pencereye aittir. İlk uyarı zamanları ile
geçmiş, daha önce oluşup bitmiş alarmları incelemek için kullanılır.

## Ek inceleme ve eşik deneyi

Mavi nokta model önerisini, sarı elmas ek inceleme işaretini gösterir.
Modelin o penceredeki skoru kendi eşiğinin altındaysa şu iki koşuldan biri
elmas için yeterlidir.

- İki kamera aynı pencerede oy verir ve en az bir tam kare skoru ≥ %82 olur.
- Aynı kameranın tam kare skoru art arda iki pencerede ≥ %90 olur.
  Akış kesildiğinde önceki skor temizlenir.

Ek inceleme iki açıdan alarm kararını, model skorunu veya eşiği değiştirmez.
Oturum özeti ilk işaretin zamanını, dışa aktarılan her pencere ise
`review_reasons` alanında gerekçeleri içerir. Aynı kayıt farklı anlarda
hem model önerisi hem de ek inceleme alabilir. Karşılaştırmada kayıt bir kez
sayılır. Örneğin V01'de 4,80 saniyede tek açıdan güçlü sinyal, N40'ta
3,20 saniyede normal harekete rağmen ortak alarm görülür.

Skor dosyaları yerelde hazırsa backend dizininde sırayla çalıştırın.

```powershell
python -B check_pair_thresholds.py
python -B check_pair_thresholds.py --evaluate
```

İlk komut 123 geliştirme sahnesindeki beş blokta adayları karşılaştırır.
Normal kayıtların işaretlenme oranını en fazla 5 yüzde puan artıran adaylar
arasında en çok olayı bulana, eşitlikte daha az yanlış işaret verene bakar.
İkinci komut seçimi 52 ayrılmış sahnede ve tüm 175 sahnenin beş bloklu
kontrolünde ölçer. Çıktılar `degerlendirme/esik` altındadır.
`sweep` dizisi, modelin kendi eşiğine −20 ile +15 yüzde puan arası farklar
uygulandığında çıkan sayıları verir. Bu tarama analiz amaçlıdır.

AIRTLab kayıtlarında beş blokta model 115 şiddet sahnesinden 100'ünü ve
60 normal sahneden 7'sini işaretledi. Ek incelemeyle birleşim 111 ve 12
oldu. Ayrı çalışan ortak alarmın sayıları 108 ve 24 kaldı. Sabit %48 eşikli
model 52 kayıt üzerinde 32 şiddet sahnesini ve 2 normal sahneyi işaretledi.
Ek incelemeyle bu sayılar 32 ve 4 oldu. Bu iki değerlendirme örtüşür.
Aynı kayıtlar daha önce de incelendiğinden yeni bir saha testi sayılmaz.
