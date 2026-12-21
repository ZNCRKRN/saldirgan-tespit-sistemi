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
