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

Sistem 0,4 saniyede bir son 0,8, 1,2 ve 1,6 saniyeyi değerlendirir.
R3D-18 her kamera ve süre için tam kare, sol, orta ve sağ skorlarını üretir.
Her kamera aşağıdaki koşullardan biri sağlandığında bir oy verir.

- Tam kare en az %82.
- Herhangi bir görünüm %90 üzerinde.
- Aynı pencerede iki farklı görünümden biri en az %85, diğeri en az %82.
- Aynı pencerede en az üç görünüm %77 üzerinde.
- Aynı görünüm art arda iki pencerede %80 üzerinde.

Bir sürenin değerlendirmeye girmesi için o sürede iki kamera da oy
vermelidir. Ardından şu üç koşuldan biri ortak alarm için yeterlidir.

- 0,8 saniyelik pencerede iki kamerayı birleştiren modelin skoru en az %48.
- 1,2 veya 1,6 saniyelik pencerede bu skor en az %40.
- Aynı anda biten iki farklı sürede de ikişer kamera oyu ve her sürede en az %35.

Örneğin V22 kaydında 3,20 saniyede 0,8 saniyelik skor %39,9 ve 1,2 saniyelik
skor %38,0 olur. Bu iki sürede de iki kamera oy verdiği için üçüncü koşul
sağlanır. Uygulamada **Zaman deneyi** grubundan bu örneği seçebilirsiniz.
İki açı aynı anda oy verse bile doğrulama yetersizse sonuç incelemedir.
Karar modeli yoksa sistem önceki kurala döner ve ekranda bildirir. Önceki
kuralda 1,6 saniyelik pencere yaklaşık 0,8 saniyede bir taranır ve ortak
oy doğrudan alarm üretir.

Kişi kimliği eşleştirilmez. İki ayrı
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
modele verilmez. Toplu çıktıda `both` otomatik alarmı, `learned` gösterilen
pencerenin model önerisini belirtir. `a` ve `b` tek kamera oylarını, `either`
en az bir açının sinyalini sayar. Örnekler test grubuna katılmaz.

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

**Kamera eşleme** için üç yöntem vardır.

- **Hareketten tahmin et** başlangıçta sunucuya geliş zamanını kullanır.
  İki açıdaki hareket şiddeti saniyede on kez örneklenir. En az 45 örnekten
  sonra ±500 ms aralıkta 100 ms adımlarla gecikme aranır. Korelasyonun en az
  0,88 olması, komşu olmayan diğer tepelere en az 0,10 fark atması ve bir
  saniye arayla iki kontrolde aynı gecikmenin bulunması gerekir. Tahmin
  bağlantı yenilenene kadar sabit kalır. Hareket belirsizse eşleşme hiç
  oluşmayabilir. Bu sırada analiz geliş zamanına göre devam eder.
- **Bilinen gecikmeyi gir** iki kaynak arasındaki ölçülmüş sabit fark içindir.
  İkinci kamera 300 ms geç geliyorsa 300, birinci geç geliyorsa −300 girin.
  −500 ile 500 arasında tam sayı kabul edilir.
- **Geliş zamanını kullan** hareketten düzeltme yapmaz.

Eşlenen karelerin alım farkı ikinci kameranın zamanından birincinin zamanı
çıkarılarak hesaplanır. Kalan fark uygulanan düzeltmeden sonraki mutlak
farktır. Küçük bir değer çekim anlarının aynı olduğunu kanıtlamaz.

Model çalışırken iki okuyucu yayınları ayrı ayrı tüketir. Hedef saniyede
on çifttir. En çok dört çift bekler. Düzeltme sonrası fark 200 ms'yi veya
çiftin son karesinin yaşı 400 ms'yi aşarsa çift atılır. Kaynak kesilirse
okuyucu yeniden bağlanmayı dener. Yeni bağlantıda ya da zaman düzeltmesi
değiştiğinde model yeni bir karar penceresi toplar. Önceki oturum içi
kararlar geçmişte görünür. Tarayıcı ile sunucunun bağlantısı tamamen
kapanırsa analizi yeniden başlatın.

## Öğrenilmiş karar katmanı

Ekrandaki **Model skoru** iki kameranın bölgesel skorlarını birlikte
değerlendirir. Mavi önerinin eşiği %48 olarak kalır. Ortak alarm kararı
yukarıdaki süreye bağlı kuralları kullanır. Her karar penceresinde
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
görüntü yolları, etiketi ve dev veya test grubu bulunur. Eğitimde saklanan
skorlar önceki 1,6 saniyelik `PairScorer` uygulamasından gelir. Masaüstündeki test paketinde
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

## Ek inceleme ve önceki eşik deneyi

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
sayılır. Aşağıdaki karşılaştırma önceki 1,6 saniyelik taramanın kayıtlarıyla yapılır.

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

## Otomatik alarm ve zaman penceresi deneyi

Ortak alarm kararı `state == "alarm"` koşuluna göre verilir. Aynı sahne
içindeki tekrarlar tek bir pozitif karar sayılır. Model önerisi veya ek
inceleme tek başına bu kararı vermez. Ekrandaki oturum özeti alarm verilen
ilk anı saklar. Akış durduğunda **İlk alarmı göster** düğmesiyle o andaki
iki görüntüye dönülebilir. Görüntüler yalnızca sayfanın belleğinde tutulur.
Karar indirmesinde son 60 pencere ve ilk alarmın görüntüsüz kaydı bulunur.

Önceki karar, 1,6 saniyelik pencereyi yaklaşık 0,8 saniyede bir değerlendirir.
Deneyde 0,8 / 1,2 / 1,6 saniyelik pencereler 0,4 saniyede bir aynı zaman
damgasında biter. Her kamera ve her süre kendi geçmişini kullanır. İki ayrı
sürede farklı kameralardan gelen tekil oylar birleştirilmez. Oynatmada saniyede
10 kare örneklendiği için kısa pencerelerde bazı görüntüler ağın 16 karelik
girişinde tekrarlanır. Örtüşen pencereler bağımsız gözlem değildir.

Geliştirme sahnelerinde önceki yöntem kadar şiddet olayı yakalayan ve daha
fazla yanlış alarm vermeyen adaylar arasından duyarlılık ve özgüllük
ortalaması en yüksek olan seçilir. Ayrı kontrol gruplarında kaçırılanların
veya yanlış alarmların sayısı artarsa aday varsayılan yapılmaz. Adayların
ayrıntılı tabloları keşif amaçlıdır. Çalışmada kullanılan AIRTLab sahneleri
daha önce de incelendi. Yeni CAVIAR grubu sekiz normal kayıttan oluştuğu
için o ortamda şiddet yakalama başarısını ölçmez.

| Değerlendirme | Eski yakalanan | Yeni yakalanan | Eski yanlış alarm | Yeni yanlış alarm |
|---|---:|---:|---:|---:|
| Geliştirme | 76/83 | 79/83 | 17/40 | 10/40 |
| Ayrılmış kayıtlar | 32/32 | 32/32 | 7/20 | 6/20 |
| Sabit modelle toplam | 108/115 | 111/115 | 24/60 | 16/60 |
| Aynı sahneler, beş blok | 108/115 | 107/115 | 24/60 | 12/60 |
| Yeni CAVIAR kayıtları | — | — | 0/8 | 0/8 |

Sabit modelin eğitiminde 123 geliştirme sahnesi kullanıldı. V01, V02 ve V22
ek olarak yakalandı. V11, V12, V14 ve V46 kaçtı. Dokuz yanlış alarm önlendi,
N51'de yeni bir yanlış alarm oluştu. Toplam doğruluk %82,29'dan %88,57'ye
yükseldi. Ayrılmış 52 sahnede doğruluk %86,54'ten %88,46'ya yükseldi.
İlk denemelerden sonra hata örnekleri incelenerek farklı sürelerde doğrulama
kuralı eklendi. Test grubu önceki deneylerde de kullanılmıştır.

Beş blok denetiminde süreye bağlı eşikler sabit kalır. Her bloğun karar modeli
katsayıları diğer dört blok kullanılarak yeniden eğitilir. Bu kontrol daha az
yanlış alarm buldu, ancak yakalama artışı tekrarlanmadı. Yeni ortamda şiddet
yakalamayı doğrulamak için eşzamanlı, etiketli yeni olaylar gerekir.

Masaüstünde `video-testleri/coklu-kamera/degerlendirme/zaman/karsilastirma.html`
ile örnek çiftleri ve ilk alarm anlarını inceleyebilirsiniz. Altı çift ayrıca
canlı hızda dosyadan beslendi. Bu denemede fiziksel kamera kullanılmadı.
Her iki yöntemin sahne düzeyinde alarm kararı aynı kaldı. Zamanlar değişebildi.

Yeniden hesaplamak için backend klasöründe aşağıdaki komutları çalıştırın.
İlk komut, tüm AIRTLab videolarının bulunduğu kök dizini gerektirir. Çıktı
klasörü boş olmalıdır. İkinci komut mevcut 175 eski pencere kaydını kullanır.
İsteğe bağlı `--external` dizininde `external.json`, eski kararlar için
`baseline` ve sık tarama sonuçları için `scores` bulunmalıdır.

```powershell
python -B scan_pair_windows.py ../video-testleri/coklu-kamera/degerlendirme/split.json C:/veri/airtlab ../video-testleri/coklu-kamera/yeni-tarama
python -B check_temporal_alarm.py ../video-testleri/coklu-kamera/yeni-tarama ../video-testleri/coklu-kamera/karar.json --blocks --external ../video-testleri/coklu-kamera/degerlendirme/zaman
```

Masaüstündeki mevcut taramayı tekrar değerlendirmek için ikinci komutta
`../video-testleri/coklu-kamera/yeni-tarama` yerine
`../video-testleri/coklu-kamera/degerlendirme/zaman/airtlab-skor` kullanılabilir.
