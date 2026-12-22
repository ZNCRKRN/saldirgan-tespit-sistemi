# Canlı Test

R3D-18 için tek kamera veya yerel kayıt üzerinden, bir gözlemcinin işaretlediği
zaman aralıklarında alarm ölçümü yapar. Test bağlantısı görüntüleri ve
uyarıları olay veritabanına yazmaz. Normal Canlı İzleme ekranı kendi kayıt
ayarlarıyla çalışır. Test sırasında aynı kamerayı diğer ekranlarda kapatın.

Kameraya ihtiyaç duymadan önceden etiketlenmiş kayıtları oynatmak için
[otomatik video testini](VIDEO_TEST.md) kullanın.

## Başlatma

Windows'ta proje kökünde `canli_test.bat` çalıştırın. Başlatıcı mevcut Python
ortamını kullanır ve modeli yükledikten sonra `http://127.0.0.1:8019/live-test`
adresini açar. Sunucuyu kapatmak için terminalde Ctrl+C kullanın.
Yeni bir kurulumda `python -m pip install -r backend/requirements.txt` komutuyla
bağımlılıkları kurun. [Model yönergelerine](../backend/models/README.md) göre
`backend/models/ubi_r3d18.pt` dosyasını yerleştirin. Hazır arayüz depoya dahildir.

1. **Kameralar** sayfasından etkin bir kaynak seçin. Windows'ta ilk web kamerası
   genellikle `0` değerini kullanır. Yerel bir video seçerseniz sonuçlarda
   kaynak türü `replay` olarak görünür. Demo kaynağı kullanılamaz.
2. **Canlı Test** sayfasında **Bağlan** düğmesine basın. Kareler gelince alanı
   kontrol edin. Katılımcıların iznini alın ve temassız canlandırmalar kullanın.
3. Önceden belirlediğiniz senaryoyu seçin. Gözlemci, modelin kararına bakmadan
   fiziksel hareket başladığında **Denemeyi başlat**, bittiğinde **Denemeyi bitir**
   düğmesine bassın. Her denemede tek olay kullanın. Normal senaryolarda da süreyi
   önceden belirleyin. Başlangıçta aktif alarm varsa sönmesini bekleyin.
4. Sonraki denemeden önce **Hazır** durumunu bekleyin. İki deneme arasında
   1,6 saniyelik pencere yenilenir. Bir saniyeden kısa veya iki kareden az
   ölçümler, 1,5 saniyeyi aşan ileti kesintisi, yeniden ısınma, elle iptal,
   sekmenin gizlenmesi ve bağlantı kaybı geçersiz sayılır. Geçersiz denemeyi
   tekrarlayın. Kaçırılan olayları veya yanlış alarmları sonuçtan çıkarmayın.
5. Toplam 25 normal ve 25 kavga canlandırması önerilir. İlerleme sayacı her
   senaryonun kotasını ayrı izler. Fazladan geçerli denemeler de istatistiklere
   girer. Ortamı, kamera açısını ve mesafeyi saha notuna yazın. Farklı koşullar
   için sonuçları indirip yeni oturum açın.
6. **CSV indir** ile deneme satırlarını, **JSON indir** ile ölçüm ayrıntılarını
   ve özetleri saklayın. Tamamlanan kayıtlar sekmenin oturum belleğindedir.
   Sekmeyi kapatmadan veya yeni oturum açmadan önce dosyaları dışarı aktarın.
   Kesintisiz çalışma provası için tek bir normal denemeyi 30 dakika sürdürebilirsiniz.
   Bunu 50 tekrardan ayrı bir oturumda gerçekleştirin.

## Ölçümlerin yorumu

- Deneme süresinde en az bir alarm varsa pozitif karar verilir. TP yakalanan
  kavga, FN kaçırılan kavga, FP yanlış alarm verilen normal deneme, TN doğru
  normal denemedir. Alarm tekrarları tek bir denemenin ağırlığını artırmaz.
- Doğruluk (TP + TN) / toplam, kavga yakalama TP / (TP + FN), yanlış alarm
  oranı FP / (FP + TN) olarak hesaplanır. Payda sıfırsa oran boş görünür.
  `falseAlarmsPerHour` yalnız normal denemelerde başlayan alarmların süreye
  oranıdır. Kısa ölçümlerden saatlik saha performansı çıkarılamaz.
- Gecikme, gözlemci işareti ile tarayıcının ilk alarm mesajını alması arasındaki
  süredir. Medyan ve p95 yalnız TP denemelerini kapsar. Gözlemcinin tepki
  süresi ve ağ koşulları ölçümü etkiler. Kare hızında WebSocket mesajları sayılır.
- JSON içinde yaklaşık saniyede bir ve alarm durumu değiştiğinde skor ile
  mevcut kaynak kullanım değerleri yer alır. CPU ve RAM sunucu genelini,
  GPU ise nvidia-smi ile okunabilen NVIDIA aygıtları arasındaki en yüksek
  kullanımı gösterir. Ölçülemeyen değerler null olarak kalır.
- Varsayılan tek pencere, kayıtlı model eşiği ve çalıştırılan pencere sayısı
  sonuçlarla saklanır. Gerçek kamera, dosya oynatma ve sentetik otomasyon
  kontrollerini ayrı raporlayın.

## Otomatik kontroller

Proje kökünden `node --test frontend/tests/trials.test.js` çalıştırın.
Ardından backend dizininden `python -m unittest discover -s tests` çalıştırın.

## Bölgesel analiz

Bağlanmadan önce **Bölgesel analiz** kutusunu işaretleyin. Varsayılan ayar
kapalıdır. Aynı oturumda iki yöntemi karıştırmamak için önce kayıtları indirip
bağlantıyı kesin ve yeni oturum açın. Canlı İzleme ayarları değişmez.

R3D-18, 1,6 saniyelik pencereden seçilen aynı 16 kareyi dört görünümde
işler. Tam kareye ek olarak genişliğin %0–60, %20–80 ve %40–100 kısımları
alınır. Her bölge görüntünün tüm yüksekliğini kapsar. Ekran dört skoru ayrı
gösterir. Ana skor ikinci en yüksek değerdir. Böylece aynı pencerede en az iki
görünüm eşik değerine ulaştığında o pencere olumlu sayılır. Ardışık pencere
ayarı ayrıca geçerlidir. JSON örneklerinde görünüm skorları, CSV satırlarında
bölgesel mod seçimi bulunur.

Bölgeler örtüşür ve tek kameraya aittir. Aynı hareket iki bölgeyi de
etkileyebilir. Tek görünümde belirgin bir kavga da elenebilir. Denemelerde
yanlış alarmlarla birlikte kaçan olayları ve akış hızını kontrol edin.

## Canlı kaynak kesintisi ve kare seçimi

Tek kamerada Canlı Test ve Canlı İzleme ekranlarının R3D-18 modu aynı
örnekleyiciyi kullanır. Okuyucu, model çalışırken de görüntü alır. Hedef
saniyede 10 farklı karedir. Örneğin 30 kare/sn hızında normal akışta 0, 3,
6, 9 numaralı kareler seçilir. Kareler modele sunucuya varış zamanıyla
değil, sıradaki 100 ms'lik örnekleme noktasının zamanıyla iletilir. Bu süre
kamera donanımının gerçek çekim saati değildir.

USB veya RTSP için başlangıçta sürücünün bildirdiği hız kullanılır.
HTTP ve geçersiz hız bildiren cihazlarda ilk varsayım 30 kare/sn'dir.
İlk hız tahmini için en az 350 ms ve dört kare aralığı beklenir. Düşük hızlı
kaynakta ilk karar penceresinin çoğunu kaybetmemek için saniyede yaklaşık
10 kare geldiğinde o kareler doğrudan örneklenir.
Okuyucu yaklaşık 1,5 saniyelik aralıklarda hızı ölçer. Fark %10'u
aştığında ve kare aralıklarının ortancası ölçülen hızı desteklediğinde
kare seçme adımını günceller. Düşük hızda aynı kare çoğaltılmaz.
Yarım saniyeyi aşan kopukluk karar penceresini yeniler.

Kısa hesaplama gecikmelerinde seçilmiş kareler sırayla işlenir. En çok
altı kare bekler. Bellek tüketimini sınırlamak için büyük görüntülerde
kuyruk kısalır. Okuyucuya 400 ms'den önce ulaşmış bekleyen kareler atılır.
Bu sınır cihaz ve ağ tamponlarını kapsamaz. Model orijinal kareyi alır.
Tarayıcı önizlemesi en fazla 640 piksel genişliğindedir. Önizlemenin
üzerine skor, görüntü küçültüldükten sonra çizilir. Alarm kaydı açıksa
kaydedilen kare orijinal çözünürlüğü korur.

CUDA kullanılan bir sunucuda ağın ilk hesabı, kamera açılmadan önce
boş bir görüntü dizisiyle yapılır. Bu adım tam kare ve bölgesel mod için
ayrı ayrı birer kez çalışır. İlk açılış biraz uzayabilir. Bu hesaplama
alarmı tetiklemez, karar geçmişine veya test ölçümlerine eklenmez.

Standart izleme en güncel kareyi alır. Dosyadan oynatma, çevrimdışı tarama
ve çift kamera eşleme yolları kendi zamanlamalarını kullanır.

Kaynak kapanırsa okuyucu 0,5 saniyeden başlayıp en çok 4 saniyeye çıkan
aralıklarla yeniden dener. Tekrar bağlantıda karar geçmişi sıfırlanır.
Kesinti sırasında işaretlenmiş bir denemeyi tekrarlayın. Tarayıcı ile
sunucu arasındaki bağlantı kapanırsa oturumu yeniden açın.
