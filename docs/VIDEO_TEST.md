# Kayıtlı videolarla otomatik canlı akış testi

Bu test R3D-18 modelinin yerel WebSocket bağlantısına gönderdiği kararları
ölçer. Kamera açmaz, Canlı Test ekranındaki elle işaretlenen denemelere kayıt
eklemez. Tarayıcıda yalnızca sonuç raporu açılır.

## Çalıştırma

1. Python ortamını ve R3D-18 ağırlığını [Canlı Test](CANLI_TEST.md) bölümünde
   anlatıldığı gibi hazırlayın. İlk çalıştırma için aynı ortamda gerekli tüm
   model bağımlılıklarının mevcut olduğunu doğrulayın.
2. Proje kökünde `video-testleri` klasörü oluşturun. Videoları ve aşağıdaki
   biçimde bir `liste.csv` dosyasını aynı klasöre koyun. Yerel veriler ve raporlar
   Git'e eklenmez.
3. Windows'ta `video_test.bat` dosyasına çift tıklayın. Başka bir liste
   kullanmak için CSV dosyasını başlatıcının üzerine sürükleyebilirsiniz.
   Terminalden çalıştırmak için proje kökünden şu komutu kullanın.

```powershell
python -B -u backend/replay_test.py video-testleri/liste.csv --open
```

4. Program her klipten sonra liste klasöründe tarihli bir alt klasöre
   `sonuc.json`, `sonuc.csv` ve `rapor.html` yazar. Her çalıştırmada ayrı
   klasör oluşur. Raporu yerel dosyalarla birlikte saklayın. Bazı tarayıcılar
   AVI bağlantılarını indirir. Bu durumda klip kodunu video klasöründe açın.

## Liste biçimi

UTF-8 kodlaması, noktalı virgül ayırıcı ve saniyelerde ondalık nokta kullanılır.

```csv
id;file;category;label;group;previous;start_s;end_s;sha256
K01;olay.mp4;Kavga;1;kaynak1;0;3.20;7.50;
K02;etiketsiz.avi;Kavga;1;kaynak2;0;;;
N01;normal.mp4;Yürüme;0;kaynak3;0;;;
T01;tekrar.mp4;Zaman kontrolü;1;kaynak4;1;2.00;6.00;
```

- Her klip için benzersiz kimlik ve yerel dosya adı verin. label 1 kavga,
  0 normal anlamındadır. Bir kaydın farklı kesitleri aynı group değerini alır.
- previous 1 daha önce kullanılmış kontrol kaydı anlamındadır. Bu kayıtlar
  ana doğruluk hesabına katılmaz. Daha önce kullanımı ve eğitime benzerliği
  doğrulamak, listenin hazırlanması sırasında yapılmalıdır.
- start_s ve end_s pozitif klipte doğrulanmış tek bir olayın başlangıç ve
  bitişidir. Klip başlangıcı sıfırdır. Zaman etiketi yoksa ikisini de boş bırakın.
  Yalnızca video sınıfının bilinmesi gecikme ölçümü için yeterli değildir.
- sha256 isteğe bağlı dosya doğrulamasıdır. Aynı dosyanın tekrar eklenmesi
  veya hash uyuşmazlığı testi başlatmadan durdurur.

## Deney protokolü

Program yalnızca bu çalıştırma için geçici bir veritabanı ve yerel sunucu
açar. Her video için yeni bir bağlantı ve boş bir R3D-18 tamponu kullanır.
Klipler sırayla kaynak hızında birer kez okunur. İşleme geride kalırsa canlı
izlemede olduğu gibi kareler atlanır. Gerçek kamera, tarayıcı çizim süresi
ve uzak ağ davranışı bu testin kapsamı dışındadır.

Klipte herhangi bir alarm, pozitif tahmin sayılır. Önceden başlamış bir alarm
olayla örtüşebilir. Gecikme yalnızca etiketli aralıkta başlayan ilk yeni alarm
için hesaplanır. Kaynak zamanındaki bu fark kamera ile ekran arasındaki uçtan
uca gecikme değildir. Geçersiz kayıtlar, yetersiz oynatma ve modelin hiç skor
üretememesi ayrıca işaretlenir ve oranlara katılmaz.

Klip FPS değeri alınan mesaj sayısının bir eksiğinin ilk ve son mesaj arasındaki
süreye bölümüdür. Sunucu kaynak zamanını ve kare numarasını da gönderir.
JSON dosyası skorları, alarm başlangıçlarını, kare zamanlarını ve bulunabilen
sistem yükü ölçümlerini içerir. Görüntü içermez. Kısa kliplerdeki oranlar ve
aynı kameradan gelen örnekler bağımsız saha performansı olarak yorumlanmamalıdır.

## Bölgesel karşılaştırma

Proje kökünde `bolgesel_test.bat` çalıştırın veya backend klasöründe
`python -B -u replay_test.py ../video-testleri/liste.csv --regional --open`
komutunu kullanın. Standart `video_test.bat` tam kareyle çalışmaya devam eder.

HTML çıktısındaki **Aynı karelerde iki karar** tablosu, aynı akıştan alınan tam
kare kararını [bölgesel kararla](CANLI_TEST.md#bölgesel-analiz) karşılaştırır.
Klipte en az bir alarm varsa klip pozitif sayılır. Geçersiz kayıtlar ve önceki
kontrol klipleri karşılaştırmaya katılmaz. CSV içindeki `full_alarm` ve
`full_peak` tam karenin alarmını ve en yüksek skorunu verir. JSON, her
örnekte dört görünümün skorlarını saklar. Isınma döneminde skorlar boştur.

Hız ve olay zamanlaması bölgesel akışta ölçülür. Tam karenin tek başına
işlem hızını ölçmek için aynı listeyi standart modda ayrıca çalıştırın.
