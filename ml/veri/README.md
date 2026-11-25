# Kapalı alanlarda şiddet algılama için veri envanteri

## İlk model için sabit veri ayrımı

[Kaggle eğitim defteri](../kaggle_ilk_egitim.ipynb) dört kaynaktan gelen eğitim ve doğrulama kayıtlarını içerir. Bölümler [video listesinde](egitim_ayrimi_v1.jsonl) kayıtlıdır. 3.568 arşiv dosyasında 3.527 farklı içerik bulunur. Etiketi çelişkili bir RLVS ve bir UBI-Fights kaydı ayrılınca 3.525 kayıt kalır.

| Kaynak | Eğitim | Doğrulama |
|---|---:|---:|
| RLVS | 1.732 | 253 |
| UBI-Fights | 867 | 105 |
| SCFD | 100 | 27 |
| AIRTLab | 84 | 28 |
| **Toplam** | **2.783** | **413** |

Kalan 329 videonun 63'ü etiketli geri bildirimle güncelleme provası, 227'si geçmiş modelle karşılaştırma, sekizi son kamera testi için ayrıldı. Kaynağı belirsiz 31 kesit eğitim ve ölçüm dışında tutuldu.

UBI-Fights adayları hem kendi içinde hem de önceki arşivle yedişer örnek kare üzerinden tarandı. On olası eşleşmenin tamamı UBI-Fights içinde bulundu. Bu çiftler aynı bölüme atandı. Kısa ortak kesitler, kırpılmış görüntüler ve aynı kameranın farklı saatlerdeki kayıtları bu taramayla gözden kaçabilir. Geliştirme verisinde ölçülen sonuçlar yeni bir kamera için bağımsız başarım tahmini vermez. [Tarama çıktısı](ubi_benzerlik_kontrolu.json)

25 Kasım 2026 güncellemesinde UBI-Fights videoları ve kare etiketleri eşleştirildi. 1.000 dosyadan 972 ayrı içerik eğitim adayı oldu. Bu adayların 504'ü kapalı alanda sabit kamerayla çekildi. [Yeni veri, yakın kopyalar ve Kaggle kontrolü](ubi_hazirlik.md)

24 Kasım 2026 tarihinde yerel arşivdeki 560 videoya Edinburgh Üniversitesi CAVIAR arşivinden sekiz kapalı alan kaydı eklendi. [Envanterde](envanter.jsonl) her satır bir video içerir. Etiket, videonun tamamında şiddet olayı bulunup bulunmadığını belirtir. Uzun bir kayıtta olay öncesindeki her kareye aynı etiketi vermek hatalı olur.

## Kullanım planı

| Bölüm | Şiddet | Normal | Toplam | Kullanım |
|---|---:|---:|---:|---|
| Eğitim | 103 | 81 | 184 | İlk modelin ağırlıklarını öğrenme |
| Doğrulama | 27 | 28 | 55 | Model seçimi ve alarm eşiği |
| Güncelleme provası | 35 | 28 | 63 | İlk model sabitlendikten sonra, yeni gelen etiketli veri gibi sunulacak örnekler |
| Geçmiş karşılaştırma | 125 | 102 | 227 | Daha önce kullanılan 120 AIRTLab ve 107 SCFD klibinde geriye dönük karşılaştırma |
| Son test | 4 | 4 | 8 | En son seçilen sistemi yeni bir iç mekân kamerasında bir kez değerlendirme |
| Kaynağı belirsiz | 0 | 31 | 31 | Tek bir kaynak videoya güvenle bağlanamadığı için eğitim ve ölçüm dışında |
| **Toplam** | **294** | **274** | **568** | |

Güncelleme provasındaki 63 klip ilk eğitimden ayrı tutulur. Daha önceki araştırmada kullanılan geliştirme havuzundan geldikleri için gelecekte alınmış yeni saha kayıtları olarak sunulamazlar. Birinci ve ikinci model aynı doğrulama ve geçmiş karşılaştırma kayıtlarında ölçülebilir. Yeni sürümün öğrenmek için kullandığı 63 klip o sürümün bağımsız başarım ölçümüne girmez.

## Kaynakların ayrılması

- **AIRTLab** arşivindeki 260 video 130 olayın ikişer kamera açısından çekimidir. Aynı sınıf ve olay numarasına sahip iki kamera görüntüsü daima aynı bölümdedir. Eğitimdeki ve doğrulamadaki farklı olaylar aynı oda ve iki kamera düzeninden gelebilir. Bu veriyle yapılan doğrulama yeni kamera başarımı göstermez. Olay türleri yayıncının etiketlerinden alındı. [AIRTLab veri kümesi](https://github.com/airtlab/A-Dataset-for-Automatic-Violence-Detection-in-Videos)
- **SCFD** arşivindeki 300 kesitin kaynakları yayıncının zaman aralığı listesinden izlendi. Önceki 107 test kesiti karşılaştırmaya ayrıldı. Kaynağı tekil olan diğer 162 kesit 20 orijinal videodan geliyor. Aynı kaynak videonun tüm kesitleri birlikte ayrıldı. 30 kesitte yalnızca toplu kaynak adı vardı ve bir kesit iki ayrı video altında listelenmişti. Kamera kimliği yayımlanmadığı için boş bırakıldı. Ayrı yüklemelerin aynı olayı göstermesi tümüyle dışlanamaz. [SCFD kaynak listesi](https://github.com/seymanurakti/fight-detection-surv-dataset/blob/master/videos.txt)
- **CAVIAR** son testinde Grenoble lobisinden dört canlandırılmış kavga, üç buluşma/yürüme ve bir temassız yere düşme kaydı var. Normal etiketi bu çalışmada kişiler arası fiziksel şiddet bulunmadığını ifade eder. Sekiz çekimin tümü aynı kamera ve mekâna aittir. Bunlar küçük bir dış test sağlar. Çok sayıda iç mekâna genelleme iddiası için farklı kameralardan ek veri gerekir. Kaynak atfı EC Funded CAVIAR project / IST 2001 37540. [Arşiv, kullanım koşulları ve senaryo etiketleri](https://homepages.inf.ed.ac.uk/rbf/CAVIARDATA1/)

## Eksiklerin sayısal karşılığı

- 568 klibin 429'u kapalı alan, 58'i açık alan, 16'sı araç içi olarak işaretlendi. 65 kayıtta ortam belirsiz bırakıldı. SCFD ortamı örnek karede görülebilen mekâna göre kodlandı. Bir klip içinde ortam değişebilir.
- İlk eğitimdeki 184 klibin **131'i kapalı alanda**. Bunun 84'ü AIRTLab'ın tek odasından, 47'si SCFD'den geliyor. Bu 47 klipte 24 şiddet ve 23 normal örnek var. Öncelikli açık, farklı sabit kameralarda kaydedilmiş ve etiketi doğrulanmış kapalı alan olayları.
- AIRTLab eğitim bölümünde kamera çiftlerini bir kez sayınca 8 selamlaşma, 6 sarılma, 3 çak bir beşlik ve 2 zıplama olayı etiketli. Bir olaya birden fazla etiket verilebiliyor. SCFD'nin normal sınıfında aynı ayrıntıda davranış etiketi bulunmuyor. Bu sayılar yalnızca AIRTLab alt kümesine ait.
- Bu ilk ayrım fiziksel şiddet algılamasını ölçüyor. Fiziksel temas olmadan tehdidi ölçmek için ayrı tanım ve doğrulanmış örnek gerekiyor. Gerçek zamanlı alarm gecikmesini ölçecek çalışma için başlangıç/bitiş kareleri ayrıca kaydedilmeli.

## Dosyalar ve doğrulama

[Üretim betiği](envanter_uret.py) arşivin kök yolunu argüman alır. Her videonun açılabildiğini denetler, boyutu, kare hızı, yaklaşık süre ve SHA-256 özetini kaydeder. AIRTLab dosyalarını ayrıca yayıncının Git nesne özetiyle, SCFD dosyalarını önceki indirme özetleriyle karşılaştırır. Aynı dosya içeriğinin iki kez sayılmasını, iki kamera açısının ayrılmasını ve bilinen bir kaynak grubunun bölümler arasında paylaşılmasını denetler. Süreler video kapsayıcısının bildirdiği kare sayısı ve kare hızından hesaplanır.

`dosya` konumu yerel veri arşivine göre görelidir. Git dalı envanteri ve betiği taşır. Yerel arşiv bu çalışma alanındaki `work` dizinidir. Eğitim havuzu sahne veya özgün video gruplarıyla yaklaşık %60, %20 ve %20 oranlarında ayrıldı. Sabit tohum ve sınıf / kapalı alan dağılımına göre seçilen ayrım tekrar üretilebilir. Tarihsel karşılaştırma kayıtları ve son test bu seçime katılmaz.

Çalışma alanının ana dizininden yeniden üretmek için:

```powershell
python -B -X utf8 kumulatif-ogrenme/ml/veri/envanter_uret.py work
```
