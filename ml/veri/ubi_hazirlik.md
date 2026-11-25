# UBI-Fights veri hazırlığı

Kaggle kopyasındaki 8.118.755.908 baytlık ZIP arşivi indirildi. Arşivin MD5 özeti kaynak sunucusundaki değerle eşleşti ve ZIP içi CRC kontrolü tamamlandı. Ayrı bir dağıtımdan 1.000 kare etiketi alındı. İki dağıtımdaki her video ad, açılmış dosya boyutu ve CRC üzerinden eşleştirildi. Her dosyanın ilk karesi yerel olarak açıldı. Video kapsayıcısının bildirdiği kare sayısı 1.000 dosyanın tamamında etiket dizisinin uzunluğuyla eşleşti. [Kaggle videoları](https://www.kaggle.com/datasets/smmohiuddinkhanshiam/ubi-fights) · [Etiketlerin alındığı arşiv](https://huggingface.co/datasets/duongve/XD_violence_dataset/tree/main/Test_dataset) · [Yazarların açıklaması](https://github.com/DegardinBruno/human-self-learning-anomaly)

| Kontrol | Sonuç |
|---|---:|
| Video dosyası | 1.000 |
| SHA-256 ile farklı içerik | 973 |
| Aynı etiketleri taşıyan fazladan birebir kopya | 27 |
| Kavga klasöründe olup bütün kareleri normal etiketli içerik | 1 |
| Kullanıma aday içerik | 972 |
| Adayların kapalı alan ve sabit kamera alt kümesi | 504 |

504 adayın 76'sı şiddet, 428'i normal sınıfındadır. İncelemeye ayrılan kayıt `F_113_1_2_0_0` adını taşır. Önceki 2.554 içerikle SHA-256 eşleşmesi çıkmadı. Kayıtlar toplam 3.527 farklı dosya içeriğine ulaştı. Farklı kurgulanmış aynı olayların bu sayıya birden fazla kez girmesi mümkündür.

[UBI aday listesinde](ubi_adaylar.jsonl) pozitif olay aralıkları sıfır tabanlı kare numaralarıdır. İlk kare dahildir, bitiş karesi hariçtir. `aday` işareti içerik ve etiket kontrolünü geçen kayıtları gösterir. Yeni eğitim ve doğrulama ayrımı oluşturulurken aynı kaynağın farklı kurguları birlikte tutulmalıdır.

## Önceki arşivle yapılan çalışma

1.985 RLVS adayı ve önceki 568 kayıttan yedişer örnek kare kullanılarak RLVS içeren çiftler karşılaştırıldı. Eşleşen yedi çift gözle incelendi. 13 klipte altı ortak görüntü kaynağı grubu belirlendi. Bu 13 klip veri ayrımında kendi gruplarıyla birlikte tutulmalı. Bu taramanın kapsamı RLVS ile önceki arşivdir. UBI ile farklı biçimde kodlanmış aynı olayları bulmak için ayrıca görsel tarama gerekir. [Ortak kaynak grupları](rlvs_ortak_kaynaklar.json) · [Tarama sonuçları](rlvs_benzerlik_kontrolu.json)

## Bulut ve yerel kontrol

[Kaggle veri kontrol defteri](../kaggle_veri_kontrol.ipynb), Kaggle veri kaynağı eklendiğinde kayıt sayılarını, GPU durumunu ve örnek video okumayı kontrol eder. Yerel ZIP ile çalıştırılabilmesi için `UBI_ARCHIVE` ortam değişkeni de desteklenir. Kontrol defterinin kod hücreleri indirilen ZIP ile yerel ortamda başarıyla çalıştırıldı. Model eğitimi ve Kaggle GPU oturumu sonraki aşamadır.

NTU CCTV-Fights için başvuruyu araştırmacının kurumsal e-postası ve danışmanının kurumsal e-postasıyla yapması, kullanım koşullarını kabul etmesi ve NTU onayı alması gerekiyor. NTU kayıtlarının bulutta kullanımı ayrıca erişim koşullarına göre değerlendirilir. [NTU başvuru formu](https://rose1.ntu.edu.sg/dataset/cctvFights/request) · [Kullanım koşulları](https://rose1.ntu.edu.sg/dataset/cctvFights/)
