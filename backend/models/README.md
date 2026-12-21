# Eğitilmiş Modelinizi Buraya Koyun

## Kapalı alan kamerası için R3D-18

Video Analizi ekranındaki **Kapalı alan · Sabit kamera (R3D-18)** seçeneği `backend/models/ubi_r3d18.pt` dosyasını kullanır. Temiz kurulumda aşağıdaki eğitim çıktısının **373946030** numaralı sürümünden `ilk_model/best.pt` dosyasını indirin ve bu klasöre `ubi_r3d18.pt` adıyla kaydedin. [Eğitim çıktısı](https://www.kaggle.com/code/talhazincirkran/kapali-alan-siddet-algilama-ilk-egitim/output?scriptVersionId=373946030)

Proje kökünde `Get-FileHash backend/models/ubi_r3d18.pt -Algorithm SHA256` komutunu çalıştırarak dosyayı doğrulayabilirsiniz. Beklenen SHA-256 değeri `45fd0386888fb0385dc3973539a51171921558915678918a8238fe3b6fcfd40f`.

Bu seçenek videoyu 1,6 saniyelik pencerelerde tarar. Her pencereden 16 kare örnekler. 0,8 saniyelik taramaya doğrulama deneyindeki başlangıç ve bitiş pencereleri de dahildir. Skor kayıtlı eşiğe ulaştığında uygulama kesişen veya bitişik alarm pencerelerini birleştirir. Listelenen zaman aralığına tıklayınca oynatıcı ilgili saniyeye gider. Aralıklar inceleme için işaretlenen görüntüleri gösterir.

Kamera kaynağı seçildikten sonra Canlı İzleme ekranında **Kapalı alan · R3D-18** modu da kullanılabilir. Canlı mod 1,6 saniyelik zaman damgalı kare pencerelerini yaklaşık 0,8 saniyede bir değerlendirir. Uyarı sahne düzeyindedir ve skor alarm eşiğinin üstünde kaldığı sürece aynı akışta yeniden kaydedilmez.

Varsayılan ayarda ilk eşik geçişinde alarm verilir. İki ardışık pencereyle doğrulamayı denemek için `backend/.env` dosyasında `R3D_LIVE_CONSECUTIVE_WINDOWS=2` ayarlayıp sunucuyu yeniden başlatın. Bu ayar kısa olayların kaçırılmasına yol açabilir. Varsayılana dönmek için değeri `1` yapın. Bu ayar yalnızca canlı R3D-18 modunu etkiler.

Sistem başlangıçta bu klasörde aşağıdaki dosyaları arar ve bulduğunda
otomatik olarak gerçek modeli kullanır. Hiçbiri yoksa sezgisel (heuristic)
yedek devreye girer ve sistem yine de uçtan uca çalışır.

## ✅ AKTİF — Şiddet/Saldırganlık modeli (sahne düzeyi)

Hâlihazırda yüklü model: **`best_model.pth`** — ResNet50 + BiLSTM + Attention
(Kaggle "Real Life Violence Situations" ile eğitildi). `violence_classifier.py`
bu dosyayı `best_model.pth` / `best_model.pth.zip` / `violence_model.pth` adıyla
arar.

- **Giriş:** 20 ardışık RGB kare, 224×224, ImageNet normalize → `(1, 20, 3, 224, 224)`
- **Çıkış:** tek nöron sigmoid → şiddet olasılığı `[0,1]` (1=saldırgan, 0=normal)
- **Checkpoint formatı:** `{model_state_dict, val_acc, history, optimizer_state_dict, ...}`
  veya `{..., model_config:{hidden_size,num_layers,dropout,num_frames,img_size}}`.
- Bu model **sahne düzeyinde** çalışır (kişi-bazlı iskelet değil); skor tespit
  edilen tüm kişilere yansıtılır. Canlı akışta `clip_stride` (config) karede bir
  çalışır; `/api/analyze` videoyu pencerelere bölüp her birini sınıflandırır.
- ⚠️ Demo sahnesi sentetik olduğundan onda hâlâ sezgisel sınıflandırıcı çalışır;
  gerçek model gerçek kamera/video akışlarında devreye girer.

> Gereksinim: backend ortamında `torch` + `torchvision` kurulu olmalı.

---

## (Alternatif) Pose-tabanlı davranış modeli (LSTM + Attention)

Pose/keypoint zaman serisi üzerinde çalışan bir model kullanmak isterseniz:

| Çerçeve | Dosya adı | Açıklama |
|---|---|---|
| Keras / TensorFlow | `behavior_model.h5` veya `behavior_model.keras` | `tf.keras.models.load_model` ile yüklenir |
| Keras SavedModel | `behavior_model/` (klasör) | SavedModel formatı |
| PyTorch | `behavior_model.pt` veya `behavior_model.pth` | `torch.load` ile yüklenir |

### Beklenen giriş/çıkış

- **Giriş şekli:** `(1, T, F)` — `T = sequence_length` (varsayılan 16),
  `F` = kişi başına özellik (keypoint x,y normalize). `config.py` içinden
  `sequence_length` ayarlanabilir.
- **Çıkış:**
  - Tek nöron (sigmoid) → saldırgan olasılığı `[0,1]`, veya
  - Çok sınıflı (softmax) → `behavior_classifier.py` içindeki `ACTIONS`
    sırasına göre yorumlanır; saldırgan eylemlerin toplam olasılığı skor olur.

Giriş/çıkış formatınız farklıysa `app/ml/behavior_classifier.py` içindeki
`_prepare` / `_interpret` metotlarını uyarlayın.

## (Opsiyonel) R-CNN kişi dedektörü

Gerçek R-CNN ağırlıklarınızı kullanmak için `app/ml/person_detector.py`
içindeki `RCNNPersonDetector` sınıfındaki yorum satırlarını açın. Aksi halde
OpenCV HOG yaya dedektörü yedek olarak çalışır.

## (Opsiyonel) OpenPose / MediaPipe poz çıkarımı

`app/ml/pose_estimator.py` içindeki `MediaPipePoseEstimator` veya
`OpenPoseEstimator` sınıflarını doldurun. Aksi halde sentetik iskelet yedeği
kullanılır.
