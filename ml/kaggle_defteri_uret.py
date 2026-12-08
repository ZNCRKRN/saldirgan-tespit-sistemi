"""Package the reviewed split and trainer into an importable Kaggle notebook."""
import base64
import gzip
import hashlib
import json
from pathlib import Path
from textwrap import wrap

HERE = Path(__file__).resolve().parent


def cell(kind, source):
    result = dict(cell_type=kind, source=source.splitlines(keepends=True), metadata={})
    if kind == "code":
        result.update(outputs=[], execution_count=None)
    return result


def build():
    rows = [json.loads(line) for line in (HERE / "veri/egitim_ayrimi_v1.jsonl").read_text(encoding="utf8").splitlines()]
    records = [r for r in rows if r["split"] in {"egitim", "dogrulama"}]
    payload = json.dumps(records, ensure_ascii=False, separators=(",", ":")).encode()
    encoded = base64.b64encode(gzip.compress(payload, mtime=0)).decode()
    parts = "\n".join('    "' + line + '"' for line in wrap(encoded, 128))
    data_cell = ("import base64, gzip, hashlib, json\n\n"
                 "# Sabit video kimlikleri, SHA-256 özetleri, veri ayrımları ve UBI olay aralıkları.\n"
                 "packed = (\n" + parts + "\n)\nraw = gzip.decompress(base64.b64decode(packed))\n"
                 f"assert hashlib.sha256(raw).hexdigest() == '{hashlib.sha256(payload).hexdigest()}'\n"
                 "records = json.loads(raw)\n")
    cells = [
        cell("markdown", """# Kapalı alanlarda şiddet algılama · İlk model eğitimi

Kaggle ayarlarında GPU ve internet erişimini açıp **Run All** seçin. İki Kaggle veri kümesi otomatik bağlanır. AIRTLab ve SCFD geliştirme videoları yayıncıların depolarından alınır. Her video eğitimden önce SHA-256 özetiyle denetlenir.

R3D-18, önceden öğrenilmiş Kinetics-400 ağırlıklarıyla başlar. Son evrişim bloğu ve ikili sınıflandırıcı dört tur eğitilir. UBI-Fights şiddet örneklerinde eğitim penceresi etiketlenmiş olay aralığından alınır. Diğer kaynaklarda video etiketi kullanılır. Her eğitim videosu tur başına en az bir kez görülür.

Doğrulamada her videonun süresine göre en çok 12 pencere taranır. Video puanı en yüksek pencere puanıdır. Uzun kayıtlarda kısa olaylar pencerelerin arasına düşebilir. İlk seçim ölçütü doğrulama F1 değeridir. Bu aşamadaki ölçümler model ve eşik seçiminde kullanılır. Ayrı kamera testi ve etiketli geri bildirimle güncelleme sonraki aşamalardır."""),
        cell("code", """import torch
import kagglehub

if not torch.cuda.is_available():
    raise RuntimeError("Kaggle ayarlarından GPU seçin ve hücreyi yeniden çalıştırın.")
roots = {
    "RLVS": kagglehub.dataset_download("mohamedmustafa/real-life-violence-situations-dataset"),
    "UBI": kagglehub.dataset_download("smmohiuddinkhanshiam/ubi-fights"),
}
print(torch.cuda.get_device_name(), roots)"""),
        cell("code", data_cell),
        cell("code", (HERE / "ilk_egitim.py").read_text(encoding="utf8")),
        cell("code", """from pathlib import Path
out = Path("/kaggle/working/ilk_model")
train(records, roots, out, epochs=4, batch=6, workers=2, cache="/tmp/siddet_egitim_videolari")"""),
        cell("markdown", """Tur sonuçları ve her videonun puanı `validation_*.json` dosyalarına yazılır. `best.pt` seçilen modeli ve eşiği, `last.pt` son turun ağırlıklarını ve optimizasyon durumunu içerir. Çıktıları saklamak için çalışmayı **Save Version** ile kaydedin. Yeni oturumda devam etmek için kaydedilen `ilk_model` klasörünü eğitim hücresini çalıştırmadan önce aynı çıktı yoluna geri kopyalayın."""),
        cell("code", """reports = sorted(out.glob("validation_*.json"))
for file in reports:
    r = json.loads(file.read_text())
    print(r["epoch"], r["threshold"], r["validation"])
best = max((json.loads(p.read_text()) for p in reports), key=lambda r: r["validation"]["f1"])
print("Seçilen tur", best["epoch"], "alarm eşiği", best["threshold"])
for source, values in best["by_source"].items():
    print(source, values)
print("UBI kapalı alan / sabit kamera", best["ubi_indoor_fixed"])""")
    ]
    cells[2]["metadata"]["jupyter"] = {"source_hidden": True}
    nb = dict(cells=cells, metadata=dict(kernelspec=dict(display_name="Python 3", name="python3", language="python"),
                                         language_info=dict(name="python")),
              nbformat=4, nbformat_minor=4)
    (HERE / "kaggle_ilk_egitim.ipynb").write_bytes(json.dumps(nb, ensure_ascii=False, indent=1).encode())


if __name__ == "__main__":
    build()
