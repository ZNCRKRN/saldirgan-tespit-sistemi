"""Portable, offline report. User-supplied metadata is always escaped."""
from html import escape
from urllib.parse import quote
from statistics import mean


def number(value, digits=1):
    if value is None:
        return "—"
    return f"{value:.{digits}f}".replace(".", ",")


def pct(value):
    return "%" + number(value) if value is not None else "—"


def delay(value):
    return number(value, 2) + " sn" if value is not None else "—"


def table(headers, rows):
    head = "".join(f"<th>{h}</th>" for h in headers)
    body = "".join("<tr>" + "".join(f"<td>{cell}</td>" for cell in cells) + "</tr>" for cells in rows)
    return f'<div class="scroll"><table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>'


def bar(value):
    return f'<span class="bar"><i style="width:{value or 0}%"></i></span> {pct(value)}'


def metrics(stats):
    cards = [
        ("Doğruluk", pct(stats["accuracy"]), f'{stats["tp"]+stats["tn"]} / {stats["valid"]} doğru'),
        ("Kavga yakalama", pct(stats["recall"]), f'{stats["tp"]} bulundu · {stats["fn"]} kaçtı'),
        ("Yanlış alarm oranı", pct(stats["false_positive_rate"]), f'{stats["fp"]} normal klipte alarm'),
        ("Medyan kare hızı", number(stats["median_fps"], 3), f'{stats["low_fps"]} klip 10 FPS altında'),
    ]
    return "".join(f'<article>{label}<b>{value}</b><small>{detail}</small></article>'
                   for label, value, detail in cards)


def format_rows(records):
    names = {"TP": "Kavga yakalandı", "TN": "Doğru normal", "FP": "Yanlış alarm",
             "FN": "Kavga kaçtı", "INVALID": "Geçersiz"}
    for r in records:
        verdict = r["outcome"]
        video = escape(r["id"])
        if r["file"].lower().endswith((".avi", ".mp4", ".mov", ".mkv")):
            video = f'<a href="../{quote(r["file"], safe="")}" target="_blank" rel="noopener">{video}</a>'
        badge = f'<span class="{verdict}">{names[verdict]}</span>'
        first = (r.get("onsets_s") or [None])[0]
        yield [video, escape(r["category"]), badge, pct(None if "peak" not in r else 100*r["peak"]),
               number(r.get("fps"), 3), delay(first), delay(r.get("delay_s"))]


def paired_section(main):
    paired = [r for r in main if "full_alarm" in r and not r.get("error")]
    if not paired:
        return ""
    rows = []
    for field, label in [("full_alarm", "Tam kare"), ("alarm", "Bölgesel")]:
        tp = sum(bool(r["label"]) and r[field] for r in paired)
        fn = sum(bool(r["label"]) and not r[field] for r in paired)
        fp = sum(not r["label"] and r[field] for r in paired)
        tn = len(paired) - tp - fn - fp
        rows.append([label, tp, fn, fp, tn, pct(100*(tp+tn)/len(paired))])
    scores = table(["Yöntem", "Yakalanan kavga", "Kaçan kavga", "Yanlış alarm", "Doğru normal", "Doğruluk"], rows)
    changed = [r for r in paired if r["full_alarm"] != r["alarm"]]
    def codes(correct):
        return ", ".join(escape(r["id"]) for r in changed
                         if (r["alarm"] == bool(r["label"])) == correct) or "—"
    return f"""<section><h2>Aynı karelerde iki karar</h2>{scores}
    <p>Doğruya dönen klipler · {codes(True)}</p><p>Yanlışa dönen klipler · {codes(False)}</p>
    <small>Tam kare skoru aynı çalıştırmada alındı. Bölgesel karar için tam kare, sol, orta ve sağ
    görünümlerden en az ikisi aynı pencerede eşiğe ulaşmalıdır. Dört görünüm tek kameraya aittir.
    Tablodaki hız, dört görünümün birlikte işlendiği akışa aittir.</small></section>"""


def render(data):
    rows = data["records"]
    main = [r for r in rows if not r["previous"]]
    control = [r for r in rows if r["previous"]]
    stats = data["primary"]
    timed = data["control"]
    categories = table(["Grup", "Geçerli", "Doğru", "Kaçan kavga", "Yanlış alarm", "Doğruluk"],
        ([escape(k), s["valid"], s["tp"]+s["tn"], s["fn"], s["fp"], bar(s["accuracy"])]
         for k,s in data["categories"].items()))
    matrix = table(["Gerçek sınıf", "Alarm", "Alarm yok"],
                   [["Kavga", stats["tp"], stats["fn"]], ["Normal",stats["fp"],stats["tn"]]])
    headers = ["Klip", "Grup", "Karar", "En yüksek skor", "FPS", "İlk alarm", "Gecikme"]
    wrong = [r for r in main if r["outcome"] in ("FP","FN","INVALID")]
    errors = table(headers, format_rows(wrong)) if wrong else "<p>Bu grupta hatalı karar yok.</p>"
    sensors = []
    for key in ["cpu", "gpu", "ram"]:
        readings = [s["host"][key] for r in main for s in r.get("samples", [])
                    if s["host"] and s["host"].get(key) is not None]
        sensors.append(key.upper() + " " + pct(mean(readings) if readings else None))
    valid = next((r for r in rows if r.get("threshold") is not None), {})
    settings = f'Eşik {number(valid.get("threshold"), 2)} · {valid.get("windows", "—")} pencere'
    if data["protocol"].get("regional"):
        settings += " · Bölgesel analiz (4 görüntüden en az 2 onay)"
    progress = f'{data["processed"]} / {data["planned"]} işlendi'
    status = "Tamamlandı" if data["processed"] == data["planned"] else "Ara sonuç"
    auxiliary = ""
    if control:
        auxiliary = f"""<section><h2>Kontrol grubu · ana hesaba katılmaz</h2>
        <p>{timed['valid']} geçerli, {timed['invalid']} geçersiz klip. Zaman etiketi bulunan {timed['timed']}
        olayın {timed['timed_hits']} tanesinde olay sürerken yeni alarm başladı.
        Medyan gecikme <strong>{delay(timed['median_delay_s'])}</strong>.
        {timed['overlaps']} olayda en az bir alarm karesi etiketle örtüştü.</p>
        {table(headers, format_rows(control))}</section>"""
    groups = len({r["group"] for r in main})
    return f"""<!doctype html><html lang="tr"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>Canlı akış deneyi · R3D-18</title>
<style>
*{{box-sizing:border-box}}body{{margin:0 auto;max-width:1120px;padding:30px 22px;background:#f2f6fa;color:#15283f;font:15px/1.5 "Segoe UI",sans-serif;font-variant-numeric:tabular-nums}}
header{{background:#10273f;color:#fff;border-radius:17px;padding:25px 28px}}header small{{color:#91e4d4;letter-spacing:1px}}
h1,h2,p{{margin:6px 0}}h1{{font-size:29px}}h2{{font-size:18px;margin-bottom:10px}}p{{line-height:1.6}}
section,article{{border:1px solid #dce4ed;background:white;padding:19px;border-radius:14px;min-width:0}}
section,.grid,.split{{margin-top:16px}}.grid,.split{{display:grid;grid-template-columns:repeat(4,1fr);gap:12px}}
.split{{grid-template-columns:1fr 1fr}}.split section{{margin:0}}b{{display:block;font-size:29px;color:#00665f}}
small{{color:#435c72}}.scroll{{overflow-x:auto}}table{{width:100%;border-collapse:collapse;white-space:nowrap;font-size:14px}}
th,td{{text-align:right;padding:9px 10px;border-bottom:1px solid #e7edf3}}th:first-child,td:first-child{{text-align:left}}
th{{color:#45627c;font-weight:600;background:#f1f6fb}}.bar{{display:inline-block;width:82px;height:7px;background:#ebeff5;border-radius:6px;overflow:hidden;text-align:left;margin-right:6px}}
i{{display:block;height:100%;background:#008478}}.TP,.TN{{color:#00665f}}.FP,.FN,.INVALID{{color:#b33722;font-weight:600}}
summary,a{{color:#155ba0;font-weight:600;cursor:pointer}}footer{{padding:16px 0;color:#425870}}
@media(max-width:800px){{.grid{{grid-template-columns:1fr 1fr}}.split{{grid-template-columns:1fr}}}}
@media print{{body{{padding:0}}section,article,tr{{break-inside:avoid}}.scroll{{overflow:visible}}td,th{{font-size:11px;padding:5px}}}}
</style><header><small>R3D-18 &nbsp; / &nbsp; 1× OYNATMA &nbsp; / &nbsp; {status} · {progress}</small>
<h1>Kayıtlı videolarla canlı akış testi</h1>
<div>{settings} · Ana listede {len(main)} klip, {groups} kaynak grubu · {stats['invalid']} geçersiz deneme</div></header>
<div class="grid">{metrics(stats)}</div>
{paired_section(main)}
<section><h2>Senaryoya göre sonuçlar</h2>{categories}</section>
<div class="split"><section><h2>Karışıklık matrisi</h2>{matrix}
<p>Kesinlik {pct(stats["precision"])} · F1 {pct(stats["f1"])}</p></section>
<section><h2>Akış kalitesi</h2><p>En uzun kare aralığı {delay(stats["max_gap_s"])}.
Hız, yerel WebSocket istemcisine ulaşan karelerden hesaplandı.</p>
<p>{" · ".join(sensors)}</p><small>Kareler üzerinden ortalama sistem yükü. Ölçülemeyen sensörler boş kalır.</small></section></div>
<section><h2>İncelenecek kararlar · {len(wrong)}</h2>{errors}
<p><small>Klip kodları yerel videolara bağlanır. Tüm dosyaları aynı klasör düzeninde tutun.</small></p></section>
{auxiliary}
<section><details><summary>Ana listedeki {len(main)} kararın tamamı</summary>{table(headers,format_rows(main))}</details></section>
<footer>Bu ölçüm, kayıtları gerçek hızında oynatan yerel bir testtir. Aynı klipte en az bir alarm pozitif karar sayılır.
İlk alarm klibin başına göredir. Gecikme yalnızca zaman etiketi olan olaylarda, başlangıçtan olay içindeki ilk yeni alarma
kadar kaynak zamanıyla ölçülür. Etiket bulunmadığında veya olay kaçırıldığında gecikme boş kalır.
Bu sonuçlar fiziksel kamerada saha başarısını göstermez.</footer></html>"""
