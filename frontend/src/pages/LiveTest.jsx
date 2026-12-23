import React, { useEffect, useMemo, useState } from "react";
import { Link } from "react-router-dom";
import { api } from "../api/client";
import { scenarios, summary, goal, exportText } from "../components/trials";
import { useLiveTest } from "../components/useLiveTest";

const display = { TP: "Yakalandı", TN: "Doğru normal", FP: "Yanlış alarm", FN: "Kaçırıldı", INVALID: "Geçersiz" };
const pct = n => n == null ? "—" : "%" + n.toLocaleString("tr-TR", { maximumFractionDigits: 1 });
const secs = ms => ms == null ? "—" : (ms / 1000).toFixed(2).replace(".", ",") + " sn";
const clock = ms => new Date(Math.max(0, ms)).toISOString().slice(11, 19);
const field = "w-full text-sm bg-ink-700 border border-white/10 rounded-lg px-3 py-2.5 disabled:opacity-60";
const note = "text-xs leading-relaxed text-slate-400";

function download(rows, format) {
  const link = document.createElement("a");
  const blob = new Blob([exportText(rows, format)], {
    type: format === "json" ? "application/json" : "text/csv;charset=utf-8",
  });
  link.href = URL.createObjectURL(blob);
  link.download = "canli-test-" + Date.now() + "." + format;
  link.click();
  setTimeout(() => URL.revokeObjectURL(link.href), 5000);
}

function Metric({ label, value }) {
  return <div className="rounded-xl bg-ink-700 p-3">
    <div className={note}>{label}</div>
    <div className="text-lg font-semibold tabular-nums">{value}</div>
  </div>;
}

export default function LiveTest() {
  const test = useLiveTest();
  const { live, current, connected, rows, now, stale } = test;
  const [cameras, setCameras] = useState(null);
  const [cameraId, setCamera] = useState(rows[0]?.cameraId || "");
  const [regional, setRegional] = useState(Boolean(rows[0]?.regional));
  const [scenarioId, setScenario] = useState(0);
  const [error, setError] = useState("");
  const stats = useMemo(() => summary(rows), [rows]);
  const scenario = scenarios[scenarioId];
  const result = live?.result;
  const latest = rows[rows.length - 1];
  const alert = !stale && result?.has_attacker;
  const score = !stale && result && !result.warming ? 100 * result.scene_threat : null;
  const status = !connected ? "Bağlı değil" : !live ? "Bağlanıyor…" : stale ? "Akış durdu"
    : result.warming ? "Kare toplanıyor" : alert ? "Alarm" : test.settling ? "Yeni kareler bekleniyor" : "Hazır";
  const pending = stats.done.findIndex((n, i) => n < scenarios[i].target);

  useEffect(() => {
    api.listCameras().then(data => {
      const options = data.filter(c => c.is_active && c.source !== "demo");
      setCameras(options);
      setCamera(prev => prev || options[0]?.id || "");
    }).catch(() => setError("Kamera listesine erişilemedi. Sunucuyu kontrol edin."));
  }, []);

  return (
    <div className="p-5 xl:p-8 space-y-5 max-w-[1600px] mx-auto">
      <header className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h1 className="text-2xl font-bold">Canlı Test</h1>
          <p className="text-sm text-slate-400">R3D-18 · Görüntüler ve alarmlar olay geçmişine kaydedilmez.</p>
        </div>
        <div className="flex gap-2 text-sm">
          {["csv", "json"].map(fmt => <button key={fmt} className="btn-ghost" disabled={!rows.length || !!current}
            onClick={() => download(rows, fmt)}>{fmt.toUpperCase()} indir</button>)}
          <button className="btn-ghost" disabled={!!current || !rows.length} onClick={() => {
            if (window.confirm("Bu sekmedeki tüm sonuçlar silinecek. Önce indirdiğinizden emin olun. Yeni oturum açılsın mı?")) {
              test.reset();
              setScenario(0);
              setCamera(cameras?.[0]?.id || "");
            }
          }}>Yeni oturum</button>
        </div>
      </header>
      <details className="card px-4 py-3 text-sm">
        <summary className="cursor-pointer text-blue-300">Kamera olmadan otomatik video testi</summary>
        <p className="mt-2 text-slate-300 leading-relaxed">
          Proje klasöründeki <strong>video_test.bat</strong> dosyasına çift tıklayın.
          Bölgesel deneme için <strong>bolgesel_test.bat</strong> dosyasını kullanın.
          Program video-testleri/liste.csv içindeki klipleri gerçek hızda oynatır.
          Denemeleri tek tek işaretlemeniz gerekmez. İşlem bitince ayrı bir rapor açılır.
          Sonuçları video-testleri klasöründeki tarihli dizinde bulabilirsiniz.
        </p>
      </details>
      {(test.message || test.warning || error) && <p role="status" className="text-sm text-amber-300">
        {[error, test.warning, test.message].filter(Boolean).join(" ")}
      </p>}
      <div className="grid xl:grid-cols-5 gap-5 items-start">
        <section className="card xl:col-span-3 overflow-hidden">
          <div className="flex items-center gap-2 p-3">
            <select aria-label="Test kamerası" className={field + " min-w-0"} value={cameraId}
              disabled={connected || rows.length > 0} onChange={e => setCamera(Number(e.target.value))}>
              {!cameras?.length && <option value="">Kamera seçin</option>}
              {cameras?.map(c => <option key={c.id} value={c.id}>{c.name}</option>)}
            </select>
            <button className="btn-ghost text-sm shrink-0" disabled={!connected && !cameras?.some(c => c.id === cameraId)}
              onClick={() => connected ? test.stop() : test.connect(cameraId, regional)}>
              {connected ? "Bağlantıyı kes" : "Bağlan"}
            </button>
          </div>
          <div className="px-4 pb-3 space-y-1">
            <label className="inline-flex items-center gap-2 text-sm font-medium">
              <input type="checkbox" className="h-4 w-4 accent-blue-500" checked={regional}
                onChange={e => setRegional(e.target.checked)} disabled={connected || rows.length > 0} />
              Bölgesel analiz · Deneysel
            </label>
            <p className={note}>{regional
              ? "Aynı kameradan dört görünüm. Alarm için aynı anda en az iki skor eşiğe ulaşmalı."
              : "Yalnızca tam kare değerlendirilir."}
              {rows.length > 0 && " Yöntemi değiştirmek için yeni oturum açın."}</p>
          </div>
          <div className="bg-black aspect-video grid place-items-center relative">
            {live && !stale ? <img className="absolute inset-0 w-full h-full object-contain"
              alt="Canlı test görüntüsü" src={"data:image/jpeg;base64," + live.image} /> :
              <div className="text-center text-sm text-slate-400 p-6">
                {cameras?.length === 0 ? <Link className="text-blue-300 underline" to="/cameras">Önce etkin bir kamera ekleyin</Link>
                  : connected ? status : "Önizleme için kamerayı seçip bağlanın."}
              </div>}
            <span className={"absolute bottom-3 left-3 badge " + (alert ? "bg-red-600" : "bg-ink-800/95")}>
              {live?.meta.sourceKind === "replay" ? "Kayıt · " : ""}{status}
            </span>
            {live && <span className="absolute top-3 right-3 badge bg-black/75 tabular-nums">{clock((stale ? live.time : now) - live.since)}</span>}
          </div>
          <div className="p-4 space-y-3">
            <div className="flex justify-between text-sm">
              <span>{regional ? "İkinci en yüksek skor" : "Sahne skoru"} <strong>{pct(score)}</strong></span>
              <span className="text-slate-400">{live ? "Eşik " + pct(100 * live.meta.threshold) + " · " + live.meta.windows + " pencere" : "R3D-18"}</span>
            </div>
            <div className="h-1.5 bg-ink-600 rounded-full relative">
              <div className={"h-full rounded-full " + (alert ? "bg-threat" : "bg-accent")} style={{ width: (score || 0) + "%" }} />
              {live && <span className="absolute -top-1 h-3.5 w-0.5 bg-white" style={{ left: (100 * live.meta.threshold) + "%" }} />}
            </div>
            {regional && <div className="grid grid-cols-4 gap-2" aria-label="Görüntü bölgeleri">
              {[["full", "Tam kare"], ["left", "Sol"], ["center", "Orta"], ["right", "Sağ"]].map(([key, label]) => {
                const value = stale ? null : live?.views?.[key];
                const over = value != null && value >= live.meta.threshold;
                return <div key={key} className={"rounded-lg p-2 text-center text-sm " +
                  (over ? "bg-amber-500/15 text-amber-300" : "bg-ink-700 text-slate-300")}>
                  <div>{label}</div>
                  <strong>{value == null ? "—" : pct(100 * value)}</strong>
                </div>;
              })}
            </div>}
            <div className="grid grid-cols-4 gap-2">
              <Metric label="Akış FPS" value={stale ? "—" : live?.fps?.toFixed(1) ?? "—"} />
              {["cpu", "gpu", "ram"].map(k => <Metric key={k} label={k.toUpperCase()} value={pct(stale ? null : live?.host?.[k])} />)}
            </div>
            <p className={note}>FPS son 3 saniyede tarayıcıya ulaşan kareleri gösterir. Yüzdeler sunucunun toplam kullanımıdır. Okunamayan değerler boş kalır.</p>
          </div>
        </section>
        <section className="card xl:col-span-2 p-5 space-y-4">
          <div className="flex items-center justify-between">
            <h2 className="font-semibold">Senaryo planı</h2>
            <span className="text-sm text-blue-300 tabular-nums">{stats.progress} / {goal} tekrar</span>
          </div>
          <div className="rounded-full h-1.5 bg-ink-600">
            <div className="h-full rounded-full bg-blue-400" style={{ width: (100 * stats.progress / goal) + "%" }} />
          </div>
          <div className="flex gap-2">
            {[false, true].map(p => <button key={String(p)} disabled={!!current}
              className={"text-sm flex-1 " + (scenario.positive === p ? "btn-primary" : "btn-ghost")}
              onClick={() => setScenario((scenarios.find(s => s.positive === p && stats.done[s.id] < s.target)
                || scenarios.find(s => s.positive === p)).id)}>{p ? "Kavga" : "Normal"} · {p ? stats.TP + stats.FN : stats.TN + stats.FP}</button>)}
          </div>
          <select className={field} aria-label="Senaryo" disabled={!!current} value={scenarioId} onChange={e => setScenario(Number(e.target.value))}>
            {scenarios.filter(s => s.positive === scenario.positive).map(s =>
              <option value={s.id} key={s.id}>{s.name} ({stats.done[s.id]}/{s.target})</option>)}
          </select>
          <p className={note}>Hareketin başlangıcını ve bitişini bir gözlemci işaretlesin. Her tekrardan önce “Hazır” yazısını bekleyin. Yalnızca rızaya dayalı, temassız canlandırma yapın.</p>
          {current ? <div className="space-y-2">
            <div className="text-sm text-amber-300 flex justify-between">Ölçülüyor <strong>{secs(now - current.start)}</strong></div>
            <button className="btn-primary w-full" onClick={() => test.finish()}>Denemeyi bitir</button>
            <button className="btn-ghost w-full text-sm" onClick={() => test.finish("Gözlemci iptal etti")}>Geçersiz say</button>
          </div> : <button className="btn-primary w-full" disabled={!test.canBegin} onClick={() => test.begin(scenario)}>
            Denemeyi başlat</button>}
          {pending !== -1 && pending !== scenarioId && !current &&
            <button className="text-sm text-blue-300" onClick={() => setScenario(pending)}>Sıradaki eksik tekrar → {scenarios[pending].name}</button>}
          {latest && <p className="rounded-lg p-3 bg-ink-700 text-sm">
            Son deneme · {latest.scenario}<br />
            <strong className={["TP","TN"].includes(latest.outcome) ? "text-green-400" : "text-amber-300"}>
              {display[latest.outcome]}</strong> {latest.reason || (latest.firstAlarmMs != null && " · " + secs(latest.firstAlarmMs))}
          </p>}
          <div className="grid grid-cols-2 gap-2">
            <Metric label="Doğruluk" value={pct(stats.accuracyPct)} />
            <Metric label="Kavga yakalama" value={pct(stats.recallPct)} />
            <Metric label="Yanlış alarm oranı" value={pct(stats.falsePositivePct)} />
            <Metric label="Medyan gecikme" value={secs(stats.medianDelayMs)} />
          </div>
          <p className={note}>Gecikme, gözlemcinin başlangıç işaretinden tarayıcıya gelen ilk alarma kadar ölçülür. Sadece yakalanan kavgalar hesaba katılır.</p>
        </section>
      </div>
      <div className="grid xl:grid-cols-5 gap-5">
        <section className="card p-5 xl:col-span-2 space-y-3">
          <h2 className="font-semibold">Karışıklık matrisi</h2>
          <table className="text-sm text-center w-full leading-9">
            <thead className="text-slate-400"><tr><th className="text-left">Gerçek</th><th>Alarm</th><th>Alarm yok</th></tr></thead>
            <tbody>
              <tr><td className="text-left">Kavga</td><td className="bg-green-500/10 text-green-300">{stats.TP}</td><td className="bg-red-500/10 text-red-300">{stats.FN}</td></tr>
              <tr><td className="text-left">Normal</td><td className="bg-red-500/10 text-red-300">{stats.FP}</td><td className="bg-green-500/10 text-green-300">{stats.TN}</td></tr>
            </tbody>
          </table>
          <div className="text-sm">F1 {pct(stats.f1Pct)} · Ortalama FPS {stats.fps ?? "—"} · p95 {secs(stats.p95DelayMs)}</div>
          <p className={note}>Tekrar hedefini aşan geçerli denemeler de ölçümlere katılır. Geçersiz denemeler hariç tutulur.</p>
        </section>
        <section className="card p-5 xl:col-span-3 min-w-0">
          <h2 className="font-semibold mb-3">Denemeler · {stats.total} geçerli · {stats.invalid} geçersiz</h2>
          <div className="overflow-auto max-h-56">
            <table className="text-sm text-left w-full whitespace-nowrap">
              <thead className="text-slate-400"><tr>{["Senaryo", "Sonuç", "İlk alarm", "Süre", "FPS"].map(x => <th key={x} className="pb-2 pr-3">{x}</th>)}</tr></thead>
              <tbody>{rows.slice().reverse().map((row, i) => <tr key={rows.length-i} className="border-t border-white/5">
                <td className="py-2 pr-3">{row.scenario}</td><td title={row.reason} className="pr-3">{display[row.outcome]}</td>
                <td className="pr-3">{secs(row.firstAlarmMs)}</td><td className="pr-3">{secs(row.durationMs)}</td><td>{row.fps ?? "—"}</td>
              </tr>)}</tbody>
            </table>
          </div>
          <p className={note + " mt-4"}>Sonuçlar bu sekmede tutulur. Kapatmadan önce CSV veya ayrıntılı JSON indirin. Kayıt oynatmayı ve kamera deneyini ayrı oturumlarda yapın.</p>
        </section>
      </div>
    </div>
  );
}
