import React, { useEffect, useRef, useState } from "react";
import {
  ResponsiveContainer,
  BarChart,
  Bar,
  XAxis,
  YAxis,
  Tooltip,
  CartesianGrid,
  Cell,
  ReferenceLine,
} from "recharts";
import { api } from "../api/client";

const LABEL_COLORS = {
  attacker: "#ef4444",
  suspicious: "#f59e0b",
  normal: "#22c55e",
};

export default function VideoAnalysis() {
  const [file, setFile] = useState(null);
  const [busy, setBusy] = useState(false);
  const [result, setResult] = useState(null);
  const [error, setError] = useState(null);
  const [mode, setMode] = useState("standard");
  const [preview, setPreview] = useState("");
  const [previewError, setPreviewError] = useState(false);
  const player = useRef(null);
  useEffect(() => {
    setPreviewError(false);
    if (!file) { setPreview(""); return; }
    const url = URL.createObjectURL(file);
    setPreview(url);
    return () => URL.revokeObjectURL(url);
  }, [file]);

  const alarmThreshold = result?.threshold ?? 0.8;

  const run = async () => {
    if (!file) return;
    setBusy(true);
    setError(null);
    setResult(null);
    try {
      setResult(await api.analyzeVideo(file, null, mode));
    } catch (e) {
      setError(e.message);
    } finally {
      setBusy(false);
    }
  };

  return (
    <div className="p-8 space-y-6 max-w-4xl">
      <header>
        <h1 className="text-2xl font-bold">Video Analizi</h1>
        <p className="text-slate-400 text-sm">
          Bir video yükleyip analiz yöntemini seçin.
        </p>
      </header>

      <div className="card p-8">
        <label className="block border-2 border-dashed border-white/10 rounded-xl p-10 text-center cursor-pointer hover:border-accent/50 transition-colors">
          <input
            type="file"
            accept="video/*"
            className="hidden"
            disabled={busy}
            onChange={(e) => { setFile(e.target.files[0]); setResult(null); setError(null); }}
          />
          <div className="text-4xl mb-2">⤴</div>
          <p className="text-sm text-slate-300">
            {file ? file.name : "Video dosyası seçmek için tıklayın"}
          </p>
          <p className="text-xs text-slate-500 mt-1">MP4, AVI, MOV…</p>
        </label>
        <label className="block mt-4 text-sm">
          Analiz yöntemi
          <select className="block mt-1 w-full rounded bg-ink-700 p-2"
            value={mode} disabled={busy}
            onChange={e => { setMode(e.target.value); setResult(null); setError(null); setPreviewError(false); }}>
            <option value="standard">Standart analiz</option>
            <option value="indoor">Kapalı alan · Sabit kamera (R3D-18)</option>
            <option value="review">Modelden bağımsız etiketleme</option>
          </select>
        </label>

        {mode === "review" ? (file && preview && <div key={preview} className="mt-4 space-y-3">
          <video ref={player} src={preview} controls preload="metadata" className="w-full rounded-lg"
            onError={() => setPreviewError(true)} />
          {previewError ? <p>Tarayıcı bu video biçimini oynatamıyor.</p>
            : <EventReview player={player} file={file} independent />}
        </div>) : <button
          onClick={run}
          disabled={!file || busy}
          className="btn-primary w-full mt-4"
        >
          {busy ? "Analiz ediliyor… (bu işlem sürebilir)" : "Analizi Başlat"}
        </button>}

        {error && (
          <p className="mt-4 text-sm text-threat bg-threat/10 rounded-lg px-4 py-3">
            Hata: {error}
          </p>
        )}

        {result && (
          <div className="mt-6 space-y-4">
            <div
              className={`rounded-xl px-5 py-4 ${
                result.attacker_frames
                  ? "bg-threat/15 border border-threat/30"
                  : "bg-safe/15 border border-safe/30"
              }`}
            >
              <p className="text-lg font-bold">
                {result.attacker_frames ? "⚠ " : "✓ "}
                {result.verdict}
              </p>
              <p className="text-sm text-slate-400">{result.filename}</p>
              {result.model && <p className="text-sm text-slate-400">
                {result.model} · Alarm eşiği {result.threshold.toLocaleString("tr-TR")}
              </p>}
            </div>
            <div className="grid grid-cols-2 sm:grid-cols-4 gap-3 text-center">
              <Metric k={result.unit === "pencere" ? "Taranan pencere" : "İşlenen kare"} v={result.processed_frames} />
              <Metric k={result.unit === "pencere" ? "Alarm verilen pencere" : "Alarm verilen kare"} v={result.attacker_frames} />
              <Metric k={result.model ? "En yüksek model skoru" : "Maks. tehdit"} v={`${Math.round(result.max_threat_score * 100)}%`} />
              {result.intervals
                ? <Metric k="Alarm aralığı" v={result.intervals.length} />
                : <Metric k="Oluşan Uyarı" v={result.alerts_created} />}
            </div>

            {/* Pencere-pencere skor grafiği */}
            {result.windows && result.windows.length > 0 && (
              <div className="card p-5 mt-4">
                <h3 className="font-semibold mb-1">Pencere Bazlı Tehdit Skoru</h3>
                <p className="text-xs text-slate-500 mb-4">
                  Her çubuk ~5 saniyelik bir analiz penceresini temsil eder.
                  Kırmızı çizgi alarm eşiğini (%{Math.round(alarmThreshold * 100)}) gösterir.
                </p>
                <ResponsiveContainer width="100%" height={220}>
                  <BarChart data={result.windows}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#1e2740" />
                    <XAxis dataKey="window" stroke="#64748b" fontSize={11} label={{ value: "Pencere", position: "insideBottom", offset: -2, fontSize: 10, fill: "#64748b" }} />
                    <YAxis stroke="#64748b" fontSize={11} domain={[0, 1]} tickFormatter={(v) => `${Math.round(v * 100)}%`} />
                    <Tooltip
                      contentStyle={{
                        background: "#0f1522",
                        border: "1px solid #1e2740",
                        borderRadius: 12,
                      }}
                      formatter={(v) => [`${(v * 100).toFixed(1)}%`, "Skor"]}
                      labelFormatter={(l) => `Pencere ${l}`}
                    />
                    <ReferenceLine y={alarmThreshold} stroke="#ef4444" strokeDasharray="5 3" strokeWidth={1.5} label={{ value: "Eşik %" + Math.round(alarmThreshold * 100), position: "right", fontSize: 10, fill: "#ef4444" }} />
                    <Bar dataKey="score" name="Tehdit Skoru" radius={[4, 4, 0, 0]}>
                      {result.windows.map((w, i) => (
                        <Cell key={i} fill={LABEL_COLORS[w.label] || "#64748b"} />
                      ))}
                    </Bar>
                  </BarChart>
                </ResponsiveContainer>
              </div>
            )}
            {result.intervals && preview && <div className="space-y-3">
              <video ref={player} src={preview} controls preload="metadata" className="w-full rounded-lg"
                onError={() => setPreviewError(true)} />
              {previewError && <p className="text-sm text-slate-400">Tarayıcı bu video biçimini oynatamıyor.</p>}
              {result.first_alert_window && <section className="space-y-1 rounded-lg bg-ink-700 p-3">
                <h2 className="font-semibold">İlk uyarı penceresi</h2>
                <button className="underline" disabled={previewError}
                  onClick={() => { player.current.currentTime = result.first_alert_window.start_s; }}>
                  {result.first_alert_window.start_s.toLocaleString("tr-TR")}–{result.first_alert_window.end_s.toLocaleString("tr-TR")} sn
                </button>
                <p className="text-sm text-slate-400">Model bu aralıktaki kareleri birlikte değerlendirerek ilk kez alarm eşiğini aştı.</p>
              </section>}
              {result.estimated_events?.length > 0 && <section className="space-y-2 rounded-lg bg-ink-700 p-3">
                <h2 className="font-semibold">Tahmini olay zamanları</h2>
                <p className="text-sm text-slate-400">Bu deneysel tahmin, komşu pencerelerin skorlarını da kullanır. Görüntüyü kontrol etmek için aralığa tıklayın.</p>
                <ul className="space-y-1">{result.estimated_events.map(event =>
                  <li key={event.start_frame} className="flex flex-wrap items-center gap-4 text-sm">
                    <button className="underline" disabled={previewError} onClick={() => { player.current.currentTime = event.start_s; }}>
                      {event.start_s.toLocaleString("tr-TR")}–{event.end_s.toLocaleString("tr-TR")} sn
                    </button>
                    {event.reaches_video_end && <span className="text-slate-300">Tahmin kayıt sonuna ulaşıyor.</span>}
                    <button className="text-slate-400 underline" disabled={previewError} onClick={() => { player.current.currentTime = event.peak_s; }}>
                      En güçlü pencerenin ortası {event.peak_s.toLocaleString("tr-TR")} sn
                    </button>
                  </li>)}</ul>
              </section>}
              {!previewError && <EventReview player={player} file={file} />}
              {result.intervals.length > 0 && <h2 className="font-semibold">Alarm verilen zamanlar</h2>}
              {result.intervals.map(({ start_s, end_s, peak_score }) => (
                <button key={start_s} disabled={previewError} className="block text-sm text-left underline disabled:no-underline"
                  onClick={() => { if (player.current) player.current.currentTime = start_s; }}>
                  {start_s.toLocaleString("tr-TR")}–{end_s.toLocaleString("tr-TR")} saniye ·
                  en yüksek skor %{Math.round(peak_score * 100)}
                </button>
              ))}
            </div>}
          </div>
        )}
      </div>
    </div>
  );
}

function EventReview({ player, file, independent = false }) {
  const [start, setStart] = useState(null);
  const [marks, setMarks] = useState([]);
  const [message, setMessage] = useState("");
  const [normal, setNormal] = useState(false);
  function mark(isStart) {
    const el = player.current;
    if (!el || el.readyState < 2 || el.seeking) {
      setMessage("Video karesi yüklendikten sonra tekrar deneyin.");
      return;
    }
    el.pause();
    const time = Number(el.currentTime.toFixed(3));
    if (isStart) {
      setNormal(false);
      setStart(time);
    } else {
      if (start === null || time <= start) {
        setMessage("Bitiş için başlangıçtan sonraki bir anı seçin.");
        return;
      }
      if (marks.some(m => start < m.end_s && time > m.start_s)) {
        setMessage("Seçilen aralık önceki bir işaretle örtüşüyor.");
        return;
      }
      setMarks([...marks, { start_s: start, end_s: time }]);
      setStart(null);
    }
    setMessage("");
  }
  function download() {
    const payload = { video: file.name, size_bytes: file.size, source: "manual_review",
      model_output_visible: !independent, coverage: normal ? "whole_video_reviewed_normal" : "selected_intervals",
      unit: "seconds", intervals: [...marks].sort((a, b) => a.start_s - b.start_s) };
    const url = URL.createObjectURL(new Blob([JSON.stringify(payload, null, 2)], { type: "application/json" }));
    const link = document.createElement("a");
    link.href = url;
    link.download = file.name + ".olaylar.json";
    link.click();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  }
  return <details open={independent || undefined} className="rounded-lg bg-ink-700 p-3 text-sm">
    <summary className="cursor-pointer font-semibold">Olay zamanını elle işaretle</summary>
    <p className="my-2 text-slate-400">Videoda olayın başladığı ve bittiği kareleri seçin. İşaretlerinizi dosya olarak indirebilirsiniz.</p>
    <div className="flex flex-wrap gap-4">
      <button className="underline" onClick={() => mark(true)}>Başlangıcı işaretle</button>
      <button className="underline disabled:opacity-50" disabled={start === null} onClick={() => mark(false)}>Bitişi işaretle</button>
    </div>
    {start !== null && <p>Seçilen başlangıç {start.toLocaleString("tr-TR")} sn</p>}
    {start !== null && <button className="underline" onClick={() => { setStart(null); setMessage(""); }}>Başlangıcı iptal et</button>}
    {message && <p role="status">{message}</p>}
    {marks.map((m, i) => <div key={i} className="mt-1 flex gap-4">
      <span>{m.start_s.toLocaleString("tr-TR")}–{m.end_s.toLocaleString("tr-TR")} sn</span>
      <button className="underline" onClick={() => setMarks(marks.filter((_, j) => i !== j))}>Kaldır</button>
    </div>)}
    {independent && marks.length === 0 && start === null && <label className="mt-3 flex items-center gap-2">
      <input type="checkbox" checked={normal} onChange={e => setNormal(e.target.checked)} />
      Videonun tamamını izledim ve şiddet olayı görmedim.
    </label>}
    {(marks.length > 0 || normal) && start === null &&
      <button className="mt-2 underline" onClick={download}>{normal ? "Normal video etiketini indir" : "İşaretlenen zamanları indir"}</button>}
  </details>;
}

function Metric({ k, v }) {
  return (
    <div className="bg-ink-700 rounded-lg py-3">
      <p className="text-2xl font-bold">{v}</p>
      <p className="text-xs text-slate-500">{k}</p>
    </div>
  );
}

