import React, { useEffect, useRef, useState } from "react";
import { api } from "../api/client";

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
    if (!file) return;
    const url = URL.createObjectURL(file);
    setPreview(url);
    return () => URL.revokeObjectURL(url);
  }, [file]);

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
    <div className="p-8 space-y-6 max-w-3xl">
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
            onChange={e => { setMode(e.target.value); setResult(null); setError(null); }}>
            <option value="standard">Standart analiz</option>
            <option value="indoor">Kapalı alan · Sabit kamera (R3D-18)</option>
          </select>
        </label>

        <button
          onClick={run}
          disabled={!file || busy}
          className="btn-primary w-full mt-4"
        >
          {busy ? "Analiz ediliyor… (bu işlem sürebilir)" : "Analizi Başlat"}
        </button>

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
              <Metric k={result.unit === "pencere" ? "Taranan pencere" : "İşlenen birim"} v={result.processed_frames} />
              <Metric k={result.unit === "pencere" ? "Eşiği aşan pencere" : "Alarm verilen birim"} v={result.attacker_frames} />
              <Metric k={result.model ? "En yüksek model skoru" : "Maks. tehdit"} v={`${Math.round(result.max_threat_score * 100)}%`} />
              {result.intervals
                ? <Metric k="Alarm aralığı" v={result.intervals.length} />
                : <Metric k="Oluşan Uyarı" v={result.alerts_created} />}
            </div>
            {result.intervals && preview && <div className="space-y-3">
              <video ref={player} src={preview} controls preload="metadata" className="w-full rounded-lg"
                onError={() => setPreviewError(true)} />
              {previewError && <p className="text-sm text-slate-400">Tarayıcı bu video biçimini oynatamıyor.</p>}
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

function Metric({ k, v }) {
  return (
    <div className="bg-ink-700 rounded-lg py-3">
      <p className="text-2xl font-bold">{v}</p>
      <p className="text-xs text-slate-500">{k}</p>
    </div>
  );
}
