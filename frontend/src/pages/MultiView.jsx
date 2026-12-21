import React, { useEffect, useRef, useState } from "react";
import { Link } from "react-router-dom";
import { api, backendBase } from "../api/client";

const labels = { alarm: "İki açıdan alarm", review: "Tek açı · İncele", quiet: "Sinyal yok", warming: "Kare toplanıyor" };
const tone = { alarm: "bg-red-500/15 text-red-300", review: "bg-amber-500/15 text-amber-300", quiet: "bg-emerald-500/15 text-emerald-300", warming: "bg-ink-600 text-slate-300" };
const field = "rounded-lg border border-white/10 bg-ink-700 px-3 py-2 text-sm disabled:opacity-60";
const seconds = t => t == null ? "—" : t.toFixed(2).replace(".", ",") + " sn";
const percent = v => v == null ? "—" : "%" + (100*v).toFixed(1).replace(".", ",");
const views = [["full","Tam kare"], ["left","Sol"], ["center","Orta"], ["right","Sağ"]];

function View({ index, frame, title }) {
  const decision = frame?.decision;
  const scores = decision?.views[index];
  const rules = decision?.reasons[index] || [];
  return <section className="overflow-hidden rounded-xl border border-white/10 bg-ink-800">
    <div className="flex items-center justify-between px-4 py-3 text-sm gap-2">
      <strong className="truncate">{title}</strong>
      <span className={rules.length ? "text-amber-300" : "text-slate-400"}>{!scores ? "—" : rules.length ? "Sinyal var" : "Sinyal yok"}</span>
    </div>
    <div className="aspect-video grid place-items-center bg-black/70">
      {frame ? <img className="w-full h-full object-contain min-h-0" alt={title} src={"data:image/jpeg;base64," + frame.images[index]} />
        : <span className="text-slate-600 text-sm">Görüntü bekleniyor</span>}
    </div>
    <div className="p-3 grid grid-cols-4 gap-3">
      {views.map(([k,label]) => {
        const value = scores?.[k];
        return <div key={k} className="text-xs text-slate-400">{label}
          <div className="text-base font-semibold text-slate-200 tabular-nums">{percent(value)}</div>
          <div className="mt-1 h-1 rounded bg-ink-600 overflow-hidden">
            <div className={"h-full " + (value >= .82 ? "bg-amber-400" : "bg-blue-500")} style={{ width: ((value || 0)*100)+"%" }} />
          </div>
        </div>;
      })}
    </div>
    <div className="px-3 pb-3 text-xs text-slate-400">{rules.join(" · ") || (scores ? "Alarm koşulu oluşmadı" : "Karar bekleniyor")}</div>
  </section>;
}

export default function MultiView() {
  const [clips, setClips] = useState([]);
  const [cameras, setCameras] = useState([]);
  const [clip, setClip] = useState("");
  const [live, setLive] = useState(false);
  const [ids, setIds] = useState(["",""]);
  const [frame, setFrame] = useState(null);
  const [history, setHistory] = useState([]);
  const [busy, setBusy] = useState(false);
  const [status, setStatus] = useState("Hazır");
  const [inspect, setInspect] = useState(null);
  const [stale, setStale] = useState(false);
  const socket = useRef(null);
  const received = useRef(0);
  const frames = useRef(0);
  useEffect(() => {
    fetch(backendBase()+"/api/multiview").then(r => r.json()).then(list => {
      setClips(list);
      setClip(list[0]?.id || "");
    }).catch(() => setStatus("Kayıt listesi okunamadı"));
    api.listCameras().then(list => setCameras(list.filter(c=>c.is_active && c.source !== "demo" && c.zone?.trim()))).catch(()=>setStatus("Kamera listesi okunamadı"));
    const timer = setInterval(() => setStale(Boolean(socket.current && received.current && Date.now()-received.current>2500)), 500);
    return () => { clearInterval(timer); const s=socket.current; socket.current=null; s?.close(); };
  }, []);
  const cams = ids.map(id=>cameras.find(c=>String(c.id)===id));
  const valid = live ? cams.every(Boolean) && ids[0]!==ids[1] && cams[0].zone.trim().toLowerCase()===cams[1].zone.trim().toLowerCase() : Boolean(clip);
  function clear() {
    setHistory([]); setFrame(null); setInspect(null); setStale(false); setStatus("Hazır");
    frames.current=0; received.current=0;
  }
  function stop(message) {
    const s=socket.current; socket.current=null; s?.close();
    setBusy(false); setStale(false); setStatus(message);
  }
  function start() {
    if (socket.current || !valid) return;
    clear();
    const base=(backendBase() || location.origin).replace(/^http/,"ws");
    const params=new URLSearchParams(live ? {a:ids[0],b:ids[1]} : {clip});
    let s;
    try { s=new WebSocket(base+"/ws/multiview?"+params); }
    catch { setStatus("Sunucu adresi geçersiz"); return; }
    socket.current=s; setBusy(true); setStatus("Kaynaklar açılıyor…");
    let lastTime=-1;
    s.onmessage = event => {
      if (socket.current!==s) return;
      const data=JSON.parse(event.data);
      if (data.error || data.done) { stop(data.error || "Kayıt tamamlandı"); return; }
      received.current=Date.now(); frames.current++;
      setStatus(live ? "Canlı" : "Oynatılıyor"); setStale(false); setFrame(data);
      if (data.decision && data.decision.time!==lastTime) {
        lastTime=data.decision.time;
        setHistory(old=>[...old.slice(-59),data]);
      }
    };
    s.onclose=()=>{ if (socket.current===s) stop("Bağlantı kesildi"); };
    s.onerror=()=>{ if (socket.current===s) stop("Bağlantı kurulamadı"); };
  }
  function download() {
    const rows=history.map(({decision,skewMs})=>({...decision,skewMs}));
    const blob=new Blob([JSON.stringify({model:"R3D-18",source:live?ids:clip,rows},null,2)],{type:"application/json"});
    const link=document.createElement("a");
    link.href=URL.createObjectURL(blob); link.download="iki-aci-"+Date.now()+".json"; link.click();
    setTimeout(()=>URL.revokeObjectURL(link.href),3000);
  }
  const shown=stale ? null : inspect || frame;
  const state=shown?.decision?.state || "warming";
  const fps=!stale && frame?.elapsed>0 ? ((frames.current-1)/frame.elapsed).toFixed(1) : "—";
  return <div className="max-w-7xl mx-auto p-5 lg:p-7 space-y-4">
    <header className="flex items-center justify-between gap-3 flex-wrap">
      <div><h1 className="text-2xl font-bold">Çoklu Kamera</h1>
        <p className="text-sm text-slate-400 mt-1">R3D-18 · Aynı alanın iki açıdan değerlendirilmesi</p></div>
      <button className={field} disabled={!history.length} onClick={download}>Kararları indir</button>
    </header>
    <div className="flex flex-wrap items-center gap-3">
      <select aria-label="Kaynak türü" className={field} value={live?"live":"file"} disabled={busy} onChange={e=>{clear();setLive(e.target.value==="live");}}>
        <option value="file">Eşleştirilmiş kayıt</option><option value="live">İki canlı kamera</option>
      </select>
      {live ? ids.map((id,i)=><select key={i} className={field+" flex-1 min-w-0"} value={id} disabled={busy} aria-label={"Kamera "+(i+1)}
        onChange={e=>{ clear();setIds(ids.map((x,j)=>i===j?e.target.value:x)); }}>
        <option value="">Kamera {i+1} seçin</option>
        {cameras.map(c=><option key={c.id} value={c.id}>{c.name} · {c.zone}</option>)}
      </select>) : <select className={field+" flex-1 min-w-0"} aria-label="Kayıt çifti" value={clip} disabled={busy} onChange={e=>{clear();setClip(e.target.value);}}>
        {clips.map(c=><option key={c.id} value={c.id}>{c.title}</option>)}
      </select>}
      <button className="rounded-lg bg-accent px-5 py-2 text-white font-semibold text-sm disabled:opacity-40"
        disabled={!busy && !valid} onClick={busy ? ()=>stop("Durduruldu") : start}>{busy?"Durdur":"Analizi başlat"}</button>
    </div>
    {!valid && <p className="text-amber-300 text-sm">{live ? <>Aynı bölgedeki iki kaynağı <Link to="/cameras" className="underline">Kameralar</Link> sayfasında tanımlayın.</> : "Yerel kayıtlar için video-testleri/coklu-kamera/pairs.json gerekli."}</p>}
    <div className={"flex flex-wrap items-center justify-between gap-3 px-4 py-3 rounded-xl "+tone[state]} role="status">
      <strong>{stale ? "Akış gecikti" : !shown ? status : labels[state]}</strong>
      <span className="text-sm tabular-nums">{shown && (inspect?"Pencere incelemesi":status)} · {seconds(shown?.time)} · {fps} FPS</span>
    </div>
    <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">{[0,1].map(i=><View key={i} frame={shown} index={i} title={live ? cams[i]?.name || "Kamera "+(i+1) : "Kamera "+(i+1)} />)}</div>
    <section className="rounded-xl bg-ink-800 border border-white/10 p-4">
      <div className="flex justify-between gap-3 flex-wrap mb-3"><strong className="text-sm">Karar geçmişi · Son 60 pencere</strong>
        <span className="text-xs text-slate-400">İki açıdan alarm {history.filter(h=>h.decision.state==="alarm").length} · İncele {history.filter(h=>h.decision.state==="review").length}</span></div>
      <div className="flex flex-wrap gap-2">
        {!history.length && <span className="text-sm text-slate-500">İlk karar için 1,6 saniyelik görüntü gerekir.</span>}
        {history.map(h=><button key={h.time} disabled={busy} title={labels[h.decision.state]} onClick={()=>setInspect(h===inspect?null:h)}
          className={"rounded-md text-xs tabular-nums px-3 py-2 "+tone[h.decision.state]+(inspect===h?" ring-2 ring-white":"")}>{seconds(h.time)}</button>)}
      </div>
      <p className="mt-3 text-xs text-slate-400">{busy?"Akış durduğunda bir zaman seçerek iki kareyi inceleyebilirsin.":"Bir zamana tıklayarak o kararı incele. Tekrar tıklayarak son kareye dön."}</p>
    </section>
    <p className="text-xs text-slate-400 leading-relaxed">Tek açı sinyali incelemeye ayrılır. Aynı zaman penceresinde iki sinyal ortak alarm üretir.
      {live ? " Canlı eşleme sunucuya geliş zamanına dayanır." : " Kayıtlar ortak başlangıçtan örneklenir."} Görüntü ve uyarılar olay veritabanına yazılmaz.</p>
  </div>;
}
