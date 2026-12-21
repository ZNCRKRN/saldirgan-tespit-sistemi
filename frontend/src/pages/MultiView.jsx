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
  const [summary, setSummary] = useState(null);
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
      const requested = new URLSearchParams(location.search).get("pair");
      setClip(list.find(c=>c.id===requested)?.id || list[0]?.id || "");
    }).catch(() => setStatus("Kayıt listesi okunamadı"));
    api.listCameras().then(list => setCameras(list.filter(c=>c.is_active && c.source !== "demo" && c.zone?.trim()))).catch(()=>setStatus("Kamera listesi okunamadı"));
    const timer = setInterval(() => setStale(Boolean(socket.current && received.current && Date.now()-received.current>2500)), 500);
    return () => { clearInterval(timer); const s=socket.current; socket.current=null; s?.close(); };
  }, []);
  const cams = ids.map(id=>cameras.find(c=>String(c.id)===id));
  const valid = live ? cams.every(Boolean) && ids[0]!==ids[1] && cams[0].zone.trim().toLowerCase()===cams[1].zone.trim().toLowerCase() : Boolean(clip);
  function clear() {
    setSummary(null); setHistory([]); setFrame(null); setInspect(null); setStale(false); setStatus("Hazır");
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
        const dec = data.decision;
        setSummary(old=>({
          windows: (old?.windows || 0) + 1,
          alarm: old?.alarm ?? (dec.state==="alarm" ? dec.time : null),
          review: old?.review ?? (dec.state==="review" ? dec.time : null),
          learned: old?.learned ?? (dec.fusion?.alarm ? dec.time : null),
          priority: old?.priority ?? (dec.review_reasons?.length ? dec.time : null),
          peak: dec.fusion ? Math.max(old?.peak ?? 0, dec.fusion.score) : null,
        }));
        setHistory(old=>[...old.slice(-59),data]);
      }
    };
    s.onclose=()=>{ if (socket.current===s) stop("Bağlantı kesildi"); };
    s.onerror=()=>{ if (socket.current===s) stop("Bağlantı kurulamadı"); };
  }
  function download() {
    const rows=history.map(({decision,skewMs})=>({...decision,skewMs}));
    const blob=new Blob([JSON.stringify({model:"R3D-18",source:live?ids:clip,summary,rows},null,2)],{type:"application/json"});
    const link=document.createElement("a");
    link.href=URL.createObjectURL(blob); link.download="iki-aci-"+Date.now()+".json"; link.click();
    setTimeout(()=>URL.revokeObjectURL(link.href),3000);
  }
  const shown=stale ? null : inspect || frame;
  const state=shown?.decision?.state || "warming";
  const fusion=shown?.decision?.fusion;
  const finished=!busy && !inspect && summary && status==="Kayıt tamamlandı";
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
        {[["pilot","İlk denemeler"],["test","Ayrı test grubu"]].map(([split,title])=>{
          const group=clips.filter(c=>(c.split || "pilot")===split);
          return group.length ? <optgroup key={split} label={title}>{group.map(c=><option key={c.id} value={c.id}>{c.title}</option>)}</optgroup> : null;
        })}
      </select>}
      <button className="rounded-lg bg-accent px-5 py-2 text-white font-semibold text-sm disabled:opacity-40"
        disabled={!busy && !valid} onClick={busy ? ()=>stop("Durduruldu") : start}>{busy?"Durdur":"Analizi başlat"}</button>
    </div>
    {!valid && <p className="text-amber-300 text-sm">{live ? <>Aynı bölgedeki iki kaynağı <Link to="/cameras" className="underline">Kameralar</Link> sayfasında tanımlayın.</> : "Yerel kayıtlar için video-testleri/coklu-kamera/pairs.json gerekli."}</p>}
    <div className={"flex flex-wrap items-center justify-between gap-3 px-4 py-3 rounded-xl "+tone[state]} role="status">
      <strong>{stale ? "Akış gecikti" : !shown ? status : (finished ? "Son pencere · " : "") + labels[state]}</strong>
      <span className="text-sm tabular-nums">{shown && (inspect?"Pencere incelemesi":status)} · {seconds(shown?.time)} · {fps} FPS</span>
    </div>
    <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">{[0,1].map(i=><View key={i} frame={shown} index={i} title={live ? cams[i]?.name || "Kamera "+(i+1) : "Kamera "+(i+1)} />)}</div>
    {fusion && <div className="rounded-xl border border-white/10 bg-ink-800 p-4 grid lg:grid-cols-2 gap-4">
      <div>
        <div className="text-xs text-blue-300 font-semibold">Deneysel model · {seconds(shown.decision.time)}</div>
        <div className="mt-1 flex gap-3 justify-between items-center text-sm">
          <strong className={fusion.alarm ? "text-amber-300" : "text-slate-200"}>{fusion.alarm ? "Alarm önerisi" : "Eşik altında"}</strong>
          <span className="tabular-nums">Skor {percent(fusion.score)} · Eşik {percent(fusion.threshold)}</span>
        </div>
        <div className="mt-2 h-1.5 relative rounded bg-ink-600">
          <div className="rounded h-full bg-blue-500" style={{width:(100*fusion.score)+"%"}}/>
          <i className="absolute -top-1 w-0.5 bg-white h-3.5" style={{left:(100*fusion.threshold)+"%"}}/>
        </div>
        {shown.decision.review_reasons?.length > 0
          ? <div className="mt-2 text-xs text-amber-300">Ek inceleme · {shown.decision.review_reasons.join(" · ")}</div>
          : <div className="mt-2 text-xs text-slate-400">Model önerisi ve ek inceleme ortak alarmı değiştirmez.</div>}
      </div>
      <div className="lg:pl-4 lg:border-l border-white/10">
        <div className="text-xs text-slate-400 mb-1">Tüm oturum · {summary?.windows} pencere · İlk uyarı zamanları</div>
        <div className="grid grid-cols-2 sm:grid-cols-4 gap-2 text-sm">
          {[["İncele","review"],["Ortak alarm","alarm"],["Model önerisi","learned"],["Ek inceleme","priority"]].map(([label,key])=>
            <div key={key}><div className="text-xs text-slate-400">{label}</div>
              <div className="font-semibold tabular-nums">{seconds(summary?.[key])}</div>
            </div>)}
        </div>
        <div className="text-xs text-slate-400 mt-2">Kare {live?"alım":"örnekleme"} farkı {shown.skewMs} ms · En yüksek model skoru {percent(summary?.peak)}</div>
      </div>
    </div>}
    <section className="rounded-xl bg-ink-800 border border-white/10 p-4">
      <div className="flex justify-between gap-3 flex-wrap mb-3"><strong className="text-sm">Karar geçmişi · Son 60 pencere</strong>
        <span className="text-xs text-slate-400">İki açıdan alarm {history.filter(h=>h.decision.state==="alarm").length} · İncele {history.filter(h=>h.decision.state==="review").length}</span></div>
      <div className="flex flex-wrap gap-2">
        {!history.length && <span className="text-sm text-slate-500">İlk karar için 1,6 saniyelik görüntü gerekir.</span>}
        {history.map(h=><button key={h.time} disabled={busy} title={labels[h.decision.state]+(h.decision.fusion?.alarm?" · Model alarm önerisi":"")+(h.decision.review_reasons?.length?" · "+h.decision.review_reasons.join(" · "):"")} onClick={()=>setInspect(h===inspect?null:h)}
          className={"rounded-md text-xs tabular-nums px-3 py-2 "+tone[h.decision.state]+(inspect===h?" ring-2 ring-white":"")}>{seconds(h.time)}{h.decision.fusion?.alarm && <span className="text-blue-300"> ●</span>}{h.decision.review_reasons?.length > 0 && <span className="text-amber-300"> ◆</span>}</button>)}
      </div>
      <p className="mt-3 text-xs text-slate-400">{fusion && <><span className="text-blue-300">● Model önerisi · </span><span className="text-amber-300">◆ Ek inceleme · </span></>}{busy?"Akış durduğunda bir zaman seçerek iki kareyi inceleyebilirsin.":"Bir zamana tıklayarak o kararı incele. Tekrar tıklayarak son kareye dön."}</p>
    </section>
    <p className="text-xs text-slate-400 leading-relaxed">Tek açı sinyali incelemeye ayrılır. Aynı zaman penceresinde iki sinyal ortak alarm üretir.
      {live ? " Canlı eşleme sunucuya geliş zamanına dayanır." : " Kayıtlar ortak başlangıçtan örneklenir."} Görüntü ve uyarılar olay veritabanına yazılmaz.</p>
  </div>;
}
