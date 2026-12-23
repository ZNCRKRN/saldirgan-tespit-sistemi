import { useEffect, useRef, useState } from "react";
import { streamUrl } from "../api/client";
import { beginTrial, observe, finishTrial, maxGap } from "./trials";

const key = "live-test-v1";

function restore() {
  try {
    const data = JSON.parse(sessionStorage.getItem(key));
    if (Array.isArray(data)) return data;
  } catch { /* Browser storage may be disabled. */ }
  return [];
}

export function useLiveTest() {
  const [rows, setRows] = useState(restore);
  const [warning, setWarning] = useState("");
  const [connected, setConnected] = useState(false);
  const [current, setCurrent] = useState(null);
  const [live, setLive] = useState(null);
  const [message, setMessage] = useState("");
  const [now, setNow] = useState(performance.now());
  const cooldown = useRef(0);
  const socket = useRef(null);
  const last = useRef(null);
  const active = useRef(null);
  const saved = useRef(rows);

  function store(next) {
    saved.current = next;
    setRows(next);
    try {
      sessionStorage.setItem(key, JSON.stringify(next));
      setWarning("");
    } catch {
      setWarning("Sekme kaydı yapılamadı. Sayfadan ayrılmadan sonuçları indirin.");
    }
  }

  function finish(reason = "") {
    if (!active.current) return;
    const row = finishTrial(active.current, performance.now(), reason);
    cooldown.current = performance.now() + 1600;
    active.current = null;
    setCurrent(null);
    store([...saved.current, row]);
    setMessage(row.reason || "");
  }

  function stop(note = "") {
    const ws = socket.current;
    socket.current = null;
    if (ws) ws.close();
    last.current = null;
    finish("Bağlantı kapandı");
    setConnected(false);
    setLive(null);
    setMessage(note);
  }

  function connect(cameraId, regional = false) {
    if (!cameraId || socket.current) return;
    setMessage("");
    let ws;
    try { ws = new WebSocket(streamUrl(cameraId, "test") + (regional ? "?regional=true" : "")); }
    catch { setMessage("Sunucu adresi geçersiz."); return; }
    socket.current = ws;
    setConnected(true);
    let since = null;
    let times = [];
    let retrying = false;
    ws.onmessage = event => {
      if (socket.current !== ws) return;
      const msg = JSON.parse(event.data);
      if (msg.retrying) {
        finish("Kamera bağlantısı kesildi");
        last.current = null;
        setLive(null);
        setMessage("Kameradan görüntü bekleniyor. Bağlantı otomatik yenilenecek.");
        retrying = true;
        return;
      }
      if (retrying) {
        setMessage("");
        retrying = false;
      }
      if (msg.error || !msg.test || !msg.result || msg.mode !== "indoor") {
        stop(msg.error || "Sunucu canlı testi desteklemiyor.");
        return;
      }
      if (Boolean(msg.test.regional) !== regional) {
        stop("Sunucu seçilen bölgesel testi desteklemiyor. Sunucuyu yeniden başlatın.");
        return;
      }
      const meta = {
        regional,
        cameraId, sourceKind: msg.test.source_kind, threshold: msg.threshold,
        windows: msg.test.consecutive_windows, targetFps: msg.test.target_fps,
      };
      const baseline = saved.current[0];
      if (baseline && Object.keys(meta).some(k => meta[k] !== (k === "regional" ? Boolean(baseline[k]) : baseline[k]))) {
        stop("Kaynak veya ayar değişti. Önce sonuçları indirip yeni oturum açın.");
        return;
      }
      const t = performance.now();
      if (msg.result.has_attacker) cooldown.current = t + 1600;
      if (!last.current || t - last.current.time > maxGap) {
        since = t;
        times = [];
      }
      times.push(t);
      while (times[0] < t - 3000) times.shift();
      const fps = times.length > 1 && t > times[0] ? (times.length - 1) * 1000 / (t - times[0]) : null;
      const next = { time: t, since, fps, meta, views: msg.test.views, host: msg.test.host, image: msg.image, result: msg.result };
      last.current = next;
      if (active.current) {
        const reason = observe(active.current, t, msg.result, msg.test.host, msg.test.views);
        if (reason) finish(reason);
      }
      setLive(next);
    };
    ws.onerror = () => {
      if (socket.current === ws) stop("Bağlantı kurulamadı. Sunucuyu ve kamerayı kontrol edin.");
    };
    ws.onclose = () => {
      if (socket.current === ws) stop("Akış sona erdi. Yarım kalan denemeler geçersiz sayıldı.");
    };
  }

  function ready(sample, time) {
    return sample && time >= cooldown.current && time - sample.time <= maxGap && !sample.result.warming && !sample.result.has_attacker;
  }

  function begin(scenario) {
    const t = performance.now();
    if (active.current || !ready(last.current, t) || document.hidden) return;
    active.current = beginTrial(scenario, t, new Date().toISOString(), last.current.meta);
    setCurrent({ start: t, scenario });
    setNow(t);
    setMessage("");
  }

  useEffect(() => {
    function interrupt() {
      if (document.hidden) finish("Sekme arka plana geçti");
    }
    const timer = setInterval(() => {
      const t = performance.now();
      setNow(t);
      if (active.current && t - active.current.last > maxGap) finish("Kare akışı kesildi");
    }, 250);
    document.addEventListener("visibilitychange", interrupt);
    return () => {
      clearInterval(timer);
      document.removeEventListener("visibilitychange", interrupt);
      stop();
    };
  }, []);

  return { rows, warning, connected, live, current, message, now,
    settling: !current && now < cooldown.current,
    canBegin: ready(live, now), stale: live && now - live.time > maxGap,
    connect, stop, begin, finish,
    reset: () => { stop(); store([]); },
  };
}
