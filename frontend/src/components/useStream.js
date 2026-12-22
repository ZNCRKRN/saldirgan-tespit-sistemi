import { useEffect, useRef, useState } from "react";
import { streamUrl } from "../api/client";

// Bir kameraya WebSocket ile bağlanır; her kareyi (jpeg + tespit sonucu)
// ve gelen uyarıları döndürür.
export function useStream(cameraId, enabled = true, mode = "standard") {
  const [frame, setFrame] = useState(null); // base64 jpeg
  const [result, setResult] = useState(null); // tespit sonucu
  const [status, setStatus] = useState("idle"); // idle|connecting|open|closed|error
  const [error, setError] = useState("");
  const [threshold, setThreshold] = useState(null);
  const [alerts, setAlerts] = useState([]); // bu oturumda gelen uyarılar
  const wsRef = useRef(null);

  useEffect(() => {
    if (!enabled || cameraId == null) return;
    setStatus("connecting");
    setFrame(null);
    setResult(null);
    setAlerts([]);
    setError("");
    setThreshold(null);
    const ws = new WebSocket(streamUrl(cameraId, mode));
    wsRef.current = ws;

    ws.onopen = () => setStatus("open");
    ws.onerror = () => setStatus("error");
    ws.onclose = () => setStatus((current) => current === "error" ? current : "closed");
    ws.onmessage = (ev) => {
      const msg = JSON.parse(ev.data);
      if (msg.retrying) {
        setStatus("connecting");
        setFrame(null);
        setResult(null);
        return;
      }
      if (msg.error) {
        setError(msg.error);
        setStatus("error");
        return;
      }
      if (typeof msg.threshold === "number") setThreshold(msg.threshold);
      if (msg.image) { setStatus("open"); setFrame(msg.image); }
      if (msg.result) setResult(msg.result);
      if (msg.alert) {
        setAlerts((prev) => [{ ...msg.alert, _t: Date.now() }, ...prev].slice(0, 30));
      }
    };

    return () => {
      ws.onopen = ws.onerror = ws.onclose = ws.onmessage = null;
      ws.close();
      wsRef.current = null;
    };
  }, [cameraId, enabled, mode]);

  return { frame, result, status, alerts, error, threshold };
}
