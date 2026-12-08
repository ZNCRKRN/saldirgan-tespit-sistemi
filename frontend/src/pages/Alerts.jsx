import React, { useEffect, useState } from "react";
import { api, assetUrl } from "../api/client";
import { Badge, SEVERITY_STYLES, Spinner, formatTime } from "../components/ui";

export default function Alerts() {
  const [alerts, setAlerts] = useState([]);
  const [onlyUnack, setOnlyUnack] = useState(false);
  const [loading, setLoading] = useState(true);
  const [reviewing, setReviewing] = useState(null);
  const [reviewError, setReviewError] = useState("");

  const load = async () => {
    const data = await api.listAlerts({ only_unack: onlyUnack, limit: 100 });
    setAlerts(data);
    setLoading(false);
  };

  useEffect(() => {
    setLoading(true);
    load();
    const t = setInterval(load, 4000);
    return () => clearInterval(t);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [onlyUnack]);

  const ack = async (id) => {
    await api.ackAlert(id);
    load();
  };

  const review = async (alertId, verdict) => {
    setReviewing(alertId);
    setReviewError("");
    try {
      const saved = await api.reviewAlert(alertId, verdict);
      setAlerts((current) => current.map((item) =>
        item.id === alertId ? { ...item, review: saved } : item
      ));
    } catch {
      setReviewError("İnceleme kaydedilemedi. Tekrar deneyin.");
    } finally {
      setReviewing(null);
    }
  };

  return (
    <div className="p-8 space-y-6">
      <header className="flex flex-wrap items-center justify-between gap-4">
        <div>
          <h1 className="text-2xl font-bold">Uyarılar</h1>
          <p className="text-slate-400 text-sm">
            Saldırgan tespiti sonrası tetiklenen uyarı sinyalleri
          </p>
        </div>
        <div className="flex flex-wrap items-center gap-4">
          <label className="flex items-center gap-2 text-sm text-slate-300">
            <input
              type="checkbox"
              checked={onlyUnack}
              onChange={(e) => setOnlyUnack(e.target.checked)}
              className="accent-accent"
            />
            Sadece bekleyenler
          </label>
          <a className="btn-ghost text-sm" href={assetUrl("/api/alerts/reviews")}>
            İncelemeleri indir
          </a>
        </div>
      </header>

      {reviewError && <p role="alert" className="text-sm text-threat">{reviewError}</p>}

      {loading ? (
        <Spinner />
      ) : (
        <div className="card divide-y divide-white/5">
          {alerts.length === 0 && (
            <p className="p-6 text-sm text-slate-500">Uyarı bulunamadı.</p>
          )}
          {alerts.map((a) => (
            <div key={a.id} className="flex flex-wrap items-center gap-4 p-4">
              <Badge className={SEVERITY_STYLES[a.severity]}>{a.severity}</Badge>
              <div className="flex-1 min-w-0">
                <p className="text-sm text-slate-200">{a.message}</p>
                <p className="text-[11px] text-slate-500">
                  {formatTime(a.created_at)}
                  {a.event && ` • eylem: ${a.event.action || "—"} • ${a.event.person_count} kişi`}
                </p>
              </div>
              {a.event?.snapshot_path && (
                <a href={assetUrl(a.event.snapshot_path)} target="_blank" rel="noreferrer">
                  <img
                    src={assetUrl(a.event.snapshot_path)}
                    alt="snapshot"
                    className="h-12 w-20 object-cover rounded-md border border-white/10"
                  />
                </a>
              )}
              <select
                aria-label={"Uyarı " + a.id + " inceleme sonucu"}
                className="rounded-lg border border-white/10 bg-ink-700 px-3 py-2 text-sm"
                value={a.review?.verdict || ""}
                disabled={reviewing !== null}
                onChange={(e) => review(a.id, e.target.value)}
              >
                <option value="" disabled>İnceleme sonucu seç</option>
                <option value="false_alarm">Yanlış alarm</option>
                <option value="confirmed_violence">Şiddet görüldü</option>
                <option value="unsure">Belirsiz</option>
              </select>
              {a.acknowledged ? (
                <Badge className="bg-safe/20 text-safe">
                  ✓ {a.acknowledged_by || "onaylandı"}
                </Badge>
              ) : (
                <button onClick={() => ack(a.id)} className="btn-ghost text-sm">
                  Onayla
                </button>
              )}
            </div>
          ))}
        </div>
      )}
    </div>
  );
}
