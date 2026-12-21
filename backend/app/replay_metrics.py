"""Clip classification and source-clock event timing for 1x local playback."""
from collections import Counter
from statistics import median
from math import ceil


def percent(n, d):
    return round(100 * n / d, 2) if d else None


def measure(samples, duration, start=None, end=None):
    if not samples or not any(not s["warming"] for s in samples):
        raise ValueError("Model skoru alınamadı")
    if samples[0]["time"] > 0.5 or duration - samples[-1]["time"] > 0.5:
        raise ValueError("Video eksik oynatıldı")
    alarms = []
    active = False
    for sample in samples:
        if sample["alarm"] and not active:
            alarms.append(sample["time"])
        active = sample["alarm"]
    timed = start is not None
    first = next((t for t in alarms if timed and start <= t < end), None)
    return {
        "frames": len(samples), "duration_s": duration, "alarm": bool(alarms),
        "onsets_s": alarms,
        "fps": round((len(samples)-1) / (samples[-1]["received"] - samples[0]["received"]), 3)
               if len(samples) > 1 and samples[-1]["received"] > samples[0]["received"] else None,
        "peak": max(s["score"] for s in samples),
        "delay_s": round(first-start, 4) if first is not None else None,
        "early": any(t < start for t in alarms) if timed else None,
        "event_overlap": any(start <= s["time"] < end and s["alarm"] for s in samples) if timed else None,
        "max_gap_s": round(max((b["time"]-a["time"] for a,b in zip(samples, samples[1:])), default=0), 4),
    }


def summarize(rows):
    valid = [r for r in rows if not r.get("error")]
    c = Counter(r["outcome"] for r in valid)
    tp, tn, fp, fn = (c[k] for k in ("TP","TN","FP","FN"))
    delays = sorted(r["delay_s"] for r in valid if r["delay_s"] is not None)
    fps = [r["fps"] for r in valid if r["fps"] is not None]
    return dict(valid=len(valid), invalid=len(rows)-len(valid), tp=tp, tn=tn, fp=fp, fn=fn,
                accuracy=percent(tp+tn, len(valid)), recall=percent(tp,tp+fn),
                precision=percent(tp,tp+fp), f1=percent(2*tp,2*tp+fp+fn),
                false_positive_rate=percent(fp,fp+tn),
                timed=sum(r["start_s"] is not None for r in valid),
                timed_hits=len(delays), overlaps=sum(r["event_overlap"] is True for r in valid),
                median_delay_s=median(delays) if delays else None,
                p95_delay_s=delays[ceil(.95*len(delays))-1] if delays else None,
                median_fps=median(fps) if fps else None,
                max_gap_s=max((r["max_gap_s"] for r in valid), default=None),
                low_fps=sum(v < 10 for v in fps))
