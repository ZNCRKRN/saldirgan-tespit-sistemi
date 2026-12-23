// Browser monotonic time for both the observer's mark and incoming results.
export const scenarios = [
  ["Tokalaşma", false, 3], ["Sarılma", false, 3], ["Hızlı el hareketi", false, 3],
  ["Yan yana yürüme", false, 3], ["Koşma", false, 3], ["Şakalaşma", false, 3],
  ["Oturup kalkma", false, 3], ["Karşılıklı konuşma", false, 4],
  ["Temassız yumruk hareketi", true, 5], ["İtişme canlandırması", true, 5],
  ["Karşılıklı kavga canlandırması", true, 5], ["Ani saldırı canlandırması", true, 5],
  ["Kısa kavga canlandırması", true, 5],
].map(([name, positive, target], id) => ({ id, name, positive, target }));

export const goal = scenarios.reduce((sum, s) => sum + s.target, 0);
export const maxGap = 1500;
const round = n => Math.round(n * 100) / 100;
const ratio = (n, d) => d ? round(n / d * 100) : null;

export function beginTrial(scenario, now, stamp, metadata) {
  return {
    ...metadata, scenario: scenario.name, positive: scenario.positive, started: stamp,
    start: now, last: now, frames: 0, peak: 0, firstAlarmMs: null, alarmCount: 0,
    alarm: false, samples: [], sampleBucket: -1,
  };
}

export function observe(trial, now, result, host, views) {
  if (now - trial.last > maxGap || result.warming) return "Akış kesildi veya model yeniden ısındı";
  trial.last = now;
  trial.frames++;
  trial.peak = Math.max(trial.peak, result.scene_threat);
  const offset = Math.round(now - trial.start);
  const onset = result.has_attacker && !trial.alarm;
  if (onset) {
    trial.firstAlarmMs ??= offset;
    trial.alarmCount++;
  }
  const bucket = Math.floor(offset / 1000);
  if (bucket !== trial.sampleBucket || trial.alarm !== result.has_attacker) {
    trial.samples.push({ ms: offset, score: result.scene_threat, alarm: result.has_attacker, host, views });
    trial.sampleBucket = bucket;
  }
  trial.alarm = result.has_attacker;
  return null;
}

export function finishTrial(trial, now, reason = "") {
  const { start, last, sampleBucket, alarm, ...row } = trial;
  const duration = Math.round(now - start);
  if (!reason && now - last > maxGap) reason = "Akış kesildi";
  if (!reason && (duration < 1000 || row.frames < 2)) reason = "Yetersiz süre veya kare";
  const hit = row.firstAlarmMs != null;
  const outcome = row.positive ? (hit ? "TP" : "FN") : (hit ? "FP" : "TN");
  return { ...row, durationMs: duration, fps: duration ? round(row.frames * 1000 / duration) : null,
    outcome: reason ? "INVALID" : outcome, reason };
}

export function summary(rows) {
  const valid = rows.filter(r => r.outcome !== "INVALID");
  const n = valid.length;
  const counts = { TP: 0, TN: 0, FP: 0, FN: 0 };
  for (const row of valid) counts[row.outcome]++;
  const { TP, TN, FP, FN } = counts;
  const delays = valid.filter(r => r.outcome === "TP").map(r => r.firstAlarmMs).sort((a,b) => a-b);
  const mid = Math.floor(delays.length / 2);
  const median = !delays.length ? null : (delays[mid] + delays[Math.floor((delays.length-1)/2)]) / 2;
  const normal = valid.filter(r => !r.positive);
  const normalMs = normal.reduce((s,r) => s + r.durationMs, 0);
  const alarms = normal.reduce((s,r) => s + r.alarmCount, 0);
  const done = scenarios.map(s => valid.filter(r => r.scenario === s.name).length);
  return {
    ...counts, total: n, invalid: rows.length - n, done,
    progress: done.reduce((sum, count, i) => sum + Math.min(count, scenarios[i].target), 0),
    accuracyPct: ratio(TP + TN, n), recallPct: ratio(TP, TP + FN),
    falsePositivePct: ratio(FP, FP + TN), precisionPct: ratio(TP, TP + FP),
    f1Pct: ratio(2 * TP, 2 * TP + FP + FN), medianDelayMs: median,
    p95DelayMs: delays[Math.ceil(delays.length * 0.95) - 1] ?? null,
    fps: n ? round(valid.reduce((s,r) => s + r.frames, 0) * 1000 /
      valid.reduce((s,r) => s + r.durationMs, 0)) : null,
    normalMs, falseAlarmOnsets: alarms,
    falseAlarmsPerHour: normalMs ? round(alarms * 3600000 / normalMs) : null,
  };
}

export function exportText(rows, format) {
  const totals = summary(rows);
  if (format === "json") return JSON.stringify({
    version: 1, timing: "Observer mark to first alarm message in browser, milliseconds",
    model: "R3D-18", scenarios, totals, rows,
  }, null, 2);
  const quote = v => '"' + String(v ?? "").replace(/"/g, '""') + '"';
  const fields = ["started", "cameraId", "sourceKind", "regional", "threshold", "windows", "targetFps", "scenario",
    "positive", "outcome", "reason", "durationMs", "frames", "fps", "peak", "firstAlarmMs", "alarmCount"];
  const lines = [fields, ...rows.map(r => fields.map(k => r[k]))];
  return "\uFEFF" + lines.map(line => line.map(quote).join(";")).join("\r\n");
}
