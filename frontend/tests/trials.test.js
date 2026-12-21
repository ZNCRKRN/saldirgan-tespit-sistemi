import { test } from "node:test";
import assert from "node:assert/strict";
import { scenarios, goal, beginTrial, observe, finishTrial, summary, exportText } from "../src/components/trials.js";

const start = (index = 0) => beginTrial(scenarios[index], 100, "2026-01-01T00:00:00Z",
  { cameraId: 1, sourceKind: "camera", threshold: 0.82, windows: 1, targetFps: 12 });

function trial(index, flags) {
  const t = start(index);
  flags.forEach((flag, i) => {
    assert.equal(observe(t, 100 + 500 * (i + 1), { has_attacker: flag, scene_threat: flag ? 0.9 : 0.1 }, null), null);
  });
  return finishTrial(t, 100 + 500 * flags.length);
}

test("regional trial records the rule and per-view scores", () => {
  const t = start(8);
  t.regional = true;
  const views = { full: 0.4, left: 0.95, center: 0.91, right: 0.3 };
  for (const ms of [500, 1100]) {
    observe(t, ms, { has_attacker: true, scene_threat: 0.91 }, null, views);
  }
  const row = finishTrial(t, 1200);
  assert.equal(row.outcome, "TP");
  assert.equal(row.samples[0].views.left, 0.95);
  assert.equal(JSON.parse(exportText([row], "json")).rows[0].regional, true);
  assert.match(exportText([row], "csv"), /"regional"/);
});

test("plan contains 25 normal and 25 positive trials", () => {
  assert.equal(goal, 50);
  assert.equal(scenarios.filter(s => s.positive).reduce((n,s) => n + s.target, 0), 25);
});

test("score each trial once, count distinct onsets, compute delays only for TP", () => {
  const a = trial(0, [true,true,false,true]);
  assert.equal(a.alarmCount, 2);
  assert.equal(a.outcome, "FP");
  const data = [a, trial(1, [false,false]), trial(8, [false,true]), trial(8, [false,false])];
  const s = summary(data);
  assert.deepEqual([s.TP,s.TN,s.FP,s.FN], [1,1,1,1]);
  assert.equal(s.falsePositivePct, 50);
  assert.equal(s.recallPct, 50);
  assert.equal(s.accuracyPct, 50);
  assert.equal(s.f1Pct, 50);
  assert.equal(s.medianDelayMs, 1000);
  assert.equal(s.normalMs, 3000);
  assert.equal(s.fps, 2);
  assert.equal(summary([...data, trial(8, [true,true])]).medianDelayMs, 750);
});

test("interruptions and insufficient frames cannot count as successes", () => {
  const a = start();
  assert.ok(observe(a, 2000, {has_attacker: false}, null));
  assert.ok(observe(a, 300, {warming: true}, null));
  const s = summary([finishTrial(a, 3000), finishTrial(start(), 800), finishTrial(start(), 1800, "İptal")]);
  assert.equal(s.invalid, 3);
  assert.equal(s.accuracyPct, null);
  assert.equal(s.recallPct, null);
  assert.equal(s.medianDelayMs, null);
});

test("extra repeats do not fill other quotas; exports contain no images", () => {
  const rows = Array.from({length: 5}, () => trial(0, [false,false]));
  assert.equal(summary(rows).progress, 3);
  const json = JSON.parse(exportText(rows, "json"));
  assert.equal(json.totals.TN, 5);
  assert.equal(json.totals.falsePositivePct, 0);
  assert.equal(json.rows.length, 5);
  assert.equal(exportText(rows, "csv").split("\r\n").length, 6);
  assert.ok(!JSON.stringify(json).includes("image"));
});
