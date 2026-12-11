"""Add matched and setting-level summaries to the 100-video benchmark."""
import hashlib
import json
import statistics
import sys
from collections import Counter
from pathlib import Path

root = Path(__file__).resolve().parent
manifest_file = root / "alarm-100-manifest.json"
result_file = root / "alarm-100-olcum.json"
manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
outcome = json.loads(result_file.read_text(encoding="utf-8"))
rows = outcome["rows"]
assert len(rows) == 100 and hashlib.sha256(manifest_file.read_bytes()).hexdigest() == outcome["selection_manifest_sha256"]
assert {r["sha256"] for r in rows} == {r["sha256"] for r in manifest["records"]}
assert Counter(r["label"] for r in rows) == {0:77, 1:23}
assert {r["alarm"] for r in outcome["regression"]} == {True, False}

def timed(r, mode):
    return any(d is not None for d in r[mode]["event_delays_s"])

def false_alarm(r, mode):
    return bool(r[mode]["onsets"])

def paired(records, decision):
    count = Counter((decision(row, "standard"), decision(row, "indoor")) for row in records)
    return dict(both_yes=count[True,True], standard_only=count[True,False],
                indoor_only=count[False,True], both_no=count[False,False])

def card(records):
    positive = [r for r in records if r["label"]]
    normal = [r for r in records if not r["label"]]
    return dict(
        positive_clips=len(positive), normal_clips=len(normal),
        positive_clips_alarm_in_event=paired(positive, timed),
        normal_clips_with_alarm=paired(normal, false_alarm),
    )

overlap_delays = []
for row in rows:
    for standard, indoor in zip(row["standard"]["event_delays_s"], row["indoor"]["event_delays_s"], strict=True):
        if standard is not None and indoor is not None:
            overlap_delays.append((standard, indoor))
outcome["paired"] = card(rows)
outcome["settings"] = {
    setting: card([row for row in rows if row["setting"] == setting])
    for setting in sorted({r["setting"] for r in rows})
}
outcome["common_detected_events"] = {
    "count": len(overlap_delays),
    "standard_median_delay_s": statistics.median(d[0] for d in overlap_delays) if overlap_delays else None,
    "indoor_median_delay_s": statistics.median(d[1] for d in overlap_delays) if overlap_delays else None,
}
outcome["negative_counts_at_clips"] = {
    mode: sorted([(len(r[mode]["onsets"]), r["id"]) for r in rows if not r["label"] and r[mode]["onsets"]],
                 reverse=True)
    for mode in ("standard", "indoor")
}
outcome["unscored_short_events"] = {
    mode: outcome["summary"][mode]["labelled_events"] - outcome["summary"][mode]["events_remaining_after_first_score"]
    for mode in ("standard", "indoor")
}
(root / "alarm-100-sonuclar.json").write_text(json.dumps(outcome,indent=2,ensure_ascii=False)+"\n",encoding="utf-8")
print(json.dumps({k:v for k,v in outcome.items() if k not in {"rows","weights"}},indent=2,ensure_ascii=False))
