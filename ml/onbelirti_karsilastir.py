"""Evaluate the two blinded landmark reviews separately using completed windows."""
import argparse
import json
import math
from pathlib import Path
from statistics import median

from alarm_esigi_kontrolu import THRESHOLDS


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def decode(key, submission, role):
    if (submission["study"], submission["reviewer"], submission["unit"]) != (
            key["study"], role, "frame_zero_based"):
        raise ValueError(f"Wrong study or reviewer: {role}")
    order = key["reviewers"][role]
    rows = submission["records"]
    if sorted(r["clip"] for r in rows) != list(range(1, len(order)+1)):
        raise ValueError("Missing or duplicate reviews")
    result = {}
    for row in rows:
        recording = key["records"][order[row["clip"]-1]]
        length = recording["frames"]
        duration = length/recording["fps"]
        stop = watched = 0.
        for a,b in row["watched"]:
            if not (math.isfinite(a) and math.isfinite(b) and stop <= a <= b <= duration+.05):
                raise ValueError("Invalid viewing history")
            watched += b-a
            stop = b
        if watched < duration-.501 or stop < duration-.151:
            raise ValueError("Incomplete viewing history")
        for field in ("tension","attack"):
            status, frame = row[field]["status"], row[field]["frame"]
            if status == "marked" and type(frame) is int and 0 <= frame < length:
                continue
            if status == "ongoing" and type(frame) is int and frame == 0:
                continue
            if status in ("absent", "uncertain") and frame is None:
                continue
            raise ValueError("Invalid landmark")
        tension,attack=row["tension"],row["attack"]
        if tension["status"]=="marked" and (attack["status"]=="ongoing" or
                (attack["status"]=="marked" and tension["frame"] > attack["frame"])):
            raise ValueError("Tension follows the attack")
        result[recording["id"]] = row
    return result


def evaluate(reviews, scores, threshold):
    leads = []
    cases = []
    observable = negative = false_alarms = tension_only = tension_only_alarm = 0
    for name, row in reviews.items():
        score = scores[name]
        tension, attack = row["tension"], row["attack"]
        # A score cannot be available before the end of the sampled window.
        # Touching or overlapping high windows form one alert in the application.
        # Do not credit an already ongoing alert as a new response to tension.
        alert_times = []
        last_end = -1
        for s,p in zip(score["starts"], score["scores"]):
            if p >= threshold:
                if s > last_end:
                    alert_times.append(s + score["span"])
                last_end = s + score["span"]
        first = alert_times[0] if alert_times else None
        fps = score["fps"]
        lead = None
        after_tension = None
        if tension["frame"] is not None:
            after_tension = next((f for f in alert_times if f >= tension["frame"]), None)
        if attack["status"]=="marked" and attack["frame"]>0:
            observable += 1
            if first is not None:
                lead = (attack["frame"] - first)/fps
            if (tension["status"] == "marked" and after_tension is not None and
                    0 < attack["frame"] - after_tension <= 5*fps):
                leads.append((attack["frame"] - after_tension)/fps)
        elif attack["status"]=="absent":
            negative += 1
            false_alarms += first is not None
            if tension["status"] in ("marked","ongoing"):
                tension_only += 1
                tension_only_alarm += after_tension is not None
        cases.append(dict(id=name, attack=attack, tension=tension, first_alert_available_frame=first,
                          first_alert_available_at_or_after_tension=after_tension, first_alert_lead_s=lead))
    return dict(threshold=threshold, observable_attack_clips=observable,
                observable_attack_with_marked_tension=sum(c["attack"]["status"]=="marked" and
                    c["attack"]["frame"]>0 and c["tension"]["status"]=="marked" for c in cases),
                alerts_after_marked_tension_and_within_5s_before_attack=len(leads),
                median_lead_s_for_these_alerts=median(leads) if leads else None,
                no_attack_clips=negative, no_attack_clips_with_alarm=false_alarms,
                tension_without_attack_clips=tension_only, with_alarm_at_or_after_tension=tension_only_alarm,
                cases=cases)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("key","scores","review_a","review_b","output"):
        parser.add_argument(field, type=Path)
    args = parser.parse_args()
    key = read(args.key)
    scores = {r["id"]:r for r in read(args.scores)["records"]}
    for r in key["records"]:
        s = scores[r["id"]]
        if (s["frames"],s["fps"]) != (r["frames"],r["fps"]):
            raise ValueError("Review and prediction time bases differ")
    a,b = (decode(key,read(path),role) for role,path in (("A",args.review_a),("B",args.review_b)))
    differences=[]
    for name in a:
        for field in ("tension","attack"):
            x,y=a[name][field],b[name][field]
            if x["status"] != y["status"] or (x["status"]==y["status"]=="marked" and
                    abs(x["frame"]-y["frame"])>scores[name]["fps"]):
                differences.append(dict(id=name, field=field, A=x, B=y))
    result=dict(study=key["study"],interpretation="Diagnostic training clips; no label averaging. "
                "For each observable attack the first newly available merged alert at or after marked tension "
                "must precede the physical onset by at most five seconds to count as near-term warning. "
                "Uncertain and ongoing attacks are excluded from onset measurement.",
                differences_to_review=differences)
    for role, review in (("A",a),("B",b)):
        result[role]=[evaluate(review,scores,t) for t in THRESHOLDS]
    args.output.write_text(json.dumps(result,indent=2)+"\n",encoding="utf8")


if __name__ == "__main__":
    main()
