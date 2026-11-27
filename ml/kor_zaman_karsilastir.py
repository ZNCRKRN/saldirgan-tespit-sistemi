"""Compare two completed blinded timing reviews against each other and frozen references."""
import argparse
import json
from pathlib import Path
from statistics import median

from zaman_karsilastir import match_events


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def unblind(key, submission, role):
    if (submission["study"], submission["reviewer"], submission["unit"]) != (
            key["study"], role, "frames_end_exclusive"):
        raise ValueError(f"Expected a completed {role} review from this study.")
    order = key["reviewers"][role]
    records = submission["records"]
    if len(records) != len(order) or {r["clip"] for r in records} != set(range(1, len(order)+1)):
        raise ValueError("Duplicate or missing clip identifiers.")
    result = {}
    for r in records:
        idx = order[r["clip"]-1]
        n = key["records"][idx]["frames"]
        intervals = sorted(r["intervals"])
        for j, (a,b) in enumerate(intervals):
            if not (type(a) is int and type(b) is int and 0 <= a < b <= n):
                raise ValueError("Invalid half-open frame interval.")
            if j and a < intervals[j-1][1]:
                raise ValueError("Overlapping review intervals.")
        decision = r["decision"]
        if (decision not in ("events","normal","uncertain") or
                (decision=="events" and not intervals) or (decision=="normal" and intervals) or
                (decision=="uncertain" and not r["note"].strip())):
            raise ValueError("Review status does not agree with the recorded intervals.")
        result[idx] = dict(decision=decision, intervals=intervals, note=r["note"])
    return result


def compare_pairs(pairs):
    """Match events one-to-one at IoU >= 0.30. Keep unmatched events visible."""
    start_errors, end_errors, details = [], [], []
    count_predict = count_reference = matched = both_close = status_agreement = observed_both = 0
    for r, prediction, truth in pairs:
        fps, n = r["fps"], r["frames"]
        hits = match_events(prediction, truth, .3)
        count_predict += len(prediction)
        count_reference += len(truth)
        status_agreement += bool(prediction) == bool(truth)
        matched += len(hits)
        errors = []
        for i,j,iou in hits:
            a,b = prediction[i]
            c,d = truth[j]
            # The actual onset/offset can lie outside a clipped recording.
            ds = (a-c)/fps if min(a,c)>0 else None
            de = (b-d)/fps if max(b,d)<n else None
            if ds is not None:
                start_errors.append(abs(ds))
            if de is not None:
                end_errors.append(abs(de))
            if ds is not None and de is not None:
                observed_both += 1
                both_close += max(abs(ds),abs(de))<=1
            errors.append(dict(prediction=i, reference=j, iou=iou, start_error_s=ds, end_error_s=de))
        details.append(dict(id=r["id"], prediction=prediction, reference=truth, matched=errors))
    return dict(videos=len(pairs),video_decision_agreement=status_agreement,
                predicted_events=count_predict, reference_events=count_reference,matched_events=matched,
                unmatched_predictions=count_predict-matched, unmatched_reference=count_reference-matched,
                matched_with_two_observed_boundaries=observed_both,both_within_1s=both_close,
                median_abs_start_s=median(start_errors) if start_errors else None,n_start=len(start_errors),
                median_abs_end_s=median(end_errors) if end_errors else None,n_end=len(end_errors),videos_detail=details)


def analyze(key, a, b):
    reviews = [unblind(key, a, "A"), unblind(key, b, "B")]
    pairs, consensus, uncertain, disagreement = [], [], [], []
    for i,r in enumerate(key["records"]):
        left,right = (review[i] for review in reviews)
        if "uncertain" in (left["decision"],right["decision"]):
            uncertain.append(dict(id=r["id"],A=left,B=right))
            continue
        x,y = left["intervals"],right["intervals"]
        pairs.append((r,x,y))
        hits = match_events(x,y,.3)
        if len(hits)!=len(x) or len(hits)!=len(y) or any(
                max(abs(x[k][0]-y[j][0]),abs(x[k][1]-y[j][1]))>r["fps"] for k,j,_ in hits):
            disagreement.append(r["id"])
            continue
        truth = [[round((x[k][t]+y[j][t])/2) for t in (0,1)] for k,j,_ in hits]
        consensus.append((r,truth))
    result=dict(study=key["study"],events_iou_cutoff=.3,uncertain=uncertain,
                needs_adjudication=disagreement, human_pair=compare_pairs(pairs),consensus_videos=len(consensus))
    for method in ("source","model"):
        result[method+"_vs_consensus"]=compare_pairs([(r,r[method],truth) for r,truth in consensus])
    return result


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("key","review_A","review_B","output"):
        parser.add_argument(name,type=Path)
    args=parser.parse_args()
    result=analyze(read(args.key),read(args.review_A),read(args.review_B))
    args.output.write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n",encoding="utf8")
