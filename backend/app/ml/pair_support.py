"""Experimental support rules on top of the original two-camera model."""
from .pair_fusion import predict


def supports(views, previous, state):
    """All conditions refer to one common window or its immediate predecessor."""
    full = max(v["full"] for v in views)
    paired = state == "alarm" and full >= .82
    sustained = any(v["full"] >= .90 and prev.get("full", 0) >= .90
                    for v, prev in zip(views, previous))
    return paired, sustained


def review_reasons(views, previous, state, fusion):
    """Explain supplemental evidence only when this window lacks a model vote."""
    if not fusion or fusion["alarm"]:
        return []
    paired, sustained = supports(views, previous, state)
    reasons = []
    if paired:
        reasons.append("İki açıdan sinyal ve tam kare skoru en az %82")
    if sustained:
        reasons.append("Aynı kamerada art arda iki tam kare skoru en az %90")
    return reasons


def alternatives(score, threshold, paired, sustained):
    base = score >= threshold
    return {
        "model": base,
        "minus_05": score >= threshold - .05,
        "minus_10": score >= threshold - .10,
        "minus_15": score >= threshold - .15,
        "paired": base or paired,
        "persistent": base or sustained,
        "supported": base or paired or sustained,
        "near": base or ((paired or sustained) and score >= threshold - .10),
    }


def evaluate_clip(row, params):
    previous = [{}, {}]
    first = {}
    peak = 0.
    for w in row["windows"]:
        f = predict(w["views"], params)
        peak = max(peak, f["score"])
        paired, sustained = supports(w["views"], previous, w["state"])
        votes = alternatives(f["score"], f["threshold"], paired, sustained)
        votes["both"] = w["state"] == "alarm"
        for key, yes in votes.items():
            if yes and first.get(key) is None:
                first[key] = w["time"]
            else:
                first.setdefault(key, None)
        previous = w["views"]
    return dict(id=row["id"], label=row["label"], peak=peak, threshold=params["threshold"],
                first=first)
