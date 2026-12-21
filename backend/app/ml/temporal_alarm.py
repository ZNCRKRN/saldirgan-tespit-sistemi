"""Causal two-camera alarms. No fusion-model suggestions or review marks count here."""
from .multiview import reasons, combine
from .pair_fusion import predict


# Diagnostic floors for a second check after a joint vote.
FLOORS = (25, 30, 35, 40, 45, 48, 55)


def joint_scores(windows, model):
    """Never pass a single-camera prediction to the automatic alarm."""
    return {s: predict(w["views"], model)["score"] for s, w in windows.items()
            if model and w["state"] == "alarm"}


def temporal_confirmation(scores):
    """Only compare joint votes with the same end time."""
    if sum(score >= .35 for score in scores.values()) >= 2:
        return "İki sürede de çift kamera oyu ve en az %35 model skoru"
    if any(s >= 12 and score >= .40 for s, score in scores.items()):
        return "Uzun pencerede çift kamera oyu ve en az %40 model skoru"
    if scores.get(8, 0) >= .48:
        return "Kısa pencerede çift kamera oyu ve en az %48 model skoru"
    return None


def gated_votes(windows, model):
    scores = joint_scores(windows, model)
    peak = max(scores.values(), default=0)
    return {**{f"gate{x}": peak >= x / 100 for x in FLOORS},
            "timed": temporal_confirmation(scores) is not None}


def window_decision(views, previous, time):
    rules = [reasons(v, p) for v, p in zip(views, previous, strict=True)]
    return dict(time=time, views=views, reasons=rules, state=combine([bool(x) for x in rules]))


def scale_votes(windows, previous):
    """Each entry is a full two-camera decision ending at the same time."""
    joint = {s for s, w in windows.items() if w["state"] == "alarm"}
    strong = {s for s in joint if max(v["full"] for v in windows[s]["views"]) >= .90}
    sustained = joint & previous
    medium = joint & {12, 16}
    # Exclude weak crop-only coincidences. The extra evidence must be
    # present in the same two-camera window as the two votes.
    supported = {s for s in joint if max(v["full"] for v in windows[s]["views"]) >= .82
                 or all(max(v.values()) > .90 for v in windows[s]["views"])}
    return {
        "dense16": 16 in joint,
        "dense12": 12 in joint,
        "dense8": 8 in joint,
        "any": bool(joint),
        "two": len(joint) >= 2,
        "medium": bool(medium),
        "repeat12": 12 in sustained or 12 in strong,
        "repeat16": 16 in sustained or 16 in strong,
        "repeat": bool(sustained or strong),
        "consensus": len(joint) >= 2 or bool(strong),
        "long_short": 16 in joint and len(joint) >= 2,
        "short_pair": 12 in joint and 8 in joint,
        "all": len(joint) == 3,
        "confirmed12": 12 in supported,
        "confirmed": bool(supported),
        "confirmed_two": len(joint) >= 2 and bool(supported),
    }, joint
