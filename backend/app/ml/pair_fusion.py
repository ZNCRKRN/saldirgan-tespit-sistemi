"""A small camera-order invariant classifier over simultaneous R3D-18 scores."""
import json
import math
from functools import lru_cache
from ..config import settings


MODEL = settings.model_dir / "pair_fusion.json"


def features(views):
    """Each feature uses the current window only, never a label or future frame."""
    if len(views) != 2:
        raise ValueError("İki kamera skoru gerekli.")
    values = []
    for v in views:
        if set(v) != {"full", "left", "center", "right"} or not all(
                0 <= p <= 1 for p in v.values()):
            raise ValueError("Kamera skorları geçersiz.")
        # The logit preserves differences between high scores near saturation.
        def logit(p):
            p = max(.001, min(.999, p))
            return math.log(p / (1 - p))
        crops = sorted(logit(v[k]) for k in ("left", "center", "right"))
        values.append([logit(v["full"]), *crops])
    return [v for pair in zip(*values) for v in sorted(pair)]


@lru_cache(maxsize=1)
def parameters():
    if not MODEL.is_file():
        return None
    return json.loads(MODEL.read_text(encoding="utf8"))


def predict(views, params):
    raw = params["bias"] + sum(x * w for x, w in zip(
        features(views), params["weights"], strict=True))
    score = 1 / (1 + math.exp(-max(-40, min(40, raw))))
    threshold = params["threshold"]
    return dict(score=score, threshold=threshold, alarm=score >= threshold,
                version=params["version"])
