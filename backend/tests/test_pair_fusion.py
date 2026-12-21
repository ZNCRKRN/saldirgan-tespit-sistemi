import math
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from app.ml.pair_fusion import features, parameters, predict
from train_pair_fusion import fit, load_split, train
from pair_test import metrics


def views(v):
    return [dict(full=v, left=.10, center=.41, right=.27),
            dict(full=.22, left=.74, center=v, right=.3)]


def fixture_model():
    return parameters() or dict(weights=[.1]*8, bias=-1., threshold=.5, version="test")


class TestFusion(unittest.TestCase):
    def test_camera_order_and_crops(self):
        scores = views(.8)
        mirrored = [dict(v, left=v["right"], right=v["left"]) for v in scores[::-1]]
        self.assertEqual(features(scores), features(mirrored))
        self.assertEqual(predict(scores, fixture_model()), predict(mirrored, fixture_model()))

    def test_bad_input(self):
        for x in (-1, 1.2, float("nan")):
            with self.assertRaises(ValueError):
                features(views(x))
        with self.assertRaises(ValueError):
            features(views(.80)[:1])

    def test_monotone_boundaries(self):
        params = fixture_model()
        scores = [predict(views(i/10), params)["score"] for i in range(11)]
        self.assertEqual(scores, sorted(scores))
        self.assertTrue(0 < scores[0] < scores[-1] < 1)
        self.assertTrue(predict(views(.8), dict(params, threshold=scores[8]))["alarm"])

    def test_training_cannot_read_test_scores(self):
        with TemporaryDirectory() as directory:
            folder = Path(directory)
            (folder/"scores").mkdir()
            records = [dict(id="X", files=["a","b"], label=0, split="dev"),
                       dict(id="Y", files=["c","d"], label=1, split="test")]
            (folder/"split.json").write_text(json.dumps(records))
            row = dict(id="X", label=0, windows=[dict(views=views(.1))])
            (folder/"scores/X.json").write_text(json.dumps(row))
            self.assertEqual(load_split(folder, "dev"), [row])
            records[1]["files"][1] = "a"
            (folder/"split.json").write_text(json.dumps(records))
            with self.assertRaises(ValueError):
                load_split(folder, "dev")

    def test_intercept_is_included_during_fitting(self):
        # Equal class weights and identical features must yield zero bag logits.
        bag = [{"views": views(.5)}] * 3
        params = fit([dict(label=y, windows=bag) for y in (0, 1)], .2)
        self.assertAlmostEqual(params["bias"] + math.log(3)/6, 0, places=6)

    def test_at_least_five_per_class(self):
        with self.assertRaises(ValueError):
            train([dict(label=0),dict(label=1)])

    def test_no_missing_values_counted_as_negative(self):
        rows = [dict(a=True,b=False,both=False,either=True,learned=True,label=1)]
        self.assertEqual(metrics(rows)["learned"]["tp"], 1)
        rows[0]["learned"] = None
        self.assertNotIn("learned", metrics(rows))
