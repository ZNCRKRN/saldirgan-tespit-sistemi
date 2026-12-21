import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np
from app.replay_metrics import measure, summarize
from app.replay_report import render
from replay_test import playlist, report, save


def samples(values):
    return [{"time": i/4, "received": 10+i/4, "score": float(v), "warming": False,
             "alarm": bool(v), "host": None} for i,v in enumerate(values)]


class ReplayTest(unittest.TestCase):
    def test_unlabelled_event_has_no_latency(self):
        result = measure(samples([0,1,1,0,1]), 1.25)
        self.assertEqual(result["fps"], 4)
        self.assertIsNone(result["delay_s"])
        self.assertEqual(result["onsets_s"], [.25,1])

    def test_prior_alarm_and_late_alarms_do_not_count_as_timed_detection(self):
        row = measure(samples([0,1,1,1,0,1]), 1.5, .5, 1.25)
        self.assertTrue(row["early"])
        self.assertTrue(row["event_overlap"])
        self.assertIsNone(row["delay_s"])
        row = measure(samples([0,1,0,1,1,1]), 1.5, .5, 1.25)
        self.assertEqual(row["delay_s"], .25)

    def test_no_decision_or_broken_playback_is_invalid(self):
        for frames in [[], [{**s, "warming": True} for s in samples([1,1,1,1])], samples([0,1])]:
            with self.assertRaises(ValueError):
                measure(frames, 1.5)
        stats = summarize([{"error": "source error"}])
        self.assertIsNone(stats["accuracy"])
        self.assertEqual(stats["invalid"], 1)

    def test_summary_export_and_control_separation(self):
        item = dict(id="<x>", category="<b>test", previous=0, group="source",
                    file="source.avi", start_s=None, outcome="TN", samples=[],
                    **measure(samples([0,0,0]), .75))
        control = dict(item, previous=1, outcome="FN", start_s=0)
        data = report([item, control], 2, {})
        self.assertEqual(data["primary"]["accuracy"], 100)
        self.assertIsNone(data["primary"]["recall"])
        self.assertEqual(data["control"]["accuracy"], 0)
        self.assertEqual(data["control"]["timed_hits"], 0)
        self.assertNotIn("<b>test", render(data))
        with tempfile.TemporaryDirectory() as folder:
            save(Path(folder), data)
            self.assertTrue(all((Path(folder)/f).exists() for f in ("rapor.html","sonuc.json","sonuc.csv")))

    def test_paired_summary_skips_invalid_and_escapes_clip_names(self):
        from app.replay_report import paired_section
        rows = [
            dict(id="<hit>", full_alarm=False, alarm=True, label=1),
            dict(id="miss", full_alarm=True, alarm=False, label=1),
            dict(id="neg", full_alarm=True, alarm=False, label=0),
            dict(error="No frames"),
        ]
        section = paired_section(rows)
        self.assertIn("&lt;hit&gt;, neg", section)
        self.assertIn("Yanlışa dönen klipler · miss", section)
        self.assertIn("%66,7", section)
        self.assertIn("%33,3", section)
        self.assertEqual(paired_section([{"id": "default"}]), "")

    def test_local_playlist_validation(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            video = folder/"test.avi"
            out = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"MJPG"), 10, (64,48))
            for _ in range(30):
                out.write(np.zeros((48,64,3), dtype=np.uint8))
            out.release()
            path = folder/"list.csv"
            header = "id;file;label;category;start_s;end_s\n"
            valid = "v;test.avi;1;kavga;1;2\n"
            path.write_text(header+valid)
            self.assertEqual(playlist(path)[0]["duration_s"], 3)
            for invalid in [valid+valid, valid.replace("test.avi", "../test.avi"),
                            valid.replace(";1;2", ";2;4"), valid.replace(";1;kavga", ";0;kavga")]:
                path.write_text(header+invalid)
                with self.assertRaises(ValueError):
                    playlist(path)
