from unittest import TestCase

import numpy as np

from offline_person_focus import choose_pair, motion_map
from app.ml.types import PersonDetection, BBox
from compare_person_focus import decisions


def person(x, y=50, h=60):
    return PersonDetection(BBox(x, y, 25, h), score=.9)


class PersonFocusTests(TestCase):
    def setUp(self):
        self.motion = np.zeros((90, 160))

    def pick(self, first, second=()):
        return choose_pair(first, second, self.motion, 320, 180)

    def test_distant_or_single_person_cannot_generate_a_crop(self):
        self.assertIsNone(self.pick([]))
        self.assertIsNone(self.pick([person(0)]))
        self.assertIsNone(self.pick([person(0), person(265)]))
        self.assertIsNone(self.pick([person(0), person(34, h=16)]))

    def test_crop_is_clamped_and_spans_pair_motion(self):
        rect = self.pick([person(0), person(70)], [person(25), person(54)])
        x, y, right, bottom = rect
        self.assertEqual(x, 0)
        self.assertLessEqual(y, 50)
        self.assertGreaterEqual(right, 95)
        self.assertGreaterEqual(bottom, 110)
        self.assertLessEqual(bottom, 180)
        self.assertLessEqual(right, 320)

    def test_approaching_pair_beats_equally_close_stationary_pair(self):
        first = [person(0), person(30), person(185), person(273)]
        second = [person(0), person(30), person(210), person(240)]
        self.assertGreater(self.pick(first, second)[0], 90)

    def test_local_activity_breaks_tie_but_global_flicker_does_not(self):
        self.motion[:, 100:] = 8.
        box = self.pick([person(0), person(30), person(210), person(240)])
        self.assertGreater(box[0], 100)
        frames = [np.full((180, 320, 3), i * 10, np.uint8) for i in range(16)]
        self.assertFalse(motion_map(frames).any())

    def test_primary_alarm_is_never_vetoed(self):
        for crop in (None, .3, .96):
            d = decisions([dict(time=1.6, full=.82, fixed=.1, focus=crop)], .82)
            self.assertTrue(d['full'] and d['dynamic'] and d['repeated'])
        self.assertFalse(any(decisions([], .82).values()))

    def test_repeat_needs_adjacent_positive_windows_without_interruption(self):
        def row(t, crop):
            return dict(time=t, full=.2, fixed=.1, focus=crop)
        a = row(1.6, .82)
        self.assertTrue(decisions([a], .82)['dynamic'])
        self.assertFalse(decisions([a], .82)['repeated'])
        self.assertTrue(decisions([a, row(2.4, .84)], .82)['repeated'])
        self.assertFalse(decisions([a, row(3.2, .84)], .82)['repeated'])
        self.assertFalse(decisions([a, row(2., None), row(2.4, .84)], .82)['repeated'])

    def test_fixed_support_must_occur_in_same_window(self):
        a = dict(time=1.6, full=.1, fixed=.79, focus=.92)
        b = dict(time=2.4, full=.1, fixed=.90, focus=.79)
        self.assertFalse(decisions([a, b], .82)['confirmed'])
        self.assertTrue(decisions([dict(a, fixed=.82)], .82)['confirmed'])
