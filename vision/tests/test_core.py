import unittest

import numpy as np

from vision.lidar import safety_sector_ranges
from vision.tracker import Events, Track, Tracker


class SafetyRangesTests(unittest.TestCase):
    def test_isolated_close_return_is_rejected(self):
        pts = np.array([
            [0.50, 0.00, 1.0],  # one spurious close return
            [1.40, 0.01, 1.0],
            [1.41, -0.01, 1.0],
            [1.42, 0.02, 1.0],
        ])
        self.assertEqual(safety_sector_ranges(pts)["front"], 1.41)

    def test_supported_close_obstacle_is_reported(self):
        pts = np.array([
            [0.70, 0.00, 1.0],
            [0.71, 0.01, 1.1],
            [0.72, -0.01, 0.9],
            [1.50, 0.00, 1.0],
        ])
        self.assertEqual(safety_sector_ranges(pts)["front"], 0.72)

    def test_floor_and_overhead_returns_are_ignored(self):
        pts = np.array([
            [0.50, 0.00, 0.05],
            [0.51, 0.00, 1.95],
            [0.52, 0.00, 2.10],
        ])
        self.assertIsNone(safety_sector_ranges(pts)["front"])


class EngagementTests(unittest.TestCase):
    @staticmethod
    def _track(now, velocity):
        tr = Track([1.5, 0.0], now, 0.08)
        tr.x[2:] = velocity
        tr.hits = 3
        tr.camera_ever = True
        tr.camera_seen_t = now
        tr.facing_t = now
        tr.facing_since = now - 0.6
        tr.source = "lidar+camera"
        return tr

    def test_facing_approach_emits_engaged(self):
        now = 10.0
        events = Events()
        tracker = Tracker(events)
        tracker._events(self._track(now, [-0.4, 0.0]), now)
        self.assertIn("person_engaged", [e["type"] for e in events.items])

    def test_facing_passer_by_does_not_emit_engaged(self):
        now = 10.0
        events = Events()
        tracker = Tracker(events)
        tracker._events(self._track(now, [0.0, 0.6]), now)
        self.assertNotIn("person_engaged", [e["type"] for e in events.items])

    def test_short_facing_duration_does_not_emit_engaged(self):
        now = 10.0
        events = Events()
        tracker = Tracker(events)
        tr = self._track(now, [-0.4, 0.0])
        tr.facing_since = now - 0.2
        tracker._events(tr, now)
        self.assertNotIn("person_engaged", [e["type"] for e in events.items])

    def test_stale_camera_resets_continuous_facing(self):
        now = 10.0
        events = Events()
        tracker = Tracker(events)
        tr = self._track(now, [-0.4, 0.0])
        tr.camera_seen_t = now - 1.0
        tracker._events(tr, now)
        self.assertIsNone(tr.facing_since)
        self.assertNotIn("person_engaged", [e["type"] for e in events.items])


class ProximityTimingTests(unittest.TestCase):
    def test_danger_is_immediate_and_clear_requires_two_seconds(self):
        events = Events()
        tracker = Tracker(events)
        tracker.proximity({"front": 0.9}, 0.0)
        self.assertEqual([e["type"] for e in events.items], ["too_close"])
        tracker.proximity({"front": 1.3}, 0.1)
        tracker.proximity({"front": 1.3}, 2.0)
        self.assertNotIn("clear", [e["type"] for e in events.items])
        tracker.proximity({"front": 1.3}, 2.2)
        self.assertEqual([e["type"] for e in events.items][-1], "clear")

if __name__ == "__main__":
    unittest.main()
