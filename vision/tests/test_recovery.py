import threading
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from vision.service import Vision
from vision.tracker import Events, Track, Tracker


class RecoveryTests(unittest.TestCase):
    def test_detector_recovers_on_next_frame(self):
        v = Vision.__new__(Vision)
        v.lock = threading.Lock()
        v.detector = SimpleNamespace(detect=Mock(side_effect=[RuntimeError("inference failed"), []]))
        v.detector_errors = 0
        v.dets = [{"old": True}]
        image = np.zeros((10, 20, 3), dtype=np.uint8)
        with patch("vision.service.time.sleep"):
            self.assertFalse(v._detect_frame(image, 10.0))
            self.assertEqual(v.dets, [])
            self.assertIn("inference failed", v.detector_error)
            self.assertTrue(v._detect_frame(image, 10.1))
        self.assertEqual(v.detector_errors, 1)
        self.assertEqual(v.detector_error, "")
        self.assertEqual(v.det_t, 10.1)

    def test_sensor_outage_expires_track_once(self):
        events = Events()
        tracker = Tracker(events)
        track = Track([2, 0], 10.0, 0.1)
        track.confirmed_sent = True
        track.hits = 5
        tracker.tracks = [track]
        tracker.expire(11.0)
        self.assertEqual(len(tracker.tracks), 1)
        tracker.expire(12.0)
        tracker.expire(13.0)
        self.assertEqual(tracker.tracks, [])
        self.assertEqual([e["type"] for e in events.items], ["person_left"])

    def test_fusion_expires_people_when_camera_stops(self):
        v = Vision.__new__(Vision)
        v.geom = v.lidar = None
        v.cam = SimpleNamespace(set_pose=Mock())
        v.cam_mount = {"pos": [0, 0, 1], "rpy_deg": [0, 0, 0]}
        v.lock = threading.Lock()
        v.dets, v.det_t, v.det_new, v.frame = [], 10.0, False, None
        v.detector_error = ""
        v.clusters = []
        v.view = {"dets": [{"stale": True}]}
        events = Events()
        v.tracker = Tracker(events)
        tr = Track([2, 0], 10.0, 0.1)
        tr.hits, tr.confirmed_sent = 5, True
        v.tracker.tracks = [tr]
        v._fuse(12.0)
        self.assertEqual(v.people, [])
        self.assertEqual(v.view["dets"], [])
        self.assertEqual(events.items[0]["type"], "person_left")


if __name__ == "__main__":
    unittest.main()
