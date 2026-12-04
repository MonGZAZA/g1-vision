import unittest
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np

from vision.rfdetr_backend import RFDETRPersonDetector
from vision.tracker import Events, Tracker, associate_lidar_clusters


def measurement(box, score=0.9):
    return {"xy": np.array([2.0, 0.0]), "sigma": 0.08, "source": "lidar+camera",
            "det": {"box": box, "score": score, "low_confidence": score < 0.5,
                    "crowd_detection": True, "facing": None, "head_yaw_deg": None,
                    "body_yaw_deg": None, "face_score": 0.0}}


class CrowdTrackingTests(unittest.TestCase):
    def test_consistent_camera_identity_survives_extended_lidar_gap(self):
        tracker = Tracker(Events())
        fused = measurement([0, 0, 100, 200])
        fused["det"]["image_id"] = 12
        other = measurement([120, 0, 220, 200])
        other["det"]["image_id"] = 13
        for now in (1.0, 1.1, 1.2):
            tracker.step(now, [fused, other], lidar_active=True, require_camera=True)
        track, other_track = tracker.tracks
        for tick in range(1, 24):
            left, right = tick * 6, 120 - tick * 6
            det = {**fused["det"], "box": [left, 0, left + 100, 200], "appearance_consistent": True}
            other_det = {**other["det"], "box": [right, 0, right + 100, 200], "appearance_consistent": True}
            tick_time = 1.2 + tick * 0.4
            tracker.step(tick_time, [{"source": "camera", "visual_only": True, "det": other_det},
                                     {"source": "camera", "visual_only": True, "det": det}],
                         lidar_active=True, require_camera=True)
            self.assertEqual(det["track"], track.id)
            self.assertEqual(other_det["track"], other_track.id)
        self.assertEqual(track.hits, 3)
        self.assertEqual(track.lidar_verified_t, 1.2)
        det = {**fused["det"], "appearance_consistent": False}
        det.pop("track")
        tracker.step(tick_time + 0.5, [{"source": "camera", "visual_only": True, "det": det}],
                     lidar_active=True, require_camera=True)
        self.assertNotIn("track", det)

    def test_partial_lidar_return_requires_a_plausible_camera_person(self):
        cam = SimpleNamespace(h=480, project=lambda point: (320, 320))
        det = {"box": [270, 160, 370, 460]}
        cluster = {"x": 2.1, "y": 0.0, "range": 2.1, "bearing": 0, "bearing_lo": -3,
                   "person_like": False, "static": False, "n": 10, "size": 0.18,
                   "z_low": 1.0, "z_top": 1.1}
        geometry = (None, (-6, 0, 6), (2.3, 0), "feet")
        self.assertEqual(associate_lidar_clusters([det], [geometry], [cluster], cam)[0][0], 0)
        static = {**cluster, "static": True}
        self.assertIsNone(associate_lidar_clusters([det], [geometry], [static], cam)[0][0])
        rough = (*geometry[:3], "box_height_rough")
        self.assertIsNone(associate_lidar_clusters([det], [rough], [cluster], cam)[0][0])
        cam.project = lambda point: (320, 100)
        self.assertIsNone(associate_lidar_clusters([det], [geometry], [cluster], cam)[0][0])

    def test_recent_verified_image_id_bridges_missing_lidar_without_spawning(self):
        t = Tracker(Events())
        original = measurement([0, 0, 100, 200])
        original["det"]["image_id"] = 12
        t.step(1.0, [original], lidar_active=True, require_camera=True)
        track = t.tracks[0]
        unknown = {"source": "camera", "visual_only": True,
                   "det": {**original["det"], "image_id": 13}}
        unknown["det"].pop("track")
        bridge = {"source": "camera", "visual_only": True,
                  "det": {**original["det"], "box": [8, 0, 108, 200]}}
        t.step(1.5, [unknown, bridge], lidar_active=True, require_camera=True)
        self.assertEqual(t.tracks, [track])
        self.assertNotIn("track", unknown["det"])
        self.assertEqual(bridge["det"]["track"], track.id)
        self.assertEqual(track.t_seen, 1.5)
        self.assertEqual(track.hits, 1)
        bridge["det"].pop("track")
        t.step(2.1, [bridge], lidar_active=True, require_camera=True)
        self.assertNotIn("track", bridge["det"])

    def test_combined_view_uses_lidar_only_for_recent_camera_tracks(self):
        t = Tracker(Events())
        lidar = {"xy": np.array([2.0, 0.0]), "sigma": 0.08, "source": "lidar"}
        t.step(1.0, [lidar], lidar_active=True, require_camera=True)
        self.assertEqual(t.tracks, [])
        t.step(1.1, [measurement([0, 0, 100, 200])], lidar_active=True, require_camera=True)
        track = t.tracks[0]
        t.step(1.3, [lidar], lidar_active=True, require_camera=True)
        self.assertEqual(t.tracks, [track])
        self.assertEqual(track.t_seen, 1.3)
        t.step(1.7, [lidar], lidar_active=True, require_camera=True)
        self.assertEqual(t.tracks, [track])
        self.assertEqual(track.t_seen, 1.3)

    def test_lidar_continues_a_known_person_outside_camera_view(self):
        t = Tracker(Events())
        cam = SimpleNamespace(in_view=lambda x, y: x >= 0)
        fused = {**measurement([0, 0, 100, 200]), "xy": np.array([-2.0, 0.0])}
        lidar = {"xy": fused["xy"], "sigma": 0.08, "source": "lidar"}
        t.step(1.0, [fused], cam, lidar_active=True, require_camera=True)
        track = t.tracks[0]
        t.step(1.6, [lidar], cam, lidar_active=True, require_camera=True)
        self.assertEqual(t.tracks, [track])
        self.assertEqual(track.t_seen, 1.6)
        t.step(3.1, [lidar], cam, lidar_active=True, require_camera=True)
        self.assertEqual(t.tracks, [])

    def test_weak_detection_cannot_start_track(self):
        t = Tracker(Events())
        t.step(1.0, [measurement([0, 0, 100, 200], 0.3)])
        self.assertEqual(t.tracks, [])

    def test_weak_detection_recovers_same_confirmed_id(self):
        t = Tracker(Events())
        for now in (1.0, 1.1, 1.2, 1.3):
            t.step(now, [measurement([0, 0, 100, 200])])
        identity = t.tracks[0].id
        t.step(1.4, [])  # brief occlusion
        t.step(1.5, [measurement([5, 0, 105, 200], 0.3)])
        self.assertEqual(len(t.tracks), 1)
        self.assertEqual(t.tracks[0].id, identity)
        self.assertEqual(t.tracks[0].t_seen, 1.5)

    def test_shared_lidar_position_uses_image_continuity(self):
        t = Tracker(Events())
        left, right = [0, 0, 100, 200], [60, 0, 160, 200]
        t.step(1.0, [measurement(left), measurement(right)])
        identities = [tr.id for tr in t.tracks]
        ms = [measurement(right), measurement(left)]
        t.step(1.1, ms)
        self.assertEqual(ms[0]["det"]["track"], identities[1])
        self.assertEqual(ms[1]["det"]["track"], identities[0])

    def test_crossing_people_follow_predicted_image_motion(self):
        t = Tracker(Events())
        t.step(1.0, [measurement([0, 0, 50, 100]), measurement([100, 0, 150, 100])])
        left_id, right_id = [tr.id for tr in t.tracks]
        t.tracks[0].image_velocity = np.array([100, 0, 100, 0])
        t.tracks[1].image_velocity = np.array([-100, 0, -100, 0])
        ms = [measurement([60, 0, 110, 100]), measurement([40, 0, 90, 100])]
        t.step(1.4, ms)
        self.assertEqual(ms[0]["det"]["track"], right_id)
        self.assertEqual(ms[1]["det"]["track"], left_id)


class RFAdapterTests(unittest.TestCase):
    def test_crop_features_are_translated_without_losing_gestures_or_mouth(self):
        d = RFDETRPersonDetector.__new__(RFDETRPersonDetector)
        world = np.ones((33, 3))
        pose = {"px": np.ones((33, 2)), "vis": np.ones(33), "centre": [5, 6],
                "ankle_px": [7, 8], "face_box": [1, 2, 3, 4],
                "lip_pts": [[1, 2], [3, 4]], "mouth_openness": 0.4,
                "world_lms": world}
        d.pose = SimpleNamespace(detect=Mock(return_value=[pose]))
        out = d._person(np.zeros((300, 300, 3), dtype=np.uint8), [10, 20, 100, 200], 0.9)
        # 15% horizontal / 10% vertical padding starts this crop at (0, 2).
        np.testing.assert_equal(out["px"][0], [1, 3])
        self.assertEqual(out["face_box"], [1, 4, 3, 6])
        self.assertEqual(out["lip_pts"], [[1, 4], [3, 6]])
        self.assertEqual(out["mouth_openness"], 0.4)
        self.assertIs(out["world_lms"], world)

    def test_overlapping_people_survive_without_pose(self):
        d = RFDETRPersonDetector.__new__(RFDETRPersonDetector)
        d.max_people, d.ms = 35, 0
        d.rf = SimpleNamespace(class_names={1: "person", 18: "dog"}, predict=Mock(return_value=SimpleNamespace(
            xyxy=np.array([[0, 0, 100, 200], [10, 0, 110, 200], [0, 0, 50, 50]]),
            confidence=np.array([0.9, 0.8, 0.9]), class_id=np.array([1, 1, 18]))))
        d.pose = SimpleNamespace(detect=Mock(return_value=[]), _face=Mock(return_value={}))
        out = d.detect(np.zeros((240, 320, 3), dtype=np.uint8))
        self.assertEqual(len(out), 2)
        self.assertTrue(all(x["px"] is None for x in out))
        self.assertTrue(all(x["crowd_detection"] for x in out))

    def test_sparse_coco_ids_use_resolved_names(self):
        d = RFDETRPersonDetector.__new__(RFDETRPersonDetector)
        d.max_people, d.ms = 35, 0
        d.rf = SimpleNamespace(class_names=["person", "bicycle"], predict=Mock(return_value=SimpleNamespace(
            xyxy=np.array([[0, 0, 100, 200]]), confidence=np.array([0.9]),
            class_id=np.array([1]), data={"class_name": np.array(["person"])})))
        d.pose = SimpleNamespace(detect=Mock(return_value=[]), _face=Mock(return_value={}))
        self.assertEqual(len(d.detect(np.zeros((240, 320, 3), dtype=np.uint8))), 1)


if __name__ == "__main__":
    unittest.main()
