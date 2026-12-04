import unittest
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np

from vision.rfdetr_backend import RFDETRPersonDetector


def full_pose(box, score=.9):
    x0, y0, x1, y1 = box
    w, h = x1-x0, y1-y0
    px = np.tile([(x0+x1)/2, y0+.43*h], (33, 1))
    px[[11, 12, 23, 24]] = [[x0+.3*w, y0+.3*h], [x0+.7*w, y0+.3*h],
                            [x0+.35*w, y0+.56*h], [x0+.65*w, y0+.56*h]]
    return dict(box=box, score=score, px=px, vis=np.ones(33),
                centre=px[[11, 12, 23, 24]].mean(axis=0).tolist(),
                face_box=[x0+.4*w, y0+.05*h, x0+.6*w, y0+.2*h], face_score=.9,
                facing=True, head_yaw_deg=0., body_yaw_deg=0.,
                shoulder_px=.4*w, torso_px=.26*h, ankle_px=[(x0+x1)/2, y1-2],
                world_lms=np.ones((33, 3)), lip_pts=[[x0+.5*w, y0+.18*h]], mouth_openness=.4)


def detector(boxes, scores, poses):
    d = RFDETRPersonDetector.__new__(RFDETRPersonDetector)
    d.max_people, d.ms = 35, 0
    d.rf = SimpleNamespace(class_names={1: "person"}, predict=Mock(return_value=SimpleNamespace(
        xyxy=np.asarray(boxes), confidence=np.asarray(scores), class_id=np.ones(len(boxes), int))))
    d.pose = SimpleNamespace(detect=Mock(return_value=poses), _face=Mock(return_value={}))
    return d


class HybridDetectionTests(unittest.TestCase):
    def test_two_independent_poses_recover_two_missing_rf_people(self):
        d = detector([], [], [full_pose([20, 10, 100, 210]), full_pose([160, 10, 240, 210])])
        out = d.detect(np.zeros((300, 300, 3), np.uint8))
        self.assertEqual(len(out), 2)
        self.assertEqual(len({p["image_id"] for p in out}), 2)
        self.assertTrue(all(p["facing"] and not p["low_confidence"] for p in out))
        self.assertTrue(all(p["detection_source"] == "mediapipe" for p in out))
        self.assertEqual(d.pose.detect.call_count, 1)

    def test_weak_box_is_corroborated_without_duplicate_or_second_pose_inference(self):
        p = full_pose([20, 10, 100, 210])
        d = detector([p["box"]], [.2], [p])
        out = d.detect(np.zeros((300, 300, 3), np.uint8))
        self.assertEqual(len(out), 1)
        self.assertEqual(out[0]["detection_source"], "rfdetr+mediapipe")
        self.assertAlmostEqual(out[0]["rfdetr_score"], .2)
        self.assertFalse(out[0]["low_confidence"])
        self.assertEqual(d.pose.detect.call_count, 1)

    def test_uncorroborated_weak_box_remains_recovery_only(self):
        out = RFDETRPersonDetector._fuse_proposals([([20, 10, 100, 210], .2)], [])
        self.assertEqual(out[0]["score"], .2)
        self.assertIsNone(out[0]["pose"])

    def test_ambiguous_pose_cannot_promote_either_box_or_spawn_duplicate(self):
        box = [20, 10, 100, 210]
        out = RFDETRPersonDetector._fuse_proposals([(box, .2), (box, .3)], [full_pose(box)])
        self.assertEqual(len(out), 2)
        self.assertTrue(all(p["score"] < .5 and p["pose"] is None for p in out))

    def test_low_confidence_or_invisible_torso_cannot_create_person(self):
        weak = full_pose([20, 10, 100, 210], .6)
        invisible = full_pose([160, 10, 240, 210])
        invisible["vis"][[11, 12, 23]] = 0
        self.assertEqual(RFDETRPersonDetector._fuse_proposals([], [weak, invisible]), [])

    def test_full_frame_coordinates_and_features_are_preserved(self):
        p = full_pose([120, 60, 220, 260])
        d = detector([p["box"]], [.9], [p])
        out = d.detect(np.zeros((320, 320, 3), np.uint8))[0]
        np.testing.assert_equal(out["px"], p["px"])
        self.assertEqual(out["face_box"], p["face_box"])
        self.assertEqual(out["lip_pts"], p["lip_pts"])
        self.assertEqual(out["ankle_px"], p["ankle_px"])
        self.assertIs(out["world_lms"], p["world_lms"])
        self.assertEqual(out["mouth_openness"], .4)

    def test_image_identity_survives_switch_to_pose_only_detection(self):
        p = full_pose([20, 10, 100, 210])
        d = detector([p["box"]], [.9], [p])
        image = np.zeros((300, 300, 3), np.uint8)
        first = d.detect(image)[0]
        d.rf.predict.return_value = SimpleNamespace(xyxy=np.empty((0, 4)),
                                                    confidence=[], class_id=[])
        second = d.detect(image)[0]
        self.assertEqual(first["image_id"], second["image_id"])
