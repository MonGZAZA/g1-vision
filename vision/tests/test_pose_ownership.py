import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch
import numpy as np
from vision.crowd import ImageIdentities, coherent_torso, pose_owner
from vision.rfdetr_backend import RFDETRPersonDetector
from vision.tracker import Events, Tracker
from test_crowd_tracking import measurement


def pose(x, y):
    px = np.tile([float(x), float(y)], (33, 1))
    px[[11,12], 1] -= 15
    px[[23,24], 1] += 15
    return {"px": px, "vis": np.ones(33),
            "centre": [x, y], "ankle_px": None, "face_box": None, "lip_pts": None,
            "world_lms": None, "mouth_openness": None}


class OwnershipTests(unittest.TestCase):
    def test_parallel_box_results_stay_with_the_submitted_owner(self):
        from vision.box_pose import BoxPose

        class OutOfOrderQueue:
            def __init__(self):
                self.pending = []

            def start_async(self, data, item):
                self.pending.append((data[0], item))

            def wait_all(self):
                for value, (results, index) in reversed(self.pending):
                    results[index] = value

        worker = BoxPose.__new__(BoxPose)
        worker.queue = OutOfOrderQueue()
        worker._prepare = lambda image, box: (box[0], 1, 0, 0)
        worker._decode = lambda output, crop, boxes, owner: (owner, output)
        self.assertEqual(worker.detect_many(None, [[10, 0, 30, 80], [50, 0, 80, 90]], [1, 0]),
                         [(1, 50), (0, 10)])

    def test_dark_box_pose_only_adds_overlay_fields(self):
        detector = RFDETRPersonDetector.__new__(RFDETRPersonDetector)
        detector.box_pose_asset = object()
        detector.box_pose = SimpleNamespace(detect_many=Mock(return_value=[(pose(60, 80)["px"], np.ones(33))]))
        detector.identities = SimpleNamespace(tracks={7: {"appearance": np.ones(1), "seen": 1.0}})
        box = [40, 35, 80, 125]
        image = np.zeros((150, 140, 3), np.uint8)
        result = dict(box=box, image_id=7, score=.4, px=None, centre=[60, 80], low_confidence=True)
        original = result.copy()
        detector._recover_box_poses(image, [result])
        self.assertTrue(result.pop("pose_overlay_only"))
        self.assertEqual(result.pop("vis").shape, (33,))
        self.assertEqual(result.pop("px").shape, (33, 2))
        del original["px"]
        self.assertEqual(result, original)

    def test_low_light_pose_maps_to_native_pixels_and_face_uses_original_crop(self):
        d = RFDETRPersonDetector.__new__(RFDETRPersonDetector)
        d.low_light_contrast = object()
        native = pose(24, 46)
        candidate = native.copy()
        candidate.update(px=native["px"] * 3, centre=np.array(native["centre"]) * 3)
        d._low_light_crops = lambda crop: [np.zeros((crop.shape[0]*3, crop.shape[1]*3, 3), np.uint8)]
        d.pose = SimpleNamespace(detect=Mock(side_effect=[[], [candidate]]),
                                 _face=Mock(return_value={"face_score": 0, "facing": False}))
        image = np.zeros((150, 140, 3), np.uint8)
        box = [40, 35, 80, 125]
        result = d._person(image, box, .9, ownership_boxes=[box], owner_index=0)
        np.testing.assert_allclose(result["px"], native["px"]+[34, 26])
        self.assertTrue(np.shares_memory(d.pose._face.call_args.args[0], image))
        self.assertEqual(result["box"], box)

    def test_neighbour_returned_first_is_not_assigned_to_target(self):
        d = RFDETRPersonDetector.__new__(RFDETRPersonDetector)
        d.pose = SimpleNamespace(detect=Mock(return_value=[pose(110, 80), pose(50, 80)]))
        boxes = [[0, 0, 100, 200], [80, 0, 180, 200]]
        result = d._person(np.zeros((240, 240, 3), np.uint8), boxes[0], .9,
                           ownership_boxes=boxes, owner_index=0)
        self.assertEqual(result["centre"], [50.0, 80.0])

    def test_identical_overlapping_boxes_are_ambiguous(self):
        p = pose(50, 80)
        self.assertIsNone(pose_owner(p["px"], p["vis"], [[0, 0, 100, 200]]*2))

    def test_mixed_torso_is_rejected(self):
        p = pose(50, 80)
        p["px"][23:25] = [170, 80]
        self.assertIsNone(pose_owner(p["px"], p["vis"], [[0, 0, 100, 200], [120, 0, 220, 200]]))

    def test_crossing_limbs_do_not_change_owner(self):
        p = pose(50, 80)
        p["px"][15:23] = [170, 80]
        self.assertEqual(pose_owner(p["px"], p["vis"], [[0, 0, 100, 200], [120, 0, 220, 200]]), 0)

    def test_neighbour_face_cannot_supply_talking_or_demographics(self):
        d = RFDETRPersonDetector.__new__(RFDETRPersonDetector)
        p = pose(50, 80)
        p.update(face_box=[100, 10, 120, 30], face_score=.95, facing=True,
                 head_yaw_deg=0, mouth_openness=.4, lip_pts=[[105, 20]])
        d.pose = SimpleNamespace(detect=Mock(return_value=[p]))
        result = d._person(np.zeros((240, 240, 3), np.uint8), [0, 0, 100, 200], .9,
                           ownership_boxes=[[0, 0, 100, 200], [80, 0, 180, 200]], owner_index=0)
        self.assertIsNone(result["face_box"])
        self.assertIsNone(result["mouth_openness"])
        self.assertIsNone(result["facing"])

    def test_missing_pose_cannot_keep_old_pointing_active(self):
        t = Tracker(Events())
        for now in (0.8, 0.9, 1.0):
            t.step(now, [measurement([0, 0, 100, 200])])
        tr = t.tracks[0]
        px = np.zeros((33, 2))
        vis = np.zeros(33)
        joints = [11, 12, 13, 15, 23, 24]
        px[joints] = [[50, 70], [80, 70], [30, 70], [10, 70], [50, 120], [80, 120]]
        vis[joints] = 1
        with patch("vision.tracker._GESTURE_CLF", SimpleNamespace(loaded=False)):
            tr.update_gesture(px, vis, None, 1)
        tr.pose_seen_t = tr.camera_seen_t = 1
        self.assertEqual(tr.summary(1.1)["gesture"], "point")
        t._events(tr, 1.1)
        event = next(e for e in t.events.items if e["type"] == "person_point")
        self.assertEqual(event["pointing_arm"], "left")
        for field in ("pointing_vector", "pointing_yaw_deg", "pointing_pitch_deg", "pointing_ray_2d"):
            self.assertNotIn(field, event)
            self.assertNotIn(field, event["person"])
        t.step(2, [measurement([0, 0, 100, 200])])
        self.assertEqual(tr.summary(2)["gesture"], "still")


class IdentityTests(unittest.TestCase):
    def test_short_occluded_box_does_not_break_following_full_box(self):
        tracker = ImageIdentities()
        image = np.full((200, 200, 3), 110, np.uint8)
        first = tracker.update([([78, 35, 158, 170], .9)], now=1, image=image)
        weak = tracker.update([([100, 48, 151, 122], .4)], now=1.08, image=image)
        self.assertEqual(weak, first)
        reappeared = tracker.update([([15, 35, 95, 170], .9)], now=1.24, image=image)
        self.assertEqual(reappeared, first)

    def test_dark_neighbour_cannot_take_a_small_light_shirt_track(self):
        tracker = ImageIdentities()
        light = [60, 20, 84, 90]
        dark = [45, 20, 69, 90]
        frame = np.zeros((120, 140, 3), np.uint8)
        frame[20:90, 60:84] = 145
        original = tracker.update([(light, .9)], now=1, image=frame)[0]
        neighbour = tracker.update([(dark, .9)], now=1.1, image=np.full_like(frame, 15))[0]
        self.assertNotEqual(neighbour, original)
        self.assertEqual(tracker.update([(light, .9)], now=1.2, image=frame)[0], original)

    def test_clothing_prevents_swap_when_motion_is_ambiguous(self):
        tracker = ImageIdentities()
        boxes = [([10, 10, 60, 110], .9), ([60, 10, 110, 110], .9)]
        frame = np.zeros((120, 120, 3), np.uint8)
        frame[:, 10:60] = (15, 15, 240)
        frame[:, 60:110] = (240, 15, 15)
        original = tracker.update(boxes, now=1, image=frame)
        crossed = [([31, 10, 81, 110], .9), ([39, 10, 89, 110], .9)]
        # The two central sampling strips can overlap fully at the instant of
        # crossing. Evaluate clothing when the people emerge on opposite sides.
        tracker.tracks[original[0]]["box"] = np.array(crossed[0][0], float)
        tracker.tracks[original[1]]["box"] = np.array(crossed[1][0], float)
        self.assertEqual(tracker.update(boxes, now=1.1, image=frame[:, ::-1].copy()), original[::-1])

    def test_torso_gate_requires_shoulders_and_hips(self):
        p = pose(45, 75)
        self.assertTrue(coherent_torso(p["px"], p["vis"], [0, 0, 100, 200]))
        p["vis"][[23, 24]] = .1
        self.assertFalse(coherent_torso(p["px"], p["vis"], [0, 0, 100, 200]))

    def test_image_id_reset_recovers_service_track_only_when_old_id_absent(self):
        t = Tracker(Events())
        m = measurement([0, 0, 100, 200])
        m["det"]["image_id"] = 8
        t.step(1, [m])
        identity = t.tracks[0].id
        m = measurement([5, 0, 105, 200])
        m["det"]["image_id"] = 9
        t.step(1.1, [m])
        self.assertEqual(len(t.tracks), 1)
        self.assertEqual(m["det"]["track"], identity)

    def test_image_id_reset_cannot_steal_visible_neighbour_identity(self):
        t = Tracker(Events())
        m = measurement([0, 0, 100, 200])
        m["det"]["image_id"] = 8
        t.step(1, [m])
        identity = t.tracks[0].id
        old = measurement([0, 0, 100, 200])
        old["det"]["image_id"] = 8
        neighbour = measurement([5, 0, 105, 200])
        neighbour["det"]["image_id"] = 9
        t.step(1.1, [neighbour, old])
        self.assertEqual(old["det"]["track"], identity)
        self.assertNotEqual(neighbour["det"]["track"], identity)

    def test_score_reordering_does_not_starve_scheduling(self):
        t = ImageIdentities()
        people = [([i*100, 0, i*100+50, 100], .9) for i in range(9)]
        served = set()
        expected = set(t.update(people, now=1))
        for frame in range(3):
            ordered = people if frame % 2 == 0 else list(reversed(people))
            ids = t.update(ordered, now=1+frame*.1)
            selected = t.schedule(ids, [s for _, s in ordered], 3, now=1+frame*.1)
            served.update(ids[j] for j in selected)
        self.assertEqual(served, expected)

    def test_motion_is_learned_across_crossing(self):
        t = ImageIdentities()
        first = None
        for step in range(9):
            x, other = step*15, 130-step*15
            people = [([x, 0, x+40, 100], .9), ([other, 0, other+40, 100], .8)]
            ids = t.update(people, now=1+step*.1)
            if first is None:
                first = ids
            self.assertEqual(ids, first)

    def test_image_identity_survives_camera_depth_jump(self):
        t = Tracker(Events())
        m = measurement([0, 0, 100, 200])
        m["source"] = "camera"
        m["det"]["image_id"] = 8
        t.step(1, [m])
        original = t.tracks[0].id
        m = measurement([0, 0, 100, 200])
        m["source"], m["xy"] = "camera", np.array([10.0, 0])
        m["det"]["image_id"] = 8
        t.step(1.1, [m])
        self.assertEqual(len(t.tracks), 1)
        self.assertEqual(m["det"]["track"], original)
