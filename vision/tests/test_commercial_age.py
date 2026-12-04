import queue
import threading
import unittest
from unittest.mock import Mock

import numpy as np

from vision.age_gender import AgeGenderEstimator


def estimator():
    e = AgeGenderEstimator.__new__(AgeGenderEstimator)
    e.retail = Mock(return_value={"age_tensor": np.array([.35]),
                                "gender_tensor": np.array([.8, .2])})
    e.queue = queue.Queue(maxsize=3)
    e.lock = threading.Lock()
    e.results, e.history, e.last_submitted = {}, {}, {}
    e.pending, e.active = set(), None
    e.error, e.errors = "", 0
    return e


class CommercialAgeTests(unittest.TestCase):
    def test_commercial_profile_blocks_unreviewed_detector(self):
        from types import SimpleNamespace
        from vision.service import Vision
        with self.assertRaisesRegex(ValueError, "legacy R-CNN"):
            Vision(SimpleNamespace(commercial=True, pose_backend="rcnn"))

    def test_raw_bgr_input_and_output_mapping(self):
        e = estimator()
        image = np.full((80, 80, 3), [10, 20, 30], dtype=np.uint8)
        gender, age = e._predict(image)
        self.assertEqual(gender, "Female")
        self.assertAlmostEqual(age, 35)
        blob = e.retail.call_args.args[0][0]
        self.assertEqual(blob.shape, (1, 3, 62, 62))
        np.testing.assert_equal(blob[0, :, 0, 0], [10, 20, 30])

    def test_tiny_faces_are_not_upscaled_into_estimates(self):
        e = estimator()
        e.submit(1, np.zeros((61, 100, 3), np.uint8))
        self.assertTrue(e.queue.empty())

    def test_late_inference_cannot_restore_departed_person(self):
        e = estimator()
        started, release = threading.Event(), threading.Event()

        def predict(face):
            started.set()
            release.wait(2)
            return "Female", 35

        e._predict = predict
        threading.Thread(target=e._worker, daemon=True).start()
        e.submit(7, np.zeros((80, 80, 3), np.uint8))
        self.assertTrue(started.wait(2))
        e.purge_tracks([])
        release.set()
        e.queue.join()
        self.assertEqual(e.get(7), (None, None))
        self.assertNotIn(7, e.history)

    def test_invalid_age_is_rejected(self):
        e = estimator()
        e.retail.return_value = {"a": np.array([np.nan]), "g": np.array([.1, .9])}
        with self.assertRaises(ValueError):
            e._predict(np.zeros((80, 80, 3), np.uint8))
