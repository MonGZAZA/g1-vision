"""Async age/gender estimates using a checksum-pinned Apache-2.0 Intel model.

MiVOLO v2 weights are non-commercial and are not loaded. Legacy files are kept
on disk for recovery, but no fallback silently re-enables them.
"""
import hashlib
import queue
import threading
import time

import cv2
import numpy as np

from .commercial_assets import AGE_DIR, AGE_FILES


class AgeGenderEstimator:
    def __init__(self):
        self.fairface = self.mivolo = None  # backward-compatible status fields
        self.retail = None
        self.error = ""
        self.errors = 0
        self.backend = "Intel-age-gender-retail-0013"
        self.validated_age_range = [18, 75]
        try:
            import openvino as ov
            for name, expected in AGE_FILES.items():
                path = AGE_DIR / name
                if not path.is_file() or hashlib.sha384(path.read_bytes()).hexdigest() != expected:
                    raise ValueError(f"missing/unverified model asset: {name}; run tools/setup_commercial_age.py")
            self.retail = ov.Core().compile_model(
                str(AGE_DIR / "age-gender-recognition-retail-0013.xml"), "CPU")
            print("[vision] Apache-2.0 Intel age/gender model loaded (validated ages 18-75)", flush=True)
        except Exception as exc:
            self.error = f"{type(exc).__name__}: {exc}"
            print(f"[vision] age/gender unavailable: {self.error}", flush=True)
        self.queue = queue.Queue(maxsize=3)
        self.lock = threading.Lock()
        self.results, self.history, self.last_submitted = {}, {}, {}
        self.pending = set()
        self.active = None
        self.worker_thread = threading.Thread(target=self._worker, daemon=True)
        self.worker_thread.start()

    def submit(self, track_id, face_bgr, body_bgr=None):
        if self.retail is None or track_id is None or face_bgr is None or not face_bgr.size:
            return
        # Upsampling a distant face does not add the facial information required
        # by the model. Keep prior output, rather than infer on tiny face crops.
        if min(face_bgr.shape[:2]) < 62:
            return
        now = time.monotonic()
        with self.lock:
            if track_id in self.pending or now-self.last_submitted.get(track_id, -float("inf")) < 1.0:
                return
            if self.queue.full():
                try:
                    dropped, _ = self.queue.get_nowait()
                    self.pending.discard(dropped)
                    self.queue.task_done()
                except queue.Empty:
                    pass
            self.pending.add(track_id)
            self.last_submitted[track_id] = now
            self.queue.put_nowait((track_id, face_bgr.copy()))

    def get(self, track_id):
        with self.lock:
            result = self.results.get(track_id)
            return (result["gender"], result["age"]) if result else (None, None)

    def purge_tracks(self, active_track_ids):
        with self.lock:
            self.active = set(active_track_ids)
            for data in (self.results, self.history, self.last_submitted):
                for key in set(data)-self.active:
                    data.pop(key, None)

    def _worker(self):
        while True:
            track_id, face = self.queue.get()
            try:
                gender, value = self._predict(face)
                with self.lock:
                    if self.active is None or track_id in self.active:
                        history = self.history.setdefault(track_id, [])
                        history.append(value)
                        del history[:-5]
                        age = float(np.median(history))
                        self.results[track_id] = {"gender": gender, "age": f"{age:.0f}",
                                                  "age_val": age, "updated_at": time.time()}
            except Exception as exc:
                self.error = f"{type(exc).__name__}: {exc}"[:240]
                self.errors += 1
            finally:
                with self.lock:
                    self.pending.discard(track_id)
                self.queue.task_done()

    def _predict(self, face):
        # Publisher input: raw BGR NCHW 1x3x62x62. No ImageNet normalization.
        resized = cv2.resize(face, (62, 62)).astype(np.float32)
        blob = resized.transpose(2, 0, 1)[None]
        result = self.retail([blob])
        # IR revisions may expose age_conv3 or fc3_a as the age tensor name.
        outputs = [np.asarray(value).ravel() for value in result.values()]
        age_output = next(value for value in outputs if value.size == 1)
        probabilities = next(value for value in outputs if value.size == 2)
        if not np.isfinite(probabilities).all():
            raise ValueError("invalid model gender output")
        age = float(age_output[0]) * 100.0
        if not np.isfinite(age) or not 0 < age < 120:
            raise ValueError("invalid model age output")
        gender = ("Female", "Male")[int(np.argmax(probabilities))]
        return gender, age
