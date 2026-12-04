"""Apache-2.0 RF-DETR Small person boxes with existing MediaPipe features.

Only the publisher's Apache-licensed Small checkpoint is selected here. No
Ultralytics code, research-only crowd weights, or appearance/ReID model is used.
"""
import hashlib
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from zipfile import BadZipFile
from pathlib import Path

import cv2
import numpy as np
from .crowd import ImageIdentities, coherent_torso, pose_owner, iou


def _request_windows_high_qos():
    """Keep the live vision process out of EcoQoS on Windows."""
    import ctypes
    from ctypes import wintypes

    process_power_throttling = 4  # PROCESS_INFORMATION_CLASS
    execution_speed = 1  # PROCESS_POWER_THROTTLING_EXECUTION_SPEED

    class PowerThrottlingState(ctypes.Structure):
        _fields_ = [
            ("Version", wintypes.ULONG),
            ("ControlMask", wintypes.ULONG),
            ("StateMask", wintypes.ULONG),
        ]

    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    get_process = kernel.GetCurrentProcess
    get_process.argtypes = []
    get_process.restype = wintypes.HANDLE
    set_information = kernel.SetProcessInformation
    set_information.argtypes = [
        wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD,
    ]
    set_information.restype = wintypes.BOOL
    state = PowerThrottlingState(1, execution_speed, 0)
    if not set_information(get_process(), process_power_throttling,
                           ctypes.byref(state), ctypes.sizeof(state)):
        raise ctypes.WinError(ctypes.get_last_error())


class RFDETRPersonDetector:
    def __init__(self, model="full", max_people=35, gpu=True, weights=None, *, live_priority=True):
        import torch
        from rfdetr import RFDETRSmall
        from .detector import MODELS, PersonDetector

        # Leave CPU capacity for UDP reception, geometry and the fusion loop.
        # Tiny transformer CPU ops otherwise compete with those live threads.
        torch.set_num_threads(min(torch.get_num_threads(), 4))
        self.device = "cuda" if gpu and torch.cuda.is_available() else "cpu"
        if self.device == "cuda":
            # CUDA dispatch and CPU MediaPipe both depend on timely scheduling
            # even when a vision service runs without a foreground window.
            if live_priority and sys.platform == "win32":
                try:
                    _request_windows_high_qos()
                except (AttributeError, OSError) as exc:
                    print(f"[vision] Windows HighQoS unavailable: {exc}", flush=True)
            # Small crops and sparse optical flow do not benefit from waking
            # every OpenCV worker alongside MediaPipe and OpenVINO.
            cv2.setNumThreads(min(cv2.getNumThreads(), 2))
        self.weights = Path(weights) if weights else MODELS / "rf-detr-small.pth"
        self.weights.parent.mkdir(parents=True, exist_ok=True)
        self.rf = RFDETRSmall(device=self.device, pretrain_weights=str(self.weights))
        from rfdetr.utilities.class_names import prediction_labels
        self.class_names = prediction_labels(self.rf).class_id_to_name
        # IMAGE mode avoids transferring MediaPipe's temporal pose state between
        # different people's crops. Existing face and mouth processing is reused.
        self.pose = PersonDetector(model, max_people=4, gpu=False,
                                   backend="mediapipe", image_mode=True)
        # Full-frame temporal state is safe; crop temporal state is not, because
        # consecutive crops can contain different people. Keep them separate.
        self.scene_pose = PersonDetector(model, max_people=max_people, gpu=False,
                                         backend="mediapipe", image_mode=False)
        self.scene_worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="scene-pose") if self.device == "cuda" else None
        self.crop_worker_pose = (PersonDetector(model, max_people=4, gpu=False,
                                               backend="mediapipe", image_mode=True)
                                 if self.scene_worker is not None else None)
        self.max_people = max_people
        self.pose_budget = 6
        self.box_pose_budget = 4
        self.box_pose_asset = MODELS / f"pose_landmarker_{model}.task"
        self.box_pose = None
        self.low_light_contrast = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(3, 4))
        self.shadow_lut = np.round(255 * (np.arange(256)/255)**.55).astype(np.uint8)
        self.identities = ImageIdentities()
        self.delegate = f"RF-DETR-Small-{self.device.upper()}+MP-hybrid"
        self.ms = 0.0
        if self.weights.is_file():
            hasher = hashlib.sha256()
            with self.weights.open("rb") as checkpoint:
                for chunk in iter(lambda: checkpoint.read(1024 * 1024), b""):
                    hasher.update(chunk)
            digest = hasher.hexdigest()
            expected = "d81979a9213a2109345158ce9232668df4c1ae52e9b8db3f2ec0a8cbad959b33"
            if digest != expected:
                raise ValueError("RF-DETR Small checkpoint does not match the reviewed official artifact")
            self.provenance = {"model": "RF-DETR Small", "package": "rfdetr==1.12.1",
                               "sha256": digest, "weights": self.weights.name,
                               "license": "Apache-2.0",
                               "source": "https://repo.roboflow.com/rfdetr/small_coco/checkpoint_best_regular.pth",
                               "license_evidence": "https://github.com/roboflow/rf-detr#license"}
            self.weights.with_suffix(".provenance.json").write_text(
                json.dumps(self.provenance, indent=2), encoding="utf-8")

    def close(self):
        if self.scene_worker is not None:
            self.scene_worker.shutdown()

    def detect(self, bgr):
        t0 = time.perf_counter()
        scene = getattr(self, "scene_pose", self.pose)
        worker = getattr(self, "scene_worker", None)
        pending = worker.submit(scene.detect, bgr) if worker else None
        try:
            pred = self.rf.predict(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), threshold=0.15)
        finally:
            # Drain the other branch before accepting a new frame, even on error.
            if pending is not None:
                full_poses = pending.result()
        if pending is None:
            full_poses = scene.detect(bgr)
        names = getattr(self, "class_names", getattr(self.rf, "class_names", {}))
        resolved_names = getattr(pred, "data", {}).get("class_name")
        people = []
        for index, (box, score, label) in enumerate(zip(pred.xyxy, pred.confidence, pred.class_id)):
            # Resolve this version's class mapping rather than assuming that
            # COCO IDs and contiguous category indices are interchangeable.
            name = names.get(int(label), "") if isinstance(names, dict) else (
                names[int(label)] if 0 <= int(label) < len(names) else "")
            if resolved_names is not None:
                name = str(resolved_names[index])
            if name != "person":
                continue
            if not np.isfinite(box).all() or not np.isfinite(score):
                continue
            people.append((box, float(score)))
        # Independent full-frame poses recover people outside RF-DETR's domain
        # and avoid losing face context in tight crops. Both branches receive
        # pixels only; no simulator state, LiDAR truth or special-case thresholds.
        people = self._fuse_proposals(people, full_poses)[:self.max_people]
        if not hasattr(self, "identities"):
            self.identities = ImageIdentities()
        identities = self.identities.update([(p["box"], p["score"]) for p in people], image=bgr)
        budget = getattr(self, "pose_budget", 6)
        boxes = [p["box"] for p in people]
        small_dark = [self._small_dark(bgr, box, p["score"]) and key is not None
                      for box, p, key in zip(boxes, people, identities)]
        fast_path = any(small_dark) and self._load_box_pose()
        native_scores = []
        for p, key, dark in zip(people, identities, small_dark):
            identity = self.identities.tracks.get(key, {})
            elapsed = identity.get("seen", 0) - identity.get("pose_at", -float("inf"))
            due = not fast_path or not dark or elapsed >= .45
            native_scores.append(p["score"] if p["pose"] is None and due else 0)
        selected = self.identities.schedule(identities,
                                            native_scores, budget)
        def enrich(i, pose_detector=None):
            proposal = people[i]
            det = self._person(bgr, proposal["box"], proposal["score"], enrich_pose=i in selected,
                               ownership_boxes=boxes, owner_index=i, full_pose=proposal["pose"],
                               retry_low_light=not (fast_path and small_dark[i]), pose_detector=pose_detector)
            if det is not None:
                det["image_id"] = identities[i]
                identity = self.identities.tracks.get(identities[i], {})
                det["appearance_tracked"] = identity.get("appearance") is not None
                det["appearance_consistent"] = identity.get("appearance_consistent", False)
                det["detection_source"] = proposal["source"]
                det["rfdetr_score"] = proposal["rf_score"]
            return det

        # Native crops have separate MediaPipe and YuNet instances so state
        # and crop dimensions cannot cross between the two workers.
        side = sorted(selected)[::2] if worker and len(selected) >= 2 else []
        pending = worker.submit(lambda: {i: enrich(i, self.crop_worker_pose) for i in side}) if side else None
        try:
            completed = {i: enrich(i) for i in range(len(people)) if i not in side}
        finally:
            other = pending.result() if pending is not None else {}
        completed.update(other)
        out = [completed[i] for i in range(len(people)) if completed[i] is not None]
        self._recover_box_poses(bgr, out)
        elapsed = (time.perf_counter() - t0) * 1000
        self.ms = elapsed if not self.ms else 0.8 * self.ms + 0.2 * elapsed
        # RF-DETR already produces a set of instances. A second box-IoU NMS can
        # delete different people standing behind one another.
        return [d for d in out if d is not None]

    def _small_dark(self, image, box, score):
        if getattr(self, "box_pose_asset", None) is None:
            return False
        height, width = image.shape[:2]
        x0, y0, x1, y1 = map(int, box)
        if score < .25 or not 44 <= y1-y0 <= 110 or y1-y0 < .09*height or x1-x0 < 15:
            return False
        crop = image[max(0,y0):min(height,y1):2, max(0,x0):min(width,x1):2]
        return bool(crop.size and np.median(cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)) <= 85)

    def _load_box_pose(self):
        if getattr(self, "box_pose_asset", None) is None:
            return False
        if self.box_pose is None:
            try:
                from .box_pose import BoxPose
                self.box_pose = BoxPose(self.box_pose_asset)
            except (BadZipFile, ImportError, KeyError, OSError, RuntimeError, ValueError) as exc:
                print(f"[vision] box pose fallback unavailable: {exc}", flush=True)
                self.box_pose_asset = None
                return False
        return True

    def _recover_box_poses(self, image, detections):
        candidates = []
        for index, det in enumerate(detections):
            key = det["image_id"]
            identity = self.identities.tracks.get(key)
            if (identity is None or det["px"] is not None or
                    not self._small_dark(image, det["box"], det["score"])):
                continue
            candidates.append((identity.get("box_pose_at", -float("inf")), index, identity))
        if not candidates or not self._load_box_pose():
            return
        boxes = [det["box"] for det in detections]
        selected = sorted(candidates)[:getattr(self, "box_pose_budget", 4)]
        owners = [index for _, index, _ in selected]
        for _, _, identity in selected:
            identity["box_pose_at"] = identity["seen"]
        try:
            results = self.box_pose.detect_many(image, boxes, owners)
        except (RuntimeError, cv2.error) as exc:
            print(f"[vision] box pose fallback disabled: {exc}", flush=True)
            self.box_pose_asset = None
            return
        for index, result in zip(owners, results):
            if result is not None:
                detections[index].update(px=result[0], vis=result[1], pose_overlay_only=True)

    @staticmethod
    def _fuse_proposals(people, poses):
        """Use reliable independent poses without duplicating RF instances.

        A weak RF box becomes strong only with an independently confident pose.
        Uncorroborated weak boxes retain recovery-only semantics. Ambiguous
        ownership never promotes a box or creates a second overlapping person.
        Scores are branch confidence values, not calibrated fused probabilities.
        """
        proposals = [{"box": box, "score": score, "rf_score": score,
                      "pose": None, "source": "rfdetr"} for box, score in people]
        rf_boxes = [p["box"] for p in proposals]
        for pose in sorted(poses, key=lambda p: p["score"], reverse=True):
            px, vis = pose.get("px"), pose.get("vis")
            if px is None or vis is None or pose["score"] < .65:
                continue
            anchors = np.asarray(px)[[11, 12, 23, 24]]
            visible = np.asarray(vis)[[11, 12, 23, 24]] >= .5
            if visible.sum() < 3 or not np.isfinite(anchors[visible]).all():
                continue
            box = np.asarray(pose["box"], float).copy()
            if not np.isfinite(box).all() or np.any(box[2:]-box[:2] < 8):
                continue
            # Landmark boxes can start at the nose. Include a verified face so
            # fallback head ownership and tracking use the whole visible head.
            if pose.get("face_score", 0) >= .6 and pose.get("face_box") is not None:
                face = np.asarray(pose["face_box"], float)
                box[:2], box[2:] = np.minimum(box[:2], face[:2]), np.maximum(box[2:], face[2:])
            owner = pose_owner(px, vis, rf_boxes)
            if owner is not None:
                proposal = proposals[owner]
                if proposal["pose"] is None and coherent_torso(px, vis, proposal["box"]):
                    proposal.update(pose=pose, score=max(proposal["score"], float(pose["score"])),
                                    source="rfdetr+mediapipe")
                continue
            # Distinguish an absent RF instance from ambiguous existing boxes.
            # Never turn an ambiguous pose into a duplicate detection.
            def overlaps(existing):
                other = np.asarray(existing["box"], float)
                inside = np.all((anchors[visible] >= other[:2]) &
                                (anchors[visible] <= other[2:]), axis=1)
                return inside.mean() >= .5 or iou(box, other) >= .3
            if not coherent_torso(px, vis, box) or any(overlaps(p) for p in proposals):
                continue
            proposals.append({"box": box, "score": float(pose["score"]), "rf_score": None,
                              "pose": pose, "source": "mediapipe"})
        return sorted(proposals, key=lambda p: p["score"], reverse=True)

    def _person(self, image, box, score, enrich_pose=True, ownership_boxes=None, owner_index=None,
                full_pose=None, retry_low_light=True, pose_detector=None):
        h, w = image.shape[:2]
        x0, y0, x1, y1 = np.asarray(box, float)
        x0, x1 = max(0, int(x0)), min(w, int(x1))
        y0, y1 = max(0, int(y0)), min(h, int(y1))
        if x1 - x0 < 8 or y1 - y0 < 8:
            return None
        # Pose models need context around tight detector boxes, especially above
        # heads and beside wrists. Keep the original detection box for tracking.
        pad_x, pad_y = int(0.15 * (x1-x0)), int(0.10 * (y1-y0))
        cx0, cy0 = max(0, x0-pad_x), max(0, y0-pad_y)
        cx1, cy1 = min(w, x1+pad_x), min(h, y1+pad_y)
        crop = image[cy0:cy1, cx0:cx1]
        pose_detector = self.pose if pose_detector is None else pose_detector
        poses = ([full_pose] if full_pose is not None else
                 pose_detector.detect(crop) if score >= 0.5 and enrich_pose else [])
        offset = np.zeros(2) if full_pose is not None else np.array([cx0, cy0])
        if ownership_boxes is not None:
            poses = [p for p in poses
                     if coherent_torso(p["px"], p["vis"], box)
                     and pose_owner(p["px"] + offset, p["vis"], ownership_boxes) == owner_index]
            poses.sort(key=lambda p: np.linalg.norm(
                (np.asarray(p["centre"]) + offset - [(x0+x1)/2, (y0+y1)/2]) /
                [max(x1-x0, 1), max(y1-y0, 1)]))
        if (not poses and enrich_pose and retry_low_light and score >= .5 and ownership_boxes is not None
                and hasattr(self, "low_light_contrast") and y1-y0 <= 150):
            offset = np.array([cx0, cy0])
            for enhanced in self._low_light_crops(crop):
                scale = enhanced.shape[0] / crop.shape[0]
                for candidate in pose_detector.detect(enhanced):
                    px = candidate["px"] / scale
                    if (coherent_torso(px, candidate["vis"], box)
                            and pose_owner(px + offset, candidate["vis"], ownership_boxes) == owner_index):
                        # Photometric recovery supplies body landmarks only.
                        # Recompute face cues on the original native pixels.
                        pose = candidate.copy()
                        pose.update(px=px, centre=np.asarray(candidate["centre"]) / scale)
                        if candidate.get("ankle_px") is not None:
                            pose["ankle_px"] = np.asarray(candidate["ankle_px"]) / scale
                        for key in ("torso_px", "shoulder_px"):
                            if candidate.get(key) is not None:
                                pose[key] = float(candidate[key]) / scale
                        visible = pose["vis"] > .3
                        pose.update(pose_detector._face(crop, px, pose["vis"], visible))
                        poses = [pose]
                        break
                if poses:
                    break
        if poses:
            det = poses[0].copy()
            det["px"] = det["px"] + offset
            det["centre"] = (np.asarray(det["centre"]) + offset).tolist()
            for key in ("ankle_px",):
                if det.get(key) is not None:
                    det[key] = (np.asarray(det[key]) + offset).tolist()
            if det.get("face_box"):
                det["face_box"] = (np.asarray(det["face_box"]) + np.tile(offset, 2)).tolist()
            if det.get("lip_pts"):
                det["lip_pts"] = (np.asarray(det["lip_pts"]) + offset).astype(int).tolist()
        else:
            # Keep a person even without a complete skeleton. Missing pose is
            # represented as unavailable, never fabricated gesture landmarks.
            det = {"centre": [(x0+x1)/2, (y0+y1)/2], "px": None, "vis": None,
                   "torso_px": None, "shoulder_px": None, "ankle_px": None,
                   "body_yaw_deg": None, "world_lms": None, "facing": None,
                   "head_yaw_deg": None, "face_score": 0.0, "face_box": None,
                   "mouth_openness": None, "lip_pts": None}
            if score >= 0.5:
                # A visible face can survive a missing/occluded body skeleton.
                zeros = np.zeros(33)
                det.update(pose_detector._face(image, np.zeros((33, 2)), zeros,
                                          zeros.astype(bool),
                                          head_box=(x0, y0, x1, y0 + 0.4*(y1-y0))))
        det.update(box=[x0, y0, x1, y1], score=score,
                   low_confidence=score < 0.5, bbox_height_px=y1-y0, crowd_detection=True)
        if ownership_boxes is not None and det.get("face_score", 0) > 0:
            # A face in a padded crop can belong to a neighbour even when the
            # torso belongs to the target. Require a uniquely attributable head.
            face = np.asarray(det["face_box"], float)
            centre = (face[:2]+face[2:])/2
            candidates = []
            for j, other in enumerate(ownership_boxes):
                other = np.asarray(other, float)
                size = np.maximum(other[2:]-other[:2], 1)
                relative = (centre-other[:2])/size
                if 0 <= relative[0] <= 1 and 0 <= relative[1] <= .45:
                    candidates.append((float(np.linalg.norm(relative-[.5, .15])), j))
            candidates.sort()
            if (not candidates or candidates[0][1] != owner_index or
                    (len(candidates) > 1 and candidates[1][0]-candidates[0][0] < .08)):
                det.update(facing=None, face_score=0.0, face_box=None,
                           head_yaw_deg=None, mouth_openness=None, lip_pts=None)
        return det

    def _low_light_crops(self, crop):
        """Try local contrast first, then lift shadows with a global curve."""
        if not crop.size:
            return
        ycc = cv2.cvtColor(crop, cv2.COLOR_BGR2YCrCb)
        luma = ycc[:, :, 0]
        if np.median(luma) > 85 or np.percentile(luma, 90)-np.percentile(luma, 10) < 14:
            return
        for adjusted in (self.low_light_contrast.apply(luma), cv2.LUT(luma, self.shadow_lut)):
            ycc[:, :, 0] = adjusted
            lifted = cv2.cvtColor(ycc, cv2.COLOR_YCrCb2BGR)
            yield cv2.resize(lifted, None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC)
