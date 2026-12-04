"""Run the existing MediaPipe landmark stage on an RF-DETR person crop."""

from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import cv2
import numpy as np
from scipy.special import expit

from .crowd import coherent_torso, pose_owner


class BoxPose:
    def __init__(self, asset):
        import openvino

        with ZipFile(asset) as bundle, TemporaryDirectory() as folder:
            path = Path(folder) / "pose_landmarks_detector.tflite"
            path.write_bytes(bundle.read(path.name))
            core = openvino.Core()
            model = core.read_model(str(path))
        if (tuple(model.input().shape) != (1, 256, 256, 3)
                or tuple(model.output(0).shape) != (1, 195) or tuple(model.output(1).shape) != (1, 1)):
            raise ValueError("Unsupported MediaPipe landmark tensor layout")
        # Exclude the unused segmentation, heatmap and world outputs.
        model = openvino.Model(
            [model.output(i).get_node().input_value(0) for i in (0, 1)], model.get_parameters())
        self.model = core.compile_model(model, "CPU", {"INFERENCE_NUM_THREADS": 4, "NUM_STREAMS": 2})
        self.queue = openvino.AsyncInferQueue(self.model, 2)
        self.queue.set_callback(self._collect)
        self.shadow_lut = np.round(255*(np.arange(256)/255)**.67).astype(np.uint8)

    @staticmethod
    def _collect(request, item):
        results, index = item
        results[index] = (request.get_output_tensor(0).data.copy(),
                          request.get_output_tensor(1).data.item())

    def _prepare(self, image, box):
        x0, y0, x1, y1 = box
        side = 1.25*max(x1-x0, y1-y0)
        scale = 256/side
        left, top = (x0+x1-side)/2, (y0+y1-side)/2
        transform = np.array([[scale, 0, -left*scale], [0, scale, -top*scale]])
        crop = cv2.warpAffine(image, transform, (256, 256), flags=cv2.INTER_LINEAR)
        rgb = cv2.cvtColor(cv2.LUT(crop, self.shadow_lut), cv2.COLOR_BGR2RGB)
        return rgb[None].astype(np.float32)/255, scale, left, top

    @staticmethod
    def _decode(output, geometry, boxes, owner):
        landmarks, presence = output
        if not presence >= .85:
            return None
        scale, left, top = geometry
        raw = landmarks.reshape(39, 5)[:33]
        if not np.isfinite(raw).all():
            return None
        px = raw[:, :2]/scale + [left, top]
        vis = expit(raw[:, 3:5]).min(axis=1)
        if coherent_torso(px, vis, boxes[owner]) and pose_owner(px, vis, boxes) == owner:
            return px, vis
        return None

    def detect_many(self, image, boxes, owners):
        geometry = []
        results = [None] * len(owners)
        try:
            for index, owner in enumerate(owners):
                tensor, *crop = self._prepare(image, boxes[owner])
                geometry.append(crop)
                self.queue.start_async([tensor], (results, index))
        finally:
            self.queue.wait_all()
        return [self._decode(output, crop, boxes, owner)
                for output, crop, owner in zip(results, geometry, owners)]
