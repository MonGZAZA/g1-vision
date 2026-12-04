"""Real model checks on rendered scenes, independent of service timing.

The detector receives pixels only. Scene definitions and expected results live
in this diagnostic tool, never in the production detector.
"""
import argparse
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import cv2
import mujoco
import numpy as np
import torch

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
from vision.rfdetr_backend import RFDETRPersonDetector
from vision.sim_sensors import SensorSim


def summary(det):
    return {k: det.get(k) for k in ("box", "score", "facing", "face_score", "face_box",
                                    "head_yaw_deg", "body_yaw_deg", "detection_source")}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--diagnose", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(4)
    options = SimpleNamespace(shop=str(HERE.parent / "shops/mockup/shop.json"),
                              scenario="empty", camera_mount="level", size=[640, 480],
                              hfov=69, port=0, lidar_port=0, joints_url="")
    # Build an isolated deterministic render, without sensor/network threads.
    with patch("threading.Thread.start"):
        sim = SensorSim(options)
    detector = RFDETRPersonDetector()
    cases = {"front": [(1.5, 0, "robot")], "two": [(2.5, .6, "robot"), (2.5, -.6, "robot")],
             "back": [(2.2, .4, 0)], "empty": []}
    failures = []
    with mujoco.Renderer(sim.m, 480, 640) as renderer:
        for name, people in cases.items():
            sim.set_scenario({"people": [{"start": [x, y], "steps": [{"wait": 7, "face": face}]}
                                          for x, y, face in people]})
            sim._pose(1)
            renderer.update_scene(sim.d, camera="vision_cam")
            image = cv2.cvtColor(renderer.render(), cv2.COLOR_RGB2BGR)
            _, jpg = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 85])
            image = cv2.imdecode(jpg, cv2.IMREAD_COLOR)
            detector.identities.tracks.clear()
            detections = detector.detect(image)
            strong = [d for d in detections if not d["low_confidence"]]
            print(json.dumps({"scene": name, "detections": [summary(d) for d in detections]}), flush=True)
            if args.diagnose:
                full = detector.pose.detect(image)
                crops = [detector._person(image, d["box"], d["score"]) for d in detections]
                print(json.dumps({"scene": name, "full_frame_poses": [summary(d) for d in full],
                                  "unfiltered_crops": [summary(d) for d in crops]}), flush=True)
            expected_facing = name in ("front", "two")
            ok = len(strong) == len(people) and all(d["facing"] is expected_facing for d in strong)
            if not ok:
                failures.append(name)
    sim.udp.close()
    if failures:
        raise SystemExit("Failed scenes: " + ", ".join(failures))
    print("4/4 rendered scene checks passed", flush=True)


if __name__ == "__main__":
    main()
