"""Exercise real RF-DETR weights without opening a webcam or HTTP server."""
import argparse
import json
import sys
import time
from types import SimpleNamespace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2
import numpy as np
import torch

from vision.rfdetr_backend import RFDETRPersonDetector


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--image", required=True, help="local consented/licensed image containing people")
    p.add_argument("--cpu", action="store_true")
    p.add_argument("--service", action="store_true", help="exercise tracking and demographics with the local image, no HTTP server")
    args = p.parse_args()
    torch.set_num_threads(4)
    img = cv2.imread(args.image)
    if img is None:
        p.error("cannot read image")
    if args.service:
        from vision.service import Vision
        options = SimpleNamespace(camera="image:" + str(Path(args.image).resolve()),
                                  camera_mount="laptop", lidar_port=0, lidar_mount="default",
                                  joints_url="none", max_fps=15, model="full", cpu=args.cpu,
                                  pose_backend="rfdetr", demographics=True, hfov=69,
                                  presence_url="")
        service = Vision(options)
        deadline = time.monotonic() + 30
        while time.monotonic() < deadline:
            people = service.snapshot()["people"]
            if people and any(p.get("gender") and p.get("age") for p in people):
                print(json.dumps({"service": "PASS", "confirmed_people": len(people),
                                  "demographics_updated": True,
                                  "detector_errors": service.detector_errors,
                                  "fusion_errors": service.fusion_errors}, indent=2))
                service.close()
                return
            time.sleep(0.2)
        status = service.status()
        service.close()
        raise AssertionError("service did not produce confirmed tracks with demographic updates: " +
                             json.dumps({k: status[k] for k in ("camera", "detector", "demographics")}))
    model = RFDETRPersonDetector(gpu=not args.cpu)
    assert model.detect(np.zeros_like(img)) == [], "blank image produced people"
    model.detect(img)  # warm up CUDA kernels before timing
    start = time.perf_counter()
    people = model.detect(img)
    elapsed_ms = (time.perf_counter() - start) * 1000
    assert people, "no people found in the supplied test image"
    assert all(np.isfinite(d["box"]).all() for d in people)
    assert all("mouth_openness" in d and "world_lms" in d for d in people)
    print(json.dumps({"backend": model.delegate, "people": len(people),
                      "poses": sum(d["px"] is not None for d in people),
                      "faces": sum(d.get("face_score", 0) > 0 for d in people),
                      "smoothed_ms": round(model.ms, 1),
                      "warm_frame_ms": round(elapsed_ms, 1),
                      "provenance": getattr(model, "provenance", {})}, indent=2))


if __name__ == "__main__":
    main()
