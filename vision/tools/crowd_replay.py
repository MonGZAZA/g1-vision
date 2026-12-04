"""Camera-only replay on a fixed grid or at camera speed with frame dropping."""
import argparse
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import cProfile

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from vision.rfdetr_backend import RFDETRPersonDetector
from vision.tracker import CameraModel, Events, Tracker


def video_frames(cap, first, stop, fps, stride, live):
    """Select the newest frame on the source clock when inference is ready."""
    cap.set(cv2.CAP_PROP_POS_FRAMES, first)
    origin = time.perf_counter()
    index = first
    while index < stop:
        if live:
            elapsed = time.perf_counter()-origin
            if elapsed >= (stop-first)/fps:
                break
            newest = first + int(elapsed*fps)//stride*stride
            while index < newest:
                if not cap.grab():
                    return
                index += 1
            if (index-first) % stride:
                if not cap.grab():
                    return
                index += 1
                continue
            delay = (index-first)/fps-elapsed
            if delay > 0:
                time.sleep(delay)
        ok, frame = cap.read()
        if not ok:
            break
        if (index-first) % stride == 0:
            yield index, frame, origin+(index-first)/fps
        index += 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--start", type=float, required=True)
    parser.add_argument("--seconds", type=float, default=8)
    parser.add_argument("--hz", type=float, default=10)
    parser.add_argument("--live", action="store_true", help="pace playback and skip frames when inference falls behind")
    parser.add_argument("--profile", action="store_true", help="save cProfile timings")
    parser.add_argument("--system-qos", action="store_true", help="use the Windows default process QoS for comparison")
    args = parser.parse_args()
    cap = cv2.VideoCapture(str(args.video))
    fps = cap.get(cv2.CAP_PROP_FPS)
    if not cap.isOpened() or not fps > 0:
        parser.error("video is unreadable or has no frame rate")
    detector = RFDETRPersonDetector(live_priority=not args.system_qos)
    centre = CameraModel(69, (640, 480))
    centre.set_pose(np.eye(3), np.array([0., 0., 1.]))
    tracker = Tracker(Events())
    first = round(args.start * fps)
    stop = round((args.start + args.seconds) * fps)
    stride = max(1, round(fps / args.hz))
    args.output.mkdir(parents=True, exist_ok=True)
    if args.live:
        # Warm CUDA and optional landmark inference outside the timed window.
        cap.set(cv2.CAP_PROP_POS_FRAMES, first)
        ok, warm = cap.read()
        if ok:
            for _ in range(3):
                detector.detect(warm)
        from vision.crowd import ImageIdentities
        detector.identities = ImageIdentities()
    profile = cProfile.Profile() if args.profile else None
    if profile:
        profile.enable()
    with (args.output / "predictions.jsonl").open("w") as output:
        for index, frame, capture in video_frames(cap, first, stop, fps, stride, args.live):
            start = time.perf_counter()
            now = 100 + index / fps
            # Use video time for association TTL and motion across offline
            # frames regardless of how long model inference takes.
            with patch("vision.crowd.time", SimpleNamespace(monotonic=lambda: now)):
                detections = detector.detect(frame)
            h, w = frame.shape[:2]
            centre.set_size((w, h))
            measurements = []
            for d in detections:
                xy, _ = centre.place(d)
                if xy is not None:
                    measurements.append(dict(xy=xy, source="camera",
                                             sigma=max(.2, .15*np.linalg.norm(xy)), det=d))
            tracker.step(now, measurements, centre)
            confirmed = {track.id for track in tracker.tracks if track.confirmed}
            records = []
            for d in detections:
                pose = d.get("px")
                records.append(dict(box=d["box"], track=d.get("track"), image_id=d.get("image_id"),
                                    confirmed=d.get("track") in confirmed, score=d["score"],
                                    pose=pose.tolist() if pose is not None else None,
                                    visibility=d["vis"].tolist() if pose is not None else None))
            done = time.perf_counter()
            output.write(json.dumps(dict(frame=index, seconds=index/fps, detections=records,
                                         ms=1000*(done-start), active_ids=sorted(confirmed),
                                         age_ms=1000*(done-capture) if args.live else None))+"\n")
            if not args.live and (index-first) % (stride*10) == 0:
                print(f"{args.video.name} {index/fps:.2f}s: {len(confirmed)} confirmed", flush=True)
                cv2.imwrite(str(args.output / f"frame_{index:06}.jpg"), frame)
    cap.release()
    detector.close()
    if profile:
        profile.disable()
        profile.dump_stats(str(args.output / "profile.pstats"))


if __name__ == "__main__":
    main()
