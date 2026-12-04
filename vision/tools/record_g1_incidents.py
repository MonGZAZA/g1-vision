"""Keep two hours of local vision evidence independently of the vision service."""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
import time
from urllib.error import URLError
from urllib.request import ProxyHandler, build_opener


ROOT = Path(__file__).resolve().parents[2] / "cache" / "vision_qa" / "incident_recorder"
BASE = "http://127.0.0.1:8107"
HISTORY_MINUTES = 120
MINUTE = 60
FRAME_INTERVAL = 2


def preserve(prefix="incident"):
    """Copy available minutes into a directory outside the rolling buffer."""
    destination = ROOT / datetime.now().strftime(f"{prefix}_%Y%m%d_%H%M%S_%f")
    recent = int(time.time() // MINUTE) - 5
    for folder in (ROOT / "rolling").glob("minute_*"):
        try:
            start = int((folder / "sequence").read_text())
        except (OSError, ValueError):
            continue
        if start >= recent:
            shutil.copytree(folder, destination / str(start))
    print(destination if destination.exists() else "No recent incident data to preserve.", flush=True)


def record():
    opener = build_opener(ProxyHandler({}))

    def read(path, limit=1_048_576):
        with opener.open(BASE + path, timeout=1) as response:
            return response.read(limit)

    rolling = ROOT / "rolling"
    rolling.mkdir(parents=True, exist_ok=True)
    minute = None
    cursor = 0
    next_image = 0
    armed = False
    outage_started = None
    print(f"Recording local G1 evidence in {rolling}", flush=True)
    while True:
        started = time.monotonic()
        now = time.time()
        current = int(now // MINUTE)
        if minute != current:
            minute = current
            folder = rolling / f"minute_{minute % HISTORY_MINUTES:03d}"
            folder.mkdir(exist_ok=True)
            # Each slot holds only a minute of evidence and replaces its old contents.
            for previous in folder.glob("frame_*.jpg"):
                previous.unlink()
            (folder / "status.jsonl").write_text("")
            (folder / "sequence").write_text(str(minute))
        row = {"timestamp": datetime.fromtimestamp(now, timezone.utc).isoformat()}
        camera_fresh = lidar_fresh = False
        try:
            status = json.loads(read("/status"))
            row["status"] = status
            camera_fresh = bool((status.get("camera") or {}).get("detections_fresh"))
            lidar_fresh = bool((status.get("lidar") or {}).get("fresh"))
            people = json.loads(read("/people"))
            row["proximity"] = people["proximity"]
            if people["events_seq"] < cursor:
                cursor = 0
            events = json.loads(read(f"/events?after={cursor}&wait=0"))
            row["events"] = events["events"]
            cursor = events["seq"]
            if now >= next_image and camera_fresh:
                frame = read("/frame.jpg")
                if frame.startswith(b"\xff\xd8") and frame.endswith(b"\xff\xd9"):
                    name = f"frame_{int(now * 1000)}.jpg"
                    (folder / name).write_bytes(frame)
                    row["frame"] = name
                next_image = now + FRAME_INTERVAL
        except (OSError, URLError, ValueError, KeyError) as exc:
            row["read_error"] = str(exc)
        with (folder / "status.jsonl").open("a", encoding="utf-8") as log:
            log.write(json.dumps(row) + "\n")
        if camera_fresh and lidar_fresh:
            armed = True
            outage_started = None
        elif camera_fresh or lidar_fresh:
            outage_started = None
        elif armed:
            if outage_started is None:
                outage_started = started
            elif started - outage_started >= 3:
                preserve("feed_outage")
                armed = False
        time.sleep(max(0, 1 - (time.monotonic() - started)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preserve", action="store_true", help="save a copy of the last five minutes")
    if parser.parse_args().preserve:
        preserve()
    else:
        record()
