"""Image identity, fair pose scheduling and pose ownership.

No learned appearance embeddings or additional model weights are required.
"""
import itertools
import time

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment


def iou(a, b):
    a, b = np.asarray(a), np.asarray(b)
    intersection = np.maximum(0, np.minimum(a[2:], b[2:]) - np.maximum(a[:2], b[:2])).prod()
    union = np.maximum(0, a[2:]-a[:2]).prod() + np.maximum(0, b[2:]-b[:2]).prod() - intersection
    return float(intersection / max(union, 1e-6))


def clothing_descriptor(image, box):
    """Local colour histograms of the central upper and lower body."""
    x0, y0, x1, y1 = np.asarray(box, float)
    height, width = image.shape[:2]
    w, h = x1-x0, y1-y0
    left, right = np.clip([int(x0+.25*w), int(x1-.25*w)], 0, width)
    # Upsampling a thumbnail makes unstable colour bins look more precise.
    if right-left < 9 or h < 48:
        return None
    if (right-left < 22 or h < 84) and h < .12*height:
        return None
    strips = []
    for top, bottom, weight in ((.18, .46, .7), (.48, .72, .3)):
        a, b = np.clip([int(y0+top*h), int(y0+bottom*h)], 0, height)
        if b-a < 5:
            return None
        patch = image[a:b, left:right]
        if right-left >= 22 and h >= 84:
            patch = cv2.resize(patch, (20, 20), interpolation=cv2.INTER_AREA)
        lab = cv2.cvtColor(patch, cv2.COLOR_BGR2LAB)
        hist = cv2.calcHist([lab], [0, 1, 2], None, [8, 8, 8], [0, 256]*3)
        strips.append(np.sqrt(weight * hist.ravel()/hist.sum()))
    return np.concatenate(strips)


def _torso_obscured(box, others):
    x0, y0, x1, y1 = np.asarray(box, float)
    w, h = x1-x0, y1-y0
    left, right = x0+.28*w, x1-.28*w
    top, bottom = y0+.2*h, y0+.56*h
    area = max((right-left)*(bottom-top), 1)
    for other in others:
        cover_x = max(0, min(right, other[2])-max(left, other[0]))
        cover_y = max(0, min(bottom, other[3])-max(top, other[1]))
        if cover_x * cover_y > .6*area:
            return True
    return False


class ImageIdentities:
    def __init__(self, ttl=1.5):
        self.tracks = {}
        self.ids = itertools.count(1)
        self.ttl = ttl
        self.previous_gray = None
        self.previous_time = None

    def _pixel_motion(self, image, now):
        """Track torso pixels across adjacent frames to resolve close passes."""
        if image is None:
            return {}
        height, width = image.shape[:2]
        scale = min(1., 800 / width)
        gray = cv2.cvtColor(cv2.resize(image, (round(width*scale), round(height*scale))),
                            cv2.COLOR_BGR2GRAY)
        previous, stamp = self.previous_gray, self.previous_time
        self.previous_gray, self.previous_time = gray, now
        if previous is None or previous.shape != gray.shape or not 0 < now-stamp <= .25:
            return {}
        points, keys = [], []
        for key, track in self.tracks.items():
            if track["seen"] != stamp:
                continue
            x0, y0, x1, y1 = track["box"] * scale
            if x1-x0 < 44*scale or y1-y0 < 84*scale:
                continue
            xs = np.linspace(x0+.3*(x1-x0), x1-.3*(x1-x0), 3)
            ys = np.linspace(y0+.23*(y1-y0), y0+.54*(y1-y0), 4)
            points.extend((x, y) for y in ys for x in xs)
            keys.append(key)
        if not points:
            return {}
        start = np.asarray(points, np.float32).reshape(-1, 1, 2)
        end, found, error = cv2.calcOpticalFlowPyrLK(previous, gray, start, None,
                                                   winSize=(15, 15), maxLevel=2)
        if end is None:
            return {}
        motion = {}
        for index, key in enumerate(keys):
            section = slice(index*12, (index+1)*12)
            valid = (found[section, 0] != 0) & (error[section, 0] < 20)
            displacement = (end[section, 0]-start[section, 0])[valid]
            if len(displacement) < 5:
                continue
            shift = np.median(displacement, axis=0)
            agree = np.linalg.norm(displacement-shift, axis=1) <= 4
            if agree.sum() >= 5:
                motion[key] = np.tile(np.median(displacement[agree], axis=0)/scale, 2)
        return motion

    def update(self, boxes_scores, now=None, image=None):
        now = time.monotonic() if now is None else now
        descriptors = [clothing_descriptor(image, box) if image is not None else None
                       for box, _ in boxes_scores]
        crowded = [_torso_obscured(box, (other for j, (other, score) in enumerate(boxes_scores)
                                        if i != j and score >= .5))
                   for i, (box, _) in enumerate(boxes_scores)] if image is not None else [False]*len(boxes_scores)
        self.tracks = {k: v for k, v in self.tracks.items() if now-v["seen"] <= self.ttl}
        pixel_motion = self._pixel_motion(image, now)
        ids = [None] * len(boxes_scores)
        used = set()
        for weak in (False, True):
            keys = [k for k in self.tracks if k not in used]
            js = [j for j, (_, score) in enumerate(boxes_scores) if (score < .5) == weak]
            costs = np.full((len(keys), len(js)), 1e6)
            for a, key in enumerate(keys):
                tr = self.tracks[key]
                age = now-tr["seen"]
                dt = min(age, .5)
                predicted = tr["box"] + tr["velocity"] * dt
                if key in pixel_motion:
                    predicted = tr["box"] + .8*pixel_motion[key] + .2*tr["velocity"]*dt
                size = np.maximum(predicted[2:]-predicted[:2], 8)
                for b, j in enumerate(js):
                    box = np.asarray(boxes_scores[j][0], float)
                    overlap = iou(predicted, box)
                    centre_delta = np.linalg.norm(((box[:2]+box[2:]-predicted[:2]-predicted[2:])/2)/size)
                    area_ratio = np.prod(np.maximum(box[2:]-box[:2], 1))/np.prod(size)
                    appearance = descriptors[j]
                    template = tr.get("appearance")
                    colour_cost = 0.
                    reconnect = False
                    has_colour = appearance is not None and template is not None
                    if has_colour:
                        similarity = float(appearance @ template)
                        # A newly occluded crop is less reliable, so avoid
                        # overwriting the template and rely more on motion.
                        if similarity < (.48 if crowded[j] else .59):
                            continue
                        colour_cost = (1-similarity) * (1.5 if crowded[j] else 2.5)
                        reconnect = not weak and age >= .16 and similarity >= .78 and centre_delta < 1.5
                        anchor = tr.get("strong_box")
                        if (anchor is not None and anchor[3]-anchor[1] >= 120
                                and .16 <= now-tr["strong_at"] <= .55 and similarity >= .76
                                and tr["box"][3]-tr["box"][1] < .72*(anchor[3]-anchor[1])):
                            anchor_size = np.maximum(anchor[2:]-anchor[:2], 8)
                            anchor_delta = np.linalg.norm(
                                (box[:2]+box[2:]-anchor[:2]-anchor[2:]) / (2*anchor_size))
                            relative_height = (box[3]-box[1]) / anchor_size[1]
                            anchor_area_ratio = np.prod(np.maximum(box[2:]-box[:2], 1)) / np.prod(anchor_size)
                            # A weak occluded box may shrink and bias motion.
                            # Use the last strong scale to bridge short gaps.
                            if (anchor_delta < 1.3 and .76 <= relative_height <= 1.30
                                    and .55 <= anchor_area_ratio <= 1.8):
                                reconnect = True
                                centre_delta = min(centre_delta, anchor_delta)
                                area_ratio = anchor_area_ratio
                                overlap = max(overlap, iou(anchor, box))
                        # A sudden change in vertical extent often means the
                        # detector has grouped overlapping people into one box.
                        previous_box = tr["box"]
                        previous_height = max(previous_box[3]-previous_box[1], 1)
                        top_extension = (previous_box[1]-box[1]) / previous_height
                        bottom_motion = abs(previous_box[3]-box[3]) / previous_height
                        if age <= .16 and top_extension > .50 and bottom_motion < .25 and similarity < .90:
                            continue
                    visual_evidence = has_colour or key in pixel_motion
                    centre_gate = .75 if visual_evidence else .6
                    if not (.25 <= area_ratio <= 4 and
                            (overlap >= .1 or (not weak and centre_delta < centre_gate) or reconnect)):
                        continue
                    costs[a, b] = 1-overlap + .3*centre_delta
                    if visual_evidence:
                        costs[a, b] += .15*centre_delta + colour_cost + .7*age
            if costs.size:
                rows, cols = linear_sum_assignment(costs)
                for a, b in zip(rows, cols):
                    if costs[a, b] < 1e6:
                        key, j = keys[a], js[b]
                        ids[j] = key
                        used.add(key)
        for j, (box, score) in enumerate(boxes_scores):
            key = ids[j]
            if key is None:
                if score < .5:
                    continue
                key = ids[j] = next(self.ids)
                self.tracks[key] = {"box": np.asarray(box, float), "velocity": np.zeros(4),
                                    "seen": now, "pose_at": -float("inf")}
            tr = self.tracks[key]
            dt = now-tr["seen"]
            box = np.asarray(box, float)
            if .01 <= dt <= .8:
                tr["velocity"] = .5*tr["velocity"] + .5*(box-tr["box"])/dt
            descriptor = descriptors[j]
            previous = tr.get("appearance")
            tr["appearance_consistent"] = bool(
                score >= .5 and not crowded[j] and descriptor is not None
                and previous is not None and descriptor @ previous >= .75)
            if score >= .5 and descriptor is not None:
                if previous is None:
                    tr["appearance"] = descriptor
                elif not crowded[j] and descriptor @ previous >= .68:
                    updated = .90*previous + .10*descriptor
                    tr["appearance"] = updated / np.linalg.norm(updated)
                if not crowded[j]:
                    tr.update(strong_box=box, strong_at=now)
            tr.update(box=box, seen=now)
        return ids

    def schedule(self, identities, scores, budget, now=None):
        now = time.monotonic() if now is None else now
        eligible = [j for j, key in enumerate(identities) if key in self.tracks and scores[j] >= .5]
        eligible.sort(key=lambda j: (self.tracks[identities[j]]["pose_at"], identities[j]))
        selected = set(eligible[:budget])
        for j in selected:
            self.tracks[identities[j]]["pose_at"] = now
        return selected


def pose_owner(px, vis, boxes):
    """Return a unique box owning visible torso anchors, or None if ambiguous.

    Limbs are not ownership anchors: a pointing arm may cross another person.
    Reject mixed torsos or near-ties instead of assigning the wrong person's
    gesture, face or demographic measurements.
    """
    indices = [i for i in (11, 12, 23, 24) if vis[i] >= .5]
    if len(indices) < 2:
        return None
    anchors = np.asarray(px)[indices]
    if not np.isfinite(anchors).all():
        return None
    centre = np.mean(anchors, axis=0)
    candidates = []
    for index, box in enumerate(boxes):
        box = np.asarray(box, float)
        size = np.maximum(box[2:]-box[:2], 1)
        inside = np.all((anchors >= box[:2]) & (anchors <= box[2:]), axis=1)
        if inside.mean() < .75:
            continue
        # Torso centre normally lies above the full body's geometric centre.
        expected = box[:2] + size * [.5, .43]
        cost = np.linalg.norm((centre-expected)/size)
        if cost <= .65:
            candidates.append((float(cost), index))
    candidates.sort()
    if not candidates or (len(candidates) > 1 and candidates[1][0]-candidates[0][0] < .08):
        return None
    return candidates[0][1]


def coherent_torso(px, vis, box):
    """Reject fragments without a visible shoulder-to-hip span."""
    points = np.asarray(px, float)
    visible = np.asarray(vis) >= .5
    shoulders = points[[11, 12]][visible[[11, 12]]]
    hips = points[[23, 24]][visible[[23, 24]]]
    if not len(shoulders) or not len(hips) or len(shoulders)+len(hips) < 3:
        return False
    span = np.linalg.norm(shoulders.mean(axis=0)-hips.mean(axis=0))
    height = box[3]-box[1]
    return .10*height <= span <= .62*height
