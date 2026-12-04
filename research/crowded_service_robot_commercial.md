# Crowded human perception for the G1

Research checked 2026-11-26. This is an implementation decision record, not a measured performance claim. Subsequent implementation added the selectable RF-DETR Small backend, two-stage association and image-motion continuity; see ../vision/RFDETR.md for current runtime details and validation. The dashboard remains stopped outside temporary test processes.

## Recommended design

Start with RF-DETR Small person detections, a two-stage confidence association tracker, and the existing camera/LiDAR geometry. Compare Medium on identical entrance sequences if Small misses partially visible people. Keep pose, facing, talking, gestures, age and gender available; schedule detailed analysis more frequently for nearby interaction candidates than distant background people.

Use one detector per frame, not an ensemble of every shortlisted model. Multiple detectors can increase delay, GPU memory and duplicate hypotheses without improving the service interaction.

Suggested data flow:

    timestamped native-resolution camera frame
      -> person detector -> high / low confidence candidates
      -> image-space tracking -> camera bearing + time-aligned LiDAR association
      -> position / velocity / uncertainty / visibility per track
      -> nearby-track pose and face analysis
      -> existing people API + engagement events

    raw LiDAR -> robot self-filter -> independent obstacle proximity

The image tracker should remain useful when several people share one LiDAR cluster. Never collapse two independently visible people into one ID merely because they share a range measurement. Keep the resulting range ambiguity explicit.

## Shortlist and commercial terms

| Component | Evidence and disposition |
| --- | --- |
| RF-DETR Small/Medium person detector | First candidate. Publisher explicitly covers these detection models and code with Apache 2.0, including closed-source self-hosted commercial use. Select only person outputs. |
| RF-DETR Keypoint Preview | Alternative joint person/pose backend; publisher explicitly includes it under Apache 2.0. Its preview status requires pinning the version and checkpoint. |
| RTMO COCO-only S/M | Technical alternative for joint detection and pose. MMPose/rtmlib code is Apache 2.0. Check the exact checkpoint's terms and provenance separately. Do not silently substitute Body7 exports. |
| ByteTrack tracker code | MIT. Use its high-confidence then low-confidence association technique; do not download its detector checkpoints without separate review. |
| OC-SORT tracker code | MIT. Compare if crossing, turns and interrupted observations remain the main source of ID switches. |
| RT-DETRv2 | Apache 2.0 code, but exact released checkpoint licensing needs explicit evidence; an upstream issue asks this precise question. Secondary candidate pending resolution. |
| Current fine-tuned Keypoint R-CNN | Retain as baseline. TorchVision code licensing does not by itself clear its pretrained weights or this project's fine-tuning dataset. |

RF-DETR has size-specific licenses. Do not assume every model with that name is Apache 2.0: some detection variants use the Platform Model License and require a commercial self-hosting arrangement. Preserve upstream LICENSE/NOTICE and checkpoint provenance for the exact selected artifact.

Sources: [RF-DETR publisher license table](https://github.com/roboflow/rf-detr#license), [keypoint documentation](https://github.com/roboflow/rf-detr/blob/develop/docs/learn/run/keypoints.md), [ByteTrack MIT license](https://github.com/FoundationVision/ByteTrack/blob/main/LICENSE), [OC-SORT](https://github.com/noahcao/OC_SORT), [RT-DETR checkpoint clarification](https://github.com/lyuwenyu/RT-DETR/issues/685).

## Why these techniques help crowds

1. Keep detections that lack a complete skeleton. The current detector and face logic are closely coupled to pose landmarks; an occluded torso or visible head must still be able to sustain a person track.
2. Use two-stage association. Match reliable detections first, then use low-confidence detections only to recover unmatched existing tracks. Low-confidence detections must not create new people on their own. This is the central ByteTrack technique, useful when occlusion lowers confidence.
3. Reduce duplicate suppression of different people. The current Keypoint R-CNN already applies box NMS, followed by another IoU 0.55 filter in detector.py. Overlapping boxes alone are insufficient evidence that two skeletons belong to one person. Compare pose-aware duplicate rejection or backend-native output against the current filter.
4. Predict briefly across occlusion, grow uncertainty, and expire stale attributes. Face orientation, mouth state and gestures must not stay valid indefinitely after the head/arms disappear. Keep historical identity separate from current visibility.
5. Associate camera and LiDAR using measurement timestamps and uncertainty. The nearest cluster inside a bearing wedge is ambiguous when two people stand in line. Require temporal consistency; expose unmatched/ambiguous depth rather than assigning confident but incorrect distances.
6. Preserve native aspect ratio and calibrate camera intrinsics, distortion and camera-to-robot extrinsics. The webcam path currently forces 640x480; make this configurable before comparing distant-person recall.
7. Prioritize the interaction zone. Run face and pose analysis more often for customers within approximately 0.5-3.5 m. Keep all person tracks, but cap the expensive per-person analysis budget. Age/gender remains available and must not be used as evidence of person presence or intent.

Sources: [ByteTrack paper and implementation](https://github.com/FoundationVision/ByteTrack), [RTMO technical explanation and checkpoint train sets](https://raw.githubusercontent.com/open-mmlab/mmpose/main/projects/rtmo/README.md).

RTMO's authors describe one-pass pose estimation as advantageous over per-person pose processing when more than four people are present. Their model zoo distinguishes COCO, CrowdPose and mixed Body7 checkpoints. This is a reason to benchmark a specific model, not proof of entrance performance on our RTX 4060.

## Commercial data and artifact policy

- CrowdHuman data is explicitly limited to non-commercial research and education. Exclude it from commercial training unless separately licensed. Do not infer permission from an MIT tracker that happens to use a CrowdHuman-trained detector.
- Do not describe all COCO assets as uniformly cleared by one CC BY 4.0 statement. Review the selected image/annotation terms and retain provenance before commercial fine-tuning.
- TorchVision explicitly states pretrained models may have their own dataset-derived terms. BSD code alone does not settle weight permissions.
- The project's local ONNX files need upstream checkpoint identification and hashes. A filename is not proof that a conversion came from a licensed model. This also applies to the existing FairFace and MiVOLO files; their current functionality is preserved, but their commercial artifact provenance is still open.
- For entrance adaptation, prefer a dataset the project owns or has licensed for commercial training, with multiple subjects, realistic occlusion and the deployment camera geometry. Split by recording session and subject, not adjacent frames.

Sources: [CrowdHuman terms](https://www.crowdhuman.org/download.html), [TorchVision pretrained-weight notice](https://docs.pytorch.org/vision/stable/models.html), [MiVOLO upstream license](https://github.com/WildChlamydia/MiVOLO/blob/main/LICENSE).

## Evaluation and implementation order

1. Build a replay benchmark first, using a commercially cleared, annotated entrance dataset. Include 1, 3, 6 and 10+ visible people; crossing, queues, sitting, bags, staff, backlighting and temporary full occlusion. Fully hidden people cannot be visually detected; report track prediction separately.
2. Run current MediaPipe and Keypoint R-CNN as baselines. The earlier simulator result does not establish which detector is best on real crowds.
3. Integrate RF-DETR Small as an explicit backend; map person boxes into the current interface without requiring pose. Add lazy optional dependencies and pin checkpoint URL/revision/SHA256/license evidence.
4. Add two-stage tracking and image-box association alongside the metric Kalman tracker. Avoid replacing the established metric tracker until the replay shows fewer ID switches and no fusion regression.
5. Compare Medium and joint pose alternatives only when the measured errors justify them. Keep all user features during backend comparisons.
6. Export the winning backend to ONNX/TensorRT FP16 if it improves total latency on the actual GPU. Re-evaluate recall after export; INT8 requires representative calibration and accuracy checks.

Measure person precision/recall by occlusion and distance, IDF1/HOTA or ID switches and fragments, reacquisition delay, incorrect/missed engagement events, distance error percentiles, p50/p95 end-to-end frame age, peak VRAM and operation while TTS/ASR/LLM run. Report person detection and pose metrics separately.

Provisional engineering targets, not achieved measurements: at least 15 effective perception updates per second; p95 frame age below 150 ms during normal shared load; nearby visible-person recall at least 95% at precision at least 95%; engagement success at least 90% on the agreed scenario set. Revise these after baseline results and report confidence intervals by session.

Existing LiDAR proximity is an advisory signal, not a certified protective system. Test raw-return filtering and stale/empty sensor behavior before relying on it for motion inhibition. An empty point frame must not be mistaken for proof that the surroundings are clear.

## Decision

Use RF-DETR Small + ByteTrack-style association + camera/LiDAR fusion as the first implementation candidate with the clearest publisher statement covering commercial weights. Use selective pose/face analysis to preserve the current interaction features. Treat RTMO COCO-only and RF-DETR Keypoint as comparison candidates, not automatically better defaults. Select the final model from real entrance replay results, not benchmark AP or simulator mannequins.
