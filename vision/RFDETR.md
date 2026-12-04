# RF-DETR crowded-person backend

Select explicitly; MediaPipe remains the default until entrance replay evaluation is available.

On this Windows workspace, `run_vision_rfdetr.bat` selects the isolated RF-DETR environment when present and starts the webcam service. It does not run automatically; the dashboard remains off until requested.

```powershell
# Supported project environment (Python 3.10):
uv sync --extra rfdetr
uv run --extra rfdetr python -m vision.service --camera webcam:0 --camera-mount laptop --joints-url none --pose-backend rfdetr
```

For G1, use the same camera/LiDAR/joint options documented in G1_LIDAR.md and add `--pose-backend rfdetr`. This selects a **hybrid RF-DETR Small + MediaPipe backend**. RF-DETR supplies person boxes; an independent full-frame MediaPipe pass supplies reliable poses and recovers people RF-DETR misses. Full-frame pose tracking uses VIDEO mode, while per-person crop recovery uses a separate IMAGE-mode landmarker to prevent temporal state transferring between people. YuNet/FaceLandmarker, gestures, talking, age/gender and LiDAR remain available. A missing skeleton does not erase the person; face analysis can continue in the upper box region. Occluded or low-confidence features remain unavailable rather than fabricated.

High-confidence threshold: 0.5. Low-confidence floor: 0.15. Strong detections match first; weak boxes can only recover unmatched confirmed tracks with recent image overlap. Weak boxes cannot create tracks. Image-box overlap supplements metric association when people share a LiDAR position. This is a local two-stage association implementation inspired by ByteTrack, not a complete ByteTrack implementation or an appearance-based re-identification system.

A weak RF box can be corroborated by an independently confident full-frame pose (score ≥0.65 and at least three visible torso anchors). Unique geometric ownership merges the branches into one person; otherwise a reliable pose can add a missing person only when it does not ambiguously overlap an existing proposal. Uncorroborated weak RF boxes remain recovery-only. `detection_source` records `rfdetr`, `mediapipe` or `rfdetr+mediapipe`; `rfdetr_score` preserves the raw RF score. Combined scores are branch confidence values, not calibrated probabilities. Neither the RF threshold nor simulator acceptance thresholds were lowered.

Full-frame poses are reused with their original pixel/world coordinates and face/mouth output. Up to six remaining strong people receive crop pose recovery per frame, prioritizing the least recently analyzed image identity. Score reordering cannot starve a person's pose updates. Crops include context and can return up to four skeletons; visible shoulder/hip anchors must uniquely belong to the target detector box. Ambiguous or mixed torsos are rejected. A separate face ownership check prevents neighbour faces supplying age, facing or talking. Unavailable poses do not erase person tracks; stale gestures expire after 0.8 seconds. At high crowd counts, each individual's crop recovery update rate is lower.

Image identities use predicted box motion and strong-first/weak-second global assignment. For boxes with enough pixels, short-term optical flow tracks torso pixels and local clothing colour histograms help distinguish neighbours. Strong crops can establish a colour reference. Overlapping crops cannot update it. Small boxes use geometry. Matching image identities preserve service IDs across jumps in rough camera depth. The service can recover a reset ID using metric and box overlap when the old ID is absent and the two tracks do not both have clothing references. This keeps the metric fallback from overriding an appearance split. Similar clothing, full occlusions and missing detections can still interrupt identities. The changes use the existing OpenCV dependency and add no model weights or face recognition. RF-DETR caps PyTorch CPU worker threads at four to leave capacity for UDP reception and fusion.

Smaller boxes can supply a clothing reference when their native torso crop contains enough pixels and the person occupies enough of the frame. At close crossings, the tracker rejects abrupt upward box expansion when the lower edge barely moves and clothing evidence disagrees. This is a common shape for a box that starts to include a neighbour. The existing weak-box recovery can then follow the original person separately.

When a weak box clips a large person and changes the estimated scale, a short recovery window can compare the next box with the last reliable box. Recovery requires matching clothing, plausible displacement and a consistent body size. Small boxes keep the existing assignment rules.

Pose assignment requires a visible shoulder-to-hip span and a unique owning box. Native crops can retry with local contrast and a shadow lift. The box fallback feeds existing dark person boxes into the landmark stage from the same local MediaPipe task bundle using OpenVINO. It uses the tracked box to locate the person. These landmarks are drawn as a pose overlay. Distance estimates, face processing, gesture events, demographics and LiDAR continue to use their existing inputs.

When the box landmark runtime is available, small dark tracks get a native crop pass at most once per 0.45 seconds per track, within the normal crop budget. Up to four eligible boxes without a pose can get the faster landmark pass on each frame. Full-frame MediaPipe still runs on each processed frame. When the box runtime cannot load, the original crop and contrast path remains available. These changes reduce repeated pose detection inside small crops and keep the new box landmarks separate from gesture and tracking inputs.

On CUDA, the RF detector and full-frame MediaPipe run concurrently and join before association. Native crop work can use a second MediaPipe/YuNet instance. Each instance owns its crop state. The OpenVINO box model requests only the landmark and presence outputs, and two inference requests can run concurrently. Results are collected by original crop index and undergo the same ownership checks. The detector keeps the same model weights, thresholds and ordered association. Additional workers require CPU capacity and extra model memory.

On Windows, the CUDA backend requests HighQoS for its own process using
[Windows process power throttling](https://learn.microsoft.com/en-us/windows/win32/api/processthreadsapi/nf-processthreadsapi-setprocessinformation).
This gives the CPU-side MediaPipe work and CUDA dispatch a consistent performance
policy for a background service. It can increase power use. The backend
continues with system scheduling if the request fails. Use `--system-qos` with
`tools/crowd_replay.py` to reproduce the system-default control run.
On the same seven-second Shibuya crowd clips, the CUDA laptop processed
1.6 → 11.3 FPS in daylight and 1.9 → 14.1 FPS at night. Confirmed boxes, IDs and
pose outputs matched on all 158 frames of a separate identical-input replay.
These are camera-only replay rates. The robot service still fuses at 10 Hz.

The UDP receiver now wakes within 20 ms (or half the collection window, if shorter), rather than waiting 200 ms for a next datagram before publishing a completed batch. A final burst is therefore available on the configured frame cadence without needing another packet. Empty streams still do not refresh scan timestamps, and the existing stale-sensor stop and two-second clear hysteresis remain unchanged.

The sensor simulator now renders on a separate thread with its own MuJoCo `MjData` and GL context, using immutable qpos snapshots from the sensor loop. Profiling measured 190–225 ms renders on this workstation; the previous combined loop could delay simulated LiDAR past the stale threshold. Rendering no longer blocks pose/truth updates and 8,000-ray scans. Scene geometry, JPEG quality, ray count, model inputs and check thresholds are unchanged. The check tool retains scenario samples/events and a JSON result summary in each run's log directory, and its optional video check selects the requested backend.

The additional box-only camera range fallback assumes adult height and is explicitly rough. Use LiDAR for metric distances; this fallback is not suitable for obstacle safety, children or clipped bodies. Real crowd recall, crossing-ID stability and throughput still require measured entrance data. Pose cost increases with the number of strong person boxes.

## Commercial provenance

Pinned package: `rfdetr==1.12.1`. The selected publisher checkpoint is **RF-DETR Small**, `rf-detr-small.pth`, from:

https://repo.roboflow.com/rfdetr/small_coco/checkpoint_best_regular.pth

Publisher registry MD5: `fb37061c1af7bace359c91b723a8d5c1`. The package downloader validates the registered asset. The adapter records a SHA256 and license/source references beside the local checkpoint in `models/rf-detr-small.provenance.json` after loading.

Pinned reviewed checkpoint SHA256: `d81979a9213a2109345158ce9232668df4c1ae52e9b8db3f2ec0a8cbad959b33`. The adapter refuses other hashes rather than assigning this license record to an arbitrary replacement checkpoint.

The publisher explicitly releases Small code/weights under Apache-2.0 for commercial self-hosted use: [upstream license table](https://github.com/roboflow/rf-detr#license). Keep the installed package's LICENSE and notices when redistributing. No Plus/PML variants, Ultralytics dependencies, CrowdHuman weights, or ReID models are selected by this integration. The detector runs locally; no camera frames are sent to Roboflow.

The default `--commercial` profile blocks legacy `auto`/`rcnn` backend selection. Age/gender now uses Intel Open Model Zoo's Apache-2.0 `age-gender-recognition-retail-0013` with publisher SHA384 checks and a bundled license. Run `python tools/setup_commercial_age.py` after dependency installation. Neither legacy FairFace nor MiVOLO ONNX is loaded; MiVOLO v2 weights are CC-BY-NC-4.0 and must be excluded from commercial distribution. See [the model/license inventory](../MODEL_CARDS_AND_LICENSES.md).

The replacement age model is validated by its publisher for ages 18–75, takes raw BGR 62×62 faces, and returns an estimated age and Female/Male class. Tiny faces are skipped, age is median-smoothed per track, and asynchronous results for departed tracks are discarded. Output fields are preserved. Children's ages and demographic accuracy on this robot are unvalidated.

## Verification

```powershell
python -m unittest discover -s tests -v
python tools/rfdetr_check.py --image C:\path\to\licensed-person-image.jpg
python tools/vision_check.py --pose-backend rfdetr
python tools/rfdetr_scene_check.py --diagnose
python tools/crowd_replay.py VIDEO OUTPUT --start 38 --seconds 7 --hz 30 --live
```

The actual model check loads real weights and tests blank-image rejection plus person/feature output. Synthetic unit tests cover overlapping boxes, weak detection rejection/recovery and preservation of IDs for shared LiDAR positions. Simulator mannequins are not a substitute for a real crowd benchmark.

Before hybrid proposal fusion, RF-DETR simulator approach/two-person checks passed 8/12: stationary-facing, engagement and two-person mannequin checks failed. Pixel-only rendered diagnostics reproduced the reason: the frontal mannequin had an RF score around 0.153 and both stationary people were absent from RF output; full-frame MediaPipe detected their poses and faces. The hybrid integration addresses this domain gap using complementary observations. These simulator results do not establish accuracy on real crowds. MediaPipe remains the default until entrance replay evaluation is available.

Latest full retest (2026-12-03): **RF-DETR hybrid passed 26/26 simulator checks** (`logs/vision_check_2026-12-03_12-36-53/summary.json`). Waiting-person facing passed 21/21 samples and both separate-track and facing checks passed 19/19 two-person samples. Engagement/dwell events, approach speed, facing-away rejection, passer-by behavior, side LiDAR tracking, stop/clear and robot-arm self filtering passed with unchanged acceptance thresholds. Fusion time at the final check was 28.3 ms; this one-run observation is not a latency guarantee.

The MediaPipe regression also passed **26/26** (`logs/vision_check_2026-12-03_12-38-27/summary.json`). **46 unit tests passed**, including independent pose recovery of two people, corroborated weak RF boxes without duplicates, ambiguous ownership rejection, source-switch identity continuity, feature coordinate preservation, late demographic-result disposal, UDP burst publication and disconnected-stream staleness. Dependency lock validation and Python compilation passed. Optional real-video checks were skipped because `videos/examples` has no input video.

The real-weight rendered scene diagnostic passed **4/4** (front, two people, back, empty). Full hybrid service execution on the public-domain NASA/scikit-image astronaut portrait passed with one confirmed person, age/gender updated and zero detector/fusion errors. Its source/rights reference is recorded in `cache/vision_qa/SOURCE.txt`. These checks verify model execution, feature wiring and scene behavior; they do not measure demographic accuracy. All existing gesture, pointing, mouth/talking, age/gender and LiDAR paths remain available, with no additional model assets or changed license selection.

Real-crowd precision/recall, identity-switch rates, full-occlusion recovery and physical G1 performance remain unmeasured. Passing mannequin checks does not provide a real-world accuracy percentage, and the default backend remains MediaPipe. Research images are excluded from commercial deployment; GUI/dashboard services are stopped after testing.
