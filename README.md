<div align="center">

# Multi-Object Detection and Tracking

### Detection Confidence · Kalman Filter · IoU · Mahalanobis Gating · Hungarian Assignment · Track Lifecycle · Occlusion · MOTA · MOTP · Identity Metrics

**Computer Vision, Hardware and Sensor Fusion — Phase 6**

</div>

---

## Project Objective

This repository connects frame-level object detections into persistent multi-object trajectories.

```text
video detections
→
Kalman prediction
→
association cost and gating
→
Hungarian assignment
→
measurement updates
→
track birth, confirmation, prediction, and deletion
→
MOT and identity evaluation
```

The project includes:

- Synthetic three-object video sequence.
- Exact object trajectories and boxes.
- Noisy detections with confidence values.
- Missed detections and false positives.
- Temporary object occlusion.
- Greedy IoU tracker baseline.
- Constant-velocity Kalman filter.
- IoU, center-distance, and Mahalanobis association terms.
- Hungarian global assignment.
- Tentative, confirmed, predicted, and deleted track states.
- Minimum-hits and maximum-age logic.
- Detection Precision, Recall, and F1.
- MOTA and IoU-based MOTP.
- Identity switches and fragmentations.
- Simplified identity Precision, Recall, and F1.
- Center-error metrics.
- Occlusion-recovery evaluation.
- Parameter-sensitivity study.
- Runtime and FPS benchmark.
- Figures, GIF, CSV logs, JSON summary, tests, Arabic notes, and exactly 60 questions with answers.

---

# 1. Object Detection

Object detection localizes and classifies objects independently in each image frame.

# 2. Multi-Object Tracking

Multi-object tracking estimates object states and preserves identities across frames.

# 3. Detection Box

A detection box is a per-frame measurement with position, size, class, and confidence.

# 4. Track

A track is a temporal hypothesis describing one physical object.

# 5. Track Identity

A track identity is the persistent integer assigned to one estimated trajectory.

# 6. Tracking-by-Detection

Tracking-by-detection associates detector outputs across time.

# 7. State Vector

A state vector stores position, velocity, box size, and other dynamic variables.

# 8. Measurement Vector

A measurement vector converts a detector box into quantities observed by the tracker.

# 9. Bounding-Box Center

The box center is commonly used for motion prediction and distance gating.

# 10. Constant-Velocity Model

A constant-velocity model assumes velocity changes slowly between adjacent frames.

# 11. Kalman Filter

A Kalman filter alternates prediction and measurement correction for a linear Gaussian model.

# 12. Prediction Step

The prediction step propagates state and covariance before the next detection arrives.

# 13. Update Step

The update step corrects the prediction using an associated detection.

# 14. State Covariance

State covariance represents uncertainty in position, velocity, and size.

# 15. Process Noise

Process noise models unpredicted acceleration and model mismatch.

# 16. Measurement Noise

Measurement noise models detector localization uncertainty.

# 17. Innovation

The innovation is the difference between a measurement and its predicted value.

# 18. Innovation Covariance

Innovation covariance combines predicted uncertainty with measurement noise.

# 19. Mahalanobis Distance

Mahalanobis distance measures innovation relative to its covariance.

# 20. Data Association

Data association decides which detections belong to which predicted tracks.

# 21. Association Cost

An association cost combines overlap, center distance, uncertainty, and confidence.

# 22. IoU Cost

IoU cost favors detection-track pairs with strong box overlap.

# 23. Center-Distance Cost

Center distance helps when motion causes weak overlap between adjacent boxes.

# 24. Gating

Gating rejects implausible assignments before optimization.

# 25. Cost Matrix

The cost matrix contains every allowed track-to-detection association cost.

# 26. Hungarian Algorithm

The Hungarian algorithm finds a minimum-cost one-to-one assignment.

# 27. Greedy Assignment

Greedy assignment selects locally best pairs and can be suboptimal during crossings.

# 28. Unmatched Detection

An unmatched detection can initialize a new tentative track.

# 29. Unmatched Track

An unmatched track is propagated without correction for one frame.

# 30. Tentative Track

A tentative track is not yet trusted because it has too few supporting detections.

# 31. Confirmed Track

A confirmed track has received enough consistent detection updates.

# 32. Deleted Track

A deleted track exceeded its maximum allowed missed-frame count.

# 33. Minimum Hits

Minimum hits controls how many detections are required before confirmation.

# 34. Maximum Age

Maximum age controls how long a track survives without a detection.

# 35. Track Birth

Track birth creates a new hypothesis from an unmatched detection.

# 36. Track Death

Track death removes stale hypotheses from the active set.

# 37. Missed Detection

A missed detection occurs when a visible object receives no detector measurement.

# 38. False Positive Detection

A false positive is a detector box with no matching object.

# 39. Occlusion

Occlusion hides part or all of an object behind another object or scene structure.

# 40. Occlusion Prediction

Motion prediction can preserve a track through short detector gaps.

# 41. Identity Switch

An identity switch occurs when one ground-truth object becomes associated with a different track ID.

# 42. Fragmentation

Fragmentation occurs when one trajectory is interrupted and later resumed.

# 43. Trajectory

A trajectory is the sequence of estimated object states through time.

# 44. Crossing Objects

Crossing trajectories create ambiguous associations because positions and appearances become similar.

# 45. Appearance Feature

Appearance features help distinguish objects when motion information is insufficient.

# 46. Re-Identification

Re-identification reconnects an object to an earlier identity after a long disappearance.

# 47. Detection Precision

Detection precision is the fraction of predicted detections that match true objects.

# 48. Detection Recall

Detection recall is the fraction of visible objects detected.

# 49. Detection F1

Detection F1 balances detection precision and recall.

# 50. MOTA

MOTA combines false positives, false negatives, and identity switches relative to ground-truth instances.

# 51. MOTP

MOTP measures localization quality of matched tracks; this project uses mean matched IoU.

# 52. Identity Precision

Identity precision measures how many predicted identity instances are correct.

# 53. Identity Recall

Identity recall measures how many true identity instances are recovered.

# 54. Identity F1

Identity F1 balances identity precision and identity recall.

# 55. Center Error

Center error measures pixel distance between matched estimated and true box centers.

# 56. Frame-Level Metrics

Frame-level metrics reveal when occlusion, crossings, or detector failures occur.

# 57. Parameter Sensitivity

Tracker quality depends strongly on confidence, gating, minimum hits, and maximum age.

# 58. Runtime

Tracking runtime includes prediction, cost construction, gating, assignment, updates, and lifecycle logic.

# 59. Hardware Implementation

Tracking can run on CPUs, GPUs, DSPs, FPGAs, or embedded accelerators after detection.

# 60. Main Lesson

Reliable tracking combines detector quality, motion estimation, global assignment, lifecycle management, identity metrics, and hardware-aware validation.

---

# Generated Results

## Sequence Overview

<p align="center"><img src="./results/figures/01_tracking_sequence_overview.png" width="950"></p>

## Detector Quality

<p align="center"><img src="./results/figures/02_detector_quality.png" width="950"></p>

## Data Association

<p align="center"><img src="./results/figures/03_data_association.png" width="950"></p>

## Tracker Metrics

<p align="center"><img src="./results/figures/04_tracker_metric_comparison.png" width="950"></p>

## Trajectories

<p align="center"><img src="./results/figures/05_track_trajectories.png" width="900"></p>

## Track Lifecycle

<p align="center"><img src="./results/figures/06_track_lifecycle.png" width="950"></p>

## Occlusion Recovery

<p align="center"><img src="./results/figures/07_occlusion_recovery.png" width="950"></p>

## Parameter Sensitivity

<p align="center"><img src="./results/figures/08_parameter_sensitivity.png" width="950"></p>

## Runtime

<p align="center"><img src="./results/figures/09_runtime_comparison.png" width="900"></p>

## Tracking Animation

<p align="center"><img src="./results/animations/multi_object_tracking_stream.gif" width="920"></p>

---

# Result Files

```text
results/figures/01_tracking_sequence_overview.png
results/figures/02_detector_quality.png
results/figures/03_data_association.png
results/figures/04_tracker_metric_comparison.png
results/figures/05_track_trajectories.png
results/figures/06_track_lifecycle.png
results/figures/07_occlusion_recovery.png
results/figures/08_parameter_sensitivity.png
results/figures/09_runtime_comparison.png
results/animations/multi_object_tracking_stream.gif
results/metrics/ground_truth.csv
results/metrics/detections.csv
results/metrics/kalman_hungarian_tracks.csv
results/metrics/detector_threshold_study.csv
results/metrics/tracker_comparison.csv
results/metrics/greedy_frame_metrics.csv
results/metrics/kalman_frame_metrics.csv
results/metrics/track_age_parameter_study.csv
results/metrics/occlusion_recovery.csv
results/metrics/runtime_benchmark.csv
results/metrics/experiment_summary.json
```

---

# Project Structure

```text
python-multi-object-detection-tracking/
├── README.md
├── requirements.txt
├── run.py
├── src/
│   ├── data/
│   │   └── synthetic_tracking.py
│   ├── algorithms/
│   │   └── multi_object_tracker.py
│   └── analysis/
│       └── tracking_metrics.py
├── experiments/
│   └── multi_object_detection_tracking.py
├── tests/
│   └── test_multi_object_detection_tracking.py
├── results/
│   ├── figures/
│   ├── animations/
│   └── metrics/
└── docs/
    └── exam_notes_ar.md
```

---

# Installation and Run

```bash
git clone https://github.com/suleiman994/Python-Multi-Object-Detection-Tracking.git
cd Python-Multi-Object-Detection-Tracking
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python3 run.py
pytest -q
```

---

# Questions and Answers

## 1. What does object detection produce?

**Answer:** Per-frame boxes, classes, and confidence values.

## 2. What does tracking add to detection?

**Answer:** Persistent identity and temporal state.

## 3. What is tracking-by-detection?

**Answer:** Associating detector outputs across frames.

## 4. What is a track?

**Answer:** A temporal hypothesis for one physical object.

## 5. What is a track ID?

**Answer:** A persistent integer assigned to a trajectory.

## 6. What is stored in the state vector?

**Answer:** Position, velocity, box size, and uncertainty-related variables.

## 7. What is a measurement vector?

**Answer:** Detector-box information converted into the filter measurement form.

## 8. What motion model is used here?

**Answer:** A constant-velocity model.

## 9. What does the Kalman prediction do?

**Answer:** Propagates state and covariance.

## 10. What does the Kalman update do?

**Answer:** Corrects prediction using a matched detection.

## 11. What does covariance represent?

**Answer:** State uncertainty.

## 12. What does process noise represent?

**Answer:** Unmodeled acceleration and model error.

## 13. What does measurement noise represent?

**Answer:** Detector localization uncertainty.

## 14. What is the innovation?

**Answer:** Measurement minus predicted measurement.

## 15. What is Mahalanobis distance?

**Answer:** Innovation distance normalized by covariance.

## 16. What is data association?

**Answer:** Matching detections to predicted tracks.

## 17. What can an association cost contain?

**Answer:** IoU, center distance, uncertainty, appearance, and confidence.

## 18. Why use IoU in association?

**Answer:** It measures box overlap.

## 19. Why use center distance?

**Answer:** It helps when adjacent boxes do not overlap.

## 20. What is gating?

**Answer:** Rejecting implausible matches before assignment.

## 21. What is a cost matrix?

**Answer:** All track-detection pairing costs.

## 22. What does the Hungarian algorithm solve?

**Answer:** Minimum-cost one-to-one assignment.

## 23. Why can greedy matching fail?

**Answer:** A local choice can prevent a better global assignment.

## 24. What happens to an unmatched detection?

**Answer:** It can start a tentative track.

## 25. What happens to an unmatched track?

**Answer:** It is predicted without a measurement update.

## 26. What is a tentative track?

**Answer:** A new track awaiting enough supporting detections.

## 27. What is a confirmed track?

**Answer:** A track with enough consistent hits.

## 28. When is a track deleted?

**Answer:** After exceeding maximum age.

## 29. What does minimum hits control?

**Answer:** Track confirmation.

## 30. What does maximum age control?

**Answer:** Persistence through missed detections.

## 31. What is track birth?

**Answer:** Creation of a new track.

## 32. What is track death?

**Answer:** Removal of a stale track.

## 33. What is a missed detection?

**Answer:** A visible object not detected in a frame.

## 34. What is a false positive?

**Answer:** A detection with no true object.

## 35. What is occlusion?

**Answer:** An object becoming hidden.

## 36. How can a tracker bridge occlusion?

**Answer:** Using motion prediction and sufficient maximum age.

## 37. What is an identity switch?

**Answer:** A ground-truth object receiving a different track ID.

## 38. What is fragmentation?

**Answer:** A trajectory being interrupted and later resumed.

## 39. What is a trajectory?

**Answer:** A sequence of object states over time.

## 40. Why are crossing objects difficult?

**Answer:** Their positions and appearances can become ambiguous.

## 41. What is an appearance feature?

**Answer:** A visual descriptor used to distinguish objects.

## 42. What is re-identification?

**Answer:** Recovering an earlier identity after disappearance.

## 43. What is detection precision?

**Answer:** True detections divided by all predicted detections.

## 44. What is detection recall?

**Answer:** Detected objects divided by all visible objects.

## 45. What is detection F1?

**Answer:** The harmonic mean of precision and recall.

## 46. What does MOTA penalize?

**Answer:** False positives, false negatives, and identity switches.

## 47. What does MOTP measure here?

**Answer:** Mean IoU of matched track boxes.

## 48. What is identity precision?

**Answer:** Correct predicted identity instances divided by predicted identity instances.

## 49. What is identity recall?

**Answer:** Correct identity instances divided by true identity instances.

## 50. What is identity F1?

**Answer:** The harmonic mean of identity precision and recall.

## 51. What is center error?

**Answer:** Distance between matched box centers.

## 52. Why inspect frame-level metrics?

**Answer:** They show when and why tracking degrades.

## 53. What happens when maximum age is too small?

**Answer:** Tracks fragment during short occlusions.

## 54. What happens when maximum age is too large?

**Answer:** False predicted tracks persist too long.

## 55. What happens when minimum hits is too small?

**Answer:** False detections can become confirmed tracks.

## 56. What happens when confidence threshold is too high?

**Answer:** Recall decreases.

## 57. What happens when gating is too strict?

**Answer:** Valid associations are rejected.

## 58. What happens when gating is too loose?

**Answer:** Incorrect associations become possible.

## 59. What determines tracker runtime?

**Answer:** Track count, detection count, model complexity, and assignment cost.

## 60. What is the next topic?

**Answer:** Hardware-aware real-time computer vision.

---

# Series Roadmap

- [x] Phase 1: Computer-vision preprocessing foundations
- [x] Phase 2: Foreground object segmentation
- [x] Phase 3: Optical flow and motion estimation
- [x] Phase 4: Stereo vision and depth estimation
- [x] Phase 5: Object detection
- [x] Phase 6: Multi-object detection and tracking
- [ ] Phase 7: Hardware-aware real-time computer vision
- [ ] Phase 8: Perception-algorithm quality assessment
- [ ] Phase 9: Radar and LiDAR perception systems
- [ ] Phase 10: Integrated camera–radar–LiDAR sensor fusion
