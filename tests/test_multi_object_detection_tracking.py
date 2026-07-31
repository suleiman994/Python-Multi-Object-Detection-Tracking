"""Tests for multi-object detection and tracking."""

import numpy as np

from src.algorithms.multi_object_tracker import (
    ConstantVelocityKalmanFilter,
    MultiObjectTracker,
    box_center,
    box_iou,
    box_to_measurement,
    run_greedy_iou_tracker,
    run_kalman_hungarian_tracker,
)
from src.analysis.tracking_metrics import (
    evaluate_detections,
    evaluate_tracking,
    match_frame,
    occlusion_recovery_metrics,
)
from src.data.synthetic_tracking import create_multi_object_sequence


def test_sequence_shapes_and_counts() -> None:
    sequence = create_multi_object_sequence(
        frame_count=30,
        height=80,
        width=120,
        occlusion_interval=(12, 16),
        random_state=1,
    )
    assert sequence.frames.shape == (30, 80, 120, 3)
    assert len(sequence.ground_truth) == 30
    assert len(sequence.detections) == 30
    assert sequence.object_ids == [1, 2, 3]
    assert all(len(frame) == 3 for frame in sequence.ground_truth)


def test_box_helpers() -> None:
    first = np.asarray([10, 20, 30, 40], dtype=np.float32)
    second = np.asarray([15, 25, 35, 45], dtype=np.float32)
    assert 0.0 < box_iou(first, second) < 1.0
    assert np.allclose(box_center(first), [30.0, 20.0])
    measurement = box_to_measurement(first)
    assert np.allclose(measurement, [30.0, 20.0, 20.0, 20.0])


def test_kalman_prediction_and_update() -> None:
    initial = np.asarray([10, 20, 30, 40], dtype=np.float32)
    kalman = ConstantVelocityKalmanFilter(initial)
    predicted = kalman.predict()
    updated = kalman.update(np.asarray([11, 22, 31, 42], dtype=np.float32))
    assert predicted.shape == (4,)
    assert updated.shape == (4,)
    assert np.all(np.isfinite(updated))
    assert kalman.innovation_distance(updated) >= 0.0


def test_frame_matching() -> None:
    gt = [
        np.asarray([0, 0, 10, 10], dtype=np.float32),
        np.asarray([20, 20, 30, 30], dtype=np.float32),
    ]
    pred = [
        np.asarray([1, 1, 11, 11], dtype=np.float32),
        np.asarray([40, 40, 50, 50], dtype=np.float32),
    ]
    matches, unmatched_gt, unmatched_pred = match_frame(gt, pred, iou_threshold=0.5)
    assert len(matches) == 1
    assert unmatched_gt == [1]
    assert unmatched_pred == [1]


def test_tracker_creates_confirmed_tracks() -> None:
    sequence = create_multi_object_sequence(
        frame_count=20,
        detection_probability=1.0,
        false_positive_rate=0.0,
        occlusion_interval=(50, 51),
        random_state=2,
    )
    output = run_kalman_hungarian_tracker(
        sequence.detections,
        confidence_threshold=0.45,
        min_hits=2,
        max_age=5,
    )
    assert len(output) == 20
    assert len(output[-1]) >= 3
    assert all("track_id" in track for track in output[-1])


def test_detection_metrics_are_reasonable() -> None:
    sequence = create_multi_object_sequence(
        frame_count=35,
        detection_probability=0.95,
        false_positive_rate=0.15,
        occlusion_interval=(15, 19),
        random_state=3,
    )
    metrics = evaluate_detections(
        sequence.ground_truth,
        sequence.detections,
        confidence_threshold=0.45,
        iou_threshold=0.5,
    )
    assert metrics["precision"] > 0.75
    assert metrics["recall"] > 0.75
    assert metrics["f1"] > 0.75


def test_tracking_metrics_are_finite() -> None:
    sequence = create_multi_object_sequence(
        frame_count=45,
        occlusion_interval=(20, 25),
        random_state=4,
    )
    output = run_kalman_hungarian_tracker(
        sequence.detections,
        confidence_threshold=0.45,
        min_iou=0.01,
        max_center_distance=44.0,
        max_age=10,
        min_hits=2,
    )
    metrics, frame_rows = evaluate_tracking(
        sequence.ground_truth,
        output,
        iou_threshold=0.35,
    )
    assert len(frame_rows) == 45
    assert np.isfinite(metrics["mota"])
    assert np.isfinite(metrics["motp_mean_iou"])
    assert 0.0 <= metrics["simplified_id_f1"] <= 1.0


def test_occlusion_recovery() -> None:
    interval = (20, 25)
    sequence = create_multi_object_sequence(
        frame_count=50,
        detection_probability=1.0,
        false_positive_rate=0.0,
        occlusion_interval=interval,
        random_state=5,
    )
    output = run_kalman_hungarian_tracker(
        sequence.detections,
        confidence_threshold=0.45,
        max_age=10,
        min_hits=2,
        max_center_distance=48.0,
    )
    recovery = occlusion_recovery_metrics(
        sequence.ground_truth,
        output,
        object_id=2,
        occlusion_interval=interval,
        iou_threshold=0.25,
    )
    assert recovery["track_id_before_occlusion"] is not None
    assert recovery["track_id_after_occlusion"] is not None
    assert recovery["prediction_coverage_during_occlusion"] > 0.50


def test_kalman_tracker_outperforms_greedy_identity() -> None:
    sequence = create_multi_object_sequence(
        frame_count=60,
        occlusion_interval=(28, 35),
        random_state=6,
    )
    greedy = run_greedy_iou_tracker(
        sequence.detections,
        iou_threshold=0.12,
        max_age=2,
        confidence_threshold=0.45,
    )
    kalman = run_kalman_hungarian_tracker(
        sequence.detections,
        confidence_threshold=0.45,
        min_iou=0.01,
        max_center_distance=44.0,
        max_age=12,
        min_hits=2,
    )
    greedy_metrics, _ = evaluate_tracking(sequence.ground_truth, greedy, iou_threshold=0.35)
    kalman_metrics, _ = evaluate_tracking(sequence.ground_truth, kalman, iou_threshold=0.35)
    assert kalman_metrics["simplified_id_f1"] >= greedy_metrics["simplified_id_f1"]
    assert kalman_metrics["identity_switches"] <= greedy_metrics["identity_switches"]


def test_direct_tracker_class() -> None:
    tracker = MultiObjectTracker(min_hits=1, max_age=2)
    detections = [{
        "box": np.asarray([10, 10, 30, 30], dtype=np.float32),
        "confidence": 0.9,
    }]
    first = tracker.update(detections)
    second = tracker.update(detections)
    assert len(first) == 1
    assert len(second) == 1
    assert first[0]["track_id"] == second[0]["track_id"]
