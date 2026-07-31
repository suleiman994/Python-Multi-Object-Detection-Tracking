"""Detection and multi-object tracking quality metrics."""

from __future__ import annotations

import time
from collections import Counter, defaultdict
import numpy as np
from scipy.optimize import linear_sum_assignment

from src.algorithms.multi_object_tracker import box_center, box_iou


def match_frame(
    ground_truth_boxes: list[np.ndarray],
    predicted_boxes: list[np.ndarray],
    iou_threshold: float = 0.5,
) -> tuple[list[tuple[int, int, float]], list[int], list[int]]:
    if not ground_truth_boxes:
        return [], [], list(range(len(predicted_boxes)))
    if not predicted_boxes:
        return [], list(range(len(ground_truth_boxes))), []

    iou_matrix = np.asarray([
        [box_iou(gt, pred) for pred in predicted_boxes]
        for gt in ground_truth_boxes
    ], dtype=np.float64)
    rows, cols = linear_sum_assignment(1.0 - iou_matrix)

    matches: list[tuple[int, int, float]] = []
    matched_gt: set[int] = set()
    matched_pred: set[int] = set()
    for row, col in zip(rows, cols):
        overlap = float(iou_matrix[row, col])
        if overlap >= float(iou_threshold):
            matches.append((int(row), int(col), overlap))
            matched_gt.add(int(row)); matched_pred.add(int(col))

    unmatched_gt = [i for i in range(len(ground_truth_boxes)) if i not in matched_gt]
    unmatched_pred = [i for i in range(len(predicted_boxes)) if i not in matched_pred]
    return matches, unmatched_gt, unmatched_pred


def evaluate_detections(
    ground_truth: list[list[dict]],
    detections: list[list[dict]],
    confidence_threshold: float = 0.45,
    iou_threshold: float = 0.5,
) -> dict:
    tp = fp = fn = 0
    matched_ious: list[float] = []

    for frame_gt, frame_det in zip(ground_truth, detections):
        gt_boxes = [entry["box"] for entry in frame_gt if bool(entry["visible"])]
        pred_boxes = [
            entry["box"] for entry in frame_det
            if float(entry["confidence"]) >= confidence_threshold
        ]
        matches, unmatched_gt, unmatched_pred = match_frame(
            gt_boxes,
            pred_boxes,
            iou_threshold=iou_threshold,
        )
        tp += len(matches); fn += len(unmatched_gt); fp += len(unmatched_pred)
        matched_ious.extend([match[2] for match in matches])

    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    f1 = 2.0 * precision * recall / max(precision + recall, 1e-12)
    return {
        "true_positives": int(tp),
        "false_positives": int(fp),
        "false_negatives": int(fn),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "mean_matched_iou": float(np.mean(matched_ious)) if matched_ious else 0.0,
    }


def evaluate_tracking(
    ground_truth: list[list[dict]],
    tracker_output: list[list[dict]],
    iou_threshold: float = 0.35,
) -> tuple[dict, list[dict]]:
    total_gt = 0
    total_predictions = 0
    false_positives = 0
    false_negatives = 0
    identity_switches = 0
    matched_ious: list[float] = []
    center_errors: list[float] = []
    frame_rows: list[dict] = []

    previous_track_for_gt: dict[int, int] = {}
    pair_counts: dict[int, Counter] = defaultdict(Counter)
    matched_state: dict[int, bool] = defaultdict(bool)
    seen_match: dict[int, bool] = defaultdict(bool)
    fragmentations = 0
    unique_track_ids: set[int] = set()

    for frame_index, (frame_gt, frame_tracks) in enumerate(zip(ground_truth, tracker_output)):
        # Include occluded ground truth to evaluate prediction through temporary occlusion.
        gt_ids = [int(entry["object_id"]) for entry in frame_gt]
        gt_boxes = [entry["box"] for entry in frame_gt]
        track_ids = [int(entry["track_id"]) for entry in frame_tracks]
        track_boxes = [entry["box"] for entry in frame_tracks]
        unique_track_ids.update(track_ids)

        matches, unmatched_gt, unmatched_tracks = match_frame(
            gt_boxes,
            track_boxes,
            iou_threshold=iou_threshold,
        )

        total_gt += len(gt_boxes)
        total_predictions += len(track_boxes)
        false_negatives += len(unmatched_gt)
        false_positives += len(unmatched_tracks)
        frame_switches = 0

        matched_gt_indices: set[int] = set()
        for gt_index, track_index, overlap in matches:
            gt_id = gt_ids[gt_index]
            track_id = track_ids[track_index]
            matched_gt_indices.add(gt_index)
            matched_ious.append(overlap)
            center_errors.append(float(np.linalg.norm(
                box_center(gt_boxes[gt_index]) - box_center(track_boxes[track_index])
            )))
            pair_counts[gt_id][track_id] += 1

            if gt_id in previous_track_for_gt and previous_track_for_gt[gt_id] != track_id:
                identity_switches += 1
                frame_switches += 1
            previous_track_for_gt[gt_id] = track_id

            if seen_match[gt_id] and not matched_state[gt_id]:
                fragmentations += 1
            seen_match[gt_id] = True
            matched_state[gt_id] = True

        for gt_index in unmatched_gt:
            matched_state[gt_ids[gt_index]] = False

        frame_rows.append({
            "frame": frame_index,
            "ground_truth_count": len(gt_boxes),
            "track_count": len(track_boxes),
            "matches": len(matches),
            "false_positives": len(unmatched_tracks),
            "false_negatives": len(unmatched_gt),
            "identity_switches": frame_switches,
            "mean_iou": float(np.mean([m[2] for m in matches])) if matches else 0.0,
        })

    mota = 1.0 - (
        false_negatives + false_positives + identity_switches
    ) / max(total_gt, 1)
    motp = float(np.mean(matched_ious)) if matched_ious else 0.0

    identity_true_positive = 0
    for gt_id, counts in pair_counts.items():
        if counts:
            identity_true_positive += int(max(counts.values()))
    identity_false_positive = max(total_predictions - identity_true_positive, 0)
    identity_false_negative = max(total_gt - identity_true_positive, 0)
    id_precision = identity_true_positive / max(
        identity_true_positive + identity_false_positive,
        1,
    )
    id_recall = identity_true_positive / max(
        identity_true_positive + identity_false_negative,
        1,
    )
    id_f1 = 2.0 * id_precision * id_recall / max(id_precision + id_recall, 1e-12)

    metrics = {
        "ground_truth_instances": int(total_gt),
        "predicted_track_instances": int(total_predictions),
        "false_positives": int(false_positives),
        "false_negatives": int(false_negatives),
        "identity_switches": int(identity_switches),
        "fragmentations": int(fragmentations),
        "mota": float(mota),
        "motp_mean_iou": float(motp),
        "simplified_id_precision": float(id_precision),
        "simplified_id_recall": float(id_recall),
        "simplified_id_f1": float(id_f1),
        "mean_center_error_px": float(np.mean(center_errors)) if center_errors else float("inf"),
        "p95_center_error_px": float(np.percentile(center_errors, 95)) if center_errors else float("inf"),
        "unique_track_ids_created": int(len(unique_track_ids)),
        "mean_active_tracks": float(np.mean([row["track_count"] for row in frame_rows])),
    }
    return metrics, frame_rows


def occlusion_recovery_metrics(
    ground_truth: list[list[dict]],
    tracker_output: list[list[dict]],
    object_id: int,
    occlusion_interval: tuple[int, int],
    iou_threshold: float = 0.30,
) -> dict:
    start, end = occlusion_interval
    before_frame = max(start - 1, 0)
    after_frame = min(end + 1, len(ground_truth) - 1)

    def matched_track(frame_index: int) -> int | None:
        gt_entry = next(
            entry for entry in ground_truth[frame_index]
            if int(entry["object_id"]) == int(object_id)
        )
        candidates = tracker_output[frame_index]
        if not candidates:
            return None
        overlaps = [box_iou(gt_entry["box"], track["box"]) for track in candidates]
        best = int(np.argmax(overlaps))
        return int(candidates[best]["track_id"]) if overlaps[best] >= iou_threshold else None

    before_id = matched_track(before_frame)
    after_id = matched_track(after_frame)
    predicted_during = 0
    total_occluded = end - start + 1
    for frame_index in range(start, end + 1):
        gt_entry = next(
            entry for entry in ground_truth[frame_index]
            if int(entry["object_id"]) == int(object_id)
        )
        if any(
            box_iou(gt_entry["box"], track["box"]) >= iou_threshold
            for track in tracker_output[frame_index]
        ):
            predicted_during += 1

    return {
        "object_id": int(object_id),
        "occlusion_start": int(start),
        "occlusion_end": int(end),
        "track_id_before_occlusion": before_id,
        "track_id_after_occlusion": after_id,
        "identity_preserved": bool(before_id is not None and before_id == after_id),
        "occluded_frames_with_valid_prediction": int(predicted_during),
        "occluded_frame_count": int(total_occluded),
        "prediction_coverage_during_occlusion": float(predicted_during / max(total_occluded, 1)),
    }


def benchmark(function, repetitions: int = 5) -> dict:
    durations = []
    for _ in range(int(repetitions)):
        start = time.perf_counter()
        function()
        durations.append((time.perf_counter() - start) * 1000.0)
    values = np.asarray(durations, dtype=float)
    return {
        "mean_sequence_latency_ms": float(np.mean(values)),
        "p95_sequence_latency_ms": float(np.percentile(values, 95)),
        "jitter_standard_deviation_ms": float(np.std(values)),
    }
