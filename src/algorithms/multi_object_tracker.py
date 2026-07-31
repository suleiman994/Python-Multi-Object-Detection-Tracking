"""Kalman-filter and Hungarian-assignment multi-object tracking."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from scipy.optimize import linear_sum_assignment


def box_iou(first: np.ndarray, second: np.ndarray) -> float:
    ft, fl, fb, fr = [float(v) for v in first]
    st, sl, sb, sr = [float(v) for v in second]
    it = max(ft, st); il = max(fl, sl)
    ib = min(fb, sb); ir = min(fr, sr)
    ih = max(0.0, ib - it); iw = max(0.0, ir - il)
    intersection = ih * iw
    first_area = max(0.0, fb - ft) * max(0.0, fr - fl)
    second_area = max(0.0, sb - st) * max(0.0, sr - sl)
    return float(intersection / max(first_area + second_area - intersection, 1e-9))


def box_center(box: np.ndarray) -> np.ndarray:
    top, left, bottom, right = np.asarray(box, dtype=np.float64)
    return np.asarray([(left + right) / 2.0, (top + bottom) / 2.0], dtype=np.float64)


def box_to_measurement(box: np.ndarray) -> np.ndarray:
    top, left, bottom, right = np.asarray(box, dtype=np.float64)
    return np.asarray([
        (left + right) / 2.0,
        (top + bottom) / 2.0,
        max(right - left, 1.0),
        max(bottom - top, 1.0),
    ], dtype=np.float64)


def state_to_box(state: np.ndarray) -> np.ndarray:
    cx, cy, _vx, _vy, width, height = np.asarray(state, dtype=np.float64).reshape(-1)
    width = max(float(width), 2.0); height = max(float(height), 2.0)
    return np.asarray([
        cy - height / 2.0,
        cx - width / 2.0,
        cy + height / 2.0,
        cx + width / 2.0,
    ], dtype=np.float32)


class ConstantVelocityKalmanFilter:
    """State: [cx, cy, vx, vy, width, height]."""

    def __init__(
        self,
        initial_box: np.ndarray,
        dt: float = 1.0,
        process_noise: float = 1.2,
        measurement_noise: float = 3.0,
    ) -> None:
        measurement = box_to_measurement(initial_box)
        self.x = np.asarray([
            measurement[0], measurement[1], 0.0, 0.0,
            measurement[2], measurement[3],
        ], dtype=np.float64).reshape(6, 1)
        self.F = np.eye(6, dtype=np.float64)
        self.F[0, 2] = dt; self.F[1, 3] = dt
        self.H = np.zeros((4, 6), dtype=np.float64)
        self.H[0, 0] = 1.0; self.H[1, 1] = 1.0
        self.H[2, 4] = 1.0; self.H[3, 5] = 1.0
        self.P = np.diag([20.0, 20.0, 25.0, 25.0, 10.0, 10.0])
        self.Q = np.diag([
            process_noise, process_noise,
            2.0 * process_noise, 2.0 * process_noise,
            0.25 * process_noise, 0.25 * process_noise,
        ])
        self.R = np.diag([
            measurement_noise, measurement_noise,
            1.5 * measurement_noise, 1.5 * measurement_noise,
        ])

    def predict(self) -> np.ndarray:
        self.x = self.F @ self.x
        self.P = self.F @ self.P @ self.F.T + self.Q
        return state_to_box(self.x)

    def update(self, box: np.ndarray) -> np.ndarray:
        z = box_to_measurement(box).reshape(4, 1)
        innovation = z - self.H @ self.x
        innovation_covariance = self.H @ self.P @ self.H.T + self.R
        gain = self.P @ self.H.T @ np.linalg.inv(innovation_covariance)
        self.x = self.x + gain @ innovation
        identity = np.eye(6, dtype=np.float64)
        self.P = (identity - gain @ self.H) @ self.P
        return state_to_box(self.x)

    def innovation_distance(self, box: np.ndarray) -> float:
        z = box_to_measurement(box).reshape(4, 1)
        innovation = z - self.H @ self.x
        covariance = self.H @ self.P @ self.H.T + self.R
        return float(np.sqrt((innovation.T @ np.linalg.inv(covariance) @ innovation).item()))

    @property
    def box(self) -> np.ndarray:
        return state_to_box(self.x)


@dataclass
class Track:
    track_id: int
    filter: ConstantVelocityKalmanFilter
    confidence: float
    appearance: np.ndarray
    age: int = 1
    hits: int = 1
    consecutive_hits: int = 1
    time_since_update: int = 0
    state: str = "tentative"

    def predict(self) -> np.ndarray:
        self.age += 1
        self.time_since_update += 1
        self.consecutive_hits = 0
        return self.filter.predict()

    def update(self, detection: dict, min_hits: int) -> np.ndarray:
        self.time_since_update = 0
        self.hits += 1
        self.consecutive_hits += 1
        self.confidence = float(detection["confidence"])
        if "appearance" in detection:
            measured = np.asarray(detection["appearance"], dtype=np.float64)
            self.appearance = 0.82 * self.appearance + 0.18 * measured
            self.appearance /= max(float(np.linalg.norm(self.appearance)), 1e-8)
        box = self.filter.update(detection["box"])
        if self.hits >= int(min_hits):
            self.state = "confirmed"
        return box

    def mark_missed(self, max_age: int) -> None:
        if self.time_since_update > int(max_age):
            self.state = "deleted"

    @property
    def box(self) -> np.ndarray:
        return self.filter.box


class MultiObjectTracker:
    def __init__(
        self,
        confidence_threshold: float = 0.45,
        min_iou: float = 0.02,
        max_center_distance: float = 42.0,
        maximum_mahalanobis_distance: float = 12.0,
        maximum_appearance_distance: float = 0.55,
        max_age: int = 14,
        min_hits: int = 2,
    ) -> None:
        self.confidence_threshold = float(confidence_threshold)
        self.min_iou = float(min_iou)
        self.max_center_distance = float(max_center_distance)
        self.maximum_mahalanobis_distance = float(maximum_mahalanobis_distance)
        self.maximum_appearance_distance = float(maximum_appearance_distance)
        self.max_age = int(max_age)
        self.min_hits = int(min_hits)
        self.tracks: list[Track] = []
        self.next_id = 1

    def _association_cost(self, track: Track, detection: dict) -> float:
        predicted_box = track.box
        detection_box = np.asarray(detection["box"], dtype=np.float32)
        overlap = box_iou(predicted_box, detection_box)
        distance = float(np.linalg.norm(box_center(predicted_box) - box_center(detection_box)))
        mahalanobis = track.filter.innovation_distance(detection_box)
        measured_appearance = np.asarray(
            detection.get("appearance", track.appearance),
            dtype=np.float64,
        )
        appearance_distance = float(np.linalg.norm(track.appearance - measured_appearance))
        if (
            (overlap < self.min_iou and distance > self.max_center_distance)
            or mahalanobis > self.maximum_mahalanobis_distance
            or appearance_distance > self.maximum_appearance_distance
        ):
            return 1e6
        confidence_penalty = 0.10 * (1.0 - float(detection["confidence"]))
        return float(
            (1.0 - overlap)
            + 0.32 * min(distance / max(self.max_center_distance, 1e-9), 1.5)
            + 0.020 * min(mahalanobis, 20.0)
            + 0.55 * appearance_distance
            + confidence_penalty
        )

    def update(self, detections: list[dict]) -> list[dict]:
        detections = [
            detection for detection in detections
            if float(detection["confidence"]) >= self.confidence_threshold
        ]

        for track in self.tracks:
            track.predict()

        matched_tracks: set[int] = set()
        matched_detections: set[int] = set()

        if self.tracks and detections:
            cost = np.asarray([
                [self._association_cost(track, detection) for detection in detections]
                for track in self.tracks
            ], dtype=np.float64)
            row_indices, column_indices = linear_sum_assignment(cost)
            for row, column in zip(row_indices, column_indices):
                if cost[row, column] >= 1e5:
                    continue
                self.tracks[row].update(detections[column], self.min_hits)
                matched_tracks.add(int(row))
                matched_detections.add(int(column))

        for index, track in enumerate(self.tracks):
            if index not in matched_tracks:
                track.mark_missed(self.max_age)

        for index, detection in enumerate(detections):
            if index in matched_detections:
                continue
            new_track = Track(
                track_id=self.next_id,
                filter=ConstantVelocityKalmanFilter(detection["box"]),
                confidence=float(detection["confidence"]),
                appearance=np.asarray(
                    detection.get("appearance", np.zeros(3)),
                    dtype=np.float64,
                ),
            )
            if self.min_hits <= 1:
                new_track.state = "confirmed"
            self.next_id += 1
            self.tracks.append(new_track)

        self.tracks = [track for track in self.tracks if track.state != "deleted"]

        outputs = []
        for track in self.tracks:
            if track.state == "confirmed" or track.hits >= self.min_hits:
                outputs.append({
                    "track_id": track.track_id,
                    "box": track.box.copy(),
                    "confidence": track.confidence,
                    "age": track.age,
                    "hits": track.hits,
                    "time_since_update": track.time_since_update,
                    "state": track.state,
                    "is_prediction": bool(track.time_since_update > 0),
                })
        return outputs


def run_kalman_hungarian_tracker(
    detections: list[list[dict]],
    **tracker_parameters,
) -> list[list[dict]]:
    tracker = MultiObjectTracker(**tracker_parameters)
    output = []
    for frame_detections in detections:
        output.append(tracker.update(frame_detections))
    return output


class GreedyIoUTracker:
    """Simple baseline without motion prediction or global assignment."""

    def __init__(self, iou_threshold: float = 0.15, max_age: int = 2,
                 confidence_threshold: float = 0.45) -> None:
        self.iou_threshold = float(iou_threshold)
        self.max_age = int(max_age)
        self.confidence_threshold = float(confidence_threshold)
        self.active: list[dict] = []
        self.next_id = 1

    def update(self, detections: list[dict]) -> list[dict]:
        detections = [d for d in detections if float(d["confidence"]) >= self.confidence_threshold]
        for track in self.active:
            track["missed"] += 1

        used: set[int] = set()
        for track in self.active:
            best_index = -1; best_overlap = self.iou_threshold
            for index, detection in enumerate(detections):
                if index in used:
                    continue
                overlap = box_iou(track["box"], detection["box"])
                if overlap > best_overlap:
                    best_overlap = overlap; best_index = index
            if best_index >= 0:
                detection = detections[best_index]
                track["box"] = np.asarray(detection["box"], dtype=np.float32)
                track["confidence"] = float(detection["confidence"])
                track["missed"] = 0
                track["hits"] += 1
                used.add(best_index)

        for index, detection in enumerate(detections):
            if index in used:
                continue
            self.active.append({
                "track_id": self.next_id,
                "box": np.asarray(detection["box"], dtype=np.float32),
                "confidence": float(detection["confidence"]),
                "missed": 0,
                "hits": 1,
            })
            self.next_id += 1

        self.active = [track for track in self.active if track["missed"] <= self.max_age]
        return [{
            "track_id": track["track_id"],
            "box": track["box"].copy(),
            "confidence": track["confidence"],
            "age": track["hits"] + track["missed"],
            "hits": track["hits"],
            "time_since_update": track["missed"],
            "state": "confirmed",
            "is_prediction": bool(track["missed"] > 0),
        } for track in self.active]


def run_greedy_iou_tracker(
    detections: list[list[dict]],
    **parameters,
) -> list[list[dict]]:
    tracker = GreedyIoUTracker(**parameters)
    return [tracker.update(frame_detections) for frame_detections in detections]
