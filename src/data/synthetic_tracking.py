"""Synthetic multi-object video, ground truth, and noisy detections."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class MultiObjectSequence:
    frames: np.ndarray
    ground_truth: list[list[dict]]
    detections: list[list[dict]]
    object_ids: list[int]


def _background(height: int, width: int, rng: np.random.Generator) -> np.ndarray:
    rows = np.linspace(0.10, 0.34, height, dtype=np.float32)[:, None]
    cols = np.linspace(0.00, 0.18, width, dtype=np.float32)[None, :]
    image = np.zeros((height, width, 3), dtype=np.float32)
    image[..., 0] = rows + 0.30 * cols
    image[..., 1] = 0.80 * rows + 0.75 * cols
    image[..., 2] = 0.55 * rows + cols
    rr, cc = np.indices((height, width))
    checker = ((rr // 14 + cc // 18) % 2).astype(np.float32)
    image += 0.020 * checker[..., None]
    image += rng.normal(0.0, 0.008, image.shape).astype(np.float32)
    return np.clip(image, 0.0, 1.0)


def _box_from_center(cx: float, cy: float, width: float, height: float,
                     image_width: int, image_height: int) -> np.ndarray:
    left = np.clip(cx - width / 2.0, 0.0, image_width - 2.0)
    top = np.clip(cy - height / 2.0, 0.0, image_height - 2.0)
    right = np.clip(cx + width / 2.0, left + 1.0, image_width - 1.0)
    bottom = np.clip(cy + height / 2.0, top + 1.0, image_height - 1.0)
    return np.asarray([top, left, bottom, right], dtype=np.float32)


def _trajectory(object_id: int, frame_index: int, frame_count: int,
                width: int, height: int) -> tuple[float, float, float, float]:
    phase = frame_index / max(frame_count - 1, 1)
    if object_id == 1:
        cx = 18.0 + phase * (width - 36.0)
        cy = 38.0 + 10.0 * np.sin(2.0 * np.pi * phase)
        bw, bh = 24.0, 20.0
    elif object_id == 2:
        cx = width - 20.0 - phase * (width - 40.0)
        cy = 72.0 + 8.0 * np.cos(2.0 * np.pi * phase)
        bw, bh = 26.0, 22.0
    elif object_id == 3:
        cx = 34.0 + 0.58 * width * phase
        cy = height - 22.0 - 0.52 * height * phase
        bw, bh = 20.0 + 5.0 * phase, 18.0 + 4.0 * phase
    else:
        raise ValueError("Unsupported object id")
    return cx, cy, bw, bh


def _draw_object(frame: np.ndarray, box: np.ndarray, object_id: int) -> None:
    top, left, bottom, right = [int(round(float(v))) for v in box]
    top = max(top, 0); left = max(left, 0)
    bottom = min(bottom, frame.shape[0] - 1); right = min(right, frame.shape[1] - 1)
    colors = {
        1: np.asarray([0.88, 0.25, 0.15], dtype=np.float32),
        2: np.asarray([0.12, 0.72, 0.28], dtype=np.float32),
        3: np.asarray([0.18, 0.36, 0.90], dtype=np.float32),
    }
    frame[top:bottom, left:right, :] = colors[object_id]
    for column in range(left + object_id + 2, right, 5 + object_id):
        frame[top:bottom, column:min(column + 2, right), :] *= 0.55


def create_multi_object_sequence(
    frame_count: int = 90,
    height: int = 128,
    width: int = 176,
    detection_probability: float = 0.92,
    false_positive_rate: float = 0.25,
    localization_noise_px: float = 1.8,
    occlusion_interval: tuple[int, int] = (40, 51),
    random_state: int = 42,
) -> MultiObjectSequence:
    rng = np.random.default_rng(random_state)
    base = _background(height, width, rng)
    frames: list[np.ndarray] = []
    ground_truth: list[list[dict]] = []
    detections: list[list[dict]] = []
    object_ids = [1, 2, 3]

    for frame_index in range(frame_count):
        frame = base.copy()
        frame_truth: list[dict] = []
        frame_detections: list[dict] = []

        for object_id in object_ids:
            cx, cy, bw, bh = _trajectory(object_id, frame_index, frame_count, width, height)
            box = _box_from_center(cx, cy, bw, bh, width, height)
            visible = not (
                object_id == 2
                and occlusion_interval[0] <= frame_index <= occlusion_interval[1]
            )
            frame_truth.append({"object_id": object_id, "box": box.copy(), "visible": visible})
            if visible:
                _draw_object(frame, box, object_id)

            if visible and rng.random() < float(detection_probability):
                noisy = box + rng.normal(0.0, localization_noise_px, 4).astype(np.float32)
                noisy[0] = np.clip(noisy[0], 0.0, height - 3.0)
                noisy[1] = np.clip(noisy[1], 0.0, width - 3.0)
                noisy[2] = np.clip(noisy[2], noisy[0] + 2.0, height - 1.0)
                noisy[3] = np.clip(noisy[3], noisy[1] + 2.0, width - 1.0)
                appearance_base = {
                    1: np.asarray([1.0, 0.10, 0.10], dtype=np.float32),
                    2: np.asarray([0.10, 1.0, 0.10], dtype=np.float32),
                    3: np.asarray([0.10, 0.10, 1.0], dtype=np.float32),
                }[object_id]
                appearance = appearance_base + rng.normal(0.0, 0.035, 3).astype(np.float32)
                appearance = appearance / max(float(np.linalg.norm(appearance)), 1e-8)
                frame_detections.append({
                    "box": noisy.astype(np.float32),
                    "confidence": float(np.clip(rng.normal(0.86, 0.08), 0.45, 0.99)),
                    "source_object_id": object_id,
                    "appearance": appearance.astype(np.float32),
                })

        for _ in range(int(rng.poisson(float(false_positive_rate)))):
            fp_w = float(rng.uniform(14.0, 28.0)); fp_h = float(rng.uniform(12.0, 26.0))
            fp_cx = float(rng.uniform(fp_w / 2.0, width - fp_w / 2.0))
            fp_cy = float(rng.uniform(fp_h / 2.0, height - fp_h / 2.0))
            appearance = rng.uniform(0.0, 1.0, 3).astype(np.float32)
            appearance = appearance / max(float(np.linalg.norm(appearance)), 1e-8)
            frame_detections.append({
                "box": _box_from_center(fp_cx, fp_cy, fp_w, fp_h, width, height),
                "confidence": float(rng.uniform(0.25, 0.65)),
                "source_object_id": -1,
                "appearance": appearance.astype(np.float32),
            })

        frame += rng.normal(0.0, 0.006, frame.shape).astype(np.float32)
        frames.append(np.clip(frame, 0.0, 1.0))
        ground_truth.append(frame_truth)
        detections.append(frame_detections)

    return MultiObjectSequence(
        frames=np.asarray(frames, dtype=np.float32),
        ground_truth=ground_truth,
        detections=detections,
        object_ids=object_ids,
    )
