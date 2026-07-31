"""Computer Vision Series Phase 6: multi-object detection and tracking."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.algorithms.multi_object_tracker import (
    box_center,
    box_iou,
    run_greedy_iou_tracker,
    run_kalman_hungarian_tracker,
)
from src.analysis.tracking_metrics import (
    benchmark,
    evaluate_detections,
    evaluate_tracking,
    occlusion_recovery_metrics,
)
from src.data.synthetic_tracking import create_multi_object_sequence

FIG = ROOT / "results" / "figures"
ANI = ROOT / "results" / "animations"
MET = ROOT / "results" / "metrics"
OCCLUSION_INTERVAL = (40, 51)


def draw_box(ax, box, label: str, linestyle: str = "-") -> None:
    top, left, bottom, right = [float(v) for v in box]
    rectangle = plt.Rectangle(
        (left, top),
        right - left,
        bottom - top,
        fill=False,
        linewidth=1.7,
        linestyle=linestyle,
    )
    ax.add_patch(rectangle)
    ax.text(left, max(top - 2.0, 1.0), label, fontsize=8)


def save_sequence_overview(sequence) -> None:
    indices = [8, 34, 45, 70]
    fig, axes = plt.subplots(2, 4, figsize=(15.0, 7.8))
    for column, frame_index in enumerate(indices):
        axes[0, column].imshow(sequence.frames[frame_index])
        for truth in sequence.ground_truth[frame_index]:
            style = "-" if truth["visible"] else ":"
            draw_box(
                axes[0, column], truth["box"],
                f"GT {truth['object_id']}", linestyle=style,
            )
        axes[0, column].set_title(f"Ground truth | frame {frame_index}")

        axes[1, column].imshow(sequence.frames[frame_index])
        for detection in sequence.detections[frame_index]:
            draw_box(
                axes[1, column], detection["box"],
                f"det {detection['confidence']:.2f}",
            )
        axes[1, column].set_title(f"Noisy detections | frame {frame_index}")

    for ax in axes.flat:
        ax.axis("off")
    fig.suptitle("Synthetic Multi-Object Detection and Occlusion Scenario")
    fig.tight_layout()
    fig.savefig(FIG / "01_tracking_sequence_overview.png", dpi=190)
    plt.close(fig)


def detector_study(sequence) -> tuple[pd.DataFrame, dict]:
    rows = []
    for threshold in [0.25, 0.35, 0.45, 0.55, 0.65, 0.75]:
        metrics = evaluate_detections(
            sequence.ground_truth,
            sequence.detections,
            confidence_threshold=threshold,
            iou_threshold=0.50,
        )
        rows.append({"confidence_threshold": threshold, **metrics})
    table = pd.DataFrame(rows)
    selected = table.iloc[(table["f1"] - table["f1"].max()).abs().argmin()].to_dict()

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.1))
    axes[0].plot(table["confidence_threshold"], table["precision"], marker="o", label="Precision")
    axes[0].plot(table["confidence_threshold"], table["recall"], marker="s", label="Recall")
    axes[0].plot(table["confidence_threshold"], table["f1"], marker="^", label="F1")
    axes[0].set_xlabel("Detection confidence threshold")
    axes[0].set_ylabel("Metric")
    axes[0].set_ylim(0.0, 1.03)
    axes[0].set_title("Detector Operating Point")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()

    true_confidence = [
        float(d["confidence"])
        for frame in sequence.detections
        for d in frame
        if int(d["source_object_id"]) > 0
    ]
    false_confidence = [
        float(d["confidence"])
        for frame in sequence.detections
        for d in frame
        if int(d["source_object_id"]) < 0
    ]
    axes[1].hist(true_confidence, bins=20, alpha=0.6, label="true detections")
    axes[1].hist(false_confidence, bins=20, alpha=0.6, label="false detections")
    axes[1].set_xlabel("Detection confidence")
    axes[1].set_ylabel("Count")
    axes[1].set_title("Confidence Distributions")
    axes[1].grid(True, axis="y", alpha=0.3)
    axes[1].legend()

    fig.tight_layout()
    fig.savefig(FIG / "02_detector_quality.png", dpi=190)
    plt.close(fig)
    return table, selected


def run_trackers(sequence):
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
        maximum_mahalanobis_distance=13.0,
        max_age=14,
        min_hits=2,
    )
    return greedy, kalman


def save_association_figure(sequence, kalman_output) -> None:
    frame_index = 38
    fig, axes = plt.subplots(1, 2, figsize=(13.0, 5.2))
    axes[0].imshow(sequence.frames[frame_index])
    for detection_index, detection in enumerate(sequence.detections[frame_index]):
        draw_box(axes[0], detection["box"], f"D{detection_index}")
    axes[0].set_title("Detections before association")

    axes[1].imshow(sequence.frames[frame_index])
    for track in kalman_output[frame_index]:
        draw_box(axes[1], track["box"], f"T{track['track_id']}")
        center = box_center(track["box"])
        axes[1].scatter(center[0], center[1], s=22)
    axes[1].set_title("Kalman Prediction + Hungarian Assignment")

    for ax in axes:
        ax.axis("off")
    fig.suptitle("Data Association near a Multi-Object Crossing")
    fig.tight_layout()
    fig.savefig(FIG / "03_data_association.png", dpi=190)
    plt.close(fig)


def tracker_comparison(sequence, greedy_output, kalman_output):
    greedy_metrics, greedy_frames = evaluate_tracking(
        sequence.ground_truth,
        greedy_output,
        iou_threshold=0.35,
    )
    kalman_metrics, kalman_frames = evaluate_tracking(
        sequence.ground_truth,
        kalman_output,
        iou_threshold=0.35,
    )
    table = pd.DataFrame([
        {"tracker": "Greedy IoU", **greedy_metrics},
        {"tracker": "Kalman + Hungarian", **kalman_metrics},
    ])

    metrics_to_plot = ["mota", "motp_mean_iou", "simplified_id_f1"]
    positions = np.arange(len(metrics_to_plot))
    width = 0.35
    fig, axes = plt.subplots(1, 2, figsize=(14.0, 5.2))
    axes[0].bar(
        positions - width / 2,
        [greedy_metrics[name] for name in metrics_to_plot],
        width=width,
        label="Greedy IoU",
    )
    axes[0].bar(
        positions + width / 2,
        [kalman_metrics[name] for name in metrics_to_plot],
        width=width,
        label="Kalman + Hungarian",
    )
    axes[0].set_xticks(positions)
    axes[0].set_xticklabels(["MOTA", "MOTP IoU", "ID F1"])
    axes[0].set_ylim(0.0, 1.03)
    axes[0].set_ylabel("Metric")
    axes[0].set_title("Tracking Quality")
    axes[0].grid(True, axis="y", alpha=0.3)
    axes[0].legend()

    error_names = ["false_positives", "false_negatives", "identity_switches", "fragmentations"]
    axes[1].bar(
        np.arange(len(error_names)) - width / 2,
        [greedy_metrics[name] for name in error_names],
        width=width,
        label="Greedy IoU",
    )
    axes[1].bar(
        np.arange(len(error_names)) + width / 2,
        [kalman_metrics[name] for name in error_names],
        width=width,
        label="Kalman + Hungarian",
    )
    axes[1].set_xticks(np.arange(len(error_names)))
    axes[1].set_xticklabels(["FP", "FN", "ID switches", "Fragments"], rotation=18)
    axes[1].set_ylabel("Count")
    axes[1].set_title("Tracking Errors")
    axes[1].grid(True, axis="y", alpha=0.3)
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(FIG / "04_tracker_metric_comparison.png", dpi=190)
    plt.close(fig)

    return table, pd.DataFrame(greedy_frames), pd.DataFrame(kalman_frames)


def trajectories_figure(sequence, kalman_output) -> pd.DataFrame:
    rows = []
    fig, ax = plt.subplots(figsize=(11.0, 7.0))

    for object_id in sequence.object_ids:
        centers = [
            box_center(next(entry["box"] for entry in frame if int(entry["object_id"]) == object_id))
            for frame in sequence.ground_truth
        ]
        centers = np.asarray(centers)
        ax.plot(centers[:, 0], centers[:, 1], linestyle="--", linewidth=2.0, label=f"GT {object_id}")

    track_ids = sorted({int(track["track_id"]) for frame in kalman_output for track in frame})
    for track_id in track_ids:
        track_rows = []
        for frame_index, frame in enumerate(kalman_output):
            for track in frame:
                if int(track["track_id"]) == track_id:
                    center = box_center(track["box"])
                    track_rows.append((frame_index, center[0], center[1], bool(track["is_prediction"])))
                    rows.append({
                        "frame": frame_index,
                        "track_id": track_id,
                        "center_x": center[0],
                        "center_y": center[1],
                        "is_prediction": bool(track["is_prediction"]),
                        "top": float(track["box"][0]),
                        "left": float(track["box"][1]),
                        "bottom": float(track["box"][2]),
                        "right": float(track["box"][3]),
                    })
        if len(track_rows) >= 3:
            values = np.asarray(track_rows, dtype=float)
            ax.plot(values[:, 1], values[:, 2], linewidth=1.4, label=f"Track {track_id}")

    ax.invert_yaxis()
    ax.set_xlabel("Image x [px]")
    ax.set_ylabel("Image y [px]")
    ax.set_title("Ground-Truth and Estimated Image Trajectories")
    ax.grid(True, alpha=0.3)
    ax.legend(ncol=3, fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "05_track_trajectories.png", dpi=190)
    plt.close(fig)
    return pd.DataFrame(rows)


def lifecycle_figure(kalman_frame_table: pd.DataFrame) -> None:
    fig, axes = plt.subplots(2, 1, figsize=(13.0, 7.5))
    axes[0].plot(kalman_frame_table["frame"], kalman_frame_table["track_count"], label="active tracks")
    axes[0].plot(kalman_frame_table["frame"], kalman_frame_table["ground_truth_count"], label="ground truth")
    axes[0].axvspan(OCCLUSION_INTERVAL[0], OCCLUSION_INTERVAL[1], alpha=0.18, label="occlusion")
    axes[0].set_ylabel("Count")
    axes[0].set_title("Track Lifecycle and Occlusion")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()

    axes[1].plot(kalman_frame_table["frame"], kalman_frame_table["mean_iou"], label="frame mean IoU")
    axes[1].plot(kalman_frame_table["frame"], kalman_frame_table["false_negatives"] / 3.0, label="FN / 3")
    axes[1].axvspan(OCCLUSION_INTERVAL[0], OCCLUSION_INTERVAL[1], alpha=0.18)
    axes[1].set_xlabel("Frame")
    axes[1].set_ylabel("Normalized value")
    axes[1].set_ylim(0.0, 1.05)
    axes[1].set_title("Frame-Level Tracking Quality")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(FIG / "06_track_lifecycle.png", dpi=190)
    plt.close(fig)


def occlusion_figure(sequence, kalman_output, recovery) -> None:
    indices = [38, 43, 49, 53]
    fig, axes = plt.subplots(1, 4, figsize=(15.0, 4.5))
    for ax, frame_index in zip(axes, indices):
        ax.imshow(sequence.frames[frame_index])
        for truth in sequence.ground_truth[frame_index]:
            if int(truth["object_id"]) == 2:
                draw_box(ax, truth["box"], "GT 2", linestyle=":" if not truth["visible"] else "-")
        for track in kalman_output[frame_index]:
            draw_box(ax, track["box"], f"T{track['track_id']}")
        ax.set_title(f"Frame {frame_index}")
        ax.axis("off")
    fig.suptitle(
        "Occlusion Prediction and Identity Recovery | "
        f"preserved={recovery['identity_preserved']}"
    )
    fig.tight_layout()
    fig.savefig(FIG / "07_occlusion_recovery.png", dpi=190)
    plt.close(fig)


def parameter_study(sequence) -> pd.DataFrame:
    rows = []
    for max_age in [1, 3, 6, 10, 14, 20]:
        output = run_kalman_hungarian_tracker(
            sequence.detections,
            confidence_threshold=0.45,
            min_iou=0.01,
            max_center_distance=44.0,
            maximum_mahalanobis_distance=13.0,
            max_age=max_age,
            min_hits=2,
        )
        metrics, _ = evaluate_tracking(
            sequence.ground_truth,
            output,
            iou_threshold=0.35,
        )
        rows.append({"max_age": max_age, **metrics})
    table = pd.DataFrame(rows)

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.0))
    axes[0].plot(table["max_age"], table["mota"], marker="o", label="MOTA")
    axes[0].plot(table["max_age"], table["simplified_id_f1"], marker="s", label="ID F1")
    axes[0].set_xlabel("Maximum missed frames")
    axes[0].set_ylabel("Metric")
    axes[0].set_ylim(0.0, 1.03)
    axes[0].set_title("Track-Age Sensitivity")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()

    axes[1].plot(table["max_age"], table["identity_switches"], marker="o", label="ID switches")
    axes[1].plot(table["max_age"], table["false_positives"], marker="s", label="False positives")
    axes[1].plot(table["max_age"], table["false_negatives"], marker="^", label="False negatives")
    axes[1].set_xlabel("Maximum missed frames")
    axes[1].set_ylabel("Count")
    axes[1].set_title("Persistence Tradeoff")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(FIG / "08_parameter_sensitivity.png", dpi=190)
    plt.close(fig)
    return table


def runtime_study(sequence) -> pd.DataFrame:
    functions = {
        "Greedy IoU": lambda: run_greedy_iou_tracker(
            sequence.detections,
            iou_threshold=0.12,
            max_age=2,
            confidence_threshold=0.45,
        ),
        "Kalman + Hungarian": lambda: run_kalman_hungarian_tracker(
            sequence.detections,
            confidence_threshold=0.45,
            min_iou=0.01,
            max_center_distance=44.0,
            maximum_mahalanobis_distance=13.0,
            max_age=14,
            min_hits=2,
        ),
    }
    rows = []
    for name, function in functions.items():
        result = benchmark(function, repetitions=5)
        rows.append({
            "tracker": name,
            **result,
            "mean_frame_latency_ms": result["mean_sequence_latency_ms"] / len(sequence.frames),
            "estimated_frames_per_second": 1000.0 / max(
                result["mean_sequence_latency_ms"] / len(sequence.frames), 1e-9
            ),
        })
    table = pd.DataFrame(rows).sort_values("mean_frame_latency_ms")

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8))
    axes[0].bar(table["tracker"], table["mean_frame_latency_ms"])
    axes[0].set_ylabel("Mean frame latency [ms]")
    axes[0].set_title("Tracking Runtime")
    axes[0].grid(True, axis="y", alpha=0.3)
    axes[1].bar(table["tracker"], table["estimated_frames_per_second"])
    axes[1].set_ylabel("Estimated frames per second")
    axes[1].set_title("Tracking Throughput")
    axes[1].grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIG / "09_runtime_comparison.png", dpi=190)
    plt.close(fig)
    return table


def save_animation(sequence, kalman_output) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.8))

    def update(frame_index: int):
        for ax in axes:
            ax.clear()
        axes[0].imshow(sequence.frames[frame_index])
        for detection in sequence.detections[frame_index]:
            if float(detection["confidence"]) >= 0.45:
                draw_box(axes[0], detection["box"], f"D {detection['confidence']:.2f}")
        axes[0].set_title(f"Detections | frame {frame_index}")
        axes[0].axis("off")

        axes[1].imshow(sequence.frames[frame_index])
        for track in kalman_output[frame_index]:
            suffix = "P" if track["is_prediction"] else "U"
            draw_box(axes[1], track["box"], f"T{track['track_id']} {suffix}")
        axes[1].set_title("Kalman–Hungarian tracks")
        axes[1].axis("off")
        fig.tight_layout()
        return []

    animation = FuncAnimation(
        fig,
        update,
        frames=len(sequence.frames),
        interval=90,
        blit=False,
    )
    animation.save(
        ANI / "multi_object_tracking_stream.gif",
        writer=PillowWriter(fps=10),
        dpi=78,
    )
    plt.close(fig)


def save_logs(sequence, track_log: pd.DataFrame) -> None:
    detection_rows = []
    truth_rows = []
    for frame_index, (frame_truth, frame_detections) in enumerate(
        zip(sequence.ground_truth, sequence.detections)
    ):
        for truth in frame_truth:
            detection_box = truth["box"]
            truth_rows.append({
                "frame": frame_index,
                "object_id": int(truth["object_id"]),
                "visible": bool(truth["visible"]),
                "top": float(detection_box[0]),
                "left": float(detection_box[1]),
                "bottom": float(detection_box[2]),
                "right": float(detection_box[3]),
            })
        for detection_index, detection in enumerate(frame_detections):
            box = detection["box"]
            detection_rows.append({
                "frame": frame_index,
                "detection_index": detection_index,
                "confidence": float(detection["confidence"]),
                "source_object_id": int(detection["source_object_id"]),
                "top": float(box[0]),
                "left": float(box[1]),
                "bottom": float(box[2]),
                "right": float(box[3]),
            })
    pd.DataFrame(truth_rows).to_csv(MET / "ground_truth.csv", index=False)
    pd.DataFrame(detection_rows).to_csv(MET / "detections.csv", index=False)
    track_log.to_csv(MET / "kalman_hungarian_tracks.csv", index=False)


def main() -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    ANI.mkdir(parents=True, exist_ok=True)
    MET.mkdir(parents=True, exist_ok=True)

    sequence = create_multi_object_sequence(
        frame_count=90,
        height=128,
        width=176,
        detection_probability=0.92,
        false_positive_rate=0.25,
        localization_noise_px=1.8,
        occlusion_interval=OCCLUSION_INTERVAL,
        random_state=42,
    )

    save_sequence_overview(sequence)
    detector_table, selected_detector = detector_study(sequence)
    greedy_output, kalman_output = run_trackers(sequence)
    save_association_figure(sequence, kalman_output)
    tracker_table, greedy_frames, kalman_frames = tracker_comparison(
        sequence, greedy_output, kalman_output
    )
    track_log = trajectories_figure(sequence, kalman_output)
    lifecycle_figure(kalman_frames)
    recovery = occlusion_recovery_metrics(
        sequence.ground_truth,
        kalman_output,
        object_id=2,
        occlusion_interval=OCCLUSION_INTERVAL,
        iou_threshold=0.30,
    )
    occlusion_figure(sequence, kalman_output, recovery)
    parameter_table = parameter_study(sequence)
    runtime_table = runtime_study(sequence)
    save_animation(sequence, kalman_output)
    save_logs(sequence, track_log)

    detector_table.to_csv(MET / "detector_threshold_study.csv", index=False)
    tracker_table.to_csv(MET / "tracker_comparison.csv", index=False)
    greedy_frames.to_csv(MET / "greedy_frame_metrics.csv", index=False)
    kalman_frames.to_csv(MET / "kalman_frame_metrics.csv", index=False)
    parameter_table.to_csv(MET / "track_age_parameter_study.csv", index=False)
    runtime_table.to_csv(MET / "runtime_benchmark.csv", index=False)
    pd.DataFrame([recovery]).to_csv(MET / "occlusion_recovery.csv", index=False)

    kalman_metrics = tracker_table[
        tracker_table["tracker"] == "Kalman + Hungarian"
    ].iloc[0].to_dict()
    greedy_metrics = tracker_table[
        tracker_table["tracker"] == "Greedy IoU"
    ].iloc[0].to_dict()

    summary = {
        "series": "Computer Vision, Hardware and Sensor Fusion",
        "phase": 6,
        "topic": "Multi-object detection and tracking",
        "sequence": {
            "frame_count": int(len(sequence.frames)),
            "object_count": int(len(sequence.object_ids)),
            "occlusion_interval": list(OCCLUSION_INTERVAL),
        },
        "selected_detector_operating_point": selected_detector,
        "greedy_iou_tracker": greedy_metrics,
        "kalman_hungarian_tracker": kalman_metrics,
        "occlusion_recovery": recovery,
        "runtime_benchmark": runtime_table.to_dict(orient="records"),
        "important_notes": [
            "Detection creates per-frame boxes, while tracking assigns persistent identities through time.",
            "A constant-velocity Kalman filter predicts object state during missed detections and short occlusions.",
            "Hungarian assignment finds a globally optimal one-to-one association for the selected cost matrix.",
            "Gating rejects physically implausible matches before assignment.",
            "Track confirmation reduces false tracks, while maximum age controls persistence through missed detections.",
            "Long persistence can recover occlusions but can also increase false positive predicted tracks.",
            "Identity switches and fragmentations reveal errors not visible in box precision and recall.",
            "MOTA combines false positives, false negatives, and identity switches; MOTP here is mean matched IoU.",
            "The simplified ID F1 implementation is educational and is not a replacement for an official benchmark toolkit.",
            "Real deployment must evaluate detector delay, synchronization, appearance changes, crowding, camera motion, latency, and target hardware.",
        ],
    }
    (MET / "experiment_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )

    if float(kalman_metrics["mota"]) < 0.68:
        raise RuntimeError("Kalman-Hungarian MOTA is too low")
    if float(kalman_metrics["simplified_id_f1"]) < 0.72:
        raise RuntimeError("Identity F1 is too low")
    if int(kalman_metrics["identity_switches"]) > int(greedy_metrics["identity_switches"]):
        raise RuntimeError("Kalman tracker should not increase identity switches")

    print("Multi-object detection and tracking project completed successfully.")


if __name__ == "__main__":
    main()
