"""Research evaluation, baseline/ablation benchmarks, and experiment exports (FR-09, Section 7)."""

from dataclasses import dataclass
from io import StringIO
from pathlib import Path
from typing import Dict, List, Optional
import csv
import json
import platform

import numpy as np
import torch

from src.adaptive_sampler import (
    SamplingConfig,
    SamplingRunResult,
    run_sampling_engine,
)
from src.face_matcher import FaceMatcher


@dataclass(frozen=True)
class GroundTruthInterval:
    """Annotated ground-truth appearance interval in seconds."""

    start_timestamp: float
    end_timestamp: float
    label: str = "participant"


@dataclass(frozen=True)
class EvaluationMetrics:
    """Standard retrieval and efficiency metrics against ground truth and baseline."""

    strategy: str
    tp: int
    fp: int
    fn: int
    precision: float
    recall: float
    f1_score: float
    mean_timestamp_error_sec: Optional[float]
    frames_analysed: int
    frames_per_minute: float
    processing_duration_sec: float
    frame_reduction_pct: Optional[float]
    time_reduction_pct: Optional[float]


def parse_ground_truth_json(raw_json: str) -> List[GroundTruthInterval]:
    """Parse ground-truth intervals from a JSON list of {start, end, label?}."""
    data = json.loads(raw_json)
    intervals: List[GroundTruthInterval] = []
    for item in data:
        start = float(item.get("start_timestamp", item.get("start", 0.0)))
        end = float(item.get("end_timestamp", item.get("end", start)))
        label = str(item.get("label", "participant"))
        intervals.append(GroundTruthInterval(start_timestamp=start, end_timestamp=end, label=label))
    return intervals


def _intervals_overlap(a_start: float, a_end: float, b_start: float, b_end: float, tolerance: float = 1.0) -> bool:
    return (a_start - tolerance) <= b_end and (b_start - tolerance) <= a_end


def evaluate_run(
    run: SamplingRunResult,
    ground_truth: Optional[List[GroundTruthInterval]] = None,
    baseline_run: Optional[SamplingRunResult] = None,
    overlap_tolerance_sec: float = 1.0,
) -> EvaluationMetrics:
    """Compute Precision, Recall, F1, Timestamp Error, and Frame/Time Reduction."""
    tp = 0
    fp = 0
    fn = 0
    ts_errors: List[float] = []

    if ground_truth is not None:
        matched_gt: set[int] = set()
        for app in run.appearances:
            hit_idx: Optional[int] = None
            for idx, gt in enumerate(ground_truth):
                if idx in matched_gt:
                    continue
                if _intervals_overlap(
                    app.start_timestamp,
                    app.end_timestamp,
                    gt.start_timestamp,
                    gt.end_timestamp,
                    tolerance=overlap_tolerance_sec,
                ):
                    hit_idx = idx
                    break
            if hit_idx is not None:
                matched_gt.add(hit_idx)
                tp += 1
                gt_mid = 0.5 * (ground_truth[hit_idx].start_timestamp + ground_truth[hit_idx].end_timestamp)
                ts_errors.append(abs(app.best_timestamp - gt_mid))
            else:
                fp += 1
        fn = len(ground_truth) - len(matched_gt)

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    mae_ts = (sum(ts_errors) / len(ts_errors)) if ts_errors else None

    duration_min = max(run.metadata.duration_seconds / 60.0, 1e-6)
    frames_per_min = run.stats.frames_analysed / duration_min

    frame_red: Optional[float] = None
    time_red: Optional[float] = None
    if baseline_run is not None:
        if baseline_run.stats.frames_analysed > 0:
            frame_red = (
                (baseline_run.stats.frames_analysed - run.stats.frames_analysed)
                / baseline_run.stats.frames_analysed
                * 100.0
            )
        if baseline_run.stats.processing_duration_sec > 0:
            time_red = (
                (baseline_run.stats.processing_duration_sec - run.stats.processing_duration_sec)
                / baseline_run.stats.processing_duration_sec
                * 100.0
            )

    return EvaluationMetrics(
        strategy=run.config.strategy,
        tp=tp,
        fp=fp,
        fn=fn,
        precision=round(precision, 4),
        recall=round(recall, 4),
        f1_score=round(f1, 4),
        mean_timestamp_error_sec=round(mae_ts, 3) if mae_ts is not None else None,
        frames_analysed=run.stats.frames_analysed,
        frames_per_minute=round(frames_per_min, 2),
        processing_duration_sec=run.stats.processing_duration_sec,
        frame_reduction_pct=round(frame_red, 2) if frame_red is not None else None,
        time_reduction_pct=round(time_red, 2) if time_red is not None else None,
    )


def run_benchmark_suite(
    video_path: Path,
    matcher: FaceMatcher,
    reference_embeddings: np.ndarray,
    adaptive_config: Optional[SamplingConfig] = None,
    ground_truth: Optional[List[GroundTruthInterval]] = None,
    include_ablation: bool = False,
) -> Dict[str, tuple[SamplingRunResult, EvaluationMetrics]]:
    """Run B1 (1s), B2 (2s), B3 (5s), P1 (Adaptive), and optional A1-A5 ablations."""
    base_cfg = adaptive_config or SamplingConfig()
    configs: List[tuple[str, SamplingConfig]] = [
        ("B1: Fixed 1s", SamplingConfig.from_strategy("fixed_1s", verified_threshold=base_cfg.verified_threshold, candidate_threshold=base_cfg.candidate_threshold)),
        ("B2: Fixed 2s", SamplingConfig.from_strategy("fixed_2s", verified_threshold=base_cfg.verified_threshold, candidate_threshold=base_cfg.candidate_threshold)),
        ("B3: Fixed 5s", SamplingConfig.from_strategy("fixed_5s", verified_threshold=base_cfg.verified_threshold, candidate_threshold=base_cfg.candidate_threshold)),
        ("P1: Proposed Adaptive", base_cfg),
    ]

    if include_ablation:
        configs.extend([
            ("A2: Adaptive only", SamplingConfig(strategy="A2", use_adaptive=True, use_scene_change=False, use_dense_recheck=False, use_tracking=False)),
            ("A3: +Scene Change", SamplingConfig(strategy="A3", use_adaptive=True, use_scene_change=True, use_dense_recheck=False, use_tracking=False)),
            ("A4: +Dense Recheck", SamplingConfig(strategy="A4", use_adaptive=True, use_scene_change=True, use_dense_recheck=True, use_tracking=False)),
        ])

    runs: Dict[str, SamplingRunResult] = {}
    for label, cfg in configs:
        runs[label] = run_sampling_engine(video_path, matcher, reference_embeddings, cfg)

    baseline_b1 = runs.get("B1: Fixed 1s")
    suite: Dict[str, tuple[SamplingRunResult, EvaluationMetrics]] = {}
    for label, run_res in runs.items():
        metrics = evaluate_run(run_res, ground_truth=ground_truth, baseline_run=baseline_b1)
        suite[label] = (run_res, metrics)
    return suite


def export_appearances_csv(run: SamplingRunResult) -> str:
    """Export grouped appearances to CSV (FR-09)."""
    buf = StringIO()
    writer = csv.writer(buf)
    writer.writerow([
        "appearance_id",
        "start_timestamp",
        "end_timestamp",
        "best_timestamp",
        "similarity_score",
        "detection_quality",
        "supporting_frames",
        "verification_status",
    ])
    for app in run.appearances:
        writer.writerow([
            app.appearance_id,
            round(app.start_timestamp, 3),
            round(app.end_timestamp, 3),
            round(app.best_timestamp, 3),
            round(app.similarity_score, 4),
            round(app.detection_quality, 4),
            app.supporting_frames,
            app.verification_status,
        ])
    return buf.getvalue()


def export_decision_logs_csv(run: SamplingRunResult) -> str:
    """Export frame-selection timestamps and state decisions to CSV (FR-09)."""
    buf = StringIO()
    writer = csv.writer(buf)
    writer.writerow([
        "timestamp_sec",
        "state",
        "interval_chosen_sec",
        "scene_change_score",
        "faces_detected",
        "best_similarity",
        "best_status",
        "processing_ms",
    ])
    for log in run.decision_logs:
        writer.writerow([
            log.timestamp_sec,
            log.state,
            log.interval_chosen_sec,
            log.scene_change_score,
            log.faces_detected,
            log.best_similarity,
            log.best_status,
            log.processing_ms,
        ])
    return buf.getvalue()


def export_experiment_json(
    run: SamplingRunResult,
    metrics: Optional[EvaluationMetrics] = None,
) -> str:
    """Export complete reproducible experiment report in JSON (FR-09 & Section 9)."""
    payload = {
        "reproducibility": {
            "python_version": platform.python_version(),
            "platform": platform.platform(),
            "torch_version": torch.__version__,
            "detector": "MTCNN (facenet-pytorch)",
            "recognizer": "InceptionResnetV1 (vggface2)",
        },
        "video_metadata": {
            "video_id": run.metadata.video_id,
            "duration_seconds": round(run.metadata.duration_seconds, 3),
            "fps": round(run.metadata.fps, 3),
            "width": run.metadata.width,
            "height": run.metadata.height,
            "total_frames": run.metadata.total_frames,
            "file_size_bytes": run.metadata.file_size_bytes,
        },
        "sampling_config": {
            "strategy": run.config.strategy,
            "initial_interval_sec": run.config.initial_interval_sec,
            "min_interval_sec": run.config.min_interval_sec,
            "max_interval_sec": run.config.max_interval_sec,
            "verified_threshold": run.config.verified_threshold,
            "candidate_threshold": run.config.candidate_threshold,
            "uncertain_threshold": run.config.uncertain_threshold,
            "use_adaptive": run.config.use_adaptive,
            "use_scene_change": run.config.use_scene_change,
            "use_dense_recheck": run.config.use_dense_recheck,
            "use_tracking": run.config.use_tracking,
        },
        "processing_stats": {
            "total_video_frames": run.stats.total_video_frames,
            "frames_analysed": run.stats.frames_analysed,
            "frames_skipped": run.stats.frames_skipped,
            "face_detections": run.stats.face_detections,
            "candidate_matches": run.stats.candidate_matches,
            "verified_appearances": run.stats.verified_appearances,
            "processing_duration_sec": run.stats.processing_duration_sec,
            "avg_ms_per_frame": run.stats.avg_ms_per_frame,
            "peak_memory_mb": run.stats.peak_memory_mb,
        },
        "evaluation_metrics": (
            {
                "tp": metrics.tp,
                "fp": metrics.fp,
                "fn": metrics.fn,
                "precision": metrics.precision,
                "recall": metrics.recall,
                "f1_score": metrics.f1_score,
                "mean_timestamp_error_sec": metrics.mean_timestamp_error_sec,
                "frame_reduction_pct": metrics.frame_reduction_pct,
                "time_reduction_pct": metrics.time_reduction_pct,
            }
            if metrics
            else None
        ),
        "appearances": [
            {
                "appearance_id": a.appearance_id,
                "start_timestamp": round(a.start_timestamp, 3),
                "end_timestamp": round(a.end_timestamp, 3),
                "best_timestamp": round(a.best_timestamp, 3),
                "similarity_score": round(a.similarity_score, 4),
                "detection_quality": round(a.detection_quality, 4),
                "supporting_frames": a.supporting_frames,
                "verification_status": a.verification_status,
            }
            for a in run.appearances
        ],
        "decision_logs": [
            {
                "timestamp_sec": d.timestamp_sec,
                "state": d.state,
                "interval_chosen_sec": d.interval_chosen_sec,
                "scene_change_score": d.scene_change_score,
                "faces_detected": d.faces_detected,
                "best_similarity": d.best_similarity,
                "best_status": d.best_status,
                "processing_ms": d.processing_ms,
            }
            for d in run.decision_logs
        ],
    }
    return json.dumps(payload, indent=2)
