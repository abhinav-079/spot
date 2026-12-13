"""End-to-end tests for Adaptive Video Frame Sampling, Grouping, and Evaluation."""

import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from src.adaptive_sampler import (
    FrameDetectionRecord,
    SamplingConfig,
    group_detections,
    run_sampling_engine,
)
from src.evaluation import (
    GroundTruthInterval,
    evaluate_run,
    export_appearances_csv,
    export_decision_logs_csv,
    export_experiment_json,
    parse_ground_truth_json,
    run_benchmark_suite,
)
from src.face_matcher import FaceMatcher, classify_similarity_status
from src.video_io import inspect_video_file


def _create_synthetic_video(path: Path, duration_sec: float = 6.0, fps: float = 10.0) -> Path:
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(path), fourcc, fps, (320, 240))
    total_frames = int(duration_sec * fps)
    for i in range(total_frames):
        # Change brightness at t=3s to trigger a scene-change signal.
        val = 30 if i < total_frames // 2 else 210
        frame = np.full((240, 320, 3), val, dtype=np.uint8)
        writer.write(frame)
    writer.release()
    return path


def test_inspect_video_file_valid_and_invalid(tmp_path: Path) -> None:
    missing = inspect_video_file(tmp_path / "missing.mp4")
    assert missing.is_valid is False

    corrupt = tmp_path / "corrupt.mp4"
    corrupt.write_bytes(b"not a video")
    corrupt_meta = inspect_video_file(corrupt)
    assert corrupt_meta.is_valid is False

    valid_vid = _create_synthetic_video(tmp_path / "sample.mp4", duration_sec=4.0, fps=10.0)
    meta = inspect_video_file(valid_vid)
    assert meta.is_valid is True
    assert meta.width == 320
    assert meta.height == 240
    assert meta.total_frames == 40
    assert 3.5 <= meta.duration_seconds <= 4.5


def test_classify_similarity_status() -> None:
    assert classify_similarity_status(0.70) == "verified_match"
    assert classify_similarity_status(0.58) == "candidate_detection"
    assert classify_similarity_status(0.48) == "uncertain"
    assert classify_similarity_status(0.30) == "rejected"


def test_group_detections_merges_continuous_appearances() -> None:
    dummy_img = Image.new("RGB", (64, 64))
    records = [
        FrameDetectionRecord(1.0, 0.60, 0.99, 0.9, "candidate_detection", (0, 0, 10, 10), dummy_img),
        FrameDetectionRecord(2.0, 0.68, 0.99, 0.9, "verified_match", (0, 0, 10, 10), dummy_img),
        FrameDetectionRecord(8.0, 0.57, 0.95, 0.8, "candidate_detection", (0, 0, 10, 10), dummy_img),
    ]
    grouped = group_detections(records, gap_sec=2.5)
    assert len(grouped) == 2
    assert grouped[0].appearance_id == "APP-001"
    assert grouped[0].start_timestamp == 1.0
    assert grouped[0].end_timestamp == 2.0
    assert grouped[0].best_timestamp == 2.0
    assert grouped[0].supporting_frames == 2
    assert grouped[0].verification_status == "verified_match"
    assert grouped[1].appearance_id == "APP-002"
    assert grouped[1].supporting_frames == 1


def test_adaptive_sampling_and_benchmark_suite(tmp_path: Path) -> None:
    vid_path = _create_synthetic_video(tmp_path / "bench.mp4", duration_sec=6.0, fps=10.0)
    matcher = FaceMatcher(device="cpu")
    dummy_ref = np.ones((1, 512), dtype=np.float32)
    dummy_ref /= np.linalg.norm(dummy_ref)

    cfg = SamplingConfig.from_strategy(
        "adaptive",
        initial_interval_sec=1.5,
        min_interval_sec=0.5,
        max_interval_sec=4.0,
    )
    run_res = run_sampling_engine(vid_path, matcher, dummy_ref, cfg)
    assert run_res.stats.frames_analysed > 0
    assert run_res.stats.total_video_frames == 60
    for log in run_res.decision_logs:
        assert cfg.min_interval_sec <= log.interval_chosen_sec <= cfg.max_interval_sec

    gt = parse_ground_truth_json('[{"start_timestamp": 1.0, "end_timestamp": 3.0}]')
    assert len(gt) == 1
    suite = run_benchmark_suite(
        vid_path,
        matcher,
        dummy_ref,
        adaptive_config=cfg,
        ground_truth=gt,
        include_ablation=True,
    )
    assert "B1: Fixed 1s" in suite
    assert "P1: Proposed Adaptive" in suite
    assert "A4: +Dense Recheck" in suite

    p1_run, p1_metrics = suite["P1: Proposed Adaptive"]
    assert p1_metrics.frame_reduction_pct is not None
    assert "appearance_id" in export_appearances_csv(p1_run)
    assert "timestamp_sec" in export_decision_logs_csv(p1_run)
    rep = json.loads(export_experiment_json(p1_run, metrics=p1_metrics))
    assert "reproducibility" in rep
    assert "processing_stats" in rep
