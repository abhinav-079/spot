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
from src.rate_limiter import (
    SerperQuotaExceededError,
    consume_serper_quota,
    get_serper_quota_status,
)
from src.social_platforms import (
    _is_scannable_social_post_url,
    detect_platform,
    scan_local_media_files,
    search_social_via_serper,
)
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


def test_detect_platform_and_archive_scan(tmp_path: Path) -> None:
    assert detect_platform("https://x.com/user/status/123") == "X (Twitter)"
    assert detect_platform("https://www.instagram.com/reel/abc/") == "Instagram"
    assert detect_platform("https://www.tiktok.com/@u/video/1") == "TikTok"
    assert detect_platform("https://www.reddit.com/r/pics/comments/1") == "Reddit"

    import io
    import zipfile

    zip_buf = io.BytesIO()
    img_buf = io.BytesIO()
    Image.new("RGB", (128, 128), color=(200, 200, 200)).save(img_buf, format="PNG")
    with zipfile.ZipFile(zip_buf, "w") as zf:
        zf.writestr("posts/photo1.png", img_buf.getvalue())
    zip_buf.seek(0)

    class _FakeUpload:
        name = "export.zip"

        def getbuffer(self) -> memoryview:
            return memoryview(zip_buf.getvalue())

    matcher = FaceMatcher(device="cpu")
    dummy_ref = np.ones((1, 512), dtype=np.float32)
    dummy_ref /= np.linalg.norm(dummy_ref)

    res = scan_local_media_files([_FakeUpload()], matcher, dummy_ref)
    assert len(res) == 1
    assert res[0].candidate.platform == "Archive / Local Media"
    assert res[0].matched is False


def test_search_social_via_serper_mocked(monkeypatch) -> None:
    calls = []

    class _FakeResp:
        ok = True
        status_code = 200

        def json(self) -> dict:
            return {"organic": [{"link": "https://x.com/user/status/123/photo.jpg"}]}

    def _fake_post(url, headers=None, json=None, timeout=None):
        calls.append({"url": url, "headers": headers, "json": json})
        return _FakeResp()

    monkeypatch.setattr("src.social_platforms.requests.post", _fake_post)
    monkeypatch.setattr("src.social_platforms.consume_serper_quota", lambda calls=1: calls)
    results = search_social_via_serper(
        "keynote",
        platforms=["Instagram", "X (Twitter)"],
        api_key="test-key",
        max_results=5,
    )
    assert any(c["url"] == "https://google.serper.dev/search" for c in calls)
    assert any(c["url"] == "https://google.serper.dev/images" for c in calls)
    assert all("site:" not in c["json"]["q"] for c in calls)
    assert any("keynote" in c["json"]["q"] for c in calls)
    assert len(results) == 1
    assert results[0].platform == "X (Twitter)"


def test_is_scannable_social_post_url() -> None:
    assert _is_scannable_social_post_url("https://www.instagram.com/reel/DSR5pM7kf78/") is True
    assert _is_scannable_social_post_url("https://www.instagram.com/p/DU2mv8BEp68/") is True
    assert _is_scannable_social_post_url("https://www.instagram.com/varanasi_soumya/") is False
    assert _is_scannable_social_post_url("https://x.com/user/status/1989727044578738219") is True
    assert _is_scannable_social_post_url("https://x.com/hashtag/VARANASI") is False
    assert _is_scannable_social_post_url("https://x.com/ssrajamouli/with_replies") is False


def test_serper_daily_quota_enforcement(tmp_path: Path, monkeypatch) -> None:
    import pytest

    quota_file = tmp_path / ".serper_quota.json"
    monkeypatch.setenv("SERPER_DAILY_LIMIT", "2")

    used, limit, exhausted = get_serper_quota_status(quota_file)
    assert (used, limit, exhausted) == (0, 2, False)

    assert consume_serper_quota(1, quota_file=quota_file) == 1
    assert consume_serper_quota(1, quota_file=quota_file) == 2

    _, _, exhausted_after = get_serper_quota_status(quota_file)
    assert exhausted_after is True

    with pytest.raises(SerperQuotaExceededError):
        consume_serper_quota(1, quota_file=quota_file)
