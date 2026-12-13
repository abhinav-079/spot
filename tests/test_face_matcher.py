"""Unit tests for face matching, YouTube URL/duration/restriction parsing, and reporting."""

import json

import numpy as np
from PIL import Image

from src.face_matcher import FaceMatcher
from src.scanner import VideoScanResult, export_results_json
from src.youtube_client import (
    VideoCandidate,
    _passes_duration,
    classify_restriction_error,
    extract_video_id,
    parse_iso8601_duration,
)


def test_extract_video_id_formats() -> None:
    assert extract_video_id("dQw4w9WgXcQ") == "dQw4w9WgXcQ"
    assert extract_video_id("https://www.youtube.com/watch?v=dQw4w9WgXcQ") == "dQw4w9WgXcQ"
    assert extract_video_id("https://youtu.be/dQw4w9WgXcQ?t=42") == "dQw4w9WgXcQ"
    assert extract_video_id("https://www.youtube.com/shorts/dQw4w9WgXcQ") == "dQw4w9WgXcQ"
    assert extract_video_id("https://www.youtube.com/live/dQw4w9WgXcQ") == "dQw4w9WgXcQ"
    assert extract_video_id("not-a-valid-id") is None


def test_parse_iso8601_duration_and_filter() -> None:
    assert parse_iso8601_duration("PT40M") == 2400
    assert parse_iso8601_duration("PT1H2M3S") == 3723
    assert parse_iso8601_duration("PT45S") == 45
    assert parse_iso8601_duration("invalid") is None

    short_vid = VideoCandidate("id1", "Short", "https://youtu.be/id1", "ch", 2400, None)
    long_vid = VideoCandidate("id2", "Long", "https://youtu.be/id2", "ch", 2401, None)
    unknown_vid = VideoCandidate("id3", "Unknown", "https://youtu.be/id3", "ch", None, None)

    assert _passes_duration(short_vid, 2400) is True
    assert _passes_duration(long_vid, 2400) is False
    assert _passes_duration(unknown_vid, 2400) is True


def test_classify_restriction_error() -> None:
    assert classify_restriction_error("ERROR: Private video. Sign in if you've been granted access") == "Private video"
    assert classify_restriction_error("Join this channel to get access to members-only content") == "Members-only video"
    assert classify_restriction_error("Sign in to confirm your age. This video may be inappropriate for some users.") == "Age-restricted (18+)"
    assert classify_restriction_error("Requested format is not available") is None


def test_l2_normalize_unit_length() -> None:
    vecs = np.array([[3.0, 4.0], [0.0, 0.0]], dtype=np.float32)
    normed = FaceMatcher._l2_normalize(vecs)
    assert np.isclose(np.linalg.norm(normed[0]), 1.0, atol=1e-5)
    assert np.allclose(normed[1], [0.0, 0.0])


def test_blank_image_returns_no_embeddings_or_matches() -> None:
    matcher = FaceMatcher(device="cpu")
    blank = Image.new("RGB", (256, 256), color=(240, 240, 240))
    embs, count = matcher.build_reference_embeddings([blank])
    assert count == 0
    assert embs.shape == (0, 512)

    dummy_ref = np.ones((1, 512), dtype=np.float32)
    dummy_ref /= np.linalg.norm(dummy_ref)
    assert matcher.match_image(blank, dummy_ref) == []


def test_export_results_json_structure() -> None:
    cand = VideoCandidate(
        video_id="dQw4w9WgXcQ",
        title="Sample Video",
        url="https://www.youtube.com/watch?v=dQw4w9WgXcQ",
        channel="Sample Channel",
        duration_seconds=120,
        thumbnail_url=None,
        content_type="short",
    )
    res = VideoScanResult(candidate=cand, restriction_reason="Private video")
    parsed = json.loads(export_results_json([res]))
    assert len(parsed) == 1
    assert parsed[0]["video_id"] == "dQw4w9WgXcQ"
    assert parsed[0]["content_type"] == "short"
    assert parsed[0]["restriction_reason"] == "Private video"
    assert parsed[0]["matched"] is False
