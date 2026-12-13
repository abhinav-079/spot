"""Video, Shorts, thumbnail, and Community Post scanning pipeline for face matches."""

from dataclasses import dataclass, field
from io import BytesIO
from pathlib import Path
from typing import Callable, List, Optional
import json
import tempfile

import cv2
import numpy as np
import requests
from PIL import Image, ImageDraw

from src.face_matcher import FaceMatch, FaceMatcher
from src.youtube_client import (
    DurationExceededError,
    RestrictedVideoError,
    VideoCandidate,
    download_video_any_format,
)


@dataclass
class TimestampAppearance:
    """A matched appearance at a specific timestamp in a video (or in a post image)."""

    timestamp_seconds: float
    similarity: float
    preview_image: Image.Image
    bbox: tuple[int, int, int, int]

    @property
    def formatted_time(self) -> str:
        total = int(self.timestamp_seconds)
        mins, secs = divmod(total, 60)
        hours, mins = divmod(mins, 60)
        if hours > 0:
            return f"{hours}:{mins:02d}:{secs:02d}"
        return f"{mins:02d}:{secs:02d}"


@dataclass
class VideoScanResult:
    """Scan outcome for a single YouTube video, Short, or Community Post."""

    candidate: VideoCandidate
    thumbnail_match: Optional[FaceMatch] = None
    appearances: List[TimestampAppearance] = field(default_factory=list)
    restriction_reason: Optional[str] = None
    skipped_reason: Optional[str] = None
    error: Optional[str] = None

    @property
    def matched(self) -> bool:
        return self.thumbnail_match is not None or len(self.appearances) > 0

    @property
    def best_similarity(self) -> float:
        scores = [app.similarity for app in self.appearances]
        if self.thumbnail_match is not None:
            scores.append(self.thumbnail_match.similarity)
        return max(scores) if scores else 0.0


def annotate_face(image: Image.Image, bbox: tuple[int, int, int, int], score: float) -> Image.Image:
    """Draw a bounding box and similarity score on a copy of the frame."""
    annotated = image.copy()
    draw = ImageDraw.Draw(annotated)
    x1, y1, x2, y2 = bbox
    draw.rectangle([x1, y1, x2, y2], outline="#00E676", width=3)
    draw.text((x1, max(0, y1 - 16)), f"{score:.0%}", fill="#00E676")
    return annotated


def check_thumbnail(
    matcher: FaceMatcher,
    reference_embeddings: np.ndarray,
    thumbnail_url: Optional[str],
    threshold: float,
) -> tuple[Optional[FaceMatch], Optional[Image.Image]]:
    """Download and scan a thumbnail or Community Post image."""
    if not thumbnail_url:
        return None, None
    try:
        resp = requests.get(thumbnail_url, timeout=10)
        resp.raise_for_status()
        img = Image.open(BytesIO(resp.content)).convert("RGB")
        matches = matcher.match_image(img, reference_embeddings, similarity_threshold=threshold)
        if not matches:
            return None, None
        best = matches[0]
        return best, annotate_face(img, best.bbox, best.similarity)
    except Exception:
        return None, None


def scan_video_file(
    video_path: Path,
    matcher: FaceMatcher,
    reference_embeddings: np.ndarray,
    sample_interval_sec: float = 2.0,
    threshold: float = 0.62,
    max_duration_sec: Optional[float] = None,
    dedup_window_sec: float = 4.0,
) -> List[TimestampAppearance]:
    """Sample frames from a local video file and return deduplicated face matches."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video file: {video_path}")

    try:
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        step_frames = max(1, int(round(fps * sample_interval_sec)))
        max_frame = (
            int(fps * max_duration_sec)
            if max_duration_sec and max_duration_sec > 0
            else total_frames or 10**9
        )

        appearances: List[TimestampAppearance] = []
        last_match_sec = -dedup_window_sec - 1.0
        frame_idx = 0

        while frame_idx <= max_frame:
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
            ok, frame_bgr = cap.read()
            if not ok:
                break

            timestamp_sec = frame_idx / fps
            frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            pil_frame = Image.fromarray(frame_rgb)

            matches = matcher.match_image(
                pil_frame,
                reference_embeddings,
                similarity_threshold=threshold,
            )
            if matches:
                best = matches[0]
                if timestamp_sec - last_match_sec >= dedup_window_sec:
                    annotated = annotate_face(pil_frame, best.bbox, best.similarity)
                    appearances.append(
                        TimestampAppearance(
                            timestamp_seconds=timestamp_sec,
                            similarity=best.similarity,
                            preview_image=annotated,
                            bbox=best.bbox,
                        )
                    )
                    last_match_sec = timestamp_sec

            frame_idx += step_frames

        return appearances
    finally:
        cap.release()


def scan_candidates(
    candidates: List[VideoCandidate],
    matcher: FaceMatcher,
    reference_embeddings: np.ndarray,
    sample_interval_sec: float = 2.0,
    threshold: float = 0.62,
    max_video_seconds: Optional[int] = None,
    scan_video_frames: bool = True,
    progress_callback: Optional[Callable[[int, int, str], None]] = None,
) -> List[VideoScanResult]:
    """Scan YouTube videos, Shorts, thumbnails, and Community Posts for face matches."""
    results: List[VideoScanResult] = []
    total = len(candidates)

    with tempfile.TemporaryDirectory(prefix="social_face_finder_") as tmp_dir:
        tmp_path = Path(tmp_dir)
        for idx, candidate in enumerate(candidates):
            if progress_callback:
                progress_callback(idx, total, f"Checking: {candidate.title}")

            # Skip early if duration is already known to exceed the user's limit.
            if (
                max_video_seconds is not None
                and candidate.duration_seconds is not None
                and candidate.duration_seconds > max_video_seconds
            ):
                results.append(
                    VideoScanResult(
                        candidate=candidate,
                        skipped_reason=(
                            f"Skipped ({candidate.duration_seconds // 60}m > "
                            f"{max_video_seconds // 60}m limit)"
                        ),
                    )
                )
                continue

            thumb_match, thumb_preview = check_thumbnail(
                matcher,
                reference_embeddings,
                candidate.thumbnail_url,
                threshold=threshold,
            )

            appearances: List[TimestampAppearance] = []
            restriction_reason: Optional[str] = None
            skipped_reason: Optional[str] = None
            error_msg: Optional[str] = None

            if candidate.content_type == "post_image":
                if thumb_match is not None and thumb_preview is not None:
                    appearances.append(
                        TimestampAppearance(
                            timestamp_seconds=0.0,
                            similarity=thumb_match.similarity,
                            preview_image=thumb_preview,
                            bbox=thumb_match.bbox,
                        )
                    )
            elif scan_video_frames:
                downloaded_file: Optional[Path] = None
                try:
                    downloaded_file = download_video_any_format(
                        candidate.url,
                        tmp_path,
                        candidate.video_id,
                        max_duration_seconds=max_video_seconds,
                    )
                    # Sample short-form clips (Reels/Shorts/TikToks) more densely to catch quick cuts.
                    is_short_clip = candidate.content_type == "short" or (
                        candidate.duration_seconds is not None and candidate.duration_seconds <= 60
                    )
                    effective_interval = min(sample_interval_sec, 0.5) if is_short_clip else sample_interval_sec
                    appearances = scan_video_file(
                        downloaded_file,
                        matcher=matcher,
                        reference_embeddings=reference_embeddings,
                        sample_interval_sec=effective_interval,
                        threshold=threshold,
                        max_duration_sec=float(max_video_seconds) if max_video_seconds else None,
                    )
                except DurationExceededError as exc:
                    skipped_reason = str(exc)
                except RestrictedVideoError as exc:
                    restriction_reason = exc.category
                except Exception as exc:
                    error_msg = str(exc)
                finally:
                    if downloaded_file and downloaded_file.exists():
                        downloaded_file.unlink(missing_ok=True)

            results.append(
                VideoScanResult(
                    candidate=candidate,
                    thumbnail_match=thumb_match,
                    appearances=appearances,
                    restriction_reason=restriction_reason,
                    skipped_reason=skipped_reason,
                    error=error_msg,
                )
            )

    if progress_callback:
        progress_callback(total, total, "Scan complete")

    results.sort(key=lambda item: (item.matched, item.best_similarity), reverse=True)
    return results


def export_results_json(results: List[VideoScanResult]) -> str:
    """Serialize scan results into a structured JSON report."""
    payload = []
    for res in results:
        cand = res.candidate
        sep = "&" if "?" in cand.url else "?"
        payload.append(
            {
                "video_id": cand.video_id,
                "platform": cand.platform,
                "content_type": cand.content_type,
                "title": cand.title,
                "channel": cand.channel,
                "url": cand.url,
                "duration_seconds": cand.duration_seconds,
                "matched": res.matched,
                "best_similarity": round(res.best_similarity, 4),
                "thumbnail_match": (
                    round(res.thumbnail_match.similarity, 4)
                    if res.thumbnail_match
                    else None
                ),
                "restriction_reason": res.restriction_reason,
                "skipped_reason": res.skipped_reason,
                "error": res.error,
                "appearances": [
                    {
                        "timestamp_seconds": round(app.timestamp_seconds, 2),
                        "formatted_time": app.formatted_time,
                        "timestamp_url": (
                            cand.url
                            if cand.content_type == "post_image"
                            else f"{cand.url}{sep}t={int(app.timestamp_seconds)}s"
                        ),
                        "similarity": round(app.similarity, 4),
                        "bbox": list(app.bbox),
                    }
                    for app in res.appearances
                ],
            }
        )
    return json.dumps(payload, indent=2)
