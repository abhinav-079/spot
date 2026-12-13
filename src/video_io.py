"""Authorized video file inspection and metadata extraction (FR-01)."""

from dataclasses import dataclass
from pathlib import Path
from typing import Optional
import hashlib

import cv2


@dataclass(frozen=True)
class VideoMetadata:
    """Metadata extracted from an authorized video file."""

    video_id: str
    file_path: Path
    duration_seconds: float
    fps: float
    width: int
    height: int
    total_frames: int
    file_size_bytes: int
    is_valid: bool
    error: Optional[str] = None


def inspect_video_file(video_path: Path, video_id: Optional[str] = None) -> VideoMetadata:
    """Validate an authorized video file (MP4/MOV/AVI) and extract metadata."""
    resolved = Path(video_path)
    if not resolved.exists() or not resolved.is_file():
        return VideoMetadata(
            video_id=video_id or resolved.stem,
            file_path=resolved,
            duration_seconds=0.0,
            fps=0.0,
            width=0,
            height=0,
            total_frames=0,
            file_size_bytes=0,
            is_valid=False,
            error="Video file does not exist.",
        )

    file_size = resolved.stat().st_size
    vid = video_id or hashlib.sha256(resolved.name.encode("utf-8")).hexdigest()[:12]

    cap = cv2.VideoCapture(str(resolved))
    if not cap.isOpened():
        cap.release()
        return VideoMetadata(
            video_id=vid,
            file_path=resolved,
            duration_seconds=0.0,
            fps=0.0,
            width=0,
            height=0,
            total_frames=0,
            file_size_bytes=file_size,
            is_valid=False,
            error="Could not open video stream (corrupted or unsupported codec).",
        )

    try:
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)

        ok, _ = cap.read()
        if not ok or width <= 0 or height <= 0:
            return VideoMetadata(
                video_id=vid,
                file_path=resolved,
                duration_seconds=0.0,
                fps=fps,
                width=width,
                height=height,
                total_frames=total_frames,
                file_size_bytes=file_size,
                is_valid=False,
                error="Video stream contains no readable frames.",
            )

        effective_fps = fps if fps > 0 else 25.0
        duration = (total_frames / effective_fps) if total_frames > 0 else 0.0

        return VideoMetadata(
            video_id=vid,
            file_path=resolved,
            duration_seconds=duration,
            fps=effective_fps,
            width=width,
            height=height,
            total_frames=total_frames,
            file_size_bytes=file_size,
            is_valid=True,
            error=None,
        )
    finally:
        cap.release()
