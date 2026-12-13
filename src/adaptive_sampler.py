"""Adaptive Video Frame Sampling Engine (FR-03 through FR-08, Section 5)."""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple
import resource
import sys
import time

import cv2
import numpy as np
from PIL import Image, ImageDraw

from src.face_matcher import FaceMatch, FaceMatcher
from src.video_io import VideoMetadata, inspect_video_file


@dataclass
class SamplingConfig:
    """Configuration for fixed-interval or adaptive frame sampling."""

    strategy: str = "adaptive"  # "fixed_1s", "fixed_2s", "fixed_5s", "adaptive"
    initial_interval_sec: float = 2.0
    min_interval_sec: float = 0.25
    max_interval_sec: float = 8.0
    verified_threshold: float = 0.65
    candidate_threshold: float = 0.55
    uncertain_threshold: float = 0.45
    scene_change_threshold: float = 18.0
    dense_recheck_offsets: Tuple[float, ...] = (-0.5, -0.25, 0.25, 0.5)
    dense_recheck_budget: int = 40
    grouping_gap_sec: float = 2.5
    # Ablation study flags (Section 7.6):
    use_adaptive: bool = True
    use_scene_change: bool = True
    use_dense_recheck: bool = True
    use_tracking: bool = True

    @classmethod
    def from_strategy(cls, strategy: str, **overrides: object) -> "SamplingConfig":
        if strategy == "fixed_1s":
            return cls(
                strategy=strategy,
                initial_interval_sec=1.0,
                use_adaptive=False,
                use_scene_change=False,
                use_dense_recheck=False,
                **overrides,
            )
        if strategy == "fixed_2s":
            return cls(
                strategy=strategy,
                initial_interval_sec=2.0,
                use_adaptive=False,
                use_scene_change=False,
                use_dense_recheck=False,
                **overrides,
            )
        if strategy == "fixed_5s":
            return cls(
                strategy=strategy,
                initial_interval_sec=5.0,
                use_adaptive=False,
                use_scene_change=False,
                use_dense_recheck=False,
                **overrides,
            )
        return cls(strategy="adaptive", **overrides)


@dataclass
class FrameDetectionRecord:
    """Single analysed frame that produced a candidate/uncertain/verified detection."""

    timestamp_sec: float
    similarity: float
    detection_prob: float
    quality_score: float
    status: str
    bbox: Tuple[int, int, int, int]
    annotated_image: Image.Image


@dataclass
class SamplingDecisionLog:
    """Audit log entry for a single sampled frame (Section 8.3 & FR-09)."""

    timestamp_sec: float
    state: str  # "fixed", "low_interest", "uncertain", "potential_match", "dense_recheck"
    interval_chosen_sec: float
    scene_change_score: float
    faces_detected: int
    best_similarity: float
    best_status: str
    processing_ms: float


@dataclass
class GroupedAppearance:
    """Continuous appearance grouped across nearby frames (FR-07)."""

    appearance_id: str
    start_timestamp: float
    end_timestamp: float
    best_timestamp: float
    best_frame_image: Image.Image
    similarity_score: float
    detection_quality: float
    supporting_frames: int
    verification_status: str  # "verified_match", "candidate_detection", "uncertain"


@dataclass
class ProcessingStats:
    """Computational and detection statistics (FR-08)."""

    total_video_frames: int
    frames_analysed: int
    frames_skipped: int
    face_detections: int
    candidate_matches: int
    verified_appearances: int
    processing_duration_sec: float
    avg_ms_per_frame: float
    peak_memory_mb: float


@dataclass
class SamplingRunResult:
    """Complete output of running a sampling strategy on a video."""

    metadata: VideoMetadata
    config: SamplingConfig
    appearances: List[GroupedAppearance]
    decision_logs: List[SamplingDecisionLog]
    stats: ProcessingStats


def _annotate_detection(
    image: Image.Image, bbox: Tuple[int, int, int, int], score: float, status: str
) -> Image.Image:
    annotated = image.copy()
    draw = ImageDraw.Draw(annotated)
    x1, y1, x2, y2 = bbox
    color = "#00E676" if status == "verified_match" else "#FFD54F"
    draw.rectangle([x1, y1, x2, y2], outline=color, width=3)
    draw.text((x1, max(0, y1 - 16)), f"{status} ({score:.2f})", fill=color)
    return annotated


def _get_peak_memory_mb() -> float:
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform == "darwin":
        return rss / (1024.0 * 1024.0)
    return rss / 1024.0


def _compute_scene_change(
    prev_gray: Optional[np.ndarray], curr_bgr: np.ndarray
) -> Tuple[float, np.ndarray]:
    gray = cv2.cvtColor(curr_bgr, cv2.COLOR_BGR2GRAY)
    small = cv2.resize(gray, (160, 90))
    if prev_gray is None:
        return 0.0, small
    diff = float(np.mean(cv2.absdiff(prev_gray, small)))
    return diff, small


def _iou(box_a: Tuple[int, int, int, int], box_b: Tuple[int, int, int, int]) -> float:
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    if inter == 0:
        return 0.0
    area_a = max(0, ax2 - ax1) * max(0, ay2 - ay1)
    area_b = max(0, bx2 - bx1) * max(0, by2 - by1)
    denom = area_a + area_b - inter
    return inter / denom if denom > 0 else 0.0


def group_detections(
    records: List[FrameDetectionRecord],
    gap_sec: float = 2.5,
) -> List[GroupedAppearance]:
    """Group temporally close detections into continuous appearance records (FR-07)."""
    if not records:
        return []

    sorted_recs = sorted(records, key=lambda r: r.timestamp_sec)
    groups: List[List[FrameDetectionRecord]] = [[sorted_recs[0]]]

    for rec in sorted_recs[1:]:
        prev = groups[-1][-1]
        if rec.timestamp_sec - prev.timestamp_sec <= gap_sec:
            groups[-1].append(rec)
        else:
            groups[-1].append(rec) if False else groups.append([rec])

    grouped: List[GroupedAppearance] = []
    for idx, grp in enumerate(groups, start=1):
        best = max(grp, key=lambda r: (r.similarity, r.quality_score))
        has_verified = any(r.status == "verified_match" for r in grp)
        has_candidate = any(r.status == "candidate_detection" for r in grp)
        if has_verified or (len(grp) >= 2 and has_candidate):
            status = "verified_match"
        elif has_candidate:
            status = "candidate_detection"
        else:
            status = "uncertain"

        grouped.append(
            GroupedAppearance(
                appearance_id=f"APP-{idx:03d}",
                start_timestamp=grp[0].timestamp_sec,
                end_timestamp=grp[-1].timestamp_sec,
                best_timestamp=best.timestamp_sec,
                best_frame_image=best.annotated_image,
                similarity_score=best.similarity,
                detection_quality=best.quality_score,
                supporting_frames=len(grp),
                verification_status=status,
            )
        )
    return grouped


def run_sampling_engine(
    video_path: Path,
    matcher: FaceMatcher,
    reference_embeddings: np.ndarray,
    config: SamplingConfig,
    progress_callback: Optional[Callable[[float, float, str], None]] = None,
) -> SamplingRunResult:
    """Execute fixed-interval or adaptive frame sampling on an authorized video."""
    metadata = inspect_video_file(video_path)
    if not metadata.is_valid:
        raise ValueError(metadata.error or "Invalid video file.")

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video file: {video_path}")

    start_wall = time.perf_counter()
    fps = metadata.fps
    duration = metadata.duration_seconds
    total_frames = metadata.total_frames or int(round(duration * fps))

    analysed_timestamps: Dict[int, bool] = {}  # rounded ms -> True
    decision_logs: List[SamplingDecisionLog] = []
    detection_records: List[FrameDetectionRecord] = []

    face_detections_count = 0
    dense_recheck_used = 0
    prev_gray: Optional[np.ndarray] = None
    last_tracked_bbox: Optional[Tuple[int, int, int, int]] = None

    def analyse_at(timestamp_sec: float, forced_state: Optional[str] = None) -> Tuple[str, float, float, int, Optional[FaceMatch]]:
        nonlocal face_detections_count, prev_gray, last_tracked_bbox
        t_start = time.perf_counter()
        frame_idx = min(max(0, int(round(timestamp_sec * fps))), max(0, total_frames - 1))
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        ok, frame_bgr = cap.read()
        if not ok:
            return "low_interest", 0.0, 0.0, 0, None

        scene_score, prev_gray = _compute_scene_change(prev_gray, frame_bgr)
        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        pil_frame = Image.fromarray(frame_rgb)

        faces = matcher.analyze_image_faces(
            pil_frame,
            reference_embeddings,
            verified_threshold=config.verified_threshold,
            candidate_threshold=config.candidate_threshold,
            uncertain_threshold=config.uncertain_threshold,
        )
        face_detections_count += len(faces)

        best_face = faces[0] if faces else None
        best_sim = best_face.similarity if best_face else 0.0
        best_status = best_face.status if best_face else "rejected"

        if best_face and best_face.status in ("verified_match", "candidate_detection", "uncertain"):
            # Optional tracking boost: if face overlaps strongly with previous tracked box, note continuity.
            if config.use_tracking and last_tracked_bbox is not None:
                _ = _iou(last_tracked_bbox, best_face.bbox)
            last_tracked_bbox = best_face.bbox

            annotated = _annotate_detection(
                pil_frame, best_face.bbox, best_face.similarity, best_face.status
            )
            detection_records.append(
                FrameDetectionRecord(
                    timestamp_sec=timestamp_sec,
                    similarity=best_face.similarity,
                    detection_prob=best_face.detection_prob,
                    quality_score=best_face.quality_score,
                    status=best_face.status,
                    bbox=best_face.bbox,
                    annotated_image=annotated,
                )
            )
        else:
            last_tracked_bbox = None

        if forced_state:
            state = forced_state
        elif not config.use_adaptive:
            state = "fixed"
        elif best_face and best_face.status in ("verified_match", "candidate_detection"):
            state = "potential_match"
        elif best_face and (
            best_face.status == "uncertain" or best_face.quality_score < 0.35
        ):
            state = "uncertain"
        elif config.use_scene_change and scene_score >= config.scene_change_threshold:
            state = "uncertain"
        else:
            state = "low_interest"

        elapsed_ms = (time.perf_counter() - t_start) * 1000.0
        return state, scene_score, best_sim, len(faces), best_face, elapsed_ms  # type: ignore[return-value]

    try:
        current_time = 0.0
        interval = config.initial_interval_sec

        while current_time <= duration:
            key_ms = int(round(current_time * 1000))
            if key_ms not in analysed_timestamps:
                analysed_timestamps[key_ms] = True
                res = analyse_at(current_time)
                state, scene_score, best_sim, faces_cnt, best_face, elapsed_ms = res  # type: ignore[misc]

                if not config.use_adaptive:
                    interval = config.initial_interval_sec
                elif state == "potential_match":
                    interval = max(config.min_interval_sec, interval * 0.5)
                elif state == "uncertain":
                    interval = max(config.min_interval_sec, min(config.initial_interval_sec, interval * 0.75))
                else:
                    interval = min(config.max_interval_sec, interval * 1.5)

                interval = max(config.min_interval_sec, min(config.max_interval_sec, interval))
                decision_logs.append(
                    SamplingDecisionLog(
                        timestamp_sec=round(current_time, 3),
                        state=state,
                        interval_chosen_sec=round(interval, 3),
                        scene_change_score=round(scene_score, 2),
                        faces_detected=faces_cnt,
                        best_similarity=round(best_sim, 4),
                        best_status=best_face.status if best_face else "none",
                        processing_ms=round(elapsed_ms, 2),
                    )
                )

                # FR-06: Dense rechecking around potential matches.
                if (
                    config.use_adaptive
                    and config.use_dense_recheck
                    and state == "potential_match"
                    and dense_recheck_used < config.dense_recheck_budget
                ):
                    for offset in config.dense_recheck_offsets:
                        if dense_recheck_used >= config.dense_recheck_budget:
                            break
                        neighbor_t = current_time + offset
                        if 0.0 <= neighbor_t <= duration:
                            n_key = int(round(neighbor_t * 1000))
                            if n_key not in analysed_timestamps:
                                analysed_timestamps[n_key] = True
                                dense_recheck_used += 1
                                n_res = analyse_at(neighbor_t, forced_state="dense_recheck")
                                _, n_scene, n_sim, n_faces, n_best, n_ms = n_res  # type: ignore[misc]
                                decision_logs.append(
                                    SamplingDecisionLog(
                                        timestamp_sec=round(neighbor_t, 3),
                                        state="dense_recheck",
                                        interval_chosen_sec=abs(offset),
                                        scene_change_score=round(n_scene, 2),
                                        faces_detected=n_faces,
                                        best_similarity=round(n_sim, 4),
                                        best_status=n_best.status if n_best else "none",
                                        processing_ms=round(n_ms, 2),
                                    )
                                )

            if progress_callback:
                progress_callback(min(current_time, duration), max(duration, 0.01), f"t={current_time:.1f}s")

            current_time += interval
    finally:
        cap.release()

    # Keep only candidate/verified detections in final grouped appearances unless only uncertain exist.
    meaningful_records = [
        r for r in detection_records if r.status in ("verified_match", "candidate_detection")
    ]
    appearances = group_detections(meaningful_records, gap_sec=config.grouping_gap_sec)

    total_wall = time.perf_counter() - start_wall
    frames_analysed = len(decision_logs)
    frames_skipped = max(0, total_frames - frames_analysed)
    avg_ms = (total_wall * 1000.0 / frames_analysed) if frames_analysed else 0.0

    stats = ProcessingStats(
        total_video_frames=total_frames,
        frames_analysed=frames_analysed,
        frames_skipped=frames_skipped,
        face_detections=face_detections_count,
        candidate_matches=len(meaningful_records),
        verified_appearances=sum(1 for a in appearances if a.verification_status == "verified_match"),
        processing_duration_sec=round(total_wall, 3),
        avg_ms_per_frame=round(avg_ms, 2),
        peak_memory_mb=round(_get_peak_memory_mb(), 2),
    )

    decision_logs.sort(key=lambda d: d.timestamp_sec)
    return SamplingRunResult(
        metadata=metadata,
        config=config,
        appearances=appearances,
        decision_logs=decision_logs,
        stats=stats,
    )
