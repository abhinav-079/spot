"""Face detection, quality assessment, embedding extraction, and similarity matching."""

from dataclasses import dataclass
from typing import Iterable, List, Optional, Tuple

import cv2
import numpy as np
import torch
from facenet_pytorch import InceptionResnetV1, MTCNN
from PIL import Image


@dataclass(frozen=True)
class FaceMatch:
    """Represents a detected face and its similarity to enrolled references."""

    similarity: float
    bbox: Tuple[int, int, int, int]
    detection_prob: float
    quality_score: float = 1.0
    status: str = "candidate_detection"


@dataclass(frozen=True)
class ReferencePhotoReport:
    """Validation outcome for a single uploaded reference photograph (FR-02)."""

    index: int
    accepted: bool
    reason: str
    detection_prob: float = 0.0
    face_area: int = 0
    sharpness: float = 0.0


def compute_sharpness(image_rgb: np.ndarray) -> float:
    """Compute normalized Laplacian variance as a blur/sharpness indicator."""
    gray = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY)
    lap_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    return lap_var


def classify_similarity_status(
    similarity: float,
    verified_threshold: float = 0.65,
    candidate_threshold: float = 0.55,
    uncertain_threshold: float = 0.45,
) -> str:
    """Map raw cosine similarity to verification status (FR-05)."""
    if similarity >= verified_threshold:
        return "verified_match"
    if similarity >= candidate_threshold:
        return "candidate_detection"
    if similarity >= uncertain_threshold:
        return "uncertain"
    return "rejected"


class FaceMatcher:
    """Extracts face embeddings and matches faces against reference photos."""

    def __init__(self, device: Optional[str] = None, min_face_size: int = 24) -> None:
        self.device = torch.device(device or "cpu")
        self.mtcnn = MTCNN(
            keep_all=True,
            min_face_size=min_face_size,
            thresholds=[0.55, 0.65, 0.65],
            device=self.device,
        )
        self.resnet = InceptionResnetV1(pretrained="vggface2").eval().to(self.device)

    @staticmethod
    def _l2_normalize(vectors: np.ndarray) -> np.ndarray:
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        norms = np.clip(norms, a_min=1e-12, a_max=None)
        return vectors / norms

    def _embed_tensors(self, face_tensors: torch.Tensor) -> np.ndarray:
        tensors = face_tensors.to(self.device)
        flipped = torch.flip(tensors, dims=[3])
        with torch.no_grad():
            emb_orig = self.resnet(tensors).cpu().numpy()
            emb_flip = self.resnet(flipped).cpu().numpy()
        combined = self._l2_normalize(emb_orig) + self._l2_normalize(emb_flip)
        return self._l2_normalize(combined)

    def build_reference_embeddings_with_report(
        self,
        images: Iterable[Image.Image],
        min_detection_prob: float = 0.85,
        min_face_area: int = 900,
        min_sharpness: float = 20.0,
    ) -> Tuple[np.ndarray, int, List[ReferencePhotoReport]]:
        """Validate reference photos (FR-02) and extract normalized embeddings."""
        embeddings: List[np.ndarray] = []
        reports: List[ReferencePhotoReport] = []
        valid_count = 0

        for idx, image in enumerate(images):
            rgb_image = image.convert("RGB")
            boxes, probs = self.mtcnn.detect(rgb_image)
            if boxes is None or probs is None or len(boxes) == 0:
                reports.append(
                    ReferencePhotoReport(
                        index=idx,
                        accepted=False,
                        reason="No face detected.",
                    )
                )
                continue

            best_idx = max(
                range(len(boxes)),
                key=lambda i: (
                    (boxes[i][2] - boxes[i][0])
                    * (boxes[i][3] - boxes[i][1])
                    * (probs[i] or 0.0)
                ),
            )
            prob = float(probs[best_idx] or 0.0)
            x1, y1, x2, y2 = [int(round(v)) for v in boxes[best_idx]]
            area = max(0, x2 - x1) * max(0, y2 - y1)

            if prob < min_detection_prob:
                reports.append(
                    ReferencePhotoReport(
                        index=idx,
                        accepted=False,
                        reason=f"Low face detection confidence ({prob:.2f}).",
                        detection_prob=prob,
                        face_area=area,
                    )
                )
                continue

            if area < min_face_area:
                reports.append(
                    ReferencePhotoReport(
                        index=idx,
                        accepted=False,
                        reason=f"Face too small ({area} px² < {min_face_area} px²).",
                        detection_prob=prob,
                        face_area=area,
                    )
                )
                continue

            crop = np.array(rgb_image.crop((max(0, x1), max(0, y1), x2, y2)))
            sharpness = compute_sharpness(crop) if crop.size > 0 else 0.0
            if sharpness < min_sharpness:
                reports.append(
                    ReferencePhotoReport(
                        index=idx,
                        accepted=False,
                        reason=f"Image too blurry (sharpness {sharpness:.1f} < {min_sharpness:.1f}).",
                        detection_prob=prob,
                        face_area=area,
                        sharpness=sharpness,
                    )
                )
                continue

            best_box = np.array([boxes[best_idx]])
            face_tensor = self.mtcnn.extract(rgb_image, best_box, save_path=None)
            if face_tensor is None:
                reports.append(
                    ReferencePhotoReport(
                        index=idx,
                        accepted=False,
                        reason="Could not align face crop.",
                        detection_prob=prob,
                        face_area=area,
                        sharpness=sharpness,
                    )
                )
                continue

            if face_tensor.ndim == 3:
                face_tensor = face_tensor.unsqueeze(0)
            emb = self._embed_tensors(face_tensor)
            embeddings.append(emb[0])
            valid_count += 1
            reports.append(
                ReferencePhotoReport(
                    index=idx,
                    accepted=True,
                    reason="Accepted",
                    detection_prob=prob,
                    face_area=area,
                    sharpness=sharpness,
                )
            )

        if not embeddings:
            return np.empty((0, 512), dtype=np.float32), 0, reports

        return np.vstack(embeddings).astype(np.float32), valid_count, reports

    def build_reference_embeddings(
        self, images: Iterable[Image.Image]
    ) -> Tuple[np.ndarray, int]:
        """Backward-compatible wrapper returning (embeddings, valid_count)."""
        embs, valid_count, _ = self.build_reference_embeddings_with_report(images)
        return embs, valid_count

    def analyze_image_faces(
        self,
        image: Image.Image,
        reference_embeddings: np.ndarray,
        verified_threshold: float = 0.65,
        candidate_threshold: float = 0.55,
        uncertain_threshold: float = 0.45,
        min_detection_prob: float = 0.85,
    ) -> List[FaceMatch]:
        """Detect all faces in an image and score them against reference embeddings."""
        if reference_embeddings.size == 0:
            return []

        rgb_image = image.convert("RGB")
        boxes, probs = self.mtcnn.detect(rgb_image)
        if boxes is None or probs is None or len(boxes) == 0:
            return []

        valid_indices = [
            idx
            for idx, prob in enumerate(probs)
            if prob is not None and prob >= min_detection_prob
        ]
        if not valid_indices:
            return []

        valid_boxes = np.array([boxes[idx] for idx in valid_indices])
        face_tensors = self.mtcnn.extract(rgb_image, valid_boxes, save_path=None)
        if face_tensors is None:
            return []

        if face_tensors.ndim == 3:
            face_tensors = face_tensors.unsqueeze(0)

        candidate_embeddings = self._embed_tensors(face_tensors)
        similarities = candidate_embeddings @ reference_embeddings.T

        if len(reference_embeddings) > 1:
            centroid = self._l2_normalize(
                np.mean(reference_embeddings, axis=0, keepdims=True)
            )
            centroid_sims = (candidate_embeddings @ centroid.T).ravel()
        else:
            centroid_sims = None

        matches: List[FaceMatch] = []
        for pos, orig_idx in enumerate(valid_indices):
            max_sim = float(np.max(similarities[pos]))
            score = (
                0.75 * max_sim + 0.25 * float(centroid_sims[pos])
                if centroid_sims is not None
                else max_sim
            )
            x1, y1, x2, y2 = [int(round(v)) for v in boxes[orig_idx]]
            crop = np.array(rgb_image.crop((max(0, x1), max(0, y1), x2, y2)))
            sharpness = compute_sharpness(crop) if crop.size > 0 else 0.0
            quality = min(1.0, (float(probs[orig_idx]) * min(1.0, sharpness / 100.0)))
            status = classify_similarity_status(
                score,
                verified_threshold=verified_threshold,
                candidate_threshold=candidate_threshold,
                uncertain_threshold=uncertain_threshold,
            )
            matches.append(
                FaceMatch(
                    similarity=score,
                    bbox=(x1, y1, x2, y2),
                    detection_prob=float(probs[orig_idx]),
                    quality_score=quality,
                    status=status,
                )
            )

        matches.sort(key=lambda item: item.similarity, reverse=True)
        return matches

    def match_image(
        self,
        image: Image.Image,
        reference_embeddings: np.ndarray,
        similarity_threshold: float = 0.56,
        min_detection_prob: float = 0.82,
    ) -> List[FaceMatch]:
        """Return only faces meeting or exceeding similarity_threshold."""
        all_faces = self.analyze_image_faces(
            image,
            reference_embeddings,
            verified_threshold=similarity_threshold,
            candidate_threshold=similarity_threshold,
            uncertain_threshold=similarity_threshold,
            min_detection_prob=min_detection_prob,
        )
        return [f for f in all_faces if f.similarity >= similarity_threshold]
