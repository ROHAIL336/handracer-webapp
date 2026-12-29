"""Face detection module built on OpenCV Haar Cascades.

Optimized for real-time webcam streams by running detection on a downscaled
grayscale image and mapping bounding boxes back to the original frame size.
"""

import os
from typing import Dict, List, Tuple

import cv2
import numpy as np

BoundingBox = Tuple[int, int, int, int]  # (x, y, width, height)

# Distinct BGR colors per visible expression for clear on-screen feedback
EXPRESSION_COLORS: Dict[str, Tuple[int, int, int]] = {
    "Happy": (72, 199, 116),      # Green
    "Sad": (235, 134, 52),        # Blue
    "Angry": (72, 72, 235),       # Red
    "Surprise": (45, 200, 250),   # Yellow/Gold
    "Fear": (210, 100, 210),      # Purple
    "Disgust": (80, 175, 130),    # Teal-green
    "Neutral": (200, 200, 200),   # Soft gray
    "Contempt": (90, 150, 230),   # Amber
}


class FaceDetector:
    """Detects one or more human faces in a BGR video frame."""

    def __init__(
        self,
        scale_factor: float = 1.15,
        min_neighbors: int = 5,
        min_face_size: Tuple[int, int] = (50, 50),
        detection_scale: float = 0.5,
    ) -> None:
        self.scale_factor = scale_factor
        self.min_neighbors = min_neighbors
        self.min_face_size = min_face_size
        self.detection_scale = detection_scale

        cascade_path = self._resolve_cascade_path()
        self._classifier = cv2.CascadeClassifier(cascade_path)
        if self._classifier.empty():
            raise RuntimeError(f"Failed to load Haar Cascade XML from: {cascade_path}")

    @staticmethod
    def _resolve_cascade_path() -> str:
        """Locate OpenCV's bundled frontal face Haar Cascade file."""
        candidates = [
            "haarcascade_frontalface_default.xml",
            "haarcascade_frontalface_alt2.xml",
        ]
        for filename in candidates:
            full_path = os.path.join(cv2.data.haarcascades, filename)
            if os.path.isfile(full_path):
                return full_path
        raise FileNotFoundError(
            "Could not find OpenCV Haar Cascade XML files in cv2.data.haarcascades."
        )

    def detect_faces(self, frame: np.ndarray) -> List[BoundingBox]:
        """Detect all visible faces in ``frame`` and return ``(x, y, w, h)`` boxes."""
        if frame is None or frame.size == 0:
            return []

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        if 0.2 <= self.detection_scale < 1.0:
            small_gray = cv2.resize(
                gray,
                (0, 0),
                fx=self.detection_scale,
                fy=self.detection_scale,
                interpolation=cv2.INTER_LINEAR,
            )
            inv_scale = 1.0 / self.detection_scale
        else:
            small_gray = gray
            inv_scale = 1.0

        # Equalize brightness so face detection works better in dim lighting
        small_gray = cv2.equalizeHist(small_gray)

        scaled_min_size = (
            max(20, int(self.min_face_size[0] * self.detection_scale)),
            max(20, int(self.min_face_size[1] * self.detection_scale)),
        )

        raw_faces = self._classifier.detectMultiScale(
            small_gray,
            scaleFactor=self.scale_factor,
            minNeighbors=self.min_neighbors,
            minSize=scaled_min_size,
            flags=cv2.CASCADE_SCALE_IMAGE,
        )

        if len(raw_faces) == 0:
            return []

        frame_h, frame_w = frame.shape[:2]
        boxes: List[BoundingBox] = []
        for x, y, w, h in raw_faces:
            orig_x = max(0, int(x * inv_scale))
            orig_y = max(0, int(y * inv_scale))
            orig_w = min(frame_w - orig_x, int(w * inv_scale))
            orig_h = min(frame_h - orig_y, int(h * inv_scale))
            if orig_w > 0 and orig_h > 0:
                boxes.append((orig_x, orig_y, orig_w, orig_h))

        # Sort left-to-right so Face #1, #2 ordering stays predictable
        boxes.sort(key=lambda b: b[0])
        return boxes

    @staticmethod
    def draw_face_annotations(
        frame: np.ndarray,
        annotations: List[Tuple[BoundingBox, str, float]],
    ) -> np.ndarray:
        """Draw bounding boxes and expression labels onto a copy of ``frame``."""
        output = frame.copy()
        frame_h, frame_w = output.shape[:2]

        for idx, (box, label, confidence) in enumerate(annotations, start=1):
            x, y, w, h = box
            color = EXPRESSION_COLORS.get(label, (255, 255, 255))

            cv2.rectangle(output, (x, y), (x + w, y + h), color, 2)

            text = f"#{idx} {label}: {confidence * 100:.1f}%"
            font = cv2.FONT_HERSHEY_SIMPLEX
            font_scale = 0.6
            thickness = 2
            (text_w, text_h), baseline = cv2.getTextSize(text, font, font_scale, thickness)

            # Place label above the box if space exists, otherwise inside/below
            label_y = y - 10 if y - text_h - 14 >= 0 else y + text_h + 14
            bg_top = max(0, label_y - text_h - 8)
            bg_bottom = min(frame_h, label_y + baseline + 4)
            bg_left = max(0, x)
            bg_right = min(frame_w, x + text_w + 12)

            cv2.rectangle(output, (bg_left, bg_top), (bg_right, bg_bottom), color, -1)
            cv2.putText(
                output,
                text,
                (bg_left + 6, label_y),
                font,
                font_scale,
                (15, 15, 15),
                thickness,
                cv2.LINE_AA,
            )

        return output
