"""Real-time full body part detector powered by MediaPipe Hand & Pose Landmarkers.

Detects visible human body parts from live webcam frames:
- Hands (Left / Right) with 21 keypoints and finger count / pose hints
- Head / Face
- Torso / Upper Body
- Left & Right Arms
- Left & Right Legs
- Left & Right Feet
"""

import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

from body_models import MODELS_DIR, MODEL_SPECS, ensure_body_models
from utils.preprocessing import (
    BoundingBox,
    bgr_to_mp_image,
    classify_hand_pose,
    count_raised_fingers,
    landmarks_to_bbox,
)

# Canonical categories displayed in the live Matplotlib confidence chart
BODY_PART_CATEGORIES: Tuple[str, ...] = (
    "Head / Face",
    "Left Hand",
    "Right Hand",
    "Torso",
    "Left Arm",
    "Right Arm",
    "Left Leg",
    "Right Leg",
    "Left Foot",
    "Right Foot",
)

PART_COLORS: Dict[str, Tuple[int, int, int]] = {
    "Head / Face": (250, 200, 45),   # Gold/Yellow
    "Left Hand": (72, 199, 116),     # Green
    "Right Hand": (52, 211, 153),    # Emerald
    "Torso": (235, 134, 52),         # Blue
    "Left Arm": (230, 140, 80),      # Sky blue
    "Right Arm": (210, 100, 210),    # Purple
    "Left Leg": (80, 175, 250),      # Orange
    "Right Leg": (90, 120, 240),     # Coral
    "Left Foot": (180, 180, 80),     # Teal
    "Right Foot": (160, 130, 220),   # Lavender
}

# Mapping from body-part names to MediaPipe PoseLandmark indices
POSE_PART_INDICES: Dict[str, Tuple[int, ...]] = {
    "Head / Face": (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10),
    "Torso": (11, 12, 23, 24),
    "Left Arm": (11, 13, 15),
    "Right Arm": (12, 14, 16),
    "Left Leg": (23, 25, 27),
    "Right Leg": (24, 26, 28),
    "Left Foot": (27, 29, 31),
    "Right Foot": (28, 30, 32),
}


@dataclass
class BodyPartDetection:
    """Represents one detected body part in the current frame."""

    category: str
    box: BoundingBox
    confidence: float
    detail: str = ""


@dataclass
class BodyDetectionResult:
    """Full frame detection payload returned to the GUI."""

    detections: List[BodyPartDetection] = field(default_factory=list)
    part_confidences: Dict[str, float] = field(default_factory=dict)
    hand_landmarks_list: List[Sequence] = field(default_factory=list)
    pose_landmarks_list: List[Sequence] = field(default_factory=list)


class BodyPartDetector:
    """Runs MediaPipe HandLandmarker and PoseLandmarker in VIDEO mode."""

    def __init__(
        self,
        hand_model_path: Optional[Path] = None,
        pose_model_path: Optional[Path] = None,
        min_confidence: float = 0.5,
        auto_download: bool = True,
    ) -> None:
        if hand_model_path is None or pose_model_path is None:
            default_hand = MODELS_DIR / MODEL_SPECS["hand"][0]
            default_pose = MODELS_DIR / MODEL_SPECS["pose"][0]
            if auto_download:
                paths = ensure_body_models()
                hand_model_path = hand_model_path or paths["hand"]
                pose_model_path = pose_model_path or paths["pose"]
            else:
                hand_model_path = hand_model_path or default_hand
                pose_model_path = pose_model_path or default_pose
                if not hand_model_path.is_file() or not pose_model_path.is_file():
                    raise FileNotFoundError(
                        "Hand or Pose model file is missing and auto_download=False."
                    )

        self.min_confidence = min_confidence
        self._last_timestamp_ms = 0

        hand_options = vision.HandLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=str(hand_model_path)),
            running_mode=vision.RunningMode.VIDEO,
            num_hands=2,
            min_hand_detection_confidence=min_confidence,
            min_hand_presence_confidence=min_confidence,
            min_tracking_confidence=min_confidence,
        )
        self._hand_landmarker = vision.HandLandmarker.create_from_options(hand_options)

        pose_options = vision.PoseLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=str(pose_model_path)),
            running_mode=vision.RunningMode.VIDEO,
            num_poses=1,
            min_pose_detection_confidence=min_confidence,
            min_pose_presence_confidence=min_confidence,
            min_tracking_confidence=min_confidence,
        )
        self._pose_landmarker = vision.PoseLandmarker.create_from_options(pose_options)

    def _next_timestamp_ms(self) -> int:
        """Return a strictly increasing millisecond timestamp for VIDEO mode."""
        now_ms = int(time.monotonic() * 1000)
        if now_ms <= self._last_timestamp_ms:
            now_ms = self._last_timestamp_ms + 1
        self._last_timestamp_ms = now_ms
        return now_ms

    @staticmethod
    def _resolve_hand_label(raw_label: str, mirrored: bool) -> str:
        """Align MediaPipe's handedness output with mirrored selfie preview."""
        normalized = raw_label.strip().capitalize()
        if mirrored:
            if normalized == "Left":
                return "Right Hand"
            if normalized == "Right":
                return "Left Hand"
        return f"{normalized} Hand" if normalized in ("Left", "Right") else "Hand"

    def detect(self, frame: np.ndarray, mirrored: bool = True) -> BodyDetectionResult:
        """Detect hands and visible full-body parts in a BGR frame."""
        if frame is None or frame.size == 0:
            return BodyDetectionResult(
                part_confidences={cat: 0.0 for cat in BODY_PART_CATEGORIES}
            )

        frame_h, frame_w = frame.shape[:2]
        mp_image = bgr_to_mp_image(frame)
        ts_ms = self._next_timestamp_ms()

        hand_result = self._hand_landmarker.detect_for_video(mp_image, ts_ms)
        pose_result = self._pose_landmarker.detect_for_video(mp_image, ts_ms)

        detections: List[BodyPartDetection] = []
        part_confidences: Dict[str, float] = {cat: 0.0 for cat in BODY_PART_CATEGORIES}

        # 1. Process Hands (up to 2 hands)
        hand_landmarks_list = list(hand_result.hand_landmarks or [])
        handedness_list = list(hand_result.handedness or [])

        for idx, hand_lms in enumerate(hand_landmarks_list):
            raw_cat = "Right"
            hand_score = 0.85
            if idx < len(handedness_list) and handedness_list[idx]:
                raw_cat = handedness_list[idx][0].category_name
                hand_score = float(handedness_list[idx][0].score)

            hand_category = self._resolve_hand_label(raw_cat, mirrored=mirrored)
            bbox_res = landmarks_to_bbox(
                hand_lms,
                range(len(hand_lms)),
                frame_w,
                frame_h,
                padding=0.18,
                min_visibility=0.0,  # HandLandmarker doesn't populate visibility per point
            )
            if bbox_res is None:
                continue

            box, _ = bbox_res
            fingers = count_raised_fingers(hand_lms)
            pose_hint = classify_hand_pose(fingers)
            detections.append(
                BodyPartDetection(
                    category=hand_category,
                    box=box,
                    confidence=hand_score,
                    detail=pose_hint,
                )
            )
            part_confidences[hand_category] = max(
                part_confidences.get(hand_category, 0.0),
                hand_score,
            )

        # 2. Process Pose Body Parts (Head, Torso, Arms, Legs, Feet)
        pose_landmarks_list = list(pose_result.pose_landmarks or [])
        if pose_landmarks_list:
            pose_lms = pose_landmarks_list[0]
            for part_name, indices in POSE_PART_INDICES.items():
                # In mirrored mode, MediaPipe's anatomical Left/Right in PoseLandmarker
                # also flips relative to the unmirrored camera sensor.
                display_name = part_name
                if mirrored:
                    if part_name.startswith("Left "):
                        display_name = part_name.replace("Left ", "Right ", 1)
                    elif part_name.startswith("Right "):
                        display_name = part_name.replace("Right ", "Left ", 1)

                bbox_res = landmarks_to_bbox(
                    pose_lms,
                    indices,
                    frame_w,
                    frame_h,
                    padding=0.14,
                    min_visibility=self.min_confidence,
                )
                # Fallback for Torso when user sits close to webcam (only shoulders visible)
                if bbox_res is None and part_name == "Torso":
                    bbox_res = landmarks_to_bbox(
                        pose_lms,
                        (11, 12),
                        frame_w,
                        frame_h,
                        padding=0.20,
                        min_visibility=self.min_confidence,
                    )

                if bbox_res is None:
                    continue

                box, avg_conf = bbox_res
                detections.append(
                    BodyPartDetection(
                        category=display_name,
                        box=box,
                        confidence=avg_conf,
                    )
                )
                part_confidences[display_name] = max(
                    part_confidences.get(display_name, 0.0),
                    avg_conf,
                )

        return BodyDetectionResult(
            detections=detections,
            part_confidences=part_confidences,
            hand_landmarks_list=hand_landmarks_list,
            pose_landmarks_list=pose_landmarks_list,
        )

    @staticmethod
    def draw_detections(
        frame: np.ndarray,
        result: BodyDetectionResult,
        show_boxes: bool = True,
        show_skeleton: bool = True,
    ) -> np.ndarray:
        """Render skeleton landmarks and labeled body-part bounding boxes."""
        output = frame.copy()
        frame_h, frame_w = output.shape[:2]

        if show_skeleton:
            # Draw full-body pose skeleton
            for pose_lms in result.pose_landmarks_list:
                for conn in vision.PoseLandmarksConnections.POSE_LANDMARKS:
                    start_lm = pose_lms[conn.start]
                    end_lm = pose_lms[conn.end]
                    if (
                        getattr(start_lm, "visibility", 1.0) < 0.5
                        or getattr(end_lm, "visibility", 1.0) < 0.5
                    ):
                        continue
                    pt1 = (int(start_lm.x * frame_w), int(start_lm.y * frame_h))
                    pt2 = (int(end_lm.x * frame_w), int(end_lm.y * frame_h))
                    cv2.line(output, pt1, pt2, (220, 220, 220), 2, cv2.LINE_AA)

                for lm in pose_lms:
                    if getattr(lm, "visibility", 1.0) < 0.5:
                        continue
                    pt = (int(lm.x * frame_w), int(lm.y * frame_h))
                    cv2.circle(output, pt, 4, (59, 130, 246), -1, cv2.LINE_AA)

            # Draw 21-point hand skeletons
            for hand_lms in result.hand_landmarks_list:
                for conn in vision.HandLandmarksConnections.HAND_CONNECTIONS:
                    s_lm = hand_lms[conn.start]
                    e_lm = hand_lms[conn.end]
                    pt1 = (int(s_lm.x * frame_w), int(s_lm.y * frame_h))
                    pt2 = (int(e_lm.x * frame_w), int(e_lm.y * frame_h))
                    cv2.line(output, pt1, pt2, (72, 199, 116), 2, cv2.LINE_AA)

                for lm in hand_lms:
                    pt = (int(lm.x * frame_w), int(lm.y * frame_h))
                    cv2.circle(output, pt, 4, (255, 255, 255), -1, cv2.LINE_AA)
                    cv2.circle(output, pt, 2, (16, 185, 129), -1, cv2.LINE_AA)

        if show_boxes:
            font = cv2.FONT_HERSHEY_SIMPLEX
            font_scale = 0.55
            thickness = 2

            for det in result.detections:
                x, y, w, h = det.box
                color = PART_COLORS.get(det.category, (255, 255, 255))
                cv2.rectangle(output, (x, y), (x + w, y + h), color, 2)

                label_text = (
                    f"{det.category} ({det.detail}): {det.confidence * 100:.0f}%"
                    if det.detail
                    else f"{det.category}: {det.confidence * 100:.0f}%"
                )
                (text_w, text_h), baseline = cv2.getTextSize(
                    label_text, font, font_scale, thickness
                )

                label_y = y - 8 if y - text_h - 12 >= 0 else y + text_h + 12
                bg_top = max(0, label_y - text_h - 6)
                bg_bottom = min(frame_h, label_y + baseline + 3)
                bg_left = max(0, x)
                bg_right = min(frame_w, x + text_w + 10)

                cv2.rectangle(output, (bg_left, bg_top), (bg_right, bg_bottom), color, -1)
                cv2.putText(
                    output,
                    label_text,
                    (bg_left + 5, label_y),
                    font,
                    font_scale,
                    (15, 15, 15),
                    thickness,
                    cv2.LINE_AA,
                )

        return output

    def close(self) -> None:
        """Release MediaPipe task resources."""
        try:
            self._hand_landmarker.close()
        except Exception:  # noqa: BLE001
            pass
        try:
            self._pose_landmarker.close()
        except Exception:  # noqa: BLE001
            pass
