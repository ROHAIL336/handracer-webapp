"""Dual-hand steering wheel & thumb-control detector via MediaPipe HandLandmarker.

Controls:
- Both Hands Tilt (Left/Right) -> Steering wheel angle (-42 deg..+42 deg)
  (Falls back gracefully to single-hand X position if only 1 hand is visible)
- Thumb Press (tucked in or down)-> ACCELERATE (Race / Gas)
- Thumb Up                       -> STOP (Brake)
- Thumb Relaxed / No Hand        -> COAST / NO_HAND
"""

from collections import Counter, deque
from dataclasses import dataclass, field
import math
from pathlib import Path
import time
from typing import Deque, List, Optional, Sequence, Tuple

import cv2
import numpy as np
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

from body_models import MODELS_DIR, MODEL_SPECS, download_file
from utils.preprocessing import (
    BoundingBox,
    bgr_to_mp_image,
    classify_hand_pose,
    detect_dual_hand_command,
    hand_center_xy,
    landmarks_to_bbox,
)

COMMAND_COLORS: dict[str, Tuple[int, int, int]] = {
    "ACCELERATE": (72, 199, 116),  # Green
    "COAST": (60, 190, 245),       # Amber/Yellow
    "STOP": (72, 72, 235),         # Red
    "NO_HAND": (150, 150, 150),    # Gray
}


@dataclass
class HandControlState:
    """Current dual-hand steering and thumb control state."""

    command: str = "NO_HAND"
    thumb_pose: str = "NEUTRAL"
    hand_detected: bool = False
    hand_count: int = 0
    using_two_hands: bool = False
    steer_angle: float = 0.0
    steer_direction: str = "CENTER"
    pose_label: str = "No Hand"
    boxes: List[BoundingBox] = field(default_factory=list)
    hands_landmarks: List[Sequence] = field(default_factory=list)


class HandController:
    """Tracks up to 2 hands to simulate a steering wheel with thumb gas/brake."""

    def __init__(
        self,
        model_path: Optional[Path] = None,
        min_confidence: float = 0.5,
        auto_download: bool = True,
        smoothing_frames: int = 3,
    ) -> None:
        default_path = MODELS_DIR / MODEL_SPECS["hand"][0]
        resolved_path = Path(model_path) if model_path else default_path

        if not resolved_path.is_file():
            if auto_download:
                download_file(MODEL_SPECS["hand"][1], resolved_path)
            else:
                raise FileNotFoundError(f"Hand model not found at: {resolved_path}")

        self._last_timestamp_ms = 0
        self._cmd_history: Deque[str] = deque(maxlen=max(1, smoothing_frames))
        self._smoothed_angle: Optional[float] = None

        options = vision.HandLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=str(resolved_path)),
            running_mode=vision.RunningMode.VIDEO,
            num_hands=2,
            min_hand_detection_confidence=min_confidence,
            min_hand_presence_confidence=min_confidence,
            min_tracking_confidence=min_confidence,
        )
        self._landmarker = vision.HandLandmarker.create_from_options(options)

    def _next_timestamp_ms(self) -> int:
        now_ms = int(time.monotonic() * 1000)
        if now_ms <= self._last_timestamp_ms:
            now_ms = self._last_timestamp_ms + 1
        self._last_timestamp_ms = now_ms
        return now_ms

    @staticmethod
    def _classify_steer_direction(angle_deg: float) -> str:
        if angle_deg < -7.0:
            return "LEFT"
        if angle_deg > 7.0:
            return "RIGHT"
        return "CENTER"

    def process_frame(self, frame: np.ndarray) -> HandControlState:
        """Analyze one BGR frame for 1 or 2 hands and return steering + thumb commands."""
        if frame is None or frame.size == 0:
            return HandControlState()

        frame_h, frame_w = frame.shape[:2]
        mp_image = bgr_to_mp_image(frame)
        result = self._landmarker.detect_for_video(mp_image, self._next_timestamp_ms())

        hands = list(result.hand_landmarks or [])
        if not hands:
            self._cmd_history.clear()
            self._smoothed_angle = None
            return HandControlState()

        raw_cmd, thumb_pose, raw_angle, using_two_hands = detect_dual_hand_command(hands)
        self._cmd_history.append(raw_cmd)
        smoothed_cmd = Counter(self._cmd_history).most_common(1)[0][0]

        if self._smoothed_angle is None:
            self._smoothed_angle = raw_angle
        else:
            self._smoothed_angle = 0.45 * raw_angle + 0.55 * self._smoothed_angle

        boxes: List[BoundingBox] = []
        for hand_lms in hands:
            bbox_res = landmarks_to_bbox(
                hand_lms,
                range(len(hand_lms)),
                frame_w,
                frame_h,
                padding=0.14,
                min_visibility=0.0,
            )
            if bbox_res is not None:
                boxes.append(bbox_res[0])

        return HandControlState(
            command=smoothed_cmd,
            thumb_pose=thumb_pose,
            hand_detected=True,
            hand_count=len(hands),
            using_two_hands=using_two_hands,
            steer_angle=float(self._smoothed_angle),
            steer_direction=self._classify_steer_direction(self._smoothed_angle),
            pose_label=classify_hand_pose(thumb_pose),
            boxes=boxes,
            hands_landmarks=hands,
        )

    @staticmethod
    def draw_overlay(frame: np.ndarray, state: HandControlState) -> np.ndarray:
        """Draw both hands, virtual steering wheel bar, highlighted thumbs, and HUD."""
        output = frame.copy()
        frame_h, frame_w = output.shape[:2]
        color = COMMAND_COLORS.get(state.command, (255, 255, 255))

        # Draw virtual steering wheel connecting both hands
        if len(state.hands_landmarks) >= 2:
            sorted_hands = sorted(
                state.hands_landmarks[:2],
                key=lambda h: hand_center_xy(h)[0],
            )
            lx, ly = hand_center_xy(sorted_hands[0])
            rx, ry = hand_center_xy(sorted_hands[1])
            p_left = (int(lx * frame_w), int(ly * frame_h))
            p_right = (int(rx * frame_w), int(ry * frame_h))
            center = ((p_left[0] + p_right[0]) // 2, (p_left[1] + p_right[1]) // 2)
            radius = max(35, int(math.hypot(p_right[0] - p_left[0], p_right[1] - p_left[1]) * 0.5))

            cv2.circle(output, center, radius, (100, 116, 139), 3, cv2.LINE_AA)
            cv2.line(output, p_left, p_right, color, 3, cv2.LINE_AA)
            cv2.circle(output, center, 6, color, -1, cv2.LINE_AA)

        # Draw skeletons & highlighted thumb vectors for each detected hand
        for hand_lms in state.hands_landmarks:
            for conn in vision.HandLandmarksConnections.HAND_CONNECTIONS:
                s_lm = hand_lms[conn.start]
                e_lm = hand_lms[conn.end]
                pt1 = (int(s_lm.x * frame_w), int(s_lm.y * frame_h))
                pt2 = (int(e_lm.x * frame_w), int(e_lm.y * frame_h))
                cv2.line(output, pt1, pt2, color, 2, cv2.LINE_AA)

            for a, b in ((1, 2), (2, 3), (3, 4)):
                p1 = (int(hand_lms[a].x * frame_w), int(hand_lms[a].y * frame_h))
                p2 = (int(hand_lms[b].x * frame_w), int(hand_lms[b].y * frame_h))
                cv2.line(output, p1, p2, (255, 255, 255), 4, cv2.LINE_AA)
                cv2.line(output, p1, p2, color, 2, cv2.LINE_AA)

            for idx, lm in enumerate(hand_lms):
                pt = (int(lm.x * frame_w), int(lm.y * frame_h))
                rad = 7 if idx == 4 else 3
                cv2.circle(output, pt, rad, (255, 255, 255), -1, cv2.LINE_AA)
                cv2.circle(output, pt, max(2, rad - 2), color, -1, cv2.LINE_AA)

        for x, y, w, h in state.boxes:
            cv2.rectangle(output, (x, y), (x + w, y + h), color, 2)

        if state.hand_detected:
            mode_tag = "2H WHEEL" if state.using_two_hands else "1H FALLBACK"
            banner_text = f"{state.pose_label} | {mode_tag}: {state.steer_direction}"
        else:
            banner_text = "Hold Wheel (2 Hands) | Press Thumb=RACE | Thumb Up=BRAKE"

        cv2.rectangle(output, (8, 8), (frame_w - 8, 42), (20, 24, 34), -1)
        cv2.rectangle(output, (8, 8), (frame_w - 8, 42), color, 2)
        cv2.putText(
            output,
            banner_text,
            (14, 31),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            color,
            2,
            cv2.LINE_AA,
        )
        return output

    def close(self) -> None:
        """Release MediaPipe HandLandmarker resources."""
        try:
            self._landmarker.close()
        except Exception:  # noqa: BLE001
            pass
