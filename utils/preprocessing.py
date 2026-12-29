"""Frame conversion, thumb-press/thumb-up, and two-hand steering utilities."""

import math
from typing import Iterable, Optional, Sequence, Tuple

import cv2
import mediapipe as mp
import numpy as np

BoundingBox = Tuple[int, int, int, int]  # (x, y, width, height)


def bgr_to_mp_image(frame: np.ndarray) -> mp.Image:
    """Convert an OpenCV BGR NumPy array into a MediaPipe SRGB Image."""
    if frame is None or frame.size == 0:
        raise ValueError("Cannot convert an empty frame to mp.Image.")
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    return mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)


def _dist2d(a, b) -> float:
    """Euclidean distance between two normalized landmarks in 2D image space."""
    return math.hypot(a.x - b.x, a.y - b.y)


def landmarks_to_bbox(
    landmarks: Sequence,
    indices: Iterable[int],
    frame_width: int,
    frame_height: int,
    padding: float = 0.14,
    min_visibility: float = 0.0,
) -> Optional[Tuple[BoundingBox, float]]:
    """Compute a padded pixel bounding box from normalized landmark indices."""
    xs = []
    ys = []
    scores = []

    for idx in indices:
        if idx >= len(landmarks):
            continue
        lm = landmarks[idx]
        vis = getattr(lm, "visibility", None)
        pres = getattr(lm, "presence", None)
        score = vis if vis is not None else (pres if pres is not None else 1.0)
        if score < min_visibility:
            continue
        if not (-0.05 <= lm.x <= 1.05 and -0.05 <= lm.y <= 1.05):
            continue

        xs.append(lm.x * frame_width)
        ys.append(lm.y * frame_height)
        scores.append(float(score))

    if len(xs) < 2:
        return None

    min_x, max_x = min(xs), max(xs)
    min_y, max_y = min(ys), max(ys)
    box_w = max(24.0, max_x - min_x)
    box_h = max(24.0, max_y - min_y)

    pad_x = box_w * padding + 10.0
    pad_y = box_h * padding + 10.0

    x1 = max(0, int(min_x - pad_x))
    y1 = max(0, int(min_y - pad_y))
    x2 = min(frame_width, int(max_x + pad_x))
    y2 = min(frame_height, int(max_y + pad_y))

    if x2 <= x1 or y2 <= y1:
        return None

    avg_conf = float(np.mean(scores)) if scores else 0.0
    return (x1, y1, x2 - x1, y2 - y1), avg_conf


def count_raised_fingers(hand_landmarks: Sequence) -> int:
    """Estimate how many fingers (0..5) are extended on a hand."""
    if len(hand_landmarks) < 21:
        return 0

    wrist = hand_landmarks[0]
    raised = 0

    pinky_mcp = hand_landmarks[17]
    if _dist2d(hand_landmarks[4], pinky_mcp) > _dist2d(hand_landmarks[3], pinky_mcp) * 1.15:
        raised += 1

    for tip_idx, pip_idx in ((8, 6), (12, 10), (16, 14), (20, 18)):
        if _dist2d(hand_landmarks[tip_idx], wrist) > _dist2d(hand_landmarks[pip_idx], wrist) * 1.08:
            raised += 1

    return raised


def hand_center_xy(hand_landmarks: Sequence) -> Tuple[float, float]:
    """Return the normalized (x, y) palm center of one hand."""
    indices = (0, 5, 9, 13, 17)
    cx = float(np.mean([hand_landmarks[i].x for i in indices]))
    cy = float(np.mean([hand_landmarks[i].y for i in indices]))
    return cx, cy


def classify_thumb_pose(hand_landmarks: Sequence) -> str:
    """Classify thumb posture into THUMB_UP (Brake), THUMB_PRESS (Accelerate), or NEUTRAL.

    - ``THUMB_UP``: Thumb lifted clearly upward above its base knuckle.
    - ``THUMB_PRESS``: Thumb pressed inward against the palm/knuckles or pressed downward.
    - ``NEUTRAL``: Thumb relaxed out to the side.
    """
    if len(hand_landmarks) < 21:
        return "NEUTRAL"

    wrist = hand_landmarks[0]
    thumb_mcp = hand_landmarks[2]
    thumb_ip = hand_landmarks[3]
    thumb_tip = hand_landmarks[4]
    index_mcp = hand_landmarks[5]
    index_pip = hand_landmarks[6]
    middle_mcp = hand_landmarks[9]
    pinky_mcp = hand_landmarks[17]

    hand_scale = max(0.05, _dist2d(wrist, middle_mcp))
    dx = thumb_tip.x - thumb_mcp.x
    dy = thumb_tip.y - thumb_mcp.y  # negative = UP, positive = DOWN

    min_knuckle_dist = min(
        _dist2d(thumb_tip, index_mcp),
        _dist2d(thumb_tip, index_pip),
        _dist2d(thumb_tip, middle_mcp),
    )

    # 1. Thumb Up -> BRAKE (must be pointing upward and not tucked into knuckles)
    if (
        abs(dy) > abs(dx) * 0.70
        and dy < -0.30 * hand_scale
        and thumb_tip.y < thumb_ip.y
        and min_knuckle_dist > 0.42 * hand_scale
    ):
        return "THUMB_UP"

    # 2. Thumb Press -> ACCELERATE (pressed inward onto grip OR pressed downward)
    tucked_inward = (
        min_knuckle_dist < 0.46 * hand_scale
        or _dist2d(thumb_tip, pinky_mcp) < _dist2d(thumb_mcp, pinky_mcp) * 0.96
    )
    pressed_down = (
        abs(dy) > abs(dx) * 0.65
        and dy > 0.22 * hand_scale
        and thumb_tip.y > thumb_ip.y
    )
    if tucked_inward or pressed_down:
        return "THUMB_PRESS"

    return "NEUTRAL"


def classify_hand_pose(thumb_pose: str) -> str:
    """Convert thumb posture into a clean readable label."""
    if thumb_pose == "THUMB_UP":
        return "Thumb Up (Brake)"
    if thumb_pose == "THUMB_PRESS":
        return "Thumb Press (Race)"
    return "Thumb Relaxed (Coast)"


def compute_two_hand_steering(
    left_hand: Sequence,
    right_hand: Sequence,
    max_wheel_deg: float = 42.0,
) -> float:
    """Compute steering wheel angle (-max_wheel_deg..+max_wheel_deg) from two hands.

    Assumes ``left_hand`` is on the left side of the screen (smaller X) and
    ``right_hand`` is on the right side (larger X):
    - Left hand down & Right hand up -> negative angle (Turn LEFT)
    - Right hand down & Left hand up -> positive angle (Turn RIGHT)
    """
    lx, ly = hand_center_xy(left_hand)
    rx, ry = hand_center_xy(right_hand)
    dx = max(0.05, rx - lx)
    dy = ry - ly
    raw_deg = math.degrees(math.atan2(dy, dx))
    return max(-max_wheel_deg, min(max_wheel_deg, raw_deg))


def detect_hand_command(hand_landmarks: Sequence) -> Tuple[str, int, float]:
    """Map single-hand thumb posture to a driving command."""
    fingers = count_raised_fingers(hand_landmarks)
    center_x, _ = hand_center_xy(hand_landmarks)
    thumb_pose = classify_thumb_pose(hand_landmarks)

    if thumb_pose == "THUMB_UP":
        return "STOP", fingers, center_x
    if thumb_pose == "THUMB_PRESS":
        return "ACCELERATE", fingers, center_x
    return "COAST", fingers, center_x


def detect_dual_hand_command(
    hands_landmarks: Sequence[Sequence],
) -> Tuple[str, str, float, bool]:
    """Combine thumb & steering inputs from 1 or 2 hands.

    - Any hand with ``THUMB_UP``   -> ``"STOP"`` (Brake priority)
    - Any hand with ``THUMB_PRESS``-> ``"ACCELERATE"`` (Race / Gas)
    - Otherwise                    -> ``"COAST"``

    Returns:
        (command, dominant_thumb_pose, steer_angle_deg, using_two_hands)
    """
    if not hands_landmarks:
        return "NO_HAND", "NEUTRAL", 0.0, False

    poses = [classify_thumb_pose(h) for h in hands_landmarks]
    if "THUMB_UP" in poses:
        cmd, dominant_pose = "STOP", "THUMB_UP"
    elif "THUMB_PRESS" in poses:
        cmd, dominant_pose = "ACCELERATE", "THUMB_PRESS"
    else:
        cmd, dominant_pose = "COAST", "NEUTRAL"

    if len(hands_landmarks) >= 2:
        sorted_hands = sorted(hands_landmarks[:2], key=lambda h: hand_center_xy(h)[0])
        steer_angle = compute_two_hand_steering(sorted_hands[0], sorted_hands[1])
        return cmd, dominant_pose, steer_angle, True

    # Single-hand fallback: map hand X (0.18..0.82) to -42..+42 deg
    cx, _ = hand_center_xy(hands_landmarks[0])
    norm = max(0.0, min(1.0, (cx - 0.18) / 0.64))
    steer_angle = (norm - 0.5) * 84.0
    return cmd, dominant_pose, steer_angle, False
