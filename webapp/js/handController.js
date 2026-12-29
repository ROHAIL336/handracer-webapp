import {
  FilesetResolver,
  HandLandmarker
} from "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@latest/+esm";

const HAND_CONNECTIONS = [
  [0, 1], [1, 2], [2, 3], [3, 4],
  [0, 5], [5, 6], [6, 7], [7, 8],
  [5, 9], [9, 10], [10, 11], [11, 12],
  [9, 13], [13, 14], [14, 15], [15, 16],
  [13, 17], [17, 18], [18, 19], [19, 20],
  [0, 17]
];

const COMMAND_COLORS = {
  ACCELERATE: "#22c55e",
  COAST: "#f59e0b",
  STOP: "#ef4444",
  NO_HAND: "#94a3b8"
};

function dist2d(a, b) {
  return Math.hypot(a.x - b.x, a.y - b.y);
}

export function handCenterXY(handLandmarks) {
  const indices = [0, 5, 9, 13, 17];
  let sx = 0;
  let sy = 0;
  for (const idx of indices) {
    sx += handLandmarks[idx].x;
    sy += handLandmarks[idx].y;
  }
  return { x: sx / indices.length, y: sy / indices.length };
}

export function classifyThumbPose(handLandmarks) {
  if (!handLandmarks || handLandmarks.length < 21) return "NEUTRAL";

  const wrist = handLandmarks[0];
  const thumbMcp = handLandmarks[2];
  const thumbIp = handLandmarks[3];
  const thumbTip = handLandmarks[4];
  const indexMcp = handLandmarks[5];
  const indexPip = handLandmarks[6];
  const middleMcp = handLandmarks[9];
  const pinkyMcp = handLandmarks[17];

  const handScale = Math.max(0.05, dist2d(wrist, middleMcp));
  const dx = thumbTip.x - thumbMcp.x;
  const dy = thumbTip.y - thumbMcp.y;

  const minKnuckleDist = Math.min(
    dist2d(thumbTip, indexMcp),
    dist2d(thumbTip, indexPip),
    dist2d(thumbTip, middleMcp)
  );

  // 1. Thumb Up -> BRAKE
  if (
    Math.abs(dy) > Math.abs(dx) * 0.70 &&
    dy < -0.30 * handScale &&
    thumbTip.y < thumbIp.y &&
    minKnuckleDist > 0.42 * handScale
  ) {
    return "THUMB_UP";
  }

  // 2. Thumb Press -> ACCELERATE (pressed inward against knuckles or downward)
  const tuckedInward =
    minKnuckleDist < 0.46 * handScale ||
    dist2d(thumbTip, pinkyMcp) < dist2d(thumbMcp, pinkyMcp) * 0.96;

  const pressedDown =
    Math.abs(dy) > Math.abs(dx) * 0.65 &&
    dy > 0.22 * handScale &&
    thumbTip.y > thumbIp.y;

  if (tuckedInward || pressedDown) {
    return "THUMB_PRESS";
  }

  return "NEUTRAL";
}

export function computeTwoHandSteering(leftHand, rightHand, maxWheelDeg = 42) {
  const lc = handCenterXY(leftHand);
  const rc = handCenterXY(rightHand);
  const dx = Math.max(0.05, rc.x - lc.x);
  const dy = rc.y - lc.y;
  const rawDeg = (Math.atan2(dy, dx) * 180) / Math.PI;
  return Math.max(-maxWheelDeg, Math.min(maxWheelDeg, rawDeg));
}

export function detectDualHandCommand(handsLandmarks) {
  if (!handsLandmarks || handsLandmarks.length === 0) {
    return {
      command: "NO_HAND",
      thumbPose: "NEUTRAL",
      steerAngle: 0,
      usingTwoHands: false
    };
  }

  const poses = handsLandmarks.map((h) => classifyThumbPose(h));
  let command = "COAST";
  let thumbPose = "NEUTRAL";

  if (poses.includes("THUMB_UP")) {
    command = "STOP";
    thumbPose = "THUMB_UP";
  } else if (poses.includes("THUMB_PRESS")) {
    command = "ACCELERATE";
    thumbPose = "THUMB_PRESS";
  }

  if (handsLandmarks.length >= 2) {
    const sorted = [...handsLandmarks.slice(0, 2)].sort(
      (a, b) => handCenterXY(a).x - handCenterXY(b).x
    );
    const steerAngle = computeTwoHandSteering(sorted[0], sorted[1]);
    return { command, thumbPose, steerAngle, usingTwoHands: true };
  }

  const { x } = handCenterXY(handsLandmarks[0]);
  const norm = Math.max(0, Math.min(1, (x - 0.18) / 0.64));
  const steerAngle = (norm - 0.5) * 84;
  return { command, thumbPose, steerAngle, usingTwoHands: false };
}

export class WebHandController {
  constructor() {
    this.landmarker = null;
    this.cmdHistory = [];
    this.smoothedAngle = null;
    this.lastTimestamp = -1;
  }

  async init() {
    const vision = await FilesetResolver.forVisionTasks(
      "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@latest/wasm"
    );

    const localModel = "/models/body_models/hand_landmarker.task";
    const remoteModel =
      "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task";

    let modelAssetPath = remoteModel;
    try {
      const headResp = await fetch(localModel, { method: "HEAD" });
      if (headResp.ok) modelAssetPath = localModel;
    } catch {
      // Fallback to remote GCS model
    }

    try {
      this.landmarker = await HandLandmarker.createFromOptions(vision, {
        baseOptions: { modelAssetPath, delegate: "GPU" },
        runningMode: "VIDEO",
        numHands: 2,
        minHandDetectionConfidence: 0.5,
        minHandPresenceConfidence: 0.5,
        minTrackingConfidence: 0.5
      });
    } catch {
      this.landmarker = await HandLandmarker.createFromOptions(vision, {
        baseOptions: { modelAssetPath, delegate: "CPU" },
        runningMode: "VIDEO",
        numHands: 2,
        minHandDetectionConfidence: 0.5,
        minHandPresenceConfidence: 0.5,
        minTrackingConfidence: 0.5
      });
    }
  }

  _classifyDirection(angleDeg) {
    if (angleDeg < -7) return "LEFT";
    if (angleDeg > 7) return "RIGHT";
    return "CENTER";
  }

  _majorityVote(cmd) {
    this.cmdHistory.push(cmd);
    if (this.cmdHistory.length > 3) this.cmdHistory.shift();
    const counts = {};
    for (const c of this.cmdHistory) counts[c] = (counts[c] || 0) + 1;
    let best = cmd;
    let bestCount = 0;
    for (const [k, v] of Object.entries(counts)) {
      if (v > bestCount) {
        best = k;
        bestCount = v;
      }
    }
    return best;
  }

  processCanvas(canvas) {
    if (!this.landmarker) {
      return {
        command: "NO_HAND",
        thumbPose: "NEUTRAL",
        handDetected: false,
        handCount: 0,
        usingTwoHands: false,
        steerAngle: 0,
        steerDirection: "CENTER",
        hands: []
      };
    }

    let ts = performance.now();
    if (ts <= this.lastTimestamp) ts = this.lastTimestamp + 1;
    this.lastTimestamp = ts;

    const result = this.landmarker.detectForVideo(canvas, ts);
    const hands = result.landmarks || [];

    if (hands.length === 0) {
      this.cmdHistory = [];
      this.smoothedAngle = null;
      return {
        command: "NO_HAND",
        thumbPose: "NEUTRAL",
        handDetected: false,
        handCount: 0,
        usingTwoHands: false,
        steerAngle: 0,
        steerDirection: "CENTER",
        hands: []
      };
    }

    const { command, thumbPose, steerAngle, usingTwoHands } =
      detectDualHandCommand(hands);

    const smoothedCmd = this._majorityVote(command);
    this.smoothedAngle =
      this.smoothedAngle === null
        ? steerAngle
        : 0.45 * steerAngle + 0.55 * this.smoothedAngle;

    return {
      command: smoothedCmd,
      thumbPose,
      handDetected: true,
      handCount: hands.length,
      usingTwoHands,
      steerAngle: this.smoothedAngle,
      steerDirection: this._classifyDirection(this.smoothedAngle),
      hands
    };
  }

  drawOverlay(ctx, width, height, state) {
    const color = COMMAND_COLORS[state.command] || "#94a3b8";

    if (state.hands.length >= 2) {
      const sorted = [...state.hands.slice(0, 2)].sort(
        (a, b) => handCenterXY(a).x - handCenterXY(b).x
      );
      const lc = handCenterXY(sorted[0]);
      const rc = handCenterXY(sorted[1]);
      const lx = lc.x * width;
      const ly = lc.y * height;
      const rx = rc.x * width;
      const ry = rc.y * height;
      const cx = (lx + rx) / 2;
      const cy = (ly + ry) / 2;
      const r = Math.max(30, Math.hypot(rx - lx, ry - ly) * 0.5);

      ctx.save();
      ctx.strokeStyle = "rgba(148, 163, 184, 0.75)";
      ctx.lineWidth = 3;
      ctx.beginPath();
      ctx.arc(cx, cy, r, 0, Math.PI * 2);
      ctx.stroke();

      ctx.strokeStyle = color;
      ctx.lineWidth = 3;
      ctx.beginPath();
      ctx.moveTo(lx, ly);
      ctx.lineTo(rx, ry);
      ctx.stroke();

      ctx.fillStyle = color;
      ctx.beginPath();
      ctx.arc(cx, cy, 5, 0, Math.PI * 2);
      ctx.fill();
      ctx.restore();
    }

    for (const hand of state.hands) {
      ctx.strokeStyle = color;
      ctx.lineWidth = 2;
      for (const [s, e] of HAND_CONNECTIONS) {
        ctx.beginPath();
        ctx.moveTo(hand[s].x * width, hand[s].y * height);
        ctx.lineTo(hand[e].x * width, hand[e].y * height);
        ctx.stroke();
      }

      // Highlight thumb vector (1->2->3->4)
      ctx.strokeStyle = "#ffffff";
      ctx.lineWidth = 4;
      ctx.beginPath();
      ctx.moveTo(hand[1].x * width, hand[1].y * height);
      for (const idx of [2, 3, 4]) {
        ctx.lineTo(hand[idx].x * width, hand[idx].y * height);
      }
      ctx.stroke();

      for (let i = 0; i < hand.length; i++) {
        const px = hand[i].x * width;
        const py = hand[i].y * height;
        ctx.fillStyle = "#ffffff";
        ctx.beginPath();
        ctx.arc(px, py, i === 4 ? 6 : 3.5, 0, Math.PI * 2);
        ctx.fill();
        ctx.fillStyle = color;
        ctx.beginPath();
        ctx.arc(px, py, i === 4 ? 4 : 2, 0, Math.PI * 2);
        ctx.fill();
      }
    }

    // Top camera banner
    ctx.fillStyle = "rgba(15, 23, 42, 0.85)";
    ctx.strokeStyle = color;
    ctx.lineWidth = 2;
    ctx.fillRect(8, 8, width - 16, 30);
    ctx.strokeRect(8, 8, width - 16, 30);

    const modeTag = state.usingTwoHands ? "2H WHEEL" : "1H STEER";
    const text = state.handDetected
      ? `${state.command} | ${modeTag}: ${state.steerDirection}`
      : "2 Hands Wheel | Press Thumb=RACE | Thumb Up=BRAKE";

    ctx.fillStyle = color;
    ctx.font = "bold 13px Segoe UI, sans-serif";
    ctx.fillText(text, 16, 28);
  }
}
