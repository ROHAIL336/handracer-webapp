import { MAX_SPEED, WebCarGame } from "./carGame.js";
import { WebHandController } from "./handController.js";
import { WebSoundEngine } from "./soundEngine.js";

const gameCanvas = document.getElementById("gameCanvas");
const camOverlayCanvas = document.getElementById("camOverlayCanvas");
const camCtx = camOverlayCanvas.getContext("2d");
const webcamVideo = document.getElementById("webcamVideo");
const camPlaceholder = document.getElementById("camPlaceholder");
const speedChartCanvas = document.getElementById("speedChartCanvas");
const chartCtx = speedChartCanvas.getContext("2d");

const startCamBtn = document.getElementById("startCamBtn");
const stopCamBtn = document.getElementById("stopCamBtn");
const restartBtn = document.getElementById("restartBtn");
const modeHighwayBtn = document.getElementById("modeHighwayBtn");
const modeRaceBtn = document.getElementById("modeRaceBtn");
const mirrorToggle = document.getElementById("mirrorToggle");
const handSteerToggle = document.getElementById("handSteerToggle");
const soundToggle = document.getElementById("soundToggle");
const installAppBtn = document.getElementById("installAppBtn");

const statusText = document.getElementById("statusText");
const commandBadge = document.getElementById("commandBadge");
const telemetryText = document.getElementById("telemetryText");

const game = new WebCarGame(gameCanvas);
const handController = new WebHandController();
const soundEngine = new WebSoundEngine();

let mediaStream = null;
let cameraRunning = false;
let modelReady = false;
let lastVideoTime = -1;
let lastFrameTime = performance.now();
let fpsCounter = 0;
let fpsWindowStart = performance.now();
let measuredFps = 0;

const speedHistory = new Array(75).fill(0);
const keysHeld = new Set();

// PWA Install Prompt & Service Worker
let deferredInstallPrompt = null;
if ("serviceWorker" in navigator) {
  navigator.serviceWorker.register("/sw.js").catch(() => {});
}
window.addEventListener("beforeinstallprompt", (e) => {
  e.preventDefault();
  deferredInstallPrompt = e;
  installAppBtn.classList.remove("hidden");
});
installAppBtn.addEventListener("click", async () => {
  if (!deferredInstallPrompt) return;
  deferredInstallPrompt.prompt();
  await deferredInstallPrompt.userChoice;
  deferredInstallPrompt = null;
  installAppBtn.classList.add("hidden");
});

function setStatus(msg, level) {
  statusText.textContent = `Status: ${msg}`;
  statusText.className = `status-bar status-${level}`;
}

async function initHandModel() {
  try {
    await handController.init();
    modelReady = true;
    setStatus("Hand AI ready. Click 'Start Camera' to drive!", "ready");
  } catch (err) {
    setStatus(`Hand AI failed to load (${err.message}). Keyboard controls still work.`, "error");
  }
}

async function startCamera() {
  soundEngine.unlock();
  if (!modelReady) {
    setStatus("Hand AI is still loading, please wait...", "loading");
    return;
  }

  try {
    mediaStream = await navigator.mediaDevices.getUserMedia({
      video: { width: { ideal: 640 }, height: { ideal: 480 }, facingMode: "user" },
      audio: false
    });
    webcamVideo.srcObject = mediaStream;
    await webcamVideo.play();

    cameraRunning = true;
    lastVideoTime = -1;
    camPlaceholder.classList.add("hidden");
    startCamBtn.disabled = true;
    stopCamBtn.disabled = false;
    setStatus("Driving live with webcam hand control!", "ready");
  } catch (err) {
    setStatus(`Camera error: ${err.message}`, "error");
  }
}

function stopCamera() {
  cameraRunning = false;
  if (mediaStream) {
    for (const track of mediaStream.getTracks()) track.stop();
    mediaStream = null;
  }
  webcamVideo.srcObject = null;
  camPlaceholder.classList.remove("hidden");
  startCamBtn.disabled = false;
  stopCamBtn.disabled = true;
  commandBadge.textContent = "IDLE";
  commandBadge.style.color = "#94a3b8";
  telemetryText.textContent = "Hands: 0/2 | Steer: — | FPS: 0";
  if (modelReady) setStatus("Camera stopped.", "ready");
}

function drawSpeedChart(currentCmd) {
  const w = speedChartCanvas.width;
  const h = speedChartCanvas.height;
  chartCtx.clearRect(0, 0, w, h);

  // Subtle horizontal grid lines
  chartCtx.strokeStyle = "rgba(71, 85, 105, 0.35)";
  chartCtx.lineWidth = 1;
  for (const frac of [0.25, 0.5, 0.75]) {
    const gy = h * frac;
    chartCtx.beginPath();
    chartCtx.moveTo(0, gy);
    chartCtx.lineTo(w, gy);
    chartCtx.stroke();
  }

  const lineColor =
    currentCmd === "ACCELERATE"
      ? "#22c55e"
      : currentCmd === "STOP"
      ? "#ef4444"
      : currentCmd === "COAST"
      ? "#f59e0b"
      : "#38bdf8";

  chartCtx.strokeStyle = lineColor;
  chartCtx.lineWidth = 2.5;
  chartCtx.beginPath();
  for (let i = 0; i < speedHistory.length; i++) {
    const x = (i / (speedHistory.length - 1)) * w;
    const y = h - 6 - (speedHistory[i] / MAX_SPEED) * (h - 14);
    if (i === 0) chartCtx.moveTo(x, y);
    else chartCtx.lineTo(x, y);
  }
  chartCtx.stroke();
}

function updateCommandHUD(state) {
  const colors = {
    ACCELERATE: "#22c55e",
    COAST: "#f59e0b",
    STOP: "#ef4444",
    NO_HAND: "#94a3b8"
  };
  const labels = {
    ACCELERATE: "RACE! (THUMB PRESS)",
    COAST: "COASTING",
    STOP: "BRAKE! (THUMB UP)",
    NO_HAND: "NO HAND"
  };
  commandBadge.textContent = labels[state.command] || state.command;
  commandBadge.style.color = colors[state.command] || "#94a3b8";

  const steerTxt = state.handDetected
    ? `${state.steerDirection} (${Math.round(state.steerAngle)}°)`
    : "—";
  telemetryText.textContent = `Hands: ${state.handCount}/2 | Steer: ${steerTxt} | FPS: ${measuredFps.toFixed(1)}`;
}

function gameLoop(now) {
  const dt = (now - lastFrameTime) / 1000;
  lastFrameTime = now;

  let command = "NO_HAND";

  if (cameraRunning && webcamVideo.readyState >= 2) {
    const w = camOverlayCanvas.width;
    const h = camOverlayCanvas.height;

    camCtx.save();
    if (mirrorToggle.checked) {
      camCtx.translate(w, 0);
      camCtx.scale(-1, 1);
    }
    camCtx.drawImage(webcamVideo, 0, 0, w, h);
    camCtx.restore();

    if (webcamVideo.currentTime !== lastVideoTime) {
      lastVideoTime = webcamVideo.currentTime;
      fpsCounter++;
      const elapsed = now - fpsWindowStart;
      if (elapsed >= 500) {
        measuredFps = (fpsCounter * 1000) / elapsed;
        fpsCounter = 0;
        fpsWindowStart = now;
      }
    }

    const state = handController.processCanvas(camOverlayCanvas);
    command = state.command;
    if (state.handDetected && handSteerToggle.checked) {
      game.setSteeringAngle(state.steerAngle);
    }
    handController.drawOverlay(camCtx, w, h, state);
    updateCommandHUD(state);
  } else {
    // Keyboard fallback when camera isn't active
    if (keysHeld.has("ArrowUp") || keysHeld.has("w")) command = "ACCELERATE";
    else if (keysHeld.has("ArrowDown") || keysHeld.has("s")) command = "STOP";
  }

  game.update(dt, command);
  game.render();

  soundEngine.update(game.speed, MAX_SPEED, command);

  speedHistory.push(game.speed);
  if (speedHistory.length > 75) speedHistory.shift();
  drawSpeedChart(command);

  requestAnimationFrame(gameLoop);
}

// Event bindings
startCamBtn.addEventListener("click", startCamera);
stopCamBtn.addEventListener("click", stopCamera);
restartBtn.addEventListener("click", () => {
  soundEngine.unlock();
  game.reset();
  speedHistory.fill(0);
});

modeHighwayBtn.addEventListener("click", () => {
  soundEngine.unlock();
  modeHighwayBtn.classList.add("active");
  modeRaceBtn.classList.remove("active");
  game.setMode("HIGHWAY");
  speedHistory.fill(0);
});

modeRaceBtn.addEventListener("click", () => {
  soundEngine.unlock();
  modeRaceBtn.classList.add("active");
  modeHighwayBtn.classList.remove("active");
  game.setMode("RACE");
  speedHistory.fill(0);
});

soundToggle.addEventListener("change", () => {
  soundEngine.unlock();
  soundEngine.setMuted(!soundToggle.checked);
});

window.addEventListener("keydown", (e) => {
  keysHeld.add(e.key);
  if (e.key === "ArrowLeft" || e.key === "a") game.steerLeft();
  if (e.key === "ArrowRight" || e.key === "d") game.steerRight();
  if (e.key === "r" || e.key === "R") {
    game.reset();
    speedHistory.fill(0);
  }
});
window.addEventListener("keyup", (e) => keysHeld.delete(e.key));

initHandModel();
requestAnimationFrame(gameLoop);
