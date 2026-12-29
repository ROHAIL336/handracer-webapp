const CANVAS_W = 620;
const CANVAS_H = 540;
const ROAD_LEFT = 110;
const ROAD_RIGHT = 510;
const NUM_LANES = 3;
export const MAX_SPEED = 180;
const RACE_TOTAL_METERS = 1800;
const RACE_LAPS = 3;
const PIXELS_PER_METER = 14;

function shadeHex(hex, factor) {
  const clean = hex.replace("#", "");
  const r = Math.max(0, Math.min(255, Math.round(parseInt(clean.slice(0, 2), 16) * factor)));
  const g = Math.max(0, Math.min(255, Math.round(parseInt(clean.slice(2, 4), 16) * factor)));
  const b = Math.max(0, Math.min(255, Math.round(parseInt(clean.slice(4, 6), 16) * factor)));
  return `rgb(${r}, ${g}, ${b})`;
}

export class WebCarGame {
  constructor(canvas) {
    this.canvas = canvas;
    this.ctx = canvas.getContext("2d");
    this.laneWidth = (ROAD_RIGHT - ROAD_LEFT) / NUM_LANES;
    this.carY = CANVAS_H - 105;

    this.mode = "HIGHWAY";
    this.highScore = Number(localStorage.getItem("handracer_best") || 0);
    this.reset();
  }

  setMode(mode) {
    this.mode = mode === "RACE" ? "RACE" : "HIGHWAY";
    this.reset();
  }

  reset() {
    this.speed = 0;
    this.score = 0;
    this.distanceM = 0;
    this.lives = 3;
    this.gameOver = false;
    this.raceFinished = false;
    this.raceTimeSec = 0;
    this.raceRank = 1;

    this.playerLane = 1;
    this.carX = this._laneCenter(1);
    this.targetCarX = this.carX;
    this.steerDirection = "CENTER";
    this.steerAngle = 0;
    this.lastCommand = "NO_HAND";

    this.roadScroll = 0;
    this.treeOffsets = [0, 110, 220, 330, 440, 550];
    this.trafficCars = [];
    this.trafficSpawnTimer = 1.6;

    this.signalState = "GREEN";
    this.signalTimer = 6.5;
    this.stopLineY = null;
    this.stopLineResolved = false;

    this.rivals = [
      { number: "01", lane: 0, distanceM: 14, baseSpeed: 118, currentSpeed: 118, color: "#06b6d4", laneTimer: 2.0 },
      { number: "02", lane: 2, distanceM: 26, baseSpeed: 128, currentSpeed: 128, color: "#f59e0b", laneTimer: 2.6 },
      { number: "03", lane: 1, distanceM: 38, baseSpeed: 136, currentSpeed: 136, color: "#a855f7", laneTimer: 3.2 }
    ];
    this.bumpCooldown = 0;

    this.bannerText =
      this.mode === "RACE"
        ? "RACE: 2-Hand Steer | Thumb Press=RACE | Thumb Up=BRAKE"
        : "2-Hand Steer | Thumb Press=RACE | Thumb Up=BRAKE";
    this.bannerColor = "#38bdf8";
    this.bannerTimer = 3.2;
    this.hitFlashTimer = 0;
  }

  _laneCenter(lane) {
    const clamped = Math.max(0, Math.min(NUM_LANES - 1, lane));
    return ROAD_LEFT + this.laneWidth * (clamped + 0.5);
  }

  steerLeft() {
    if (this.gameOver || this.raceFinished) return;
    this.playerLane = Math.max(0, this.playerLane - 1);
    this.targetCarX = this._laneCenter(this.playerLane);
    this.steerDirection = "LEFT";
    this.steerAngle = this.playerLane === 0 ? -35 : 0;
  }

  steerRight() {
    if (this.gameOver || this.raceFinished) return;
    this.playerLane = Math.min(NUM_LANES - 1, this.playerLane + 1);
    this.targetCarX = this._laneCenter(this.playerLane);
    this.steerDirection = "RIGHT";
    this.steerAngle = this.playerLane === 2 ? 35 : 0;
  }

  setSteeringAngle(angleDeg, maxWheelDeg = 42) {
    if (this.gameOver || this.raceFinished) return;
    const clamped = Math.max(-maxWheelDeg, Math.min(maxWheelDeg, angleDeg));
    this.steerAngle = clamped;
    const norm = (clamped + maxWheelDeg) / (2 * maxWheelDeg);
    const minX = ROAD_LEFT + 32;
    const maxX = ROAD_RIGHT - 32;
    this.targetCarX = minX + norm * (maxX - minX);

    const relLane = Math.floor((this.targetCarX - ROAD_LEFT) / this.laneWidth);
    this.playerLane = Math.max(0, Math.min(NUM_LANES - 1, relLane));

    if (clamped < -7) this.steerDirection = "LEFT";
    else if (clamped > 7) this.steerDirection = "RIGHT";
    else this.steerDirection = "CENTER";
  }

  update(dt, command) {
    dt = Math.max(0.004, Math.min(0.08, dt));
    this.lastCommand = command;

    if (this.gameOver || this.raceFinished) {
      this.speed = Math.max(0, this.speed - 130 * dt);
      return;
    }

    if (this.bannerTimer > 0) this.bannerTimer = Math.max(0, this.bannerTimer - dt);
    if (this.hitFlashTimer > 0) this.hitFlashTimer = Math.max(0, this.hitFlashTimer - dt);
    if (this.bumpCooldown > 0) this.bumpCooldown = Math.max(0, this.bumpCooldown - dt);

    if (command === "ACCELERATE") {
      this.speed = Math.min(MAX_SPEED, this.speed + 92 * dt);
    } else if (command === "STOP") {
      this.speed = Math.max(0, this.speed - 210 * dt);
    } else {
      this.speed = Math.max(0, this.speed - 22 * dt);
    }

    this.carX += (this.targetCarX - this.carX) * Math.min(1, 14 * dt);

    const pixelsPerSec = this.speed * 4.2;
    this.roadScroll = (this.roadScroll + pixelsPerSec * dt) % 60;
    this.treeOffsets = this.treeOffsets.map(
      (y) => (y + pixelsPerSec * dt) % (CANVAS_H + 80)
    );

    this.distanceM += this.speed * dt * 0.28;
    if (this.speed > 10) {
      this.score += Math.max(0, Math.round(this.speed * dt * 0.14));
      if (this.score > this.highScore) {
        this.highScore = this.score;
        localStorage.setItem("handracer_best", String(this.highScore));
      }
    }

    if (this.mode === "RACE") {
      this._updateRace(dt);
    } else {
      this._updateSignal(dt, pixelsPerSec);
      this._updateTraffic(dt, pixelsPerSec);
    }
  }

  _updateRace(dt) {
    this.raceTimeSec += dt;

    for (const rival of this.rivals) {
      rival.laneTimer -= dt;
      if (rival.laneTimer <= 0) {
        rival.laneTimer = 2 + Math.random() * 2;
        rival.currentSpeed = Math.max(
          85,
          Math.min(156, rival.baseSpeed + (Math.random() * 28 - 14))
        );
        if (Math.random() < 0.45) {
          const step = Math.random() < 0.5 ? -1 : 1;
          const candidate = Math.max(0, Math.min(NUM_LANES - 1, rival.lane + step));
          if (Math.abs(rival.distanceM - this.distanceM) > 8 || candidate !== this.playerLane) {
            rival.lane = candidate;
          }
        }
      }

      rival.distanceM += rival.currentSpeed * dt * 0.28;
      const rivalY = this.carY - (rival.distanceM - this.distanceM) * PIXELS_PER_METER;
      const rivalX = this._laneCenter(rival.lane);

      if (
        this.bumpCooldown <= 0 &&
        Math.abs(rivalX - this.carX) < 38 &&
        Math.abs(rivalY - this.carY) < 62
      ) {
        this.bumpCooldown = 0.8;
        this.speed *= 0.65;
        this.hitFlashTimer = 0.25;
        this.bannerText = `BUMPED RIVAL #${rival.number}! Steer or Brake`;
        this.bannerColor = "#f59e0b";
        this.bannerTimer = 1.6;
      }
    }

    const aheadCount = this.rivals.filter((r) => r.distanceM > this.distanceM).length;
    this.raceRank = aheadCount + 1;

    if (this.distanceM >= RACE_TOTAL_METERS) {
      this.raceFinished = true;
      const bonus = { 1: 500, 2: 300, 3: 150, 4: 50 }[this.raceRank] || 50;
      this.score += bonus;
      if (this.score > this.highScore) {
        this.highScore = this.score;
        localStorage.setItem("handracer_best", String(this.highScore));
      }
    }
  }

  _updateSignal(dt, pixelsPerSec) {
    this.signalTimer -= dt;

    if (this.signalState === "GREEN" && this.signalTimer <= 0) {
      this.signalState = "YELLOW";
      this.signalTimer = 2.4;
      this.bannerText = "YELLOW LIGHT! Prepare Thumb Up (BRAKE)";
      this.bannerColor = "#fbbf24";
      this.bannerTimer = 2.4;
    } else if (this.signalState === "YELLOW" && this.signalTimer <= 0) {
      this.signalState = "RED";
      this.signalTimer = 4.2;
      this.stopLineY = -20;
      this.stopLineResolved = false;
      this.bannerText = "RED LIGHT! THUMB UP TO BRAKE!";
      this.bannerColor = "#ef4444";
      this.bannerTimer = 3.5;
    } else if (this.signalState === "RED") {
      if (this.stopLineY !== null) {
        this.stopLineY += pixelsPerSec * dt;
        if (
          !this.stopLineResolved &&
          this.stopLineY >= this.carY - 130 &&
          this.stopLineY <= this.carY - 10 &&
          this.speed <= 22
        ) {
          this.stopLineResolved = true;
          this.score += 50;
          if (this.score > this.highScore) {
            this.highScore = this.score;
            localStorage.setItem("handracer_best", String(this.highScore));
          }
          this.bannerText = "SAFE BRAKE! +50 Points";
          this.bannerColor = "#22c55e";
          this.bannerTimer = 2.0;
        } else if (!this.stopLineResolved && this.stopLineY > this.carY + 15) {
          this.stopLineResolved = true;
          if (this.speed > 28) this._triggerPenalty("RAN RED LIGHT! -1 Life");
        }
      }

      if (this.signalTimer <= 0) {
        this.signalState = "GREEN";
        this.signalTimer = 6 + Math.random() * 3;
        this.stopLineY = null;
        this.stopLineResolved = false;
        this.bannerText = "GREEN LIGHT! PRESS THUMB TO RACE!";
        this.bannerColor = "#22c55e";
        this.bannerTimer = 2.2;
      }
    }
  }

  _updateTraffic(dt, playerPixelsSec) {
    this.trafficSpawnTimer -= dt;
    if (this.trafficSpawnTimer <= 0 && this.speed > 25) {
      this.trafficSpawnTimer = 1.5 + Math.random() * 1.1;
      const blockedTop = new Set(
        this.trafficCars.filter((c) => c.y < 140).map((c) => c.lane)
      );
      const available = [0, 1, 2].filter((l) => !blockedTop.has(l));
      if (available.length > 0 && blockedTop.size < NUM_LANES - 1) {
        const colors = ["#3b82f6", "#f59e0b", "#a855f7", "#ec4899", "#14b8a6"];
        this.trafficCars.push({
          lane: available[Math.floor(Math.random() * available.length)],
          y: -70,
          speed: 35 + Math.random() * 40,
          color: colors[Math.floor(Math.random() * colors.length)]
        });
      }
    }

    const next = [];
    for (const npc of this.trafficCars) {
      npc.y += (playerPixelsSec - npc.speed * 3) * dt;
      const npcX = this._laneCenter(npc.lane);
      if (Math.abs(npcX - this.carX) < 38 && Math.abs(npc.y - this.carY) < 62) {
        this._triggerPenalty("COLLISION! -1 Life");
        continue;
      }
      if (npc.y >= -120 && npc.y <= CANVAS_H + 120) next.push(npc);
    }
    this.trafficCars = next;
  }

  _triggerPenalty(reason) {
    this.lives -= 1;
    this.speed = Math.min(this.speed, 30);
    this.hitFlashTimer = 0.45;
    this.bannerText = reason;
    this.bannerColor = "#ef4444";
    this.bannerTimer = 2.2;
    if (this.lives <= 0) {
      this.lives = 0;
      this.gameOver = true;
    }
  }

  render() {
    const ctx = this.ctx;
    ctx.clearRect(0, 0, CANVAS_W, CANVAS_H);

    // Grass / crash flash background
    ctx.fillStyle = this.hitFlashTimer > 0 ? "#7f1d1d" : "#14532d";
    ctx.fillRect(0, 0, CANVAS_W, CANVAS_H);

    // Layered trees
    for (const ty of this.treeOffsets) {
      const yPos = ty - 40;
      for (const tx of [45, CANVAS_W - 45]) {
        ctx.fillStyle = "rgba(10, 46, 26, 0.7)";
        ctx.beginPath();
        ctx.arc(tx + 4, yPos + 5, 22, 0, Math.PI * 2);
        ctx.fill();

        ctx.fillStyle = "#15803d";
        ctx.strokeStyle = "#22c55e";
        ctx.lineWidth = 2;
        ctx.beginPath();
        ctx.arc(tx, yPos, 22, 0, Math.PI * 2);
        ctx.fill();
        ctx.stroke();

        ctx.fillStyle = "#22c55e";
        ctx.beginPath();
        ctx.arc(tx - 5, yPos - 6, 9, 0, Math.PI * 2);
        ctx.fill();
      }
    }

    // Asphalt highway
    ctx.fillStyle = "#1e2430";
    ctx.fillRect(ROAD_LEFT, 0, ROAD_RIGHT - ROAD_LEFT, CANVAS_H);

    ctx.strokeStyle = "#cbd5e1";
    ctx.lineWidth = 4;
    ctx.strokeRect(ROAD_LEFT, -4, ROAD_RIGHT - ROAD_LEFT, CANVAS_H + 8);

    ctx.strokeStyle = "#f59e0b";
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.moveTo(ROAD_LEFT + 10, 0);
    ctx.lineTo(ROAD_LEFT + 10, CANVAS_H);
    ctx.moveTo(ROAD_RIGHT - 10, 0);
    ctx.lineTo(ROAD_RIGHT - 10, CANVAS_H);
    ctx.stroke();

    // Racing curbs
    if (this.mode === "RACE") {
      let y = -60 + this.roadScroll;
      let idx = 0;
      while (y < CANVAS_H) {
        ctx.fillStyle = idx % 2 === 0 ? "#ef4444" : "#f8fafc";
        ctx.fillRect(ROAD_LEFT - 8, y, 8, 30);
        ctx.fillRect(ROAD_RIGHT, y, 8, 30);
        y += 30;
        idx++;
      }
    }

    // Dashed lane dividers
    ctx.fillStyle = "#e5e7eb";
    for (const laneIdx of [1, 2]) {
      const lx = ROAD_LEFT + laneIdx * this.laneWidth;
      let y = -60 + this.roadScroll;
      while (y < CANVAS_H) {
        ctx.fillRect(lx - 3, y, 6, 32);
        y += 60;
      }
    }

    if (this.mode === "RACE") {
      this._renderRaceElements(ctx);
    } else {
      this._renderHighwayElements(ctx);
    }

    // Player supercar
    this._drawSupercar(ctx, this.carX, this.carY, "#dc2626", true, "");

    // HUD
    this._drawHUD(ctx);
  }

  _renderHighwayElements(ctx) {
    if (this.stopLineY !== null && this.stopLineY >= -30 && this.stopLineY <= CANVAS_H + 30) {
      ctx.fillStyle = "#ef4444";
      ctx.strokeStyle = "#fca5a5";
      ctx.lineWidth = 2;
      ctx.fillRect(ROAD_LEFT + 4, this.stopLineY - 6, ROAD_RIGHT - ROAD_LEFT - 8, 12);
      ctx.strokeRect(ROAD_LEFT + 4, this.stopLineY - 6, ROAD_RIGHT - ROAD_LEFT - 8, 12);

      ctx.fillStyle = "#fca5a5";
      ctx.font = "bold 11px Segoe UI, sans-serif";
      ctx.textAlign = "center";
      ctx.fillText("STOP LINE (THUMB UP)", (ROAD_LEFT + ROAD_RIGHT) / 2, this.stopLineY - 12);
      ctx.textAlign = "left";
    }

    for (const npc of this.trafficCars) {
      this._drawSupercar(ctx, this._laneCenter(npc.lane), npc.y, npc.color, false, "");
    }
  }

  _renderRaceElements(ctx) {
    const finishY = this.carY - (RACE_TOTAL_METERS - this.distanceM) * PIXELS_PER_METER;
    if (finishY >= -40 && finishY <= CANVAS_H + 40) {
      const sqW = 20;
      const cols = Math.floor((ROAD_RIGHT - ROAD_LEFT) / sqW);
      for (let row = 0; row < 2; row++) {
        for (let col = 0; col < cols; col++) {
          ctx.fillStyle = (row + col) % 2 === 0 ? "#ffffff" : "#111827";
          ctx.fillRect(ROAD_LEFT + col * sqW, finishY - 16 + row * 16, sqW, 16);
        }
      }
      ctx.fillStyle = "#facc15";
      ctx.font = "bold 13px Segoe UI, sans-serif";
      ctx.textAlign = "center";
      ctx.fillText("FINISH LINE", (ROAD_LEFT + ROAD_RIGHT) / 2, finishY - 24);
      ctx.textAlign = "left";
    }

    for (const rival of this.rivals) {
      const ry = this.carY - (rival.distanceM - this.distanceM) * PIXELS_PER_METER;
      if (ry >= -80 && ry <= CANVAS_H + 80) {
        this._drawSupercar(ctx, this._laneCenter(rival.lane), ry, rival.color, false, rival.number);
      }
    }
  }

  _drawSupercar(ctx, cx, cy, bodyColor, isPlayer, badge) {
    const dark = shadeHex(bodyColor, 0.65);
    const bright = shadeHex(bodyColor, 1.25);
    const w = 23;
    const h = 44;

    ctx.save();
    ctx.translate(cx, cy);

    // Subtle steering lean on player car
    if (isPlayer) {
      ctx.rotate((this.steerAngle * 0.12 * Math.PI) / 180);
    }

    // 1. Soft ground shadow
    ctx.fillStyle = "rgba(5, 8, 18, 0.55)";
    ctx.beginPath();
    ctx.ellipse(3, 5, 25, 46, 0, 0, Math.PI * 2);
    ctx.fill();

    // 2. Volumetric headlight beams
    if (isPlayer && this.speed > 4) {
      const beamLen = 65 + Math.min(60, this.speed * 0.35);
      for (const hx of [-13, 13]) {
        const grad = ctx.createLinearGradient(hx, -h + 4, hx, -h - beamLen);
        grad.addColorStop(0, "rgba(254, 240, 138, 0.45)");
        grad.addColorStop(1, "rgba(254, 240, 138, 0)");
        ctx.fillStyle = grad;
        ctx.beginPath();
        ctx.moveTo(hx - 4, -h + 4);
        ctx.lineTo(hx - 20, -h - beamLen);
        ctx.lineTo(hx + 20, -h - beamLen);
        ctx.lineTo(hx + 4, -h + 4);
        ctx.closePath();
        ctx.fill();
      }
    }

    // 3. Exhaust flames when accelerating
    if (isPlayer && this.lastCommand === "ACCELERATE" && this.speed > 5) {
      const flameLen = 14 + (this.roadScroll % 9);
      for (const ex of [-9, 9]) {
        ctx.fillStyle = "#38bdf8";
        ctx.beginPath();
        ctx.moveTo(ex - 3.5, h);
        ctx.lineTo(ex + 3.5, h);
        ctx.lineTo(ex, h + flameLen);
        ctx.closePath();
        ctx.fill();

        ctx.fillStyle = "#fbbf24";
        ctx.beginPath();
        ctx.moveTo(ex - 2, h);
        ctx.lineTo(ex + 2, h);
        ctx.lineTo(ex, h + flameLen * 0.6);
        ctx.closePath();
        ctx.fill();
      }
    }

    // 4. Wide racing tires
    ctx.fillStyle = "#090d16";
    ctx.strokeStyle = "#334155";
    ctx.lineWidth = 1;
    for (const [wx, wy] of [[-w - 2, -28], [w - 4, -28], [-w - 2, 13], [w - 4, 13]]) {
      ctx.fillRect(wx, wy, 6, 15);
      ctx.strokeRect(wx, wy, 6, 15);
    }

    // 5. Carbon front splitter
    ctx.fillStyle = "#111827";
    ctx.beginPath();
    ctx.moveTo(-17, -h + 4);
    ctx.lineTo(-10, -h - 3);
    ctx.lineTo(10, -h - 3);
    ctx.lineTo(17, -h + 4);
    ctx.closePath();
    ctx.fill();

    // 6. Sculpted aerodynamic supercar body with metallic gradient
    const bodyGrad = ctx.createLinearGradient(-w, 0, w, 0);
    bodyGrad.addColorStop(0, dark);
    bodyGrad.addColorStop(0.5, bright);
    bodyGrad.addColorStop(1, dark);

    ctx.fillStyle = bodyGrad;
    ctx.strokeStyle = isPlayer ? "#e2e8f0" : "#94a3b8";
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    ctx.moveTo(-13, -h + 2);
    ctx.quadraticCurveTo(0, -h - 2, 13, -h + 2);
    ctx.quadraticCurveTo(22, -22, 20, -4);
    ctx.quadraticCurveTo(24, 18, 19, h - 2);
    ctx.lineTo(-19, h - 2);
    ctx.quadraticCurveTo(-24, 18, -20, -4);
    ctx.quadraticCurveTo(-22, -22, -13, -h + 2);
    ctx.closePath();
    ctx.fill();
    ctx.stroke();

    // Dual racing stripes
    if (isPlayer || this.mode === "RACE") {
      ctx.fillStyle = "rgba(248, 250, 252, 0.9)";
      ctx.fillRect(-5, -h + 5, 3, h * 2 - 12);
      ctx.fillRect(2, -h + 5, 3, h * 2 - 12);
    }

    // Hood intake vent
    ctx.fillStyle = "#0f172a";
    ctx.beginPath();
    ctx.moveTo(-6, -30);
    ctx.lineTo(6, -30);
    ctx.lineTo(4, -23);
    ctx.lineTo(-4, -23);
    ctx.closePath();
    ctx.fill();

    // 7. Side mirrors
    ctx.fillStyle = bodyColor;
    ctx.fillRect(-26, -14, 7, 5);
    ctx.fillRect(19, -14, 7, 5);

    // 8. Wraparound tinted glass cockpit
    ctx.fillStyle = "#0f172a";
    ctx.strokeStyle = "#64748b";
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(-12, -19);
    ctx.quadraticCurveTo(0, -24, 12, -19);
    ctx.lineTo(14, 18);
    ctx.lineTo(-14, 18);
    ctx.closePath();
    ctx.fill();
    ctx.stroke();

    // Glass glare reflection
    ctx.strokeStyle = "rgba(125, 211, 252, 0.7)";
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.moveTo(-9, -16);
    ctx.lineTo(-2, -7);
    ctx.stroke();

    // Roof panel
    ctx.fillStyle = bodyColor;
    ctx.fillRect(-9, -5, 18, 17);

    // Rear engine louvres
    ctx.strokeStyle = "#0f172a";
    ctx.lineWidth = 2;
    for (const vy of [22, 26, 30]) {
      ctx.beginPath();
      ctx.moveTo(-8, vy);
      ctx.lineTo(8, vy);
      ctx.stroke();
    }

    if (badge) {
      ctx.fillStyle = "#ffffff";
      ctx.font = "bold 9px Segoe UI, sans-serif";
      ctx.textAlign = "center";
      ctx.fillText(badge, 0, 6);
      ctx.textAlign = "left";
    }

    // 9. Carbon GT rear wing
    ctx.fillStyle = "#0f172a";
    ctx.strokeStyle = "#94a3b8";
    ctx.lineWidth = 1;
    ctx.fillRect(-21, h - 5, 42, 6);
    ctx.strokeRect(-21, h - 5, 42, 6);

    // 10. Sharp LED headlights
    ctx.fillStyle = "#fef08a";
    ctx.fillRect(-15, -h + 5, 5, 4);
    ctx.fillRect(10, -h + 5, 5, 4);

    // Turn signals on player car
    if (isPlayer && this.steerDirection === "LEFT") {
      ctx.fillStyle = "#f59e0b";
      ctx.beginPath();
      ctx.arc(-18, -h + 9, 3, 0, Math.PI * 2);
      ctx.fill();
    } else if (isPlayer && this.steerDirection === "RIGHT") {
      ctx.fillStyle = "#f59e0b";
      ctx.beginPath();
      ctx.arc(18, -h + 9, 3, 0, Math.PI * 2);
      ctx.fill();
    }

    // 11. LED Brake taillight bar + red glow
    const isBraking = isPlayer && this.lastCommand === "STOP" && this.speed > 1;
    ctx.save();
    if (isBraking) {
      ctx.shadowColor = "#ff1a1a";
      ctx.shadowBlur = 14;
      ctx.fillStyle = "#ff1a1a";
    } else {
      ctx.fillStyle = "#7f1d1d";
    }
    ctx.fillRect(-16, h - 4, 10, 3);
    ctx.fillRect(6, h - 4, 10, 3);
    ctx.restore();

    ctx.restore();
  }

  _drawHUD(ctx) {
    // Top bar
    ctx.fillStyle = "rgba(15, 23, 42, 0.92)";
    ctx.strokeStyle = "#334155";
    ctx.lineWidth = 2;
    ctx.fillRect(12, 10, CANVAS_W - 24, 42);
    ctx.strokeRect(12, 10, CANVAS_W - 24, 42);

    ctx.font = "bold 13px Segoe UI, sans-serif";
    if (this.mode === "RACE") {
      const lap = Math.min(RACE_LAPS, Math.floor(this.distanceM / (RACE_TOTAL_METERS / RACE_LAPS)) + 1);
      const pct = Math.min(100, Math.floor((this.distanceM / RACE_TOTAL_METERS) * 100));
      ctx.fillStyle = "#facc15";
      ctx.fillText(`RACE POS: ${this.raceRank}/4   |   LAP: ${lap}/${RACE_LAPS}   |   ${pct}%`, 24, 36);
      ctx.fillStyle = "#38bdf8";
      ctx.textAlign = "right";
      ctx.fillText(`TIME: ${this.raceTimeSec.toFixed(1)}s`, CANVAS_W - 24, 36);
      ctx.textAlign = "left";
    } else {
      const hearts = "♥ ".repeat(this.lives) + "♡ ".repeat(3 - this.lives);
      ctx.fillStyle = "#f8fafc";
      ctx.fillText(`SCORE: ${this.score}   |   BEST: ${this.highScore}   |   DIST: ${Math.floor(this.distanceM)}m`, 24, 36);
      ctx.fillStyle = "#f87171";
      ctx.textAlign = "right";
      ctx.fillText(`LIVES: ${hearts.trim()}`, CANVAS_W - 24, 36);
      ctx.textAlign = "left";

      // Traffic signal widget
      const sx = CANVAS_W - 55;
      const sy = 118;
      ctx.fillStyle = "#0f172a";
      ctx.strokeStyle = "#475569";
      ctx.fillRect(sx - 24, sy - 52, 48, 104);
      ctx.strokeRect(sx - 24, sy - 52, 48, 104);
      const lights = [
        ["RED", "#ef4444", "#450a0a"],
        ["YELLOW", "#facc15", "#422006"],
        ["GREEN", "#22c55e", "#052e16"]
      ];
      lights.forEach(([name, activeCol, dimCol], i) => {
        ctx.fillStyle = this.signalState === name ? activeCol : dimCol;
        ctx.beginPath();
        ctx.arc(sx, sy - 30 + i * 30, 11, 0, Math.PI * 2);
        ctx.fill();
      });
    }

    // Bottom-left Speedometer & Pedals
    ctx.fillStyle = "rgba(15, 23, 42, 0.92)";
    ctx.strokeStyle = "#334155";
    ctx.fillRect(12, CANVAS_H - 114, 188, 102);
    ctx.strokeRect(12, CANVAS_H - 114, 188, 102);

    ctx.fillStyle = "#38bdf8";
    ctx.font = "bold 22px Segoe UI, sans-serif";
    ctx.fillText(`${Math.floor(this.speed)} km/h`, 24, CANVAS_H - 84);

    ctx.fillStyle = "#fbbf24";
    ctx.font = "bold 12px Segoe UI, sans-serif";
    const steerTxt = this.steerDirection === "LEFT" ? "< LEFT" : this.steerDirection === "RIGHT" ? "RIGHT >" : "CENTER";
    ctx.fillText(`STEER: ${steerTxt}`, 24, CANVAS_H - 58);

    const pedals = [
      [22, 74, "RACE", this.lastCommand === "ACCELERATE", "#16a34a", "#22c55e"],
      [80, 132, "COAST", this.lastCommand === "COAST", "#d97706", "#fbbf24"],
      [138, 190, "BRAKE", this.lastCommand === "STOP", "#dc2626", "#ef4444"]
    ];
    for (const [x1, x2, label, active, onCol, border] of pedals) {
      ctx.fillStyle = active ? onCol : "#1e293b";
      ctx.strokeStyle = border;
      ctx.lineWidth = 1;
      ctx.fillRect(x1, CANVAS_H - 44, x2 - x1, 22);
      ctx.strokeRect(x1, CANVAS_H - 44, x2 - x1, 22);
      ctx.fillStyle = "#ffffff";
      ctx.font = "bold 10px Segoe UI, sans-serif";
      ctx.textAlign = "center";
      ctx.fillText(label, (x1 + x2) / 2, CANVAS_H - 29);
    }
    ctx.textAlign = "left";

    // Rotating steering wheel widget (bottom-right)
    this._drawSteeringWheel(ctx, CANVAS_W - 58, CANVAS_H - 58);

    // Event banner
    if (this.bannerTimer > 0) {
      ctx.fillStyle = "rgba(15, 23, 42, 0.92)";
      ctx.strokeStyle = this.bannerColor;
      ctx.lineWidth = 2;
      ctx.fillRect(125, 62, CANVAS_W - 250, 30);
      ctx.strokeRect(125, 62, CANVAS_W - 250, 30);
      ctx.fillStyle = this.bannerColor;
      ctx.font = "bold 12px Segoe UI, sans-serif";
      ctx.textAlign = "center";
      ctx.fillText(this.bannerText, CANVAS_W / 2, 81);
      ctx.textAlign = "left";
    }

    // End screens
    if (this.raceFinished) {
      const ordinal = { 1: "1st PLACE!", 2: "2nd PLACE!", 3: "3rd PLACE!", 4: "4th PLACE" }[this.raceRank] || "FINISHED!";
      const boxCol = this.raceRank === 1 ? "#22c55e" : "#38bdf8";
      ctx.fillStyle = "rgba(15, 23, 42, 0.95)";
      ctx.strokeStyle = boxCol;
      ctx.lineWidth = 3;
      ctx.fillRect(120, 185, CANVAS_W - 240, 160);
      ctx.strokeRect(120, 185, CANVAS_W - 240, 160);

      ctx.textAlign = "center";
      ctx.fillStyle = boxCol;
      ctx.font = "bold 22px Segoe UI, sans-serif";
      ctx.fillText(`RACE COMPLETE — ${ordinal}`, CANVAS_W / 2, 228);
      ctx.fillStyle = "#f8fafc";
      ctx.font = "bold 15px Segoe UI, sans-serif";
      ctx.fillText(`Time: ${this.raceTimeSec.toFixed(1)}s   |   Score: ${this.score}`, CANVAS_W / 2, 268);
      ctx.fillStyle = "#94a3b8";
      ctx.font = "12px Segoe UI, sans-serif";
      ctx.fillText("Click 'Restart' (or press R) to race again!", CANVAS_W / 2, 308);
      ctx.textAlign = "left";
    } else if (this.gameOver) {
      ctx.fillStyle = "rgba(15, 23, 42, 0.95)";
      ctx.strokeStyle = "#ef4444";
      ctx.lineWidth = 3;
      ctx.fillRect(130, 190, CANVAS_W - 260, 150);
      ctx.strokeRect(130, 190, CANVAS_W - 260, 150);

      ctx.textAlign = "center";
      ctx.fillStyle = "#ef4444";
      ctx.font = "bold 26px Segoe UI, sans-serif";
      ctx.fillText("GAME OVER", CANVAS_W / 2, 234);
      ctx.fillStyle = "#f8fafc";
      ctx.font = "bold 15px Segoe UI, sans-serif";
      ctx.fillText(`Final Score: ${this.score}   |   Distance: ${Math.floor(this.distanceM)}m`, CANVAS_W / 2, 274);
      ctx.fillStyle = "#94a3b8";
      ctx.font = "12px Segoe UI, sans-serif";
      ctx.fillText("Click 'Restart' (or press R) to play again.", CANVAS_W / 2, 310);
      ctx.textAlign = "left";
    }
  }

  _drawSteeringWheel(ctx, wx, wy) {
    const r = 36;
    ctx.save();
    ctx.translate(wx, wy);

    ctx.fillStyle = "rgba(15, 23, 42, 0.92)";
    ctx.strokeStyle = "#334155";
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.arc(0, 0, r + 6, 0, Math.PI * 2);
    ctx.fill();
    ctx.stroke();

    ctx.rotate((this.steerAngle * Math.PI) / 180);

    // Outer rim
    ctx.strokeStyle = "#e2e8f0";
    ctx.lineWidth = 6;
    ctx.beginPath();
    ctx.arc(0, 0, r, 0, Math.PI * 2);
    ctx.stroke();

    // Three spokes
    ctx.strokeStyle = "#94a3b8";
    ctx.lineWidth = 4;
    for (const deg of [-90, 30, 150]) {
      const rad = (deg * Math.PI) / 180;
      ctx.beginPath();
      ctx.moveTo(0, 0);
      ctx.lineTo((r - 2) * Math.cos(rad), (r - 2) * Math.sin(rad));
      ctx.stroke();
    }

    // Top-center red racing stripe
    ctx.fillStyle = "#ef4444";
    ctx.beginPath();
    ctx.arc(0, -r, 4.5, 0, Math.PI * 2);
    ctx.fill();

    // Center hub
    ctx.fillStyle = "#1e293b";
    ctx.strokeStyle = "#ef4444";
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.arc(0, 0, 10, 0, Math.PI * 2);
    ctx.fill();
    ctx.stroke();

    ctx.restore();
  }
}
