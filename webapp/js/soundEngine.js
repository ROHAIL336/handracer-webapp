export class WebSoundEngine {
  constructor() {
    this.ctx = null;
    this.muted = false;
    this.started = false;

    this.masterGain = null;
    this.engineOsc1 = null;
    this.engineOsc2 = null;
    this.engineGain = null;

    this.brakeGain = null;
    this.brakeSource = null;

    this.musicTimer = null;
    this.chordIndex = 0;
    this.chords = [
      [220.0, 261.63, 329.63],
      [174.61, 220.0, 261.63],
      [130.81, 196.0, 261.63],
      [196.0, 246.94, 293.66]
    ];
  }

  unlock() {
    const AudioCtx = window.AudioContext || window.webkitAudioContext;
    if (!AudioCtx) return;

    if (!this.ctx) {
      this.ctx = new AudioCtx();
      this.masterGain = this.ctx.createGain();
      this.masterGain.gain.value = this.muted ? 0 : 0.7;
      this.masterGain.connect(this.ctx.destination);

      this._setupEngine();
      this._setupBrakeNoise();
      this._startMusicLoop();
      this.started = true;
    }

    if (this.ctx.state === "suspended") {
      this.ctx.resume().catch(() => {});
    }
  }

  _setupEngine() {
    this.engineGain = this.ctx.createGain();
    this.engineGain.gain.value = 0;

    const filter = this.ctx.createBiquadFilter();
    filter.type = "lowpass";
    filter.frequency.value = 420;

    this.engineOsc1 = this.ctx.createOscillator();
    this.engineOsc1.type = "sawtooth";
    this.engineOsc1.frequency.value = 52;

    this.engineOsc2 = this.ctx.createOscillator();
    this.engineOsc2.type = "triangle";
    this.engineOsc2.frequency.value = 104;

    this.engineOsc1.connect(filter);
    this.engineOsc2.connect(filter);
    filter.connect(this.engineGain);
    this.engineGain.connect(this.masterGain);

    this.engineOsc1.start();
    this.engineOsc2.start();
  }

  _setupBrakeNoise() {
    const bufferSize = this.ctx.sampleRate * 1.5;
    const buffer = this.ctx.createBuffer(1, bufferSize, this.ctx.sampleRate);
    const data = buffer.getChannelData(0);
    let prev = 0;
    for (let i = 0; i < bufferSize; i++) {
      const white = Math.random() * 2 - 1;
      prev = 0.7 * prev + 0.3 * white;
      data[i] = prev;
    }

    this.brakeSource = this.ctx.createBufferSource();
    this.brakeSource.buffer = buffer;
    this.brakeSource.loop = true;

    const bandpass = this.ctx.createBiquadFilter();
    bandpass.type = "bandpass";
    bandpass.frequency.value = 650;
    bandpass.Q.value = 1.4;

    this.brakeGain = this.ctx.createGain();
    this.brakeGain.gain.value = 0;

    this.brakeSource.connect(bandpass);
    bandpass.connect(this.brakeGain);
    this.brakeGain.connect(this.masterGain);
    this.brakeSource.start();
  }

  _startMusicLoop() {
    this.musicTimer = window.setInterval(() => {
      if (!this.ctx || this.ctx.state !== "running" || this.muted) return;
      const chord = this.chords[this.chordIndex % this.chords.length];
      this.chordIndex++;

      const now = this.ctx.currentTime;
      for (let i = 0; i < chord.length; i++) {
        const osc = this.ctx.createOscillator();
        const gain = this.ctx.createGain();
        osc.type = i === 0 ? "triangle" : "sine";
        osc.frequency.value = i === 2 ? chord[i] * 0.5 : chord[i];

        gain.gain.setValueAtTime(0.0001, now);
        gain.gain.linearRampToValueAtTime(0.022, now + 0.08);
        gain.gain.exponentialRampToValueAtTime(0.0001, now + 1.15);

        osc.connect(gain);
        gain.connect(this.masterGain);
        osc.start(now);
        osc.stop(now + 1.2);
      }
    }, 1250);
  }

  setMuted(muted) {
    this.muted = muted;
    if (this.masterGain && this.ctx) {
      this.masterGain.gain.setTargetAtTime(muted ? 0 : 0.7, this.ctx.currentTime, 0.05);
    }
  }

  update(speed, maxSpeed, command) {
    if (!this.ctx || !this.started || this.ctx.state !== "running") return;
    const now = this.ctx.currentTime;
    const speedNorm = Math.min(1, Math.max(0, speed / maxSpeed));
    const isAccel = command === "ACCELERATE";
    const isBrake = command === "STOP" && speed > 4;

    const baseFreq = 48 + 135 * speedNorm + (isAccel ? 18 : 0);
    this.engineOsc1.frequency.setTargetAtTime(baseFreq, now, 0.06);
    this.engineOsc2.frequency.setTargetAtTime(baseFreq * 2, now, 0.06);

    const targetEngineGain =
      speed > 2 || isAccel ? (isAccel ? 0.14 : 0.04 + 0.06 * speedNorm) : 0;
    this.engineGain.gain.setTargetAtTime(targetEngineGain, now, 0.06);

    const targetBrakeGain = isBrake ? 0.22 : 0;
    this.brakeGain.gain.setTargetAtTime(targetBrakeGain, now, 0.04);
  }

  stop() {
    if (this.musicTimer) {
      clearInterval(this.musicTimer);
      this.musicTimer = null;
    }
    if (this.ctx) {
      this.ctx.close().catch(() => {});
      this.ctx = null;
      this.started = false;
    }
  }
}
