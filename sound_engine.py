"""Real-time synthesized audio engine for the hand-controlled car game.

Mixes three lightweight layers locally using NumPy + sounddevice:
1. Subtle background music loop (low volume)
2. Dynamic engine / acceleration hum tied to car speed and GAS input
3. Soft tire/pad deceleration sound when slowing down or braking to a stop
"""

import threading
from typing import Optional

import numpy as np

try:
    import sounddevice as sd
except Exception:  # noqa: BLE001
    sd = None


class SoundEngine:
    """Thread-safe real-time audio synthesizer for driving & music."""

    SAMPLE_RATE = 22050
    BLOCK_SIZE = 1024

    # Gentle 4-chord synthwave arpeggio frequencies (Hz): Am - F - C - G
    CHORD_NOTES = (
        (220.0, 261.63, 329.63),
        (174.61, 220.0, 261.63),
        (130.81, 196.0, 261.63),
        (196.0, 246.94, 293.66),
    )

    def __init__(self) -> None:
        self._stream: Optional["sd.OutputStream"] = None
        self._lock = threading.Lock()
        self._muted = False
        self._running = False
        self.available = sd is not None

        # Live game state inputs
        self._target_speed = 0.0
        self._max_speed = 180.0
        self._command = "NO_HAND"

        # Continuous phase accumulators (prevent audio clicks between blocks)
        self._engine_phase = 0.0
        self._music_sample_idx = 0
        self._smooth_speed = 0.0
        self._smooth_engine_gain = 0.0
        self._smooth_brake_gain = 0.0
        self._prev_noise = 0.0

    @property
    def muted(self) -> bool:
        return self._muted

    def set_muted(self, muted: bool) -> None:
        with self._lock:
            self._muted = muted

    def set_state(self, speed: float, max_speed: float, command: str) -> None:
        """Update current car telemetry used by the audio callback."""
        with self._lock:
            self._target_speed = max(0.0, float(speed))
            self._max_speed = max(1.0, float(max_speed))
            self._command = command

    def start(self) -> None:
        """Open and start the sounddevice output stream if available."""
        if not self.available or self._running:
            return
        try:
            self._stream = sd.OutputStream(
                samplerate=self.SAMPLE_RATE,
                channels=1,
                blocksize=self.BLOCK_SIZE,
                dtype="float32",
                callback=self._audio_callback,
            )
            self._stream.start()
            self._running = True
        except Exception:  # noqa: BLE001
            self.available = False
            self._running = False
            self._stream = None

    def stop(self) -> None:
        """Stop and close the audio output stream cleanly."""
        self._running = False
        if self._stream is not None:
            try:
                self._stream.stop()
                self._stream.close()
            except Exception:  # noqa: BLE001
                pass
            self._stream = None

    def _audio_callback(self, outdata, frames: int, _time_info, _status) -> None:
        with self._lock:
            muted = self._muted
            target_speed = self._target_speed
            max_speed = self._max_speed
            command = self._command

        if muted:
            outdata.fill(0.0)
            return

        speed_norm = min(1.0, target_speed / max_speed)
        self._smooth_speed = 0.85 * self._smooth_speed + 0.15 * speed_norm

        # 1. Background music (subtle low volume)
        idx = np.arange(frames, dtype=np.float64) + self._music_sample_idx
        t_music = idx / self.SAMPLE_RATE
        self._music_sample_idx += frames

        chord_duration = 2.0  # seconds per chord
        chord_idx = int((t_music[0] // chord_duration) % len(self.CHORD_NOTES))
        f1, f2, f3 = self.CHORD_NOTES[chord_idx]

        # Gentle pulse envelope every 0.5s
        beat_pos = (t_music % 0.5) / 0.5
        pulse = 0.55 + 0.45 * np.exp(-3.5 * beat_pos)
        music = (
            0.5 * np.sin(2.0 * np.pi * f1 * t_music)
            + 0.3 * np.sin(2.0 * np.pi * f2 * t_music)
            + 0.25 * np.sin(2.0 * np.pi * (f3 * 0.5) * t_music)
        ) * pulse * 0.045

        # 2. Car engine / acceleration sound
        is_accel = command == "ACCELERATE"
        desired_engine_gain = 0.0
        if target_speed > 2.0 or is_accel:
            desired_engine_gain = 0.15 if is_accel else (0.04 + 0.07 * self._smooth_speed)
        self._smooth_engine_gain = 0.88 * self._smooth_engine_gain + 0.12 * desired_engine_gain

        base_freq = 48.0 + 135.0 * self._smooth_speed + (16.0 if is_accel else 0.0)
        phase_inc = 2.0 * np.pi * base_freq / self.SAMPLE_RATE
        phases = self._engine_phase + phase_inc * np.arange(1, frames + 1, dtype=np.float64)
        self._engine_phase = float(phases[-1] % (2.0 * np.pi))

        engine = (
            0.65 * np.sin(phases)
            + 0.25 * np.sin(2.0 * phases)
            + 0.10 * np.sin(3.0 * phases)
        ) * self._smooth_engine_gain

        # 3. Brake / deceleration friction sound
        is_braking = command in ("SLOW_DOWN", "STOP") and target_speed > 4.0
        if is_braking:
            desired_brake_gain = 0.14 if command == "STOP" else 0.07
        else:
            desired_brake_gain = 0.0
        self._smooth_brake_gain = 0.82 * self._smooth_brake_gain + 0.18 * desired_brake_gain

        if self._smooth_brake_gain > 0.002:
            raw_noise = np.random.uniform(-1.0, 1.0, size=frames)
            # Low-pass smooth noise so it sounds like soft brake friction, not harsh static
            filtered = np.empty(frames, dtype=np.float64)
            prev = self._prev_noise
            for i in range(frames):
                prev = 0.72 * prev + 0.28 * raw_noise[i]
                filtered[i] = prev
            self._prev_noise = prev
            brake_tone = 0.25 * np.sin(2.0 * np.pi * (320.0 + 180.0 * self._smooth_speed) * t_music)
            brake = (filtered * 0.75 + brake_tone) * self._smooth_brake_gain
        else:
            brake = 0.0

        mixed = np.tanh(music + engine + brake).astype(np.float32) * 0.8
        outdata[:, 0] = mixed
