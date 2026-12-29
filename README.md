# Hand-Controlled Car Racing Game Using Webcam Detection

A real-time Python desktop driving & racing game controlled by **both hands** like a real steering wheel via OpenCV, **MediaPipe HandLandmarker**, and **sounddevice** synthesized audio:

- **Steering (Both Hands)**: Hold an imaginary steering wheel with both hands and tilt left/right to turn the car (with a live virtual steering wheel on both the camera preview and HUD; falls back to single-hand steering if only 1 hand is visible)
- **Thumb Press (tucked in or down)** → **RACE / ACCELERATE** (`ACCELERATE`)
- **Thumb Up** → **BRAKE / STOP** (`STOP`)
- **Thumb Relaxed** → **COAST**
- **Game Modes**: Switch between **Highway** and **Car Race** (3-lap race against 3 AI rival supercars)
- **Synthesized Audio**: Subtle background music, speed-responsive engine acceleration sound, and brake friction sound (toggleable via **Sound** switch)

---

## How to Run (Desktop App)

```bash
cd emotion_detection
python main.py
```

## How to Run (Web App / PWA)

```bash
cd emotion_detection
python web_app.py
```

Then open **http://127.0.0.1:8000** in Chrome or Edge (you can also click **Install App** in the browser or sidebar to install it as a standalone PWA!).

1. Wait until **`Status: Hand model ready. Click 'Start Camera' to drive!`**.
2. Choose **Highway** or **Car Race** at the top.
3. Click **Start Camera**, hold both hands up like a steering wheel, **press either thumb** to accelerate, and **lift either thumb UP** to brake!
