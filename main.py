"""Hand-Controlled Highway & Race Car Game Desktop Application.

Controls:
- Both Hands Wheel Tilt    -> Smooth Left/Right Steering (or ← / → keys)
- Thumb Press (in or down) -> ACCELERATE (Race / Gas)
- Thumb Up                 -> STOP (Brake to 0 km/h)
- Thumb Relaxed / No Hand  -> COAST
"""

from collections import deque
import threading
import time
from tkinter import messagebox
from typing import Deque, Optional

import customtkinter as ctk
import cv2
import matplotlib
import numpy as np
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure
from PIL import Image

from camera import CameraError, CameraManager
from car_game import CarGameCanvas
from hand_controller import HandControlState, HandController
from sound_engine import SoundEngine

matplotlib.use("TkAgg")

ctk.set_appearance_mode("dark")
ctk.set_default_color_theme("blue")


class HandCarGameApp(ctk.CTk):
    """Main window combining Highway/Race Car Game, Hand Controls, and Sound."""

    FRAME_INTERVAL_MS = 25
    CHART_REFRESH_SECONDS = 0.15

    def __init__(self) -> None:
        super().__init__()
        self.title("Hand-Controlled Car Racing (2-Hand Steer | Thumb Press=Race | Thumb Up=Brake)")
        self.geometry("1180x730")
        self.minsize(1050, 670)
        self.protocol("WM_DELETE_WINDOW", self.on_closing)

        self.camera = CameraManager(camera_index=0, frame_width=640, frame_height=480)
        self.hand_controller: Optional[HandController] = None
        self.sound_engine = SoundEngine()
        self._model_loading = False

        self._after_id: Optional[str] = None
        self._last_tick = time.perf_counter()
        self._last_chart_update = 0.0
        self._current_ctk_image: Optional[ctk.CTkImage] = None
        self._speed_history: Deque[float] = deque([0.0] * 60, maxlen=60)

        self._build_ui()
        self._bind_keys()
        self.sound_engine.start()
        self._load_hand_model_async()
        self._schedule_tick()

    def _build_ui(self) -> None:
        """Create the left Car Game pane and right Webcam + Telemetry sidebar."""
        self.grid_columnconfigure(0, weight=3)
        self.grid_columnconfigure(1, weight=2)
        self.grid_rowconfigure(0, weight=1)

        # ---- Left Column: Interactive Car Game ----
        game_card = ctk.CTkFrame(self, corner_radius=12)
        game_card.grid(row=0, column=0, padx=(16, 8), pady=16, sticky="nsew")
        game_card.grid_rowconfigure(1, weight=1)
        game_card.grid_columnconfigure(0, weight=1)

        game_header = ctk.CTkFrame(game_card, fg_color="transparent")
        game_header.grid(row=0, column=0, padx=16, pady=(12, 6), sticky="ew")
        game_header.grid_columnconfigure(0, weight=1)

        self.mode_title_label = ctk.CTkLabel(
            game_header,
            text="Highway & Car Race",
            font=ctk.CTkFont(size=18, weight="bold"),
        )
        self.mode_title_label.grid(row=0, column=0, sticky="w")

        self.mode_selector = ctk.CTkSegmentedButton(
            game_header,
            values=["Highway", "Car Race"],
            command=self._on_mode_change,
            font=ctk.CTkFont(size=12, weight="bold"),
        )
        self.mode_selector.set("Highway")
        self.mode_selector.grid(row=0, column=1, padx=10)

        ctk.CTkLabel(
            game_header,
            text="2H Steer | Thumb Press=RACE | Thumb Up=BRAKE",
            font=ctk.CTkFont(size=11),
            text_color="#9CA3AF",
        ).grid(row=0, column=2, sticky="e")

        canvas_holder = ctk.CTkFrame(game_card, fg_color="#0F172A", corner_radius=10)
        canvas_holder.grid(row=1, column=0, padx=14, pady=(4, 14), sticky="nsew")
        canvas_holder.grid_rowconfigure(0, weight=1)
        canvas_holder.grid_columnconfigure(0, weight=1)

        self.game_canvas = CarGameCanvas(canvas_holder)
        self.game_canvas.grid(row=0, column=0, padx=8, pady=8)

        # ---- Right Column: Camera Controls, Hand Preview & Speed Chart ----
        sidebar = ctk.CTkFrame(self, corner_radius=12)
        sidebar.grid(row=0, column=1, padx=(8, 16), pady=16, sticky="nsew")
        sidebar.grid_columnconfigure(0, weight=1)
        sidebar.grid_rowconfigure(4, weight=1)

        # Controls Card
        controls = ctk.CTkFrame(sidebar, corner_radius=10)
        controls.grid(row=0, column=0, padx=14, pady=(14, 8), sticky="ew")
        controls.grid_columnconfigure((0, 1, 2), weight=1)

        self.start_btn = ctk.CTkButton(
            controls,
            text="Start Camera",
            command=self.start_camera,
            fg_color="#16A34A",
            hover_color="#15803D",
            height=36,
            font=ctk.CTkFont(size=13, weight="bold"),
        )
        self.start_btn.grid(row=0, column=0, padx=(10, 4), pady=10, sticky="ew")

        self.stop_btn = ctk.CTkButton(
            controls,
            text="Stop Camera",
            command=self.stop_camera,
            fg_color="#DC2626",
            hover_color="#B91C1C",
            height=36,
            font=ctk.CTkFont(size=13, weight="bold"),
            state="disabled",
        )
        self.stop_btn.grid(row=0, column=1, padx=4, pady=10, sticky="ew")

        self.restart_btn = ctk.CTkButton(
            controls,
            text="Restart Game",
            command=self.restart_game,
            fg_color="#2563EB",
            hover_color="#1D4ED8",
            height=36,
            font=ctk.CTkFont(size=13, weight="bold"),
        )
        self.restart_btn.grid(row=0, column=2, padx=(4, 10), pady=10, sticky="ew")

        options_row = ctk.CTkFrame(controls, fg_color="transparent")
        options_row.grid(row=1, column=0, columnspan=3, padx=10, pady=(0, 10), sticky="ew")
        options_row.grid_columnconfigure(1, weight=1)

        ctk.CTkLabel(options_row, text="Cam:", font=ctk.CTkFont(size=12)).grid(
            row=0, column=0, padx=(0, 4), sticky="w"
        )
        self.camera_index_var = ctk.StringVar(value="0")
        self.camera_menu = ctk.CTkOptionMenu(
            options_row,
            values=["0", "1", "2"],
            variable=self.camera_index_var,
            width=60,
        )
        self.camera_menu.grid(row=0, column=1, sticky="w")

        self.mirror_var = ctk.BooleanVar(value=True)
        ctk.CTkSwitch(options_row, text="Mirror", variable=self.mirror_var).grid(
            row=0, column=2, padx=(0, 8)
        )

        self.hand_steer_var = ctk.BooleanVar(value=True)
        ctk.CTkSwitch(options_row, text="Hand Steer", variable=self.hand_steer_var).grid(
            row=0, column=3, padx=(0, 8)
        )

        self.sound_var = ctk.BooleanVar(value=True)
        ctk.CTkSwitch(
            options_row,
            text="Sound",
            variable=self.sound_var,
            command=self._toggle_sound,
        ).grid(row=0, column=4, sticky="e")

        # Status Line
        self.status_label = ctk.CTkLabel(
            sidebar,
            text="Status: Loading Hand model...",
            font=ctk.CTkFont(size=12),
            text_color="#FBBF24",
            anchor="w",
        )
        self.status_label.grid(row=1, column=0, padx=16, pady=(0, 4), sticky="ew")

        # Live Webcam Hand Preview
        self.cam_preview_label = ctk.CTkLabel(
            sidebar,
            text="Camera Stopped\nClick 'Start Camera' and hold the wheel with both hands.",
            font=ctk.CTkFont(size=13),
            text_color="#9CA3AF",
            fg_color="#111827",
            corner_radius=10,
            height=210,
        )
        self.cam_preview_label.grid(row=2, column=0, padx=14, pady=4, sticky="ew")

        # Live Hand Command Card
        cmd_card = ctk.CTkFrame(sidebar, corner_radius=10)
        cmd_card.grid(row=3, column=0, padx=14, pady=6, sticky="ew")
        cmd_card.grid_columnconfigure(1, weight=1)

        self.command_badge = ctk.CTkLabel(
            cmd_card,
            text="IDLE",
            font=ctk.CTkFont(size=18, weight="bold"),
            text_color="#9CA3AF",
        )
        self.command_badge.grid(row=0, column=0, padx=12, pady=8, sticky="w")

        self.finger_info_label = ctk.CTkLabel(
            cmd_card,
            text="Hands: 0 | Steer: — | FPS: 0.0",
            font=ctk.CTkFont(size=12),
            text_color="#D1D5DB",
        )
        self.finger_info_label.grid(row=0, column=1, padx=12, pady=8, sticky="e")

        # Matplotlib Speed Telemetry Chart
        chart_card = ctk.CTkFrame(sidebar, corner_radius=10)
        chart_card.grid(row=4, column=0, padx=14, pady=(4, 14), sticky="nsew")
        chart_card.grid_rowconfigure(0, weight=1)
        chart_card.grid_columnconfigure(0, weight=1)

        self._init_speed_chart(chart_card)

    def _init_speed_chart(self, parent: ctk.CTkFrame) -> None:
        self._fig = Figure(figsize=(4.0, 2.0), dpi=100, facecolor="#1F2937")
        self._ax = self._fig.add_subplot(111)
        self._ax.set_facecolor("#1F2937")

        x_vals = np.arange(len(self._speed_history))
        (self._speed_line,) = self._ax.plot(
            x_vals,
            list(self._speed_history),
            color="#38BDF8",
            linewidth=2.2,
        )
        self._ax.set_ylim(0, CarGameCanvas.MAX_SPEED + 15)
        self._ax.set_xlim(0, len(self._speed_history) - 1)
        self._ax.set_ylabel("Speed (km/h)", color="#9CA3AF", fontsize=8.5)
        self._ax.set_xticks([])
        self._ax.tick_params(axis="y", colors="#9CA3AF", labelsize=8)
        self._ax.spines["top"].set_visible(False)
        self._ax.spines["right"].set_visible(False)
        self._ax.spines["left"].set_color("#4B5563")
        self._ax.spines["bottom"].set_color("#4B5563")
        self._fig.tight_layout(pad=0.8)

        self._canvas = FigureCanvasTkAgg(self._fig, master=parent)
        self._canvas.get_tk_widget().grid(row=0, column=0, padx=6, pady=6, sticky="nsew")

    def _bind_keys(self) -> None:
        self.bind("<Left>", lambda _e: self.game_canvas.steer_left())
        self.bind("<Right>", lambda _e: self.game_canvas.steer_right())
        self.bind("a", lambda _e: self.game_canvas.steer_left())
        self.bind("d", lambda _e: self.game_canvas.steer_right())
        self.bind("r", lambda _e: self.restart_game())

    def _on_mode_change(self, selection: str) -> None:
        mode = "RACE" if selection == "Car Race" else "HIGHWAY"
        self.game_canvas.set_mode(mode)
        self._speed_history.extend([0.0] * len(self._speed_history))

    def _toggle_sound(self) -> None:
        self.sound_engine.set_muted(not self.sound_var.get())

    def _load_hand_model_async(self) -> None:
        self._model_loading = True

        def worker() -> None:
            try:
                ctrl = HandController(min_confidence=0.5, auto_download=True)
                self.after(0, lambda: self._on_model_loaded(ctrl))
            except Exception as exc:  # noqa: BLE001
                err_msg = str(exc)
                self.after(0, lambda: self._on_model_error(err_msg))

        threading.Thread(target=worker, name="HandModelLoader", daemon=True).start()

    def _on_model_loaded(self, controller: HandController) -> None:
        self.hand_controller = controller
        self._model_loading = False
        self.status_label.configure(
            text="Status: Hand model ready. Click 'Start Camera' to drive!",
            text_color="#34D399",
        )

    def _on_model_error(self, error_msg: str) -> None:
        self._model_loading = False
        self.status_label.configure(
            text="Status: Hand model load failed.",
            text_color="#F87171",
        )
        messagebox.showerror("Model Error", f"Could not load hand model:\n\n{error_msg}")

    def start_camera(self) -> None:
        if self._model_loading:
            messagebox.showinfo("Please Wait", "Hand model is still loading.")
            return
        if self.hand_controller is None:
            self._load_hand_model_async()
            return

        try:
            cam_idx = int(self.camera_index_var.get())
            self.camera.start(camera_index=cam_idx)
        except CameraError as exc:
            self.status_label.configure(text="Status: Camera error.", text_color="#F87171")
            messagebox.showerror("Camera Error", str(exc))
            return

        self.start_btn.configure(state="disabled")
        self.stop_btn.configure(state="normal")
        self.camera_menu.configure(state="disabled")
        self.status_label.configure(
            text=f"Status: Driving with Camera #{cam_idx}",
            text_color="#34D399",
        )

    def stop_camera(self) -> None:
        self.camera.stop()
        self.start_btn.configure(state="normal")
        self.stop_btn.configure(state="disabled")
        self.camera_menu.configure(state="normal")
        self._current_ctk_image = None
        self.cam_preview_label.configure(
            image=None,
            text="Camera Stopped\nClick 'Start Camera' and hold the wheel with both hands.",
        )
        self.command_badge.configure(text="IDLE", text_color="#9CA3AF")
        self.finger_info_label.configure(text="Hands: 0 | Steer: — | FPS: 0.0")
        if self.hand_controller is not None:
            self.status_label.configure(
                text="Status: Camera stopped.",
                text_color="#9CA3AF",
            )

    def restart_game(self) -> None:
        self.game_canvas.reset_game()
        self._speed_history.extend([0.0] * len(self._speed_history))

    def _schedule_tick(self) -> None:
        self._after_id = self.after(self.FRAME_INTERVAL_MS, self._tick)

    def _tick(self) -> None:
        now = time.perf_counter()
        dt = now - self._last_tick
        self._last_tick = now

        command = "NO_HAND"
        state = HandControlState()

        if self.camera.is_running:
            ok, frame = self.camera.read_frame(mirror=self.mirror_var.get())
            if ok and frame is not None and self.hand_controller is not None:
                state = self.hand_controller.process_frame(frame)
                command = state.command

                if state.hand_detected and self.hand_steer_var.get():
                    self.game_canvas.set_steering_angle(state.steer_angle)

                annotated = self.hand_controller.draw_overlay(frame, state)
                self._render_cam_preview(annotated)
                self._update_command_hud(state)
        elif self.camera.last_error:
            err = self.camera.last_error
            self.stop_camera()
            messagebox.showerror("Camera Disconnected", err)

        self.game_canvas.update_state(dt, command)
        self.game_canvas.render()

        # Feed live speed & command to audio synthesizer
        self.sound_engine.set_state(
            speed=self.game_canvas.speed,
            max_speed=CarGameCanvas.MAX_SPEED,
            command=command,
        )

        self._speed_history.append(self.game_canvas.speed)
        if (now - self._last_chart_update) >= self.CHART_REFRESH_SECONDS:
            self._speed_line.set_ydata(list(self._speed_history))
            if command == "ACCELERATE":
                self._speed_line.set_color("#22C55E")
            elif command == "COAST":
                self._speed_line.set_color("#FBBF24")
            elif command == "STOP":
                self._speed_line.set_color("#EF4444")
            else:
                self._speed_line.set_color("#38BDF8")
            self._canvas.draw_idle()
            self._last_chart_update = now

        self._schedule_tick()

    def _update_command_hud(self, state: HandControlState) -> None:
        color_map = {
            "ACCELERATE": "#22C55E",
            "COAST": "#FBBF24",
            "STOP": "#EF4444",
            "NO_HAND": "#9CA3AF",
        }
        badge_text = {
            "ACCELERATE": "RACE! (THUMB PRESS)",
            "COAST": "COASTING",
            "STOP": "BRAKE! (THUMB UP)",
            "NO_HAND": "NO HAND",
        }.get(state.command, state.command)

        self.command_badge.configure(
            text=badge_text,
            text_color=color_map.get(state.command, "#9CA3AF"),
        )
        steer_txt = f"{state.steer_direction} ({int(state.steer_angle):+d}°)" if state.hand_detected else "—"
        self.finger_info_label.configure(
            text=f"Hands: {state.hand_count}/2 | Steer: {steer_txt} | FPS: {self.camera.fps:.1f}"
        )

    def _render_cam_preview(self, bgr_frame: np.ndarray) -> None:
        rgb_frame = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)
        pil_image = Image.fromarray(rgb_frame)
        self._current_ctk_image = ctk.CTkImage(
            light_image=pil_image,
            dark_image=pil_image,
            size=(320, 210),
        )
        self.cam_preview_label.configure(image=self._current_ctk_image, text="")

    def on_closing(self) -> None:
        if self._after_id is not None:
            self.after_cancel(self._after_id)
            self._after_id = None
        self.sound_engine.stop()
        self.camera.stop()
        if self.hand_controller is not None:
            self.hand_controller.close()
        try:
            self._fig.clear()
        except Exception:  # noqa: BLE001
            pass
        self.destroy()


def main() -> None:
    app = HandCarGameApp()
    app.mainloop()


if __name__ == "__main__":
    main()
    