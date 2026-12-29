"""2D Top-Down Highway & Race Car Game controlled by Hand Gestures.

Hand controls:
- Thumb Down               -> ACCELERATE (Race / Gas)
- Thumb Up                 -> STOP (Brake to 0 km/h)
- Neutral Thumb / No Hand  -> COAST (Gentle rolling friction)
- Move Hand Left / Right   -> Smooth steering (with live rotating wheel HUD)

Game modes:
- HIGHWAY : Endless highway with traffic signals & obstacle dodging
- RACE    : 3-Lap Championship Race against 3 AI rival cars to the finish line
"""

from dataclasses import dataclass
import math
import random
import tkinter as tk
from typing import List, Optional


@dataclass
class TrafficCar:
    """Represents a passing vehicle in Highway mode."""

    lane: int
    y: float
    speed: float
    color: str


@dataclass
class RivalRacer:
    """Represents an AI racing car in Car Race mode."""

    number: str
    lane: int
    distance_m: float
    base_speed: float
    current_speed: float
    color: str
    lane_timer: float


class CarGameCanvas(tk.Canvas):
    """Interactive Tkinter Canvas car game supporting Highway & Car Race modes."""

    CANVAS_W = 620
    CANVAS_H = 540
    ROAD_LEFT = 110
    ROAD_RIGHT = 510
    NUM_LANES = 3
    MAX_SPEED = 180.0       # km/h
    RACE_TOTAL_METERS = 1800.0
    RACE_LAPS = 3
    PIXELS_PER_METER = 14.0

    def __init__(self, master, **kwargs) -> None:
        super().__init__(
            master,
            width=self.CANVAS_W,
            height=self.CANVAS_H,
            bg="#14532D",
            highlightthickness=0,
            **kwargs,
        )
        self.lane_width = (self.ROAD_RIGHT - self.ROAD_LEFT) / self.NUM_LANES
        self.car_y = self.CANVAS_H - 105

        self.mode: str = "HIGHWAY"  # "HIGHWAY" or "RACE"
        self.high_score: int = 0
        self.reset_game()

    def set_mode(self, mode: str) -> None:
        """Switch between HIGHWAY and RACE modes and reset."""
        normalized = mode.upper()
        if normalized not in ("HIGHWAY", "RACE"):
            normalized = "HIGHWAY"
        self.mode = normalized
        self.reset_game()

    def reset_game(self) -> None:
        """Reset physics, score, rivals, traffic, and signals."""
        self.speed: float = 0.0
        self.score: int = 0
        self.distance_m: float = 0.0
        self.lives: int = 3
        self.game_over: bool = False
        self.race_finished: bool = False
        self.race_time_sec: float = 0.0
        self.race_rank: int = 1

        self.player_lane: int = 1
        self.car_x: float = self._lane_center(1)
        self.target_car_x: float = self.car_x
        self.steer_direction: str = "CENTER"
        self.steer_angle: float = 0.0  # -45 deg (left) to +45 deg (right)
        self.last_command: str = "NO_HAND"

        self.road_scroll: float = 0.0
        self.tree_offsets: List[float] = [i * 110.0 for i in range(6)]
        self.traffic_cars: List[TrafficCar] = []
        self._traffic_spawn_timer: float = 1.6

        self.signal_state: str = "GREEN"
        self.signal_timer: float = 6.5
        self.stop_line_y: Optional[float] = None
        self.stop_line_resolved: bool = False

        # Setup AI rival racers for Car Race mode
        self.rivals: List[RivalRacer] = [
            RivalRacer("01", 0, 14.0, 118.0, 118.0, "#06B6D4", 2.0),
            RivalRacer("02", 2, 26.0, 128.0, 128.0, "#F59E0B", 2.6),
            RivalRacer("03", 1, 38.0, 136.0, 136.0, "#A855F7", 3.2),
        ]
        self._bump_cooldown: float = 0.0

        self.banner_text: str = (
            "RACE MODE: 2-Hand Steer | Thumb Press=RACE | Thumb Up=BRAKE"
            if self.mode == "RACE"
            else "2-Hand Steer | Thumb Press=RACE | Thumb Up=BRAKE"
        )
        self.banner_color: str = "#60A5FA"
        self.banner_timer: float = 3.2
        self.hit_flash_timer: float = 0.0

    def _lane_center(self, lane: int) -> float:
        lane = max(0, min(self.NUM_LANES - 1, lane))
        return self.ROAD_LEFT + self.lane_width * (lane + 0.5)

    def steer_left(self) -> None:
        if not self.game_over and not self.race_finished:
            self.player_lane = max(0, self.player_lane - 1)
            self.target_car_x = self._lane_center(self.player_lane)
            self.steer_direction = "LEFT"
            self.steer_angle = -35.0 if self.player_lane == 0 else 0.0

    def steer_right(self) -> None:
        if not self.game_over and not self.race_finished:
            self.player_lane = min(self.NUM_LANES - 1, self.player_lane + 1)
            self.target_car_x = self._lane_center(self.player_lane)
            self.steer_direction = "RIGHT"
            self.steer_angle = 35.0 if self.player_lane == 2 else 0.0

    def set_position_from_hand_x(self, hand_x: float) -> None:
        """Smoothly steer the car horizontally based on hand X position (0.0..1.0)."""
        if self.game_over or self.race_finished:
            return
        normalized = max(0.0, min(1.0, (hand_x - 0.18) / 0.64))
        min_x = self.ROAD_LEFT + 32.0
        max_x = self.ROAD_RIGHT - 32.0
        self.target_car_x = min_x + normalized * (max_x - min_x)
        self.steer_angle = (normalized - 0.5) * 90.0  # -45 deg left .. +45 deg right

        rel_lane = int((self.target_car_x - self.ROAD_LEFT) / self.lane_width)
        self.player_lane = max(0, min(self.NUM_LANES - 1, rel_lane))

        if normalized < 0.37:
            self.steer_direction = "LEFT"
        elif normalized > 0.63:
            self.steer_direction = "RIGHT"
        else:
            self.steer_direction = "CENTER"

    def set_steering_angle(self, angle_deg: float, max_wheel_deg: float = 42.0) -> None:
        """Steer the car directly from a two-hand wheel angle (-max_wheel_deg..+max_wheel_deg)."""
        if self.game_over or self.race_finished:
            return
        clamped = max(-max_wheel_deg, min(max_wheel_deg, float(angle_deg)))
        self.steer_angle = clamped
        normalized = (clamped + max_wheel_deg) / (2.0 * max_wheel_deg)
        min_x = self.ROAD_LEFT + 32.0
        max_x = self.ROAD_RIGHT - 32.0
        self.target_car_x = min_x + normalized * (max_x - min_x)

        rel_lane = int((self.target_car_x - self.ROAD_LEFT) / self.lane_width)
        self.player_lane = max(0, min(self.NUM_LANES - 1, rel_lane))

        if clamped < -7.0:
            self.steer_direction = "LEFT"
        elif clamped > 7.0:
            self.steer_direction = "RIGHT"
        else:
            self.steer_direction = "CENTER"

    def update_state(self, dt: float, command: str) -> None:
        """Advance physics, highway/race logic, and collisions by ``dt`` seconds."""
        dt = max(0.005, min(0.1, dt))
        self.last_command = command

        if self.game_over or self.race_finished:
            self.speed = max(0.0, self.speed - 130.0 * dt)
            return

        if self.banner_timer > 0:
            self.banner_timer = max(0.0, self.banner_timer - dt)
        if self.hit_flash_timer > 0:
            self.hit_flash_timer = max(0.0, self.hit_flash_timer - dt)
        if self._bump_cooldown > 0:
            self._bump_cooldown = max(0.0, self._bump_cooldown - dt)

        # 1. Thumb Speed Control
        if command == "ACCELERATE":
            # Thumb Down -> Race / Accelerate
            self.speed = min(self.MAX_SPEED, self.speed + 92.0 * dt)
        elif command == "STOP":
            # Thumb Up -> Full Brake
            self.speed = max(0.0, self.speed - 210.0 * dt)
        else:
            # Neutral thumb / no hand -> gentle rolling friction
            self.speed = max(0.0, self.speed - 22.0 * dt)

        # Smooth horizontal steering
        self.car_x += (self.target_car_x - self.car_x) * min(1.0, 14.0 * dt)

        # 2. Scrolling Road & Distance
        pixels_per_sec = self.speed * 4.2
        self.road_scroll = (self.road_scroll + pixels_per_sec * dt) % 60.0
        self.tree_offsets = [
            (y + pixels_per_sec * dt) % (self.CANVAS_H + 80.0)
            for y in self.tree_offsets
        ]

        dist_step = self.speed * dt * 0.28
        self.distance_m += dist_step
        if self.speed > 10.0:
            self.score += int(max(0, round(self.speed * dt * 0.14)))
            self.high_score = max(self.high_score, self.score)

        # 3. Mode-specific gameplay
        if self.mode == "RACE":
            self._update_race(dt)
        else:
            self._update_signal(dt, pixels_per_sec)
            self._update_traffic(dt, pixels_per_sec)

    def _update_race(self, dt: float) -> None:
        self.race_time_sec += dt

        for rival in self.rivals:
            # Rival varies speed slightly to create natural racing battles
            rival.lane_timer -= dt
            if rival.lane_timer <= 0:
                rival.lane_timer = random.uniform(2.0, 4.0)
                rival.current_speed = max(
                    85.0,
                    min(156.0, rival.base_speed + random.uniform(-14.0, 14.0)),
                )
                # Switch lane occasionally if not blocking player right beside them
                if random.random() < 0.45:
                    candidate = max(0, min(self.NUM_LANES - 1, rival.lane + random.choice([-1, 1])))
                    if abs(rival.distance_m - self.distance_m) > 8.0 or candidate != self.player_lane:
                        rival.lane = candidate

            rival.distance_m += rival.current_speed * dt * 0.28

            # Check bump collision with rival
            rival_y = self.car_y - (rival.distance_m - self.distance_m) * self.PIXELS_PER_METER
            rival_x = self._lane_center(rival.lane)
            if (
                self._bump_cooldown <= 0
                and abs(rival_x - self.car_x) < 38
                and abs(rival_y - self.car_y) < 62
            ):
                self._bump_cooldown = 0.8
                self.speed *= 0.65
                self.hit_flash_timer = 0.25
                self.banner_text = f"BUMPED RIVAL #{rival.number}! Steer or Slow Down"
                self.banner_color = "#F59E0B"
                self.banner_timer = 1.6

        # Compute live standing (1st..4th)
        ahead_count = sum(1 for r in self.rivals if r.distance_m > self.distance_m)
        self.race_rank = ahead_count + 1

        if self.distance_m >= self.RACE_TOTAL_METERS:
            self.race_finished = True
            rank_bonus = {1: 500, 2: 300, 3: 150, 4: 50}.get(self.race_rank, 50)
            self.score += rank_bonus
            self.high_score = max(self.high_score, self.score)

    def _update_signal(self, dt: float, pixels_per_sec: float) -> None:
        self.signal_timer -= dt

        if self.signal_state == "GREEN":
            if self.signal_timer <= 0:
                self.signal_state = "YELLOW"
                self.signal_timer = 2.4
                self.banner_text = "YELLOW LIGHT! Prepare Thumb Up (BRAKE)"
                self.banner_color = "#FBBF24"
                self.banner_timer = 2.4

        elif self.signal_state == "YELLOW":
            if self.signal_timer <= 0:
                self.signal_state = "RED"
                self.signal_timer = 4.2
                self.stop_line_y = -20.0
                self.stop_line_resolved = False
                self.banner_text = "RED LIGHT! THUMB UP TO BRAKE!"
                self.banner_color = "#EF4444"
                self.banner_timer = 3.5

        elif self.signal_state == "RED":
            if self.stop_line_y is not None:
                self.stop_line_y += pixels_per_sec * dt

                if (
                    not self.stop_line_resolved
                    and (self.car_y - 130) <= self.stop_line_y <= (self.car_y - 10)
                    and self.speed <= 22.0
                ):
                    self.stop_line_resolved = True
                    self.score += 50
                    self.high_score = max(self.high_score, self.score)
                    self.banner_text = "SAFE STOP! +50 Points"
                    self.banner_color = "#22C55E"
                    self.banner_timer = 2.0

                elif (
                    not self.stop_line_resolved
                    and self.stop_line_y > (self.car_y + 15)
                ):
                    self.stop_line_resolved = True
                    if self.speed > 28.0:
                        self._trigger_penalty("RAN RED LIGHT! -1 Life")

            if self.signal_timer <= 0:
                self.signal_state = "GREEN"
                self.signal_timer = random.uniform(6.0, 9.0)
                self.stop_line_y = None
                self.stop_line_resolved = False
                self.banner_text = "GREEN LIGHT! PRESS THUMB TO RACE!"
                self.banner_color = "#22C55E"
                self.banner_timer = 2.2

    def _update_traffic(self, dt: float, player_pixels_sec: float) -> None:
        self._traffic_spawn_timer -= dt
        if self._traffic_spawn_timer <= 0 and self.speed > 25.0:
            self._traffic_spawn_timer = random.uniform(1.5, 2.6)
            blocked_top = {npc.lane for npc in self.traffic_cars if npc.y < 140.0}
            available_lanes = [lane for lane in range(self.NUM_LANES) if lane not in blocked_top]
            if available_lanes and len(blocked_top) < self.NUM_LANES - 1:
                chosen_lane = random.choice(available_lanes)
                car_colors = ("#3B82F6", "#F59E0B", "#A855F7", "#EC4899", "#14B8A6")
                self.traffic_cars.append(
                    TrafficCar(
                        lane=chosen_lane,
                        y=-70.0,
                        speed=random.uniform(35.0, 75.0),
                        color=random.choice(car_colors),
                    )
                )

        remaining: List[TrafficCar] = []
        for npc in self.traffic_cars:
            rel_pixels_sec = player_pixels_sec - (npc.speed * 3.0)
            npc.y += rel_pixels_sec * dt

            npc_x = self._lane_center(npc.lane)
            if abs(npc_x - self.car_x) < 38 and abs(npc.y - self.car_y) < 62:
                self._trigger_penalty("COLLISION! -1 Life")
                continue

            if -120.0 <= npc.y <= self.CANVAS_H + 120.0:
                remaining.append(npc)

        self.traffic_cars = remaining

    def _trigger_penalty(self, reason: str) -> None:
        self.lives -= 1
        self.speed = min(self.speed, 30.0)
        self.hit_flash_timer = 0.45
        self.banner_text = reason
        self.banner_color = "#EF4444"
        self.banner_timer = 2.2

        if self.lives <= 0:
            self.lives = 0
            self.game_over = True

    def render(self) -> None:
        """Redraw the road, cars, race finish line, signals, and HUD."""
        self.delete("all")

        bg_color = "#7F1D1D" if self.hit_flash_timer > 0 else "#14532D"
        self.create_rectangle(0, 0, self.CANVAS_W, self.CANVAS_H, fill=bg_color, outline="")

        # Layered roadside trees with shadow & canopy highlight
        for ty in self.tree_offsets:
            y_pos = ty - 40.0
            for tx in (45, self.CANVAS_W - 45):
                self.create_oval(
                    tx - 20, y_pos - 16, tx + 26, y_pos + 26,
                    fill="#0A2E1A", outline="",
                )
                self.create_oval(
                    tx - 22, y_pos - 22, tx + 22, y_pos + 22,
                    fill="#15803D", outline="#22C55E", width=2,
                )
                self.create_oval(
                    tx - 13, y_pos - 15, tx + 6, y_pos + 4,
                    fill="#22C55E", outline="",
                )

        # Asphalt highway / racetrack with subtle shoulder lines
        self.create_rectangle(
            self.ROAD_LEFT, 0, self.ROAD_RIGHT, self.CANVAS_H,
            fill="#1E2430", outline="#CBD5E1", width=4,
        )
        self.create_line(self.ROAD_LEFT + 10, 0, self.ROAD_LEFT + 10, self.CANVAS_H, fill="#F59E0B", width=2)
        self.create_line(self.ROAD_RIGHT - 10, 0, self.ROAD_RIGHT - 10, self.CANVAS_H, fill="#F59E0B", width=2)

        # Red-and-white racing curbs in Race mode
        if self.mode == "RACE":
            y = -60.0 + self.road_scroll
            idx = 0
            while y < self.CANVAS_H:
                curb_col = "#EF4444" if idx % 2 == 0 else "#F8FAFC"
                self.create_rectangle(self.ROAD_LEFT - 8, y, self.ROAD_LEFT, y + 30, fill=curb_col, outline="")
                self.create_rectangle(self.ROAD_RIGHT, y, self.ROAD_RIGHT + 8, y + 30, fill=curb_col, outline="")
                y += 30.0
                idx += 1

        # Dashed lane dividers
        for lane_idx in (1, 2):
            lx = self.ROAD_LEFT + lane_idx * self.lane_width
            y = -60.0 + self.road_scroll
            while y < self.CANVAS_H:
                self.create_rectangle(
                    lx - 3, y, lx + 3, y + 32,
                    fill="#E5E7EB", outline="",
                )
                y += 60.0

        if self.mode == "RACE":
            self._render_race_elements()
        else:
            self._render_highway_elements()

        # Draw player car
        self._draw_car(self.car_x, self.car_y, "#EF4444", is_player=True)

        # Draw HUD overlays
        self._draw_hud()

    def _render_highway_elements(self) -> None:
        if self.stop_line_y is not None and -30 <= self.stop_line_y <= self.CANVAS_H + 30:
            self.create_rectangle(
                self.ROAD_LEFT + 4,
                self.stop_line_y - 6,
                self.ROAD_RIGHT - 4,
                self.stop_line_y + 6,
                fill="#EF4444",
                outline="#FCA5A5",
                width=2,
            )
            self.create_text(
                (self.ROAD_LEFT + self.ROAD_RIGHT) / 2,
                self.stop_line_y - 16,
                text="STOP LINE (THUMB UP)",
                fill="#FCA5A5",
                font=("Segoe UI", 10, "bold"),
            )

        for npc in self.traffic_cars:
            self._draw_car(self._lane_center(npc.lane), npc.y, npc.color, is_player=False)

    def _render_race_elements(self) -> None:
        # Checkered finish line when approaching 1800m
        finish_y = self.car_y - (self.RACE_TOTAL_METERS - self.distance_m) * self.PIXELS_PER_METER
        if -40 <= finish_y <= self.CANVAS_H + 40:
            sq_w = 20
            cols = int((self.ROAD_RIGHT - self.ROAD_LEFT) / sq_w)
            for row in range(2):
                for col in range(cols):
                    x1 = self.ROAD_LEFT + col * sq_w
                    y1 = finish_y - 16 + row * 16
                    fill = "#FFFFFF" if (row + col) % 2 == 0 else "#111827"
                    self.create_rectangle(x1, y1, x1 + sq_w, y1 + 16, fill=fill, outline="")
            self.create_text(
                (self.ROAD_LEFT + self.ROAD_RIGHT) / 2,
                finish_y - 26,
                text="FINISH LINE",
                fill="#FACC15",
                font=("Segoe UI", 11, "bold"),
            )

        # Draw AI rival racers visible within viewport
        for rival in self.rivals:
            rival_y = self.car_y - (rival.distance_m - self.distance_m) * self.PIXELS_PER_METER
            if -80 <= rival_y <= self.CANVAS_H + 80:
                self._draw_car(
                    self._lane_center(rival.lane),
                    rival_y,
                    rival.color,
                    is_player=False,
                    badge=rival.number,
                )

    @staticmethod
    def _shade_hex(hex_color: str, factor: float) -> str:
        """Lighten (factor > 1) or darken (factor < 1) a #RRGGBB color cleanly."""
        hex_clean = hex_color.lstrip("#")
        r = int(hex_clean[0:2], 16)
        g = int(hex_clean[2:4], 16)
        b = int(hex_clean[4:6], 16)
        r = max(0, min(255, int(r * factor)))
        g = max(0, min(255, int(g * factor)))
        b = max(0, min(255, int(b * factor)))
        return f"#{r:02x}{g:02x}{b:02x}"

    def _draw_car(
        self,
        cx: float,
        cy: float,
        body_color: str,
        is_player: bool,
        badge: str = "",
    ) -> None:
        """Render a detailed, aerodynamic top-down sports supercar."""
        dark_body = self._shade_hex(body_color, 0.68)
        bright_body = self._shade_hex(body_color, 1.24)
        w, h = 23, 44

        # 1. Ground drop shadow (creates depth above asphalt)
        self.create_polygon(
            cx - 16, cy - h + 4,
            cx + 22, cy - h + 4,
            cx + 28, cy + h + 8,
            cx - 22, cy + h + 8,
            smooth=True,
            fill="#0B0F19",
            stipple="gray50",
            outline="",
        )

        # 2. Headlight illumination cones when moving
        if is_player and self.speed > 4.0:
            beam_len = 55 + min(55, self.speed * 0.35)
            self.create_polygon(
                cx - 15, cy - h + 3,
                cx - 34, cy - h - beam_len,
                cx - 3, cy - h - beam_len,
                fill="#FEF9C3", stipple="gray25", outline="",
            )
            self.create_polygon(
                cx + 15, cy - h + 3,
                cx + 3, cy - h - beam_len,
                cx + 34, cy - h - beam_len,
                fill="#FEF9C3", stipple="gray25", outline="",
            )

        # 3. Exhaust twin boost flames when accelerating
        if is_player and self.last_command == "ACCELERATE" and self.speed > 5.0:
            flame_len = 12 + (int(self.road_scroll) % 8)
            for ex in (cx - 9, cx + 9):
                self.create_polygon(
                    ex - 3, cy + h - 1,
                    ex + 3, cy + h - 1,
                    ex, cy + h + flame_len,
                    fill="#38BDF8", outline="",
                )
                self.create_polygon(
                    ex - 2, cy + h - 1,
                    ex + 2, cy + h - 1,
                    ex, cy + h + flame_len * 0.65,
                    fill="#FBBF24", outline="",
                )

        # 4. Wide racing tires protruding slightly at wheel wells
        for wx, wy in ((-w - 2, -28), (w - 4, -28), (-w - 2, 13), (w - 4, 13)):
            self.create_rectangle(
                cx + wx, cy + wy, cx + wx + 6, cy + wy + 15,
                fill="#090D16", outline="#334155", width=1,
            )

        # 5. Front carbon aerodynamic splitter lip
        self.create_polygon(
            cx - 17, cy - h + 4,
            cx - 10, cy - h - 3,
            cx + 10, cy - h - 3,
            cx + 17, cy - h + 4,
            fill="#111827", outline="#475569", width=1,
        )

        # 6. Sculpted supercar body silhouette (tapered nose, flared fenders, wide rear)
        self.create_polygon(
            cx - 13, cy - h + 2,
            cx + 13, cy - h + 2,
            cx + 21, cy - 22,
            cx + 20, cy - 6,
            cx + 23, cy + 16,
            cx + 19, cy + h - 2,
            cx - 19, cy + h - 2,
            cx - 23, cy + 16,
            cx - 20, cy - 6,
            cx - 21, cy - 22,
            smooth=True,
            fill=dark_body,
            outline="#E2E8F0" if is_player else "#94A3B8",
            width=1.5,
        )

        # Inner upper metallic body shell
        self.create_polygon(
            cx - 10, cy - h + 5,
            cx + 10, cy - h + 5,
            cx + 16, cy - 20,
            cx + 17, cy + 18,
            cx + 14, cy + h - 6,
            cx - 14, cy + h - 6,
            cx - 17, cy + 18,
            cx - 16, cy - 20,
            smooth=True,
            fill=body_color,
            outline="",
        )

        # Glossy center hood highlight & dual racing stripes
        self.create_polygon(
            cx - 7, cy - h + 8,
            cx + 7, cy - h + 8,
            cx + 9, cy - 16,
            cx - 9, cy - 16,
            fill=bright_body,
            outline="",
        )
        if is_player or self.mode == "RACE":
            self.create_rectangle(cx - 5, cy - h + 6, cx - 2, cy + h - 7, fill="#F8FAFC", outline="")
            self.create_rectangle(cx + 2, cy - h + 6, cx + 5, cy + h - 7, fill="#F8FAFC", outline="")

        # Hood air intake vent
        self.create_polygon(
            cx - 6, cy - 30,
            cx + 6, cy - 30,
            cx + 4, cy - 23,
            cx - 4, cy - 23,
            fill="#0F172A", outline="",
        )

        # 7. Side mirrors
        self.create_polygon(
            cx - 20, cy - 15, cx - 27, cy - 12, cx - 26, cy - 8, cx - 19, cy - 10,
            fill=body_color, outline="#0F172A", width=1,
        )
        self.create_polygon(
            cx + 20, cy - 15, cx + 27, cy - 12, cx + 26, cy - 8, cx + 19, cy - 10,
            fill=body_color, outline="#0F172A", width=1,
        )

        # 8. Wraparound tinted glass cockpit + roof + rear engine louvres
        self.create_polygon(
            cx - 13, cy - 19,
            cx + 13, cy - 19,
            cx + 15, cy - 2,
            cx + 12, cy + 20,
            cx - 12, cy + 20,
            cx - 15, cy - 2,
            smooth=True,
            fill="#0F172A",
            outline="#64748B",
            width=1,
        )
        # Windshield diagonal glass reflection glare
        self.create_line(cx - 9, cy - 16, cx - 2, cy - 7, fill="#7DD3FC", width=2)
        self.create_line(cx + 1, cy - 16, cx + 6, cy - 9, fill="#BAE6FD", width=1)

        # Sleek painted roof panel
        self.create_polygon(
            cx - 10, cy - 6,
            cx + 10, cy - 6,
            cx + 9, cy + 12,
            cx - 9, cy + 12,
            fill=body_color,
            outline=bright_body,
            width=1,
        )
        # Rear engine bay louvres
        for vy in (22, 26, 30):
            self.create_line(cx - 8, cy + vy, cx + 8, cy + vy, fill="#0F172A", width=2)

        if badge:
            self.create_text(cx, cy + 3, text=badge, fill="#FFFFFF", font=("Segoe UI", 8, "bold"))

        # 9. Carbon fiber GT rear wing spoiler
        self.create_rectangle(cx - 10, cy + h - 8, cx - 7, cy + h - 3, fill="#090D16", outline="")
        self.create_rectangle(cx + 7, cy + h - 8, cx + 10, cy + h - 3, fill="#090D16", outline="")
        self.create_polygon(
            cx - 21, cy + h - 5,
            cx + 21, cy + h - 5,
            cx + 19, cy + h + 1,
            cx - 19, cy + h + 1,
            fill="#0F172A", outline="#94A3B8", width=1,
        )

        # 10. Sharp angular LED headlights
        self.create_polygon(
            cx - 16, cy - h + 6, cx - 10, cy - h + 4, cx - 12, cy - h + 10,
            fill="#FEF08A", outline="",
        )
        self.create_polygon(
            cx + 16, cy - h + 6, cx + 10, cy - h + 4, cx + 12, cy - h + 10,
            fill="#FEF08A", outline="",
        )

        # Amber turn indicator on player car when steering left/right
        if is_player and self.steer_direction == "LEFT":
            self.create_oval(cx - 20, cy - h + 7, cx - 15, cy - h + 12, fill="#F59E0B", outline="")
        elif is_player and self.steer_direction == "RIGHT":
            self.create_oval(cx + 15, cy - h + 7, cx + 20, cy - h + 12, fill="#F59E0B", outline="")

        # 11. Sleek LED brake taillight strip + red brake glow
        is_braking = is_player and self.last_command in ("SLOW_DOWN", "STOP") and self.speed > 1.0
        tail_color = "#FF1A1A" if self.last_command == "STOP" else ("#FB923C" if is_braking else "#7F1D1D")
        self.create_rectangle(cx - 16, cy + h - 4, cx - 6, cy + h - 1, fill=tail_color, outline="")
        self.create_rectangle(cx + 6, cy + h - 4, cx + 16, cy + h - 1, fill=tail_color, outline="")
        if is_braking:
            self.create_oval(cx - 24, cy + h - 6, cx - 4, cy + h + 11, fill="#EF4444", stipple="gray50", outline="")
            self.create_oval(cx + 4, cy + h - 6, cx + 24, cy + h + 11, fill="#EF4444", stipple="gray50", outline="")

    def _draw_hud(self) -> None:
        self.create_rectangle(12, 10, self.CANVAS_W - 12, 52, fill="#0F172A", outline="#334155", width=2)

        if self.mode == "RACE":
            lap = min(self.RACE_LAPS, int(self.distance_m // (self.RACE_TOTAL_METERS / self.RACE_LAPS)) + 1)
            pct = min(100, int((self.distance_m / self.RACE_TOTAL_METERS) * 100))
            self.create_text(
                24, 31, anchor="w",
                text=f"RACE POS: {self.race_rank}/4   |   LAP: {lap}/{self.RACE_LAPS}   |   {pct}%",
                fill="#FACC15", font=("Segoe UI", 11, "bold"),
            )
            self.create_text(
                self.CANVAS_W - 24, 31, anchor="e",
                text=f"TIME: {self.race_time_sec:.1f}s",
                fill="#38BDF8", font=("Segoe UI", 11, "bold"),
            )
        else:
            hearts = "♥ " * self.lives + "♡ " * (3 - self.lives)
            self.create_text(
                26, 31, anchor="w",
                text=f"SCORE: {self.score}   |   BEST: {self.high_score}   |   DIST: {int(self.distance_m)}m",
                fill="#F8FAFC", font=("Segoe UI", 11, "bold"),
            )
            self.create_text(
                self.CANVAS_W - 24, 31, anchor="e",
                text=f"LIVES: {hearts.strip()}",
                fill="#F87171", font=("Segoe UI", 11, "bold"),
            )

            # Traffic Signal Widget (Highway mode only)
            sig_x, sig_y = self.CANVAS_W - 55, 118
            self.create_rectangle(sig_x - 24, sig_y - 52, sig_x + 24, sig_y + 52, fill="#0F172A", outline="#475569", width=2)
            for idx, (state_name, active_col, dim_col) in enumerate((
                ("RED", "#EF4444", "#450A0A"),
                ("YELLOW", "#FACC15", "#422006"),
                ("GREEN", "#22C55E", "#052E16"),
            )):
                ly = sig_y - 30 + idx * 30
                fill_c = active_col if self.signal_state == state_name else dim_col
                self.create_oval(sig_x - 11, ly - 11, sig_x + 11, ly + 11, fill=fill_c, outline="")

        # Speedometer + Steer + 3-State Pedals (GAS / SLOW / STOP)
        self.create_rectangle(12, self.CANVAS_H - 114, 198, self.CANVAS_H - 12, fill="#0F172A", outline="#334155", width=2)
        self.create_text(
            24, self.CANVAS_H - 93, anchor="w",
            text=f"{int(self.speed)} km/h",
            fill="#38BDF8", font=("Segoe UI", 18, "bold"),
        )
        steer_txt = {"LEFT": "< LEFT", "RIGHT": "RIGHT >", "CENTER": "CENTER"}.get(self.steer_direction, "CENTER")
        self.create_text(
            24, self.CANVAS_H - 64, anchor="w",
            text=f"STEER: {steer_txt}",
            fill="#FBBF24", font=("Segoe UI", 10, "bold"),
        )

        gas_on = self.last_command == "ACCELERATE"
        coast_on = self.last_command == "COAST"
        stop_on = self.last_command == "STOP"

        for x1, x2, label, active, col_on, border in (
            (22, 74, "RACE", gas_on, "#16A34A", "#22C55E"),
            (80, 132, "COAST", coast_on, "#D97706", "#FBBF24"),
            (138, 188, "BRAKE", stop_on, "#DC2626", "#EF4444"),
        ):
            self.create_rectangle(
                x1, self.CANVAS_H - 44, x2, self.CANVAS_H - 22,
                fill=col_on if active else "#1E293B",
                outline=border, width=1,
            )
            self.create_text((x1 + x2) / 2, self.CANVAS_H - 33, text=label, fill="#FFFFFF", font=("Segoe UI", 8, "bold"))

        # Rotating Steering Wheel Widget (Bottom-Right)
        self._draw_steering_wheel(self.CANVAS_W - 58, self.CANVAS_H - 58)

        if self.banner_timer > 0:
            self.create_rectangle(135, 62, self.CANVAS_W - 135, 92, fill="#0F172A", outline=self.banner_color, width=2)
            self.create_text(
                self.CANVAS_W / 2, 77,
                text=self.banner_text,
                fill=self.banner_color,
                font=("Segoe UI", 10, "bold"),
            )

        if self.race_finished:
            ordinal = {1: "1st PLACE!", 2: "2nd PLACE!", 3: "3rd PLACE!", 4: "4th PLACE"}.get(self.race_rank, "FINISHED!")
            box_col = "#22C55E" if self.race_rank == 1 else "#38BDF8"
            self.create_rectangle(120, 185, self.CANVAS_W - 120, 345, fill="#0F172A", outline=box_col, width=3)
            self.create_text(
                self.CANVAS_W / 2, 226,
                text=f"RACE COMPLETE — {ordinal}",
                fill=box_col, font=("Segoe UI", 20, "bold"),
            )
            self.create_text(
                self.CANVAS_W / 2, 268,
                text=f"Time: {self.race_time_sec:.1f}s   |   Score: {self.score}",
                fill="#F8FAFC", font=("Segoe UI", 13, "bold"),
            )
            self.create_text(
                self.CANVAS_W / 2, 308,
                text="Click 'Restart Game' (or press R) to race again!",
                fill="#94A3B8", font=("Segoe UI", 10),
            )
        elif self.game_over:
            self.create_rectangle(130, 190, self.CANVAS_W - 130, 340, fill="#0F172A", outline="#EF4444", width=3)
            self.create_text(self.CANVAS_W / 2, 232, text="GAME OVER", fill="#EF4444", font=("Segoe UI", 24, "bold"))
            self.create_text(
                self.CANVAS_W / 2, 272,
                text=f"Final Score: {self.score}   |   Distance: {int(self.distance_m)}m",
                fill="#F8FAFC", font=("Segoe UI", 13, "bold"),
            )
            self.create_text(
                self.CANVAS_W / 2, 308,
                text="Click 'Restart Game' (or press R) to play again.",
                fill="#94A3B8", font=("Segoe UI", 10),
            )

    def _draw_steering_wheel(self, wx: float, wy: float) -> None:
        """Draw a live rotating racing steering wheel on the HUD."""
        r = 36
        self.create_oval(
            wx - r - 6, wy - r - 6, wx + r + 6, wy + r + 6,
            fill="#0F172A", outline="#334155", width=2,
        )
        # Outer rim
        self.create_oval(wx - r, wy - r, wx + r, wy + r, outline="#E2E8F0", width=6)

        rad = math.radians(self.steer_angle)
        # Spokes rotated by steering angle (-90 deg = top marker, +30/+150/+270 spokes)
        for base_deg in (0.0, 120.0, 240.0):
            ang = math.radians(base_deg - 90.0) + rad
            x2 = wx + (r - 2) * math.cos(ang)
            y2 = wy + (r - 2) * math.sin(ang)
            self.create_line(wx, wy, x2, y2, fill="#94A3B8", width=4)

        # Top-center red racing alignment stripe on rim
        top_ang = math.radians(-90.0) + rad
        mx = wx + r * math.cos(top_ang)
        my = wy + r * math.sin(top_ang)
        self.create_oval(mx - 4, my - 4, mx + 4, my + 4, fill="#EF4444", outline="")

        # Center hub
        self.create_oval(wx - 10, wy - 10, wx + 10, wy + 10, fill="#1E293B", outline="#EF4444", width=2)
