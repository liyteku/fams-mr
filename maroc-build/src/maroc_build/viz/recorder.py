"""Dual-viewpoint MuJoCo MP4 video recorder with live HUD overlay (CJK + ASCII)."""

from __future__ import annotations

import os
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING

import mujoco
import numpy as np

if TYPE_CHECKING:
    from maroc_build.coord.bus import MotionBus
    from maroc_build.sim.scene import Scene

_FONT_CANDIDATES = (
    "/usr/share/fonts/opentype/noto/NotoSerifCJK-Regular.ttc",
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
)


def _load_font(size: int):
    from PIL import ImageFont

    for candidate in _FONT_CANDIDATES:
        if Path(candidate).exists():
            try:
                return ImageFont.truetype(candidate, size=size)
            except OSError:
                continue
    return ImageFont.load_default()


class VideoRecorder:
    """Records synchronized dual-camera (`overview` + `workcell_top`) MP4 video with a live HUD.

    Attach directly to a `MotionBus` via `bus.add_post_tick(recorder.on_tick)` or call
    `capture()` manually. Requires the optional `video` extra (`imageio`, `imageio-ffmpeg`, `pillow`).
    """

    def __init__(
        self,
        scene: Scene,
        out_path: str | Path,
        *,
        panel_width: int = 480,
        panel_height: int = 360,
        hud_height: int = 72,
        fps: int = 15,
        speed: float = 3.0,
        shadows: bool = False,
        cameras: tuple[str, str] = ("overview", "workcell_top"),
        status_fn: Callable[[], dict[str, str]] | None = None,
    ) -> None:
        os.environ.setdefault("MUJOCO_GL", "egl")
        import imageio.v2 as imageio

        self.scene = scene
        self.out_path = Path(out_path)
        self.out_path.parent.mkdir(parents=True, exist_ok=True)
        self.panel_w = panel_width
        self.panel_h = panel_height
        self.hud_h = hud_height
        self.fps = fps
        self.speed = speed
        self.cameras = cameras
        self.status_fn = status_fn

        self._frame_dt = float(speed) / float(fps)
        self._last_capture_t = -1e9
        self.frames_written = 0
        self.header_text = "MAROC-Build 4-Arm Conveyor Assembly"
        self.subtitle_text = ""
        self.sensor_label = "TRUTH"

        self._renderer = mujoco.Renderer(scene.model, height=panel_height, width=panel_width)
        if not shadows:
            self._renderer._scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = 0
            self._renderer._scene.flags[mujoco.mjtRndFlag.mjRND_REFLECTION] = 0
        self._writer = imageio.get_writer(
            str(self.out_path),
            fps=fps,
            codec="libx264",
            quality=7,
            macro_block_size=16,
        )
        self._font_lg = _load_font(16)
        self._font_sm = _load_font(13)
        self._closed = False

    def set_banner(self, header: str, subtitle: str = "", sensor_label: str | None = None) -> None:
        self.header_text = header
        self.subtitle_text = subtitle
        if sensor_label is not None:
            self.sensor_label = sensor_label

    def _compose_frame(self, bus: MotionBus | None = None) -> np.ndarray:
        from PIL import Image, ImageDraw

        panels: list[np.ndarray] = []
        for cam in self.cameras:
            self._renderer.update_scene(self.scene.data, camera=cam)
            panels.append(self._renderer.render())
        body = np.concatenate(panels, axis=1)  # (panel_h, 2*panel_w, 3)

        total_w = body.shape[1]
        canvas = Image.new("RGB", (total_w, self.hud_h + self.panel_h), (17, 24, 39))
        canvas.paste(Image.fromarray(body), (0, self.hud_h))
        draw = ImageDraw.Draw(canvas)

        # Subtle divider between HUD and views, and between left/right camera views.
        draw.line([(0, self.hud_h - 1), (total_w, self.hud_h - 1)], fill=(55, 65, 81), width=2)
        draw.line(
            [(self.panel_w, self.hud_h), (self.panel_w, self.hud_h + self.panel_h)],
            fill=(31, 41, 55),
            width=2,
        )

        # Camera corner labels
        for idx, label in enumerate(("3/4 Overview", "Top-Down Workcell")):
            x0 = idx * self.panel_w + 10
            y0 = self.hud_h + 8
            draw.rectangle([x0 - 4, y0 - 2, x0 + 135, y0 + 18], fill=(17, 24, 39))
            draw.text((x0, y0), label, fill=(209, 213, 219), font=self._font_sm)

        # HUD Line 1: instruction/title + right-side telemetry
        t_val = bus.t if bus is not None else 0.0
        extra = self.status_fn() if self.status_fn is not None else {}
        progress = extra.get("progress", "")
        right_str = f"t={t_val:5.1f}s | {progress} | Sensor: {self.sensor_label}".replace("|  |", "|")
        draw.text((12, 8), self.header_text[:48], fill=(249, 250, 251), font=self._font_lg)
        draw.text((total_w - 315, 10), right_str, fill=(96, 165, 250), font=self._font_sm)

        # HUD Line 2: 4-arm live status badges
        arm_colors = {
            "A": (251, 191, 36),
            "B": (245, 158, 11),
            "C": (52, 211, 153),
            "D": (16, 185, 129),
        }
        col_w = total_w // 4
        for idx, arm_name in enumerate(("A", "B", "C", "D")):
            x = 12 + idx * col_w
            if bus is not None and arm_name in bus.bb.arms:
                st = bus.bb.arms[arm_name]
                intent = st.intent or st.state
            else:
                intent = "idle"
            badge = f"[{arm_name}] {intent[:24]}"
            draw.text((x, 40), badge, fill=arm_colors[arm_name], font=self._font_sm)

        return np.asarray(canvas, dtype=np.uint8)

    def capture(self, bus: MotionBus | None = None) -> None:
        if self._closed:
            return
        frame = self._compose_frame(bus)
        self._writer.append_data(frame)
        self.frames_written += 1

    def on_tick(self, bus: MotionBus) -> None:
        if self._closed:
            return
        if bus.t - self._last_capture_t >= self._frame_dt - 1e-6:
            self._last_capture_t = bus.t
            self.capture(bus)

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            self._writer.close()
        finally:
            try:
                self._renderer.close()
            except Exception:
                pass

    def __enter__(self) -> VideoRecorder:
        return self

    def __exit__(self, *_exc) -> None:
        self.close()
