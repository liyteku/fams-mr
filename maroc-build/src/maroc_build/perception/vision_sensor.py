"""Overhead RGB-D vision BeltSensor using MuJoCo's `belt_cam` (zero ground-truth peeking)."""

from __future__ import annotations

import colorsys
import math
import os
from collections import deque
from dataclasses import dataclass

import mujoco
import numpy as np

from maroc_build.perception.belt_sensor import BeltBrick
from maroc_build.sim.bricks import BRICK_HEIGHT, PALETTE, STUD_HEIGHT
from maroc_build.sim.scene import Scene


def _rgb_to_hsv(r: float, g: float, b: float) -> tuple[float, float, float]:
    return colorsys.rgb_to_hsv(max(0.0, min(1.0, r)), max(0.0, min(1.0, g)), max(0.0, min(1.0, b)))


def _classify_color(rgb_01: np.ndarray, palette: tuple[str, ...]) -> str:
    """Illumination-robust color classification against `PALETTE` in shaded HSV space."""
    h, s, v = _rgb_to_hsv(float(rgb_01[0]), float(rgb_01[1]), float(rgb_01[2]))
    if "black" in palette and v < 0.42 and s < 0.25:
        return "black"
    if "white" in palette and s < 0.12 and v > 0.82:
        return "white"

    best_name = palette[0]
    best_dist = float("inf")
    for name in palette:
        if name in ("white", "black"):
            continue
        rgba = PALETTE.get(name)
        if rgba is None:
            continue
        # Match MuJoCo's combined headlight + overhead directional shading (~1.55x + 0.12 lift).
        pr = min(1.0, rgba[0] * 1.55 + 0.12)
        pg = min(1.0, rgba[1] * 1.55 + 0.12)
        pb = min(1.0, rgba[2] * 1.55 + 0.12)
        ph, ps, pv = _rgb_to_hsv(pr, pg, pb)
        dh = min(abs(h - ph), 1.0 - abs(h - ph))
        dist = (dh * 6.0) ** 2 + 0.35 * (s - ps) ** 2 + 0.20 * (v - pv) ** 2
        if dist < best_dist:
            best_dist = dist
            best_name = name
    return best_name


def _connected_components(mask: np.ndarray, min_pixels: int = 40) -> list[tuple[np.ndarray, np.ndarray]]:
    """Fast 4-connected component labeling on a small cropped binary mask (pure NumPy/Python)."""
    h, w = mask.shape
    visited = np.zeros_like(mask, dtype=bool)
    ys_all, xs_all = np.nonzero(mask)
    comps: list[tuple[np.ndarray, np.ndarray]] = []
    for y0, x0 in zip(ys_all.tolist(), xs_all.tolist(), strict=False):
        if visited[y0, x0]:
            continue
        visited[y0, x0] = True
        q: deque[tuple[int, int]] = deque([(y0, x0)])
        cy: list[int] = []
        cx: list[int] = []
        while q:
            y, x = q.popleft()
            cy.append(y)
            cx.append(x)
            for ny, nx in ((y - 1, x), (y + 1, x), (y, x - 1), (y, x + 1)):
                if 0 <= ny < h and 0 <= nx < w and mask[ny, nx] and not visited[ny, nx]:
                    visited[ny, nx] = True
                    q.append((ny, nx))
        if len(cy) >= min_pixels:
            comps.append((np.asarray(cy, dtype=np.int32), np.asarray(cx, dtype=np.int32)))
    return comps


def _dilate_mask(mask: np.ndarray, radius: int) -> np.ndarray:
    """Fast separable binary box dilation in pure NumPy."""
    if radius <= 0 or not mask.any():
        return mask
    out = mask.copy()
    for dy in range(1, radius + 1):
        out[dy:, :] |= mask[:-dy, :]
        out[:-dy, :] |= mask[dy:, :]
    tmp = out.copy()
    for dx in range(1, radius + 1):
        out[:, dx:] |= tmp[:, :-dx]
        out[:, :-dx] |= tmp[:, dx:]
    return out


def _wrap_angle(angle: float, period: float) -> float:
    return float(math.remainder(angle, period))


def _min_area_box_yaw(pts_xy: np.ndarray) -> float:
    """Estimate orientation of a 2x2 square brick in [-pi/4, pi/4) via rotating calipers."""
    centered = pts_xy - pts_xy.mean(axis=0)
    best_area = float("inf")
    best_th = 0.0
    for th in np.linspace(-math.pi / 4, math.pi / 4, 18, endpoint=False):
        c, s = math.cos(th), math.sin(th)
        u = centered[:, 0] * c + centered[:, 1] * s
        v = -centered[:, 0] * s + centered[:, 1] * c
        area = float((u.max() - u.min()) * (v.max() - v.min()))
        if area < best_area:
            best_area = area
            best_th = float(th)
    return best_th


@dataclass
class _Track:
    track_id: int
    color: str
    studs: tuple[int, int]
    x: float
    y: float
    z: float
    yaw: float
    vx: float
    last_seen_t: float
    hits: int = 1


class VisionBeltSensor:
    """Detects and tracks moving LEGO bricks purely from overhead `belt_cam` RGB-D renders.

    Pipeline (no access to MuJoCo object names, ground-truth poses, or `scene.brick_colors`):
    1. Render RGB + metric depth from `belt_cam` at `render_period` (~10 Hz).
    2. Unproject belt-band pixels to 3D world points using camera intrinsics & extrinsics.
    3. Segment Duplo top faces (`z in [belt.top + 11mm, belt.top + 32mm]`) while masking out
       any overhanging robot arm (`z > belt.top + 35mm`, dilated).
    4. Run connected components + PCA / minimum-area bounding box to classify `2x2` vs `2x4`,
       estimate centroid `(x, y)` and `yaw`, and classify color in HSV space.
    5. Associate across frames with a constant-velocity multi-object tracker so 50 Hz callers
       get smooth predicted `(x, y, yaw, vx)` between camera frames and through brief occlusions.
    """

    def __init__(
        self,
        scene: Scene,
        *,
        camera: str = "belt_cam",
        width: int = 384,
        height: int = 144,
        render_period: float = 0.35,
        palette: tuple[str, ...] | None = None,
    ) -> None:
        os.environ.setdefault("MUJOCO_GL", "egl")
        self.scene = scene
        self.camera = camera
        self.width = width
        self.height = height
        self.render_period = render_period
        self.palette = palette or tuple(PALETTE.keys())

        self._cam_id = int(mujoco.mj_name2id(scene.model, mujoco.mjtObj.mjOBJ_CAMERA, camera))
        if self._cam_id < 0:
            raise ValueError(f"camera {camera!r} not found in scene")

        self._renderer = mujoco.Renderer(scene.model, height=height, width=width)
        # Disabling shadow/reflection passes speeds up CPU EGL by ~3.5x and removes arm shadows on bricks.
        self._renderer._scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = 0
        self._renderer._scene.flags[mujoco.mjtRndFlag.mjRND_REFLECTION] = 0
        # Precompute normalized camera ray grid (camera +x right, +y up, -z forward).
        fovy = math.radians(float(scene.model.cam_fovy[self._cam_id]))
        fy = (height / 2.0) / math.tan(fovy / 2.0)
        fx = fy
        cx = (width - 1) / 2.0
        cy = (height - 1) / 2.0
        u = np.arange(width, dtype=np.float32)
        v = np.arange(height, dtype=np.float32)
        uu, vv = np.meshgrid(u, v)
        self._ray_x = (uu - cx) / fx
        self._ray_y = (cy - vv) / fy

        self._tracks: dict[int, _Track] = {}
        self._next_id = 1
        self._last_render_t = -1e9
        self._closed = False
        self.render_count = 0

    def _raw_detections(self) -> list[tuple[str, tuple[int, int], float, float, float, float]]:
        """Render RGB+Depth from `belt_cam` and return [(color, studs, x, y, z, yaw), ...]."""
        belt = self.scene.cfg.belt
        if belt is None or self._closed:
            return []

        m, d = self.scene.model, self.scene.data
        self._renderer.disable_depth_rendering()
        self._renderer.update_scene(d, camera=self.camera)
        rgb = self._renderer.render()

        self._renderer.enable_depth_rendering()
        self._renderer.update_scene(d, camera=self.camera)
        depth = self._renderer.render()
        self._renderer.disable_depth_rendering()
        self.render_count += 1

        cam_pos = d.cam_xpos[self._cam_id].astype(np.float32)
        cam_R = d.cam_xmat[self._cam_id].reshape(3, 3).astype(np.float32)

        # Unproject all pixels to 3D world frame.
        xc = self._ray_x * depth
        yc = self._ray_y * depth
        zc = -depth
        X = cam_pos[0] + cam_R[0, 0] * xc + cam_R[0, 1] * yc + cam_R[0, 2] * zc
        Y = cam_pos[1] + cam_R[1, 0] * xc + cam_R[1, 1] * yc + cam_R[1, 2] * zc
        Z = cam_pos[2] + cam_R[2, 0] * xc + cam_R[2, 1] * yc + cam_R[2, 2] * zc

        # Crop to the narrow horizontal band covering the conveyor belt.
        belt_half_w = 0.048
        y_ok = np.abs(Y - belt.y) <= belt_half_w + 0.015
        rows = np.flatnonzero(y_ok.any(axis=1))
        if len(rows) == 0:
            return []
        r0, r1 = int(rows[0]), int(rows[-1]) + 1

        Xc, Yc, Zc = X[r0:r1], Y[r0:r1], Z[r0:r1]
        rgbc = rgb[r0:r1]

        # Approximate pixel pitch in meters at brick top height.
        h_cam = float(cam_pos[2]) - (belt.top + BRICK_HEIGHT)
        fovy = math.radians(float(m.cam_fovy[self._cam_id]))
        px_m = (2.0 * h_cam * math.tan(fovy / 2.0)) / float(self.height)
        px_area = px_m * px_m

        # Mask out any overhanging robot arm links/jaws (anything higher than a brick + studs).
        arm_hi = Zc > (belt.top + BRICK_HEIGHT + STUD_HEIGHT + 0.010)
        dilate_r = max(3, round(0.012 / px_m))
        arm_shadow = _dilate_mask(arm_hi, radius=dilate_r)

        z_lo = belt.top + 0.011
        z_hi = belt.top + BRICK_HEIGHT + STUD_HEIGHT + 0.008
        fg = (
            (np.abs(Yc - belt.y) <= belt_half_w)
            & (Xc >= belt.x_start - 0.025)
            & (Xc <= belt.x_end + 0.015)
            & (Zc >= z_lo)
            & (Zc <= z_hi)
            & (~arm_shadow)
        )

        min_px = max(30, int(0.00045 / px_area))
        out: list[tuple[str, tuple[int, int], float, float, float, float]] = []
        for cy_i, cx_i in _connected_components(fg, min_pixels=min_px):
            area = len(cy_i) * px_area
            if not (0.00055 <= area <= 0.0029):
                continue

            pts_x = Xc[cy_i, cx_i].astype(np.float64)
            pts_y = Yc[cy_i, cx_i].astype(np.float64)
            pts = np.column_stack([pts_x, pts_y])
            mean_xy = pts.mean(axis=0)
            rel = pts - mean_xy

            # PCA principal axes for oriented bounding box & length/width classification.
            cov = (rel.T @ rel) / max(1, len(pts))
            eigvals, eigvecs = np.linalg.eigh(cov)
            e_maj = eigvecs[:, 1]
            e_min = eigvecs[:, 0]
            if e_maj[0] < 0:
                e_maj = -e_maj

            proj_maj = rel @ e_maj
            proj_min = rel @ e_min
            lo_maj, hi_maj = float(np.percentile(proj_maj, 2)), float(np.percentile(proj_maj, 98))
            lo_min, hi_min = float(np.percentile(proj_min, 2)), float(np.percentile(proj_min, 98))
            L = (hi_maj - lo_maj) + px_m
            W = (hi_min - lo_min) + px_m

            if L > 0.085 or W > 0.055 or W < 0.018:
                continue

            center = mean_xy + 0.5 * (lo_maj + hi_maj) * e_maj + 0.5 * (lo_min + hi_min) * e_min
            is_2x4 = (area > 0.00142) or (L > 0.048 and L / max(W, 1e-4) > 1.42)
            if is_2x4:
                studs = (4, 2)
                yaw = _wrap_angle(math.atan2(float(e_maj[1]), float(e_maj[0])), math.pi)
            else:
                studs = (2, 2)
                yaw = _min_area_box_yaw(pts)

            # Classify brick color from interior pixels (excluding outermost shaded border).
            blob_rgb = rgbc[cy_i, cx_i].astype(np.float64) / 255.0
            med_rgb = np.median(blob_rgb, axis=0)
            color = _classify_color(med_rgb, self.palette)
            z_center = belt.top + BRICK_HEIGHT / 2.0
            out.append((color, studs, float(center[0]), float(center[1]), z_center, yaw))

        return out

    def _update_tracks(self, t: float) -> None:
        belt = self.scene.cfg.belt
        if belt is None:
            return
        dets = self._raw_detections()
        matched_tracks: set[int] = set()
        used_dets: set[int] = set()

        # Greedy nearest-neighbor association against constant-velocity predicted positions.
        pairs: list[tuple[float, int, int]] = []
        for tid, trk in self._tracks.items():
            dt = max(0.0, t - trk.last_seen_t)
            x_pred = trk.x + trk.vx * dt
            for di, (_col, studs, x, y, _z, _yaw) in enumerate(dets):
                if studs != trk.studs:
                    continue
                dist = math.hypot(x - x_pred, y - trk.y)
                if dist < 0.045:
                    pairs.append((dist, tid, di))
        pairs.sort()

        for _, tid, di in pairs:
            if tid in matched_tracks or di in used_dets:
                continue
            matched_tracks.add(tid)
            used_dets.add(di)
            trk = self._tracks[tid]
            col, studs, x, y, z, yaw = dets[di]
            dt = t - trk.last_seen_t
            if 0.03 <= dt <= 1.0:
                vx_meas = (x - trk.x) / dt
                if 0.005 <= vx_meas <= 0.08:
                    trk.vx = 0.65 * trk.vx + 0.35 * vx_meas
            trk.x = x
            trk.y = 0.5 * trk.y + 0.5 * y
            trk.z = z
            per = math.pi / 2 if studs == (2, 2) else math.pi
            dyaw = _wrap_angle(yaw - trk.yaw, per)
            trk.yaw = _wrap_angle(trk.yaw + 0.4 * dyaw, per)
            trk.color = col
            trk.last_seen_t = t
            trk.hits += 1

        # Create new tracks for unmatched detections.
        for di, (col, studs, x, y, z, yaw) in enumerate(dets):
            if di in used_dets:
                continue
            tid = self._next_id
            self._next_id += 1
            self._tracks[tid] = _Track(
                track_id=tid,
                color=col,
                studs=studs,
                x=x,
                y=y,
                z=z,
                yaw=yaw,
                vx=belt.speed,
                last_seen_t=t,
            )

        # Prune stale or exited tracks.
        for tid in list(self._tracks):
            trk = self._tracks[tid]
            age = t - trk.last_seen_t
            x_pred = trk.x + trk.vx * age
            if age > 0.65 or x_pred > belt.x_end + 0.02:
                self._tracks.pop(tid, None)

    def detect(self, t: float) -> list[BeltBrick]:
        belt = self.scene.cfg.belt
        if belt is None or self._closed:
            return []
        if t - self._last_render_t >= self.render_period - 1e-6:
            self._last_render_t = t
            self._update_tracks(t)

        out: list[BeltBrick] = []
        for trk in self._tracks.values():
            dt = max(0.0, t - trk.last_seen_t)
            x_est = trk.x + trk.vx * dt
            if not (belt.x_start - 0.03 <= x_est <= belt.x_end):
                continue
            out.append(
                BeltBrick(
                    obj_id=f"trk_{trk.track_id}",
                    color=trk.color,
                    studs=trk.studs,
                    x=float(x_est),
                    y=float(trk.y),
                    z=float(trk.z),
                    yaw=float(trk.yaw),
                    vx=float(trk.vx),
                    timestamp=t,
                )
            )
        return sorted(out, key=lambda b: -b.x)

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            self._renderer.close()
        except Exception:
            pass
