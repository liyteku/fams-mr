"""Damped least-squares inverse kinematics for one 5-DOF fixed-base SO101 arm."""

from __future__ import annotations

from dataclasses import dataclass

import mujoco
import numpy as np

from maroc_build.sim.arm import HOME_Q, Arm

UP = np.array([0.0, 0.0, 1.0])


@dataclass
class IKResult:
    q: np.ndarray
    ok: bool
    pos_err: float
    rot_err: float


def top_down_frame(closing_dir: np.ndarray) -> np.ndarray:
    """Gripper orientation with fingers pointing down and jaws closing along
    `closing_dir` (projected onto the horizontal plane)."""
    x = np.array([closing_dir[0], closing_dir[1], 0.0], dtype=float)
    x /= np.linalg.norm(x)
    z = UP
    return np.column_stack([x, np.cross(z, x), z])


def _rot_error(R: np.ndarray, R_des: np.ndarray) -> np.ndarray:
    """World-frame rotation error (quaternion-based; valid up to 180 deg)."""
    q, qd, qe = np.empty(4), np.empty(4), np.empty(4)
    mujoco.mju_mat2Quat(q, np.ascontiguousarray(R).ravel())
    mujoco.mju_mat2Quat(qd, np.ascontiguousarray(R_des).ravel())
    mujoco.mju_mulQuat(qe, qd, np.array([q[0], -q[1], -q[2], -q[3]]))
    if qe[0] < 0:
        qe = -qe
    return 2.0 * qe[1:]


class IKSolver:
    def __init__(self, model: mujoco.MjModel, arm: Arm):
        self.model = model
        self.arm = arm
        self.data = mujoco.MjData(model)
        self._jacp = np.zeros((3, model.nv))
        self._jacr = np.zeros((3, model.nv))
        reach = np.clip(HOME_Q, arm.lo, arm.hi)
        self._reach_seed = () if np.allclose(reach, arm.home_q) else (reach,)

    def fk(self, q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        self.data.qpos[self.arm.qadr] = q
        mujoco.mj_kinematics(self.model, self.data)
        s = self.arm.tcp_site
        return self.data.site_xpos[s].copy(), self.data.site_xmat[s].reshape(3, 3).copy()

    def solve(
        self,
        pos: np.ndarray,
        R_des: np.ndarray,
        q_init: np.ndarray,
        *,
        extra_seeds: tuple[np.ndarray, ...] = (),
        max_iters: int = 200,
        pos_tol: float = 1e-3,
        rot_tol: float = 2e-2,
        rot_weight: float = 0.25,
        damping: float = 1e-4,
    ) -> IKResult:
        arm, m, d = self.arm, self.model, self.data
        best: IKResult | None = None
        roll_seeds = []
        for roll in np.linspace(arm.lo[4] + 0.3, arm.hi[4] - 0.3, 5):
            s = np.array(q_init, dtype=float).copy()
            s[4] = roll
            roll_seeds.append(s)
        for seed in (q_init, *extra_seeds, *self._reach_seed, *roll_seeds):
            q = np.clip(np.asarray(seed, dtype=float).copy(), arm.lo, arm.hi)
            for _ in range(max_iters):
                d.qpos[arm.qadr] = q
                mujoco.mj_kinematics(m, d)
                mujoco.mj_comPos(m, d)
                p = d.site_xpos[arm.tcp_site]
                R = d.site_xmat[arm.tcp_site].reshape(3, 3)
                e_p = pos - p
                e_r = _rot_error(R, R_des)
                pe, re = float(np.linalg.norm(e_p)), float(np.linalg.norm(e_r))
                if pe < pos_tol and re < rot_tol:
                    break
                mujoco.mj_jacSite(m, d, self._jacp, self._jacr, arm.tcp_site)
                J = np.vstack([self._jacp[:, arm.dadr], rot_weight * self._jacr[:, arm.dadr]])
                e = np.concatenate([e_p, rot_weight * e_r])
                dq = J.T @ np.linalg.solve(J @ J.T + damping * np.eye(6), e)
                step = np.linalg.norm(dq)
                if step > 0.3:
                    dq *= 0.3 / step
                q = np.clip(q + dq, arm.lo, arm.hi)
            p, R = self.fk(q)
            pe = float(np.linalg.norm(pos - p))
            re = float(np.linalg.norm(_rot_error(R, R_des)))
            res = IKResult(q=q, ok=pe < pos_tol and re < rot_tol, pos_err=pe, rot_err=re)
            if res.ok:
                return res
            if best is None or pe + 0.1 * re < best.pos_err + 0.1 * best.rot_err:
                best = res
        assert best is not None
        return best

    def solve_top_down(
        self, pos: np.ndarray, closing_dir: np.ndarray, q_init: np.ndarray, **kw
    ) -> IKResult:
        """Top-down IK trying both signs of closing_dir; nearest to q_init wins."""
        results = [
            self.solve(
                pos,
                top_down_frame(sign * closing_dir),
                q_init,
                extra_seeds=(self.arm.home_q,),
                **kw,
            )
            for sign in (1.0, -1.0)
        ]
        ok = [r for r in results if r.ok]
        if ok:
            return min(ok, key=lambda r: float(np.abs(r.q - q_init).sum()))
        return min(results, key=lambda r: r.pos_err)
