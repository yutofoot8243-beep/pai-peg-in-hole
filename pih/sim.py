"""シミュレーション実行・軌道生成・記録の共通部品。"""
from __future__ import annotations

from dataclasses import dataclass, field

import mujoco
import numpy as np

from .scene import SceneConfig, build_model, set_hole_position


def min_jerk(p0: np.ndarray, p1: np.ndarray, s: float) -> np.ndarray:
    """最小躍度補間（0<=s<=1）。"""
    s = float(np.clip(s, 0.0, 1.0))
    a = 10 * s**3 - 15 * s**4 + 6 * s**5
    return p0 + (p1 - p0) * a


@dataclass
class Log:
    t: list = field(default_factory=list)
    tip: list = field(default_factory=list)
    target: list = field(default_factory=list)
    force: list = field(default_factory=list)      # ペグが受ける接触力（ワールド座標）
    tau: list = field(default_factory=list)

    def arrays(self) -> dict[str, np.ndarray]:
        return {k: np.asarray(v) for k, v in self.__dict__.items()}


class Sim:
    def __init__(self, cfg: SceneConfig = SceneConfig(), render: bool = False,
                 width: int = 960, height: int = 540):
        self.cfg = cfg
        self.m = build_model(cfg)
        self.d = mujoco.MjData(self.m)
        self.peg_gid = self.m.geom("peg").id
        self.tip_sid = self.m.site("peg_tip").id
        self.renderer = mujoco.Renderer(self.m, height, width) if render else None
        self.frames: dict[str, list[np.ndarray]] = {}
        self.log = Log()

    # ------------------------------------------------------------------
    def reset(self, hole_xy=(0.55, 0.0), q0: np.ndarray | None = None):
        set_hole_position(self.m, hole_xy)
        mujoco.mj_resetDataKeyframe(self.m, self.d, 0)
        if q0 is not None:
            self.d.qpos[:7] = q0
        mujoco.mj_forward(self.m, self.d)
        self.frames = {}
        self.log = Log()

    @property
    def tip(self) -> np.ndarray:
        return self.d.site_xpos[self.tip_sid].copy()

    @property
    def hole_xy(self) -> np.ndarray:
        return self.m.body_pos[self.m.body("hole").id, :2].copy()

    def contact_force(self) -> np.ndarray:
        """ペグに働く接触力の合計（ワールド座標, N）。"""
        f_total = np.zeros(3)
        f6 = np.zeros(6)
        for i in range(self.d.ncon):
            c = self.d.contact[i]
            if self.peg_gid not in (c.geom1, c.geom2):
                continue
            mujoco.mj_contactForce(self.m, self.d, i, f6)
            frame = c.frame.reshape(3, 3)
            f_world = frame.T @ f6[:3]
            # contact.frame の法線は geom1 → geom2 向き。ペグが受ける力に向きを揃える
            f_total += -f_world if c.geom1 == self.peg_gid else f_world
        return f_total

    def step(self, tau: np.ndarray, target: np.ndarray | None = None):
        self.d.ctrl[:7] = tau
        mujoco.mj_step(self.m, self.d)
        lg = self.log
        lg.t.append(self.d.time)
        lg.tip.append(self.tip)
        lg.target.append(np.full(3, np.nan) if target is None else target.copy())
        lg.force.append(self.contact_force())
        lg.tau.append(tau.copy())

    def capture(self, cameras=("front", "close")):
        if self.renderer is None:
            return
        for cam in cameras:
            self.renderer.update_scene(self.d, camera=cam)
            self.frames.setdefault(cam, []).append(self.renderer.render().copy())

    # ------------------------------------------------------------------
    def inserted_depth(self) -> float:
        """穴の入口（上面）からのペグ先端の深さ [m]。穴の外なら 0。"""
        tip = self.tip
        inside = np.all(np.abs(tip[:2] - self.hole_xy) < self.cfg.hole_half + 1e-3)
        return max(0.0, self.cfg.hole_depth - tip[2]) if inside else 0.0

    def success(self, depth: float = 0.030) -> bool:
        return self.inserted_depth() >= depth
