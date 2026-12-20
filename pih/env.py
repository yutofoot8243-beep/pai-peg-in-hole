"""残差強化学習用の Gymnasium 環境。

構成
  * 低レベル：操作空間インピーダンス制御（500 Hz）
  * ベース方策：推定した穴の真上から一定速度で押し下げる
  * 残差方策（学習）：25 Hz で目標位置の xy 補正量 Δ を出す
      target_xy = estimate_xy + offset,   offset += action * step_mm

方策の観測には真の穴位置を含めない（推定位置との差、速度、手首の力覚、補正量、時間のみ）。
報酬の計算だけにシミュレータの真値を使う（privileged reward）。
"""
from __future__ import annotations

import gymnasium as gym
import mujoco
import numpy as np
from gymnasium import spaces

from .controller import R_DOWN, ImpedanceController, ImpedanceGains, JointPDController
from .scene import SceneConfig
from .sim import Sim

CTRL_HZ = 500
POLICY_HZ = 25
SUBSTEPS = CTRL_HZ // POLICY_HZ


class PegInHoleEnv(gym.Env):
    metadata = {"render_modes": ["rgb_array"], "render_fps": POLICY_HZ}

    def __init__(self, est_sigma: float = 0.002, est_max: float = 0.004,
                 episode_s: float = 5.0, step_mm: float = 0.6, max_offset: float = 0.008,
                 descent_speed: float = 0.03, push_force: float = 3.0, residual: bool = True,
                 release_inside: bool = True,
                 render_mode: str | None = None, cfg: SceneConfig = SceneConfig()):
        super().__init__()
        self.release_inside = release_inside
        self.sim = Sim(cfg, render=render_mode is not None)
        self.est_sigma, self.est_max = est_sigma, est_max
        self.max_steps = int(episode_s * POLICY_HZ)
        self.step_m = step_mm * 1e-3
        self.max_offset = max_offset
        self.descent_speed = descent_speed
        self.push_force = push_force
        self.residual = residual
        self.render_mode = render_mode

        gains = ImpedanceGains(k_pos=np.array([1500.0, 1500.0, 500.0]))
        self.ctrl = ImpedanceController(self.sim.m, gains)
        self._pd = JointPDController(self.sim.m)
        self.ft_f = self.sim.m.sensor("ft_force").adr[0]
        self.ft_t = self.sim.m.sensor("ft_torque").adr[0]

        self.action_space = spaces.Box(-1.0, 1.0, shape=(2,), dtype=np.float32)
        self.observation_space = spaces.Box(-np.inf, np.inf, shape=(15,), dtype=np.float32)

        self.external_estimate: np.ndarray | None = None  # 画像からの推定を外から与える場合

    # ------------------------------------------------------------------
    def _wrist_ft(self) -> tuple[np.ndarray, np.ndarray]:
        """手首（ペグ根元）の力・トルクをワールド座標で返す。"""
        sd = self.sim.d.sensordata
        R = self.sim.d.site_xmat[self.sim.m.site("ft_site").id].reshape(3, 3)
        return R @ sd[self.ft_f:self.ft_f + 3], R @ sd[self.ft_t:self.ft_t + 3]

    def _obs(self) -> np.ndarray:
        d = self.sim.d
        tip = self.sim.tip
        _, _, J = self.ctrl.rs.kinematics(d)
        v = (J @ d.qvel[:7])[:3]
        f, t = self._wrist_ft()
        rel = tip - np.array([self.est[0], self.est[1], self.sim.cfg.hole_depth])
        return np.concatenate([
            rel * 100.0,                      # [cm]
            v * 10.0,
            f / 20.0,
            t / 2.0,
            self.offset / self.max_offset,
            [self.k / self.max_steps],
        ]).astype(np.float32)

    def _place_robot_above(self, xy, z):
        """IK でペグ先端を (xy, z) に置いた姿勢から開始する（接近区間は省略）。"""
        sim = self.sim
        mujoco.mj_resetDataKeyframe(sim.m, sim.d, 0)
        mujoco.mj_forward(sim.m, sim.d)
        q = self._pd.ik(sim.d, np.array([xy[0], xy[1], z]), R_DOWN, iters=100, lam=1e-3)
        sim.d.qpos[:7] = q
        sim.d.qvel[:] = 0
        mujoco.mj_forward(sim.m, sim.d)
        self.ctrl.q_null = q.copy()

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        rng = self.np_random
        opts = options or {}
        hole = np.array(opts.get("hole_xy", [rng.uniform(0.45, 0.62), rng.uniform(-0.12, 0.12)]))
        self.sim.reset(hole_xy=hole)
        if "est_err" in opts:
            err = np.asarray(opts["est_err"], dtype=float)
        elif self.external_estimate is not None:
            err = self.external_estimate - hole
        else:
            err = np.clip(rng.normal(0, self.est_sigma, 2), -self.est_max, self.est_max)
        self.est = hole + err
        self.offset = np.zeros(2)
        self.k = 0
        self.z_start = self.sim.cfg.hole_depth + 0.008
        self.z_tgt = self.z_start
        if opts.get("approach"):
            self._approach(self.est, self.z_start)
        else:
            self._place_robot_above(self.est, self.z_start)
        return self._obs(), {"est_err": err}

    def _approach(self, xy, z, seconds: float = 2.5):
        """動画用：ホーム姿勢からインピーダンス制御で推定位置の真上まで移動する。"""
        from .sim import min_jerk
        sim = self.sim
        self.ctrl.q_null = sim.d.qpos[:7].copy()
        p0 = sim.tip
        p1 = np.array([xy[0], xy[1], z])
        n = int(seconds * CTRL_HZ)
        for i in range(n + CTRL_HZ // 2):
            s = min((i + 1) / n, 1.0)
            tgt = min_jerk(p0, p1, s)
            v = (tgt - min_jerk(p0, p1, i / n)) * CTRL_HZ if i < n else np.zeros(3)
            sim.step(self.ctrl(sim.d, tgt, R_DOWN, v_des=v), tgt)
            if self.render_mode and i % SUBSTEPS == 0:
                sim.capture()
        self.approach_steps = len(sim.log.t)

    def _target(self) -> np.ndarray:
        """z 軸はハイブリッド位置／力制御（第5回）。

        接触前：一定速度で目標を下げる（位置制御）
        接触後：押し付け力が F_push になるよう、目標を先端より F_push / k_z だけ下に置く（力制御）
        """
        f, _ = self._wrist_ft()
        press = -f[2]                     # 押し付け力（接触なしで ≈ -1 N：ペグの自重）
        kz = self.ctrl.g.k_pos[2]
        z_force = self.sim.tip[2] - self.push_force / kz
        z_free = self.z_tgt - self.descent_speed / POLICY_HZ
        self.z_tgt = max(z_free, z_force) if press > 0.5 * self.push_force else z_free
        self.z_tgt = max(self.z_tgt, -0.01)
        return np.array([self.est[0] + self.offset[0], self.est[1] + self.offset[1], self.z_tgt])

    def inside_hole(self) -> bool:
        """ペグ先端が穴の入口より下にある（＝穴に入った）か。ロボット自身の位置だけで判定する。"""
        return self.sim.tip[2] < self.sim.cfg.hole_depth - 0.002

    def step(self, action):
        a = np.clip(np.asarray(action, dtype=float), -1, 1) if self.residual else np.zeros(2)
        if self.release_inside and self.inside_hole():
            # 挿入フェーズ：探索をやめ、xy の目標を今の先端位置に合わせて横に押さない（全方式共通）
            a = np.zeros(2)
            self.offset = np.clip(self.sim.tip[:2] - self.est, -self.max_offset, self.max_offset)
        self.offset = np.clip(self.offset + a * self.step_m, -self.max_offset, self.max_offset)
        target = self._target()
        fmax = 0.0
        for i in range(SUBSTEPS):
            tau = self.ctrl(self.sim.d, target, R_DOWN)
            self.sim.step(tau, target)
            fmax = max(fmax, float(np.linalg.norm(self.sim.log.force[-1])))
            if self.render_mode and i % (SUBSTEPS // 1) == 0:
                self.sim.capture()
        self.k += 1

        tip = self.sim.tip
        xy_err = np.linalg.norm(tip[:2] - self.sim.hole_xy)
        depth = self.sim.inserted_depth()
        success = self.sim.success()
        reward = -20.0 * xy_err + 30.0 * depth - 0.002 * max(0.0, fmax - 25.0) - 0.01 * np.sum(a**2)
        if success:
            reward += 5.0
        terminated = bool(success)
        truncated = self.k >= self.max_steps
        info = {"success": success, "depth": depth, "xy_err": xy_err, "fmax": fmax,
                "est_err": self.est - self.sim.hole_xy}
        return self._obs(), float(reward), terminated, truncated, info

    def render(self):
        if self.sim.renderer is None:
            return None
        self.sim.renderer.update_scene(self.sim.d, camera="close")
        return self.sim.renderer.render()
