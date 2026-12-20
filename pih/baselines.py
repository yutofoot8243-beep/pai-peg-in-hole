"""比較用の方策（学習なし）。"""
from __future__ import annotations

import numpy as np

from .env import POLICY_HZ, PegInHoleEnv


class ZeroPolicy:
    """補正なし：推定位置にそのまま押し込む。"""
    name = "base (no correction)"

    def reset(self):
        pass

    def __call__(self, env: PegInHoleEnv, obs):
        return np.zeros(2)


class SpiralSearchPolicy:
    """産業用ロボットで定番のスパイラル探索。

    接触（手首の下向き力 > 閾値）を検出したら、アルキメデスの螺旋
      r = pitch * θ / 2π
    に沿って目標 xy をずらしながら押し付け続ける。
    """
    name = "spiral search"

    def __init__(self, pitch: float = 0.0015, omega: float = 2 * np.pi * 1.0,
                 f_contact: float = 3.0):
        self.pitch, self.omega, self.f_contact = pitch, omega, f_contact
        self.reset()

    def reset(self):
        self.t0 = None

    def __call__(self, env: PegInHoleEnv, obs):
        f, _ = env._wrist_ft()
        t = env.k / POLICY_HZ
        if env.sim.tip[2] < env.sim.cfg.hole_depth - 0.002:   # 穴に入ったら探索をやめる
            return np.zeros(2)
        if self.t0 is None and f[2] < -self.f_contact:  # センサは「ペグが根元を押す力」：接触時に -z
            self.t0 = t
        if self.t0 is None:
            return np.zeros(2)
        theta = self.omega * (t - self.t0 + 1.0 / POLICY_HZ)
        r = self.pitch * theta / (2 * np.pi)
        desired = r * np.array([np.cos(theta), np.sin(theta)])
        return np.clip((desired - env.offset) / env.step_m, -1, 1)


class SB3Policy:
    def __init__(self, model, name="residual RL (SAC)"):
        self.model, self.name = model, name

    def reset(self):
        pass

    def __call__(self, env, obs):
        a, _ = self.model.predict(obs, deterministic=True)
        return a
