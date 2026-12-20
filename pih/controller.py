"""操作空間（タスク空間）インピーダンス制御と、比較用の関節空間位置制御。

講義との対応
  第2回: 回転行列・クォータニオンによる姿勢誤差
  第3回: ヤコビ行列 J(q)、減衰付き最小二乗による IK、零空間
  第4回: 質量行列 M(q)、コリオリ・重力項 h(q, qd)（重力補償）
  第5回: インピーダンス制御  F = K (x_d - x) - D xdot

トルク指令:
  tau = J^T F + h(q, qd) + N^T tau_null
  N^T = I - J^T Jbar^T,  Jbar = M^-1 J^T Λ,  Λ = (J M^-1 J^T)^-1（動的に整合な零空間射影）
"""
from __future__ import annotations

from dataclasses import dataclass, field

import mujoco
import numpy as np


def quat_from_mat(R: np.ndarray) -> np.ndarray:
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, np.ascontiguousarray(R).reshape(9))
    return q


def orientation_error(R_des: np.ndarray, R: np.ndarray) -> np.ndarray:
    """R を R_des に合わせる回転（ワールド座標の回転ベクトル）。"""
    q_des, q = quat_from_mat(R_des), quat_from_mat(R)
    q_inv = np.zeros(4)
    mujoco.mju_negQuat(q_inv, q)
    q_err = np.zeros(4)
    mujoco.mju_mulQuat(q_err, q_des, q_inv)
    if q_err[0] < 0:
        q_err = -q_err
    w = np.zeros(3)
    mujoco.mju_quat2Vel(w, q_err, 1.0)
    return w


# 下向き（ツールの z 軸がワールドの -z）の姿勢。ホーム姿勢と同じ向き（ツール x 軸 = ワールド -x）
R_DOWN = np.array([[-1.0, 0.0, 0.0],
                   [0.0, 1.0, 0.0],
                   [0.0, 0.0, -1.0]])


class RobotState:
    """MuJoCo から運動学・動力学の量を取り出す補助クラス。"""

    def __init__(self, model: mujoco.MjModel, site: str = "peg_tip"):
        self.m = model
        self.site_id = model.site(site).id
        self.n = 7
        self._jp = np.zeros((3, model.nv))
        self._jr = np.zeros((3, model.nv))
        self._M = np.zeros((model.nv, model.nv))

    def kinematics(self, d: mujoco.MjData):
        mujoco.mj_jacSite(self.m, d, self._jp, self._jr, self.site_id)
        J = np.vstack([self._jp[:, : self.n], self._jr[:, : self.n]])
        x = d.site_xpos[self.site_id].copy()
        R = d.site_xmat[self.site_id].reshape(3, 3).copy()
        return x, R, J

    def mass_matrix(self, d: mujoco.MjData) -> np.ndarray:
        mujoco.mj_fullM(self.m, d, self._M)  # MuJoCo 4.x の引数順
        return self._M[: self.n, : self.n].copy()


@dataclass
class ImpedanceGains:
    # 並進 [N/m]、回転 [Nm/rad]
    k_pos: np.ndarray = field(default_factory=lambda: np.array([800.0, 800.0, 800.0]))
    k_rot: np.ndarray = field(default_factory=lambda: np.array([60.0, 60.0, 60.0]))
    zeta: float = 1.0           # 減衰比
    k_null: float = 10.0        # 零空間の姿勢保持
    f_max: float = 60.0         # タスク空間の力の上限 [N]


class ImpedanceController:
    """操作空間インピーダンス制御（重力・コリオリ補償つき）。"""

    def __init__(self, model: mujoco.MjModel, gains: ImpedanceGains | None = None,
                 q_null: np.ndarray | None = None):
        self.rs = RobotState(model)
        self.g = gains or ImpedanceGains()
        self.q_null = q_null
        self.limits = model.actuator_ctrlrange.copy()
        self.last_wrench = np.zeros(6)

    def __call__(self, d: mujoco.MjData, x_des: np.ndarray, R_des: np.ndarray = R_DOWN,
                 f_ff: np.ndarray | None = None, v_des: np.ndarray | None = None) -> np.ndarray:
        n = self.rs.n
        q, qd = d.qpos[:n], d.qvel[:n]
        x, R, J = self.rs.kinematics(d)
        M = self.rs.mass_matrix(d)
        Minv = np.linalg.inv(M)
        Lam = np.linalg.pinv(J @ Minv @ J.T, rcond=1e-4)

        v = J @ qd
        e = np.concatenate([x_des - x, orientation_error(R_des, R)])
        K = np.concatenate([self.g.k_pos, self.g.k_rot])
        # 減衰：D = 2ζ sqrt(K Λ_ii) とし、軸ごとに臨界減衰に近づける
        lam_diag = np.clip(np.diag(Lam), 1e-3, None)
        D = 2.0 * self.g.zeta * np.sqrt(K * lam_diag)
        v_ref = np.zeros(6)
        if v_des is not None:
            v_ref[:3] = v_des
        F = K * e + D * (v_ref - v)
        if f_ff is not None:
            F[:3] += f_ff
        F[:3] = np.clip(F[:3], -self.g.f_max, self.g.f_max)
        self.last_wrench = F

        tau = J.T @ F + d.qfrc_bias[:n]  # qfrc_bias = コリオリ・遠心力 + 重力

        if self.q_null is not None:
            Jbar = Minv @ J.T @ Lam
            N_T = np.eye(n) - J.T @ Jbar.T
            tau_null = self.g.k_null * (self.q_null - q) - 2.0 * np.sqrt(self.g.k_null) * qd
            tau += N_T @ tau_null

        return np.clip(tau, self.limits[:, 0], self.limits[:, 1])


class JointPDController:
    """比較用：IK で求めた関節角に高ゲイン PD で追従する「剛い位置制御」。"""

    def __init__(self, model: mujoco.MjModel, kp: float = 600.0, kd: float = 50.0):
        self.rs = RobotState(model)
        self.kp = np.array([kp] * 4 + [kp / 4] * 3)
        self.kd = np.array([kd] * 4 + [kd / 4] * 3)
        self.limits = model.actuator_ctrlrange.copy()
        self._d_ik = mujoco.MjData(model)

    def ik(self, d: mujoco.MjData, x_des: np.ndarray, R_des: np.ndarray = R_DOWN,
           iters: int = 50, lam: float = 1e-2) -> np.ndarray:
        """減衰付き最小二乗（Levenberg–Marquardt）による数値 IK（第3回）。"""
        di = self._d_ik
        di.qpos[:] = d.qpos
        for _ in range(iters):
            mujoco.mj_kinematics(self.rs.m, di)
            mujoco.mj_comPos(self.rs.m, di)
            x, R, J = self.rs.kinematics(di)
            err = np.concatenate([x_des - x, orientation_error(R_des, R)])
            if np.linalg.norm(err) < 1e-6:
                break
            dq = J.T @ np.linalg.solve(J @ J.T + lam**2 * np.eye(6), err)
            di.qpos[:7] += dq
        return di.qpos[:7].copy()

    def __call__(self, d: mujoco.MjData, q_des: np.ndarray) -> np.ndarray:
        q, qd = d.qpos[:7], d.qvel[:7]
        tau = self.kp * (q_des - q) - self.kd * qd + d.qfrc_bias[:7]
        return np.clip(tau, self.limits[:, 0], self.limits[:, 1])
