"""RGB-D カメラ画像から穴の位置を推定する。

手順
  1. 固定カメラ（side_cam）で RGB とデプスを撮る（デプスにはノイズを加える）
  2. 赤い治具の画素を色で抽出
  3. デプスとカメラの内部パラメータで 3 次元点に逆投影（第2回：座標変換）
  4. 治具の上面（z ≈ 穴の深さ）の点だけを残し、その重心を穴の中心とする
"""
from __future__ import annotations

import mujoco
import numpy as np


class HoleEstimator:
    def __init__(self, model: mujoco.MjModel, camera: str = "side_cam",
                 width: int = 320, height: int = 240, depth_noise: float = 0.001):
        self.m = model
        self.cam_id = model.camera(camera).id
        self.W, self.H = width, height
        self.depth_noise = depth_noise
        self.rgb_r = mujoco.Renderer(model, height, width)
        self.depth_r = mujoco.Renderer(model, height, width)
        self.depth_r.enable_depth_rendering()
        fovy = np.deg2rad(model.cam_fovy[self.cam_id])
        self.f = (height / 2) / np.tan(fovy / 2)

    def capture(self, d: mujoco.MjData):
        self.rgb_r.update_scene(d, camera=self.cam_id)
        rgb = self.rgb_r.render().copy()
        self.depth_r.update_scene(d, camera=self.cam_id)
        depth = self.depth_r.render().copy()
        return rgb, depth

    def deproject(self, d: mujoco.MjData, depth: np.ndarray, us: np.ndarray, vs: np.ndarray):
        z = depth[vs, us]
        xc = (us + 0.5 - self.W / 2) / self.f * z
        yc = -(vs + 0.5 - self.H / 2) / self.f * z
        pc = np.stack([xc, yc, -z], axis=1)
        R = d.cam_xmat[self.cam_id].reshape(3, 3)
        return d.cam_xpos[self.cam_id] + pc @ R.T

    def estimate(self, d: mujoco.MjData, top_z: float, rng: np.random.Generator | None = None):
        rng = rng or np.random.default_rng()
        rgb, depth = self.capture(d)
        depth = depth + rng.normal(0, self.depth_noise, depth.shape)
        r, g, b = (rgb[..., i].astype(int) for i in range(3))
        mask = (r > 120) & (g < 90) & (b < 90)
        vs, us = np.nonzero(mask)
        if len(us) < 10:
            return None, {"rgb": rgb, "mask": mask}
        pts = self.deproject(d, depth, us, vs)
        top = pts[np.abs(pts[:, 2] - top_z) < 0.003]
        if len(top) < 10:
            top = pts
        est = top[:, :2].mean(axis=0)
        return est, {"rgb": rgb, "mask": mask, "n_points": len(top)}
