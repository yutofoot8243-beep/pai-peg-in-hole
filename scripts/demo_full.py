"""一連のデモ動画を作る：カメラで穴を推定 → 接近 → 挿入（方策ごとに比較）。

例:
  python scripts/demo_full.py --model runs/sac_residual/best_model.zip --seed 3
出力: results/demo/<seed>_<policy>.mp4（正面と接写を横に並べ、字幕つき）
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from pih.baselines import SB3Policy, SpiralSearchPolicy, ZeroPolicy  # noqa: E402
from pih.env import POLICY_HZ, PegInHoleEnv  # noqa: E402
from pih.io import save_video  # noqa: E402
from pih.vision import HoleEstimator  # noqa: E402


def _font(size):
    for name in ["arial.ttf", "DejaVuSans.ttf"]:
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            pass
    return ImageFont.load_default()


def compose(front, close, lines):
    img = Image.fromarray(np.concatenate([front, close], axis=1))
    draw = ImageDraw.Draw(img)
    font = _font(22)
    y = 10
    for ln in lines:
        draw.rectangle([8, y - 2, 8 + 12 * len(ln), y + 26], fill=(0, 0, 0))
        draw.text((14, y), ln, fill=(255, 255, 255), font=font)
        y += 32
    return np.asarray(img)


def run(policy, hole_xy, seed, out: Path, est_xy=None):
    env = PegInHoleEnv(render_mode="rgb_array")
    if est_xy is None:
        env.sim.reset(hole_xy=hole_xy)
        estimator = HoleEstimator(env.sim.m)
        est_xy, _ = estimator.estimate(env.sim.d, env.sim.cfg.hole_depth,
                                       rng=np.random.default_rng(seed))
    env.external_estimate = np.asarray(est_xy)
    obs, info = env.reset(seed=seed, options={"hole_xy": hole_xy, "approach": True})
    err_mm = np.asarray(info["est_err"]) * 1e3
    policy.reset()
    n_appr = len(env.sim.frames.get("front", []))
    done, captions = False, []
    while not done:
        obs, r, term, trunc, info = env.step(policy(env, obs))
        done = term or trunc
    # 成功後 1 秒そのまま映す
    for _ in range(POLICY_HZ):
        env.residual = False
        env.step(np.zeros(2))
    frames_f, frames_c = env.sim.frames["front"], env.sim.frames["close"]
    status = "SUCCESS" if info["success"] else "not inserted"
    out_frames = []
    for i, (f, c) in enumerate(zip(frames_f, frames_c)):
        t = i / POLICY_HZ
        phase = "approach (impedance control)" if i < n_appr else "insertion"
        lines = [f"Policy: {policy.name}",
                 f"Vision estimate error: ({err_mm[0]:+.1f}, {err_mm[1]:+.1f}) mm   clearance 1.0 mm",
                 f"t = {t:4.1f} s   {phase}"]
        if i >= len(frames_f) - POLICY_HZ:
            lines.append(f"Result: {status}  (depth {info['depth'] * 1e3:.0f} mm)")
        out_frames.append(compose(f, c, lines))
    path = out / f"seed{seed}_{policy.name.split()[0].replace('(', '')}.mp4"
    save_video(out_frames, path, fps=POLICY_HZ)
    print(policy.name, status, "->", path)
    return est_xy, info["success"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=None)
    ap.add_argument("--seed", type=int, default=3)
    ap.add_argument("--out", default="results/demo")
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)
    hole_xy = np.array([rng.uniform(0.47, 0.60), rng.uniform(-0.10, 0.10)])
    policies = [ZeroPolicy(), SpiralSearchPolicy()]
    if args.model:
        from stable_baselines3 import SAC
        policies.append(SB3Policy(SAC.load(args.model, device="cpu"), name="RL residual (SAC)"))
    est = None
    for pol in policies:  # 同じ推定値で比較する
        est, _ = run(pol, hole_xy, args.seed, Path(args.out), est_xy=est)


if __name__ == "__main__":
    main()
