"""古典制御だけでの挿入デモ：剛い位置制御とインピーダンス制御の比較。

例:
  python scripts/demo_classical.py --mode impedance --err 0.0015 --video
  python scripts/demo_classical.py --mode rigid --err 0.0015
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from pih.controller import R_DOWN, ImpedanceController, ImpedanceGains, JointPDController  # noqa: E402
from pih.sim import Sim, min_jerk  # noqa: E402
from pih.io import save_run  # noqa: E402

CTRL_HZ = 500


def run(mode: str, hole_xy, est_err, video: bool, seconds_insert: float = 3.0, seed: int = 0):
    sim = Sim(render=video)
    sim.reset(hole_xy=hole_xy)
    est = np.asarray(hole_xy) + np.asarray(est_err)   # 位置推定（誤差あり）

    q_home = sim.d.qpos[:7].copy()
    imp = ImpedanceController(sim.m, ImpedanceGains(), q_null=q_home)
    pd = JointPDController(sim.m)

    start = sim.tip
    above = np.array([est[0], est[1], 0.10])
    entry = np.array([est[0], est[1], 0.045])
    bottom = np.array([est[0], est[1], -0.01])  # 床より少し下を狙って押し込む

    # (区間の始点, 終点, 秒数, インピーダンスの剛性 [N/m] (x,y,z))
    segments = [
        (start, above, 2.0, (1500, 1500, 1500)),
        (above, entry, 1.0, (1500, 1500, 1500)),
        (entry, bottom, seconds_insert, (300, 300, 600)),   # 挿入は柔らかく
        (bottom, bottom, 1.0, (300, 300, 600)),
    ]
    frame_every = max(1, CTRL_HZ // 30)
    k = 0
    for p0, p1, dur, kxyz in segments:
        imp.g.k_pos = np.array(kxyz, dtype=float)
        n = int(dur * CTRL_HZ)
        for i in range(n):
            target = min_jerk(p0, p1, (i + 1) / n)
            v_des = (target - min_jerk(p0, p1, i / n)) * CTRL_HZ
            if mode == "impedance":
                tau = imp(sim.d, target, R_DOWN, v_des=v_des)
            else:
                q_des = pd.ik(sim.d, target, R_DOWN, iters=5)
                tau = pd(sim.d, q_des)
            sim.step(tau, target)
            if video and k % frame_every == 0:
                sim.capture()
            k += 1

    res = {
        "mode": mode,
        "est_err_mm": (np.asarray(est_err) * 1e3).round(2).tolist(),
        "success": bool(sim.success()),
        "depth_mm": round(sim.inserted_depth() * 1e3, 1),
        "max_force_N": round(float(np.linalg.norm(np.asarray(sim.log.force), axis=1).max()), 1),
    }
    return sim, res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["impedance", "rigid"], default="impedance")
    ap.add_argument("--err", type=float, default=0.0, help="穴位置推定の x 方向誤差 [m]")
    ap.add_argument("--video", action="store_true")
    ap.add_argument("--out", default="results/classical")
    args = ap.parse_args()

    sim, res = run(args.mode, (0.55, 0.0), (args.err, 0.0), args.video)
    print(res)
    tag = f"{args.mode}_err{args.err * 1e3:.1f}mm"
    save_run(sim, res, Path(args.out), tag)


if __name__ == "__main__":
    main()
