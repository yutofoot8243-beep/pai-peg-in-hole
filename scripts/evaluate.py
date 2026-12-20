"""方策の比較評価：補正なし / スパイラル探索 / 残差 RL。

同じ乱数シード（同じ穴位置・同じ推定誤差）で N エピソードずつ実行し、
成功率・挿入時間・最大接触力を表にし、推定誤差ごとの成功率をグラフにする。

例:
  python scripts/evaluate.py --model runs/sac_residual/best_model.zip --n 100
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from pih.baselines import SB3Policy, SpiralSearchPolicy, ZeroPolicy  # noqa: E402
from pih.env import POLICY_HZ, PegInHoleEnv  # noqa: E402


def rollout(env: PegInHoleEnv, policy, seed: int):
    obs, info = env.reset(seed=seed)
    policy.reset()
    fmax, done = 0.0, False
    while not done:
        obs, r, term, trunc, info = env.step(policy(env, obs))
        fmax = max(fmax, info["fmax"])
        done = term or trunc
    return {
        "success": bool(info["success"]),
        "time_s": env.k / POLICY_HZ,
        "fmax": fmax,
        "err_mm": float(np.linalg.norm(info["est_err"]) * 1e3),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=None)
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--sigma", type=float, default=0.002)
    ap.add_argument("--out", default="results/eval")
    ap.add_argument("--no-release", action="store_true",
                    help="穴に入った後も探索を続ける（学習時の条件。挿入フェーズへの切り替えなし）")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    policies = [ZeroPolicy(), SpiralSearchPolicy()]
    if args.model:
        from stable_baselines3 import SAC
        policies.append(SB3Policy(SAC.load(args.model, device="cpu")))

    env = PegInHoleEnv(est_sigma=args.sigma, release_inside=not args.no_release)
    results = {}
    for pol in policies:
        rows = [rollout(env, pol, seed=10_000 + i) for i in range(args.n)]
        results[pol.name] = rows
        succ = [r for r in rows if r["success"]]
        print(f"{pol.name:24s} success {len(succ) / len(rows) * 100:5.1f}%  "
              f"time(success) {np.mean([r['time_s'] for r in succ]) if succ else float('nan'):.2f}s  "
              f"max force {np.mean([r['fmax'] for r in rows]):.1f}N", flush=True)

    (out / "results.json").write_text(json.dumps(results, indent=1), encoding="utf-8")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    bins = np.array([0, 1, 2, 3, 4, 6])
    fig, ax = plt.subplots(figsize=(7, 4))
    for name, rows in results.items():
        err = np.array([r["err_mm"] for r in rows])
        s = np.array([r["success"] for r in rows])
        idx = np.digitize(err, bins) - 1
        rate = [s[idx == b].mean() * 100 if np.any(idx == b) else np.nan for b in range(len(bins) - 1)]
        ax.plot((bins[:-1] + bins[1:]) / 2, rate, "-o", label=name)
    ax.set_xlabel("hole position estimate error [mm]  (clearance = 1 mm)")
    ax.set_ylabel("success rate [%]")
    ax.set_ylim(-5, 105)
    ax.grid(True)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / "success_vs_error.png", dpi=130)
    print("saved", out)


if __name__ == "__main__":
    main()
