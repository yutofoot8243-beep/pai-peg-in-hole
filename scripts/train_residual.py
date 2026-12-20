"""残差方策を SAC で学習する（CPU、1 プロセス、途中保存・再開つき）。

例:
  python scripts/train_residual.py --steps 150000
  （止まった後も同じコマンドで、最後の途中保存から続きを学習する。最初からやり直すときは --fresh）

出力（--out 以下）:
  latest_model.zip / latest_replay_buffer.pkl … 途中保存（--save-every ステップごと）
  best_model.zip, evaluations.npz             … 評価で最良のモデルと評価履歴
  final_model.zip                             … 学習完了時のモデル
  train.log                                   … 画面出力のコピー
"""
from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from stable_baselines3 import SAC  # noqa: E402
from stable_baselines3.common.callbacks import BaseCallback, EvalCallback  # noqa: E402
from stable_baselines3.common.monitor import Monitor  # noqa: E402

from pih.env import PegInHoleEnv  # noqa: E402


class Tee:
    """画面出力をログファイルにも書く（別ターミナルで動かしても進み具合を読めるように）。"""

    def __init__(self, path: Path, stream):
        self.f = open(path, "a", encoding="utf-8")
        self.stream = stream

    def write(self, s):
        self.stream.write(s)
        self.f.write(s)
        self.f.flush()

    def flush(self):
        self.stream.flush()
        self.f.flush()


class LatestCheckpoint(BaseCallback):
    """一定ステップごとにモデルとリプレイバッファを上書き保存する（一時ファイル経由で壊れにくく）。"""

    def __init__(self, out: Path, every: int):
        super().__init__()
        self.out, self.every = out, every

    def _on_step(self) -> bool:
        if self.num_timesteps % self.every == 0:
            tmp_m, tmp_b = self.out / "_tmp_model.zip", self.out / "_tmp_replay_buffer.pkl"
            self.model.save(tmp_m)
            self.model.save_replay_buffer(tmp_b)
            shutil.move(tmp_m, self.out / "latest_model.zip")
            shutil.move(tmp_b, self.out / "latest_replay_buffer.pkl")
            print(f"[checkpoint] saved at {self.num_timesteps} steps", flush=True)
        return True


def restore_eval_history(cb: EvalCallback, out: Path):
    """再開時に評価履歴と最良スコアを引き継ぐ（best_model が古いもので上書きされないように）。"""
    path = out / "evaluations.npz"
    if not path.exists():
        return
    d = np.load(path)
    cb.evaluations_timesteps = list(d["timesteps"])
    cb.evaluations_results = [list(r) for r in d["results"]]
    cb.evaluations_length = [list(r) for r in d["ep_lengths"]]
    if "successes" in d:
        cb.evaluations_successes = [list(r) for r in d["successes"]]
    cb.best_mean_reward = float(np.max(np.mean(d["results"], axis=1)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=150_000, help="合計の学習ステップ数")
    ap.add_argument("--out", default="runs/sac_residual")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--save-every", type=int, default=10_000)
    ap.add_argument("--eval-every", type=int, default=10_000)
    ap.add_argument("--fresh", action="store_true", help="途中保存を無視して最初から学習する")
    args = ap.parse_args()
    out = Path(args.out)
    if args.fresh and out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True, exist_ok=True)
    sys.stdout = Tee(out / "train.log", sys.stdout)

    env = Monitor(PegInHoleEnv(), info_keywords=("success",))
    env.reset(seed=args.seed)
    eval_env = Monitor(PegInHoleEnv(), info_keywords=("success",))

    latest = out / "latest_model.zip"
    if latest.exists():
        model = SAC.load(latest, env=env, device="cpu", tensorboard_log=str(out / "tb"))
        model.load_replay_buffer(out / "latest_replay_buffer.pkl")
        print(f"[resume] {model.num_timesteps} steps から再開"
              f"（リプレイバッファ {model.replay_buffer.size()} 件）", flush=True)
    else:
        model = SAC(
            "MlpPolicy", env, learning_rate=3e-4, buffer_size=300_000, batch_size=256,
            gamma=0.98, tau=0.005, train_freq=1, gradient_steps=1, learning_starts=5_000,
            policy_kwargs=dict(net_arch=[256, 256]), verbose=1, seed=args.seed,
            tensorboard_log=str(out / "tb"), device="cpu",
        )
        print("[start] 最初から学習", flush=True)

    remaining = args.steps - model.num_timesteps
    if remaining <= 0:
        print("すでに目標ステップに達しています", flush=True)
        return

    eval_cb = EvalCallback(eval_env, n_eval_episodes=30, eval_freq=args.eval_every,
                           best_model_save_path=str(out), log_path=str(out), deterministic=True)
    restore_eval_history(eval_cb, out)
    model.learn(total_timesteps=remaining, callback=[eval_cb, LatestCheckpoint(out, args.save_every)],
                reset_num_timesteps=False, progress_bar=False)
    model.save(out / "final_model")
    print("[done] saved to", out, flush=True)


if __name__ == "__main__":
    main()
