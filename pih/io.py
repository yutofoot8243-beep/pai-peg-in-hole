"""結果の保存（動画・グラフ・JSON）。"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402


def save_video(frames, path: Path, fps: int = 30):
    import imageio.v2 as imageio
    if not frames:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    imageio.mimsave(str(path), frames, fps=fps, macro_block_size=1)


def plot_log(log: dict, path: Path, title: str, hole_xy=None):
    t = log["t"]
    tip, tgt, f = log["tip"], log["target"], log["force"]
    fig, ax = plt.subplots(3, 1, figsize=(8, 8), sharex=True)
    for i, lbl in enumerate("xyz"):
        ax[0 if i < 2 else 1].plot(t, tip[:, i] * 1e3, label=f"tip {lbl}")
        ax[0 if i < 2 else 1].plot(t, tgt[:, i] * 1e3, "--", label=f"target {lbl}")
    if hole_xy is not None:
        ax[0].axhline(hole_xy[0] * 1e3, color="k", lw=0.6, ls=":", label="hole x")
    ax[0].set_ylabel("x, y [mm]")
    ax[1].set_ylabel("z [mm]")
    ax[1].axhline(40, color="k", lw=0.6, ls=":", label="hole top")
    ax[2].plot(t, f[:, 0], label="Fx")
    ax[2].plot(t, f[:, 1], label="Fy")
    ax[2].plot(t, f[:, 2], label="Fz")
    ax[2].set_ylabel("contact force on peg [N]")
    ax[2].set_xlabel("time [s]")
    for a in ax:
        a.grid(True)
        a.legend(loc="upper right", fontsize=8)
    fig.suptitle(title)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=120)
    plt.close(fig)


def save_run(sim, res: dict, out: Path, tag: str):
    out.mkdir(parents=True, exist_ok=True)
    log = sim.log.arrays()
    np.savez_compressed(out / f"{tag}.npz", **log)
    plot_log(log, out / f"{tag}.png", f"{tag}  success={res['success']}", sim.hole_xy)
    (out / f"{tag}.json").write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    for cam, frames in sim.frames.items():
        save_video(frames, out / f"{tag}_{cam}.mp4")
