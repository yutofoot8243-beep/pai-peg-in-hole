"""提出用の動画（1〜3 分）を 1 本にまとめる。

構成: タイトル → 課題 → 剛い位置制御 vs インピーダンス制御 → 推定誤差で失敗
      → 補正なし / スパイラル探索 / 残差 RL → 成功率のグラフ → まとめ

先に以下を実行しておくこと:
  python scripts/demo_classical.py --mode rigid --err 0.0005 --video
  python scripts/demo_classical.py --mode impedance --err 0.0005 --video
  python scripts/demo_classical.py --mode impedance --err 0.0015 --video
  python scripts/evaluate.py --model models/sac_residual_best.zip --n 200
  python scripts/demo_full.py --model models/sac_residual_best.zip --seed <S>

例:
  python scripts/make_video.py --seed 3 --out results/final_video.mp4
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

W, H, FPS = 1920, 1080, 30
BG = (18, 22, 30)
FG = (240, 240, 240)
ACCENT = (250, 190, 40)


def font(size: int):
    for name in ["C:/Windows/Fonts/meiryo.ttc", "C:/Windows/Fonts/YuGothM.ttc",
                 "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
                 "NotoSansCJK-Regular.ttc", "DejaVuSans.ttf"]:
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            pass
    return ImageFont.load_default()


def read_video(path: Path) -> list[np.ndarray]:
    import imageio.v2 as imageio
    return [f[..., :3] for f in imageio.mimread(str(path), memtest=False)]


def fit(img: np.ndarray | Image.Image, w: int, h: int) -> Image.Image:
    im = img if isinstance(img, Image.Image) else Image.fromarray(img)
    s = min(w / im.width, h / im.height)
    return im.resize((max(1, int(im.width * s)), max(1, int(im.height * s))), Image.LANCZOS)


def canvas() -> Image.Image:
    return Image.new("RGB", (W, H), BG)


def draw_lines(im: Image.Image, lines, x: int, y: int, size: int, gap: float = 1.5, color=FG):
    d = ImageDraw.Draw(im)
    f = font(size)
    for ln in lines:
        if isinstance(ln, tuple):
            ln, c = ln
        else:
            c = color
        d.text((x, y), ln, fill=c, font=f)
        y += int(size * gap)
    return y


def header(im: Image.Image, text: str, sub: str | None = None):
    d = ImageDraw.Draw(im)
    d.rectangle([0, 0, W, 110], fill=(30, 36, 48))
    d.text((60, 22), text, fill=ACCENT, font=font(52))
    if sub:
        d.text((60, H - 70), sub, fill=(190, 190, 190), font=font(30))


def still(im: Image.Image, seconds: float):
    a = np.asarray(im)
    for _ in range(int(seconds * FPS)):
        yield a


def resample(frames: list[np.ndarray], src_fps: float) -> list[np.ndarray]:
    """フレームレートを FPS に揃える（再生速度は実時間のまま）。"""
    n = int(round(len(frames) * FPS / src_fps))
    idx = np.minimum((np.arange(n) * src_fps / FPS).astype(int), len(frames) - 1)
    return [frames[i] for i in idx]


def title_card():
    im = canvas()
    draw_lines(im, [("視覚と力覚によるペグ挿入", ACCENT)], 120, 300, 96)
    draw_lines(im, ["Peg-in-Hole: インピーダンス制御 × 残差強化学習（SAC）",
                    "MuJoCo / Franka Panda / すき間 片側 1 mm"], 120, 470, 48)
    draw_lines(im, ["Physical AI 応用2 最終課題"], 120, 880, 36, color=(170, 170, 170))
    yield from still(im, 4)


def task_card(vision_png: Path | None):
    im = canvas()
    header(im, "課題：カメラの誤差 > すき間")
    y = draw_lines(im, [
        "・20 mm 角のペグを、すき間 片側 1 mm・深さ 40 mm の角穴に差し込む",
        "・穴の位置は RGB-D カメラで推定（赤い治具を色抽出 → 逆投影）",
        "・推定誤差は平均 約 2 mm ＞ すき間 1 mm",
        ("　→「見て差すだけ」では入らない", ACCENT),
        "・手首の 6 軸力覚センサで接触しながら穴を探る",
    ], 80, 170, 40, 1.7)
    if vision_png and vision_png.exists():
        pic = fit(Image.open(vision_png).convert("RGB"), 1000, H - y - 60)
        im.paste(pic, ((W - pic.width) // 2, y + 20))
    yield from still(im, 9)


def side_by_side(left: Path, right: Path, src_fps: float,
                 title: str, lcap: list, rcap: list, sub: str | None = None):
    # 動画はこの区間を書き出すときに読む（メモリを使いすぎないように）
    left, right = resample(read_video(left), src_fps), resample(read_video(right), src_fps)
    n = max(len(left), len(right))
    a = None
    cw, ch = W // 2 - 40, H - 360
    for i in range(n):
        im = canvas()
        header(im, title, sub)
        for k, (fr, cap) in enumerate([(left, lcap), (right, rcap)]):
            pic = fit(fr[min(i, len(fr) - 1)], cw, ch)
            x0 = 20 + k * (W // 2)
            im.paste(pic, (x0 + (cw - pic.width) // 2, 140))
            draw_lines(im, cap, x0 + 20, 150 + pic.height + 20, 34, 1.45)
        a = np.asarray(im)
        yield a
    for _ in range(FPS):  # 最後のコマを 1 秒止める
        yield a


def full_clip(path: Path, title: str, caption: list):
    frames = resample(read_video(path), 25)
    a = None
    for fr in frames:
        im = canvas()
        header(im, title)
        pic = fit(fr, W - 80, H - 290)
        im.paste(pic, ((W - pic.width) // 2, 130))
        draw_lines(im, caption, 60, 140 + pic.height + 15, 34, 1.4)
        a = np.asarray(im)
        yield a
    for _ in range(FPS):
        yield a


def result_card(png: Path, summary: dict | None):
    im = canvas()
    header(im, "結果：推定誤差ごとの成功率（各方式 同じ 200 エピソード）")
    pic = fit(Image.open(png).convert("RGB"), 1150, H - 200)
    im.paste(pic, (40, 140))
    if summary:
        lines = []
        for name, s in summary.items():
            lines += [(name, ACCENT), f"  成功率 {s['rate']:.1f}%", f"  平均最大力 {s['fmax']:.0f} N", ""]
        draw_lines(im, lines, 1230, 220, 36, 1.4)
    yield from still(im, 9)


def summary_card(lines):
    im = canvas()
    header(im, "まとめ")
    draw_lines(im, lines, 80, 180, 40, 1.75)
    yield from still(im, 9)


def eval_summary(path: Path) -> dict | None:
    if not path.exists():
        return None
    res = json.loads(path.read_text(encoding="utf-8"))
    return {n: {"rate": 100 * np.mean([r["success"] for r in rows]),
                "fmax": float(np.mean([r["fmax"] for r in rows]))} for n, rows in res.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=3)
    ap.add_argument("--out", default="results/final_video.mp4")
    args = ap.parse_args()
    R = Path("results")
    cls = R / "classical"
    jl = lambda p: json.loads(p.read_text(encoding="utf-8"))  # noqa: E731

    segs = [title_card(), task_card(R / "vision_sample.png")]

    # 1) 剛い位置制御 vs インピーダンス制御（誤差 0.5 mm）
    rg, im_ = jl(cls / "rigid_err0.5mm.json"), jl(cls / "impedance_err0.5mm.json")
    segs.append(side_by_side(
        cls / "rigid_err0.5mm_close.mp4", cls / "impedance_err0.5mm_close.mp4", 30,
        "① 剛い位置制御 vs インピーダンス制御（推定誤差 0.5 mm）",
        [("剛い位置制御（IK + 高ゲイン関節 PD）", ACCENT), f"最大接触力 {rg['max_force_N']:.0f} N"],
        [("インピーダンス制御（操作空間）", ACCENT), f"最大接触力 {im_['max_force_N']:.0f} N",
         "τ = J^T (K e − D v) + h(q, dq/dt) + 零空間項"],
        "インピーダンス制御は接触で柔らかく倣い、穴の縁に当たる力が小さい（実時間）"))

    # 2) 推定誤差 1.5 mm では古典制御だけでは入らない
    f15 = jl(cls / "impedance_err1.5mm.json")
    segs.append(side_by_side(
        cls / "impedance_err0.5mm_close.mp4", cls / "impedance_err1.5mm_close.mp4", 30,
        "② 推定誤差がすき間を超えると入らない",
        [("誤差 0.5 mm：成功", ACCENT)],
        [("誤差 1.5 mm：穴の縁に乗って止まる", ACCENT), f"挿入深さ {f15['depth_mm']:.0f} mm"],
        "→ 力覚を使って穴を探る方策が必要（実時間）"))

    # 3) カメラ推定 → 接近 → 挿入（同じ推定値で 3 方式）
    demo = R / "demo"
    for tag, title, cap in [
        ("base", "③ 補正なし：推定位置にそのまま押し込む", ["カメラ推定 → インピーダンス制御で接近 → 3 N で押し付け"]),
        ("spiral", "④ スパイラル探索（産業用の定番）", ["接触を検出したら螺旋状に目標をずらして穴を探す"]),
        ("RL", "⑤ 残差強化学習（SAC）", ["方策が手首の力・トルクを見て xy の補正量を 25 Hz で出す",
                                     "（古典制御の上に学習した“残差”を足す）。穴に入ったら挿入フェーズへ"]),
    ]:
        p = demo / f"seed{args.seed}_{tag}.mp4"
        if p.exists():
            segs.append(full_clip(p, title, cap))

    ev = R / "eval"
    if (ev / "success_vs_error.png").exists():
        segs.append(result_card(ev / "success_vs_error.png", eval_summary(ev / "results.json")))

    segs.append(summary_card([
        "・インピーダンス制御で接触力を抑えつつ、z 軸はハイブリッド位置／力制御",
        "・カメラ推定の誤差（≈2 mm）がすき間（1 mm）より大きい条件で比較",
        "・力覚にもとづく残差 RL を古典制御に重ねて、探索を学習",
        "・観測に真の穴位置は使わず、真値は報酬の計算にだけ使用",
        "・試行錯誤：RL は穴に入った後も横に押し続け、成功率 2%",
        "　→ 入ったら挿入フェーズに切り替える（全方式共通）ことで 77.5%",
        "",
        ("コード：GitHub（概要欄）", ACCENT),
    ]))

    import imageio.v2 as imageio
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with imageio.get_writer(str(out), fps=FPS, macro_block_size=1, quality=8) as w:
        for seg in segs:  # 1 コマずつ書き出す（メモリを使いすぎないように）
            for fr in seg:
                w.append_data(fr)
                n += 1
    print(f"{n / FPS:.1f} s ->", out)


if __name__ == "__main__":
    main()
