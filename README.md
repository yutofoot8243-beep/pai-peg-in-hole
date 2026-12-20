# 視覚と力覚によるペグ挿入（Peg-in-Hole）：インピーダンス制御 × 残差強化学習

Physical AI 応用2 最終課題。MuJoCo 上の Franka Panda で、すき間 **片側 1 mm** の角穴に角ペグを差し込む。

カメラ（RGB-D）による穴位置の推定には 2〜3 mm の誤差が残り、すき間より大きい。
そのため「見て差すだけ」では入らない。手首の力覚センサを使って接触しながら穴を探り当てる方策を、
**古典制御（インピーダンス制御＋ハイブリッド位置／力制御）の上に強化学習（SAC）で学習した残差**として実装した。

**動画（75 秒、等倍）**：https://youtu.be/x_mbLVfiWXg

## 構成

```
推定（vision.py）     RGB-D 画像 → 赤い治具の上面を抽出 → 逆投影 → 穴中心 (x, y)
  │
接近（controller.py）  操作空間インピーダンス制御（重力・コリオリ補償、零空間で姿勢保持）
  │
挿入（env.py）        z 軸：接触前は一定速度で下降、接触後は押し付け力 3 N を保つ（ハイブリッド制御）
                     xy 軸：目標 = 推定位置 + 補正量。補正量を
                       ・なし（base） ・スパイラル探索（産業用の定番） ・残差 RL（SAC, 25 Hz）
                     で比較する
```

| ファイル | 内容 | 講義との対応 |
|---|---|---|
| `pih/scene.py` | Menagerie の Panda をトルク入力に改造し、ペグ・角穴・カメラを追加 | 第4回（URDF/MJCF の慣性） |
| `pih/controller.py` | 操作空間インピーダンス制御、DLS による IK、関節 PD（比較用） | 第2〜5回 |
| `pih/vision.py` | RGB-D からの穴位置推定（色抽出＋逆投影） | 第2回（座標変換） |
| `pih/env.py` | Gymnasium 環境（残差 RL 用） | 第1回（強化学習）、第5回 |
| `pih/baselines.py` | 補正なし／スパイラル探索／学習済み方策 | |
| `scripts/demo_classical.py` | 剛い位置制御とインピーダンス制御の比較 | |
| `scripts/train_residual.py` | SAC による学習 | |
| `scripts/evaluate.py` | 方策の定量比較（成功率・時間・接触力） | |
| `scripts/demo_full.py` | 推定 → 接近 → 挿入の動画作成 | |
| `scripts/make_video.py` | 提出用動画の編集（字幕・グラフつき） | |

## セットアップ

Python 3.13、Windows 11（CPU のみ）で動作確認。

```bash
python -m venv .venv
.venv/Scripts/python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
.venv/Scripts/python -m pip install -r requirements.txt

# ロボットモデル（MuJoCo Menagerie, Apache-2.0）
git clone --depth 1 --filter=blob:none --sparse https://github.com/google-deepmind/mujoco_menagerie.git third_party/mujoco_menagerie
git -C third_party/mujoco_menagerie sparse-checkout set franka_emika_panda
```

## 実行

```bash
python scripts/demo_classical.py --mode impedance --err 0.0005 --video
python scripts/train_residual.py --steps 150000   # 止まっても同じコマンドで続きから再開
python scripts/evaluate.py --model models/sac_residual_best.zip --n 200
python scripts/demo_full.py --model models/sac_residual_best.zip --seed 3
python scripts/make_video.py --seed 3        # 提出用動画を 1 本にまとめる
```

`models/sac_residual_best.zip` は学習済みの方策（評価で最良のもの）、`results/train/evaluations.npz` はその学習の評価履歴。

## 主な設計上の判断

- **アクチュエータ**：Menagerie の位置制御アクチュエータを関節トルク入力に置き換え、制御則をすべて自前で実装した。
- **接触**：計算を軽くするため、接触はペグと穴・床の間だけで扱う（ロボットのリンクの衝突は無効）。
- **観測と報酬**：方策の観測に真の穴位置は含めない（推定位置との差・速度・手首の力とトルク・補正量・時間）。真値は報酬の計算にだけ使う。
- **ペグの固定**：ペグはフランジに固定（把持中の滑りは扱わない）。
- **挿入フェーズへの切り替え**：ペグ先端が穴の入口より 2 mm 下に入ったら探索をやめ、xy の目標を今の先端位置に合わせる（全方式共通、`PegInHoleEnv(release_inside=True)`）。
  これがないと、学習した方策は穴に入った後も横に押し続けて壁との摩擦で止まり、成功率が 2% にとどまった（`results/eval_no_release/`）。

## 結果

同じ 200 エピソード（同じ穴の位置・同じ推定誤差、推定誤差は各軸 σ = 2 mm）での比較：

| 方式 | 成功率 | 挿入時間（成功時） | 最大接触力（平均） |
|---|---|---|---|
| 補正なし | 11.5% | 1.58 s | 50.7 N |
| スパイラル探索 | 45.0% | 3.03 s | 50.7 N |
| **残差 RL（SAC）** | **77.5%** | 2.46 s | 55.8 N |

![推定誤差ごとの成功率](results/eval/success_vs_error.png)

カメラ推定を使った通しの試行（シード 0〜15）では、補正なし 1/16、スパイラル探索 10/16、残差 RL 16/16 が成功した。

古典制御のみ（推定誤差 0.5 mm）の最大接触力は、剛い位置制御 62 N、インピーダンス制御 39 N（`results/classical/`）。

## 謝辞・ライセンス

- Franka Emika Panda モデル：[MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie)（Apache-2.0）
- シミュレータ：MuJoCo、強化学習：Stable-Baselines3
