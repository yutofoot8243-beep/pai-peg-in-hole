"""Peg-in-Hole シーンの構築。

MuJoCo Menagerie の Franka Panda（手先なし版, Apache-2.0）を読み込み、
  * 位置制御アクチュエータ → 関節トルク入力（motor）に置き換え
  * 手先フランジに角柱のペグを固定
  * 床に角穴の治具（壁4枚）とカメラを追加
した MJCF を文字列で組み立てる。

日本語を含むパスでも確実に読めるよう、メッシュは Python で読み込んで
assets 辞書として MuJoCo に渡す。
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import mujoco

ROOT = Path(__file__).resolve().parent.parent
PANDA_DIR = ROOT / "third_party" / "mujoco_menagerie" / "franka_emika_panda"


@dataclass(frozen=True)
class SceneConfig:
    peg_half: float = 0.010        # ペグ断面の半幅 [m]（20 mm 角）
    peg_half_len: float = 0.040    # ペグ長さの半分 [m]（80 mm）
    clearance: float = 0.001       # 片側のすき間 [m]
    hole_depth: float = 0.040      # 穴の深さ [m]
    wall_half: float = 0.015       # 壁の厚さの半分 [m]
    chamfer: bool = False          # 穴の入口の面取り（今回は無し）
    timestep: float = 0.002        # 500 Hz
    friction: float = 0.4

    @property
    def hole_half(self) -> float:
        return self.peg_half + self.clearance


def _scene_xml(cfg: SceneConfig) -> str:
    h = cfg.hole_half
    t = cfg.wall_half
    d = cfg.hole_depth / 2
    outer = h + 2 * t
    walls = f"""
      <geom name="wall_px" class="hole" pos="{h + t} 0 {d}" size="{t} {outer} {d}"/>
      <geom name="wall_nx" class="hole" pos="{-(h + t)} 0 {d}" size="{t} {outer} {d}"/>
      <geom name="wall_py" class="hole" pos="0 {h + t} {d}" size="{h} {t} {d}"/>
      <geom name="wall_ny" class="hole" pos="0 {-(h + t)} {d}" size="{h} {t} {d}"/>"""
    return f"""
    <light name="key" pos="0.5 -0.6 1.6" dir="-0.2 0.5 -1" diffuse="0.8 0.8 0.8" castshadow="true"/>
    <light name="fill" pos="-0.5 0.8 1.5" dir="0.4 -0.5 -1" diffuse="0.35 0.35 0.35" castshadow="false"/>
    <geom name="floor" type="plane" size="2 2 0.05" material="groundplane"
          contype="1" conaffinity="1" friction="{cfg.friction} 0.005 0.0001"/>
    <body name="hole" pos="0.55 0 0">
      {walls}
      <site name="hole_center" pos="0 0 0" size="0.003" rgba="0 1 0 0.5" group="4"/>
      <camera name="close" pos="0.20 -0.22 0.16" xyaxes="0.75 0.66 0 -0.20 0.23 0.95" fovy="40"/>
    </body>
    <camera name="top_cam" pos="0.55 0 0.75" xyaxes="0 -1 0 1 0 0" fovy="45"/>
    <camera name="side_cam" pos="0.535 -0.45 0.75" xyaxes="1 0 0 0 0.86 0.51" fovy="38"/>
    <camera name="front" pos="1.25 -0.55 0.55" xyaxes="0.45 0.89 0 -0.30 0.15 0.94" fovy="40"/>
"""


def _peg_xml(cfg: SceneConfig) -> str:
    p, L = cfg.peg_half, cfg.peg_half_len
    return f"""<site name="attachment_site"/>
                      <geom name="flange_mount" type="cylinder" size="0.03 0.01" pos="0 0 0.01"
                            rgba="0.2 0.2 0.22 1" contype="0" conaffinity="0" mass="0.05"/>
                      <body name="peg" pos="0 0 {0.02 + L}">
                        <geom name="peg" type="box" size="{p} {p} {L}" rgba="0.95 0.75 0.1 1"
                              mass="0.1" contype="1" conaffinity="1" friction="{cfg.friction} 0.005 0.0001"
                              solref="0.01 1" solimp="0.95 0.99 0.001"/>
                        <site name="peg_tip" pos="0 0 {L}" size="0.004" rgba="1 0 0 1"/>
                        <site name="ft_site" pos="0 0 {-L}" size="0.004" rgba="0 0 1 0.5" group="4"/>
                      </body>"""


def build_xml(cfg: SceneConfig = SceneConfig()) -> str:
    xml = (PANDA_DIR / "panda_nohand.xml").read_text(encoding="utf-8")

    xml = xml.replace('meshdir="assets" ', "")
    xml = xml.replace(
        '<option integrator="implicitfast" impratio="10"/>',
        f'<option integrator="implicitfast" impratio="10" timestep="{cfg.timestep}"/>\n'
        '  <visual><global offwidth="1280" offheight="720"/><quality shadowsize="4096"/></visual>',
    )
    # ロボットのリンク同士・リンクと環境の衝突は無効化（接触はペグと穴だけで扱う）
    xml = xml.replace('<geom type="mesh" group="3"/>',
                      '<geom type="mesh" group="3" contype="0" conaffinity="0"/>')
    # 環境側のデフォルトクラスと床のテクスチャ
    xml = xml.replace(
        "  </default>\n\n  <asset>",
        "    <default class=\"hole\">\n"
        "      <geom type=\"box\" rgba=\"0.8 0.15 0.15 1\" contype=\"1\" conaffinity=\"1\" "
        f"friction=\"{cfg.friction} 0.005 0.0001\" solref=\"0.01 1\" solimp=\"0.95 0.99 0.001\"/>\n"
        "    </default>\n  </default>\n\n  <asset>\n"
        '    <texture type="2d" name="groundplane" builtin="checker" mark="edge" rgb1="0.72 0.74 0.76" '
        'rgb2="0.66 0.68 0.70" markrgb="0.8 0.8 0.8" width="300" height="300"/>\n'
        '    <material name="groundplane" texture="groundplane" texuniform="true" texrepeat="8 8" reflectance="0.05"/>\n'
        '    <texture type="skybox" builtin="gradient" rgb1="0.9 0.93 0.97" rgb2="0.6 0.65 0.75" width="512" height="512"/>',
        1,
    )
    xml = xml.replace("<worldbody>", "<worldbody>" + _scene_xml(cfg), 1)
    xml = xml.replace('<site name="attachment_site"/>', _peg_xml(cfg), 1)

    # アクチュエータ：関節トルク入力
    limits = [87, 87, 87, 87, 12, 12, 12]
    motors = "\n".join(
        f'    <motor name="tau{i + 1}" joint="joint{i + 1}" ctrlrange="{-u} {u}"/>'
        for i, u in enumerate(limits)
    )
    xml = re.sub(r"<actuator>.*?</actuator>",
                 f"<actuator>\n{motors}\n  </actuator>", xml, flags=re.S)
    # 6軸力覚センサ（ペグの根元）
    xml = xml.replace(
        "</actuator>",
        "</actuator>\n\n  <sensor>\n"
        '    <force name="ft_force" site="ft_site"/>\n'
        '    <torque name="ft_torque" site="ft_site"/>\n'
        "  </sensor>",
        1,
    )
    xml = re.sub(r"<keyframe>.*?</keyframe>",
                 '<keyframe>\n    <key name="home" qpos="0 0.2 0 -2.0 0 2.2 0.785"/>\n  </keyframe>',
                 xml, flags=re.S)
    return xml


def load_assets() -> dict[str, bytes]:
    return {p.name: p.read_bytes() for p in (PANDA_DIR / "assets").iterdir() if p.is_file()}


_ASSETS: dict[str, bytes] | None = None


def build_model(cfg: SceneConfig = SceneConfig()) -> mujoco.MjModel:
    global _ASSETS
    if _ASSETS is None:
        _ASSETS = load_assets()
    return mujoco.MjModel.from_xml_string(build_xml(cfg), assets=_ASSETS)


def set_hole_position(model: mujoco.MjModel, xy) -> None:
    bid = model.body("hole").id
    model.body_pos[bid, 0] = xy[0]
    model.body_pos[bid, 1] = xy[1]


if __name__ == "__main__":
    m = build_model()
    d = mujoco.MjData(m)
    mujoco.mj_resetDataKeyframe(m, d, 0)
    mujoco.mj_forward(m, d)
    print("nq", m.nq, "nu", m.nu, "timestep", m.opt.timestep)
    print("peg tip", d.site("peg_tip").xpos, "\nR\n", d.site("peg_tip").xmat.reshape(3, 3))
