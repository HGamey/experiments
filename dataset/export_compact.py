#!/usr/bin/env python3
"""把平台「数据集」页下载的帧 (raw) 无损转成通用格式, 交付用 (要 numpy、Pillow 和 OpenEXR)。

    python3 dataset/export_compact.py <帧目录 | tar | 含多个帧目录的目录> [...] --out <输出目录> [--workers N]

输入和 read_frame.py 一样: 「下载这一帧」或「下载全部」的 tar (不压缩的; 平台下载的就是), 或解开后的目录。
解码全部用 read_frame.decode, 数组的行序和含义以 read_frame 为准。输出都是从上往下的行序 (屏幕坐标, y 向下):
  <输出目录>/<帧>/<W>x<H>/<通道>.png|.exr, <帧>/frame.json (每个文件的格式、尺寸、数值含义、行序), README.md (怎么读)
  tonemapped / albedo / ui  PNG 8 位。非 FORCE_RGBA8 通道在 raw 的 alpha 全是 255 或全是 0 时存 RGB (避免 A=0 在看图软件中黑屏/透明, A=0 时在 frame.json 标注 alpha_omitted_constant=0), 否则存 RGBA (A 是 raw 的 alpha 原样)
  lit_hdr                   EXR (ZIP) R G B half: B10G11R11 的 11/10 位浮点 half 都能精确表示, 逐位核对;
                            read_frame 把指数全 1 的编码 (Inf/NaN) 读成 65536 以上的数, half 存不下, 这时这个文件存 float32
  depth                     EXR (ZIP) Y float32: D24 的低 24 位除以 2^24−1, 0–1, reverse-Z。通道叫 Y (灰度) 而不叫 Z:
                            OpenCV 读只有 Z 通道的 EXR 会读出全 0。raw 高 8 位 stencil 不全是 0 时 (如 Maleoon 920 D24S8)
                            多存一个通道 S = stencil (0–255 精确整数, float32)
  motion_vectors            EXR (ZIP) R G B float32: R G 是本档像素的位移, 定义同 read_frame (上一帧位置 = 当前 − mv);
                            B 是 raw 的 B 分量 / 1023 (实拍只有 0 和 1, 1 落在角色、怪物这类会动的物体上)
                          运动矢量 raw 的 2 位 A 不全是 0 时 (4K 数据集里有, 只有 0 和 3), 多存一个通道 A = A / 3

无损校验: 每个文件写出后马上读回, 和 raw 解码出的数组逐位比较, 不同就报错; raw 的字节数、sha256 也先和 frame.json 核对。
出错时停下 (退出码 1), 已经转完的帧留着。一帧先写进 .<帧>.partial, 全部通过后再改名, 所以有 frame.json 的帧都是完整的;
重跑时跳过它们 (断点续跑), 但 raw 的 sha256 和已有输出记的不同时报错, 不会把别的数据当成转好了。
按帧并行 (--workers, 默认 min(8, CPU 数)); 实测带 4K 一档的帧每个进程最多约 0.65 GB 内存。
"""
import argparse
import hashlib
import json
import os
import shutil
import sys
import tarfile
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402
from read_frame import _items, _listing, _name, _relative, decode  # noqa: E402

try:
    import OpenEXR
except ImportError:
    OpenEXR = None

NO_OPENEXR = ("缺少 Python 包 OpenEXR, 写不了 EXR。先装: pip install OpenEXR "
              "(国内可用镜像: pip install -i https://mirrors.aliyun.com/pypi/simple OpenEXR)")
RGBA8 = ("tonemapped", "albedo", "normal", "material", "ui", "ui_layer",
         "right_tonemapped", "right_albedo", "right_normal", "right_material")
FORCE_RGBA8 = ("albedo", "normal", "material", "ui_layer",
               "right_albedo", "right_normal", "right_material")
PNG_LEVEL = 6   # zlib 级别: 9 只小 3%, 慢 6 倍
WHAT = {
    "tonemapped": "成品画面 (tonemap 之后)",
    "albedo": "物体本色与实体材质分组 (G-buffer g_a1, sRGB): RGB=BaseColor/Albedo, A=实体材质分组标签 (0地形/1植被/57-60角色)",
    "normal": "世界空间单位法线与表面光滑度 (G-buffer g_a0, UNORM): RGB=N*0.5+0.5 (解码 N=RGB/255*2-1, 非天空区 ||N||≈1.0), A=光滑度 (0-255)",
    "material": "镜面 F0/二次着色色与着色模型 ID (G-buffer g_a2, sRGB): RGB=地形F0(恒56≈0.04线性)/植被透射色/角色亮面色, A=离散着色模型ID (0地形PBR/2植被/4角色本体/5角色1px描边)",
    "right_tonemapped": "右视角成品画面 (同一冻结帧外参微扰 p_a0, tonemap 之后)",
    "right_albedo": "右视角物体本色与实体材质分组 (同一冻结帧外参微扰 q_a1, sRGB)",
    "right_normal": "右视角世界空间单位法线与表面光滑度 (同一冻结帧外参微扰 q_a0, UNORM)",
    "right_material": "右视角镜面 F0/二次着色色与着色模型 ID (同一冻结帧外参微扰 q_a2, sRGB)",
    "ui": "带界面的画面",
    "ui_layer": "只有界面的一层: RGB=预乘过 α 的界面颜色 (界面叠在透明黑底上), A=界面的不透明度 (和叠在白底上的那次重画对比测得); "
                "界面在底上不是普通叠加的像素 (比如发光在白底上中途被夹), RGB 和 A 按 ui 拟合, 贴回本档成品正好是 ui (数目见清单的 "
                "limitations); 贴回 out=RGB+round(tonemapped*(255-A)/255)",
    "dynamic_mask": "动态骨骼实例掩码 (s_a0, R8_UNORM): 0=静态场景/背景, 1-255=动态骨骼角色/精灵绘制实例 ID (经主场景深度遮挡测试)",
    "right_dynamic_mask": "右视角动态骨骼实例掩码 (同一冻结帧外参微扰 z_a0, R8_UNORM): 0=静态场景/背景, 1-255=动态骨骼角色/精灵绘制实例 ID (经右视角主场景深度遮挡测试)",
}
UI_ROW = "| ui.png | 带界面的画面，8 位 RGBA，A 是 raw 的 alpha 原样 |\n"
DYNAMIC_MASK_ROW = "| dynamic_mask.png | 动态骨骼实例掩码（`s_a0`），8 位灰度 PNG：`0` 为静态背景/场景，`1–255` 为动态骨骼角色/精灵绘制实例 ID（经主场景深度遮挡测试，多档原生逐像素对齐） |\n"
DYNAMIC_MASK_EXAMPLE = 'dyn    = np.asarray(Image.open("2388x1080/dynamic_mask.png"))                     # (H, W) uint8: 0=静态背景, 1-255=动态骨骼实例 ID\n'
ALBEDO_EXAMPLE = 'a_rgba = np.asarray(Image.open("2388x1080/albedo.png"))                           # (H, W, 4) uint8: albedo(sRGB)=RGB, material_group=A\n'
# 只有导出里有界面层 / 成对的前一帧时 README 才写它们
UI_LAYER_ROW = """| ui_layer.png | 只有界面的一层，8 位 RGBA。RGB = 界面叠在透明黑底上的结果（预乘过 α 的界面颜色），A = 界面的不透明度（和叠在不透明白底上的那次重画对比测得）；界面在底上不是普通叠加的像素（比如发光在白底上中途被夹），RGB 和 A 按 ui.png 拟合，贴回本档成品正好是 ui.png。贴回本档成品：`out = RGB + round(tonemapped × (255 − A) / 255)`；舍入会让半透明处差几个色阶（游戏每画一个半透明元素都舍入成 8 位再画下一个，单独一层只有一个 8 位的颜色和 α）。这一版贴回和 ui.png 的实测，包括差得更多、贴回不可信的像素，见清单的 limitations |
"""
UI_LAYER_EXAMPLE = """layer  = np.asarray(Image.open("2388x1080/ui_layer.png")).astype(np.int32)        # (H, W, 4): 预乘界面颜色=RGB, α=A
hud    = np.minimum(layer[..., :3] + (rgb[..., :3] * (255 - layer[..., 3:]) + 127) // 255, 255).astype(np.uint8)  # 贴回本档成品（和 ui.png 比的实测、贴回不可信的像素见清单的 limitations）
"""
CAMERA_LINE = "若采集层支持，每帧 `frame.json` 另带"
PREVIOUS_FRAMES = """
带 `previous_of: N` 的帧是同一段里帧 N 的前一次呈现（连续两帧），帧 N 的 `frame.json` 记 `previous`。用帧 N 的 motion_vectors 可以把它对到前一帧：像素 (x, y) 在前一帧的位置是 (x − R, y − G)。前一帧只用来和帧 N 成对，不当单独的样本；它是段首时画质不按单独样本的标准（`qc.native_history`）。
"""
README = """\
# 原神多分辨率帧（无损转换版）

由 HGamey/experiments 的 `dataset/export_compact.py` 从平台下载的 raw 转来。每个文件写出后都读回来和 raw
解码（`dataset/read_frame.py`）的结果逐位比较过，完全相同。

    <帧>/frame.json                 这一帧的信息；tiers 下每个文件记了格式、尺寸、数值含义、行序和原 raw 的 sha256
    <帧>/<宽>x<高>/<通道>.png|.exr   每档一个目录，各数据集的通道不完全一样

所有图都是从上往下的行序（第 0 行在画面最上面，x 向右，y 向下）。

| 文件 | 内容 |
|---|---|
| tonemapped.png | 成品画面，8 位 RGB（raw 的 alpha 全是 255 或全是 0 时不存，避免 A=0 在看图软件/浏览器中显示透明/黑屏，A=0 时在 frame.json 标注 `alpha_omitted_constant: 0`；否则存 RGBA） |
| albedo.png | 物体本色与材质分组（`g_a1`），8 位 RGBA：RGB 是 sRGB 编码的 BaseColor/Albedo，A 是实体材质分组标签（`0`=地形/岩石/沙地，`1`=植被灌木，`57–60`=角色） |
| normal.png | 世界空间法线与光滑度（`g_a0`，无损 8 位 RGBA）：RGB = `N*0.5+0.5`（解码 `N = RGB/255*2 - 1`，非天空区为单位向量 `||N||≈1.0`），A = 表面光滑度（0–255） |
| material.png | 镜面 F0/二次着色色与着色模型 ID（`g_a2`，无损 8 位 RGBA）：RGB = 地形 F0（恒 56≈0.04 线性）/植被透射色/角色亮面卡通色，A = 离散着色模型 ID（`0`=地形 PBR，`2`=植被，`4`=角色本体卡通，`5`=角色 1px 描边） |
| ui.png | 带界面的画面，8 位 RGBA，A 是 raw 的 alpha 原样 |
| lit_hdr.exr | 光照，线性 RGB，没有 tonemap；通道 R G B，half（个别帧是 float32，见 frame.json） |
| depth.exr | 深度，通道 Y，float32，0–1，reverse-Z：越近越大，0 是远平面（天空）；若 raw 高 8 位 stencil 不全为 0（如 Maleoon 920 D24S8），另附通道 S（0–255 整数 stencil 原值，frame.json 的 format 会写明） |
| motion_vectors.exr | 通道 R G B，float32。R、G 是本档像素的位移：像素 (x, y) 在上一帧的位置是 (x − R, y − G)；B 实拍只有 0 和 1，1 落在角色、怪物这类会动的物体上（动态物体掩码）。raw 的 2 位 A 不全是 0 的帧（4K 数据集）多一个通道 A（0 或 1，raw 的 A / 3），frame.json 的 format 会写明 |

若采集层支持，每帧 `frame.json` 另带 `engine_dt_s`/`wall_ns` 与行主序 4×4 相机矩阵 `camera_view`/`camera_proj`/`camera_vp`（`p_clip = P @ V @ p_world`）及 `camera_pos`。

### 相机矩阵与 NDC 坐标约定（由 `P[1, 1]` 符号判定）

像素中心 `(u, v)`（`0 <= u < W, 0 <= v < H`，`u` 向右，`v` 向下）与深度 `depth` 重投影到上一帧（`VP_curr = P_curr @ V_curr`，`VP_prev = P_prev @ V_prev`，`T = VP_prev @ np.linalg.inv(VP_curr)`）：

- **`P[1, 1] < 0`（Vulkan NDC，y 向下，`v = 0` 对应 `y_ndc = -1`）**：
  ```python
  x_ndc = 2.0 * (u + 0.5) / W - 1.0
  y_ndc = 2.0 * (v + 0.5) / H - 1.0
  cx, cy, _, cw = T @ np.array([x_ndc, y_ndc, depth, 1.0])
  u_prev, v_prev = (cx / cw * 0.5 + 0.5) * W - 0.5, (cy / cw * 0.5 + 0.5) * H - 0.5
  ```
- **`P[1, 1] > 0`（OpenGL / GLES NDC，y 向上，`v = 0` 对应 `y_ndc = +1`）**：
  ```python
  x_ndc = 2.0 * (u + 0.5) / W - 1.0
  y_ndc = 1.0 - 2.0 * (v + 0.5) / H
  cx, cy, _, cw = T @ np.array([x_ndc, y_ndc, depth, 1.0])
  u_prev, v_prev = (cx / cw * 0.5 + 0.5) * W - 0.5, (0.5 - cy / cw * 0.5) * H - 0.5
  ```

静态像素预测光流 `mv_pred = (u - u_prev, v - v_prev)` 与 `motion_vectors.exr` 同号（像素 `(u, v)` 在上一帧位于 `(u - R, v - G)`）。请勿对 `P[1, 1] < 0` 的 Vulkan 数据套用 OpenGL 的 `y_ndc = 1 - 2v/H`，否则 y 向光流符号会反转（标准实现见 `dataset/camera_pose_qc.py`）。

## Python（numpy、Pillow、`pip install OpenEXR`）

`dataset/read_frame.py` 也能直接读这里的帧（`load_frame("<帧目录>")`，或命令行），数组和读 raw 时的完全相同。

```python
rgb    = np.asarray(Image.open("2388x1080/tonemapped.png"))                       # (H, W, 3|4) uint8
n_rgba = np.asarray(Image.open("2388x1080/normal.png"))                           # (H, W, 4) uint8: N=RGB/255*2-1, smoothness=A
m_rgba = np.asarray(Image.open("2388x1080/material.png"))                         # (H, W, 4) uint8: F0/toon=RGB, shading_model_id=A
a_rgba = np.asarray(Image.open("2388x1080/albedo.png"))                           # (H, W, 4) uint8: albedo(sRGB)=RGB, material_group=A
depth  = OpenEXR.File("2388x1080/depth.exr").channels()["Y"].pixels               # (H, W) float32
lit    = OpenEXR.File("2388x1080/lit_hdr.exr").channels()["RGB"].pixels           # (H, W, 3) float16，R G B
mv     = OpenEXR.File("2388x1080/motion_vectors.exr").channels()["RGB"].pixels    # (H, W, 3) float32：x, y, 动态物体
```

## OpenCV

读 EXR 前要设环境变量 `OPENCV_IO_ENABLE_OPENEXR=1`（在 `import cv2` 之前）。OpenCV 给出的通道顺序是 BGR(A)。

```python
img = cv2.imread("2388x1080/albedo.png", cv2.IMREAD_UNCHANGED)          # (H, W, 4) uint8，B G R A
exr = cv2.imread("2388x1080/motion_vectors.exr", cv2.IMREAD_UNCHANGED)  # (H, W, 3) float32，B G R：x=[..., 2]，y=[..., 1]
```

depth.exr 用 OpenCV 读出来是 (H, W) float32；lit_hdr.exr 读出来是 float32 的 B G R。
"""


DEPTH_ROW = "| depth.exr | 深度，通道 Y，float32，0–1，reverse-Z：越近越大，0 是远平面（天空）；若 raw 高 8 位 stencil 不全为 0（如 Maleoon 920 D24S8），另附通道 S（0–255 整数 stencil 原值，frame.json 的 format 会写明） |"
DEPTH_ROW_STANDARD_Z = "| depth.exr | 深度，通道 Y，float32，0–1，standard-Z（OpenGL ES）：越远越大，0 是近平面，1 是远平面（天空）；若 raw 高 8 位 stencil 不全为 0，另附通道 S（0–255 整数 stencil 原值，frame.json 的 format 会写明） |"
CAM_DELTA_STEREO_SECTION = """
## 零时间差双视角立体配对（`cam_delta`）

本数据集在**同一冻结帧**（`Δt = 0.00 ms`，角色动画、粒子、阴影与光照完全静止同刻）同时输出基线左视角与外参微扰右视角：

- **左视角（基线）**：`tonemapped.png` / `albedo.png` / `normal.png` / `material.png` / `depth.exr`（及可选 `lit_hdr.exr`），相机位姿为 `frame.json` 的 `camera_view`、`camera_proj`、`camera_vp`、`camera_pos`。
- **右视角（微扰）**：`right_tonemapped.png` / `right_albedo.png` / `right_normal.png` / `right_material.png` / `right_depth.exr`（及可选 `right_lit_hdr.exr` / `right_dynamic_mask.png`），精确位姿与相机局部坐标系微扰量（`dx/dy/dz` 米，Unity 相机空间 `+右/+上/+前`；`yaw_deg` 右转、`pitch_deg` 抬头）记录在 `frame.json["cam_delta"]`（`perturbed_view`、`perturbed_proj`、`perturbed_vp`、`perturbed_pos`）。
- **左→右跨视角深度重投影**：将 `VP_left = P_left @ V_left` 与 `VP_right = np.array(meta["cam_delta"]["perturbed_vp"]).reshape(4, 4)` 代入 `T = VP_right @ np.linalg.inv(VP_left)`，按上方 NDC 约定（Vulkan `P[1, 1] < 0`）即可逐像素将左视角深度精确重投影至右视角。
"""


def readme(channels, pairs=False, depth_convention=None):
    """README.md: 这次导出里有的才写 (界面层、成对的前一帧、深度方向约定、双视角立体配对)。"""
    text = README
    if depth_convention == "standard_z_gles":
        text = text.replace(DEPTH_ROW, DEPTH_ROW_STANDARD_Z)
    if "ui_layer" in channels and "ui" not in channels:
        text = text.replace(UI_ROW, UI_LAYER_ROW).replace(ALBEDO_EXAMPLE, ALBEDO_EXAMPLE + UI_LAYER_EXAMPLE)
    elif "ui_layer" in channels:
        text = text.replace(UI_ROW, UI_ROW + UI_LAYER_ROW).replace(ALBEDO_EXAMPLE, ALBEDO_EXAMPLE + UI_LAYER_EXAMPLE)
    if "dynamic_mask" in channels:
        anchor = UI_LAYER_ROW if "ui_layer" in channels else UI_ROW
        text = text.replace(anchor, anchor + DYNAMIC_MASK_ROW, 1)
        text = text.replace(ALBEDO_EXAMPLE, ALBEDO_EXAMPLE + DYNAMIC_MASK_EXAMPLE, 1)
    if pairs:
        line = text.index(CAMERA_LINE)
        line = text.index("\n", line) + 1
        text = text[:line] + PREVIOUS_FRAMES + text[line:]
    if any(c.startswith("right_") for c in channels):
        text = text + CAM_DELTA_STEREO_SECTION
    return text


def write_readme(out):
    """README.md 按输出包里已经导出的所有帧写 (这一批和之前批次的): 包里有的可选通道、成对的前一帧才写它们的说明。"""
    channels, pairs, depth_conv = set(), False, None
    for path in out.glob("*/frame.json"):
        meta = json.loads(path.read_text(encoding="utf-8"))
        channels.update(c for members in meta["tiers"].values() for c in members)
        pairs = pairs or "previous_of" in meta
        if depth_conv is None:
            for members in meta["tiers"].values():
                dc = (members.get("depth") or {}).get("depth_convention")
                if dc:
                    depth_conv = dc
                    break
    (out / "README.md").write_text(readme(channels, pairs, depth_convention=depth_conv), encoding="utf-8")


class ExportError(Exception):
    pass


def require_openexr():
    if OpenEXR is None:
        raise ExportError(NO_OPENEXR)


# ---- 输入: 找帧, 子进程按位置读 raw ----

def find_frames(path):
    """-> [(输出名, frame.json 内容, 读法)]。读法能传给子进程: ("dir", 帧目录) 或 ("tar", tar 路径, {文件: (偏移, 字节数)})。
    输出名: 目录输入是帧目录的名字; tar 输入是帧在 tar 里的目录 (整版 tar 是 <版本>/<帧>)。"""
    path = Path(path)
    if path.is_file() and path.name != "frame.json" and tarfile.is_tarfile(path):
        try:
            tarfile.open(path, "r:").close()
        except tarfile.ReadError:
            raise ExportError(f"{path}: 是压缩过的 tar, 不能按帧并行读; 先解压成 .tar 或目录") from None
    tar, folders = _listing(path)
    if not folders:
        raise ExportError(f"{path}: 没有 frame.json")
    if tar is None:
        return [(folder.resolve().name, json.loads((folder / "frame.json").read_text(encoding="utf-8")),
                 ("dir", str(folder))) for folder in folders]
    with tar:
        members = {m.name: m for m in tar.getmembers() if m.isfile()}
        found = []
        for prefix in folders:
            lead = f"{prefix}/" if prefix else ""
            meta = json.load(tar.extractfile(lead + "frame.json"))
            files = {}
            for _, _, item in _items(meta):
                rel = _relative(item["file"]).as_posix()
                member = members.get(lead + rel)
                if member is None:
                    raise ExportError(f"{path}: tar 里没有 {lead}{rel}")
                files[rel] = (member.offset_data, member.size)
            name = _relative(prefix).as_posix() if prefix else _name(meta, "frame")
            found.append((name, meta, ("tar", str(path), files)))
        return found


def read_raw(source, item):
    """读一个 raw 文件, 字节数和 sha256 和 frame.json 不一致时报错 (下载不完整或数据被改过)。"""
    rel = _relative(item["file"])
    if source[0] == "dir":
        data = (Path(source[1]) / rel).read_bytes()
    else:
        offset, size = source[2][rel.as_posix()]
        with open(source[1], "rb") as f:
            f.seek(offset)
            data = f.read(size)
    if "bytes" in item and len(data) != item["bytes"]:
        raise ExportError(f"{rel}: {len(data)} 字节, frame.json 写的是 {item['bytes']}")
    if "sha256" in item and hashlib.sha256(data).hexdigest() != item["sha256"]:
        raise ExportError(f"{rel}: sha256 和 frame.json 不一致")
    return data


# ---- 每个通道: raw -> 要存的数组 ----

def png_meaning(channel, fmt, encoding=None, alpha_omitted_constant=None):
    """PNG 通道在 frame.json 里的说明: 由通道和存法定 (续导时已经转好的帧也按它更新, 见 refresh_meanings)。"""
    what = encoding if (encoding and channel in ("albedo", "material", "right_albedo", "right_material")) else WHAT[channel]
    if fmt == "PNG 8 位 RGB":
        const_a = 255 if alpha_omitted_constant is None else int(alpha_omitted_constant)
        return f"{what}; 值是 raw 的 R G B 字节原样。raw 的 alpha 全是 {const_a}, 没存"
    return f"{what}; 值是 raw 的 R G B A 字节原样"


def _rgba8_with_meta(channel, item, data):
    """-> (PNG 的像素, (format, meaning), alpha_omitted_constant|None)。
    RGB 是 read_frame 的数组; alpha 也走 decode (每个字节都换成 alpha), 行序规则只有一份。
    非 FORCE_RGBA8 通道在 alpha 恒为 255 或恒为 0 时均存为 8-bit RGB, 避免 A=0 导致看图软件显示透明/黑屏。"""
    enc = item.get("encoding")
    decoded = decode(channel, item, data)
    if decoded.shape[-1] == 4:
        return decoded, ("PNG 8 位 RGBA", png_meaning(channel, "PNG 8 位 RGBA", encoding=enc)), None
    alpha = decode(channel, item, np.repeat(np.frombuffer(data, np.uint8)[3::4], 4).tobytes())[..., 0]
    if channel not in FORCE_RGBA8:
        for const_a in (255, 0):
            if (alpha == const_a).all():
                meaning = png_meaning(channel, "PNG 8 位 RGB", encoding=enc, alpha_omitted_constant=const_a)
                return decoded, ("PNG 8 位 RGB", meaning), const_a
    return np.dstack([decoded, alpha]), ("PNG 8 位 RGBA", png_meaning(channel, "PNG 8 位 RGBA", encoding=enc)), None


def rgba8(channel, item, data):
    """-> (PNG 的像素, 说明)。保留二元组签名兼容已有调用方。"""
    pixels, meta, _ = _rgba8_with_meta(channel, item, data)
    return pixels, meta


def lit_hdr(item, data, channel="lit_hdr"):
    """-> ({EXR 通道: 读回后应得的 float32 数组}, 存的类型, 说明)。half 表示不了的 (指数全 1 的编码) 整个文件存 float32。"""
    lit = decode(channel, item, data)
    with np.errstate(over="ignore"):   # 超出 half 的值变成 inf, 下面的比较就不相等
        exact = np.array_equal(lit.astype(np.float16).astype(np.float32).view(np.uint32), lit.view(np.uint32))
    kind = "half" if exact else "float32 (有 half 表示不了的值)"
    src_fmt = "R16G16B16A16_SFLOAT" if item.get("format", "").startswith("R16G16B16A16_SFLOAT") else "B10G11R11_UFLOAT"
    return ({c: lit[..., k] for k, c in enumerate("RGB")}, np.float16 if exact else np.float32,
            (f"OpenEXR ZIP, R G B {kind}", f"光照, 线性 RGB, 没有 tonemap; {src_fmt} 的原值"))


def depth(item, data, channel="depth"):
    w, h = item["size"]
    top_first = item.get("row_order") == "top_first"
    y = decode(channel, item, data)
    stencil = (np.frombuffer(data, "<u4").reshape(h, w) >> 24)
    if not top_first:
        stencil = stencil[::-1]
    if item.get("depth_convention") == "standard_z_gles":
        base = "深度, D24 的低 24 位除以 2^24−1, 0–1, standard-Z (OpenGL ES): 越远越大, 0 是近平面, 1 是远平面 (天空)"
    else:
        base = "深度, D24 的低 24 位除以 2^24−1, 0–1, reverse-Z: 越近越大, 0 是远平面 (天空)"
    if stencil.any():
        channels = {"Y": y, "S": stencil.astype(np.float32)}
        meaning = base + "。S: raw 高 8 位 stencil 整数原值 (0–255, float32 精确存储, 行序同 Y 为 top_first)"
        return (channels, np.float32, ("OpenEXR ZIP, Y S float32", meaning))
    return ({"Y": y}, np.float32, ("OpenEXR ZIP, Y float32", base + "。raw 的 stencil 全是 0, 没存"))


def motion_vectors(item, data):
    fmt = item.get("format", "")
    top_first = item.get("row_order") == "top_first"
    w, h = item["size"]
    if fmt.startswith("R16G16_UNORM"):
        if not top_first:
            raise ExportError(f"{item['file']}: motion_vectors R16G16_UNORM 需要 row_order=top_first")
        mv = decode("motion_vectors", item, data)
        words = np.frombuffer(data, "<u2").reshape(h, w, 2)
        dyn = ((words[..., 0] > 0) | (words[..., 1] > 0)).astype(np.float32)
        meaning = ("UE5 SceneVelocity 动态物体运动矢量 (R16G16_UNORM 解码)。R、G: 本档像素位移，"
                   "屏幕坐标 (x 向右, y 向下)，像素 (x, y) 在上一帧的位置是 (x − R, y − G)；"
                   "B: 动态物体掩码 (1 = 动态物体写入速度, 0 = 静态背景哨兵值，静态相机重投影需由深度与相机矩阵另算)")
        return ({"R": mv[..., 0], "G": mv[..., 1], "B": dyn}, np.float32, ("OpenEXR ZIP, R G B float32", meaning))
    if top_first:
        raise ExportError(
            f"{item['file']}: motion_vectors 暂不支持 row_order=top_first（当前 A2R10G10B10 解码仅适用于 Unity 编码）"
        )
    words = np.frombuffer(data, "<u4").reshape(h, w)[::-1]   # 和 gi_mv_check.decode_mv 一样: 运动矢量的 raw 从下往上存
    mv = decode("motion_vectors", item, data)
    channels = {"R": mv[..., 0], "G": mv[..., 1], "B": (words & 1023).astype(np.float32) / np.float32(1023)}
    meaning = ("运动矢量。R、G: 本档像素的位移, 屏幕坐标 (x 向右, y 向下), 像素 (x, y) 在上一帧的位置是 (x − R, y − G)。"
               "B: raw 的 10 位 B 分量 / 1023 (实拍只有 0 和 1, 1 落在角色、怪物这类会动的物体上)")
    alpha = words >> 30
    if alpha.any():
        channels["A"] = alpha.astype(np.float32) / np.float32(3)
        meaning += "。A: raw 的 2 位 A 分量 / 3 (实拍只有 0 和 1)"
    return (channels, np.float32, (f"OpenEXR ZIP, {' '.join(channels)} float32", meaning))


def normal_10bit(item, data, channel="normal"):
    """UE5 A2B10G10R10_UNORM_PACK32 normal -> OpenEXR ZIP R G B A float32 (bit-exact lossless with read_frame)."""
    norm = decode(channel, item, data)
    meaning = (item.get("encoding") or
               "世界空间法线与编码属性 (UE5 GBufferA A2B10G10R10_UNORM_PACK32): R/G/B 为 10 位量化值 / 1023, A 为 2 位量化值 / 3")
    return ({c: norm[..., k] for k, c in enumerate("RGBA")}, np.float32, ("OpenEXR ZIP, R G B A float32", meaning))


EXR_CHANNELS = {
    "lit_hdr": lit_hdr,
    "depth": depth,
    "motion_vectors": motion_vectors,
    "normal_10bit": normal_10bit,
    "right_lit_hdr": lambda item, data: lit_hdr(item, data, channel="right_lit_hdr"),
    "right_depth": lambda item, data: depth(item, data, channel="right_depth"),
}


# ---- 写出、读回、逐位比较 ----

def _same(a, b):
    return a.dtype == b.dtype and a.shape == b.shape and a.tobytes() == b.tobytes()


def write_png(path, pixels):
    Image.fromarray(pixels).save(path, format="PNG", compress_level=PNG_LEVEL)
    with Image.open(path) as image:
        back = np.asarray(image)
    if not _same(back, pixels):
        raise ExportError(f"{path}: PNG 读回来和 raw 解码的数组不一致")
    return back


def write_exr(path, expected, dtype):
    """expected: {通道名: float32 (H, W)}, 按 dtype 存; 读回后 (half 换回 float32) 每个通道都要和它逐位相同。"""
    stored = {name: np.ascontiguousarray(a, dtype=dtype) for name, a in expected.items()}
    with OpenEXR.File({"compression": OpenEXR.ZIP_COMPRESSION, "type": OpenEXR.scanlineimage}, stored) as f:
        f.write(str(path))
    with OpenEXR.File(str(path), separate_channels=True) as f:
        back = {name: c.pixels for name, c in f.channels().items()}
    same = sorted(back) == sorted(expected) and all(
        back[n].dtype == dtype and _same(back[n].astype(np.float32), np.ascontiguousarray(a))
        for n, a in expected.items())
    if not same:
        raise ExportError(f"{path}: EXR 读回来和 raw 解码的数组不一致")


def export_file(channel, item, data, folder):
    """一个 raw -> 一个 PNG/EXR, 返回 frame.json 里它的条目。"""
    rel = _relative(item["file"])
    w, h = item["size"]
    alpha_omitted_constant = None
    is_normal_10bit = channel in ("normal", "right_normal") and item.get("format", "").startswith("A2B10G10R10_UNORM")
    if channel in ("dynamic_mask", "right_dynamic_mask"):
        pixels = decode(channel, item, data)
        fmt = "PNG 8 位灰度"
        what = item.get("encoding") or WHAT[channel]
        meaning = f"{what}; 值是 raw 的 R8 字节原样 (0=静态, 1-255=动态实例 ID)"
        out = rel.with_suffix(".png")
        (folder / out).parent.mkdir(parents=True, exist_ok=True)
        write_png(folder / out, pixels)
    elif channel in RGBA8 and not is_normal_10bit:
        pixels, (fmt, meaning), alpha_omitted_constant = _rgba8_with_meta(channel, item, data)
        out = rel.with_suffix(".png")
        (folder / out).parent.mkdir(parents=True, exist_ok=True)
        back = write_png(folder / out, pixels)
        if alpha_omitted_constant is not None:
            rgb_for_raw = back[..., ::-1] if item.get("format", "").startswith("B8G8R8A8_") else back
            rebuilt = np.dstack([rgb_for_raw, np.full((h, w), alpha_omitted_constant, np.uint8)])
            if item.get("row_order") != "top_first":
                rebuilt = rebuilt[::-1]
            if rebuilt.tobytes() != data:
                raise ExportError(
                    f"{folder / out}: PNG 读回加恒定 alpha={alpha_omitted_constant} 后与 raw 字节不一致"
                )
    else:
        if is_normal_10bit:
            expected, dtype, (fmt, meaning) = normal_10bit(item, data, channel=channel)
        else:
            if channel not in EXR_CHANNELS:
                raise ExportError(f"{rel}: 不认识的通道 {channel}")
            expected, dtype, (fmt, meaning) = EXR_CHANNELS[channel](item, data)
        out = rel.with_suffix(".exr")
        (folder / out).parent.mkdir(parents=True, exist_ok=True)
        write_exr(folder / out, expected, dtype)
    body = (folder / out).read_bytes()
    raw = {k: item[k] for k in ("format", "bytes", "sha256", "row_order", "path", "encoding") if k in item}
    res = {"file": out.as_posix(), "size": [w, h], "format": fmt, "meaning": meaning, "row_order": "top_first",
           "bytes": len(body), "sha256": hashlib.sha256(body).hexdigest(), "raw": raw}
    if alpha_omitted_constant == 0:
        res["alpha_omitted_constant"] = 0
    if "depth_convention" in item:
        res["depth_convention"] = item["depth_convention"]
    return res


def convert_frame(job, out_root):
    """一帧 -> <out_root>/<名>/。返回 {通道: [raw 字节, 输出字节]} 和耗时。"""
    name, meta, source = job
    final = Path(out_root) / name
    partial = final.with_name(f".{final.name}.partial")
    start = time.monotonic()
    try:
        if partial.exists():
            shutil.rmtree(partial)
        partial.mkdir(parents=True)
        entry = {k: v for k, v in meta.items() if k != "tiers"}
        entry["export"] = {"by": "HGamey/experiments dataset/export_compact.py", "row_order": "top_first",
                           "lossless": "每个文件读回后和 read_frame 解码 raw 的数组逐位相同"}
        entry["tiers"] = {}
        sizes = {}
        for tier, channel, item in _items(meta):
            data = read_raw(source, item)
            file = export_file(channel, item, data, partial)
            entry["tiers"].setdefault(tier, {})[channel] = file
            total = sizes.setdefault(channel, [0, 0])
            total[0] += len(data)
            total[1] += file["bytes"]
            del data
        (partial / "frame.json").write_text(json.dumps(entry, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
        partial.rename(final)
    except (ExportError, ValueError, OSError) as e:
        shutil.rmtree(partial, ignore_errors=True)
        raise ExportError(f"{name}: {e}") from None
    return sizes, time.monotonic() - start


def _raw_signature(item, size=None):
    return (
        item.get("sha256"),
        item.get("format"),
        item.get("row_order") == "top_first",
        tuple(size if size is not None else (item.get("size") or ())),
    )


def already_done(out_root, name, meta):
    """输出里已有这一帧的 frame.json: 记的 raw 元数据 (sha256/format/有效行序/尺寸) 要和输入一致, 一致就跳过, 不一致报错。"""
    path = Path(out_root) / name / "frame.json"
    if not path.is_file():
        return False
    done = json.loads(path.read_text(encoding="utf-8"))["tiers"]
    listed = {(tier, channel) for tier, members in done.items() for channel in members}
    wanted = {(tier, channel): _raw_signature(item) for tier, channel, item in _items(meta)}
    if listed != set(wanted) or any(
        _raw_signature(done[t][c].get("raw") or {}, done[t][c].get("size")) != sig
        for (t, c), sig in wanted.items()
    ):
        raise ExportError(f"{path.parent}: 已经有这一帧的输出, 但和输入的不是同一份 raw; 换个 --out 或删掉它")
    return True


def already_done_repack(out_root, name, meta):
    """--repack-compact 续跑检查: 已输出帧的 raw 签名需与输入 compact 帧一致。"""
    path = Path(out_root) / name / "frame.json"
    if not path.is_file():
        return False
    done = json.loads(path.read_text(encoding="utf-8"))["tiers"]
    listed = {(tier, channel) for tier, members in done.items() for channel in members}
    wanted = {
        (tier, channel): _raw_signature(item.get("raw") or {}, item.get("size"))
        for tier, channel, item in _items(meta)
    }
    if listed != set(wanted) or any(
        _raw_signature(done[t][c].get("raw") or {}, done[t][c].get("size")) != sig
        for (t, c), sig in wanted.items()
    ):
        raise ExportError(f"{path.parent}: 已经有这一帧的输出, 但和输入的不是同一份 raw; 换个 --out 或删掉它")
    return True


def refresh_meanings(out_root, name):
    """输出包里已经转好的帧 (这一批没传进来的也算): frame.json 里 PNG 通道的说明换成现在的写法 (12-15 ui_layer 的说明改过,
    沿用的老帧还是旧的, 精简清单从 frame.json 读)。PNG 和 raw 的摘要不动; 说明没变就不写。"""
    path = Path(out_root) / name / "frame.json"
    meta = json.loads(path.read_text(encoding="utf-8"))
    changed = False
    for members in meta["tiers"].values():
        for channel, item in members.items():
            if channel in WHAT and item.get("format") in ("PNG 8 位 RGBA", "PNG 8 位 RGB"):
                enc = (item.get("raw") or {}).get("encoding")
                meaning = png_meaning(
                    channel, item["format"], encoding=enc, alpha_omitted_constant=item.get("alpha_omitted_constant")
                )
                changed |= item.get("meaning") != meaning
                item["meaning"] = meaning
    if changed:
        tmp = path.with_name(".frame.json.tmp")
        tmp.write_text(json.dumps(meta, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
        os.replace(tmp, path)


def repack_compact_frame(job, out_root):
    """已有 compact 帧目录无损重打包 -> <out_root>/<名>/。
    只把非 FORCE_RGBA8 且 alpha 恒为 0 或 255 的 RGBA PNG 逐像素无损转为 8-bit RGB PNG (逐位校验 RGB 一致且原 A 全恒定),
    其余文件校验字节数与 sha256 后原样拷贝, 保留原 raw 元数据, 原目录只读不改。"""
    name, meta, source = job
    if source[0] != "dir":
        raise ExportError(f"{name}: --repack-compact 只支持解开后的 compact 帧目录输入")
    src_dir = Path(source[1])
    final = Path(out_root) / name
    if src_dir.resolve() == final.resolve():
        raise ExportError(f"{name}: --repack-compact 不允许原地覆盖输入目录, 请指定新的 --out 目录")
    partial = final.with_name(f".{final.name}.partial")
    start = time.monotonic()
    try:
        if partial.exists():
            shutil.rmtree(partial)
        partial.mkdir(parents=True)
        entry = {k: v for k, v in meta.items() if k != "tiers"}
        entry["tiers"] = {}
        sizes = {}
        for tier, channel, item in _items(meta):
            rel = _relative(item["file"])
            if rel.suffix == ".raw" or not isinstance(item.get("raw"), dict):
                raise ExportError(f"{rel}: 输入不是 compact 帧目录 (仍为 .raw 或缺少 raw 元数据)")
            src_file = src_dir / rel
            if not src_file.is_file():
                raise ExportError(f"{rel}: 缺少源文件")
            src_bytes = src_file.read_bytes()
            if "bytes" in item and len(src_bytes) != item["bytes"]:
                raise ExportError(f"{rel}: {len(src_bytes)} 字节, frame.json 写的是 {item['bytes']}")
            if "sha256" in item and hashlib.sha256(src_bytes).hexdigest() != item["sha256"]:
                raise ExportError(f"{rel}: sha256 和 frame.json 不一致")
            dst_file = partial / rel
            dst_file.parent.mkdir(parents=True, exist_ok=True)
            new_item = dict(item)
            new_item.setdefault("bytes", len(src_bytes))
            new_item.setdefault("sha256", hashlib.sha256(src_bytes).hexdigest())
            converted = False
            if channel in RGBA8 and channel not in FORCE_RGBA8 and rel.suffix == ".png":
                with Image.open(src_file) as image:
                    arr = np.asarray(image)
                if arr.ndim == 3 and arr.shape[2] == 4:
                    alpha = arr[..., 3]
                    const_a = None
                    for candidate in (255, 0):
                        if (alpha == candidate).all():
                            const_a = candidate
                            break
                    if const_a is not None:
                        rgb = np.ascontiguousarray(arr[..., :3])
                        back = write_png(dst_file, rgb)
                        if not _same(back, arr[..., :3]):
                            raise ExportError(f"{rel}: 重打包 PNG 读回 RGB 与原图不一致")
                        out_bytes = dst_file.read_bytes()
                        enc = (item.get("raw") or {}).get("encoding")
                        new_item["format"] = "PNG 8 位 RGB"
                        new_item["meaning"] = png_meaning(
                            channel, "PNG 8 位 RGB", encoding=enc, alpha_omitted_constant=const_a
                        )
                        new_item["bytes"] = len(out_bytes)
                        new_item["sha256"] = hashlib.sha256(out_bytes).hexdigest()
                        if const_a == 0:
                            new_item["alpha_omitted_constant"] = 0
                        else:
                            new_item.pop("alpha_omitted_constant", None)
                        converted = True
            if not converted:
                dst_file.write_bytes(src_bytes)
                if channel in WHAT and new_item.get("format") in ("PNG 8 位 RGBA", "PNG 8 位 RGB"):
                    enc = (new_item.get("raw") or {}).get("encoding")
                    new_item["meaning"] = png_meaning(
                        channel,
                        new_item["format"],
                        encoding=enc,
                        alpha_omitted_constant=new_item.get("alpha_omitted_constant"),
                    )
            entry["tiers"].setdefault(tier, {})[channel] = new_item
            total = sizes.setdefault(channel, [0, 0])
            total[0] += len(src_bytes)
            total[1] += new_item["bytes"]
        (partial / "frame.json").write_text(json.dumps(entry, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
        partial.rename(final)
    except (ExportError, ValueError, OSError) as e:
        shutil.rmtree(partial, ignore_errors=True)
        raise ExportError(f"{name}: {e}") from None
    return sizes, time.monotonic() - start


def _results(todo, out, workers, fn=convert_frame):
    if workers <= 1:
        for job in todo:
            yield job[0], fn(job, out)
        return
    with ProcessPoolExecutor(workers) as pool:
        futures = {pool.submit(fn, job, out): job[0] for job in todo}
        try:
            for future in as_completed(futures):
                yield futures[future], future.result()
        finally:
            pool.shutdown(cancel_futures=True)


def _mb(n):
    return f"{n / 1e6:.1f} MB"


def main(argv=None):
    ap = argparse.ArgumentParser(description="把平台数据集页下载的 raw 帧无损转成 PNG / OpenEXR")
    ap.add_argument("inputs", nargs="+", help="帧目录、frame.json、帧或整版的 tar、含多个帧目录的目录")
    ap.add_argument("--out", type=Path, required=True, help="输出目录 (重跑时跳过已转好的帧)")
    ap.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1), help="并行的进程数 (默认 min(8, CPU 数))")
    ap.add_argument(
        "--repack-compact",
        action="store_true",
        help="输入为已有 compact 帧目录: 仅将非 FORCE_RGBA8 且 alpha 恒 0/255 的 RGBA PNG 无损转为 8-bit RGB 并更新 frame.json 与 README.md",
    )
    a = ap.parse_args(argv)
    if not a.repack_compact:
        require_openexr()
    jobs, seen = [], {}
    for path in a.inputs:
        for job in find_frames(path):
            if job[0] in seen:
                raise ExportError(f"两份输入里有同名的帧 {job[0]} ({seen[job[0]]}, {path})")
            seen[job[0]] = path
            jobs.append(job)
    a.out.mkdir(parents=True, exist_ok=True)
    if a.repack_compact:
        for job in jobs:
            if job[2][0] != "dir":
                raise ExportError(f"{job[0]}: --repack-compact 只支持解开后的 compact 帧目录输入")
            if Path(job[2][1]).resolve() == (a.out / job[0]).resolve():
                raise ExportError(f"{job[0]}: --repack-compact 不允许原地覆盖输入目录, 请指定新的 --out 目录")
        todo = [job for job in jobs if not already_done_repack(a.out, job[0], job[1])]
    else:
        todo = [job for job in jobs if not already_done(a.out, job[0], job[1])]
    for path in a.out.glob("*/frame.json"):   # 和 README 一样按整个输出包: 续导只传新帧时, 之前批次的帧也换
        refresh_meanings(a.out, path.parent.name)
    print(f"{len(jobs)} 帧: {len(jobs) - len(todo)} 帧已经转好, 跳过; 转 {len(todo)} 帧, {a.workers} 个进程")
    totals = {}
    start = time.monotonic()
    worker_fn = repack_compact_frame if a.repack_compact else convert_frame
    try:
        for number, (name, (sizes, seconds)) in enumerate(_results(todo, a.out, a.workers, fn=worker_fn), 1):
            raw, out = (sum(s[k] for s in sizes.values()) for k in (0, 1))
            print(f"[{number}/{len(todo)}] {name}: {_mb(raw)} -> {_mb(out)} ({raw / out:.2f} 倍), {seconds:.1f} 秒",
                  flush=True)
            for channel, (r, o) in sizes.items():
                total = totals.setdefault(channel, [0, 0])
                total[0] += r
                total[1] += o
    finally:
        write_readme(a.out)   # 中途出错时已经转好的帧也有说明
    if totals:
        print(f"完成 {len(todo)} 帧, {time.monotonic() - start:.1f} 秒。各通道 raw -> 输出:")
        for channel, (r, o) in totals.items():
            print(f"  {channel:15} {_mb(r):>11} -> {_mb(o):>10}  {r / o:5.2f} 倍")
        r, o = (sum(t[k] for t in totals.values()) for k in (0, 1))
        print(f"  {'合计':13} {_mb(r):>11} -> {_mb(o):>10}  {r / o:5.2f} 倍")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (ExportError, ValueError, OSError) as e:
        sys.exit(f"export_compact: {e}")
