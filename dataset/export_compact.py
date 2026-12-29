#!/usr/bin/env python3
"""把平台「数据集」页下载的帧 (raw) 无损转成通用格式, 交付用 (要 numpy、Pillow 和 OpenEXR)。

    python3 dataset/export_compact.py <帧目录 | tar | 含多个帧目录的目录> [...] --out <输出目录> [--workers N]

输入和 read_frame.py 一样: 「下载这一帧」或「下载全部」的 tar (不压缩的; 平台下载的就是), 或解开后的目录。
解码全部用 read_frame.decode, 数组的行序和含义以 read_frame 为准。输出都是从上往下的行序 (屏幕坐标, y 向下):
  <输出目录>/<帧>/<W>x<H>/<通道>.png|.exr, <帧>/frame.json (每个文件的格式、尺寸、数值含义、行序), README.md (怎么读)
  tonemapped / albedo / ui  PNG 8 位 RGB (不含透明通道, 避免非不透明度 A 值在看图软件/Photoshop/引擎中显示黑块或透明);
                            raw 的第 4 字节全为 255 或全为 0 时省略 (A=0 时在 frame.json 标注 alpha_omitted_constant=0),
                            若为非常值则无损拆存为独立 8 位灰度 PNG sidecar (<通道>_alpha.png) 并在 frame.json 登记;
                            仅 ui_layer 保持预乘透明 8 位 RGBA PNG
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
import re
import shutil
import sys
import tarfile
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path, PurePosixPath

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402
import quality_annotations as qa  # noqa: E402
from read_frame import _items, _listing, _name, _relative, decode, depth_format_kind, parse_depth_format  # noqa: E402

try:
    import OpenEXR
except ImportError:
    OpenEXR = None

NO_OPENEXR = ("缺少 Python 包 OpenEXR, 写不了 EXR。先装: pip install OpenEXR "
              "(国内可用镜像: pip install -i https://mirrors.aliyun.com/pypi/simple OpenEXR)")
RGBA8 = ("tonemapped", "albedo", "normal", "material", "ui", "ui_layer",
         "right_tonemapped", "right_albedo", "right_normal", "right_material")
# 仅真正的预乘透明图层 (ui_layer) 允许以 RGBA PNG 落盘; 其余所有通道均存为纯 8-bit RGB PNG,
# 非常值第 4 字节无损独立拆存为 8-bit 灰度 sidecar (<channel>_alpha.png), 彻底杜绝非透明度 A 通道导致的黑块/透明误读。
FORCE_RGBA8 = ("ui_layer",)
ALPHA_SIDECAR_WHAT = {
    "albedo_alpha": "albedo (G-buffer g_a1 / UE5 GBufferC) 的 raw 第 4 字节（原神为实体材质分组标签: 0地形/1植被/57-60角色；UE5 为 AO/GBufferC alpha），8 位灰度 PNG；与 albedo.png (RGB) 拼接即逐位还原原 raw RGBA",
    "normal_alpha": "normal (G-buffer g_a0) 的 raw 第 4 字节（表面光滑度 Smoothness, 0–255），8 位灰度 PNG；与 normal.png (RGB) 拼接即逐位还原原 raw RGBA",
    "material_alpha": "material (G-buffer g_a2 / UE5 GBufferB) 的 raw 第 4 字节（原神为离散着色模型 ID: 0地形PBR/2植被/4角色本体/5角色1px描边；UE5《异环》为 ShadingModelID 含皮肤掩码: 22脸部皮肤/16躯干皮肤/18侧脸颈部/6眼球/34头发），8 位灰度 PNG；与 material.png (RGB) 拼接即逐位还原原 raw RGBA",
    "right_albedo_alpha": "right_albedo (右视角 G-buffer q_a1 / UE5 GBufferC) 的 raw 第 4 字节（实体材质分组标签 / UE5 AO），8 位灰度 PNG；与 right_albedo.png (RGB) 拼接即逐位还原原 raw RGBA",
    "right_normal_alpha": "right_normal (右视角 G-buffer q_a0) 的 raw 第 4 字节（表面光滑度 Smoothness, 0–255），8 位灰度 PNG；与 right_normal.png (RGB) 拼接即逐位还原原 raw RGBA",
    "right_material_alpha": "right_material (右视角 G-buffer q_a2 / UE5 GBufferB) 的 raw 第 4 字节（离散着色模型 ID / UE5 ShadingModelID 含皮肤掩码 22/16/18/6/34），8 位灰度 PNG；与 right_material.png (RGB) 拼接即逐位还原原 raw RGBA",
    "tonemapped_alpha": "tonemapped 的 raw 第 4 字节（渲染管线写入的非常值通道，非不透明度），8 位灰度 PNG；与 tonemapped.png (RGB) 拼接即逐位还原原 raw RGBA",
    "right_tonemapped_alpha": "right_tonemapped 的 raw 第 4 字节（渲染管线写入的非常值通道，非不透明度），8 位灰度 PNG；与 right_tonemapped.png (RGB) 拼接即逐位还原原 raw RGBA",
    "ui_alpha": "ui 合成帧缓冲的 raw 第 4 字节（渲染管线写入的非常值通道，非透明层不透明度），8 位灰度 PNG；与 ui.png (RGB) 拼接即逐位还原原 raw RGBA",
}
ALPHA_SIDECAR_CHANNELS = tuple(ALPHA_SIDECAR_WHAT.keys())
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
UI_ROW = "| ui.png | 带界面的画面，8 位 RGB（不含透明通道；非常值 raw 第 4 字节另存为 `ui_alpha.png` 8 位灰度） |\n"
DYNAMIC_MASK_ROW = "| dynamic_mask.png | 动态骨骼实例掩码（`s_a0`），8 位灰度 PNG：`0` 为静态背景/场景，`1–255` 为动态骨骼角色/精灵绘制实例 ID（经主场景深度遮挡测试，多档原生逐像素对齐） |\n"
DYNAMIC_MASK_EXAMPLE = 'dyn    = np.asarray(Image.open("2388x1080/dynamic_mask.png"))                     # (H, W) uint8: 0=静态背景, 1-255=动态骨骼实例 ID\n'
ALBEDO_EXAMPLE = 'albedo = np.asarray(Image.open("2388x1080/albedo.png"))                           # (H, W, 3) uint8: albedo(sRGB) 纯 RGB（可选独立灰度 albedo_alpha.png）\n'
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
    <帧>/<宽>x<高>/<通道>.png|.exr   每档一个目录，各数据集的通道不完全一样（本目录顶层直接平铺各帧文件夹，无外层 frames/ 子目录）

所有图都是从上往下的行序（第 0 行在画面最上面，x 向右，y 向下）。

| 文件 | 内容 |
|---|---|
| tonemapped.png | 成品画面，纯 8 位 RGB（无透明通道；raw 第 4 字节恒为 0 时在 frame.json 标注 `alpha_omitted_constant: 0`，非常值时无损拆存为独立灰度 `tonemapped_alpha.png`） |
| albedo.png | 物体本色（`g_a1`），纯 8 位 RGB（sRGB BaseColor/Albedo，不含透明通道、看图软件零黑块）；原 raw 第 4 字节（实体材质分组标签：`0`=地形、`1`=植被、`57–60`=角色）无损独立存为 8 位灰度 `albedo_alpha.png` |
| normal.png | 世界空间单位法线（`g_a0`），纯 8 位 RGB：`RGB = N*0.5+0.5`（解码 `N = RGB/255*2 - 1`，非天空区 `||N||≈1.0`）；原 raw 第 4 字节（表面光滑度 Smoothness，0–255）无损独立存为 8 位灰度 `normal_alpha.png` |
| material.png | 镜面 F0/二次着色色（`g_a2`），纯 8 位 RGB：地形 F0（恒 56≈0.04 线性）/植被透射色/角色亮面卡通色；原 raw 第 4 字节（离散着色模型 ID：`0`=地形 PBR、`2`=植被、`4`=角色本体、`5`=角色 1px 描边）无损独立存为 8 位灰度 `material_alpha.png` |
| ui.png | 带界面的画面，8 位 RGB（不含透明通道；非常值 raw 第 4 字节另存为 `ui_alpha.png` 8 位灰度） |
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
rgb    = np.asarray(Image.open("2388x1080/tonemapped.png"))                       # (H, W, 3) uint8 纯 RGB
normal = np.asarray(Image.open("2388x1080/normal.png"))                           # (H, W, 3) uint8: N=RGB/255*2-1（光滑度见 normal_alpha.png）
mat    = np.asarray(Image.open("2388x1080/material.png"))                         # (H, W, 3) uint8: F0/toon=RGB（着色模型 ID 见 material_alpha.png）
albedo = np.asarray(Image.open("2388x1080/albedo.png"))                           # (H, W, 3) uint8: albedo(sRGB) 纯 RGB（可选独立灰度 albedo_alpha.png）
depth  = OpenEXR.File("2388x1080/depth.exr").channels()["Y"].pixels               # (H, W) float32
lit    = OpenEXR.File("2388x1080/lit_hdr.exr").channels()["RGB"].pixels           # (H, W, 3) float16，R G B
mv     = OpenEXR.File("2388x1080/motion_vectors.exr").channels()["RGB"].pixels    # (H, W, 3) float32：x, y, 动态物体
```

## OpenCV

读 EXR 前要设环境变量 `OPENCV_IO_ENABLE_OPENEXR=1`（在 `import cv2` 之前）。OpenCV 给出的通道顺序是 BGR(A)。

```python
img = cv2.imread("2388x1080/albedo.png", cv2.IMREAD_UNCHANGED)          # (H, W, 3) uint8，B G R
exr = cv2.imread("2388x1080/motion_vectors.exr", cv2.IMREAD_UNCHANGED)  # (H, W, 3) float32，B G R：x=[..., 2]，y=[..., 1]
```

depth.exr 用 OpenCV 读出来是 (H, W) float32；lit_hdr.exr 读出来是 float32 的 B G R。
"""


DEPTH_ROW = "| depth.exr | 深度，通道 Y，float32，0–1，reverse-Z：越近越大，0 是远平面（天空）；若 raw 高 8 位 stencil 不全为 0（如 Maleoon 920 D24S8），另附通道 S（0–255 整数 stencil 原值，frame.json 的 format 会写明） |"
DEPTH_ROW_STANDARD_Z = "| depth.exr | 深度，通道 Y，float32，0–1，standard-Z（OpenGL ES）：越远越大，0 是近平面，1 是远平面（天空）；若 raw 高 8 位 stencil 不全为 0，另附通道 S（0–255 整数 stencil 原值，frame.json 的 format 会写明） |"
DEPTH_ROW_UNIFIED_REVERSE_Z = "| depth.exr | 深度，通道 Y，float32，0–1，reverse-Z（越近越大，0 是远平面/天空，1 是近平面；已由 `{src}` 在 float32 域执行 `d_rev = 1.0 - d` 翻转统一，含 float32 减法舍入、非逐位可逆，每帧 `camera_proj`/`camera_vp`/`camera_zbuffer_params` 已同步变换）；仅 D24S8 源且 raw 高 8 位 stencil 不全为 0 时另附通道 S（0–255 整数 stencil 原值，frame.json 的 format 会写明） |"
CAM_DELTA_STEREO_SECTION = """
## 零时间差双视角立体配对（`cam_delta`）

本数据集在**同一冻结帧**（`Δt = 0.00 ms`，角色动画、粒子、阴影与光照完全静止同刻）同时输出基线左视角与外参微扰右视角：

- **左视角（基线）**：`tonemapped.png` / `albedo.png` / `normal.png` / `material.png` / `depth.exr`（及可选 `lit_hdr.exr`），相机位姿为 `frame.json` 的 `camera_view`、`camera_proj`、`camera_vp`、`camera_pos`。
- **右视角（微扰）**：`right_tonemapped.png` / `right_albedo.png` / `right_normal.png` / `right_material.png` / `right_depth.exr`（及可选 `right_lit_hdr.exr` / `right_dynamic_mask.png`），精确位姿与相机局部坐标系微扰量（`dx/dy/dz` 米，Unity 相机空间 `+右/+上/+前`；`yaw_deg` 右转、`pitch_deg` 抬头）记录在 `frame.json["cam_delta"]`（`perturbed_view`、`perturbed_proj`、`perturbed_vp`、`perturbed_pos`）。
- **左→右跨视角深度重投影**：将 `VP_left = P_left @ V_left` 与 `VP_right = np.array(meta["cam_delta"]["perturbed_vp"]).reshape(4, 4)` 代入 `T = VP_right @ np.linalg.inv(VP_left)`，按上方 NDC 约定（按 `P[1, 1]` 符号判定 Vulkan `< 0` / OpenGL `> 0`）即可逐像素将左视角深度精确重投影至右视角。
"""


def readme(channels, pairs=False, depth_convention=None, depth_converted_from=None):
    """README.md: 这次导出里有的才写 (界面层、成对的前一帧、深度方向约定、双视角立体配对)。"""
    text = README
    if depth_converted_from:
        text = text.replace(DEPTH_ROW, DEPTH_ROW_UNIFIED_REVERSE_Z.format(src=depth_converted_from))
    elif isinstance(depth_convention, str) and depth_convention.lower().startswith("standard_z"):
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
    channels, pairs, depth_conv, depth_from = set(), False, None, None
    for path in out.glob("*/frame.json"):
        meta = json.loads(path.read_text(encoding="utf-8"))
        channels.update(c for members in meta["tiers"].values() for c in members)
        pairs = pairs or "previous_of" in meta
        if depth_from is None and meta.get("depth_converted_from"):
            depth_from = meta["depth_converted_from"]
        if depth_conv is None and meta.get("depth_convention"):
            depth_conv = meta["depth_convention"]
        for members in meta["tiers"].values():
            d_item = members.get("depth") or {}
            if depth_from is None and d_item.get("depth_converted_from"):
                depth_from = d_item["depth_converted_from"]
            if depth_conv is None and d_item.get("depth_convention"):
                depth_conv = d_item["depth_convention"]
    (out / "README.md").write_text(
        readme(channels, pairs, depth_convention=depth_conv, depth_converted_from=depth_from),
        encoding="utf-8",
    )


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

def is_alpha_sidecar_channel(channel, item=None):
    """是否为无损拆出的 8 位灰度 alpha sidecar 通道。"""
    if isinstance(item, dict) and item.get("raw_channel"):
        return True
    return channel in ALPHA_SIDECAR_WHAT


def alpha_sidecar_channel(channel):
    return f"{channel}_alpha"


def alpha_sidecar_meaning(channel, encoding=None):
    sc = alpha_sidecar_channel(channel)
    base = ALPHA_SIDECAR_WHAT.get(
        sc,
        f"{channel} 的 raw 第 4 字节，8 位灰度 PNG；与 {channel}.png (RGB) 拼接即逐位还原原 raw RGBA",
    )
    if encoding and channel in ("albedo", "material", "normal", "right_albedo", "right_material", "right_normal"):
        return f"{base}（来源说明: {encoding}）"
    return base


def _parse_depth_conv_label(val):
    if not isinstance(val, str):
        return None, None
    low = val.strip().lower()
    if low.startswith("reverse_z"):
        return "reverse_z", val.strip()
    if low.startswith("standard_z"):
        return "standard_z", val.strip()
    return None, None


def resolve_depth_convention(meta=None, item=None):
    """严格解析通道级与帧级深度约定，发现任何显式冲突一律 raise ExportError（fail-closed）。
    返回 (convention_or_None, source_label_or_None)，其中 convention 为 'reverse_z' / 'standard_z' / None。
    """
    ch_conv, ch_lbl = _parse_depth_conv_label(item.get("depth_convention") if isinstance(item, dict) else None)
    fr_conv, fr_lbl = _parse_depth_conv_label(meta.get("depth_convention") if isinstance(meta, dict) else None)
    cm_conv = None
    cm_lbl = None
    if isinstance(meta, dict) and isinstance(meta.get("camera_meta"), dict):
        rz = meta["camera_meta"].get("reverse_z")
        if isinstance(rz, bool):
            cm_conv = "reverse_z" if rz else "standard_z"
            cm_lbl = "reverse_z" if rz else "standard_z_gles"

    found = [
        (src_name, conv, lbl)
        for src_name, conv, lbl in (
            ("item.depth_convention", ch_conv, ch_lbl),
            ("frame.depth_convention", fr_conv, fr_lbl),
            ("frame.camera_meta.reverse_z", cm_conv, cm_lbl),
        )
        if conv is not None
    ]
    convs = {conv for _, conv, _ in found}
    if len(convs) > 1:
        desc = ", ".join(f"{src}={lbl}" for src, _, lbl in found)
        raise ExportError(f"通道级与帧级深度约定冲突（拒绝静默覆盖/翻转）: {desc}")
    if found:
        return found[0][1], found[0][2]
    return None, None


def is_standard_z_depth(meta=None, item=None):
    """判定深度是否为 OpenGL ES Standard-Z (0=near, 1=far)。
    同时识别显式 depth_convention='standard_z*' 与 camera_meta.reverse_z == False（如早期 HM 7.1 立体集）。"""
    for src in (item, meta):
        if isinstance(src, dict):
            dc = src.get("depth_convention")
            if isinstance(dc, str):
                low = dc.lower()
                if low.startswith("reverse_z"):
                    return False
                if low.startswith("standard_z"):
                    return True
    if isinstance(meta, dict):
        cm = meta.get("camera_meta")
        if isinstance(cm, dict) and cm.get("reverse_z") is False:
            return True
    return False


def standard_z_source_label(meta=None, item=None):
    for src in (item, meta):
        if isinstance(src, dict):
            dc = src.get("depth_convention")
            if isinstance(dc, str) and dc.lower().startswith("standard_z"):
                return dc
    if isinstance(meta, dict):
        cm = meta.get("camera_meta")
        if isinstance(cm, dict) and cm.get("reverse_z") is False:
            return "standard_z_gles"
    return "standard_z"


def convert_depth_standard_to_reverse_z(y_f32):
    """Standard-Z [0,1] (0=near, 1=far) -> Reverse-Z [0,1] (0=far, 1=near): d_rev = float32(1.0 - d)."""
    arr = np.asarray(y_f32, dtype=np.float32)
    return np.ascontiguousarray(np.float32(1.0) - arr, dtype=np.float32)


def transform_proj_standard_to_reverse_z(mat16):
    """[0,1] 深度范围下的投影矩阵/VP 矩阵 Reverse-Z 精确线性变换: M_rev @ M，即 row2' = row3 - row2。

    验证: z_ndc' = (w_clip - z_clip) / w_clip = 1 - z_ndc，与 depth_rev = 1.0 - depth 在
    camera_pose_qc 的 T = VP_prev @ inv(VP_curr) 重投影中严格恒等 (误差 0.00e+00 px)。
    """
    m = np.asarray(mat16, dtype=np.float64).reshape(4, 4).copy()
    m[2, :] = m[3, :] - m[2, :]
    return [float(x) for x in m.reshape(16)]


def transform_zbuffer_params_standard_to_reverse_z(params4):
    """_ZBufferParams 从 Standard-Z 变换到 Reverse-Z: [x, y, z, w] -> [-x, x+y, -z, z+w]。"""
    x, y, z, w = (float(v) for v in params4)
    return [-x, x + y, -z, z + w]


def transform_frame_meta_to_reverse_z(meta, source_convention="standard_z_gles"):
    """将帧元数据中的相机投影/VP/ZBufferParams/camera_meta.reverse_z 与 depth_convention 同步变换至 Reverse-Z (幂等防重翻)。"""
    if meta.get("depth_convention") == "reverse_z" and meta.get("depth_converted_from"):
        return False
    changed = False
    if isinstance(meta.get("camera_proj"), list) and len(meta["camera_proj"]) == 16:
        meta["camera_proj"] = transform_proj_standard_to_reverse_z(meta["camera_proj"])
        changed = True
    if isinstance(meta.get("camera_vp"), list) and len(meta["camera_vp"]) == 16:
        meta["camera_vp"] = transform_proj_standard_to_reverse_z(meta["camera_vp"])
        changed = True
    if isinstance(meta.get("camera_zbuffer_params"), list) and len(meta["camera_zbuffer_params"]) == 4:
        meta["camera_zbuffer_params"] = transform_zbuffer_params_standard_to_reverse_z(meta["camera_zbuffer_params"])
        changed = True
    cd = meta.get("cam_delta")
    if isinstance(cd, dict):
        if isinstance(cd.get("perturbed_proj"), list) and len(cd["perturbed_proj"]) == 16:
            cd["perturbed_proj"] = transform_proj_standard_to_reverse_z(cd["perturbed_proj"])
            changed = True
        if isinstance(cd.get("perturbed_vp"), list) and len(cd["perturbed_vp"]) == 16:
            cd["perturbed_vp"] = transform_proj_standard_to_reverse_z(cd["perturbed_vp"])
            changed = True
    cm = meta.get("camera_meta")
    if isinstance(cm, dict) and cm.get("reverse_z") is False:
        cm["reverse_z"] = True
        changed = True
    meta["depth_convention"] = "reverse_z"
    meta["depth_converted_from"] = source_convention
    return changed


def png_meaning(channel, fmt, encoding=None, alpha_omitted_constant=None, alpha_sidecar=None):
    """PNG 通道在 frame.json 里的说明: 由通道和存法定 (续导时已经转好的帧也按它更新, 见 refresh_meanings)。"""
    if channel in ALPHA_SIDECAR_WHAT:
        return alpha_sidecar_meaning(channel[:-len("_alpha")], encoding=encoding)
    what = encoding if (encoding and channel in ("albedo", "material", "right_albedo", "right_material")) else WHAT[channel]
    if fmt == "PNG 8 位 RGB":
        if alpha_sidecar:
            sc_name = PurePosixPath(str(alpha_sidecar)).name
            return f"{what}; 值是 raw 的 R G B 字节原样，raw 第 4 字节已无损独立存为 8 位灰度 PNG ({sc_name})"
        const_a = 255 if alpha_omitted_constant is None else int(alpha_omitted_constant)
        return f"{what}; 值是 raw 的 R G B 字节原样。raw 的 alpha 全是 {const_a}, 没存"
    return f"{what}; 值是 raw 的 R G B A 字节原样"


def _rgba8_split_with_meta(channel, item, data):
    """-> (主 PNG 像素, (format, meaning), alpha_omitted_constant|None, sidecar_alpha|None)。
    仅 FORCE_RGBA8 (ui_layer) 保持 8-bit RGBA；其余所有通道统一落盘为纯 8-bit RGB PNG，
    raw 第 4 字节恒为 255/0 时省略并记录常量，非常值时返回 2D uint8 sidecar_alpha 无损独立存灰度 PNG。"""
    enc = item.get("encoding")
    decoded = decode(channel, item, data)
    if channel in FORCE_RGBA8:
        if decoded.shape[-1] == 4:
            return decoded, ("PNG 8 位 RGBA", png_meaning(channel, "PNG 8 位 RGBA", encoding=enc)), None, None
        alpha = decode(channel, item, np.repeat(np.frombuffer(data, np.uint8)[3::4], 4).tobytes())[..., 0]
        return np.dstack([decoded, alpha]), ("PNG 8 位 RGBA", png_meaning(channel, "PNG 8 位 RGBA", encoding=enc)), None, None

    if decoded.shape[-1] == 4:
        rgb = np.ascontiguousarray(decoded[..., :3])
        alpha = np.ascontiguousarray(decoded[..., 3])
    else:
        rgb = decoded
        alpha = decode(channel, item, np.repeat(np.frombuffer(data, np.uint8)[3::4], 4).tobytes())[..., 0]

    for const_a in (255, 0):
        if (alpha == const_a).all():
            meaning = png_meaning(channel, "PNG 8 位 RGB", encoding=enc, alpha_omitted_constant=const_a)
            return rgb, ("PNG 8 位 RGB", meaning), const_a, None

    sc_name = f"{channel}_alpha.png"
    meaning = png_meaning(channel, "PNG 8 位 RGB", encoding=enc, alpha_sidecar=sc_name)
    return rgb, ("PNG 8 位 RGB", meaning), None, np.ascontiguousarray(alpha, dtype=np.uint8)


def _rgba8_with_meta(channel, item, data):
    """-> (PNG 的像素, (format, meaning), alpha_omitted_constant|None)。兼容旧调用方。"""
    pixels, meta, const_a, _ = _rgba8_split_with_meta(channel, item, data)
    return pixels, meta, const_a


def rgba8(channel, item, data):
    """-> (PNG 的像素, 说明)。保留二元组签名兼容已有调用方。"""
    pixels, meta, _, _ = _rgba8_split_with_meta(channel, item, data)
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


def depth(item, data, channel="depth", unify_reverse_z=False):
    w, h = item["size"]
    top_first = item.get("row_order") == "top_first"
    raw_fmt = item.get("format", "")
    try:
        kind = depth_format_kind(raw_fmt)
    except ValueError as exc:
        raise ExportError(f"{item.get('file', channel)}: {exc}") from exc
    y = decode(channel, item, data)
    is_std = is_standard_z_depth(None, item)
    if kind == "d32f":
        src_label = "D32_SFLOAT_S8_UINT (depth aspect)" if raw_fmt.startswith("D32_SFLOAT_S8_UINT") else "D32_SFLOAT"
        if is_std and unify_reverse_z:
            src_conv = standard_z_source_label(None, item)
            y = convert_depth_standard_to_reverse_z(y)
            base = (
                f"深度, {src_label} 32 位浮点原值由 {src_conv} 按 float32 翻转 (d_rev = 1.0 - d，含 float32 减法舍入) 统一至 reverse-Z (0–1): "
                "越近越大, 0 是远平面 (天空), 1 是近平面 (camera_proj 已同步按 row2' = row3 - row2 变换); 无打包 stencil"
            )
        elif is_std:
            base = f"深度, {src_label} 32 位浮点原值（逐位无损保存）, standard-Z: 越远越大, 0 是近平面, 1 是远平面 (天空); 无打包 stencil"
        else:
            base = f"深度, {src_label} 32 位浮点原值（逐位无损保存）, reverse-Z: 越近越大, 0 是远平面 (天空); 无打包 stencil"
        return ({"Y": y}, np.float32, ("OpenEXR ZIP, Y float32", base))
    # D24_UNORM_S8_UINT: low 24 bits = depth; upper 8 bits [31:24] are preserved as S only when non-zero
    # (for vendor drivers such as Maleoon 920 that pack stencil into the upper byte of D24S8 raw words).
    stencil = (np.frombuffer(data, "<u4").reshape(h, w) >> 24)
    if not top_first:
        stencil = stencil[::-1]
    if is_std and unify_reverse_z:
        src_conv = standard_z_source_label(None, item)
        y = convert_depth_standard_to_reverse_z(y)
        base = (
            f"深度, D24 的低 24 位除以 2^24−1 并由 {src_conv} 在 float32 域翻转 (d_rev = 1.0 - d，含 float32 减法舍入、非逐位可逆) 统一至 reverse-Z (0–1): "
            "越近越大, 0 是远平面 (天空), 1 是近平面 (camera_proj 已同步按 row2' = row3 - row2 变换)"
        )
    elif is_std:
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


def _validate_png_compress_level(level):
    if isinstance(level, bool) or not isinstance(level, int) or not (0 <= level <= 9):
        raise ExportError(f"png_compress_level 必须是 0–9 的整数，收到 {level!r}")
    return level


def _file_size_and_sha256(path):
    h = hashlib.sha256()
    total = 0
    with open(path, "rb") as f:
        while True:
            chunk = f.read(1024 * 1024)
            if not chunk:
                break
            total += len(chunk)
            h.update(chunk)
    return total, h.hexdigest()


def write_png(path, pixels, *, compress_level=PNG_LEVEL):
    level = _validate_png_compress_level(compress_level)
    Image.fromarray(pixels).save(path, format="PNG", compress_level=level)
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


def export_file(
    channel,
    item,
    data,
    folder,
    *,
    sidecars_out=None,
    unify_depth_reverse_z=False,
    png_compress_level=PNG_LEVEL,
):
    """一个 raw -> 一个 PNG/EXR (+ 可选无损 8 位灰度 alpha sidecar), 返回 frame.json 里它的条目。"""
    _validate_png_compress_level(png_compress_level)
    rel = _relative(item["file"])
    w, h = item["size"]
    alpha_omitted_constant = None
    sidecar_rel = None
    sidecar_channel = None
    converted_from_std_z = None
    is_normal_10bit = channel in ("normal", "right_normal") and item.get("format", "").startswith("A2B10G10R10_UNORM")
    if channel in ("dynamic_mask", "right_dynamic_mask"):
        pixels = decode(channel, item, data)
        fmt = "PNG 8 位灰度"
        what = item.get("encoding") or WHAT[channel]
        meaning = f"{what}; 值是 raw 的 R8 字节原样 (0=静态, 1-255=动态实例 ID)"
        out = rel.with_suffix(".png")
        (folder / out).parent.mkdir(parents=True, exist_ok=True)
        write_png(folder / out, pixels, compress_level=png_compress_level)
    elif channel in RGBA8 and not is_normal_10bit:
        pixels, (fmt, meaning), alpha_omitted_constant, sidecar_alpha = _rgba8_split_with_meta(channel, item, data)
        out = rel.with_suffix(".png")
        (folder / out).parent.mkdir(parents=True, exist_ok=True)
        back = write_png(folder / out, pixels, compress_level=png_compress_level)
        bgra = item.get("format", "").startswith("B8G8R8A8_")
        if alpha_omitted_constant is not None:
            rgb_for_raw = back[..., ::-1] if bgra else back
            rebuilt = np.dstack([rgb_for_raw, np.full((h, w), alpha_omitted_constant, np.uint8)])
            if item.get("row_order") != "top_first":
                rebuilt = rebuilt[::-1]
            if rebuilt.tobytes() != data:
                raise ExportError(
                    f"{folder / out}: PNG 读回加恒定 alpha={alpha_omitted_constant} 后与 raw 字节不一致"
                )
        elif sidecar_alpha is not None:
            sidecar_channel = alpha_sidecar_channel(channel)
            sidecar_rel = out.with_name(f"{out.stem}_alpha.png")
            sc_back = write_png(folder / sidecar_rel, sidecar_alpha, compress_level=png_compress_level)
            rgb_for_raw = back[..., ::-1] if bgra else back
            rebuilt = np.dstack([rgb_for_raw, sc_back])
            if item.get("row_order") != "top_first":
                rebuilt = rebuilt[::-1]
            if rebuilt.tobytes() != data:
                raise ExportError(
                    f"{folder / out}: RGB PNG 与灰度 sidecar {sidecar_rel.name} 拼接后与 raw 字节不一致"
                )
            sc_bytes = (folder / sidecar_rel).read_bytes()
            sc_entry = {
                "file": sidecar_rel.as_posix(),
                "size": [w, h],
                "format": "PNG 8 位灰度",
                "meaning": alpha_sidecar_meaning(channel, encoding=item.get("encoding")),
                "row_order": "top_first",
                "bytes": len(sc_bytes),
                "sha256": hashlib.sha256(sc_bytes).hexdigest(),
                "raw_channel": channel,
                "raw_byte_index": 3,
            }
            if sidecars_out is not None:
                sidecars_out[sidecar_channel] = sc_entry
    else:
        if is_normal_10bit:
            expected, dtype, (fmt, meaning) = normal_10bit(item, data, channel=channel)
        elif channel in ("depth", "right_depth") and unify_depth_reverse_z and is_standard_z_depth(None, item):
            converted_from_std_z = standard_z_source_label(None, item)
            expected, dtype, (fmt, meaning) = depth(item, data, channel=channel, unify_reverse_z=True)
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
    if sidecar_rel is not None:
        res["alpha_sidecar"] = sidecar_rel.as_posix()
        res["alpha_sidecar_channel"] = sidecar_channel
    if converted_from_std_z is not None:
        res["depth_convention"] = "reverse_z"
        res["depth_converted_from"] = converted_from_std_z
    elif "depth_convention" in item:
        res["depth_convention"] = item["depth_convention"]
    return res


def convert_frame(job, out_root, *, unify_depth_reverse_z=False, png_compress_level=PNG_LEVEL):
    """一帧 -> <out_root>/<名>/。返回 {通道: [raw 字节, 输出字节]} 和耗时。"""
    _validate_png_compress_level(png_compress_level)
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
        converted_std_z_label = None
        for tier, channel, item in _items(meta):
            data = read_raw(source, item)
            item_for_export = item
            if channel in ("depth", "right_depth"):
                resolved_conv, resolved_lbl = resolve_depth_convention(meta, item)
                if unify_depth_reverse_z and resolved_conv == "standard_z" and not is_standard_z_depth(None, item):
                    item_for_export = dict(item)
                    item_for_export["depth_convention"] = resolved_lbl or "standard_z"
            sidecars = {}
            file = export_file(
                channel,
                item_for_export,
                data,
                partial,
                sidecars_out=sidecars,
                unify_depth_reverse_z=unify_depth_reverse_z,
                png_compress_level=png_compress_level,
            )
            if file.get("depth_converted_from"):
                converted_std_z_label = file["depth_converted_from"]
            tier_dict = entry["tiers"].setdefault(tier, {})
            tier_dict[channel] = file
            total = sizes.setdefault(channel, [0, 0])
            total[0] += len(data)
            total[1] += file["bytes"]
            for sc_ch, sc_entry in sidecars.items():
                tier_dict[sc_ch] = sc_entry
                sc_total = sizes.setdefault(sc_ch, [0, 0])
                sc_total[1] += sc_entry["bytes"]
            del data
        if unify_depth_reverse_z and converted_std_z_label is not None:
            transform_frame_meta_to_reverse_z(entry, source_convention=converted_std_z_label)
        (partial / "frame.json").write_text(json.dumps(entry, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
        if final.exists():
            shutil.rmtree(final)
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


def _all_done_outputs_intact(frame_dir, done_meta):
    """核验 frame.json 登记的每个输出文件（含 sidecar）都在磁盘真实存在、非空且 bytes/sha256 一致。"""
    tiers = done_meta.get("tiers")
    if not isinstance(tiers, dict) or not tiers:
        return False
    for _, _, item in _items(done_meta):
        rel = item.get("file")
        if not rel:
            return False
        fp = Path(frame_dir) / _relative(rel)
        if not fp.is_file():
            return False
        st_size = fp.stat().st_size
        if st_size <= 0:
            return False
        if "bytes" in item and st_size != int(item["bytes"]):
            return False
        if item.get("sha256"):
            _, actual_sha = _file_size_and_sha256(fp)
            if actual_sha != item["sha256"]:
                return False
        sc_rel = item.get("alpha_sidecar")
        if sc_rel:
            sc_p = Path(frame_dir) / _relative(sc_rel)
            if not sc_p.is_file() or sc_p.stat().st_size <= 0:
                return False
    return True


def already_done(out_root, name, meta, *, unify_depth_reverse_z=False):
    """输出里已有这一帧的 frame.json: 核对 raw 签名且验证全部磁盘产物存在/非空/摘要一致，一致才跳过。"""
    path = Path(out_root) / name / "frame.json"
    if not path.is_file():
        return False
    done_meta = json.loads(path.read_text(encoding="utf-8"))
    done = done_meta["tiers"]
    listed = {
        (tier, channel)
        for tier, members in done.items()
        for channel, item in members.items()
        if not is_alpha_sidecar_channel(channel, item)
    }
    wanted = {
        (tier, channel): _raw_signature(item)
        for tier, channel, item in _items(meta)
        if not is_alpha_sidecar_channel(channel, item)
    }
    if listed != set(wanted) or any(
        _raw_signature(done[t][c].get("raw") or {}, done[t][c].get("size")) != sig
        for (t, c), sig in wanted.items()
    ):
        raise ExportError(f"{path.parent}: 已经有这一帧的输出, 但和输入的不是同一份 raw; 换个 --out 或删掉它")
    if any(
        ch in RGBA8
        and ch not in FORCE_RGBA8
        and str(item.get("format") or "") == "PNG 8 位 RGBA"
        for _, ch, item in _items(done_meta)
    ):
        return False
    if unify_depth_reverse_z:
        has_std = False
        for _, ch, item in _items(meta):
            if ch in ("depth", "right_depth"):
                conv, _ = resolve_depth_convention(meta, item)
                if conv == "standard_z":
                    has_std = True
        if has_std and done_meta.get("depth_convention") != "reverse_z":
            return False
    if not _all_done_outputs_intact(path.parent, done_meta):
        return False
    return True


def already_done_repack(out_root, name, meta, *, unify_depth_reverse_z=False):
    """--repack-compact 续跑检查: 已输出帧的 raw 签名需与输入 compact 帧一致且磁盘文件全部完好。"""
    path = Path(out_root) / name / "frame.json"
    if not path.is_file():
        return False
    done_meta = json.loads(path.read_text(encoding="utf-8"))
    done = done_meta["tiers"]
    listed = {
        (tier, channel)
        for tier, members in done.items()
        for channel, item in members.items()
        if not is_alpha_sidecar_channel(channel, item)
    }
    wanted = {
        (tier, channel): _raw_signature(item.get("raw") or {}, item.get("size"))
        for tier, channel, item in _items(meta)
        if not is_alpha_sidecar_channel(channel, item)
    }
    if listed != set(wanted) or any(
        _raw_signature(done[t][c].get("raw") or {}, done[t][c].get("size")) != sig
        for (t, c), sig in wanted.items()
    ):
        raise ExportError(f"{path.parent}: 已经有这一帧的输出, 但和输入的不是同一份 raw; 换个 --out 或删掉它")
    if any(
        ch in RGBA8
        and ch not in FORCE_RGBA8
        and str(item.get("format") or "") == "PNG 8 位 RGBA"
        for _, ch, item in _items(done_meta)
    ):
        return False
    if unify_depth_reverse_z:
        has_std = False
        for _, ch, item in _items(meta):
            if ch in ("depth", "right_depth"):
                conv, _ = resolve_depth_convention(meta, item)
                if conv == "standard_z":
                    has_std = True
        if has_std and done_meta.get("depth_convention") != "reverse_z":
            return False
    if not _all_done_outputs_intact(path.parent, done_meta):
        return False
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
                    channel,
                    item["format"],
                    encoding=enc,
                    alpha_omitted_constant=item.get("alpha_omitted_constant"),
                    alpha_sidecar=item.get("alpha_sidecar"),
                )
                changed |= item.get("meaning") != meaning
                item["meaning"] = meaning
    if changed:
        tmp = path.with_name(".frame.json.tmp")
        tmp.write_text(json.dumps(meta, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
        os.replace(tmp, path)


def _link_or_copy(src_file, dst_file, *, hardlink=True):
    """优先同盘硬链接（零额外 NVMe 占盘），跨盘 EXDEV 或关闭时自动回退文件拷贝。"""
    if hardlink:
        try:
            os.link(src_file, dst_file)
            return
        except OSError:
            pass
    shutil.copyfile(src_file, dst_file)


def repack_compact_frame(
    job,
    out_root,
    *,
    unify_depth_reverse_z=False,
    hardlink_unchanged=True,
    png_compress_level=PNG_LEVEL,
):
    """已有 compact 帧目录无损重打包 -> <out_root>/<名>/。
    1. 所有非 FORCE_RGBA8 (即除 ui_layer 外全部 RGBA PNG: tonemapped/albedo/normal/material/ui/right_*)：
       - 已是 8-bit RGB PNG -> 跳过解码与重写，直接硬链接复用；
       - alpha 恒为 0/255 -> 逐像素无损转为 8-bit RGB PNG (A=0 标注 alpha_omitted_constant=0)；
       - alpha 非常值 -> 逐像素无损拆分为纯 8-bit RGB PNG + 独立 8-bit 灰度 <ch>_alpha.png sidecar，
         严格校验 dstack([rgb_back, a_back]) == orig_rgba 逐位一致。
    2. 可选 unify_depth_reverse_z=True：将 OpenGL ES Standard-Z depth.exr / right_depth.exr 在 float32 域执行翻转
       (d_rev = 1.0 - d，含 float32 减法舍入、非逐位可逆；D24S8 保留 S stencil)，并同步变换 camera_proj / camera_vp / camera_zbuffer_params / cam_delta。
    3. 其余未改动文件（lit_hdr/mv/ui_layer/UE5 normal.exr/Reverse-Z depth 等）校验字节数与 sha256 后优先硬链接复用
       （零额外占盘，跨盘自动回退拷贝），原目录只读不改。"""
    _validate_png_compress_level(png_compress_level)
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
        converted_std_z_label = None
        for tier, channel, item in _items(meta):
            rel = _relative(item["file"])
            is_sc = is_alpha_sidecar_channel(channel, item)
            if rel.suffix == ".raw" or (not is_sc and not isinstance(item.get("raw"), dict)):
                raise ExportError(f"{rel}: 输入不是 compact 帧目录 (仍为 .raw 或缺少 raw 元数据)")
            src_file = src_dir / rel
            if not src_file.is_file():
                raise ExportError(f"{rel}: 缺少源文件")
            src_len, src_sha = _file_size_and_sha256(src_file)
            if "bytes" in item and src_len != item["bytes"]:
                raise ExportError(f"{rel}: {src_len} 字节, frame.json 写的是 {item['bytes']}")
            if "sha256" in item and src_sha != item["sha256"]:
                raise ExportError(f"{rel}: sha256 和 frame.json 不一致")
            dst_file = partial / rel
            dst_file.parent.mkdir(parents=True, exist_ok=True)
            new_item = dict(item)
            new_item.setdefault("bytes", src_len)
            new_item.setdefault("sha256", src_sha)
            converted = False
            sc_added = None
            if channel in RGBA8 and channel not in FORCE_RGBA8 and rel.suffix == ".png":
                with Image.open(src_file) as image:
                    arr = np.asarray(image) if image.mode == "RGBA" else None
                if arr is not None and arr.ndim == 3 and arr.shape[2] == 4:
                    alpha = np.ascontiguousarray(arr[..., 3], dtype=np.uint8)
                    rgb = np.ascontiguousarray(arr[..., :3], dtype=np.uint8)
                    enc = (item.get("raw") or {}).get("encoding")
                    const_a = None
                    for candidate in (255, 0):
                        if (alpha == candidate).all():
                            const_a = candidate
                            break
                    back = write_png(dst_file, rgb, compress_level=png_compress_level)
                    if not _same(back, rgb):
                        raise ExportError(f"{rel}: 重打包 PNG 读回 RGB 与原图不一致")
                    out_len, out_sha = _file_size_and_sha256(dst_file)
                    new_item["format"] = "PNG 8 位 RGB"
                    new_item["bytes"] = out_len
                    new_item["sha256"] = out_sha
                    if const_a is not None:
                        new_item["meaning"] = png_meaning(
                            channel, "PNG 8 位 RGB", encoding=enc, alpha_omitted_constant=const_a
                        )
                        if const_a == 0:
                            new_item["alpha_omitted_constant"] = 0
                        else:
                            new_item.pop("alpha_omitted_constant", None)
                        new_item.pop("alpha_sidecar", None)
                        new_item.pop("alpha_sidecar_channel", None)
                    else:
                        sc_ch = alpha_sidecar_channel(channel)
                        sc_rel = rel.with_name(f"{rel.stem}_alpha.png")
                        sc_dst = partial / sc_rel
                        sc_back = write_png(sc_dst, alpha, compress_level=png_compress_level)
                        if not _same(np.dstack([back, sc_back]), arr):
                            raise ExportError(f"{rel}: 重打包 RGB + {sc_rel.name} 拼回与原 RGBA 不一致")
                        sc_len, sc_sha = _file_size_and_sha256(sc_dst)
                        new_item.pop("alpha_omitted_constant", None)
                        new_item["alpha_sidecar"] = sc_rel.as_posix()
                        new_item["alpha_sidecar_channel"] = sc_ch
                        new_item["meaning"] = png_meaning(
                            channel, "PNG 8 位 RGB", encoding=enc, alpha_sidecar=sc_rel.as_posix()
                        )
                        sc_added = (
                            sc_ch,
                            {
                                "file": sc_rel.as_posix(),
                                "size": list(item["size"]),
                                "format": "PNG 8 位灰度",
                                "meaning": alpha_sidecar_meaning(channel, encoding=enc),
                                "row_order": "top_first",
                                "bytes": sc_len,
                                "sha256": sc_sha,
                                "raw_channel": channel,
                                "raw_byte_index": 3,
                            },
                        )
                    converted = True
            elif (
                channel in ("depth", "right_depth")
                and rel.suffix == ".exr"
            ):
                raw_src_fmt = str((new_item.get("raw") or {}).get("format") or "")
                src_kind = "d24s8"
                src_name = ""
                if raw_src_fmt:
                    try:
                        src_kind, src_name, _ = parse_depth_format(raw_src_fmt)
                    except ValueError as exc:
                        raise ExportError(f"{rel}: {exc}") from exc
                require_openexr()
                try:
                    with OpenEXR.File(str(src_file), separate_channels=True) as f:
                        ch_map = {k: c.pixels.astype(np.float32) for k, c in f.channels().items()}
                except Exception as exc:
                    raise ExportError(f"{rel}: 读取 depth EXR 失败: {exc}") from exc
                if "Y" not in ch_map:
                    raise ExportError(f"{rel}: depth EXR 缺少 Y 通道")
                if not np.all(np.isfinite(ch_map["Y"])):
                    raise ExportError(f"{rel}: depth EXR Y 通道含非有限像素 (NaN/Inf)")
                if "S" in ch_map:
                    if src_kind == "d32f":
                        raise ExportError(
                            f"{rel}: {raw_src_fmt} 为 32 位浮点深度，不应包含打包 stencil 通道 S"
                        )
                    if not np.all(np.isfinite(ch_map["S"])):
                        raise ExportError(f"{rel}: depth EXR S 通道含非有限像素 (NaN/Inf)")
                resolved_conv, resolved_lbl = resolve_depth_convention(meta, item)
                if unify_depth_reverse_z and resolved_conv == "standard_z":
                    src_conv = resolved_lbl or "standard_z"
                    y_rev = convert_depth_standard_to_reverse_z(ch_map["Y"])
                    out_ch = {"Y": y_rev}
                    if "S" in ch_map:
                        out_ch["S"] = np.ascontiguousarray(ch_map["S"], dtype=np.float32)
                    write_exr(dst_file, out_ch, np.float32)
                    out_len, out_sha = _file_size_and_sha256(dst_file)
                    if src_kind == "d32f":
                        src_label = (
                            "D32_SFLOAT_S8_UINT (depth aspect)"
                            if src_name == "D32_SFLOAT_S8_UINT"
                            else "D32_SFLOAT"
                        )
                        base = (
                            f"深度, {src_label} 32 位浮点原值由 {src_conv} 按 float32 翻转 (d_rev = 1.0 - d，含 float32 减法舍入) 统一至 reverse-Z (0–1): "
                            "越近越大, 0 是远平面 (天空), 1 是近平面 (camera_proj 已同步按 row2' = row3 - row2 变换); 无打包 stencil"
                        )
                        new_item["format"] = "OpenEXR ZIP, Y float32"
                        new_item["meaning"] = base
                    else:
                        base = (
                            f"深度, D24 的低 24 位除以 2^24−1 并由 {src_conv} 在 float32 域翻转 (d_rev = 1.0 - d，含 float32 减法舍入、非逐位可逆) 统一至 reverse-Z (0–1): "
                            "越近越大, 0 是远平面 (天空), 1 是近平面 (camera_proj 已同步按 row2' = row3 - row2 变换)"
                        )
                        if "S" in out_ch:
                            new_item["format"] = "OpenEXR ZIP, Y S float32"
                            new_item["meaning"] = base + "。S: raw 高 8 位 stencil 整数原值 (0–255, float32 精确存储, 行序同 Y 为 top_first)"
                        else:
                            new_item["format"] = "OpenEXR ZIP, Y float32"
                            new_item["meaning"] = base + "。raw 的 stencil 全是 0, 没存"
                    new_item["depth_convention"] = "reverse_z"
                    new_item["depth_converted_from"] = src_conv
                    new_item["bytes"] = out_len
                    new_item["sha256"] = out_sha
                    converted_std_z_label = src_conv
                    converted = True
            if not converted:
                _link_or_copy(src_file, dst_file, hardlink=hardlink_unchanged)
                if channel in WHAT and new_item.get("format") in ("PNG 8 位 RGBA", "PNG 8 位 RGB"):
                    enc = (new_item.get("raw") or {}).get("encoding")
                    new_item["meaning"] = png_meaning(
                        channel,
                        new_item["format"],
                        encoding=enc,
                        alpha_omitted_constant=new_item.get("alpha_omitted_constant"),
                        alpha_sidecar=new_item.get("alpha_sidecar"),
                    )
            tier_dict = entry["tiers"].setdefault(tier, {})
            tier_dict[channel] = new_item
            total = sizes.setdefault(channel, [0, 0])
            total[0] += src_len
            total[1] += new_item["bytes"]
            if sc_added is not None:
                sc_ch, sc_entry = sc_added
                tier_dict[sc_ch] = sc_entry
                sc_total = sizes.setdefault(sc_ch, [0, 0])
                sc_total[1] += sc_entry["bytes"]
        if unify_depth_reverse_z and converted_std_z_label is not None:
            transform_frame_meta_to_reverse_z(entry, source_convention=converted_std_z_label)
        (partial / "frame.json").write_text(json.dumps(entry, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
        if final.exists():
            shutil.rmtree(final)
        partial.rename(final)
    except (ExportError, ValueError, OSError) as e:
        shutil.rmtree(partial, ignore_errors=True)
        raise ExportError(f"{name}: {e}") from None
    return sizes, time.monotonic() - start


def _run_convert_job(args):
    job, out, unify, png_level, _hardlink = args
    return convert_frame(job, out, unify_depth_reverse_z=unify, png_compress_level=png_level)


def _run_repack_job(args):
    job, out, unify, png_level, hardlink = args
    return repack_compact_frame(
        job,
        out,
        unify_depth_reverse_z=unify,
        hardlink_unchanged=hardlink,
        png_compress_level=png_level,
    )


def _results(
    todo,
    out,
    workers,
    fn=convert_frame,
    unify_depth_reverse_z=False,
    png_compress_level=PNG_LEVEL,
    hardlink_unchanged=True,
):
    if workers <= 1:
        for job in todo:
            if fn is repack_compact_frame:
                yield job[0], fn(
                    job,
                    out,
                    unify_depth_reverse_z=unify_depth_reverse_z,
                    hardlink_unchanged=hardlink_unchanged,
                    png_compress_level=png_compress_level,
                )
            else:
                yield job[0], fn(
                    job,
                    out,
                    unify_depth_reverse_z=unify_depth_reverse_z,
                    png_compress_level=png_compress_level,
                )
        return
    runner = _run_repack_job if fn is repack_compact_frame else _run_convert_job
    with ProcessPoolExecutor(workers) as pool:
        futures = {
            pool.submit(runner, (job, out, unify_depth_reverse_z, png_compress_level, hardlink_unchanged)): job[0]
            for job in todo
        }
        try:
            for future in as_completed(futures):
                yield futures[future], future.result()
        finally:
            pool.shutdown(cancel_futures=True)


def load_exclude_frames(path):
    """读取坏帧剔除名单（支持纯文本每行一帧名/忽略空行与 # 注释，或 JSON list / dict）。
    返回归一化集合，支持按 <frame_dir_name>、<job[:8]>-<frame>、<job>:<frame> 或整数帧号匹配。"""
    p = Path(path)
    if not p.is_file():
        raise ExportError(f"--exclude-frames 文件不存在: {p}")
    text = p.read_text(encoding="utf-8").strip()
    if not text:
        return set()
    items = set()
    if p.suffix.lower() == ".json" or text[0] in "[{":
        try:
            obj = json.loads(text)
        except json.JSONDecodeError as exc:
            raise ExportError(f"--exclude-frames JSON 解析失败 ({p}): {exc}") from None
        if isinstance(obj, list):
            for v in obj:
                s = str(v).strip()
                if s:
                    items.add(s)
        elif isinstance(obj, dict):
            if set(obj.keys()) <= {"exclude", "frames", "exclude_frames"} and any(
                isinstance(v, list) for v in obj.values()
            ):
                for v in obj.values():
                    if isinstance(v, list):
                        for elem in v:
                            s = str(elem).strip()
                            if s:
                                items.add(s)
            else:
                for k in obj:
                    s = str(k).strip()
                    if s:
                        items.add(s)
        else:
            raise ExportError(f"--exclude-frames JSON 顶层须为 list 或 dict: {p}")
        return items
    for raw_line in text.splitlines():
        line = raw_line.split("#", 1)[0].strip()
        if not line:
            continue
        items.add(line.split()[0])
    return items


def frame_matches_exclude(name, meta, excludes):
    """判定一帧是否命中 --exclude-frames 名单。"""
    if not excludes:
        return False
    candidates = {str(name)}
    job = meta.get("job") if isinstance(meta, dict) else None
    fnum = meta.get("frame") if isinstance(meta, dict) else None
    if fnum is not None:
        candidates.add(str(fnum))
    if job and fnum is not None:
        candidates.add(f"{job}:{fnum}")
        candidates.add(f"{str(job)[:8]}-{fnum}")
    return bool(candidates & excludes)


def filter_excluded_entries(entries, excludes, *, name_of, meta_of):
    """过滤命中黑名单的帧，并级联剔除与之通过 previous / previous_of 互链的成对帧，绝不留悬空引用。
    返回 (kept_entries, excluded_names, cascaded_names)。"""
    if not excludes:
        return list(entries), [], []
    direct_idx = {
        i for i, e in enumerate(entries)
        if frame_matches_exclude(name_of(e, i), meta_of(e), excludes)
    }
    if not direct_idx:
        return list(entries), [], []
    by_jf = {}
    for i, e in enumerate(entries):
        m = meta_of(e)
        if isinstance(m, dict) and m.get("job") is not None and m.get("frame") is not None:
            by_jf[(m["job"], m["frame"])] = i
    drop_idx = set(direct_idx)
    frontier = list(direct_idx)
    while frontier:
        cur = frontier.pop()
        m = meta_of(entries[cur])
        if not isinstance(m, dict) or m.get("job") is None:
            continue
        job = m["job"]
        for link_key in ("previous", "previous_of"):
            linked_f = m.get(link_key)
            if linked_f is not None:
                partner = by_jf.get((job, linked_f))
                if partner is not None and partner not in drop_idx:
                    drop_idx.add(partner)
                    frontier.append(partner)
    kept = [e for i, e in enumerate(entries) if i not in drop_idx]
    excluded_names = [name_of(entries[i], i) for i in sorted(drop_idx)]
    cascaded_names = [name_of(entries[i], i) for i in sorted(drop_idx - direct_idx)]
    return kept, excluded_names, cascaded_names


def _mb(n):
    return f"{n / 1e6:.1f} MB"


def main(argv=None):
    ap = argparse.ArgumentParser(description="把平台数据集页下载的 raw 帧无损转成 PNG / OpenEXR")
    ap.add_argument("inputs", nargs="+", help="帧目录、frame.json、帧或整版的 tar、含多个帧目录的目录")
    ap.add_argument("--out", type=Path, required=True, help="输出目录 (重跑时跳过已转好的帧)")
    ap.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1), help="并行的进程数 (默认 min(8, CPU 数))")
    ap.add_argument(
        "--png-compress-level",
        type=int,
        default=PNG_LEVEL,
        help="PNG zlib 压缩级别 0–9（默认 6；批量重压可选 3，速度约快 2.5 倍且严格逐位无损）",
    )
    ap.add_argument(
        "--repack-compact",
        action="store_true",
        help="输入为已有 compact 帧目录: 将非 ui_layer 的 RGBA PNG 无损转为纯 8-bit RGB (+ 非常值第 4 字节独立灰度 sidecar) 并更新 frame.json 与 README.md",
    )
    ap.add_argument(
        "--hardlink-unchanged",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="--repack-compact 对未改动文件优先同盘硬链接（零额外占盘，跨盘自动回退拷贝；默认开启）",
    )
    ap.add_argument(
        "--unify-depth-reverse-z",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="将 OpenGL ES Standard-Z (0=near, 1=far) depth.exr 在 float32 域执行翻转 (d_rev = 1.0 - d，含 float32 减法舍入、非逐位可逆) 统一至 Reverse-Z (0=far, 1=near)，并同步变换 camera_proj / camera_vp / camera_zbuffer_params（原始 raw 导出默认开启，--repack-compact 默认关闭，可用 --no-unify-depth-reverse-z 显式关闭）",
    )
    ap.add_argument(
        "--exclude-frames",
        type=Path,
        default=None,
        help="坏帧剔除名单路径（纯文本每行一帧名或 JSON list/dict）；命中的帧及其 previous/previous_of 成对帧将被跳过",
    )
    ap.add_argument(
        "--quality-annotations",
        type=Path,
        default=None,
        help="可选：非破坏性质量标注 JSON（hgamey/quality-annotations@1 或 adversarial_audit --json 报告）；保留全部连续帧并将逐帧质量标签写入 frame.json 及输出目录 quality_annotations.json",
    )
    ap.add_argument(
        "--missing-channel-reasons",
        default=None,
        help="可选：基准 8 通道缺失原因 JSON 文件路径或内联 JSON 对象（{\"<channel>\": \"<简明中文技术原因>\"}）",
    )
    ap.add_argument(
        "--require-missing-channel-reasons",
        action="store_true",
        help="严格要求任意缺失的基准 8 通道均提供非空技术原因，否则报错退出",
    )
    a = ap.parse_args(argv)
    unify_revz = (not a.repack_compact) if a.unify_depth_reverse_z is None else bool(a.unify_depth_reverse_z)
    _validate_png_compress_level(a.png_compress_level)
    loaded_annotations = None
    if a.quality_annotations is not None:
        try:
            loaded_annotations = qa.load_quality_annotations(a.quality_annotations)
        except qa.QualityAnnotationError as exc:
            raise ExportError(str(exc)) from None
    loaded_mc_reasons = None
    if a.missing_channel_reasons is not None:
        try:
            loaded_mc_reasons = qa.load_missing_channel_reasons(a.missing_channel_reasons)
        except qa.QualityAnnotationError as exc:
            raise ExportError(str(exc)) from None
    if not a.repack_compact or unify_revz:
        require_openexr()
    excludes = load_exclude_frames(a.exclude_frames) if a.exclude_frames is not None else set()
    jobs, seen = [], {}
    for path in a.inputs:
        for job in find_frames(path):
            if job[0] in seen:
                raise ExportError(f"两份输入里有同名的帧 {job[0]} ({seen[job[0]]}, {path})")
            seen[job[0]] = path
            jobs.append(job)
    if excludes:
        jobs, excluded_names, cascaded_names = filter_excluded_entries(
            jobs, excludes, name_of=lambda j, _i: j[0], meta_of=lambda j: j[1]
        )
        if excluded_names:
            extra = f"（含成对级联剔除 {len(cascaded_names)} 帧）" if cascaded_names else ""
            print(f"按 --exclude-frames 剔除 {len(excluded_names)} 帧{extra}: {excluded_names[:8]}")
        if not jobs:
            raise ExportError("按 --exclude-frames 剔除后无剩余可导出帧")
    # Pre-check --require-missing-channel-reasons over the FINAL union of already-exported resumed frames
    # plus incoming jobs BEFORE creating/writing any output files!
    if a.require_missing_channel_reasons:
        pre_reasons = {}
        if loaded_annotations is not None and loaded_annotations["dataset"].get("missing_channels"):
            try:
                pre_reasons.update(
                    {k: v for k, v in qa.validate_missing_channel_reasons(loaded_annotations["dataset"]["missing_channels"], allow_empty=True).items() if v}
                )
            except qa.QualityAnnotationError as exc:
                raise ExportError(str(exc)) from None
        if loaded_mc_reasons is not None:
            pre_reasons.update({k: v for k, v in loaded_mc_reasons.items() if v})
        union_preview = {}
        if a.out.is_dir():
            for ex_fj in sorted(
                p for p in a.out.rglob("frame.json")
                if not any(part.startswith(".") for part in p.relative_to(a.out).parts)
            ):
                ex_rel = ex_fj.parent.relative_to(a.out).as_posix()
                ex_meta = json.loads(ex_fj.read_text(encoding="utf-8"))
                union_preview[ex_rel] = {
                    "name": ex_rel, "rel_path": ex_rel, "meta": ex_meta,
                    "job": ex_meta.get("job"), "frame": ex_meta.get("frame"),
                }
        for j in jobs:
            j_rel = Path(j[0]).as_posix()
            union_preview[j_rel] = {
                "name": j_rel, "rel_path": j_rel, "meta": j[1],
                "job": j[1].get("job"), "frame": j[1].get("frame"),
            }
        pre_cov = qa.evaluate_channel_coverage(list(union_preview.values()), missing_channel_reasons=pre_reasons)
        if pre_cov["unexplained_missing_channels"]:
            raise ExportError(
                "缺少标准 8 通道且未写明技术原因: " + ", ".join(pre_cov["unexplained_missing_channels"])
            )
    a.out.mkdir(parents=True, exist_ok=True)
    if a.repack_compact:
        for job in jobs:
            if job[2][0] != "dir":
                raise ExportError(f"{job[0]}: --repack-compact 只支持解开后的 compact 帧目录输入")
            if Path(job[2][1]).resolve() == (a.out / job[0]).resolve():
                raise ExportError(f"{job[0]}: --repack-compact 不允许原地覆盖输入目录, 请指定新的 --out 目录")
        todo = [
            job for job in jobs
            if not already_done_repack(a.out, job[0], job[1], unify_depth_reverse_z=unify_revz)
        ]
    else:
        todo = [
            job for job in jobs
            if not already_done(a.out, job[0], job[1], unify_depth_reverse_z=unify_revz)
        ]
    for path in a.out.glob("*/frame.json"):   # 和 README 一样按整个输出包: 续导只传新帧时, 之前批次的帧也换
        refresh_meanings(a.out, path.parent.name)
    print(f"{len(jobs)} 帧: {len(jobs) - len(todo)} 帧已经转好, 跳过; 转 {len(todo)} 帧, {a.workers} 个进程")
    totals = {}
    start = time.monotonic()
    worker_fn = repack_compact_frame if a.repack_compact else convert_frame
    try:
        for number, (name, (sizes, seconds)) in enumerate(
            _results(
                todo,
                a.out,
                a.workers,
                fn=worker_fn,
                unify_depth_reverse_z=unify_revz,
                png_compress_level=a.png_compress_level,
                hardlink_unchanged=a.hardlink_unchanged,
            ),
            1,
        ):
            raw, out = (sum(s[k] for s in sizes.values()) for k in (0, 1))
            ratio_str = f"{raw / out:.2f} 倍" if out > 0 else "n/a"
            print(f"[{number}/{len(todo)}] {name}: {_mb(raw)} -> {_mb(out)} ({ratio_str}), {seconds:.1f} 秒",
                  flush=True)
            for channel, (r, o) in sizes.items():
                total = totals.setdefault(channel, [0, 0])
                total[0] += r
                total[1] += o
    finally:
        write_readme(a.out)   # 中途出错时已经转好的帧也有说明
    if loaded_annotations is not None or loaded_mc_reasons is not None or a.require_missing_channel_reasons:
        # Enumerate ALL exported and resumed frame.json files recursively in natural numeric sequence order
        # (supports nested <version>/<frame>/frame.json tar layout and orders 9, 10, 11 naturally!).
        raw_out_records = []
        for fj_path in a.out.rglob("frame.json"):
            rel_parts = fj_path.relative_to(a.out).parts
            if any(part.startswith(".") for part in rel_parts):
                continue
            rel_name = fj_path.parent.relative_to(a.out).as_posix()
            fmeta = json.loads(fj_path.read_text(encoding="utf-8"))
            fno = fmeta.get("frame")
            has_int_fno = isinstance(fno, int) and not isinstance(fno, bool)
            nat_key = tuple(
                (0, int(tok)) if tok.isdigit() else (1, tok)
                for tok in re.split(r"(\d+)", rel_name)
                if tok
            )
            sort_key = (
                str(fmeta.get("segment") or ""),
                str(fmeta.get("job") or ""),
                0 if has_int_fno else 1,
                int(fno) if has_int_fno else 0,
                nat_key,
            )
            raw_out_records.append((sort_key, fj_path, rel_name, fmeta))
        raw_out_records.sort(key=lambda item: item[0])
        out_frame_paths = [item[1] for item in raw_out_records]
        frame_items = [(item[2], item[3]) for item in raw_out_records]
        try:
            updated_metas, rebuilt_ann, ann_stats = qa.reconcile_frame_annotations(
                frame_items,
                loaded_annotations,
                dataset_id=a.out.resolve().name,
                missing_channel_reasons=loaded_mc_reasons,
                require_missing_channel_reasons=a.require_missing_channel_reasons,
            )
        except qa.QualityAnnotationError as exc:
            raise ExportError(str(exc)) from None
        for fj_path, updated_meta in zip(out_frame_paths, updated_metas):
            tmp_fj = fj_path.with_name(f".{fj_path.name}.tmp.{os.getpid()}")
            tmp_fj.write_text(json.dumps(updated_meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            os.replace(tmp_fj, fj_path)
        qa.write_quality_annotations(a.out / "quality_annotations.json", rebuilt_ann)
        print(
            f"已写入非破坏性质量标注: {a.out / 'quality_annotations.json'} "
            f"(frames={ann_stats['total_frames']}, matched={ann_stats['matched_frames']}, "
            f"flagged={ann_stats['flagged_frames']}, missing_channels={len(ann_stats['missing_channels'])}, "
            f"unexplained={len(ann_stats['unexplained_missing_channels'])}, passed={rebuilt_ann['dataset']['passed']})"
        )
    if totals:
        print(f"完成 {len(todo)} 帧, {time.monotonic() - start:.1f} 秒。各通道 raw -> 输出:")
        for channel, (r, o) in totals.items():
            ratio_str = f"{r / o:5.2f} 倍" if o > 0 else "  n/a"
            print(f"  {channel:15} {_mb(r):>11} -> {_mb(o):>10}  {ratio_str}")
        r, o = (sum(t[k] for t in totals.values()) for k in (0, 1))
        print(f"  {'合计':13} {_mb(r):>11} -> {_mb(o):>10}  {r / o:5.2f} 倍")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (ExportError, ValueError, OSError) as e:
        sys.exit(f"export_compact: {e}")
