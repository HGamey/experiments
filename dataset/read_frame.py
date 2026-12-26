#!/usr/bin/env python3
"""把平台「数据集」页下载的帧读成数组或图片 (要 numpy 和 Pillow; 读 .exr 还要 OpenEXR)。

    python3 -I dataset/read_frame.py <帧目录或 tar> [--png 目录] [--npy 目录] [--check] [--native]

输入可以是「下载这一帧」得到的 tar 或解开后的目录 (frame.json 加 <W>x<H>/<通道>.raw), 也可以是「下载全部」的整版
tar 或解开后的目录 (每帧一个子目录), 逐帧处理。不带选项时打印每档每个通道的数组形状和取值范围。
无损压缩版 (export_compact.py 的输出, 或平台上无损压缩版数据集的下载) 里的文件是 <通道>.png / .exr, 也照样读:
得到的数组和读原 raw 的逐位相同 (export_compact 写出时核对过), 下面的选项也都一样用。
  --check   逐个文件核对字节数和 sha256 是否和 frame.json 一致, 不一致时报错, 退出码 1 (无损压缩版核对的是转好的文件)
  --png     出可看的图 <目录>/<帧名>/<档>.<通道>.png, 和平台预览是同一套变换 (release_images.display):
            光照 HDR 做 x/(1+x) 再转 sRGB; 深度按接近 1080 那档的 1%–99.5% 分位拉伸; 运动矢量的色相是方向,
            亮度是位移 (折成 1080p 16 像素及以上最亮)
  --npy     把 load_frame 的数组存成 <目录>/<帧名>/<档>.<通道>.npy
  --native  原生自检: 每档是不是按本档分辨率画的, 口径和合格线都和平台质检相同 (见 native_report)

作为库:
    from read_frame import load_frame, frames
    tiers = load_frame("<帧目录或 tar>")            # {"1194x540": {"tonemapped": ndarray, ...}, ...}
    for meta, tiers in frames("<整版 tar>"): ...    # meta 是这一帧的 frame.json

数组都是从上往下的行序, 也就是屏幕坐标: 第 0 行在画面最上面, x 向右, y 向下。
  tonemapped / albedo / ui  uint8 (H, W, 3) RGB, 去掉 alpha (和平台预览一样)。albedo 的值是 sRGB 编码（原始/PNG 文件保留 A=实体材质分组标签）。
  normal                    uint8 (H, W, 4) RGBA (g_a0, UNORM): RGB = 世界空间单位法线 N*0.5+0.5（解码 N=RGB/255*2-1）, A = 表面光滑度。
  material                  uint8 (H, W, 4) RGBA (g_a2, SRGB): RGB = 镜面 F0/二次着色色, A = 离散着色模型 ID（0地形/2植被/4角色/5角色描边）。
  ui_layer                  uint8 (H, W, 4) RGBA: 只有界面的一层, RGB = 预乘过 α 的界面颜色, A = α; 贴回见 ui_matte.composite。
  dynamic_mask              uint8 (H, W) 灰度 (s_a0, R8_UNORM, 1 字节/像素): 0 = 静态背景/场景, 1–255 = 动态骨骼角色/精灵绘制实例 ID。
  lit_hdr                   float32 (H, W, 3) 线性 RGB, B10G11R11_UFLOAT 的原值, 没有 tonemap。
  depth                     float32 (H, W), D24 的低 24 位除以 2^24−1, 0–1。默认 reverse-Z (越近越大, 0 是远平面/天空); 若 frame.json 标注 depth_convention="standard_z_gles" (OpenGL ES) 则为 standard-Z (0 为近平面, 1 为远平面/天空)。
  motion_vectors            float32 (H, W, 2), 单位是本档像素, 屏幕坐标: 像素 (x, y) 上的这一点在上一帧的位置是
                            (x − mv[y, x, 0], y − mv[y, x, 1])。和文件里 UV 编码的换算见 gi_mv_check.mv_pixels。
raw 文件里的行序: frame.json 标了 "row_order": "top_first" 的 (带界面的 ui, Megacity 的成品) 从上往下存, 其余都是
从下往上存 (第 0 行在画面最下面)。读出时统一成从上往下, 和平台预览 (release_images) 的处理一致。
"""
import argparse
import json
import re
import sys
import tarfile
import tempfile
from pathlib import Path, PurePosixPath

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np  # noqa: E402
from beauty_batch import (NATIVE_SHARE, NATIVE_VIEWS, decode_depth, decode_lit, decode_rgba8,  # noqa: E402
                          decode_rgba16f, native_ratio, native_shortfall, sha256_of, tonemap_png)
from gi_mv_check import mv_pixels  # noqa: E402
from PIL import Image  # noqa: E402

try:
    import OpenEXR
except ImportError:
    OpenEXR = None

# 每个通道的 raw 格式 (frame.json 的 format 以它开头); dynamic_mask 每像素 1 字节, 其余每像素 4 字节
FORMATS = {"tonemapped": ("R8G8B8A8_", "B8G8R8A8_"), "albedo": "R8G8B8A8_", "normal": ("R8G8B8A8_", "A2B10G10R10_UNORM"),
           "material": "R8G8B8A8_", "ui": "R8G8B8A8_", "ui_layer": "R8G8B8A8_",
           "dynamic_mask": "R8_UNORM",
           "lit_hdr": ("B10G11R11_UFLOAT", "R16G16B16A16_SFLOAT"),
           "depth": ("D24_UNORM_S8_UINT", "D32_SFLOAT_S8_UINT", "D32_SFLOAT"),
           "motion_vectors": ("A2R10G10B10_UNORM", "R16G16_UNORM"),
           "right_tonemapped": ("R8G8B8A8_", "B8G8R8A8_"), "right_albedo": "R8G8B8A8_",
           "right_normal": ("R8G8B8A8_", "A2B10G10R10_UNORM"), "right_material": "R8G8B8A8_",
           "right_lit_hdr": ("B10G11R11_UFLOAT", "R16G16B16A16_SFLOAT"),
           "right_depth": ("D24_UNORM_S8_UINT", "D32_SFLOAT_S8_UINT", "D32_SFLOAT"),
           "right_dynamic_mask": "R8_UNORM"}
RGBA8_KEEP_ALPHA = ("normal", "material", "ui_layer", "right_normal", "right_material")
DEPTH_FORMAT_SPECS = {
    "D24_UNORM_S8_UINT": ("d24s8", 129),
    "D32_SFLOAT": ("d32f", 126),
    "D32_SFLOAT_S8_UINT": ("d32f", 130),
}
_DEPTH_FMT_RE = re.compile(
    r"^(D24_UNORM_S8_UINT|D32_SFLOAT_S8_UINT|D32_SFLOAT)"
    r"(?:\((\d+)\))?"
    r"(?: depth aspect)?"
    r"(?:, sample 0)?$"
)


def parse_depth_format(fmt):
    """Strictly parse a raw depth format label and cross-check name vs Vulkan numeric enum ID.

    Returns (kind, canonical_name, vk_format_id) where:
      - 'd24s8' = D24_UNORM_S8_UINT(129) (low 24-bit unorm depth; high byte may carry vendor stencil)
      - 'd32f'  = D32_SFLOAT(126) or D32_SFLOAT_S8_UINT(130) depth aspect (32-bit IEEE 754 float, no packed stencil)
    Fails closed on unknown format names, name/ID conflicts (e.g. D24_UNORM_S8_UINT(130)),
    malformed parentheses, or unrecognized suffixes.
    """
    text = str(fmt or "").strip()
    m = _DEPTH_FMT_RE.fullmatch(text)
    if not m:
        raise ValueError(
            f"不支持的深度格式: {fmt!r}（仅支持 D24_UNORM_S8_UINT(129) / D32_SFLOAT(126) / D32_SFLOAT_S8_UINT(130)）"
        )
    name, num_str = m.group(1), m.group(2)
    kind, expected_id = DEPTH_FORMAT_SPECS[name]
    if num_str is not None and int(num_str) != expected_id:
        raise ValueError(
            f"深度格式名称与 Vulkan 枚举号冲突: {fmt!r}（{name} 应为 {expected_id}，收到 {num_str}）"
        )
    return kind, name, expected_id


def depth_format_kind(fmt):
    """Classify supported 4-byte raw depth formats or fail closed on unknown/conflicting formats."""
    kind, _, _ = parse_depth_format(fmt)
    return kind


def decode_a2b10g10r10(raw, w, h, top_first=True):
    """A2B10G10R10_UNORM_PACK32 (e.g. UE5 GBufferA Normal) -> (h, w, 4) float32 in [0, 1]."""
    if len(raw) != w * h * 4:
        raise ValueError(f"normal: {len(raw)} 字节, {w}x{h} 应是 {w * h * 4}")
    words = np.frombuffer(raw, "<u4").reshape(h, w)
    if not top_first:
        words = words[::-1]
    r = (words & 0x3FF).astype(np.float32) / np.float32(1023)
    g = ((words >> 10) & 0x3FF).astype(np.float32) / np.float32(1023)
    b = ((words >> 20) & 0x3FF).astype(np.float32) / np.float32(1023)
    a = ((words >> 30) & 0x3).astype(np.float32) / np.float32(3)
    return np.stack([r, g, b, a], axis=-1).copy()


def ue5_mv_pixels(raw, w, h):
    """UE5 R16G16_UNORM SceneVelocity -> (h, w, 2) float32 屏幕坐标像素位移 (行从上往下, x 向右, y 向下):
    上一帧位置 = 当前位置 − mv。

    UE5 Mobile 速度 pass 仅向动态物体像素写入编码速度，静态背景保留哨兵值 (0, 0) -> (0.0, 0.0)。
    非零像素实测零点众数为 32768 (0.5 * 65535)，在连续战斗连拍变形检验 (540p, 8 组符号/方向与尺度网格) 中，
    dx = +(u - 32768) / 65535 * 2W, dy = -(v - 32768) / 65535 * 2H（前帧 warp）误差最小：
    全动态像素 MAE 22.28 -> 12.13 (-45.6%)，快像素 (>=2px) 25.28 -> 10.80 (-57.3%)。"""
    if len(raw) != w * h * 4:
        raise ValueError(f"motion_vectors: {len(raw)} 字节, {w}x{h} 应是 {w * h * 4}")
    words = np.frombuffer(raw, "<u2").reshape(h, w, 2)
    nz = (words[..., 0] > 0) | (words[..., 1] > 0)
    out = np.zeros((h, w, 2), dtype=np.float32)
    if nz.any():
        out[nz, 0] = ((words[nz, 0].astype(np.float64) - 32768.0) / 65535.0 * (2.0 * w)).astype(np.float32)
        out[nz, 1] = (-(words[nz, 1].astype(np.float64) - 32768.0) / 65535.0 * (2.0 * h)).astype(np.float32)
    return out


def decode(channel, item, data):
    """一个 raw 文件的字节 -> 数组 (见模块说明)。item 是 frame.json 里这个文件的条目 (size, format, row_order)。"""
    w, h = item["size"]
    fmt = item.get("format", "")
    if not fmt.startswith(FORMATS.get(channel, "\0")):
        raise ValueError(f"不认识的通道或格式: {channel} {fmt!r}")
    bpp = 1 if channel in ("dynamic_mask", "right_dynamic_mask") else (8 if fmt.startswith("R16G16B16A16_SFLOAT") else 4)
    if len(data) != w * h * bpp:
        raise ValueError(f"{channel}: {len(data)} 字节, {w}x{h} 应是 {w * h * bpp}")
    top_first = item.get("row_order") == "top_first"
    if channel in ("dynamic_mask", "right_dynamic_mask"):
        arr = np.frombuffer(data, np.uint8).reshape(h, w)
        return (arr if top_first else arr[::-1]).copy()
    if channel in ("depth", "right_depth"):
        kind = depth_format_kind(fmt)
        if kind == "d32f":
            arr = np.frombuffer(data, "<f4").reshape(h, w)
            if not np.all(np.isfinite(arr)):
                raise ValueError(f"{channel}: 含非有限 {fmt!r} 深度像素 (NaN/Inf)")
            return (arr if top_first else arr[::-1]).copy()
        if top_first:
            words = np.frombuffer(data, "<u4").reshape(h, w) & 0x00FFFFFF
            return (words.astype(np.float64) / float(0x00FFFFFF)).astype(np.float32)
        return decode_depth(data, w, h).astype(np.float32)
    if channel in ("lit_hdr", "right_lit_hdr"):
        lit = decode_rgba16f(data, w, h) if fmt.startswith("R16G16B16A16_SFLOAT") else decode_lit(data, w, h)
        return (lit if top_first else lit[::-1]).astype(np.float32).copy()
    if channel == "motion_vectors":
        if fmt.startswith("R16G16_UNORM"):
            if not top_first:
                raise ValueError("motion_vectors R16G16_UNORM 需要 row_order=top_first")
            return ue5_mv_pixels(data, w, h)
        if top_first:
            raise ValueError("motion_vectors 暂不支持 row_order=top_first（当前 A2R10G10B10 解码仅适用于 Unity 编码）")
        return mv_pixels(data, w, h).astype(np.float32)
    if channel in ("normal", "right_normal") and fmt.startswith("A2B10G10R10_UNORM"):
        return decode_a2b10g10r10(data, w, h, top_first=top_first)
    bgra = fmt.startswith("B8G8R8A8_")
    if channel in RGBA8_KEEP_ALPHA:
        arr = np.frombuffer(data, np.uint8).reshape(h, w, 4)
        if bgra:
            arr = arr[..., [2, 1, 0, 3]]
        return (arr if top_first else arr[::-1]).copy()
    if top_first:
        arr = np.frombuffer(data, np.uint8).reshape(h, w, 4)
        return (arr[..., [2, 1, 0]] if bgra else arr[..., :3]).copy()
    rgb = decode_rgba8(data, w, h)
    return rgb[..., ::-1].copy() if bgra else rgb


def compact(item):
    """frame.json 里的这个文件是 export_compact 转好的 PNG / EXR, 不是 raw。"""
    return PurePosixPath(item["file"]).suffix in (".png", ".exr")


def read_file(channel, item, path, sidecar_path=None):
    """frame.json 里的一个文件 -> 数组 (见模块说明)。raw 用 decode; 转好的 PNG / EXR 直接读, 得到的数组和 decode 读原 raw
    的逐位相同: PNG 是 RGB(A) 字节 (RGBA8_KEEP_ALPHA 在落盘为纯 RGB + 独立灰度 sidecar 时自动无损拼回 4 通道 RGBA);
    EXR 的深度是 Y, 光照是 R G B (half 换成 float32), 运动矢量是 R G (B、A 是 raw 里 decode 不读的分量)。"""
    suffix = PurePosixPath(item["file"]).suffix
    if suffix == ".png":
        with Image.open(path) as image:
            arr = np.asarray(image)
            if channel in ("dynamic_mask", "right_dynamic_mask") or item.get("raw_channel") or channel.endswith("_alpha"):
                return arr.copy()
            if channel in RGBA8_KEEP_ALPHA:
                if arr.ndim == 3 and arr.shape[2] == 4:
                    return arr.copy()
                if arr.ndim == 3 and arr.shape[2] == 3:
                    sc_ref = item.get("alpha_sidecar")
                    if sc_ref:
                        sc_p = Path(sidecar_path) if sidecar_path is not None else (
                            Path(path).parent / PurePosixPath(sc_ref).name
                        )
                        if not sc_p.is_file():
                            raise FileNotFoundError(
                                f"{path}: frame.json 声明了 alpha_sidecar={sc_ref!r}，但 sidecar 文件缺失: {sc_p}"
                            )
                        with Image.open(sc_p) as sc_im:
                            alpha = np.asarray(sc_im)
                        if alpha.ndim == 3:
                            alpha = alpha[..., 0]
                        if alpha.shape != arr.shape[:2] or alpha.dtype != np.uint8:
                            raise ValueError(f"{sc_p}: alpha sidecar 尺寸/类型 {alpha.shape}/{alpha.dtype} 与 {arr.shape[:2]} 不一致")
                        return np.dstack([arr, alpha]).copy()
                    const_a = int(item.get("alpha_omitted_constant", 255))
                    return np.dstack([arr, np.full(arr.shape[:2], const_a, np.uint8)]).copy()
                return arr.copy()
            return arr[..., :3].copy()
    if suffix != ".exr":
        return decode(channel, item, Path(path).read_bytes())
    if OpenEXR is None:
        raise ValueError("缺少 Python 包 OpenEXR, 读不了 .exr。先装: pip install OpenEXR "
                         "(国内可用镜像: pip install -i https://mirrors.aliyun.com/pypi/simple OpenEXR)")
    with OpenEXR.File(str(path), separate_channels=True) as f:
        pixels = {name: c.pixels for name, c in f.channels().items()}
    if channel in ("depth", "right_depth"):
        y = pixels["Y"].astype(np.float32)
        if not np.all(np.isfinite(y)):
            raise ValueError(f"{path}: depth EXR Y 通道含非有限像素 (NaN/Inf)")
        return y
    if channel in ("normal", "right_normal"):
        return np.dstack([pixels[c] for c in "RGBA"]).astype(np.float32)
    return np.dstack([pixels[c] for c in ("RGB" if channel in ("lit_hdr", "right_lit_hdr") else "RG")]).astype(np.float32)


def read_dynamic_mask(item, path):
    """读运动矢量文件里的动态物体标记 (B 通道 > 0.5, bool (H, W), 屏幕坐标从上往下)。
    精简 EXR 直接读 B 通道; raw A2R10G10B10_UNORM 读低 10 位 B 分量并上下翻转;
    raw R16G16_UNORM (top_first, UE5 SceneVelocity) 以非零 (R>0|G>0) 判为动态物体像素。"""
    suffix = PurePosixPath(item["file"]).suffix
    if suffix == ".exr":
        if OpenEXR is None:
            raise ValueError("缺少 Python 包 OpenEXR, 读不了 .exr。先装: pip install OpenEXR "
                             "(国内可用镜像: pip install -i https://mirrors.aliyun.com/pypi/simple OpenEXR)")
        with OpenEXR.File(str(path), separate_channels=True) as f:
            channels = f.channels()
            if "B" not in channels:
                raise ValueError(f"{path}: motion_vectors EXR 缺少 B 通道（动态物体标记）")
            return channels["B"].pixels > 0.5
    w, h = item["size"]
    fmt = item.get("format", "")
    top_first = item.get("row_order") == "top_first"
    data = Path(path).read_bytes()
    if len(data) != w * h * 4:
        raise ValueError(f"motion_vectors: {len(data)} 字节, {w}x{h} 应是 {w * h * 4}")
    if fmt.startswith("R16G16_UNORM"):
        if not top_first:
            raise ValueError("motion_vectors R16G16_UNORM 需要 row_order=top_first")
        words = np.frombuffer(data, "<u2").reshape(h, w, 2)
        return (words[..., 0] > 0) | (words[..., 1] > 0)
    if top_first:
        raise ValueError("motion_vectors 暂不支持 row_order=top_first（当前 A2R10G10B10 解码仅适用于 Unity 编码）")
    words = np.frombuffer(data, "<u4").reshape(h, w)[::-1]
    return (words & 1023) > 511


def _relative(file):
    rel = PurePosixPath(file)
    if rel.is_absolute() or not rel.parts or ".." in rel.parts:
        raise ValueError(f"frame.json 里的文件位置不对: {file!r}")
    return rel


def _listing(path):
    """-> (tar 或 None, 帧目录列表)。tar 里的帧目录是成员名前缀 ("" 是根), 否则是本地目录。"""
    path = Path(path)
    if path.is_dir():
        if (path / "frame.json").is_file():
            return None, [path]
        return None, sorted(p.parent for p in path.glob("*/frame.json"))
    if path.name == "frame.json":
        return None, [path.parent]
    if path.is_file() and tarfile.is_tarfile(path):
        tar = tarfile.open(path)
        names = [m.name for m in tar.getmembers() if m.isfile()]
        return tar, [n[: -len("frame.json")].rstrip("/") for n in names if n == "frame.json" or n.endswith("/frame.json")]
    raise ValueError(f"{path}: 不是帧目录、frame.json 或 tar")


def _walk(path, single=False):
    """逐帧产出 (meta, locate): locate(file) 是 frame.json 里那个文件在本地的路径, 只在这一帧产出期间有效
    (tar 里的帧解到临时目录, 一次只解一帧)。"""
    tar, folders = _listing(path)
    try:
        if not folders or (single and len(folders) != 1):
            raise ValueError(f"{path}: 有 {len(folders)} 帧" + ("; 多帧用 frames()" if folders else ", 没有 frame.json"))
        for folder in folders:
            if tar is None:
                meta = json.loads((folder / "frame.json").read_text(encoding="utf-8"))
                yield meta, lambda file, folder=folder: folder / _relative(file)
                continue
            prefix = f"{folder}/" if folder else ""
            meta = json.load(tar.extractfile(prefix + "frame.json"))
            with tempfile.TemporaryDirectory(prefix="read_frame-") as tmp:
                def locate(file, prefix=prefix, tmp=Path(tmp)):
                    rel = _relative(file)
                    target = tmp / rel
                    if not target.exists():
                        try:
                            member = tar.getmember(prefix + rel.as_posix())
                        except KeyError:
                            raise FileNotFoundError(f"tar 里没有 {prefix}{rel}") from None
                        target.parent.mkdir(parents=True, exist_ok=True)
                        with tar.extractfile(member) as src, open(target, "wb") as dst:
                            while chunk := src.read(1 << 20):
                                dst.write(chunk)
                    return target
                yield meta, locate
    finally:
        if tar is not None:
            tar.close()


def _items(meta):
    for tier, members in meta["tiers"].items():
        for channel, item in members.items():
            yield tier, channel, item


def verify(meta, locate):
    """逐个文件核对字节数和 sha256, 返回不一致的说明 (全对时是空列表)。"""
    problems = []
    for tier, channel, item in _items(meta):
        try:
            path = locate(item["file"])
            size = path.stat().st_size
        except OSError as e:
            problems.append(f"{tier}/{channel}: 缺文件 ({e})")
            continue
        if size != item["bytes"]:
            problems.append(f"{tier}/{channel}: {size} 字节, frame.json 写的是 {item['bytes']}")
        elif sha256_of(path) != item["sha256"]:
            problems.append(f"{tier}/{channel}: sha256 和 frame.json 不一致")
    return problems


def read_tiers(meta, locate, check=False, include_sidecars=False):
    if check:
        problems = verify(meta, locate)
        if problems:
            raise ValueError(f"{meta.get('name', '?')}: " + "; ".join(problems))
    out = {}
    for tier, members in meta["tiers"].items():
        tier_out = {}
        for channel, item in members.items():
            if not include_sidecars and item.get("raw_channel"):
                continue
            sc_ref = item.get("alpha_sidecar")
            sc_path = locate(sc_ref) if sc_ref else None
            tier_out[channel] = read_file(channel, item, locate(item["file"]), sidecar_path=sc_path)
        out[tier] = tier_out
    return out


def frames(path, check=False):
    """逐帧产出 (meta, tiers): meta 是 frame.json 的内容, tiers 和 load_frame 的一样。check=True 时先核对 sha256。"""
    for meta, locate in _walk(path):
        yield meta, read_tiers(meta, locate, check)


def load_frame(path, check=False):
    """一帧 -> {"<W>x<H>": {通道: ndarray}}, 档按高度从低到高。path 是帧目录、它的 frame.json 或「下载这一帧」的 tar;
    多帧的输入 (整版) 用 frames()。数组的类型、行序和含义见模块说明。check=True 时 sha256 对不上就抛 ValueError。"""
    for meta, locate in _walk(path, single=True):
        return read_tiers(meta, locate, check)


def native_report(meta, locate):
    """原生自检, 和平台质检同一个比值、同一条合格线 (beauty_batch.native_ratios 用的 native_ratio / native_shortfall):
    每个通道把最低档双三次放大到最高档的尺寸, 算最高档的拉普拉斯方差 (细节有多少) 除以放大图的拉普拉斯方差。
    真按本档分辨率画的通道比值大 (原神 1440 对 540 约 11–19); 高档其实是从更低的分辨率放大来的, 比值只有 1–3。
    合格线以物体本色 (albedo, 一定按档原生画) 为参照: 光照和成品的比值都要至少是它的 NATIVE_SHARE 倍。
    只覆盖物体本色、光照和成品三个通道; 没有物体本色的数据 (例如连拍) 没有参照, 判定是 None。
    这个比值查的是「高档是不是放大出来的」, 查不出「低档是高档缩小出来的」(缩小得到的低档放大回去照样缺细节)。"""
    sizes = sorted({tuple(item["size"]) for _, _, item in _items(meta)}, key=lambda wh: wh[0] * wh[1])
    report = {"from": "%dx%d" % sizes[0], "at": "%dx%d" % sizes[-1], "share": NATIVE_SHARE, "ratios": {}, "short": None}
    if len(sizes) < 2:
        return report
    lo, hi = sizes[0], sizes[-1]
    views = {}
    for _, channel, item in _items(meta):
        if tuple(item["size"]) in (lo, hi) and channel in NATIVE_VIEWS:
            views.setdefault(channel, {})[tuple(item["size"])] = _native_view(channel, item, locate(item["file"]))
    report["ratios"] = {channel: native_ratio(views[channel][hi], views[channel][lo])
                        for channel in NATIVE_VIEWS if {lo, hi} <= views.get(channel, {}).keys()}
    report["short"] = native_shortfall(report["ratios"])
    return report


def _native_view(channel, item, path):
    """平台质检比的图 (beauty_batch.NATIVE_VIEWS): raw 照它解码; 转好的文件从数组得到同样的图。"""
    fmt = item.get("format", "")
    if not compact(item) and not fmt.startswith(("R16G16B16A16_SFLOAT", "B8G8R8A8_")):
        return NATIVE_VIEWS[channel](Path(path).read_bytes(), *item["size"])
    array = read_file(channel, item, path)
    return tonemap_png(array[::-1].astype(np.float64)) if channel == "lit_hdr" else array


def _name(meta, fallback):
    return re.sub(r"[^A-Za-z0-9_.-]", "_", str(meta.get("name") or fallback))[:64]


def _describe(array):
    if array.dtype == np.uint8:
        return f"{str(array.dtype):8} {str(array.shape):17} {int(array.min())}–{int(array.max())}"
    return f"{str(array.dtype):8} {str(array.shape):17} {float(array.min()):.4g}–{float(array.max()):.4g}"


def main(argv=None):
    ap = argparse.ArgumentParser(description="把平台数据集页下载的帧读成数组或图片")
    ap.add_argument("path", help="帧目录、frame.json、「下载这一帧」或「下载全部」的 tar")
    ap.add_argument("--png", type=Path, metavar="目录", help="出可看的图 (和平台预览同一套变换)")
    ap.add_argument("--npy", type=Path, metavar="目录", help="存 load_frame 的数组")
    ap.add_argument("--check", action="store_true", help="核对每个文件的字节数和 sha256")
    ap.add_argument("--native", action="store_true", help="原生自检 (和平台质检同一口径)")
    a = ap.parse_args(argv)
    failed = 0
    for number, (meta, locate) in enumerate(_walk(a.path), 1):
        name = _name(meta, f"frame-{number:04d}")
        print(f"{name}: {len(meta['tiers'])} 档 {', '.join(meta['tiers'])}")
        if a.check:
            problems = verify(meta, locate)
            for line in problems:
                print(f"  不一致 {line}")
            if problems:
                failed += 1
                continue
            print(f"  sha256 核对通过: {sum(1 for _ in _items(meta))} 个文件")
        if a.npy or not (a.png or a.check or a.native):
            tiers = read_tiers(meta, locate)
            for tier, arrays in tiers.items():
                for channel, array in arrays.items():
                    if a.npy:
                        (a.npy / name).mkdir(parents=True, exist_ok=True)
                        np.save(a.npy / name / f"{tier}.{channel}.npy", array)
                    else:
                        print(f"  {tier:10} {channel:15} {_describe(array)}")
            del tiers
        if a.png:
            from release_images import display
            (a.png / name).mkdir(parents=True, exist_ok=True)
            def read(tier, channel):
                item = meta["tiers"][tier][channel]
                path = locate(item["file"])
                return read_file(channel, item, path) if compact(item) else path.read_bytes()
            images = display(meta["tiers"], read)
            for tier, channels in images.items():
                for channel, image in channels.items():
                    image.save(a.png / name / f"{tier}.{channel}.png")
        if a.native:
            r = native_report(meta, locate)
            ratios = "  ".join(f"{c} {v:g}" for c, v in r["ratios"].items()) or "无"
            print(f"  原生自检 ({r['at']} 对 {r['from']} 放大, 拉普拉斯方差比): {ratios}")
            if r["short"] is None:
                print("  无法判定: 合格线以物体本色 (albedo) 为参照, 这一帧没有它, 或者没有光照/成品, 或者只有一档")
            elif r["short"]:
                failed += 1
                line = r["share"] * r["ratios"]["albedo"]
                print(f"  不通过: {', '.join(r['short'])} 低于物体本色的 {r['share']:g} 倍 ({line:.2f})")
            else:
                print(f"  通过: 光照/成品都不低于物体本色的 {r['share']:g} 倍 ({r['share'] * r['ratios']['albedo']:.2f})")
    return 1 if failed else 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (ValueError, OSError) as e:
        sys.exit(f"read_frame: {e}")
