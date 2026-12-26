"""Stdlib-only Vulkan raw depth format parser shared by capture and dataset tools."""
import re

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
