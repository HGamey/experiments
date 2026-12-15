"""《超分方案与高通 GSR 对比报告》图 1 总览（原生全帧+局部框，UID 遮住）、图 2 同一帧四种方法的局部 2 倍放大（最近邻）。

    python3 -I selfsr/gsr_report/make_quality.py <四张图目录> <输出目录>

四张图 = 盲评 ev-c77643309f48 的素材（pf-node research media ev-c77643309f48 A|B|C|D --revision 1 --output img_X.png）。
"""
import os
import sys
from PIL import Image, ImageDraw, ImageFont

M = sys.argv[1]          # 盲评用的四张图: img_A 原生, img_B 自研超分, img_C 双线性, img_D SGSR1
OUT = sys.argv[2]
os.makedirs(OUT, exist_ok=True)
FONT = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
f = lambda s: ImageFont.truetype(FONT, s, index=2)
INK, MUTED, BG = (11, 11, 11), (82, 81, 78), (252, 252, 251)

COLS = [("A", "原生（目标）"), ("C", "双线性"), ("D", "SGSR1 移植（GSR）"), ("B", "自研超分")]
ROWS = [("① 任务文字", (90, 205, 390, 375)), ("② 名字与头像", (1700, 170, 2000, 340)),
        ("③ 人物", (930, 410, 1230, 580)), ("④ 场景（木构）", (1390, 200, 1690, 370))]
UID = (1840, 936, 2030, 969)   # 右下角 UID 文字 (2141x969 坐标)
imgs = {k: Image.open(f"{M}/img_{k}.png").convert("RGB") for k, _ in COLS}

# 图 1: 原生全帧 + 编号框
gt = imgs["A"]
s = 1600 / gt.width
ov = gt.resize((1600, round(gt.height * s)), Image.LANCZOS)
d = ImageDraw.Draw(ov)
d.rectangle([round(v * s) for v in UID], fill=(60, 60, 60))   # 玩家 UID 不进报告
for i, (_, (x0, y0, x1, y1)) in enumerate(ROWS):
    b = [round(v * s) for v in (x0, y0, x1, y1)]
    d.rectangle(b, outline=(255, 255, 255), width=5)
    d.rectangle(b, outline=(235, 104, 52), width=3)
    tx, ty = b[0] + 6, b[1] + 4
    d.rectangle((tx - 2, ty, tx + 34, ty + 36), fill=(235, 104, 52))
    d.text((tx + 7, ty - 2), str(i + 1), font=f(30), fill=(255, 255, 255))
ov.save(f"{OUT}/fig1_frame.png")

# 图 2: 行 = 区域, 列 = 方法
Z, GAP, LEFT, TOP = 2, 8, 210, 64
cw, ch = 300 * Z, 170 * Z
W = LEFT + len(COLS) * cw + (len(COLS) - 1) * GAP + 16
H = TOP + len(ROWS) * ch + (len(ROWS) - 1) * GAP + 16
sheet = Image.new("RGB", (W, H), BG)
d = ImageDraw.Draw(sheet)
for j, (_, name) in enumerate(COLS):
    x = LEFT + j * (cw + GAP)
    d.text((x + cw // 2, TOP - 14), name, font=f(32), fill=INK, anchor="ms")
for i, (name, box) in enumerate(ROWS):
    y = TOP + i * (ch + GAP)
    d.text((LEFT - 18, y + ch // 2), name, font=f(26), fill=MUTED, anchor="rm")
    for j, (k, _) in enumerate(COLS):
        c = imgs[k].crop(box)
        sheet.paste(c.resize((c.width * Z, c.height * Z), Image.NEAREST), (LEFT + j * (cw + GAP), y))
sheet.save(f"{OUT}/fig2_crops.png")
print(sheet.size, ov.size)
