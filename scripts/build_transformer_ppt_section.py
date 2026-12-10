"""Insert a code-focused TFGFormer section before the untouched result slides."""
from __future__ import annotations

import os
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_AUTO_SHAPE_TYPE, MSO_CONNECTOR
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.util import Inches, Pt

ROOT = Path(__file__).resolve().parents[1]
SOURCE = Path(os.environ.get("TFGFORMER_PPT_SOURCE", ROOT / "Transformer汇报.pptx"))
OUTPUT = Path(
    os.environ.get(
        "TFGFORMER_PPT_OUTPUT",
        SOURCE.with_name("Transformer汇报_补充代码复现.pptx"),
    )
)

BLUE = RGBColor(0x04, 0x48, 0x75)
MID = RGBColor(0x8F, 0xB2, 0xC9)
LIGHT = RGBColor(0xE9, 0xF2, 0xF8)
PALE = RGBColor(0xF5, 0xF8, 0xFB)
GRID = RGBColor(0xD6, 0xE0, 0xE6)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
DARK = RGBColor(0x12, 0x24, 0x34)
TEXT = RGBColor(0x23, 0x34, 0x43)
MUTED = RGBColor(0x58, 0x6B, 0x78)
ORANGE = RGBColor(0xE5, 0x86, 0x35)
GREEN = RGBColor(0x2F, 0x8F, 0x83)
RED = RGBColor(0xC8, 0x4C, 0x4C)
CODE_BG = RGBColor(0x10, 0x25, 0x37)


def rect(slide, x, y, w, h, fill=WHITE, line=None, radius=False):
    kind = MSO_AUTO_SHAPE_TYPE.ROUNDED_RECTANGLE if radius else MSO_AUTO_SHAPE_TYPE.RECTANGLE
    shape = slide.shapes.add_shape(kind, Inches(x), Inches(y), Inches(w), Inches(h))
    shape.fill.solid(); shape.fill.fore_color.rgb = fill
    shape.line.color.rgb = line if line else fill
    if radius:
        try: shape.adjustments[0] = 0.08
        except Exception: pass
    return shape


def text(slide, value, x, y, w, h, size=16, color=TEXT, bold=False,
         font="Microsoft YaHei", align=PP_ALIGN.LEFT, valign=MSO_ANCHOR.TOP,
         margin=0.03, name=None):
    shape = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    if name: shape.name = name
    tf = shape.text_frame; tf.clear(); tf.word_wrap = True
    tf.margin_left = tf.margin_right = Inches(margin)
    tf.margin_top = tf.margin_bottom = Inches(margin)
    tf.vertical_anchor = valign
    p = tf.paragraphs[0]; p.alignment = align; p.space_after = Pt(0); p.space_before = Pt(0)
    run = p.add_run(); run.text = value
    run.font.name = font; run.font.size = Pt(size); run.font.bold = bold; run.font.color.rgb = color
    return shape


def rich_lines(slide, lines, x, y, w, h, size=14, leading=1.12, fill=None, line=None,
               margin=0.16, code=False):
    if fill is not None:
        box = rect(slide, x, y, w, h, fill, line or fill, radius=True)
    else:
        box = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = box.text_frame; tf.clear(); tf.word_wrap = True
    tf.margin_left = tf.margin_right = Inches(margin)
    tf.margin_top = tf.margin_bottom = Inches(margin)
    for idx, item in enumerate(lines):
        if isinstance(item, str):
            value, color, bold = item, TEXT, False
        else:
            value, color, bold = item
        p = tf.paragraphs[0] if idx == 0 else tf.add_paragraph()
        p.space_after = Pt(size * (leading - 1)); p.space_before = Pt(0)
        run = p.add_run(); run.text = value
        run.font.name = "Consolas" if code else "Microsoft YaHei"
        run.font.size = Pt(size); run.font.bold = bold; run.font.color.rgb = color
    return box


def header(slide, title, subtitle):
    rect(slide, 0, 0.28, 0.67, 0.26, BLUE)
    rect(slide, 3.48, 0.28, 9.85, 0.26, BLUE)
    text(slide, "04", 0.60, 0.04, 0.72, 0.58, 30, BLUE, True)
    text(slide, "代码复现与结果", 1.33, 0.16, 2.3, 0.38, 15.5, BLUE)
    rect(slide, 0.60, 0.82, 12.13, 0.60, BLUE)
    text(slide, title, 0.83, 0.91, 11.72, 0.40, 20, WHITE, True, valign=MSO_ANCHOR.MIDDLE)
    rect(slide, 0, 7.24, 11.42, 0.26, BLUE)
    rect(slide, 12.65, 7.24, 0.68, 0.26, BLUE)
    text(slide, "LOGO", 11.42, 7.13, 1.2, 0.36, 15, BLUE, valign=MSO_ANCHOR.MIDDLE)
    if subtitle:
        text(slide, subtitle, 0.65, 1.48, 12.0, 0.28, 10.5, MUTED)


def card(slide, title_value, body, x, y, w, h, accent=BLUE, title_size=15, body_size=12.5):
    rect(slide, x, y, w, h, PALE, GRID, radius=True)
    rect(slide, x, y, 0.055, h, accent)
    text(slide, title_value, x+0.20, y+0.14, w-0.35, 0.34, title_size, accent, True)
    if isinstance(body, str):
        text(slide, body, x+0.20, y+0.56, w-0.40, h-0.68, body_size, TEXT)
    else:
        rich_lines(slide, body, x+0.15, y+0.52, w-0.30, h-0.60, body_size, 1.12)


def codebox(slide, code, x, y, w, h, caption, highlights=()):
    rect(slide, x, y, w, h, CODE_BG, CODE_BG, radius=True)
    text(slide, caption, x+0.16, y+0.10, w-0.32, 0.25, 9.5, MID, True, font="Consolas")
    lines = code.splitlines()
    tf_shape = slide.shapes.add_textbox(Inches(x+0.16), Inches(y+0.42), Inches(w-0.28), Inches(h-0.50))
    tf = tf_shape.text_frame; tf.clear(); tf.word_wrap = False
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    font_size = 10.2 if len(lines) <= 11 else 9.2
    for i, line_value in enumerate(lines):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.space_after = Pt(0); p.space_before = Pt(0)
        run = p.add_run(); run.text = line_value
        run.font.name = "Consolas"; run.font.size = Pt(font_size)
        run.font.color.rgb = ORANGE if i+1 in highlights else WHITE
        run.font.bold = i+1 in highlights
    return tf_shape


def pill(slide, value, x, y, w, color=BLUE, fill=LIGHT, size=11.5):
    rect(slide, x, y, w, 0.36, fill, fill, radius=True)
    text(slide, value, x+0.06, y+0.03, w-0.12, 0.28, size, color, True,
         align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE)


def arrow(slide, x1, y1, x2, y2, color=BLUE, width=2.0):
    line = slide.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, Inches(x1), Inches(y1), Inches(x2), Inches(y2))
    line.line.color.rgb = color; line.line.width = Pt(width)
    try: line.line.end_arrowhead = True
    except Exception: pass
    return line


def node(slide, label, shape_value, x, y, w, accent=BLUE):
    rect(slide, x, y, w, 0.86, WHITE, GRID, radius=True)
    rect(slide, x, y, w, 0.08, accent)
    text(slide, label, x+0.08, y+0.16, w-0.16, 0.26, 12.5, accent, True, align=PP_ALIGN.CENTER)
    text(slide, shape_value, x+0.08, y+0.48, w-0.16, 0.22, 10.5, MUTED, font="Consolas", align=PP_ALIGN.CENTER)


def add_slide_31(prs):
    s = prs.slides.add_slide(prs.slide_layouts[6]); header(s, "复现论文介绍：从残缺响应到完整动力响应", "论文：Time-frequency gated transformer for structural dynamic response reconstruction")
    card(s, "问题", "传感器故障或传输中断使部分测点整段缺失；模型必须利用其余测点恢复缺失响应。", 0.62, 1.88, 3.0, 1.45, ORANGE)
    card(s, "Hardanger 输入", "16 个竖向加速度通道 × 1024 点；10 Hz 采样，每个窗口 102.4 s。", 0.62, 3.53, 3.0, 1.45, BLUE)
    card(s, "复现边界", "只复现 Hardanger Bridge；不把本次结果外推到 Canton Tower。", 0.62, 5.18, 3.0, 1.25, GREEN)
    labels = [("残缺输入 X", "[B,1,16,1024]", ORANGE), ("浅层卷积", "1 → 32", BLUE),
              ("TFGTBlock ×6", "时域 + 频域", BLUE), ("输出卷积", "32 → 1", BLUE),
              ("掩码替换", "只写缺失位", GREEN)]
    x = 4.03
    for i,(a,b,c) in enumerate(labels):
        node(s,a,b,x,2.36,1.48,c)
        if i < len(labels)-1: arrow(s,x+1.48,2.79,x+1.68,2.79,MID,2)
        x += 1.72
    text(s, "论文真正约束的是三个层面", 4.03, 3.62, 7.9, 0.32, 15, BLUE, True)
    card(s, "① 时域", "波形逐点接近，峰值与局部连续性不能被抹平。", 4.03, 4.10, 2.55, 1.45, BLUE)
    card(s, "② 频域", "模态频率和复数频谱同时保持，避免“形似但动力学失真”。", 6.76, 4.10, 2.55, 1.45, ORANGE)
    card(s, "③ 观测一致性", "已有实测值原样保留，只重建输入中等于 0 的位置。", 9.49, 4.10, 2.55, 1.45, GREEN)
    pill(s, "本节主线：论文原理 → 对应代码 → 张量维度 → 设计理由", 4.03, 5.96, 8.01, BLUE, LIGHT, 13)
    return s


def add_slide_32(prs):
    s=prs.slides.add_slide(prs.slide_layouts[6]); header(s,"论文原理 ↔ 对应代码：先看真实调用链","代码以 HardangerBridge/Network 为准；类“存在”不等于前向过程“调用”")
    chain=[("TFGFormer","TFGFormer.py:249"),("TFGTBlock ×6","TFGFormer.py:232"),("Dilateformer / MSDF","DilateFormer.py:291"),("Dilatestage ×1","DilateFormer.py:211"),("DilateBlock ×2","DilateFormer.py:75"),("MultiDilateLocal","DilateFormer.py:43"),("DilateAttention","DilateFormer.py:23")]
    y=1.92
    for i,(a,b) in enumerate(chain):
        accent=ORANGE if i in (1,5,6) else BLUE
        rect(s,0.72,y,4.12,0.55,WHITE,GRID,radius=True);rect(s,0.72,y,0.07,0.55,accent)
        text(s,a,0.92,y+0.09,2.08,0.28,12.8,accent,True)
        text(s,b,3.00,y+0.10,1.66,0.25,9.5,MUTED,font="Consolas",align=PP_ALIGN.RIGHT)
        if i<len(chain)-1: arrow(s,2.78,y+0.55,2.78,y+0.68,MID,1.6)
        y+=0.68
    card(s,"完整前向",[("1. shallow_feature：1→32",BLUE,True),("2. 循环 6 个 TFGTBlock，并做外层残差",TEXT,False),("3. out_layer：32→1",TEXT,False),("4. mask[x==0]：只替换缺失位置",GREEN,True)],5.22,1.91,3.45,2.14,BLUE,13.5,11.5)
    card(s,"Transformer 主干",[("PatchEmbed：2×4 不重叠分块",BLUE,True),("2 个 DilateBlock",TEXT,False),("每块：CPE + PreNorm + Attention + MLP",TEXT,False),("PatchUnEmbed：恢复 16×1024",TEXT,False)],8.88,1.91,3.73,2.14,ORANGE,13.5,11.5)
    card(s,"代码阅读结论",[("• GlobalAttention 类被定义，但未进入当前 MSDF 前向。",RED,True),("• DenseBlock 位于 HybridGate/CAB 内部，不是 Dilateformer 内的一层。",TEXT,False),("• H=传感器轴，W=时间轴；这是二维传感器—时间特征图。",TEXT,False)],5.22,4.30,7.39,2.05,GREEN,13.5,12)
    return s


def add_slide_33(prs):
    s=prs.slides.add_slide(prs.slide_layouts[6]);header(s,"为什么不直接使用标准 Transformer？","改进点不是取消 Q/K/V，而是给注意力加入多尺度局部稀疏采样")
    card(s,"标准全局 Self-Attention",[("每个 Query 与全部 N 个 Key 比较",BLUE,True),("注意力分数：O(N²)",TEXT,False),("长距离依赖强，但没有显式局部连续性偏置",TEXT,False),("尖峰、冲击等局部瞬态容易被过度平滑",TEXT,False)],0.68,1.92,3.68,3.22,BLUE,15,12.5)
    card(s,"多尺度膨胀局部注意力",[("每个 Query 只比较 3×3 的 9 个采样点",ORANGE,True),("dilation = 1 / 2 / 3",TEXT,False),("有效感受野：3×3 / 5×5 / 7×7",TEXT,False),("采样点仍是 9 个：注意力分数 O(9N)",TEXT,False)],4.62,1.92,3.68,3.22,ORANGE,15,12.5)
    card(s,"Hardanger 的实际规模",[("Patch 后 H×W = 8×256 = 2048",BLUE,True),("全局：N² = 4,194,304 / head",TEXT,False),("局部：9N = 18,432 / head",TEXT,False),("单头注意力分数约减少 228×",GREEN,True)],8.56,1.92,4.08,3.22,GREEN,15,12.5)
    rect(s,0.68,5.44,11.96,0.92,LIGHT,LIGHT,radius=True)
    text(s,"核心不变",0.92,5.66,1.05,0.30,13,BLUE,True)
    text(s,"Softmax(QKᵀ / √dₖ)V",2.00,5.57,2.65,0.42,19,BLUE,True,font="Cambria Math",align=PP_ALIGN.CENTER)
    text(s,"核心改变",4.84,5.66,1.05,0.30,13,ORANGE,True)
    text(s,"K、V 不再取全局，而是由 nn.Unfold 取膨胀邻域",5.90,5.63,6.30,0.34,14,ORANGE,True)
    return s


def add_slide_34(prs):
    s=prs.slides.add_slide(prs.slide_layouts[6]);header(s,"MSDF 的第一步：Patch 如何改变张量？","H=16 是测点轴，W=1024 是时间轴；每个 patch 覆盖 2 个测点 × 4 个时刻")
    codebox(s,"308 self.patch_embed = PatchEmbed(H, W, Ph, Pw,\n309     in_chans=32, embed_dim=96, ...)\n348 x = self.patch_embed(x)\n349 for stage in self.stages:\n350     x = stage(x)\n351 x = x.flatten(2).transpose(1, 2)\n352 x = self.norm(x)\n353 x = self.PatchUnEmbed(x)",0.68,1.86,5.25,4.68,"DilateFormer.py · 308–353",(3,4,5,8))
    stages=[("输入特征","[B,32,16,1024]",BLUE),("PatchEmbed","Conv 2×4 / stride 2×4",ORANGE),("Transformer","[B,96,8,256]",BLUE),("Flatten + LN","[B,2048,96]",BLUE),("PatchUnEmbed","[B,32,16,1024]",GREEN)]
    y=1.92
    for i,(a,b,c) in enumerate(stages):
        node(s,a,b,6.35,y,5.86,c)
        if i<len(stages)-1: arrow(s,9.28,y+0.86,9.28,y+1.02,MID,2)
        y+=1.04
    pill(s,"N = 8×256 = 2048 个 patch 位置",6.62,6.10,2.62,BLUE,LIGHT,11.5)
    pill(s,"通道 32 → 96 → 32",9.45,6.10,2.48,GREEN,LIGHT,11.5)
    return s


def add_slide_35(prs):
    s=prs.slides.add_slide(prs.slide_layouts[6]);header(s,"DilateAttention：Q、K、V 如何逐行计算？","以下形状取论文实际配置的单一 dilation 分支：H=8，W=256，d=head_dim=32，N=2048，K=9")
    code="""30 self.unfold = nn.Unfold(kernel_size, dilation,
   dilation*(kernel_size-1)//2, 1)
34 q = q.reshape(...).permute(...)       # B,h,N,1,dₖ
35 k = self.unfold(k).reshape(...).permute(...)
36 attn = (q @ k) * self.scale
37 attn = attn.softmax(dim=-1)
39 v = self.unfold(v).reshape(...).permute(...)
40 x = (attn @ v).transpose(1,2).reshape(B,H,W,d)"""
    codebox(s,code,0.62,1.83,6.08,4.93,"DilateFormer.py · 30–40",(1,3,4,5,6,7,8))
    shapes=[("Q","[B,1,2048,1,32]",BLUE),("K","[B,1,2048,32,9]",ORANGE),("Q @ K","[B,1,2048,1,9]",RED),("Softmax × V","[B,1,2048,1,32]",GREEN),("输出","[B,8,256,32]",BLUE)]
    y=1.92
    for i,(a,b,c) in enumerate(shapes):
        node(s,a,b,7.03,y,5.42,c)
        if i<len(shapes)-1: arrow(s,9.73,y+0.86,9.73,y+1.00,MID,1.8)
        y+=1.01
    text(s,"一句话：每个位置的 Query 对 9 个膨胀邻居分配权重，再汇总对应 Value。",7.13,6.12,5.13,0.48,12.5,ORANGE,True)
    return s


def draw_grid(slide,x,y,d,label):
    cell=0.19; n=7; selected=set()
    center=3
    for dy in (-d,0,d):
        for dx in (-d,0,d): selected.add((center+dx,center+dy))
    for row in range(n):
        for col in range(n):
            fill=ORANGE if (col,row) in selected else WHITE
            if (col,row)==(center,center): fill=BLUE
            rect(slide,x+col*cell,y+row*cell,cell-0.012,cell-0.012,fill,GRID)
    text(slide,label,x-0.05,y+1.42,1.45,0.28,11.5,BLUE,True,align=PP_ALIGN.CENTER)


def add_slide_36(prs):
    s=prs.slides.add_slide(prs.slide_layouts[6]);header(s,"nn.Unfold：改变采样范围，不增加采样数量","kernel_size=3；蓝色为 Query 中心，橙色为 K/V 邻居")
    draw_grid(s,0.95,2.04,1,"d=1 · 感受野 3×3")
    draw_grid(s,3.10,2.04,2,"d=2 · 感受野 5×5")
    draw_grid(s,5.25,2.04,3,"d=3 · 感受野 7×7")
    card(s,"代码",[("nn.Unfold(",BLUE,False),("  kernel_size=3,",TEXT,False),("  dilation=d,",ORANGE,True),("  padding=d*(3-1)//2,",TEXT,False),("  stride=1)",TEXT,False)],7.23,1.89,5.17,2.35,BLUE,14,11.5)
    rect(s,0.72,4.58,11.68,1.56,PALE,GRID,radius=True)
    text(s,"有效感受野",0.96,4.82,1.28,0.28,13,BLUE,True)
    text(s,"K_eff = 1 + (K−1)d",2.12,4.73,2.55,0.42,18,BLUE,True,font="Cambria Math")
    text(s,"d 增大 → 看得更远",4.82,4.82,1.72,0.28,13,ORANGE,True)
    text(s,"但每个位置仍只抽取 3×3=9 个 K/V",6.38,4.80,3.25,0.32,13,ORANGE,True)
    text(s,"这就是“扩大感受野而不让注意力矩阵变成 N²”的关键。",0.96,5.40,10.92,0.40,14,GREEN,True)
    pill(s,"多尺度 ≠ 多头本身；本代码让不同头组承担不同 dilation",2.90,6.32,7.52,BLUE,LIGHT,12)
    return s


def add_slide_37(prs):
    s=prs.slides.add_slide(prs.slide_layouts[6]);header(s,"MultiDilatelocalAttention：三种尺度怎样组合？","论文配置 embed_dim=96、num_heads=3、dilation=[1,2,3]：恰好每个尺度分配 1 个头")
    code="""56 self.qkv = nn.Conv2d(dim, dim * 3, 1)
57 self.dilate_attention = nn.ModuleList([
58   DilateAttention(head_dim, ..., dilation[i])
59   for i in range(self.num_dilation)])
66 qkv = self.qkv(x).reshape(B,3,3,C//3,H,W)
68 for i in range(self.num_dilation):
69   x[i] = self.dilate_attention[i](qkv[i][0],
       qkv[i][1], qkv[i][2])
70 x = x.permute(...).reshape(B,H,W,C)"""
    codebox(s,code,0.62,1.84,5.78,4.91,"DilateFormer.py · 56–70",(1,3,5,6,7,9))
    node(s,"输入（BHWC）","[B,8,256,96]",6.78,1.92,2.05,BLUE)
    node(s,"1×1 Conv 生成 QKV","[B,288,8,256]",9.26,1.92,2.77,ORANGE)
    arrow(s,8.83,2.35,9.26,2.35,MID,2)
    branches=[("d=1","[B,32,8,256]",BLUE),("d=2","[B,32,8,256]",ORANGE),("d=3","[B,32,8,256]",GREEN)]
    x=6.78
    for a,b,c in branches:
        node(s,a,b,x,3.16,1.74,c);x+=1.97
    text(s,"通道按尺度拆为 96/3=32；每个分支独立执行 DilateAttention",6.86,4.19,5.35,0.42,11.5,MUTED,align=PP_ALIGN.CENTER)
    node(s,"Concat + Linear 投影","[B,8,256,96]",7.86,4.80,3.46,GREEN)
    arrow(s,9.59,4.36,9.59,4.80,MID,2)
    rect(s,6.78,5.90,5.25,0.78,PALE,GRID,radius=True);rect(s,6.78,5.90,0.055,0.78,RED)
    text(s,"不要混淆",6.98,6.02,0.94,0.28,11.8,RED,True)
    text(s,"Multi-head 拆特征子空间；Multi-scale 改 K/V 采样间距。\n本实现让不同头组负责不同 dilation。",7.96,5.98,3.84,0.52,10.2,TEXT)
    return s


def add_slide_38(prs):
    s=prs.slides.add_slide(prs.slide_layouts[6]);header(s,"DilateBlock：注意力之外，标准 Transformer 骨架仍在","Pre-Norm + 残差 Attention + 残差 MLP；输入输出均保持 [B,96,8,256]")
    code="""87 if self.cpe_per_block:
88   self.pos_embed = nn.Conv2d(dim, dim, 3,
       padding=1, groups=dim)
89 self.norm1 = norm_layer(dim)
90 self.attn = MultiDilatelocalAttention(...)
93 self.norm2 = norm_layer(dim)
94 mlp_hidden_dim = int(dim * mlp_ratio)
95 self.mlp = Mlp(dim, mlp_hidden_dim, ...)
100 x = x.permute(0,2,3,1)
101 x = x + drop_path(attn(norm1(x)))
102 x = x + drop_path(mlp(norm2(x)))"""
    codebox(s,code,0.62,1.84,5.73,4.92,"DilateFormer.py · 87–102",(1,4,5,8,9,10,11))
    nodes=[("CPE 深度卷积","补充局部位置信息",GREEN),("PreNorm → MSDA → 残差","不同位置之间交互",ORANGE),("PreNorm → MLP → 残差","96→384→96 通道变换",GREEN),("输出","[B,96,8,256] 形状不变",BLUE)]
    y=1.90
    for i,(a,b,c) in enumerate(nodes):
        node(s,a,b,6.72,y,5.35,c)
        if i<len(nodes)-1: arrow(s,9.39,y+0.86,9.39,y+0.99,MID,1.6)
        y+=1.20
    text(s,"Attention 负责“不同位置互相看”；MLP 负责“每个位置的特征通道怎么变”。",6.88,6.24,5.03,0.41,12,ORANGE,True,align=PP_ALIGN.CENTER)
    return s


def add_slide_39(prs):
    s=prs.slides.add_slide(prs.slide_layouts[6]);header(s,"GlobalAttention vs DilateAttention：类名不等于调用关系","这是阅读发布代码时最容易讲错的一点")
    card(s,"GlobalAttention · 106–128",[("QKV：nn.Linear(dim, 3dim)",BLUE,True),("序列长度 N=H×W",TEXT,False),("注意力矩阵 [B,h,N,N]",TEXT,False),("复杂度 O(N²)",RED,True)],0.68,1.91,3.48,2.54,BLUE,14,12)
    card(s,"DilateAttention · 23–41",[("QKV：上层 1×1 Conv 生成",ORANGE,True),("K/V：nn.Unfold 取 9 个邻居",TEXT,False),("注意力矩阵 [B,h,N,1,9]",TEXT,False),("复杂度 O(9N)",GREEN,True)],4.42,1.91,3.48,2.54,ORANGE,14,12)
    card(s,"当前 TFGFormer 的事实",[("Dilatestage.__init__",BLUE,True),("→ ModuleList([DilateBlock(...)])",ORANGE,True),("没有实例化 GlobalBlock",RED,True),("因此 GlobalAttention 不参与 MSDF 前向",RED,True)],8.16,1.91,4.47,2.54,RED,14,12)
    code="""211 class Dilatestage(nn.Module):
222   self.blocks = nn.ModuleList([
223     DilateBlock(dim=dim, num_heads=num_heads,
224       kernel_size=kernel_size, dilation=dilation, ...)
229     for i in range(depth)])
230 def forward(self, x):
231   for blk in self.blocks:
232     x = blk(x)"""
    codebox(s,code,0.68,4.72,7.11,1.72,"DilateFormer.py · 211–232",(2,3,7,8))
    rect(s,8.16,4.72,4.47,1.72,LIGHT,LIGHT,radius=True)
    text(s,"汇报时这样说",8.42,4.95,1.3,0.30,13,BLUE,True)
    text(s,"论文的 Global / Local Stage 是架构层概念；不能直接等同于代码里的 GlobalAttention / DilateAttention 类。",8.42,5.37,3.82,0.80,12.5,TEXT,True)
    return s


def add_slide_40(prs):
    s=prs.slides.add_slide(prs.slide_layouts[6]);header(s,"TFGTBlock：Transformer 怎样接入时频网络？","每个分支都保持 [B,32,16,1024]，因此可以逐元素相加；整网堆叠 6 个 TFGTBlock")
    code="""236 skip_scale1 = nn.Parameter(zeros(1,32,1,1))
237 skip_scale2 = nn.Parameter(zeros(1,32,1,1))
238 self.MSDF = Dilateformer(H=16,W=1024,
    Ph=2,Pw=4,in_chans=32,embed_dim=96,
    depths=[2],num_heads=[3],dilation=[1,2,3])
241 self.GM = HybridGate()
242 self.FM = frequency_selection()
245 x1 = FM(input) + MSDF(input) + α·input
246 x2 = FM(x1) + GM(x1) + β·x1"""
    codebox(s,code,0.62,1.84,5.80,4.90,"TFGFormer.py · 236–246",(1,2,3,6,7,8,9))
    node(s,"input","[B,32,16,1024]",6.84,1.93,2.13,BLUE)
    card(s,"FM", "频域选择",6.68,3.08,1.64,0.92,ORANGE,12,10.5)
    card(s,"MSDF", "Dilated Transformer",8.50,3.08,2.18,0.92,BLUE,12,10.5)
    card(s,"α·input", "可学习残差",10.86,3.08,1.64,0.92,GREEN,12,10.5)
    arrow(s,7.90,2.79,7.50,3.08,MID);arrow(s,7.90,2.79,9.59,3.08,MID);arrow(s,7.90,2.79,11.68,3.08,MID)
    node(s,"x1 = 三路相加","[B,32,16,1024]",8.08,4.25,3.04,BLUE)
    arrow(s,7.50,4.00,9.60,4.25,MID);arrow(s,9.59,4.00,9.60,4.25,MID);arrow(s,11.68,4.00,9.60,4.25,MID)
    card(s,"FM(x1)","再做频域选择",6.68,5.34,1.88,0.86,ORANGE,11.5,10)
    card(s,"GM(x1)","Dense + Gate",8.76,5.34,1.88,0.86,BLUE,11.5,10)
    card(s,"β·x1", "可学习残差",10.84,5.34,1.66,0.86,GREEN,11.5,10)
    text(s,"α、β 初始化为 0：让新分支的贡献由训练逐步学出来。",6.83,6.40,5.48,0.30,11.5,MUTED,True,align=PP_ALIGN.CENTER)
    return s


def add_slide_41(prs):
    s=prs.slides.add_slide(prs.slide_layouts[6]);header(s,"其他模块只抓作用：频域、Dense 与 Gate","Transformer 是主角；下面三个模块解释“为什么波形与频谱能同时保真”即可")
    card(s,"Frequency Module · 179–230",[("rfft2：时空特征 → 复数谱",ORANGE,True),("复数权重：32×32 两层映射",TEXT,False),("GELU 同时处理实部/虚部",TEXT,False),("irfft2：回到 [B,32,16,1024]",GREEN,True)],0.68,1.91,3.76,3.70,ORANGE,14,12)
    card(s,"Dense / CAB · 16–69",[("DenseBlock：每层输出与历史特征 concat",BLUE,True),("通道：32→40→48→56→64",TEXT,False),("1×1 Conv 再压回 32",TEXT,False),("ChannelAttention 给通道加权",GREEN,True)],4.78,1.91,3.76,3.70,BLUE,14,12)
    card(s,"HybridGate · 89–107",[("1×1 Conv：32→64，再拆成 32+32",BLUE,True),("x1：Dense + ChannelAttention",TEXT,False),("x2：按最后一维做 32→64→32 MLP",TEXT,False),("out = x1 × x2：逐元素门控",ORANGE,True)],8.88,1.91,3.76,3.70,GREEN,14,12)
    rect(s,0.68,5.91,11.96,0.56,LIGHT,LIGHT,radius=True)
    text(s,"分工：MSDF 建模多尺度位置依赖 ｜ Dense 保局部细节 ｜ FM 保频谱 ｜ Gate 自适应调制",0.90,6.04,11.50,0.27,13,BLUE,True,align=PP_ALIGN.CENTER)
    return s


def add_slide_42(prs):
    s=prs.slides.add_slide(prs.slide_layouts[6]);header(s,"完整前向：为什么只改变缺失位置？","发布代码用数值 0 充当缺失掩码，因此数据预处理必须保证“0 = 缺失”的语义")
    code="""253 shallow_feature = Conv2d(1,32,3) + BN + LReLU
256 for _ in range(num_layers):   # num_layers = 6
257   self.layers.append(TFGTBlock())
259 out_layer = BN + LReLU + Conv2d(32,1,3)
262 x1 = self.shallow_feature(x)
263 for layer in self.layers:
264   skip = x1
265   x1 = layer(x1) + skip
266 out = self.out_layer(x1)
268 mask = torch.zeros_like(x)
269 mask[x == 0] = 1
270 output = mask * out + x"""
    codebox(s,code,0.62,1.83,6.18,4.95,"TFGFormer.py · 253–270",(1,2,4,6,8,9,10,11,12))
    stages=[("残缺输入","[B,1,16,1024]",ORANGE),("浅层特征","[B,32,16,1024]",BLUE),("TFGTBlock ×6","外层残差",BLUE),("原始预测 out","[B,1,16,1024]",GREEN)]
    y=1.94
    for i,(a,b,c) in enumerate(stages):
        node(s,a,b,7.18,y,5.02,c)
        if i<len(stages)-1:arrow(s,9.69,y+0.86,9.69,y+1.03,MID,1.8)
        y+=1.06
    rect(s,7.18,5.99,5.02,0.60,LIGHT,LIGHT,radius=True)
    text(s,"output = M⊙out + x",7.34,6.07,2.15,0.31,16,BLUE,True,font="Cambria Math")
    text(s,"M=1：缺失 → 用预测；M=0：观测 → 原样保留",9.35,6.09,2.65,0.28,10.5,GREEN,True)
    text(s,"风险提示：真实有效值若恰好等于 0，也会被代码误判为缺失。",7.18,5.48,5.02,0.30,11.5,RED,True,align=PP_ALIGN.CENTER)
    return s


def add_slide_43(prs):
    s=prs.slides.add_slide(prs.slide_layouts[6]);header(s,"联合损失：波形正确，还要频谱正确","这里约束的是复数 FFT 的实部和虚部，而不仅是幅值谱")
    code="""14 spatial_loss = F.mse_loss(pred, target)
16 pred_fft   = torch.fft.rfft2(pred, norm='ortho')
17 target_fft = torch.fft.rfft2(target, norm='ortho')
19 real_loss = mse(pred_fft.real, target_fft.real)
20 imag_loss = mse(pred_fft.imag, target_fft.imag)
21 freq_loss = (real_loss + imag_loss) / 2
23 return spatial_weight*spatial_loss \\
        + freq_weight*freq_loss"""
    codebox(s,code,0.65,1.85,5.54,3.42,"Utils/TimeFrequencyLoss.py · 14–23",(1,2,3,4,5,6,7,8))
    rect(s,6.49,1.85,6.12,1.03,LIGHT,LIGHT,radius=True)
    text(s,"L = λₜ·MSE(y,ŷ) + λf·½[MSE(ReF,ReF̂)+MSE(ImF,ImF̂)]",6.72,2.12,5.65,0.44,17,BLUE,True,font="Cambria Math",align=PP_ALIGN.CENTER)
    text(s,"代码精读的 5 个结论",6.49,3.18,3.20,0.34,15,BLUE,True)
    conclusions=[("1", "注意力公式未变，变化的是 K/V 采样范围。"),("2","dilation=1/2/3 在固定 9 点下获得多尺度感受野。"),("3","Patch 后 2048 个位置；稀疏注意力避免 N²。"),("4","GlobalAttention 被定义，但当前 MSDF 前向未调用。"),("5","时域、频域、Dense/Gate 与掩码共同完成重建。")]
    y=3.62
    for num,val in conclusions:
        pill(s,num,6.52,y,0.38,BLUE,LIGHT,11)
        text(s,val,7.02,y+0.02,5.43,0.30,11.5,TEXT,bold=(num in ('1','4')))
        y+=0.50
    rect(s,0.65,5.55,5.54,0.94,PALE,GRID,radius=True)
    text(s,"汇报衔接",0.88,5.78,0.92,0.27,12.5,ORANGE,True)
    text(s,"下面进入实验设置与复现结果：这些结构设计是否真的降低重建误差？",1.86,5.76,4.05,0.52,12.5,TEXT,True)
    return s


def main():
    prs = Presentation(SOURCE)
    original_count = len(prs.slides)
    new_slides = [add_slide_31(prs), add_slide_32(prs), add_slide_33(prs), add_slide_34(prs),
                  add_slide_35(prs), add_slide_36(prs), add_slide_37(prs), add_slide_38(prs),
                  add_slide_39(prs), add_slide_40(prs), add_slide_41(prs), add_slide_42(prs),
                  add_slide_43(prs)]
    # Move the appended slides before the original slide 31. Original slide XML is untouched.
    slide_ids = prs.slides._sldIdLst
    new_ids = list(slide_ids)[original_count:]
    for sid in new_ids:
        slide_ids.remove(sid)
    for offset, sid in enumerate(new_ids):
        slide_ids.insert(30 + offset, sid)
    prs.save(OUTPUT)
    # python-pptx normalizes every slide XML on save. Restore the user's original
    # result slides byte-for-byte; only presentation.xml changes their position.
    protected = {f"ppt/slides/slide{n}.xml" for n in range(31, 44)}
    protected |= {f"ppt/slides/_rels/slide{n}.xml.rels" for n in range(31, 44)}
    temporary = OUTPUT.with_suffix(".tmp.pptx")
    with ZipFile(SOURCE) as original, ZipFile(OUTPUT) as generated, \
            ZipFile(temporary, "w", ZIP_DEFLATED) as rebuilt:
        original_names = set(original.namelist())
        for info in generated.infolist():
            data = original.read(info.filename) if info.filename in protected and info.filename in original_names \
                else generated.read(info.filename)
            rebuilt.writestr(info, data)
    os.replace(temporary, OUTPUT)
    print(f"saved={OUTPUT}")
    print(f"slides_before={original_count} inserted={len(new_slides)} slides_after={len(prs.slides)}")


if __name__ == "__main__":
    main()
