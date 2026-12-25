#!/usr/bin/env python3
"""Publication-grade 300-DPI framework diagram polisher for GAMUT
(paper/figures/gamut_framework.{png,pdf}, 2688 x 1512 px).

Builds on the cohesive editorial scientific illustration plate
(paper/figures/assets/gamut_base_v2.png) with three surgical enhancements:
1. Exact 2x Lanczos super-resolution + pure #FFFFFF background normalization
   (preserving all pastel/slate/cream module fills).
2. C3 surgical refinements:
   - Restores exact s_v(x, y) subscript notation on both formula lines of the
     Oracle-Form Forecast Band card using pixel-native italic glyph matching.
   - Re-renders the 6-class Threshold-Equalising Solver bar plot on its native
     slate card background so every class bar above target threshold \\bar{t} is
     pushed downward (↓) toward \\bar{t} and every class bar below \\bar{t} is
     pulled upward (↑) toward \\bar{t}.
3. Exact closed-perimeter integer-period phase-locked vector dashed borders
   across all 9 dashed containers and 3 diagonal bottleneck pointer arrows
   (100% uniform dash and gap lengths, zero dots, zero corner seam collisions).
"""

from __future__ import annotations

import io
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Polygon, Rectangle
import numpy as np
from PIL import Image, ImageFilter
from scipy import ndimage


REPO_ROOT = Path(__file__).resolve().parents[1]
FIG_DIR = REPO_ROOT / "paper" / "figures"
BASE_ASSET = FIG_DIR / "assets" / "gamut_base_v2.png"


def _fix_c3_formula_subscripts(arr: np.ndarray) -> None:
    """Replace the s_c subscript typo on Formula Line 1 and sharpen s_v subscript
    on Formula Line 2 inside C3's Oracle-Form Forecast Band cream card."""
    cream_rgb = tuple(
        int(round(v)) for v in np.median(arr[995:1005, 2160:2200].reshape(-1, 3), axis=0)
    )
    bg_hex = "#{:02X}{:02X}{:02X}".format(*cream_rgb)

    # Render a razor-sharp anti-aliased italic subscript 'v' (16 x 20 px) on exact cream_rgb
    sw, sh, dpi = 16, 20, 200.0
    fig = plt.figure(figsize=(sw / dpi, sh / dpi), dpi=dpi, facecolor=bg_hex)
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0], frameon=False, facecolor=bg_hex)
    ax.set_xlim(0.0, float(sw))
    ax.set_ylim(float(sh), 0.0)
    ax.axis("off")
    ax.text(
        8.6,
        10.5,
        "v",
        color="#181C22",
        fontsize=21.0 * 72.0 / dpi,
        fontfamily="Arial",
        fontstyle="italic",
        fontweight="normal",
        ha="center",
        va="center",
    )
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=dpi, facecolor=bg_hex, edgecolor="none")
    plt.close(fig)
    buf.seek(0)
    v_patch = np.array(Image.open(buf).convert("RGB").resize((sw, sh), Image.Resampling.LANCZOS), dtype=np.uint8)

    # Paste onto Line 1 subscript of s_v(x, y) (x=2376..2392, y=1018..1038; '(' starts at x>=2394)
    arr[1018 : 1018 + sh, 2376 : 2376 + sw] = v_patch
    # Paste onto Line 2 subscript of s_v(x, y) (x=2169..2185, y=1072..1092; '(' starts at x>=2187)
    arr[1072 : 1072 + sh, 2169 : 2169 + sw] = v_patch


def _render_c3_equalising_bars(slate_rgb: tuple[int, int, int], w_px: int = 286, h_px: int = 186) -> Image.Image:
    """Render the C3 Threshold-Equalising Solver 6-class bar chart so tall bars
    above target \\bar{t} are pushed down (↓) toward \\bar{t} and short bars below
    \\bar{t} are pulled up (↑) toward \\bar{t}."""
    dpi = 200.0
    bg_hex = "#{:02X}{:02X}{:02X}".format(*slate_rgb)
    fig = plt.figure(figsize=(w_px / dpi, h_px / dpi), dpi=dpi, facecolor=bg_hex)
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0], frameon=False, facecolor=bg_hex)
    ax.set_xlim(0.0, float(w_px))
    ax.set_ylim(float(h_px), 0.0)
    ax.set_aspect("equal")
    ax.axis("off")

    def pt(px: float) -> float:
        return px * 72.0 / dpi

    stroke = "#263238"
    coral = "#D66853"
    arrow_col = "#475569"

    x_ax0, x_ax1 = 35.0, 274.0
    y_ax0, y_ax1 = 16.0, 178.0
    y_tbar = 86.0  # Target equalised threshold \bar{t}

    # 6 class bars: (color, top_y) -> top_y < y_tbar means taller than \bar{t} (pushed down ↓),
    # top_y > y_tbar means shorter than \bar{t} (pulled up ↑)
    bars = [
        ("#5B7FA6", 44.0),   # Class 1 (SN Ia): tall -> ↓
        ("#E57D63", 122.0),  # Class 2: short -> ↑
        ("#66A69B", 58.0),   # Class 3: tall -> ↓
        ("#EAB159", 136.0),  # Class 4: short -> ↑
        ("#6EA8CE", 128.0),  # Class 5: short -> ↑
        ("#6B7782", 64.0),   # Class 6: tall -> ↓
    ]
    bw = 28.0
    x_start = 47.0
    pitch = 37.0

    for idx, (fc, top_y) in enumerate(bars):
        bx = x_start + idx * pitch
        ax.add_patch(
            Rectangle(
                (bx, top_y),
                bw,
                y_ax1 - top_y,
                facecolor=fc,
                edgecolor=stroke,
                linewidth=pt(3.1),
                joinstyle="miter",
                zorder=3,
            )
        )
        cx = bx + 0.5 * bw
        if top_y < y_tbar:
            # Tall bar (> \bar{t}): downward arrow ↓ directly above bar top pushing toward \bar{t}
            y_from, y_tip = top_y - 31.0, top_y - 5.5
            hl, hw = 10.5, 11.0
            ax.plot([cx, cx], [y_from, y_tip - hl * 0.7], color=arrow_col, lw=pt(3.2), solid_capstyle="round", zorder=5)
            ax.add_patch(
                Polygon(
                    [(cx, y_tip), (cx - 0.5 * hw, y_tip - hl), (cx + 0.5 * hw, y_tip - hl)],
                    closed=True,
                    facecolor=arrow_col,
                    edgecolor="none",
                    zorder=6,
                )
            )
        else:
            # Short bar (< \bar{t}): upward arrow ↑ between bar top and \bar{t} pulling up to \bar{t}
            y_from, y_tip = top_y - 5.5, y_tbar + 6.0
            hl, hw = 10.5, 11.0
            ax.plot([cx, cx], [y_from, y_tip + hl * 0.7], color=arrow_col, lw=pt(3.2), solid_capstyle="round", zorder=5)
            ax.add_patch(
                Polygon(
                    [(cx, y_tip), (cx - 0.5 * hw, y_tip + hl), (cx + 0.5 * hw, y_tip + hl)],
                    closed=True,
                    facecolor=arrow_col,
                    edgecolor="none",
                    zorder=6,
                )
            )

    # Uniform phase-locked coral horizontal dashed threshold line \bar{t}
    n_td = 12
    span_t = x_ax1 - x_ax0
    g_ratio = 0.55
    d_t = span_t / (n_td + (n_td - 1) * g_ratio)
    g_t = d_t * g_ratio
    for i in range(n_td):
        sx = x_ax0 + i * (d_t + g_t)
        ex = min(x_ax1, sx + d_t)
        ax.plot([sx, ex], [y_tbar, y_tbar], color=coral, lw=pt(3.2), solid_capstyle="round", zorder=7)

    # Crisp coral \bar{t} label on left of y-axis
    ax.text(
        16.5,
        y_tbar + 3.0,
        "t",
        color=coral,
        fontsize=pt(32.0),
        fontfamily="DejaVu Sans",
        fontstyle="italic",
        fontweight="normal",
        ha="center",
        va="center",
        zorder=7,
    )
    ax.plot([9.5, 24.5], [y_tbar - 13.5, y_tbar - 13.5], color=coral, lw=pt(2.8), solid_capstyle="round", zorder=7)

    # Crisp L-axes on top
    ax.plot([x_ax0, x_ax0], [y_ax0, y_ax1], color=stroke, lw=pt(4.0), solid_capstyle="projecting", zorder=8)
    ax.plot([x_ax0, x_ax1], [y_ax1, y_ax1], color=stroke, lw=pt(4.0), solid_capstyle="projecting", zorder=8)

    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=dpi, facecolor=bg_hex, edgecolor="none")
    plt.close(fig)
    buf.seek(0)
    return Image.open(buf).convert("RGB").resize((w_px, h_px), Image.Resampling.LANCZOS)


def _rebuild_phase_locked_dashed_borders(canvas: Image.Image) -> Image.Image:
    """Erase all 9 raster dashed borders and 3 diagonal callout arrows via protected
    connected-component deletion, then redraw every dashed border with exact
    closed-perimeter integer-period phase locking."""
    arr = np.array(canvas.convert("RGB"), dtype=np.uint8)
    h, w, _ = arr.shape
    gray = arr.mean(axis=2)

    # Exact measured centerlines (x0, y0, x1, y1, r) on 2688 x 1512 canvas
    # Note: C1..C3 solid gray top border sits at y=848.5; BotOuter top sits at y=831.5 (below title y<=823)
    top_outer = (58.5, 136.5, 2634.5, 744.5, 44.0)
    bot_outer = (58.5, 831.5, 2635.0, 1486.5, 44.0)
    callouts = [
        (116.5, 520.0, 874.5, 711.0, 32.0),
        (958.0, 520.0, 1729.0, 711.0, 32.0),
        (1812.0, 520.0, 2576.0, 711.0, 32.0),
    ]
    inner_boxes = [
        (96.0, 930.5, 503.0, 1396.0, 34.0),    # C1: Prefix & Survey Inputs (top border at y=930.5!)
        (552.0, 930.5, 1042.0, 1396.0, 34.0),  # C1: All-Hypothesis Query (top border at y=930.5!)
        (1120.5, 930.5, 1656.5, 1118.0, 32.0), # C2: Raw Type Classifier (top border at y=930.5!)
        (1120.5, 1208.0, 1656.5, 1396.0, 32.0),# C2: Temperature Scaling
    ]

    protect = np.zeros((h, w), dtype=bool)
    protect[0:116, :] = True               # Top main title
    protect[760:825, 480:2220] = True      # Bottom main title ('Proposed Framework: GAMUT...', y_max=823)
    protect[154:504, 78:2612] = True       # Top pipeline stages

    # Unprotect strictly the 3 diagonal callout arrow corridors (clear of 'h' at x>=500 and 'p(x_0)' at y<=452)
    protect[444:518, 365:482] = False      # Diag 1 shaft & head (left of 'h')
    protect[456:518, 1245:1355] = False    # Diag 2 shaft & head (below/right of 'p(x_0)')
    protect[444:518, 1870:2015] = False    # Diag 3 shaft & head (below Standard Conformal Routing card)

    # Protect interiors of Callouts 1..3 (inset by 13px)
    for x0, y0, x1, y1, _ in callouts:
        protect[int(y0 + 13) : int(y1 - 13), int(x0 + 13) : int(x1 - 13)] = True

    # Protect Stage C1, C2, C3 solid gray frames (y=846..1467, x=75..2619) & interiors!
    protect[842:1473, 70:2624] = True

    yy_all, xx_all = np.mgrid[0:h, 0:w]

    def rrect_sdf_mask(x0: float, y0: float, x1: float, y1: float, r: float, band: float) -> np.ndarray:
        cx, cy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
        hx = max(1.0, 0.5 * (x1 - x0) - r)
        hy = max(1.0, 0.5 * (y1 - y0) - r)
        qx = np.abs(xx_all - cx) - hx
        qy = np.abs(yy_all - cy) - hy
        sdf = np.hypot(np.maximum(qx, 0.0), np.maximum(qy, 0.0)) + np.minimum(np.maximum(qx, qy), 0.0) - r
        return np.abs(sdf) <= band

    inner_ring = np.zeros((h, w), dtype=bool)
    for bx in inner_boxes:
        inner_ring |= rrect_sdf_mask(*bx, band=9.5)
    protect[inner_ring] = False

    # Re-protect interiors of the 4 inner boxes so zero text/icons can be touched
    for x0, y0, x1, y1, _ in inner_boxes:
        protect[int(y0 + 12) : int(y1 - 12), int(x0 + 12) : int(x1 - 12)] = True

    # Also clean the tight C1 inter-box arrow corridor (x=504..551, y=1140..1210) so we redraw a non-grazing arrow
    protect[1140:1210, 504:551] = False

    seed = np.zeros((h, w), dtype=bool)
    seed |= rrect_sdf_mask(*top_outer, band=10.5)
    seed |= rrect_sdf_mask(*bot_outer, band=11.0)
    seed |= rrect_sdf_mask(58.5, 848.5, 2635.0, 1486.5, 44.0, band=11.0)
    # Also clean the old BotOuter top dashed border around y=806..814 outside the title text (x<575 and x>2115)
    seed[800:838, 40:575] |= (gray[800:838, 40:575] < 215)
    seed[800:838, 2115:2655] |= (gray[800:838, 2115:2655] < 215)
    for bx in callouts:
        seed |= rrect_sdf_mask(*bx, band=9.5)
    seed |= inner_ring

    for x0_c, y0_c, x1_c, y1_c in [
        (365, 444, 482, 518),
        (1245, 456, 1355, 518),
        (1870, 444, 2015, 518),
        (504, 1140, 551, 1210),
    ]:
        seed[y0_c:y1_c, x0_c:x1_c] |= (~protect[y0_c:y1_c, x0_c:x1_c]) & (gray[y0_c:y1_c, x0_c:x1_c] < 170)

    fg = (~protect) & (arr.min(axis=2) < 245)
    lbl, _ = ndimage.label(fg, structure=np.ones((3, 3), dtype=int))
    hit_ids = set(np.unique(lbl[seed & (~protect)])) - {0}
    del_mask = np.isin(lbl, list(hit_ids))
    del_mask = ndimage.binary_dilation(del_mask, structure=np.ones((3, 3), dtype=bool), iterations=2) & (~protect)
    arr[del_mask] = 255

    # Ensure zero residual gray crumbs inside the 3 diagonal arrow corridors & C1 mid corridor
    arr[446:513, 368:478] = 255
    arr[458:513, 1248:1352] = 255
    arr[446:513, 1874:2010] = 255
    arr[1142:1208, 506:549] = 255

    dpi = 200.0
    fig = plt.figure(figsize=(w / dpi, h / dpi), dpi=dpi, facecolor="#FFFFFF")
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0], frameon=False, facecolor="#FFFFFF")
    ax.set_xlim(0.0, float(w))
    ax.set_ylim(float(h), 0.0)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.imshow(arr, extent=(0.0, float(w), float(h), 0.0), interpolation="antialiased", zorder=1)

    def pt_for_px(px: float) -> float:
        return px * 72.0 / dpi

    def draw_phase_locked_dashed_rbox(
        x0: float,
        y0: float,
        x1: float,
        y1: float,
        r_px: float,
        ec: str,
        lw_px: float,
        target_period_px: float,
        visual_dash_px: float,
        fc: str = "none",
        zorder: int = 5,
    ) -> None:
        if fc != "none":
            ax.add_patch(
                FancyBboxPatch(
                    (x0, y0),
                    x1 - x0,
                    y1 - y0,
                    boxstyle=f"round,pad=0.0,rounding_size={r_px}",
                    facecolor=fc,
                    edgecolor="none",
                    linewidth=0.0,
                    zorder=zorder - 1,
                )
            )
        top_len = max(0.0, (x1 - r_px) - (x0 + r_px))
        right_len = max(0.0, (y1 - r_px) - (y0 + r_px))
        arc_len = 0.5 * math.pi * r_px
        perim = 2.0 * (top_len + right_len) + 4.0 * arc_len
        segs = [
            ("arc", (x0 + r_px, y0 + r_px), math.pi, 1.5 * math.pi, arc_len),
            ("line", (x0 + r_px, y0), (x1 - r_px, y0), 0.0, top_len),
            ("arc", (x1 - r_px, y0 + r_px), 1.5 * math.pi, 2.0 * math.pi, arc_len),
            ("line", (x1, y0 + r_px), (x1, y1 - r_px), 0.0, right_len),
            ("arc", (x1 - r_px, y1 - r_px), 0.0, 0.5 * math.pi, arc_len),
            ("line", (x1 - r_px, y1), (x0 + r_px, y1), 0.0, top_len),
            ("arc", (x0 + r_px, y1 - r_px), 0.5 * math.pi, math.pi, arc_len),
            ("line", (x0, y1 - r_px), (x0, y0 + r_px), 0.0, right_len),
        ]

        def point_at_s(s_val: float) -> tuple[float, float]:
            s_mod = s_val % perim
            acc = 0.0
            for kind, p_a, p_b, p_c, slen in segs:
                if slen <= 1e-9:
                    continue
                if s_mod <= acc + slen + 1e-7:
                    t = max(0.0, min(1.0, (s_mod - acc) / slen))
                    if kind == "line":
                        return (p_a[0] + t * (p_b[0] - p_a[0]), p_a[1] + t * (p_b[1] - p_a[1]))
                    ang = p_b + t * (p_c - p_b)
                    return (p_a[0] + r_px * math.cos(ang), p_a[1] + r_px * math.sin(ang))
                acc += slen
            return (x0, y0 + r_px)

        n_dashes = max(6, int(round(perim / target_period_px)))
        period = perim / n_dashes
        center_dash_len = max(4.0, visual_dash_px - lw_px)
        s_offset = (0.5 * arc_len - 0.5 * center_dash_len) if r_px > 2.0 else (0.5 * (period - center_dash_len))

        for i in range(n_dashes):
            s0 = s_offset + i * period
            s1 = s0 + center_dash_len
            n_pts = max(6, int(math.ceil(center_dash_len / 1.5)) + 1)
            pts = [point_at_s(s0 + (s1 - s0) * (k / (n_pts - 1))) for k in range(n_pts)]
            ax.plot(
                [pt[0] for pt in pts],
                [pt[1] for pt in pts],
                color=ec,
                linewidth=pt_for_px(lw_px),
                solid_capstyle="round",
                solid_joinstyle="round",
                zorder=zorder,
            )

    def draw_phase_locked_dashed_arrow(
        x0: float,
        y0: float,
        x1: float,
        y1: float,
        color: str = "#263238",
        lw_px: float = 4.6,
        n_dashes: int = 3,
        gap_ratio: float = 0.52,
        hl_px: float = 19.0,
        hw_px: float = 18.0,
        zorder: int = 6,
    ) -> None:
        dx, dy = x1 - x0, y1 - y0
        dist = math.hypot(dx, dy)
        ux, uy = dx / dist, dy / dist
        px, py = -uy, ux
        shaft_len = dist - hl_px * 0.80
        d_len = shaft_len / (n_dashes + (n_dashes - 1) * gap_ratio)
        g_len = d_len * gap_ratio
        for i in range(n_dashes):
            s = i * (d_len + g_len)
            e = min(shaft_len, s + d_len)
            ax.plot(
                [x0 + ux * s, x0 + ux * e],
                [y0 + uy * s, y0 + uy * e],
                color=color,
                linewidth=pt_for_px(lw_px),
                solid_capstyle="round",
                zorder=zorder,
            )
        hx_b, hy_b = x1 - ux * hl_px, y1 - uy * hl_px
        ax.add_patch(
            Polygon(
                [
                    (x1, y1),
                    (hx_b + px * (hw_px * 0.5), hy_b + py * (hw_px * 0.5)),
                    (hx_b - px * (hw_px * 0.5), hy_b - py * (hw_px * 0.5)),
                ],
                closed=True,
                facecolor=color,
                edgecolor="none",
                zorder=zorder + 1,
            )
        )

    C_OUTER = "#8E96A0"
    C_INNER = "#1E293B"

    # Outer macro-containers (27px ink, 16px gap -> period 43px)
    draw_phase_locked_dashed_rbox(*top_outer, ec=C_OUTER, lw_px=5.2, target_period_px=43.0, visual_dash_px=27.0)
    draw_phase_locked_dashed_rbox(*bot_outer, ec=C_OUTER, lw_px=5.2, target_period_px=43.0, visual_dash_px=27.0)

    # Top 3 Bottleneck callouts & Bottom 4 inner sub-boxes (22px ink, 15px gap -> period 37px)
    for bx in callouts:
        draw_phase_locked_dashed_rbox(*bx, ec=C_INNER, lw_px=4.6, target_period_px=37.0, visual_dash_px=22.0)
    for bx in inner_boxes:
        draw_phase_locked_dashed_rbox(*bx, ec=C_INNER, lw_px=4.6, target_period_px=37.0, visual_dash_px=22.0)

    # 3 Top Band corridor-clean diagonal dashed callout pointer arrows (clear of Callout top border and labels)
    for p0, p1 in [
        ((382.0, 509.0), (452.0, 451.0)),
        ((1330.0, 509.0), (1274.0, 460.0)),
        ((1988.0, 509.0), (1896.0, 451.0)),
    ]:
        draw_phase_locked_dashed_arrow(*p0, *p1, color="#2C3A47", lw_px=4.4, n_dashes=3, gap_ratio=0.52)

    # Crisp non-grazing horizontal arrow inside C1 between Prefix & Survey Inputs (x1=503) and All-Hypothesis Query (x0=552)
    cy_c1 = 1174.5
    ax.plot([510.5, 533.0], [cy_c1, cy_c1], color="#111827", lw=pt_for_px(4.8), solid_capstyle="round", zorder=6)
    ax.add_patch(
        Polygon(
            [(545.0, cy_c1), (529.5, cy_c1 - 8.8), (529.5, cy_c1 + 8.8)],
            closed=True,
            facecolor="#111827",
            edgecolor="none",
            zorder=7,
        )
    )

    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=dpi, facecolor="#FFFFFF", edgecolor="none")
    plt.close(fig)
    buf.seek(0)
    return Image.open(buf).convert("RGB")


def build_gamut_framework() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    raw_im = Image.open(BASE_ASSET).convert("RGB")

    # 1. Upsample 2x to 2688 x 1512 high-DPI resolution & snap pure JPEG background grain to #FFFFFF
    w2, h2 = raw_im.width * 2, raw_im.height * 2
    hi = raw_im.resize((w2, h2), Image.Resampling.LANCZOS)
    hi = hi.filter(ImageFilter.UnsharpMask(radius=1.0, percent=85, threshold=4))
    arr = np.array(hi, dtype=np.uint8)

    near_white = (arr.min(axis=2) >= 249) & ((arr.max(axis=2).astype(int) - arr.min(axis=2).astype(int)) <= 4)
    arr[near_white] = 255

    # 2. Surgical C3 fixes: exact s_v(x, y) formula subscripts + logically consistent Threshold-Equalising Solver bars
    _fix_c3_formula_subscripts(arr)

    slate_sample = tuple(int(v) for v in np.median(arr[1035:1055, 1748:1768].reshape(-1, 3), axis=0))
    canvas = Image.fromarray(arr)
    solver_bars = _render_c3_equalising_bars(slate_sample, w_px=286, h_px=186)
    canvas.paste(solver_bars, (1770, 1028))

    # 3. Rebuild all 9 dashed borders + 3 diagonal arrows with phase-locked uniform vector dashes
    canvas = _rebuild_phase_locked_dashed_borders(canvas)

    png_out = FIG_DIR / "gamut_framework.png"
    pdf_out = FIG_DIR / "gamut_framework.pdf"
    canvas.save(png_out, format="PNG", dpi=(300, 300))
    canvas.save(pdf_out, format="PDF", resolution=300.0)
    print(f"[SAVED GAMUT FRAMEWORK] {png_out} & {pdf_out} ({canvas.size})")


if __name__ == "__main__":
    build_gamut_framework()
