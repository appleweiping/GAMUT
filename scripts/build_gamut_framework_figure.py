#!/usr/bin/env python3
"""Build GAMUT's publication-grade 300-DPI two-band framework figure
(paper/figures/gamut_framework.{pdf,png}, 13.20 x 7.35 in = 3960 x 2205 px).

Addresses all 10 review items:
1. Phase-locked closed-perimeter arc-length dashed contours on all outer, callout, and inner
   dashed frames (every dash is a true uniform dash — zero dots, zero short/long seam anomalies).
2. Three completely separate, fully closed solid-gray Stage cards (Stage 1 / C1, Stage 2 / C2,
   Stage 3 / C3) with clean inter-stage corridors and zero white-box border occlusion.
3. Concise, authoritative typography & math (no multi-line walls of prose, no low-res raster text).
4. Cohesive flat 2D scientific icon sheet (gamut_icons_3x2.png, matched to PRISM/LUSTRE style,
   with automatic phantom-strut cleanup on the covariance scale) + crisp native vector trees,
   6-class KDE densities, temperature-scaled posteriors, CRC threshold-equalising solver, and
   ZTF light-curve conformal forecast bands.
"""

from __future__ import annotations

from collections import deque
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.font_manager as fm
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Polygon, Rectangle
import numpy as np
from PIL import Image


REPO_ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = REPO_ROOT / "paper" / "figures"
ICON_SHEET = OUT_DIR / "gamut_icons_3x2.png"
ZTF_H5_JSON = REPO_ROOT / "results" / "ztf" / "h5_a0.32.json"

FIG_W = 13.20
FIG_H = 7.35

C_BLACK = "#000000"
C_TEXT = "#111827"
C_MUTED = "#475569"
C_OUTER_DASH = "#949CA6"
C_STAGE_GRAY = "#8D949C"
C_INNER_DASH = "#1E293B"
C_SLATE = "#233142"
C_TEAL = "#246A73"
C_BLUE = "#2E5B88"
C_AMBER = "#E59838"
C_CORAL = "#DC654B"
C_PALE_BLUE = "#DCE7F2"
C_PALE_TEAL = "#D8EEEC"
C_PALE_AMBER = "#FBF0D9"
C_PALE_CORAL = "#FADCD5"
C_PALE_GRAY = "#E8ECF2"


def clean_and_save_gamut_icons(raw_jpg: Path, dst_png: Path) -> None:
    """Flood-clean white exterior background with smooth edge de-matting, and surgically remove
    the phantom lower-left diagonal strut under the left scale pan in Row 2, Col 1 (bn_covgap)."""
    rgb = np.array(Image.open(raw_jpg).convert("RGB"), dtype=np.float32)
    h, w, _ = rgb.shape

    # Surgical cleanup on Row 2, Col 1 (bn_covgap: tilted balance scale):
    # Remove the phantom lower beam connecting bottom of left pan to central fulcrum triangle.
    r0_s, r1_s = h // 2, h
    c0_s, c1_s = 0, w // 3
    cell_scale = rgb[r0_s:r1_s, c0_s:c1_s]
    ch_s, cw_s, _ = cell_scale.shape
    # Locate central fulcrum X by bottom base bar (bottom 25% of cell)
    gray_s = cell_scale.mean(axis=2)
    base_ys, base_xs = np.where(gray_s[int(ch_s * 0.72) :, :] < 120)
    if len(base_xs) > 20:
        cx_piv = float(np.median(base_xs))
        # Left pan flat orange/coral bottom sits around y ~ 0.65..0.74 * ch_s; fulcrum left slope starts near cx_piv - 36
        # Any dark diagonal stroke strictly below the left pan bottom and strictly left of the fulcrum triangle is phantom!
        for x_loc in range(int(cw_s * 0.14), int(cx_piv - 30)):
            col_dark = np.where(gray_s[:, x_loc] < 180)[0]
            if len(col_dark) >= 2:
                # Find the lowest separated dark stroke below the pan bottom
                # Pan has top rim + bottom rim; phantom line hangs 6..38 px below the pan bottom rim!
                gaps = np.where(np.diff(col_dark) > 5)[0]
                if len(gaps) >= 1:
                    last_seg_start = col_dark[gaps[-1] + 1]
                    last_seg_end = col_dark[-1]
                    # Verify this lowest segment is a thin line (<= 11 px thick) in lower third (y > 0.66 * ch_s)
                    if (last_seg_end - last_seg_start <= 12) and (last_seg_start > int(ch_s * 0.66)):
                        y_lo = max(0, last_seg_start - 2)
                        y_hi = min(ch_s, last_seg_end + 3)
                        cell_scale[y_lo:y_hi, x_loc] = 255.0

    rgba = np.zeros((h, w, 4), dtype=np.uint8)
    for r in range(2):
        for c in range(3):
            r0, r1 = int(r * h / 2), int((r + 1) * h / 2)
            c0, c1 = int(c * w / 3), int((c + 1) * w / 3)
            cell = rgb[r0:r1, c0:c1].copy()
            ch, cw, _ = cell.shape
            dist_w = 255.0 - cell.min(axis=2)
            is_bg_cand = dist_w < 30.0

            ext_bg = np.zeros((ch, cw), dtype=bool)
            q: deque[tuple[int, int]] = deque()
            for x in range(cw):
                for y in (0, ch - 1):
                    if is_bg_cand[y, x] and not ext_bg[y, x]:
                        ext_bg[y, x] = True
                        q.append((y, x))
            for y in range(ch):
                for x in (0, cw - 1):
                    if is_bg_cand[y, x] and not ext_bg[y, x]:
                        ext_bg[y, x] = True
                        q.append((y, x))
            while q:
                cy, cx = q.popleft()
                for ny, nx in ((cy - 1, cx), (cy + 1, cx), (cy, cx - 1), (cy, cx + 1)):
                    if 0 <= ny < ch and 0 <= nx < cw and not ext_bg[ny, nx] and is_bg_cand[ny, nx]:
                        ext_bg[ny, nx] = True
                        q.append((ny, nx))

            int_white = (~ext_bg) & (dist_w < 28.0)
            cell[int_white] = 255.0
            cell[ext_bg] = 255.0
            alpha = np.where(ext_bg, 0.0, 255.0)

            ext_pad = np.pad(ext_bg, 1, constant_values=True)
            adj_ext = ext_pad[:-2, 1:-1] | ext_pad[2:, 1:-1] | ext_pad[1:-1, :-2] | ext_pad[1:-1, 2:]
            fringe = (~ext_bg) & adj_ext & (dist_w < 95.0)
            if np.any(fringe):
                a_norm = np.clip((dist_w[fringe] - 18.0) / (95.0 - 18.0), 0.05, 1.0)
                for ch_i in range(3):
                    cell[fringe, ch_i] = np.clip((cell[fringe, ch_i] - 255.0 * (1.0 - a_norm)) / a_norm, 0.0, 255.0)
                alpha[fringe] = np.round(a_norm * 255.0)

            sub_out = rgba[r0:r1, c0:c1]
            sub_out[:, :, :3] = np.clip(np.round(cell), 0, 255).astype(np.uint8)
            sub_out[:, :, 3] = np.clip(alpha, 0, 255).astype(np.uint8)

    dst_png.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(rgba, mode="RGBA").save(dst_png)


def load_grid3x2_icons(sheet_path: Path) -> dict[str, np.ndarray]:
    names = ["telescope", "split_router", "bn_misroute", "bn_covgap", "bn_width", "host_galaxy"]
    if not sheet_path.is_file():
        return {}
    rgba = np.array(Image.open(sheet_path).convert("RGBA"), dtype=np.uint8, copy=True)
    h, w, _ = rgba.shape
    out: dict[str, np.ndarray] = {}
    for idx, name in enumerate(names):
        r, c = divmod(idx, 3)
        r0, r1 = int(r * h / 2), int((r + 1) * h / 2)
        c0, c1 = int(c * w / 3), int((c + 1) * w / 3)
        sub = rgba[r0:r1, c0:c1].copy()
        fg = sub[:, :, 3] > 16
        if np.any(fg):
            ys, xs = np.nonzero(fg)
            pad = 6
            y0, y1 = max(0, int(ys.min()) - pad), min(sub.shape[0], int(ys.max()) + pad + 1)
            x0, x1 = max(0, int(xs.min()) - pad), min(sub.shape[1], int(xs.max()) + pad + 1)
            sub = sub[y0:y1, x0:x1]
        out[name] = sub
    return out


def _rbox_solid(
    ax: plt.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    ec: str = C_BLACK,
    fc: str = "#FFFFFF",
    lw: float = 2.4,
    rad: float = 0.16,
    zorder: int = 2,
) -> None:
    ax.add_patch(
        FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle=f"round,pad=0.0,rounding_size={rad}",
            facecolor=fc,
            edgecolor=ec,
            linewidth=lw,
            linestyle="solid",
            zorder=zorder,
        )
    )


def _rbox_phase_locked_dashed(
    ax: plt.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    ec: str,
    lw: float = 2.05,
    rad: float = 0.16,
    target_period: float = 0.20,
    dash_frac: float = 0.60,
    fc: str = "#FFFFFF",
    zorder: int = 2,
) -> None:
    """Closed rounded-rectangle dashed border with exact integer-period arc-length spacing:
    every dash around all 4 straight edges and all 4 rounded corners has identical length & gap."""
    if fc != "none":
        ax.add_patch(
            FancyBboxPatch(
                (x, y),
                w,
                h,
                boxstyle=f"round,pad=0.0,rounding_size={rad}",
                facecolor=fc,
                edgecolor="none",
                linewidth=0.0,
                zorder=zorder - 1,
            )
        )
    x0, y0, x1, y1 = x, y, x + w, y + h
    horiz_len = max(0.0, w - 2.0 * rad)
    vert_len = max(0.0, h - 2.0 * rad)
    arc_len = 0.5 * math.pi * rad
    perim = 2.0 * (horiz_len + vert_len) + 4.0 * arc_len

    # Clockwise segments in data coords (y increases upward: BL -> TL -> TR -> BR -> BL)
    segs = [
        ("arc", (x0 + rad, y1 - rad), math.pi, 0.5 * math.pi, arc_len),       # TL corner
        ("line", (x0 + rad, y1), (x1 - rad, y1), 0.0, horiz_len),             # Top edge
        ("arc", (x1 - rad, y1 - rad), 0.5 * math.pi, 0.0, arc_len),           # TR corner
        ("line", (x1, y1 - rad), (x1, y0 + rad), 0.0, vert_len),              # Right edge
        ("arc", (x1 - rad, y0 + rad), 0.0, -0.5 * math.pi, arc_len),          # BR corner
        ("line", (x1 - rad, y0), (x0 + rad, y0), 0.0, horiz_len),             # Bottom edge
        ("arc", (x0 + rad, y0 + rad), -0.5 * math.pi, -math.pi, arc_len),     # BL corner
        ("line", (x0, y0 + rad), (x0, y1 - rad), 0.0, vert_len),              # Left edge
    ]

    def pt_at_s(s_val: float) -> tuple[float, float]:
        s_mod = s_val % perim
        acc = 0.0
        for kind, pa, pb, pc, slen in segs:
            if slen <= 1e-9:
                continue
            if s_mod <= acc + slen + 1e-8:
                t = max(0.0, min(1.0, (s_mod - acc) / slen))
                if kind == "line":
                    return (pa[0] + t * (pb[0] - pa[0]), pa[1] + t * (pb[1] - pa[1]))
                ang = pb + t * (pc - pb)
                return (pa[0] + rad * math.cos(ang), pa[1] + rad * math.sin(ang))
            acc += slen
        return (x0, y1 - rad)

    n_dashes = max(8, int(round(perim / target_period)))
    period = perim / n_dashes
    cap_in = lw / 72.0
    center_dash = max(0.03, period * dash_frac - cap_in)
    s_offset = 0.5 * arc_len - 0.5 * center_dash

    for i in range(n_dashes):
        s0 = s_offset + i * period
        s1 = s0 + center_dash
        n_pts = max(6, int(math.ceil(center_dash / 0.012)) + 1)
        pts = [pt_at_s(s0 + (s1 - s0) * (k / (n_pts - 1))) for k in range(n_pts)]
        ax.plot(
            [p[0] for p in pts],
            [p[1] for p in pts],
            color=ec,
            linewidth=lw,
            solid_capstyle="round",
            solid_joinstyle="round",
            zorder=zorder,
        )


def _arrow(
    ax: plt.Axes,
    p0: tuple[float, float],
    p1: tuple[float, float],
    color: str = C_BLACK,
    lw: float = 2.15,
    ms: float = 12.0,
    zorder: int = 6,
) -> None:
    ax.add_patch(
        FancyArrowPatch(
            p0,
            p1,
            arrowstyle="-|>,head_length=0.38,head_width=0.24",
            mutation_scale=ms,
            linewidth=lw,
            color=color,
            shrinkA=0.0,
            shrinkB=0.0,
            zorder=zorder,
        )
    )


def _dashed_callout_arrow(
    ax: plt.Axes,
    p0: tuple[float, float],
    p1: tuple[float, float],
    color: str = C_BLACK,
    lw: float = 2.0,
    n_dashes: int = 4,
    zorder: int = 6,
) -> None:
    """Phase-locked diagonal dashed callout arrow with uniform dashes and crisp head."""
    dx, dy = p1[0] - p0[0], p1[1] - p0[1]
    dist = math.hypot(dx, dy)
    ux, uy = dx / dist, dy / dist
    px, py = -uy, ux
    hl, hw = 0.115, 0.088
    shaft_len = dist - hl * 0.80
    gap_ratio = 0.56
    d_len = shaft_len / (n_dashes + (n_dashes - 1) * gap_ratio)
    g_len = d_len * gap_ratio
    for i in range(n_dashes):
        s = i * (d_len + g_len)
        e = min(shaft_len, s + d_len)
        ax.plot(
            [p0[0] + ux * s, p0[0] + ux * e],
            [p0[1] + uy * s, p0[1] + uy * e],
            color=color,
            linewidth=lw,
            solid_capstyle="round",
            zorder=zorder,
        )
    bx, by = p1[0] - ux * hl, p1[1] - uy * hl
    ax.add_patch(
        Polygon(
            [
                p1,
                (bx + px * hw * 0.5, by + py * hw * 0.5),
                (bx - px * hw * 0.5, by - py * hw * 0.5),
            ],
            closed=True,
            facecolor=color,
            edgecolor="none",
            zorder=zorder + 1,
        )
    )


def _place_icon_in(fig: plt.Figure, img: np.ndarray | None, x: float, y: float, w: float, h: float, zorder: int = 7) -> None:
    if img is None:
        return
    iax = fig.add_axes([x / FIG_W, y / FIG_H, w / FIG_W, h / FIG_H], zorder=zorder)
    iax.imshow(img, interpolation="antialiased")
    iax.set_aspect("equal")
    iax.axis("off")
    iax.patch.set_alpha(0.0)


def _add_axes_in(fig: plt.Figure, x: float, y: float, w: float, h: float, zorder: int = 6) -> plt.Axes:
    sub_ax = fig.add_axes([x / FIG_W, y / FIG_H, w / FIG_W, h / FIG_H], zorder=zorder)
    sub_ax.set_facecolor("#FFFFFF")
    return sub_ax


def _draw_vector_tree(ax: plt.Axes, cx: float, cy: float, w: float, h: float, multi_color: bool = False) -> None:
    """Crisp native vector boosted decision tree icon."""
    root = (cx, cy + 0.34 * h)
    l1_a, l1_b = (cx - 0.24 * w, cy + 0.02 * h), (cx + 0.24 * w, cy + 0.02 * h)
    leaves = [
        (cx - 0.38 * w, cy - 0.32 * h),
        (cx - 0.12 * w, cy - 0.32 * h),
        (cx + 0.12 * w, cy - 0.32 * h),
        (cx + 0.38 * w, cy - 0.32 * h),
    ]
    for p, q in [(root, l1_a), (root, l1_b), (l1_a, leaves[0]), (l1_a, leaves[1]), (l1_b, leaves[2]), (l1_b, leaves[3])]:
        ax.plot([p[0], q[0]], [p[1], q[1]], color=C_SLATE, lw=1.9, solid_capstyle="round", zorder=5)

    r_node = min(w, h) * 0.095
    ax.add_patch(Circle(root, r_node, facecolor=C_BLUE, edgecolor=C_SLATE, lw=1.75, zorder=6))
    for n_pt in (l1_a, l1_b):
        ax.add_patch(Circle(n_pt, r_node * 0.94, facecolor=C_TEAL, edgecolor=C_SLATE, lw=1.7, zorder=6))
    leaf_cols = [C_BLUE, C_TEAL, C_AMBER, C_CORAL] if multi_color else [C_TEAL, C_BLUE, C_TEAL, C_AMBER]
    for n_pt, fc in zip(leaves, leaf_cols):
        ax.add_patch(Circle(n_pt, r_node * 0.88, facecolor=fc, edgecolor=C_SLATE, lw=1.65, zorder=6))


def build_gamut_framework() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    local_font_dir = Path(r"D:\Temp\prism_fonts")
    if local_font_dir.is_dir():
        for ttf in sorted(local_font_dir.glob("*.ttf")):
            try:
                fm.fontManager.addfont(str(ttf))
            except Exception:
                pass

    plt.rcParams.update(
        {
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "font.family": "sans-serif",
            "font.sans-serif": ["Roboto Condensed", "Arial Narrow", "Liberation Sans", "DejaVu Sans"],
            "mathtext.fontset": "stixsans",
        }
    )

    if not ICON_SHEET.is_file():
        raise FileNotFoundError(f"Missing cleaned icon sheet: {ICON_SHEET}")
    icons = load_grid3x2_icons(ICON_SHEET)

    fig = plt.figure(figsize=(FIG_W, FIG_H), facecolor="#FFFFFF")
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0], facecolor="#FFFFFF")
    ax.set_xlim(0.0, FIG_W)
    ax.set_ylim(0.0, FIG_H)
    ax.set_aspect("equal")
    ax.axis("off")

    # =========================================================================
    # TOP BAND: Diagnosed Problem
    # =========================================================================
    ax.text(
        FIG_W / 2.0,
        7.12,
        "Diagnosed Problem: Rare-Class Under-Coverage vs. Width Inflation Under Type Uncertainty",
        ha="center",
        va="center",
        fontsize=14.3,
        fontweight="bold",
        color=C_BLACK,
    )
    _rbox_phase_locked_dashed(
        ax, 0.18, 4.48, 12.84, 2.48, ec=C_OUTER_DASH, lw=2.05, rad=0.22, target_period=0.23, dash_frac=0.61, zorder=1
    )

    y_top_hdr = 6.72
    y_top_mid = 6.03

    # 1. Early Light-Curve Prefix (Unboxed Telescope + Early Photometry Card)
    ax.text(1.56, y_top_hdr, "Early Light-Curve Prefix", ha="center", va="center", fontsize=12.1, fontweight="bold", color=C_BLACK)
    _place_icon_in(fig, icons.get("telescope"), 0.36, 5.58, 0.88, 0.88)
    _rbox_solid(ax, 1.28, 5.56, 1.48, 0.94, ec=C_SLATE, fc="#FFFFFF", lw=1.75, rad=0.08, zorder=3)
    ax_pre = _add_axes_in(fig, 1.34, 5.71, 1.36, 0.72, zorder=5)
    t_pts_g = np.array([0.8, 1.9, 3.1, 4.2, 4.9])
    m_pts_g = np.array([0.28, 0.56, 0.77, 0.89, 0.93])
    t_pts_r = np.array([1.3, 2.6, 3.7, 4.6])
    m_pts_r = np.array([0.18, 0.45, 0.67, 0.81])
    ax_pre.scatter(t_pts_g, m_pts_g, s=18, color=C_BLUE, edgecolor=C_SLATE, linewidth=0.6, zorder=4)
    ax_pre.scatter(t_pts_r, m_pts_r, s=18, color=C_CORAL, edgecolor=C_SLATE, linewidth=0.6, zorder=4)
    ax_pre.axvline(5.3, color=C_SLATE, lw=1.35, ls=(0, (3.2, 2.0)), zorder=3)
    ax_pre.axvspan(5.3, 8.8, color=C_PALE_GRAY, alpha=0.55, zorder=1)
    ax_pre.text(7.05, 0.55, "?", fontsize=11.5, fontweight="bold", color=C_MUTED, ha="center", va="center")
    ax_pre.set_xlim(0.0, 8.8)
    ax_pre.set_ylim(0.02, 1.12)
    for sp in ("top", "right"):
        ax_pre.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax_pre.spines[sp].set_color(C_SLATE)
        ax_pre.spines[sp].set_linewidth(0.95)
    ax_pre.set_xticks([])
    ax_pre.set_yticks([])
    ax.text(2.02, 5.63, r"ZTF $g, r$ ($t \leq h$)", ha="center", va="center", fontsize=8.8, fontweight="bold", color=C_SLATE, zorder=8)

    _arrow(ax, (2.83, y_top_mid), (3.29, y_top_mid), lw=2.2)

    # 2. Pooled Forecaster & Classifier (Bold #000000 solid rounded box)
    ax.text(
        4.76, y_top_hdr, "Pooled Forecaster & Classifier", ha="center", va="center", fontsize=12.1, fontweight="bold", color=C_BLACK
    )
    _rbox_solid(ax, 3.33, 5.54, 2.86, 0.98, ec=C_BLACK, fc="#FFFFFF", lw=2.5, rad=0.16, zorder=3)
    _draw_vector_tree(ax, cx=3.95, cy=6.10, w=0.96, h=0.66, multi_color=False)
    ax.text(3.95, 5.67, "LightGBM", ha="center", va="center", fontsize=9.1, fontweight="bold", color=C_SLATE, zorder=8)
    _arrow(ax, (4.50, 6.06), (4.80, 6.06), lw=1.85, ms=10.0)
    ax_post0 = _add_axes_in(fig, 4.86, 5.79, 1.18, 0.62, zorder=5)
    bars_p0 = [0.76, 0.12, 0.04, 0.04, 0.025, 0.015]
    cols_6 = [C_BLUE, C_CORAL, C_AMBER, C_TEAL, "#567896", "#8B98A8"]
    ax_post0.bar(np.arange(6), bars_p0, width=0.72, color=cols_6, edgecolor=C_SLATE, linewidth=0.9)
    ax_post0.set_xlim(-0.6, 5.6)
    ax_post0.set_ylim(0.0, 0.88)
    for sp in ("top", "right"):
        ax_post0.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax_post0.spines[sp].set_color(C_SLATE)
        ax_post0.spines[sp].set_linewidth(0.9)
    ax_post0.set_xticks([])
    ax_post0.set_yticks([])
    ax.text(5.46, 5.67, r"Skewed $\tilde{p}(\mathbf{x}_0)$", ha="center", va="center", fontsize=9.1, fontweight="bold", color=C_TEXT, zorder=8)

    _arrow(ax, (6.26, y_top_mid), (6.72, y_top_mid), lw=2.2)

    # 3. Standard Conformal Routing (Bold #000000 solid rounded box + new bifurcated switch icon)
    ax.text(
        8.23, y_top_hdr, "Standard Conformal Routing", ha="center", va="center", fontsize=12.1, fontweight="bold", color=C_BLACK
    )
    _rbox_solid(ax, 6.76, 5.54, 2.94, 0.98, ec=C_BLACK, fc="#FFFFFF", lw=2.5, rad=0.16, zorder=3)
    _place_icon_in(fig, icons.get("split_router"), 6.86, 5.63, 0.92, 0.80)
    _rbox_solid(ax, 7.84, 6.07, 1.74, 0.35, ec=C_CORAL, fc=C_PALE_CORAL, lw=1.6, rad=0.07, zorder=4)
    ax.text(8.71, 6.245, "Argmax Class", ha="center", va="center", fontsize=9.6, fontweight="bold", color=C_BLACK, zorder=8)
    _rbox_solid(ax, 7.84, 5.64, 1.74, 0.35, ec=C_AMBER, fc=C_PALE_AMBER, lw=1.6, rad=0.07, zorder=4)
    ax.text(8.71, 5.815, "Worst-Case Union", ha="center", va="center", fontsize=9.6, fontweight="bold", color=C_BLACK, zorder=8)

    _arrow(ax, (9.77, y_top_mid), (10.23, y_top_mid), lw=2.2)

    # 4. Miscalibrated or Over-Wide Bands (Sharp #000000 rectangular output frame)
    ax.text(
        11.54, y_top_hdr, "Miscalibrated / Bloated Bands", ha="center", va="center", fontsize=12.1, fontweight="bold", color=C_BLACK
    )
    _rbox_solid(ax, 10.27, 5.56, 2.54, 0.94, ec=C_BLACK, fc="#FFFFFF", lw=2.3, rad=0.04, zorder=3)
    ax_bad = _add_axes_in(fig, 10.35, 5.78, 2.38, 0.65, zorder=5)
    t_all = np.linspace(0.4, 10.0, 80)
    y_base = 0.25 + 0.72 * np.exp(-0.5 * ((t_all - 3.6) / 2.2) ** 2) + 0.18 * (t_all > 3.6) * np.exp(-(t_all - 3.6) / 6.0)
    m_fut = t_all >= 3.4
    tf = t_all[m_fut]
    yf = y_base[m_fut]
    w_union = 0.10 + 0.38 * ((tf - 3.4) / 6.6) ** 0.75
    w_argmax = 0.06 + 0.11 * ((tf - 3.4) / 6.6) ** 0.70
    ax_bad.fill_between(tf, yf - w_union, yf + w_union, color="#CBD5E1", alpha=0.72, zorder=1)
    ax_bad.plot(tf, yf + w_union, color="#64748B", lw=1.1, ls="--", zorder=2)
    ax_bad.plot(tf, yf - w_union, color="#64748B", lw=1.1, ls="--", zorder=2)
    ax_bad.fill_between(tf, yf - w_argmax, yf + w_argmax, color=C_CORAL, alpha=0.45, zorder=3)
    ax_bad.plot(t_all[~m_fut], y_base[~m_fut], color=C_BLUE, lw=1.8, zorder=4)
    missed_t = np.array([5.2, 7.1, 8.9])
    missed_y = np.interp(missed_t, tf, yf) + np.array([0.22, 0.27, 0.29])
    ax_bad.scatter(missed_t, missed_y, s=18, color=C_CORAL, edgecolor=C_BLACK, lw=0.6, zorder=5)
    ax_bad.axvline(3.4, color=C_SLATE, lw=1.2, ls=(0, (2.8, 1.8)), zorder=4)
    ax_bad.set_xlim(0.2, 10.1)
    ax_bad.set_ylim(-0.02, 1.38)
    for sp in ("top", "right"):
        ax_bad.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax_bad.spines[sp].set_color(C_SLATE)
        ax_bad.spines[sp].set_linewidth(0.85)
    ax_bad.set_xticks([])
    ax_bad.set_yticks([])
    ax.text(
        11.54,
        5.66,
        "SLSN 53% (<68%)  |  Union 1.5x–2.6x",
        ha="center",
        va="center",
        fontsize=9.1,
        fontweight="bold",
        color=C_CORAL,
        zorder=8,
    )

    # 3 Top Bottleneck Callout Boxes (Phase-locked dark-slate dashed frames + bespoke icons + 1-line crisp copy)
    bn_y, bn_h = 4.59, 0.75
    bn_specs = [
        (
            0.34,
            4.08,
            ((2.76, 5.41), (3.04, 5.95)),
            "bn_misroute",
            "Misrouted Rare Classes",
            "Argmax error routes SLSN / TDE to SN Ia (53% vs. 68%)",
        ),
        (
            4.58,
            4.08,
            ((6.18, 5.41), (6.46, 5.95)),
            "bn_covgap",
            "Probability-Conditioning Gap",
            r"Reweighting by $p_c(\mathbf{x}_0)$ leaves $\mathrm{Cov}(\mathbf{1}\{Z{=}c\}, M \mid X) > 0$",
        ),
        (
            8.82,
            4.04,
            ((9.70, 5.41), (9.98, 5.95)),
            "bn_width",
            "Conservative Width Penalty",
            "Unions ignore posterior shape, inflating width 1.5x–2.6x",
        ),
    ]
    for bx, bw, (p0, p1), ic_key, title, desc in bn_specs:
        _rbox_phase_locked_dashed(
            ax, bx, bn_y, bw, bn_h, ec=C_INNER_DASH, lw=2.05, rad=0.15, target_period=0.19, dash_frac=0.60, zorder=3
        )
        _dashed_callout_arrow(ax, p0, p1, color=C_BLACK, lw=2.0, n_dashes=4, zorder=6)
        _place_icon_in(fig, icons.get(ic_key), bx + 0.09, bn_y + 0.06, 0.68, 0.63)
        ax.text(bx + 0.82, bn_y + 0.50, title, ha="left", va="center", fontsize=11.3, fontweight="bold", color=C_BLACK, zorder=8)
        ax.text(bx + 0.82, bn_y + 0.22, desc, ha="left", va="center", fontsize=9.4, color=C_TEXT, zorder=8)

    # =========================================================================
    # BOTTOM BAND: Proposed Framework: GAMUT (Dual-Weighted Conformal Calibration)
    # =========================================================================
    ax.text(
        FIG_W / 2.0,
        4.16,
        "Proposed Framework: GAMUT (Dual-Weighted Conformal Calibration)",
        ha="center",
        va="center",
        fontsize=14.5,
        fontweight="bold",
        color=C_BLACK,
    )
    _rbox_phase_locked_dashed(
        ax, 0.18, 0.14, 12.84, 3.86, ec=C_OUTER_DASH, lw=2.05, rad=0.22, target_period=0.23, dash_frac=0.61, zorder=1
    )

    st_y, st_h = 0.28, 3.58
    s1_x, s1_w = 0.34, 4.24
    s2_x, s2_w = 4.86, 3.22
    s3_x, s3_w = 8.36, 4.50

    # -------------------------------------------------------------------------
    # STAGE 1 (C1): Hypothesis-Conditional Forecaster (FULLY CLOSED CARD!)
    # -------------------------------------------------------------------------
    _rbox_solid(ax, s1_x, st_y, s1_w, st_h, ec=C_STAGE_GRAY, fc="#FFFFFF", lw=2.25, rad=0.20, zorder=2)
    ax.text(
        s1_x + s1_w / 2.0,
        3.56,
        "Stage 1 (C1)\nHypothesis-Conditional Forecaster",
        ha="center",
        va="center",
        fontsize=12.0,
        fontweight="bold",
        color=C_BLACK,
        linespacing=1.08,
        zorder=8,
    )

    # Left inner dashed box: Prefix & Survey Inputs
    _rbox_phase_locked_dashed(
        ax, 0.48, 0.68, 1.80, 2.52, ec=C_INNER_DASH, lw=2.0, rad=0.14, target_period=0.185, dash_frac=0.60, zorder=3
    )
    ax.text(1.38, 3.01, "Prefix & Survey Inputs", ha="center", va="center", fontsize=10.5, fontweight="bold", color=C_BLACK, zorder=8)

    # Item 1: Mini g,r photometry plot + label
    ax_in_lc = _add_axes_in(fig, 0.57, 2.34, 0.56, 0.44, zorder=5)
    ax_in_lc.scatter([1, 2.2, 3.4, 4.5], [0.25, 0.58, 0.80, 0.90], s=12, color=C_BLUE, zorder=3)
    ax_in_lc.scatter([1.6, 2.9, 4.0], [0.18, 0.48, 0.72], s=12, color=C_CORAL, zorder=3)
    ax_in_lc.axvline(4.9, color=C_SLATE, lw=1.0, ls="--")
    ax_in_lc.set_xlim(0.4, 5.6)
    ax_in_lc.set_ylim(0.05, 1.05)
    for sp in ("top", "right"):
        ax_in_lc.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax_in_lc.spines[sp].set_color(C_SLATE)
        ax_in_lc.spines[sp].set_linewidth(0.85)
    ax_in_lc.set_xticks([])
    ax_in_lc.set_yticks([])
    ax.text(1.69, 2.56, "Early g, r\n" + r"Prefix ($t \leq h$)", ha="center", va="center", fontsize=9.2, color=C_TEXT, linespacing=1.06, zorder=8)

    # Item 2: Host Galaxy & Catalogue Context
    _place_icon_in(fig, icons.get("host_galaxy"), 0.58, 1.54, 0.56, 0.54)
    ax.text(1.69, 1.81, "Host Galaxy &\nSurvey Context", ha="center", va="center", fontsize=9.2, color=C_TEXT, linespacing=1.06, zorder=8)

    # Item 3: Horizon Cell b (Lead l)
    cell_x0, cell_y0, cell_w, cell_h = 0.58, 1.00, 0.11, 0.24
    for idx_c, fc_cell in enumerate([C_PALE_GRAY, C_PALE_BLUE, C_TEAL, C_PALE_BLUE, C_PALE_GRAY]):
        ax.add_patch(
            Rectangle((cell_x0 + idx_c * cell_w, cell_y0), cell_w, cell_h, facecolor=fc_cell, edgecolor=C_SLATE, lw=1.2, zorder=5)
        )
    ax.text(0.855, 0.84, r"Cell $b$", ha="center", va="center", fontsize=8.5, fontweight="bold", color=C_TEAL, zorder=8)
    ax.text(1.70, 1.06, "Adaptive Cell\n" + r"Lead $\ell \in b$", ha="center", va="center", fontsize=9.2, color=C_TEXT, linespacing=1.06, zorder=8)

    _arrow(ax, (2.31, 1.94), (2.53, 1.94), lw=2.0, ms=10.5)

    # Right inner dashed box: All-Hypothesis Query (K = 6)
    _rbox_phase_locked_dashed(
        ax, 2.56, 0.68, 1.88, 2.52, ec=C_INNER_DASH, lw=2.0, rad=0.14, target_period=0.185, dash_frac=0.60, zorder=3
    )
    ax.text(3.50, 3.01, r"All-Hypothesis Query ($K{=}6$)", ha="center", va="center", fontsize=10.4, fontweight="bold", color=C_BLACK, zorder=8)

    # Top operator pill inside All-Hypothesis Query: Shared Quantile Trees
    _rbox_solid(ax, 2.66, 2.08, 1.68, 0.76, ec=C_BLACK, fc="#FFFFFF", lw=2.15, rad=0.12, zorder=4)
    _draw_vector_tree(ax, cx=3.02, cy=2.46, w=0.56, h=0.48, multi_color=True)
    ax.text(
        3.82,
        2.58,
        "Quantile Trees",
        ha="center",
        va="center",
        fontsize=9.5,
        fontweight="bold",
        color=C_BLACK,
        zorder=8,
    )
    ax.text(
        3.82,
        2.28,
        r"$\hat{\mu}_c(\mathbf{x}),\, \hat{\sigma}_c(\mathbf{x})$",
        ha="center",
        va="center",
        fontsize=9.1,
        color=C_TEXT,
        zorder=8,
    )

    _arrow(ax, (3.50, 2.04), (3.50, 1.79), lw=1.95, ms=10.0)

    # Bottom smooth 6-hypothesis KDE density mixture plot + LOO formula
    ax_kde = _add_axes_in(fig, 2.68, 1.15, 1.64, 0.58, zorder=5)
    yk = np.linspace(-3.2, 3.6, 160)
    kde_specs = [
        (-0.55, 0.52, 1.00, C_BLUE),
        (-0.15, 0.68, 0.84, C_TEAL),
        (0.45, 0.95, 0.72, C_AMBER),
        (1.05, 1.15, 0.64, C_CORAL),
    ]
    for mu_k, sig_k, amp_k, col_k in kde_specs:
        dens = amp_k * np.exp(-0.5 * ((yk - mu_k) / sig_k) ** 2)
        ax_kde.fill_between(yk, 0.0, dens, color=col_k, alpha=0.22)
        ax_kde.plot(yk, dens, color=col_k, lw=1.65)
    ax_kde.axhline(0.0, color=C_SLATE, lw=1.0)
    ax_kde.set_xlim(-3.2, 3.6)
    ax_kde.set_ylim(0.0, 1.12)
    ax_kde.axis("off")

    ax.text(
        3.50,
        0.92,
        "LOO Residual Laws\n" + r"$\hat{f}_c(y \mid \mathbf{x}) = \hat{g}_{c,b}(\cdot)/\hat{\sigma}_c(\mathbf{x})$",
        ha="center",
        va="center",
        fontsize=9.2,
        color=C_TEXT,
        linespacing=1.06,
        zorder=8,
    )

    ax.text(
        s1_x + s1_w / 2.0,
        0.45,
        r"Cross-Class Cadence Borrowing + LOO Densities ($K = 6$)",
        ha="center",
        va="center",
        fontsize=11.0,
        fontweight="bold",
        color=C_BLACK,
        zorder=8,
    )

    # Inter-stage arrow C1 -> C2
    _arrow(ax, (s1_x + s1_w + 0.03, 2.04), (s2_x - 0.03, 2.04), lw=2.3, ms=12.5)

    # -------------------------------------------------------------------------
    # STAGE 2 (C2): Calibrated Membership (SEPARATE FULLY CLOSED CARD!)
    # -------------------------------------------------------------------------
    _rbox_solid(ax, s2_x, st_y, s2_w, st_h, ec=C_STAGE_GRAY, fc="#FFFFFF", lw=2.25, rad=0.20, zorder=2)
    ax.text(
        s2_x + s2_w / 2.0,
        3.56,
        "Stage 2 (C2)\nCalibrated Membership",
        ha="center",
        va="center",
        fontsize=12.0,
        fontweight="bold",
        color=C_BLACK,
        linespacing=1.08,
        zorder=8,
    )

    # Top operator box: Raw Type Classifier
    _rbox_solid(ax, 5.04, 2.16, 2.86, 1.02, ec=C_BLACK, fc="#FFFFFF", lw=2.4, rad=0.15, zorder=3)
    ax.text(6.47, 2.98, "Raw Type Classifier", ha="center", va="center", fontsize=10.8, fontweight="bold", color=C_BLACK, zorder=8)
    ax_raw_p = _add_axes_in(fig, 5.16, 2.26, 1.30, 0.56, zorder=5)
    raw_vals = [0.80, 0.10, 0.04, 0.03, 0.02, 0.01]
    ax_raw_p.bar(np.arange(6), raw_vals, width=0.72, color=cols_6, edgecolor=C_SLATE, linewidth=0.9)
    ax_raw_p.set_xlim(-0.6, 5.6)
    ax_raw_p.set_ylim(0.0, 0.90)
    for sp in ("top", "right"):
        ax_raw_p.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax_raw_p.spines[sp].set_color(C_SLATE)
        ax_raw_p.spines[sp].set_linewidth(0.85)
    ax_raw_p.set_xticks([])
    ax_raw_p.set_yticks([])
    ax.text(
        7.19,
        2.54,
        "Over-Confident\n" + r"Scores $\tilde{p}_c(\mathbf{x}_0)$",
        ha="center",
        va="center",
        fontsize=9.6,
        color=C_TEXT,
        linespacing=1.08,
        zorder=8,
    )

    _arrow(ax, (6.12, 2.11), (6.12, 1.77), lw=2.05, ms=11.0)
    ax.text(6.92, 1.94, "NLL Fit (T > 0)", ha="center", va="center", fontsize=9.3, fontweight="bold", color=C_TEAL, zorder=8)

    # Bottom operator box: Temperature Scaling
    _rbox_solid(ax, 5.04, 0.72, 2.86, 1.02, ec=C_BLACK, fc="#FFFFFF", lw=2.4, rad=0.15, zorder=3)
    ax.text(6.47, 1.54, "Temperature Scaling", ha="center", va="center", fontsize=10.8, fontweight="bold", color=C_BLACK, zorder=8)
    ax_cal_p = _add_axes_in(fig, 5.16, 0.82, 1.30, 0.56, zorder=5)
    cal_vals = [0.46, 0.19, 0.13, 0.10, 0.07, 0.05]
    ax_cal_p.bar(np.arange(6), cal_vals, width=0.72, color=cols_6, edgecolor=C_SLATE, linewidth=0.9)
    ax_cal_p.set_xlim(-0.6, 5.6)
    ax_cal_p.set_ylim(0.0, 0.90)
    for sp in ("top", "right"):
        ax_cal_p.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax_cal_p.spines[sp].set_color(C_SLATE)
        ax_cal_p.spines[sp].set_linewidth(0.85)
    ax_cal_p.set_xticks([])
    ax_cal_p.set_yticks([])
    ax.text(
        7.19,
        1.10,
        "Calibrated\n" + r"$\hat{p}_c \propto \tilde{p}_c(\mathbf{x}_0)^{1/T}$",
        ha="center",
        va="center",
        fontsize=9.6,
        fontweight="bold",
        color=C_BLACK,
        linespacing=1.08,
        zorder=8,
    )

    ax.text(
        s2_x + s2_w / 2.0,
        0.45,
        r"Bayes-Aligned Posteriors $\hat{p}_c(\mathbf{x}_0)$",
        ha="center",
        va="center",
        fontsize=11.0,
        fontweight="bold",
        color=C_BLACK,
        zorder=8,
    )

    # Inter-stage arrow C2 -> C3
    _arrow(ax, (s2_x + s2_w + 0.03, 2.04), (s3_x - 0.03, 2.04), lw=2.3, ms=12.5)

    # -------------------------------------------------------------------------
    # STAGE 3 (C3): Dual-Weighted Level-Set Calibration (FULLY CLOSED CARD!)
    # -------------------------------------------------------------------------
    _rbox_solid(ax, s3_x, st_y, s3_w, st_h, ec=C_STAGE_GRAY, fc="#FFFFFF", lw=2.25, rad=0.20, zorder=2)
    ax.text(
        s3_x + s3_w / 2.0,
        3.56,
        "Stage 3 (C3)\nDual-Weighted Level-Set Calibration",
        ha="center",
        va="center",
        fontsize=12.0,
        fontweight="bold",
        color=C_BLACK,
        linespacing=1.08,
        zorder=8,
    )

    # Left bold #000000 operator box: Threshold-Equalising Solver (crisp vector damping & water-level diagram!)
    _rbox_solid(ax, 8.52, 0.72, 1.98, 2.46, ec=C_BLACK, fc="#FFFFFF", lw=2.45, rad=0.15, zorder=3)
    ax.text(
        9.51,
        2.92,
        "Threshold-Equalising\nSolver",
        ha="center",
        va="center",
        fontsize=10.6,
        fontweight="bold",
        color=C_BLACK,
        linespacing=1.04,
        zorder=8,
    )

    # Crisp vector CRC threshold-equalising graphic (replaces the two mangled AI circular arrow blobs!)
    ax_eq = _add_axes_in(fig, 8.64, 1.84, 1.74, 0.82, zorder=5)
    t_init = np.array([0.84, 0.70, 0.34, 0.44, 0.30, 0.56])
    t_bar = 0.54
    xs_eq = np.arange(6)
    # Ghost initial unequal thresholds + solid equalised bars near t_bar
    ax_eq.bar(xs_eq, t_init, width=0.66, color=cols_6, alpha=0.28, edgecolor=C_SLATE, linewidth=0.7, ls="--", zorder=2)
    t_eq = np.array([0.56, 0.55, 0.53, 0.54, 0.525, 0.545])
    ax_eq.bar(xs_eq, t_eq, width=0.66, color=cols_6, edgecolor=C_SLATE, linewidth=1.0, zorder=3)
    ax_eq.axhline(t_bar, color=C_CORAL, lw=1.6, ls=(0, (3.2, 2.0)), zorder=4)
    # Crisp vector vertical damping arrows showing high common-class thresholds pushed down & low rare thresholds lifted up
    for xi, y_hi in [(0, 0.83), (1, 0.70)]:
        ax_eq.annotate(
            "",
            xy=(xi, 0.57),
            xytext=(xi, y_hi),
            arrowprops=dict(arrowstyle="-|>,head_length=0.28,head_width=0.20", color=C_SLATE, lw=1.35),
            zorder=5,
        )
    for xi, y_lo in [(2, 0.25), (4, 0.22)]:
        ax_eq.annotate(
            "",
            xy=(xi, 0.51),
            xytext=(xi, y_lo),
            arrowprops=dict(arrowstyle="-|>,head_length=0.28,head_width=0.20", color=C_CORAL, lw=1.45),
            zorder=5,
        )
    ax_eq.text(5.45, t_bar + 0.07, r"$\bar{t}$", fontsize=8.8, fontweight="bold", color=C_CORAL, ha="right", va="bottom")
    ax_eq.set_xlim(-0.65, 5.65)
    ax_eq.set_ylim(0.0, 0.96)
    for sp in ("top", "right"):
        ax_eq.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax_eq.spines[sp].set_color(C_SLATE)
        ax_eq.spines[sp].set_linewidth(0.9)
    ax_eq.set_xticks([])
    ax_eq.set_yticks([])

    ax.text(
        9.51,
        1.60,
        r"Equalise CRC $t_c(\mathbf{v}) \rightarrow \bar{t}$",
        ha="center",
        va="center",
        fontsize=9.4,
        fontweight="bold",
        color=C_TEAL,
        zorder=8,
    )
    ax.text(
        9.51,
        1.27,
        r"$v_c \leftarrow v_c\,\mathrm{clip}\!\left((\bar{t}/t_c)^{1/2},\frac{1}{2},2\right)$",
        ha="center",
        va="center",
        fontsize=8.9,
        color=C_TEXT,
        zorder=8,
    )
    ax.text(
        9.51,
        0.94,
        r"$\hat{t}_b = \min_c t_c(\hat{\mathbf{v}}_b)$",
        ha="center",
        va="center",
        fontsize=9.6,
        fontweight="bold",
        color=C_BLACK,
        zorder=8,
    )

    _arrow(ax, (10.54, 1.95), (10.80, 1.95), lw=2.15, ms=11.5)

    # Right sharp #000000 output frame: Oracle-Form Band C(x)
    _rbox_solid(ax, 10.84, 0.72, 1.88, 2.46, ec=C_BLACK, fc="#FFFFFF", lw=2.3, rad=0.04, zorder=3)
    ax.add_patch(Rectangle((10.88, 2.34), 1.80, 0.80, facecolor=C_PALE_AMBER, edgecolor="none", zorder=3.2))
    ax.text(
        11.78,
        2.96,
        r"Oracle-Form Band $C(\mathbf{x})$",
        ha="center",
        va="center",
        fontsize=10.1,
        fontweight="bold",
        color=C_BLACK,
        zorder=8,
    )
    ax.text(
        11.78,
        2.70,
        r"$\{y : s_{\hat{\mathbf{v}}_b}(\mathbf{x}, y) \geq \hat{t}_b\}$",
        ha="center",
        va="center",
        fontsize=9.2,
        color=C_TEXT,
        zorder=8,
    )
    ax.text(
        11.78,
        2.46,
        r"$s_v = \bar{\sigma}\sum_c v_c \hat{p}_c \hat{f}_c(y\mid\mathbf{x})$",
        ha="center",
        va="center",
        fontsize=8.8,
        fontweight="bold",
        color=C_SLATE,
        zorder=8,
    )

    # High-DPI ZTF conformal forecast band plot
    ax_out = _add_axes_in(fig, 10.94, 1.04, 1.68, 1.22, zorder=5)
    ax_out.fill_between(tf, yf - w_union, yf + w_union, color="#E2E8F0", alpha=0.60, zorder=1)
    ax_out.plot(tf, yf + w_union, color="#94A3B8", lw=0.95, ls=":", zorder=2)
    ax_out.plot(tf, yf - w_union, color="#94A3B8", lw=0.95, ls=":", zorder=2)
    w_gamut = 0.085 + 0.19 * ((tf - 3.4) / 6.6) ** 0.72
    ax_out.fill_between(tf, yf - w_gamut, yf + w_gamut, color=C_BLUE, alpha=0.32, zorder=3)
    ax_out.plot(tf, yf + w_gamut, color=C_BLUE, lw=1.45, zorder=4)
    ax_out.plot(tf, yf - w_gamut, color=C_BLUE, lw=1.45, zorder=4)
    ax_out.plot(t_all, y_base, color=C_SLATE, lw=1.65, zorder=4)
    obs_t = np.array([1.1, 2.3, 3.3, 4.6, 5.9, 7.3, 8.8])
    obs_y = np.interp(obs_t, t_all, y_base) + np.array([-0.02, 0.03, -0.01, 0.07, -0.05, 0.09, -0.04])
    ax_out.scatter(obs_t[:3], obs_y[:3], s=15, color=C_SLATE, zorder=5)
    ax_out.scatter(obs_t[3:], obs_y[3:], s=16, color="#FFFFFF", edgecolor=C_BLUE, linewidth=1.3, zorder=5)
    ax_out.axvline(3.4, color=C_SLATE, lw=1.15, ls=(0, (2.6, 1.8)), zorder=4)
    ax_out.text(0.55, 1.18, "ZTF", fontsize=8.0, fontweight="bold", color=C_SLATE)
    ax_out.text(7.55, 1.16, "GAMUT Band", fontsize=7.9, fontweight="bold", color=C_BLUE, ha="center")
    ax_out.set_xlim(0.2, 10.1)
    ax_out.set_ylim(-0.02, 1.35)
    for sp in ("top", "right"):
        ax_out.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax_out.spines[sp].set_color(C_SLATE)
        ax_out.spines[sp].set_linewidth(0.85)
    ax_out.set_xticks([])
    ax_out.set_yticks([])

    ax.text(
        11.78,
        0.87,
        r"Origin $h$  $\rightarrow$  Days Post-Detection",
        ha="center",
        va="center",
        fontsize=8.6,
        fontweight="bold",
        color=C_TEXT,
        zorder=8,
    )

    ax.text(
        s3_x + s3_w / 2.0,
        0.45,
        "100% Strict-Split Class Validity (26.5% Narrower Bands)",
        ha="center",
        va="center",
        fontsize=11.0,
        fontweight="bold",
        color=C_BLACK,
        zorder=8,
    )

    pdf_out = OUT_DIR / "gamut_framework.pdf"
    png_out = OUT_DIR / "gamut_framework.png"
    fig.savefig(
        pdf_out,
        facecolor="#FFFFFF",
        edgecolor="none",
        metadata={"Creator": "", "Producer": "", "Author": "", "Title": ""},
    )
    fig.savefig(png_out, dpi=300, facecolor="#FFFFFF", edgecolor="none")
    plt.close(fig)
    print(f"Saved GAMUT framework -> {pdf_out} and {png_out}")


if __name__ == "__main__":
    build_gamut_framework()
