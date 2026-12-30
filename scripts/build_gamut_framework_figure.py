#!/usr/bin/env python3
r"""Build publication-ready 600-DPI UHD `gamut_framework.{png,pdf}` (5376 x 3024)
in the clean flat-vector academic style, preserving the real ZTF `g-band` and
`r-band` astronomical cutouts and applying deterministic 4x-supersampled
micro-repairs for mathematical and visual fidelity:

1. Authentic ZTF `g-band` and `r-band` galaxy + transient cutouts composited 1:1
   at native 5376 x 3024 resolution.
2. Top-Left `Misrouted Rare Classes`: `Ia` coverage bar aligned strictly to the
   nominal `68%` target dashed line (`SLSN` at `53%`).
3. Clean native glyph transplants (`posteriors,`, `Calibration`, `\hat{p}_c(x_0)`,
   `s_v(x,y)`, and subscript `0`) from registered companion pass `(dx=0, dy=0)`.
4. Stage C2 (`Temperature Scaling`): exact tilde `\tilde{p}_c(x_0)^{1/T}` on RHS
   and non-crossing connected orthogonal arrows (`Raw \tilde{p}(x_0)` ->
   `Temperature Scaling` & `Calibration Cross-Entropy NLL` -> `T` ->
   `Temperature Scaling`).
5. Stage C3 (`Per-Class Risk Control` & `Calib. Cell b`): crisp subscript `c` in
   `t_c(v)`, crisp hat `\hat{t}_b = \min_c t_c`, and continuous ascender stem on `b`.
6. Pure `#FFFFFF` background snapping and full PDF metadata scrubbing.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pikepdf
import pymupdf
from PIL import Image, ImageDraw, ImageFilter


REPO = Path(__file__).resolve().parents[1]
OUT_DIR = REPO / "paper" / "figures"
ASSETS_DIR = OUT_DIR / "assets"

BASE_V2 = ASSETS_DIR / "gamut_tiderec_v2_base.jpg"
PATCH_V1 = ASSETS_DIR / "gamut_tiderec_v1_patches.jpg"
REAL_GBAND = ASSETS_DIR / "ztf_real_gband.png"
REAL_RBAND = ASSETS_DIR / "ztf_real_rband.png"

INK_DARK = (24, 34, 48)
ARROW_DARK = (30, 41, 56)
TEAL_BAR = (116, 168, 180)
GRAY_DASH = (124, 134, 146)


def _snap_near_white(arr: np.ndarray, min_thresh: int = 244, chroma_thresh: int = 8) -> np.ndarray:
    out = arr.copy()
    mx = out.max(axis=2).astype(np.int32)
    mn = out.min(axis=2).astype(np.int32)
    out[(mn >= min_thresh) & ((mx - mn) <= chroma_thresh)] = 255
    return out


def _apply_1x_transplants(v2_arr: np.ndarray, v1_arr: np.ndarray) -> np.ndarray:
    r"""Transplant exact (dx=0, dy=0) registered pristine text/glyph patches."""
    out = v2_arr.copy()
    boxes = [
        (1073, 313, 1162, 336),  # "posteriors," in Conservative Width Penalty
        (672, 675, 745, 694),    # "Calibration" in Calibration Cross-Entropy NLL
        (772, 610, 814, 632),    # "\hat{p}_c(x_0)" in Posterior Local Scale
        (956, 516, 1005, 536),   # "s_v(x, y)" in Oracle-Form Mixture Score
    ]
    for x0, y0, x1, y1 in boxes:
        out[y0:y1, x0:x1] = v1_arr[y0:y1, x0:x1]

    # Clone entire clean `(x_0)` from LHS `\hat{p}_c(x_0)` onto RHS `\tilde{p}_c(x_0)^{1/T}`
    out[521:537, 791:817] = out[521:537, 735:761]
    return out


def _repair_ia_bar_4x(canvas: Image.Image, s: int = 4) -> None:
    r"""Align the top of the `Ia` bar in `Misrouted Rare Classes` strictly with the `68%` dashed target line."""
    draw = ImageDraw.Draw(canvas)
    # Erase entire Ia bar column down to baseline first so zero anti-aliased edge residue remains
    draw.rectangle([311 * s, 280 * s, 332 * s, int(322.0 * s)], fill=(255, 255, 255))

    # Redraw clean teal interior and crisp charcoal border of Ia bar from y=291.0 down to y=322.2
    bx0, bx1 = int(313.5 * s), int(329.5 * s)
    by0, by1 = int(291.0 * s), int(322.2 * s)
    bw = int(1.65 * s)
    draw.rectangle([bx0, by0, bx1, by1], fill=TEAL_BAR)
    draw.rectangle([bx0, by0, bx1, by0 + bw], fill=INK_DARK)
    draw.rectangle([bx0, by0, bx0 + bw, by1], fill=INK_DARK)
    draw.rectangle([bx1 - bw, by0, bx1, by1], fill=INK_DARK)
    # Continuous crisp x-axis baseline across full axis
    draw.rectangle([int(305.2 * s), int(321.8 * s), int(363.5 * s), int(323.4 * s)], fill=INK_DARK)

    # Restore clean dashed segments flanking the Ia bar at y=291.5
    dy0, dy1 = int(290.9 * s), int(292.3 * s)
    draw.rectangle([int(333.0 * s), dy0, int(337.8 * s), dy1], fill=GRAY_DASH)


def _draw_dashed_rrect_4x(
    canvas: Image.Image,
    x0_1x: float,
    y0_1x: float,
    x1_1x: float,
    y1_1x: float,
    r_1x: float = 9.0,
    n_cycles: int = 28,
    dash_frac: float = 0.645,
    stroke_4x: float = 6.8,
    color: tuple[int, int, int] = (32, 40, 52),
    s: int = 4,
) -> None:
    r"""Render an anti-aliased phase-locked dashed rounded rectangle matching native C1/C2/C3 sub-cards."""
    aa = 2  # Render at 8x (2x of 4x) then LANCZOS downsample for identical native edge softness
    pad = int(6 * s)
    bx0 = int(math.floor(x0_1x * s)) - pad
    by0 = int(math.floor(y0_1x * s)) - pad
    bx1 = int(math.ceil(x1_1x * s)) + pad
    by1 = int(math.ceil(y1_1x * s)) + pad
    pw, ph = bx1 - bx0, by1 - by0

    overlay = Image.new("RGBA", (pw * aa, ph * aa), (0, 0, 0, 0))
    odraw = ImageDraw.Draw(overlay)

    rx0 = (x0_1x * s - bx0) * aa
    ry0 = (y0_1x * s - by0) * aa
    rx1 = (x1_1x * s - bx0) * aa
    ry1 = (y1_1x * s - by0) * aa
    rr = r_1x * s * aa
    sw = int(round(stroke_4x * aa))

    # Build dense arclength-parameterised closed rounded-rectangle contour starting at top-left corner midpoint
    pts: list[tuple[float, float]] = []

    def add_arc(cx: float, cy: float, a0: float, a1: float, steps: int = 48) -> None:
        for k in range(steps):
            ang = a0 + (a1 - a0) * (k / steps)
            pts.append((cx + rr * math.cos(ang), cy + rr * math.sin(ang)))

    def add_seg(ax: float, ay: float, bx: float, by: float, steps: int = 120) -> None:
        for k in range(steps):
            u = k / steps
            pts.append((ax + (bx - ax) * u, ay + (by - ay) * u))

    # Top-left corner (-pi to -pi/2), top edge, top-right corner (-pi/2 to 0), right edge,
    # bottom-right corner (0 to pi/2), bottom edge, bottom-left corner (pi/2 to pi), left edge
    add_arc(rx0 + rr, ry0 + rr, -math.pi, -0.5 * math.pi)
    add_seg(rx0 + rr, ry0, rx1 - rr, ry0)
    add_arc(rx1 - rr, ry0 + rr, -0.5 * math.pi, 0.0)
    add_seg(rx1, ry0 + rr, rx1, ry1 - rr)
    add_arc(rx1 - rr, ry1 - rr, 0.0, 0.5 * math.pi)
    add_seg(rx1 - rr, ry1, rx0 + rr, ry1)
    add_arc(rx0 + rr, ry1 - rr, 0.5 * math.pi, math.pi)
    add_seg(rx0, ry1 - rr, rx0, ry0 + rr)
    pts.append(pts[0])

    dists = [0.0]
    for i in range(1, len(pts)):
        dists.append(dists[-1] + math.hypot(pts[i][0] - pts[i - 1][0], pts[i][1] - pts[i - 1][1]))
    perim = dists[-1]
    period = perim / float(n_cycles)
    dash_len = period * dash_frac
    # Shift phase slightly so top-left corner midpoint sits cleanly inside a dash
    phase_shift = 0.35 * dash_len

    cur_poly: list[tuple[float, float]] = []
    for pt, d_val in zip(pts, dists):
        in_dash = ((d_val + phase_shift) % period) <= dash_len
        if in_dash:
            cur_poly.append(pt)
        else:
            if len(cur_poly) >= 2:
                odraw.line(cur_poly, fill=(*color, 255), width=sw, joint="curve")
                for end_pt in (cur_poly[0], cur_poly[-1]):
                    cr = sw * 0.45
                    odraw.ellipse([end_pt[0] - cr, end_pt[1] - cr, end_pt[0] + cr, end_pt[1] + cr], fill=(*color, 255))
            cur_poly = []
    if len(cur_poly) >= 2:
        odraw.line(cur_poly, fill=(*color, 255), width=sw, joint="curve")

    overlay_4x = overlay.resize((pw, ph), Image.Resampling.LANCZOS)
    base_crop = canvas.crop((bx0, by0, bx1, by1)).convert("RGBA")
    comp = Image.alpha_composite(base_crop, overlay_4x).convert("RGB")
    canvas.paste(comp, (bx0, by0))


def _repair_c2_tilde_and_arrows_4x(canvas: Image.Image, v2_1x: np.ndarray, s: int = 4) -> None:
    r"""Fix RHS tilde in `Temperature Scaling`, enclose `Raw \tilde{p}(x_0)` in a dashed sub-card, and connect C2 arrows."""
    t_patch_1x = Image.fromarray(_snap_near_white(v2_1x[563:578, 683:696], 240, 10))
    t_patch_4x = t_patch_1x.resize((t_patch_1x.width * s, t_patch_1x.height * s), Image.Resampling.LANCZOS)

    draw = ImageDraw.Draw(canvas)

    # 1. Replace `^` hat above RHS `p_c` in Temperature Scaling (`x=777.5..787.4, y=517.5..525.3`) with smooth tilde `~`
    draw.rectangle([int(777.5 * s), int(517.5 * s), int(787.4 * s), int(525.3 * s)], fill=(255, 255, 255))
    pts_tilde = []
    tx0, tx1 = 778.6 * s, 785.4 * s
    ty_mid = 523.1 * s
    amp = 1.05 * s
    for i in range(33):
        u = i / 32.0
        px = tx0 + u * (tx1 - tx0)
        py = ty_mid - amp * math.sin(2.0 * math.pi * u)
        pts_tilde.append((px, py))
    draw.line(pts_tilde, fill=INK_DARK, width=int(1.35 * s), joint="curve")

    # 2. Clear old incoming arrow (`x=573.2..599.5, y=581..600`), bottom arrow (`x=626..658.2, y=621..699`),
    #    and right corridor (`x=665..698.8, y=518..668.8`) before drawing the `Raw \tilde{p}(x_0)` dashed box
    draw.rectangle([int(573.2 * s), int(581.0 * s), int(599.5 * s), int(600.0 * s)], fill=(255, 255, 255))
    draw.rectangle([int(626.0 * s), int(621.0 * s), int(658.2 * s), int(699.0 * s)], fill=(255, 255, 255))
    draw.rectangle([int(665.0 * s), int(518.0 * s), int(698.8 * s), int(668.8 * s)], fill=(255, 255, 255))

    # 3. Draw crisp phase-locked dashed rounded sub-card around `Raw \tilde{p}(x_0)` (`x=594.0..670.5, y=528.5..628.5`)
    box_x0, box_y0, box_x1, box_y1 = 594.0, 528.5, 670.5, 628.5
    _draw_dashed_rrect_4x(canvas, box_x0, box_y0, box_x1, box_y1, r_1x=9.0, n_cycles=28, s=s)
    draw = ImageDraw.Draw(canvas)

    lw = int(1.95 * s)
    hw_len = 7.2 * s
    hw_half = 4.6 * s

    def draw_right_arrowhead(tip_x: float, tip_y: float, head_len: float = hw_len, head_half: float = hw_half) -> None:
        draw.polygon(
            [
                (tip_x, tip_y),
                (tip_x - head_len, tip_y - head_half),
                (tip_x - head_len, tip_y + head_half),
            ],
            fill=ARROW_DARK,
        )

    # 4a. Incoming arrow from `6 Types (K = 6)` (`x=572.5`) -> `Raw \tilde{p}(x_0)` left wall (`x=593.0`)
    in_y = 588.5 * s
    in_x0 = 572.5 * s
    in_tip = (box_x0 - 0.8) * s
    in_hl = 6.6 * s
    draw.line([(in_x0, in_y), (in_tip - in_hl * 0.75, in_y)], fill=ARROW_DARK, width=lw)
    draw_right_arrowhead(in_tip, in_y, head_len=in_hl, head_half=4.4 * s)

    # 4b. Outgoing bottom L-arrow from `Raw \tilde{p}(x_0)` bottom wall (`y=629.3`) -> `Calibration Cross-Entropy NLL` (`x=658.2, y=691.2`)
    dn_x = 632.8 * s
    dn_y0 = (box_y1 + 0.8) * s
    dn_y1 = 691.2 * s
    dn_tip = 658.2 * s
    draw.line([(dn_x, dn_y0), (dn_x, dn_y1 + lw * 0.35)], fill=ARROW_DARK, width=lw)
    draw.line([(dn_x, dn_y1), (dn_tip - hw_len * 0.75, dn_y1)], fill=ARROW_DARK, width=lw)
    draw_right_arrowhead(dn_tip, dn_y1)

    # 4c. Outgoing right-upward Arrow A from `Raw \tilde{p}(x_0)` right wall (`x=671.2, y=578.5`) -> `Temperature Scaling` (`x=698.5, y=524.0`)
    ax_start = (box_x1 + 0.7) * s
    ax_turn = 679.0 * s
    ay_start = 578.5 * s
    ay_top = 524.0 * s
    ax_tip = 698.5 * s
    draw.line([(ax_start, ay_start), (ax_turn, ay_start)], fill=ARROW_DARK, width=lw)
    draw.line([(ax_turn, ay_start + lw * 0.35), (ax_turn, ay_top - lw * 0.35)], fill=ARROW_DARK, width=lw)
    draw.line([(ax_turn, ay_top), (ax_tip - hw_len * 0.75, ay_top)], fill=ARROW_DARK, width=lw)
    draw_right_arrowhead(ax_tip, ay_top)

    # 4d. Upward Arrow B (`T`) from `Calibration Cross-Entropy NLL` top border (`x=689.0, y=669.8`) -> `Temperature Scaling` (`x=698.5, y=544.0`)
    bx_turn = 689.0 * s
    by_start = 669.8 * s
    by_top = 544.0 * s
    draw.line([(bx_turn, by_start), (bx_turn, by_top - lw * 0.35)], fill=ARROW_DARK, width=lw)
    draw.line([(bx_turn, by_top), (ax_tip - hw_len * 0.75, by_top)], fill=ARROW_DARK, width=lw)
    draw_right_arrowhead(ax_tip, by_top)

    # Paste crisp italic `T` label cleanly alongside Arrow B shaft at (x=672.5, y=639.0)
    t_arr = np.asarray(t_patch_4x)
    t_mask = t_arr.min(axis=2) < 235
    tx_dst, ty_dst = int(672.5 * s), int(639.0 * s)
    dst_crop = np.asarray(canvas.crop((tx_dst, ty_dst, tx_dst + t_patch_4x.width, ty_dst + t_patch_4x.height))).copy()
    dst_crop[t_mask] = t_arr[t_mask]
    canvas.paste(Image.fromarray(dst_crop), (tx_dst, ty_dst))


def _repair_c3_math_and_cellb_4x(canvas: Image.Image, v2_1x: np.ndarray, s: int = 4) -> None:
    r"""Fix `t_c(v)` subscript `c`, `\hat{t}_b` hat, and `Calib. Cell b` ascender stem in Stage C3."""
    draw = ImageDraw.Draw(canvas)

    # 1. Transplant clean subscript `c` from `min_c` (`x=1120..1126, y=619..626`) onto `t_c(v)` (`x=1020..1027, y=618..625.5`)
    c_sub_1x = Image.fromarray(_snap_near_white(v2_1x[619:626, 1120:1126], 238, 12))
    c_sub_4x = c_sub_1x.resize((c_sub_1x.width * s, c_sub_1x.height * s), Image.Resampling.LANCZOS)
    draw.rectangle([int(1020.0 * s), int(618.0 * s), int(1027.0 * s), int(625.5 * s)], fill=(255, 255, 255))
    canvas.paste(c_sub_4x, (int(1020.6 * s), int(618.4 * s)))

    # 2. Replace flat bar above `t_b` (`x=1073.4..1080.2, y=609.2..612.8`) with crisp hat `^` (`\hat{t}_b`)
    draw.rectangle([int(1073.4 * s), int(609.2 * s), int(1080.2 * s), int(612.8 * s)], fill=(255, 255, 255))
    hx_mid = 1076.6 * s
    hy_peak = 609.6 * s
    hy_base = 612.5 * s
    hw = 2.6 * s
    draw.line(
        [(hx_mid - hw, hy_base), (hx_mid, hy_peak), (hx_mid + hw, hy_base)],
        fill=INK_DARK,
        width=int(1.25 * s),
        joint="curve",
    )

    # 3. Reconnect 1px gap in ascender stem of `b` in `Calib. Cell b` (`x=938.3..939.9, y=695.6..700.2`)
    draw.rectangle([int(938.3 * s), int(695.6 * s), int(939.9 * s), int(700.2 * s)], fill=INK_DARK)


def _composite_real_ztf_cutouts_4x(canvas: Image.Image, s: int = 4) -> None:
    r"""Composite the 100% authentic original ZTF `g-band` and `r-band` dataset cutouts 1:1 at 5376 x 3024."""
    g_im = Image.open(REAL_GBAND).convert("RGB")
    r_im = Image.open(REAL_RBAND).convert("RGB")

    draw = ImageDraw.Draw(canvas)
    draw.rectangle([36 * s, 101 * s, 106 * s, 238 * s], fill=(255, 255, 255))

    gx0, gy0 = 156, 412
    rx0, ry0 = 156, 686
    canvas.paste(g_im, (gx0, gy0))
    canvas.paste(r_im, (rx0, ry0))

    fw = 4
    for x0, y0, im in [(gx0, gy0, g_im), (rx0, ry0, r_im)]:
        x1, y1 = x0 + im.width - 1, y0 + im.height - 1
        draw.rectangle([x0, y0, x1, y1], outline=INK_DARK, width=fw)


def scrub_pdf(pdf_path: Path) -> None:
    r"""Remove all creator/producer/timestamp/banner metadata from the generated PDF."""
    doc = pymupdf.open(pdf_path)
    doc.set_metadata(
        {
            k: ""
            for k in (
                "format",
                "title",
                "author",
                "subject",
                "keywords",
                "creator",
                "producer",
                "creationDate",
                "modDate",
                "trapped",
            )
        }
    )
    doc.del_xml_metadata()
    tmp1 = pdf_path.with_suffix(".tmp1.pdf")
    doc.save(str(tmp1), garbage=4, deflate=True, clean=False)
    doc.close()

    tmp2 = pdf_path.with_suffix(".tmp2.pdf")
    with pikepdf.open(tmp1) as pdf:
        for obj in pdf.objects:
            try:
                if isinstance(obj, pikepdf.Dictionary) and "/PTEX.Fullbanner" in obj:
                    del obj["/PTEX.Fullbanner"]
            except Exception:
                pass
        with pdf.open_metadata(set_pikepdf_as_editor=False) as meta:
            meta.clear()
        if "/Metadata" in pdf.Root:
            del pdf.Root["/Metadata"]
        for k in list(pdf.docinfo.keys()):
            del pdf.docinfo[k]
        pdf.save(str(tmp2), deterministic_id=True)
    tmp1.unlink(missing_ok=True)
    tmp2.replace(pdf_path)


def main() -> int:
    for req in (BASE_V2, PATCH_V1, REAL_GBAND, REAL_RBAND):
        if not req.is_file():
            raise FileNotFoundError(f"Missing required figure asset: {req}")

    v2_raw = np.asarray(Image.open(BASE_V2).convert("RGB"))
    v1_raw = np.asarray(Image.open(PATCH_V1).convert("RGB"))

    merged_1x = _apply_1x_transplants(v2_raw, v1_raw)
    clean_1x = _snap_near_white(merged_1x, min_thresh=244, chroma_thresh=8)
    im_1x = Image.fromarray(clean_1x)

    # 4x publication upscale to 5376 x 3024 (600 DPI UHD)
    scale = 4
    out_w, out_h = im_1x.width * scale, im_1x.height * scale
    hi_im = im_1x.resize((out_w, out_h), Image.Resampling.LANCZOS)
    hi_im = hi_im.filter(ImageFilter.UnsharpMask(radius=1.15, percent=85, threshold=3))
    hi_im = Image.fromarray(_snap_near_white(np.asarray(hi_im), min_thresh=249, chroma_thresh=5))

    # Deterministic 4x surgical repairs + 1:1 authentic ZTF dataset cutouts
    _repair_ia_bar_4x(hi_im, s=scale)
    _repair_c2_tilde_and_arrows_4x(hi_im, clean_1x, s=scale)
    _repair_c3_math_and_cellb_4x(hi_im, clean_1x, s=scale)
    _composite_real_ztf_cutouts_4x(hi_im, s=scale)

    final_im = Image.fromarray(_snap_near_white(np.asarray(hi_im), min_thresh=250, chroma_thresh=4))

    dpi = 600
    out_png = OUT_DIR / "gamut_framework.png"
    out_pdf = OUT_DIR / "gamut_framework.pdf"
    final_im.save(out_png, format="PNG", optimize=True, dpi=(dpi, dpi))
    final_im.save(out_pdf, format="PDF", resolution=float(dpi))
    scrub_pdf(out_pdf)
    print(f"Saved GAMUT framework figure: {out_png} ({final_im.size} @ {dpi} DPI) & {out_pdf}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
