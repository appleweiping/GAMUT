#!/usr/bin/env python3
r"""Surgical 300-DPI super-resolution & pure-white VERIAS-style polisher for GAMUT framework figure
(paper/figures/gamut_framework.{png,pdf}, 2688 x 1512 px, exact 2x of 1344 x 756).

Fixes every 400%-zoom micro-detail on paper/figures/gamut_full_v3_base.png:
1. Shifts Bottom Band title up cleanly on pure #FFFFFF white and redraws a complete, uniform,
   integer-period phase-locked rounded gray (#7A828C) Bottom Outer Dashed Frame enclosing Stages 1-3.
2. Harmonizes the 5 Stage 1-3 inner dashed sub-box borders on pure #FFFFFF white (with strict arrow-clearance
   protection so zero inter-box arrows are touched and zero double-dashes remain).
3. Polishes 'Prefix & Survey Inputs' (capital 'I'), Stage 2 formulas \tilde{p}_c(x_0) and
   \hat{p}_c(x_0) \propto \tilde{p}_c(x_0)^{1/T}, Stage 3 \bar{t}, and C3 score equation s_v(x, y).
"""

from __future__ import annotations

import io
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageFilter
import pikepdf
import pymupdf


REPO = Path(__file__).resolve().parents[1]
OUT_DIR = REPO / "paper" / "figures"
BASE_PLATE = OUT_DIR / "gamut_full_v3_base.png"

C_INK = "#111827"
C_DARK_DASH = "#1E293B"
C_OUTER_DASH = "#7A828C"
C_TERRA = "#B85D48"


def scrub_pdf(pdf_path: Path) -> None:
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


def preclean_raw_plate(raw: np.ndarray) -> np.ndarray:
    arr = raw.copy()

    # Snap near-white JPEG grain to pure #FFFFFF
    mx = arr.max(axis=2).astype(np.int32)
    mn = arr.min(axis=2).astype(np.int32)
    arr[(mn >= 248) & ((mx - mn) <= 4)] = 255

    # 1. Shift 'Proposed Framework: GAMUT (Dual-Weighted Conformal Calibration)' up by 16 px on pure white
    title_patch = arr[412:436, 320:1025].copy()
    arr[412:436, 320:1025] = 255
    arr[396:420, 320:1025] = title_patch

    # 2. Completely erase the partial Bottom Outer Dashed Frame outside the 3 Stage solid boxes (x=42..1302, y=446..720)
    arr[444:745, 0:41] = 255
    arr[444:745, 1303:1344] = 255
    arr[721:748, 0:1344] = 255

    # 3. Erase the thin 1px raster dashed borders of the 5 Stage 1-3 inner sub-boxes on pure #FFFFFF white,
    #    protecting the 3 inter-box arrow corridors so not a single arrow pixel is touched!
    yy, xx = np.mgrid[0:arr.shape[0], 0:arr.shape[1]]
    arrow_keep = (
        ((xx >= 253) & (xx <= 284) & (yy >= 578) & (yy <= 612))   # S1L -> S1R arrow
        | ((xx >= 655) & (xx <= 685) & (yy >= 579) & (yy <= 611)) # S2Top -> S2Bot arrow & label
        | ((xx >= 1058) & (xx <= 1085) & (yy >= 580) & (yy <= 615)) # S3L -> S3R arrow
    )
    inner_raw_boxes = [
        (55.8, 503.5, 252.0, 686.5, 9.5),   # S1 Left
        (285.5, 503.5, 482.0, 686.5, 9.5),  # S1 Right
        (547.5, 503.5, 795.5, 578.5, 9.5),  # S2 Top
        (547.5, 612.0, 795.5, 686.5, 9.5),  # S2 Bottom
        (861.0, 503.5, 1057.0, 686.5, 9.5), # S3 Left
    ]
    for x0, y0, x1, y1, r_px in inner_raw_boxes:
        cx, cy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
        hx = max(1.0, 0.5 * (x1 - x0) - r_px)
        hy = max(1.0, 0.5 * (y1 - y0) - r_px)
        qx = np.abs(xx - cx) - hx
        qy = np.abs(yy - cy) - hy
        sdf = np.hypot(np.maximum(qx, 0.0), np.maximum(qy, 0.0)) + np.minimum(np.maximum(qx, qy), 0.0) - r_px
        band = (np.abs(sdf) <= 3.2) & (~arrow_keep)
        arr[band] = 255

    # 4. Erase 'Prefix & Survey inputs' header (raw x=85..222, y=513..528) to fix lowercase 'i' -> 'Inputs'
    arr[513:528, 85:222] = 255

    # 5. Erase Stage 2 formulas \tilde{p}_c(x_0) and \hat{p}_c(x_0) \propto \tilde{p}_c(x_0)^{1/T}
    arr[541:563, 676:725] = 255
    arr[649:671, 674:790] = 255

    # 6. Erase Stage 3 Left tiny terracotta \bar{t} right of threshold dashed line (preserve dashed line x<=1034)
    arr[583:600, 1035:1048] = 255

    # 7. Erase Stage 3 Right C3 score formula s_v(x, y) = ... strictly inside box (1090..1287) and above 'Origin h' (y>=575)
    arr[533:573, 1095:1282] = 255

    return arr


def draw_phase_locked_dashed_rbox(
    ax: plt.Axes,
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    r_px: float,
    ec: str,
    lw_pt: float,
    target_period_px: float,
    dash_frac: float = 0.60,
    zorder: int = 6,
) -> None:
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

    n_dashes = max(8, int(round(perim / target_period_px)))
    period = perim / n_dashes
    dash_len = period * dash_frac
    s_offset = 0.5 * arc_len - 0.5 * dash_len

    for i in range(n_dashes):
        s0 = s_offset + i * period
        s1 = s0 + dash_len
        n_pts = max(6, int(math.ceil(dash_len / 2.0)) + 1)
        pts = [point_at_s(s0 + (s1 - s0) * (k / (n_pts - 1))) for k in range(n_pts)]
        ax.plot(
            [p[0] for p in pts],
            [p[1] for p in pts],
            color=ec,
            linewidth=lw_pt,
            solid_capstyle="round",
            solid_joinstyle="round",
            zorder=zorder,
        )


def main() -> int:
    W, H = 2688, 1512
    dpi = 300.0

    plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial", "Helvetica"]
    plt.rcParams["mathtext.fontset"] = "stixsans"
    plt.rcParams["pdf.fonttype"] = 42
    plt.rcParams["ps.fonttype"] = 42

    raw_im = Image.open(BASE_PLATE).convert("RGB")
    rw, rh = raw_im.size  # 1344 x 756
    S = W / float(rw)     # exact 2.0

    cleaned = preclean_raw_plate(np.array(raw_im))
    up_im = Image.fromarray(cleaned).resize((W, H), Image.Resampling.LANCZOS)
    up_im = up_im.filter(ImageFilter.UnsharpMask(radius=1.05, percent=88, threshold=3))
    canvas = np.array(up_im, dtype=np.uint8)
    mx_u = canvas.max(axis=2).astype(np.int32)
    mn_u = canvas.min(axis=2).astype(np.int32)
    canvas[(mn_u >= 250) & ((mx_u - mn_u) <= 4)] = 255

    def m_pt(xr: float, yr: float) -> tuple[float, float]:
        return (xr * S, yr * S)

    def pt(px: float) -> float:
        return px * 72.0 / dpi

    fig = plt.figure(figsize=(W / dpi, H / dpi), dpi=dpi, facecolor="#FFFFFF")
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0], frameon=False, facecolor="#FFFFFF")
    ax.set_xlim(0.0, float(W))
    ax.set_ylim(float(H), 0.0)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.imshow(canvas, extent=(0.0, float(W), float(H), 0.0), interpolation="antialiased", zorder=1)

    # 1. Complete uniform Bottom Outer Gray Dashed Frame matching Top Outer Frame (raw x=27.5..1316.5)
    draw_phase_locked_dashed_rbox(
        ax,
        27.5 * S,
        433.0 * S,
        1316.5 * S,
        732.5 * S,
        r_px=14.0 * S,
        ec=C_OUTER_DASH,
        lw_pt=pt(3.3),
        target_period_px=24.0,
        dash_frac=0.58,
        zorder=5,
    )

    # 2. Crisp uniform charcoal dashed borders on all 5 Stage 1-3 inner sub-boxes
    inner_raw_boxes = [
        (55.8, 503.5, 252.0, 686.5, 9.5),
        (285.5, 503.5, 482.0, 686.5, 9.5),
        (547.5, 503.5, 795.5, 578.5, 9.5),
        (547.5, 612.0, 795.5, 686.5, 9.5),
        (861.0, 503.5, 1057.0, 686.5, 9.5),
    ]
    for x0, y0, x1, y1, r_raw in inner_raw_boxes:
        draw_phase_locked_dashed_rbox(
            ax,
            x0 * S,
            y0 * S,
            x1 * S,
            y1 * S,
            r_px=r_raw * S,
            ec=C_DARK_DASH,
            lw_pt=pt(3.0),
            target_period_px=21.0,
            dash_frac=0.58,
            zorder=6,
        )

    # 3. Crisp 'Prefix & Survey Inputs' header (capital 'I')
    ax.text(
        *m_pt(153.5, 520.2),
        "Prefix & Survey Inputs",
        fontsize=pt(24.0),
        fontweight="bold",
        family="sans-serif",
        color=C_INK,
        ha="center",
        va="center",
        zorder=9,
    )

    # 4. Stage 2 crisp formulas
    ax.text(*m_pt(698.0, 552.0), r"$\tilde{p}_c(x_0)$", fontsize=pt(27.5), color=C_INK, ha="center", va="center", zorder=9)
    ax.text(
        *m_pt(739.0, 659.5),
        r"$\hat{p}_c(x_0) \propto \tilde{p}_c(x_0)^{1/T}$",
        fontsize=pt(26.5),
        color=C_INK,
        ha="center",
        va="center",
        zorder=9,
    )

    # 5. Stage 3 Left terracotta \bar{t} & Stage 3 Right C3 score equation
    ax.text(*m_pt(1041.0, 591.5), r"$\bar{t}$", fontsize=pt(25.0), color=C_TERRA, ha="center", va="center", zorder=9)
    ax.text(
        *m_pt(1188.5, 551.5),
        r"$s_v(x, y) = \sum_{c} v_c\,\hat{p}_c(x_0)\,\hat{f}_c(y \mid x)$",
        fontsize=pt(25.5),
        color=C_INK,
        ha="center",
        va="center",
        zorder=9,
    )

    out_png = OUT_DIR / "gamut_framework.png"
    out_pdf = OUT_DIR / "gamut_framework.pdf"

    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=dpi, facecolor="#FFFFFF", edgecolor="none", pil_kwargs={"pnginfo": None})
    buf.seek(0)
    final_im = Image.open(buf).convert("RGB")
    if final_im.size != (W, H):
        final_im = final_im.resize((W, H), Image.Resampling.LANCZOS)
    Image.fromarray(np.asarray(final_im)).save(out_png, format="PNG", optimize=True)

    fig.savefig(
        out_pdf,
        format="pdf",
        dpi=dpi,
        facecolor="#FFFFFF",
        edgecolor="none",
        metadata={"Creator": None, "Producer": None, "Title": None, "Author": None, "CreationDate": None},
    )
    plt.close(fig)
    scrub_pdf(out_pdf)
    print(f"[SAVED PURE-WHITE GAMUT] {out_png} ({W}x{H}) & {out_pdf}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
