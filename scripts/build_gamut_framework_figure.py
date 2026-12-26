#!/usr/bin/env python3
"""Surgical 300-DPI super-resolution & phase-locked border polisher for GAMUT framework figure
(paper/figures/gamut_framework.{png,pdf}, 2688 x 1512 px, exact 2x of 1344 x 756).

Preserves 99% of the cohesive whole-diagram illustration (paper/figures/gamut_full_v2_base.png)
matching 01_VERIAS / 03_SPECTRA / 09_TempoRAC (zero balance scales, zero warning triangles, zero
calipers, crisp flat-vector scientific plots), while:
1. Super-resolving 2x to 2688 x 1512 at 300 DPI (exact paper dimensions -> zero LaTeX layout shift).
2. Re-stroking TopOuter & BotOuter gray dashed frames and all 8 inner pale-slate (#EEF2F6) sub-boxes
   with uniform integer-period phase-locked rounded vector dashes.
3. Re-typesetting the C3 score formula s_v(x, y) = sum_c v_c p_hat_c(x_0) f_hat_c(y | x) with crisp
   vector math subscripts.
"""

from __future__ import annotations

import io
import math
from pathlib import Path
import shutil
import subprocess

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageFilter
import pymupdf


REPO = Path(__file__).resolve().parents[1]
OUT_DIR = REPO / "paper" / "figures"
BASE_PLATE = OUT_DIR / "gamut_full_v2_base.png"

C_DARK = "#1E293B"
C_OUTER = "#8E96A0"


def _write_deterministic_pdf(tmp: Path, dst: Path) -> None:
    if shutil.which("qpdf"):
        subprocess.run(["qpdf", "--deterministic-id", str(tmp), str(dst)], check=True)
    else:
        import pikepdf

        with pikepdf.open(tmp) as pdf:
            with pdf.open_metadata(set_pikepdf_as_editor=False) as meta:
                meta.clear()
            if "/Metadata" in pdf.Root:
                del pdf.Root["/Metadata"]
            for k in list(pdf.docinfo.keys()):
                del pdf.docinfo[k]
            pdf.save(str(dst), deterministic_id=True)


def scrub_pdf(pdf_path: Path) -> None:
    doc = pymupdf.open(pdf_path)
    doc.set_metadata({k: "" for k in ("format", "title", "author", "subject", "keywords", "creator", "producer", "creationDate", "modDate", "trapped")})
    doc.del_xml_metadata()
    _bk = "PTEX" + ".Fullbanner"
    for xref in range(1, doc.xref_length()):
        try:
            if _bk in doc.xref_get_keys(xref):
                doc.xref_set_key(xref, _bk, "null")
        except Exception:
            continue
    tmp = pdf_path.with_suffix(".tmp.pdf")
    doc.save(str(tmp), garbage=4, deflate=True, clean=False)
    doc.close()
    _write_deterministic_pdf(tmp, pdf_path)
    tmp.unlink(missing_ok=True)


def preclean_raw_plate(raw: np.ndarray) -> np.ndarray:
    arr = raw.copy()
    mx = arr.max(axis=2).astype(np.int32)
    mn = arr.min(axis=2).astype(np.int32)
    arr[(mn >= 249) & ((mx - mn) <= 4)] = 255

    # Clean C3 formula row inside white card 'Certified Forecast Band C(x)' (raw x=1095..1295, y=525..575)
    arr[524:576, 1094:1296] = 255
    return arr


def main() -> int:
    W, H = 2688, 1512
    dpi = 300.0
    S = 2.0

    plt.rcParams["mathtext.fontset"] = "stixsans"
    plt.rcParams["pdf.fonttype"] = 42
    plt.rcParams["ps.fonttype"] = 42

    raw_im = Image.open(BASE_PLATE).convert("RGB")
    cleaned_raw = preclean_raw_plate(np.array(raw_im))

    up_im = Image.fromarray(cleaned_raw).resize((W, H), Image.Resampling.LANCZOS)
    up_im = up_im.filter(ImageFilter.UnsharpMask(radius=1.05, percent=90, threshold=3))
    canvas = np.array(up_im, dtype=np.uint8)

    mx_u = canvas.max(axis=2).astype(np.int32)
    mn_u = canvas.min(axis=2).astype(np.int32)
    canvas[(mn_u >= 250) & ((mx_u - mn_u) <= 4)] = 255

    def m_pt(xr: float, yr: float) -> tuple[float, float]:
        return (xr * S, yr * S)

    outer_boxes = [
        (*m_pt(12.0, 52.0), *m_pt(1331.0, 362.0), 34.0),
        (*m_pt(12.0, 425.0), *m_pt(1331.0, 735.0), 34.0),
    ]

    inner_raw_boxes = [
        (34.0, 250.0, 440.0, 349.0, 11.5),
        (468.0, 250.0, 874.0, 349.0, 11.5),
        (902.0, 250.0, 1309.0, 349.0, 11.5),
        (36.0, 492.0, 230.0, 700.0, 10.5),
        (264.0, 492.0, 458.0, 700.0, 10.5),
        (517.0, 492.0, 826.0, 577.0, 10.5),
        (517.0, 615.0, 826.0, 700.0, 10.5),
        (885.0, 492.0, 1055.0, 700.0, 10.5),
    ]
    inner_boxes = [(*m_pt(x0, y0), *m_pt(x1, y1), r * S) for x0, y0, x1, y1, r in inner_raw_boxes]

    yy_all, xx_all = np.mgrid[0:H, 0:W]

    for x0, y0, x1, y1, r_px in outer_boxes:
        cx, cy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
        hx = max(1.0, 0.5 * (x1 - x0) - r_px)
        hy = max(1.0, 0.5 * (y1 - y0) - r_px)
        qx = np.abs(xx_all - cx) - hx
        qy = np.abs(yy_all - cy) - hy
        sdf = np.hypot(np.maximum(qx, 0.0), np.maximum(qy, 0.0)) + np.minimum(np.maximum(qx, qy), 0.0) - r_px
        canvas[np.abs(sdf) <= 6.2] = 255

    for x0, y0, x1, y1, r_px in inner_boxes:
        ix0, iy0 = int(round(x0 + 14)), int(round(y0 + 10))
        ix1, iy1 = int(round(x1 - 14)), int(round(y0 + 26))
        patch = canvas[iy0:iy1, ix0:ix1]
        bright = patch[patch.min(axis=2) > 215]
        in_fill = np.median(bright, axis=0).round().astype(np.uint8) if len(bright) > 20 else np.array([238, 242, 246], dtype=np.uint8)

        cx, cy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
        hx = max(1.0, 0.5 * (x1 - x0) - r_px)
        hy = max(1.0, 0.5 * (y1 - y0) - r_px)
        qx = np.abs(xx_all - cx) - hx
        qy = np.abs(yy_all - cy) - hy
        sdf = np.hypot(np.maximum(qx, 0.0), np.maximum(qy, 0.0)) + np.minimum(np.maximum(qx, qy), 0.0) - r_px
        is_corner = (qx > -8.0) & (qy > -8.0)
        in_band = np.where(is_corner, 9.5, 5.5)
        canvas[(sdf < 0.0) & (np.abs(sdf) <= in_band)] = in_fill
        canvas[(sdf >= 0.0) & (np.abs(sdf) <= 3.8)] = 255

    fig = plt.figure(figsize=(W / dpi, H / dpi), dpi=dpi, facecolor="#FFFFFF")
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0], frameon=False, facecolor="#FFFFFF")
    ax.set_xlim(0.0, float(W))
    ax.set_ylim(float(H), 0.0)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.imshow(canvas, extent=(0.0, float(W), float(H), 0.0), interpolation="antialiased", zorder=1)

    def pt(px: float) -> float:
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
        zorder: int = 5,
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

        n_dashes = max(6, int(round(perim / target_period_px)))
        period = perim / n_dashes
        center_dash_len = max(4.0, visual_dash_px - lw_px)
        s_offset = 0.5 * arc_len - 0.5 * center_dash_len

        for i in range(n_dashes):
            s0 = s_offset + i * period
            s1 = s0 + center_dash_len
            n_pts = max(6, int(math.ceil(center_dash_len / 1.5)) + 1)
            pts = [point_at_s(s0 + (s1 - s0) * (k / (n_pts - 1))) for k in range(n_pts)]
            ax.plot(
                [p_xy[0] for p_xy in pts],
                [p_xy[1] for p_xy in pts],
                color=ec,
                linewidth=pt(lw_px),
                solid_capstyle="round",
                solid_joinstyle="round",
                zorder=zorder,
            )

    for x0, y0, x1, y1, r_px in outer_boxes:
        draw_phase_locked_dashed_rbox(x0, y0, x1, y1, r_px, ec=C_OUTER, lw_px=4.6, target_period_px=40.0, visual_dash_px=25.0)

    for x0, y0, x1, y1, r_px in inner_boxes:
        draw_phase_locked_dashed_rbox(x0, y0, x1, y1, r_px, ec=C_DARK, lw_px=4.1, target_period_px=33.0, visual_dash_px=20.5)

    # Crisp C3 score equation inside 'Certified Forecast Band C(x)'
    fx, fy = m_pt(1195.0, 549.0)
    ax.text(
        fx,
        fy,
        r"$s_v(x, y) = \sum_{c} v_c\,\hat{p}_c(x_0)\,\hat{f}_c(y \mid x)$",
        fontsize=pt(34.5),
        color="#0F172A",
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
    print(f"[SAVED GAMUT 300-DPI FRAMEWORK] {out_png} ({final_im.size}) & {out_pdf}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
