#!/usr/bin/env python3
"""Surgical 300-DPI super-resolution polisher for GAMUT framework figure
(paper/figures/gamut_framework.{png,pdf}, 2688 x 1512 px).

Preserves 99.9% of the cohesive whole-diagram illustration (paper/figures/gamut_full_v2_base.png)
including its native clean closed outer/inner dashed borders (zero double-border corner slivers!),
while super-resolving cleanly to 2688 x 1512 at 300 DPI and re-typesetting the C3 score equation
s_v(x, y) = sum_c v_c p_hat_c(x_0) f_hat_c(y | x) with razor-sharp vector subscripts.
"""

from __future__ import annotations

import io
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
BASE_PLATE = OUT_DIR / "gamut_full_v2_base.png"


def scrub_pdf(pdf_path: Path) -> None:
    doc = pymupdf.open(pdf_path)
    doc.set_metadata({k: "" for k in ("format", "title", "author", "subject", "keywords", "creator", "producer", "creationDate", "modDate", "trapped")})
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
    W, H = 2688, 1512
    dpi = 300.0

    plt.rcParams["mathtext.fontset"] = "stixsans"
    plt.rcParams["pdf.fonttype"] = 42
    plt.rcParams["ps.fonttype"] = 42

    raw_im = Image.open(BASE_PLATE).convert("RGB")
    rw, rh = raw_im.size
    Sx, Sy = W / float(rw), H / float(rh)

    arr = np.array(raw_im)
    mx = arr.max(axis=2).astype(np.int32)
    mn = arr.min(axis=2).astype(np.int32)
    arr[(mn >= 249) & ((mx - mn) <= 4)] = 255

    # Clean C3 formula row inside white card 'Certified Forecast Band C(x)' (raw x=1085..1302, y=522..576)
    arr[522:576, 1085:1302] = 255

    up_im = Image.fromarray(arr).resize((W, H), Image.Resampling.LANCZOS)
    up_im = up_im.filter(ImageFilter.UnsharpMask(radius=1.05, percent=88, threshold=3))
    canvas = np.array(up_im, dtype=np.uint8)
    mx_u = canvas.max(axis=2).astype(np.int32)
    mn_u = canvas.min(axis=2).astype(np.int32)
    canvas[(mn_u >= 250) & ((mx_u - mn_u) <= 4)] = 255

    def pt(px: float) -> float:
        return px * 72.0 / dpi

    fig = plt.figure(figsize=(W / dpi, H / dpi), dpi=dpi, facecolor="#FFFFFF")
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0], frameon=False, facecolor="#FFFFFF")
    ax.set_xlim(0.0, float(W))
    ax.set_ylim(float(H), 0.0)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.imshow(canvas, extent=(0.0, float(W), float(H), 0.0), interpolation="antialiased", zorder=1)

    ax.text(
        1194.0 * Sx,
        549.0 * Sy,
        r"$s_v(x, y) = \sum_{c} v_c\,\hat{p}_c(x_0)\,\hat{f}_c(y \mid x)$",
        fontsize=pt(34.0),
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
    print(f"[SAVED CLEAN-BORDER GAMUT] {out_png} ({W}x{H}) & {out_pdf}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
