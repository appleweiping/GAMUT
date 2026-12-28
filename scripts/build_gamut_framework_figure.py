#!/usr/bin/env python3
"""Build publication-ready 300-DPI `gamut_framework.{png,pdf}` from the native
AI-generated diagram (`paper/figures/gamut_native_image_base.jpg`), applying
only the 3 zoomed-audit surgical micro-repairs while preserving all clean regions:

1. Stage 3 (`Threshold-Equalising Solver`): redraw the 6 class bars and equalising
   arrows at 4x supersampling so every arrow converges ONTO the coral dashed target
   threshold `t_bar` (`y=568.5`): Bar 2 (above `t_bar`) has a downward arrow `v` to
   `t_bar`; Bars 1, 3, 4, 5 (below `t_bar`) have single-headed upward arrows `^`
   terminating directly at `t_bar` (zero overshoot, zero double-headed arrows); Bar 6
   sits equalised at `t_bar`.
2. Stage 1 Header (`(C_1)`): repair the malformed subscript `1` in `(C_1)` at 4x
   supersampling so it matches `(C_2)` and `(C_3)`.
3. Top Band (`Pooled Forecaster & Classifier`): replace the 2 dangling horizontal
   line stubs right of the coral output nodes with a clean centered arrow `->`
   pointing to the `SN Ia` posterior histogram.
"""

from __future__ import annotations

from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFilter


REPO = Path(__file__).resolve().parents[1]
OUT_DIR = REPO / "paper" / "figures"
BASE_IMG = OUT_DIR / "gamut_native_image_base.jpg"


def _repair_threshold_equalising_solver(canvas: Image.Image) -> None:
    """Redraw ONLY the interior bar+arrow plot of Stage 3 `Threshold-Equalising Solver` at 4x supersampling."""
    # Crop box [934..1062, 541..620] protects `v_c` (`x>=1027, y<=564`) via mask and `t_bar` label (`x>=1062`)
    x0, y0, x1, y1 = 934, 541, 1062, 622
    pw, ph = x1 - x0, y1 - y0
    aa = 4

    orig_crop = np.asarray(canvas.crop((x0, y0, x1, y1))).copy()
    # Preserve `v_c` glyph pixels in top-right corner (`x >= 1038`, i.e. `x_rel >= 104, y_rel <= 24`)
    vc_mask = np.zeros((ph, pw), dtype=bool)
    vc_mask[:24, 104:] = orig_crop[:24, 104:].mean(axis=2) < 235

    hi = Image.new("RGB", (pw * aa, ph * aa), (255, 255, 255))
    draw = ImageDraw.Draw(hi)

    y_base = (619.5 - y0) * aa
    y_tbar = (568.5 - y0) * aa
    border_col = (28, 36, 48)
    arrow_col = (36, 46, 62)
    tbar_col = (208, 88, 68)

    # 6 bars: (gx0, gx1, top_y_global, fill_rgb, arrow_dir)
    # Bar 2 starts above t_bar (y=548) -> downward arrow to t_bar (y=568.5)
    # Bars 1, 3, 4, 5 start below t_bar -> upward arrows terminating right at t_bar (y=569.5)
    # Bar 6 already equalised at t_bar (y=569)
    bars = [
        (941, 956, 581.0, (57, 151, 164), "up"),
        (962, 977, 548.0, (39, 96, 169), "down"),
        (982, 997, 589.0, (126, 148, 166), "up"),
        (1003, 1017, 583.0, (229, 162, 57), "up"),
        (1023, 1038, 594.0, (227, 117, 91), "up"),
        (1044, 1058, 569.0, (88, 166, 98), "none"),
    ]

    # First draw Bar 2 (tall bar extending above t_bar) and all bars below baseline
    for bx0, bx1, btop, rgb, _ in bars:
        rx0 = (bx0 - x0) * aa
        rx1 = (bx1 + 1 - x0) * aa
        ry0 = (btop - y0) * aa
        draw.rectangle([rx0, ry0, rx1, y_base], fill=rgb, outline=border_col, width=int(1.35 * aa))

    # Draw crisp coral-red dashed horizontal threshold line `t_bar` across x=935..1060
    cur_x = (935 - x0) * aa
    end_x = (1060.5 - x0) * aa
    dash_w, gap_w = 4.6 * aa, 3.4 * aa
    while cur_x < end_x:
        nx = min(end_x, cur_x + dash_w)
        draw.line([(cur_x, y_tbar), (nx, y_tbar)], fill=tbar_col, width=int(1.8 * aa))
        cur_x += dash_w + gap_w

    # Draw crisp single-headed equalising arrows converging directly onto `t_bar` (NEVER overshooting!)
    for bx0, bx1, btop, _, adir in bars:
        cx = (0.5 * (bx0 + bx1 + 1) - x0) * aa
        if adir == "up":
            sy = (btop - 1.2 - y0) * aa
            ty = y_tbar + 1.2 * aa
            head_h = 4.4 * aa
            head_hw = 3.4 * aa
            draw.line([(cx, sy), (cx, ty + head_h * 0.7)], fill=arrow_col, width=int(1.7 * aa))
            draw.polygon([(cx, ty), (cx - head_hw, ty + head_h), (cx + head_hw, ty + head_h)], fill=arrow_col)
        elif adir == "down":
            # Start at top of Bar 2 (y=548) and point cleanly DOWN onto t_bar (y=568.5) with crisp white halo
            sy = (btop + 1.5 - y0) * aa
            ty = y_tbar - 0.8 * aa
            head_h = 4.6 * aa
            head_hw = 3.6 * aa
            # Thin white halo so downward arrow reads with high contrast over dark-blue Bar 2
            draw.line([(cx, sy), (cx, ty - head_h * 0.65)], fill=(255, 255, 255), width=int(3.2 * aa))
            draw.polygon(
                [(cx, ty + 0.5 * aa), (cx - head_hw - 0.9 * aa, ty - head_h - 0.6 * aa), (cx + head_hw + 0.9 * aa, ty - head_h - 0.6 * aa)],
                fill=(255, 255, 255),
            )
            draw.line([(cx, sy), (cx, ty - head_h * 0.7)], fill=arrow_col, width=int(1.8 * aa))
            draw.polygon([(cx, ty), (cx - head_hw, ty - head_h), (cx + head_hw, ty - head_h)], fill=arrow_col)

    # Crisp horizontal dark baseline at y=619.8
    draw.line([((935 - x0) * aa, y_base), ((1061 - x0) * aa, y_base)], fill=(22, 28, 38), width=int(1.9 * aa))

    patched = np.asarray(hi.resize((pw, ph), Image.Resampling.LANCZOS)).copy()
    patched[vc_mask] = orig_crop[vc_mask]
    canvas.paste(Image.fromarray(patched), (x0, y0))


def _repair_stage1_c1_and_top_arrow(canvas: Image.Image) -> None:
    """Repair subscript `1` in Stage 1 `(C_1)` and replace dangling stubs in `Pooled Forecaster` with a clean `->`."""
    # 1. Stage 1 `(C_1)` subscript `1` inside x=407..413, y=449..461
    sx0, sy0, sx1, sy1 = 407, 449, 413, 462
    sw, sh = sx1 - sx0, sy1 - sy0
    aa = 4
    s_hi = Image.new("RGB", (sw * aa, sh * aa), (255, 255, 255))
    s_draw = ImageDraw.Draw(s_hi)
    ink = (20, 25, 34)
    # Clean bold sans-serif subscript '1': vertical stem + angled top flag
    stem_x = 3.3 * aa
    s_draw.line([(stem_x, 1.8 * aa), (stem_x, 11.2 * aa)], fill=ink, width=int(1.85 * aa))
    s_draw.line([(1.2 * aa, 3.6 * aa), (stem_x + 0.3 * aa, 1.8 * aa)], fill=ink, width=int(1.65 * aa))
    canvas.paste(s_hi.resize((sw, sh), Image.Resampling.LANCZOS), (sx0, sy0))

    # 2. Top Band `Pooled Forecaster & Classifier`: replace 2 dangling stubs (x=404..425, y=151..178) with a clean `->`
    ax0, ay0, ax1, ay1 = 404, 151, 427, 178
    aw, ah = ax1 - ax0, ay1 - ay0
    a_hi = Image.new("RGB", (aw * aa, ah * aa), (255, 255, 255))
    a_draw = ImageDraw.Draw(a_hi)
    cy = 0.5 * ah * aa
    a_col = (26, 34, 46)
    a_draw.line([(2.5 * aa, cy), (15.5 * aa, cy)], fill=a_col, width=int(2.1 * aa))
    a_draw.polygon([(20.5 * aa, cy), (14.2 * aa, cy - 4.2 * aa), (14.2 * aa, cy + 4.2 * aa)], fill=a_col)
    canvas.paste(a_hi.resize((aw, ah), Image.Resampling.LANCZOS), (ax0, ay0))


def main() -> int:
    if not BASE_IMG.exists():
        raise FileNotFoundError(f"Missing native base image: {BASE_IMG}")

    raw_im = Image.open(BASE_IMG).convert("RGB")
    arr = np.asarray(raw_im).copy()
    mx = arr.max(axis=2).astype(np.int32)
    mn = arr.min(axis=2).astype(np.int32)
    arr[(mn >= 249) & ((mx - mn) <= 4)] = 255
    canvas = Image.fromarray(arr)

    _repair_threshold_equalising_solver(canvas)
    _repair_stage1_c1_and_top_arrow(canvas)

    # Clean 2x publication upscale (2688 x 1512 @ 300 DPI)
    out_w, out_h = canvas.width * 2, canvas.height * 2
    hi_im = canvas.resize((out_w, out_h), Image.Resampling.LANCZOS)
    hi_im = hi_im.filter(ImageFilter.UnsharpMask(radius=0.9, percent=75, threshold=3))

    hi_arr = np.asarray(hi_im).copy()
    mx = hi_arr.max(axis=2).astype(np.int32)
    mn = hi_arr.min(axis=2).astype(np.int32)
    hi_arr[(mn >= 250) & ((mx - mn) <= 4)] = 255
    final_im = Image.fromarray(hi_arr)

    dpi = 300
    out_png = OUT_DIR / "gamut_framework.png"
    out_pdf = OUT_DIR / "gamut_framework.pdf"
    final_im.save(out_png, format="PNG", optimize=True, dpi=(dpi, dpi))
    final_im.save(out_pdf, format="PDF", resolution=float(dpi))
    print(f"Saved polished native GAMUT framework: {out_png} ({final_im.size} @ {dpi} DPI) & {out_pdf}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
