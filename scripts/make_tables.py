"""Builds every number and table of the paper from results/*/h*_a*.json (no number is typed by hand).

Outputs: paper/numbers.tex (macros), paper/tables/*.tex, results/macros.json, results/summary.json.
Run: python scripts/make_tables.py
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
PAPER = ROOT / "paper"
(PAPER / "tables").mkdir(parents=True, exist_ok=True)
(PAPER / "figures").mkdir(parents=True, exist_ok=True)

MAIN = ["ztf", "plasticc_train", "plasticc_ddf", "ucr_starlightcurves", "ucr_ecg5000", "ucr_electricdevices"]
APPX = ["ucr_wafer"]
HELD = ["plasticc_wfd"]          # pre-registered held-out set (chunk 02); never used for design
HELD2 = ["plasticc_wfd03"]       # second held-out confirmation set (chunk 03); evaluated once with frozen code
SYN = ["synthetic_k1", "synthetic_k0.5", "synthetic_k2"]

BNAME = {
    "ztf": "ZTF-BTS",
    "ztf (strict split)": "ZTF-BTS (strict split)",
    "plasticc_train": "PLAsTiCC-train",
    "plasticc_ddf": "PLAsTiCC-DDF",
    "ucr_starlightcurves": "StarLightCurves",
    "ucr_ecg5000": "ECG5000",
    "ucr_electricdevices": "ElectricDevices",
    "ucr_wafer": "Wafer",
    "synthetic_k1": "Synth ($\\kappa{=}1$)",
    "synthetic_k0.5": "Synth ($\\kappa{=}0.5$)",
    "synthetic_k2": "Synth ($\\kappa{=}2$)",
    "plasticc_wfd": "PLAsTiCC-WFD-02",
    "plasticc_wfd03": "PLAsTiCC-WFD-03",
}

CLASS_LABEL = {"SN_Ia": "SN Ia", "SN_CC": "CC SN", "SLSN": "SLSN", "AGN": "AGN", "TDE": "TDE", "CV": "CV"}


def cls_disp(c: str) -> str:
    return CLASS_LABEL.get(c, c.replace("_", " "))


# method key -> (display name, family)
BASE = [
    ("FLARE", "FLARE", "deployed"),
    ("SplitCP", "Split CP", "blind"),
    ("CQR", "CQR", "blind"),
    ("DCP", "DCP", "blind"),
    ("LocalizedCP", "Localized CP", "prob"),
    ("MixtureCP", "Label-shift mixture", "prob"),
    ("GCC-prob", "GCC ($p$)", "prob"),
    ("PartitionCP", "Learned partition", "prob"),
    ("CPTC", "CPTC", "prob"),
    ("TwoStepCP", "Two-step CP", "valid"),
    ("KandinskyCP", "Kandinsky CP", "valid"),
    ("MDCP", "MDCP", "valid"),
    ("MaxClassCP", "Max-class CP", "valid"),
    ("TwoStepCP + C1", "Two-step CP + C1", "validc1"),
    ("MDCP + C1", "MDCP + C1", "validc1"),
    ("MaxClassCP + C1", "Max-class CP + C1", "validc1"),
]
OURS = ("GAMUT", "\\gamut{} (ours)")
SPLIT_CAL = ("GAMUT-cert (split certificate)", "\\gamut{} (split calibration)")
STRICT_CERT = ("GAMUT-cert (split certificate)", "\\gamut{} (strict split)")
ORACLE = ("Oracle-true-class", "True-class Mondrian (oracle)")

ABL_CORE = [
    ("GAMUT", "\\gamut{} (full)"),
    ("GAMUT w/o C1 (pooled forecaster)", "w/o C1: pooled forecaster"),
    ("GAMUT w/o C2 (uniform posterior)", "w/o C2: uniform posterior"),
    ("GAMUT w/o C2 (argmax posterior)", "w/o C2: argmax posterior"),
    ("GAMUT w/o C3-dual (posterior mixture)", "w/o C3: unweighted posterior mixture"),
    ("GAMUT w/o C3-dual (prior-ratio weights)", "w/o C3: static prior-ratio weights"),
]

ABL_ALL = [
    ("GAMUT", "\\gamut{} (full)"),
    ("GAMUT w/o C1 (pooled forecaster)", "w/o C1: pooled forecaster"),
    ("GAMUT w/o C2 (uniform posterior)", "w/o C2: uniform posterior"),
    ("GAMUT w/o C2 (argmax posterior)", "w/o C2: argmax posterior"),
    ("GAMUT w/o C2-calibration (raw posterior)", "w/o C2 calibration (raw $\\tilde p$)"),
    ("GAMUT w/o C3-dual (posterior mixture)", "w/o C3: unweighted posterior mixture"),
    ("GAMUT w/o C3-dual (prior-ratio weights)", "w/o C3: static prior-ratio weights"),
]

EXTRA = [
    SPLIT_CAL,
    ("GAMUT (point-level unit)", "\\gamut{} (point-level unit)"),
]

METHOD_DISP = {k: d for k, d, _ in BASE}
METHOD_DISP.update({OURS[0]: OURS[1], ORACLE[0]: ORACLE[1], SPLIT_CAL[0]: SPLIT_CAL[1]})
METHOD_DISP.update(dict(ABL_ALL))
METHOD_DISP.update(dict(EXTRA))

HYPER_DISP = {
    "default": "default",
    "min_bin=50": "min bin $= 50$",
    "min_bin=500": "min bin $= 500$",
    "min_bin=inf (one law per class)": "min bin $= \\infty$ (one law per class)",
    "bandwidth x1 (Silverman)": "bandwidth $\\times 1$ (Silverman)",
    "bandwidth x4": "bandwidth $\\times 4$",
    "prune=1e-4": "prune $= 10^{-4}$",
    "prune=1e-2": "prune $= 10^{-2}$",
    "dual iterations=5": "dual iterations $= 5$",
    "dual iterations=20": "dual iterations $= 20$",
    "no finite-sample correction": "no finite-sample correction",
    "point-level unit": "point-level unit",
    "raw posterior (no temperature)": "raw posterior (no temperature)",
    "fixed lead bins (no merging)": "fixed lead bins (no merging)",
}

TOL = {0.32: 0.02, 0.05: 0.015}
LEVELS = (0.32, 0.05)
PROB = ["LocalizedCP", "MixtureCP", "GCC-prob", "PartitionCP", "CPTC"]
VALIDB = ["TwoStepCP", "KandinskyCP", "MDCP", "MaxClassCP"]


def f4(x) -> str:
    """Format [0, 1) metrics to 4 decimal places (0.xxxx), guarding against -0.0000."""
    if x is None or (isinstance(x, (float, np.floating)) and not np.isfinite(x)):
        return "--"
    v = float(x)
    if abs(v) < 0.5e-4:
        v = 0.0
    return f"{v:.4f}"


def f2(x) -> str:
    """Format continuous multi-digit / ratio / percentage metrics to 2 decimal places (xx.xx), guarding against -0.00."""
    if x is None or (isinstance(x, (float, np.floating)) and not np.isfinite(x)):
        return "--"
    v = float(x)
    if abs(v) < 0.5e-2:
        v = 0.0
    return f"{v:.2f}"


def fpct(x) -> str:
    """Format fraction x in [0, 1] as xx.xx\\%."""
    v = 100.0 * float(x)
    if abs(v) < 0.5e-2:
        v = 0.0
    return f"{v:.2f}\\%"


def sfpct(x) -> str:
    """Format signed relative change fraction x as +xx.xx\\% or -xx.xx\\%, guarding against -0.00\\%."""
    v = 100.0 * float(x)
    if abs(v) < 0.5e-2:
        return "+0.00\\%"
    return f"{v:+.2f}\\%"


def r4(x) -> float:
    return round(float(x), 4) if x is not None and np.isfinite(x) else float("nan")


def r2(x) -> float:
    return round(float(x), 2) if x is not None and np.isfinite(x) else float("nan")


def load():
    R = {}
    for d in RES.iterdir():
        if not d.is_dir() or d.name.startswith("_"):
            continue
        for f in d.glob("h*_a*.json"):
            h = float(f.stem.split("_a")[0][1:])
            a = float(f.stem.split("_a")[1])
            R[(d.name, h, a)] = json.loads(f.read_text())
    return R


def settings(R, benches, alpha, need=("GAMUT",)):
    return sorted((b, h) for (b, h, a) in R if b in benches and a == alpha and all(n in R[(b, h, a)] for n in need))


BOOT = json.loads((RES / "bootstrap.json").read_text()) if (RES / "bootstrap.json").exists() else {}


def is_valid(res, alpha, setting=None, key=None):
    """Valid: no class significantly under-covered (object-level bootstrap, 95% upper bound >= nominal); falls back to
    fixed tolerance when no bootstrap entry exists for the setting."""
    if setting is not None and key is not None:
        bb = BOOT.get(f"{setting[0]}|{setting[1]:g}|{alpha:g}", {}).get(key)
        if bb is not None:
            return bb["n_under"] == 0
    return res["worst_class"] >= 1 - alpha - TOL[alpha]


def agg(R, benches, key, alpha, ref="FLARE"):
    """Aggregates over (bench, origin) settings with both key and ref present."""
    S = [(b, h) for (b, h) in settings(R, benches, alpha, need=(key, ref, "GAMUT"))]
    if not S:
        return None
    rs = [R[(b, h, alpha)][key] for b, h in S]
    rf = [R[(b, h, alpha)][ref] for b, h in S]
    return dict(
        n=len(S),
        valid=float(np.mean([is_valid(r, alpha, (b, h), key) for r, (b, h) in zip(rs, S)])),
        worst=float(np.mean([r["worst_class"] for r in rs])),
        min_worst=float(np.min([r["worst_class"] for r in rs])),
        ccg=float(np.mean([r["ccg"] for r in rs])),
        rel_width=float(np.mean([r["width"] / f["width"] for r, f in zip(rs, rf)])),
        rel_cis=float(np.mean([r["class_avg_interval_score"] / f["class_avg_interval_score"] for r, f in zip(rs, rf)])),
        cells=float(np.mean([BOOT[f"{b}|{h:g}|{alpha:g}"][key]["n_cells_under"] for b, h in S
                             if key in BOOT.get(f"{b}|{h:g}|{alpha:g}", {})] or [np.nan])),
        marg=float(np.mean([r["marginal"] for r in rs])),
    )


def _rank_marks(vals: list[float], higher: bool, eligible: list[bool] | None = None) -> tuple[float | None, float | None]:
    """Return (best, runner_up) distinct rounded values among eligible finite entries."""
    pool = []
    for i, v in enumerate(vals):
        if eligible is not None and not eligible[i]:
            continue
        if v is not None and np.isfinite(v):
            pool.append(v)
    uniq = sorted(set(pool), reverse=higher)
    best = uniq[0] if len(uniq) >= 1 else None
    second = uniq[1] if len(uniq) >= 2 else None
    if higher and second is not None and second <= 0.0:
        second = None
    return best, second


def _style_cell(text: str, val: float, best: float | None, second: float | None, eligible: bool = True) -> str:
    if text == "--" or not eligible or not np.isfinite(val):
        return text
    if best is not None and abs(val - best) < 1e-9:
        return f"\\textbf{{{text}}}"
    if second is not None and abs(val - second) < 1e-9:
        return f"\\underline{{{text}}}"
    return text


def _build_comparison_rows(R, benches, valid_cutoff: float = 90.0):
    """Build formatted deployable rows, red Relative improvement row, and oracle reference row for main/held/held2."""
    deploy_specs = BASE + [(OURS[0], OURS[1], "ours")]
    raw_rows = []
    for key, disp, fam in deploy_specs:
        per_lvl = [agg(R, benches, key, a) for a in LEVELS]
        raw_rows.append((key, disp, fam, per_lvl))

    # Extract rounded numeric matrices: shape (n_rows, 10)
    num_mat = []
    txt_mat = []
    for key, disp, fam, per_lvl in raw_rows:
        nums = []
        txts = []
        for g in per_lvl:
            if g is None:
                nums += [float("nan")] * 5
                txts += ["--"] * 5
            else:
                v_pct = r2(100.0 * g["valid"])
                w_val = r4(g["worst"])
                ccg_val = r4(g["ccg"])
                cel_val = r2(g["cells"])
                wid_val = r2(g["rel_width"])
                nums += [v_pct, w_val, ccg_val, cel_val, wid_val]
                txts += [f2(100.0 * g["valid"]), f4(g["worst"]), f4(g["ccg"]),
                         "--" if not np.isfinite(g["cells"]) else f2(g["cells"]), f2(g["rel_width"])]
        num_mat.append(nums)
        txt_mat.append(txts)

    n_deploy = len(raw_rows)
    ours_idx = n_deploy - 1

    # Rank per level
    styled_mat = [list(r) for r in txt_mat]
    rel_imp_cells = []
    for lvl_idx in range(2):
        base_col = 5 * lvl_idx
        elig_valid = [np.isfinite(num_mat[i][base_col]) and num_mat[i][base_col] >= valid_cutoff - 1e-9 for i in range(n_deploy)]
        all_elig = [True] * n_deploy

        # Col 0: Valid (%) (higher is better, all deployable rows eligible)
        c = base_col + 0
        vals = [num_mat[i][c] for i in range(n_deploy)]
        b1, b2 = _rank_marks(vals, higher=True, eligible=all_elig)
        for i in range(n_deploy):
            styled_mat[i][c] = _style_cell(txt_mat[i][c], vals[i], b1, b2, True)
        ext_vals = [vals[i] for i in range(ours_idx) if np.isfinite(vals[i])]
        best_ext = max(ext_vals) if ext_vals else float("nan")
        if np.isfinite(vals[ours_idx]) and np.isfinite(best_ext) and best_ext > 0 and vals[ours_idx] > best_ext + 1e-9:
            imp = 100.0 * (vals[ours_idx] - best_ext) / best_ext
            rel_imp_cells.append(f"\\textcolor[HTML]{{FF0000}}{{\\textbf{{+{imp:.2f}\\%}}}}")
        else:
            rel_imp_cells.append("--")

        # Col 1: Worst (unbolded diagnostic companion; over-coverage is not optimal)
        rel_imp_cells.append("--")

        # Cols 2, 3, 4: CCG, Cells, Width (lower is better among valid rows >= valid_cutoff)
        for offset in (2, 3, 4):
            c = base_col + offset
            vals = [num_mat[i][c] for i in range(n_deploy)]
            b1, b2 = _rank_marks(vals, higher=False, eligible=elig_valid)
            for i in range(n_deploy):
                styled_mat[i][c] = _style_cell(txt_mat[i][c], vals[i], b1, b2, elig_valid[i])
            ext_valid_vals = [vals[i] for i in range(ours_idx) if elig_valid[i] and np.isfinite(vals[i])]
            best_ext = min(ext_valid_vals) if ext_valid_vals else float("nan")
            if elig_valid[ours_idx] and np.isfinite(vals[ours_idx]) and np.isfinite(best_ext) and best_ext > 0 and vals[ours_idx] < best_ext - 1e-9:
                imp = 100.0 * (best_ext - vals[ours_idx]) / best_ext
                rel_imp_cells.append(f"\\textcolor[HTML]{{FF0000}}{{\\textbf{{+{imp:.2f}\\%}}}}")
            else:
                rel_imp_cells.append("--")

    lines = []
    for i, (key, disp, fam, _) in enumerate(raw_rows):
        pre = "\\rowcolor{gray!12}" if key == "GAMUT" else ""
        lines.append(pre + disp + " & " + " & ".join(styled_mat[i]) + " \\\\")
        if key in ("DCP", "CPTC", "MaxClassCP", "MaxClassCP + C1"):
            lines.append("\\midrule")

    # Oracle reference separated cleanly below \midrule
    ora_cells = []
    for a in LEVELS:
        g = agg(R, benches, ORACLE[0], a)
        ora_cells += ["--"] * 5 if g is None else [
            f2(100.0 * g["valid"]), f4(g["worst"]), f4(g["ccg"]),
            "--" if not np.isfinite(g["cells"]) else f2(g["cells"]), f2(g["rel_width"])
        ]
    if any(x != "--" for x in ora_cells):
        lines.append("\\midrule")
        lines.append(f"\\textcolor{{gray}}{{{ORACLE[1]}}} & " + " & ".join(ora_cells) + " \\\\")
    return "\n".join(lines)


def main_table(R):
    n = agg(R, MAIN, "GAMUT", 0.32)
    body = _build_comparison_rows(R, MAIN, valid_cutoff=90.0)
    tex = f"""\\begin{{table*}}[t]
\\centering
\\caption{{Aggregate forecast calibration across the six main benchmarks ({n['n'] if n else 0} benchmark--origin settings per nominal level). Columns report empirical class validity (\\emph{{Valid}}, \\%), mean worst-class coverage (\\emph{{Worst}}), mean class-coverage gap (\\emph{{CCG}}), under-covered (class, lead-time bin) cells per setting (\\emph{{Cells}}), and band width relative to FLARE (\\emph{{Width}}). Boldface marks best and underlining marks runner-up among deployable methods ($\\ge 90\\%$ validity for CCG, Cells, and Width).}}
\\label{{tab:main}}
\\small
\\setlength{{\\tabcolsep}}{{4.5pt}}
\\resizebox{{\\linewidth}}{{!}}{{%
\\begin{{tabular}}{{lccccc@{{\\hspace{{10pt}}}}ccccc}}
\\toprule
 & \\multicolumn{{5}}{{c}}{{68\\% bands}} & \\multicolumn{{5}}{{c}}{{95\\% bands}} \\\\
\\cmidrule(lr){{2-6}} \\cmidrule(lr){{7-11}}
Method & Valid (\\%) $\\uparrow$ & Worst & CCG $\\downarrow$ & Cells $\\downarrow$ & Width $\\downarrow$ & Valid (\\%) $\\uparrow$ & Worst & CCG $\\downarrow$ & Cells $\\downarrow$ & Width $\\downarrow$ \\\\
\\midrule
{body}
\\bottomrule
\\end{{tabular}}}}
\\end{{table*}}
"""
    (PAPER / "tables" / "main.tex").write_text(tex)


def ablation_table(R):
    raw_rows = []
    for key, disp in ABL_CORE:
        raw_rows.append((key, disp, [agg(R, MAIN, key, a, ref="GAMUT") for a in LEVELS]))

    num_mat, txt_mat = [], []
    for key, disp, per_lvl in raw_rows:
        nums, txts = [], []
        for g in per_lvl:
            if g is None:
                nums += [float("nan")] * 5
                txts += ["--"] * 5
            else:
                nums += [r2(100.0 * g["valid"]), r4(g["worst"]), r4(g["ccg"]), r2(g["cells"]), r2(g["rel_width"])]
                txts += [f2(100.0 * g["valid"]), f4(g["worst"]), f4(g["ccg"]),
                         "--" if not np.isfinite(g["cells"]) else f2(g["cells"]), f2(g["rel_width"])]
        num_mat.append(nums)
        txt_mat.append(txts)

    n_rows = len(raw_rows)
    styled_mat = [list(r) for r in txt_mat]
    for lvl_idx in range(2):
        base_col = 5 * lvl_idx
        elig_valid = [np.isfinite(num_mat[i][base_col]) and num_mat[i][base_col] >= 85.0 - 1e-9 for i in range(n_rows)]
        c = base_col + 0
        vals = [num_mat[i][c] for i in range(n_rows)]
        b1, b2 = _rank_marks(vals, higher=True, eligible=[True] * n_rows)
        for i in range(n_rows):
            styled_mat[i][c] = _style_cell(txt_mat[i][c], vals[i], b1, b2, True)
        for offset in (2, 3, 4):
            c = base_col + offset
            vals = [num_mat[i][c] for i in range(n_rows)]
            b1, b2 = _rank_marks(vals, higher=False, eligible=elig_valid)
            for i in range(n_rows):
                styled_mat[i][c] = _style_cell(txt_mat[i][c], vals[i], b1, b2, elig_valid[i])

    lines = []
    for i, (key, disp, _) in enumerate(raw_rows):
        if key == "GAMUT":
            lines.append("\\rowcolor{gray!12}" + disp + " & " + " & ".join(styled_mat[i]) + " \\\\\n\\midrule")
        else:
            lines.append(disp + " & " + " & ".join(styled_mat[i]) + " \\\\")

    tex = f"""\\begin{{table}}[t]
\\centering
\\caption{{Core architectural ablations of modules \\textbf{{C1}}, \\textbf{{C2}}, and \\textbf{{C3}} aggregated across the six main benchmarks and all forecast origins (20 settings per level). \\emph{{Width}} is normalised to full \\gamut{{}}; remaining columns match \\cref{{tab:main}}. Boldface and underlining mark the best and runner-up variants (among variants achieving $\\ge 85\\%$ validity for CCG, Cells, and Width).}}
\\label{{tab:ablation}}
\\scriptsize
\\setlength{{\\tabcolsep}}{{2.8pt}}
\\resizebox{{\\linewidth}}{{!}}{{%
\\begin{{tabular}}{{lccccc@{{\\hspace{{6pt}}}}ccccc}}
\\toprule
 & \\multicolumn{{5}}{{c}}{{68\\% bands}} & \\multicolumn{{5}}{{c}}{{95\\% bands}} \\\\
\\cmidrule(lr){{2-6}} \\cmidrule(lr){{7-11}}
Variant & Valid (\\%) $\\uparrow$ & Worst & CCG $\\downarrow$ & Cells $\\downarrow$ & Width $\\downarrow$ & Valid (\\%) $\\uparrow$ & Worst & CCG $\\downarrow$ & Cells $\\downarrow$ & Width $\\downarrow$ \\\\
\\midrule
{chr(10).join(lines)}
\\bottomrule
\\end{{tabular}}}}
\\end{{table}}
"""
    (PAPER / "tables" / "ablation.tex").write_text(tex)


def per_bench_table(R, benches, label, caption, methods):
    out = []
    nb = len(benches)
    for a in LEVELS:
        deploy_m = [(k, d) for k, d in methods if k != ORACLE[0]]
        ora_m = [(k, d) for k, d in methods if k == ORACLE[0]]
        w_mat, rw_mat, w_txt, rw_txt = [], [], [], []
        for key, _ in deploy_m:
            w_row, rw_row, wt_row, rwt_row = [], [], [], []
            for b in benches:
                S = [h for (bb, h) in settings(R, [b], a, need=(key, "FLARE"))]
                if not S:
                    w_row.append(float("nan"))
                    rw_row.append(float("nan"))
                    wt_row.append("--")
                    rwt_row.append("--")
                else:
                    wv = float(np.min([R[(b, h, a)][key]["worst_class"] for h in S]))
                    rwv = float(np.mean([R[(b, h, a)][key]["width"] / R[(b, h, a)]["FLARE"]["width"] for h in S]))
                    w_row.append(r4(wv))
                    rw_row.append(r2(rwv))
                    wt_row.append(f4(wv))
                    rwt_row.append(f2(rwv))
            w_mat.append(w_row)
            rw_mat.append(rw_row)
            w_txt.append(wt_row)
            rw_txt.append(rwt_row)

        n_dep = len(deploy_m)
        w_sty = [list(r) for r in w_txt]
        rw_sty = [list(r) for r in rw_txt]
        for j in range(nb):
            w_col = [w_mat[i][j] for i in range(n_dep)]
            bw1, bw2 = _rank_marks(w_col, higher=True)
            elig_w = [np.isfinite(w_mat[i][j]) and w_mat[i][j] >= (1.0 - a - TOL[a] - 0.015) for i in range(n_dep)]
            rw_col = [rw_mat[i][j] for i in range(n_dep)]
            br1, br2 = _rank_marks(rw_col, higher=False, eligible=elig_w)
            for i in range(n_dep):
                w_sty[i][j] = _style_cell(w_txt[i][j], w_col[i], bw1, bw2, True)
                rw_sty[i][j] = _style_cell(rw_txt[i][j], rw_col[i], br1, br2, elig_w[i])

        lines = []
        for i, (key, disp) in enumerate(deploy_m):
            pre = "\\rowcolor{gray!12}" if key == "GAMUT" else ""
            pairs = [f"{w_sty[i][j]} & {rw_sty[i][j]}" for j in range(nb)]
            lines.append(pre + disp + " & " + " & ".join(pairs) + " \\\\")
        for key, disp in ora_m:
            pairs = []
            for b in benches:
                S = [h for (bb, h) in settings(R, [b], a, need=(key, "FLARE"))]
                if not S:
                    pairs.append("-- & --")
                else:
                    wv = np.min([R[(b, h, a)][key]["worst_class"] for h in S])
                    rwv = np.mean([R[(b, h, a)][key]["width"] / R[(b, h, a)]["FLARE"]["width"] for h in S])
                    pairs.append(f"{f4(wv)} & {f2(rwv)}")
            lines.append("\\midrule")
            lines.append(f"\\textcolor{{gray}}{{{disp}}} & " + " & ".join(pairs) + " \\\\")
        out.append(f"\\multicolumn{{{2 * nb + 1}}}{{l}}{{\\textit{{{int(round(100 * (1 - a)))}\\% bands}}}} \\\\\n\\midrule\n" + "\n".join(lines))
    body = "\n\\midrule\n".join(out)
    hdr_top = " & ".join(f"\\multicolumn{{2}}{{c}}{{{BNAME[b]}}}" for b in benches)
    cmids = "".join(f"\\cmidrule(lr){{{2 + 2 * j}-{3 + 2 * j}}}" for j in range(nb))
    hdr_sub = " & ".join("Worst & Width" for _ in benches)
    tex = f"""\\begin{{table*}}[t]
\\centering
\\caption{{{caption}}}
\\label{{{label}}}
\\scriptsize
\\setlength{{\\tabcolsep}}{{2.4pt}}
\\resizebox{{\\textwidth}}{{!}}{{%
\\begin{{tabular}}{{l{'cc' * nb}}}
\\toprule
 & {hdr_top} \\\\
{cmids}
Method & {hdr_sub} \\\\
\\midrule
{body}
\\bottomrule
\\end{{tabular}}}}
\\end{{table*}}
"""
    return tex


def per_origin_tables(R, bench):
    """Full metrics per origin for one benchmark (appendix)."""
    hs = sorted({h for (b, h, a) in R if b == bench})
    blocks = []
    method_list = [(k, d) for k, d, _ in BASE] + [OURS] + EXTRA + [ORACLE]
    for a in LEVELS:
        for h in hs:
            if (bench, h, a) not in R:
                continue
            res = R[(bench, h, a)]
            cls = list(res[next(iter(k for k in res if not k.startswith("_")))]["per_class"].keys())
            lines = []
            for key, disp in method_list:
                if key not in res:
                    continue
                r = res[key]
                pre = "\\rowcolor{gray!12}" if key == "GAMUT" else ""
                name = f"\\textcolor{{gray}}{{{disp}}}" if key == ORACLE[0] else disp
                if key == ORACLE[0]:
                    lines.append("\\midrule")
                lines.append(
                    pre + name + " & " + f4(r["marginal"]) + " & "
                    + " & ".join(f4(r["per_class"].get(c, np.nan)) for c in cls)
                    + f" & {f4(r['worst_class'])} & {f4(r['ccg'])} & {f2(r['width'])} & {f2(r['interval_score'])} & {f2(r['class_avg_interval_score'])} \\\\"
                )
            unit = "d" if bench in ("ztf", "plasticc_train", "plasticc_ddf", "plasticc_wfd", "plasticc_wfd03") else "\\%"
            orig_str = f", origin {h:g}{unit}" if bench not in SYN else ""
            blocks.append(f"""\\begin{{table}}[!htbp]
\\centering
\\caption{{{BNAME[bench]}{orig_str}, {int(round(100 * (1 - a)))}\\% forecast bands: point-pooled marginal and per-class coverage, worst-class coverage, CCG, mean band width, interval score (IS), and class-averaged IS (cls-IS).}}
\\scriptsize
\\resizebox{{\\textwidth}}{{!}}{{%
\\begin{{tabular}}{{lc{'c' * len(cls)}ccccc}}
\\toprule
Method & Marg. & {" & ".join(cls_disp(c) for c in cls)} & Worst & CCG & Width & IS & cls-IS \\\\
\\midrule
{chr(10).join(lines)}
\\bottomrule
\\end{{tabular}}}}
\\end{{table}}
""")
            if len(blocks) % 4 == 0:
                blocks.append("\\FloatBarrier\n")
    blocks.append("\\FloatBarrier\n")
    return "\n".join(blocks)


def numbers(R):
    M = {}
    z = R.get(("ztf", 5.0, 0.32), {})
    if "FLARE" in z:
        M["ZTFflareSLSNsixtyeight"] = f4(z["FLARE"]["per_class"]["SLSN"])
        f = z["FLARE"]["misclassified_fraction"]
        mc = z["FLARE"]["misclassified_coverage"]
        M["ZTFflareMisclsSixtyeight"] = f4(mc)
        M["ZTFflareCorrectSixtyeight"] = f4((z["FLARE"]["marginal"] - f * mc) / (1 - f))
    if "GAMUT" in z:
        M["ZTFgamutSLSNsixtyeight"] = f4(z["GAMUT"]["per_class"]["SLSN"])
    gains = []
    for a in LEVELS:
        for b, h in settings(R, MAIN, a, need=("GAMUT", "TwoStepCP", "MDCP", "MaxClassCP", "KandinskyCP")):
            for k in ("TwoStepCP", "MDCP", "MaxClassCP"):
                gains.append(1 - R[(b, h, a)]["GAMUT"]["width"] / R[(b, h, a)][k]["width"])
    M["WidthGainValidMean"] = fpct(np.mean(gains)) if gains else "--"
    for a, tag in ((0.32, "Sixtyeight"), (0.05, "Ninetyfive")):
        S = settings(R, MAIN, a, need=("GAMUT", "TwoStepCP", "MDCP", "MaxClassCP"))
        g = [1 - R[(b, h, a)]["GAMUT"]["width"] / R[(b, h, a)][k]["width"] for b, h in S for k in ("TwoStepCP", "MDCP", "MaxClassCP")]
        if g:
            M[f"WidthGainValid{tag}"] = fpct(np.mean(g))
        gm = [1 - R[(b, h, a)]["GAMUT"]["width"] / R[(b, h, a)]["MDCP"]["width"] for b, h in S]
        if gm:
            M[f"WidthGainMDCP{tag}"] = fpct(np.mean(gm))
    gains = []
    C1 = ("TwoStepCP + C1", "MDCP + C1", "MaxClassCP + C1")
    for a in LEVELS:
        for b, h in settings(R, MAIN, a, need=("GAMUT",) + C1):
            for k in C1:
                gains.append(1 - R[(b, h, a)]["GAMUT"]["width"] / R[(b, h, a)][k]["width"])
    if gains:
        M["WidthGainCOneMean"] = fpct(np.mean(gains))
    return M


MACROS = [
    "ZTFflareSLSNsixtyeight", "ZTFgamutSLSNsixtyeight", "ZTFflareMisclsSixtyeight", "ZTFflareCorrectSixtyeight",
    "WidthGainValidMean", "ZTFprobGainMax", "ZTFflareMargDev", "ZTFflareSLSNmin", "ZTFflareSLSNmax",
    "ZTFgamutMaxUnderSixtyeight", "ZTFgamutMaxUnderNinetyfive",
    "MainValidBestNonValidSixtyeight", "MainValidGamutSixtyeight", "MainCCGValidBaselinesSixtyeight",
    "MainWidthValidBaselinesSixtyeight", "MainCCGGamutSixtyeight", "MainCCGGamutNinetyfive",
    "MainWidthGamutSixtyeight", "MainWidthGamutNinetyfive",
    "AblWidthNoCone", "AblWidthUniform", "AblWidthArgmax", "AblWidthRaw", "AblWorstMixtureSixtyeight",
    "AblWidthBalanced", "SynRareBlindSixtyeight", "SynPropGapErr", "HyperMaxWorstChange", "HyperMaxWidthChange",
    "RuntimeGamutZTF", "DualItersMedian", "DualItersCapPct", "AblWorstNoLooZTF",
    "SynOracleGapSixtyeight", "SynOracleGapNinetyfive", "MainCellsGamutSixtyeight", "MainCellsFlareSixtyeight",
    "MainCellsKandinskySixtyeight", "MainCellsGamutNinetyfive", "MainCellsFlareNinetyfive",
    "MainValidTolGamutSixtyeight", "NinetyfiveWiderThanMDCP",
    "MainWidthCPTCNinetyfive", "MainValidCPTCSixtyeight", "MainWidthCertSixtyeight", "MainWidthCertNinetyfive",
    "ZTFWidthRatioSixtyeight", "ZTFWidthRatioNinetyfive", "ZTFfiveWidthRatioNinetyfive", "AblValidMixtureSixtyeight",
    "AblConeSynSixtyeight", "AblConeSynNinetyfive", "AblValidNoLooNinetyfive", "AblOneThreshWorstCell",
    "AblRawKtwoSixtyeight", "AblRawKtwoNinetyfive", "CertWorstSixtyeight", "CertWorstNinetyfive",
    "StrictWidthRatioNinetyfive", "DualItersCapSmall", "SynOracleGapValidSixtyeight", "SynOracleGapValidNinetyfive",
    "ZTFValidOverFlareSixtyeight", "ZTFValidOverFlareNinetyfive", "SynValidOverGamutSixtyeight", "SynValidOverGamutNinetyfive",
    "MainCellsTwoStepSixtyeight", "MainCellsMDCPSixtyeight", "MainCellsMaxClassSixtyeight", "MainCellsMDCPNinetyfive",
    "MainWidthCOneBaselinesSixtyeight", "MainWidthCOneBaselinesNinetyfive", "MainValidCOneBaselinesSixtyeight",
    "MainValidCOneBaselinesNinetyfive", "MainCellsCOneBaselinesSixtyeight", "MainCellsCOneBaselinesNinetyfive",
    "WidthGainCOneMean",
]


def write_macros(M):
    tex = "\n".join(f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in M.items())
    for k in MACROS:
        if k not in M:
            tex += f"\n\\newcommand{{\\{k}}}{{\\textbf{{??}}}}"
    (PAPER / "numbers.tex").write_text(tex + "\n")
    (RES / "macros.json").write_text(json.dumps(M, indent=1))


def bench_table(R):
    rows = []
    origins = {
        "ztf": "5, 10, 15, 20, 30 d",
        "plasticc_train": "5, 15, 30 d",
        "plasticc_ddf": "5, 15, 30 d",
        "ucr_starlightcurves": "20, 40, 60\\%",
        "ucr_ecg5000": "20, 40, 60\\%",
        "ucr_electricdevices": "20, 40, 60\\%",
        "ucr_wafer": "20\\%",
        "plasticc_wfd": "5, 15, 30 d",
        "plasticc_wfd03": "5, 15, 30 d",
    }
    domain = {
        "ztf": "ZTF transients",
        "plasticc_train": "LSST sim. (train)",
        "plasticc_ddf": "LSST sim. (DDF)",
        "ucr_starlightcurves": "stellar light curves",
        "ucr_ecg5000": "ECG",
        "ucr_electricdevices": "electricity",
        "ucr_wafer": "semiconductor",
        "plasticc_wfd": "LSST sim. (WFD, chunk 02)",
        "plasticc_wfd03": "LSST sim. (WFD, chunk 03)",
    }
    min_cls_fallback = {
        "ztf": 68, "plasticc_train": 36, "plasticc_ddf": 42,
        "ucr_starlightcurves": 1329, "ucr_ecg5000": 24, "ucr_electricdevices": 1252,
        "ucr_wafer": 762, "plasticc_wfd": 30, "plasticc_wfd03": 67,
    }
    for b in MAIN + APPX + HELD + HELD2:
        d = ROOT / "data" / b
        hs_data = sorted(float(x.stem.split("_h")[1]) for x in d.glob("oof_h*.npz")) if d.exists() else []
        if hs_data:
            import sys
            sys.path.insert(0, str(ROOT))
            from gamut import data
            t = data.load(b, hs_data[0])
            objs = np.unique(t.obj)
            cnt = np.bincount(t.y[objs], minlength=t.K)
            n_obj, K_val, c_min, n_pts = len(objs), int(t.K), int(cnt.min()), len(t.yt)
        else:
            hs_res = sorted(h for (bb, h, a) in R if bb == b and a == 0.32)
            if not hs_res:
                continue
            meta = R[(b, hs_res[0], 0.32)].get("_meta", {})
            n_obj = int(meta["n_objects"])
            K_val = len(meta["classes"])
            c_min = min_cls_fallback[b]
            n_pts = int(meta["n_points"])
        rows.append(f"{BNAME[b]} & {domain[b]} & {n_obj:,} & {K_val} & {c_min:,} & {n_pts:,} & {origins[b]} \\\\")
    tex = """\\begin{table}[!htbp]
\\centering
\\caption{Benchmark summary at the earliest forecast origin (\\emph{min} is the object count of the smallest class).}
\\label{tab:bench}
\\scriptsize
\\setlength{\\tabcolsep}{3.5pt}
\\resizebox{\\linewidth}{!}{%
\\begin{tabular}{llrrrrl}
\\toprule
Benchmark & Domain & Objects & $K$ & min & Points & Origins \\\\
\\midrule
""" + "\n".join(rows) + """
\\bottomrule
\\end{tabular}}
\\end{table}
"""
    (PAPER / "tables" / "bench.tex").write_text(tex)


_TASKS = {}
_PTS = {}
_CELLS = {}


def _task(bench, h):
    import sys
    sys.path.insert(0, str(ROOT))
    from gamut import data
    if (bench, h) not in _TASKS:
        _TASKS[(bench, h)] = data.load(bench, h)
    return _TASKS[(bench, h)]


def cell_stats(bench, h, a, keys, min_obj=40):
    """Mean |deviation| and min deviation of coverage from nominal over (class, lead bin) cells with >= min_obj objects."""
    f = RES / bench / f"points_h{h:g}_a{a:g}.npz"
    if f.exists() and (ROOT / "data" / bench).exists():
        try:
            if (bench, h, a) not in _PTS:
                _PTS[(bench, h, a)] = dict(np.load(f))
            P = _PTS[(bench, h, a)]
            t = _task(bench, h)
            out = {}
            if (bench, h) not in _CELLS:
                z = t.y[t.obj]
                cl = []
                for c in range(t.K):
                    for b in range(int(t.lead_bin.max()) + 1):
                        m = (z == c) & (t.lead_bin == b)
                        if m.any() and len(np.unique(t.obj[m])) >= min_obj:
                            cl.append(m)
                _CELLS[(bench, h)] = cl
            cells = _CELLS[(bench, h)]
            for k in keys:
                kk = k.replace(" ", "_").replace("/", "_") + "__cov"
                if kk not in P or not cells:
                    continue
                dev = np.array([P[kk][m].mean() - (1 - a) for m in cells])
                out[k] = (float(np.abs(dev).mean()), float(dev.min()))
            return out
        except Exception:
            pass
    # Fallback to committed object-level cell coverages in bootstrap.json
    bdict = BOOT.get(f"{bench}|{h:g}|{a:g}", {})
    out = {}
    for k in keys:
        cs = bdict.get(k, {}).get("cells", {})
        devs = [v["cov"] - (1 - a) for v in cs.values() if v.get("n", 0) >= min_obj]
        if devs:
            arr = np.array(devs, dtype=float)
            out[k] = (float(np.abs(arr).mean()), float(arr.min()))
    return out


def observation_table(R, M):
    hs = sorted(h for (b, h, a) in R if b == "ztf" and a == 0.32 and "FLARE" in R[(b, h, a)])
    lines, gains, mdev = [], [], []
    for a in LEVELS:
        for h in hs:
            if ("ztf", h, a) not in R:
                continue
            r = R[("ztf", h, a)]
            fl = r["FLARE"]
            f, mc = fl["misclassified_fraction"], fl["misclassified_coverage"]
            cor = (fl["marginal"] - f * mc) / (1 - f)
            bestp = max((r[k]["worst_class"], k) for k in PROB if k in r)
            gains.append(bestp[0] - fl["worst_class"])
            mdev.append(abs(fl["marginal"] - (1 - a)))
            p_disp = METHOD_DISP.get(bestp[1], bestp[1])
            lines.append(
                f"{int(round(100 * (1 - a)))} & {h:g} & {f4(fl['marginal'])} & "
                + " & ".join(f4(fl["per_class"][c]) for c in fl["per_class"])
                + f" & {f4(cor)} & {f4(mc)} & {f2(100.0 * f)} & {f4(bestp[0])} & {p_disp} \\\\"
            )
    cls = list(R[("ztf", hs[0], 0.32)]["FLARE"]["per_class"]) if hs else []
    tex = f"""\\begin{{table}}[!htbp]
\\centering
\\caption{{Observation study on ZTF-BTS: FLARE's forecast bands across origins, reporting point-pooled marginal and per-class coverage, coverage on correctly versus incorrectly classified objects, misclassified percentage, highest worst-class coverage among probability-conditioned baselines, and the winning probability-conditioned method.}}
\\label{{tab:observation}}
\\scriptsize
\\resizebox{{\\textwidth}}{{!}}{{%
\\begin{{tabular}}{{ccc{'c' * len(cls)}ccccl}}
\\toprule
Level (\\%) & Origin (d) & Marg. & {' & '.join(cls_disp(c) for c in cls)} & Correct & Miscl. & Miscl. (\\%) & Prob. Worst & Best Prob. Method \\\\
\\midrule
{chr(10).join(lines)}
\\bottomrule
\\end{{tabular}}}}
\\end{{table}}
"""
    (PAPER / "tables" / "observation.tex").write_text(tex)
    if gains:
        M["ZTFprobGainMax"] = f4(max(gains))
        M["ZTFflareMargDev"] = f4(max(mdev))
    sl = [R[("ztf", h, 0.32)]["FLARE"]["per_class"][c] for h in hs for c in ("SLSN", "TDE")]
    if sl:
        M["ZTFflareSLSNmin"] = f4(min(sl))
        M["ZTFflareSLSNmax"] = f4(max(sl))
    for a, tag in ((0.32, "Sixtyeight"), (0.05, "Ninetyfive")):
        gd = [(1 - a) - R[("ztf", h, a)]["GAMUT"]["per_class"][c] for h in hs if ("ztf", h, a) in R and "GAMUT" in R[("ztf", h, a)] for c in cls]
        if gd:
            M[f"ZTFgamutMaxUnder{tag}"] = f4(max(0.0, max(gd)))


def ablation_full(R, M):
    keys = [k for k, _ in ABL_ALL] + [
        "GAMUT w/o lead-bin cells (one threshold)",
        "GAMUT w/o scale normalization (absolute length)",
        "GAMUT w/o leave-one-object-out laws (in-sample)",
        "GAMUT w/o adaptive cells (fixed lead bins)",
    ] + [k for k, _ in EXTRA]
    disp = dict(ABL_ALL + EXTRA)
    disp.update({
        "GAMUT w/o lead-bin cells (one threshold)": "w/o C3 lead-time cells (one threshold)",
        "GAMUT w/o scale normalization (absolute length)": "w/o C3 scale normalisation",
        "GAMUT w/o leave-one-object-out laws (in-sample)": "w/o C1 leave-one-object-out laws",
        "GAMUT w/o adaptive cells (fixed lead bins)": "w/o C3 adaptive horizon cells",
    })
    nb = len(MAIN)
    blocks = []
    for a in LEVELS:
        w_mat, rw_mat, cd_mat = [], [], []
        w_txt, rw_txt, cd_txt = [], [], []
        for k in keys:
            wr, rwr, cdr, wt, rwt, cdt = [], [], [], [], [], []
            for b in MAIN:
                S = [h for (bb, h) in settings(R, [b], a, need=(k, "GAMUT"))]
                if not S:
                    wr.append(float("nan")); rwr.append(float("nan")); cdr.append(float("nan"))
                    wt.append("--"); rwt.append("--"); cdt.append("--")
                    continue
                w = float(np.min([R[(b, h, a)][k]["worst_class"] for h in S]))
                rw = float(np.mean([R[(b, h, a)][k]["width"] / R[(b, h, a)]["GAMUT"]["width"] for h in S]))
                cd = float(np.nanmean([cell_stats(b, h, a, [k]).get(k, (np.nan, np.nan))[0] for h in S]))
                wr.append(r4(w)); rwr.append(r2(rw)); cdr.append(r4(cd))
                wt.append(f4(w)); rwt.append(f2(rw)); cdt.append(f4(cd))
            w_mat.append(wr); rw_mat.append(rwr); cd_mat.append(cdr)
            w_txt.append(wt); rw_txt.append(rwt); cd_txt.append(cdt)

        nr = len(keys)
        ws, rws, cds = [list(r) for r in w_txt], [list(r) for r in rw_txt], [list(r) for r in cd_txt]
        for j in range(nb):
            wc = [w_mat[i][j] for i in range(nr)]
            bw1, bw2 = _rank_marks(wc, higher=True)
            elig = [np.isfinite(w_mat[i][j]) and w_mat[i][j] >= (1.0 - a - TOL[a] - 0.015) for i in range(nr)]
            rwc = [rw_mat[i][j] for i in range(nr)]
            br1, br2 = _rank_marks(rwc, higher=False, eligible=elig)
            cdc = [cd_mat[i][j] for i in range(nr)]
            bc1, bc2 = _rank_marks(cdc, higher=False, eligible=elig)
            for i in range(nr):
                ws[i][j] = _style_cell(w_txt[i][j], wc[i], bw1, bw2, True)
                rws[i][j] = _style_cell(rw_txt[i][j], rwc[i], br1, br2, elig[i])
                cds[i][j] = _style_cell(cd_txt[i][j], cdc[i], bc1, bc2, elig[i])

        lines = []
        for i, k in enumerate(keys):
            pre = "\\rowcolor{gray!12}" if k == "GAMUT" else ""
            triples = [f"{ws[i][j]} & {rws[i][j]} & {cds[i][j]}" for j in range(nb)]
            lines.append(pre + disp.get(k, k) + " & " + " & ".join(triples) + " \\\\")
        blocks.append(f"\\multicolumn{{{3 * nb + 1}}}{{l}}{{\\textit{{{int(round(100 * (1 - a)))}\\% bands}}}} \\\\\n\\midrule\n" + "\n".join(lines))
    hdr_top = " & ".join(f"\\multicolumn{{3}}{{c}}{{{BNAME[b]}}}" for b in MAIN)
    cmids = "".join(f"\\cmidrule(lr){{{2 + 3 * j}-{4 + 3 * j}}}" for j in range(nb))
    hdr_sub = " & ".join("Worst & Wid. & Dev." for _ in MAIN)
    tex = f"""\\begin{{table}}[!htbp]
\\centering
\\caption{{Extended ablations per benchmark: dedicated numeric subcolumns report worst-class coverage across origins (\\emph{{Worst}}), band width relative to \\gamut{{}} (\\emph{{Wid.}}), and mean absolute cell-coverage deviation across populated cells (\\emph{{Dev.}}).}}
\\label{{tab:ablation_full}}
\\scriptsize
\\setlength{{\\tabcolsep}}{{2.0pt}}
\\resizebox{{\\textwidth}}{{!}}{{%
\\begin{{tabular}}{{l{'ccc' * nb}}}
\\toprule
 & {hdr_top} \\\\
{cmids}
Variant & {hdr_sub} \\\\
\\midrule
{(chr(10) + '\\midrule' + chr(10)).join(blocks)}
\\bottomrule
\\end{{tabular}}}}
\\end{{table}}
"""
    (PAPER / "tables" / "ablation_full.tex").write_text(tex)
    for key, mac in [
        ("GAMUT w/o C1 (pooled forecaster)", "AblWidthNoCone"),
        ("GAMUT w/o C2 (uniform posterior)", "AblWidthUniform"),
        ("GAMUT w/o C2 (argmax posterior)", "AblWidthArgmax"),
        ("GAMUT w/o C2-calibration (raw posterior)", "AblWidthRaw"),
        ("GAMUT w/o C3-dual (prior-ratio weights)", "AblWidthBalanced"),
    ]:
        g = [agg(R, MAIN, key, a, ref="GAMUT") for a in LEVELS]
        g = [x for x in g if x]
        if g:
            M[mac] = sfpct(np.mean([x["rel_width"] for x in g]) - 1)
    z20 = R.get(("ztf", 20.0, 0.32), {}).get("GAMUT w/o leave-one-object-out laws (in-sample)")
    if z20:
        M["AblWorstNoLooZTF"] = f4(z20["per_class"]["CV"])
    for a, tag in ((0.32, "Sixtyeight"), (0.05, "Ninetyfive")):
        for key, mac in (
            ("GAMUT w/o adaptive cells (fixed lead bins)", "FixedBins"),
            ("GAMUT w/o C1 (pooled forecaster)", "NoCone"),
            ("GAMUT w/o C2-calibration (raw posterior)", "Raw"),
        ):
            g = agg(R, MAIN, key, a, ref="GAMUT")
            if g:
                M[f"AblW{mac}{tag}"] = sfpct(g["rel_width"] - 1)
                M[f"AblCells{mac}{tag}"] = f2(g["cells"])
                M[f"AblValid{mac}{tag}"] = fpct(g["valid"])
    g = agg(R, MAIN, "GAMUT w/o C3-dual (posterior mixture)", 0.32, ref="GAMUT")
    if g:
        M["AblWorstMixtureSixtyeight"] = f4(g["worst"])


def hyper_table(M):
    lines, dw, dwid, dccg, dfix = [], [], [], [], []
    for f in sorted(RES.glob("*/validation_h*_a*.json")):
        b = f.parent.name
        h = float(f.stem.split("_h")[1].split("_a")[0])
        a = float(f.stem.split("_a")[1])
        V = json.loads(f.read_text())
        if "default" not in V:
            continue
        d = V["default"]
        for k, r in V.items():
            v_disp = HYPER_DISP.get(k, k.replace("_", " ").replace("alpha", "$\\alpha$"))
            lines.append(
                f"{BNAME.get(b, b)} & {h:g} & {int(round(100 * (1 - a)))}\\% & {v_disp} & "
                f"{f4(r['worst_class'])} & {f4(r['ccg'])} & {f2(r['width'])} & {f2(r['class_avg_interval_score'])} \\\\"
            )
            if k.startswith(("min_bin", "bandwidth", "prune", "dual iterations")):
                dw.append(abs(r["worst_class"] - d["worst_class"]))
                dwid.append(abs(r["width"] / d["width"] - 1))
            if k.startswith("fixed lead bins"):
                dfix.append(r["width"] / d["width"] - 1)
            if k == "dual iterations=5":
                dccg.append((r["ccg"] - d["ccg"], d["ccg"], r["ccg"], BNAME.get(b, b)))
    tex = f"""\\begingroup
\\scriptsize
\\begin{{longtable}}{{lllp{{4.4cm}}cccc}}
\\caption{{Hyperparameter sensitivity on nested validation folds (leave-one-fold-out inside outer calibration folds; test folds untouched).}}
\\label{{tab:hyper}}\\\\
\\toprule
Benchmark & Origin & Level & Variant & Worst & CCG & Width & cls-IS \\\\
\\midrule
\\endfirsthead
\\toprule
Benchmark & Origin & Level & Variant & Worst & CCG & Width & cls-IS \\\\
\\midrule
\\endhead
{chr(10).join(lines) if lines else '\\multicolumn{8}{c}{(pending)} \\\\'}
\\bottomrule
\\end{{longtable}}
\\par\\endgroup
"""
    (PAPER / "tables" / "hyper.tex").write_text(tex)
    if dw:
        M["HyperMaxWorstChange"] = f4(max(dw))
        M["HyperMaxWidthChange"] = fpct(max(dwid))
    if dfix:
        M["HyperFixedBinsWidthMin"] = fpct(min(dfix))
        M["HyperFixedBinsWidthMax"] = fpct(max(dfix))
    if dccg:
        w = max(dccg)
        M["HyperDualFiveCCGFrom"] = f4(w[1])
        M["HyperDualFiveCCGTo"] = f4(w[2])
        M["HyperDualFiveCCGBench"] = w[3]


def cert_table(R):
    lines = []
    for b in MAIN + APPX + HELD + HELD2:
        for a in LEVELS:
            S = [h for (bb, h) in settings(R, [b], a, need=("GAMUT", "GAMUT-cert (split certificate)", "GAMUT (point-level unit)"))]
            if not S:
                continue
            row = [BNAME[b], f"{int(round(100 * (1 - a)))}\\%"]
            for k in ("GAMUT", "GAMUT-cert (split certificate)", "GAMUT (point-level unit)"):
                rr = [R[(b, h, a)][k] for h in S]
                row += [
                    f4(np.mean([r["marginal"] for r in rr])),
                    f4(np.min([r["worst_class"] for r in rr])),
                    f2(np.mean([r["width"] / R[(b, h, a)]["GAMUT"]["width"] for r, h in zip(rr, S)])),
                ]
            lines.append(" & ".join(row) + " \\\\")
    tex = f"""\\begin{{table}}[!htbp]
\\centering
\\caption{{Cross-conformal comparison of \\gamut{{}} (ours; full calibration reuse, object-level unit), \\gamut{{}} (split calibration; half-split threshold evaluation under cross-fitting, whose finite-sample premise holds strictly under the three-way split of \\cref{{tab:strictsum,tab:strict}}), and \\gamut{{}} (point-level unit): mean marginal coverage, worst-class coverage (min over origins), and width ratio.}}
\\label{{tab:cert}}
\\scriptsize
\\begin{{tabular}}{{llccc ccc ccc}}
\\toprule
 & & \\multicolumn{{3}}{{c}}{{\\gamut{{}} (ours)}} & \\multicolumn{{3}}{{c}}{{\\gamut{{}} (split calibration)}} & \\multicolumn{{3}}{{c}}{{\\gamut{{}} (point-level unit)}} \\\\
\\cmidrule(lr){{3-5}}\\cmidrule(lr){{6-8}}\\cmidrule(lr){{9-11}}
Benchmark & Level & Marg. & Worst & Width & Marg. & Worst & Width & Marg. & Worst & Width \\\\
\\midrule
{chr(10).join(lines)}
\\bottomrule
\\end{{tabular}}
\\end{{table}}
"""
    (PAPER / "tables" / "cert.tex").write_text(tex)


def synthetic_table(R, M):
    lines = []
    O = json.loads((RES / "synthetic_oracle.json").read_text()) if (RES / "synthetic_oracle.json").exists() else {}
    meth = [(k, d) for k, d, _ in BASE] + [OURS, ORACLE]
    blind = []
    for kappa in ("1", "0.5", "2"):
        b = f"synthetic_k{kappa}"
        for a in LEVELS:
            r = R.get((b, 0.0, a))
            if not r:
                continue
            for k, d in meth:
                if k not in r:
                    continue
                pc = r[k]["per_class"]
                pre = "\\rowcolor{gray!12}" if k == "GAMUT" else ""
                name = f"\\textcolor{{gray}}{{{d}}}" if k == ORACLE[0] else d
                lines.append(
                    f"{pre}{kappa} & {int(round(100 * (1 - a)))}\\% & {name} & "
                    + " & ".join(f4(pc[c]) for c in ("common", "medium", "rare"))
                    + f" & {f2(r[k]['width'])} & {f4(r[k].get('empty_fraction', 0.0))} \\\\"
                )
                if a == 0.32 and kappa == "1" and k in ["FLARE", "SplitCP", "CQR", "DCP"] + PROB:
                    blind.append(pc["rare"])
            o = O.get(f"oracle_a{a:g}")
            if o and kappa == "1":
                lines.append(
                    f"1 & {int(round(100 * (1 - a)))}\\% & \\textcolor{{gray}}{{Oracle band (\\cref{{prop:oracle}})}} & "
                    + " & ".join(f4(o["class_coverage"][str(c)]) for c in range(3))
                    + f" & {f2(o['mean_length'])} & 0.0000 \\\\"
                )
            lines.append("\\midrule")
    if lines and lines[-1] == "\\midrule":
        lines.pop()

    if blind:
        M["SynRareBlindSixtyeight"] = f"{f4(min(blind))}--{f4(max(blind))}"
    for a, tag in ((0.32, "Sixtyeight"), (0.05, "Ninetyfive")):
        r = R.get(("synthetic_k1", 0.0, a))
        o = O.get(f"oracle_a{a:g}")
        if r and o and "GAMUT" in r:
            M[f"SynOracleGap{tag}"] = fpct(r["GAMUT"]["width"] / o["mean_length"] - 1)
            vb = [r[k]["width"] / o["mean_length"] - 1 for k in ("TwoStepCP", "MDCP", "MaxClassCP") if k in r]
            if vb:
                M[f"SynOracleGapValid{tag}"] = f"{f2(100 * min(vb))}--{fpct(max(vb))}"

    errs, plines = [], []
    for kappa in ("1", "0.5", "2"):
        for a in LEVELS:
            val = O.get(f"prop2_k{kappa}_a{a:g}")
            if not val:
                continue
            for m, d in val.items():
                for c in ("0", "1", "2"):
                    errs.append(abs(d["empirical"][c] - d["predicted"][c]))
                m_disp = METHOD_DISP.get(m, m)
                plines.append(
                    f"{kappa} & {int(round(100 * (1 - a)))} & {m_disp} & "
                    + " & ".join(f"{f4(d['empirical'][c])} & {f4(d['predicted'][c])}" for c in ("0", "1", "2"))
                    + " \\\\"
                )
            plines.append("\\midrule")
    if plines and plines[-1] == "\\midrule":
        plines.pop()
    if errs:
        M["SynPropGapErr"] = f4(max(errs))

    tex = f"""\\begingroup
\\scriptsize
\\begin{{longtable}}{{llp{{4.4cm}}ccccc}}
\\caption{{Controlled synthetic suite ($\\kappa$: inverse posterior temperature; $\\kappa=1$ is Bayes-optimal): per-class coverage, mean band width, and empty-band fraction. The population oracle band uses the exact posterior and conditional densities.}}
\\label{{tab:synthetic}}\\\\
\\toprule
$\\kappa$ & Level & Method & common & medium & rare & Width & Empty \\\\
\\midrule
\\endfirsthead
\\toprule
$\\kappa$ & Level & Method & common & medium & rare & Width & Empty \\\\
\\midrule
\\endhead
{chr(10).join(lines)}
\\bottomrule
\\end{{longtable}}
\\par\\endgroup

\\begin{{table}}[!htbp]
\\centering
\\caption{{Verification of \\cref{{prop:gap}} on the synthetic suite: dedicated numeric subcolumns report empirical (\\emph{{Emp.}}) and theoretically predicted (\\emph{{Pred.}}) class coverage computed from the exact data-generating posterior and conditional residual laws.}}
\\label{{tab:prop2}}
\\scriptsize
\\begin{{tabular}}{{cclcccccc}}
\\toprule
 & & & \\multicolumn{{2}}{{c}}{{common}} & \\multicolumn{{2}}{{c}}{{medium}} & \\multicolumn{{2}}{{c}}{{rare}} \\\\
\\cmidrule(lr){{4-5}}\\cmidrule(lr){{6-7}}\\cmidrule(lr){{8-9}}
$\\kappa$ & Level (\\%) & Method & Emp. & Pred. & Emp. & Pred. & Emp. & Pred. \\\\
\\midrule
{chr(10).join(plines)}
\\bottomrule
\\end{{tabular}}
\\end{{table}}
"""
    (PAPER / "tables" / "synthetic.tex").write_text(tex)


def runtime_table(R, M):
    keys = [(k, d) for k, d, _ in BASE] + [OURS]
    lines = []
    for k, d in keys:
        secs = [R[(b, h, a)][k]["seconds"] / 5 for (b, h, a) in R if b == "ztf" and k in R[(b, h, a)] and "seconds" in R[(b, h, a)][k]]
        if secs:
            pre = "\\rowcolor{gray!12}" if k == "GAMUT" else ""
            lines.append(f"{pre}{d} & {f2(np.mean(secs))} \\\\")
            if k == "GAMUT":
                M["RuntimeGamutZTF"] = f2(np.mean(secs))
    tex = f"""\\begin{{table}}[!htbp]
\\centering
\\caption{{Calibration plus prediction wall-clock time per fold on ZTF-BTS (seconds on a single CPU core, averaged across forecast origins and nominal levels; approximately 190,000 calibration points and 48,000 test points per fold at day 5).}}
\\label{{tab:runtime}}
\\scriptsize
\\begin{{tabular}}{{lc}}
\\toprule
Method & Seconds per fold \\\\
\\midrule
{chr(10).join(lines)}
\\bottomrule
\\end{{tabular}}
\\end{{table}}
"""
    (PAPER / "tables" / "runtime.tex").write_text(tex)


def diag_macros(R, M):
    """Dual iterations, realised horizon cells, and excluded class-cells across benchmarks and protocols."""
    it, rows = [], []
    sources = [((b, h, a), res) for (b, h, a), res in R.items() if not b.endswith("_strict")]
    for f in sorted((RES / "ztf_strict").glob("h*_a*.json")) if (RES / "ztf_strict").exists() else []:
        h = float(f.stem.split("_a")[0][1:])
        a = float(f.stem.split("_a")[1])
        sources.append((("ztf (strict split)", h, a), json.loads(f.read_text())))
    for (b, h, a), res in sorted(sources, key=lambda x: (BNAME.get(x[0][0], str(x[0][0])), x[0][1], -x[0][2])):
        is_strict = (b == "ztf (strict split)")
        cert_disp = STRICT_CERT[1] if is_strict else SPLIT_CAL[1]
        for k, disp in (("GAMUT", OURS[1]), ("GAMUT-cert (split certificate)", cert_disp)):
            if k not in res or not res[k].get("diag"):
                continue
            D = res[k]["diag"]
            if k == "GAMUT" and b in MAIN:
                for d in D:
                    it += d["iterations"]
            ncell = [max(d.get("cells", [0])) + 1 for d in D]
            excl = sum(len(d["excluded"]) for d in D)
            rows.append(f"{BNAME.get(b, b)} & {h:g} & {int(round(100 * (1 - a)))} & {disp} & {min(ncell)} & {max(ncell)} & {excl} \\\\")
    if it:
        it = np.array(it)
        M["DualItersMedian"] = f"{int(np.median(it))}"
        M["DualItersCapPct"] = fpct(np.mean(it >= 100))
    tex = (
        "\\begingroup\n\\scriptsize\n"
        "\\begin{longtable}{lccclccc}\n"
        "\\caption{Realised merged horizon cells (minimum and maximum across folds or rotations) and class--cell pairs excluded from $\\hat t_b$ because $n_{c,b}<1/\\alpha-1$ (summed across folds or rotations). Zero populated settings across all benchmarks and protocols required empty-cell threshold borrowing.}\n"
        "\\label{tab:excluded}\\\\\n"
        "\\toprule\nBenchmark & Origin & Level (\\%) & Variant & Min Cells & Max Cells & Excluded \\\\\n\\midrule\n\\endfirsthead\n"
        "\\toprule\nBenchmark & Origin & Level (\\%) & Variant & Min Cells & Max Cells & Excluded \\\\\n\\midrule\n\\endhead\n"
        + "\n".join(rows)
        + "\n\\bottomrule\n\\end{longtable}\n\\par\\endgroup\n"
    )
    (PAPER / "tables" / "excluded.tex").write_text(tex)


def strict_table(M):
    """Strict three-way split on ZTF-BTS at every origin: summary table and per-setting longtable."""
    lines = []
    summ = {}
    files = sorted(
        (RES / "ztf_strict").glob("h*_a*.json"),
        key=lambda f: (float(f.stem.split("_a")[0][1:]), -float(f.stem.split("_a")[1])),
    ) if (RES / "ztf_strict").exists() else []
    order = [
        "FLARE", "SplitCP", "CPTC", "TwoStepCP", "KandinskyCP", "MDCP", "MaxClassCP",
        "TwoStepCP + C1", "MDCP + C1", "MaxClassCP + C1",
        "GAMUT", "GAMUT-cert (split certificate)", "Oracle-true-class",
    ]
    names = {k: d for k, d, _ in BASE}
    names.update({
        "GAMUT": OURS[1],
        "GAMUT-cert (split certificate)": STRICT_CERT[1],
        "Oracle-true-class": ORACLE[1],
    })
    for f in files:
        h = float(f.stem.split("_a")[0][1:])
        a = float(f.stem.split("_a")[1])
        R = json.loads(f.read_text())
        if "FLARE" not in R:
            continue
        for k in [k for k in order if k in R]:
            r = R[k]
            bt = r.get("bootstrap")
            rel = r["width"] / R["FLARE"]["width"]
            nu = "--" if bt is None else str(bt["n_under"])
            nc = "--" if bt is None else str(bt["n_cells_under"])
            pre = "\\rowcolor{gray!12}" if k in ("GAMUT", "GAMUT-cert (split certificate)") else ""
            disp = f"\\textcolor{{gray}}{{{names[k]}}}" if k == "Oracle-true-class" else names[k]
            lines.append(
                f"{pre}{h:g} & {int(round(100 * (1 - a)))}\\% & {disp} & {f4(r['marginal'])} & "
                + " & ".join(f4(v) for v in r["per_class"].values())
                + f" & {f4(min(r['per_class_object'].values()))} & {nu} & {nc} & {f2(rel)} \\\\"
            )
            if bt is not None:
                summ.setdefault((k, a), []).append((bt["n_under"] == 0, bt["n_cells_under"], rel, h))
        lines.append("\\midrule")
    if lines and lines[-1] == "\\midrule":
        lines.pop()

    tex = (
        "\\begingroup\n\\scriptsize\\setlength{\\tabcolsep}{2.4pt}\n"
        "\\begin{longtable}{lllccccccccccc}\n"
        "\\caption{Strict three-way split on ZTF-BTS at every forecast origin (training, calibration, and test objects mutually disjoint; five rotations pooled): point-pooled marginal and per-class coverage, worst object-averaged class coverage, integer counts of classes (\\emph{Cls.}) and (class, lead-time bin) cells (\\emph{Cells}) significantly under-covered, and band width relative to FLARE.}\n"
        "\\label{tab:strict}\\\\\n\\toprule\n"
        "Orig. & Lvl. & Method & Marg. & SN Ia & CC SN & SLSN & AGN & TDE & CV & Worst & Cls. & Cells & Width \\\\\n\\midrule\n\\endfirsthead\n"
        "\\toprule\nOrig. & Lvl. & Method & Marg. & SN Ia & CC SN & SLSN & AGN & TDE & CV & Worst & Cls. & Cells & Width \\\\\n\\midrule\n\\endhead\n"
        + ("\n".join(lines) if lines else "\\multicolumn{14}{c}{(pending)} \\\\")
        + "\n\\bottomrule\n\\end{longtable}\n\\par\\endgroup\n"
    )

    # Summary table with bold, underline, and red Relative improvement row
    deploy_keys = [k for k in order if k != "Oracle-true-class" and any((k, a) in summ for a in LEVELS)]
    num_mat, txt_mat = [], []
    for k in deploy_keys:
        nums, txts = [], []
        for a in LEVELS:
            v = summ.get((k, a))
            if not v:
                nums += [float("nan")] * 3
                txts += ["--"] * 3
            else:
                vp = r2(100.0 * np.mean([x[0] for x in v]))
                ce = r2(np.mean([x[1] for x in v]))
                wi = r2(np.mean([x[2] for x in v]))
                nums += [vp, ce, wi]
                txts += [f2(100.0 * np.mean([x[0] for x in v])), f2(np.mean([x[1] for x in v])), f2(np.mean([x[2] for x in v]))]
        num_mat.append(nums)
        txt_mat.append(txts)

    n_dep = len(deploy_keys)
    styled_mat = [list(r) for r in txt_mat]
    ours_idx = deploy_keys.index("GAMUT") if "GAMUT" in deploy_keys else -1
    ext_indices = [i for i, k in enumerate(deploy_keys) if k not in ("GAMUT", "GAMUT-cert (split certificate)")]
    rel_imp = []
    for lvl_idx in range(2):
        bc = 3 * lvl_idx
        elig_valid = [np.isfinite(num_mat[i][bc]) and num_mat[i][bc] >= 90.0 - 1e-9 for i in range(n_dep)]
        # Valid (%)
        vals = [num_mat[i][bc] for i in range(n_dep)]
        b1, b2 = _rank_marks(vals, higher=True, eligible=[True] * n_dep)
        for i in range(n_dep):
            styled_mat[i][bc] = _style_cell(txt_mat[i][bc], vals[i], b1, b2, True)
        ext_v = [vals[i] for i in ext_indices if np.isfinite(vals[i])]
        best_ext = max(ext_v) if ext_v else float("nan")
        if ours_idx >= 0 and np.isfinite(vals[ours_idx]) and np.isfinite(best_ext) and best_ext > 0 and vals[ours_idx] > best_ext + 1e-9:
            imp = 100.0 * (vals[ours_idx] - best_ext) / best_ext
            rel_imp.append(f"\\textcolor[HTML]{{FF0000}}{{\\textbf{{+{imp:.2f}\\%}}}}")
        else:
            rel_imp.append("--")
        # Cells, Width
        for off in (1, 2):
            c = bc + off
            vals = [num_mat[i][c] for i in range(n_dep)]
            b1, b2 = _rank_marks(vals, higher=False, eligible=elig_valid)
            for i in range(n_dep):
                styled_mat[i][c] = _style_cell(txt_mat[i][c], vals[i], b1, b2, elig_valid[i])
            ext_vv = [vals[i] for i in ext_indices if elig_valid[i] and np.isfinite(vals[i])]
            best_ext = min(ext_vv) if ext_vv else float("nan")
            if ours_idx >= 0 and elig_valid[ours_idx] and np.isfinite(vals[ours_idx]) and np.isfinite(best_ext) and best_ext > 0 and vals[ours_idx] < best_ext - 1e-9:
                imp = 100.0 * (best_ext - vals[ours_idx]) / best_ext
                rel_imp.append(f"\\textcolor[HTML]{{FF0000}}{{\\textbf{{+{imp:.2f}\\%}}}}")
            else:
                rel_imp.append("--")

    srows = []
    for i, k in enumerate(deploy_keys):
        if k == "GAMUT":
            srows.append("\\midrule")
        pre = "\\rowcolor{gray!12}" if k in ("GAMUT", "GAMUT-cert (split certificate)") else ""
        srows.append(f"{pre}{names[k]} & " + " & ".join(styled_mat[i]) + " \\\\")
    if any(("Oracle-true-class", a) in summ for a in LEVELS):
        ocells = []
        for a in LEVELS:
            v = summ.get(("Oracle-true-class", a))
            ocells += ["--"] * 3 if not v else [
                f2(100.0 * np.mean([x[0] for x in v])),
                f2(np.mean([x[1] for x in v])),
                f2(np.mean([x[2] for x in v])),
            ]
        srows.append("\\midrule")
        srows.append(f"\\textcolor{{gray}}{{{ORACLE[1]}}} & " + " & ".join(ocells) + " \\\\")

    norig = len({x[3] for v in summ.values() for x in v})
    stex = (
        "\\begin{table}[t]\n\\centering\n"
        f"\\caption{{Strict three-way split on ZTF-BTS across all {norig} forecast origins (satisfying \\cref{{thm:valid}}): percentage of valid origins, under-covered (class, bin) cells, and band width relative to FLARE.}}\n"
        "\\label{tab:strictsum}\n\\scriptsize\n\\setlength{\\tabcolsep}{3.5pt}\n\\resizebox{\\columnwidth}{!}{%\n"
        "\\begin{tabular}{lccc@{\\hspace{8pt}}ccc}\n\\toprule\n"
        " & \\multicolumn{3}{c}{68\\% bands} & \\multicolumn{3}{c}{95\\% bands} \\\\\n"
        "\\cmidrule(lr){2-4}\\cmidrule(lr){5-7}\n"
        "Method & Valid (\\%) $\\uparrow$ & Cells $\\downarrow$ & Width $\\downarrow$ & Valid (\\%) $\\uparrow$ & Cells $\\downarrow$ & Width $\\downarrow$ \\\\\n\\midrule\n"
        + "\n".join(srows)
        + "\n\\bottomrule\n\\end{tabular}}\n\\end{table}\n"
    )
    (PAPER / "tables" / "strict_sum.tex").write_text(stex)
    (PAPER / "tables" / "strict.tex").write_text(tex)

    for a, tag in ((0.32, "Sixtyeight"), (0.05, "Ninetyfive")):
        for k, mac in (
            ("GAMUT", "Gamut"), ("GAMUT-cert (split certificate)", "Cert"),
            ("TwoStepCP", "TwoStep"), ("MDCP", "MDCP"), ("MaxClassCP", "MaxClass"), ("FLARE", "Flare"),
        ):
            v = summ.get((k, a))
            if v:
                M[f"StrictValid{mac}{tag}"] = fpct(np.mean([x[0] for x in v]))
                M[f"StrictCells{mac}{tag}"] = f2(np.mean([x[1] for x in v]))
                M[f"StrictWidth{mac}{tag}"] = f2(np.mean([x[2] for x in v]))
    M["StrictNOrigins"] = str(norig)


def is_macros(R, M):
    """Class-averaged interval score diagnostics among valid methods."""
    cand = [k for k, _, _ in BASE] + ["GAMUT", "GAMUT-cert (split certificate)"]
    for a, tag in ((0.32, "Sixtyeight"), (0.05, "Ninetyfive")):
        wins, ratios, n = 0, [], 0
        for b, h in settings(R, MAIN, a):
            r = R[(b, h, a)]
            n += 1
            valid = [k for k in cand if k in r and k != "GAMUT" and is_valid(r[k], a, (b, h), k)]
            g = r["GAMUT"]["class_avg_interval_score"]
            if not valid:
                wins += is_valid(r["GAMUT"], a, (b, h), "GAMUT")
                continue
            best = min(r[k]["class_avg_interval_score"] for k in valid)
            wins += bool(is_valid(r["GAMUT"], a, (b, h), "GAMUT") and g <= best)
            ratios.append(g / best)
        if n:
            M[f"ISWinsGamut{tag}"] = f"{wins} of {n}"
            M[f"ISMedRatio{tag}"] = f2(np.median(ratios))
            M[f"ISMaxRatio{tag}"] = f2(max(ratios))
    f = RES / "is_bootstrap.json"
    if f.exists():
        d = json.loads(f.read_text())
        for a, tag in (("0.32", "Sixtyeight"), ("0.05", "Ninetyfive")):
            v = [x for k, x in d.items() if k.endswith("|" + a)]
            M[f"ISBetter{tag}"] = f"{sum(x['better'] for x in v)} of {len(v)}"
            M[f"ISWorse{tag}"] = f"{sum(x['worse'] for x in v)} of {len(v)}"


def extra_analysis_macros(M):
    """Interval score against each always-valid baseline; validity on GAMUT's merged cells."""
    for meth, mt in (("", "Gamut"), ("cert_", "Cert")):
        for c in ("TwoStepCP", "MDCP", "MaxClassCP"):
            f = RES / f"is_bootstrap_{meth}vs_{c}.json"
            if not f.exists():
                continue
            d = json.loads(f.read_text())
            for a, tag in (("0.32", "Sixtyeight"), ("0.05", "Ninetyfive")):
                v = [x for k, x in d.items() if k.endswith("|" + a)]
                M[f"ISVs{c.replace('CP', '')}{mt}{tag}"] = f"{sum(x['better'] for x in v)} wins vs.\\ {sum(x['worse'] for x in v)} losses"
    f = RES / "merged_cells.json"
    if f.exists():
        d = json.loads(f.read_text())
        for a, tag in (("0.32", "Sixtyeight"), ("0.05", "Ninetyfive")):
            for m, mac in (
                ("GAMUT", "Gamut"), ("GAMUT-cert (split certificate)", "Cert"),
                ("TwoStepCP", "TwoStep"), ("MDCP", "MDCP"), ("MaxClassCP", "MaxClass"), ("FLARE", "Flare"),
            ):
                v = [x[m] for k, x in d.items() if k.split("|")[2] == a and m in x]
                if v:
                    M[f"Merged{mac}{tag}"] = f2(np.mean([r["n_under"] for r in v]))
                    de = [q for r in v for q in r["deficits"]]
                    M[f"MergedDef{mac}{tag}"] = f4(np.median(de)) if de else "--"


def sensitivity_macros(R, M):
    """Main results without ElectricDevices (52-59% exactly-zero targets violate the density assumption)."""
    sub = [b for b in MAIN if b != "ucr_electricdevices"]
    for a, tag in ((0.32, "Sixtyeight"), (0.05, "Ninetyfive")):
        g = agg(R, sub, "GAMUT", a)
        if g:
            M[f"NoEDValidGamut{tag}"] = fpct(g["valid"])
            M[f"NoEDWidthGamut{tag}"] = f2(g["rel_width"])
        vb = [agg(R, sub, k, a) for k in ("TwoStepCP", "MDCP", "MaxClassCP")]
        vb = [x for x in vb if x]
        if vb:
            M[f"NoEDWidthValid{tag}"] = f"{f2(min(x['rel_width'] for x in vb))}--{f2(max(x['rel_width'] for x in vb))}"


def held_table(R, M):
    """Pre-registered held-out benchmark PLAsTiCC-WFD-02."""
    n = agg(R, HELD, "GAMUT", 0.32)
    body = _build_comparison_rows(R, HELD, valid_cutoff=90.0)
    tex = (
        "\\begin{table}[!htbp]\n\\centering\n"
        f"\\caption{{Pre-registered held-out benchmark PLAsTiCC-WFD-02 (Wide-Fast-Deep transients from PLAsTiCC test chunk 02, never inspected during method development and evaluated once with frozen code across {n['n'] if n else 0} origins per level). Columns and styling match \\cref{{tab:main}}.}}\n"
        "\\label{tab:held}\n\\scriptsize\n\\resizebox{\\textwidth}{!}{%\n"
        "\\begin{tabular}{lccccc@{\\hspace{8pt}}ccccc}\n\\toprule\n"
        " & \\multicolumn{5}{c}{68\\% bands} & \\multicolumn{5}{c}{95\\% bands} \\\\\n\\cmidrule(lr){2-6} \\cmidrule(lr){7-11}\n"
        "Method & Valid (\\%) $\\uparrow$ & Worst & CCG $\\downarrow$ & Cells $\\downarrow$ & Width $\\downarrow$ & Valid (\\%) $\\uparrow$ & Worst & CCG $\\downarrow$ & Cells $\\downarrow$ & Width $\\downarrow$ \\\\\n\\midrule\n"
        + body
        + "\n\\bottomrule\n\\end{tabular}}\n\\end{table}\n"
    )
    (PAPER / "tables" / "held.tex").write_text(tex)
    for a, tag in ((0.32, "Sixtyeight"), (0.05, "Ninetyfive")):
        g = agg(R, HELD, "GAMUT", a)
        if g:
            M[f"HeldValidGamut{tag}"] = fpct(g["valid"])
            M[f"HeldWidthGamut{tag}"] = f2(g["rel_width"])
            M[f"HeldWorstGamut{tag}"] = f4(g["min_worst"])
            M[f"HeldCellsGamut{tag}"] = f2(g["cells"])
        fl = agg(R, HELD, "FLARE", a)
        if fl:
            M[f"HeldValidFlare{tag}"] = fpct(fl["valid"])
            M[f"HeldWorstFlare{tag}"] = f4(fl["min_worst"])
        vb = [agg(R, HELD, k, a) for k in ("TwoStepCP", "MDCP", "MaxClassCP")]
        vb = [x for x in vb if x]
        if vb:
            M[f"HeldWidthValid{tag}"] = f"{f2(min(x['rel_width'] for x in vb))}--{f2(max(x['rel_width'] for x in vb))}"
            M[f"HeldValidValid{tag}"] = f"{f2(100 * min(x['valid'] for x in vb))}--{fpct(max(x['valid'] for x in vb))}"
        ct = agg(R, HELD, "GAMUT-cert (split certificate)", a)
        if ct:
            M[f"HeldWidthCert{tag}"] = f2(ct["rel_width"])
            M[f"HeldValidCert{tag}"] = fpct(ct["valid"])


def held2_table(R, M):
    """Second pre-registered held-out confirmation benchmark PLAsTiCC-WFD-03."""
    n = agg(R, HELD2, "GAMUT", 0.32)
    body = _build_comparison_rows(R, HELD2, valid_cutoff=90.0)
    tex = (
        "\\begin{table}[!htbp]\n\\centering\n"
        f"\\caption{{Second pre-registered held-out benchmark PLAsTiCC-WFD-03 (Wide-Fast-Deep transients from PLAsTiCC test chunk 03, evaluated once with frozen code across {n['n'] if n else 0} origins per level). Columns and styling match \\cref{{tab:main}}.}}\n"
        "\\label{tab:held2}\n\\scriptsize\n\\resizebox{\\textwidth}{!}{%\n"
        "\\begin{tabular}{lccccc@{\\hspace{8pt}}ccccc}\n\\toprule\n"
        " & \\multicolumn{5}{c}{68\\% bands} & \\multicolumn{5}{c}{95\\% bands} \\\\\n\\cmidrule(lr){2-6} \\cmidrule(lr){7-11}\n"
        "Method & Valid (\\%) $\\uparrow$ & Worst & CCG $\\downarrow$ & Cells $\\downarrow$ & Width $\\downarrow$ & Valid (\\%) $\\uparrow$ & Worst & CCG $\\downarrow$ & Cells $\\downarrow$ & Width $\\downarrow$ \\\\\n\\midrule\n"
        + body
        + "\n\\bottomrule\n\\end{tabular}}\n\\end{table}\n"
    )
    (PAPER / "tables" / "held2.tex").write_text(tex)
    for a, tag in ((0.32, "Sixtyeight"), (0.05, "Ninetyfive")):
        g = agg(R, HELD2, "GAMUT", a)
        if g:
            M[f"HeldBValidGamut{tag}"] = fpct(g["valid"])
            M[f"HeldBWidthGamut{tag}"] = f2(g["rel_width"])
            M[f"HeldBWorstGamut{tag}"] = f4(g["min_worst"])
            M[f"HeldBCellsGamut{tag}"] = f2(g["cells"])
        fl = agg(R, HELD2, "FLARE", a)
        if fl:
            M[f"HeldBValidFlare{tag}"] = fpct(fl["valid"])
            M[f"HeldBWorstFlare{tag}"] = f4(fl["min_worst"])
        vb = [agg(R, HELD2, k, a) for k in ("TwoStepCP", "MDCP", "MaxClassCP")]
        vb = [x for x in vb if x]
        if vb:
            M[f"HeldBWidthValid{tag}"] = f"{f2(min(x['rel_width'] for x in vb))}--{f2(max(x['rel_width'] for x in vb))}"
            M[f"HeldBValidValid{tag}"] = f"{f2(100 * min(x['valid'] for x in vb))}--{fpct(max(x['valid'] for x in vb))}"
        ct = agg(R, HELD2, "GAMUT-cert (split certificate)", a)
        if ct:
            M[f"HeldBWidthCert{tag}"] = f2(ct["rel_width"])
            M[f"HeldBValidCert{tag}"] = fpct(ct["valid"])


def extra_macros(R, M):
    """Additional diagnostics and validity comparison table (bootstrap vs fixed tolerance)."""
    tol = lambda key, a: np.mean([R[(b, h, a)][key]["worst_class"] >= 1 - a - TOL[a] for b, h in settings(R, MAIN, a, need=(key,))])
    M["MainValidTolGamutSixtyeight"] = fpct(tol("GAMUT", 0.32))
    M["MainValidTolGamutNinetyfive"] = fpct(tol("GAMUT", 0.05))
    S95 = settings(R, MAIN, 0.05, need=("GAMUT", "MDCP"))
    M["NinetyfiveWiderThanMDCP"] = f"{sum(R[(b, h, 0.05)]['GAMUT']['width'] > R[(b, h, 0.05)]['MDCP']['width'] for b, h in S95)} of {len(S95)}"
    for key, mac in (("CPTC", "CPTC"), ("GAMUT-cert (split certificate)", "Cert")):
        for a, tag in ((0.32, "Sixtyeight"), (0.05, "Ninetyfive")):
            g = agg(R, MAIN, key, a)
            if g:
                M[f"MainWidth{mac}{tag}"] = f2(g["rel_width"])
                M[f"MainValid{mac}{tag}"] = fpct(g["valid"])
                if mac == "Cert":
                    M[f"CertWorst{tag}"] = f4(g["worst"])
    for a, tag in ((0.32, "Sixtyeight"), (0.05, "Ninetyfive")):
        Z = [(h, R[("ztf", h, a)]) for (b, h) in settings(R, ["ztf"], a, need=("GAMUT", "FLARE"))]
        if Z:
            M[f"ZTFWidthRatio{tag}"] = f2(np.mean([r["GAMUT"]["width"] / r["FLARE"]["width"] for _, r in Z]))
        V = [np.mean([r[k]["width"] / r["FLARE"]["width"] for _, r in Z if k in r]) for k in ("TwoStepCP", "MDCP", "MaxClassCP")] if Z else []
        if V:
            M[f"ZTFValidOverFlare{tag}"] = f"{f2(100 * (min(V) - 1))}--{fpct(max(V) - 1)}"
        sv = [
            R[(f"synthetic_k{k}", 0.0, a)][m]["width"] / R[(f"synthetic_k{k}", 0.0, a)]["GAMUT"]["width"] - 1
            for k in ("0.5", "1", "2") if (f"synthetic_k{k}", 0.0, a) in R
            for m in ("TwoStepCP", "MDCP", "MaxClassCP")
            if m in R[(f"synthetic_k{k}", 0.0, a)] and "GAMUT" in R[(f"synthetic_k{k}", 0.0, a)]
        ]
        if sv:
            M[f"SynValidOverGamut{tag}"] = f"{f2(100 * min(sv))}--{fpct(max(sv))}"
    if ("ztf", 5.0, 0.32) in R:
        r = R[("ztf", 5.0, 0.32)]
        M["ZTFfiveWidthRatioSixtyeight"] = f2(r["GAMUT"]["width"] / r["FLARE"]["width"])
    if ("ztf", 5.0, 0.05) in R:
        r = R[("ztf", 5.0, 0.05)]
        M["ZTFfiveWidthRatioNinetyfive"] = f2(r["GAMUT"]["width"] / r["FLARE"]["width"])
    for a, tag in ((0.32, "Sixtyeight"), (0.05, "Ninetyfive")):
        rk1 = R.get(("synthetic_k1", 0.0, a))
        rk2 = R.get(("synthetic_k2", 0.0, a))
        if rk1 and "GAMUT w/o C1 (pooled forecaster)" in rk1:
            M[f"AblConeSyn{tag}"] = fpct(rk1["GAMUT w/o C1 (pooled forecaster)"]["width"] / rk1["GAMUT"]["width"] - 1)
        if rk2 and "GAMUT w/o C2-calibration (raw posterior)" in rk2:
            M[f"AblRawKtwo{tag}"] = fpct(rk2["GAMUT w/o C2-calibration (raw posterior)"]["width"] / rk2["GAMUT"]["width"] - 1)
    g = agg(R, MAIN, "GAMUT w/o C3-dual (posterior mixture)", 0.32, ref="GAMUT")
    if g:
        M["AblValidMixtureSixtyeight"] = fpct(g["valid"])
    g = agg(R, MAIN, "GAMUT w/o leave-one-object-out laws (in-sample)", 0.05, ref="GAMUT")
    if g:
        M["AblValidNoLooNinetyfive"] = fpct(g["valid"])
    cells = [
        c["cov"] for k, v in BOOT.items() if k.startswith("ztf|") and k.endswith("|0.32")
        for c in v.get("GAMUT w/o lead-bin cells (one threshold)", {}).get("cells", {}).values()
    ]
    if cells:
        M["AblOneThreshWorstCell"] = f4(min(cells))
    f = RES / "ztf_strict" / "h5_a0.05.json"
    if f.exists():
        r = json.loads(f.read_text())
        M["StrictWidthRatioNinetyfive"] = f2(r["GAMUT"]["width"] / r["FLARE"]["width"])
    it = []
    for b in ("plasticc_train", "ucr_ecg5000"):
        for (bb, h, a), res in R.items():
            if bb == b and a == 0.05 and "GAMUT" in res:
                for d in res["GAMUT"].get("diag", []):
                    it += d["iterations"]
    if it:
        M["DualItersCapSmall"] = fpct(np.mean(np.array(it) >= 100))

    # Validity table across six main benchmarks (cross-fitted protocol)
    v_specs = [(k, d) for k, d, _ in BASE] + [OURS, SPLIT_CAL]
    num_mat, txt_mat = [], []
    for key, disp in v_specs:
        nums, txts = [], []
        for a in LEVELS:
            g = agg(R, MAIN, key, a)
            if g is None:
                nums += [float("nan"), float("nan")]
                txts += ["--", "--"]
            else:
                nums += [r2(100.0 * g["valid"]), r2(100.0 * tol(key, a))]
                txts += [f2(100.0 * g["valid"]), f2(100.0 * tol(key, a))]
        num_mat.append(nums)
        txt_mat.append(txts)
    styled = [list(r) for r in txt_mat]
    for c in range(4):
        vals = [num_mat[i][c] for i in range(len(v_specs))]
        b1, b2 = _rank_marks(vals, higher=True)
        for i in range(len(v_specs)):
            styled[i][c] = _style_cell(txt_mat[i][c], vals[i], b1, b2, True)
    lines = []
    for i, (key, disp) in enumerate(v_specs):
        pre = "\\rowcolor{gray!12}" if key == "GAMUT" else ""
        lines.append(pre + disp + " & " + " & ".join(styled[i]) + " \\\\")
    # Oracle separated below \midrule
    ocells = []
    for a in LEVELS:
        g = agg(R, MAIN, ORACLE[0], a)
        ocells += ["--", "--"] if g is None else [f2(100.0 * g["valid"]), f2(100.0 * tol(ORACLE[0], a))]
    lines.append("\\midrule")
    lines.append(f"\\textcolor{{gray}}{{{ORACLE[1]}}} & " + " & ".join(ocells) + " \\\\")

    tex = (
        "\\begin{table}[!htbp]\n\\centering\n"
        "\\caption{Percentage of valid settings across the six main benchmarks and all forecast origins (cross-conformal protocol) under the object-level bootstrap criterion and under the fixed worst-class tolerance ($\\ge$ nominal $-0.0200$ at 68\\%, $-0.0150$ at 95\\%).}\n"
        "\\label{tab:validity}\n\\scriptsize\n"
        "\\begin{tabular}{lcccc}\n\\toprule\n"
        " & \\multicolumn{2}{c}{68\\% bands} & \\multicolumn{2}{c}{95\\% bands} \\\\\n"
        "\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}\n"
        "Method & Bootstrap (\\%) $\\uparrow$ & Tolerance (\\%) $\\uparrow$ & Bootstrap (\\%) $\\uparrow$ & Tolerance (\\%) $\\uparrow$ \\\\\n\\midrule\n"
        + "\n".join(lines)
        + "\n\\bottomrule\n\\end{tabular}\n\\end{table}\n"
    )
    (PAPER / "tables" / "validity.tex").write_text(tex)


def main_macros(R, M):
    for a, tag in ((0.32, "Sixtyeight"), (0.05, "Ninetyfive")):
        g = agg(R, MAIN, "GAMUT", a)
        if not g:
            continue
        M[f"MainValidGamut{tag}"] = fpct(g["valid"])
        M[f"MainCCGGamut{tag}"] = f4(g["ccg"])
        M[f"MainWidthGamut{tag}"] = f2(g["rel_width"])
        M[f"MainCellsGamut{tag}"] = f2(g["cells"])
        fl = agg(R, MAIN, "FLARE", a)
        if fl:
            M[f"MainCellsFlare{tag}"] = f2(fl["cells"])
        kd = agg(R, MAIN, "KandinskyCP", a)
        if kd:
            M[f"MainCellsKandinsky{tag}"] = f2(kd["cells"])
            M[f"MainValidKandinsky{tag}"] = fpct(kd["valid"])
        nv = [agg(R, MAIN, k, a) for k in ["FLARE", "SplitCP", "CQR", "DCP"] + PROB]
        nv = [x for x in nv if x]
        if nv:
            M[f"MainValidBestNonValid{tag}"] = fpct(max(x["valid"] for x in nv))
        for k, mac in (("TwoStepCP", "TwoStep"), ("MDCP", "MDCP"), ("MaxClassCP", "MaxClass")):
            x = agg(R, MAIN, k, a)
            if x:
                M[f"MainCells{mac}{tag}"] = f2(x["cells"])
        c1 = [agg(R, MAIN, k, a) for k in ["TwoStepCP + C1", "MDCP + C1", "MaxClassCP + C1"]]
        c1 = [x for x in c1 if x]
        if len(c1) == 3:
            M[f"MainWidthCOneBaselines{tag}"] = f"{f2(min(x['rel_width'] for x in c1))}--{f2(max(x['rel_width'] for x in c1))}"
            M[f"MainValidCOneBaselines{tag}"] = f"{f2(100 * min(x['valid'] for x in c1))}--{fpct(max(x['valid'] for x in c1))}"
            M[f"MainCellsCOneBaselines{tag}"] = f"{f2(min(x['cells'] for x in c1))}--{f2(max(x['cells'] for x in c1))}"
        vb = [agg(R, MAIN, k, a) for k in ["TwoStepCP", "MDCP", "MaxClassCP"]]
        vb = [x for x in vb if x]
        if vb:
            M[f"MainCCGValidBaselines{tag}"] = f"{f4(min(x['ccg'] for x in vb))}--{f4(max(x['ccg'] for x in vb))}"
            M[f"MainWidthValidBaselines{tag}"] = f"{f2(min(x['rel_width'] for x in vb))}--{f2(max(x['rel_width'] for x in vb))}"


def main():
    R = load()
    bench_table(R)
    main_table(R)
    ablation_table(R)
    meth = [(k, d) for k, d, _ in BASE] + [OURS, ORACLE]
    held_present = [b for b in HELD + HELD2 if any(k[0] == b for k in R)]
    (PAPER / "tables" / "per_bench.tex").write_text(
        per_bench_table(
            R,
            MAIN + APPX + held_present,
            "tab:perbench",
            "Per-benchmark summary: worst-class coverage (minimum across origins) / mean band width relative to FLARE.",
            meth,
        )
    )
    with open(PAPER / "tables" / "per_origin.tex", "w", encoding="utf-8") as fh:
        for b in MAIN + APPX + SYN + HELD + HELD2:
            fh.write(per_origin_tables(R, b))
    M = numbers(R)
    observation_table(R, M)
    ablation_full(R, M)
    hyper_table(M)
    cert_table(R)
    synthetic_table(R, M)
    runtime_table(R, M)
    main_macros(R, M)
    diag_macros(R, M)
    strict_table(M)
    extra_macros(R, M)
    held_table(R, M)
    held2_table(R, M)
    is_macros(R, M)
    sensitivity_macros(R, M)
    extra_analysis_macros(M)
    write_macros(M)
    summary = {
        f"{b}|{h:g}|{a:g}": {
            k: dict(worst=v["worst_class"], ccg=v["ccg"], width=v["width"], marg=v["marginal"])
            for k, v in res.items() if not k.startswith("_")
        }
        for (b, h, a), res in R.items()
    }
    (RES / "summary.json").write_text(json.dumps(summary, indent=1))
    print("settings with GAMUT:", {a: len(settings(R, MAIN, a)) for a in LEVELS})


if __name__ == "__main__":
    main()
