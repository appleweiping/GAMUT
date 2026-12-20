"""Evaluation of the next-observation set-closure probability study (see scripts/closure.py).

Calibrators are fitted on FLARE's `val` split and evaluated on `test`. Metrics: ECE (15 equal-mass bins), Brier, log
loss, AUC, calibration slope and intercept, per-true-class reliability; object-level bootstrap intervals (1,000
resamples) and paired differences against the deployed score.
Outputs: results/closure/eval.json, paper/tables/closure.tex, paper/tables/closure_class.tex, paper/closure_numbers.tex.
Run: python scripts/closure_eval.py
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results" / "closure"
PAPER = ROOT / "paper"
CLASSES = ["SN Ia", "CC SN", "SLSN", "AGN", "TDE", "CV"]
NB = 1000
EPS = 1e-4


def f4(x) -> str:
    v = float(x)
    if abs(v) < 0.5e-4:
        v = 0.0
    return f"{v:.4f}"


def sf4(x) -> str:
    v = float(x)
    if abs(v) < 0.5e-4:
        return "0.0000"
    return f"{v:+.4f}"


def f2(x) -> str:
    v = float(x)
    if abs(v) < 0.5e-2:
        v = 0.0
    return f"{v:.2f}"


def fpct(x) -> str:
    v = 100.0 * float(x)
    if abs(v) < 0.5e-2:
        v = 0.0
    return f"{v:.2f}\\%"


def r4(x) -> float:
    return round(float(x), 4)


def logit(p):
    p = np.clip(p, 0.005, 0.995)
    return np.log(p / (1 - p))


def fit_platt(s, y):
    m = LogisticRegression(C=1e6).fit(logit(s)[:, None], y)
    return lambda t: m.predict_proba(logit(t)[:, None])[:, 1]


def fit_iso(s, y):
    m = IsotonicRegression(y_min=0, y_max=1, out_of_bounds="clip").fit(s, y)
    return lambda t: m.predict(t)


def fit_ivap(s, y):
    """Inductive Venn-Abers: p0, p1 from isotonic fits with the test point added as 0 and 1; p = p1 / (1 - p0 + p1)."""
    s = np.asarray(s, float)
    y = np.asarray(y, float)

    def pred(t):
        out = np.empty(len(t))
        cache = {}
        for i, v in enumerate(np.asarray(t, float)):
            if v in cache:
                out[i] = cache[v]
                continue
            ss = np.r_[s, v]
            p0 = IsotonicRegression(y_min=0, y_max=1, out_of_bounds="clip").fit(ss, np.r_[y, 0.0]).predict([v])[0]
            p1 = IsotonicRegression(y_min=0, y_max=1, out_of_bounds="clip").fit(ss, np.r_[y, 1.0]).predict([v])[0]
            cache[v] = out[i] = p1 / (1 - p0 + p1)
        return out
    return pred


def ece(p, y, bins=15):
    order = np.argsort(p, kind="stable")
    parts = np.array_split(order, bins)
    return float(sum(len(b) / len(p) * abs(p[b].mean() - y[b].mean()) for b in parts if len(b)))


def wilson(k, n, z=1.96):
    if n == 0:
        return float("nan"), float("nan")
    ph = k / n
    den = 1 + z * z / n
    c = (ph + z * z / (2 * n)) / den
    hw = z * np.sqrt(ph * (1 - ph) / n + z * z / (4 * n * n)) / den
    return c - hw, c + hw


def prof_bins(p, y, tol=0.10):
    """Five equal-width bins of predicted probability; realised fraction within +-0.10 of bin mean prediction."""
    edges = np.linspace(0, 1, 6)
    rows = []
    for i in range(5):
        m = (p >= edges[i]) & ((p < edges[i + 1]) if i < 4 else (p <= edges[i + 1]))
        if not m.any():
            continue
        lo, hi = wilson(int(y[m].sum()), int(m.sum()))
        rows.append(dict(
            lo_edge=float(edges[i]), n=int(m.sum()), mean_p=float(p[m].mean()), rate=float(y[m].mean()),
            wilson=[float(lo), float(hi)], dev=float(y[m].mean() - p[m].mean()),
        ))
    ok = sum(abs(r["dev"]) <= tol for r in rows)
    return dict(bins=rows, n_ok=int(ok), n_bins=len(rows), max_abs_dev=float(max(abs(r["dev"]) for r in rows)))


def metrics(p, y):
    p = np.clip(p, EPS, 1 - EPS)
    out = dict(
        ece=ece(p, y),
        brier=float(np.mean((p - y) ** 2)),
        logloss=float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))),
        auc=float(roc_auc_score(y, p)) if 0 < y.mean() < 1 else float("nan"),
        mean_p=float(p.mean()),
        rate=float(y.mean()),
    )
    lr = LogisticRegression(C=1e6).fit(logit(p)[:, None], y)
    out.update(slope=float(lr.coef_[0, 0]), intercept=float(lr.intercept_[0]))
    return out


def boot(df, cols, y, rng):
    """Object-level bootstrap of ECE and Brier for every score column, and paired differences to the first column."""
    objs = df.obj_id.to_numpy()
    uo, inv = np.unique(objs, return_inverse=True)
    rows_of = [np.flatnonzero(inv == k) for k in range(len(uo))]
    E = {c: [] for c in cols}
    B = {c: [] for c in cols}
    for _ in range(NB):
        pick = rng.integers(0, len(uo), len(uo))
        idx = np.concatenate([rows_of[k] for k in pick])
        for c in cols:
            p = np.clip(df[c].to_numpy()[idx], EPS, 1 - EPS)
            yy = y[idx]
            E[c].append(ece(p, yy))
            B[c].append(float(np.mean((p - yy) ** 2)))
    ref = cols[0]
    ref2 = "s0|ivap" if "s0|ivap" in cols else cols[0]
    out = {}
    for c in cols:
        e, b = np.array(E[c]), np.array(B[c])
        de, db = e - np.array(E[ref]), b - np.array(B[ref])
        db2 = b - np.array(B[ref2])
        de2 = e - np.array(E[ref2])
        out[c] = dict(
            ece_ci=[float(np.percentile(e, 2.5)), float(np.percentile(e, 97.5))],
            brier_ci=[float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))],
            d_ece_ci=[float(np.percentile(de, 2.5)), float(np.percentile(de, 97.5))],
            d_brier_ci=[float(np.percentile(db, 2.5)), float(np.percentile(db, 97.5))],
            d_brier_va_ci=[float(np.percentile(db2, 2.5)), float(np.percentile(db2, 97.5))],
            d_ece_va_ci=[float(np.percentile(de2, 2.5)), float(np.percentile(de2, 97.5))],
        )
    return out


def variants(df):
    """Offline ablations of the mixture from the stored per-class closure estimates."""
    K = 6
    ph = df[[f"phat{k}" for k in range(K)]].to_numpy()
    pc = df[[f"pclose{k}" for k in range(K)]].to_numpy()
    T = df["T"].to_numpy()[:, None]
    raw = ph ** T
    raw /= raw.sum(1, keepdims=True)
    ok = np.isfinite(pc)
    mix = lambda W: np.nansum(np.where(ok, W, 0) * np.nan_to_num(pc), 1) / np.where(ok, W, 0).sum(1)
    am = np.nan_to_num(pc[np.arange(len(df)), ph.argmax(1)])
    return dict(s2_raw=mix(raw), s2_argmax=am)


def _rank_style(vals: list[float], txts: list[str], higher: bool) -> list[str]:
    uniq = sorted(set(vals), reverse=higher)
    b1 = uniq[0] if len(uniq) >= 1 else None
    b2 = uniq[1] if len(uniq) >= 2 else None
    out = []
    for v, t in zip(vals, txts):
        if b1 is not None and abs(v - b1) < 1e-9:
            out.append(f"\\textbf{{{t}}}")
        elif b2 is not None and abs(v - b2) < 1e-9:
            out.append(f"\\underline{{{t}}}")
        else:
            out.append(t)
    return out


def main():
    rng = np.random.default_rng(0)
    report = {}
    tex_rows = []
    macros = {}
    figdata = {}
    table_keys = [
        "s0|None", "s0|platt", "s0|iso", "s0|ivap", "s1|ivap",
        "s3|ivap", "s2_argmax|ivap", "s2|ivap",
    ]
    ext_keys = {"s0|None", "s0|platt", "s0|iso", "s0|ivap", "s1|ivap"}

    for h in (5, 10):
        f = RES / f"h{h}.parquet"
        if not f.exists():
            continue
        df = pd.read_parquet(f)
        ft = RES / f"h{h}_trainoof.parquet"
        if ft.exists():
            dt = pd.read_parquet(ft)[["obj_id", "band", "s2"]].rename(columns={"s2": "s2t"})
            df = df.merge(dt, on=["obj_id", "band"], how="left")
        for k, v in variants(df).items():
            df[k] = v
        common = df[
            np.isfinite(df.s0) & np.isfinite(df.s1)
            & (np.isfinite(df.s3) if "s3" in df else True)
            & (np.isfinite(df.s2t) if "s2t" in df else True)
        ].copy()
        val, te = common[common.split == "val"], common[common.split == "test"].copy()
        yv, yt = val.outcome.to_numpy().astype(float), te.outcome.to_numpy().astype(float)
        spec = [
            ("s0", None, "Deployed $p_{\\rm singleton}$ (as shipped)"),
            ("s0", "platt", "\\quad + Platt"),
            ("s0", "iso", "\\quad + Isotonic"),
            ("s0", "ivap", "\\quad + Venn--Abers"),
            ("s1", "ivap", "Deployed at real next time + Venn--Abers"),
            ("s3", "ivap", "Pooled empirical law + Venn--Abers"),
            ("s2_argmax", "ivap", "\\gamut{} argmax law + Venn--Abers"),
            ("s2_raw", "ivap", "\\gamut{} raw-posterior mixture + Venn--Abers"),
            ("s2", None, "\\gamut{} next-detection mixture (uncalibrated)"),
            ("s2", "ivap", "\\gamut{} next-detection mixture + Venn--Abers (ours)"),
        ]
        cols = []
        res = {}
        for s, cal, disp in spec:
            if s not in te:
                continue
            name = f"{s}|{cal}"
            fit = dict(platt=fit_platt, iso=fit_iso, ivap=fit_ivap).get(cal)
            p = te[s].to_numpy() if fit is None else fit(val[s].to_numpy(), yv)(te[s].to_numpy())
            te[name] = p
            cols.append(name)
            res[name] = dict(display=disp, **metrics(p, yt), prof=prof_bins(np.asarray(p, float), yt))
            pcl = {}
            for c in range(6):
                m = te.y.to_numpy() == c
                if m.sum() >= 5:
                    pcl[CLASSES[c]] = dict(
                        n=int(m.sum()), mean_p=float(np.mean(p[m])), rate=float(yt[m].mean()),
                        brier=float(np.mean((p[m] - yt[m]) ** 2)),
                        ece=ece(np.clip(p[m], EPS, 1 - EPS), yt[m], bins=min(15, max(1, int(m.sum()) // 5))),
                    )
            res[name]["per_class"] = pcl
        bt = boot(te, cols, yt, rng)
        for name in cols:
            res[name].update(bt[name])
        multi = te.set_before.to_numpy() > 1
        for name in cols:
            if multi.sum() > 30:
                res[name]["multi"] = metrics(te[name].to_numpy()[multi], yt[multi])
        if multi.sum() > 30:
            sub = te[multi].reset_index(drop=True)
            bsub = boot(sub, ["s0|None", "s0|ivap", "s2|ivap"], yt[multi], rng)
            res["s2|ivap"]["multi"]["d_brier_va_ci"] = bsub["s2|ivap"]["d_brier_va_ci"]
            res["s2|ivap"]["multi"]["d_brier_ci"] = bsub["s2|ivap"]["d_brier_ci"]
        und = df[~np.isfinite(df.s0) & (df.split == "test")]
        report[h] = dict(
            n_test=int(len(te)), n_val=int(len(val)), n_test_objects=int(te.obj_id.nunique()),
            rate_test=float(yt.mean()), n_multi=int(multi.sum()), n_deployed_undefined_test=int(len(und)),
            T=float(df["T"].iloc[0]), methods=res,
        )

        # Build styled rows for tab:closure (streamlined comparison table)
        t_keys = [k for k in table_keys if k in res]
        ece_v = [r4(res[k]["ece"]) for k in t_keys]
        bri_v = [r4(res[k]["brier"]) for k in t_keys]
        ll_v = [r4(res[k]["logloss"]) for k in t_keys]
        auc_v = [r4(res[k]["auc"]) for k in t_keys]

        ece_s = _rank_style(ece_v, [f4(res[k]["ece"]) for k in t_keys], higher=False)
        bri_s = _rank_style(bri_v, [f4(res[k]["brier"]) for k in t_keys], higher=False)
        ll_s = _rank_style(ll_v, [f4(res[k]["logloss"]) for k in t_keys], higher=False)
        auc_s = _rank_style(auc_v, [f4(res[k]["auc"]) for k in t_keys], higher=True)

        for idx, k in enumerate(t_keys):
            r = res[k]
            pre = "\\rowcolor{gray!12}" if k == "s2|ivap" else ""
            ci_str = f"[{f4(r['ece_ci'][0])}, {f4(r['ece_ci'][1])}]"
            tex_rows.append(
                f"{pre}{h} & {r['display']} & {ece_s[idx]} & {ci_str} & {bri_s[idx]} & "
                f"{ll_s[idx]} & {auc_s[idx]} & {f2(r['slope'])} \\\\"
            )

        # Relative improvement row vs strongest external deployed baseline
        ours_idx = t_keys.index("s2|ivap")
        ext_idx = [i for i, k in enumerate(t_keys) if k in ext_keys]
        rel_cells = []
        # ECE (lower is better)
        best_ext_ece = min(ece_v[i] for i in ext_idx)
        if ece_v[ours_idx] < best_ext_ece - 1e-9:
            rel_cells.append(f"\\textcolor[HTML]{{FF0000}}{{\\textbf{{+{100.0 * (best_ext_ece - ece_v[ours_idx]) / best_ext_ece:.2f}\\%}}}}")
        else:
            rel_cells.append("--")
        rel_cells.append("--")  # 95% CI
        # Brier (lower is better)
        best_ext_bri = min(bri_v[i] for i in ext_idx)
        if bri_v[ours_idx] < best_ext_bri - 1e-9:
            rel_cells.append(f"\\textcolor[HTML]{{FF0000}}{{\\textbf{{+{100.0 * (best_ext_bri - bri_v[ours_idx]) / best_ext_bri:.2f}\\%}}}}")
        else:
            rel_cells.append("--")
        # Log loss (lower is better)
        best_ext_ll = min(ll_v[i] for i in ext_idx)
        if ll_v[ours_idx] < best_ext_ll - 1e-9:
            rel_cells.append(f"\\textcolor[HTML]{{FF0000}}{{\\textbf{{+{100.0 * (best_ext_ll - ll_v[ours_idx]) / best_ext_ll:.2f}\\%}}}}")
        else:
            rel_cells.append("--")
        # AUC (higher is better)
        best_ext_auc = max(auc_v[i] for i in ext_idx)
        if auc_v[ours_idx] > best_ext_auc + 1e-9:
            rel_cells.append(f"\\textcolor[HTML]{{FF0000}}{{\\textbf{{+{100.0 * (auc_v[ours_idx] - best_ext_auc) / best_ext_auc:.2f}\\%}}}}")
        else:
            rel_cells.append("--")
        rel_cells.append("--")  # Slope

        tex_rows.append(f"{h} & Relative improvement & " + " & ".join(rel_cells) + " \\\\")
        tex_rows.append("\\midrule")

        tag = {5: "Five", 10: "Ten"}[h]
        d, o, dv = res["s0|None"], res["s2|ivap"], res["s0|ivap"]
        macros.update({
            f"Clo{tag}ECEDep": f4(d["ece"]),
            f"Clo{tag}ECEOurs": f4(o["ece"]),
            f"Clo{tag}ECEDepVA": f4(dv["ece"]),
            f"Clo{tag}BrierDep": f4(d["brier"]),
            f"Clo{tag}BrierOurs": f4(o["brier"]),
            f"Clo{tag}BrierDepVA": f4(dv["brier"]),
            f"Clo{tag}AUCDep": f4(d["auc"]),
            f"Clo{tag}AUCOurs": f4(o["auc"]),
            f"Clo{tag}SlopeDep": f2(d["slope"]),
            f"Clo{tag}N": f"{len(te):,}",
            f"Clo{tag}NObj": f"{te.obj_id.nunique():,}",
            f"Clo{tag}Rate": f4(yt.mean()),
            f"Clo{tag}Undef": f"{len(und):,}",
            f"Clo{tag}DBrierHi": sf4(o["d_brier_ci"][1]),
            f"Clo{tag}DECEHi": sf4(o["d_ece_ci"][1]),
            f"Clo{tag}DBrierVA": f"[{sf4(o['d_brier_va_ci'][0])}, {sf4(o['d_brier_va_ci'][1])}]",
            f"Clo{tag}BrierGain": fpct(1 - o["brier"] / d["brier"]),
            f"Clo{tag}BrierGainVA": fpct(1 - o["brier"] / dv["brier"]),
            f"Clo{tag}LLDep": f4(d["logloss"]),
            f"Clo{tag}LLOurs": f4(o["logloss"]),
            f"Clo{tag}BrierArgmax": f4(res["s2_argmax|ivap"]["brier"]),
            f"Clo{tag}BrierRaw": f4(res["s2_raw|ivap"]["brier"]),
            f"Clo{tag}BrierRealTime": f4(res["s1|ivap"]["brier"]),
            f"Clo{tag}ECEOursRaw": f4(res["s2|None"]["ece"]),
        })
        figdata[h] = {n: (np.asarray(te[n].to_numpy(), float), yt) for n in ("s0|None", "s2|None", "s2|ivap")}

    for h, r in report.items():
        tag = {5: "Five", 10: "Ten"}[h]
        a_ = r["methods"]["s2_argmax|ivap"]["brier"]
        o_ = r["methods"]["s2|ivap"]["brier"]
        macros[f"Clo{tag}MixGain"] = f4(a_ - o_)
        for nm, mac in (("s0|None", "Dep"), ("s0|ivap", "DepVA"), ("s2|None", "OursRaw"), ("s2|ivap", "Ours")):
            if nm not in r["methods"]:
                continue
            pr = r["methods"][nm]["prof"]
            macros[f"Clo{tag}Prof{mac}"] = f"{pr['n_ok']}/{pr['n_bins']}"
            macros[f"Clo{tag}ProfDev{mac}"] = f4(pr["max_abs_dev"])
        for nm, mac in (("s0|None", "Dep"), ("s0|ivap", "DepVA"), ("s2|ivap", "Ours")):
            sl = r["methods"][nm]["per_class"].get("SLSN")
            if sl:
                macros[f"Clo{tag}SLSNBrier{mac}"] = f4(sl["brier"])
        if "s3|ivap" in r["methods"]:
            macros[f"Clo{tag}BrierPooled"] = f4(r["methods"]["s3|ivap"]["brier"])
            macros[f"Clo{tag}AUCPooled"] = f4(r["methods"]["s3|ivap"]["auc"])
        macros[f"Clo{tag}ECEVerdict"] = "lower" if r["methods"]["s2|ivap"]["d_ece_va_ci"][1] < 0 else "not significantly different"

    RES.mkdir(parents=True, exist_ok=True)
    (RES / "eval.json").write_text(json.dumps({str(k): v for k, v in report.items()}, indent=1))

    if tex_rows and tex_rows[-1] == "\\midrule":
        tex_rows.pop()
    tex = (
        "\\begin{table}[!htbp]\n\\centering\n"
        "\\caption{Next-observation set-closure probability on FLARE's ZTF-BTS test split (calibrators fitted on the validation split): probability that the deployed 90\\% conformal classification set narrows to a singleton after the transient's real next detection. ECE uses 15 equal-mass bins with object-level 95\\% bootstrap intervals; \\emph{Slope} denotes logistic calibration slope ($1.00$ is ideal). Boldface and underlining mark the best and runner-up methods per origin; \\emph{Relative improvement} compares our mixture against the strongest deployed baseline.}\n"
        "\\label{tab:closure}\n\\scriptsize\n"
        "\\resizebox{\\columnwidth}{!}{%\n\\begin{tabular}{rlcccccc}\n\\toprule\n"
        "Day & Method & ECE $\\downarrow$ & 95\\% CI & Brier $\\downarrow$ & Log loss $\\downarrow$ & AUC $\\uparrow$ & Slope \\\\\n\\midrule\n"
        + "\n".join(tex_rows)
        + "\n\\bottomrule\n\\end{tabular}}\n\\end{table}\n"
    )
    (PAPER / "tables" / "closure.tex").write_text(tex)
    (PAPER / "closure_numbers.tex").write_text("\n".join(f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in macros.items()) + "\n")

    # Per-class reliability table
    pc_rows = []
    for h, r in report.items():
        for c in CLASSES:
            a = r["methods"]["s0|None"]["per_class"].get(c)
            b = r["methods"]["s0|ivap"]["per_class"].get(c)
            o = r["methods"]["s2|ivap"]["per_class"].get(c)
            if a and b and o:
                b_vals = [r4(a["brier"]), r4(b["brier"]), r4(o["brier"])]
                b_txts = _rank_style(b_vals, [f4(a["brier"]), f4(b["brier"]), f4(o["brier"])], higher=False)
                e_vals = [r4(b["ece"]), r4(o["ece"])]
                e_txts = _rank_style(e_vals, [f4(b["ece"]), f4(o["ece"])], higher=False)
                pc_rows.append(
                    f"{h} & {c} & {a['n']} & {f4(a['rate'])} & {f4(a['mean_p'])} & {f4(b['mean_p'])} & {f4(o['mean_p'])} & "
                    f"{b_txts[0]} & {b_txts[1]} & {b_txts[2]} & {e_txts[0]} & {e_txts[1]} \\\\"
                )
        pc_rows.append("\\midrule")
    if pc_rows and pc_rows[-1] == "\\midrule":
        pc_rows.pop()
    ptex = (
        "\\begin{table}[!htbp]\n\\centering\n"
        "\\caption{Per-class next-observation set-closure reliability on FLARE's ZTF-BTS test split across true spectroscopic classes with at least five test detections: observed closure rate, mean predicted probability, Brier score, and ECE for shipped FLARE (\\emph{Dep.}), Venn--Abers-recalibrated FLARE (\\emph{Dep.+VA}), and \\gamut{} next-detection mixture + Venn--Abers (\\emph{Ours}).}\n"
        "\\label{tab:closureclass}\n\\scriptsize\n\\resizebox{\\columnwidth}{!}{%\n"
        "\\begin{tabular}{rlrccccccccc}\n\\toprule\n"
        " & & & & \\multicolumn{3}{c}{Mean predicted} & \\multicolumn{3}{c}{Brier $\\downarrow$} & \\multicolumn{2}{c}{ECE $\\downarrow$} \\\\\n"
        "\\cmidrule(lr){5-7}\\cmidrule(lr){8-10}\\cmidrule(lr){11-12}\n"
        "Day & Class & $n$ & Rate & Dep. & Dep.+VA & Ours & Dep. & Dep.+VA & Ours & Dep.+VA & Ours \\\\\n\\midrule\n"
        + "\n".join(pc_rows)
        + "\n\\bottomrule\n\\end{tabular}}\n\\end{table}\n"
    )
    (PAPER / "tables" / "closure_class.tex").write_text(ptex)

    # Preserve existing closure.pdf unless missing
    if figdata and not (PAPER / "figures" / "closure.pdf").exists():
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(1, len(figdata), figsize=(3.3 * len(figdata), 3.0), squeeze=False)
        sty = {
            "s0|None": ("FLARE (deployed)", "#9aa0a6", "o"),
            "s2|None": ("Ours, no recalibration", "#1a73e8", "D"),
            "s2|ivap": ("Ours + Venn-Abers", "#0b5394", "s"),
        }
        for ax, (h, dd) in zip(axes[0], sorted(figdata.items())):
            ax.fill_between([0, 1], [-0.1, 0.9], [0.1, 1.1], color="#e8eaed", lw=0, label="tolerance $\\pm0.10$")
            ax.plot([0, 1], [0, 1], ls="--", color="#5f6368", lw=1)
            for k, (n, (p, y)) in enumerate(dd.items()):
                pb = prof_bins(p, y)["bins"]
                off = (k - 1) * 0.012
                x = np.array([b["mean_p"] for b in pb]) + off
                yy = np.array([b["rate"] for b in pb])
                err = np.array([[b["rate"] - b["wilson"][0] for b in pb], [b["wilson"][1] - b["rate"] for b in pb]])
                ax.errorbar(x, yy, yerr=err, marker=sty[n][2], ms=4, lw=1.4, capsize=2, color=sty[n][1], label=sty[n][0])
            ax.set_title(f"Day {h} (five bins, Wilson 95% intervals)", fontsize=9)
            ax.set_xlabel("predicted closure probability", fontsize=8)
            ax.set_xlim(0, 1)
            ax.set_ylim(0, 1)
            ax.tick_params(labelsize=7)
            ax.grid(alpha=.25, lw=.5)
        axes[0][0].set_ylabel("observed closure rate", fontsize=8)
        axes[0][0].legend(fontsize=6.5, frameon=False, loc="upper left")
        fig.tight_layout()
        fig.savefig(PAPER / "figures" / "closure.pdf")
        plt.close(fig)

    for h, r in report.items():
        print(f"day {h}: test rows {r['n_test']} (objects {r['n_test_objects']}), rate {r['rate_test']:.4f}, T {r['T']:.2f}, "
              f"deployed-undefined test rows {r['n_deployed_undefined_test']}")


if __name__ == "__main__":
    main()
