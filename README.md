# GAMUT — Class-Conditional Conformal Forecast Bands Under Latent Type Uncertainty

<p align="center">
  <img src="paper/figures/gamut_framework.png" alt="GAMUT Framework Overview" width="100%">
</p>

**GAMUT** (*Guarantees for All Members Under Type uncertainty*) is a conformal calibration framework for multi-horizon forecast bands that targets coverage **for every latent class**. Ground-truth classes are observed in calibration data (for instance from spectroscopy) but remain latent at test time, where only a prefix-based classifier posterior is available. Under FLARE's five-fold cross-conformal protocol, GAMUT reuses out-of-fold calibration objects to approximate the population-optimal level-set band empirically; under a strict train/calibration/test split with disjoint threshold certification, the identical calibration rule guarantees finite-sample coverage for every sufficiently populated class–horizon cell regardless of posterior or density misspecification.

The motivating application is early light-curve forecasting of astronomical transients with [FLARE](https://github.com/applecider-ml/flare) on the ZTF Bright Transient Survey (ZTF-BTS). While FLARE's bands achieve nominal marginal coverage over the SN Ia-dominated stream, routing conformal multipliers by the *predicted* class systematically under-covers misclassified rare transients such as superluminous supernovae (SLSNe), tidal disruption events (TDEs), and cataclysmic variables (CVs).

This repository contains the GAMUT implementation, 13 external baselines (plus three controlled `+ C1` variants), six main benchmarks, an appendix benchmark, two untouched LSST PLAsTiCC Wide-Fast-Deep held-out cohorts (`PLAsTiCC-WFD-02` and `PLAsTiCC-WFD-03`), a controlled synthetic family, end-to-end reproducibility scripts, and both manuscript versions: the double-blind submission (`paper/main.tex` / `paper/main.pdf`) and the author preprint (`paper/main_authors.tex` / `paper/main_authors.pdf`).

---

## Contents

1. [Summary of findings](#1-summary-of-findings)
2. [Problem](#2-problem)
3. [Theory](#3-theory)
4. [Method](#4-method)
5. [Experimental design](#5-experimental-design)
6. [Results](#6-results)
7. [Additional analyses and scope](#7-additional-analyses-and-scope)
8. [Next-observation set-closure probability](#8-next-observation-set-closure-probability)
9. [Reproducing the results](#9-reproducing-the-results)
10. [Repository layout](#10-repository-layout)
11. [Citation and acknowledgements](#11-citation-and-acknowledgements)

---

## 1. Summary of findings

- **Why calibrating by predicted classes or probabilities falls short (Proposition 1).** Routing multipliers by the predicted class or reweighting with classifier probabilities leaves a true-class coverage error governed by the conditional covariance between class membership and miscoverage plus posterior estimation error. On ZTF-BTS, FLARE's 68% band covers day-5 SLSNe at **0.5304** (misclassified objects reach **0.6095** versus **0.7042** when correctly classified), and five probability-conditioned conformal baselines lift worst-class coverage by at most **0.0691**.
- **Characterisation of the optimal band (Proposition 2).** The forecast region of minimum scale-weighted length satisfying per-class coverage constraints is a superlevel set of a **dual-weighted posterior predictive density mixture**.
- **How GAMUT estimates the oracle band.** GAMUT couples three modules:
  - **C1**, a shared hypothesis-conditional quantile forecaster with leave-one-object-out smoothed residual densities;
  - **C2**, a temperature-scaled membership posterior;
  - **C3**, a damped multiplicative fixed point equalising per-class object-level conformal risk-control thresholds across adaptive horizon cells.
- **Finite-sample strict-split guarantee (Theorem 1).** When base training, nuisance/weight fitting (Half A), and threshold certification (Half B) are separated on disjoint object splits, every class–horizon cell with $n^B_{c,b} \ge 1/\alpha - 1$ achieves finite-sample coverage $\ge 1 - \alpha$ regardless of posterior or density misspecification.
- **Six main benchmarks, 20 settings per nominal level.** GAMUT achieves **100.00%** empirical class validity at 68% and **90.00%** at 95%, with mean relative band widths **1.09×** and **1.36×** FLARE's (versus **1.48–1.62×** and **1.49–2.61×** for always-valid baselines). GAMUT shortens bands by **26.52% (68%)** and **19.71% (95%)** on average relative to always-valid baselines (**28.80%** relative to their `+ C1` counterparts).
- **ZTF-BTS and strict three-way split.** On ZTF-BTS, day-5 SLSN coverage at 68% rises from **0.5304** to **0.7094** at **1.05×** FLARE's width. Under the strict three-way split across all five origins, GAMUT attains **100.00%** validity at both levels with widths **1.08×** (68%) and **1.70×** (95%) versus **1.84–2.01×** and **1.88–2.18×** for always-valid baselines (FLARE: **0.00%** valid).
- **Two untouched LSST held-out cohorts (`PLAsTiCC-WFD-02` and `PLAsTiCC-WFD-03`).** Evaluated once each with frozen code checksums:
  - On `PLAsTiCC-WFD-02` (20,760 objects, 12 classes), GAMUT attains **100.00%** validity at both levels at widths **1.51×** and **1.67×** (FLARE: **0.00%** valid, worst class **0.2657**).
  - On `PLAsTiCC-WFD-03` (20,475 objects, 11 classes), GAMUT again attains **100.00%** validity at both levels at widths **1.40×** and **1.58×** (FLARE: **0.00%** valid).
- **Next-observation set-closure calibration.** Combining **C1** empirical next-detection residual laws and **C2** posteriors with inductive Venn–Abers recalibration lowers test Brier scores on ZTF-BTS by **21.14%** (day 5) and **13.86%** (day 10) against Venn–Abers-recalibrated FLARE (**26.74%** and **18.72%** against shipped FLARE) while raising AUC from **0.9365** to **0.9630** (day 5) and from **0.9548** to **0.9729** (day 10).

---

## 2. Problem

An object observed up to forecast origin $h$ has prefix features $x_0$, a latent class $Z\in[K]$, and future measurements $Y_j$ at lead times $\ell_j$ grouped into horizon cells $b$. Because objects are the exchangeable sampling units, the coverage target is **object-level coverage per class and horizon cell**:

$$
\mathrm{cov}_{c,b}(C)=\mathbb E\Big[\tfrac{1}{m_b}\textstyle\sum_{j:\,b(\ell_j)=b}\mathbf 1\{Y_j\in C(x_j)\}\ \Big|\ Z=c,\ m_b\ge 1\Big]\ \ge\ 1-\alpha
\quad\text{for every } c, b .
$$

Calibration provides $n$ objects with known true classes $Z_i$, whereas at test time only an estimated posterior $\hat p(x_0)\in\Delta_K$ is observed.

## 3. Theory

- **Proposition 1 (Coverage-gap decomposition).** For any band $C$, $\mathbb P(M=1\mid Z=c)=\mathbb E[p_c(X)M]/\pi_c+\mathbb E[\mathrm{Cov}(\mathbf 1\{Z=c\},M\mid X)]/\pi_c$, where $M=\mathbf 1\{Y\notin C(X)\}$. Moment-calibrated probability weighting leaves the positive conditional-covariance gap whenever rare classes exhibit wider forecast residuals than common classes with which they are confused, and predicted-class Mondrian routing incurs the analogous covariance given the predicted class.
- **Proposition 2 (Oracle class-valid band).** Weighting band length by $1/\bar\sigma(x)$, the shortest prediction set satisfying per-class coverage constraints in cell $b$ is $C^\star(x)=\{y:\ \bar\sigma(x)\sum_c v^\star_c\,p_c(x)\,f_c(y\mid x)\ge 1\}$, with scalar dual multipliers $v^\star_c=\lambda^\star_c/\pi_{c,b}$ per cell.
- **Theorem 1 (Finite-sample validity under strict split).** When base models are trained disjointly from calibration and test objects, nuisance quantities and dual weights $\hat v_b$ are fitted on calibration half $A$, and per-class conformal risk-control thresholds $t_c(\hat v_b)$ are evaluated on calibration half $B$, setting $\hat t_b = \min_c t_c(\hat v_b)$ over classes with $n^B_{c,b}\ge 1/\alpha-1$ guarantees $\mathrm{cov}_{c,b}(C)\ge 1-\alpha$ in every populated cell $b$.

## 4. Method

| Component | Operation | Role in GAMUT |
|---|---|---|
| **C1 — Hypothesis-conditional forecaster** | Shared LightGBM median and 16%/84% quantile trees with one-hot class input queried across all $K$ hypotheses; per-(class, bin) Gaussian-smoothed standardised residual densities ($\pm 60$ scales, $2\times$ Silverman bandwidth) scored **leave-one-object-out** on calibration data. | Supplies $\hat f_c(y\mid x)$ across all $K$ candidate classes while preventing rare-class variance collapse and self-density inflation. |
| **C2 — Calibrated membership posterior** | Temperature scaling of raw classifier probabilities fitted by cross-entropy on calibration labels. | Aligns $\hat p_c(x_0)$ with the Bayes likelihood-ratio weights in Proposition 2. |
| **C3 — Dual-weighted level-set calibration** | Damped multiplicative fixed point equalising per-class object-level conformal risk-control thresholds $t_c(v)$ across adaptive horizon cells, retaining $\hat t_b=\min_c t_c(v)$ over eligible classes ($n_{c,b}\ge 1/\alpha-1$). | Approximates complementary slackness and enforces per-class coverage control. |

Calibration and test inference take **8.46 s** per ZTF-BTS fold on a single CPU core (`gamut.methods.gamut`; `crc=True` activates disjoint half-split threshold evaluation).

## 5. Experimental design

| Benchmark | Domain | Objects | $K$ | Min | Future points | Origins |
|---|---|---|---|---|---|---|
| ZTF-BTS | ZTF transients | 10,492 | 6 | 68 | 273,908 | 5, 10, 15, 20, 30 d |
| PLAsTiCC-train | LSST sim. (train) | 2,045 | 11 | 36 | 21,461 | 5, 15, 30 d |
| PLAsTiCC-DDF | LSST sim. (DDF) | 8,681 | 9 | 42 | 74,139 | 5, 15, 30 d |
| StarLightCurves | stellar light curves | 9,236 | 3 | 1,329 | 221,664 | 20, 40, 60% |
| ECG5000 | ECG | 5,000 | 5 | 24 | 120,000 | 20, 40, 60% |
| ElectricDevices | electricity | 16,637 | 7 | 1,252 | 399,288 | 20, 40, 60% |
| Wafer (appendix) | semiconductor | 7,164 | 2 | 762 | 171,936 | 20% |
| **PLAsTiCC-WFD-02 (held out)** | LSST sim. (WFD, chunk 02) | 20,760 | 12 | 30 | 115,532 | 5, 15, 30 d |
| **PLAsTiCC-WFD-03 (held out)** | LSST sim. (WFD, chunk 03) | 20,475 | 11 | 67 | 113,796 | 5, 15, 30 d |
| Synthetic suite $\kappa\in\{0.5, 1, 2\}$ | exact analytical laws | 6,000 | 3 | ~300 | 60,000 | — |

**Baselines (13 external methods + 3 controlled `+ C1` variants + oracle reference):**
- *Deployed:* FLARE predicted-class Mondrian bands.
- *Membership-blind:* Split CP, CQR, DCP.
- *Probability-conditioned:* Localized CP, Label-shift mixture, GCC ($p$), Learned partition, CPTC.
- *Latent-class-valid:* Two-step CP, Kandinsky CP, MDCP, Max-class CP, plus `Two-step CP + C1`, `MDCP + C1`, and `Max-class CP + C1`.
- *Oracle reference:* True-class Mondrian (requires ground-truth test labels).

## 6. Results

**Main comparison** (six main benchmarks, all origins, 20 settings per level):

| Method | 68% Valid (%) | Worst | CCG | Cells | Width | 95% Valid (%) | Worst | CCG | Cells | Width |
|---|---|---|---|---|---|---|---|---|---|---|
| FLARE | 5.00 | 0.5563 | 0.0422 | 10.25 | 1.00 | 10.00 | 0.8788 | 0.0215 | 7.05 | 1.00 |
| Split CP | 5.00 | 0.5192 | 0.0739 | 14.75 | 0.95 | 5.00 | 0.8698 | 0.0288 | 11.90 | 0.95 |
| CQR | 5.00 | 0.5150 | 0.0793 | 20.50 | 1.01 | 0.00 | 0.8505 | 0.0385 | 14.60 | 0.93 |
| DCP | 0.00 | 0.5317 | 0.0687 | 17.05 | 1.07 | 0.00 | 0.8796 | 0.0263 | 10.30 | 1.11 |
| Localized CP | 10.00 | 0.5337 | 0.0650 | 13.20 | 0.96 | 5.00 | 0.8761 | 0.0256 | 9.85 | 0.96 |
| Label-shift mixture | 30.00 | 0.5754 | 0.0367 | 6.50 | 1.01 | 30.00 | 0.8937 | 0.0170 | 4.95 | 1.00 |
| GCC ($p$) | 20.00 | 0.5626 | 0.0424 | 11.95 | 1.00 | 15.00 | 0.8788 | 0.0214 | 8.90 | 0.98 |
| Learned partition | 30.00 | 0.5631 | 0.0393 | 9.25 | 1.01 | 25.00 | 0.8830 | 0.0202 | 6.75 | 1.00 |
| CPTC | 35.00 | 0.5851 | 0.0381 | 5.80 | 1.01 | 80.00 | 0.9215 | 0.0166 | 1.05 | 1.17 |
| Two-step CP | **100.00** | 0.7001 | 0.1041 | **0.00** | 1.48 | **100.00** | 0.9556 | 0.0254 | **0.00** | 1.84 |
| Kandinsky CP | 70.00 | 0.6150 | 0.0209 | 7.45 | 1.07 | 55.00 | 0.9175 | 0.0101 | 4.85 | 1.10 |
| MDCP | **100.00** | 0.7052 | 0.1297 | 1.75 | 1.62 | **100.00** | 0.9479 | 0.0283 | 1.90 | 1.49 |
| Max-class CP | **100.00** | 0.7037 | 0.1215 | **0.00** | 1.55 | **100.00** | 0.9576 | 0.0298 | **0.00** | 2.61 |
| Two-step CP + C1 | **100.00** | 0.7340 | 0.1354 | **0.00** | 1.70 | **100.00** | 0.9621 | 0.0292 | **0.00** | 1.75 |
| MDCP + C1 | **100.00** | 0.7024 | 0.1406 | 2.50 | 1.73 | **100.00** | 0.9490 | 0.0304 | 1.60 | 1.54 |
| Max-class CP + C1 | **100.00** | 0.7511 | 0.1742 | **0.00** | 1.96 | **100.00** | 0.9684 | 0.0361 | **0.00** | 2.22 |
| **GAMUT (ours)** | **100.00** | 0.6714 | **0.0145** | 0.20 | **1.09** | 90.00 | 0.9488 | **0.0124** | 0.85 | **1.36** |
| *Relative improvement* | — | — | **+86.07%** | — | **+26.35%** | — | — | **+51.18%** | — | **+8.72%** |
| True-class Mondrian (oracle) | 85.00 | 0.6330 | 0.0079 | 1.60 | 1.00 | 90.00 | 0.9256 | 0.0044 | 0.20 | 1.02 |

**Strict three-way split on ZTF-BTS** (five origins):

| Method | 68% Valid (%) | Cells | Width | 95% Valid (%) | Cells | Width |
|---|---|---|---|---|---|---|
| FLARE | 0.00 | 19.20 | 1.00 | 0.00 | 15.80 | 1.00 |
| Two-step / Max-class / MDCP | 100.00 | 0.00–0.20 | 1.84–2.01 | 100.00 | 0.00 | 1.88–2.18 |
| **GAMUT (ours)** | **100.00** | **0.00** | **1.08** | **100.00** | 0.40 | 1.70 |
| **GAMUT (strict split)** | **100.00** | **0.00** | 1.70 | **100.00** | 1.00 | **1.27**\* |

\* At 95%, half of a single calibration fold leaves SLSN, AGN, TDE, and CV below $n^B_{c,b} \ge 19$, formally certifying SN Ia and CC SN while covering all six classes empirically.

**Synthetic suite.** Membership-blind and probability-conditioned baselines cover the rare class at **0.2817–0.3564** (68%), and Proposition 1 predicts per-class coverage within **0.0262**. GAMUT is within **2.28%** (68%) and **7.46%** (95%) of the population oracle band length (versus **68.97–73.07%** and **22.49–39.93%** excess width for always-valid baselines).

## 7. Additional analyses and scope

The appendix provides complete mathematical proofs, per-benchmark and per-origin tables across all datasets, extended component ablations, nested validation hyperparameter sweeps, cross-conformal versus strict-split certification comparisons, merged-cell diagnostics, runtime benchmarks, and methodological limitations.

## 8. Next-observation set-closure probability

FLARE estimates $p_{\rm singleton}$, the probability that acquiring one next-night $g$- or $r$-band detection narrows its deployed 90% conformal classification set $\Gamma(\cdot)$ to a singleton, using 16 fixed-scatter Gaussian draws around the argmax-routed forecast. GAMUT replaces these draws with hypothesis-conditional **C1** empirical validation residuals weighted by **C2** posteriors:

$$
p_{\rm close}(x)=\textstyle\sum_c \hat p_c(x_0)\ \mathbb P\big(|\Gamma(x\oplus Y)|=1\ \big|\ Y\sim\hat f_c(\cdot\mid x)\big),
$$

followed by inductive Venn–Abers recalibration fitted on FLARE's validation split and evaluated once on FLARE's test split:

| Day | Method | ECE | Brier | Log loss | AUC | Slope |
|---|---|---|---|---|---|---|
| 5 | Deployed $p_{\rm singleton}$ (as shipped) | 0.0712 | 0.1050 | 0.4027 | 0.9365 | 0.83 |
| 5 | Deployed + Venn–Abers | **0.0230** | 0.0975 | 0.3192 | 0.9367 | 0.99 |
| 5 | Pooled empirical law + Venn–Abers | 0.0249 | 0.0795 | 0.2560 | 0.9587 | 0.95 |
| 5 | **GAMUT next-detection mixture + Venn–Abers (ours)** | 0.0235 | **0.0769** | **0.2472** | **0.9630** | 0.95 |
| 10 | Deployed $p_{\rm singleton}$ (as shipped) | 0.0538 | 0.0783 | 0.3556 | 0.9548 | 0.73 |
| 10 | Deployed + Venn–Abers | 0.0170 | 0.0738 | 0.2538 | 0.9542 | 1.01 |
| 10 | Pooled empirical law + Venn–Abers | 0.0187 | 0.0641 | 0.2130 | 0.9684 | 0.91 |
| 10 | **GAMUT next-detection mixture + Venn–Abers (ours)** | **0.0167** | **0.0636** | **0.2029** | **0.9729** | 0.96 |

Paired 95% object-level bootstrap intervals for the Brier score difference against Venn–Abers-recalibrated FLARE strictly exclude zero at both origins: $[-0.0278, -0.0129]$ (day 5) and $[-0.0191, -0.0020]$ (day 10).

## 9. Reproducing the results

**Requirements.** Python ≥ 3.11 with `lightgbm`, `scikit-learn`, `scipy`, `pandas`, `pyarrow`, and `matplotlib`, plus an editable checkout of [FLARE](https://github.com/applecider-ml/flare) and a standard LaTeX distribution.

```bash
export FLARE_REPO=/path/to/flare                 # FLARE checkout (default: ../flare)
export FLARE_PAPER_DATA=/path/to/paper_data      # FLARE paper data with data/splits and event files (default: ../paper_data)
export PYTHONPATH=$PWD:$FLARE_REPO
pip install -e $FLARE_REPO lightgbm scikit-learn scipy pandas pyarrow matplotlib

# 1. Build benchmark task arrays (raw datasets are publicly available from FLARE, Zenodo 2539456, and UCR)
python -m benchmarks.ztf --paper-data $FLARE_PAPER_DATA
python -m benchmarks.plasticc --which train      # also: --which ddf, --which wfd, --which wfd03
for d in StarLightCurves ECG5000 ElectricDevices Wafer; do python -m benchmarks.ucr --dataset $d; done
python -m benchmarks.synthetic --kappa 0.5 1 2

# 2. Cross-fitted classifier, base forecaster, and hypothesis-conditional forecaster outputs
python scripts/crossfit.py --bench ztf --h 5 --lr 0.05 --cap 24   # see scripts/queue_crossfits.sh for all settings

# 3. Evaluate all methods and ablations; nested validation; bootstrap; synthetic oracle
python scripts/run_all.py
python scripts/validate.py --bench ztf --h 5
python scripts/bootstrap.py && python scripts/synthetic_oracle.py

# 4. Strict three-way split, held-out cohorts, and next-observation set closure
python scripts/strict_split.py --bench ztf --h 5                  # and 10, 15, 20, 30
bash scripts/heldout_wfd.sh && bash scripts/heldout_wfd03.sh
python scripts/closure_c1.py --h 5 && python scripts/closure.py --h 5   # and --h 10
python scripts/closure_eval.py

# 5. Regenerate all tables, macros, and figures, then compile both PDFs
python scripts/make_tables.py && python scripts/make_figures.py
cd paper
pdflatex main && bibtex main && pdflatex main && pdflatex main
pdflatex main_authors && bibtex main_authors && pdflatex main_authors && pdflatex main_authors
```

**Determinism.**
- Folds follow FLARE's deterministic five-fold class-stratified split.
- Bootstrap draws are deterministically hashed per setting and method so intervals are invariant to method evaluation order.
- Strict-split rotations, MDCP, and Kandinsky CP use deterministic RNG states.
- Every numerical macro and table in `paper/` is generated directly from `results/` via `scripts/make_tables.py` and `scripts/closure_eval.py`.

## 10. Repository layout

| Path | Content |
|---|---|
| `gamut/methods.py` | GAMUT (`gamut`, `crc=True` for split/strict certification), ablation registry, and conformal baselines (FLARE, Split CP, CQR, DCP, Localized CP, Label-shift mixture, GCC, Learned partition) |
| `gamut/latent_baselines.py` | Two-step CP, Max-class CP, CPTC, Kandinsky CP, MDCP, and controlled `+ C1` variants |
| `gamut/data.py`, `gamut/metrics.py` | Task representations and evaluation metrics |
| `benchmarks/` | Benchmark builders for ZTF-BTS, PLAsTiCC (train / DDF / WFD-02 / WFD-03), UCR, and synthetic suite |
| `scripts/crossfit.py` | Out-of-fold classifier, pooled forecaster, and hypothesis-conditional forecaster training |
| `scripts/evaluate.py`, `scripts/run_all.py` | Leave-one-fold-out evaluation work queue |
| `scripts/validate.py` | Nested hyperparameter sensitivity on validation folds |
| `scripts/bootstrap.py` | Object-level bootstrap validity per class and per (class, lead-time bin) |
| `scripts/synthetic_oracle.py` | Monte-Carlo population oracle band (Proposition 2) and Proposition 1 verification |
| `scripts/strict_split.py` | Strict disjoint train/calibration/test evaluation across ZTF-BTS origins |
| `scripts/heldout_wfd.sh`, `scripts/heldout_wfd03.sh` | Frozen-code held-out evaluations on PLAsTiCC-WFD-02 and PLAsTiCC-WFD-03 |
| `scripts/closure_c1.py`, `scripts/closure.py`, `scripts/closure_eval.py` | Next-observation set-closure probability pipeline and evaluation |
| `scripts/make_tables.py`, `scripts/make_figures.py` | Automated LaTeX macro, table, and figure generators |
| `results/` | Raw experimental JSONs, validation sweeps, bootstrap intervals, strict-split runs, and closure outputs |
| `paper/` | Double-blind submission (`main.tex`, `main.pdf`) and author preprint (`main_authors.tex`, `main_authors.pdf`), plus shared `sections/`, `tables/`, and `figures/` |

## 11. Citation and acknowledgements

```bibtex
@misc{yan2026gamut,
  title  = {GAMUT: Class-Conditional Conformal Forecast Bands Under Latent Type Uncertainty},
  author = {Yan, Weiping and Sasli, Argyro},
  year   = {2026},
  note   = {Preprint and code: https://github.com/appleweiping/GAMUT}
}
```

The ZTF-BTS benchmark, prefix features, hierarchical classifier, and deployed forecaster come from FLARE (Sasli et al., 2026) and the ZTF Bright Transient Survey. PLAsTiCC is the unblinded LSST simulation archive (Kessler et al., 2019; Zenodo `doi:10.5281/zenodo.2539456`), and the UCR Time Series Archive is maintained by Dau et al. (2019). No raw datasets are redistributed in this repository.
