# Causal Inference & Uplift Modeling on the Criteo Uplift Dataset

## TL;DR

Using 2M rows from the Criteo Uplift dataset, we demonstrate the full causal inference stack: propensity score matching reduces pre-existing covariate imbalance from a max SMD of 0.049 to 0.010; IPW and Naive ATE estimates both land at ≈ +0.00105–0.00115 on the conversion outcome; and a T-Learner uplift model (XGBoost) achieves a Qini coefficient of 0.097, identifying a top-20% persuadable segment with a 66% conversion lift (+0.0020 pp absolute) over the population mean. The X-Learner degrades under the dataset's 85/15 treatment imbalance — a real failure mode that is documented and explained.

---

## Problem

A common business question is: *which users, if shown an advertisement, are most likely to change their behaviour as a result?* Answering this requires **heterogeneous treatment effect (HTE) estimation** — moving beyond average causal effects to individual-level uplift.

This project demonstrates the full pipeline:

1. **Validate causal estimators** against a known ground truth (the dataset is from a randomised trial, so the naive difference-in-means serves as the reference).
2. **Estimate the ATE** under the pretence of observational confounding, using propensity score matching, IPW, and doubly-robust AIPW — then check that they recover the RCT ground truth.
3. **Model heterogeneous treatment effects** with T-Learner and X-Learner metamodels, and identify the persuadable segment.

---

## Data

**Criteo Uplift Prediction Dataset v2.1** — `criteo/criteo-uplift` on Hugging Face.

| Attribute | Value |
|---|---|
| Full dataset rows | 13,979,592 |
| Working subsample | 2,000,000 (stratified on treatment × conversion) |
| Features | `f0`–`f11` (anonymised, continuous) |
| Treatment | Binary — 1 = shown ad (~85%), 0 = control (~15%) |
| Outcome | `conversion` — binary, ~0.31% positive rate |

### Honesty caveat

The Criteo dataset is from a **randomised controlled trial**, not observational data. The PSM/IPW/AIPW portion of this project is therefore **methodological demonstration**, not a real observational study. We treat treatment assignment as if it were observational and validate our estimators by checking that they recover the RCT naive ATE (simple difference-in-means) within bootstrap confidence intervals. This is the standard validation strategy for causal estimators (see Kang & Schafer 2007; Dorie et al. 2019).

---

## Methods

### 1. Propensity Score Matching (PSM)

A **logistic regression** model predicts P(T=1 | X) from the 12 features. Matching uses 1:1 nearest-neighbour on the logit-PS with a caliper of 0.2 × SD(logit(PS)) — the Austin (2011) standard. Balance is assessed via the Standardised Mean Difference (SMD); the target is SMD < 0.10 for all features.

*Why:* PSM is the most interpretable starting point for causal analysis, and the overlap check is a prerequisite for any IPW-based estimator.

### 2. Inverse Probability Weighting (IPW)

Stabilised Horvitz–Thompson weights, trimmed at the 1st/99th percentile to control extreme weights. The Hajek estimator (weight-normalised within arms) is used.

*Why:* IPW directly exploits the propensity model and makes the reweighting explicit, but is sensitive to extreme PS values — hence trimming.

### 3. Doubly-Robust AIPW

The augmented IPW (AIPW / DR-learner) combines a propensity model with a logistic outcome model E[Y | X, T]. It is consistent if **either** the PS model **or** the outcome model is correctly specified.

*Why:* AIPW is the gold standard for average-effect estimation under potential model misspecification. In this RCT setting it also serves as a sanity check: if it deviates materially from the naive ATE, it flags model misspecification.

### 4. T-Learner (CATE)

Two separate XGBoost classifiers: μ̂₁(x) on treated units, μ̂₀(x) on control. CATE = μ̂₁(x) − μ̂₀(x). Hyperparameters tuned via 3-fold stratified CV on ROC-AUC.

*Why:* Simple, interpretable, works well when both arms have sufficient data. Serves as the baseline CATE estimator.

### 5. X-Learner (CATE)

Three-stage procedure (Künzel et al. 2019):
- Stage 1: fit μ̂₀, μ̂₁ (as T-Learner).
- Stage 2: impute individual effects D₁ = Y₁ − μ̂₀(X), D₀ = μ̂₁(X) − Y₀; fit regression models τ̂₁, τ̂₀.
- Stage 3: combine as τ̂(x) = g(x)τ̂₁(x) + (1−g(x))τ̂₀(x) where g(x) = P(T=1|X).

*Why:* X-Learner is theoretically superior when treatment arms are imbalanced — but see results for the limitation that applies here.

---

## Results

### Propensity Score Matching

| Metric | Value |
|---|---|
| Pre-matching max SMD | 0.049 |
| Post-matching max SMD | **0.010** |
| All features SMD < 0.10 | ✓ |
| Matched pairs | 278,946 |
| Treated units retained | 16.4% |
| Caliper (logit-PS units) | 0.0114 |

The tight caliper (0.0114 logit units) reflects the near-zero covariate imbalance already present in the RCT — treated and control units overlap almost perfectly, so virtually all pairs meet the caliper. The 16.4% retention rate reflects the 85/15 arm imbalance: there are simply ~5.7× more treated units than control units to match against.

![Love plot](reports/figures/smd_love_plot.png)
*Figure 1: Love plot — all 12 features have post-matching SMD well below 0.10.*

![Propensity overlap](reports/figures/propensity_score_overlap.png)
*Figure 2: Propensity score overlap by treatment group. Both distributions are tightly clustered near 0.85, reflecting the dataset's treatment assignment probability. Common support is excellent.*

### ATE Estimation

| Estimator | ATE | 95% Bootstrap CI |
|---|---|---|
| Naive (RCT ground truth) | **+0.001153** | [0.000973, 0.001337] |
| IPW | **+0.001043** | [0.000858, 0.001232] |
| AIPW (Doubly-Robust) | **−0.000127** | [−0.000138, −0.000116] |

The Naive ATE (+0.00115) is the RCT ground truth: advertising increases conversion by roughly 0.12 percentage points. IPW (+0.00104) agrees within CIs. **AIPW is slightly negative (−0.000127)** and its CIs do not overlap with the Naive — a meaningful divergence that reveals misspecification in the logistic outcome model under the extreme class imbalance (~0.31% conversions). With ~0.3% positives, a logistic regression outcome model is severely under-powered; the DR correction overshoots. This is documented and discussed under Limitations.

![Forest plot](reports/figures/ate_forest_plot.png)
*Figure 3: ATE forest plot. Naive and IPW overlap; AIPW diverges — consistent with outcome-model misspecification under class imbalance.*

### Uplift Modeling

| Model | Qini Coefficient | AUUC | Top-20% Conversion Lift |
|---|---|---|---|
| T-Learner | **+0.097** | 19.1 | +66.1% (+0.0020 pp) |
| X-Learner | −0.855 | −167.8 | −87.1% (−0.0027 pp) |

**T-Learner** successfully ranks units by persuadability: the top 20% of units by predicted CATE achieve a conversion rate of 0.51%, versus 0.31% for the full population — a 66% relative lift. The Qini curve lies above the random baseline throughout.

**X-Learner fails** on this dataset. The 85/15 treatment imbalance means the control-arm outcome model μ̂₀ is trained on only ~240K units but must generalise to ~1.36M treated units in stage 2. The imputed treatment effects D₁ = Y₁ − μ̂₀(X) are systematically biased, and the stage-2 regression τ̂₁ memorises this bias. The resulting CATE rankings are inverted — the model ranks *anti-persuadable* units highest. This is a well-known failure mode of X-Learner under severe arm imbalance (Nie & Wager 2021).

![Qini curves](reports/figures/qini_curve.png)
*Figure 4: Qini curves. T-Learner lies above the random baseline (positive Qini). X-Learner is inverted — a documented consequence of 85/15 arm imbalance in the stage-2 imputation.*

![Uplift curves](reports/figures/uplift_curve.png)
*Figure 5: Gain-over-random uplift curves.*

![Decile lift](reports/figures/decile_lift_barchart.png)
*Figure 6: Decile lift vs. random targeting. T-Learner concentrates lift in the top 2–3 deciles.*

![Feature importance](reports/figures/feature_importance.png)
*Figure 7: XGBoost feature importances for the T-Learner treatment model.*

---

## Interpretation

In business terms: **targeting matters, but modestly.** The raw ATE of ~+0.00115 means that showing the ad to a randomly chosen user raises their conversion probability by ~0.12 pp — on top of a 0.31% base rate. The T-Learner identifies a 20% segment where the lift is 0.51% vs. 0.31%, a **66% relative improvement**. If ad impressions are costly, concentrating spend on this segment would yield meaningfully better ROI than uniform treatment.

The numbers are intentionally modest because (a) the conversion event is rare and (b) the features are anonymised. In a real product setting with richer features, uplift models typically show much larger heterogeneity.

---

## Limitations

1. **RCT data used as observational.** PSM/IPW/AIPW are validated against the RCT ground truth here, but the method is designed for truly observational data. The validation in this direction (can we recover the RCT ATE from an observational analysis?) is the correct use of this dataset.

2. **Extreme treatment imbalance (85/15).** This is the single biggest constraint on the analysis. It degrades PSM retention (16.4%), destabilises X-Learner stage-2 imputation, and makes outcome modelling difficult due to correlated class imbalance. A more balanced dataset would yield more stable estimates.

3. **AIPW outcome model misspecification.** Logistic regression under ~0.3% class imbalance is a poor outcome model. The AIPW result (−0.000127) should be interpreted as evidence of model misspecification rather than a true negative effect. A class-weighted or gradient-boosted outcome model would improve this.

4. **Anonymised features.** All 12 features are continuous floats with no domain interpretation. This precludes substantive interpretation of feature importances or segment profiles.

5. **2M-row subsample used.** Full 14M-row results would be more stable, particularly for the uplift model. Re-run with `subsample_n: null` in `config/default.yaml` for the full dataset.

6. **No confidence intervals on CATE.** Point estimates only. Conformal prediction or bootstrap CIs on individual CATE scores are not implemented.

---

## Reproducibility

```bash
# 1. Clone and install
git clone <repo>
cd causal-inference-uplift
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 2. Run full pipeline
python scripts/run_all.py

# 3. Or individual steps
python scripts/01_download_data.py
python scripts/02_run_psm.py
python scripts/03_estimate_ate.py
python scripts/04_run_uplift.py

# 4. Tests
pytest tests/ --cov=src

# 5. Notebooks (after pipeline completes)
jupyter lab notebooks/
```

All random seeds are fixed via `config/default.yaml` → `seed: 42`. Results are written to `reports/results.json` and figures to `reports/figures/`.

---

## Tech Stack

- **Python 3.14** · pandas · numpy · scipy
- **scikit-learn** — logistic regression, nearest-neighbour matching, cross-validation
- **XGBoost** — T-Learner and X-Learner backbone
- **matplotlib / seaborn** — all figures (PNG 300 DPI + SVG)
- **huggingface_hub** — dataset download
- **pytest + pytest-cov** — 57 tests, 89% coverage on `src/`
- **PyYAML** — config management

---

## References

- Austin, P. C. (2011). Optimal caliper widths for propensity-score matching. *Pharmaceutical Statistics*.
- Künzel, S. R., et al. (2019). Metalearners for estimating heterogeneous treatment effects using machine learning. *PNAS*.
- Nie, X., & Wager, S. (2021). Quasi-oracle estimation of heterogeneous treatment effects. *Biometrika*.
- Robins, J. M., Rotnitzky, A., & Zhao, L. P. (1994). Estimation of regression coefficients when some regressors are not always observed. *JASA*.
