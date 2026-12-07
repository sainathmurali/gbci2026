# Pipeline Methodologies: Epoched, Full, and Trialwise Rest

This document details the methodologies and formulas differentiating the three analysis pipelines. The primary distinction lies in how the "Rest" condition is defined and how this affects the calculation of **Class Distinctiveness**.

---

## Metric: Rest Distinctiveness (restDis)

The core metric used to evaluate separability is **$restDis(A)$**, defined as the Riemannian distance between the centers of the two classes normalized by the average of their internal dispersions.

The formula is:

$$ restDis(A) = \frac{\delta_R(\bar{C}^A, \bar{C}^{rest})}{\frac{1}{2}(\sigma_{C^A} + \sigma_{C^{rest}})} $$

Where:
*   **$\delta_R(\bar{C}^A, \bar{C}^{rest})$**: The Riemannian distance between the geometric mean of the Imagery class ($\bar{C}^A$) and the geometric mean of the Rest class ($\bar{C}^{rest}$).
*   **$\sigma_{C^A}$**: The dispersion (variability) of the Imagery class.
*   **$\sigma_{C^{rest}}$**: The dispersion (variability) of the Rest class.

---

## 1. Epoched Rest Pipeline
**"Standard Distribution Comparison"**

*   **Method:** Both Imagery and Rest are derived from $N$ separate 3-second epochs.
*   **Formula Impact:**
    *   $\sigma_{C^{rest}}$ is the **true dispersion** of the resting state distribution.
    *   The denominator includes variability from both the task and the rest condition.
    *   $$ Denom = \frac{1}{2}(\sigma_{C^A} + \sigma_{C^{rest}}) $$

## 2. Full Rest Pipeline
**"Single Baseline Reference"**

*   **Method:** Rest is treated as a **single** covariance matrix representing the entire session (1 sample).
*   **Formula Impact:**
    *   Since there is only 1 sample, the dispersion of the Rest class is **zero** ($\sigma_{C^{rest}} = 0$).
    *   The term $\sigma_{C^{rest}}$ disappears from the denominator.
    *   $$ Denom = \frac{1}{2}(\sigma_{C^A} + 0) = \frac{\sigma_{C^A}}{2} $$
    *   **Result:** The denominator is significantly smaller, leading to naturally **higher distinctiveness scores**.

## 3. Trialwise Rest Pipeline
**"Dynamic Baseline Comparison"**

*   **Method:** Rest is derived from the $N$ pre-trial intervals (-1.5s to 0s) immediately preceding each imagery epoch.
*   **Formula Impact:**
    *   Like Epoched Rest, we have a distribution of $N$ rest matrices.
    *   $\sigma_{C^{rest}}$ is the dispersion of these pre-trial stats.
    *   $$ Denom = \frac{1}{2}(\sigma_{C^A} + \sigma_{C^{rest}}) $$
    *   **Result:** This accounts for local temporal variations (non-stationarity) in the baseline.

---

## Summary Table

| Pipeline | Rest Source | Samples ($N$) | Denominator ($\sigma_w^2$) | Key Characteristic |
| :--- | :--- | :--- | :--- | :--- |
| **Epoched Rest** | Separate Recording | Many ($N$) | $\text{Var}(Img) + \text{Var}(Rest)$ | Balanced comparison of two full distributions. |
| **Full Rest** | Separate Recording | **1 (Single)** | $\text{Var}(Img)$ | **Higher Scores.** Rest variance is mathematically zero. |
| **Trialwise Rest** | Pre-Trial Interval | Many ($N$) | $\text{Var}(Img) + \text{Var}(Rest)$ | Robust to time-varying changes (fatigue, drift). |
