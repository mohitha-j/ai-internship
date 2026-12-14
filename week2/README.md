# Study Hours & Quiz Performance: Statistical Metrics, Vector Operations & Gradient Descent

## Purpose and Limitations
This project computes descriptive statistics, paired vector metrics (dot product, sample covariance, Pearson correlation), and batch gradient descent loss curves on an 8-day synthetic study-hours and quiz-marks dataset. It also validates boundary behavior against extreme outliers and zero-variance constant inputs.

**Limitations:**
1. **Correlation Does Not Imply Causation:** While daily study hours and quiz marks exhibit a strong positive linear correlation ($r = 0.9989$), this observational alignment does not prove that additional study hours alone cause higher scores; unmeasured variables such as prior topic familiarity or test difficulty may contribute.
2. **Small Synthetic Sample ($N = 8$):** The 8-point dataset demonstrates mathematical properties cleanly but is too small to generalize to broader student populations.
3. **Unscaled Feature Sensitivity in Gradient Descent:** Without feature normalization, high learning rates ($\alpha = 0.1$) overshoot the quadratic error surface and diverge exponentially.

---

## Data Provenance & Schema
The dataset is a self-created synthetic sample of $N = 8$ paired daily observations defined directly in `study_analytics.py` (no external download required):
- `study_hours`: `[1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0]` (hours studied per day)
- `quiz_marks`: `[42.0, 48.0, 55.0, 62.0, 68.0, 74.0, 81.0, 88.0]` (corresponding quiz scores out of 100)

---

## Variance Convention
Both variance definitions are explicitly computed and reported:
- **Population Variance ($\sigma^2$, `ddof=0`):** Divides the sum of squared deviations by $N = 8$, treating the 8 days as a complete, standalone record.
- **Sample Variance ($s^2$, `ddof=1`):** Divides by $N - 1 = 7$ (Bessel's correction) when estimating spread for a wider population of study days. Sample covariance and Pearson correlation use `ddof=1`.

---

## Environment Setup & Execution Order

### Dependencies
- Python 3.10+
- `numpy` (listed in `requirements.txt`)

```powershell
python -m pip install numpy
