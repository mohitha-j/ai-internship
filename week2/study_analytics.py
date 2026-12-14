import os
import math
import numpy as np


def compute_stats(values: list[float], label: str) -> dict:
    """Compute mean, median, population/sample variance, and standard deviation."""
    arr = np.array(values, dtype=float)
    n = len(arr)
    mean_val = float(np.mean(arr))
    median_val = float(np.median(arr))

    # Population variance (ddof=0, divides by N) vs Sample variance (ddof=1, divides by N-1)
    pop_var = float(np.var(arr, ddof=0))
    pop_std = float(np.std(arr, ddof=0))
    samp_var = float(np.var(arr, ddof=1))
    samp_std = float(np.std(arr, ddof=1))

    return {
        "label": label,
        "n": n,
        "mean": mean_val,
        "median": median_val,
        "pop_var": pop_var,
        "pop_std": pop_std,
        "samp_var": samp_var,
        "samp_std": samp_std,
    }


def vector_and_pair_metrics(x_vals: list[float], y_vals: list[float]) -> dict:
    """Compute dot product, sample covariance, and Pearson correlation safely."""
    x = np.array(x_vals, dtype=float)
    y = np.array(y_vals, dtype=float)

    dot_prod = float(np.dot(x, y))
    # Sample covariance (ddof=1)
    cov_xy = float(np.cov(x, y, ddof=1)[0, 1])

    std_x = float(np.std(x, ddof=1))
    std_y = float(np.std(y, ddof=1))

    # Guard against division-by-zero when either vector is constant (std == 0)
    if std_x == 0.0 or std_y == 0.0:
        corr_xy = None
        corr_note = "Undefined (division by zero: at least one vector has zero standard deviation)."
    else:
        corr_xy = cov_xy / (std_x * std_y)
        corr_note = f"{corr_xy:.6f} (strong positive linear association; does not imply causation)"

    return {
        "dot_product": dot_prod,
        "sample_covariance": cov_xy,
        "pearson_correlation": corr_xy,
        "correlation_note": corr_note,
    }


def run_gradient_descent(x_vals: list[float], y_vals: list[float], lr: float, epochs: int = 100) -> list[float]:
    """Fit simple linear regression y = w*x + b via batch gradient descent and record MSE loss."""
    x = np.array(x_vals, dtype=float)
    y = np.array(y_vals, dtype=float)
    n = len(x)

    w, b = 0.0, 0.0
    losses = []

    for _ in range(epochs):
        y_pred = w * x + b
        error = y_pred - y
        mse = float(np.mean(error ** 2))
        losses.append(mse)

        dw = (2.0 / n) * float(np.dot(error, x))
        db = (2.0 / n) * float(np.sum(error))

        w -= lr * dw
        b -= lr * db

    return losses


def save_loss_svg(losses_001: list[float], losses_01: list[float], output_path: str) -> None:
    """Generate a dual-line SVG plot of MSE loss vs iteration for lr=0.01 and lr=0.1."""
    width, height = 680, 420
    m_left, m_right, m_top, m_bottom = 85, 40, 60, 65
    plot_w = width - m_left - m_right
    plot_h = height - m_top - m_bottom

    # Cap visual y-axis at initial loss * 1.15 so divergence/oscillation is clearly visible
    init_loss = losses_001[0]
    y_max = init_loss * 1.15
    epochs = len(losses_001)

    def to_coords(loss_list: list[float]) -> str:
        pts = []
        for idx, val in enumerate(loss_list):
            if math.isnan(val) or math.isinf(val):
                break
            clamped = min(val, y_max)
            px = m_left + (idx / (epochs - 1)) * plot_w
            py = (height - m_bottom) - (clamped / y_max) * plot_h
            pts.append(f"{px:.1f},{py:.1f}")
        return " ".join(pts)

    pts_001 = to_coords(losses_001)
    pts_01 = to_coords(losses_01)

    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        f'<text x="{width/2}" y="32" text-anchor="middle" font-family="Arial, sans-serif" font-size="16" font-weight="bold" fill="#111">Gradient Descent Loss vs. Iteration (lr=0.01 vs lr=0.1)</text>',
        f'<text x="22" y="{height/2}" text-anchor="middle" font-family="Arial, sans-serif" font-size="12" fill="#333" transform="rotate(-90 22 {height/2})">Mean Squared Error (MSE Loss, capped at {y_max:.0f})</text>',
        f'<text x="{width/2}" y="{height - 16}" text-anchor="middle" font-family="Arial, sans-serif" font-size="12" fill="#333">Iteration (Epoch 0 to {epochs - 1})</text>',
        f'<line x1="{m_left}" y1="{height - m_bottom}" x2="{width - m_right}" y2="{height - m_bottom}" stroke="#333" stroke-width="1.5"/>',
        f'<line x1="{m_left}" y1="{m_top}" x2="{m_left}" y2="{height - m_bottom}" stroke="#333" stroke-width="1.5"/>',
        f'<polyline fill="none" stroke="#2b5c8f" stroke-width="2.5" points="{pts_001}"/>',
        f'<polyline fill="none" stroke="#d9534f" stroke-width="2.2" stroke-dasharray="6,3" points="{pts_01}"/>',
        # Legend
        f'<rect x="{width - 235}" y="{m_top + 10}" width="185" height="54" fill="#f9f9f9" stroke="#ccc"/>',
        f'<line x1="{width - 225}" y1="{m_top + 28}" x2="{width - 195}" y2="{m_top + 28}" stroke="#2b5c8f" stroke-width="2.5"/>',
        f'<text x="{width - 188}" y="{m_top + 32}" font-family="Arial, sans-serif" font-size="12" fill="#111">lr = 0.01 (Converges)</text>',
        f'<line x1="{width - 225}" y1="{m_top + 48}" x2="{width - 195}" y2="{m_top + 48}" stroke="#d9534f" stroke-width="2.2" stroke-dasharray="6,3"/>',
        f'<text x="{width - 188}" y="{m_top + 52}" font-family="Arial, sans-serif" font-size="12" fill="#111">lr = 0.10 (Diverges)</text>',
        "</svg>",
    ]

    with open(output_path, "w", encoding="utf-8") as f:
        f.write("\n".join(svg))


def main() -> None:
    os.makedirs("outputs", exist_ok=True)

    # 1. Eight paired daily study-hour and quiz-mark observations
    study_hours = [1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0]
    quiz_marks = [42.0, 48.0, 55.0, 62.0, 68.0, 74.0, 81.0, 88.0]

    base_stats = compute_stats(study_hours, "Baseline Study Hours (n=8)")
    pair_metrics = vector_and_pair_metrics(study_hours, quiz_marks)

    # 2. Outlier test: replace 5.0 -> 25.0
    outlier_hours = [1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 25.0]
    outlier_stats = compute_stats(outlier_hours, "Outlier Study Hours (5.0 -> 25.0)")

    # 3. Constant vector test: zero standard deviation (division-by-zero handling)
    constant_hours = [5.0] * 8
    constant_stats = compute_stats(constant_hours, "Constant Vector ([5.0]*8)")
    constant_pair = vector_and_pair_metrics(constant_hours, quiz_marks)

    # 4. Gradient descent comparison: lr = 0.01 vs lr = 0.1
    losses_001 = run_gradient_descent(study_hours, quiz_marks, lr=0.01, epochs=100)
    losses_01 = run_gradient_descent(study_hours, quiz_marks, lr=0.1, epochs=100)
    save_loss_svg(losses_001, losses_01, "outputs/loss_vs_iteration.svg")

    lines = [
        "=== 1. BASELINE STUDY HOURS STATISTICS ===",
        f"Data: {study_hours}",
        f"Mean: {base_stats['mean']:.4f} | Median: {base_stats['median']:.4f}",
        f"Population Variance (ddof=0): {base_stats['pop_var']:.4f} | Pop Std Dev: {base_stats['pop_std']:.4f}",
        f"Sample Variance (ddof=1):     {base_stats['samp_var']:.4f} | Sample Std Dev: {base_stats['samp_std']:.4f}",
        "",
        "=== 2. DOT PRODUCT, COVARIANCE & CORRELATION ===",
        f"Quiz Marks: {quiz_marks}",
        f"Dot Product (study_hours . quiz_marks): {pair_metrics['dot_product']:.4f}",
        f"Sample Covariance (ddof=1):             {pair_metrics['sample_covariance']:.4f}",
        f"Pearson Correlation (r):                {pair_metrics['correlation_note']}",
        "",
        "=== 3. GRADIENT DESCENT LOSS COMPARISON (100 EPOCHS) ===",
        f"lr = 0.01 -> Initial Loss: {losses_001[0]:.2f} | Epoch 10: {losses_001[10]:.2f} | Final Loss (Epoch 99): {losses_001[-1]:.2f}",
        f"lr = 0.10 -> Initial Loss: {losses_01[0]:.2f} | Epoch 5: {losses_01[5]:.2f} | Final Loss (Epoch 99): {losses_01[-1]:.2e} (Diverged)",
        "",
        "=== 4. EDGE CASE A: OUTLIER TEST (5.0 -> 25.0) ===",
        f"Outlier Data: {outlier_hours}",
        f"Mean jumped:   {base_stats['mean']:.4f} -> {outlier_stats['mean']:.4f}",
        f"Median steady: {base_stats['median']:.4f} -> {outlier_stats['median']:.4f}",
        f"Sample Var:    {base_stats['samp_var']:.4f} -> {outlier_stats['samp_var']:.4f}",
        "",
        "=== 5. EDGE CASE B: CONSTANT VECTOR TEST ([5.0]*8) ===",
        f"Sample Std Dev: {constant_stats['samp_std']:.4f}",
        f"Correlation Result: {constant_pair['correlation_note']}",
    ]

    report_text = "\n".join(lines)
    print(report_text)

    with open("outputs/results_report.txt", "w", encoding="utf-8") as f:
        f.write(report_text + "\n")


if __name__ == "__main__":
    main()
