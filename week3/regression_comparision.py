import numpy as np
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures


def main():
    # Small synthetic numeric dataset (16 rows):
    # Feature X: Weekly study hours | Target y: Exam score (0-100 scale, slightly curved)
    hours = np.array(
        [1, 1.5, 2, 2.5, 3, 3.5, 4, 4.5, 5, 5.5, 6, 6.5, 7, 7.5, 8, 9],
        dtype=float,
    ).reshape(-1, 1)
    scores = np.array(
        [32, 36, 41, 45, 50, 54, 59, 63, 68, 72, 76, 80, 83, 86, 88, 91],
        dtype=float,
    )

    # Split into development (train) and held-out validation sets
    X_train, X_val, y_train, y_val = train_test_split(
        hours, scores, test_size=0.25, random_state=42
    )

    # Define models on the exact same development split
    models = {
        "Dummy (Mean Baseline)": DummyRegressor(strategy="mean"),
        "Linear Regression": LinearRegression(),
        "Polynomial Pipeline (deg=2)": make_pipeline(
            PolynomialFeatures(degree=2, include_bias=False),
            LinearRegression(),
        ),
    }

    print("=== REGRESSION COMPARISON (Synthetic Study Hours -> Exam Score) ===")
    print(f"Train samples: {len(X_train)} | Validation samples: {len(X_val)}\n")

    results = []
    for name, model in models.items():
        model.fit(X_train, y_train)
        preds = model.predict(X_val)

        mae = mean_absolute_error(y_val, preds)
        rmse = np.sqrt(mean_squared_error(y_val, preds))
        r2 = r2_score(y_val, preds)
        results.append((name, mae, rmse, r2))

        print(f"{name}")
        print(f"  MAE : {mae:.2f}")
        print(f"  RMSE: {rmse:.2f}")
        print(f"  R^2 : {r2:.4f}\n")

    best_name = min(results, key=lambda item: item[2])[0]
    print(f"Selected model (lowest validation RMSE): {best_name}")


if __name__ == "__main__":
    main()
