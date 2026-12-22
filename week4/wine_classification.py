import numpy as np
from sklearn.datasets import load_wine
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.tree import DecisionTreeClassifier


def run_wine_experiment():
    print("=" * 60)
    print("WEEK 4 MINI-LAB: DECISION TREES, CV & EVALUATION (load_wine)")
    print("=" * 60)

    # 1. Load built-in dataset
    wine = load_wine()
    X, y = wine.data, wine.target
    target_names = wine.target_names
    feature_names = wine.feature_names

    print(f"Dataset shape: {X.shape[0]} samples, {X.shape[1]} features")
    print(f"Classes: {list(target_names)}\n")

    # 2. Stratified split: 80% development (train/CV), 20% untouched final test
    X_dev, X_test, y_dev, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=42
    )
    print(f"Development split: {X_dev.shape[0]} rows | Held-out test split: {X_test.shape[0]} rows\n")

    # 3. Compare shallow (1), moderate (3, 5), and unrestricted (None) trees
    print("--- 1. Depth Comparison (Train vs. 5-Fold CV Macro F1) ---")
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    depths = [1, 3, 5, None]

    for depth in depths:
        clf = DecisionTreeClassifier(max_depth=depth, random_state=42)
        clf.fit(X_dev, y_dev)
        train_f1 = f1_score(y_dev, clf.predict(X_dev), average="macro")

        # Manual CV macro F1 across development folds
        fold_scores = []
        for tr_idx, val_idx in cv.split(X_dev, y_dev):
            fold_clf = DecisionTreeClassifier(max_depth=depth, random_state=42)
            fold_clf.fit(X_dev[tr_idx], y_dev[tr_idx])
            val_preds = fold_clf.predict(X_dev[val_idx])
            fold_scores.append(f1_score(y_dev[val_idx], val_preds, average="macro"))

        depth_label = str(depth) if depth is not None else "None (unrestricted)"
        print(
            f"max_depth={depth_label:<20} | "
            f"Train Macro F1: {train_f1:.3f} | "
            f"CV Mean Macro F1: {np.mean(fold_scores):.3f} (+/- {np.std(fold_scores):.3f})"
        )

    # 4. Small depth x min_samples_leaf grid search on development folds
    print("\n--- 2. Grid Search (Depth x Min Samples Leaf) on 5-Fold CV ---")
    param_grid = {
        "max_depth": [1, 3, 5],
        "min_samples_leaf": [1, 2, 4],
    }
    grid = GridSearchCV(
        estimator=DecisionTreeClassifier(random_state=42),
        param_grid=param_grid,
        scoring="f1_macro",
        cv=cv,
        refit=True,
    )
    grid.fit(X_dev, y_dev)

    for params, mean_score, std_score in zip(
        grid.cv_results_["params"],
        grid.cv_results_["mean_test_score"],
        grid.cv_results_["std_test_score"],
    ):
        print(
            f"Params: {str(params):<44} | "
            f"CV Macro F1: {mean_score:.3f} (+/- {std_score:.3f})"
        )

    print(f"\nSelected Best Params: {grid.best_params_} (CV Macro F1: {grid.best_score_:.3f})")
    best_model = grid.best_estimator_

    # 5. Final evaluation on the untouched held-out test set
    print("\n--- 3. Final Held-Out Test Evaluation ---")
    y_pred = best_model.predict(X_test)
    test_acc = accuracy_score(y_test, y_pred)
    test_macro_f1 = f1_score(y_test, y_pred, average="macro")

    print(f"Test Accuracy:  {test_acc:.3f}")
    print(f"Test Macro F1:  {test_macro_f1:.3f}\n")

    print("Labeled Confusion Matrix (Rows = Actual, Columns = Predicted):")
    cm = confusion_matrix(y_test, y_pred)
    header = "Actual \\ Pred  " + "  ".join(f"{name:>8}" for name in target_names)
    print(header)
    for idx, row in enumerate(cm):
        row_str = f"{target_names[idx]:<14} " + "  ".join(f"{val:>8}" for val in row)
        print(row_str)

    print("\nPer-Class Classification Report:")
    print(classification_report(y_test, y_pred, target_names=target_names, digits=3))

    # 6. Inspect one class error (if any)
    print("--- 4. Error Review ---")
    errors = np.where(y_test != y_pred)[0]
    if len(errors) == 0:
        print("No misclassifications on the held-out test set with this split.")
    else:
        err_idx = errors[0]
        print(f"Found {len(errors)} misclassification(s). Inspecting first error (test row {err_idx}):")
        print(f"  Actual Class:    {target_names[y_test[err_idx]]}")
        print(f"  Predicted Class: {target_names[y_pred[err_idx]]}")
        print("  Key Feature Values:")
        for feat_i in [0, 6, 9, 12]:  # alcohol, flavanoids, color_intensity, proline
            print(f"    - {feature_names[feat_i]}: {X_test[err_idx, feat_i]}")


def run_regression_metrics_example():
    print("\n" + "=" * 60)
    print("PART B: REGRESSION METRICS ON SMALL NUMERIC EXAMPLE")
    print("=" * 60)

    y_actual = np.array([10.0, 20.0, 30.0])
    y_pred = np.array([12.0, 18.0, 36.0])

    mae = mean_absolute_error(y_actual, y_pred)
    mse = mean_squared_error(y_actual, y_pred)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_actual, y_pred)

    print(f"Actual:    {y_actual.tolist()}")
    print(f"Predicted: {y_pred.tolist()}")
    print(f"Residuals (pred - actual): {(y_pred - y_actual).tolist()}")
    print(f"MAE:  {mae:.3f}")
    print(f"MSE:  {mse:.3f}")
    print(f"RMSE: {rmse:.3f}")
    print(f"R^2:  {r2:.3f}")

    # Boundary tests
    print("\n--- Boundary Checks ---")
    zero_err_actual = np.array([5.0, 10.0, 15.0])
    print(
        f"Perfect prediction (zero error) -> MAE: "
        f"{mean_absolute_error(zero_err_actual, zero_err_actual):.1f}, "
        f"R^2: {r2_score(zero_err_actual, zero_err_actual):.1f}"
    )

    try:
        mean_absolute_error(np.array([]), np.array([]))
    except ValueError as exc:
        print(f"Empty input boundary check passed (caught expected error): {exc}")


if __name__ == "__main__":
    run_wine_experiment()
    run_regression_metrics_example()
