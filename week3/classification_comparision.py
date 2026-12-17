from sklearn.datasets import load_wine
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


def main():
    # Built-in labeled dataset: Wine (178 samples, 13 features, 3 classes)
    wine = load_wine()
    X, y = wine.data, wine.target

    # Hold out 25% strictly for final evaluation after model selection
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, stratify=y, random_state=42
    )

    # Pipelines ensure StandardScaler is fit ONLY on training folds (no data leakage)
    pipelines = {
        "Logistic Regression": make_pipeline(
            StandardScaler(), LogisticRegression(max_iter=1000, random_state=42)
        ),
        "KNN (k=5)": make_pipeline(
            StandardScaler(), KNeighborsClassifier(n_neighbors=5)
        ),
        "SVM (RBF kernel)": make_pipeline(
            StandardScaler(), SVC(kernel="rbf", random_state=42)
        ),
    }

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    print("=== CLASSIFICATION COMPARISON (Built-in Wine Dataset) ===")
    print(f"Train samples: {len(X_train)} | Held-out test samples: {len(X_test)}\n")

    cv_scores = {}
    for name, pipe in pipelines.items():
        scores = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="accuracy")
        cv_scores[name] = scores.mean()
        print(f"{name:22s} | 5-Fold CV Accuracy: {scores.mean():.4f} (+/- {scores.std():.4f})")

    # Select best model strictly from training cross-validation
    best_name = max(cv_scores, key=cv_scores.get)
    best_model = pipelines[best_name]
    print(f"\nSelected model from CV: {best_name}")

    # Refit on full training split and evaluate ONCE on held-out test set
    best_model.fit(X_train, y_train)
    y_pred = best_model.predict(X_test)

    print("\n=== HELD-OUT TEST EVALUATION ===")
    print(f"Test Accuracy: {accuracy_score(y_test, y_pred):.4f}")
    print("\nConfusion Matrix:")
    print(confusion_matrix(y_test, y_pred))
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=wine.target_names))


if __name__ == "__main__":
    main()
