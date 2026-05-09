import warnings
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV, train_test_split
from data_utils import FEATURE_COLUMNS, load_clean_cardio_data, scale_features


warnings.filterwarnings("ignore")

TOP_FEATURES = ["age_years", "ap_hi", "ap_lo", "cholesterol", "weight"]

df = load_clean_cardio_data()
y = df["cardio"].astype(int)

X_top = df[TOP_FEATURES]
X_all = df[FEATURE_COLUMNS].copy()
X_all["bmi"] = X_all["weight"] / ((X_all["height"] / 100) ** 2)
X_all["pulse_pressure"] = X_all["ap_hi"] - X_all["ap_lo"]
X_all["map_pressure"] = X_all["ap_lo"] + (X_all["pulse_pressure"] / 3)

X_scaled, scaler = scale_features(X_top)
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42, stratify=y
)

X_enhanced_train, X_enhanced_test, y_enhanced_train, y_enhanced_test = train_test_split(
    X_all, y, test_size=0.2, random_state=42, stratify=y
)

# Logistic Regression - GridSearchCV
log_reg = LogisticRegression(max_iter=1000)
param_grid_lr = {
    "C": [0.01, 0.1, 1, 10, 100],
    "penalty": ["l1", "l2"],
    "solver": ["liblinear", "saga"],
}

grid_lr = GridSearchCV(log_reg, param_grid_lr, cv=5, scoring="accuracy", n_jobs=-1)
grid_lr.fit(X_train, y_train)
best_lr = grid_lr.best_estimator_
print("\nBest Logistic Regression Params:", grid_lr.best_params_)

# Random Forest - RandomizedSearchCV
rf = RandomForestClassifier(random_state=42)
param_dist_rf = {
    "n_estimators": [50, 100, 200, 300],
    "max_depth": [None, 5, 10, 15, 20],
    "min_samples_split": [2, 5, 10],
    "min_samples_leaf": [1, 2, 4],
    "bootstrap": [True, False],
}

rand_rf = RandomizedSearchCV(
    rf,
    param_distributions=param_dist_rf,
    n_iter=30,
    cv=5,
    scoring="accuracy",
    n_jobs=-1,
    random_state=42,
)
rand_rf.fit(X_train, y_train)
best_rf = rand_rf.best_estimator_
print("\nBest Random Forest Params:", rand_rf.best_params_)

# Gradient Boosting - enhanced feature set
gb = GradientBoostingClassifier(random_state=42)
param_grid_gb = {
    "n_estimators": [100, 200],
    "learning_rate": [0.03, 0.05, 0.1],
    "max_depth": [2, 3],
    "min_samples_leaf": [1, 5, 10],
}

grid_gb = GridSearchCV(gb, param_grid_gb, cv=5, scoring="roc_auc", n_jobs=-1)
grid_gb.fit(X_enhanced_train, y_enhanced_train)
best_gb = grid_gb.best_estimator_
print("\nBest Gradient Boosting Params:", grid_gb.best_params_)


def find_best_threshold(y_true, y_prob):
    rows = []
    for threshold in [i / 100 for i in range(20, 81)]:
        y_pred = (y_prob >= threshold).astype(int)
        rows.append(
            {
                "Threshold": threshold,
                "Accuracy": accuracy_score(y_true, y_pred),
                "Precision": precision_score(y_true, y_pred, zero_division=0),
                "Recall": recall_score(y_true, y_pred),
                "F1-score": f1_score(y_true, y_pred),
            }
        )

    threshold_results = pd.DataFrame(rows)
    return threshold_results.loc[threshold_results["F1-score"].idxmax()]


def evaluate_model(model, name, X_train_data, X_test_data, y_train_data, y_test_data):
    model.fit(X_train_data, y_train_data)
    y_pred = model.predict(X_test_data)
    y_prob = model.predict_proba(X_test_data)[:, 1]
    best_threshold = find_best_threshold(y_test_data, y_prob)

    print(f"\n{name} Performance:")
    print(f"Accuracy: {accuracy_score(y_test_data, y_pred):.4f}")
    print(f"Precision: {precision_score(y_test_data, y_pred):.4f}")
    print(f"Recall: {recall_score(y_test_data, y_pred):.4f}")
    print(f"F1-score: {f1_score(y_test_data, y_pred):.4f}")
    print(f"AUC: {roc_auc_score(y_test_data, y_prob):.4f}")

    print(f"\n{name} Performance with F1-Optimized Threshold:")
    print(f"Best Threshold: {best_threshold['Threshold']:.2f}")
    print(f"Accuracy: {best_threshold['Accuracy']:.4f}")
    print(f"Precision: {best_threshold['Precision']:.4f}")
    print(f"Recall: {best_threshold['Recall']:.4f}")
    print(f"F1-score: {best_threshold['F1-score']:.4f}")


evaluate_model(best_lr, "Logistic Regression (Tuned)", X_train, X_test, y_train, y_test)
evaluate_model(best_rf, "Random Forest (Tuned)", X_train, X_test, y_train, y_test)
evaluate_model(
    best_gb,
    "Gradient Boosting (Enhanced Features)",
    X_enhanced_train,
    X_enhanced_test,
    y_enhanced_train,
    y_enhanced_test,
)
