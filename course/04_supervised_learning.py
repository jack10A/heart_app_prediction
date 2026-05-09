import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.svm import LinearSVC
from sklearn.tree import DecisionTreeClassifier
from data_utils import load_clean_cardio_data, scale_features


TOP_FEATURES = ["age_years", "ap_hi", "ap_lo", "cholesterol", "weight"]
PCA_DATA_PATH = "cardio_pca.csv"


results = []


def safe_name(value):
    return value.replace(" ", "_").replace("-", "_")


def fit_status(train_accuracy, test_accuracy):
    gap = train_accuracy - test_accuracy
    if train_accuracy < 0.65 and test_accuracy < 0.65:
        return "Underfit"
    if gap > 0.10:
        return "Overfit"
    return "Best Fit"


def save_confusion_matrix(y_test, y_pred, model_name, dataset_name):
    cm = confusion_matrix(y_test, y_pred)
    fig, ax = plt.subplots(figsize=(5, 4))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["No Disease", "Disease"],
        yticklabels=["No Disease", "Disease"],
        ax=ax,
    )
    ax.set_title(f"Confusion Matrix - {model_name}\n{dataset_name}")
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    plt.tight_layout()

    filename = f"confusion_matrix_{safe_name(dataset_name)}_{safe_name(model_name)}.png"
    plt.savefig(filename)
    print(f"Confusion matrix saved as {filename}")
    plt.show()


def save_fit_comparison(dataset_name, fit_rows):
    fit_df = pd.DataFrame(fit_rows)

    fig, ax = plt.subplots(figsize=(10, 5))
    x_positions = range(len(fit_df))
    width = 0.35

    train_positions = [x - width / 2 for x in x_positions]
    test_positions = [x + width / 2 for x in x_positions]

    ax.bar(train_positions, fit_df["Train Accuracy"], width=width, label="Train Accuracy", color="steelblue")
    ax.bar(test_positions, fit_df["Test Accuracy"], width=width, label="Test Accuracy", color="orange")

    for index, row in fit_df.iterrows():
        y_position = max(row["Train Accuracy"], row["Test Accuracy"]) + 0.015
        ax.text(index, y_position, row["Fit Type"], ha="center", fontsize=9)

    ax.set_xticks(list(x_positions))
    ax.set_xticklabels(fit_df["Model"], rotation=20)
    ax.set_ylim(0, 1.15)
    ax.set_ylabel("Accuracy")
    ax.set_title(f"Train vs Test Accuracy - {dataset_name}")
    ax.legend()
    ax.grid(True, axis="y", alpha=0.3)
    plt.tight_layout()

    filename = f"fit_comparison_{safe_name(dataset_name)}.png"
    plt.savefig(filename)
    print(f"Fit comparison graph saved as {filename}")
    plt.show()


def evaluate_models(X, y, dataset_name):
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000),
        "Decision Tree": DecisionTreeClassifier(random_state=42),
        "Random Forest": RandomForestClassifier(random_state=42),
        "Linear SVM": LinearSVC(max_iter=5000, random_state=42),
    }

    plt.figure(figsize=(7, 5))
    fit_rows = []

    for name, model in models.items():
        model.fit(X_train, y_train)
        y_train_pred = model.predict(X_train)
        y_pred = model.predict(X_test)
        if hasattr(model, "predict_proba"):
            y_prob = model.predict_proba(X_test)[:, 1]
        else:
            y_prob = model.decision_function(X_test)

        train_acc = accuracy_score(y_train, y_train_pred)
        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred)
        rec = recall_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred)
        auc = roc_auc_score(y_test, y_prob)
        status = fit_status(train_acc, acc)

        results.append(
            {
                "Dataset": dataset_name,
                "Model": name,
                "Train Accuracy": train_acc,
                "Accuracy": acc,
                "Precision": prec,
                "Recall": rec,
                "F1-score": f1,
                "AUC": auc,
                "Fit Type": status,
            }
        )

        fit_rows.append(
            {
                "Model": name,
                "Train Accuracy": train_acc,
                "Test Accuracy": acc,
                "Fit Type": status,
            }
        )

        save_confusion_matrix(y_test, y_pred, name, dataset_name)

        fpr, tpr, _ = roc_curve(y_test, y_prob)
        plt.plot(fpr, tpr, label=f"{name} (AUC = {auc:.2f})")

    plt.plot([0, 1], [0, 1], "k--")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title(f"ROC Curve - {dataset_name}")
    plt.legend()

    filename = f"roc_curve_{dataset_name.replace(' ', '_')}.png"
    plt.savefig(filename)
    print(f"ROC Curve saved as {filename}")
    plt.show()
    save_fit_comparison(dataset_name, fit_rows)


# PCA dataset
pca_df = pd.read_csv(PCA_DATA_PATH)
X_pca = pca_df.drop("cardio", axis=1)
y_pca = pca_df["cardio"].astype(int)

# Feature-selected dataset
df = load_clean_cardio_data()
X_fs = df[TOP_FEATURES]
X_fs_scaled, fs_scaler = scale_features(X_fs)
y_fs = df["cardio"].astype(int)

evaluate_models(X_pca, y_pca, "PCA Dataset")
evaluate_models(X_fs_scaled, y_fs, "Feature-Selected Dataset")

results_df = pd.DataFrame(results)
print("\n=== Model Performance Comparison ===")
print(results_df.pivot(index="Model", columns="Dataset", values="Accuracy"))

results_df.to_csv("model_comparison_results.csv", index=False)
print("\nResults saved to model_comparison_results.csv")
