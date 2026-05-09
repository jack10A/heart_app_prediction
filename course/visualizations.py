import math

import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import train_test_split

from data_utils import NUMERIC_COLUMNS


def plot_outlier_histograms(df, columns=None):
    columns = columns or NUMERIC_COLUMNS
    n_cols = 2
    n_rows = math.ceil(len(columns) / n_cols)
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(12, 4 * n_rows))
    axes = axes.flatten()

    for ax, column in zip(axes, columns):
        q1 = df[column].quantile(0.25)
        q3 = df[column].quantile(0.75)
        iqr = q3 - q1
        lower_bound = q1 - 1.5 * iqr
        upper_bound = q3 + 1.5 * iqr

        sns.histplot(df[column], bins=40, kde=True, color="lightblue", edgecolor="black", ax=ax)
        ax.axvline(lower_bound, color="red", linestyle="--", label="Lower outlier limit")
        ax.axvline(upper_bound, color="red", linestyle="--", label="Upper outlier limit")
        ax.set_title(f"Outlier Histogram - {column}")
        ax.set_xlabel(column)
        ax.set_ylabel("Count")
        ax.legend()

    for ax in axes[len(columns) :]:
        ax.set_visible(False)

    plt.tight_layout()
    return fig


def plot_cardio_pie(df):
    counts = df["cardio"].value_counts().sort_index()
    labels = ["No Disease", "Disease"]

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.pie(counts, labels=labels, autopct="%1.2f%%", startangle=90)
    ax.set_title("Cardiovascular Disease Distribution")
    return fig


def plot_cholesterol_bar(df):
    grouped = df.groupby("cholesterol")["cardio"].mean().reset_index()
    grouped["cardio"] = grouped["cardio"] * 100

    fig, ax = plt.subplots(figsize=(7, 4))
    sns.barplot(
        data=grouped,
        x="cholesterol",
        y="cardio",
        hue="cholesterol",
        palette="viridis",
        legend=False,
        ax=ax,
    )
    ax.set_title("Disease Rate by Cholesterol Level")
    ax.set_xlabel("Cholesterol Level")
    ax.set_ylabel("Disease Rate (%)")
    return fig


def plot_age_line(df):
    age_group = (df["age_years"] // 5 * 5).astype(int)
    grouped = df.assign(age_group=age_group).groupby("age_group")["cardio"].mean().reset_index()
    grouped["cardio"] = grouped["cardio"] * 100

    fig, ax = plt.subplots(figsize=(8, 4))
    sns.lineplot(data=grouped, x="age_group", y="cardio", marker="o", color="green", ax=ax)
    ax.set_title("Disease Rate by Age Group")
    ax.set_xlabel("Age Group")
    ax.set_ylabel("Disease Rate (%)")
    ax.grid(True, alpha=0.4)
    return fig


def plot_blood_pressure_multiline(df):
    age_group = (df["age_years"] // 5 * 5).astype(int)
    grouped = (
        df.assign(age_group=age_group)
        .groupby("age_group")[["ap_hi", "ap_lo"]]
        .mean()
        .reset_index()
    )

    fig, ax = plt.subplots(figsize=(8, 4))
    sns.lineplot(data=grouped, x="age_group", y="ap_hi", marker="o", color="red", label="ap_hi", ax=ax)
    sns.lineplot(data=grouped, x="age_group", y="ap_lo", marker="o", color="blue", label="ap_lo", ax=ax)
    ax.set_title("Average Blood Pressure by Age Group")
    ax.set_xlabel("Age Group")
    ax.set_ylabel("Average Blood Pressure")
    ax.grid(True, alpha=0.4)
    ax.legend()
    return fig


def plot_model_confusion_matrix(model, scaler, df, features):
    X = df[features]
    y = df["cardio"].astype(int)
    _, X_test, _, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    X_test_scaled = scaler.transform(X_test)
    y_pred = model.predict(X_test_scaled)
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
    ax.set_title("Confusion Matrix")
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    return fig
