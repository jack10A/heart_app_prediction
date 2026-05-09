import matplotlib.pyplot as plt
import seaborn as sns#data visualization heatmap
from sklearn.ensemble import IsolationForest
from data_utils import (
    CLEAN_DATA_PATH,
    NUMERIC_COLUMNS,
    clean_cardio_data,
    load_raw_cardio_data,
    scale_features,
    split_features_target,
)
from visualizations import (
    plot_age_line,
    plot_blood_pressure_multiline,
    plot_cardio_pie,
    plot_cholesterol_bar,
    plot_outlier_histograms,
)

# Load dataset
raw_df = load_raw_cardio_data()
print("Raw dataset shape:", raw_df.shape)

# Clean dataset
df = clean_cardio_data(raw_df)
df.to_csv(CLEAN_DATA_PATH, index=False)
print("Cleaned dataset shape:", df.shape)
print(f"Cleaned dataset saved as {CLEAN_DATA_PATH}")

# Summary statistics
print(df.describe())#mean, std, min, max,..........

# Histograms for numeric columns
df[NUMERIC_COLUMNS].hist(figsize=(12, 8))
plt.tight_layout()
plt.show()

# Boxplots to observe outliers
plt.figure(figsize=(10, 6))
sns.boxplot(data=df[NUMERIC_COLUMNS])
plt.title("Boxplots for Numeric Features")
plt.xticks(rotation=30)
plt.tight_layout()
plt.show()

# Histograms with outlier limits
fig = plot_outlier_histograms(df)
plt.show()

# Correlation heatmap
plt.figure(figsize=(10, 6))
sns.heatmap(df.corr(), annot=True, cmap="coolwarm")
plt.show()

# Pie chart: disease/no disease distribution
fig = plot_cardio_pie(df)
plt.show()

# Bar graph: disease rate by cholesterol level
fig = plot_cholesterol_bar(df)
plt.show()

# Line plot: disease rate by age group
fig = plot_age_line(df)
plt.show()

# Multi-line plot: average systolic and diastolic pressure by age group
fig = plot_blood_pressure_multiline(df)
plt.show()

# Anomaly detection
X, y = split_features_target(df)
X_scaled, scaler = scale_features(X)
isolation_forest = IsolationForest(contamination=0.03, random_state=42)
anomaly_labels = isolation_forest.fit_predict(X_scaled)
anomaly_count = (anomaly_labels == -1).sum()
print("Detected anomalies with Isolation Forest:", anomaly_count)

scaled_df = df.copy()
scaled_df[X.columns] = X_scaled
print(scaled_df.head())
