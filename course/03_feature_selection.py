import numpy as np
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import RFE, SelectKBest, chi2
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import MinMaxScaler
from data_utils import load_clean_cardio_data, scale_features, split_features_target


# Load cleaned dataset
df = load_clean_cardio_data()
X, y = split_features_target(df)

# Standardize features for Logistic Regression / RFE
X_scaled, scaler = scale_features(X)

# Method 1: Feature Importance with Random Forest
rf = RandomForestClassifier(n_estimators=100, random_state=42)
rf.fit(X, y)

importances = rf.feature_importances_
indices = np.argsort(importances)[::-1]

plt.figure(figsize=(9, 5))
plt.title("Feature Importance (Random Forest)")
plt.bar(range(X.shape[1]), importances[indices], align="center")
plt.xticks(range(X.shape[1]), X.columns[indices], rotation=45)
plt.tight_layout()
plt.show()

print("\nRandom Forest Feature Ranking:")
for rank, index in enumerate(indices, start=1):
    print(f"{rank}. {X.columns[index]}: {importances[index]:.4f}")

# Method 2: Recursive Feature Elimination
lr = LogisticRegression(max_iter=1000)
rfe = RFE(lr, n_features_to_select=5)
rfe.fit(X_scaled, y)
print("\nRFE Selected Features:", X.columns[rfe.support_].tolist())

# Method 3: Chi-Square Test
X_minmax = MinMaxScaler().fit_transform(X)
chi2_selector = SelectKBest(chi2, k=5)
chi2_selector.fit(X_minmax, y)
print("\nChi-Square Selected Features:", X.columns[chi2_selector.get_support()].tolist())
