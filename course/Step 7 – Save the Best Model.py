import joblib
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from data_utils import load_clean_cardio_data, scale_features


TOP_FEATURES = ["age_years", "ap_hi", "ap_lo", "cholesterol", "weight"]

df = load_clean_cardio_data()
X = df[TOP_FEATURES]
y = df["cardio"].astype(int)

X_scaled, scaler = scale_features(X)
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42, stratify=y
)

final_model = LogisticRegression(max_iter=1000)
final_model.fit(X_train, y_train)

joblib.dump(final_model, "best_model.pkl")
joblib.dump(scaler, "scaler.pkl")

print("Model and scaler saved successfully!")
