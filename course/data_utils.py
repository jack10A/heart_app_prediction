import pandas as pd
from sklearn.preprocessing import StandardScaler


RAW_DATA_PATH = "cardio_train.csv"
CLEAN_DATA_PATH = "cardio_cleaned.csv"
TARGET_COLUMN = "cardio"

FEATURE_COLUMNS = [
    "age_years",
    "gender",
    "height",
    "weight",
    "ap_hi",
    "ap_lo",
    "cholesterol",
    "gluc",
    "smoke",
    "alco",
    "active",
]

CATEGORICAL_COLUMNS = ["gender", "cholesterol", "gluc", "smoke", "alco", "active"]
NUMERIC_COLUMNS = ["age_years", "height", "weight", "ap_hi", "ap_lo"]


def load_raw_cardio_data():
    return pd.read_csv(RAW_DATA_PATH, sep=";")


def clean_cardio_data(df):
    cleaned = df.copy()

    if "id" in cleaned.columns:
        cleaned = cleaned.drop(columns=["id"])

    cleaned = cleaned.drop_duplicates()
    cleaned["age_years"] = (cleaned["age"] / 365.25).round(1)
    cleaned = cleaned.drop(columns=["age"])

    cleaned = cleaned[
        (cleaned["age_years"].between(25, 100))
        & (cleaned["height"].between(120, 220))
        & (cleaned["weight"].between(35, 200))
        & (cleaned["ap_hi"].between(80, 250))
        & (cleaned["ap_lo"].between(40, 160))
        & (cleaned["ap_hi"] > cleaned["ap_lo"])
    ]

    ordered_columns = FEATURE_COLUMNS + [TARGET_COLUMN]
    cleaned = cleaned[ordered_columns].reset_index(drop=True)
    return cleaned


def load_clean_cardio_data(save_if_missing=True):
    try:
        return pd.read_csv(CLEAN_DATA_PATH)
    except FileNotFoundError:
        if not save_if_missing:
            raise
        cleaned = clean_cardio_data(load_raw_cardio_data())
        cleaned.to_csv(CLEAN_DATA_PATH, index=False)
        return cleaned


def split_features_target(df):
    X = df[FEATURE_COLUMNS]
    y = df[TARGET_COLUMN].astype(int)
    return X, y


def scale_features(X):
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    return X_scaled, scaler
