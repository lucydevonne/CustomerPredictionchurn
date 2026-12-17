
import pickle
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd


BASE_DIR = Path(__file__).resolve().parent


@lru_cache(maxsize=1)
def load_models():
    import xgboost as xgb

    booster = xgb.Booster()
    booster.load_model(str(BASE_DIR / "xgb_model.json"))

    with open(BASE_DIR / "rf_model.pkl", "rb") as model_file:
        random_forest = pickle.load(model_file)

    with open(BASE_DIR / "knn_model.pkl", "rb") as model_file:
        knn = pickle.load(model_file)

    return booster, random_forest, knn


def prepare_input(
    credit_score,
    location,
    gender,
    age,
    tenure,
    balance,
    num_products,
    has_credit_card,
    is_active_member,
    estimated_salary
):
    values = {
        "CreditScore": credit_score,
        "Age": age,
        "Tenure": tenure,
        "Balance": balance,
        "NumOfProducts": num_products,
        "HasCrCard": int(has_credit_card),
        "IsActiveMember": int(is_active_member),
        "EstimatedSalary": estimated_salary,
        "Geography_France": int(location == "France"),
        "Geography_Germany": int(location == "Germany"),
        "Geography_Spain": int(location == "Spain"),
        "Gender_Male": int(gender == "Male"),
        "Gender_Female": int(gender == "Female"),
    }

    return pd.DataFrame([values]), values


def predict(input_df):
    import xgboost as xgb

    booster, random_forest, knn = load_models()

    probabilities = {
        "XGBoost": float(
            booster.predict(xgb.DMatrix(input_df))[0]
        ),
        "Random Forest": float(
            random_forest.predict_proba(input_df)[0][1]
        ),
        "K-Nearest Neighbors": float(
            knn.predict_proba(input_df)[0][1]
        ),
    }

    return float(np.mean(list(probabilities.values()))), probabilities
