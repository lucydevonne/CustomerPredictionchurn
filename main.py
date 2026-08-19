import os
import pickle

import numpy as np
import pandas as pd
import streamlit as st
from openai import OpenAI

from utils import create_gauge_chart, create_model_probability_chart


st.set_page_config(
    page_title="Customer Churn Prediction",
    page_icon="📊",
    layout="wide",
)

@st.cache_resource
def load_models():
    # XGBoost is expensive to import on Render's free instances. Import it only
    # after the user requests a prediction so Streamlit can bind its port first.
    import xgboost as xgb

    booster = xgb.Booster()
    booster.load_model("xgb_model.json")
    with open("rf_model.pkl", "rb") as model_file:
        random_forest = pickle.load(model_file)
    with open("knn_model.pkl", "rb") as model_file:
        knn = pickle.load(model_file)
    return booster, random_forest, knn


@st.cache_data
def load_customers():
    return pd.read_csv("churn.csv")


def prepare_input(credit_score, location, gender, age, tenure, balance, num_products, has_credit_card, is_active_member, estimated_salary):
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
        "XGBoost": float(booster.predict(xgb.DMatrix(input_df))[0]),
        "Random Forest": float(random_forest.predict_proba(input_df)[0][1]),
        "K-Nearest Neighbors": float(knn.predict_proba(input_df)[0][1]),
    }
    return float(np.mean(list(probabilities.values()))), probabilities


def local_explanation(probability, customer):
    risk = "high" if probability >= 0.6 else "moderate" if probability >= 0.3 else "low"
    signals = []
    if customer["IsActiveMember"] == 0:
        signals.append("the customer is not currently an active member")
    if customer["Balance"] > 100_000:
        signals.append("they maintain a relatively high account balance")
    if customer["NumOfProducts"] == 1:
        signals.append("they use only one bank product")
    if customer["Age"] >= 50:
        signals.append("their age segment shows elevated historical churn in this dataset")
    detail = "; ".join(signals) if signals else "their profile does not contain an obvious single high-risk signal"
    return f"This customer has a **{risk} churn risk**. The model estimates a **{probability:.1%} probability of churn**; {detail}. Consider a personalized check-in and a relevant retention offer before taking action."


def ai_explanation(probability, customer, surname):
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        return local_explanation(probability, customer), False

    try:
        client = OpenAI(base_url="https://api.groq.com/openai/v1", api_key=api_key, timeout=12.0)
        response = client.chat.completions.create(
            model="llama-3.1-8b-instant",
            messages=[{
                "role": "user",
                "content": (
                    "Explain this bank customer's churn prediction in three concise, "
                    "non-technical bullet points and suggest one retention action. "
                    f"Customer: {surname}. Probability: {probability:.1%}. Features: {customer}"
                ),
            }],
        )
        return response.choices[0].message.content, True
    except Exception:
        return local_explanation(probability, customer), False


st.title("Customer Churn Prediction")

df = load_customers()
customers = [f"{row['CustomerId']} — {row['Surname']}" for _, row in df.iterrows()]

selected_option = st.selectbox("Select a customer", customers)
selected_id = int(selected_option.split(" — ")[0])
selected_surname = selected_option.split(" — ")[1]
selected = df.loc[df["CustomerId"] == selected_id].iloc[0]

left, right = st.columns(2)
with left:
    credit_score = st.number_input("Credit Score", 300, 850, int(selected["CreditScore"]))
    location_options = ["Spain", "France", "Germany"]
    location = st.selectbox("Location", location_options, index=location_options.index(selected["Geography"]))
    gender_options = ["Male", "Female"]
    gender = st.radio("Gender", gender_options, index=gender_options.index(selected["Gender"]))
    age = st.number_input("Age", 18, 100, int(selected["Age"]))
    tenure = st.number_input("Tenure (years)", 0, 50, int(selected["Tenure"]))
with right:
    balance = st.number_input("Balance", min_value=0.0, value=float(selected["Balance"]), format="%.2f")
    num_products = st.number_input("Number of Products", 1, 10, int(selected["NumOfProducts"]))
    has_credit_card = st.checkbox("Has Credit Card", bool(selected["HasCrCard"]))
    is_active_member = st.checkbox("Is Active Member", bool(selected["IsActiveMember"]))
    estimated_salary = st.number_input("Estimated Salary", min_value=0.0, value=float(selected["EstimatedSalary"]), format="%.2f")

submitted = st.button("Analyze churn risk")

if submitted:
    input_df, input_values = prepare_input(credit_score, location, gender, age, tenure, balance, num_products, has_credit_card, is_active_member, estimated_salary)
    with st.spinner("Comparing model predictions…"):
        average_probability, model_probabilities = predict(input_df)

    chart_one, chart_two = st.columns(2)
    with chart_one:
        st.plotly_chart(create_gauge_chart(average_probability), use_container_width=True)
        st.write(f"The customer has a {average_probability:.2%} probability of churning.")
    with chart_two:
        st.plotly_chart(create_model_probability_chart(model_probabilities), use_container_width=True)

    explanation, used_ai = ai_explanation(average_probability, input_values, selected_surname)
    st.markdown("---")
    st.subheader("Explanation of Prediction")
    st.markdown(explanation)
    if not used_ai:
        st.caption("Generated locally because AI commentary is unavailable. The model prediction itself is unaffected.")
