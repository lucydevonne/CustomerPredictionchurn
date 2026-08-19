import os
import pickle

import numpy as np
import pandas as pd
import streamlit as st
from openai import OpenAI

from utils import create_gauge_chart, create_model_probability_chart


st.set_page_config(
    page_title="ChurnSignal | Customer Intelligence",
    page_icon="📊",
    layout="wide",
)

st.markdown(
    """
    <style>
      .stApp { background: #f6f7f4; color: #17201d; }
      .block-container { max-width: 1120px; padding-top: 2.2rem; padding-bottom: 3rem; }
      [data-testid="stHeader"] { background: transparent; }
      .hero {
        padding: 2.4rem 2.5rem; margin-bottom: 1.4rem; border-radius: 24px;
        color: white; background: linear-gradient(125deg, #123f35, #18745a);
        box-shadow: 0 20px 45px rgba(18, 63, 53, .18);
      }
      .hero-label { font-size: .75rem; font-weight: 700; letter-spacing: .12em; text-transform: uppercase; opacity: .72; }
      .hero h1 { margin: .55rem 0 .6rem; font-size: clamp(2.3rem, 5vw, 4rem); line-height: 1; letter-spacing: -.045em; }
      .hero p { max-width: 680px; margin: 0; color: rgba(255,255,255,.78); font-size: 1.05rem; line-height: 1.6; }
      div[data-testid="stForm"] { padding: 1.5rem; border: 1px solid #dde4df; border-radius: 20px; background: white; box-shadow: 0 12px 35px rgba(35,54,46,.06); }
      div[data-testid="stMetric"] { padding: 1rem; border: 1px solid #dde4df; border-radius: 14px; background: white; }
      .section-kicker { color: #176b52; font-size: .73rem; font-weight: 800; letter-spacing: .11em; text-transform: uppercase; }
      .hint { padding: 1rem 1.2rem; border-radius: 14px; background: #eaf5ef; color: #285648; font-size: .9rem; }
      .stButton > button, .stFormSubmitButton > button { border-radius: 10px; border: 0; color: white; background: #176b52; font-weight: 700; }
      .stButton > button:hover, .stFormSubmitButton > button:hover { color: white; background: #10513f; }
    </style>
    """,
    unsafe_allow_html=True,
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


st.markdown(
    """
    <section class="hero">
      <div class="hero-label">Customer intelligence · Machine learning</div>
      <h1>Predict churn.<br>Protect relationships.</h1>
      <p>Review a customer profile, compare three predictive models, and turn churn risk into a clear retention action.</p>
    </section>
    """,
    unsafe_allow_html=True,
)

df = load_customers()
customers = [f"{row['CustomerId']} — {row['Surname']}" for _, row in df.iterrows()]

st.markdown('<div class="section-kicker">Customer profile</div>', unsafe_allow_html=True)
selected_option = st.selectbox("Choose a customer to analyze", customers)
selected_id = int(selected_option.split(" — ")[0])
selected_surname = selected_option.split(" — ")[1]
selected = df.loc[df["CustomerId"] == selected_id].iloc[0]

with st.form("prediction_form"):
    left, right = st.columns(2, gap="large")
    with left:
        credit_score = st.number_input("Credit score", 300, 850, int(selected["CreditScore"]))
        location_options = ["Spain", "France", "Germany"]
        location = st.selectbox("Location", location_options, index=location_options.index(selected["Geography"]))
        gender_options = ["Male", "Female"]
        gender = st.radio("Gender", gender_options, index=gender_options.index(selected["Gender"]), horizontal=True)
        age = st.number_input("Age", 18, 100, int(selected["Age"]))
        tenure = st.number_input("Tenure (years)", 0, 50, int(selected["Tenure"]))
    with right:
        balance = st.number_input("Balance", min_value=0.0, value=float(selected["Balance"]), format="%.2f")
        num_products = st.number_input("Number of products", 1, 10, int(selected["NumOfProducts"]))
        has_credit_card = st.checkbox("Has credit card", bool(selected["HasCrCard"]))
        is_active_member = st.checkbox("Is active member", bool(selected["IsActiveMember"]))
        estimated_salary = st.number_input("Estimated salary", min_value=0.0, value=float(selected["EstimatedSalary"]), format="%.2f")

    submitted = st.form_submit_button("Analyze churn risk", use_container_width=True)

if not submitted:
    st.markdown('<div class="hint">Adjust the profile if needed, then select <strong>Analyze churn risk</strong>. No external API is called until you request an analysis.</div>', unsafe_allow_html=True)
else:
    input_df, input_values = prepare_input(credit_score, location, gender, age, tenure, balance, num_products, has_credit_card, is_active_member, estimated_salary)
    with st.spinner("Comparing model predictions…"):
        average_probability, model_probabilities = predict(input_df)

    st.markdown("---")
    st.markdown('<div class="section-kicker">Risk intelligence</div>', unsafe_allow_html=True)
    metric_one, metric_two, metric_three = st.columns(3)
    metric_one.metric("Average churn risk", f"{average_probability:.1%}")
    metric_two.metric("Risk level", "High" if average_probability >= 0.6 else "Moderate" if average_probability >= 0.3 else "Low")
    metric_three.metric("Models compared", len(model_probabilities))

    chart_one, chart_two = st.columns(2, gap="large")
    with chart_one:
        st.plotly_chart(create_gauge_chart(average_probability), use_container_width=True)
    with chart_two:
        st.plotly_chart(create_model_probability_chart(model_probabilities), use_container_width=True)

    explanation, used_ai = ai_explanation(average_probability, input_values, selected_surname)
    st.subheader("What this means")
    st.markdown(explanation)
    if not used_ai:
        st.caption("Generated locally because AI commentary is unavailable. The model prediction itself is unaffected.")

    st.info("Predictions support retention planning and should not be used as the sole basis for decisions about a customer.")
