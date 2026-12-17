
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import json

from pathlib import Path

# 1. PAGE CONFIGURATION

st.set_page_config(
    page_title="Bank Depositor Prediction",
    page_icon="🏦",
    layout="wide"
)

# 2. PROJECT PATH

BASE_DIR = Path(__file__).resolve().parents[1]

MODEL_PATH = BASE_DIR / "models" / "bank_depositor_model.pkl"

METADATA_PATH = BASE_DIR / "models" / "model_metadata.json"


# 3. LOAD TRAINED MODEL

@st.cache_resource
def load_model():

    model = joblib.load(MODEL_PATH)

    return model


# 4. LOAD MODEL METADATA

@st.cache_data
def load_metadata():

    with open(METADATA_PATH, "r") as file:

        metadata = json.load(file)

    return metadata


# 5. CHECK MODEL FILES

if not MODEL_PATH.exists():

    st.error("Trained model not found!")

    st.info("Please run Notebook 05 first.")

    st.stop()


if not METADATA_PATH.exists():

    st.error("Model metadata not found!")

    st.info("Please generate model_metadata.json in Notebook 05.")

    st.stop()


model = load_model()

metadata = load_metadata()


# 6. DASHBOARD HEADER

st.title("🏦 Bank Depositor Prediction")

st.write(
    "Machine Learning Based Bank Term Deposit "
    "Subscription Prediction System"
)

st.divider()

# 7. SIDEBAR

st.sidebar.title("Bank Prediction")

st.sidebar.write(
    "Enter customer information to predict "
    "whether the customer will subscribe."
)

st.sidebar.info(
    "Algorithm: XGBoost Classifier"
)


# 8. CUSTOMER INPUT FORM

st.header("Customer Information")

values = {}

with st.form("customer_form"):

    left, right = st.columns(2)

    # CATEGORICAL INPUTS

    st.subheader("Categorical Details")

    for i, col in enumerate(
        metadata['categorical_columns']
    ):

        target = left if i % 2 == 0 else right

        options = metadata['categorical_options'][col]

        if len(options) == 0:

            options = ["unknown"]

        default_index = (
            options.index("unknown")
            if "unknown" in options
            else 0
        )

        values[col] = target.selectbox(
            col.replace("_", " ").title(),
            options,
            index=default_index
        )


    st.divider()


    # NUMERICAL INPUTS
    
    st.subheader("Numerical Details")

    for i, col in enumerate(
        metadata['numeric_columns']
    ):

        if col in ['pdays', 'previously_contacted']:

            continue

        target = left if i % 2 == 0 else right

        default_value = metadata['numeric_defaults'][col]

        values[col] = target.number_input(
            col.replace("_", " ").title(),
            value=float(default_value)
        )


    st.divider()


    # PREVIOUS CONTACT INFORMATION

    st.subheader("Previous Campaign Details")

    previous_contact = st.selectbox(
        "Was the customer contacted previously?",
        ["No", "Yes"]
    )

    if previous_contact == "Yes":

        pdays_value = st.number_input(
            "Days Since Previous Contact",
            min_value=0,
            max_value=998,
            value=10
        )

        values['pdays'] = float(pdays_value)

        values['previously_contacted'] = 1

    else:

        values['pdays'] = np.nan

        values['previously_contacted'] = 0


    # PREDICTION BUTTON

    submit = st.form_submit_button(
        "Predict Subscription",
        use_container_width=True
    )


# 9. MODEL PREDICTION

if submit:

    # Create input DataFrame
    input_df = pd.DataFrame([values])


    # Arrange columns in training order
    input_df = input_df.reindex(
        columns=metadata['feature_columns']
    )


    # Convert categorical columns to string
    for col in metadata['categorical_columns']:

        input_df[col] = input_df[col].astype(str)


    # Make prediction
    prediction = model.predict(input_df)


    # Calculate probabilities
    probabilities = model.predict_proba(input_df)


    # Get Yes probability
    yes_index = list(model.classes_).index(1)

    yes_probability = probabilities[0][yes_index]


    # 10. DISPLAY RESULTS

    st.divider()
    st.header("Prediction Results")
    col1, col2 = st.columns(2)
    
    with col1:
        st.metric(
            "Subscription Probability",
            f"{yes_probability * 100:.2f}%"
        )
    with col2:
        st.metric(
            "Prediction",
            "YES" if prediction[0] == 1 else "NO"
        )


    # 11. RESULT MESSAGE
    
    if prediction[0] == 1:
        st.success(
            "Customer is likely to subscribe "
            "to the bank term deposit!"
        )
    else:
        st.warning(
            "Customer is unlikely to subscribe "
            "to the bank term deposit."
        )


    # 12. PROBABILITY GRAPH
    
    st.subheader("Prediction Probability")

    probability_df = pd.DataFrame({
        "Result": ["No", "Yes"],
        "Probability": [
            probabilities[0][list(model.classes_).index(0)] * 100,
            probabilities[0][yes_index] * 100
        ]
    })

    st.bar_chart(
        probability_df.set_index("Result")
    )

    # 13. CUSTOMER INPUT DATA
    
    with st.expander("View Customer Input Details"):
        st.dataframe(
            input_df,
            use_container_width=True
        )

# 14. FOOTER

st.divider()

st.caption(
    "Bank Depositor Prediction | "
    "Powered by Python, Streamlit and XGBoost"
)

