import streamlit as st
import pandas as pd
import joblib

# Page Configuration
st.set_page_config(
    page_title="Customer Churn Prediction",
    page_icon="📊",
    layout="wide"
)


# Prediction History Setup
if "prediction_history" not in st.session_state:
    st.session_state.prediction_history = []

# Custom CSS Styling

st.markdown("""
<style>

.stApp {
    background-color: #F4F7FB;
}

h1 {
    color: #163A5F;
    font-weight: 800;
}

h2, h3 {
    color: #24527A;
}

.stButton > button {
    background-color: #1769AA;
    color: white;
    border-radius: 10px;
    border: none;
    padding: 12px 25px;
    font-weight: bold;
    width: 100%;
}

.stButton > button:hover {
    background-color: #104C80;
    color: white;
    border: none;
}

div[data-testid="stSelectbox"],
div[data-testid="stNumberInput"] {
    border-radius: 10px;
}

div[data-testid="stAlert"] {
    border-radius: 10px;
}

hr {
    border-color: #D5E1ED;
}

</style>
""", unsafe_allow_html=True)

# Load Model
model = joblib.load("models/best_churn_model.pkl")
model.multi_class = "auto"

# Title
st.title("📊 Customer Churn Prediction")
st.write("Predict whether a customer is likely to leave the service.")

st.success("Machine Learning Model Loaded Successfully!")

# Customer Analytics Dashboard

df = pd.read_csv("data/customer_churn_1000.csv")

st.divider()
st.header("📊 Customer Analytics Overview")

col1, col2, col3, col4 = st.columns(4)

total_customers = len(df)
churned = (df["Churn"] == "Yes").sum()
retained = (df["Churn"] == "No").sum()
churn_rate = (churned / total_customers) * 100

col1.metric("Total Customers", total_customers)
col2.metric("Churned Customers", churned)
col3.metric("Retained Customers", retained)
col4.metric("Churn Rate", f"{churn_rate:.1f}%")

st.header("Customer Details")

col1, col2 = st.columns(2)


with col1:
    gender = st.selectbox("Gender", ["Female", "Male"])
    senior_citizen = st.selectbox("Senior Citizen", [0, 1])
    partner = st.selectbox("Partner", ["Yes", "No"])
    dependents = st.selectbox("Dependents", ["Yes", "No"])
    tenure = st.slider("Tenure (Months)", 0, 72, 12)
    phone_service = st.selectbox("Phone Service", ["Yes", "No"])

    monthly_charges = st.number_input(
        "Monthly Charges", min_value=0.0, value=70.0
    )

    multiple_lines = st.selectbox(
        "Multiple Lines", ["No", "Yes", "No phone service"]
    )
    online_security = st.selectbox(
        "Online Security", ["No", "Yes", "No internet service"]
    )
    online_backup = st.selectbox(
        "Online Backup", ["No", "Yes", "No internet service"]
    )
    device_protection = st.selectbox(
        "Device Protection", ["No", "Yes", "No internet service"]
    )

with col2:
    contract = st.selectbox(
        "Contract", ["Month-to-month", "One year", "Two year"]
    )
    internet_service = st.selectbox(
        "Internet Service", ["DSL", "Fiber optic", "No"]
    )
    payment_method = st.selectbox(
        "Payment Method",
        [
            "Electronic check",
            "Mailed check",
            "Bank transfer (automatic)",
            "Credit card (automatic)"
        ]
    )
    paperless_billing = st.selectbox(
        "Paperless Billing", ["Yes", "No"]
    )
    total_charges = st.number_input(
        "Total Charges", min_value=0.0, value=840.0
    )
    tech_support = st.selectbox(
        "Tech Support", ["No", "Yes", "No internet service"]
    )
    streaming_tv = st.selectbox(
        "Streaming TV", ["No", "Yes", "No internet service"]
    )
    streaming_movies = st.selectbox(
        "Streaming Movies", ["No", "Yes", "No internet service"]
    )



# Two Column Dashboard Layout

chart_col1, chart_col2 = st.columns(2)

# First Chart - Churn Distribution
with chart_col1:
    st.subheader("Customer Churn Distribution")

    churn_counts = df["Churn"].value_counts()

    st.plotly_chart(
        {
            "data": [
                {
                    "labels": churn_counts.index.tolist(),
                    "values": churn_counts.values.tolist(),
                    "type": "pie",
                    "hole": 0.4
                }
            ],
            "layout": {
                "title": "Churn vs Retained Customers"
            }
        },
        use_container_width=True
    )

# Second Chart - Churn by Contract
with chart_col2:
    st.subheader("Churn Rate by Contract")

    contract_churn = df.groupby("Contract")["Churn"].apply(
        lambda x: (x == "Yes").mean() * 100
    )

    st.bar_chart(contract_churn)




# Tenure and Monthly Charges - Two Column Layout

chart_col3, chart_col4 = st.columns(2)

# Tenure Analysis
with chart_col3:
    st.subheader("Average Tenure by Churn Status")

    tenure_analysis = df.groupby("Churn")["tenure"].mean()

    st.bar_chart(tenure_analysis)

# Monthly Charges Analysis
with chart_col4:
    st.subheader("Average Monthly Charges by Churn Status")

    monthly_analysis = df.groupby("Churn")["MonthlyCharges"].mean()

    st.bar_chart(monthly_analysis)



# Payment Method and Gender - Two Column Layout

chart_col5, chart_col6 = st.columns(2)

# Payment Method Analysis
with chart_col5:
    st.subheader("Churn by Payment Method")

    payment_churn = df.groupby("PaymentMethod")["Churn"].apply(
        lambda x: (x == "Yes").mean() * 100
    )

    st.bar_chart(payment_churn)

# Gender Analysis
with chart_col6:
    st.subheader("Churn Rate by Gender")

    gender_churn = df.groupby("gender")["Churn"].apply(
        lambda x: (x == "Yes").mean() * 100
    )

    st.bar_chart(gender_churn)




# Internet Service and Contract - Two Column Layout

chart_col7, chart_col8 = st.columns(2)

# Internet Service Analysis
with chart_col7:
    st.subheader("Churn Rate by Internet Service")

    internet_churn = df.groupby("InternetService")["Churn"].apply(
        lambda x: (x == "Yes").mean() * 100
    )

    st.bar_chart(internet_churn)

# Contract Distribution
with chart_col8:
    st.subheader("Customer Distribution by Contract")

    contract_counts = df["Contract"].value_counts()

    st.bar_chart(contract_counts)


# Create Prediction Input DataFrame

st.divider()
st.header("Churn Prediction")

# Get exact feature column names used during training
feature_columns = (
    pd.read_csv("data/customer_churn_cleaned.csv")
    .drop(columns=["Churn"])
    .columns
)

input_df = pd.DataFrame(
    0,
    index=[0],
    columns=feature_columns
)

# Binary Encoding
input_df.loc[0, "gender"] = 0 if gender == "Female" else 1
input_df.loc[0, "SeniorCitizen"] = senior_citizen
input_df.loc[0, "Partner"] = 1 if partner == "Yes" else 0
input_df.loc[0, "Dependents"] = 1 if dependents == "Yes" else 0
input_df.loc[0, "PhoneService"] = 1 if phone_service == "Yes" else 0
input_df.loc[0, "PaperlessBilling"] = 1 if paperless_billing == "Yes" else 0

# Numerical Features
input_df.loc[0, "tenure"] = tenure
input_df.loc[0, "MonthlyCharges"] = monthly_charges
input_df.loc[0, "TotalCharges"] = total_charges

# Categorical Encoding
categorical_values = {
    "MultipleLines": multiple_lines,
    "InternetService": internet_service,
    "OnlineSecurity": online_security,
    "OnlineBackup": online_backup,
    "DeviceProtection": device_protection,
    "TechSupport": tech_support,
    "StreamingTV": streaming_tv,
    "StreamingMovies": streaming_movies,
    "Contract": contract,
    "PaymentMethod": payment_method
}

for column, value in categorical_values.items():
    feature_name = f"{column}_{value}"
    input_df.loc[0, feature_name] = 1




# Prediction Button
if st.button("Predict Customer Churn", type="primary"):

    prediction = model.predict(input_df)[0]

    churn_probability = model.predict_proba(input_df)[0][
        list(model.classes_).index(1)
    ]

    # Stylish Prediction Result
    st.subheader("Prediction Result")

    if prediction == 1:
        status = "⚠️ Likely to Churn"
        result_color = "#FEE2E2"
        text_color = "#B91C1C"
    else:
        status = "✅ Likely to Stay"
        result_color = "#DCFCE7"
        text_color = "#15803D"

    probability_percent = churn_probability * 100

    # Save Prediction History
    history_record = {
        "Prediction": status,
        "Churn Probability": f"{probability_percent:.2f}%",
        "Tenure": tenure,
        "Monthly Charges": monthly_charges,
        "Contract": contract
    }

    st.session_state.prediction_history.append(history_record)

    # Prediction Result Cards
    col1, col2 = st.columns(2)

    with col1:
        st.markdown(f"""
        <div style="
            background-color:{result_color};
            padding:25px;
            border-radius:15px;
            text-align:center;
            border:1px solid {text_color};
        ">
            <h3 style="color:{text_color};">Prediction Status</h3>
            <h2 style="color:{text_color};">{status}</h2>
        </div>
        """, unsafe_allow_html=True)

    with col2:
        st.markdown(f"""
        <div style="
            background-color:#E0F2FE;
            padding:25px;
            border-radius:15px;
            text-align:center;
        ">
            <h3 style="color:#075985;">Churn Probability</h3>
            <h1 style="color:#0369A1;">
                {probability_percent:.2f}%
            </h1>
        </div>
        """, unsafe_allow_html=True)

    st.write("### Churn Probability Indicator")
    st.progress(float(churn_probability))

    st.caption(
        "This percentage is the model's estimated churn probability, "
        "not a guarantee of customer behavior."
    )


# Prediction History Display
st.divider()
st.header("📋 Prediction History")

if st.session_state.prediction_history:

    history_df = pd.DataFrame(
        st.session_state.prediction_history
    )

    st.dataframe(
        history_df,
        use_container_width=True,
        hide_index=True
    )

    csv = history_df.to_csv(index=False).encode("utf-8")

    st.download_button(
    label="📥 Download Prediction History (CSV)",
    data=csv,
    file_name="customer_churn_prediction_history.csv",
    mime="text/csv"
)
else:
    st.info("No prediction history available. Make your first prediction!")

