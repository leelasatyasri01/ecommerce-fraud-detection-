import streamlit as st
import pandas as pd
import joblib

# -------------------------------
# Page Configuration
# -------------------------------
st.set_page_config(
    page_title="E-Commerce Fraud Detection",
    page_icon="🛒",
    layout="wide"
)

# -------------------------------
# Load Model
# -------------------------------
model = joblib.load("model.pkl")

# -------------------------------
# Title
# -------------------------------
st.title("🛒 E-Commerce Fraud Detection System")

st.markdown("""
This application predicts whether an **E-Commerce Transaction**
is **Legitimate** or **Fraudulent** using Machine Learning.
""")

st.sidebar.title("Project Information")

st.sidebar.info("""
### Developed Using

- Python
- Streamlit
- Scikit-Learn
- Random Forest

Mini Project
""")

st.header("Enter Transaction Details")

col1, col2 = st.columns(2)

with col1:

    customer_age = st.number_input(
        "Customer Age",
        min_value=18,
        max_value=70,
        value=25
    )

    customer_tenure = st.number_input(
        "Customer Tenure (Years)",
        min_value=1,
        max_value=20,
        value=3
    )

    order_value = st.number_input(
        "Order Value",
        min_value=100,
        max_value=50000,
        value=1000
    )

    items = st.number_input(
        "Number of Items",
        min_value=1,
        max_value=10,
        value=2
    )

    payment_method = st.selectbox(
        "Payment Method",
        [
            "Credit Card",
            "Debit Card",
            "UPI",
            "Cash On Delivery"
        ]
    )

with col2:

    shipping_distance = st.number_input(
        "Shipping Distance",
        min_value=1,
        max_value=3000,
        value=50
    )

    previous_orders = st.number_input(
        "Previous Orders",
        min_value=0,
        max_value=100,
        value=5
    )

    failed_payments = st.number_input(
        "Failed Payment Attempts",
        min_value=0,
        max_value=5,
        value=0
    )

    account_age = st.number_input(
        "Account Age (Months)",
        min_value=1,
        max_value=120,
        value=12
    )

    discount_used = st.selectbox(
        "Discount Used",
        [
            "No",
            "Yes"
        ]
    )

express_shipping = st.selectbox(
    "Express Shipping",
    [
        "No",
        "Yes"
    ]
)

device_type = st.selectbox(
    "Device Type",
    [
        "Mobile",
        "Desktop",
        "Tablet"
    ]
)

# --------------------------------
# Convert Inputs
# --------------------------------

payment = {
    "Credit Card":0,
    "Debit Card":1,
    "UPI":2,
    "Cash On Delivery":3
}

discount = {
    "No":0,
    "Yes":1
}

express = {
    "No":0,
    "Yes":1
}

device = {
    "Mobile":0,
    "Desktop":1,
    "Tablet":2
}
# --------------------------------
# Prediction
# --------------------------------

if st.button("🔍 Predict Fraud"):

    input_data = pd.DataFrame({
        "Customer_Age": [customer_age],
        "Customer_Tenure": [customer_tenure],
        "Order_Value": [order_value],
        "Items": [items],
        "Payment_Method": [payment[payment_method]],
        "Shipping_Distance": [shipping_distance],
        "Previous_Orders": [previous_orders],
        "Failed_Payments": [failed_payments],
        "Account_Age": [account_age],
        "Discount_Used": [discount[discount_used]],
        "Express_Shipping": [express[express_shipping]],
        "Device_Type": [device[device_type]]
    })

    prediction = model.predict(input_data)[0]
    probability = model.predict_proba(input_data)[0]

    st.subheader("Prediction Result")

    if prediction == 1:
        st.error("🚨 Fraudulent Transaction Detected!")
        st.write(f"**Fraud Probability:** {probability[1]*100:.2f}%")
    else:
        st.success("✅ Legitimate Transaction")
        st.write(f"**Legitimate Probability:** {probability[0]*100:.2f}%")

    st.subheader("Transaction Details")
    st.dataframe(input_data)

# --------------------------------
# Footer
# --------------------------------

st.markdown("---")

st.markdown(
    """
    ### 📌 Project Summary

    This E-Commerce Fraud Detection System uses a **Random Forest Classifier**
    to identify fraudulent online transactions based on customer and order details.

    **Technology Stack**
    - Python
    - Streamlit
    - Pandas
    - Scikit-learn
    """
)
