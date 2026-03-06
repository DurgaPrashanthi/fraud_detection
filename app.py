import streamlit as st
import pandas as pd
import pickle

st.set_page_config(page_title="AI Fraud Investigation System", layout="wide")

st.title("💳 AI Banking Fraud Detection & Investigation Dashboard")



model = pickle.load(open("fraud_model.pkl","rb"))
model_features = pickle.load(open("model_features.pkl","rb"))


transactions = pd.read_csv("transactions.csv")
fraud_events = pd.read_csv("fraud_events.csv")

transactions["known_fraud"] = transactions["eventId"].isin(
    fraud_events["eventId"]
).astype(int)


st.sidebar.title("Fraud Detection System")

menu = st.sidebar.selectbox(
    "Select Option",
    [
        "Fraud Investigation",
        "Fraud Analytics",
        "Manual Transaction Test"
    ]
)


st.sidebar.header("Upload Dataset (Optional)")

uploaded_file = st.sidebar.file_uploader("Upload Transaction CSV")

if uploaded_file:
    transactions = pd.read_csv(uploaded_file)
    st.sidebar.success("Dataset uploaded successfully")



if menu == "Fraud Investigation":

    st.header("🔎 Investigate Transaction")

    event_id = st.text_input("Enter Event ID")

    if event_id:

        tx = transactions[transactions["eventId"].astype(str) == event_id]

        if len(tx) == 0:

            st.error("Event ID not found")

        else:

            data = tx.copy()

            st.subheader("📄 Transaction Details")
            st.dataframe(data)

            account = data["accountNumber"].values[0]

            history = transactions[
                transactions["accountNumber"] == account
            ]

            st.subheader("👤 Customer Transaction History")
            st.dataframe(history)

            reasons = []

            # Late night detection
            if "transactionTime" in data.columns:

                data["transactionTime"] = pd.to_datetime(data["transactionTime"])
                hour = data["transactionTime"].dt.hour.values[0]

                if 0 <= hour <= 5:
                    data["late_night"] = 1
                    reasons.append("Late night transaction")
                else:
                    data["late_night"] = 0
            else:
                data["late_night"] = 0

            # Large transaction
            amount = data["transactionAmount"].values[0]

            if amount > 7000:
                data["large_transaction"] = 1
                reasons.append("Large transaction amount")
            else:
                data["large_transaction"] = 0

            # New merchant
            merchant = data["merchantId"].values[0]

            if merchant not in history["merchantId"].values:
                data["new_merchant"] = 1
                reasons.append("New merchant interaction")
            else:
                data["new_merchant"] = 0

            if data["known_fraud"].values[0] == 1:
                reasons.append("Previously reported fraud event")

            # Customer behavior anomaly detection
            avg_amount = history["transactionAmount"].mean()

            if amount > 3 * avg_amount:
                reasons.append("Transaction much higher than customer's average spending")

            # =========================
            # MODEL PREDICTION
            # =========================

            feature_cols = [
                "transactionAmount",
                "availableCash",
                "mcc",
                "posEntryMode",
                "merchantCountry",
                "merchantZip",
                "late_night",
                "new_merchant",
                "large_transaction"
            ]

            X = data[feature_cols]

            X = pd.get_dummies(X)

            X = X.reindex(columns=model_features, fill_value=0)

            pred = model.predict(X)

            prob = model.predict_proba(X)[:,1]

            risk_score = float(prob * 100)

            st.subheader("🚨 Fraud Risk Result")

            st.metric("Fraud Risk Score", f"{risk_score:.2f}%")

            # Risk level indicator
            if risk_score > 80:
                st.error("CRITICAL FRAUD RISK")
            elif risk_score > 60:
                st.warning("HIGH FRAUD RISK")
            elif risk_score > 30:
                st.info("MEDIUM FRAUD RISK")
            else:
                st.success("LOW FRAUD RISK")

            st.subheader("🔍 Fraud Explanation")

            if len(reasons) > 0:
                for r in reasons:
                    st.write("•", r)
            else:
                st.write("No major anomalies detected")



if menu == "Fraud Analytics":

    st.header("📊 Fraud Analytics Dashboard")

    total_tx = len(transactions)
    fraud_tx = transactions["known_fraud"].sum()
    fraud_rate = (fraud_tx / total_tx) * 100

    col1, col2, col3 = st.columns(3)

    col1.metric("Total Transactions", total_tx)
    col2.metric("Fraud Cases", fraud_tx)
    col3.metric("Fraud Rate", f"{fraud_rate:.2f}%")

    st.divider()

    # Fraud distribution
    st.subheader("Fraud vs Normal Transactions")

    fraud_dist = transactions["known_fraud"].value_counts()

    st.bar_chart(fraud_dist)

    # Time processing
    transactions["transactionTime"] = pd.to_datetime(
        transactions["transactionTime"], errors="coerce"
    )

    transactions["month"] = transactions["transactionTime"].dt.month
    transactions["week"] = transactions["transactionTime"].dt.isocalendar().week

    # Monthly fraud
    st.subheader("Monthly Fraud Analysis")

    monthly_fraud = transactions[
        transactions["known_fraud"] == 1
    ].groupby("month").size()

    st.bar_chart(monthly_fraud)

    # Weekly fraud
    st.subheader("Weekly Fraud Analysis")

    weekly_fraud = transactions[
        transactions["known_fraud"] == 1
    ].groupby("week").size()

    st.bar_chart(weekly_fraud)

    # Account fraud
    st.subheader("Account-wise Fraud Activity")

    account_fraud = transactions[
        transactions["known_fraud"] == 1
    ]["accountNumber"].value_counts().head(10)

    st.bar_chart(account_fraud)

    st.subheader("Top Fraud Accounts")

    st.dataframe(account_fraud)

    # Merchant fraud
    st.subheader("Top Fraud Merchants")

    merchant_fraud = transactions[
        transactions["known_fraud"] == 1
    ]["merchantId"].value_counts().head(10)

    st.bar_chart(merchant_fraud)

    # Fraud by country
    st.subheader("Fraud by Country")

    country_fraud = transactions[
        transactions["known_fraud"] == 1
    ]["merchantCountry"].value_counts()

    st.bar_chart(country_fraud)



if menu == "Manual Transaction Test":

    st.header("🧪 Manual Transaction Fraud Test")

    with st.form("manual_prediction"):

        transactionAmount = st.number_input("Transaction Amount", value=100.0)
        availableCash = st.number_input("Available Cash", value=5000.0)
        mcc = st.number_input("Merchant Category Code", value=5411)
        posEntryMode = st.number_input("POS Entry Mode", value=90)
        merchantCountry = st.text_input("Merchant Country", value="US")
        merchantZip = st.number_input("Merchant Zip", value=10001)

        late_night = st.selectbox("Late Night Transaction", [0,1])
        new_merchant = st.selectbox("New Merchant", [0,1])
        large_transaction = st.selectbox("Large Transaction", [0,1])

        submitted = st.form_submit_button("Predict Fraud")

    if submitted:

        manual_data = pd.DataFrame({

            "transactionAmount":[transactionAmount],
            "availableCash":[availableCash],
            "mcc":[mcc],
            "posEntryMode":[posEntryMode],
            "merchantCountry":[merchantCountry],
            "merchantZip":[merchantZip],
            "late_night":[late_night],
            "new_merchant":[new_merchant],
            "large_transaction":[large_transaction]

        })

        X_manual = pd.get_dummies(manual_data)

        X_manual = X_manual.reindex(columns=model_features, fill_value=0)

        prediction = model.predict(X_manual)

        probability = model.predict_proba(X_manual)[:,1]

        risk_score = float(probability * 100)

        st.metric("Fraud Risk Score", f"{risk_score:.2f}%")

        if prediction[0] == 1:
            st.error("⚠ Transaction predicted as FRAUD")
        else:
            st.success("Transaction appears NORMAL")

        st.subheader("Possible Risk Factors")

        reasons = []

        if late_night == 1:
            reasons.append("Late night transaction")

        if new_merchant == 1:
            reasons.append("New merchant interaction")

        if large_transaction == 1:
            reasons.append("Large transaction amount")

        if len(reasons) > 0:
            for r in reasons:
                st.write("•", r)
        else:
            st.write("No major fraud indicators detected")