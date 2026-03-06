import pandas as pd
import pickle

# Load model
model = pickle.load(open("fraud_model.pkl", "rb"))
model_features = pickle.load(open("model_features.pkl", "rb"))

data = pd.read_csv("transactions.csv")

# Convert time
data["transactionTime"] = pd.to_datetime(data["transactionTime"])
data["hour"] = data["transactionTime"].dt.hour

# Late night
data["late_night"] = data["hour"].apply(
    lambda x: 1 if 0 <= x <= 5 else 0
)

# Large transaction
data["large_transaction"] = data["transactionAmount"].apply(
    lambda x: 1 if x > 7000 else 0
)

# New merchant
data["new_merchant"] = (
    data.groupby("accountNumber")["merchantId"]
    .transform(lambda x: x != x.shift())
).astype(int)

# Features
features = [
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

X = data[features]

X = pd.get_dummies(X)

# Align columns
X = X.reindex(columns=model_features, fill_value=0)

# Predictions
pred = model.predict(X)

prob = model.predict_proba(X)[:, 1]

data["fraud_prediction"] = pred
data["fraud_probability"] = prob

# Risk score
data["risk_score"] = prob * 100

print(data.head())

data.to_csv("fraud_predictions.csv", index=False)