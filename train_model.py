import pandas as pd
import pickle


transactions = pd.read_csv("transactions.csv")
fraud_events = pd.read_csv("fraud_events.csv")

print("Transactions:", transactions.shape)
print("Fraud events:", fraud_events.shape)



transactions["fraud"] = 0

transactions.loc[
    transactions["eventId"].isin(fraud_events["eventId"]),
    "fraud"
] = 1


# Convert transaction time
transactions["transactionTime"] = pd.to_datetime(transactions["transactionTime"])

transactions["hour"] = transactions["transactionTime"].dt.hour

# Late night feature
transactions["late_night"] = transactions["hour"].apply(
    lambda x: 1 if 0 <= x <= 5 else 0
)

# Large transaction
transactions["large_transaction"] = transactions["transactionAmount"].apply(
    lambda x: 1 if x > 7000 else 0
)

# New merchant detection
transactions["new_merchant"] = (
    transactions.groupby("accountNumber")["merchantId"]
    .transform(lambda x: x != x.shift())
).astype(int)


transactions["rule_fraud"] = transactions.apply(
    lambda x: 1
    if x["late_night"] == 1
    and x["new_merchant"] == 1
    and x["large_transaction"] == 1
    else 0,
    axis=1
)

# Combine with real fraud labels
transactions["fraud"] = transactions["fraud"] | transactions["rule_fraud"]

print(transactions["fraud"].value_counts())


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

X = transactions[features]
y = transactions["fraud"]

# Encode categorical columns
X = pd.get_dummies(X)


from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)


from sklearn.ensemble import RandomForestClassifier

model = RandomForestClassifier(
    n_estimators=200,
    class_weight="balanced",
    random_state=42,
    n_jobs=-1
)

model.fit(X_train, y_train)

print("Model training complete")



from sklearn.metrics import classification_report

pred = model.predict(X_test)

print(classification_report(y_test, pred))



pickle.dump(model, open("fraud_model.pkl", "wb"))
pickle.dump(X.columns, open("model_features.pkl", "wb"))

print("Model saved successfully")