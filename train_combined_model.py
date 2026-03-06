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

print("\nFraud Distribution:")
print(transactions["fraud"].value_counts())


features = [
    "transactionAmount",
    "availableCash",
    "mcc",
    "posEntryMode",
    "merchantCountry",
    "merchantZip"
]

X = transactions[features]
y = transactions["fraud"]

# Convert categorical variables to numeric
X = pd.get_dummies(X)

print("\nTotal Features after encoding:", len(X.columns))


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

print("\nModel training complete")



from sklearn.metrics import classification_report

pred = model.predict(X_test)

print("\nClassification Report:")
print(classification_report(y_test, pred))



probabilities = model.predict_proba(X_test)

fraud_prob = probabilities[:, 1]

print("\nSample Fraud Probabilities:")
print(fraud_prob[:10])


pickle.dump(model, open("fraud_model.pkl", "wb"))

# Save feature columns for prediction later
pickle.dump(X.columns, open("model_features.pkl", "wb"))

print("\nModel saved successfully")