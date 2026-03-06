import pandas as pd
import matplotlib.pyplot as plt

data = pd.read_csv("transactions.csv")

# Fraud events
fraud = pd.read_csv("fraud_events.csv")

data["fraud"] = data["eventId"].isin(fraud["eventId"]).astype(int)

# Fraud distribution
data["fraud"].value_counts().plot(kind="bar")

plt.title("Fraud vs Normal Transactions")

plt.show()

# Fraud by merchant
top_merchants = data[data["fraud"] == 1]["merchantId"].value_counts().head(10)

top_merchants.plot(kind="bar")

plt.title("Top Fraud Merchants")

plt.show()