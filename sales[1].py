# Sales Forecasting Project

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split

# Load Dataset
df = pd.read_csv("superstore.csv")

# Convert Order Date to datetime
df["Order Date"] = pd.to_datetime(df["Order Date"])

# Group by Date and sum sales
sales = df.groupby("Order Date")["Sales"].sum().reset_index()

# Create time feature
sales["Days"] = (sales["Order Date"] - sales["Order Date"].min()).dt.days

X = sales[["Days"]]
y = sales["Sales"]

# Train-Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, shuffle=False
)

# Train Model
model = LinearRegression()
model.fit(X_train, y_train)

# Predict next 30 days
future_days = np.array(
    range(sales["Days"].max() + 1, sales["Days"].max() + 31)
).reshape(-1, 1)

future_sales = model.predict(future_days)

print("Forecasted Sales for Next 30 Days:")
print(future_sales)

# Plot sales trend
plt.figure()
plt.plot(sales["Order Date"], sales["Sales"])
plt.title("Sales Trend Over Time")
plt.xlabel("Date")
plt.ylabel("Sales")
plt.show()
