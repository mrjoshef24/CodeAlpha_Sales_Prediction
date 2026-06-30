import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score

# Load Dataset
df = pd.read_csv("Advertising.csv")

print("First 5 Rows:")
print(df.head())

# Features and Target
X = df[["TV", "Radio", "Newspaper"]]
y = df["Sales"]

# Train Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train Model
model = LinearRegression()
model.fit(X_train, y_train)

# Prediction
y_pred = model.predict(X_test)

# R2 Score
score = r2_score(y_test, y_pred)

print("\nR2 Score:", score)

# Example Prediction
sample = pd.DataFrame(
    [[100, 25, 25]],
    columns=["TV", "Radio", "Newspaper"]
)

prediction = model.predict(sample)

print("\nPredicted Sales:", prediction[0])

# Actual vs Predicted Graph
plt.figure(figsize=(8, 5))

plt.scatter(y_test, y_pred)

plt.xlabel("Actual Sales")
plt.ylabel("Predicted Sales")
plt.title("Actual vs Predicted Sales")

plt.savefig("actual_vs_predicted.png")

plt.show()