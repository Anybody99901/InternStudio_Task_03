# ============================================================
# FRAUD DETECTION (EDA + MACHINE LEARNING)
# ============================================================

# STEP 1: IMPORT LIBRARIES
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.ensemble import IsolationForest
from sklearn.metrics import classification_report

# ============================================================
# STEP 2: LOAD DATASET (SMALL SAMPLE FOR SPEED)
# ============================================================

df = pd.read_csv("creditcard.csv", nrows=20000)

print("Dataset Loaded:", df.shape)
print(df.head())

# ============================================================
# STEP 3: EDA
# ============================================================

# Fraud vs Normal distribution
plt.figure(figsize=(6,4))
sns.countplot(x='Class', data=df)
plt.title("Fraud vs Normal Transactions")
plt.xlabel("0 = Normal, 1 = Fraud")
plt.savefig("fraud_distribution.png")
plt.show()

# Transaction Amount Distribution
plt.figure(figsize=(8,5))
sns.histplot(df['Amount'], bins=50, kde=True)
plt.title("Transaction Amount Distribution")
plt.savefig("amount_distribution.png")
plt.show()

# ============================================================
# STEP 4: MODEL BUILDING
# ============================================================

X = df.drop("Class", axis=1)
y = df["Class"]

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train model
model = IsolationForest(contamination=0.01, random_state=42)
model.fit(X_train)

# Predict
y_pred = model.predict(X_test)

# Convert (-1 → fraud, 1 → normal)
y_pred = [1 if x == -1 else 0 for x in y_pred]

# ============================================================
# STEP 5: EVALUATION
# ============================================================

print("\nClassification Report:\n")
print(classification_report(y_test, y_pred))