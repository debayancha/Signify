import pandas as pd
import pickle

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report


# --------------------------------
# Load dataset
# --------------------------------

data = pd.read_csv("landmarks.csv")

print("Dataset loaded.")
print("Total samples:", len(data))

# --------------------------------
# Separate features and labels
# --------------------------------

X = data.drop("label", axis=1)
y = data["label"]

print("\nClasses:")
print(y.unique())

# --------------------------------
# Split dataset
# --------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("\nTraining samples:", len(X_train))
print("Testing samples:", len(X_test))

# --------------------------------
# Create Random Forest model
# --------------------------------

model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

# --------------------------------
# Train
# --------------------------------

print("\nTraining model...")

model.fit(X_train, y_train)

print("Training completed.")

# --------------------------------
# Test
# --------------------------------

y_pred = model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)

print("\nAccuracy:", accuracy * 100, "%")

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# --------------------------------
# Save model
# --------------------------------

with open("model.pkl", "wb") as file:
    pickle.dump(model, file)

print("\nModel saved as model.pkl")