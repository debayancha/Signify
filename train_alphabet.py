
import pandas as pd
import pickle

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report

# Load extracted alphabet landmarks
df = pd.read_csv("landmarks_alphabet.csv")

feature_columns = [col for col in df.columns if col.startswith("f")]

X_train = df[df["split"] == "train"][feature_columns]
y_train = df[df["split"] == "train"]["label"]

X_val = df[df["split"] == "validation"][feature_columns]
y_val = df[df["split"] == "validation"]["label"]

X_test = df[df["split"] == "test"][feature_columns]
y_test = df[df["split"] == "test"]["label"]

print("Training samples:", len(X_train))
print("Validation samples:", len(X_val))
print("Testing samples:", len(X_test))

# Train model
model = RandomForestClassifier(
    n_estimators=300,
    max_depth=15,
    min_samples_leaf=2,
    class_weight="balanced",
    random_state=42,
    n_jobs=-1
)

print("\nTraining alphabet model...")
model.fit(X_train, y_train)

# Validation evaluation
val_predictions = model.predict(X_val)
print("\nValidation accuracy:",
      round(accuracy_score(y_val, val_predictions) * 100, 2), "%")

# Final test evaluation
test_predictions = model.predict(X_test)
print("\nTest accuracy:",
      round(accuracy_score(y_test, test_predictions) * 100, 2), "%")

print("\nClassification Report:")
print(classification_report(y_test, test_predictions))

# Save model
with open("model_alphabet.pkl", "wb") as file:
    pickle.dump(model, file)

print("\nAlphabet model saved successfully!")
print("File: model_alphabet.pkl")
