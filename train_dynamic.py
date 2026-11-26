
import pandas as pd
import pickle
import numpy as np

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.preprocessing import LabelEncoder

# Load dynamic landmarks
df = pd.read_csv("landmarks_dynamic.csv")

print("Dataset shape:", df.shape)
print("\nClass distribution:")
print(df["label"].value_counts())

# Separate features and labels
feature_columns = [
    col for col in df.columns
    if col.startswith("f")
]

X = df[feature_columns].fillna(0)
y = df["label"]

# Encode labels
encoder = LabelEncoder()
y_encoded = encoder.fit_transform(y)

# Check dataset size
if len(df) < 10:
    raise ValueError("Not enough videos for training.")

# Create Random Forest
model = RandomForestClassifier(
    n_estimators=300,
    max_depth=10,
    min_samples_leaf=2,
    class_weight="balanced",
    random_state=42,
    n_jobs=-1
)

# Stratified cross-validation
cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

scores = cross_val_score(
    model,
    X,
    y_encoded,
    cv=cv,
    scoring="accuracy"
)

print("\nCROSS-VALIDATION RESULTS")
print("Fold accuracies:", scores)
print("Mean accuracy:", scores.mean())
print("Standard deviation:", scores.std())

# Train final model on all available videos
model.fit(X, y_encoded)

# Save model and encoder together
with open("model_dynamic.pkl", "wb") as file:
    pickle.dump(
        {
            "model": model,
            "encoder": encoder,
            "feature_columns": feature_columns
        },
        file
    )

print("\nDynamic model saved successfully!")
print("File: model_dynamic.pkl")
