import pandas as pd
import numpy as np
import os
import joblib

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    roc_auc_score
)

print("\n========== DELIVERY DELAY PREDICTION ==========\n")

# 1. Load cleaned dataset
df = pd.read_csv(
    "data/processed/delivery_operations_cleaned.csv"
)

# 2. Keep only valid completed deliveries
df = df[
    df["delivery_performance"].isin(["On Time", "Delayed"])
].copy()

# 3. Create target variable
# 1 = Delayed, 0 = On Time
df["delay_risk"] = (
    df["delivery_performance"] == "Delayed"
).astype(int)

# 4. Prepare date-based features
df["purchased_at"] = pd.to_datetime(
    df["purchased_at"], errors="coerce"
)

df["dispatched_date"] = pd.to_datetime(
    df["dispatched_date"], errors="coerce"
)

df["purchase_day"] = df["purchased_at"].dt.day_of_week
df["purchase_month"] = df["purchased_at"].dt.month

df["dispatch_days"] = (
    df["dispatched_date"] - df["purchased_at"]
).dt.total_seconds() / 86400

# 5. Select input features
features = [
    "carrier_name",
    "service_type",
    "county_seller",
    "main_category",
    "total_items",
    "total_order_value_kes",
    "delivery_fee_kes",
    "purchase_day",
    "purchase_month",
    "dispatch_days"
]

X = df[features]
y = df["delay_risk"]

# 6. Separate categorical and numerical features
categorical_features = [
    "carrier_name",
    "service_type",
    "county_seller",
    "main_category"
]

numerical_features = [
    "total_items",
    "total_order_value_kes",
    "delivery_fee_kes",
    "purchase_day",
    "purchase_month",
    "dispatch_days"
]

# 7. Prepare preprocessing
numeric_transformer = Pipeline(
    steps=[
        ("imputer", SimpleImputer(strategy="median"))
    ]
)

categorical_transformer = Pipeline(
    steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ]
)

preprocessor = ColumnTransformer(
    transformers=[
        ("num", numeric_transformer, numerical_features),
        ("cat", categorical_transformer, categorical_features)
    ]
)

# 8. Create Decision Tree model
model = DecisionTreeClassifier(
    max_depth=5,
    min_samples_leaf=20,
    class_weight="balanced",
    random_state=42
)

# 9. Create complete machine learning pipeline
pipeline = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        ("classifier", model)
    ]
)

# 10. Split dataset into training and testing data
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("Training Records:", len(X_train))
print("Testing Records:", len(X_test))

# 11. Train model
print("\nTraining Decision Tree model...")

pipeline.fit(X_train, y_train)

# 12. Make predictions
y_pred = pipeline.predict(X_test)
y_probability = pipeline.predict_proba(X_test)[:, 1]

# 13. Evaluate model
accuracy = accuracy_score(y_test, y_pred)
roc_auc = roc_auc_score(y_test, y_probability)

print("\n========== MODEL EVALUATION ==========")

print("\nAccuracy:", round(accuracy * 100, 2), "%")
print("ROC-AUC:", round(roc_auc, 4))

print("\nClassification Report:")
print(
    classification_report(
        y_test,
        y_pred,
        target_names=["On Time", "Delayed"],
        zero_division=0
    )
)

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

# 14. Save trained model
os.makedirs("models", exist_ok=True)

model_path = "models/delay_risk_model.pkl"

joblib.dump(pipeline, model_path)

# 15. Save feature importance
feature_names = (
    pipeline.named_steps["preprocessor"]
    .get_feature_names_out()
)

importance = (
    pipeline.named_steps["classifier"]
    .feature_importances_
)

importance_df = pd.DataFrame({
    "feature": feature_names,
    "importance": importance
})

importance_df = importance_df.sort_values(
    "importance",
    ascending=False
)

os.makedirs("data/processed", exist_ok=True)

importance_df.to_csv(
    "data/processed/feature_importance.csv",
    index=False
)

print("\nTop 10 Important Features:")
print(importance_df.head(10).to_string(index=False))

print("\nModel saved to:", model_path)
print("Feature importance saved successfully.")

print("\n========== PREDICTION COMPLETED ==========\n")
