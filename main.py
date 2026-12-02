# ==========================================
# AIRBNB PRICE PREDICTION - MACHINE LEARNING
# ==========================================

import os
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer

from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor

from sklearn.metrics import (
    r2_score,
    mean_absolute_error,
    mean_squared_error
)


# ==========================================
# 1. LOAD DATASET
# ==========================================

print("\nLoading Airbnb Dataset...")

df = pd.read_csv("AB_NYC_2019.csv")

print("Dataset Loaded Successfully!")
print("Dataset Shape:", df.shape)


# ==========================================
# 2. DATA CLEANING
# ==========================================

print("\nCleaning Dataset...")

# Remove duplicate rows
df.drop_duplicates(inplace=True)

# Remove unnecessary columns
columns_to_drop = [
    "id",
    "host_id",
    "name",
    "host_name",
    "last_review"
]

df.drop(
    columns=columns_to_drop,
    errors="ignore",
    inplace=True
)

# Remove invalid prices
df = df[df["price"] > 0]

# Reset index
df.reset_index(drop=True, inplace=True)

print("Data Cleaning Completed!")
print("Cleaned Dataset Shape:", df.shape)


# ==========================================
# 3. FEATURES AND TARGET
# ==========================================

X = df.drop("price", axis=1)

y = df["price"]

print("\nFeatures and Target Separated!")

print("Features Shape:", X.shape)
print("Target Shape:", y.shape)


# ==========================================
# 4. IDENTIFY COLUMN TYPES
# ==========================================

numeric_features = X.select_dtypes(
    include=["int64", "float64"]
).columns.tolist()

categorical_features = X.select_dtypes(
    include=["object", "category"]
).columns.tolist()

print("\nNumerical Features:", numeric_features)

print("\nCategorical Features:", categorical_features)


# ==========================================
# 5. PREPROCESSING
# ==========================================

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
        ("num", numeric_transformer, numeric_features),
        ("cat", categorical_transformer, categorical_features)
    ]
)


# ==========================================
# 6. TRAIN TEST SPLIT
# ==========================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)

print("\nTrain Test Split Completed!")

print("Training Data:", X_train.shape)

print("Testing Data:", X_test.shape)


# ==========================================
# 7. MODEL TRAINING
# ==========================================

models = {

    "Linear Regression": LinearRegression(),

    "Decision Tree": DecisionTreeRegressor(
        max_depth=15,
        random_state=42
    ),

    "Random Forest": RandomForestRegressor(
        n_estimators=100,
        max_depth=20,
        random_state=42,
        n_jobs=-1
    )

}


# ==========================================
# 8. MODEL EVALUATION
# ==========================================

results = {}

trained_models = {}

print("\nTraining Machine Learning Models...")

for model_name, model in models.items():

    print(f"\nTraining {model_name}...")

    pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("model", model)
        ]
    )

    # Train model
    pipeline.fit(X_train, y_train)

    # Predictions
    y_pred = pipeline.predict(X_test)

    # Evaluation metrics
    r2 = r2_score(y_test, y_pred)

    mae = mean_absolute_error(y_test, y_pred)

    rmse = np.sqrt(
        mean_squared_error(y_test, y_pred)
    )

    results[model_name] = {
        "R2 Score": r2,
        "MAE": mae,
        "RMSE": rmse
    }

    trained_models[model_name] = pipeline

    print("R2 Score:", round(r2, 4))
    print("MAE:", round(mae, 2))
    print("RMSE:", round(rmse, 2))


# ==========================================
# 9. MODEL COMPARISON
# ==========================================

results_df = pd.DataFrame(results).T

print("\n========== MODEL PERFORMANCE ==========")

print(results_df)


# ==========================================
# 10. SELECT BEST MODEL
# ==========================================

best_model_name = results_df["R2 Score"].idxmax()

best_model = trained_models[best_model_name]

best_r2 = results_df.loc[
    best_model_name, "R2 Score"
]

print("\n===================================")

print("BEST MODEL:", best_model_name)

print("BEST R2 SCORE:", round(best_r2, 4))

print("===================================")


# ==========================================
# 11. SAVE BEST MODEL AS PKL
# ==========================================

model_bundle = {

    "model": best_model,

    "features": X.columns.tolist(),

    "model_name": best_model_name

}

joblib.dump(
    model_bundle,
    "best_model.pkl"
)

print("\nBest Model Saved Successfully!")

print("File Created: best_model.pkl")


# ==========================================
# 12. SAVE MODEL COMPARISON GRAPH
# ==========================================

plt.figure(figsize=(9, 5))

plt.bar(
    results_df.index,
    results_df["R2 Score"]
)

plt.title("Airbnb Model Performance Comparison")

plt.xlabel("Machine Learning Models")

plt.ylabel("R2 Score")

plt.xticks(rotation=15)

plt.tight_layout()

plt.savefig("model_comparison.png")

plt.show()


# ==========================================
# 13. GENERATE REQUIREMENTS.TXT
# ==========================================

requirements = """
streamlit
pandas
numpy
scikit-learn
joblib
matplotlib
seaborn
"""

with open("requirements.txt", "w") as file:

    file.write(requirements.strip() + "\n")

print("\nRequirements File Created Successfully!")


# ==========================================
# 14. FINAL STATUS
# ==========================================

print("\n===================================")

print("AIRBNB PRICE PREDICTION PROJECT")

print("EXECUTION COMPLETED SUCCESSFULLY!")

print("Generated Files:")

print("1. best_model.pkl")

print("2. requirements.txt")

print("3. model_comparison.png")

print("===================================")