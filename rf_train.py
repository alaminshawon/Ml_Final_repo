import pandas as pd
import numpy as np
import pickle
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

df = pd.read_csv("Social_Network_Ads.csv")

print("First 5 rows:")
print(df.head())
print("\nDataset Shape:", df.shape)


df.drop(columns=["User ID"], inplace=True)

print("\nMissing Values:\n", df.isnull().sum())

df["Gender"] = df["Gender"].map({"Male": 0, "Female": 1})

X = df.drop("Purchased", axis=1)
y = df["Purchased"]

numeric_features = ["Age", "EstimatedSalary"]
categorical_features = ["Gender"]

preprocessor = ColumnTransformer(
    transformers=[
        ("num", StandardScaler(), numeric_features),
        ("cat", "passthrough", categorical_features)
    ]
)

pipeline = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("model", SVC(kernel="rbf", probability=True))
])

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42
)

pipeline.fit(X_train, y_train)


cv_scores = cross_val_score(
    pipeline, X_train, y_train, cv=5, scoring="accuracy"
)

print("\nCross-Validation Scores:", cv_scores)
print("Mean CV Accuracy:", cv_scores.mean())
print("CV Standard Deviation:", cv_scores.std())

param_grid = {
    "model__C": [0.1, 1, 10, 100],
    "model__gamma": [0.01, 0.1, 1],
    "model__kernel": ["rbf"]
}

grid_search = GridSearchCV(
    pipeline,
    param_grid,
    cv=5,
    scoring="accuracy",
    n_jobs=-1
)

grid_search.fit(X_train, y_train)

print("\nBest Parameters Found:")
print(grid_search.best_params_)

print("Best Cross-Validation Accuracy:")
print(grid_search.best_score_)

best_model = grid_search.best_estimator_

y_pred = best_model.predict(X_test)

print("\nTEST SET PERFORMANCE")
print("Accuracy:", accuracy_score(y_test, y_pred))
print("\nConfusion Matrix:\n", confusion_matrix(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred))


with open("social_ads_best_model.pkl", "wb") as f:
    pickle.dump(best_model, f)

print("Final trained model saved as social_ads_best_model.pkl")
