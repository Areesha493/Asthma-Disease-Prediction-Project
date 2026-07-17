import pandas as pd
import numpy as np
import pickle
from sklearn.model_selection import train_test_split, GridSearchCV, cross_val_score
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, roc_auc_score

# Load dataset
df = pd.read_csv("asthma_disease_data.csv")

# Separate features and target
X = df.drop("Diagnosis", axis=1)
y = df["Diagnosis"]

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Hyperparameter tuning
params = {
    "n_estimators": [100, 200],
    "max_depth": [None, 10, 20],
    "min_samples_split": [2, 5]
}

grid = GridSearchCV(RandomForestClassifier(class_weight="balanced"),
                    param_grid=params,
                    cv=5,
                    scoring="recall")

grid.fit(X_train, y_train)

best_model = grid.best_estimator_

# Cross-validation
cv_scores = cross_val_score(best_model, X, y, cv=5)

# Predictions
y_pred = best_model.predict(X_test)
y_prob = best_model.predict_proba(X_test)[:,1]

print("Classification Report:\n")
print(classification_report(y_test, y_pred))
print("ROC AUC:", roc_auc_score(y_test, y_prob))
print("Cross Validation Accuracy:", cv_scores.mean())

# Save model
pickle.dump(best_model, open("asthma_model.pkl", "wb"))
pickle.dump(cv_scores.mean(), open("model_accuracy.pkl", "wb"))

print("Model Saved Successfully!")