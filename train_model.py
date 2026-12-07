import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
import joblib
import os

# Load cleaned dataset
df = pd.read_csv("data/customer_churn_cleaned.csv")

# Features (X)
X = df.drop("Churn", axis=1)

# Target (y)
y = df["Churn"]

print("Features Shape:", X.shape)
print("Target Shape:", y.shape)

print("\nTarget Distribution:")
print(y.value_counts())

from sklearn.model_selection import train_test_split

# Split dataset into training and testing
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("\nTraining Data Shape:", X_train.shape)
print("Testing Data Shape:", X_test.shape)

print("\nTraining Target Distribution:")
print(y_train.value_counts())

print("\nTesting Target Distribution:")
print(y_test.value_counts())

# Create Logistic Regression Model
model = LogisticRegression(max_iter=1000)

# Train Model
model.fit(X_train, y_train)

# Make Predictions
y_pred = model.predict(X_test)

# Evaluate Model
accuracy = accuracy_score(y_test, y_pred)

print("\nLOGISTIC REGRESSION RESULTS")
print("Accuracy:", accuracy * 100, "%")

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# Confusion Matrix
cm = confusion_matrix(y_test, y_pred)

display = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=["No Churn", "Churn"]
)

display.plot(cmap="Blues")
plt.title("Logistic Regression - Confusion Matrix")
plt.savefig("visualizations/logistic_confusion_matrix.png")
plt.show()

print("\nConfusion Matrix:")
print(cm)

# Random Forest Model
rf_model = RandomForestClassifier(
    n_estimators=100,
    random_state=42,
    class_weight="balanced"
)

# Train Model
rf_model.fit(X_train, y_train)

# Predictions
rf_pred = rf_model.predict(X_test)

# Evaluation
rf_accuracy = accuracy_score(y_test, rf_pred)

print("\nRANDOM FOREST RESULTS")
print("Accuracy:", rf_accuracy * 100, "%")

print("\nClassification Report:")
print(classification_report(y_test, rf_pred))

# Decision Tree Model
dt_model = DecisionTreeClassifier(
    random_state=42,
    class_weight="balanced"
)

# Train Model
dt_model.fit(X_train, y_train)

# Predictions
dt_pred = dt_model.predict(X_test)

# Evaluation
dt_accuracy = accuracy_score(y_test, dt_pred)

print("\nDECISION TREE RESULTS")
print("Accuracy:", dt_accuracy * 100, "%")

print("\nClassification Report:")
print(classification_report(y_test, dt_pred))

# Model Comparison

models = [
    "Logistic Regression",
    "Random Forest",
    "Decision Tree"
]

accuracies = [
    accuracy_score(y_test, y_pred),
    accuracy_score(y_test, rf_pred),
    accuracy_score(y_test, dt_pred)
]

plt.figure(figsize=(8, 5))

plt.bar(models, accuracies)

plt.title("Model Accuracy Comparison")
plt.xlabel("Machine Learning Models")
plt.ylabel("Accuracy")

plt.ylim(0, 1)
plt.xticks(rotation=15)

plt.savefig("visualizations/model_comparison.png")
plt.show()

print("\nMODEL ACCURACY COMPARISON")

for model_name, score in zip(models, accuracies):
    print(model_name, ":", round(score * 100, 2), "%")

    # Save Best Model

os.makedirs("models", exist_ok=True)

joblib.dump(
    model,
    "models/best_churn_model.pkl"
)

print("\nBest Model Saved Successfully!")