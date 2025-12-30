
import pandas as pd
import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report

# 1. Load Dataset
data = load_breast_cancer()
X = pd.DataFrame(data.data, columns=data.feature_names)
y = pd.Series(data.target)

print(f"Dataset: Breast Cancer Wisconsin (Diagnostic)")
print(f"Features: {X.shape[1]}")
print(f"Samples: {X.shape[0]}")
print("-" * 30)

# 2. Split Data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 3. Initialize Models
# Note: Using Logistic Regression because the requested metrics (Accuracy, Precision, Recall) 
# are for classification, whereas Linear Regression is for regression tasks.
log_reg = LogisticRegression(max_iter=10000, random_state=42)
rf_clf = RandomForestClassifier(n_estimators=100, random_state=42)

# 4. Train and Evaluate
models = {'Logistic Regression': log_reg, 'Random Forest': rf_clf}
results = []

for name, model in models.items():
    print(f"Training {name}...")
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    
    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred)
    rec = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    
    results.append({
        'Model': name,
        'Accuracy': acc,
        'Precision': prec,
        'Recall': rec,
        'F1-Score': f1
    })
    
    print(f"\n--- {name} Performance ---")
    print(f"Accuracy:  {acc:.4f}")
    print(f"Precision: {prec:.4f}")
    print(f"Recall:    {rec:.4f}")
    print(f"F1-Score:  {f1:.4f}")

# 5. Summary Comparison
results_df = pd.DataFrame(results)
print("\n" + "="*40)
print("FINAL COMPARISON")
print("="*40)
print(results_df.to_string(index=False))
