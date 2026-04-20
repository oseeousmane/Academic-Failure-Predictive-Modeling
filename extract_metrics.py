import pandas as pd
import numpy as np
import joblib
from sklearn.metrics import recall_score, f1_score, roc_auc_score, average_precision_score
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

# 1. Chargement des données
X_train = pd.read_csv('01_data/X_train_final.csv')
y_train = pd.read_csv('01_data/y_train_final.csv').values.ravel()
X_test = pd.read_csv('01_data/X_test_final.csv')
y_test = pd.read_csv('01_data/y_test_final.csv').values.ravel()

# 2. Définition des modèles (comme dans le notebook)
dummy = DummyClassifier(strategy='stratified', random_state=42)
log_reg = LogisticRegression(max_iter=1000, random_state=42)
rf = RandomForestClassifier(n_estimators=100, max_depth=10, random_state=42)

# Entraînement des baselines
dummy.fit(X_train, y_train)
log_reg.fit(X_train, y_train)
rf.fit(X_train, y_train)

# Chargement du champion
xgb_opti = joblib.load('03_models/student_failure_model_champion.pkl')

models = [
    ("Dummy (Baseline Naïve)", dummy),
    ("Régression Logistique", log_reg),
    ("Random Forest", rf),
    ("XGBoost (Champion Optimisé)", xgb_opti)
]

print("### 📊 Comparatif des Modèles (Phase de Modélisation)\n")
print("| Modèle | Recall (Rappel) | F1-Score | ROC-AUC | Precision-Recall AUC (PR-AUC) |")
print("|--------|-----------------|----------|---------|-------------------------------|")

for name, model in models:
    y_pred = model.predict(X_test)
    y_probs = model.predict_proba(X_test)[:, 1] if hasattr(model, 'predict_proba') else model.predict(X_test)
    
    recall = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    roc_auc = roc_auc_score(y_test, y_probs)
    pr_auc = average_precision_score(y_test, y_probs)
    
    print(f"| **{name}** | {recall*100:.1f} % | {f1:.3f} | {roc_auc:.3f} | {pr_auc:.3f} |")

print("\n**Rappel (Recall)** : Capacité à détecter les étudiants en échec (métrique la plus importante ici).")
print("**ROC-AUC / PR-AUC** : Plus c'est proche de 1.0, plus le modèle sépare bien les deux groupes.")
