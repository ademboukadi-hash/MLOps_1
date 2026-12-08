import shutil
from pathlib import Path

import mlflow.sklearn
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

# 1. Lire et préparer les données
df = pd.read_csv("churn_data.csv")
X = pd.get_dummies(df.drop(columns=["churn"]), columns=["abonnement"])
y = df["churn"]

# 2. Entraîner le modèle (random_state=42 pour la reproductibilité en CI)
modele = RandomForestClassifier(n_estimators=100, random_state=42)
modele.fit(X, y)

# 3. Sauvegarder le modèle dans le dossier « model »
dossier_modele = Path("model")
if dossier_modele.exists():
    shutil.rmtree(dossier_modele)

mlflow.sklearn.save_model(modele, str(dossier_modele), serialization_format="cloudpickle")
print("Modèle entraîné et écrit dans le dossier model/")