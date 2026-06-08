# -*- coding: utf-8 -*-
"""
🛡️ MOTOR DE INTELIGÊNCIA ATIVA - PHISHGUARD GATEWAY
Referência de Engenharia: Fases 1, 2 e 3 (Modularizado para o VS Code / venv)
"""

import os
import joblib
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier
from sklearn.naive_bayes import GaussianNB 
from xgboost import XGBClassifier 
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

# Silencia alertas matemáticos do NumPy e avisos do Seaborn no terminal
warnings.filterwarnings("ignore", category=RuntimeWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

sns.set_theme(style="whitegrid")
plt.rcParams['figure.figsize'] = [10, 6]

PASTA_ART = "artefatos"
PASTA_DAD = "dados"
os.makedirs(PASTA_ART, exist_ok=True)
os.makedirs(PASTA_DAD, exist_ok=True)

print("🚀 Iniciando a esteira automatizada de Machine Learning do PhishGuard...")

caminho_dataset = os.path.join(PASTA_DAD, 'dataset_phishing.csv')
caminho_alternativo = os.path.join(PASTA_DAD, 'dataset_phishing - dataset_phishing.csv.csv')

if os.path.exists(caminho_dataset):
    df = pd.read_csv(caminho_dataset, on_bad_lines='skip', engine='python')
elif os.path.exists(caminho_alternativo):
    df = pd.read_csv(caminho_alternativo, on_bad_lines='skip', engine='python')
else:
    raise FileNotFoundError("❌ Erro: O arquivo 'dataset_phishing.csv' precisa estar dentro da pasta 'dados/'.")

coluna_status = 'status' if 'status' in df.columns else 'status '
df['target'] = df[coluna_status].apply(lambda x: 1 if str(x).strip() == 'phishing' else 0)

X = df.drop(columns=['url', 'status', 'status ', 'target'], errors='ignore')
y = df['target']

# 📐 Particionamento 70% Treino, 15% Validação, 15% Teste Oculto
X_dev, X_test, y_dev, y_test = train_test_split(X, y, test_size=0.15, stratify=y, random_state=42)
X_train, X_val, y_train, y_val = train_test_split(X_dev, y_dev, test_size=0.1765, stratify=y_dev, random_state=42)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_val_scaled = scaler.transform(X_val)
X_test_scaled = scaler.transform(X_test)

modelos_torneio = {
    "Regressão Logística": LogisticRegression(max_iter=1000, random_state=42),
    "Árvore de Decisão": DecisionTreeClassifier(max_depth=8, class_weight='balanced', random_state=42),
    "SVM (Kernel RBF)": SVC(kernel='rbf', probability=True, random_state=42),
    "Random Forest (Ensemble)": RandomForestClassifier(max_depth=12, class_weight='balanced_subsample', random_state=42),
    "Rede Neural (MLP)": MLPClassifier(max_iter=500, random_state=42),
    "Naive Bayes (Gaussian)": GaussianNB(),
    "XGBoost Classifier": XGBClassifier(max_depth=6, learning_rate=0.1, scale_pos_weight=1.2, random_state=42)
}

log_resultados = []

for nome, modelo in modelos_torneio.items():
    modelo.fit(X_train_scaled, y_train)
    predicoes = modelo.predict(X_val_scaled)
    
    log_resultados.append({
        "Modelo": nome,
        "Acurácia": accuracy_score(y_val, predicoes),
        "Precisão": precision_score(y_val, predicoes, zero_division=0),
        "Recall": recall_score(y_val, predicoes, zero_division=0),
        "F1-Score": f1_score(y_val, predicoes, zero_division=0),
        "Objeto": modelo
    })

df_resultados = pd.DataFrame(log_resultados).sort_values(by="F1-Score", ascending=False)
melhor_modelo = df_resultados.iloc[0]["Objeto"]
nome_campeao = df_resultados.iloc[0]["Modelo"]

probabilidades_val = melhor_modelo.predict_proba(X_val_scaled)[:, 1]
limiar_seguranca = 0.35
predicoes_calibradas = (probabilidades_val >= limiar_seguranca).astype(int)

caminho_modelo_pkl = os.path.join(PASTA_ART, 'best_model_phishguard.pkl')
caminho_scaler_pkl = os.path.join(PASTA_ART, 'scaler_phishguard.pkl')
caminho_banca_csv = os.path.join(PASTA_DAD, 'dados_ineditos_banca.csv')

joblib.dump(melhor_modelo, caminho_modelo_pkl)
joblib.dump(scaler, caminho_scaler_pkl)

X_test_banca = X_test.copy()
X_test_banca['url'] = df.loc[X_test.index, 'url']
X_test_banca['target'] = y_test
X_test_banca.to_csv(caminho_banca_csv, index=False)

print("\n🏁 PIPELINE EXECUTADO COM SUCESSO!")