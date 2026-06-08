# -*- coding: utf-8 -*-
"""
🛡️ MOTOR DE TREINAMENTO AUTOMATIZADA — executar_trabalhos.py
LG Electronics AX Academy | Alinhado com as Diretrizes da Professora Anne de Souza
"""

import os
import joblib
import pandas as pd
import numpy as np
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

# Silencia alertas matemáticos e mensagens de atualização de bibliotecas
warnings.filterwarnings("ignore", category=RuntimeWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

PASTA_ART = "artefatos"
PASTA_DAD = "dados"
os.makedirs(PASTA_ART, exist_ok=True)
os.makedirs(PASTA_DAD, exist_ok=True)

print("🚀 [LG AX ACADEMY] Inicializando a esteira de machine learning corporativa...")

caminho_dataset = os.path.join(PASTA_DAD, 'dataset_phishing.csv')
if not os.path.exists(caminho_dataset):
    raise FileNotFoundError(f"❌ Erro: O arquivo 'dataset_phishing.csv' deve ser colocado na pasta '{PASTA_DAD}/'.")

df = pd.read_csv(caminho_dataset, on_bad_lines='skip', engine='python')

coluna_status = 'status' if 'status' in df.columns else 'status '
df['target'] = df[coluna_status].apply(lambda x: 1 if str(x).strip() == 'phishing' else 0)

X = df.drop(columns=['url', 'status', 'status ', 'target'], errors='ignore')
y = df['target']

# 📐 Configuração Homologada: 70% Treino, 15% Validação, 15% Lote Oculto da Banca
X_dev, X_test, y_dev, y_test = train_test_split(X, y, test_size=0.15, stratify=y, random_state=42)
X_train, X_val, y_train, y_val = train_test_split(X_dev, y_dev, test_size=0.1765, stratify=y_dev, random_state=42)

print(f"📊 Estruturação volumétrica concluída:")
print(f"   ↳ Treino: {X_train.shape[0]} | Validação: {X_val.shape[0]} | Teste Oculto: {X_test.shape[0]}")

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_val_scaled = scaler.transform(X_val)

# Torneio com tratamento robusto contra falsos negativos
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
    preds = modelo.predict(X_val_scaled)
    log_resultados.append({
        "Modelo": nome,
        "F1-Score": f1_score(y_val, preds, zero_division=0),
        "Objeto": modelo
    })

df_resultados = pd.DataFrame(log_resultados).sort_values(by="F1-Score", ascending=False)
melhor_modelo = df_resultados.iloc[0]["Objeto"]
nome_campeao = df_resultados.iloc[0]["Modelo"]

print(f"🏆 Modelo campeão selecionado via F1-Score: {nome_campeao}")

# Exportação dos parâmetros estruturados para consumo imediato do Streamlit
caminho_modelo_pkl = os.path.join(PASTA_ART, 'best_model_phishguard.pkl')
caminho_scaler_pkl = os.path.join(PASTA_ART, 'scaler_phishguard.pkl')
caminho_banca_csv = os.path.join(PASTA_DAD, 'dados_ineditos_banca.csv')

joblib.dump(melhor_modelo, caminho_modelo_pkl)
joblib.dump(scaler, caminho_scaler_pkl)

X_test_banca = X_test.copy()
X_test_banca['url'] = df.loc[X_test.index, 'url']
X_test_banca['target'] = y_test
X_test_banca.to_csv(caminho_banca_csv, index=False)

print("🏁 Todos os artefatos foram sincronizados com as pastas locais!")