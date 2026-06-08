import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=RuntimeWarning)

# ==============================================================================
# 🎨 DIRETRIZES CORPORATIVAS DE DESIGN DA INTERFACE (LG HERITAGE)
# ==============================================================================
ST_RED = "#A50034"  # LG Red

st.set_page_config(
    page_title="PhishGuard Gateway - LG AX Academy", 
    layout="wide", 
    page_icon="🛡️"
)

st.markdown(f"""
    <style>
    .stButton>button {{ background-color: {ST_RED}; color: white; border-radius: 8px; font-weight: bold; }}
    .stTabs [data-baseweb="tab-list"] {{ gap: 20px; }}
    .stTabs [data-baseweb="tab"] {{ font-weight: bold; font-size: 15px; }}
    </style>
    """, unsafe_allow_html=True)

st.title("🛡️ PhishGuard Gateway — Painel de Auditoria Operacional")
st.caption("🚀 LG Electronics | Solução Homologada AX Academy — Referência: executar_trabalhos.py")
st.markdown("---")

PASTA_ART = "artefatos"
PASTA_DAD = "dados"
CAMINHO_MODELO = os.path.join(PASTA_ART, "best_model_phishguard.pkl")
CAMINHO_SCALER = os.path.join(PASTA_ART, "scaler_phishguard.pkl")
CAMINHO_BANCA = os.path.join(PASTA_DAD, "dados_ineditos_banca.csv")
CAMINHO_DATASET = os.path.join(PASTA_DAD, "dataset_phishing.csv")

# ==============================================================================
# 📥 CARREGAMENTO DOS COMPONENTES E SISTEMA DE DEPLOY
# ==============================================================================
@st.cache_resource
def carregar_sistema_homologado():
    if os.path.exists(CAMINHO_MODELO) and os.path.exists(CAMINHO_SCALER) and os.path.exists(CAMINHO_BANCA) and os.path.exists(CAMINHO_DATASET):
        modelo = joblib.load(CAMINHO_MODELO)
        scaler = joblib.load(CAMINHO_SCALER)
        df_b = pd.read_csv(CAMINHO_BANCA)
        df_o = pd.read_csv(CAMINHO_DATASET)
        return modelo, scaler, df_b, df_o, True
    return None, None, None, None, False

modelo, normalizador, df_banca, df_original, pronto = carregar_sistema_homologado()

if not pronto:
    st.info("📋 **Status: Aguardando Sincronização de Dados**")
    st.markdown(f"""
    Para gerar a infraestrutura, execute o seguinte comando no terminal do seu VS Code:  
    `python executar_trabalhos.py`
    """)
    st.stop()

aba_mvp, aba_eda, aba_pesos = st.tabs([
    "🖥️ Gateway Operacional (MVP)", "📊 Trabalho 1: Telemetria EDA", "⚔️ Trabalho 2 & 3: Diagnósticos de IA"
])

# ------------------------------------------------------------------------------
# ABA 1: MODELO INTEGRADO EM PRODUÇÃO (MÉTRICAS TRADUZIDAS PARA USABILIDADE)
# ------------------------------------------------------------------------------
with aba_mvp:
    st.subheader("🕹️ Teste de Estresse Interativo da Banca")
    st.markdown("Ajuste a quantidade de tráfego do lote oculto de testes para simular a carga real do gateway de rede:")
    
    percentual = st.slider("Porcentagem do conjunto de teste a ser processada pelo modelo (%)", 5, 100, 15, step=5)
    
    if st.button("🚀 Iniciar Auditoria em Tempo Real"):
        st.markdown("---")
        df_amostra = df_banca.sample(frac=percentual/100.0, random_state=42)
        X_eval = df_amostra.drop(columns=['target', 'url', 'status', 'status '], errors='ignore')
        y_real = df_amostra['target']
        
        X_scaled = normalizador.transform(X_eval)
        probabilidades = modelo.predict_proba(X_scaled)[:, 1]
        predicoes = (probabilidades >= 0.35).astype(int)
        
        df_amostra['Gabarito Real'] = np.where(y_real == 1, "🚨 Phishing", "✅ Legítimo")
        df_amostra['Ação do Gateway'] = np.where(predicoes == 1, "❌ BARRADO", "🟢 LIBERADO")
        
        st.subheader("🕵️‍♂️ Monitor de Tráfego Recorrente")
        st.dataframe(df_amostra[['url', 'Gabarito Real', 'Ação do Gateway']], use_container_width=True)
        
        # Estatísticas Traduzidas para Linguagem de Negócios (Sugestão do Prof. Vitor)
        st.subheader("📊 Resumo Executivo de Eficiência Preditiva")
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Acurácia Geral", f"{accuracy_score(y_real, predicoes)*100:.1f}%")
        c2.metric("Taxa Falsos Alarmes", f"{(1 - precision_score(y_real, predicoes, zero_division=0))*100:.1f}%")
        c3.metric("Poder de Bloqueio (Recall)", f"{recall_score(y_real, predicoes, zero_division=0)*100:.1f}%")
        c4.metric("F1-Score (Equilíbrio)", f"{f1_score(y_real, predicoes, zero_division=0)*100:.1f}%")
        
        tn, fp, fn, tp = confusion_matrix(y_real, predicoes, labels=[0, 1]).ravel()
        
        st.subheader("📋 Diagnóstico de Impacto de Segurança")
        m1, m2 = st.columns(2)
        with m1:
            st.success(f"**🟢 Links Seguros Liberados: {tn} URLs**\n\nConexões legítimas que passaram pela inspeção sem sofrer impacto ou atraso, mantendo a produtividade da infraestrutura corporativa.")
            st.warning(f"**⚠️ Bloqueios Preventivos (Falsos Positivos): {fp} URLs**\n\nSites seguros que continham padrões suspeitos e foram retidos temporariamente na quarentena do gateway por precaução.")
        with m2:
            st.error(f"**🚨 Falhas de Detecção (Falsos Negativos): {fn} URLs**\n\nAtaques sofisticados que conseguiram contornar o filtro estatístico. Devem ser mitigados pelas próximas camadas de segurança de endpoint.")
            st.info(f"**❌ Ameaças Neutralizadas (Verdadeiros Positivos): {tp} URLs**\n\nTentativas ativas de roubo de dados interceptadas e eliminadas na borda da rede antes de atingirem as estações de trabalho.")

# ------------------------------------------------------------------------------
# ABA 2: VISUALIZAÇÕES EDA (VERTICALIZADAS)
# ------------------------------------------------------------------------------
with aba_eda:
    st.subheader("📊 Análise Descritiva de Ingestão de Dados")
    coluna_st = 'status' if 'status' in df_original.columns else 'status '
    
    st.markdown("### **Visualização 1: Distribuição da Variável Alvo (Target)**")
    fig1, ax1 = plt.subplots(figsize=(10, 4))
    sns.countplot(data=df_original, x=coluna_st, hue=coluna_st, palette="coolwarm", ax=ax1, legend=False)
    ax1.set_title("Volumetria de Classes Presentes no Dataset de Ingestão", fontsize=11, fontweight='bold')
    st.pyplot(fig1)
    plt.close()
    
    st.markdown("---")
    
    st.markdown("### **Visualização 2: Matriz de Associação Linear de Pearson**")
    df_original['target_num'] = df_original[coluna_st].apply(lambda x: 1 if str(x).strip() == 'phishing' else 0)
    X_features = df_original.select_dtypes(include=[np.number]).drop(columns=['target_num'], errors='ignore')
    
    if not X_features.empty:
        correlacoes = X_features.corrwith(df_original['target_num']).abs().sort_values(ascending=False).head(10)
        fig2, ax2 = plt.subplots(figsize=(10, 4))
        correlacoes.plot(kind='bar', color=ST_RED, ax=ax2, edgecolor='black')
        ax2.set_title("Top 10 Atributos Numéricos com Maior Impacto Estatístico", fontsize=11, fontweight='bold')
        plt.xticks(rotation=35, ha='right', fontsize=9)
        st.pyplot(fig2)
        plt.close()

# ------------------------------------------------------------------------------
# ABA 3: CRITÉRIOS DE MODELAGEM E CALIBRAÇÃO (VERTICALIZADAS)
# ------------------------------------------------------------------------------
with aba_pesos:
    st.subheader("⚔️ Telemetria Estrutural e Explainable AI (XAI)")

    st.markdown("### **Visualização 3: Importância Estatística dos Recursos Preditivos**")
    fig_feat, ax_feat = plt.subplots(figsize=(10, 4))
    top_n = 10
    
    if hasattr(modelo, 'feature_importances_'):
        importancias = modelo.feature_importances_
        indices = np.argsort(importancias)[::-1]
        ax_feat.bar(range(top_n), importancias[indices[:top_n]], color='darkred', edgecolor='black')
        ax_feat.set_title("Importância Estatística baseada nas Árvores Decisivas", fontsize=11, fontweight='bold')
    elif hasattr(modelo, 'coefs_'):
        importancias = np.mean(np.abs(modelo.coefs_[0]), axis=1)
        indices = np.argsort(importancias)[::-1]
        ax_feat.bar(range(top_n), importancias[indices[:top_n]], color='purple', edgecolor='black')
        ax_feat.set_title("Pesos Neurais Médios da Primeira Camada Oculta (MLP)", fontsize=11, fontweight='bold')
    elif hasattr(modelo, 'coef_'):
        importancias = np.abs(modelo.coef_[0])
        indices = np.argsort(importancias)[::-1]
        ax_feat.bar(range(top_n), importancias[indices[:top_n]], color='navy', edgecolor='black')
        ax_feat.set_title("Magnitude dos Coeficientes Absolutos", fontsize=11, fontweight='bold')
    else:
        importancias = np.zeros(top_n)

    if importancias.any():
        colunas_num = df_original.select_dtypes(include=[np.number]).columns
        labels_x = [colunas_num[i] for i in indices[:top_n] if i < len(colunas_num)]
        ax_feat.set_xticks(range(len(labels_x)))
        ax_feat.set_xticklabels(labels_x, rotation=35, ha='right', fontsize=9)
        ax_feat.set_ylabel("Impacto", fontsize=10)

    st.pyplot(fig_feat)
    plt.close()

    st.markdown("---")

    st.markdown("### **Visualização 6: Curva de Densidade de Calibração Operacional**")
    X_orig = df_original.select_dtypes(include=[np.number]).drop(columns=['target_num'], errors='ignore')
    X_orig_scaled = normalizador.transform(X_orig)
    probabilidades_orig = modelo.predict_proba(X_orig_scaled)[:, 1]
    y_orig_real = df_original['target_num']

    fig6, ax6 = plt.subplots(figsize=(10, 4))
    sns.histplot(probabilidades_orig[y_orig_real == 0], kde=True, color="seagreen", label="URLs Legítimas", alpha=0.5, bins=30, ax=ax6)
    sns.histplot(probabilidades_orig[y_orig_real == 1], kde=True, color="crimson", label="URLs de Phishing", alpha=0.5, bins=30, ax=ax6)

    ax6.axvline(0.50, color="gray", linestyle="--", linewidth=1.5, label="Limiar Padrão Acadêmico (0.50)")
    ax6.axvline(0.35, color="darkblue", linestyle="-", linewidth=2.5, label="Limiar de Segurança Corporativo LG (0.35)")
    ax6.set_title("Comportamento Preditivo das Classes vs Limiares de Segurança", fontsize=11, fontweight='bold')
    ax6.set_xlabel("Probabilidade de Ameaça Estimada pela Inteligência Artificial", fontsize=10)
    ax6.set_ylabel("Densidade", fontsize=10)
    ax6.legend(loc="upper center", fontsize=9)
    
    st.pyplot(fig6)
    plt.close()