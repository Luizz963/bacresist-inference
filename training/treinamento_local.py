"""
Treina o modelo XGBoost servido por api_inferencia.py.

Entrada:
  --genomas  pasta com os genomas montados (.fna / .fasta) baixados do NCBI
  --csv      metadados do NCBI Pathogen Detection Isolates Browser
             (colunas: Assembly, #AST phenotypes, SNP cluster)

Saída (em --saida): modelo_xgboost.pkl, kbest_selector.pkl, kmer_config.pkl

Rótulo: 1 se algum carbapenêmico (meropenem, imipenem, ertapenem, doripenem)
foi resistente; 0 se algum foi sensível. Quando há os dois, o 0 prevalece
(comportamento do modelo publicado, mantido para reprodutibilidade).

Uso:
  python training/treinamento_local.py --genomas C:/genomas --csv isolates.csv --saida models
"""

import argparse
import os

import joblib
import numpy as np
import pandas as pd
import sourmash
from scipy.sparse import dok_matrix
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.metrics import classification_report, roc_auc_score
from sklearn.model_selection import GroupShuffleSplit
from xgboost import XGBClassifier

K_SIZE = 31
SCALED = 1000
N_FEATURES = 4**10
K_BEST = 10000

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--genomas", required=True, help="Pasta com os arquivos .fna/.fasta")
parser.add_argument("--csv", required=True, help="CSV de metadados do NCBI (isolates.csv)")
parser.add_argument("--saida", default="models", help="Pasta onde salvar os .pkl (padrão: models)")
args = parser.parse_args()

print("Carregando metadados do gabarito...")
df = pd.read_csv(args.csv, low_memory=False)
df_valid = df.dropna(subset=['Assembly', '#AST phenotypes'])

res_mask = df_valid['#AST phenotypes'].str.contains('meropenem=r|imipenem=r|ertapenem=r|doripenem=r', case=False)
sus_mask = df_valid['#AST phenotypes'].str.contains('meropenem=s|imipenem=s|ertapenem=s|doripenem=s', case=False)

rotulos_dict = {}
for _, row in df_valid[res_mask].iterrows():
    rotulos_dict[row['Assembly']] = 1
for _, row in df_valid[sus_mask].iterrows():
    rotulos_dict[row['Assembly']] = 0

arquivos_fna = [f for f in os.listdir(args.genomas) if f.endswith(('.fna', '.fasta'))]
total_arquivos = len(arquivos_fna)

print(f"Iniciando extração MinHash em {total_arquivos} genomas. Isso consumirá RAM...")

X_dok = dok_matrix((total_arquivos, N_FEATURES), dtype=np.float32)
y = []
grupos = []
genomas_processados = 0

for arquivo in arquivos_fna:
    # GCA_000000000.1_nome_genomic.fna -> GCA_000000000.1
    assembly_id = arquivo.split('_')[0] + '_' + arquivo.split('_')[1].split('.')[0] + '.' + arquivo.split('_')[1].split('.')[1]

    if assembly_id not in rotulos_dict:
        continue

    linha_isolado = df_valid.loc[df_valid['Assembly'] == assembly_id]
    grupo_id = linha_isolado['SNP cluster'].values[0]
    if pd.isna(grupo_id):
        grupo_id = assembly_id

    minhash = sourmash.MinHash(n=0, ksize=K_SIZE, scaled=SCALED)
    with open(os.path.join(args.genomas, arquivo), 'r') as f:
        sequencia_dna = "".join([linha.strip() for linha in f if not linha.startswith('>')])
    minhash.add_sequence(sequencia_dna, force=True)

    for h in minhash.get_mins():
        X_dok[genomas_processados, h % N_FEATURES] = 1.0

    y.append(rotulos_dict[assembly_id])
    grupos.append(grupo_id)
    genomas_processados += 1

    if genomas_processados % 100 == 0:
        print(f" -> Processados {genomas_processados} genomas válidos...")

X_csr = X_dok[:genomas_processados, :].tocsr()
y = np.array(y)
grupos = np.array(grupos)

print(f"\nMatriz final montada: {X_csr.shape[0]} amostras x {X_csr.shape[1]} features")

print("Dividindo dados por SNP cluster (GroupShuffleSplit)...")
gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
train_idx, test_idx = next(gss.split(X_csr, y, groups=grupos))

X_train_raw, X_test_raw = X_csr[train_idx], X_csr[test_idx]
y_train, y_test = y[train_idx], y[test_idx]

print(f"Aplicando SelectKBest ({K_BEST} features)...")
selector = SelectKBest(score_func=f_classif, k=K_BEST)
X_train = selector.fit_transform(X_train_raw, y_train)
X_test = selector.transform(X_test_raw)

peso_positivos = len(y_train[y_train == 0]) / len(y_train[y_train == 1])

print("Treinando XGBoost...")
modelo = XGBClassifier(
    max_depth=5,
    learning_rate=0.01,
    n_estimators=1000,
    subsample=0.8,
    colsample_bytree=0.8,
    scale_pos_weight=peso_positivos,
    n_jobs=-1,
    random_state=42
)
modelo.fit(X_train, y_train)

y_pred = modelo.predict(X_test)
y_proba = modelo.predict_proba(X_test)[:, 1]

print("\n--- RESULTADOS NO HOLD-OUT ---")
print(f"ROC-AUC: {roc_auc_score(y_test, y_proba):.4f}")
print(classification_report(y_test, y_pred))

os.makedirs(args.saida, exist_ok=True)
joblib.dump(modelo, os.path.join(args.saida, 'modelo_xgboost.pkl'))
joblib.dump(selector, os.path.join(args.saida, 'kbest_selector.pkl'))
joblib.dump({'k': K_SIZE, 'scaled': SCALED}, os.path.join(args.saida, 'kmer_config.pkl'))

print(f"Artefatos salvos em {args.saida}/")
