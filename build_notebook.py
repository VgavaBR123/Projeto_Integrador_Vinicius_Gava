"""Gera o notebook do estudo piloto (projeto_integrador.ipynb).

Uso: python build_notebook.py  ->  depois executar com nbconvert --execute.
"""
import nbformat as nbf

cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip()))

md(r"""
# Predição precoce de estudantes em risco de reprovação
**Projeto Integrador — Especialização em Ciência de Dados (UTFPR)**
Aluno: Vinicius Gava de Oliveira

Estudo piloto com a base *Student Performance* (UCI, Cortez & Silva, 2008).

- **Alvo:** aluno *em risco* = nota final `G3 < 10` (reprovação no sistema português, escala 0–20).
- **Pergunta:** quão cedo dá para identificar o aluno em risco, e quanto os modelos de ML superam baselines simples?
- **Cenários de informação disponível:**
  - **C0 – Matrícula:** só perfil demográfico, social e histórico escolar (sem notas).
  - **C1 – 1º período:** C0 + nota `G1`.
  - **C2 – 2º período:** C0 + `G1` + `G2`.
- **Modelos:** classificador trivial, regras simples (baselines), Regressão Logística, Random Forest e XGBoost.
- **Diferenciais:** explicabilidade com SHAP, análise de erros e teste de generalização Português → Matemática sem sobreposição de alunos.
""")

code(r"""
# No Google Colab, descomente a linha abaixo
# !pip install -q xgboost shap

import io, os, zipfile, urllib.request, warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import wilcoxon
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, balanced_accuracy_score, classification_report,
                             confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import (RepeatedStratifiedKFold, StratifiedKFold, TunedThresholdClassifierCV,
                                     train_test_split)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier
import shap

warnings.filterwarnings('ignore')
SEED = 42
np.random.seed(SEED)
FIG = 'figuras'
os.makedirs(FIG, exist_ok=True)
sns.set_theme(style='whitegrid', font_scale=0.95)
""")

md("## 1. Carregamento dos dados\nDownload direto do repositório UCI (https://archive.ics.uci.edu/dataset/320/student+performance).")

code(r"""
URL = 'https://archive.ics.uci.edu/static/public/320/student+performance.zip'

def carregar():
    if not os.path.exists('data/student-por.csv'):
        os.makedirs('data', exist_ok=True)
        outer = zipfile.ZipFile(io.BytesIO(urllib.request.urlopen(URL).read()))
        inner = zipfile.ZipFile(io.BytesIO(outer.read('student.zip')))
        inner.extractall('data')
    por = pd.read_csv('data/student-por.csv', sep=';')
    mat = pd.read_csv('data/student-mat.csv', sep=';')
    return por, mat

por, mat = carregar()
for nome, d in [('Português', por), ('Matemática', mat)]:
    d['risco'] = (d['G3'] < 10).astype(int)
    print(f"{nome}: {d.shape[0]} alunos, {d.shape[1]-1} atributos, em risco = {d['risco'].sum()} ({d['risco'].mean():.1%})")
por.head()
""")

md("## 2. Análise exploratória")

code(r"""
print('Valores ausentes:', por.isna().sum().sum(), '| duplicados:', por.duplicated().sum())
print('Alunos com G3 = 0 (provável abandono):', (por.G3 == 0).sum())
por[['age', 'failures', 'absences', 'studytime', 'G1', 'G2', 'G3']].describe().round(2)
""")

code(r"""
fig, ax = plt.subplots(1, 3, figsize=(13, 3.6))
sns.histplot(por.G3, bins=21, ax=ax[0], color='#4C72B0')
ax[0].axvline(9.5, color='red', ls='--'); ax[0].set_title('Distribuição de G3 (Português)'); ax[0].set_xlabel('G3')
sns.scatterplot(data=por, x='G1', y='G3', hue='risco', palette=['#4C72B0', '#DD5555'], ax=ax[1], s=18, alpha=.7)
ax[1].axvline(9.5, color='gray', ls=':'); ax[1].axhline(9.5, color='gray', ls=':'); ax[1].set_title('G1 × G3')
taxa = por.groupby(por.failures.clip(upper=2))['risco'].mean()
ax[2].bar(['0', '1', '2+'], taxa.values, color='#DD5555'); ax[2].set_title('Taxa de risco por reprovações anteriores')
ax[2].set_xlabel('failures'); ax[2].set_ylabel('proporção em risco')
plt.tight_layout(); plt.savefig(f'{FIG}/eda.png', dpi=200, bbox_inches='tight'); plt.show()

corr = por.select_dtypes('number').corr()['G3'].drop(['G3', 'risco']).sort_values()
print('Correlação com G3:'); print(corr.round(2).to_string())
""")

md(r"""
## 3. Cenários e prevenção de vazamento de dados
- `G3` só existe no fim do ano, então nunca entra como atributo.
- `absences` é o total de faltas **do ano inteiro** e não pode ser separado por período. Usá-la em C0 ou C1 seria usar informação do futuro, então ela fica fora dos três cenários.
- Todo o pré-processamento (one-hot e padronização) fica dentro de um `Pipeline` e é ajustado só nos dados de treino de cada dobra.
""")

code(r"""
EXCLUIR = ['G1', 'G2', 'G3', 'risco', 'absences']
PERFIL = [c for c in por.columns if c not in EXCLUIR]
CENARIOS = {'C0 Matrícula': PERFIL, 'C1 1º período': PERFIL + ['G1'], 'C2 2º período': PERFIL + ['G1', 'G2']}
REGRA = {'C0 Matrícula': ('failures', lambda x: (x >= 1).astype(int)),
         'C1 1º período': ('G1', lambda x: (x < 10).astype(int)),
         'C2 2º período': ('G2', lambda x: (x < 10).astype(int))}
CAT = [c for c in PERFIL if not pd.api.types.is_numeric_dtype(por[c])]
print(f'{len(PERFIL)} atributos de perfil ({len(CAT)} categóricos)')


class Regra(BaseEstimator, ClassifierMixin):
    # Baseline de regra fixa: uma única coluna e um limiar (não aprende nada)
    def __init__(self, col=None, fn=None):
        self.col, self.fn = col, fn
    def fit(self, X, y):
        self.classes_ = np.array([0, 1]); return self
    def predict(self, X):
        return self.fn(X[self.col]).values
    def predict_proba(self, X):
        p = self.predict(X).astype(float); return np.c_[1 - p, p]


def prep(cols):
    cat = [c for c in cols if c in CAT]
    num = [c for c in cols if c not in CAT]
    return ColumnTransformer([('cat', OneHotEncoder(handle_unknown='ignore', drop='if_binary'), cat),
                              ('num', StandardScaler(), num)])


def modelos(cen, y):
    spw = (y == 0).sum() / (y == 1).sum()  # peso da classe minoritária para o XGBoost
    col, fn = REGRA[cen]
    return {
        'Trivial (maioria)': DummyClassifier(strategy='most_frequent'),
        f'Regra ({col})': Regra(col, fn),
        'Regressão Logística': LogisticRegression(class_weight='balanced', max_iter=2000, C=1.0),
        'Random Forest': RandomForestClassifier(n_estimators=500, min_samples_leaf=2, class_weight='balanced_subsample',
                                                n_jobs=-1, random_state=SEED),
        # O resultado do XGBoost muda com o número de threads; fixar 16 reproduz os resultados publicados
        # em qualquer máquina.
        'XGBoost': XGBClassifier(n_estimators=300, max_depth=3, learning_rate=0.05, subsample=0.8,
                                 colsample_bytree=0.8, scale_pos_weight=spw, eval_metric='logloss',
                                 random_state=SEED, n_jobs=16),
    }


def montar(est, cols):
    return est if isinstance(est, Regra) else Pipeline([('prep', prep(cols)), ('clf', est)])


ML = ['Regressão Logística', 'Random Forest', 'XGBoost']


def candidatos(cen, y, cols):
    # Cada modelo de ML aparece duas vezes: limiar padrão 0,5 e limiar ajustado para maximizar o F1.
    # O ajuste usa validação cruzada interna (3 dobras) só nos dados de treino, então não há vazamento.
    out = {}
    for nome, est in modelos(cen, y).items():
        out[nome] = montar(est, cols)
        if nome in ML:
            out[f'{nome} + limiar'] = TunedThresholdClassifierCV(
                montar(clone(est), cols), scoring='f1', cv=StratifiedKFold(3, shuffle=True, random_state=SEED))
    return out


def metricas(y, pred, prob):
    return {'F1': f1_score(y, pred, zero_division=0), 'Recall': recall_score(y, pred, zero_division=0),
            'Precisão': precision_score(y, pred, zero_division=0), 'Acur. bal.': balanced_accuracy_score(y, pred),
            'ROC-AUC': roc_auc_score(y, prob), 'PR-AUC': average_precision_score(y, prob)}
""")

md(r"""
## 4. Experimento principal: validação cruzada estratificada repetida (Português)
5 dobras × 10 repetições = 50 avaliações por modelo e cenário. A métrica principal é o **F1 da classe "em risco"**, porque a classe é minoritária (15%) e a acurácia simples seria enganosa. O **recall** também é destacado: deixar de identificar um aluno em risco custa mais caro que um falso alarme.

Os modelos de ML são avaliados de duas formas: com o limiar padrão de 0,5 e com o **limiar ajustado** (`TunedThresholdClassifierCV`). Na segunda, o limiar que maximiza o F1 é escolhido por validação cruzada interna, só com os dados de treino de cada dobra.
""")

code(r"""
X, y = por, por['risco']
cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=10, random_state=SEED)
dobras = list(cv.split(X, y))
linhas = []
for cen, cols in CENARIOS.items():
    for nome, est in candidatos(cen, y, cols).items():
        for i, (tr, te) in enumerate(dobras):
            m = clone(est).fit(X.iloc[tr][cols], y.iloc[tr])
            prob = m.predict_proba(X.iloc[te][cols])[:, 1]
            pred = m.predict(X.iloc[te][cols])
            linhas.append({'Cenário': cen, 'Modelo': nome.split(' (')[0] if nome.startswith('Regra') else nome,
                           'Dobra': i, **metricas(y.iloc[te], pred, prob)})
res = pd.DataFrame(linhas)
res.to_csv('resultados_cv.csv', index=False)

ordem = ['Trivial (maioria)', 'Regra'] + [f'{m}{s}' for m in ML for s in ['', ' + limiar']]
tab = res.groupby(['Cenário', 'Modelo']).agg(['mean', 'std']).drop(columns='Dobra')
fmt = tab.xs('mean', axis=1, level=1).round(3).astype(str) + ' ± ' + tab.xs('std', axis=1, level=1).round(3).astype(str)
fmt = fmt.reindex(pd.MultiIndex.from_product([CENARIOS, ordem]))
fmt
""")

code(r"""
fig, ax = plt.subplots(1, 2, figsize=(13, 3.8), sharey=False)
for a, met in zip(ax, ['F1', 'Recall']):
    sns.barplot(data=res[res.Modelo != 'Trivial (maioria)'], x='Cenário', y=met, hue='Modelo', errorbar='sd',
                hue_order=ordem[1:], palette='Set2', ax=a)
    a.set_title(f'{met} da classe "em risco" (média ± dp, 50 dobras)'); a.set_xlabel(''); a.set_ylim(0, 1)
    a.get_legend().remove()
fig.legend(*ax[0].get_legend_handles_labels(), loc='lower center', ncol=4, fontsize=9, bbox_to_anchor=(0.5, -0.12))
plt.tight_layout(); plt.savefig(f'{FIG}/cv_f1_recall.png', dpi=200, bbox_inches='tight'); plt.show()
""")

md("### Testes de significância\nTeste de Wilcoxon pareado (mesmas dobras) do F1 de cada modelo contra a regra, e de cada modelo com limiar ajustado contra o mesmo modelo com limiar padrão. Como as dobras repetidas não são totalmente independentes, os p-valores são indicativos.")

code(r"""
sig = []
for cen in CENARIOS:
    r = res[res['Cenário'] == cen].pivot(index='Dobra', columns='Modelo', values='F1')
    pares = [(f'{m}{s}', 'Regra') for m in ML for s in ['', ' + limiar']] + [(f'{m} + limiar', m) for m in ML]
    for mod, ref in pares:
            d = r[mod] - r[ref]
            p = wilcoxon(r[mod], r[ref]).pvalue if (d != 0).any() else 1.0
            sig.append({'Cenário': cen, 'Comparação': f'{mod} vs {ref}', 'ΔF1 médio': round(d.mean(), 3), 'p-valor': p})
sig = pd.DataFrame(sig)
sig['p-valor'] = sig['p-valor'].map(lambda p: f'{p:.1e}' if p < 0.001 else f'{p:.3f}')
sig
""")

md(r"""
## 5. Análise no conjunto de teste separado (80/20)
Um conjunto de teste estratificado (20%) é separado uma única vez. Os modelos são treinados nos 80% restantes e usados para as matrizes de confusão, a análise de erros e o SHAP.
""")

code(r"""
tr_idx, te_idx = train_test_split(np.arange(len(por)), test_size=0.2, stratify=y, random_state=SEED)
Xtr, Xte, ytr, yte = por.iloc[tr_idx], por.iloc[te_idx], y.iloc[tr_idx], y.iloc[te_idx]
print(f'Treino: {len(tr_idx)} ({ytr.mean():.1%} em risco) | Teste: {len(te_idx)} ({yte.mean():.1%} em risco)')

finais, hold = {}, []
for cen, cols in CENARIOS.items():
    for nome, est in candidatos(cen, ytr, cols).items():
        if nome.startswith('Trivial'):
            continue
        m = est.fit(Xtr[cols], ytr)
        finais[(cen, nome)] = m
        pred, prob = m.predict(Xte[cols]), m.predict_proba(Xte[cols])[:, 1]
        hold.append({'Cenário': cen, 'Modelo': nome, **metricas(yte, pred, prob)})
pd.DataFrame(hold).set_index(['Cenário', 'Modelo']).round(3)
""")

code(r"""
fig, ax = plt.subplots(1, 3, figsize=(12, 3.4))
for a, cen in zip(ax, CENARIOS):
    cols = CENARIOS[cen]
    cm = confusion_matrix(yte, finais[(cen, 'XGBoost')].predict(Xte[cols]))
    sns.heatmap(cm, annot=True, fmt='d', cbar=False, cmap='Blues', ax=a,
                xticklabels=['aprovado', 'em risco'], yticklabels=['aprovado', 'em risco'])
    a.set_title(f'XGBoost — {cen}'); a.set_xlabel('previsto'); a.set_ylabel('real')
plt.tight_layout(); plt.savefig(f'{FIG}/matrizes_confusao.png', dpi=200, bbox_inches='tight'); plt.show()
""")

md("### Análise de erros (C1 — 1º período, XGBoost)\nQuem são os alunos em risco que o modelo não detectou (falsos negativos) e os falsos alarmes?")

code(r"""
cen = 'C1 1º período'; cols = CENARIOS[cen]
m = finais[(cen, 'XGBoost')]
ana = Xte.copy()
ana['prob'] = m.predict_proba(Xte[cols])[:, 1]
ana['pred'] = m.predict(Xte[cols])
ana['tipo'] = np.select([(ana.risco == 1) & (ana.pred == 1), (ana.risco == 1) & (ana.pred == 0),
                         (ana.risco == 0) & (ana.pred == 1)], ['VP', 'FN', 'FP'], 'VN')
print(ana.tipo.value_counts().to_string())
print('\nPerfil médio por tipo de acerto/erro:')
display(ana.groupby('tipo')[['G1', 'G2', 'G3', 'failures', 'studytime', 'absences', 'prob']].mean().round(2))
print('Falsos negativos:')
ana.loc[ana.tipo == 'FN', ['G1', 'G2', 'G3', 'failures', 'higher', 'school', 'absences', 'prob']].round(2)
""")

md("## 6. Explicabilidade com SHAP (XGBoost)")

code(r"""
def shap_cenario(cen, arquivo, n=12):
    cols = CENARIOS[cen]
    pipe = finais[(cen, 'XGBoost')]
    pre, clf = pipe.named_steps['prep'], pipe.named_steps['clf']
    Xt = pre.transform(Xte[cols])
    Xt = Xt.toarray() if hasattr(Xt, 'toarray') else Xt
    nomes = [n.split('__', 1)[1] for n in pre.get_feature_names_out()]
    sv = shap.TreeExplainer(clf).shap_values(Xt)
    plt.figure()
    shap.summary_plot(sv, pd.DataFrame(Xt, columns=nomes), max_display=n, show=False, plot_size=(7, 4.2))
    plt.title(f'SHAP — XGBoost, {cen}'); plt.tight_layout()
    plt.savefig(f'{FIG}/{arquivo}', dpi=200, bbox_inches='tight'); plt.show()
    return pd.Series(np.abs(sv).mean(0), index=nomes).sort_values(ascending=False)

imp_c0 = shap_cenario('C0 Matrícula', 'shap_c0.png')
imp_c1 = shap_cenario('C1 1º período', 'shap_c1.png')
pd.DataFrame({'Atributo C0': imp_c0.index[:10], '|SHAP| C0': imp_c0.values[:10].round(3),
              'Atributo C1': imp_c1.index[:10], '|SHAP| C1': imp_c1.values[:10].round(3)})
""")

md(r"""
## 7. Generalização: treino em Português → teste em Matemática
Segundo os autores, 382 alunos aparecem nas duas bases (a junção do `student-merge.R` gera 382 pares). Com a mesma chave de junção, 374 registros de Português têm correspondente em Matemática; alguns valores da chave se repetem, por isso o número difere de 382. Para evitar vazamento, esses 374 registros são retirados e o treino usa **só os 275 alunos de Português sem correspondente na base de Matemática**. O teste é feito em toda a base de Matemática, que tem outra disciplina, outra distribuição de notas e 33% dos alunos em risco.
""")

code(r"""
CHAVE = ['school', 'sex', 'age', 'address', 'famsize', 'Pstatus', 'Medu', 'Fedu', 'Mjob', 'Fjob', 'reason', 'nursery', 'internet']
em_mat = por.merge(mat[CHAVE].drop_duplicates(), on=CHAVE, how='left', indicator=True)['_merge'].eq('both').values
por_excl = por[~em_mat]
print(f'Português sem sobreposição: {len(por_excl)} alunos ({por_excl.risco.mean():.1%} em risco) | Matemática: {len(mat)} ({mat.risco.mean():.1%})')

trans = []
for cen, cols in CENARIOS.items():
    for nome, est in candidatos(cen, por_excl.risco, cols).items():
        if nome.startswith('Trivial'):
            continue
        m = est.fit(por_excl[cols], por_excl.risco)
        pred, prob = m.predict(mat[cols]), m.predict_proba(mat[cols])[:, 1]
        trans.append({'Cenário': cen, 'Modelo': nome, **metricas(mat.risco, pred, prob)})
trans = pd.DataFrame(trans).set_index(['Cenário', 'Modelo']).round(3)
trans.to_csv('resultados_transferencia.csv')
trans
""")

md("## 8. Resumo dos resultados")

code(r"""
resumo = res[res.Modelo != 'Trivial (maioria)'].groupby(['Cenário', 'Modelo'])[['F1', 'Recall', 'ROC-AUC']].mean().round(3)
resumo = resumo.unstack('Cenário').swaplevel(axis=1).sort_index(axis=1, level=0)
resumo.to_csv('resumo_cv.csv')
resumo
""")

md(r"""
## 9. Conclusões
- **Matrícula (C0):** sem notas, a identificação é limitada. O melhor F1 é 0,51 (Random Forest com limiar ajustado), só um pouco acima da regra `failures ≥ 1` (0,49; p = 0,010).
- **1º período (C1):** a regra `G1 < 10` empata com os modelos no F1 (0,685), mas os modelos ordenam os alunos muito melhor (PR-AUC de 0,72 contra 0,52).
- **2º período (C2):** os modelos baseados em árvores superam a regra `G2 < 10` (XGBoost 0,765 contra 0,727), mas o ganho chega quando resta pouco tempo para intervir.
- **Limiar:** ajustar o limiar de decisão muda muito o Random Forest (C0: F1 de 0,38 para 0,51).
- **Português → Matemática:** a regra fixa é a mais robusta, com o maior F1 nos três cenários.
""")

nb = nbf.v4.new_notebook(cells=cells, metadata={
    'kernelspec': {'name': 'python3', 'display_name': 'Python 3', 'language': 'python'},
    'colab': {'provenance': []}})
nbf.write(nb, 'projeto_integrador.ipynb')
print('ok')
