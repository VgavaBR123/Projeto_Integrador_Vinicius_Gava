"""Gera as tabelas LaTeX do artigo (../artigo/tab_*.tex) a partir dos CSVs do notebook."""
import os

import pandas as pd

ORDEM = ['Trivial (maioria)', 'Regra', 'Regressão Logística', 'Regressão Logística + limiar',
         'Random Forest', 'Random Forest + limiar', 'XGBoost', 'XGBoost + limiar']
NOMES = {'Trivial (maioria)': 'Trivial (maioria)', 'Regra': r'Regra fixa$^\dagger$',
         'Regressão Logística': 'Regressão Logística', 'Random Forest': 'Random Forest', 'XGBoost': 'XGBoost'}
NOMES.update({f'{m} + limiar': r'\quad + limiar ajustado' for m in ['Regressão Logística', 'Random Forest', 'XGBoost']})
CENS = ['C0 Matrícula', 'C1 1º período', 'C2 2º período']
CAB = r'''
 & \multicolumn{2}{c}{\textbf{C0 -- Matrícula}} & \multicolumn{2}{c}{\textbf{C1 -- 1º período}} & \multicolumn{2}{c}{\textbf{C2 -- 2º período}} \\
\textbf{Modelo} & F1 & %s & F1 & %s & F1 & %s \\
\hline'''


def num(x):
    return f'{x:.3f}'.replace('.', ',')


def tabela_cv():
    r = pd.read_csv('resultados_cv.csv')
    g = r.groupby(['Cenário', 'Modelo'])
    m, s = g.mean(), g.std()
    out = [r'''\begin{table}[ht]
\centering
\caption{F1 (média $\pm$ desvio-padrão) e PR-AUC da classe ``em risco'' na validação cruzada estratificada 5$\times$10 (Português). Em negrito, o maior F1 de cada cenário.}
\label{tab:cv}
\resizebox{\textwidth}{!}{%
\begin{tabular}{lcccccc}
\hline''' + CAB % (('PR-AUC',) * 3)]
    melhor = {c: m.loc[c, 'F1'].max() for c in CENS}
    for mod in ORDEM:
        cel = []
        for c in CENS:
            f = m.loc[(c, mod), 'F1']
            txt = f'{num(f)} $\\pm$ {num(s.loc[(c, mod), "F1"])}'
            cel += [r'\textbf{' + txt + '}' if f == melhor[c] else txt, num(m.loc[(c, mod), 'PR-AUC'])]
        out.append(NOMES[mod] + ' & ' + ' & '.join(cel) + r' \\')
    out.append(r'''\hline
\multicolumn{7}{l}{\footnotesize $^\dagger$ C0: \texttt{failures} $\geq 1$; C1: \texttt{G1} $< 10$; C2: \texttt{G2} $< 10$.}
\end{tabular}}
\end{table}''')
    return '\n'.join(out)


def tabela_transf():
    t = pd.read_csv('resultados_transferencia.csv')
    t['Modelo'] = t['Modelo'].str.replace(r' \(.*\)', '', regex=True)
    out = [r'''\begin{table}[ht]
\centering
\caption{Generalização entre disciplinas: treino nos 275 alunos de Português sem sobreposição e teste nos 395 alunos de Matemática.}
\label{tab:transf}
\small
\begin{tabular}{lcccccc}
\hline''' + CAB % (('ROC-AUC',) * 3)]
    for mod in ORDEM[1:]:
        cel = []
        for c in CENS:
            row = t[(t['Cenário'] == c) & (t['Modelo'] == mod)].iloc[0]
            cel += [num(row['F1']), num(row['ROC-AUC'])]
        out.append(NOMES[mod] + ' & ' + ' & '.join(cel) + r' \\')
    out.append('\\hline\n\\end{tabular}\n\\end{table}')
    return '\n'.join(out)


os.makedirs('../artigo', exist_ok=True)
for arquivo, tabela in [('tab_cv.tex', tabela_cv()), ('tab_transf.tex', tabela_transf())]:
    with open(f'../artigo/{arquivo}', 'w', encoding='utf-8') as f:
        f.write('% Gerado por codigo/gerar_tabelas.py\n' + tabela + '\n')
print('ok')
