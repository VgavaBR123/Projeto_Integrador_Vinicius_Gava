# Predição precoce de estudantes em risco de reprovação

Estudo piloto do **Projeto Integrador** da Especialização em Ciência de Dados (UTFPR).
Autor: Vinicius Gava de Oliveira.

[![Abrir no Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/VgavaBR123/Projeto_Integrador_Vinicius_Gava/blob/main/projeto_integrador.ipynb)

## Pergunta

Quão cedo, ao longo do ano letivo, é possível identificar o aluno em risco de reprovação? E modelos de aprendizado de máquina superam regras simples nessa tarefa?

## Dados

Base [Student Performance](https://archive.ics.uci.edu/dataset/320/student+performance) da UCI (Cortez & Silva, 2008), licença CC BY 4.0. Uma cópia está em `data/`, e o notebook baixa a base sozinho quando a pasta não existe.

- **Português:** 649 alunos, base principal.
- **Matemática:** 395 alunos, usada no teste de generalização.
- **Alvo:** em risco = nota final `G3 < 10`.

## Desenho do experimento

| Cenário | Atributos |
|---|---|
| C0 – Matrícula | perfil demográfico, social e escolar (sem notas) |
| C1 – 1º período | C0 + `G1` |
| C2 – 2º período | C0 + `G1` + `G2` |

- **Modelos:**
  - classificador trivial;
  - regra fixa (`failures ≥ 1`, `G1 < 10`, `G2 < 10`);
  - Regressão Logística, Random Forest e XGBoost, cada um com o limiar padrão e com o limiar ajustado por validação interna.
- **Avaliação:** validação cruzada estratificada 5×10, com F1 da classe "em risco" como métrica principal, além de recall, precisão, ROC-AUC e PR-AUC. O teste de Wilcoxon é pareado.
- **Contra vazamento de dados:**
  - `absences` fica excluída, porque é o total do ano;
  - o pré-processamento fica dentro do `Pipeline`;
  - no teste Português → Matemática, o treino usa só os alunos de Português que não aparecem na base de Matemática.
- **Explicabilidade:** SHAP no XGBoost.

## Principais resultados (F1 da classe "em risco", média de 50 dobras)

| Modelo | C0 | C1 | C2 |
|---|---|---|---|
| Regra fixa | 0,489 | **0,685** | 0,727 |
| Regressão Logística | 0,476 | 0,661 | 0,719 |
| Random Forest + limiar | **0,513** | 0,682 | 0,762 |
| XGBoost | 0,479 | 0,678 | **0,765** |

- **Matrícula (C0):** o Random Forest com limiar ajustado supera a regra só por pequena margem (+0,024 no F1; p = 0,010).
- **1º período (C1):** a regra `G1 < 10` empata com os modelos no F1. Mesmo assim, os modelos ordenam os alunos muito melhor (PR-AUC de 0,72 contra 0,52).
- **2º período (C2):** os modelos baseados em árvores superam a regra (XGBoost +0,038 no F1; p = 1,1×10⁻⁵).
- **Português → Matemática:** a regra fixa tem o maior F1 nos três cenários, e na matrícula nenhum método passa de ROC-AUC 0,65.

## Artigo e vídeo

- **Artigo:** fonte LaTeX em `artigo/` (template SBC). Para compilar, envie a pasta ao Overleaf.
- **Vídeo da apresentação:** [Google Drive](https://drive.google.com/file/d/1xRSiMfqD9zY1W3hkuzaHOTYFEo9-n2rg/view?usp=drivesdk)

## Arquivos

| Arquivo | Conteúdo |
|---|---|
| `projeto_integrador.ipynb` | notebook completo, já executado |
| `build_notebook.py` | gera o notebook (fonte do código) |
| `gerar_tabelas.py` | gera as tabelas LaTeX do artigo a partir dos CSVs |
| `resultados_cv.csv`, `resultados_transferencia.csv`, `resumo_cv.csv` | resultados |
| `figuras/` | figuras usadas no artigo |
| `artigo/` | fonte LaTeX do artigo, com as tabelas geradas e cópia das figuras |
| `data/` | cópia da base da UCI |

## Como reproduzir

Testado com Python 3.12.

```bash
pip install -r requirements.txt
python build_notebook.py
jupyter nbconvert --to notebook --execute --inplace projeto_integrador.ipynb   # ~20 min na CPU
python gerar_tabelas.py
```

O resultado do XGBoost muda com o número de threads. Por isso, o código fixa `n_jobs=16` e o `requirements.txt` limita o XGBoost a `>=3.3,<3.5`. Assim, os números saem iguais aos do artigo em qualquer máquina.
