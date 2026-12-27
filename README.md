<div align="center">

# Teoria da Decisão & Modelagem Preditiva de Loterias

**Inferência Bayesiana · Teoria da Decisão Estatística · Aprendizado de Máquina · Causalidade**

Modelagem probabilística e auditoria empírica para **Mega-Sena**, **Lotofácil** e **Quina**, fundamentada em *Inferência Bayesiana: Notas de Aula* (**Esteves, Izbicki & Stern**) e *Aprendizado de máquina: uma abordagem estatística* (**Izbicki & Santos**).

<p>
  <a href="mega_sena_models.py"><img alt="Python 3.10+" src="https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white" /></a>
  <a href="#catalogo"><img alt="43 Métodos Analíticos" src="https://img.shields.io/badge/M%C3%A9todos%20Anal%C3%ADticos-43%20(47%20entradas)-0A7E8C" /></a>
  <a href="notebooks/megasena.ipynb"><img alt="Mega-Sena 3099" src="https://img.shields.io/badge/Mega--Sena-Concurso%203099-1D4ED8" /></a>
  <a href="notebooks/lotofacil.ipynb"><img alt="Lotofácil 3863" src="https://img.shields.io/badge/Lotof%C3%A1cil-Concurso%203863-15803D" /></a>
  <a href="notebooks/quina.ipynb"><img alt="Quina 7195" src="https://img.shields.io/badge/Quina-Concurso%207195-7E22CE" /></a>
  <a href="#mega-virada"><img alt="Mega da Virada 3100" src="https://img.shields.io/badge/Mega%20da%20Virada-Concurso%203100-D97706" /></a>
</p>

<p>
  <a href="notebooks/megasena.ipynb"><b>Notebook Mega-Sena</b></a> ·
  <a href="notebooks/lotofacil.ipynb"><b>Notebook Lotofácil</b></a> ·
  <a href="notebooks/quina.ipynb"><b>Notebook Quina</b></a> ·
  <a href="mega_sena_models.py"><b>Motor Python</b></a> ·
  <a href="metodo_39_nobre_stephens.py"><b>Método 39</b></a> ·
  <a href="excel/historico_acertos_modelos.xlsx"><b>Histórico Excel</b></a>
</p>

</div>

---

## Navegação Rápida

| Seção | Conteúdo |
| :--- | :--- |
| [Especial: Mega-Sena da Virada (3100)](#mega-virada) | Parâmetros oficiais, principais jogos gerados e validação estrutural TCL |
| [Painéis Decisórios & Avaliações](#paineis) | Visualização direta de dashboards, ranking hipergeométrico e mapas de acertos |
| [Histórico Consolidado](#historico) | Planilhas auditáveis (`xlsx`/`csv`) e comparativo de premiações |
| [Metodologia & Teoria da Decisão](#metodologia) | Formulação de Wald (1950), *Bayesian Model Averaging* e fundamentação teórica |
| [Catálogo dos 43 Métodos](#catalogo) | Tabela completa (Métodos 1–43), famílias híbridas, ensembles e comparativo `M=50` vs `M=100` |
| [Estrutura do Repositório](#estrutura) | Organização de dados, gráficos, notebooks, scripts e testes |
| [Execução Local & Testes](#execucao) | Como abrir notebooks, sincronizar código via AST e rodar `pytest` |
| [Referências Bibliográficas](#referencias) | Literatura base em Inferência Bayesiana, ML, Combinatória e Causalidade |

---

<a id="mega-virada"></a>

## 🎆 Especial: Mega-Sena da Virada — Concurso 3100

| Parâmetro Oficial | Valor |
| :--- | :--- |
| **Concurso Especial** | **3100 (Mega-Sena da Virada)** |
| **Data e Horário do Sorteio** | **01/01/2027 às 11h00 (horário de Brasília)** — Espaço da Sorte (SP) |
| **Prazo para Apostas** | **31/12/2026 até 22h00 (horário de Brasília)** |
| **Base Histórica Utilizada** | Mega-Sena até **3099** · Lotofácil até **3863** · Quina até **7195** |

### Principais Jogos Gerados para o Concurso 3100 (Base até 3099)

| Estratégia / Modelo | Dezenas | Soma | Pares |
| :--- | :---: | :---: | :---: |
| **Decisão Ótima de Bayes (Consenso Multi-modelo)** | `05 · 10 · 27 · 30 · 37 · 43` | 152 | 2 |
| **Método 43 — Lottery Ticket Hypothesis (IMP)** | `05 · 21 · 31 · 38 · 39 · 60` | 194 | 2 |
| **Método 42 — Ensemble Heterogêneo de Gianella** | `06 · 10 · 27 · 37 · 38 · 43` | 161 | 3 |
| **Método 41 — Ensemble Gianella + Bayes Global** | `05 · 10 · 35 · 37 · 42 · 53` | 182 | 2 |
| **Método 40 — Ensemble Gianella (Geometria Acaso)** | `05 · 10 · 35 · 37 · 43 · 53` | 183 | 1 |
| **Método 39 — Causal Propensão (Nobre-Stephens)** | `10 · 30 · 33 · 36 · 37 · 44` | 190 | 4 |
| **Método 38 — Super-Comitê de Elite (M=100)** | `05 · 10 · 32 · 34 · 49 · 53` | 183 | 3 |
| **Método 37 — Comitê de Gianella (M=100)** | `06 · 10 · 17 · 37 · 38 · 43` | 151 | 3 |
| **Método 36 — Comitê Profundo Multi-Família (M=100)** | `10 · 14 · 17 · 27 · 30 · 43` | 141 | 3 |
| **Método 35 — Meta-Comitê Pré-Treinado (M=100)** | `10 · 14 · 17 · 27 · 30 · 43` | 141 | 3 |
| **Método 34 — Dual Logit Gradient Boosting** | `10 · 11 · 27 · 38 · 46 · 56` | 188 | 4 |
| **Método 33 — Bagged Logit Gradient Boosting** | `10 · 27 · 37 · 38 · 46 · 53` | 211 | 3 |
| **Método 5 — Gianella + Bayes Global** | `05 · 10 · 33 · 37 · 43 · 53` | 181 | 1 |
| **Método 4 — Geometria do Acaso (Gianella)** | `05 · 10 · 33 · 37 · 43 · 53` | 181 | 1 |
| **Método 3 — Bayesiano Conjugado Global** | `05 · 10 · 27 · 33 · 37 · 53` | 165 | 1 |
| **Método 2 — Machine Learning Multi-label** | `10 · 11 · 12 · 16 · 25 · 43` | 117 | 3 |
| **Método 1 — Estatístico Balanceado** | `05 · 06 · 10 · 15 · 27 · 56` | 119 | 3 |

> **Validação estrutural do Método 39 (Nobre-Stephens):** Soma = `190` (faixa central TCL `(128.21, 237.79)`, válido = `True`) · Pares = `4` (faixa esperada `(2, 4)`, válido = `True`).
>
> O código-fonte completo de implementação de todos os **43 métodos** — com **Explicação**, **Origem** e **Definição** formatadas em cartões navegáveis — é gerado automaticamente via AST por [`scripts/sync_notebooks_code.py`](scripts/sync_notebooks_code.py) no apêndice técnico dos 3 notebooks ([`megasena.ipynb`](notebooks/megasena.ipynb), [`lotofacil.ipynb`](notebooks/lotofacil.ipynb) e [`quina.ipynb`](notebooks/quina.ipynb)).

---

<a id="paineis"></a>

## 📊 Painéis Decisórios & Avaliações Empíricas

Os painéis gerados pelos notebooks estão organizados lado a lado para leitura direta no GitHub, sem necessidade de clonar o repositório:

1. **Painel Decisório & Bilhete Oficial (A):** Decisão Ótima de Bayes (consenso), ranking de votos, probabilidades a posteriori (IC 95%) e gabarito diofantino de Gianella.
2. **Ranking & Distribuição Hipergeométrica (C):** Assertividade de cada modelo comparada à esperança teórica $\mathbb{E}[X]$ e às faixas oficiais de premiação da Caixa.
3. **Avaliação Empírica (B):** Dezenas preditas vs. resultado sorteado em validação retroativa estrita (*Zero Lookahead Bias*).

### 🟢 1. Lotofácil (Base até concurso 3863)

<table>
  <thead>
    <tr>
      <th width="50%">(A) Painel Decisório &amp; Bilhete Oficial</th>
      <th width="50%">(C) Ranking &amp; Distribuição Hipergeométrica</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td><img src="graficos/lotofacil_dashboard_decisao.png" alt="Painel Decisório - Lotofácil" width="100%" /></td>
      <td><img src="graficos/lotofacil_ranking_performance.png" alt="Ranking e Distribuição Estatística - Lotofácil" width="100%" /></td>
    </tr>
    <tr>
      <th colspan="2">(B) Avaliação Empírica: Estimativas dos Modelos vs. Resultado Oficial</th>
    </tr>
    <tr>
      <td colspan="2"><img src="graficos/lotofacil_avaliacao_acertos_erros.png" alt="Avaliação de Acertos e Erros - Lotofácil" width="100%" /></td>
    </tr>
  </tbody>
</table>

### 🔵 2. Mega-Sena (Base até concurso 3099)

<table>
  <thead>
    <tr>
      <th width="50%">(A) Painel Decisório &amp; Bilhete Oficial</th>
      <th width="50%">(C) Ranking &amp; Distribuição Hipergeométrica</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td><img src="graficos/mega_sena_dashboard_decisao.png" alt="Painel Decisório - Mega-Sena" width="100%" /></td>
      <td><img src="graficos/mega_sena_ranking_performance.png" alt="Ranking e Distribuição Estatística - Mega-Sena" width="100%" /></td>
    </tr>
    <tr>
      <th colspan="2">(B) Avaliação Empírica: Estimativas dos Modelos vs. Resultado Oficial</th>
    </tr>
    <tr>
      <td colspan="2"><img src="graficos/mega_sena_avaliacao_acertos_erros.png" alt="Avaliação de Acertos e Erros - Mega-Sena" width="100%" /></td>
    </tr>
  </tbody>
</table>

### 🟣 3. Quina (Base até concurso 7195)

<table>
  <thead>
    <tr>
      <th width="50%">(A) Painel Decisório &amp; Bilhete Oficial</th>
      <th width="50%">(C) Ranking &amp; Distribuição Hipergeométrica</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td><img src="graficos/quina_dashboard_decisao.png" alt="Painel Decisório - Quina" width="100%" /></td>
      <td><img src="graficos/quina_ranking_performance.png" alt="Ranking e Distribuição Estatística - Quina" width="100%" /></td>
    </tr>
    <tr>
      <th colspan="2">(B) Avaliação Empírica: Estimativas dos Modelos vs. Resultado Oficial</th>
    </tr>
    <tr>
      <td colspan="2"><img src="graficos/quina_avaliacao_acertos_erros.png" alt="Avaliação de Acertos e Erros - Quina" width="100%" /></td>
    </tr>
  </tbody>
</table>

<details>
<summary><b>Ver comparativo de premiações (últimos 20 jogos) e snapshots do monitor walk-forward</b></summary>

<br />

#### Comparativo de Premiações (Últimos 20 Jogos)

![Comparativo de Premiações - Últimos 20 Jogos](graficos/comparativo_premiacoes_20_jogos.png)

#### Snapshots Históricos do Monitor Walk-Forward

> Relatórios gerados em **06/10/2026** sobre janelas de 25 concursos (Mega-Sena `3042–3066`, Lotofácil `3772–3796`, Quina `7110–7134`).

| Lotofácil ([relatório](graficos/relatorio_monitor_lotofacil.md)) | Mega-Sena ([relatório](graficos/relatorio_monitor_megasena.md)) | Quina ([relatório](graficos/relatorio_monitor_quina.md)) |
| :---: | :---: | :---: |
| <img src="graficos/monitor_comparativo_lotofacil.png" alt="Monitor Lotofácil" width="100%" /> | <img src="graficos/monitor_comparativo_megasena.png" alt="Monitor Mega-Sena" width="100%" /> | <img src="graficos/monitor_comparativo_quina.png" alt="Monitor Quina" width="100%" /> |

</details>

---

<a id="historico"></a>

## 📋 Histórico Consolidado de Acertos dos Modelos

Registro contínuo e auditável do desempenho retroativo frente aos resultados oficiais da Caixa Econômica Federal (*Walk-Forward Validation* estrito sem viés de antecipação):

| Artefato | Descrição |
| :--- | :--- |
| [`excel/historico_acertos_modelos.xlsx`](excel/historico_acertos_modelos.xlsx) | Planilha consolidada com acertos, taxa de aproveitamento (%) e faixas de premiação |
| [`excel/historico_acertos_modelos.csv`](excel/historico_acertos_modelos.csv) | Versão tabular em texto plano para análise programática |
| [`graficos/comparativo_premiacoes_20_jogos.png`](graficos/comparativo_premiacoes_20_jogos.png) | Painel comparativo de premiações oficiais nos últimos 20 concursos |

---

<a id="metodologia"></a>

## 🧠 Metodologia e Fundamentação em Teoria da Decisão

Sob a formulação formal da Teoria da Decisão Estatística (*Abraham Wald, 1950*), a escolha ótima sob incerteza estocástica severa corresponde à alternativa $d^*$ que maximiza a utilidade esperada em relação à distribuição preditiva a posteriori:

$$d^* = \arg\max_{d \in \mathcal{D}} \mathbb{E}_{\theta \mid \mathcal{D}}[U(d, \theta)]$$

Ao ponderar as probabilidades a posteriori de múltiplos estimadores complementares, o consenso atua como uma aproximação de *Bayesian Model Averaging (BMA)*:

- **Filtro de ruído estocástico:** atenua flutuações idiossincráticas e sobreajustes de curto prazo presentes em modelos individuais.
- **Redução de variância:** prioriza dezenas com maior concordância inter-modelo frente à esperança combinatória teórica $\mathbb{E}[X]$.
- **Prioris conjugadas neutras Beta-Binomial:** calibradas pela probabilidade teórica de cada loteria — Mega-Sena ($6/60 = 0.10$): $\text{Beta}(1, 9)$ · Lotofácil ($15/25 = 0.60$): $\text{Beta}(6, 4)$ · Quina ($5/80 = 0.0625$): $\text{Beta}(1, 15)$.

---

<a id="catalogo"></a>

## 🗂️ Catálogo Completo dos 43 Métodos Analíticos

Cada notebook executa e compara **43 métodos numerados** (**47 entradas** em `predictions`, incluindo as 3 sub-estratégias do Método 1, as 2 variantes do Método 3 e a entrada de consenso `Decisao Otima de Bayes (Consenso)`).

| # | Método | Família | Implementação Principal | Resumo |
| :---: | :--- | :--- | :--- | :--- |
| **1** | Estatístico Balanceado / Atrasadas / Momentum | Base | `FrequencyDelayModel` | Frequência com decaimento exponencial ($h=100$) e atraso relativo $R_i$ |
| **2** | Machine Learning Multi-label Calibrado | Base | `MultiLabelMLModel` | *Binary Relevance* com Regressão Logística $L_2$ e janelas móveis |
| **3** | Bayesiano Conjugado Global & Dinâmico Adaptativo | Base | `BayesianDecisionModel` | Atualização Beta-Binomial neutra (estática e exponencial, meia-vida $\tau = 150$) |
| **4** | A Geometria do Acaso (Gianella) | Base | `GianellaColorTemplateModel` | Partições diofantinas de cores com probabilidade hipergeométrica |
| **5** | Gianella + Bayes Global | Híbrido | `predict_gianella_bayes_global` | Gabarito ótimo de Gianella preenchido pela posteriori global |
| **6** | Gianella + Bayes Adaptativo | Híbrido | `predict_gianella_bayes_adaptive` | Gabarito de Gianella + posteriori dinâmica (meia-vida $\tau = 150$) |
| **7** | Gianella + Melhor Decisão de Bayes | Híbrido | `predict_gianella_best_bayes_decision` | Gabarito de Gianella + consenso bayesiano guloso |
| **8** | Gianella + Regressão Logística | Híbrido | `predict_gianella_logistic_regression` | Gabarito de Gianella + probabilidades calibradas de ML |
| **9** | Gianella + Freq/Atraso (Momentum) | Híbrido | `predict_gianella_momentum` | Gabarito de Gianella + frequência ponderada recente |
| **10** | Gianella + Freq/Atraso (Balanceado) | Híbrido | `predict_gianella_balanced` | Gabarito de Gianella + escore composto frequência/atraso |
| **11** | Melhor Decisão de Bayes + Regressão Logística | Híbrido | `predict_best_bayes_logistic_regression` | *Linear Opinion Pool* (50% consenso + 50% ML) |
| **12** | Melhor Decisão de Bayes + Freq/Atraso (Momentum) | Híbrido | `predict_best_bayes_momentum` | Combinação linear do consenso com momentum recente |
| **13** | Melhor Decisão de Bayes + Freq/Atraso (Balanceado) | Híbrido | `predict_best_bayes_balanced` | Consenso decisório integrado ao escore balanceado |
| **14** | Bayes Global + Regressão Logística | Híbrido | `predict_bayes_global_logistic_regression` | Posteriori Beta-Binomial estática + ML supervisionado |
| **15** | Bayes Global + Freq/Atraso (Momentum) | Híbrido | `predict_bayes_global_momentum` | Posteriori global + momentum temporal |
| **16** | Bayes Global + Freq/Atraso (Balanceado) | Híbrido | `predict_bayes_global_balanced` | Posteriori global + equilíbrio frequência/atraso |
| **17** | Bayes Adaptativo + Regressão Logística | Híbrido | `predict_bayes_adaptive_logistic_regression` | Posteriori dinâmica + probabilidades calibradas de ML |
| **18** | Bayes Adaptativo + Freq/Atraso (Momentum) | Híbrido | `predict_bayes_adaptive_momentum` | Posteriori adaptativa + taxa recente de sorteios |
| **19** | Bayes Adaptativo + Freq/Atraso (Balanceado) | Híbrido | `predict_bayes_adaptive_balanced` | Posteriori adaptativa + escore balanceado |
| **20** | Bagging (*Bootstrap Aggregating*) | Ensemble | `LotteryBaggingModel` | Réplicas com reposição e agregação *soft/hard voting* |
| **21** | Pasting (*Non-replacement Aggregating*) | Ensemble | `LotteryPastingModel` | Subamostragem estocástica sem reposição (*Breiman, 1999*) |
| **22** | AdaBoost (*Adaptive Boosting*) | Ensemble | `LotteryAdaBoostModel` | Reponderação sequencial pelo erro (*Freund & Schapire, 1997*) |
| **23** | Gradient Boosting (*Residual Boosting*) | Ensemble | `LotteryGradientBoostingModel` | Correção sequencial de resíduos com *shrinkage* $\eta$ |
| **24** | Stochastic Gradient Boosting | Ensemble | `LotteryStochasticGradientBoostingModel` | Boosting em subamostra aleatória (*Friedman, 2002*) |
| **25** | Logit Gradient Boosting (*Binomial Deviance*) | Ensemble | `LotteryLogitGradientBoostingModel` | Boosting no espaço de logits com passos de Newton-Raphson |
| **26** | Residual Cycling Gradient Boosting | Ensemble | `LotteryResidualCyclingGradientBoostingModel` | Cicla M2 → M4 → M1 → M3 para correção residual |
| **27** | Stacking (*Blender Ridge L2*) | Ensemble | `LotteryStackingModel` | Meta-aprendiz Ridge $L_2$ em *holdout* (*Wolpert, 1992*) |
| **28** | Momentum Multi-Janela com Bootstrap | Ensemble | `LotteryMomentumEnsembleModel` | Combina múltiplas meias-vidas $\lambda$ sob bootstrap |
| **29** | Balanceado Multi-Escala com Bootstrap | Ensemble | `LotteryBalancedEnsembleModel` | Varia $\alpha$ e meias-vidas sob amostragem bootstrap |
| **30** | Batch Gradient Descent | Ensemble | `LotteryBatchGDEnsembleModel` | Gradiente exato da log-loss com projeção no simplex |
| **31** | Mini-Batch Gradient Descent | Ensemble | `LotteryMiniBatchGDEnsembleModel` | Atualização de pesos por blocos temporais compactos |
| **32** | Stochastic Gradient Descent (SGD) | Ensemble | `LotteryStochasticGDEnsembleModel` | Atualização concurso a concurso com decaimento $\eta_t = \eta_0 / (1 + \lambda t)$ |
| **33** | Bagged Logit Gradient Boosting | Meta-Ensemble | `LotteryBaggedLogitGBEnsembleModel` | Comitê $M=10$ de estimadores Logit GB via bootstrap |
| **34** | Dual Logit Gradient Boosting | Meta-Ensemble | `LotteryDualLogitGBEnsembleModel` | Fusão convexa base ($w=0.45$) + bagged ($1-w=0.55$) |
| **35** | Meta-Comitê Pré-Treinado (`M=100`) | Meta-Comitê | `LotteryPretrainedMetaCommitteeModel` | *Random Subspace* (65%) + Dirichlet/OOB sobre 15 ensembles |
| **36** | Comitê Profundo Multi-Família (`M=100`) | Meta-Comitê | `LotteryDeepEnsembleCommitteeModel` | Re-estima $M=100$ modelos em 6 famílias com peso OOB |
| **37** | Comitê de Gianella (`M=100`) | Meta-Comitê | `LotteryGianellaCommitteeModel` | Top-3 gabaritos diofantinos + *shrinkage* + filtros TCL/paridade |
| **38** | Super-Comitê de Elite (`M=100`) | Meta-Comitê | `LotteryEliteCommitteeModel` | *Mixture of Experts* seletiva (M22, M2, M11, M32, M35, M37) |
| **39** | Causal Propensão (*Nobre-Stephens*) | Causal | `LotteryCausalPropensityModel` | *Cutting feedback* + *Bayesian Bootstrap* de Dirichlet + TCL |
| **40** | Ensemble Gianella (Geometria do Acaso — Base M4) | Ensemble | `LotteryGianellaGeometryEnsembleModel` | *Bootstrap* + distribuição multi-gabarito diofantina (`M=50`) |
| **41** | Ensemble Gianella + Bayes Global (Base M5) | Ensemble | `LotteryGianellaBayesGlobalEnsembleModel` | *Bayesian Bootstrap* de Dirichlet + posteriori Beta-Binomial + multi-gabarito (`M=50`) |
| **42** | Ensemble Heterogêneo de Gianella (Multi-Família) | Meta-Ensemble | `LotteryGianellaHeterogeneousEnsembleModel` | Projeta 12 famílias distintas (`Gianella ∘ Método_i`) + consenso + filtro TCL/paridade |
| **43** | Lottery Ticket Hypothesis (IMP + Weight Rewinding) | Neural / Poda | `LotteryTicketHypothesisModel` | MLP multi-label NumPy com poda iterativa por magnitude e *weight rewinding* (*Frankle & Carbin, 2019*); esparsidade ~82% |

<details>
<summary><b>Detalhes de validação empírica: Padronização em <code>M=100</code> (300 concursos + 10 sementes)</b></summary>

<br />

- **Acurácia fora da amostra (`M=50` vs `M=100`):** Nos últimos 300 concursos oficiais (100 Mega-Sena + 100 Lotofácil + 100 Quina; `window_train=600`), os acertos médios foram estatisticamente indistinguíveis (`3,2800` vs `3,2700`, $p=0{,}317$ no Meta-Comitê; `3,2333` vs `3,2500`, $p=0{,}446$ no Comitê Profundo; concursos premiados `18 vs 15` e `11 vs 15`).
- **Estabilidade & Reprodutibilidade:** Em 10 sementes sobre toda a série histórica (`3083` Mega-Sena, `3824` Lotofácil, `7162` Quina), **`M=100` reduziu o erro padrão Monte Carlo (`SE`) em ~28–29%** ($\approx 1/\sqrt{2}$: `0,0103→0,0074`, `0,0095→0,0068`, `0,0122→0,0088` no Meta-Comitê; `0,0326→0,0230`, `0,0349→0,0248`, `0,0319→0,0225` no Comitê Profundo), elevou a convergência Jaccard até `0,957–1,000` e aumentou a reprodutibilidade exata inter-semente (`15,6%→22,2%`, `80,0%→100,0%`, `48,9%→64,4%` no Meta-Comitê; `2,2%→8,9%` e `4,4%→8,9%` em Mega-Sena/Quina no Comitê Profundo).
- **Custo computacional:** Acréscimo mínimo no Meta-Comitê (`0,157s→0,190s` na Mega-Sena; `0,204s→0,235s` na Quina) e aceitável no Comitê Profundo (`2,51s–7,91s`). Os Métodos 35 e 36 permanecem padronizados em **`M=100`**, mantendo `n_committees=50` e `compare_committee_sizes` disponíveis via API.
- **Escalonamento de ensembles base (`M=50` vs `M=100`):** Sem ganho estatisticamente significativo (`Scaled_StochGB` $p=0{,}486$, `Scaled_LogitGB` $p=0{,}655$, `Scaled_Momentum` $p=0{,}857$, `Scaled_Balanced` $p=0{,}639$).
- **Auditoria do Método 38 (200 concursos / 600 sorteios):** 1º lugar absoluto em premiações na Quina (9 bilhetes premiados, 4,5%, +2,4% de lift sobre a esperança teórica), 21 premiações na Lotofácil (100% aderência ao TCL) e 110 acertos na Mega-Sena.
- **Auditoria do Método 39 (Lotofácil, 3635–3834):** 22 bilhetes premiados (11,0%), pico de 13 acertos, média de 9,09 acertos e 100% de aderência estrutural ao TCL.

</details>

---

<a id="estrutura"></a>

## 📁 Estrutura do Repositório

```text
decision/
├── excel/                              # Bases históricas oficiais (.xlsx e .csv)
│   ├── mega_sena_asloterias_ate_concurso_3099_sorteio.{xlsx,csv}
│   ├── loto_facil_asloterias_ate_concurso_3863_sorteio.{xlsx,csv}
│   ├── quina_asloterias_ate_concurso_7195_sorteio.{xlsx,csv}
│   └── historico_acertos_modelos.{xlsx,csv}
├── graficos/                           # Painéis decisórios, rankings e relatórios (.png / .md)
│   ├── {lotofacil,mega_sena,quina}_dashboard_decisao.png
│   ├── {lotofacil,mega_sena,quina}_ranking_performance.png
│   ├── {lotofacil,mega_sena,quina}_avaliacao_acertos_erros.png
│   ├── comparativo_premiacoes_20_jogos.png
│   ├── monitor_comparativo_{lotofacil,megasena,quina}.png
│   └── relatorio_monitor_{lotofacil,megasena,quina}.md
├── notebooks/                          # Notebooks pré-executados + apêndice AST dos 43 métodos
│   ├── megasena.ipynb                  # Mega-Sena (60 dezenas, 6 sorteadas) + Especial Virada 3100
│   ├── lotofacil.ipynb                 # Lotofácil (25 dezenas, 15 sorteadas)
│   └── quina.ipynb                     # Quina (80 dezenas, 5 sorteadas)
├── scripts/                            # Automação local e gerador AST versionado
│   └── sync_notebooks_code.py          # Injeta código + cartões Explicação/Origem/Definição
├── tests/                              # Suíte automatizada de testes (pytest)
│   ├── test_lottery_models.py
│   └── test_backtest_monitor.py
├── mega_sena_models.py                 # Motor analítico unificado (Métodos 1 a 43)
└── metodo_39_nobre_stephens.py         # Script dedicado do Método 39 (Nobre-Stephens)
```

---

<a id="execucao"></a>

## 🚀 Como Executar Localmente

```bash
# 1. Abrir os notebooks pré-executados no Jupyter
jupyter notebook notebooks/

# 2. Sincronizar (ou checar) o apêndice técnico AST nos 3 notebooks
python scripts/sync_notebooks_code.py
python scripts/sync_notebooks_code.py --check

# 3. Executar a suíte de testes automatizados
pytest tests/
```

---

<a id="referencias"></a>

## 📚 Referências Bibliográficas

- **ESTEVES, L. G.; IZBICKI, R.; STERN, R. B.** *Inferência Bayesiana: Notas de Aula*. IME-USP / UFSCar.
- **IZBICKI, R.; SANTOS, T. M.** *Aprendizado de máquina: uma abordagem estatística*. 1. ed. 2020.
- **DEGROOT, M. H.** *Optimal Statistical Decisions*. John Wiley & Sons, 1970.
- **GIANELLA, R.** *The Geometry of Chance: Lotto Numbers Follow a Predicted Pattern*. Revista Brasileira de Biometria, v. 31, n. 4, p. 582–597, 2013.
- **GÉRON, A.** *Hands-On Machine Learning with Scikit-Learn, Keras, and TensorFlow*. 2. ed. O'Reilly, 2019. Cap. 4 e Cap. 7.
- **FRIEDMAN, J. H.** *Greedy Function Approximation: A Gradient Boosting Machine*. The Annals of Statistics, v. 29, n. 5, p. 1189–1232, 2001.
- **FRIEDMAN, J. H.** *Stochastic Gradient Boosting*. Computational Statistics & Data Analysis, v. 38, n. 4, p. 367–378, 2002.
- **BREIMAN, L.** *Bagging Predictors*. Machine Learning, v. 24, n. 2, p. 123–140, 1996.
- **BREIMAN, L.** *Pasting Small Votes for Classification in Large Databases and On-Line*. Machine Learning, v. 36, p. 85–103, 1999.
- **WOLPERT, D. H.** *Stacked Generalization*. Neural Networks, v. 5, n. 2, p. 241–259, 1992.
- **STEPHENS, D. A.; NOBRE, W. S.; MOODIE, E. E. M.; SCHMIDT, A. M.** *Causal Inference Under Mis-Specification: Adjustment Based on the Propensity Score*. Bayesian Analysis, v. 18, n. 2, p. 639–694, 2023.
- **NOBRE, W. S.** *A Bayesian View on Causal Inference for Observational Data*. Tese (Doutorado), UFRJ, 2021.
- **FRANKLE, J.; CARBIN, M.** *The Lottery Ticket Hypothesis: Finding Sparse, Trainable Neural Networks*. ICLR, 2019. (*arXiv:1803.03635*).

---

<div align="center">
<sub>Projeto com finalidade estritamente educacional, estatística e analítica. Loterias são fenômenos estocásticos independentes; nenhum modelo garante retorno financeiro.</sub>
</div>
