"""
scripts/sync_notebooks_code.py
==============================
Gerador AST idempotente que mantém `mega_sena_models.py` e
`metodo_39_nobre_stephens.py` como fonte única de verdade e injeta/atualiza
células organizadas com o código-fonte de implementação de cada método nos
notebooks (`megasena.ipynb`, `lotofacil.ipynb`, `quina.ipynb`).

Também aplica correções pontuais de manutenção:
- Remove imports duplicados e adiciona imports ausentes na célula de setup.
- Atualiza o comentário desatualizado na célula de consenso (42 métodos / 46 entradas).
- Mantém uma seção dedicada à Mega-Sena da Virada (Concurso 3100) em `megasena.ipynb`.

Uso:
  python scripts/sync_notebooks_code.py            # Atualiza os 3 notebooks
  python scripts/sync_notebooks_code.py --check    # Apenas verifica se há divergência (exit 1 se houver)
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import re
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

BASE_DIR = Path(__file__).resolve().parent.parent
NOTEBOOKS_DIR = BASE_DIR / "notebooks"
MODELS_FILE = BASE_DIR / "mega_sena_models.py"
METODO39_FILE = BASE_DIR / "metodo_39_nobre_stephens.py"

TARGET_NOTEBOOKS = [
    "megasena.ipynb",
    "lotofacil.ipynb",
    "quina.ipynb",
]

REQUIRED_IMPORTS = [
    "LotteryGianellaCommitteeModel",
    "LotteryEliteCommitteeModel",
    "LotteryCausalPropensityModel",
    "LotteryGianellaGeometryEnsembleModel",
    "LotteryGianellaBayesGlobalEnsembleModel",
    "LotteryGianellaHeterogeneousEnsembleModel",
    "LotteryTicketHypothesisModel",
]

STALE_CONSENSUS_COMMENT = "# Apuração de Consenso entre os 7 Modelos"
UPDATED_CONSENSUS_COMMENT = "# Apuração de Consenso entre os 43 Métodos (47 entradas em predictions)"

GENERATED_META_KEY = "sync_notebooks_code"
VIRADA_META_KEY = "mega_virada_3100"


# Definição explícita dos grupos de implementação exibidos nos notebooks.
# Toda classe, função e constante/alias de topo em `mega_sena_models.py` deve
# pertencer a exatamente um grupo (validado via AST em tempo de execução).
SECTION_SPECS: List[Tuple[str, str, str, List[str]]] = [
    (
        "sec_00_utils",
        "0. Infraestrutura, Configuração & Carregamento de Dados",
        "Constantes de configuração das modalidades (`LOTTERY_CONFIGS`) e funções utilitárias de descoberta, leitura e cálculo de atrasos.",
        [
            "LOTTERY_CONFIGS",
            "detect_lottery_game",
            "find_latest_lottery_file",
            "resolve_filepath",
            "load_lottery_data",
            "load_mega_sena_data",
            "compute_delay_statistics",
        ],
    ),
    (
        "sec_01_m1",
        "1. Método 1 — Estatístico (Frequência, Atraso & Decaimento Temporal)",
        "Implementação completa de `FrequencyDelayModel`.",
        ["FrequencyDelayModel"],
    ),
    (
        "sec_02_m2",
        "2. Método 2 — Machine Learning Multi-label Calibrado",
        "Implementação completa de `MultiLabelMLModel`.",
        ["MultiLabelMLModel"],
    ),
    (
        "sec_03_m3",
        "3. Método 3 — Inferência Bayesiana & Teoria da Decisão",
        "Implementação completa de `BayesianDecisionModel` (conjugada Beta-Binomial e versão adaptativa).",
        ["BayesianDecisionModel"],
    ),
    (
        "sec_04_m4",
        "4. Método 4 — A Geometria do Acaso (Gabaritos de Gianella)",
        "Implementação completa de `GianellaColorTemplateModel`.",
        ["GianellaColorTemplateModel"],
    ),
    (
        "sec_05_m5_m10",
        "5. Métodos 5 a 10 — Híbridos Gianella + Bayes / ML / Frequência",
        "Auxiliares de escala/seleção gulosa, `GianellaBayesHybridModel`, escore de consenso e wrappers `predict_gianella_*`.",
        [
            "_min_max_scale",
            "_select_top_k_greedy",
            "GianellaBayesHybridModel",
            "predict_gianella_bayes_global",
            "predict_gianella_bayes_adaptive",
            "compute_ensemble_consensus_scores",
            "predict_gianella_best_bayes_decision",
            "predict_gianella_logistic_regression",
            "predict_gianella_momentum",
            "predict_gianella_balanced",
        ],
    ),
    (
        "sec_06_m11_m19",
        "6. Métodos 11 a 19 — Híbridos Bayesianos (Global, Adaptativo & Melhor Decisão)",
        "Implementação completa de `BayesianHybridModel` e funções `predict_best_bayes_*`, `predict_bayes_global_*`, `predict_bayes_adaptive_*`.",
        [
            "BayesianHybridModel",
            "predict_best_bayes_logistic_regression",
            "predict_best_bayes_momentum",
            "predict_best_bayes_balanced",
            "predict_bayes_global_logistic_regression",
            "predict_bayes_global_momentum",
            "predict_bayes_global_balanced",
            "predict_bayes_adaptive_logistic_regression",
            "predict_bayes_adaptive_momentum",
            "predict_bayes_adaptive_balanced",
        ],
    ),
    (
        "sec_07_m20_m24",
        "7. Métodos 20 a 24 — Ensembles Clássicos (Bagging, Pasting, AdaBoost & Boosting)",
        "Extrator de escores base e modelos/funções de Bagging, Pasting, AdaBoost, Gradient Boosting e Stochastic Gradient Boosting.",
        [
            "_extract_base_model_scores",
            "LotteryBaggingModel",
            "LotteryPastingModel",
            "LotteryAdaBoostModel",
            "LotteryGradientBoostingModel",
            "LotteryStochasticGradientBoostingModel",
            "predict_bagging",
            "predict_pasting",
            "predict_adaboost",
            "predict_gradient_boosting",
            "predict_stochastic_gradient_boosting",
        ],
    ),
    (
        "sec_08_m25_m27",
        "8. Métodos 25 a 27 — Logit Gradient Boosting, Residual Cycling & Stacking",
        "Implementações de `LotteryLogitGradientBoostingModel`, `LotteryResidualCyclingGradientBoostingModel`, `LotteryStackingModel`, aliases e wrappers.",
        [
            "LotteryLogitGradientBoostingModel",
            "LotteryBinomialDevianceGradientBoostingModel",
            "LotteryResidualCyclingGradientBoostingModel",
            "LotteryStackingModel",
            "predict_logit_gradient_boosting",
            "predict_binomial_deviance_gradient_boosting",
            "predict_residual_cycling_gradient_boosting",
            "predict_stacking",
        ],
    ),
    (
        "sec_09_m28_m32",
        "9. Métodos 28 a 32 — Ensembles Multi-Escala & Gradiente Descendente (Batch, Mini-Batch, SGD)",
        "Implementações de `LotteryMomentumEnsembleModel`, `LotteryBalancedEnsembleModel`, extrator GD e modelos Batch/Mini-Batch/Stochastic GD.",
        [
            "LotteryMomentumEnsembleModel",
            "LotteryBalancedEnsembleModel",
            "_extract_gd_analytical_features",
            "LotteryBatchGDEnsembleModel",
            "LotteryMiniBatchGDEnsembleModel",
            "LotteryStochasticGDEnsembleModel",
            "predict_momentum_ensemble",
            "predict_balanced_ensemble",
            "predict_batch_gd_ensemble",
            "predict_minibatch_gd_ensemble",
            "predict_stochastic_gd_ensemble",
        ],
    ),
    (
        "sec_10_m33_m34",
        "10. Métodos 33 e 34 — Meta-Ensembles Logit Gradient Boosting",
        "Implementações de `LotteryBaggedLogitGBEnsembleModel` e `LotteryDualLogitGBEnsembleModel`, aliases e wrappers.",
        [
            "LotteryBaggedLogitGBEnsembleModel",
            "LotteryMetaLogitGradientBoostingModel",
            "LotteryDualLogitGBEnsembleModel",
            "LotteryHierarchicalLogitGBEnsembleModel",
            "predict_bagged_logit_gb_ensemble",
            "predict_dual_logit_gb_ensemble",
        ],
    ),
    (
        "sec_11_m35_m36",
        "11. Métodos 35 e 36 — Comitês Profundos Pré-Treinados (M=100)",
        "Extrator de sinais de ensembles, `LotteryPretrainedMetaCommitteeModel`, `LotteryDeepEnsembleCommitteeModel`, wrappers e `compare_committee_sizes`.",
        [
            "_extract_trained_ensemble_signals",
            "LotteryPretrainedMetaCommitteeModel",
            "LotterySuperEnsembleCommitteeModel",
            "LotteryDeepEnsembleCommitteeModel",
            "LotteryHighCommitteeBootstrappedMetaModel",
            "predict_pretrained_meta_committee",
            "predict_deep_ensemble_committee",
            "compare_committee_sizes",
        ],
    ),
    (
        "sec_12_m37_m38",
        "12. Métodos 37 e 38 — Comitê de Gianella & Super-Comitê de Elite (M=100)",
        "Implementações de `LotteryGianellaCommitteeModel`, `LotteryEliteCommitteeModel`, aliases e wrappers.",
        [
            "_resolve_gianella_group_size",
            "LotteryGianellaCommitteeModel",
            "LotteryGianellaMetaCommitteeModel",
            "LotteryEliteCommitteeModel",
            "LotterySuperEliteCommitteeModel",
            "LotteryEliteMetaCommitteeModel",
            "predict_gianella_committee",
            "predict_elite_committee",
        ],
    ),
    (
        "sec_13_m39",
        "13. Método 39 — Bayesiano Causal Duplamente Robusto (Nobre-Stephens)",
        "Implementação de `LotteryCausalPropensityModel`, aliases e wrapper `predict_causal_propensity`.",
        [
            "LotteryCausalPropensityModel",
            "LotteryNobreStephensCausalModel",
            "NobreStephensCausalPropensityModel",
            "LotteryCausalCommitteeModel",
            "predict_causal_propensity",
        ],
    ),
    (
        "sec_14_m40_m41",
        "14. Métodos 40, 41 e 42 — Ensembles de Gianella (M4, M5 & Heterogêneo Multi-Família)",
        "Implementações de `_project_scores_onto_gianella_template`, `LotteryGianellaGeometryEnsembleModel`, `LotteryGianellaBayesGlobalEnsembleModel`, `LotteryGianellaHeterogeneousEnsembleModel`, aliases e wrappers.",
        [
            "_project_scores_onto_gianella_template",
            "LotteryGianellaGeometryEnsembleModel",
            "LotteryGianellaEnsembleModel",
            "LotteryGianellaBayesGlobalEnsembleModel",
            "LotteryGianellaBayesEnsembleModel",
            "LotteryGianellaHeterogeneousEnsembleModel",
            "LotteryGianellaHeteroEnsembleModel",
            "predict_gianella_geometry_ensemble",
            "predict_gianella_bayes_global_ensemble",
            "predict_gianella_heterogeneous_ensemble",
        ],
    ),
    (
        "sec_14b_m43_lth",
        "15. Método 43 — Lottery Ticket Hypothesis (IMP + Weight Rewinding)",
        "Implementação de `LotteryTicketHypothesisModel`, alias `LotteryTicketIMPModel` e wrapper `predict_lottery_ticket_hypothesis`.",
        [
            "LotteryTicketHypothesisModel",
            "LotteryTicketIMPModel",
            "predict_lottery_ticket_hypothesis",
        ],
    ),
    (
        "sec_15_orchestrator",
        "16. Orquestrador Consolidado (`run_all_methods` & `run_all_lottery_methods`)",
        "Execução integrada dos 43 métodos numerados (47 entradas em `predictions`), consenso bayesiano e tabela comparativa.",
        [
            "run_all_methods",
            "run_all_lottery_methods",
        ],
    ),
]


# Documentação detalhada (Explicação, Origem e Definição) injetada antes da célula
# de código de cada seção nos 3 notebooks. Todas as referências e linhagens são
# estritamente fundamentadas nos docstrings de `mega_sena_models.py`,
# `metodo_39_nobre_stephens.py` e `README.md`.
SECTION_METHOD_DOCS: Dict[str, str] = {
    "sec_01_m1": "\n".join([
        "#### Método 1 — Estatístico (Frequência Ponderada, Atraso & Decaimento Temporal)",
        "- **Explicação:** Avalia cada dezena combinando sua frequência histórica recente (dando mais peso aos sorteios mais próximos do concurso atual) com o atraso relativo desde sua última aparição. Gera três leituras complementares: **Balanceado** (equilíbrio entre frequência e atraso), **Sub-estratégia Mais Atrasadas (*Overdue*)** e **Sub-estratégia Mais Frequentes Recentes (*Momentum*)**.",
        "- **Origem:** Estatística descritiva e suavização exponencial aplicada a séries históricas de sorteios; implementação própria em `FrequencyDelayModel` (`mega_sena_models.py`).",
        "- **Definição:** Aplica pesos exponenciais $w_t = 2^{-(T - 1 - t)/h}$ para $t = 0, \\dots, T-1$ (meia-vida padrão $h = 100$ concursos) para obter a frequência ponderada $f_{w,i}$, e mede o atraso relativo $R_i = d_i / \\mu_{\\text{gap}, i}$ (atraso atual dividido pelo intervalo médio histórico da dezena $i$). O escore composto padronizado é:",
        "  $$\\text{Score}_i = \\alpha \\cdot Z(f_{w,i}) + (1 - \\alpha) \\cdot Z(R_i)$$",
        "  com $\\alpha = 0.5$ na estratégia **Balanceada**, priorizando $Z(R_i)$ em **Mais Atrasadas** e $Z(f_{w,i})$ em **Momentum**, selecionando as $k$ dezenas de maior escore.",
    ]),
    "sec_02_m2": "\n".join([
        "#### Método 2 — Machine Learning Multi-label Calibrado",
        "- **Explicação:** Trata a previsão do próximo sorteio como um conjunto de problemas binários independentes (um classificador por dezena), estimando a probabilidade calibrada de cada dezena sair usando apenas informações estritamente anteriores ao concurso alvo (*Zero Lookahead Bias*).",
        "- **Origem:** Aprendizado supervisionado estatístico com formulação *Binary Relevance* e regressão logística regularizada $L_2$, fundamentado no livro *Aprendizado de máquina: uma abordagem estatística* (Izbicki & Santos, 2020); implementado em `MultiLabelMLModel`.",
        "- **Definição:** Para cada concurso $t$ e dezena $i$, constrói o vetor de atributos temporais $\\mathbf{x}_{i,t}$ a partir dos dados $\\le t-1$: atraso corrente, frequências em janelas móveis $W \\in [5, 10, 25, 50, 100]$, indicadores de *lag* imediato (`lag 1`, `lag 2`, `lag 3`) e a proporção de dezenas pares do sorteio anterior (normalizada por $6$). Ajusta um modelo logístico $L_2$ por dezena e seleciona as $k$ dezenas de maior probabilidade prevista:",
        "  $$\\hat{p}_i = P(Y_{i,t} = 1 \\mid \\mathbf{x}_{i,t})$$",
    ]),
    "sec_03_m3": "\n".join([
        "#### Método 3 — Inferência Bayesiana & Teoria da Decisão (Global e Dinâmico Adaptativo)",
        "- **Explicação:** Atualiza a crença sobre a probabilidade de sorteio de cada dezena usando o teorema de Bayes e escolhe o bilhete que maximiza a utilidade esperada a posteriori. Disponibiliza duas variantes: **Bayesiano Conjugado Global** (todo o histórico com mesmo peso) e **Bayesiano Dinâmico Adaptativo** (com decaimento temporal exponencial para dar mais peso a sorteios recentes).",
        "- **Origem:** Inferência Bayesiana e Teoria da Decisão Estatística — Esteves, Izbicki & Stern (*Inferência Bayesiana: Notas de Aula*, Capítulos 4 e 6) e DeGroot (1970, *Optimal Statistical Decisions*); implementado em `BayesianDecisionModel`.",
        "- **Definição:** Adota a priori conjugada neutra $\\theta_i \\sim \\text{Beta}(\\alpha_0, \\beta_0)$ calibrada pela probabilidade teórica de cada loteria (`Mega-Sena`: $\\text{Beta}(1, 9)$, `Lotofácil`: $\\text{Beta}(6, 4)$, `Quina`: $\\text{Beta}(1, 15)$) com verossimilhança $X_i \\mid \\theta_i \\sim \\text{Binomial}(n, \\theta_i)$. A posteriori conjugada é:",
        "  $$\\theta_i \\mid X_i = x_i \\sim \\text{Beta}(\\alpha_0 + x_i,\\; \\beta_0 + n - x_i)$$",
        "  com média a posteriori $\\mathbb{E}[\\theta_i \\mid \\text{dados}] = \\frac{\\alpha_0 + x_i}{\\alpha_0 + \\beta_0 + n}$. Na versão **Dinâmica Adaptativa**, contagens e total efetivo são ponderados por decaimento exponencial (ex.: meia-vida $\\tau = 150$). A decisão ótima seleciona as $k$ dezenas que maximizam a utilidade esperada sob aversão/penalização de covariância.",
    ]),
    "sec_04_m4": "\n".join([
        "#### Método 4 — A Geometria do Acaso (Gabaritos de Cores de Gianella)",
        "- **Explicação:** Em vez de avaliar cada dezena apenas de forma isolada, analisa a estrutura combinatória do bilhete inteiro. Divide o volante em grupos regulares de cores e restringe a busca ao **gabarito (template) de distribuição de cores** com maior probabilidade teórica de ocorrência.",
        "- **Origem:** Renato Gianella (2013), *\"The Geometry of Chance: Lotto Numbers Follow a Predicted Pattern\"* (*Revista Brasileira de Biometria*, 31(4), 582–597); implementado em `GianellaColorTemplateModel`.",
        "- **Definição:** Particiona o universo de $N$ dezenas em $C$ grupos de cores $D_0, \\dots, D_{C-1}$ de tamanho regular. Cada sorteio satisfaz a equação diofantina linear $\\sum_{j=0}^{C-1} x_j = k$, com $0 \\le x_j \\le |D_j|$. As partições ordenadas $T = (x_{(1)}, \\dots, x_{(C)})$ formam os gabaritos com probabilidade hipergeométrica multivariada exata $P(T) = \\text{Comb}(T) / \\binom{N}{k}$. Dentro do gabarito mais provável, seleciona-se a composição de dezenas com maior suporte estatístico.",
    ]),
    "sec_05_m5_m10": "\n".join([
        "#### Decisão Ótima de Bayes (Consenso Multi-modelo)",
        "- **Explicação:** Consolida os sinais dos modelos base (Métodos 1 a 4) em um bilhete de consenso ponderado para filtrar ruído estocástico e reduzir a variância de modelos individuais.",
        "- **Origem:** Teoria da Decisão Estatística (Wald, 1950; DeGroot, 1970) e aproximação de *Bayesian Model Averaging* (BMA); calculada em `compute_ensemble_consensus_scores`.",
        "- **Definição:** Soma votos ponderados sobre as predições top-$k$ dos modelos base: M1 Balanceado ($1.0$), M2 ML ($2.0$), M3 Bayes Global ($2.5$), M3 Bayes Adaptativo ($2.5$) e M4 Gianella ($1.5$), selecionando as $k$ dezenas com maior escore acumulado.",
        "",
        "#### Método 5 — Híbrido: Gianella + Bayes Global",
        "- **Explicação:** Impõe a macro-estrutura do gabarito diofantino mais provável de Gianella e preenche cada cota de cor com as dezenas de maior probabilidade a posteriori do Bayesiano Conjugado Global.",
        "- **Origem:** Linhagem híbrida combinando **Método 4** (Gianella, 2013) + **Método 3 Global** (Esteves, Izbicki & Stern); implementado em `GianellaBayesHybridModel` / `predict_gianella_bayes_global`.",
        "- **Definição:** Resolve $\\arg\\max_{a \\in \\mathcal{T}^*} \\sum_{i \\in a} \\mathbb{E}[\\theta_i \\mid \\text{dados}]$, onde $\\mathcal{T}^*$ é o conjunto de bilhetes aderentes ao gabarito ótimo de cores e $\\mathbb{E}[\\theta_i \\mid \\text{dados}]$ vem da posteriori Beta-Binomial estática.",
        "",
        "#### Método 6 — Híbrido: Gianella + Bayes Adaptativo",
        "- **Explicação:** Usa o gabarito de cores ótimo de Gianella para restringir o espaço de busca, preenchendo as cotas com as dezenas priorizadas pela posteriori Bayesiana dinâmica (com peso maior para sorteios recentes).",
        "- **Origem:** Linhagem híbrida combinando **Método 4** (Gianella, 2013) + **Método 3 Adaptativo** (Beta-Binomial com decaimento exponencial); `predict_gianella_bayes_adaptive`.",
        "- **Definição:** Maximiza a soma da média a posteriori adaptativa (meia-vida $\\tau = 150$) sujeita à restrição combinatória diofantina do gabarito ótimo $\\mathcal{T}^*$.",
        "",
        "#### Método 7 — Híbrido: Gianella + Melhor Decisão de Bayes",
        "- **Explicação:** Combina a restrição combinatória de Gianella com o escore de consenso multi-modelo da Decisão Ótima de Bayes, usando seleção gulosa com penalização de risco/covariância.",
        "- **Origem:** Linhagem híbrida combinando **Método 4** (Gianella, 2013) + **Consenso Bayesiano** (`compute_ensemble_consensus_scores`) e Teoria da Decisão; `predict_gianella_best_bayes_decision`.",
        "- **Definição:** Seleciona $a^* = \\arg\\max_{a \\in \\mathcal{T}^*} \\mathbb{E}[U(a, s) \\mid \\text{dados}]$, maximizando o escore de consenso dentro do gabarito ótimo $\\mathcal{T}^*$ via `_select_top_k_greedy`.",
        "",
        "#### Método 8 — Híbrido: Gianella + Regressão Logística",
        "- **Explicação:** Aloca as cotas de cor do gabarito de Gianella escolhendo as dezenas com maiores probabilidades calibradas pelo modelo supervisionado de Machine Learning.",
        "- **Origem:** Linhagem híbrida combinando **Método 4** (Gianella, 2013) + **Método 2** (`MultiLabelMLModel`, Izbicki & Santos, 2020); `predict_gianella_logistic_regression`.",
        "- **Definição:** Preenche as cotas $(x_0, \\dots, x_{C-1}) \\in \\mathcal{T}^*$ maximizando $\\sum_{i \\in a} \\hat{p}_{\\text{ML}, i}$.",
        "",
        "#### Método 9 — Híbrido: Gianella + Freq/Atraso (Momentum)",
        "- **Explicação:** Aplica o gabarito diofantino de Gianella priorizando, dentro de cada grupo de cor, as dezenas com maior frequência ponderada recente.",
        "- **Origem:** Linhagem híbrida combinando **Método 4** (Gianella, 2013) + **Método 1 sub-estratégia Momentum** (`FrequencyDelayModel`); `predict_gianella_momentum`.",
        "- **Definição:** Preenche o gabarito ótimo $\\mathcal{T}^*$ maximizando $\\sum_{i \\in a} Z(f_{w,i})$.",
        "",
        "#### Método 10 — Híbrido: Gianella + Freq/Atraso (Balanceado)",
        "- **Explicação:** Aplica o gabarito de cores ótimo de Gianella equilibrando frequência recente e pressão de atraso relativo dentro de cada faixa numérica.",
        "- **Origem:** Linhagem híbrida combinando **Método 4** (Gianella, 2013) + **Método 1 Balanceado** (`FrequencyDelayModel`); `predict_gianella_balanced`.",
        "- **Definição:** Preenche $\\mathcal{T}^*$ maximizando $\\sum_{i \\in a} \\bigl[\\alpha Z(f_{w,i}) + (1-\\alpha) Z(R_i)\\bigr]$ com normalização min-max (`_min_max_scale`) quando combinados com outros escores.",
    ]),
    "sec_06_m11_m19": "\n".join([
        "#### Método 11 — Híbrido: Melhor Decisão de Bayes + Regressão Logística",
        "- **Explicação:** Funde o consenso multi-modelo da Decisão Ótima de Bayes com as probabilidades calibradas do modelo de Machine Learning, reduzindo vieses exclusivos de cada paradigma.",
        "- **Origem:** *Linear Opinion Pool* combinando **Consenso Bayesiano** + **Método 2** (`MultiLabelMLModel`); implementado em `BayesianHybridModel` / `predict_best_bayes_logistic_regression`.",
        "- **Definição:** Normaliza ambos os vetores para $[0, 1]$ via `_min_max_scale` e aplica combinação convexa linear $\\text{Score}_i = w \\cdot s_{\\text{consenso}, i} + (1 - w) \\cdot s_{\\text{ML}, i}$ (padrão $w = 0.50$), escolhendo as top-$k$ dezenas.",
        "",
        "#### Método 12 — Híbrido: Melhor Decisão de Bayes + Freq/Atraso (Momentum)",
        "- **Explicação:** Combina a robustez do consenso bayesiano com o sinal de aceleração recente das dezenas (*momentum*).",
        "- **Origem:** Combinação convexa entre **Consenso Bayesiano** + **Método 1 Momentum** (`FrequencyDelayModel`); `predict_best_bayes_momentum`.",
        "- **Definição:** $\\text{Score}_i = w \\cdot \\tilde{s}_{\\text{consenso}, i} + (1 - w) \\cdot \\tilde{s}_{\\text{mom}, i}$, com escores escalonados em $[0, 1]$.",
        "",
        "#### Método 13 — Híbrido: Melhor Decisão de Bayes + Freq/Atraso (Balanceado)",
        "- **Explicação:** Integra o consenso decisório ótimo com o equilíbrio clássico entre frequência ponderada e atraso relativo.",
        "- **Origem:** Combinação convexa entre **Consenso Bayesiano** + **Método 1 Balanceado** (`FrequencyDelayModel`); `predict_best_bayes_balanced`.",
        "- **Definição:** $\\text{Score}_i = w \\cdot \\tilde{s}_{\\text{consenso}, i} + (1 - w) \\cdot \\tilde{s}_{\\text{bal}, i}$ após normalização min-max.",
        "",
        "#### Método 14 — Híbrido: Bayes Global + Regressão Logística",
        "- **Explicação:** Combina a probabilidade a posteriori estática Beta-Binomial (memória longa) com a probabilidade preditiva supervisionada de ML (padrões em janelas móveis).",
        "- **Origem:** **Método 3 Global** (Esteves, Izbicki & Stern) + **Método 2** (`MultiLabelMLModel`, Izbicki & Santos, 2020); `predict_bayes_global_logistic_regression`.",
        "- **Definição:** Combinação convexa dos escores normalizados $\\text{Score}_i = w \\cdot \\tilde{p}_{\\text{BG}, i} + (1 - w) \\cdot \\tilde{p}_{\\text{ML}, i}$.",
        "",
        "#### Método 15 — Híbrido: Bayes Global + Frequência/Atraso (Momentum)",
        "- **Explicação:** Equilibra a estabilidade estatística da posteriori global com o dinamismo da frequência ponderada recente.",
        "- **Origem:** **Método 3 Global** + **Método 1 Momentum**; `predict_bayes_global_momentum`.",
        "- **Definição:** $\\text{Score}_i = w \\cdot \\tilde{p}_{\\text{BG}, i} + (1 - w) \\cdot \\tilde{s}_{\\text{mom}, i}$.",
        "",
        "#### Método 16 — Híbrido: Bayes Global + Frequência/Atraso (Balanceado)",
        "- **Explicação:** Une a evidência a posteriori acumulada em todo o histórico à métrica balanceada de frequência e atraso relativo.",
        "- **Origem:** **Método 3 Global** + **Método 1 Balanceado**; `predict_bayes_global_balanced`.",
        "- **Definição:** $\\text{Score}_i = w \\cdot \\tilde{p}_{\\text{BG}, i} + (1 - w) \\cdot \\tilde{s}_{\\text{bal}, i}$.",
        "",
        "#### Método 17 — Híbrido: Bayes Adaptativo + Regressão Logística",
        "- **Explicação:** Funde duas fontes sensíveis ao tempo recente: a posteriori Beta-Binomial adaptativa (com decaimento exponencial) e a regressão logística multi-label.",
        "- **Origem:** **Método 3 Adaptativo** + **Método 2** (`MultiLabelMLModel`); `predict_bayes_adaptive_logistic_regression`.",
        "- **Definição:** $\\text{Score}_i = w \\cdot \\tilde{p}_{\\text{BA}, i} + (1 - w) \\cdot \\tilde{p}_{\\text{ML}, i}$.",
        "",
        "#### Método 18 — Híbrido: Bayes Adaptativo + Frequência/Atraso (Momentum)",
        "- **Explicação:** Reforça sinais de curto e médio prazo combinando a atualização bayesiana com decaimento temporal e a taxa recente de sorteios.",
        "- **Origem:** **Método 3 Adaptativo** + **Método 1 Momentum**; `predict_bayes_adaptive_momentum`.",
        "- **Definição:** $\\text{Score}_i = w \\cdot \\tilde{p}_{\\text{BA}, i} + (1 - w) \\cdot \\tilde{s}_{\\text{mom}, i}$.",
        "",
        "#### Método 19 — Híbrido: Bayes Adaptativo + Frequência/Atraso (Balanceado)",
        "- **Explicação:** Combina a evidência bayesiana dinâmica com o equilíbrio entre frequência recente e pressão de atraso relativo.",
        "- **Origem:** **Método 3 Adaptativo** + **Método 1 Balanceado**; `predict_bayes_adaptive_balanced`.",
        "- **Definição:** $\\text{Score}_i = w \\cdot \\tilde{p}_{\\text{BA}, i} + (1 - w) \\cdot \\tilde{s}_{\\text{bal}, i}$.",
    ]),
    "sec_07_m20_m24": "\n".join([
        "#### Método 20 — Ensemble Bagging (Bootstrap Aggregating)",
        "- **Explicação:** Gera múltiplas réplicas aleatórias *com reposição* (*bootstrap*) do histórico de concursos, treina estimadores sobre cada réplica e agrega seus escores/votos para reduzir a variância e a sensibilidade a sorteios atípicos.",
        "- **Origem:** Leo Breiman (1996), *\"Bagging Predictors\"* (*Machine Learning*, 24(2), 123–140); Aurélien Géron (2019), Cap. 7 (*Bagging and Pasting*); implementado em `LotteryBaggingModel`.",
        "- **Definição:** Para $b = 1, \\dots, M$ amostras bootstrap $D^{(b)}$ de tamanho $T$, calcula o vetor de escores $s^{(b)}$ sobre os modelos base e agrega via média de probabilidades (*soft voting*) ou votação majoritária (*hard voting*):",
        "  $$\\bar{s} = \\frac{1}{M} \\sum_{b=1}^{M} s^{(b)}$$",
        "",
        "#### Método 21 — Ensemble Pasting (Non-replacement Aggregating)",
        "- **Explicação:** Semelhante ao Bagging, porém amostra subconjuntos de concursos históricos *sem reposição*, promovendo maior diversidade entre réplicas e evitando repetição excessiva do mesmo sorteio.",
        "- **Origem:** Leo Breiman (1999), *\"Pasting Small Votes for Classification in Large Databases and On-Line\"* (*Machine Learning*, 36, 85–103); Aurélien Géron (2019), Cap. 7; implementado em `LotteryPastingModel`.",
        "- **Definição:** Para $b = 1, \\dots, M$ subamostras sem reposição $D^{(b)} \\subset D$, ajusta os estimadores base e agrega seus escores via média (*soft voting*) ou contagem de votos (*hard voting*).",
        "",
        "#### Método 22 — Ensemble AdaBoost (Adaptive Boosting)",
        "- **Explicação:** Treina estimadores de forma sequencial, aumentando o peso dos concursos históricos que tiveram maior erro de previsão na etapa anterior para forçar o comitê a aprender padrões residuais mais difíceis.",
        "- **Origem:** Yoav Freund & Robert E. Schapire (1997); Aurélien Géron (2019), Cap. 7 (*Boosting - AdaBoost*); implementado em `LotteryAdaBoostModel`.",
        "- **Definição:** Repondera as instâncias históricas a cada estágio $m$ conforme o erro $e_{m,t}$ do preditor no concurso $t$ e o peso de autoridade $\\alpha_m$ do estimador na combinação final:",
        "  $$w_t^{(m+1)} \\propto w_t^{(m)} \\exp(\\alpha_m e_{m,t})$$",
        "",
        "#### Método 23 — Ensemble Gradient Boosting (Residual Boosting)",
        "- **Explicação:** Ajusta uma sequência aditiva de estimadores em que cada novo modelo tenta corrigir diretamente o erro residual deixado pela soma dos modelos anteriores, com taxa de encolhimento (*shrinkage*) para evitar sobreajuste.",
        "- **Origem:** Jerome H. Friedman (1999) e Leo Breiman (1997); Aurélien Géron (2019), Cap. 7 (*Boosting - Gradient Boosting*); implementado em `LotteryGradientBoostingModel`.",
        "- **Definição:** Parte de uma estimativa inicial $F_0$ e atualiza iterativamente com decaimento temporal adaptativo e taxa de encolhimento (*shrinkage*) $\\eta$:",
        "  $$r^{(m)} = Y - F_{m-1}, \\qquad F_m = F_{m-1} + \\eta \\cdot h_m(r^{(m)})$$",
        "",
        "#### Método 24 — Ensemble Stochastic Gradient Boosting (Subsample Boosting)",
        "- **Explicação:** Variante estocástica do Gradient Boosting que, a cada iteração, sorteia aleatoriamente apenas uma fração (*subsample*) dos concursos históricos para ajustar o resíduo, reduzindo variância e sobreajuste.",
        "- **Origem:** Jerome H. Friedman (2002), *\"Stochastic Gradient Boosting\"* (*Computational Statistics & Data Analysis*, 38(4), 367–378); Aurélien Géron (2019), Cap. 7 (p. 207); implementado em `LotteryStochasticGradientBoostingModel`.",
        "- **Definição:** Em cada estágio $m$, extrai uma subamostra aleatória sem reposição $S_m \\subset D$ (fração padrão de 70%) e ajusta $h_m$ sobre os resíduos em $S_m$, atualizando:",
        "  $$F_m = F_{m-1} + \\eta \\cdot h_m$$",
    ]),
    "sec_08_m25_m27": "\n".join([
        "#### Método 25 — Ensemble Logit Gradient Boosting (Log-Loss / Binomial Deviance)",
        "- **Explicação:** Em vez de corrigir resíduos lineares diretamente nas probabilidades, executa o Gradient Boosting no espaço contínuo dos *logits* (*log-odds*), garantindo probabilidades finais bem calibradas entre $0$ e $1$.",
        "- **Origem:** Jerome H. Friedman (2001), *\"Greedy Function Approximation: A Gradient Boosting Machine\"* (*The Annals of Statistics*, 29(5), 1189–1232, Seção 4.2: *Binomial Deviance*); Aurélien Géron (2019), Cap. 7; implementado em `LotteryLogitGradientBoostingModel`.",
        "- **Definição:** Usa o link sigmoide e o gradiente negativo da entropia cruzada binária, aplicando passos calibrados de Newton-Raphson no espaço dos logits para atualizar $F_m$:",
        "  $$\\sigma(z) = \\frac{1}{1 + e^{-z}}, \\qquad r = y - \\sigma(F_{m-1})$$",
        "",
        "#### Método 26 — Ensemble Residual Cycling Gradient Boosting (Multi-Model Residual)",
        "- **Explicação:** Executa Gradient Boosting com preditores base heterogêneos, alternando ciclicamente o paradigma analítico responsável por corrigir o resíduo em cada estágio para aproveitar forças complementares do projeto.",
        "- **Origem:** Princípios de *Gradient Boosting* com preditores heterogêneos (Breiman, 1997; Friedman, 1999; Géron, 2019, Cap. 7); implementado em `LotteryResidualCyclingGradientBoostingModel`.",
        "- **Definição:** A cada estágio $m$, seleciona ciclicamente um estimador residual distinto (M2 ML Projeção Residual $\\rightarrow$ M4 Gianella Cores $\\rightarrow$ M1 Delay/Gap Momentum $\\rightarrow$ M3 Bayesiano Adaptativo) e atualiza aditivamente o escore com taxa de encolhimento $\\eta$.",
        "",
        "#### Método 27 — Ensemble Stacking (Stacked Generalization / Blender Ridge L2)",
        "- **Explicação:** Arquitetura em duas camadas que combina as previsões de vários modelos base por meio de um meta-aprendiz (*blender*) treinado em uma partição *holdout*, aprendendo automaticamente quanto confiar em cada modelo.",
        "- **Origem:** David H. Wolpert (1992), *\"Stacked Generalization\"* (*Neural Networks*, 5(2), 241–259); Aurélien Géron (2019), Cap. 7 (pp. 208–210); implementado em `LotteryStackingModel`.",
        "- **Definição:** Divide os dados em treino e *holdout*, gera a matriz de meta-features $M$ com as previsões fora da amostra dos modelos base e ajusta uma regressão regularizada Ridge $L_2$ para estimar a combinação linear/convexa ótima $\\hat{y} = M \\hat{\\mathbf{w}}$.",
    ]),
    "sec_09_m28_m32": "\n".join([
        "#### Método 28 — Ensemble Frequência/Atraso Momentum (Multi-Janela com Bootstrap)",
        "- **Explicação:** Elimina a dependência de uma única meia-vida fixa de decaimento temporal combinando múltiplas janelas de curto, médio e longo prazo sobre réplicas *bootstrap* cronológicas.",
        "- **Origem:** Extensão em ensemble/bootstrap do **Método 1 sub-estratégia Momentum** (`FrequencyDelayModel`); implementado em `LotteryMomentumEnsembleModel`.",
        "- **Definição:** Amostra réplicas *bootstrap* e agrega frequências ponderadas $w_t = 2^{-(T-t)/\\lambda}$ através de múltiplas meias-vidas (ex.: $\\lambda \\in [15, 30, 50, 80, 120, 180, 250]$), estabilizando acelerações recentes e tendências duradouras.",
        "",
        "#### Método 29 — Ensemble Frequência/Atraso Balanceado (Multi-Escala com Bootstrap)",
        "- **Explicação:** Generaliza o Método 1 Balanceado variando sistematicamente tanto o peso $\\alpha$ entre frequência e atraso quanto a escala de decaimento temporal sob amostragem *bootstrap*.",
        "- **Origem:** Extensão em ensemble/bootstrap do **Método 1 Balanceado** (`FrequencyDelayModel`); implementado em `LotteryBalancedEnsembleModel`.",
        "- **Definição:** Agrega escores $\\text{Score}_i(\\alpha, \\lambda) = \\alpha Z(f_{w,i}) + (1-\\alpha) Z(R_i)$ para uma grade de pesos (ex.: $\\alpha \\in [0.25, 0.35, 0.50, 0.65, 0.75]$) e múltiplas meias-vidas $\\lambda$ em réplicas *bootstrap*.",
        "",
        "#### Método 30 — Ensemble Batch Gradient Descent (Full Batch GD)",
        "- **Explicação:** Otimiza os pesos de combinação dos sinais analíticos calculando o gradiente exato da função de perda sobre *todo* o histórico de treino a cada iteração.",
        "- **Origem:** Aurélien Géron (2019), *Hands-On Machine Learning* (2ª ed.), Cap. 4 (*Batch Gradient Descent*, pp. 118–122); implementado em `LotteryBatchGDEnsembleModel`.",
        "- **Definição:** Extrai *features* analíticas por concurso via `_extract_gd_analytical_features` e minimiza a perda *log-loss* com projeção no simplex (pesos não-negativos que somam $1$):",
        "  $$\\mathbf{w}^{(t+1)} = \\Pi_{\\Delta}\\bigl(\\mathbf{w}^{(t)} - \\eta \\nabla \\mathcal{L}(\\mathbf{w}^{(t)})\\bigr)$$",
        "",
        "#### Método 31 — Ensemble Mini-Batch Gradient Descent (Mini-Batch GD)",
        "- **Explicação:** Atualiza os pesos do ensemble usando pequenos lotes (*mini-batches*) temporais aleatórios, buscando um compromisso entre a estabilidade do Batch GD e a capacidade de escapar de mínimos locais do SGD.",
        "- **Origem:** Aurélien Géron (2019), *Hands-On Machine Learning* (2ª ed.), Cap. 4 (*Mini-batch Gradient Descent*, pp. 124–125); implementado em `LotteryMiniBatchGDEnsembleModel`.",
        "- **Definição:** Em cada época, particiona o histórico em lotes compactos $B_k$ e executa a atualização projetada no simplex:",
        "  $$\\mathbf{w} \\leftarrow \\Pi_{\\Delta}\\bigl(\\mathbf{w} - \\eta \\nabla \\mathcal{L}_{B_k}(\\mathbf{w})\\bigr)$$",
        "",
        "#### Método 32 — Ensemble Stochastic Gradient Descent (Online SGD)",
        "- **Explicação:** Atualiza o vetor de pesos concurso a concurso usando apenas uma instância por passo, com taxa de aprendizado decrescente para suavizar as oscilações à medida que converge.",
        "- **Origem:** Aurélien Géron (2019), *Hands-On Machine Learning* (2ª ed.), Cap. 4 (*Stochastic Gradient Descent*, pp. 122–124); implementado em `LotteryStochasticGDEnsembleModel`.",
        "- **Definição:** Atualiza $\\mathbf{w}$ iterativamente sobre um sorteio individual $t$ com projeção no simplex e agendamento de taxa decrescente:",
        "  $$\\eta_t = \\frac{\\eta_0}{1 + \\lambda t}$$",
    ]),
    "sec_10_m33_m34": "\n".join([
        "#### Método 33 — Meta-Ensemble Bagged Logit Gradient Boosting",
        "- **Explicação:** Um *ensemble do ensemble*: treina um comitê de vários modelos Logit Gradient Boosting independentes sobre réplicas *bootstrap* temporais, reduzindo a variância do boosting no espaço de logits.",
        "- **Origem:** Combinação de *Bagging* (Breiman, 1996) com *Logit/Stochastic Gradient Boosting* (Friedman, 2001, 2002); implementado em `LotteryBaggedLogitGBEnsembleModel`.",
        "- **Definição:** Treina $M = 10$ estimadores `LotteryLogitGradientBoostingModel` com amostragem bootstrap e perturbação estocástica na taxa de aprendizado (ex.: $\\eta \\sim \\text{Uniform}(0.20, 0.45)$), agregando suas probabilidades preditivas.",
        "",
        "#### Método 34 — Meta-Ensemble Dual Logit Gradient Boosting (Fusão Hierárquica)",
        "- **Explicação:** Funde o estimador Logit Gradient Boosting determinístico (baixo viés) com o meta-ensemble Bagged Logit GB (baixa variância), equilibrando precisão analítica e proteção contra sobreajuste.",
        "- **Origem:** Linhagem hierárquica combinando **Método 25** (`LotteryLogitGradientBoostingModel`) e **Método 33** (`LotteryBaggedLogitGBEnsembleModel`); implementado em `LotteryDualLogitGBEnsembleModel`.",
        "- **Definição:** Combinação convexa no espaço de probabilidades calibradas:",
        "  $$p_{\\text{dual}}(d) = w \\cdot p_{\\text{base}}(d) + (1 - w) \\cdot p_{\\text{bagged}}(d)$$",
        "  com peso padrão $w = 0.45$ para o estimador base direto e $1 - w = 0.55$ para o comitê suavizador.",
    ]),
    "sec_11_m35_m36": "\n".join([
        "#### Método 35 — Meta-Comitê Pré-Treinado ($M=100$)",
        "- **Explicação:** Constrói um grande comitê estocástico de $M = 100$ membros reutilizando os 15 ensembles já treinados no pipeline (e seus sub-estimadores internos), para reduzir erro padrão Monte Carlo sem re-treinar tudo do zero.",
        "- **Origem:** *Random Subspaces* (Ho, 1998; Géron, 2019, Cap. 7, pp. 196–197) + ponderação Bayesiana de Dirichlet informada por acurácia *Out-of-Bag* (OOB); implementado em `LotteryPretrainedMetaCommitteeModel`.",
        "- **Definição:** Extrai sinais via `_extract_trained_ensemble_signals`. Cada membro amostra sem reposição um subconjunto distinto dos ensembles/sub-estimadores (*Random Subspace*, $65\\%$), sorteia pesos no simplex via $\\text{Dirichlet}(\\alpha_{\\text{prior}})$ informada por OOB e agrega os resultados por combinação híbrida (*Soft*, Probabilidade, Borda e *Hard*) com calibração térmica via softmax.",
        "",
        "#### Método 36 — Comitê Profundo Multi-Família Re-Estimado ($M=100$)",
        "- **Explicação:** Diferentemente do Método 35 (que recombina modelos já treinados), treina de fato $M = 100$ estimadores sobre novas réplicas *bootstrap* cronológicas, alternando entre 6 famílias distintas de ensembles e ancorando no consenso pré-treinado.",
        "- **Origem:** Extensão multi-família de *Bagging*/Bootstrap (Breiman, 1996) com ponderação *Out-of-Bag*; implementado em `LotteryDeepEnsembleCommitteeModel` (função auxiliar `compare_committee_sizes` permite comparar $M=10, 50, 100$).",
        "- **Definição:** Cicla pelos 6 paradigmas (`logit_gb`, `cycling_gb`, `momentum_bootstrap`, `balanced_bootstrap`, `gd_bootstrap`, `bayes_gianella_bootstrap`), avalia cada membro por acurácia *Out-of-Bag* (`oob_score_`) e combina os escores ponderados com âncora nos ensembles pré-treinados.",
    ]),
    "sec_12_m37_m38": "\n".join([
        "#### Método 37 — Comitê de Gianella ($M=100$)",
        "- **Explicação:** Une o banco amplo de sinais dos 15 ensembles pré-treinados e modelos fundamentais com a Geometria do Acaso multi-gabarito (usando os Top-3 gabaritos diofantinos em vez de apenas um), aplicando filtros estruturais de Soma e Paridade.",
        "- **Origem:** Renato Gianella (2013) + encolhimento Bayesiano (*shrinkage* / James-Stein) sobre os ensembles e estimadores base do projeto; implementado em `LotteryGianellaCommitteeModel`.",
        "- **Definição:** Aplica *shrinkage* em direção à priori uniforme neutra para cortar ruído amostral, amostra proporcionalmente entre múltiplos gabaritos diofantinos de Gianella (com viés markoviano suave) e projeta o bilhete final satisfazendo os limites centrais de Soma (Teorema Central do Limite — TCL) e Paridade.",
        "",
        "#### Método 38 — Super-Comitê de Elite ($M=100$)",
        "- **Explicação:** Estratégia do tipo *Mixture of Experts* seletiva: em vez de combinar todos os modelos igualmente, restringe o comitê aos **6 modelos com maior consistência empírica** registrada no projeto, protegidos pelos filtros combinatórios de Gianella, TCL e Paridade.",
        "- **Origem:** Linhagem de elite integrando **AdaBoost** (M22), **ML Regressão Logística** (M2), **Decisão Ótima de Bayes + Logística** (M11), **Stochastic GD** (M32), **Meta-Comitê Pré-Treinado M=100** (M35) e **Comitê de Gianella M=100** (M37); implementado em `LotteryEliteCommitteeModel`.",
        "- **Definição:** Aplica amostragem de Dirichlet com encolhimento (parâmetro $\\alpha = 0.20$), calibração térmica e projeção ortogonal sobre as restrições combinatórias (gabarito diofantino de Gianella, faixa central da soma pelo TCL e proporção de paridade).",
    ]),
    "sec_13_m39": "\n".join([
        "#### Método 39 — Modelo Bayesiano Causal Duplamente Robusto (Nobre-Stephens)",
        "- **Explicação:** Separa de forma estanque (*cutting feedback*) a estrutura estatística de longo prazo do sinal dinâmico de curto prazo, combinando ambos em um estimador duplamente robusto com incerteza quantificada via *Bayesian Bootstrap* de Dirichlet.",
        "- **Origem:** Stephens, Nobre, Moodie & Schmidt (2023), *\"Causal Inference Under Mis-Specification: Adjustment Based on the Propensity Score\"* (*Bayesian Analysis*, 18(2), 639–694) e Nobre (2021), *\"A Bayesian View on Causal Inference for Observational Data\"* (Tese DSc, UFRJ); implementado em `LotteryCausalPropensityModel` e script dedicado `metodo_39_nobre_stephens.py`.",
        "- **Definição:** Modela o escore de propensão estrutural basal $b(\\mathbf{X})$ (ciclo teórico de atraso $1/p$, *z*-score acumulado de Bernoulli, posicionamento espacial e paridade) isolado do sinal dinâmico $\\mathbf{Z}$ (momentum multijanela e transição markoviana). Em cada uma das $B = 50$ réplicas padrão do *Bayesian Bootstrap*, sorteia pesos para minimizar a perda esperada de decisão (*Bayesian Loss Minimization*) e filtra o bilhete final pelos limites de Soma (TCL) e Paridade:",
        "  $$\\mathbf{w} \\sim \\text{Dirichlet}(\\mathbf{1}_n)$$",
    ]),
    "sec_14_m40_m41": "\n".join([
        "#### Método 40 — Ensemble Dedicado de Gianella (Geometria do Acaso — Base M4)",
        "- **Explicação:** Aplica reamostragem *bootstrap* (ou *subsampling* sem reposição) e projeção multi-gabarito sobre o **Método 4 (Gianella — Geometria do Acaso)** para reduzir a variância amostral das frequências por dezena e da atividade média das cores.",
        "- **Origem:** Extensão *ensemble* (Breiman, 1996, *Bagging*) sobre Renato Gianella (2013), *\"The Geometry of Chance: Lotto Numbers Follow a Predicted Pattern\"* (*Revista Brasileira de Biometria*, 31(4), 582–597); implementado em `LotteryGianellaGeometryEnsembleModel`.",
        "- **Definição:** Constrói uma distribuição suavizada sobre os Top-$T$ gabaritos diofantinos ($0.70\\,P_{\\text{teórica}} + 0.30\\,P_{\\text{empírica, suavizada}}$). Em cada uma das $M$ réplicas (padrão $M=50$, âncora no gabarito líder em $m=0$), projeta as frequências da amostra nas cotas de cores do gabarito sorteado e agrega os votos:",
        "  $$S_{\\text{M40}}(j) = 0.45\\,\\tilde{s}_{\\text{soft}}(j) + 0.35\\,\\bar{v}_{\\text{hard}}(j) + 0.20\\,\\bar{b}_{\\text{Borda}}(j)$$",
        "",
        "#### Método 41 — Ensemble Dedicado de Gianella + Bayes Global (Base M5)",
        "- **Explicação:** Combina o **Método 5 (Gianella + Bayes Global)** com **Bootstrap Bayesiano de Dirichlet** e amostragem da posteriori conjugada Beta-Binomial, capturando simultaneamente incerteza amostral e incerteza epistêmica antes da projeção nos gabaritos de cores.",
        "- **Origem:** Renato Gianella (2013) + Inferência Bayesiana Conjugada (Esteves, Izbicki & Stern, 2020) + *Bayesian Bootstrap* (Rubin, 1981); implementado em `LotteryGianellaBayesGlobalEnsembleModel`.",
        "- **Definição:** Em cada uma das $M$ réplicas (padrão $M=50$, âncora analítica em $m=0$), sorteia pesos $\\mathbf{w}^{(m)} \\sim n\\,\\text{Dirichlet}(\\mathbf{1}_n)$ e parâmetros posteriores:",
        "  $$\\theta_j^{(m)} \\sim \\text{Beta}\\!\\left(\\alpha_0 + \\sum_{t=1}^{n} w_t^{(m)} y_{t,j},\\; \\beta_0 + n - \\sum_{t=1}^{n} w_t^{(m)} y_{t,j}\\right)$$",
        "  Combina a probabilidade escalada com a atividade posterior da cor $c_g^{(m)} = \\sum_{j \\in D_g} \\theta_j^{(m)}$ (peso padrão `color_weight=0.20`), projeta no gabarito $T_m$ sorteado e agrega por escore híbrido (`0.45 soft + 0.35 hard + 0.20 Borda`) com erro padrão `mean_se_`.",
        "",
        "#### Método 42 — Ensemble Heterogêneo de Gianella (Multi-Família Projetado)",
        "- **Explicação:** Em vez de reamostrar um único modelo, aplica a projeção combinatória de Gianella individualmente a **12 famílias distintas do projeto** (Bayes Global, Bayes Adaptativo, ML Regressão Logística, Freq/Atraso Balanceado e Momentum, Bagging, Pasting, AdaBoost, Gradient Boosting, Logit GB, Stacking e Causal Nobre-Stephens M39), agregando os bilhetes especialistas projetados com validação estrutural TCL e paridade.",
        "- **Origem:** Princípio da diversidade entre famílias de aprendizado (*Wolpert, 1992; Kuncheva, 2014*) combinado à Geometria do Acaso de Renato Gianella (2013); implementado em `LotteryGianellaHeterogeneousEnsembleModel`.",
        "- **Definição:** Para cada especialista $i \\in \\{1, \\dots, L\\}$, calcula a atividade de cores $c_{i,g}$ e projeta o escore combinado no gabarito diofantino ótimo $T^*$, gerando o bilhete especialista $A_i = (\\text{Gianella} \\circ \\text{Método}_i)$. A agregação final combina:",
        "  $$S_{\\text{M42}}(j) = 0.40\\,\\bar{s}_{\\text{soft}}(j) + 0.40\\,\\bar{v}_{\\text{hard}}(j) + 0.20\\,\\bar{b}_{\\text{Borda}}(j)$$",
        "  seguida de verificação e ajuste intra-cor para satisfazer a faixa central da Soma (TCL) e o equilíbrio Par/Ímpar.",
    ]),
    "sec_14b_m43_lth": "\n".join([
        "#### Método 43 — Lottery Ticket Hypothesis (IMP + Weight Rewinding)",
        "- **Explicação:** Treina uma rede neural **MLP multi-label** em NumPy (camada oculta ReLU, saída sigmoide, perda BCE com Adam e decaimento $L_2$) sobre *features* tabulares estritamente causais (*Zero Lookahead Bias*: atrasos normalizados, frequências móveis, lags binários e paridade do sorteio anterior) e aplica **Iterative Magnitude Pruning (IMP) com Weight Rewinding** para isolar uma sub-rede esparsa (“bilhete vencedor”). **Aviso conceitual:** a expressão *“bilhete de loteria”* é apenas uma metáfora da literatura de poda de redes neurais — não implica previsão mágica de sorteios estocásticos independentes.",
        "- **Origem:** Jonathan Frankle & Michael Carbin (2019), *\"The Lottery Ticket Hypothesis: Finding Sparse, Trainable Neural Networks\"*, ICLR 2019 (*arXiv:1803.03635*); implementado em `LotteryTicketHypothesisModel`.",
        "- **Definição:** Salva a inicialização aleatória $W_0$ e inicia com máscara binária $M^{(0)} = \\mathbf{1}$. Em cada rodada $r = 1, \\dots, R$, treina a rede mascarada $W \\odot M^{(r-1)}$ por $E$ épocas minimizando a entropia cruzada binária (BCE), poda globalmente a fração $p$ dos menores pesos ativos por magnitude $|W|$ atualizando $M^{(r)}$, e **rebobina** os pesos sobreviventes para a inicialização original:",
        "  $$W^{(r)}_{\\text{init}} = W_0 \\odot M^{(r)}, \\qquad s_r = 1 - \\frac{\\|M^{(r)}\\|_0}{\\text{total}(W)}$$",
        "  O bilhete vencedor corresponde à rodada esparsa ($r \\ge 1$) de menor *log-loss* de validação cronológica, comparada diretamente à rede densa ($r = 0$) via `dense_val_loss_`, `ticket_val_loss_`, `sparsity_` e `winning_round_`.",
    ]),
    "sec_15_orchestrator": "\n".join([
        "#### Orquestrador Consolidado & Consenso Final",
        "- **Explicação:** Executa em sequência todos os **43 métodos numerados** (47 entradas em `predictions`, incluindo as 3 sub-estratégias do Método 1, as 2 variantes do Método 3 e a entrada de consenso `Decisao Otima de Bayes (Consenso)`), gera a tabela comparativa `comparison_df` e devolve todos os objetos ajustados para visualização e auditoria.",
        "- **Origem:** Infraestrutura de orquestração do repositório (`run_all_methods` e `run_all_lottery_methods` em `mega_sena_models.py`).",
        "- **Definição:** Centraliza `include_hybrids=True` e `include_ensembles=True`, garantindo mesma base `binary_matrix` e configuração `cfg` para comparação justa entre métodos base, híbridos, ensembles e consenso bayesiano.",
    ]),
}


def _deterministic_cell_id(nb_name: str, key: str) -> str:
    digest = hashlib.sha256(f"{nb_name}:{key}".encode("utf-8")).hexdigest()
    return f"sync-{digest[:12]}"


def _to_source_lines(text: str) -> List[str]:
    text = text.replace("\r\n", "\n").rstrip("\n")
    if not text:
        return []
    lines = text.split("\n")
    return [line + "\n" for line in lines[:-1]] + [lines[-1]]


def _collapse_excess_blank_lines(text: str) -> str:
    # Mantém no máximo duas quebras consecutivas (1 linha em branco), preservando semântica Python e AST.
    return re.sub(r"\n{3,}", "\n\n", text).strip("\n")


def _extract_top_level_symbols(py_path: Path) -> Tuple[str, Dict[str, str]]:
    """Extrai o código-fonte de cada definição de topo (class, def, atribuição simples) via AST."""
    raw = py_path.read_text(encoding="utf-8").replace("\r\n", "\n")
    lines = raw.splitlines(keepends=True)
    tree = ast.parse(raw, filename=str(py_path))

    symbols: Dict[str, str] = {}
    for node in tree.body:
        name: Optional[str] = None
        if isinstance(node, (ast.ClassDef, ast.FunctionDef)):
            name = node.name
        elif isinstance(node, ast.Assign):
            targets = [t.id for t in node.targets if isinstance(t, ast.Name)]
            if len(targets) == 1:
                name = targets[0]
        if name is None:
            continue
        start = node.lineno - 1
        end = node.end_lineno
        snippet = "".join(lines[start:end])
        symbols[name] = _collapse_excess_blank_lines(snippet)

    return raw, symbols


def _validate_symbol_coverage(symbols: Dict[str, str]) -> None:
    assigned: List[str] = []
    seen = set()
    duplicates: List[str] = []
    missing_from_source: List[str] = []

    for _, _, _, names in SECTION_SPECS:
        for name in names:
            if name in seen:
                duplicates.append(name)
            seen.add(name)
            assigned.append(name)
            if name not in symbols:
                missing_from_source.append(name)

    unassigned = sorted(set(symbols.keys()) - seen)

    errors = []
    if duplicates:
        errors.append(f"Símbolos duplicados em SECTION_SPECS: {duplicates}")
    if missing_from_source:
        errors.append(f"Símbolos em SECTION_SPECS ausentes em mega_sena_models.py: {missing_from_source}")
    if unassigned:
        errors.append(f"Símbolos de mega_sena_models.py não mapeados em SECTION_SPECS: {unassigned}")

    if errors:
        raise ValueError("Falha na cobertura AST:\n- " + "\n- ".join(errors))


def _make_markdown_cell(nb_name: str, key: str, markdown: str, meta_flag: str = GENERATED_META_KEY) -> dict:
    return {
        "cell_type": "markdown",
        "id": _deterministic_cell_id(nb_name, f"md:{key}"),
        "metadata": {
            meta_flag: True,
            "section_id": key,
            "tags": [meta_flag, key],
        },
        "source": _to_source_lines(markdown),
    }


def _make_code_cell(nb_name: str, key: str, code: str, meta_flag: str = GENERATED_META_KEY) -> dict:
    return {
        "cell_type": "code",
        "execution_count": None,
        "id": _deterministic_cell_id(nb_name, f"code:{key}"),
        "metadata": {
            meta_flag: True,
            "section_id": key,
            "tags": [meta_flag, key],
        },
        "outputs": [],
        "source": _to_source_lines(code),
    }


def _clean_setup_imports(source: str) -> str:
    """Remove imports duplicados e adiciona imports ausentes de `from mega_sena_models import (...)`."""
    pattern = re.compile(r"(from\s+mega_sena_models\s+import\s*\()([\s\S]*?)(\))")
    match = pattern.search(source)
    if not match:
        return source

    prefix, body, suffix = match.group(1), match.group(2), match.group(3)
    raw_items = [line.strip().rstrip(",") for line in body.splitlines() if line.strip()]

    deduped: List[str] = []
    seen = set()
    for item in raw_items:
        if item not in seen:
            seen.add(item)
            deduped.append(item)

    # Inserir os imports ausentes imediatamente antes de run_all_lottery_methods (se existir)
    for req in REQUIRED_IMPORTS:
        if req not in seen:
            if "run_all_lottery_methods" in deduped:
                idx = deduped.index("run_all_lottery_methods")
                deduped.insert(idx, req)
            else:
                deduped.append(req)
            seen.add(req)

    formatted_body = "\n" + ",\n".join(f"    {item}" for item in deduped) + "\n"
    return source[: match.start()] + prefix + formatted_body + suffix + source[match.end() :]


def _format_method_docs_markdown(raw_md: str) -> str:
    """Formata blocos de documentação (`#### ...`, `- **Explicação:**`, `- **Origem:**`, `- **Definição:**`)
    em cartões visuais limpos para renderização no GitHub (tabela compacta + bloco MathJax seguro).
    """
    blocks = re.split(r"\n(?=\s*####\s+)", raw_md.strip())
    rendered: List[str] = []

    for block in blocks:
        lines = block.strip().splitlines()
        if not lines or not lines[0].startswith("#### "):
            rendered.append(block.strip())
            continue

        heading = lines[0].strip()
        explicacao = ""
        origem = ""
        definicao_lines: List[str] = []
        current_field: Optional[str] = None

        for line in lines[1:]:
            if line.startswith("- **Explicação:**"):
                explicacao = line.split("- **Explicação:**", 1)[1].strip()
                current_field = "explicacao"
            elif line.startswith("- **Origem:**"):
                origem = line.split("- **Origem:**", 1)[1].strip()
                current_field = "origem"
            elif line.startswith("- **Definição:**"):
                definicao_lines.append(line.split("- **Definição:**", 1)[1].strip())
                current_field = "definicao"
            elif current_field == "definicao":
                stripped = line.strip()
                if stripped.startswith("$$") and stripped.endswith("$$"):
                    definicao_lines.extend(["", stripped, ""])
                elif stripped:
                    definicao_lines.append(stripped)
            elif current_field == "explicacao" and line.strip():
                explicacao = f"{explicacao} {line.strip()}".strip()
            elif current_field == "origem" and line.strip():
                origem = f"{origem} {line.strip()}".strip()

        # Se algum bloco não seguir o padrão esperado, preserva o original com segurança.
        if not (explicacao or origem or definicao_lines):
            rendered.append(block.strip())
            continue

        def _escape_pipes(text: str) -> str:
            return text.replace("|", "\\|")

        card_lines: List[str] = [heading, ""]
        if explicacao or origem:
            card_lines.extend([
                "| Dimensão | Detalhamento |",
                "| :--- | :--- |",
            ])
            if explicacao:
                card_lines.append(f"| **Explicação** | {_escape_pipes(explicacao)} |")
            if origem:
                card_lines.append(f"| **Origem** | {_escape_pipes(origem)} |")
            card_lines.append("")

        if definicao_lines:
            # Remove linhas em branco duplicadas mantendo blocos $$...$$ isolados para MathJax no GitHub.
            cleaned_def: List[str] = []
            for dline in definicao_lines:
                if dline == "" and (not cleaned_def or cleaned_def[-1] == ""):
                    continue
                cleaned_def.append(dline)
            while cleaned_def and cleaned_def[-1] == "":
                cleaned_def.pop()

            first_def = cleaned_def[0]
            rest_def = cleaned_def[1:]
            card_lines.append(f"**Definição:** {first_def}")
            if rest_def:
                if rest_def[0] != "":
                    card_lines.append("")
                card_lines.extend(rest_def)

        rendered.append("\n".join(card_lines).strip())

    return "\n\n---\n\n".join(rendered)


def _format_symbol_preview(names: Sequence[str], max_items: int = 3) -> str:
    shown = [f"`{n}`" for n in names[:max_items]]
    extra = len(names) - max_items
    if extra > 0:
        shown.append(f"*+{extra}*")
    return ", ".join(shown)


def _build_appendix_cells(nb_name: str, symbols: Dict[str, str]) -> List[dict]:
    cells: List[dict] = []

    toc_lines = [
        "---",
        "",
        '<a id="apendice-indice"></a>',
        "",
        "## Apêndice Técnico — Código-Fonte Completo dos Métodos (1 a 43)",
        "",
        "> **Fonte única de verdade:** Esta seção é gerada e atualizada automaticamente via AST por `scripts/sync_notebooks_code.py` a partir de `mega_sena_models.py` e `metodo_39_nobre_stephens.py`. Cada seção traz a **Explicação**, a **Origem** e a **Definição** de cada método (1 a 43) imediatamente antes do código-fonte correspondente. *Não edite estas células manualmente; edite o módulo Python ou o gerador e reexecute-o.*",
        "",
        "### Índice Navegável das Implementações",
        "",
        "| # | Seção | Principais Símbolos |",
        "| :---: | :--- | :--- |",
    ]
    for idx, (sec_id, title, _, names) in enumerate(SECTION_SPECS):
        anchor_id = sec_id.replace("_", "-")
        short_title = title.split(". ", 1)[1] if ". " in title else title
        toc_lines.append(f"| **{idx}** | [{short_title}](#{anchor_id}) | {_format_symbol_preview(names)} |")
    toc_lines.append(
        "| **16** | [Script Dedicado do Método 39 (`metodo_39_nobre_stephens.py`)](#sec-16-metodo39-script) | `executar_metodo_39` |"
    )

    cells.append(_make_markdown_cell(nb_name, "appendix_toc", "\n".join(toc_lines)))

    # Dependências padrão para que todas as definições abaixo executem sem NameError
    deps_code = "\n".join([
        "# [AUTO-GERADO por scripts/sync_notebooks_code.py] Dependências dos módulos de modelos",
        "import glob",
        "import os",
        "import re",
        "import sys",
        "from typing import Any, Dict, Generator, List, Optional, Tuple, Union",
        "",
        "import numpy as np",
        "import pandas as pd",
        "from scipy.stats import beta",
    ])
    cells.append(_make_code_cell(nb_name, "appendix_deps", deps_code))

    for sec_id, title, desc, names in SECTION_SPECS:
        anchor_id = sec_id.replace("_", "-")
        md_parts = [
            "---",
            "",
            f'<a id="{anchor_id}"></a>',
            "",
            f"### {title}",
            "",
            f"> {desc}",
        ]
        extra_doc = SECTION_METHOD_DOCS.get(sec_id, "")
        if extra_doc:
            md_parts.extend(["", _format_method_docs_markdown(extra_doc)])
        md_parts.extend(["", "<sub>[↑ Voltar ao índice do apêndice](#apendice-indice)</sub>"])
        cells.append(_make_markdown_cell(nb_name, sec_id, "\n".join(md_parts)))

        header = f"# [AUTO-GERADO por scripts/sync_notebooks_code.py] Fonte: mega_sena_models.py — {title}"
        parts = [header] + [symbols[name] for name in names]
        cells.append(_make_code_cell(nb_name, sec_id, "\n\n".join(parts)))

    # Script dedicado metodo_39_nobre_stephens.py (somente a função executar_metodo_39, sem __main__)
    _, m39_symbols = _extract_top_level_symbols(METODO39_FILE)
    if "executar_metodo_39" not in m39_symbols:
        raise ValueError("Função executar_metodo_39 não encontrada em metodo_39_nobre_stephens.py")

    m39_md = "\n".join([
        "---",
        "",
        '<a id="sec-16-metodo39-script"></a>',
        "",
        "### 16. Script Dedicado do Método 39 (`metodo_39_nobre_stephens.py`)",
        "",
        "> Função utilitária `executar_metodo_39` extraída de `metodo_39_nobre_stephens.py` "
        "(Stephens, Nobre, Moodie & Schmidt, 2023; Nobre, 2021).",
        "",
        "<sub>[↑ Voltar ao índice do apêndice](#apendice-indice)</sub>",
    ])
    cells.append(_make_markdown_cell(nb_name, "sec_15_metodo39_script", m39_md))
    m39_code = (
        "# [AUTO-GERADO por scripts/sync_notebooks_code.py] Fonte: metodo_39_nobre_stephens.py\n\n"
        + m39_symbols["executar_metodo_39"]
    )
    cells.append(_make_code_cell(nb_name, "sec_15_metodo39_script", m39_code))

    return cells


def _build_virada_cells(nb_name: str) -> List[dict]:
    md = "\n".join([
        "---",
        "",
        '<a id="mega-virada-3100"></a>',
        "",
        "## Especial — Mega-Sena da Virada (Concurso 3100)",
        "",
        "| Parâmetro Oficial | Valor |",
        "| :--- | :--- |",
        "| **Concurso Especial** | **3100 (Mega-Sena da Virada)** |",
        "| **Data e Horário do Sorteio** | **01/01/2027 às 11h00 (horário de Brasília)** — Espaço da Sorte (SP) |",
        "| **Prazo para Apostas** | **31/12/2026 até 22h00 (horário de Brasília)** |",
        "| **Base Histórica Alvo** | Todos os sorteios regulares até o concurso **3099** |",
        "",
        "> A célula abaixo consolida automaticamente os principais jogos gerados a partir do histórico mais recente disponível na base local para o **Concurso 3100** (incluindo verificação estrutural de soma, paridade e faixa central do Teorema Central do Limite).",
    ])

    code = "\n".join([
        "# Resumo Executivo — Mega-Sena da Virada (Concurso 3100)",
        "ultimo_concurso_virada = int(df['Concurso'].max())",
        "alvo_virada = ultimo_concurso_virada + 1",
        "print('=' * 90)",
        "print(f'ESPECIAL MEGA-SENA DA VIRADA — CONCURSO {alvo_virada} (Base até concurso {ultimo_concurso_virada})')",
        "print('Sorteio oficial: 01/01/2027 às 11h00 BRT | Prazo de apostas: 31/12/2026 até 22h00 BRT')",
        "print('=' * 90)",
        "",
        "virada_destaques = [",
        "    ('Decisão Ótima de Bayes (Consenso Multi-modelo)', bet_consenso),",
        "    ('Método 43 — Lottery Ticket Hypothesis (IMP)', results['predictions'].get('Metodo 43 (Lottery Ticket Hypothesis - IMP)', [])),",
        "    ('Método 42 — Ensemble Heterogêneo de Gianella', results['predictions'].get('Metodo 42 (Ensemble Heterogeneo de Gianella)', [])),",
        "    ('Método 41 — Ensemble Gianella + Bayes Global', results['predictions'].get('Metodo 41 (Ensemble Gianella + Bayes Global)', [])),",
        "    ('Método 40 — Ensemble Gianella (Geometria Acaso)', results['predictions'].get('Metodo 40 (Ensemble Gianella - Geometria do Acaso)', [])),",
        "    ('Método 39 — Causal Propensão (Nobre-Stephens)', results['predictions'].get('Metodo 39 (Ensemble Causal Propensao - Nobre-Stephens)', [])),",
        "    ('Método 38 — Super-Comitê de Elite (M=100)', results['predictions'].get('Metodo 38 (Ensemble Super-Comite de Elite - M=100)', [])),",
        "    ('Método 37 — Comitê de Gianella (M=100)', results['predictions'].get('Metodo 37 (Ensemble Comite de Gianella - M=100)', [])),",
        "    ('Método 36 — Comitê Profundo Multi-Família (M=100)', results['predictions'].get('Metodo 36 (Ensemble Comitê Profundo Multi-Família - M=100)', [])),",
        "    ('Método 35 — Meta-Comitê Pré-Treinado (M=100)', results['predictions'].get('Metodo 35 (Ensemble Meta-Comitê Pré-Treinado - M=100)', [])),",
        "    ('Método 34 — Dual Logit Gradient Boosting', results['predictions'].get('Metodo 34 (Ensemble Dual Logit Gradient Boosting - Fusão Hierárquica)', [])),",
        "    ('Método 33 — Bagged Logit Gradient Boosting', results['predictions'].get('Metodo 33 (Ensemble Bagged Logit Gradient Boosting - Meta-Ensemble)', [])),",
        "    ('Método 5 — Gianella + Bayes Global', results['predictions'].get('Metodo 5 (Gianella + Bayes Global)', [])),",
        "    ('Método 4 — Geometria do Acaso (Gianella)', results['predictions'].get('Metodo 4 (Gianella - Geometria do Acaso)', [])),",
        "    ('Método 3 — Bayesiano Conjugado Global', results['predictions'].get('Metodo 3 (Bayesiano Conjugado Global)', [])),",
        "    ('Método 2 — Machine Learning Multi-label', results['predictions'].get('Metodo 2 (Machine Learning Multi-label Calibrado)', [])),",
        "    ('Método 1 — Estatístico Balanceado', results['predictions'].get('Metodo 1 (Estatistico - Balanceado)', [])),",
        "]",
        "",
        "print(f\"{'Estratégia':<50} | {'Dezenas':<23} | {'Soma':>4} | {'Pares':>5}\")",
        "print('-' * 90)",
        "for label, nums in virada_destaques:",
        "    if not nums:",
        "        continue",
        "    dezenas_str = ', '.join(f'{int(d):02d}' for d in sorted(nums))",
        "    soma_val = int(sum(nums))",
        "    pares_val = int(sum(1 for d in nums if int(d) % 2 == 0))",
        "    print(f'{label:<50} | [{dezenas_str}] | {soma_val:>4d} | {pares_val:>5d}')",
        "print('=' * 90)",
        "",
        "# Métricas estruturais TCL do Método 39 (quando disponível)",
        "m39_obj = results.get('m_causal_propensity')",
        "if m39_obj is not None and hasattr(m39_obj, 'top_ticket_metrics_'):",
        "    m39_info = m39_obj.top_ticket_metrics_",
        "    print(",
        "        f\"Método 39 TCL -> Soma={m39_info.get('sum')} (faixa {m39_info.get('sum_bounds')}, válido={m39_info.get('passes_tcl_sum')}) | \"",
        "        f\"Pares={m39_info.get('evens')} (faixa {m39_info.get('even_bounds')}, válido={m39_info.get('passes_parity')})\"",
        "    )",
        "",
        "# Métricas de poda e comparação densa vs esparsa do Método 43 (quando disponível)",
        "m43_obj = results.get('m_lottery_ticket')",
        "if m43_obj is not None and getattr(m43_obj, 'sparsity_', None) is not None:",
        "    print(",
        "        f\"Método 43 LTH -> Rodada vencedora={m43_obj.winning_round_}/{m43_obj.n_prune_rounds} | \"",
        "        f\"Esparsidade={m43_obj.sparsity_ * 100:.2f}% (final={m43_obj.final_sparsity_ * 100:.2f}%) | \"",
        "        f\"Val BCE densa={m43_obj.dense_val_loss_:.5f} vs ticket={m43_obj.ticket_val_loss_:.5f} \"",
        "        f\"(ticket<=densa={m43_obj.ticket_beats_dense_})\"",
        "    )",
    ])

    return [
        _make_markdown_cell(nb_name, "virada_3100", md, meta_flag=VIRADA_META_KEY),
        _make_code_cell(nb_name, "virada_3100", code, meta_flag=VIRADA_META_KEY),
    ]


def _preserve_existing_execution_state(new_cells: List[dict], old_by_id: Dict[str, dict]) -> None:
    """Preserva execution_count e outputs quando o código-fonte da célula não mudou."""
    for cell in new_cells:
        if cell.get("cell_type") != "code":
            continue
        old = old_by_id.get(cell.get("id", ""))
        if old and old.get("cell_type") == "code" and old.get("source") == cell.get("source"):
            cell["execution_count"] = old.get("execution_count")
            cell["outputs"] = old.get("outputs", [])


def _sync_single_notebook(nb_path: Path, symbols: Dict[str, str], check_only: bool = False) -> bool:
    """Sincroniza um único notebook. Retorna True se houve mudança (ou se --check detectou divergência)."""
    nb_name = nb_path.name
    original_text = nb_path.read_text(encoding="utf-8")
    nb = json.loads(original_text)
    old_cells = nb.get("cells", [])
    old_by_id = {c.get("id", ""): c for c in old_cells if c.get("id")}

    # 1. Remove células geradas anteriormente (tanto apêndice quanto seção Virada) para reinserção idempotente
    base_cells: List[dict] = []
    for cell in old_cells:
        meta = cell.get("metadata", {})
        if meta.get(GENERATED_META_KEY) or meta.get(VIRADA_META_KEY):
            continue
        base_cells.append(cell)

    # 2. Limpeza cirúrgica na célula de setup [01] e no comentário de consenso [11]
    consensus_cell_idx: Optional[int] = None
    for idx, cell in enumerate(base_cells):
        if cell.get("cell_type") != "code":
            continue
        src = "".join(cell.get("source", []))
        new_src = src

        if "from mega_sena_models import (" in new_src:
            new_src = _clean_setup_imports(new_src)

        if STALE_CONSENSUS_COMMENT in new_src or UPDATED_CONSENSUS_COMMENT in new_src:
            new_src = new_src.replace(STALE_CONSENSUS_COMMENT, UPDATED_CONSENSUS_COMMENT)
            consensus_cell_idx = idx

        if new_src != src:
            cell["source"] = _to_source_lines(new_src)

    # 3. Insere a seção especial Mega-Sena da Virada (3100) em megasena.ipynb logo após a célula de consenso
    if nb_name == "megasena.ipynb":
        virada_cells = _build_virada_cells(nb_name)
        _preserve_existing_execution_state(virada_cells, old_by_id)
        if consensus_cell_idx is not None:
            insert_pos = consensus_cell_idx + 1
            base_cells[insert_pos:insert_pos] = virada_cells
        else:
            base_cells.extend(virada_cells)

    # 4. Acrescenta o Apêndice Técnico com o código-fonte completo dos métodos
    appendix_cells = _build_appendix_cells(nb_name, symbols)
    _preserve_existing_execution_state(appendix_cells, old_by_id)
    new_cells = base_cells + appendix_cells

    # Compara semanticamente (ignora diferenças de formatação JSON geradas pelo nbconvert)
    def _cell_signature(cells: List[dict]) -> List[Tuple[str, str, List[str]]]:
        return [(c.get("cell_type", ""), c.get("id", ""), c.get("source", [])) for c in cells]

    changed = (_cell_signature(new_cells) != _cell_signature(old_cells))
    nb["cells"] = new_cells

    if changed and not check_only:
        updated_text = json.dumps(nb, indent=1, ensure_ascii=False)
        nb_path.write_text(updated_text, encoding="utf-8")

    return changed


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Sincroniza o código-fonte dos métodos (AST) nos notebooks do projeto."
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Apenas verifica se os notebooks estão sincronizados (retorna código 1 se houver divergência).",
    )
    args = parser.parse_args(argv)

    if not MODELS_FILE.exists():
        print(f"[ERRO] Arquivo não encontrado: {MODELS_FILE}", file=sys.stderr)
        return 2
    if not METODO39_FILE.exists():
        print(f"[ERRO] Arquivo não encontrado: {METODO39_FILE}", file=sys.stderr)
        return 2

    _, symbols = _extract_top_level_symbols(MODELS_FILE)
    _validate_symbol_coverage(symbols)

    any_changed = False
    for nb_name in TARGET_NOTEBOOKS:
        nb_path = NOTEBOOKS_DIR / nb_name
        if not nb_path.exists():
            print(f"[AVISO] Notebook não encontrado: {nb_path}", file=sys.stderr)
            continue
        changed = _sync_single_notebook(nb_path, symbols, check_only=args.check)
        status = "DESATUALIZADO" if (changed and args.check) else ("ATUALIZADO" if changed else "OK (sem mudanças)")
        print(f"[{status}] {nb_name}")
        any_changed = any_changed or changed

    if args.check and any_changed:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
