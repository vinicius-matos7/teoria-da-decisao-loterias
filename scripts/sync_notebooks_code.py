"""
scripts/sync_notebooks_code.py
==============================
Gerador AST idempotente que mantém `mega_sena_models.py` e
`metodo_39_nobre_stephens.py` como fonte única de verdade e injeta/atualiza
células organizadas com o código-fonte de implementação de cada método nos
notebooks (`megasena.ipynb`, `lotofacil.ipynb`, `quina.ipynb`).

Também aplica correções pontuais de manutenção:
- Remove imports duplicados e adiciona imports ausentes na célula de setup.
- Atualiza o comentário desatualizado na célula de consenso (39 métodos / 43 entradas).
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
import os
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
]

STALE_CONSENSUS_COMMENT = "# Apuração de Consenso entre os 7 Modelos"
UPDATED_CONSENSUS_COMMENT = "# Apuração de Consenso entre os 39 Métodos (43 entradas em predictions)"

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
        "sec_14_orchestrator",
        "14. Orquestrador Consolidado (`run_all_methods` & `run_all_lottery_methods`)",
        "Execução integrada dos 39 métodos numerados (43 entradas em `predictions`), consenso bayesiano e tabela comparativa.",
        [
            "run_all_methods",
            "run_all_lottery_methods",
        ],
    ),
]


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


def _build_appendix_cells(nb_name: str, symbols: Dict[str, str], metodo39_src: str) -> List[dict]:
    cells: List[dict] = []

    toc_lines = [
        "---",
        "",
        "## Apêndice Técnico — Código-Fonte Completo de Implementação dos Métodos (1 a 39)",
        "",
        "> **Fonte única de verdade:** Esta seção é gerada e atualizada automaticamente via AST por `scripts/sync_notebooks_code.py` a partir de `mega_sena_models.py` e `metodo_39_nobre_stephens.py`. Não edite estas células manualmente; edite o módulo Python e reexecute o gerador.",
        "",
        "### Índice das Implementações",
    ]
    for _, title, _, _ in SECTION_SPECS:
        toc_lines.append(f"- **{title}**")
    toc_lines.append("- **15. Script Dedicado do Método 39 (`metodo_39_nobre_stephens.py`)**")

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
        md = f"### {title}\n\n{desc}"
        cells.append(_make_markdown_cell(nb_name, sec_id, md))

        header = f"# [AUTO-GERADO por scripts/sync_notebooks_code.py] Fonte: mega_sena_models.py — {title}"
        parts = [header] + [symbols[name] for name in names]
        cells.append(_make_code_cell(nb_name, sec_id, "\n\n".join(parts)))

    # Script dedicado metodo_39_nobre_stephens.py (somente a função executar_metodo_39, sem __main__)
    _, m39_symbols = _extract_top_level_symbols(METODO39_FILE)
    if "executar_metodo_39" not in m39_symbols:
        raise ValueError("Função executar_metodo_39 não encontrada em metodo_39_nobre_stephens.py")

    m39_md = (
        "### 15. Script Dedicado do Método 39 (`metodo_39_nobre_stephens.py`)\n\n"
        "Função utilitária `executar_metodo_39` extraída de `metodo_39_nobre_stephens.py` "
        "(Stephens, Nobre, Moodie & Schmidt, 2023; Nobre, 2021)."
    )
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
        "    ('Método 39 — Causal Propensão (Nobre-Stephens)', results['predictions'].get('Metodo 39 (Ensemble Causal Propensao - Nobre-Stephens)', [])),",
        "    ('Método 38 — Super-Comitê de Elite (M=100)', results['predictions'].get('Metodo 38 (Ensemble Super-Comite de Elite - M=100)', [])),",
        "    ('Método 37 — Comitê de Gianella (M=100)', results['predictions'].get('Metodo 37 (Ensemble Comite de Gianella - M=100)', [])),",
        "    ('Método 36 — Comitê Profundo Multi-Família (M=100)', results['predictions'].get('Metodo 36 (Ensemble Comitê Profundo Multi-Família - M=100)', [])),",
        "    ('Método 35 — Meta-Comitê Pré-Treinado (M=100)', results['predictions'].get('Metodo 35 (Ensemble Meta-Comitê Pré-Treinado - M=100)', [])),",
        "    ('Método 34 — Dual Logit Gradient Boosting', results['predictions'].get('Metodo 34 (Ensemble Dual Logit Gradient Boosting - Fusão Hierárquica)', [])),",
        "    ('Método 33 — Bagged Logit Gradient Boosting', results['predictions'].get('Metodo 33 (Ensemble Bagged Logit Gradient Boosting - Meta-Ensemble)', [])),",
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


def _sync_single_notebook(nb_path: Path, symbols: Dict[str, str], metodo39_src: str, check_only: bool = False) -> bool:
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
    appendix_cells = _build_appendix_cells(nb_name, symbols, metodo39_src)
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
    metodo39_src = METODO39_FILE.read_text(encoding="utf-8")

    any_changed = False
    for nb_name in TARGET_NOTEBOOKS:
        nb_path = NOTEBOOKS_DIR / nb_name
        if not nb_path.exists():
            print(f"[AVISO] Notebook não encontrado: {nb_path}", file=sys.stderr)
            continue
        changed = _sync_single_notebook(nb_path, symbols, metodo39_src, check_only=args.check)
        status = "DESATUALIZADO" if (changed and args.check) else ("ATUALIZADO" if changed else "OK (sem mudanças)")
        print(f"[{status}] {nb_name}")
        any_changed = any_changed or changed

    if args.check and any_changed:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
