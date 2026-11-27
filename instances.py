"""
instances.py
============
Geração e leitura de instâncias maiores do problema de Seleção de Projetos.
Módulo NOVO: não altera `methods.py`; apenas o utiliza (via `to_model`).

Formato JSON de uma instância (autocontido, lido também por `verifier.py`):
{
  "name": "...", "seed": 1, "n": 30, "budget": 123,
  "costs": [...], "profits": [...],
  "constraints": [ {"name": "...", "kind": "...", "coeffs": {"0": 1, "3": -1},
                    "op": "<=", "rhs": 0}, ... ]
}
Índices de projetos são 0-based. `kind` ∈ {cardinality, dependency, exclusion,
at_least_one} e serve apenas para contagem/relatório.
"""

from __future__ import annotations

import json
import random
from typing import Any

from methods import Project, ProjectSelectionModel


def generate_instance(
    n: int,
    seed: int,
    budget_ratio: float = 0.4,
    n_dep: int | None = None,
    n_excl: int | None = None,
    n_alo: int | None = None,
    card_ratio: float = 0.5,
    name: str | None = None,
) -> dict[str, Any]:
    """
    Gera uma instância aleatória reprodutível (semente `seed`).

    - custos inteiros em [10, 60]; retornos correlacionados ao custo
      (p ≈ c * U(0.85, 1.25) + ruído), regime tipicamente difícil para knapsack;
    - B = round(budget_ratio * soma dos custos);
    - cardinalidade máxima K = round(card_ratio * n);
    - `n_dep` dependências (x_i <= x_j), `n_excl` exclusões mútuas de pares e
      `n_alo` restrições "pelo menos um do grupo" (grupos de 2 a 3 projetos);
      por padrão ≈ n/2, n/3 e n/6 respectivamente.
    - Viabilidade garantida: sorteia-se uma solução "plantada" x0 com custo
      <= B e |x0| <= K, e só se aceitam restrições lógicas satisfeitas por x0.
    """
    rng = random.Random(seed)
    n_dep = n // 2 if n_dep is None else n_dep
    n_excl = n // 3 if n_excl is None else n_excl
    n_alo = max(1, n // 6) if n_alo is None else n_alo

    costs = [rng.randint(10, 60) for _ in range(n)]
    profits = [max(1, round(c * rng.uniform(0.85, 1.25) + rng.randint(-3, 3))) for c in costs]
    budget = max(1, round(budget_ratio * sum(costs)))
    k_max = max(1, round(card_ratio * n))

    # solução plantada (garante instância viável)
    order = list(range(n))
    rng.shuffle(order)
    x0 = [0] * n
    spent, cnt = 0, 0
    for i in order[: max(1, n // 4)]:
        if spent + costs[i] <= budget and cnt < k_max:
            x0[i] = 1
            spent += costs[i]
            cnt += 1
    if cnt == 0:  # garante ao menos um projeto
        i = min(range(n), key=lambda j: costs[j])
        x0[i] = 1

    cons: list[dict[str, Any]] = [
        {"name": "cardinality_max", "kind": "cardinality",
         "coeffs": {str(i): 1 for i in range(n)}, "op": "<=", "rhs": k_max}
    ]

    def seen(kind: str, key: tuple) -> bool:
        return key in used and kind in used[key]

    used: set = set()
    k = 0
    tries = 0
    while k < n_dep and tries < 50 * (n_dep + 1):  # x_i <= x_j  (i só se j)
        tries += 1
        i, j = rng.sample(range(n), 2)
        if x0[i] <= x0[j] and ("d", i, j) not in used:
            used.add(("d", i, j))
            cons.append({"name": f"dep_{i}_le_{j}", "kind": "dependency",
                         "coeffs": {str(i): 1, str(j): -1}, "op": "<=", "rhs": 0})
            k += 1
    k, tries = 0, 0
    while k < n_excl and tries < 50 * (n_excl + 1):  # x_i + x_j <= 1
        tries += 1
        i, j = sorted(rng.sample(range(n), 2))
        if x0[i] + x0[j] <= 1 and ("e", i, j) not in used:
            used.add(("e", i, j))
            cons.append({"name": f"excl_{i}_{j}", "kind": "exclusion",
                         "coeffs": {str(i): 1, str(j): 1}, "op": "<=", "rhs": 1})
            k += 1
    k, tries = 0, 0
    while k < n_alo and tries < 50 * (n_alo + 1):  # sum_{g} x >= 1
        tries += 1
        g = sorted(rng.sample(range(n), rng.randint(2, 3)))
        key = ("a", tuple(g))
        if sum(x0[i] for i in g) >= 1 and key not in used:
            used.add(key)
            cons.append({"name": f"alo_{'_'.join(map(str, g))}", "kind": "at_least_one",
                         "coeffs": {str(i): 1 for i in g}, "op": ">=", "rhs": 1})
            k += 1

    return {
        "name": name or f"inst_n{n}_s{seed}",
        "seed": seed, "n": n, "budget": budget,
        "costs": costs, "profits": profits, "constraints": cons,
    }


def count_logical(inst: dict[str, Any]) -> int:
    """Número de restrições lógicas (tudo exceto cardinalidade)."""
    return sum(1 for c in inst["constraints"] if c["kind"] != "cardinality")


def save_instance(inst: dict[str, Any], path: str) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(inst, f, ensure_ascii=False, indent=1)


def load_instance(path: str) -> dict[str, Any]:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def to_model(inst: dict[str, Any]) -> ProjectSelectionModel:
    """Converte a instância JSON em `ProjectSelectionModel` (usado pelo solver B&B)."""
    model = ProjectSelectionModel(
        [Project(f"P{i + 1}", cost=c, profit=p)
         for i, (c, p) in enumerate(zip(inst["costs"], inst["profits"]))]
    )
    model.add_budget_constraint("budget", budget=inst["budget"])
    for c in inst["constraints"]:
        model.add_constraint(c["name"], {int(i): v for i, v in c["coeffs"].items()}, c["op"], c["rhs"])
    return model
