"""
instances.py
============
Geração e leitura de instâncias maiores do problema de Seleção de Projetos.
Módulo NOVO: não altera `methods.py`; apenas o utiliza (via `to_model`).

Formato JSON de uma instância (autocontido e lido também por `verifier.py`):
{
  "name": "...",
  "seed": 1,
  "n": 30,
  "budget": 123,
  "costs": [...],
  "profits": [...],
  "constraints": [
    {
      "name": "...",
      "kind": "dependency",
      "coeffs": {"0": 1, "3": -1},
      "op": "<=",
      "rhs": 0
    }
  ]
}
Os índices dos projetos começam em zero. O campo `kind` identifica o tipo de
restrição e é usado apenas em contagens e relatórios.
"""

from __future__ import annotations

import json
import math
import random
from typing import Any

from methods import Project, ProjectSelectionModel


def generate_instance(
    n: int,
    seed: int,
    budget_ratio: float = 0.4,
    n_dep: int | None = None,
    n_excl: int | None = None,
    name: str | None = None,
) -> dict[str, Any]:
    """
    Cria uma instância aleatória reproduzível a partir de uma semente.

    Parâmetros:
        n:
            Número de projetos da instância.
        seed:
            Semente aleatória. A mesma semente e os mesmos parâmetros produzem
            os mesmos custos, retornos e restrições.
        budget_ratio:
            Fração da soma dos custos que será usada como orçamento. Por
            exemplo, 0.4 define um orçamento de aproximadamente 40% do custo
            total de todos os projetos.
        n_dep:
            Número de restrições de dependência. Se não for informado, usa
            aproximadamente metade do número de projetos.
        n_excl:
            Número de restrições de exclusão entre pares. Se não for informado,
            usa aproximadamente um terço do número de projetos.
        name:
            Nome opcional da instância. Se omitido, o nome é formado a partir
            do número de projetos e da semente.

    Os custos são inteiros entre 10 e 60. Os retornos brutos são sorteados entre
    130% e 180% do custo, garantindo retorno bruto maior que o investimento.
    Uma solução viável é escolhida antes das restrições lógicas; cada restrição
    sorteada precisa ser compatível com essa solução.
    """
    rng = random.Random(seed)

    if n_dep is None:
        n_dep = n // 2
    if n_excl is None:
        n_excl = n // 3
    costs = []
    for _project_index in range(n):
        project_cost = rng.randint(10, 60)
        costs.append(project_cost)

    profits = []
    for project_cost in costs:
        profit_variation = rng.uniform(1.3, 1.8)
        random_adjustment = rng.randint(-3, 3)
        minimum_return = math.ceil(project_cost * 1.3)
        maximum_return = math.floor(project_cost * 1.8)
        project_profit = round(
            project_cost * profit_variation + random_adjustment
        )
        project_profit = min(
            maximum_return,
            max(minimum_return, project_profit),
        )
        profits.append(project_profit)

    total_cost = 0
    for project_cost in costs:
        total_cost += project_cost

    budget_before_rounding = budget_ratio * total_cost
    rounded_budget = round(budget_before_rounding)
    budget = rounded_budget
    if budget < 1:
        budget = 1

    # Monta uma seleção que cabe no orçamento e respeita as restrições sorteadas.
    shuffled_project_indices = []
    for project_index in range(n):
        shuffled_project_indices.append(project_index)
    rng.shuffle(shuffled_project_indices)

    planted_solution = []
    for _project_index in range(n):
        planted_solution.append(0)
    planted_cost = 0
    number_of_candidate_projects = n // 4
    if number_of_candidate_projects < 1:
        number_of_candidate_projects = 1

    candidate_project_indices = shuffled_project_indices[:number_of_candidate_projects]

    for project_index in candidate_project_indices:
        new_cost = planted_cost + costs[project_index]
        below_budget = new_cost <= budget

        if below_budget:
            planted_solution[project_index] = 1
            planted_cost = new_cost

    constraints: list[dict[str, Any]] = []

    used_constraint_keys: set[tuple[Any, ...]] = set()

    dependency_count = 0
    dependency_attempt_count = 0
    maximum_dependency_attempts = 50 * (n_dep + 1)
    while (
        dependency_count < n_dep
        and dependency_attempt_count < maximum_dependency_attempts
    ):
        dependency_attempt_count += 1
        sampled_project_indices = rng.sample(range(n), 2)
        dependent_index = sampled_project_indices[0]
        required_index = sampled_project_indices[1]

        planted_solution_respects_dependency = (
            planted_solution[dependent_index] <= planted_solution[required_index]
        )
        dependency_key = ("d", dependent_index, required_index)
        dependency_is_new = dependency_key not in used_constraint_keys

        if planted_solution_respects_dependency and dependency_is_new:
            used_constraint_keys.add(dependency_key)

            dependency_constraint = {
                "name": f"dep_{dependent_index}_le_{required_index}",
                "kind": "dependency",
                "coeffs": {
                    str(dependent_index): 1,
                    str(required_index): -1,
                },
                "op": "<=",
                "rhs": 0,
            }
            constraints.append(dependency_constraint)
            dependency_count += 1

    exclusion_count = 0
    exclusion_attempt_count = 0
    maximum_exclusion_attempts = 50 * (n_excl + 1)
    while (
        exclusion_count < n_excl
        and exclusion_attempt_count < maximum_exclusion_attempts
    ):
        exclusion_attempt_count += 1
        sampled_project_indices = rng.sample(range(n), 2)
        sorted_project_indices = sorted(sampled_project_indices)
        first_index = sorted_project_indices[0]
        second_index = sorted_project_indices[1]

        planted_solution_respects_exclusion = (
            planted_solution[first_index] + planted_solution[second_index] <= 1
        )
        exclusion_key = ("e", first_index, second_index)
        exclusion_is_new = exclusion_key not in used_constraint_keys

        if planted_solution_respects_exclusion and exclusion_is_new:
            used_constraint_keys.add(exclusion_key)

            exclusion_constraint = {
                "name": f"excl_{first_index}_{second_index}",
                "kind": "exclusion",
                "coeffs": {
                    str(first_index): 1,
                    str(second_index): 1,
                },
                "op": "<=",
                "rhs": 1,
            }
            constraints.append(exclusion_constraint)
            exclusion_count += 1

    instance_name = name
    if instance_name is None:
        instance_name = f"inst_n{n}_s{seed}"

    return {
        "name": instance_name,
        "seed": seed,
        "n": n,
        "budget": budget,
        "costs": costs,
        "profits": profits,
        "constraints": constraints,
    }


def count_logical(inst: dict[str, Any]) -> int:
    """Conta restrições lógicas, ignorando limites de cardinalidade legados."""
    logical_count = 0
    for constraint in inst["constraints"]:
        is_logical_constraint = constraint["kind"] != "cardinality"
        if is_logical_constraint:
            logical_count += 1
    return logical_count


def save_instance(inst: dict[str, Any], path: str) -> None:
    """Grava uma instância em JSON legível por humanos."""
    with open(path, "w", encoding="utf-8") as f:
        json.dump(inst, f, ensure_ascii=False, indent=1)


def load_instance(path: str) -> dict[str, Any]:
    """Carrega uma instância gravada em JSON."""
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def to_model(inst: dict[str, Any]) -> ProjectSelectionModel:
    """Converte a instância JSON em `ProjectSelectionModel` (usado pelo solver B&B)."""
    projects = []
    for project_index, (cost, profit) in enumerate(
        zip(inst["costs"], inst["profits"])
    ):
        project_name = f"P{project_index + 1}"
        project = Project(project_name, cost=cost, profit=profit)
        projects.append(project)

    model = ProjectSelectionModel(projects)
    model.add_budget_constraint("budget", budget=inst["budget"])

    for constraint in inst["constraints"]:
        coefficients = {}
        for project_index, coefficient in constraint["coeffs"].items():
            coefficients[int(project_index)] = coefficient

        model.add_constraint(
            constraint["name"],
            coefficients,
            constraint["op"],
            constraint["rhs"],
        )

    return model
