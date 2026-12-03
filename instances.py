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
        n_alo:
            Número de restrições que exigem escolher ao menos um projeto de um
            grupo de dois ou três projetos. Se não for informado, usa
            aproximadamente um sexto do número de projetos, com mínimo de um.
        card_ratio:
            Fração de projetos que pode ser escolhida, usada para definir o
            limite de cardinalidade.
        name:
            Nome opcional da instância. Se omitido, o nome é formado a partir
            do número de projetos e da semente.

    Os custos são inteiros entre 10 e 60. Os retornos são gerados próximos dos
    custos, com variação aleatória. Uma solução viável é escolhida antes das
    restrições lógicas; cada restrição sorteada precisa ser compatível com essa
    solução.
    """
    rng = random.Random(seed)

    if n_dep is None:
        n_dep = n // 2
    if n_excl is None:
        n_excl = n // 3
    if n_alo is None:
        n_alo = max(1, n // 6)

    costs = []
    for _project_index in range(n):
        project_cost = rng.randint(10, 60)
        costs.append(project_cost)

    profits = []
    for project_cost in costs:
        profit_variation = rng.uniform(0.85, 1.25)
        random_adjustment = rng.randint(-3, 3)
        project_profit = round(project_cost * profit_variation + random_adjustment)
        if project_profit < 1:
            project_profit = 1
        profits.append(project_profit)

    total_cost = 0
    for project_cost in costs:
        total_cost += project_cost

    budget_before_rounding = budget_ratio * total_cost
    rounded_budget = round(budget_before_rounding)
    budget = rounded_budget
    if budget < 1:
        budget = 1

    cardinality_before_rounding = card_ratio * n
    rounded_cardinality_limit = round(cardinality_before_rounding)
    k_max = rounded_cardinality_limit
    if k_max < 1:
        k_max = 1

    # Monta uma seleção que respeita o orçamento e a cardinalidade máxima.
    shuffled_project_indices = []
    for project_index in range(n):
        shuffled_project_indices.append(project_index)
    rng.shuffle(shuffled_project_indices)

    planted_solution = []
    for _project_index in range(n):
        planted_solution.append(0)
    planted_cost = 0
    planted_project_count = 0
    number_of_candidate_projects = n // 4
    if number_of_candidate_projects < 1:
        number_of_candidate_projects = 1

    candidate_project_indices = shuffled_project_indices[:number_of_candidate_projects]

    for project_index in candidate_project_indices:
        new_cost = planted_cost + costs[project_index]
        below_budget = new_cost <= budget
        below_cardinality_limit = planted_project_count < k_max

        if below_budget and below_cardinality_limit:
            planted_solution[project_index] = 1
            planted_cost = new_cost
            planted_project_count += 1

    if planted_project_count == 0:
        # Seleciona o projeto mais barato se nenhum candidato couber.
        cheapest_project_index = 0
        for project_index in range(1, n):
            if costs[project_index] < costs[cheapest_project_index]:
                cheapest_project_index = project_index

        planted_solution[cheapest_project_index] = 1

    constraints: list[dict[str, Any]] = []

    cardinality_coefficients = {}
    for project_index in range(n):
        cardinality_coefficients[str(project_index)] = 1

    cardinality_constraint = {
        "name": "cardinality_max",
        "kind": "cardinality",
        "coeffs": cardinality_coefficients,
        "op": "<=",
        "rhs": k_max,
    }
    constraints.append(cardinality_constraint)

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

    at_least_one_count = 0
    at_least_one_attempt_count = 0
    maximum_at_least_one_attempts = 50 * (n_alo + 1)
    while (
        at_least_one_count < n_alo
        and at_least_one_attempt_count < maximum_at_least_one_attempts
    ):
        at_least_one_attempt_count += 1
        group_size = rng.randint(2, 3)
        group_indices = sorted(rng.sample(range(n), group_size))
        group_key = ("a", tuple(group_indices))

        selected_projects_in_group = 0
        for project_index in group_indices:
            selected_projects_in_group += planted_solution[project_index]

        planted_solution_respects_group = selected_projects_in_group >= 1
        group_is_new = group_key not in used_constraint_keys

        if planted_solution_respects_group and group_is_new:
            used_constraint_keys.add(group_key)
            group_name_parts = []
            for project_index in group_indices:
                group_name_parts.append(str(project_index))
            group_name = "_".join(group_name_parts)

            group_coefficients = {}
            for project_index in group_indices:
                group_coefficients[str(project_index)] = 1

            at_least_one_constraint = {
                "name": f"alo_{group_name}",
                "kind": "at_least_one",
                "coeffs": group_coefficients,
                "op": ">=",
                "rhs": 1,
            }

            constraints.append(at_least_one_constraint)
            at_least_one_count += 1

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
    """Número de restrições lógicas (tudo exceto cardinalidade)."""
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
