"""Testes de aceitação e rejeição de resultados pelo verificador."""

from __future__ import annotations

import json
from typing import Any

from instances import generate_instance
from verifier import verify


def load_saved_solution(instance_name: str) -> dict[str, Any]:
    """Lê do disco a solução salva para uma instância."""
    solution_path = f"inst/solutions/{instance_name}.sol.json"

    with open(solution_path, encoding="utf-8") as solution_file:
        solution_data = json.load(solution_file)

    return solution_data


def test_accepts_solver_output() -> None:
    """Aceita uma solução gerada pelo solver para uma instância maior."""
    instance = generate_instance(30, 1)
    solution = load_saved_solution("inst_n30_s1")

    report = verify(instance, solution)

    assert report["ok"]


def test_rejects_budget_violation() -> None:
    """Rejeita uma seleção que excede o orçamento."""
    instance = generate_instance(30, 1)
    solution = load_saved_solution("inst_n30_s1")

    solution["x"] = [1] * 30
    solution["z"] = sum(instance["profits"])

    report = verify(instance, solution)

    assert not report["ok"]


def test_rejects_wrong_objective() -> None:
    """Rejeita uma solução cujo retorno declarado não corresponde ao vetor."""
    instance = generate_instance(30, 1)
    solution = load_saved_solution("inst_n30_s1")
    solution["z"] += 1

    report = verify(instance, solution)

    assert not report["ok"]


def test_rejects_suboptimal_claimed_optimal() -> None:
    """Rejeita uma solução viável que declara incorretamente ser ótima."""
    instance = generate_instance(20, 1)
    solution = load_saved_solution("inst_n20_s1")

    selected_project_index = solution["x"].index(1)
    solution["x"][selected_project_index] = 0

    recalculated_profit = 0
    for project_index, selected in enumerate(solution["x"]):
        project_profit = instance["profits"][project_index]
        recalculated_profit += project_profit * selected
    solution["z"] = recalculated_profit

    report = verify(instance, solution)

    contains_optimality_or_feasibility_error = False
    for error in report["errors"]:
        if "não ótima" in error or "viol" in error:
            contains_optimality_or_feasibility_error = True

    assert not report["ok"]
    assert contains_optimality_or_feasibility_error


def test_rejects_non_binary_fractional_value() -> None:
    """Rejeita valores fracionários em x em vez de arredondá-los para 0 ou 1."""
    instance = generate_instance(10, 1)
    solution = load_saved_solution("inst_n10_s1")

    selected_project_index = solution["x"].index(1)
    solution["x"][selected_project_index] = 0.6

    report = verify(instance, solution)

    assert not report["ok"]
    assert "x contém valores fora de {0,1}" in report["errors"]


def test_rejects_bad_binary_value() -> None:
    """Rejeita um valor inteiro que não pertence ao conjunto {0, 1}."""
    instance = generate_instance(10, 1)
    invalid_solution = {
        "status": "OPTIMAL",
        "x": [2] + [0] * 9,
        "z": 0,
    }

    report = verify(instance, invalid_solution)

    assert not report["ok"]
