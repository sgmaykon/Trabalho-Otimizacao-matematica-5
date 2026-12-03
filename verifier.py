"""
verifier.py
===========
Verifica uma solução sem importar o código do Branch-and-Bound em methods.py.

O verificador confere:
    1. Se o vetor x tem N valores binários.
    2. Se a seleção respeita o orçamento e as restrições da instância.
    3. Se o retorno declarado é igual ao retorno recalculado.
    4. Opcionalmente, se o retorno é ótimo:
       - para N <= 20, enumera todas as combinações;
       - para N > 20, formula um MILP com scipy.optimize.milp.

A verificação para N > 20 usa a interface MILP do SciPy, cujo backend também é
HiGHS. Portanto, é uma formulação e uma rotina diferentes do Branch-and-Bound
deste projeto, mas não um backend de otimização independente.

Uso:
    python verifier.py inst/inst_n30_s1.json inst/solutions/inst_n30_s1.sol.json
"""

from __future__ import annotations

import json
import sys
from itertools import product
from typing import Any

try:
    import numpy as np
    from scipy.optimize import Bounds, LinearConstraint, milp
except ModuleNotFoundError:
    np = None
    Bounds = None
    LinearConstraint = None
    milp = None


FEASIBILITY_TOLERANCE = 1e-9
OBJECTIVE_TOLERANCE = 1e-6


def _binary_vector_errors(
    instance: dict[str, Any],
    solution: list[int | float],
) -> list[str]:
    """Confere se x tem N posições e se cada valor é exatamente 0 ou 1."""
    number_of_projects = instance["n"]

    if len(solution) != number_of_projects:
        error_message = (
            f"tamanho de x = {len(solution)} != N = {number_of_projects}"
        )
        return [error_message]

    for value in solution:
        is_boolean = isinstance(value, bool)
        is_binary_number = value == 0 or value == 1

        if is_boolean or not is_binary_number:
            return ["x contém valores fora de {0,1}"]

    return []


def check_feasibility(
    instance: dict[str, Any],
    solution: list[int | float],
) -> list[str]:
    """Retorna as violações encontradas; lista vazia significa solução viável."""
    errors = []
    number_of_projects = instance["n"]

    binary_vector_errors = _binary_vector_errors(instance, solution)
    if len(binary_vector_errors) > 0:
        return binary_vector_errors

    total_cost = 0
    for project_index in range(number_of_projects):
        project_cost = instance["costs"][project_index]
        selected = solution[project_index]
        total_cost += project_cost * selected

    budget = instance["budget"]
    if total_cost > budget + FEASIBILITY_TOLERANCE:
        errors.append(f"orçamento violado: {total_cost} > {budget}")

    for constraint in instance["constraints"]:
        left_hand_side = 0
        for project_index_text, coefficient in constraint["coeffs"].items():
            project_index = int(project_index_text)
            selected = solution[project_index]
            left_hand_side += coefficient * selected

        right_hand_side = constraint["rhs"]
        operator = constraint["op"]

        if operator == "<=":
            is_satisfied = (
                left_hand_side <= right_hand_side + FEASIBILITY_TOLERANCE
            )
        elif operator == ">=":
            is_satisfied = (
                left_hand_side >= right_hand_side - FEASIBILITY_TOLERANCE
            )
        elif operator == "==":
            difference = abs(left_hand_side - right_hand_side)
            is_satisfied = difference <= FEASIBILITY_TOLERANCE
        else:
            errors.append(
                f"{constraint['name']}: operador inválido '{operator}'"
            )
            continue

        if not is_satisfied:
            error_message = (
                f"{constraint['name']}: {left_hand_side} "
                f"{operator} {right_hand_side} violada"
            )
            errors.append(error_message)

    return errors


def objective(instance: dict[str, Any], solution: list[int]) -> float:
    """Calcula o retorno total da seleção."""
    total_profit = 0
    for project_index, selected in enumerate(solution):
        project_profit = instance["profits"][project_index]
        total_profit += project_profit * selected

    return float(total_profit)


def _exhaustive_opt(instance: dict[str, Any]) -> float | None:
    """Encontra o ótimo enumerando todas as soluções binárias."""
    best_profit = None
    number_of_projects = instance["n"]

    for candidate_tuple in product((0, 1), repeat=number_of_projects):
        candidate_solution = list(candidate_tuple)
        feasibility_errors = check_feasibility(instance, candidate_solution)

        if len(feasibility_errors) == 0:
            candidate_profit = objective(instance, candidate_solution)

            if best_profit is None or candidate_profit > best_profit:
                best_profit = candidate_profit

    return best_profit


def _milp_opt(instance: dict[str, Any]) -> float | None:
    """Encontra o ótimo usando a interface MILP do SciPy e o backend HiGHS."""
    if np is None or Bounds is None or LinearConstraint is None or milp is None:
        raise ModuleNotFoundError(
            "A verificação de instâncias com N > 20 requer numpy e scipy."
        )

    number_of_projects = instance["n"]

    # A primeira linha representa o orçamento.
    constraint_rows = []
    budget_row = np.array(instance["costs"], dtype=float)
    constraint_rows.append(budget_row)

    lower_bounds = [-np.inf]
    upper_bounds = [float(instance["budget"])]

    for constraint in instance["constraints"]:
        coefficient_row = np.zeros(number_of_projects)

        for project_index_text, coefficient in constraint["coeffs"].items():
            project_index = int(project_index_text)
            coefficient_row[project_index] = coefficient

        constraint_rows.append(coefficient_row)

        operator = constraint["op"]
        right_hand_side = float(constraint["rhs"])

        if operator == "<=":
            lower_bounds.append(-np.inf)
            upper_bounds.append(right_hand_side)
        elif operator == ">=":
            lower_bounds.append(right_hand_side)
            upper_bounds.append(np.inf)
        elif operator == "==":
            lower_bounds.append(right_hand_side)
            upper_bounds.append(right_hand_side)
        else:
            raise ValueError(f"operador inválido: {operator}")

    profit_coefficients = np.array(instance["profits"], dtype=float)
    minimization_objective = -profit_coefficients
    variable_integrality = np.ones(number_of_projects)
    variable_bounds = Bounds(0, 1)
    linear_constraints = LinearConstraint(
        np.array(constraint_rows),
        lower_bounds,
        upper_bounds,
    )

    result = milp(
        minimization_objective,
        integrality=variable_integrality,
        bounds=variable_bounds,
        constraints=linear_constraints,
        options={"mip_rel_gap": 0.0},
    )

    if result.status != 0:
        return None

    return -float(result.fun)


def verify(
    instance: dict[str, Any],
    solution_data: dict[str, Any],
    check_optimality: bool = True,
) -> dict[str, Any]:
    """
    Confere a solução e retorna um relatório com o resultado das verificações.

    Se `check_optimality` for False, o verificador confere formato, viabilidade
    e objetivo, mas não executa enumeração nem chama o solver MILP.
    """
    report = {
        "ok": True,
        "errors": [],
        "z_recomputed": None,
        "z_reference": None,
        "reference_solver": None,
    }

    status = solution_data.get("status")
    supplied_solution = solution_data.get("x")
    declared_profit = solution_data.get("z")

    if supplied_solution is None:
        if status == "OPTIMAL":
            report["errors"].append("status OPTIMAL sem vetor x")
        elif (
            status == "INFEASIBLE"
            and check_optimality
            and _milp_opt(instance) is not None
        ):
            report["errors"].append(
                "declarou INFEASIBLE, mas o MILP encontrou uma solução"
            )

        report["ok"] = len(report["errors"]) == 0
        return report

    if not isinstance(supplied_solution, list):
        report["errors"].append("x precisa ser uma lista de valores binários")
        report["ok"] = False
        return report

    # Não arredonde valores como 0.6 ou 1.4: eles não são variáveis binárias.
    binary_vector_errors = _binary_vector_errors(instance, supplied_solution)
    if len(binary_vector_errors) > 0:
        report["errors"].extend(binary_vector_errors)
        report["ok"] = False
        return report

    feasibility_errors = check_feasibility(instance, supplied_solution)
    report["errors"].extend(feasibility_errors)

    binary_solution = []
    for value in supplied_solution:
        binary_solution.append(int(value))

    recalculated_profit = objective(instance, binary_solution)
    report["z_recomputed"] = recalculated_profit

    if declared_profit is None:
        report["errors"].append("objetivo z não foi informado")
    else:
        declared_profit_value = float(declared_profit)
        profit_difference = abs(recalculated_profit - declared_profit_value)
        if profit_difference > OBJECTIVE_TOLERANCE:
            error_message = (
                f"objetivo declarado {declared_profit} "
                f"!= recalculado {recalculated_profit}"
            )
            report["errors"].append(error_message)

    should_check_optimality = (
        check_optimality
        and status == "OPTIMAL"
        and len(report["errors"]) == 0
    )

    if should_check_optimality:
        if instance["n"] <= 20:
            reference_profit = _exhaustive_opt(instance)
            report["reference_solver"] = "enumeracao_2^N"
        else:
            reference_profit = _milp_opt(instance)
            report["reference_solver"] = "scipy_milp"

        report["z_reference"] = reference_profit

        if reference_profit is None:
            report["errors"].append(
                "não foi possível obter o valor ótimo de referência"
            )
        else:
            reference_difference = abs(reference_profit - recalculated_profit)
            if reference_difference > OBJECTIVE_TOLERANCE:
                error_message = (
                    f"não ótima: z={recalculated_profit} "
                    f"vs referência={reference_profit}"
                )
                report["errors"].append(error_message)

    report["ok"] = len(report["errors"]) == 0
    return report


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(
            "uso: python verifier.py "
            "<instancia.json> <solucao.json>"
        )

    instance_path = sys.argv[1]
    solution_path = sys.argv[2]

    with open(instance_path, encoding="utf-8") as instance_file:
        instance_data = json.load(instance_file)

    with open(solution_path, encoding="utf-8") as solution_file:
        solution_data = json.load(solution_file)

    verification_report = verify(instance_data, solution_data)
    print(json.dumps(verification_report, ensure_ascii=False, indent=1))

    if verification_report["ok"]:
        sys.exit(0)
    sys.exit(1)
