"""
test_methods.py
===============

Suíte de testes automatizados (`pytest`) validando o solver Branch-and-Bound
contra enumeração por força bruta, casos extremos, limites e visualização.
"""

from __future__ import annotations

import csv
import json
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

import methods
from methods import (
    BranchAndBoundSolver,
    ExplorationStrategy,
    BranchingRule,
    NodeStatus,
    Project,
    ProjectSelectionModel,
    TreeVisualizer,
    brute_force,
)


# ---------------------------------------------------------------------
# Helpers de construção de modelos
# ---------------------------------------------------------------------
def _demo_model() -> ProjectSelectionModel:
    """Cria o modelo de cinco projetos usado no enunciado."""
    projects = []
    projects.append(Project("P1", 4, 9))
    projects.append(Project("P2", 5, 11))
    projects.append(Project("P3", 6, 14))
    projects.append(Project("P4", 3, 7))
    projects.append(Project("P5", 2, 5))

    model = ProjectSelectionModel(projects)
    model.add_budget_constraint("budget", 12)
    model.add_cardinality_max("max_projects", 3)
    model.add_dependency("dep", 2, 0)
    model.add_mutual_exclusion("excl", [1, 3])
    model.add_at_least_k_from_group("grp", [0, 4], 1)
    return model


def _random_model(seed: int, n: int = 6) -> ProjectSelectionModel:
    """Cria um modelo aleatório determinístico para comparar com força bruta."""
    rng = np.random.default_rng(seed)
    projects = []
    for project_index in range(n):
        project_name = f"P{project_index + 1}"
        project_cost = float(rng.integers(1, 10))
        project_profit = float(rng.integers(1, 20))
        project = Project(project_name, project_cost, project_profit)
        projects.append(project)

    model = ProjectSelectionModel(projects)
    budget = float(rng.integers(6, 22))
    model.add_budget_constraint("budget", budget)

    maximum_project_count = int(rng.integers(2, n))
    model.add_cardinality_max("card_max", maximum_project_count)

    if seed % 2 == 0:
        model.add_cardinality_min("card_min", 1)

    if seed % 3 == 0:
        sampled_indices = rng.choice(n, size=2, replace=False).tolist()
        dependent_index = sampled_indices[0]
        required_index = sampled_indices[1]
        model.add_dependency("dep", dependent_index, required_index)

    if seed % 4 == 0:
        group_indices = rng.choice(n, size=3, replace=False).tolist()
        model.add_at_least_k_from_group("group_min", group_indices, 1)

    if seed % 5 == 0:
        selected_indices = rng.choice(n, size=2, replace=False).tolist()
        coefficients = {
            selected_indices[0]: 1.0,
            selected_indices[1]: 1.0,
        }
        model.add_linear_constraint("exact_one", coefficients, "==", 1.0)
    else:
        excluded_indices = rng.choice(n, size=2, replace=False).tolist()
        model.add_mutual_exclusion("excl", excluded_indices)

    return model


def _assert_feasible(
    model: ProjectSelectionModel,
    solution: np.ndarray,
    tolerance: float = 1e-6,
) -> None:
    """Confirma o tamanho, a integralidade e as restrições de uma solução."""
    expected_shape = (model.n,)
    assert solution.shape == expected_shape

    is_binary = (solution == 0) | (solution == 1)
    assert np.all(is_binary)

    a_ub, b_ub = model.compile()
    if a_ub is not None and b_ub is not None:
        satisfies_compiled_constraints = a_ub @ solution <= b_ub + tolerance
        assert np.all(satisfies_compiled_constraints)


# ---------------------------------------------------------------------
# 1. Instância do enunciado
# ---------------------------------------------------------------------
def test_demo_instance() -> None:
    model = _demo_model()
    solver = BranchAndBoundSolver(model)
    metrics = solver.solve()

    assert metrics.status == "OPTIMAL"
    assert metrics.z_best == pytest.approx(28.0)
    assert metrics.x_best is not None
    assert metrics.x_best.tolist() == [1, 0, 1, 0, 1]

    # A relaxação linear na raiz já é inteira, portanto a árvore tem um nó.
    assert metrics.nodes_created == 1
    assert metrics.nodes_evaluated == 1
    assert metrics.pruned_integral == 1
    assert metrics.max_depth == 0


# ---------------------------------------------------------------------
# 2. Bateria de instâncias aleatórias × força bruta
# ---------------------------------------------------------------------
# 12 sementes são testadas com as duas estratégias e as duas regras de ramificação.
@pytest.mark.parametrize("seed", range(12))
@pytest.mark.parametrize("strategy", ["best_first", "depth_first"])
@pytest.mark.parametrize("branching", ["most_fractional", "smallest_index"])
def test_random_matches_brute_force(
    seed: int,
    strategy: ExplorationStrategy,
    branching: BranchingRule,
) -> None:
    model = _random_model(seed)
    brute_force_solution, brute_force_value = brute_force(model)
    solver = BranchAndBoundSolver(
        model,
        strategy=strategy,
        branching=branching,
    )
    metrics = solver.solve()

    if brute_force_solution is None:
        assert metrics.status == "INFEASIBLE"
        assert metrics.x_best is None
        assert metrics.z_best is None
    else:
        assert metrics.status == "OPTIMAL"
        assert metrics.x_best is not None
        assert metrics.z_best == pytest.approx(brute_force_value, abs=1e-6)
        _assert_feasible(model, metrics.x_best)


def test_ties_multiple_optimal_solutions() -> None:
    projects = []
    projects.append(Project("P1", 5, 10))
    projects.append(Project("P2", 5, 10))
    projects.append(Project("P3", 5, 10))

    model = ProjectSelectionModel(projects)
    model.add_cardinality_max("pick_two", 2)
    _, brute_force_value = brute_force(model)

    solver = BranchAndBoundSolver(model)
    metrics = solver.solve()

    assert metrics.status == "OPTIMAL"
    assert metrics.x_best is not None
    assert metrics.z_best == pytest.approx(brute_force_value, abs=1e-6)
    assert metrics.z_best == pytest.approx(20.0)
    _assert_feasible(model, metrics.x_best)


# ---------------------------------------------------------------------
# 3. Casos inviáveis, retornos reais, igualdades e arredondamento apertado
# ---------------------------------------------------------------------
def test_infeasible() -> None:
    projects = [Project("A", 5, 10), Project("B", 5, 10)]
    model = ProjectSelectionModel(projects)
    model.add_budget_constraint("budget", 4)
    model.add_cardinality_min("at_least_1", 1)

    solver = BranchAndBoundSolver(model)
    metrics = solver.solve()

    assert metrics.status == "INFEASIBLE"
    assert metrics.x_best is None
    assert metrics.z_best is None
    assert metrics.pruned_infeasible >= 1


def test_non_integer_profits() -> None:
    projects = []
    projects.append(Project("A", 3, 5.5))
    projects.append(Project("B", 4, 7.3))
    projects.append(Project("C", 2, 3.1))
    projects.append(Project("D", 5, 9.9))

    model = ProjectSelectionModel(projects)
    model.add_budget_constraint("budget", 8)
    _, brute_force_value = brute_force(model)

    solver = BranchAndBoundSolver(model)
    metrics = solver.solve()

    assert metrics.status == "OPTIMAL"
    assert metrics.x_best is not None
    assert metrics.z_best == pytest.approx(brute_force_value, abs=1e-6)
    _assert_feasible(model, metrics.x_best)


def test_equality_constraint_compilation() -> None:
    projects = []
    projects.append(Project("A", 2, 6))
    projects.append(Project("B", 3, 8))
    projects.append(Project("C", 4, 11))

    model = ProjectSelectionModel(projects)
    exact_two_coefficients = {0: 1.0, 1: 1.0, 2: 1.0}
    model.add_linear_constraint(
        "exact_two",
        exact_two_coefficients,
        "==",
        2.0,
    )
    model.add_budget_constraint("budget", 6)

    _, brute_force_value = brute_force(model)
    solver = BranchAndBoundSolver(model)
    metrics = solver.solve()

    assert metrics.status == "OPTIMAL"
    assert metrics.x_best is not None
    assert metrics.z_best == pytest.approx(brute_force_value, abs=1e-6)
    assert metrics.z_best == pytest.approx(17.0)
    _assert_feasible(model, metrics.x_best)


def test_nearly_integral_infeasible_rounding_is_not_falsely_pruned() -> None:
    """
    Na raiz, linprog obtém x_0 = 0.9999995 (a 5e-7 de 1, logo dentro de tol=1e-6),
    mas o ponto arredondado x_0 = 1 viola 10 * x_0 <= 9.999995.
    O solver NÃO pode podar a raiz como integral inviável: deve ramificar e achar x_0 = 0.
    """
    model = ProjectSelectionModel([Project("P1", 1.0, 10.0)])
    model.add_linear_constraint("tight", {0: 10.0}, "<=", 9.999995)
    _, brute_force_value = brute_force(model)

    solver = BranchAndBoundSolver(model, tol=1e-6)
    metrics = solver.solve()

    assert metrics.status == "OPTIMAL"
    assert metrics.x_best is not None
    assert metrics.x_best.tolist() == [0]
    assert metrics.z_best == pytest.approx(brute_force_value, abs=1e-6)
    assert metrics.z_best == pytest.approx(0.0)


# ---------------------------------------------------------------------
# 4. Modularidade, validações de entrada e reuso do solver
# ---------------------------------------------------------------------
def test_model_input_validations() -> None:
    with pytest.raises(ValueError):
        ProjectSelectionModel([])

    projects = [Project("A", 2, 5), Project("B", 3, 7)]
    model = ProjectSelectionModel(projects)

    with pytest.raises(IndexError):
        model.add_constraint("neg_idx", {-1: 1.0}, "<=", 1.0)
    with pytest.raises(IndexError):
        model.add_constraint("oob_idx", {2: 1.0}, "<=", 1.0)
    with pytest.raises(ValueError):
        model.add_constraint("bad_op", {0: 1.0}, "<", 1.0)
    with pytest.raises(ValueError):
        model.add_dependency("self_dep", 0, 0)
    with pytest.raises(ValueError):
        model.add_mutual_exclusion("dup_excl", [0, 0])

    model.add_budget_constraint("b", 5)
    with pytest.raises(ValueError):
        model.add_budget_constraint("b", 4)


def test_constraint_removal_toggle_and_solver_reuse() -> None:
    model = _demo_model()
    solver = BranchAndBoundSolver(model)

    first_metrics = solver.solve()
    assert first_metrics.z_best == pytest.approx(28.0)

    # Remove a restrição e reutiliza a mesma instância do solver.
    model.remove_constraint("budget")
    _, second_brute_force_value = brute_force(model)
    second_metrics = solver.solve()
    assert second_metrics.z_best == pytest.approx(
        second_brute_force_value,
        abs=1e-6,
    )
    assert second_metrics.z_best == pytest.approx(34.0)

    # Desativa a cardinalidade e confirma o novo valor ótimo.
    assert model.toggle_constraint("max_projects") is False
    _, third_brute_force_value = brute_force(model)
    third_metrics = solver.solve()
    assert third_metrics.z_best == pytest.approx(
        third_brute_force_value,
        abs=1e-6,
    )
    assert third_metrics.z_best == pytest.approx(39.0)

    assert model.toggle_constraint("max_projects") is True
    fourth_metrics = solver.solve()
    assert fourth_metrics.z_best == pytest.approx(
        second_metrics.z_best,
        abs=1e-6,
    )


# ---------------------------------------------------------------------
# 5. Interrupção por limites (max_nodes / time_limit) e erros do linprog
# ---------------------------------------------------------------------
def test_max_nodes_without_incumbent_is_not_optimal_nor_infeasible() -> None:
    projects = [Project("A", 3, 10), Project("B", 4, 11)]
    model = ProjectSelectionModel(projects)
    model.add_budget_constraint("budget", 5)

    solver = BranchAndBoundSolver(model, max_nodes=1)
    metrics = solver.solve()

    assert metrics.nodes_evaluated == 1
    assert metrics.status == "LIMIT_REACHED"
    assert metrics.x_best is None
    assert metrics.z_best is None


def test_max_nodes_returns_suboptimal_incumbent_without_claiming_optimal() -> None:
    """
    Raiz LP tem x = [2/3, 1, 0] (UB = 14.67).
    Nó 1 fixa x_1 = 1 e acha incumbente viável [1, 0, 0] (Z = 13), enquanto
    o ótimo real [0, 1, 1] (Z = 14) permanece aberto no Nó 2 (x_1 = 0).
    Com max_nodes=2, o solver deve retornar Z = 13 com status LIMIT_REACHED.
    """
    projects = [
        Project("P1", 6, 13),
        Project("P2", 2, 6),
        Project("P3", 4, 8),
    ]
    model = ProjectSelectionModel(projects)
    model.add_budget_constraint("budget", 6)

    _, brute_force_value = brute_force(model)
    assert brute_force_value == pytest.approx(14.0)

    solver = BranchAndBoundSolver(
        model,
        strategy="best_first",
        max_nodes=2,
    )
    metrics = solver.solve()

    assert metrics.nodes_evaluated == 2
    assert metrics.status == "LIMIT_REACHED"
    assert metrics.x_best is not None
    assert metrics.x_best.tolist() == [1, 0, 0]
    assert metrics.z_best == pytest.approx(13.0)


def test_linprog_limit_and_error_statuses(monkeypatch: pytest.MonkeyPatch) -> None:
    projects = [Project("A", 2, 5), Project("B", 3, 7)]
    model = ProjectSelectionModel(projects)
    model.add_budget_constraint("budget", 4)

    captured_options: list[Any] = []

    def fake_limit_linprog(*args: Any, **kwargs: Any) -> SimpleNamespace:
        captured_options.append(kwargs.get("options"))
        return SimpleNamespace(status=1, fun=None, x=None)

    monkeypatch.setattr(methods, "linprog", fake_limit_linprog)
    limit_solver = BranchAndBoundSolver(model, time_limit=5.0)
    limit_metrics = limit_solver.solve()
    assert limit_metrics.status == "LIMIT_REACHED"
    assert len(captured_options) > 0
    assert "time_limit" in captured_options[0]

    def fake_error_linprog(*args: Any, **kwargs: Any) -> SimpleNamespace:
        return SimpleNamespace(status=4, fun=None, x=None)

    monkeypatch.setattr(methods, "linprog", fake_error_linprog)
    error_solver = BranchAndBoundSolver(model)
    error_metrics = error_solver.solve()
    assert error_metrics.status == "SOLVER_ERROR"

    def fake_boom(*args: Any, **kwargs: Any) -> SimpleNamespace:
        raise RuntimeError("falha simulada")

    monkeypatch.setattr(methods, "linprog", fake_boom)
    exception_solver = BranchAndBoundSolver(model)
    exception_metrics = exception_solver.solve()
    assert exception_metrics.status == "SOLVER_ERROR"


# ---------------------------------------------------------------------
# 6. Armazenamento da árvore, métricas e visualização
# ---------------------------------------------------------------------
@pytest.mark.parametrize("strategy", ["best_first", "depth_first"])
def test_store_tree_false_disables_storage_and_preserves_optimum(
    strategy: ExplorationStrategy,
) -> None:
    projects = [
        Project("P1", 6, 13),
        Project("P2", 2, 6),
        Project("P3", 4, 8),
    ]
    model = ProjectSelectionModel(projects)
    model.add_budget_constraint("budget", 6)

    solver_without_tree = BranchAndBoundSolver(
        model,
        strategy=strategy,
        store_tree=False,
    )
    metrics = solver_without_tree.solve()
    assert metrics.status == "OPTIMAL"
    assert metrics.z_best == pytest.approx(14.0)
    assert solver_without_tree.nodes == {}


@pytest.mark.parametrize("strategy", ["best_first", "depth_first"])
def test_children_order_x1_first_in_both_strategies(
    strategy: ExplorationStrategy,
) -> None:
    projects = [Project("A", 3, 10), Project("B", 4, 11)]
    model = ProjectSelectionModel(projects)
    model.add_budget_constraint("budget", 5)
    solver = BranchAndBoundSolver(model, strategy=strategy, store_tree=True)
    solver.solve()
    assert solver.nodes[1].branch_val == 1
    assert solver.nodes[2].branch_val == 0


def test_metrics_serialization_consistent_csv_schema(tmp_path: Any) -> None:
    optimal_metrics = BranchAndBoundSolver(_demo_model()).solve()

    infeasible_model = ProjectSelectionModel([Project("A", 5, 10)])
    infeasible_model.add_budget_constraint("b", 2)
    infeasible_model.add_cardinality_min("min1", 1)
    infeasible_metrics = BranchAndBoundSolver(infeasible_model).solve()

    json_path = tmp_path / "metrics.json"
    serialized_metrics = json.loads(optimal_metrics.to_json(str(json_path)))
    assert json_path.exists()
    assert serialized_metrics["x_best"] == [1, 0, 1, 0, 1]
    assert serialized_metrics["status"] == "OPTIMAL"

    csv_path = tmp_path / "bench.csv"
    optimal_metrics.to_csv(str(csv_path), append=False)
    infeasible_metrics.to_csv(str(csv_path), append=True)

    with open(csv_path, encoding="utf-8") as csv_file:
        rows = list(csv.DictReader(csv_file))
    assert len(rows) == 2
    assert json.loads(rows[0]["x_best"]) == [1, 0, 1, 0, 1]
    assert rows[1]["x_best"] == ""
    assert rows[1]["status"] == "INFEASIBLE"


def test_tree_visualizer_truncation_and_optimal_badge_guard() -> None:
    projects = [
        Project("P1", 6, 13),
        Project("P2", 2, 6),
        Project("P3", 4, 8),
    ]
    model = ProjectSelectionModel(projects)
    model.add_budget_constraint("budget", 6)

    # Caso 1: LIMIT_REACHED com incumbente NÃO pode exibir *ÓTIMO*
    limit_solver = BranchAndBoundSolver(model, max_nodes=2, store_tree=True)
    limit_metrics = limit_solver.solve()
    assert limit_metrics.status == "LIMIT_REACHED"
    limit_visualizer = TreeVisualizer(
        limit_solver.nodes,
        optimal_node_id=1,
        metrics=limit_metrics,
    )
    limit_tree_text = limit_visualizer.print_text()
    assert "*ÓTIMO*" not in limit_tree_text
    assert NodeStatus.PENDING.value in limit_tree_text

    # Caso 2: OPTIMAL exibe *ÓTIMO* e respeita truncamento em print_text(max_nodes=2)
    optimal_solver = BranchAndBoundSolver(model, store_tree=True)
    optimal_metrics = optimal_solver.solve()
    assert optimal_metrics.status == "OPTIMAL"
    optimal_visualizer = TreeVisualizer(
        optimal_solver.nodes,
        metrics=optimal_metrics,
    )
    assert "*ÓTIMO*" in optimal_visualizer.print_text()

    truncated_tree_text = optimal_visualizer.print_text(max_nodes=2)
    assert "omitido(s)" in truncated_tree_text


def test_export_graphviz_truncation_and_formats(monkeypatch: pytest.MonkeyPatch) -> None:
    import sys
    import types

    created_nodes: list[tuple[str, str, dict[str, Any]]] = []
    created_edges: list[tuple[str, str, dict[str, Any]]] = []

    class DummyDigraph:
        def __init__(self, format: str = "png") -> None:
            self.format = format

        def attr(self, *args: Any, **kwargs: Any) -> None:
            pass

        def node(self, name: str, label: str = "", **attrs: Any) -> None:
            created_nodes.append((name, label, attrs))

        def edge(self, tail: str, head: str, **attrs: Any) -> None:
            created_edges.append((tail, head, attrs))

        def render(self, filename: str, cleanup: bool = True) -> str:
            return f"{filename}.{self.format}"

    fake_gv = types.ModuleType("graphviz")
    fake_gv.Digraph = DummyDigraph  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "graphviz", fake_gv)

    projects = [
        Project("P1", 6, 13),
        Project("P2", 2, 6),
        Project("P3", 4, 8),
    ]
    model = ProjectSelectionModel(projects)
    model.add_budget_constraint("budget", 6)
    solver = BranchAndBoundSolver(model, store_tree=True)
    metrics = solver.solve()
    visualizer = TreeVisualizer(solver.nodes, metrics=metrics)

    for fmt in ("png", "pdf", "svg"):
        created_nodes.clear()
        created_edges.clear()
        output_path = visualizer.export_graphviz(
            "out_tree",
            fmt=fmt,
            max_render_nodes=2,
        )
        assert output_path == f"out_tree.{fmt}"

        node_ids = []
        for node_id, _, _ in created_nodes:
            node_ids.append(node_id)
        assert "TRUNC" in node_ids

        has_edge_to_truncation_marker = False
        for _, head, _ in created_edges:
            if head == "TRUNC":
                has_edge_to_truncation_marker = True
        assert has_edge_to_truncation_marker

    with pytest.raises(ValueError):
        visualizer.export_graphviz("out_tree", fmt="jpg")


def test_no_constraints_trivial() -> None:
    projects = [Project("A", 1, 10), Project("B", 1, 20)]
    model = ProjectSelectionModel(projects)
    _, brute_force_value = brute_force(model)

    solver = BranchAndBoundSolver(model)
    metrics = solver.solve()

    assert metrics.status == "OPTIMAL"
    assert metrics.z_best == pytest.approx(brute_force_value, abs=1e-6)
    assert metrics.z_best == pytest.approx(30.0)
