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
    projects = [
        Project("P1", 4, 9),
        Project("P2", 5, 11),
        Project("P3", 6, 14),
        Project("P4", 3, 7),
        Project("P5", 2, 5),
    ]
    mdl = ProjectSelectionModel(projects)
    mdl.add_budget_constraint("budget", 12)
    mdl.add_cardinality_max("max_projects", 3)
    mdl.add_dependency("dep", 2, 0)
    mdl.add_mutual_exclusion("excl", [1, 3])
    mdl.add_at_least_k_from_group("grp", [0, 4], 1)
    return mdl


def _random_model(seed: int, n: int = 6) -> ProjectSelectionModel:
    rng = np.random.default_rng(seed)
    projects = [
        Project(f"P{i + 1}", float(rng.integers(1, 10)), float(rng.integers(1, 20)))
        for i in range(n)
    ]
    mdl = ProjectSelectionModel(projects)
    mdl.add_budget_constraint("budget", float(rng.integers(6, 22)))
    mdl.add_cardinality_max("card_max", int(rng.integers(2, n)))

    if seed % 2 == 0:
        mdl.add_cardinality_min("card_min", 1)
    if seed % 3 == 0:
        i, j = rng.choice(n, size=2, replace=False).tolist()
        mdl.add_dependency("dep", i, j)
    if seed % 4 == 0:
        grp = rng.choice(n, size=3, replace=False).tolist()
        mdl.add_at_least_k_from_group("group_min", grp, 1)
    if seed % 5 == 0:
        pair = rng.choice(n, size=2, replace=False).tolist()
        mdl.add_linear_constraint("exact_one", {pair[0]: 1.0, pair[1]: 1.0}, "==", 1.0)
    else:
        excl = rng.choice(n, size=2, replace=False).tolist()
        mdl.add_mutual_exclusion("excl", excl)

    return mdl


def _assert_feasible(mdl: ProjectSelectionModel, x: np.ndarray, tol: float = 1e-6) -> None:
    assert x.shape == (mdl.n,)
    assert np.all((x == 0) | (x == 1))
    a_ub, b_ub = mdl.compile()
    if a_ub is not None and b_ub is not None:
        assert np.all(a_ub @ x <= b_ub + tol)


# ---------------------------------------------------------------------
# 1. Instância do enunciado
# ---------------------------------------------------------------------
def test_demo_instance() -> None:
    mdl = _demo_model()
    m = BranchAndBoundSolver(mdl).solve()
    assert m.status == "OPTIMAL"
    assert m.z_best == pytest.approx(28.0)
    assert m.x_best is not None
    assert m.x_best.tolist() == [1, 0, 1, 0, 1]
    # A relaxação linear na raiz já é inteira → árvore com apenas 1 nó
    assert m.nodes_created == 1
    assert m.nodes_evaluated == 1
    assert m.pruned_integral == 1
    assert m.max_depth == 0


# ---------------------------------------------------------------------
# 2. Bateria de instâncias aleatórias × força bruta
# ---------------------------------------------------------------------
@pytest.mark.parametrize("seed", range(12))
@pytest.mark.parametrize("strategy", ["best_first", "depth_first"])
@pytest.mark.parametrize("branching", ["most_fractional", "smallest_index"])
def test_random_matches_brute_force(
    seed: int,
    strategy: ExplorationStrategy,
    branching: BranchingRule,
) -> None:
    mdl = _random_model(seed)
    bf_x, bf_z = brute_force(mdl)
    m = BranchAndBoundSolver(mdl, strategy=strategy, branching=branching).solve()

    if bf_x is None:
        assert m.status == "INFEASIBLE"
        assert m.x_best is None
        assert m.z_best is None
    else:
        assert m.status == "OPTIMAL"
        assert m.x_best is not None
        assert m.z_best == pytest.approx(bf_z, abs=1e-6)
        _assert_feasible(mdl, m.x_best)


def test_ties_multiple_optimal_solutions() -> None:
    mdl = ProjectSelectionModel(
        [Project("P1", 5, 10), Project("P2", 5, 10), Project("P3", 5, 10)]
    )
    mdl.add_cardinality_max("pick_two", 2)
    bf_x, bf_z = brute_force(mdl)
    m = BranchAndBoundSolver(mdl).solve()
    assert m.status == "OPTIMAL"
    assert m.x_best is not None
    assert m.z_best == pytest.approx(bf_z, abs=1e-6) == pytest.approx(20.0)
    _assert_feasible(mdl, m.x_best)


# ---------------------------------------------------------------------
# 3. Casos inviáveis, retornos reais, igualdades e arredondamento apertado
# ---------------------------------------------------------------------
def test_infeasible() -> None:
    mdl = ProjectSelectionModel([Project("A", 5, 10), Project("B", 5, 10)])
    mdl.add_budget_constraint("budget", 4)
    mdl.add_cardinality_min("at_least_1", 1)
    m = BranchAndBoundSolver(mdl).solve()
    assert m.status == "INFEASIBLE"
    assert m.x_best is None
    assert m.z_best is None
    assert m.pruned_infeasible >= 1


def test_non_integer_profits() -> None:
    mdl = ProjectSelectionModel(
        [
            Project("A", 3, 5.5),
            Project("B", 4, 7.3),
            Project("C", 2, 3.1),
            Project("D", 5, 9.9),
        ]
    )
    mdl.add_budget_constraint("budget", 8)
    bf_x, bf_z = brute_force(mdl)
    m = BranchAndBoundSolver(mdl).solve()
    assert m.status == "OPTIMAL"
    assert m.x_best is not None
    assert m.z_best == pytest.approx(bf_z, abs=1e-6)
    _assert_feasible(mdl, m.x_best)


def test_equality_constraint_compilation() -> None:
    mdl = ProjectSelectionModel(
        [Project("A", 2, 6), Project("B", 3, 8), Project("C", 4, 11)]
    )
    mdl.add_linear_constraint("exact_two", {0: 1.0, 1: 1.0, 2: 1.0}, "==", 2.0)
    mdl.add_budget_constraint("budget", 6)
    bf_x, bf_z = brute_force(mdl)
    m = BranchAndBoundSolver(mdl).solve()
    assert m.status == "OPTIMAL"
    assert m.x_best is not None
    assert m.z_best == pytest.approx(bf_z, abs=1e-6) == pytest.approx(17.0)
    _assert_feasible(mdl, m.x_best)


def test_nearly_integral_infeasible_rounding_is_not_falsely_pruned() -> None:
    """
    Na raiz, linprog obtém x_0 = 0.9999995 (a 5e-7 de 1, logo dentro de tol=1e-6),
    mas o ponto arredondado x_0 = 1 viola 10 * x_0 <= 9.999995.
    O solver NÃO pode podar a raiz como integral inviável: deve ramificar e achar x_0 = 0.
    """
    mdl = ProjectSelectionModel([Project("P1", 1.0, 10.0)])
    mdl.add_linear_constraint("tight", {0: 10.0}, "<=", 9.999995)
    bf_x, bf_z = brute_force(mdl)
    m = BranchAndBoundSolver(mdl, tol=1e-6).solve()
    assert m.status == "OPTIMAL"
    assert m.x_best is not None
    assert m.x_best.tolist() == [0]
    assert m.z_best == pytest.approx(bf_z, abs=1e-6) == pytest.approx(0.0)


# ---------------------------------------------------------------------
# 4. Modularidade, validações de entrada e reuso do solver
# ---------------------------------------------------------------------
def test_model_input_validations() -> None:
    with pytest.raises(ValueError):
        ProjectSelectionModel([])

    mdl = ProjectSelectionModel([Project("A", 2, 5), Project("B", 3, 7)])
    with pytest.raises(IndexError):
        mdl.add_constraint("neg_idx", {-1: 1.0}, "<=", 1.0)
    with pytest.raises(IndexError):
        mdl.add_constraint("oob_idx", {2: 1.0}, "<=", 1.0)
    with pytest.raises(ValueError):
        mdl.add_constraint("bad_op", {0: 1.0}, "<", 1.0)
    with pytest.raises(ValueError):
        mdl.add_dependency("self_dep", 0, 0)
    with pytest.raises(ValueError):
        mdl.add_mutual_exclusion("dup_excl", [0, 0])

    mdl.add_budget_constraint("b", 5)
    with pytest.raises(ValueError):
        mdl.add_budget_constraint("b", 4)


def test_constraint_removal_toggle_and_solver_reuse() -> None:
    mdl = _demo_model()
    solver = BranchAndBoundSolver(mdl)

    m1 = solver.solve()
    assert m1.z_best == pytest.approx(28.0)

    # Remove restrição no modelo e reusa a MESMA instância de solver
    mdl.remove_constraint("budget")
    bf_x2, bf_z2 = brute_force(mdl)
    m2 = solver.solve()
    assert m2.z_best == pytest.approx(bf_z2, abs=1e-6) == pytest.approx(34.0)

    # Toggle desativa e reativa restrição (sem budget e sem max_projects: P1+P2+P3+P5 = 39)
    assert mdl.toggle_constraint("max_projects") is False
    bf_x3, bf_z3 = brute_force(mdl)
    m3 = solver.solve()
    assert m3.z_best == pytest.approx(bf_z3, abs=1e-6) == pytest.approx(39.0)

    assert mdl.toggle_constraint("max_projects") is True
    m4 = solver.solve()
    assert m4.z_best == pytest.approx(m2.z_best, abs=1e-6)


# ---------------------------------------------------------------------
# 5. Interrupção por limites (max_nodes / time_limit) e erros do linprog
# ---------------------------------------------------------------------
def test_max_nodes_without_incumbent_is_not_optimal_nor_infeasible() -> None:
    mdl = ProjectSelectionModel([Project("A", 3, 10), Project("B", 4, 11)])
    mdl.add_budget_constraint("budget", 5)
    m = BranchAndBoundSolver(mdl, max_nodes=1).solve()
    assert m.nodes_evaluated == 1
    assert m.status == "LIMIT_REACHED"
    assert m.x_best is None
    assert m.z_best is None


def test_max_nodes_returns_suboptimal_incumbent_without_claiming_optimal() -> None:
    """
    Raiz LP tem x = [2/3, 1, 0] (UB = 14.67).
    Nó 1 fixa x_1 = 1 e acha incumbente viável [1, 0, 0] (Z = 13), enquanto
    o ótimo real [0, 1, 1] (Z = 14) permanece aberto no Nó 2 (x_1 = 0).
    Com max_nodes=2, o solver deve retornar Z = 13 com status LIMIT_REACHED.
    """
    mdl = ProjectSelectionModel(
        [Project("P1", 6, 13), Project("P2", 2, 6), Project("P3", 4, 8)]
    )
    mdl.add_budget_constraint("budget", 6)
    _, bf_z = brute_force(mdl)
    assert bf_z == pytest.approx(14.0)

    m = BranchAndBoundSolver(mdl, strategy="best_first", max_nodes=2).solve()
    assert m.nodes_evaluated == 2
    assert m.status == "LIMIT_REACHED"
    assert m.x_best is not None
    assert m.x_best.tolist() == [1, 0, 0]
    assert m.z_best == pytest.approx(13.0)


def test_linprog_limit_and_error_statuses(monkeypatch: pytest.MonkeyPatch) -> None:
    mdl = ProjectSelectionModel([Project("A", 2, 5), Project("B", 3, 7)])
    mdl.add_budget_constraint("budget", 4)

    captured_options: list[Any] = []

    def fake_limit_linprog(*args: Any, **kwargs: Any) -> SimpleNamespace:
        captured_options.append(kwargs.get("options"))
        return SimpleNamespace(status=1, fun=None, x=None)

    monkeypatch.setattr(methods, "linprog", fake_limit_linprog)
    m_lim = BranchAndBoundSolver(mdl, time_limit=5.0).solve()
    assert m_lim.status == "LIMIT_REACHED"
    assert captured_options and "time_limit" in captured_options[0]

    monkeypatch.setattr(
        methods,
        "linprog",
        lambda *a, **kw: SimpleNamespace(status=4, fun=None, x=None),
    )
    m_err = BranchAndBoundSolver(mdl).solve()
    assert m_err.status == "SOLVER_ERROR"

    def fake_boom(*args: Any, **kwargs: Any) -> SimpleNamespace:
        raise RuntimeError("falha simulada")

    monkeypatch.setattr(methods, "linprog", fake_boom)
    m_exc = BranchAndBoundSolver(mdl).solve()
    assert m_exc.status == "SOLVER_ERROR"


# ---------------------------------------------------------------------
# 6. Armazenamento da árvore, métricas e visualização
# ---------------------------------------------------------------------
@pytest.mark.parametrize("strategy", ["best_first", "depth_first"])
def test_store_tree_false_disables_storage_and_preserves_optimum(
    strategy: ExplorationStrategy,
) -> None:
    mdl = ProjectSelectionModel(
        [Project("P1", 6, 13), Project("P2", 2, 6), Project("P3", 4, 8)]
    )
    mdl.add_budget_constraint("budget", 6)

    solver_no_tree = BranchAndBoundSolver(mdl, strategy=strategy, store_tree=False)
    m = solver_no_tree.solve()
    assert m.status == "OPTIMAL"
    assert m.z_best == pytest.approx(14.0)
    assert solver_no_tree.nodes == {}


@pytest.mark.parametrize("strategy", ["best_first", "depth_first"])
def test_children_order_x1_first_in_both_strategies(
    strategy: ExplorationStrategy,
) -> None:
    mdl = ProjectSelectionModel([Project("A", 3, 10), Project("B", 4, 11)])
    mdl.add_budget_constraint("budget", 5)
    solver = BranchAndBoundSolver(mdl, strategy=strategy, store_tree=True)
    solver.solve()
    assert solver.nodes[1].branch_val == 1
    assert solver.nodes[2].branch_val == 0


def test_metrics_serialization_consistent_csv_schema(tmp_path: Any) -> None:
    m_opt = BranchAndBoundSolver(_demo_model()).solve()

    mdl_inf = ProjectSelectionModel([Project("A", 5, 10)])
    mdl_inf.add_budget_constraint("b", 2)
    mdl_inf.add_cardinality_min("min1", 1)
    m_inf = BranchAndBoundSolver(mdl_inf).solve()

    json_path = tmp_path / "metrics.json"
    parsed = json.loads(m_opt.to_json(str(json_path)))
    assert json_path.exists()
    assert parsed["x_best"] == [1, 0, 1, 0, 1]
    assert parsed["status"] == "OPTIMAL"

    csv_path = tmp_path / "bench.csv"
    m_opt.to_csv(str(csv_path), append=False)
    m_inf.to_csv(str(csv_path), append=True)

    with open(csv_path, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 2
    assert json.loads(rows[0]["x_best"]) == [1, 0, 1, 0, 1]
    assert rows[1]["x_best"] == ""
    assert rows[1]["status"] == "INFEASIBLE"


def test_tree_visualizer_truncation_and_optimal_badge_guard() -> None:
    mdl = ProjectSelectionModel(
        [Project("P1", 6, 13), Project("P2", 2, 6), Project("P3", 4, 8)]
    )
    mdl.add_budget_constraint("budget", 6)

    # Caso 1: LIMIT_REACHED com incumbente NÃO pode exibir *ÓTIMO*
    solver_lim = BranchAndBoundSolver(mdl, max_nodes=2, store_tree=True)
    m_lim = solver_lim.solve()
    assert m_lim.status == "LIMIT_REACHED"
    viz_lim = TreeVisualizer(
        solver_lim.nodes,
        optimal_node_id=1,
        metrics=m_lim,
    )
    txt_lim = viz_lim.print_text()
    assert "*ÓTIMO*" not in txt_lim
    assert NodeStatus.PENDING.value in txt_lim

    # Caso 2: OPTIMAL exibe *ÓTIMO* e respeita truncamento em print_text(max_nodes=2)
    solver_opt = BranchAndBoundSolver(mdl, store_tree=True)
    m_opt = solver_opt.solve()
    assert m_opt.status == "OPTIMAL"
    viz_opt = TreeVisualizer(solver_opt.nodes, metrics=m_opt)
    assert "*ÓTIMO*" in viz_opt.print_text()

    txt_trunc = viz_opt.print_text(max_nodes=2)
    assert "omitido(s)" in txt_trunc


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

    mdl = ProjectSelectionModel(
        [Project("P1", 6, 13), Project("P2", 2, 6), Project("P3", 4, 8)]
    )
    mdl.add_budget_constraint("budget", 6)
    solver = BranchAndBoundSolver(mdl, store_tree=True)
    m = solver.solve()
    viz = TreeVisualizer(solver.nodes, metrics=m)

    for fmt in ("png", "pdf", "svg"):
        created_nodes.clear()
        created_edges.clear()
        out = viz.export_graphviz("out_tree", fmt=fmt, max_render_nodes=2)
        assert out == f"out_tree.{fmt}"
        node_ids = [nid for nid, _, _ in created_nodes]
        assert "TRUNC" in node_ids
        assert any(head == "TRUNC" for _, head, _ in created_edges)

    with pytest.raises(ValueError):
        viz.export_graphviz("out_tree", fmt="jpg")


def test_no_constraints_trivial() -> None:
    mdl = ProjectSelectionModel([Project("A", 1, 10), Project("B", 1, 20)])
    bf_x, bf_z = brute_force(mdl)
    m = BranchAndBoundSolver(mdl).solve()
    assert m.status == "OPTIMAL"
    assert m.z_best == pytest.approx(bf_z, abs=1e-6) == pytest.approx(30.0)
