"""
main.py
=======

Demonstração completa do solver de Seleção de Projetos (0-1 ILP) via
Branch-and-Bound + Simplex Dual (`scipy.optimize.linprog` / `highs-ds`).
"""

from __future__ import annotations

from methods import (
    BranchAndBoundSolver,
    Project,
    ProjectSelectionModel,
    SolverMetrics,
    TreeVisualizer,
    brute_force,
)


def build_demo_model() -> ProjectSelectionModel:
    """
    Constrói a instância de referência de 5 projetos:
    - Custos   : [4, 5, 6, 3, 2]
    - Retornos : [9, 11, 14, 7, 5]
    - Orçamento: B = 12
    - No máximo 3 projetos; x_3 <= x_1; x_2 + x_4 <= 1; x_1 + x_5 >= 1
    """
    projects = [
        Project("P1", cost=4, profit=9),
        Project("P2", cost=5, profit=11),
        Project("P3", cost=6, profit=14),
        Project("P4", cost=3, profit=7),
        Project("P5", cost=2, profit=5),
    ]
    model = ProjectSelectionModel(projects)

    model.add_budget_constraint("budget", budget=12)
    model.add_cardinality_max("max_projects", k=3)
    model.add_dependency("x3_le_x1", i=2, j=0)                     # x_3 <= x_1
    model.add_mutual_exclusion("x2_x4_at_most_1", [1, 3])          # x_2 + x_4 <= 1
    model.add_at_least_k_from_group("x1_or_x5_at_least_1", [0, 4], k=1)  # x_1 + x_5 >= 1
    return model


def print_constraints(model: ProjectSelectionModel) -> None:
    """Exibe as restrições cadastradas no modelo e seus respectivos status."""
    for c in model.list_constraints():
        mark = "✓" if c["active"] else "✗"
        coeffs_fmt = {f"x_{i + 1}": v for i, v in c["coeffs"].items()}
        print(f"  [{mark}] {c['name']:<22} {coeffs_fmt} {c['op']} {c['rhs']}")


def print_metrics(m: SolverMetrics) -> None:
    """Imprime o resumo estruturado de métricas de execução."""
    x_fmt = None if m.x_best is None else m.x_best.astype(int).tolist()
    print(f"  Status............: {m.status}")
    print(f"  x_best............: {x_fmt}")
    print(f"  z_best............: {m.z_best}")
    print(f"  Combinações 2^N...: {m.total_combinations}")
    print(f"  Nós criados.......: {m.nodes_created}")
    print(f"  Nós avaliados.....: {m.nodes_evaluated}")
    print(f"  Podas (inviável)..: {m.pruned_infeasible}")
    print(f"  Podas (limitante).: {m.pruned_bound}")
    print(f"  Podas (integral)..: {m.pruned_integral}")
    print(f"  Prof. máx.........: {m.max_depth}")
    print(f"  Tempo total.......: {m.total_time:.6f}s")
    print(f"  Tempo em linprog..: {m.linprog_time:.6f}s")
    hist_fmt = [(nid, f"{t:.6f}s", z) for nid, t, z in m.incumbent_history]
    print(f"  Histórico incumb..: {hist_fmt}")


def render_tree(
    solver: BranchAndBoundSolver,
    metrics: SolverMetrics,
    tag: str,
    max_render_nodes: int = 60,
) -> None:
    """Exibe a árvore no terminal e exporta em PNG, PDF e SVG via Graphviz."""
    viz = TreeVisualizer(solver.nodes, root_id=0, metrics=metrics)
    print("\n--- Árvore Percorrida (texto) ---")
    viz.print_text(max_nodes=max_render_nodes)

    for fmt in ("png", "pdf", "svg"):
        try:
            out = viz.export_graphviz(
                f"tree_{tag}",
                fmt=fmt,
                max_render_nodes=max_render_nodes,
            )
            print(f"  -> Exportado: {out}")
        except Exception as e:  # noqa: BLE001
            print(f"  [Graphviz {fmt}] Não foi possível renderizar: {e}")


def main() -> None:
    # -----------------------------------------------------------------
    # 1 & 2. Modelo completo do enunciado (raiz inteira: x=[1,0,1,0,1], Z=28)
    # -----------------------------------------------------------------
    print("=" * 74)
    print(" DEMO 1 — Modelo completo do enunciado (B = 12, 5 restrições)")
    print("=" * 74)

    model = build_demo_model()
    print("\nRestrições cadastradas:")
    print_constraints(model)

    solver = BranchAndBoundSolver(
        model,
        strategy="best_first",
        branching="most_fractional",
        max_nodes=500,
        time_limit=30.0,
    )
    m1 = solver.solve()
    print("\nMétricas:")
    print_metrics(m1)

    bf_x1, bf_z1 = brute_force(model)
    print(
        f"\nValidação força bruta: x={None if bf_x1 is None else bf_x1.tolist()}  Z={bf_z1}"
    )
    render_tree(solver, m1, tag="demo_full")

    # -----------------------------------------------------------------
    # 3. Remoção dinâmica de restrição e reexecução (comprova modularidade)
    # -----------------------------------------------------------------
    print("\n" + "=" * 74)
    print(" DEMO 2 — Remoção dinâmica da restrição 'budget' e reexecução")
    print("=" * 74)

    model.remove_constraint("budget")
    print("\nRestrições após remoção de 'budget':")
    print_constraints(model)

    # Reusa o mesmo solver: solve() recompila dinamicamente o estado atual do modelo
    m2 = solver.solve()
    print("\nMétricas:")
    print_metrics(m2)

    bf_x2, bf_z2 = brute_force(model)
    print(
        f"\nValidação força bruta: x={None if bf_x2 is None else bf_x2.tolist()}  Z={bf_z2}"
    )
    render_tree(solver, m2, tag="demo_nobudget")

    # -----------------------------------------------------------------
    # 4. Orçamento mais restrito (B = 10) -> raiz fracionária e múltiplas podas
    # -----------------------------------------------------------------
    print("\n" + "=" * 74)
    print(" DEMO 3 — Adição dinâmica de orçamento apertado (B = 10, árvore com ramificações)")
    print("=" * 74)

    model.add_budget_constraint("budget_tight", budget=10)
    print("\nRestrições após adicionar 'budget_tight' (B = 10):")
    print_constraints(model)

    m3 = solver.solve()
    print("\nMétricas:")
    print_metrics(m3)

    bf_x3, bf_z3 = brute_force(model)
    print(
        f"\nValidação força bruta: x={None if bf_x3 is None else bf_x3.tolist()}  Z={bf_z3}"
    )
    render_tree(solver, m3, tag="demo_branching")


if __name__ == "__main__":
    main()
