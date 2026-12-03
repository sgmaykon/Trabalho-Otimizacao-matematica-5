"""
run_experiments.py
==================
Executa os experimentos dos itens d), e) e f) do trabalho.

Item d):
    Gera instâncias maiores, resolve cada uma com Branch-and-Bound, grava as
    soluções e confere cada resultado com o verificador.

Item e):
    Compara o total de combinações possíveis, 2**N, com o número de nós
    explorados pelo Branch-and-Bound.

Item f):
    Mede como mudanças no orçamento e no número de restrições lógicas afetam
    o esforço computacional.

Uso:
    python run_experiments.py d e f

Se nenhum item for informado, o script executa d, e e f.
"""

from __future__ import annotations

import csv
import json
import os
import statistics
import sys
from typing import Any, Callable

try:
    import matplotlib
except ModuleNotFoundError:
    plt = None
else:
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

from instances import (
    count_logical,
    generate_instance,
    load_instance,
    save_instance,
    to_model,
)
from methods import BranchAndBoundSolver, SolverMetrics
from verifier import verify


# Diretórios usados para salvar as instâncias, soluções e resultados agregados.
INSTANCE_DIRECTORY = "inst"
SOLUTION_DIRECTORY = os.path.join(INSTANCE_DIRECTORY, "solutions")
RESULTS_DIRECTORY = "results"

# Limites iguais para as execuções dos experimentos d), e) e f).
MAXIMUM_SEARCH_NODES = 200_000
TIME_LIMIT_SECONDS = 120.0

# No item d), usamos três sementes para cada tamanho de instância.
INSTANCE_SIZES = [10, 15, 20, 30, 40, 60, 80, 100, 200, 500, 1000]
RANDOM_SEEDS = [1, 2, 3]
BUDGET_SWEEP_MIN_RATIO = 0.05
LOGICAL_CONSTRAINT_SWEEP_MAX_SCALE = 6


def solve_instance(instance: dict[str, Any]) -> SolverMetrics:
    """Resolve uma instância com os parâmetros fixos dos experimentos."""
    model = to_model(instance)
    solver = BranchAndBoundSolver(
        model,
        strategy="best_first",
        branching="most_fractional",
        max_nodes=MAXIMUM_SEARCH_NODES,
        time_limit=TIME_LIMIT_SECONDS,
        store_tree=False,
    )
    metrics = solver.solve()
    return metrics


def solution_to_dict(metrics: SolverMetrics) -> dict[str, Any]:
    """Converte as métricas do solver para o formato salvo em JSON."""
    metrics_dict = metrics.to_dict()

    if metrics.x_best is None:
        best_solution = None
    else:
        best_solution = []
        for value in metrics.x_best:
            best_solution.append(int(value))

    stored_metrics = {}
    for key, value in metrics_dict.items():
        if key != "x_best" and key != "incumbent_history":
            stored_metrics[key] = value

    solution_data = {
        "status": metrics.status,
        "z": metrics.z_best,
        "x": best_solution,
        "metrics": stored_metrics,
    }
    return solution_data


def stage_d() -> None:
    """Gera, resolve e verifica as instâncias maiores do item d)."""
    os.makedirs(SOLUTION_DIRECTORY, exist_ok=True)
    result_rows = []

    for number_of_projects in INSTANCE_SIZES:
        for random_seed in RANDOM_SEEDS:
            instance = generate_instance(number_of_projects, random_seed)
            instance_path = os.path.join(
                INSTANCE_DIRECTORY,
                instance["name"] + ".json",
            )
            save_instance(instance, instance_path)

            metrics = solve_instance(instance)
            solution_data = solution_to_dict(metrics)
            solution_path = os.path.join(
                SOLUTION_DIRECTORY,
                instance["name"] + ".sol.json",
            )

            with open(solution_path, "w", encoding="utf-8") as solution_file:
                json.dump(solution_data, solution_file, ensure_ascii=False, indent=1)

            # Releia os arquivos gravados: o verificador recebe apenas os dados
            # persistidos, sem compartilhar objetos internos do solver.
            saved_instance = load_instance(instance_path)
            with open(solution_path, encoding="utf-8") as solution_file:
                saved_solution = json.load(solution_file)
            verification_report = verify(saved_instance, saved_solution)

            result_row = {
                "instance": instance["name"],
                "n": number_of_projects,
                "seed": random_seed,
                "budget": instance["budget"],
                "logical": count_logical(instance),
                "status": metrics.status,
                "z": metrics.z_best,
                "nodes": metrics.nodes_created,
                "time": round(metrics.total_time, 3),
                "verified": verification_report["ok"],
                "ref_solver": verification_report["reference_solver"],
                "z_ref": verification_report["z_reference"],
                "errors": "; ".join(verification_report["errors"]),
            }
            result_rows.append(result_row)

            if verification_report["ok"]:
                verification_text = "OK"
            else:
                verification_text = (
                    "FALHOU " + str(verification_report["errors"])
                )

            print(
                f"{instance['name']:<16} "
                f"{metrics.status:<9} "
                f"z={metrics.z_best} "
                f"nós={metrics.nodes_created:<6} "
                f"verif={verification_text}"
            )

    output_path = os.path.join(RESULTS_DIRECTORY, "instancias.csv")
    write_csv(output_path, result_rows)


def write_csv(path: str, rows: list[dict[str, Any]]) -> None:
    """Grava uma lista de dicionários em um arquivo CSV."""
    if len(rows) == 0:
        raise ValueError("Não é possível gravar um CSV sem linhas de dados.")

    output_directory = os.path.dirname(path)
    os.makedirs(output_directory, exist_ok=True)

    # Cada dicionário usa as mesmas chaves. A primeira linha fornece os nomes
    # das colunas que serão gravadas no cabeçalho.
    first_row = rows[0]
    column_names = []
    for column_name in first_row:
        column_names.append(column_name)

    with open(path, "w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=column_names)
        writer.writeheader()
        writer.writerows(rows)


def stage_e() -> None:
    """Calcula as estatísticas de esforço e gera o gráfico do item e)."""
    if plt is None:
        raise ModuleNotFoundError(
            "A etapa e requer matplotlib; instale a dependência para gerar os gráficos."
        )

    input_path = os.path.join(RESULTS_DIRECTORY, "instancias.csv")
    with open(input_path, encoding="utf-8") as csv_file:
        instance_rows = list(csv.DictReader(csv_file))

    aggregate_rows = []

    for number_of_projects in INSTANCE_SIZES:
        rows_for_size = []
        for row in instance_rows:
            row_size = int(row["n"])
            if row_size == number_of_projects:
                rows_for_size.append(row)

        node_counts = []
        elapsed_times = []
        for row in rows_for_size:
            node_counts.append(int(row["nodes"]))
            elapsed_times.append(float(row["time"]))

        average_nodes = statistics.mean(node_counts)
        average_time = statistics.mean(elapsed_times)
        possible_combinations = 2 ** number_of_projects
        explored_fraction = average_nodes / possible_combinations

        aggregate_row = {
            "n": number_of_projects,
            "combinacoes_2N": possible_combinations,
            "nos_medio": round(average_nodes, 1),
            "nos_max": max(node_counts),
            "fracao_explorada": explored_fraction,
            "tempo_medio_s": round(average_time, 3),
        }
        aggregate_rows.append(aggregate_row)

    output_path = os.path.join(RESULTS_DIRECTORY, "esforco.csv")
    write_csv(output_path, aggregate_rows)

    # O gráfico mostra até N=100 para que a escala logarítmica fique legível.
    chart_rows = []
    for row in aggregate_rows:
        if row["n"] <= 100:
            chart_rows.append(row)

    project_counts = []
    combination_counts = []
    average_node_counts = []
    for row in chart_rows:
        project_counts.append(row["n"])
        combination_counts.append(row["combinacoes_2N"])
        average_node_counts.append(row["nos_medio"])

    figure, axes = plt.subplots(figsize=(6, 3.8))
    axes.semilogy(
        project_counts,
        combination_counts,
        "o-",
        label="$2^N$ combinações",
    )
    axes.semilogy(
        project_counts,
        average_node_counts,
        "s-",
        label="nós criados (média)",
    )
    axes.set_xlabel("N (projetos)")
    axes.set_ylabel("quantidade (escala log)")
    axes.grid(alpha=0.3)
    axes.legend()
    figure.tight_layout()

    chart_path = os.path.join(RESULTS_DIRECTORY, "esforco.pdf")
    figure.savefig(chart_path)

    for row in aggregate_rows:
        print(row)


def sweep_instances(
    instance_factory: Callable[[float, int, int], dict[str, Any]],
    values: list[float],
    number_of_projects: int = 40,
    seeds: range = range(1, 6),
) -> list[dict[str, Any]]:
    """
    Executa um grupo de experimentos para vários valores de um parâmetro.

    `instance_factory` recebe, nesta ordem, o valor testado, a semente
    aleatória e o número de projetos. O restante dos parâmetros da instância
    fica definido pela função que cria cada instância.
    """
    result_rows = []

    for tested_value in values:
        node_counts = []
        elapsed_times = []
        logical_constraint_counts = []

        for random_seed in seeds:
            instance = instance_factory(
                tested_value,
                random_seed,
                number_of_projects,
            )
            metrics = solve_instance(instance)
            solution_data = solution_to_dict(metrics)
            verification_report = verify(instance, solution_data)

            assert verification_report["ok"], verification_report["errors"]

            node_counts.append(metrics.nodes_created)
            elapsed_times.append(metrics.total_time)
            logical_constraint_counts.append(count_logical(instance))

        result_row = {
            "valor": tested_value,
            "logicas_medio": statistics.mean(logical_constraint_counts),
            "nos_medio": statistics.mean(node_counts),
            "nos_max": max(node_counts),
            "nos_min": min(node_counts),
            "tempo_medio_s": statistics.mean(elapsed_times),
        }
        result_rows.append(result_row)
        print(result_row)

    return result_rows


def make_budget_experiment_instance(
    budget_ratio: float,
    random_seed: int,
    number_of_projects: int,
) -> dict[str, Any]:
    """Varia apenas o orçamento de uma instância-base fixa por seed."""
    instance = generate_instance(
        n=number_of_projects,
        seed=random_seed,
        budget_ratio=BUDGET_SWEEP_MIN_RATIO,
    )
    total_cost = sum(instance["costs"])
    instance["budget"] = max(1, round(budget_ratio * total_cost))
    return instance


def make_logical_constraints_experiment_instance(
    scale: float,
    random_seed: int,
    number_of_projects: int,
) -> dict[str, Any]:
    """
    Cria uma instância para testar uma escala de quantidade de restrições.

    Cada escala seleciona prefixos de uma mesma instância-base, mantendo custos,
    retornos e restrições aninhados entre as configurações.
    """
    dependency_count = int(scale * number_of_projects / 2)
    exclusion_count = int(scale * number_of_projects / 3)

    instance = generate_instance(
        n=number_of_projects,
        seed=random_seed,
        n_dep=int(LOGICAL_CONSTRAINT_SWEEP_MAX_SCALE * number_of_projects / 2),
        n_excl=int(LOGICAL_CONSTRAINT_SWEEP_MAX_SCALE * number_of_projects / 3),
    )
    dependencies = [
        constraint
        for constraint in instance["constraints"]
        if constraint["kind"] == "dependency"
    ]
    exclusions = [
        constraint
        for constraint in instance["constraints"]
        if constraint["kind"] == "exclusion"
    ]
    instance["constraints"] = (
        dependencies[:dependency_count] + exclusions[:exclusion_count]
    )
    return instance


def save_sweep_plot(
    rows: list[dict[str, Any]],
    x_values: list[float],
    x_axis_label: str,
    output_name: str,
) -> None:
    """Gera o gráfico de nós criados para um dos experimentos do item f)."""
    minimum_nodes = []
    maximum_nodes = []
    average_nodes = []
    for row in rows:
        minimum_nodes.append(row["nos_min"])
        maximum_nodes.append(row["nos_max"])
        average_nodes.append(row["nos_medio"])

    figure, axes = plt.subplots(figsize=(6, 3.8))
    axes.fill_between(
        x_values,
        minimum_nodes,
        maximum_nodes,
        alpha=0.2,
    )
    axes.plot(
        x_values,
        average_nodes,
        "o-",
        label="nós criados (média; faixa min–max)",
    )
    axes.set_yscale("log")
    axes.set_xlabel(x_axis_label)
    axes.set_ylabel("nós criados")
    axes.grid(alpha=0.3)
    axes.legend(loc="upper right")
    figure.tight_layout()

    output_path = os.path.join(RESULTS_DIRECTORY, output_name + ".pdf")
    figure.savefig(output_path)


def stage_f() -> None:
    """Executa os experimentos de orçamento e restrições lógicas do item f)."""
    if plt is None:
        raise ModuleNotFoundError(
            "A etapa f requer matplotlib; instale a dependência para gerar os gráficos."
        )

    number_of_projects = 40
    experiment_seeds = range(1, 6)

    # Cada valor representa uma fração da soma dos custos da instância.
    budget_ratios = [
        BUDGET_SWEEP_MIN_RATIO,
        0.1,
        0.2,
        0.3,
        0.4,
        0.5,
        0.6,
        0.7,
        0.8,
        0.9,
    ]
    budget_rows = sweep_instances(
        instance_factory=make_budget_experiment_instance,
        values=budget_ratios,
        number_of_projects=number_of_projects,
        seeds=experiment_seeds,
    )
    budget_csv_path = os.path.join(RESULTS_DIRECTORY, "orcamento.csv")
    write_csv(budget_csv_path, budget_rows)

    # A escala 1.0 representa as quantidades padrão: N/2 e N/3.
    logical_constraint_scales = [
        0,
        0.5,
        1,
        2,
        3,
        4,
        LOGICAL_CONSTRAINT_SWEEP_MAX_SCALE,
    ]
    logical_rows = sweep_instances(
        instance_factory=make_logical_constraints_experiment_instance,
        values=logical_constraint_scales,
        number_of_projects=number_of_projects,
        seeds=experiment_seeds,
    )
    logical_csv_path = os.path.join(RESULTS_DIRECTORY, "logicas.csv")
    write_csv(logical_csv_path, logical_rows)

    logical_x_values = []
    for row in logical_rows:
        logical_x_values.append(row["logicas_medio"])

    save_sweep_plot(
        rows=budget_rows,
        x_values=[ratio * 100 for ratio in budget_ratios],
        x_axis_label="orçamento (% do custo total)",
        output_name="orcamento",
    )
    save_sweep_plot(
        rows=logical_rows,
        x_values=logical_x_values,
        x_axis_label="nº de restrições lógicas",
        output_name="logicas",
    )


if __name__ == "__main__":
    requested_stages = sys.argv[1:]
    if len(requested_stages) == 0:
        requested_stages = ["d", "e", "f"]

    if "d" in requested_stages:
        stage_d()

    if "e" in requested_stages:
        stage_e()

    if "f" in requested_stages:
        stage_f()
