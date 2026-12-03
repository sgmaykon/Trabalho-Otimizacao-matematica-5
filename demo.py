from methods import (
    BranchAndBoundSolver,
    Project,
    ProjectSelectionModel,
    TreeVisualizer,
)

# 1. Definir projetos e criar modelo
model = ProjectSelectionModel([
    Project("P1", cost=4, profit=9),
    Project("P2", cost=5, profit=11),
    Project("P3", cost=6, profit=14),
    Project("P4", cost=3, profit=7),
    Project("P5", cost=2, profit=5),
])

# 2. Adicionar as restrições do problema inicial
# model.add_cardinality_min("minimo_um_projeto", k=1)                  # sum(x) >= 1
# model.add_linear_constraint("restricao_linear", {0: 1, 2: -1}, "==", 0)  # x_1 - x_3 == 0
model.add_budget_constraint("orcamento", budget=16)
model.add_cardinality_max("maximo_tres_projetos", k=3)
model.add_dependency("p3_depende_p1", i=2, j=0)          # x_3 <= x_1
model.add_mutual_exclusion("p2_p4_exclusivos", [1, 3])  # x_2 + x_4 <= 1
model.add_at_least_k_from_group("p1_ou_p5", [0, 4], k=1)  # x_1 + x_5 >= 1

# 3. Configurar e executar o solver Branch-and-Bound
solver = BranchAndBoundSolver(
    model,
    strategy="best_first",          # ou "depth_first"
    branching="most_fractional",    # ou "smallest_index"
    max_nodes=1000,
    time_limit=10.0,
    store_tree=True,                # False para benchmarks grandes sem uso de memória
)
metrics = solver.solve()

print(metrics.status, metrics.x_best, metrics.z_best)
metrics.to_json("resultado.json")
metrics.to_csv("benchmarks.csv", append=True)

# 4. Visualizar a árvore no terminal e exportar PDF
viz = TreeVisualizer(solver.nodes, metrics=metrics)
viz.print_text(max_nodes=50)
viz.export_graphviz("arvore_bnb", fmt="pdf", max_render_nodes=50)

# 5. Manipular restrições dinamicamente e resolver novamente
model.toggle_constraint("p2_p4_exclusivos")  # desativa temporariamente
model.toggle_constraint("maximo_tres_projetos")  # desativa temporariamente
model.toggle_constraint("p3_depende_p1")  # desativa temporariamente
model.toggle_constraint("p1_ou_p5")  # desativa temporariamente
metrics_novo = solver.solve()
print("\n Com uma restrição desativada:")
print(metrics_novo.status, metrics_novo.x_best, metrics_novo.z_best)
