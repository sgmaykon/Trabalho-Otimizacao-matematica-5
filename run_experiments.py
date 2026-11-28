"""
run_experiments.py
==================
Itens d), e) e f). Script NOVO (não altera os arquivos existentes):
  d) gera instâncias maiores em ./inst, resolve com o B&B, grava a solução em
     ./inst/solutions e passa cada solução pelo verificador independente;
  e) compara 2^N com os nós efetivamente criados/avaliados (results/esforco.csv + figura);
  f) varre o orçamento e o número de restrições lógicas (results/*.csv + figuras).
Uso: python run_experiments.py [d] [e] [f]   (sem argumentos: executa tudo)
"""

from __future__ import annotations

import csv
import json
import os
import statistics as st
import sys

from instances import count_logical, generate_instance, load_instance, save_instance, to_model
from methods import BranchAndBoundSolver
from verifier import verify

INST, SOL, RES = "inst", os.path.join("inst", "solutions"), "results"
MAX_NODES, TLIM = 200_000, 120.0
SIZES = [10, 15, 20, 30, 40, 60, 80, 100, 200, 500, 1000]
SEEDS = [1, 2, 3]


def solve(inst: dict):
    s = BranchAndBoundSolver(to_model(inst), strategy="best_first", branching="most_fractional",
                             max_nodes=MAX_NODES, time_limit=TLIM, store_tree=False)
    return s.solve()


def sol_dict(m) -> dict:
    d = m.to_dict()
    return {"status": m.status, "z": m.z_best,
            "x": None if m.x_best is None else [int(v) for v in m.x_best],
            "metrics": {k: d[k] for k in d if k not in ("x_best", "incumbent_history")}}


def stage_d() -> None:
    os.makedirs(SOL, exist_ok=True)
    rows = []
    for n in SIZES:
        for s in SEEDS:
            inst = generate_instance(n, s)
            path = os.path.join(INST, inst["name"] + ".json")
            save_instance(inst, path)
            m = solve(inst)
            sd = sol_dict(m)
            with open(os.path.join(SOL, inst["name"] + ".sol.json"), "w") as f:
                json.dump(sd, f, indent=1)
            # releitura do disco: o verificador só enxerga os arquivos
            rep = verify(load_instance(path), json.load(open(os.path.join(SOL, inst["name"] + ".sol.json"))))
            rows.append({"instance": inst["name"], "n": n, "seed": s, "budget": inst["budget"],
                         "logical": count_logical(inst), "status": m.status, "z": m.z_best,
                         "nodes": m.nodes_created, "time": round(m.total_time, 3),
                         "verified": rep["ok"], "ref_solver": rep["reference_solver"],
                         "z_ref": rep["z_reference"], "errors": "; ".join(rep["errors"])})
            print(f"{inst['name']:<16} {m.status:<9} z={m.z_best} nós={m.nodes_created:<6} "
                  f"verif={'OK' if rep['ok'] else 'FALHOU ' + str(rep['errors'])}")
    write_csv(os.path.join(RES, "instancias.csv"), rows)


def write_csv(path: str, rows: list[dict]) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def stage_e() -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = list(csv.DictReader(open(os.path.join(RES, "instancias.csv"), encoding="utf-8")))
    agg = []
    for n in SIZES:
        r = [x for x in rows if int(x["n"]) == n]
        nodes = [int(x["nodes"]) for x in r]
        agg.append({"n": n, "combinacoes_2N": 2 ** n, "nos_medio": round(st.mean(nodes), 1),
                    "nos_max": max(nodes), "fracao_explorada": st.mean(nodes) / 2 ** n,
                    "tempo_medio_s": round(st.mean(float(x["time"]) for x in r), 3)})
    write_csv(os.path.join(RES, "esforco.csv"), agg)
    fig, ax = plt.subplots(figsize=(6, 3.8))
    sub = [x for x in agg if x["n"] <= 100]  # até N=100 (acima disso 2^N estoura a escala; ver tabela)
    ax.semilogy([x["n"] for x in sub], [x["combinacoes_2N"] for x in sub], "o-", label="$2^N$ combinações")
    ax.semilogy([x["n"] for x in sub], [x["nos_medio"] for x in sub], "s-", label="nós criados (média)")
    ax.set_xlabel("N (projetos)"); ax.set_ylabel("quantidade (escala log)"); ax.grid(alpha=.3); ax.legend()
    fig.tight_layout(); fig.savefig(os.path.join(RES, "esforco.pdf"))
    for a in agg:
        print(a)


def sweep(make, values, n=40, seeds=range(1, 6)):
    out = []
    for v in values:
        nodes, times, logical = [], [], []
        for s in seeds:
            inst = make(v, s, n)
            m = solve(inst)
            rep = verify(inst, sol_dict(m))
            assert rep["ok"], rep["errors"]
            nodes.append(m.nodes_created); times.append(m.total_time); logical.append(count_logical(inst))
        out.append({"valor": v, "logicas_medio": st.mean(logical), "nos_medio": st.mean(nodes),
                    "nos_max": max(nodes), "nos_min": min(nodes), "tempo_medio_s": st.mean(times)})
        print(out[-1])
    return out


def stage_f() -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    n = 40
    ratios = [0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
    a = sweep(lambda v, s, n: generate_instance(n, s, budget_ratio=v), ratios, n)
    write_csv(os.path.join(RES, "orcamento.csv"), a)
    # fator de escala k: k*n/2 dependências, k*n/3 exclusões, k*n/6 "pelo menos um"
    ks = [0, 0.5, 1, 2, 3, 4, 6]
    b = sweep(lambda k, s, n: generate_instance(n, s, n_dep=int(k * n / 2), n_excl=int(k * n / 3),
                                                n_alo=int(k * n / 6)), ks, n)
    write_csv(os.path.join(RES, "logicas.csv"), b)
    for rows, xs, xl, fn in ((a, ratios, "orçamento $B/\\sum c_i$", "orcamento"),
                             (b, [r["logicas_medio"] for r in b], "nº de restrições lógicas", "logicas")):
        fig, ax = plt.subplots(figsize=(6, 3.8))
        ax.fill_between(xs, [r["nos_min"] for r in rows], [r["nos_max"] for r in rows], alpha=.2)
        ax.plot(xs, [r["nos_medio"] for r in rows], "o-", label="nós criados (média; faixa min–max)")
        ax.set_yscale("log"); ax.set_xlabel(xl); ax.set_ylabel("nós criados")
        ax.grid(alpha=.3); ax.legend(); fig.tight_layout(); fig.savefig(os.path.join(RES, fn + ".pdf"))


if __name__ == "__main__":
    st_ = set(sys.argv[1:]) or {"d", "e", "f"}
    if "d" in st_: stage_d()
    if "e" in st_: stage_e()
    if "f" in st_: stage_f()
