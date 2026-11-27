"""
verifier.py
===========
Verificador INDEPENDENTE de soluções. Não importa `methods.py`: lê apenas o
JSON da instância e o JSON da solução e confere, em Python puro:

  1. formato   : x tem N entradas, todas em {0,1};
  2. orçamento : sum c_i x_i <= B;
  3. restrições: cada restrição lógica da instância (coeficientes, op, rhs);
  4. objetivo  : recalcula sum p_i x_i e compara com o z declarado;
  5. otimalidade (opcional, via solver independente):
       - N <= 20  : enumeração exaustiva 2^N;
       - qualquer N: scipy.optimize.milp (HiGHS MIP), código distinto do B&B.
     Só é feita quando o status declarado é OPTIMAL.

Uso:  python verifier.py inst/inst_n30_s1.json inst/solutions/inst_n30_s1.sol.json
"""

from __future__ import annotations

import json
import sys
from itertools import product

EPS = 1e-9


def check_feasibility(inst: dict, x: list[int]) -> list[str]:
    """Retorna lista de violações (vazia = solução viável)."""
    errs: list[str] = []
    n = inst["n"]
    if len(x) != n:
        return [f"tamanho de x = {len(x)} != N = {n}"]
    if any(v not in (0, 1) for v in x):
        return ["x contém valores fora de {0,1}"]
    cost = sum(c * v for c, v in zip(inst["costs"], x))
    if cost > inst["budget"] + EPS:
        errs.append(f"orçamento violado: {cost} > {inst['budget']}")
    for c in inst["constraints"]:
        lhs = sum(coef * x[int(i)] for i, coef in c["coeffs"].items())
        rhs, op = c["rhs"], c["op"]
        ok = (lhs <= rhs + EPS) if op == "<=" else (lhs >= rhs - EPS) if op == ">=" else abs(lhs - rhs) <= EPS
        if not ok:
            errs.append(f"{c['name']}: {lhs} {op} {rhs} violada")
    return errs


def objective(inst: dict, x: list[int]) -> float:
    return float(sum(p * v for p, v in zip(inst["profits"], x)))


def _exhaustive_opt(inst: dict) -> float | None:
    best = None
    for x in product((0, 1), repeat=inst["n"]):
        if not check_feasibility(inst, list(x)):
            z = objective(inst, list(x))
            best = z if best is None or z > best else best
    return best


def _milp_opt(inst: dict) -> float | None:
    import numpy as np
    from scipy.optimize import Bounds, LinearConstraint, milp

    n = inst["n"]
    rows = [np.array(inst["costs"], float)]
    lo, hi = [-np.inf], [float(inst["budget"])]
    for c in inst["constraints"]:
        r = np.zeros(n)
        for i, v in c["coeffs"].items():
            r[int(i)] = v
        rows.append(r)
        lo.append(-np.inf if c["op"] == "<=" else c["rhs"])
        hi.append(np.inf if c["op"] == ">=" else c["rhs"])
    res = milp(-np.array(inst["profits"], float), integrality=np.ones(n),
               bounds=Bounds(0, 1), constraints=LinearConstraint(np.array(rows), lo, hi))
    return -float(res.fun) if res.status == 0 else None


def verify(inst: dict, sol: dict, check_optimality: bool = True) -> dict:
    """Retorna relatório {ok, feasible, objective_ok, optimal_ok, errors, ...}."""
    rep = {"ok": True, "errors": [], "z_recomputed": None, "z_reference": None,
           "reference_solver": None}
    status, x, z = sol.get("status"), sol.get("x"), sol.get("z")
    if x is None:
        # sem solução: só é coerente se o status não for OPTIMAL
        if status == "OPTIMAL":
            rep["errors"].append("status OPTIMAL sem vetor x")
        elif status == "INFEASIBLE" and check_optimality and _milp_opt(inst) is not None:
            rep["errors"].append("declarou INFEASIBLE, mas o MILP independente achou solução")
        rep["ok"] = not rep["errors"]
        return rep
    x = [int(round(v)) for v in x]
    rep["errors"] += check_feasibility(inst, x)
    zr = objective(inst, x)
    rep["z_recomputed"] = zr
    if z is None or abs(zr - float(z)) > 1e-6:
        rep["errors"].append(f"objetivo declarado {z} != recalculado {zr}")
    if check_optimality and status == "OPTIMAL" and not rep["errors"]:
        if inst["n"] <= 20:
            ref, rep["reference_solver"] = _exhaustive_opt(inst), "enumeracao_2^N"
        else:
            ref, rep["reference_solver"] = _milp_opt(inst), "scipy_milp"
        rep["z_reference"] = ref
        if ref is None or abs(ref - zr) > 1e-6:
            rep["errors"].append(f"não ótima: z={zr} vs referência={ref}")
    rep["ok"] = not rep["errors"]
    return rep


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit("uso: python verifier.py <instancia.json> <solucao.json>")
    inst = json.load(open(sys.argv[1], encoding="utf-8"))
    sol = json.load(open(sys.argv[2], encoding="utf-8"))
    r = verify(inst, sol)
    print(json.dumps(r, ensure_ascii=False, indent=1))
    sys.exit(0 if r["ok"] else 1)
