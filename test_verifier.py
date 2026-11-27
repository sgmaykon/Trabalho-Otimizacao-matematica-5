"""Testes do verificador (arquivo novo): ele precisa ACEITAR o correto e REJEITAR o errado."""
import copy
import json

from instances import generate_instance
from verifier import verify


def _sol(name):
    return json.load(open(f"inst/solutions/{name}.sol.json"))


def test_accepts_solver_output():
    inst = generate_instance(30, 1)
    assert verify(inst, _sol("inst_n30_s1"))["ok"]


def test_rejects_budget_violation():
    inst = generate_instance(30, 1)
    s = _sol("inst_n30_s1"); s["x"] = [1] * 30; s["z"] = sum(inst["profits"])
    assert not verify(inst, s)["ok"]


def test_rejects_wrong_objective():
    inst = generate_instance(30, 1)
    s = _sol("inst_n30_s1"); s["z"] += 1
    assert not verify(inst, s)["ok"]


def test_rejects_suboptimal_claimed_optimal():
    inst = generate_instance(20, 1)  # N<=20 -> referência por enumeração
    s = copy.deepcopy(_sol("inst_n20_s1"))
    i = s["x"].index(1); s["x"][i] = 0
    s["z"] = sum(p * v for p, v in zip(inst["profits"], s["x"]))
    r = verify(inst, s)
    assert not r["ok"] and any("não ótima" in e or "viol" in e for e in r["errors"])


def test_rejects_bad_binary():
    inst = generate_instance(10, 1)
    assert not verify(inst, {"status": "OPTIMAL", "x": [2] + [0] * 9, "z": 0})["ok"]
