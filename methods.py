"""
methods.py
==========

Implementação modular de um solver de Programação Linear Inteira Binária (0-1 ILP)
para o problema de Seleção de Projetos via Branch-and-Bound acoplado ao método
Simplex Dual (`scipy.optimize.linprog` com `method="highs-ds"`).

Dependências
------------
Pacotes Python (`pip install numpy scipy graphviz pytest`):
- numpy    : álgebra matricial e vetores de decisão/restrições.
- scipy    : resolução das relaxações lineares via `scipy.optimize.linprog` ("highs-ds").
- graphviz : geração da especificação DOT para exportação da árvore B&B.
- pytest   : execução da suíte automatizada de testes e validação contra força bruta.

Requisito de sistema adicional:
- Além do pacote Python `graphviz`, é necessário instalar o programa/binário **Graphviz**
  no sistema operacional (executável `dot` disponível no `PATH`, ex.: `sudo apt install graphviz`,
  `sudo pacman -S graphviz` ou `brew install graphviz`) para renderizar arquivos PNG, PDF e SVG.
"""

from __future__ import annotations

import csv
import heapq
import json
import math
import os
import time
from collections import deque
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Literal, Mapping, Optional, Sequence

import numpy as np
from scipy.optimize import linprog

ConstraintOp = Literal["<=", ">=", "=="]
ExplorationStrategy = Literal["best_first", "depth_first"]
BranchingRule = Literal["most_fractional", "smallest_index"]
SolverStatus = Literal["OPTIMAL", "INFEASIBLE", "LIMIT_REACHED", "SOLVER_ERROR"]


# =============================================================================
# 1. MODELO DE SELEÇÃO DE PROJETOS (desacoplado do algoritmo de busca)
# =============================================================================
@dataclass
class Project:
    """Representa um projeto candidato com identificador/nome, custo e retorno."""

    name: str
    cost: float
    profit: float


@dataclass
class Constraint:
    """Restrição linear: sum(coeffs[i] * x_i) <op> rhs, com op em {'<=', '>=', '=='}."""

    name: str
    coeffs: dict[int, float]
    op: ConstraintOp
    rhs: float
    active: bool = True


class ProjectSelectionModel:
    """
    Abstração do problema de Seleção de Projetos (0-1 ILP).

    Gerencia dinamicamente N projetos e M restrições lineares nomeadas,
    compilando todas as restrições ativas para a forma matricial padrão A x <= b.
    """

    def __init__(self, projects: Sequence[Project]) -> None:
        if not projects:
            raise ValueError("O modelo deve conter pelo menos um projeto.")
        for p in projects:
            if not p.name:
                raise ValueError("Todo projeto deve possuir um nome/ID não vazio.")
            if not (math.isfinite(p.cost) and math.isfinite(p.profit)):
                raise ValueError(f"Custo e retorno do projeto {p.name!r} devem ser finitos.")
        self.projects: list[Project] = list(projects)
        self.constraints: dict[str, Constraint] = {}

    @property
    def n(self) -> int:
        """Número total de projetos (variáveis binárias)."""
        return len(self.projects)

    def _validate_index(self, idx: int) -> int:
        if isinstance(idx, bool) or not isinstance(idx, (int, np.integer)):
            raise TypeError(f"Índice de projeto inválido: {idx!r} (esperado int).")
        i = int(idx)
        if not (0 <= i < self.n):
            raise IndexError(
                f"Índice de projeto fora do intervalo [0, {self.n - 1}]: {i}."
            )
        return i

    def _validate_index_group(self, indices: Sequence[int]) -> list[int]:
        validated = [self._validate_index(i) for i in indices]
        if not validated:
            raise ValueError("O subconjunto de índices não pode ser vazio.")
        if len(set(validated)) != len(validated):
            raise ValueError(f"Índices duplicados não são permitidos no grupo: {validated}.")
        return validated

    # ------------------------- CRUD de restrições -------------------------
    def add_constraint(
        self,
        name: str,
        coeffs: Mapping[int, float],
        op: str,
        rhs: float,
    ) -> None:
        """Adiciona uma restrição linear identificada univocamente por `name`."""
        if not name or not name.strip():
            raise ValueError("O identificador da restrição não pode ser vazio.")
        if name in self.constraints:
            raise ValueError(f"Restrição {name!r} já existe.")
        if op not in ("<=", ">=", "=="):
            raise ValueError(f"Operador inválido: {op!r}. Use '<=', '>=' ou '=='.")
        rhs_val = float(rhs)
        if not math.isfinite(rhs_val):
            raise ValueError(f"Termo independente (rhs) deve ser finito: {rhs!r}.")

        clean: dict[int, float] = {}
        for idx, val in coeffs.items():
            i = self._validate_index(idx)
            v = float(val)
            if not math.isfinite(v):
                raise ValueError(f"Coeficiente inválido na variável {i}: {val!r}.")
            if abs(v) > 0.0:
                clean[i] = v

        typed_op: ConstraintOp = op  # type: ignore[assignment]
        self.constraints[name] = Constraint(name=name, coeffs=clean, op=typed_op, rhs=rhs_val)

    def remove_constraint(self, name: str) -> None:
        """Remove permanentemente uma restrição pelo seu identificador."""
        if name not in self.constraints:
            raise KeyError(f"Restrição {name!r} não encontrada.")
        del self.constraints[name]

    def toggle_constraint(self, name: str, active: Optional[bool] = None) -> bool:
        """
        Alterna (ou define explicitamente via `active`) o estado de uma restrição.
        Retorna o novo estado (`True` = ativa, `False` = inativa).
        """
        if name not in self.constraints:
            raise KeyError(f"Restrição {name!r} não encontrada.")
        c = self.constraints[name]
        c.active = (not c.active) if active is None else bool(active)
        return c.active

    def list_constraints(self) -> list[dict[str, Any]]:
        """Lista metadados de todas as restrições cadastradas (ativas e inativas)."""
        return [
            {
                "name": c.name,
                "op": c.op,
                "rhs": c.rhs,
                "coeffs": dict(c.coeffs),
                "active": c.active,
            }
            for c in self.constraints.values()
        ]

    # --------------------- Helpers de alto nível --------------------------
    def add_budget_constraint(self, name: str, budget: float) -> None:
        """Restrição de orçamento: sum(c_i * x_i) <= B."""
        coeffs = {i: p.cost for i, p in enumerate(self.projects)}
        self.add_constraint(name, coeffs, "<=", budget)

    def add_cardinality_max(self, name: str, k: int) -> None:
        """Cardinalidade máxima: sum(x_i) <= k."""
        self.add_constraint(name, {i: 1.0 for i in range(self.n)}, "<=", float(k))

    def add_cardinality_min(self, name: str, k: int) -> None:
        """Cardinalidade mínima: sum(x_i) >= k."""
        self.add_constraint(name, {i: 1.0 for i in range(self.n)}, ">=", float(k))

    def add_dependency(self, name: str, i: int, j: int) -> None:
        """Implicação lógica: projeto `i` só pode ser escolhido se `j` também for (x_i - x_j <= 0)."""
        idx_i = self._validate_index(i)
        idx_j = self._validate_index(j)
        if idx_i == idx_j:
            raise ValueError(f"Um projeto não pode depender de si mesmo (índice {idx_i}).")
        self.add_constraint(name, {idx_i: 1.0, idx_j: -1.0}, "<=", 0.0)

    def add_mutual_exclusion(self, name: str, indices: Sequence[int]) -> None:
        """Exclusão mútua em subconjunto S: sum_{i in S} x_i <= 1."""
        valid = self._validate_index_group(indices)
        self.add_constraint(name, {i: 1.0 for i in valid}, "<=", 1.0)

    def add_at_least_k_from_group(self, name: str, indices: Sequence[int], k: int) -> None:
        """Seleção obrigatória em grupo S: sum_{i in S} x_i >= k."""
        valid = self._validate_index_group(indices)
        self.add_constraint(name, {i: 1.0 for i in valid}, ">=", float(k))

    def add_linear_constraint(
        self,
        name: str,
        coeffs: Mapping[int, float],
        op: str,
        rhs: float,
    ) -> None:
        """Restrição linear genérica customizada."""
        self.add_constraint(name, coeffs, op, rhs)

    # -------------------------- Compilação -------------------------------
    def compile(self) -> tuple[Optional[np.ndarray], Optional[np.ndarray]]:
        """
        Compila todas as restrições ATIVAS para o formato linear padrão A x <= b:
        - `<=` :  +a^T x <= +b
        - `>=` :  -a^T x <= -b
        - `==` :  +a^T x <= +b  e  -a^T x <= -b

        Retorna `(None, None)` caso não haja nenhuma restrição ativa.
        """
        a_rows: list[np.ndarray] = []
        b_vals: list[float] = []

        for c in self.constraints.values():
            if not c.active:
                continue
            row = np.zeros(self.n, dtype=float)
            for i, coef in c.coeffs.items():
                row[i] = coef

            if c.op == "<=":
                a_rows.append(row)
                b_vals.append(c.rhs)
            elif c.op == ">=":
                a_rows.append(-row)
                b_vals.append(-c.rhs)
            else:  # "==" convertida em duas desigualdades <=
                a_rows.append(row)
                b_vals.append(c.rhs)
                a_rows.append(-row.copy())
                b_vals.append(-c.rhs)

        if not a_rows:
            return None, None
        return np.vstack(a_rows), np.asarray(b_vals, dtype=float)


# =============================================================================
# 2. ESTRUTURAS DE ÁRVORE E MÉTRICAS
# =============================================================================
class NodeStatus(str, Enum):
    """Classificação explícita do estado de cada nó da árvore Branch-and-Bound."""

    PENDING = "pending"
    BRANCHED = "branched"
    PRUNED_INFEASIBLE = "pruned_infeasible"
    PRUNED_BOUND = "pruned_bound"
    PRUNED_INTEGRAL = "pruned_integral"


@dataclass
class Node:
    """Representa um nó na árvore de busca Branch-and-Bound."""

    node_id: int
    parent_id: Optional[int]
    branch_var: Optional[int]
    branch_val: Optional[int]
    fixations: dict[int, int]
    depth: int
    decision: Optional[str] = None
    ub: Optional[float] = None
    solution: Optional[np.ndarray] = None
    status: NodeStatus = NodeStatus.PENDING


@dataclass
class SolverMetrics:
    """Instrumentação completa de uma execução do Branch-and-Bound."""

    status: SolverStatus = "SOLVER_ERROR"
    x_best: Optional[np.ndarray] = None
    z_best: Optional[float] = None
    total_combinations: int = 0
    nodes_created: int = 0
    nodes_evaluated: int = 0
    pruned_infeasible: int = 0
    pruned_bound: int = 0
    pruned_integral: int = 0
    max_depth: int = 0
    total_time: float = 0.0
    linprog_time: float = 0.0
    incumbent_history: list[tuple[int, float, float]] = field(default_factory=list)

    CSV_FIELDS: tuple[str, ...] = (
        "status",
        "z_best",
        "x_best",
        "total_combinations",
        "nodes_created",
        "nodes_evaluated",
        "pruned_infeasible",
        "pruned_bound",
        "pruned_integral",
        "max_depth",
        "total_time",
        "linprog_time",
        "incumbent_history",
    )

    def to_dict(self) -> dict[str, Any]:
        """Converte todas as métricas em dicionário serializável."""
        return {
            "status": self.status,
            "z_best": self.z_best,
            "x_best": self.x_best.astype(int).tolist() if self.x_best is not None else None,
            "total_combinations": self.total_combinations,
            "nodes_created": self.nodes_created,
            "nodes_evaluated": self.nodes_evaluated,
            "pruned_infeasible": self.pruned_infeasible,
            "pruned_bound": self.pruned_bound,
            "pruned_integral": self.pruned_integral,
            "max_depth": self.max_depth,
            "total_time": self.total_time,
            "linprog_time": self.linprog_time,
            "incumbent_history": [
                {"node_id": nid, "time": t, "z": z}
                for nid, t, z in self.incumbent_history
            ],
        }

    def to_json(self, path: Optional[str] = None) -> str:
        """Exporta as métricas em formato JSON (opcionalmente gravando em `path`)."""
        payload = json.dumps(self.to_dict(), indent=2)
        if path is not None:
            with open(path, "w", encoding="utf-8") as f:
                f.write(payload)
        return payload

    def to_csv(self, path: str, append: bool = False) -> None:
        """
        Exporta as métricas em CSV mantendo esquema fixo de colunas em qualquer status.
        Listas (`x_best` e `incumbent_history`) são serializadas em JSON compacto.
        """
        d = self.to_dict()
        row: dict[str, Any] = {
            k: (
                json.dumps(d[k])
                if isinstance(d[k], (list, dict))
                else ("" if d[k] is None else d[k])
            )
            for k in self.CSV_FIELDS
        }
        write_header = not append or not os.path.exists(path) or os.path.getsize(path) == 0
        mode = "a" if append else "w"
        with open(path, mode, newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(self.CSV_FIELDS))
            if write_header:
                writer.writeheader()
            writer.writerow(row)


# =============================================================================
# 3. SOLVER BRANCH-AND-BOUND + SIMPLEX
# =============================================================================
class BranchAndBoundSolver:
    """
    Solver Branch-and-Bound do zero para 0-1 ILP usando `scipy.optimize.linprog`
    (`method="highs-ds"`) para calcular as relaxações lineares nos nós.

    Regras determinísticas de desempate e ordem:
    - Filhos gerados sempre na ordem `x_i = 1` (menor `node_id`, explorado primeiro)
      seguido de `x_i = 0`.
    - `most_fractional`: escolhe a variável livre que minimiza `|x_i - 0.5|`
      (arredondado em 12 casas decimais), desempatando pelo menor índice `i`.
    - `smallest_index`: escolhe a variável fracionária livre de menor índice `i`.
    - `best_first`: fila de prioridade ordenada pelo maior limitante superior do pai
      (`-round(ub_pai, 12)`), desempatando pelo menor `node_id` (FIFO).
    """

    def __init__(
        self,
        model: ProjectSelectionModel,
        strategy: ExplorationStrategy = "best_first",
        branching: BranchingRule = "most_fractional",
        max_nodes: Optional[int] = None,
        time_limit: Optional[float] = None,
        store_tree: bool = True,
        tol: float = 1e-6,
    ) -> None:
        if strategy not in ("best_first", "depth_first"):
            raise ValueError(f"Estratégia inválida: {strategy!r}.")
        if branching not in ("most_fractional", "smallest_index"):
            raise ValueError(f"Regra de ramificação inválida: {branching!r}.")
        if max_nodes is not None and max_nodes < 1:
            raise ValueError(f"max_nodes deve ser >= 1 (recebido {max_nodes}).")
        if time_limit is not None and time_limit <= 0.0:
            raise ValueError(f"time_limit deve ser > 0 (recebido {time_limit}).")
        if tol <= 0.0:
            raise ValueError(f"tol deve ser > 0 (recebido {tol}).")

        self.model = model
        self.strategy: ExplorationStrategy = strategy
        self.branching: BranchingRule = branching
        self.max_nodes = max_nodes
        self.time_limit = time_limit
        self.store_tree = store_tree
        self.tol = tol
        self.nodes: dict[int, Node] = {}

    # ------------------------------------------------------------------
    # Auxiliares internos
    # ------------------------------------------------------------------
    def _eval_lp(
        self,
        c: np.ndarray,
        a_ub: Optional[np.ndarray],
        b_ub: Optional[np.ndarray],
        fixations: Mapping[int, int],
        remaining_time: Optional[float],
    ) -> tuple[Optional[float], Optional[np.ndarray], int, float]:
        """Resolve a relaxação linear do nó via Simplex Dual (`highs-ds`)."""
        n = self.model.n
        bounds: list[tuple[float, float]] = [
            (float(fixations[i]), float(fixations[i])) if i in fixations else (0.0, 1.0)
            for i in range(n)
        ]
        options: Optional[dict[str, Any]] = (
            {"time_limit": remaining_time} if remaining_time is not None else None
        )

        t0 = time.perf_counter()
        try:
            res = linprog(
                c,
                A_ub=a_ub,
                b_ub=b_ub,
                bounds=bounds,
                method="highs-ds",
                options=options,
            )
        except Exception:
            return None, None, -1, time.perf_counter() - t0
        dt = time.perf_counter() - t0

        if res.status == 0:
            if res.x is None or res.fun is None:
                return None, None, -1, dt
            return -float(res.fun), np.asarray(res.x, dtype=float), 0, dt
        return None, None, int(res.status), dt

    def _is_integral(self, x: np.ndarray) -> bool:
        return bool(np.all(np.abs(x - np.round(x)) <= self.tol))

    def _verify_feasible(
        self,
        x_int: np.ndarray,
        a_ub: Optional[np.ndarray],
        b_ub: Optional[np.ndarray],
    ) -> bool:
        if np.any((x_int != 0) & (x_int != 1)):
            return False
        if a_ub is not None and b_ub is not None and len(a_ub) > 0:
            if np.any(a_ub @ x_int > b_ub + self.tol):
                return False
        return True

    def _select_branch_var(
        self,
        x: np.ndarray,
        fixations: Mapping[int, int],
    ) -> Optional[int]:
        n = self.model.n
        frac_vars = [
            i
            for i in range(n)
            if i not in fixations and self.tol < x[i] < 1.0 - self.tol
        ]
        if not frac_vars:
            # Fallback caso x estivesse a <= tol de inteiro mas o arredondamento violou A x <= b
            frac_vars = [i for i in range(n) if i not in fixations]
        if not frac_vars:
            return None

        if self.branching == "most_fractional":
            return min(frac_vars, key=lambda i: (round(abs(float(x[i]) - 0.5), 12), i))
        return min(frac_vars)

    # ------------------------------------------------------------------
    # Loop principal do Branch-and-Bound
    # ------------------------------------------------------------------
    def solve(self) -> SolverMetrics:
        """Executa o Branch-and-Bound sobre o estado atual de `self.model`."""
        start = time.perf_counter()
        n = self.model.n
        profits = np.array([p.profit for p in self.model.projects], dtype=float)
        all_integer_profits = all(abs(p - round(p)) <= 1e-9 for p in profits)
        c = -profits
        a_ub, b_ub = self.model.compile()

        self.nodes = {}
        m = SolverMetrics(total_combinations=2**n)

        root = Node(
            node_id=0,
            parent_id=None,
            branch_var=None,
            branch_val=None,
            fixations={},
            depth=0,
            decision=None,
            status=NodeStatus.PENDING,
        )
        if self.store_tree:
            self.nodes[0] = root
        m.nodes_created = 1

        incumbent_x: Optional[np.ndarray] = None
        incumbent_z: float = -math.inf
        lp_time = 0.0
        limit_reached = False
        solver_error = False

        pq: list[tuple[float, int, Node]] = []
        stack: list[Node] = []
        if self.strategy == "best_first":
            heapq.heappush(pq, (-math.inf, 0, root))
        else:
            stack.append(root)

        while pq or stack:
            if self.max_nodes is not None and m.nodes_evaluated >= self.max_nodes:
                limit_reached = True
                break

            remaining_time: Optional[float] = None
            if self.time_limit is not None:
                remaining_time = self.time_limit - (time.perf_counter() - start)
                if remaining_time <= 0.0:
                    limit_reached = True
                    break

            if self.strategy == "best_first":
                _, _, node = heapq.heappop(pq)
            else:
                node = stack.pop()

            m.nodes_evaluated += 1
            m.max_depth = max(m.max_depth, node.depth)

            ub, x, st, dt = self._eval_lp(c, a_ub, b_ub, node.fixations, remaining_time)
            lp_time += dt

            # 1. Poda por inviabilidade (exclusivamente status 2 do linprog)
            if st == 2:
                node.status = NodeStatus.PRUNED_INFEASIBLE
                m.pruned_infeasible += 1
                continue
            # Limite de tempo ou de iterações interno do HiGHS
            if st == 1:
                limit_reached = True
                break
            # Qualquer outra falha numérica/exceção
            if st != 0 or ub is None or x is None:
                solver_error = True
                break

            node.ub = ub
            if self.store_tree:
                node.solution = x

            # 2. Poda por limitante (somente quando já há incumbente)
            if incumbent_x is not None:
                if all_integer_profits:
                    prunable = math.floor(ub + self.tol) <= round(incumbent_z)
                else:
                    prunable = ub <= incumbent_z + self.tol
                if prunable:
                    node.status = NodeStatus.PRUNED_BOUND
                    m.pruned_bound += 1
                    continue

            # 3. Poda por integralidade (arredonda e verifica todas as restrições ativas)
            if self._is_integral(x):
                x_int = np.clip(np.round(x), 0.0, 1.0).astype(int)
                if self._verify_feasible(x_int, a_ub, b_ub):
                    if self.store_tree:
                        node.solution = x_int.astype(float)
                    z = float(profits @ x_int)
                    if incumbent_x is None or z > incumbent_z + self.tol:
                        incumbent_z = z
                        incumbent_x = x_int.copy()
                        m.incumbent_history.append(
                            (node.node_id, time.perf_counter() - start, z)
                        )
                    node.status = NodeStatus.PRUNED_INTEGRAL
                    m.pruned_integral += 1
                    continue
                # Caso o arredondamento viole alguma restrição ativa, não aceita nem poda
                # como integral: prossegue para ramificar nas variáveis livres restantes.

            # 4. Ramificação
            var = self._select_branch_var(x, node.fixations)
            if var is None:
                node.status = NodeStatus.PRUNED_INFEASIBLE
                m.pruned_infeasible += 1
                continue

            node.status = NodeStatus.BRANCHED
            children: list[Node] = []
            # Sempre cria x=1 primeiro (menor node_id) seguido de x=0
            for val in (1, 0):
                cf = dict(node.fixations)
                cf[var] = val
                child = Node(
                    node_id=m.nodes_created,
                    parent_id=node.node_id,
                    branch_var=var,
                    branch_val=val,
                    fixations=cf,
                    depth=node.depth + 1,
                    decision=f"x_{var + 1} = {val}",
                    status=NodeStatus.PENDING,
                )
                if self.store_tree:
                    self.nodes[child.node_id] = child
                m.nodes_created += 1
                children.append(child)

            if self.strategy == "best_first":
                parent_prio = -round(ub, 12)
                for child in children:
                    heapq.heappush(pq, (parent_prio, child.node_id, child))
            else:
                # Empilha x=0 antes de x=1 para que x=1 seja desempilhado primeiro no DFS
                for child in reversed(children):
                    stack.append(child)

        m.total_time = time.perf_counter() - start
        m.linprog_time = lp_time

        if solver_error:
            m.status = "SOLVER_ERROR"
        elif limit_reached:
            m.status = "LIMIT_REACHED"
        elif incumbent_x is not None:
            m.status = "OPTIMAL"
        else:
            m.status = "INFEASIBLE"

        m.x_best = incumbent_x
        m.z_best = incumbent_z if incumbent_x is not None else None
        return m


# =============================================================================
# 4. VALIDAÇÃO POR FORÇA BRUTA
# =============================================================================
def brute_force(
    model: ProjectSelectionModel,
    tol: float = 1e-6,
    max_n: int = 22,
) -> tuple[Optional[np.ndarray], Optional[float]]:
    """
    Enumera exaustivamente as 2^N combinações binárias para N pequeno,
    verificando todas as restrições ativas compiladas pelo modelo.
    """
    n = model.n
    if n > max_n:
        raise ValueError(
            f"Força bruta restrita a N <= {max_n} para evitar explosão exponencial (N={n})."
        )
    profits = np.array([p.profit for p in model.projects], dtype=float)
    a_ub, b_ub = model.compile()

    best_x: Optional[np.ndarray] = None
    best_z: float = -math.inf

    for mask in range(2**n):
        x = np.array([(mask >> i) & 1 for i in range(n)], dtype=int)
        if a_ub is not None and b_ub is not None and len(a_ub) > 0:
            if np.any(a_ub @ x > b_ub + tol):
                continue
        z = float(profits @ x)
        if best_x is None or z > best_z:
            best_z = z
            best_x = x

    return best_x, (best_z if best_x is not None else None)


# =============================================================================
# 5. VISUALIZAÇÃO DA ÁRVORE PERCORRIDA
# =============================================================================
class TreeVisualizer:
    """
    Visualizador da árvore de Branch-and-Bound em texto indentado e via Graphviz.

    O destaque visual de ótimo (`*ÓTIMO*`) preserva o status original do nó e
    só é ativado quando o status final da execução é comprovadamente `OPTIMAL`.
    """

    _COLORS: dict[NodeStatus, str] = {
        NodeStatus.PENDING: "#FFF9C4",            # amarelo claro (não avaliado)
        NodeStatus.BRANCHED: "#BBDEFB",           # azul claro (ramificado)
        NodeStatus.PRUNED_INFEASIBLE: "#FFCDD2",  # vermelho claro (inviável)
        NodeStatus.PRUNED_BOUND: "#E0E0E0",       # cinza (limitante)
        NodeStatus.PRUNED_INTEGRAL: "#C8E6C9",    # verde claro (integral)
    }

    _SUPPORTED_FORMATS: frozenset[str] = frozenset({"png", "pdf", "svg"})

    def __init__(
        self,
        nodes: Mapping[int, Node],
        root_id: int = 0,
        optimal_node_id: Optional[int] = None,
        solver_status: str = "OPTIMAL",
        metrics: Optional[SolverMetrics] = None,
    ) -> None:
        self.nodes: dict[int, Node] = dict(nodes)
        self.root_id = root_id

        effective_status = metrics.status if metrics is not None else solver_status
        candidate_opt = optimal_node_id
        if candidate_opt is None and metrics is not None and metrics.incumbent_history:
            candidate_opt = metrics.incumbent_history[-1][0]

        # Garante a invariante: só marca o nó ótimo se a execução terminou com OPTIMAL
        self.optimal_node_id: Optional[int] = (
            candidate_opt if effective_status == "OPTIMAL" else None
        )

        # Mapa de adjacência pré-computado em O(V)
        self._children_map: dict[int, list[Node]] = {nid: [] for nid in self.nodes}
        for nd in sorted(self.nodes.values(), key=lambda item: item.node_id):
            if nd.parent_id is not None and nd.parent_id in self._children_map:
                self._children_map[nd.parent_id].append(nd)

    def _children(self, nid: int) -> list[Node]:
        return self._children_map.get(nid, [])

    @staticmethod
    def _edge_label(node: Node) -> str:
        if node.decision is not None:
            return node.decision
        if node.branch_var is not None and node.branch_val is not None:
            return f"x_{node.branch_var + 1} = {node.branch_val}"
        return ""

    # -- Saída textual no terminal -------------------------------------
    def print_text(self, max_nodes: Optional[int] = None) -> str:
        """Imprime e retorna a árvore indentada no terminal."""
        if not self.nodes or self.root_id not in self.nodes:
            msg = "(árvore vazia — verifique se store_tree=True)"
            print(msg)
            return msg

        if max_nodes is not None and max_nodes <= 0:
            msg = f"... ({len(self.nodes)} nó(s) omitido(s) por max_nodes={max_nodes})"
            print(msg)
            return msg

        lines: list[str] = []
        rendered_count = 0

        def fmt(n: Node) -> str:
            ub_str = f"{n.ub:.4f}" if n.ub is not None else "None"
            edge = self._edge_label(n)
            parts = [f"[{n.node_id}] d={n.depth}"]
            if edge:
                parts.append(f"aresta=({edge})")
            parts.append(f"ub={ub_str}")
            parts.append(f"status={n.status.value}")
            if n.solution is not None:
                parts.append(f"sol={np.round(n.solution, 3).tolist()}")
            if n.node_id == self.optimal_node_id:
                parts.append("*ÓTIMO*")
            return "  ".join(parts)

        def visit(nid: int, prefix: str, is_last: bool, is_root: bool = False) -> None:
            nonlocal rendered_count
            if max_nodes is not None and rendered_count >= max_nodes:
                return
            rendered_count += 1
            node = self.nodes[nid]
            if is_root:
                lines.append(fmt(node))
                child_prefix = ""
            else:
                conn = "└── " if is_last else "├── "
                lines.append(prefix + conn + fmt(node))
                child_prefix = prefix + ("    " if is_last else "│   ")

            kids = self._children(nid)
            for idx, k in enumerate(kids):
                visit(k.node_id, child_prefix, idx == len(kids) - 1)

        visit(self.root_id, "", True, is_root=True)
        omitted = len(self.nodes) - rendered_count
        if omitted > 0:
            lines.append(f"... ({omitted} nó(s) omitido(s) por max_nodes={max_nodes})")

        output = "\n".join(lines)
        print(output)
        return output

    # -- Exportação gráfica via Graphviz -------------------------------
    def export_graphviz(
        self,
        filename: str,
        fmt: str = "png",
        max_render_nodes: Optional[int] = None,
    ) -> str:
        """
        Renderiza a árvore usando exclusivamente Graphviz em PNG, PDF ou SVG,
        adequada para inclusão em relatórios LaTeX.
        """
        fmt_lower = fmt.lower()
        if fmt_lower not in self._SUPPORTED_FORMATS:
            raise ValueError(
                f"Formato {fmt!r} não suportado. Escolha entre {sorted(self._SUPPORTED_FORMATS)}."
            )
        if not self.nodes or self.root_id not in self.nodes:
            raise ValueError("Árvore vazia: ative store_tree=True para exportar com Graphviz.")
        if max_render_nodes is not None and max_render_nodes < 1:
            raise ValueError(f"max_render_nodes deve ser >= 1 (recebido {max_render_nodes}).")

        try:
            from graphviz import Digraph
        except ImportError as e:
            raise ImportError(
                "Pacote Python 'graphviz' não encontrado (`pip install graphviz`). "
                "Lembre-se também de instalar o binário Graphviz (`dot`) no sistema."
            ) from e

        dot = Digraph(format=fmt_lower)
        dot.attr(rankdir="TB")
        dot.attr("node", shape="box", style="rounded,filled", fontname="Helvetica", fontsize="10")
        dot.attr("edge", fontname="Helvetica", fontsize="9")

        rendered: set[int] = set()
        queue: deque[int] = deque([self.root_id])

        while queue:
            nid = queue.popleft()
            if nid in rendered:
                continue
            if max_render_nodes is not None and len(rendered) >= max_render_nodes:
                break
            rendered.add(nid)

            node = self.nodes[nid]
            fill = self._COLORS.get(node.status, "white")
            ub_txt = f"{node.ub:.4f}" if node.ub is not None else "—"
            label_lines = [
                f"Nó #{node.node_id} (d={node.depth})",
                f"UB = {ub_txt}",
                f"{node.status.value}",
            ]
            if node.solution is not None and node.status == NodeStatus.PRUNED_INTEGRAL:
                sol_int = np.round(node.solution).astype(int).tolist()
                label_lines.append(f"x = {sol_int}")

            attrs: dict[str, str] = {"fillcolor": fill, "color": "#555555", "penwidth": "1.2"}
            if nid == self.optimal_node_id:
                # Destaque visual preservando a cor/status original do nó
                attrs["penwidth"] = "3.0"
                attrs["color"] = "#1B5E20"
                attrs["peripheries"] = "2"
                label_lines.append("★ ÓTIMO ★")

            dot.node(str(nid), "\n".join(label_lines), **attrs)
            for child in self._children(nid):
                queue.append(child.node_id)

        truncated_parents: list[int] = []
        for nid in sorted(rendered):
            node = self.nodes[nid]
            if node.parent_id is not None and node.parent_id in rendered:
                dot.edge(str(node.parent_id), str(nid), label=self._edge_label(node))
            if any(c.node_id not in rendered for c in self._children(nid)):
                truncated_parents.append(nid)

        omitted = len(self.nodes) - len(rendered)
        if omitted > 0:
            dot.node(
                "TRUNC",
                f"... (+{omitted} nó(s) omitido(s))",
                shape="note",
                style="dashed,filled",
                fillcolor="#FAFAFA",
                color="#888888",
            )
            for pid in truncated_parents:
                dot.edge(str(pid), "TRUNC", style="dashed", color="#888888")

        try:
            rendered_path: str = dot.render(filename, cleanup=True)
        except Exception as e:
            raise RuntimeError(
                f"Falha ao executar o binário Graphviz ('dot'): {e}. "
                "Certifique-se de que o programa Graphviz está instalado no sistema."
            ) from e
        return rendered_path
