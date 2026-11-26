# Solver 0-1 ILP para Seleção de Projetos (Branch-and-Bound + Simplex Dual)

Implementação modular em Python 3.10+ de um resolvedor exato de **Programação Linear Inteira Binária (0-1 ILP)** aplicado ao problema de **Seleção de Projetos**, desenvolvido do zero com **Branch-and-Bound** acoplado ao **Simplex Dual** (`scipy.optimize.linprog` com `method="highs-ds"`).

---

## Sumário

1. [Estrutura do Projeto](#1-estrutura-do-projeto)
2. [Decisões de Design e Arquitetura](#2-decisões-de-design-e-arquitetura)
3. [Decisões de Implementação e Rigor Numérico](#3-decisões-de-implementação-e-rigor-numérico)
4. [Estratégia de Validação e Suíte de Testes](#4-estratégia-de-validação-e-suíte-de-testes)
5. [Manual de Instalação e Execução](#5-manual-de-instalação-e-execução)
6. [Guia Rápido de Uso da API](#6-guia-rápido-de-uso-da-api)

---

## 1. Estrutura do Projeto

O projeto está dividido em **3 arquivos Python** com responsabilidades estritamente separadas:

| Arquivo | Papel | Principais Componentes |
| :--- | :--- | :--- |
| `methods.py` | Núcleo de modelagem, otimização, métricas, validação e visualização | `Project`, `Constraint`, `ProjectSelectionModel`, `BranchAndBoundSolver`, `SolverMetrics`, `Node`, `NodeStatus`, `TreeVisualizer`, `brute_force` |
| `main.py` | Script executável de demonstração | Construção do problema-base, remoção/adição dinâmica de restrições, comparação com força bruta e exportação da árvore (texto + PNG/PDF/SVG) |
| `test_methods.py` | Suíte automatizada de testes (`pytest`) | 67 execuções de teste cobrindo otimalidade, inviabilidade, casos numéricos limítrofes, limites de parada, serialização e visualização |

```mermaid
flowchart LR
    M["ProjectSelectionModel\n(Projetos + Restrições Dinâmicas)"] -->|"compile() → A x ≤ b"| S["BranchAndBoundSolver\n(Busca + Podas)"]
    S <-->|"bounds (0,0)/(1,1)"| LP["scipy.optimize.linprog\n(Simplex Dual: highs-ds)"]
    S -->|"retorna"| MET["SolverMetrics\n(Dict / JSON / CSV)"]
    S -->|"solver.nodes"| VIZ["TreeVisualizer\n(Texto + Graphviz PNG/PDF/SVG)"]
    M -->|"validação N pequeno"| BF["brute_force\n(Enumeração 2^N)"]
```

---

## 2. Decisões de Design e Arquitetura

### 2.1 Desacoplamento Total entre Modelo, Solver e Visualizador
- **`ProjectSelectionModel` não conhece o algoritmo de busca:** o modelo apenas armazena os projetos ($c_i, p_i$) e um dicionário de objetos `Constraint` identificados por nome único (`name`). Nenhuma regra de negócio (orçamento, precedência, cardinalidade etc.) existe hardcoded dentro do `BranchAndBoundSolver`.
- **Compilação sob demanda em `solve()`:** em vez de congelar as matrizes no construtor `__init__` do solver, `self.model.compile()` é chamado no início de cada execução de `solve()`. Isso permite adicionar, remover (`remove_constraint`) ou ativar/desativar (`toggle_constraint`) restrições no modelo e reutilizar a mesma instância de `BranchAndBoundSolver` sem risco de estado obsoleto (*stale state*).
- **Helpers semânticos construídos sobre uma única primitiva:** métodos de alto nível (`add_budget_constraint`, `add_cardinality_max`, `add_cardinality_min`, `add_dependency`, `add_mutual_exclusion`, `add_at_least_k_from_group` e `add_linear_constraint`) delegam todos para `add_constraint(...)`, centralizando em um único ponto as validações de domínio (índices em $[0, N-1]$, finitude de coeficientes/RHS e unicidade de identificadores).

### 2.2 Representação Canônica Uniforme $A x \le b$
Todas as restrições ativas são compiladas automaticamente para a forma linear padrão de desigualdades $A x \le b$:
- **Menor ou igual (`<=`):** $+a^T x \le +b$
- **Maior ou igual (`>=`):** multiplicada por $-1$, gerando $-a^T x \le -b$
- **Igualdade (`==`):** desdobrada no par $+a^T x \le +b$ e $-a^T x \le -b$

Essa escolha simplifica tanto a chamada ao `linprog` quanto a verificação de viabilidade inteira (`A @ x <= b + tol`) no solver e na força bruta, mantendo um único contrato algébrico em todo o código.

### 2.3 Semântica Estrita de Status Final
Um solver científico nunca deve declarar otimalidade ou inviabilidade sem certificado matemático completo. Por isso, `SolverMetrics.status` distingue quatro estados mutuamente exclusivos:
1. **`OPTIMAL`:** toda a árvore foi explorada/podada sem erros e ao menos uma solução inteira viável (*incumbent*) foi encontrada.
2. **`INFEASIBLE`:** toda a árvore foi exaurida sem atingir limites nem erros, e nenhuma solução inteira viável existe.
3. **`LIMIT_REACHED`:** a busca foi interrompida por `max_nodes`, por `time_limit` ou por limite interno de tempo/iterações do HiGHS (`res.status == 1`). Se já houver um *incumbent*, ele é retornado em `x_best`/`z_best` como **melhor solução encontrada até o momento**, sem afirmar que é ótimo; se não houver *incumbent*, `x_best` é `None` sem concluir que o problema é inviável.
4. **`SOLVER_ERROR`:** qualquer falha numérica inesperada (`res.status` diferente de `0`, `1` e `2`) ou exceção levantada pelo `linprog`.

### 2.4 Invariante Visual do Nó Ótimo em `TreeVisualizer`
Para evitar gráficos enganosos em relatórios técnicos, a regra *"só destacar visualmente o nó ótimo se a execução terminou com `OPTIMAL`"* foi encapsulada **dentro do próprio `TreeVisualizer`** (via parâmetro `metrics` / `solver_status`), e não deixada sob responsabilidade do código chamador. Além disso, o destaque (`★ ÓTIMO ★`, borda dupla e traço espesso) preserva integralmente a cor e o `NodeStatus` originais do nó (`pruned_integral`).

---

## 3. Decisões de Implementação e Rigor Numérico

### 3.1 Relaxação Linear via Simplex Dual e Fixação por *Bounds*
- **Conversão de sentido:** como `scipy.optimize.linprog` resolve problemas de minimização, maximizar $Z = p^T x$ é convertido em minimizar $-p^T x$, recuperando o limitante superior do nó como $UB = -\text{res.fun}$.
- **Método `highs-ds`:** utiliza explicitamente o Simplex Dual da biblioteca HiGHS, ideal para Branch-and-Bound onde os nós diferem apenas nos limites das variáveis.
- **Isolamento entre ramos:** cada nó armazena um dicionário próprio `fixations: dict[int, int]` copiado do pai e acrescido da decisão da aresta. Na avaliação do nó, variáveis livres recebem limites `(0.0, 1.0)` e variáveis fixadas recebem `(0.0, 0.0)` ou `(1.0, 1.0)`. As matrizes do modelo jamais são mutadas.
- **Repasse do `time_limit`:** antes de cada chamada ao `linprog`, calcula-se o tempo restante `remaining_time = time_limit - elapsed` e passa-se `options={"time_limit": remaining_time}` ao HiGHS, evitando que um único LP longo extrapole o orçamento de tempo.

### 3.2 Hierarquia de Podas e Tratamento de Arredondamento Apertado
Com tolerância padrão `tol = 1e-6`, cada nó avaliado passa pela seguinte sequência:

1. **`PRUNED_INFEASIBLE`:** exclusivamente quando `linprog` retorna `status == 2` (relaxação linear infactível).
2. **`PRUNED_BOUND`:** avaliada apenas quando já existe *incumbent* ($Z^*$):
   - Se **todos** os retornos $p_i$ são inteiros (`|p_i - round(p_i)| <= 1e-9`), qualquer solução inteira tem objetivo inteiro; logo, poda-se quando $\lfloor UB + \text{tol} \rfloor \le \text{round}(Z^*)$.
   - Caso haja retornos fracionários, poda-se apenas quando $UB \le Z^* + \text{tol}$.
3. **`PRUNED_INTEGRAL` com verificação pós-arredondamento:**
   - Verifica-se se $|x_i - \text{round}(x_i)| \le \text{tol}$ para todo $i$.
   - Caso positivo, arredonda-se `x` para `x_int` $\in \{0, 1\}^N$ (`dtype=int`) e **revalida-se explicitamente `A @ x_int <= b + tol`**.
   - **Cuidado numérico crítico:** em restrições muito apertadas (ex.: $10 x_1 \le 9.999995$), o LP pode retornar $x_1 = 0.9999995$ (dentro de `tol = 1e-6` de $1$), mas o ponto arredondado $x_1 = 1$ é **inviável**. Se o algoritmo podasse esse nó como integral, descartaria a subárvore contendo a solução viável $x_1 = 0$. Nossa implementação detecta a falha em `_verify_feasible` e **não poda o nó**, prosseguindo para ramificar nas variáveis livres restantes.

### 3.3 Determinismo em Ramificação, Busca e Ordem dos Filhos
Para garantir reprodutibilidade científica entre execuções e plataformas:
- **Ordem dos filhos ($x_i = 1$ primeiro):** os filhos são sempre instanciados na ordem `val = 1` (menor `node_id`) seguido de `val = 0` (maior `node_id`).
  - No **`best_first`**, ambos herdam a prioridade do pai (`-round(ub_pai, 12)`), e o desempate natural da *heap* pelo menor `node_id` avalia $x_i = 1$ primeiro (e segue ordem FIFO entre nós de pais distintos com mesmo $UB$).
  - No **`depth_first`**, os filhos são empilhados em ordem reversa (`x_i = 0`, depois `x_i = 1`), de modo que `stack.pop()` também avalia $x_i = 1$ primeiro **mantendo os mesmos `node_id`s e a mesma posição esquerda/direita na árvore visual**.
- **Estabilidade na regra `most_fractional`:** a distância até $0.5$ é arredondada em 12 casas decimais — `min(frac_vars, key=lambda i: (round(abs(x[i] - 0.5), 12), i))` — evitando que ruídos numéricos de $10^{-16}$ do Simplex alterem o desempate pelo menor índice `i`.

### 3.4 Eficiência de Memória e Renderização
- **`store_tree=False`:** quando desativado para benchmarks grandes, `self.nodes` fica vazio (`{}`) e as estruturas `pq`/`stack` carregam referências diretas aos nós abertos. Assim que um nó é avaliado, ele é coletado pelo *garbage collector*, reduzindo o consumo de memória de $O(|\text{árvore}| \cdot N)$ para $O(|\text{fronteira}| \cdot N)$.
- **`TreeVisualizer` em $O(V)$:** o mapa de filhos `parent_id -> list[Node]` é pré-computado em uma única passagem no `__init__` e a renderização Graphviz usa `collections.deque`, evitando buscas quadráticas $O(V^2)$ e truncando com segurança via `max_render_nodes`.
- **CSV consistente para benchmarks:** `SolverMetrics.to_csv(path, append=...)` mantém sempre as mesmas **13 colunas** em qualquer status de saída (serializando `x_best` e `incumbent_history` em JSON compacto), permitindo concatenar dezenas de execuções em um único arquivo CSV sem quebra de cabeçalho.

---

## 4. Estratégia de Validação e Suíte de Testes

O arquivo `test_methods.py` contém **67 execuções de teste** automatizadas via `pytest`, divididas em 6 frentes:

1. **Instância de Referência (`test_demo_instance`):**
   Confirma que o problema do enunciado ($N=5, B=12$) encontra $x = [1, 0, 1, 0, 1]$ e $Z = 28$ diretamente na raiz (`nodes_created == 1`, `nodes_evaluated == 1`, `pruned_integral == 1`, `max_depth == 0`).
2. **Bateria Parametrizada contra Força Bruta (`test_random_matches_brute_force` — 48 testes):**
   Combina **12 sementes fixas** $\times$ **2 estratégias de exploração** (`best_first`, `depth_first`) $\times$ **2 regras de ramificação** (`most_fractional`, `smallest_index`). O gerador aleatório exercita todas as famílias de restrições: orçamento, cardinalidade máxima e mínima (`>=`), dependência (`x_i - x_j <= 0`), exclusão mútua, seleção mínima em grupo (`>=`) e igualdade exata (`==`). Em cada caso, valida se a viabilidade e o valor ótimo $Z^*$ coincidem com `brute_force`, aceitando vetores $x^*$ distintos quando há empate de valor ótimo (`test_ties_multiple_optimal_solutions`).
3. **Casos Extremos e Precisão Numérica:**
   - `test_infeasible`: conflito entre orçamento e cardinalidade mínima $\implies$ `INFEASIBLE`.
   - `test_non_integer_profits`: retornos em ponto flutuante exercitando a poda contínua $UB \le Z^* + \text{tol}$.
   - `test_equality_constraint_compilation`: validação de restrições `==` convertidas para $Ax \le b$.
   - `test_nearly_integral_infeasible_rounding_is_not_falsely_pruned`: prova que $10 x_1 \le 9.999995$ (cuja raiz LP é $x_1 = 0.9999995$, dentro de `tol=1e-6`) **não** sofre poda prematura inválida e encontra o ótimo real $x_1 = 0$.
   - `test_no_constraints_trivial`: modelo irrestrito onde todos os projetos com retorno positivo são escolhidos.
4. **Validação de Entradas e Modularidade Dinâmica:**
   - `test_model_input_validations`: garante exceções imediatas para modelo vazio, índices negativos (`-1`) ou fora de faixa, operadores inválidos, autodependência (`i == j`), grupos duplicados e nomes repetidos.
   - `test_constraint_removal_toggle_and_solver_reuse`: verifica `remove_constraint`, `toggle_constraint` e a recompilação automática ao chamar `solver.solve()` repetidas vezes na mesma instância.
5. **Limites de Execução e Tratamento de Erros do `linprog`:**
   - `test_max_nodes_without_incumbent_is_not_optimal_nor_infeasible`: interrompe na raiz fracionária (`max_nodes=1`) e exige estritamente `status == "LIMIT_REACHED"` e `x_best is None`.
   - `test_max_nodes_returns_suboptimal_incumbent_without_claiming_optimal`: interrompe após achar um incumbente subótimo ($Z = 13 < Z^* = 14$) e exige estritamente `status == "LIMIT_REACHED"` retornando `x_best = [1, 0, 0]`.
   - `test_linprog_limit_and_error_statuses`: usa `monkeypatch` para simular `status=1` do HiGHS (`LIMIT_REACHED`), `status=4` (`SOLVER_ERROR`), exceções internas (`SOLVER_ERROR`) e verifica o envio de `options={"time_limit": ...}`.
6. **Memória, Serialização e Visualização:**
   - `test_store_tree_false_disables_storage_and_preserves_optimum`: comprova `solver.nodes == {}` com `store_tree=False` nas duas estratégias.
   - `test_children_order_x1_first_in_both_strategies`: verifica que o filho $x = 1$ recebe sempre `node_id = 1` tanto em `best_first` quanto em `depth_first`.
   - `test_metrics_serialization_consistent_csv_schema`: valida exportação JSON e CSV (modo escrita e `append=True` misturando `OPTIMAL` e `INFEASIBLE` sem perda nem mudança de colunas).
   - `test_tree_visualizer_truncation_and_optimal_badge_guard` e `test_export_graphviz_truncation_and_formats`: verificam truncamento textual/gráfico (`max_nodes` / `max_render_nodes`), formatos `png`/`pdf`/`svg` e bloqueio do selo `*ÓTIMO*` quando `status != "OPTIMAL"`.

---

## 5. Manual de Instalação e Execução

### 5.1 Pré-requisitos
1. **Python 3.10 ou superior.**
2. **Programa Graphviz instalado no sistema operacional** (fornece o executável `dot`, necessário além da biblioteca Python `graphviz` para renderizar figuras PNG, PDF e SVG):
   - **Ubuntu / Debian:**
     ```bash
     sudo apt update && sudo apt install -y graphviz
     ```
   - **Arch / Manjaro:**
     ```bash
     sudo pacman -S graphviz
     ```
   - **Fedora:**
     ```bash
     sudo dnf install graphviz
     ```
   - **macOS (Homebrew):**
     ```bash
     brew install graphviz
     ```
   - **Windows (winget):**
     ```powershell
     winget install Graphviz.Graphviz
     ```
   Verifique a instalação com `dot -V`.

### 5.2 Configuração do Ambiente Virtual e Pacotes Python

No diretório do projeto:

```bash
# 1. Criar e ativar um ambiente virtual (recomendado)
python3 -m venv .venv
source .venv/bin/activate   # No Windows: .venv\Scripts\activate

# 2. Instalar as dependências Python
pip install numpy scipy graphviz pytest
```

### 5.3 Executando a Demonstração (`main.py`)

```bash
python main.py
```

O script executa três demonstrações sequenciais no terminal e gera os diagramas correspondentes:
- **DEMO 1 (`tree_demo_full.{png,pdf,svg}`):** resolve o problema completo do enunciado ($B = 12$, 5 restrições), obtendo $x = [1, 0, 1, 0, 1]$ e $Z = 28$ já na raiz (1 nó) e validando contra `brute_force`.
- **DEMO 2 (`tree_demo_nobudget.{png,pdf,svg}`):** remove dinamicamente a restrição `"budget"` e reexecuta o solver, elevando o ótimo para $x = [1, 1, 1, 0, 0]$ e $Z = 34$.
- **DEMO 3 (`tree_demo_branching.{png,pdf,svg}`):** adiciona um orçamento mais restrito ($B = 10$), gerando raiz fracionária ($UB = 23.5$) e uma árvore com ramificações e podas por integralidade e por limitante até provar $x = [1, 0, 1, 0, 0]$ e $Z = 23$.

> Para uso em **LaTeX**, inclua diretamente o arquivo vetorial `tree_demo_branching.pdf` com `\includegraphics[width=\linewidth]{tree_demo_branching.pdf}`.

### 5.4 Executando a Suíte de Testes (`pytest`)

```bash
# Rodar todos os 67 testes com saída detalhada
pytest -v

# Rodar apenas um teste específico (ex.: limites de nós)
pytest -v -k "max_nodes"
```

---

## 6. Guia Rápido de Uso da API

```python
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
])

# 2. Adicionar restrições dinamicamente
model.add_budget_constraint("orcamento", budget=10)
model.add_dependency("p3_depende_p1", i=2, j=0)          # x_3 <= x_1
model.add_mutual_exclusion("exclusao_p1_p2", [0, 1])     # x_1 + x_2 <= 1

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

# 4. Visualizar a árvore no terminal e exportar PDF para LaTeX
viz = TreeVisualizer(solver.nodes, metrics=metrics)
viz.print_text(max_nodes=50)
viz.export_graphviz("arvore_bnb", fmt="pdf", max_render_nodes=50)

# 5. Manipular restrições dinamicamente e resolver novamente
model.toggle_constraint("exclusao_p1_p2")  # desativa temporariamente
metrics_novo = solver.solve()
```
