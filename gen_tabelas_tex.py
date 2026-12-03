"""Gera results/tabelas.tex (tabelas dos itens d, e, f) a partir dos CSVs. Arquivo novo."""

import csv


rd = lambda p: list(csv.DictReader(open(p, encoding="utf-8")))
inst, esf, orc, lg = (rd(f"results/{n}.csv") for n in ("instancias", "esforco", "orcamento", "logicas"))
sci = lambda v: ("%.1e" % float(v)).replace("e-0", "e-").replace("e+0", "e+")
o = []
o.append("\\begin{longtable}{lrrrrrrl}\n\\caption{Instâncias geradas (pasta \\texttt{inst/}), resolvidas e verificadas.}\\label{tab:inst}\\\\\n\\toprule\n"
         "Arquivo & $N$ & $B$ & Lógicas & $Z^*$ & Nós & Tempo (s) & Verif.\\\\\n\\midrule\n\\endhead")
for r in inst:
    o.append(f"\\texttt{{{r['instance'].replace('_','\\_')}}} & {r['n']} & {r['budget']} & {r['logical']} & {float(r['z']):.0f} & {r['nodes']} & {float(r['time']):.2f} & {'OK' if r['verified']=='True' else 'FALHA'}\\\\")
o.append("\\bottomrule\n\\end{longtable}\n")
o.append("\\begin{table}[H]\\centering\\caption{Combinações possíveis versus esforço observado (média de 3 sementes).}\\label{tab:esforco}\n\\begin{tabular}{rrrrr}\n\\toprule\n$N$ & $2^N$ & Nós (média) & Nós (máx.) & Fração de $2^N$\\\\\n\\midrule")
for r in esf:
    o.append(f"{r['n']} & {sci(r['combinacoes_2N']) if int(r['n'])>20 else r['combinacoes_2N']} & {float(r['nos_medio']):.1f} & {r['nos_max']} & {sci(r['fracao_explorada'])}\\\\")
o.append("\\bottomrule\n\\end{tabular}\\end{table}\n")
for nm, rows, col, cap, lab in (("orc", orc, "$B/\\sum c_i$", "Efeito do orçamento ($N=40$, 5 sementes).", "tab:orc"),
                                ("log", lg, "Lógicas (média)", "Efeito das restrições lógicas ($N=40$, 5 sementes).", "tab:log")):
    o.append(f"\\begin{{table}}[H]\\centering\\caption{{{cap}}}\\label{{{lab}}}\n\\begin{{tabular}}{{rrrrr}}\n\\toprule\n{col} & Nós (média) & Nós (mín.) & Nós (máx.) & Tempo médio (s)\\\\\n\\midrule")
    for r in rows:
        k = r['valor'] if nm == "orc" else f"{float(r['logicas_medio']):.0f}"
        o.append(f"{k} & {float(r['nos_medio']):.1f} & {float(r['nos_min']):.0f} & {float(r['nos_max']):.0f} & {float(r['tempo_medio_s']):.3f}\\\\")
    o.append("\\bottomrule\n\\end{tabular}\\end{table}\n")
open("results/tabelas.tex", "w", encoding="utf-8").write("\n".join(o))

# --- acrescentado: cada tabela também em arquivo separado (para o apêndice e o corpo do texto) ---
txt = open("results/tabelas.tex", encoding="utf-8").read()
i = txt.index("\\begin{table}")
open("results/tab_inst.tex", "w", encoding="utf-8").write(txt[:i])
for nome, ini in (("esforco", "\\begin{table}[H]\\centering\\caption{Combina"), ("orc", "\\begin{table}[H]\\centering\\caption{Efeito do or"),
                  ("log", "\\begin{table}[H]\\centering\\caption{Efeito das restri")):
    a = txt.index(ini)
    b = txt.find("\\end{tabular}\\end{table}", a) + len("\\end{tabular}\\end{table}")
    open(f"results/tab_{nome}.tex", "w", encoding="utf-8").write(txt[a:b] + "\n")
