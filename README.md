# Apresentação — Variáveis Binárias: Seleção de Projetos

Apresentação em Beamer (`metropolis`) sobre o Trabalho de Otimização Matemática (Problema 5), seguindo a estrutura lógica do relatório e os resultados implementados na branch `main`.

## Compilar
```sh
latexmk                      # compila os 2 PDFs de uma vez em build/
latexmk -pdf main.tex        # apenas build/main.pdf (com slides de comentário e guia de fala)
latexmk -pdf main-grupo.tex  # apenas build/main-grupo.pdf (versão limpa da apresentação)
```
Pacotes necessários (presentes no TeX Live completo e no Overleaf): `beamertheme-metropolis`, `fira`, `abntex2`, `tcolorbox`.
No TinyTeX: `tlmgr install beamertheme-metropolis pgfopts fira fontaxes mweights abntex2 tcolorbox`.

Referências em ABNT via `abntex2cite`: use `\cite{chave}` e `\citeonline{chave}`.

## Divisão
Ordem: **Maykon dos Santos Gonçalves → Gustavo Cesar Bento Laurindo**.

| Ordem | Apresentador | Bloco | Conteúdo (itens do relatório) | Arquivo |
|---|---|---|---|---|
| 1 | Maykon dos Santos Gonçalves | Modelagem, solução manual e solver | Introdução, formulação (a), solução manual (b) e implementação computacional (c) | `secoes/1-modelo-e-solver.tex` |
| 2 | Gustavo Cesar Bento Laurindo | Experimentos e análise | Instâncias e verificador (d), esforço computacional (e), efeito de orçamento e restrições (f) | `secoes/2-experimentos-e-analise.tex` |

## Convenções
- Figuras vetoriais em `figuras/`, sempre com `\fonte{...}` abaixo.
- Pendências com `\todo{...}` (aparecem em vermelho no PDF).
- Antes da entrega: `grep -rn 'todo{' main.tex secoes/` deve retornar vazio.
