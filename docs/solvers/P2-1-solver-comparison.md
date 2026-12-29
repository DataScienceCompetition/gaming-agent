# P2-1 — Solver Comparison and Canonical Source Selection

**Status:** Proposed, awaiting teammate review

**Related task:** [P2-1](https://trello.com/c/wUxPrOPV/19-p2-1-diff-the-3-solver-copies-first)

**Downstream task:** P2-2 — Port the four solvers

## 1. Objective

Compare the scripted solver implementations across the three
reference notebooks and establish a canonical source for each
module before implementation begins.

The scope is restricted to source comparison, behavioural analysis
and documentation. No solver code has been ported or modified.

## 2. Reference notebooks

| Identifier | Notebook |
|---|---|
| Grid | gga-grid-navigation-candidate.ipynb |
| V40 | gga-v40-adaptive-coach.ipynb |
| Qwen4 | gga-qwen4-hybrid-deliberator.ipynb |

All three notebooks originate from gga_setup.zip.

## 3. Methodology

The investigation was performed through six stages.

1. Parse Jupyter notebooks as JSON without executing cells.
2. Identify solver-specific %%writefile directives.
3. Extract Python source while preserving original formatting.
4. Calculate SHA-256 fingerprints and compare raw bytes.
5. Compare Abstract Syntax Trees (AST) without location attributes.
6. Generate unified diffs and investigate state management.

## 4. Module inventory

Cell indices are zero-based and include Markdown cells.

| Module | Grid | V40 | Qwen4 |
|---|---:|---:|---:|
| __init__.py | 23 | 20 | 19 |
| dispatch.py | 22 | 19 | 20 |
| asteroid_capitalist.py | 24 | 21 | 21 |
| blarglike.py | 25 | 22 | 22 |
| cavebots.py | 26 | 23 | 23 |
| generic.py | 27 | 24 | Missing |
| off_line.py | 28 | 25 | 24 |

The inventory contains 20 module copies across seven unique
filenames. Three pairwise comparisons per filename produced
21 comparison reports, including two missing-file reports.

## 5. Comparison results

| Module | Distinct byte contents | Distinct ASTs |
|---|---:|---:|
| __init__.py | 1 | 1 |
| asteroid_capitalist.py | 2 | 1 |
| blarglike.py | 2 | 1 |
| cavebots.py | 2 | 1 |
| dispatch.py | 3 | 2 |
| generic.py | 1 | 1 |
| off_line.py | 2 | 1 |

Counts exclude absent files.

### 5.1 Game-specific solvers

All four specialized game solvers have identical parsed Python
structures across the three reference notebooks.

Grid and Qwen4 contain byte-identical implementations.
V40 differs in comments and formatting while preserving
the same parsed structure.

No differences in executable constants, thresholds, function
names or control flow were detected in these four modules.

### 5.2 Dispatcher

Grid contains 64 lines in dispatch.py, whereas V40 and Qwen4
contain 62 lines each.

V40 and Qwen4 share identical parsed dispatcher structures.
Their textual differences concern comments and whitespace.

Grid additionally contains the following conditional reset
at lines 57-58 of the extracted dispatcher.

    if hasattr(self.solver, 'reset_game'):
        self.solver.reset_game()

This conditional executes immediately after solver selection
when the dispatcher detects a new game or a qualifying restart.

### 5.3 State management

None of the four specialized solvers or the generic solver
directly defines reset_game.

The Grid notebook supplies a persistent StartStepAgent fallback.
Its reset_game implementation resets elapsed-time tracking and
invokes _new_game(None).

The additional dispatcher hook allows a compatible fallback
agent to clear accumulated state when selected for a new game.

This can reduce the risk of state leakage between episodes.

A restart indication alone does not trigger this branch when
the active solver is already the fallback.

The reset invocation occurs outside the subsequent solver.step
exception handler. An exception raised during reset could
therefore propagate.

This behaviour should be considered during integration testing.

### 5.4 Generic fallback

Grid and V40 contain byte-identical generic.py implementations.

Qwen4 does not generate generic.py and supplies RealHybridAgent
as its custom fallback.

The dispatcher still references solvers.generic when a custom
fallback is unavailable.

Retaining generic.py preserves the standalone fallback path.

## 6. Canonical source decision

The recommended canonical notebook is
gga-grid-navigation-candidate.ipynb.

| Module | Source cell | Rationale |
|---|---:|---|
| __init__.py | 23 | Identical across all references. |
| dispatch.py | 22 | Preserves conditional state reset and explanatory comments. |
| asteroid_capitalist.py | 24 | Identical AST and retained documentation. |
| blarglike.py | 25 | Identical AST and retained documentation. |
| cavebots.py | 26 | Identical AST and retained documentation. |
| generic.py | 27 | Matches V40 and preserves default fallback functionality. |
| off_line.py | 28 | Identical AST and retained documentation. |

Using a single complete reference notebook provides consistent
source provenance and simplifies future comparison against
the original implementation.

## 7. Recommendations for P2-2

- Maintain the solvers package at the repository root.
- Extract the selected module bodies verbatim.
- Record the originating notebook and cell index in each module.
- Preserve existing constants, thresholds and function names.
- Verify compatibility with the shared protocol.
- Validate fallback behaviour during episode transitions.
- Track refactoring and behavioural improvements separately.

## 8. Validation and limitations

The investigation covers all 20 extracted solver module copies
and their pairwise source comparisons.

AST equivalence establishes structural similarity under the
selected parsing method. Runtime behaviour may still depend on
external dependencies, execution context and surrounding code.

The canonical recommendation prioritizes faithful reproduction,
source completeness and maintainability.

No competitive score improvement is claimed.

Runtime validation of the port belongs to subsequent implementation
and testing tasks.

## 9. Review checklist

- [x] Compare all three reference notebooks.
- [x] Identify missing solver modules.
- [x] Compare byte-level contents.
- [x] Compare parsed Python structures.
- [x] Investigate dispatcher state management.
- [x] Recommend canonical sources with justification.
- [ ] Obtain independent teammate review.