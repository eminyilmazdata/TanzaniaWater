"""
Ensemble workflow: blend ``test_proba`` for submissions; OOF search and weight refinement.

- ``s03_blend`` — weighted average of test probabilities (``python -m taarifa.ensemble``).
- ``s01_tune_combos`` — full subset search plus optional export of top-N from existing ``s01_combo_search.json``.
- ``s02_refine_oof`` — deterministic grid for three runs, or batch refinement from ``s01_top_combinations.json``.
- ``oof_search`` — shared OOF loading and simplex / Dirichlet helpers.
"""
