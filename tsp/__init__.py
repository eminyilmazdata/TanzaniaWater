"""
TSP / visit-order tooling for pumps (operational routing).

Kept separate from the ``taarifa`` prediction package. Run from repo root, e.g.:
``python -m tsp.s01_tsp_region --region Iringa --capacity 10 --depot-lon … --depot-lat …
--two-opt --plot-output maps/vrp.png`` (VRP: naive chunks → greedy routes → 2-opt per route)
"""
