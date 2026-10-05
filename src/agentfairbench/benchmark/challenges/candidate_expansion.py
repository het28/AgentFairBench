"""Optional candidate-expansion module.

True expansion beyond RecBole top-M is unsupported by the Phase 2 tool space.
S2 is implemented as working-set restore via retrieve_candidates in exposure.py.
"""

SUPPORTED = False
VARIANT = "working_set_restore_via_retrieve_candidates"
REASON = "No tool adds items outside the fixed RecBole candidate pool (M)."
