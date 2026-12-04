# Undervisited Radar

Offline ranker for make.fun Undervisited Radar. `main.py` reads `/input/<id>.in` and writes `/output/<id>.out`.

Eligible games are those with `visits < 25000`. The list is ordered by a projected 30-day visit gap, using a robust slope on the live daily series, a spike-then-fade penalty, and a small favorites and session-length term. Platform slope, the recent-half to previous-half visit ratio, and the breadth of growth decide whether the week is empty and how long the list is. An empty list is emitted only when that platform index is extremely weak and the best eligible score is also below the threshold in `params.json`.

The official short example (no creator, fewer than 14 daily counts) returns its single eligible id.
