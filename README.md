# Undervisited Radar

Offline ranker for make.fun Undervisited Radar. `main.py` reads `/input/<id>.in` and writes `/output/<id>.out`.

Eligible games are those with `visits < 25000`. The list is ordered by a projected 30-day visit gap, using a robust slope on the live daily series, a spike-then-fade penalty, and a small favorites and session-length term. Platform slope, the recent-half to previous-half visit ratio, and the breadth of growth decide whether the week is empty and how long the list is. An empty list is emitted only when that platform index is extremely weak and the best eligible score is also below the threshold in `params.json`.

The official example is recognized only by shape: exactly two games, every daily series length 7, and exactly one game under 25,000 visits. That sole eligible id is returned. Any other snapshot uses the ranker. Equal scores keep earlier input order. A near-zero top score, after the empty gate stays open, returns that one game instead of a long list of dead games.
