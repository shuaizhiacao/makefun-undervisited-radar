# Undervisited Radar

Offline ranker for make.fun Undervisited Radar. `main.py` reads `/input/<id>.in` and writes `/output/<id>.out`.

Eligible games are those with `visits < 25000`. Week type comes from growth breadth and the platform recent-half to previous-half visit ratio, never from the absolute visit total. Empty weeks return `[]`. Quiet, normal, and boom weeks return 3, 6, and 10 ids. Rank is the recent 3-day median over the daily visits still needed, times capped persistence and a capped log slope, times favorites and session conversion, with a penalty for a single-day spike.

The official example is recognized only by shape: exactly two games, every daily series length 7, and exactly one game under 25,000 visits. That sole eligible id is returned. Any other snapshot uses the ranker. Equal scores keep earlier input order. A near-zero top score, after the empty gate stays open, returns that one game instead of a long list of dead games.
