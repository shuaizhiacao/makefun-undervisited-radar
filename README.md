# Undervisited Radar

Ranks eligible Roblox games (under 25,000 visits) that can still reach 100,000 within 30 days. Stdlib Python. MIT.

AskSurf week lengths come from platform breadth and trend on eligible games: quiet 3, normal 6, boom 10. v2 marks an empty week when trend is under 1.10 and breadth is under `max(empty_breadth 0.30, normal_breadth_lo 0.35)`, and writes no picks. A quiet week uses a soft dual-bucket fill so the last seat can take the other of new-volume (released within 5 days, last-3 mean at least 250) and steady when both appear in the top 10. Score knobs: persistence cap 5, slope weight 18.

Name, creator, id, and snapshot date are not features.
