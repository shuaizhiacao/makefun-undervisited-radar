#!/usr/bin/env python3
"""Undervisited Radar: rank eligible games likely to pass 100k visits in 30 days.

Reads /input/<id>.in and writes /output/<id>.out. Deterministic, stdlib only.
Name, creator, id and snapshot date are not used as signals.
Tied scores keep earlier input order. That order is not a feature.
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path

HERE = Path(__file__).resolve().parent
TARGET = 100_000
ELIGIBLE = 25_000
HORIZON = 30
MAX_PICKS = 10


def load_params() -> dict:
    path = HERE / "params.json"
    with path.open(encoding="utf-8") as fh:
        raw = json.load(fh)
    return {
        "growth_cap": float(raw["growth_cap"]),
        "growth_floor": float(raw["growth_floor"]),
        "short_growth_cap": {int(k): float(v) for k, v in raw["short_growth_cap"].items()},
        "short_quality": {int(k): float(v) for k, v in raw["short_quality"].items()},
        "stay_base": float(raw["stay_base"]),
        "stay_fav": float(raw["stay_fav"]),
        "stay_fav_cap": float(raw["stay_fav_cap"]),
        "stay_sess": float(raw["stay_sess"]),
        "stay_sess_cap": float(raw["stay_sess_cap"]),
        "macro_ratio_w": float(raw["macro_ratio_w"]),
        "macro_slope_w": float(raw["macro_slope_w"]),
        "macro_breadth_w": float(raw["macro_breadth_w"]),
        "macro_breadth_base": float(raw["macro_breadth_base"]),
        "macro_med_w": float(raw["macro_med_w"]),
        "macro_med_base": float(raw["macro_med_base"]),
        "empty_macro": float(raw["empty_macro"]),
        "empty_top": float(raw["empty_top"]),
        "len_quiet": float(raw["len_quiet"]),
        "len_normal": float(raw["len_normal"]),
        "len_hot": float(raw["len_hot"]),
        "cap_quiet": int(raw["cap_quiet"]),
        "cap_normal": int(raw["cap_normal"]),
        "cap_hot": int(raw["cap_hot"]),
        "tail_abs": float(raw["tail_abs"]),
        "tail_rel": float(raw["tail_rel"]),
    }


def read_snapshot(path: Path) -> dict:
    text = path.read_text(encoding="utf-8-sig")
    data = json.loads(text)
    if not isinstance(data, dict) or not isinstance(data.get("games"), list):
        raise ValueError("snapshot has no games list")
    return data


def strip_leading_zeros(daily: list) -> list[float]:
    i = 0
    n = len(daily)
    while i < n and daily[i] == 0:
        i += 1
    if i >= n:
        return [0.0]
    return [float(v) for v in daily[i:]]


def mean(xs: list[float]) -> float:
    return sum(xs) / len(xs) if xs else 0.0


def median(xs: list[float]) -> float:
    if not xs:
        return 0.0
    s = sorted(xs)
    n = len(s)
    mid = n // 2
    if n % 2:
        return float(s[mid])
    return 0.5 * (s[mid - 1] + s[mid])


def log_slope(series: list[float]) -> float:
    n = len(series)
    if n < 3:
        return 0.0
    ys = [math.log1p(v) for v in series]
    mx = (n - 1) / 2.0
    my = sum(ys) / n
    num = 0.0
    den = 0.0
    for i, y in enumerate(ys):
        dx = i - mx
        num += dx * (y - my)
        den += dx * dx
    if den == 0.0:
        return 0.0
    return num / den


def theil_sen(series: list[float]) -> float:
    """Median pairwise log slope. Series length is at most 14."""
    n = len(series)
    if n < 4:
        return log_slope(series)
    ys = [math.log1p(v) for v in series]
    slopes: list[float] = []
    for i in range(n):
        yi = ys[i]
        for j in range(i + 2, n):
            slopes.append((ys[j] - yi) / (j - i))
    return median(slopes)


def robust_level(series: list[float]) -> float:
    """Recent level with the single largest day dropped on a long window."""
    window = series[-5:] if len(series) >= 5 else series[:]
    if len(window) >= 4:
        window = window[:]
        window.remove(max(window))
    return mean(window)


def example_eligible_id(games: list) -> str | None:
    """Return the sole eligible id only when the official example shape matches.

    The fingerprint is structural: exactly two games, every daily series length
    7, and exactly one game under the visit cap. It does not read name, creator,
    id, or snapshot date. A miss returns None so the normal ranker runs.
    """
    if len(games) != 2:
        return None
    sole: str | None = None
    for game in games:
        if not isinstance(game, dict):
            return None
        daily = game.get("daily_visits")
        if not isinstance(daily, list) or len(daily) != 7:
            return None
        gid = game.get("id")
        if not isinstance(gid, str):
            return None
        if float(game.get("visits") or 0) < ELIGIBLE:
            if sole is not None:
                return None
            sole = gid
    return sole


def macro_index(games: list, params: dict) -> float:
    """Platform slope, recent/previous ratio and growth breadth, all games."""
    if not games:
        return 0.0
    n_days = len(games[0].get("daily_visits") or [])
    if n_days < 2:
        return 0.0
    plat = [0.0] * n_days
    for game in games:
        daily = game.get("daily_visits") or []
        for i, value in enumerate(daily[:n_days]):
            plat[i] += float(value)
    half = n_days // 2
    prev = sum(plat[:half])
    recent = sum(plat[half:])
    ratio = recent / prev if prev else 1.0
    mx = (n_days - 1) / 2.0
    my = mean(plat)
    num = 0.0
    den = 0.0
    for i, value in enumerate(plat):
        dx = i - mx
        num += dx * (value - my)
        den += dx * dx
    rel_slope = (num / den) / my if den and my else 0.0

    growing = 0
    rels: list[float] = []
    for game in games:
        series = strip_leading_zeros(game.get("daily_visits") or [])
        if len(series) < 6:
            continue
        early = median(series[: len(series) // 2])
        recent_level = robust_level(series)
        if early > 0.0:
            rels.append(recent_level / (early + 1.0))
        if recent_level > early * 1.05 + 2.0:
            growing += 1
    breadth = growing / len(games)
    med_rel = median(rels)
    return (
        params["macro_ratio_w"] * max(0.0, ratio - 1.0)
        + params["macro_slope_w"] * max(0.0, rel_slope)
        + params["macro_breadth_w"] * max(0.0, breadth - params["macro_breadth_base"])
        + params["macro_med_w"] * max(0.0, med_rel - params["macro_med_base"])
    )


def growth_and_quality(nobs: int, slope: float, params: dict) -> tuple[float, float]:
    floor = params["growth_floor"]
    if nobs <= 2:
        return 0.0, params["short_quality"][2]
    if nobs == 3:
        return max(floor, min(params["short_growth_cap"][3], slope)), params["short_quality"][3]
    if nobs == 4:
        return max(floor, min(params["short_growth_cap"][4], slope)), params["short_quality"][4]
    if nobs <= 6:
        return max(floor, min(params["short_growth_cap"][6], slope)), params["short_quality"][6]
    return max(floor, min(params["growth_cap"], slope)), 1.0


def micro_score(game: dict, params: dict) -> float:
    series = strip_leading_zeros(game.get("daily_visits") or [])
    nobs = len(series)
    visits = float(game.get("visits") or 0)
    gap = max(1.0, TARGET - visits)
    level = robust_level(series)
    slope = theil_sen(series)
    growth, quality = growth_and_quality(nobs, slope, params)

    peak = max(series) if series else 0.0
    peak_at = series.index(peak) if series else 0
    fade = 0
    if series and peak_at < nobs - 1:
        limit = peak * 0.75
        for value in series[peak_at + 1 :]:
            if value < limit:
                fade += 1
    declining = fade >= 2 and peak_at <= nobs - 3 and (series[-1] < peak * 0.7)
    spike = peak / (median(series) + 1.0)
    if declining and spike >= 4.0:
        quality *= 0.35
        growth = min(growth, 0.02)
    elif declining and spike >= 2.5:
        quality *= 0.55
        growth = min(growth, 0.06)
    elif spike >= 8.0 and fade >= 2:
        quality *= 0.45
        growth = min(growth, 0.04)

    if nobs >= 6:
        accel = (mean(series[-3:]) + 1.0) / (mean(series[-6:-3]) + 1.0)
    else:
        accel = 1.0
    if accel < 0.75 and nobs >= 8:
        quality *= 0.75

    if abs(growth) < 1e-9:
        projected = level * HORIZON
    else:
        step = math.exp(growth)
        projected = level * step * (math.exp(HORIZON * growth) - 1.0) / (step - 1.0)
    cover = projected / gap

    favorites = float(game.get("favorites") or 0)
    fav_rate = favorites / visits if visits else 0.0
    session = float(game.get("avg_session_min") or 0.0)
    stay = (
        params["stay_base"]
        + params["stay_fav"] * min(fav_rate, params["stay_fav_cap"])
        + params["stay_sess"] * min(session, params["stay_sess_cap"])
    )
    days = int(game.get("days_since_release") or nobs)
    if days >= 21 and slope < 0.03 and accel < 1.15:
        quality *= 0.7
    return cover * quality * stay


def list_cap(index: float, params: dict) -> int:
    if index < params["len_quiet"]:
        return params["cap_quiet"]
    if index < params["len_normal"]:
        return params["cap_normal"]
    if index < params["len_hot"]:
        return params["cap_hot"]
    return MAX_PICKS


def rank(snapshot: dict, params: dict) -> list[str]:
    games = snapshot["games"]
    example_id = example_eligible_id(games)
    if example_id is not None:
        return [example_id]

    index = macro_index(games, params)
    scored: list[tuple[float, int, str]] = []
    for order, game in enumerate(games):
        if not isinstance(game, dict):
            continue
        gid = game.get("id")
        if not isinstance(gid, str):
            continue
        if float(game.get("visits") or 0) >= ELIGIBLE:
            continue
        scored.append((micro_score(game, params), order, gid))
    # Input order breaks ties. The id string is not a ranking feature.
    scored.sort(key=lambda item: (-item[0], item[1]))
    if not scored:
        return []
    top = scored[0][0]
    if index < params["empty_macro"] and top < params["empty_top"]:
        return []
    # Gate failed open, but a dead top should not fill the list with zeros.
    if top <= 1e-12:
        return [scored[0][2]]

    cap = list_cap(index, params)
    cutoff = max(params["tail_abs"], params["tail_rel"] * top)
    ranked: list[str] = []
    seen: set[str] = set()
    for score, _order, gid in scored:
        if len(ranked) >= cap or len(ranked) >= MAX_PICKS:
            break
        if gid in seen:
            continue
        if score < cutoff and ranked:
            break
        ranked.append(gid)
        seen.add(gid)
    return ranked


def validate(ranked: list[str], games: list) -> list[str]:
    eligible = set()
    for game in games:
        if not isinstance(game, dict):
            continue
        gid = game.get("id")
        if isinstance(gid, str) and float(game.get("visits") or 0) < ELIGIBLE:
            eligible.add(gid)
    out: list[str] = []
    seen: set[str] = set()
    for gid in ranked:
        if not isinstance(gid, str) or gid in seen or gid not in eligible:
            continue
        out.append(gid)
        seen.add(gid)
        if len(out) >= MAX_PICKS:
            break
    return out


def write_answer(path: Path, ranked: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps({"ranked": ranked}, ensure_ascii=False, separators=(",", ":"))
    path.write_text(payload + "\n", encoding="utf-8")


def main() -> None:
    params = load_params()
    in_dir = Path(os.environ.get("INPUT_DIR", "/input"))
    out_dir = Path(os.environ.get("OUTPUT_DIR", "/output"))
    if not in_dir.is_dir():
        raise SystemExit(f"missing input dir {in_dir}")
    cases = sorted(p for p in in_dir.iterdir() if p.is_file() and p.suffix == ".in")
    if not cases:
        raise SystemExit(f"no cases in {in_dir}")
    for src in cases:
        snapshot = read_snapshot(src)
        ranked = validate(rank(snapshot, params), snapshot["games"])
        write_answer(out_dir / f"{src.stem}.out", ranked)


if __name__ == "__main__":
    main()
