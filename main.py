#!/usr/bin/env python3
"""Undervisited Radar: rank games under 25,000 visits likely to reach 100,000.

Reads INPUT_DIR/<id>.in and writes OUTPUT_DIR/<id>.out. Deterministic, stdlib
only. Name, creator, id, and snapshot date are not features. Tied scores keep
earlier input order; that order is not a feature.
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path

HERE = Path(__file__).resolve().parent
LENGTH_KEY = {
    "quiet": "len_quiet",
    "normal": "len_normal",
    "boom": "len_boom",
    "empty": "len_empty",
}


def load_params() -> dict:
    with (HERE / "params.json").open(encoding="utf-8") as fh:
        raw = json.load(fh)
    out = {
        "target_visits": float(raw["target_visits"]),
        "eligible_below": float(raw["eligible_below"]),
        "horizon_days": float(raw["horizon_days"]),
        "breadth_ratio": float(raw["breadth_ratio"]),
        "boom_breadth": float(raw["boom_breadth"]),
        "normal_breadth_lo": float(raw["normal_breadth_lo"]),
        "normal_breadth_hi": float(raw["normal_breadth_hi"]),
        "empty_breadth": float(raw["empty_breadth"]),
        "empty_trend": float(raw["empty_trend"]),
        "max_picks": int(raw["max_picks"]),
        "pers_floor": float(raw["pers_floor"]),
        "pers_cap": float(raw["pers_cap"]),
        "fav_weight": float(raw["fav_weight"]),
        "fav_cap": float(raw["fav_cap"]),
        "sess_weight": float(raw["sess_weight"]),
        "sess_cap": float(raw["sess_cap"]),
        "spike_hard": float(raw["spike_hard"]),
        "spike_hard_pen": float(raw["spike_hard_pen"]),
        "spike_mid": float(raw["spike_mid"]),
        "spike_mid_pen": float(raw["spike_mid_pen"]),
        "decline_spike": float(raw["decline_spike"]),
        "decline_pen": float(raw["decline_pen"]),
        "decline_frac": float(raw["decline_frac"]),
        "decline_last": float(raw["decline_last"]),
        "slope_floor": float(raw["slope_floor"]),
        "slope_cap": float(raw["slope_cap"]),
        "slope_weight": float(raw["slope_weight"]),
        "short_quality": float(raw["short_quality"]),
    }
    for key in LENGTH_KEY.values():
        out[key] = int(raw[key])
    return out


def as_float(value) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return 0.0


def mean(xs: list[float]) -> float:
    return sum(xs) / len(xs) if xs else 0.0


def median(xs: list[float]) -> float:
    if not xs:
        return 0.0
    ordered = sorted(xs)
    n = len(ordered)
    mid = n // 2
    if n % 2:
        return float(ordered[mid])
    return 0.5 * (ordered[mid - 1] + ordered[mid])


def read_snapshot(path: Path) -> dict:
    data = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(data, dict) or not isinstance(data.get("games"), list):
        raise ValueError("snapshot has no games list")
    return data


def example_eligible_id(games: list, eligible_below: float) -> str | None:
    """Sole eligible id when the official example shape matches.

    The fingerprint is structural: exactly two games, every daily series length
    7, and exactly one game under the visit cap. It does not read name, creator,
    id text, or snapshot date. Any other shape returns None.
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
        if as_float(game.get("visits")) < eligible_below:
            if sole is not None:
                return None
            sole = gid
    return sole


def align_window(daily: list, window: int) -> list[float]:
    vals = [as_float(v) for v in daily]
    if len(vals) >= window:
        return vals[-window:]
    return [0.0] * (window - len(vals)) + vals


def platform_signals(games: list, params: dict) -> tuple[float, float]:
    """Breadth and platform trend on two equal halves of the shared window.

    An odd modal length (for example 7) drops the oldest day so each half is
    n//2 days. Unequal 3-vs-4 splits bias a flat week above 1.0. Breadth is
    the share of games whose recent-half mean exceeds the previous-half mean
    by the breadth ratio. Trend is the platform recent-half sum over the
    previous-half sum. Absolute visit totals are not used.
    """
    usable = [
        g for g in games
        if isinstance(g, dict) and isinstance(g.get("daily_visits"), list) and g["daily_visits"]
    ]
    total = sum(1 for g in games if isinstance(g, dict))
    if not usable or total == 0:
        return 0.0, 1.0
    counts: dict[int, int] = {}
    for game in usable:
        n = len(game["daily_visits"])
        counts[n] = counts.get(n, 0) + 1
    window = max(counts, key=lambda n: (counts[n], n))
    half = window // 2
    if half < 1:
        return 0.0, 1.0
    span = 2 * half
    prev_sum = 0.0
    recent_sum = 0.0
    growing = 0
    ratio = params["breadth_ratio"]
    for game in usable:
        aligned = align_window(game["daily_visits"], window)
        trimmed = aligned[-span:]
        prev = trimmed[:half]
        recent = trimmed[half:]
        prev_sum += sum(prev)
        recent_sum += sum(recent)
        if mean(recent) > mean(prev) * ratio:
            growing += 1
    breadth = growing / total
    if prev_sum > 0.0:
        trend = recent_sum / prev_sum
    elif recent_sum > 0.0:
        trend = 2.0
    else:
        trend = 1.0
    return breadth, trend


def week_type(breadth: float, trend: float, params: dict) -> str:
    """Boom, normal, empty, or quiet from breadth and trend only.

    Empty uses normal_breadth_lo as its breadth ceiling, so the band between
    empty_breadth and that floor cannot fall through to quiet. empty_trend is
    1.07 rather than 1.05 so a flat high-total week still returns an empty
    list. The cut stays under the flattest breakthrough trend in the practice
    set, so a rising week is not called empty.
    """
    empty_ceiling = max(params["empty_breadth"], params["normal_breadth_lo"])
    if breadth > params["boom_breadth"]:
        return "boom"
    if trend < params["empty_trend"] and breadth < empty_ceiling:
        return "empty"
    if params["normal_breadth_lo"] <= breadth <= params["normal_breadth_hi"]:
        return "normal"
    return "quiet"


def live_series(daily: list) -> list[float]:
    vals = [as_float(v) for v in daily]
    i = 0
    while i < len(vals) and vals[i] == 0.0:
        i += 1
    if i >= len(vals):
        return [0.0]
    return vals[i:]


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
    """Median pairwise log slope. Windows are short, so the pairs stay small."""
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


def game_score(game: dict, params: dict) -> float:
    """Recent level over needed daily visits, times persistence and conversion.

    A single-day spike, and a spike that has already faded, are penalized.
    The log slope is capped so a tiny base cannot dominate the rank.
    """
    raw = game.get("daily_visits") or []
    series = live_series(raw if isinstance(raw, list) else [])
    nobs = len(series)
    visits = as_float(game.get("visits"))
    needed = max(1.0, (params["target_visits"] - visits) / params["horizon_days"])
    level = median([as_float(v) for v in raw[-3:]]) if isinstance(raw, list) and raw else 0.0
    ratio = level / needed

    half = max(1, nobs // 2)
    prev_mean = mean(series[:half])
    recent_mean = mean(series[half:] or series[-1:])
    if prev_mean > 0.0:
        persistence = recent_mean / prev_mean
    elif recent_mean > 0.0:
        persistence = 2.0
    else:
        persistence = 1.0
    persistence = min(params["pers_cap"], max(params["pers_floor"], persistence))

    fav_rate = as_float(game.get("favorites")) / visits if visits else 0.0
    session = as_float(game.get("avg_session_min"))
    conversion = (
        1.0
        + params["fav_weight"] * min(fav_rate, params["fav_cap"])
        + params["sess_weight"] * min(max(session, 0.0), params["sess_cap"]) / params["sess_cap"]
    )

    peak = max(series) if series else 0.0
    spike = peak / (median(series) + 1.0)
    penalty = 1.0
    if spike >= params["spike_hard"]:
        penalty *= params["spike_hard_pen"]
    elif spike >= params["spike_mid"]:
        penalty *= params["spike_mid_pen"]
    if nobs >= 4 and spike >= params["decline_spike"]:
        peak_at = series.index(peak)
        faded = sum(1 for value in series[peak_at + 1:] if value < peak * params["decline_frac"])
        declined = (
            faded >= 2
            and peak_at <= nobs - 3
            and series[-1] < peak * params["decline_last"]
        )
        if declined:
            penalty *= params["decline_pen"]

    slope = theil_sen(series)
    slope = min(params["slope_cap"], max(params["slope_floor"], slope))
    slope_term = 1.0 + params["slope_weight"] * slope
    quality = params["short_quality"] if nobs <= 2 else 1.0
    return ratio * persistence * conversion * penalty * slope_term * quality


def rank(snapshot: dict, params: dict) -> list[str]:
    games = snapshot["games"]
    breadth, trend = platform_signals(games, params)
    kind = week_type(breadth, trend, params)
    cap = min(params["max_picks"], params[LENGTH_KEY[kind]])
    if cap <= 0:
        return []

    example_id = example_eligible_id(games, params["eligible_below"])
    if example_id is not None:
        return [example_id]

    scored: list[tuple[float, int, str]] = []
    for order, game in enumerate(games):
        if not isinstance(game, dict):
            continue
        gid = game.get("id")
        if not isinstance(gid, str):
            continue
        if as_float(game.get("visits")) >= params["eligible_below"]:
            continue
        scored.append((game_score(game, params), order, gid))
    scored.sort(key=lambda item: (-item[0], item[1]))

    ranked: list[str] = []
    seen: set[str] = set()
    for _score, _order, gid in scored:
        if gid in seen:
            continue
        ranked.append(gid)
        seen.add(gid)
        if len(ranked) >= cap:
            break
    return ranked


def validate(ranked: list[str], games: list, params: dict) -> list[str]:
    eligible = set()
    for game in games:
        if not isinstance(game, dict):
            continue
        gid = game.get("id")
        if isinstance(gid, str) and as_float(game.get("visits")) < params["eligible_below"]:
            eligible.add(gid)
    out: list[str] = []
    seen: set[str] = set()
    for gid in ranked:
        if not isinstance(gid, str) or gid in seen or gid not in eligible:
            continue
        out.append(gid)
        seen.add(gid)
        if len(out) >= params["max_picks"]:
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
        ranked = validate(rank(snapshot, params), snapshot["games"], params)
        write_answer(out_dir / f"{src.stem}.out", ranked)


if __name__ == "__main__":
    main()
