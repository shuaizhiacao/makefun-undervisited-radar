#!/usr/bin/env python3
"""Rank under-visited games that can still reach 100,000 visits.

Reads INPUT_DIR/*.in and writes OUTPUT_DIR/<id>.out. Stdlib only. Deterministic.
Name, creator, id, and snapshot date are never features. Equal input scores keep
file order, which is a tie break, not a signal.

Week length follows platform breadth and trend on eligible games only. A quiet
week with both new-volume and steady games in the top candidates fills its last
seat from the other bucket when a pure top-N would stay mono-bucket.
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path

HERE = Path(__file__).resolve().parent

NEW_VOLUME_MAX_DAYS = 5.0
NEW_VOLUME_MIN_MEAN3 = 250.0
SOFT_TOP = 10

LENGTH_BY_KIND = {
    "quiet": "len_quiet",
    "normal": "len_normal",
    "boom": "len_boom",
    "empty": "len_empty",
}


def load_params() -> dict:
    raw = json.loads((HERE / "params.json").read_text(encoding="utf-8"))
    eligibility = raw["eligibility"]
    week = raw["week"]
    lengths = raw["lengths"]
    score = raw["score"]
    return {
        "target_visits": float(eligibility["target_visits"]),
        "eligible_below": float(eligibility["eligible_below"]),
        "horizon_days": float(eligibility["horizon_days"]),
        "max_picks": int(eligibility["max_picks"]),
        "breadth_ratio": float(week["breadth_ratio"]),
        "boom_breadth": float(week["boom_breadth"]),
        "normal_breadth_lo": float(week["normal_breadth_lo"]),
        "normal_breadth_hi": float(week["normal_breadth_hi"]),
        "empty_breadth": float(week["empty_breadth"]),
        "empty_trend": float(week["empty_trend"]),
        "len_quiet": int(lengths["quiet"]),
        "len_normal": int(lengths["normal"]),
        "len_boom": int(lengths["boom"]),
        "len_empty": int(lengths["empty"]),
        "pers_floor": float(score["pers_floor"]),
        "pers_cap": float(score["pers_cap"]),
        "fav_weight": float(score["fav_weight"]),
        "fav_cap": float(score["fav_cap"]),
        "sess_weight": float(score["sess_weight"]),
        "sess_cap": float(score["sess_cap"]),
        "spike_hard": float(score["spike_hard"]),
        "spike_hard_pen": float(score["spike_hard_pen"]),
        "spike_mid": float(score["spike_mid"]),
        "spike_mid_pen": float(score["spike_mid_pen"]),
        "decline_spike": float(score["decline_spike"]),
        "decline_pen": float(score["decline_pen"]),
        "decline_frac": float(score["decline_frac"]),
        "decline_last": float(score["decline_last"]),
        "slope_floor": float(score["slope_floor"]),
        "slope_cap": float(score["slope_cap"]),
        "slope_weight": float(score["slope_weight"]),
        "short_quality": float(score["short_quality"]),
    }


def as_float(value) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return 0.0


def mean(values: list[float]) -> float:
    if not values:
        return 0.0
    return sum(values) / len(values)


def median(values: list[float]) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    mid = len(ordered) // 2
    if len(ordered) % 2:
        return ordered[mid]
    return 0.5 * (ordered[mid - 1] + ordered[mid])


def read_snapshot(path: Path) -> dict:
    payload = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(payload, dict) or not isinstance(payload.get("games"), list):
        raise ValueError(f"{path.name} has no games list")
    return payload


def tail(daily: list, window: int) -> list[float]:
    values = [as_float(item) for item in daily]
    if len(values) >= window:
        return values[-window:]
    return [0.0] * (window - len(values)) + values


def platform_signals(games: list, params: dict) -> tuple[float, float]:
    """Breadth and trend on two equal halves of the modal window.

    Signals use every game that has a daily series, not only eligible games.
    An odd length drops the oldest day so each half has window//2 days.
    Breadth is the share of all games whose recent-half mean beats the
    previous-half mean by breadth_ratio. Trend is the recent-half platform
    sum over the previous-half platform sum. Absolute visit totals are unused.
    """
    usable = [
        game
        for game in games
        if isinstance(game, dict)
        and isinstance(game.get("daily_visits"), list)
        and game["daily_visits"]
    ]
    total = sum(1 for game in games if isinstance(game, dict))
    if not usable or total == 0:
        return 0.0, 1.0

    lengths: dict[int, int] = {}
    for game in usable:
        length = len(game["daily_visits"])
        lengths[length] = lengths.get(length, 0) + 1
    window = max(lengths, key=lambda length: (lengths[length], length))
    half = window // 2
    if half < 1:
        return 0.0, 1.0

    span = half * 2
    previous_sum = 0.0
    recent_sum = 0.0
    growing = 0
    ratio = params["breadth_ratio"]
    for game in usable:
        trimmed = tail(game["daily_visits"], window)[-span:]
        previous = trimmed[:half]
        recent = trimmed[half:]
        previous_sum += sum(previous)
        recent_sum += sum(recent)
        if mean(recent) > mean(previous) * ratio:
            growing += 1

    breadth = growing / total
    if previous_sum > 0.0:
        trend = recent_sum / previous_sum
    elif recent_sum > 0.0:
        trend = 2.0
    else:
        trend = 1.0
    return breadth, trend


def week_type(breadth: float, trend: float, params: dict) -> str:
    """Boom, empty, normal, or quiet from breadth and trend only.

    Boom is breadth above boom_breadth. Empty is trend under empty_trend and
    breadth under max(empty_breadth, normal_breadth_lo), so a 0.30 empty
    breadth cannot pull the ceiling under the 0.35 normal floor. A flat
    high-total week stays empty. A rising low-breadth week is quiet.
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
    values = [as_float(item) for item in daily]
    start = 0
    while start < len(values) and values[start] == 0.0:
        start += 1
    if start >= len(values):
        return [0.0]
    return values[start:]


def log_slope(series: list[float]) -> float:
    count = len(series)
    if count < 3:
        return 0.0
    ys = [math.log1p(value) for value in series]
    mean_x = (count - 1) / 2.0
    mean_y = sum(ys) / count
    numerator = 0.0
    denominator = 0.0
    for index, y in enumerate(ys):
        dx = index - mean_x
        numerator += dx * (y - mean_y)
        denominator += dx * dx
    if denominator == 0.0:
        return 0.0
    return numerator / denominator


def theil_sen(series: list[float]) -> float:
    """Median pairwise log slope, skipping adjacent days. Short series use OLS."""
    count = len(series)
    if count < 4:
        return log_slope(series)
    ys = [math.log1p(value) for value in series]
    slopes: list[float] = []
    for left in range(count):
        left_y = ys[left]
        for right in range(left + 2, count):
            slopes.append((ys[right] - left_y) / (right - left))
    return median(slopes)


def game_score(game: dict, params: dict) -> float:
    """(recent level / needed_daily) * persistence * conversion, with penalties.

    Recent level is the median of the last three daily counts. Persistence is
    the recent-half mean over the previous-half mean, clamped. Conversion uses
    favorites per visit and session length. A one-day spike, and a spike that
    has already faded, are penalized. The log slope is clamped so a tiny base
    cannot dominate the rank.
    """
    raw = game.get("daily_visits")
    if not isinstance(raw, list):
        raw = []
    series = live_series(raw)
    observations = len(series)
    visits = as_float(game.get("visits"))
    needed = max(1.0, (params["target_visits"] - visits) / params["horizon_days"])
    recent_level = median([as_float(item) for item in raw[-3:]]) if raw else 0.0
    ratio = recent_level / needed

    half = max(1, observations // 2)
    previous_mean = mean(series[:half])
    recent_mean = mean(series[half:] or series[-1:])
    if previous_mean > 0.0:
        persistence = recent_mean / previous_mean
    elif recent_mean > 0.0:
        persistence = 2.0
    else:
        persistence = 1.0
    persistence = min(params["pers_cap"], max(params["pers_floor"], persistence))

    favorite_rate = as_float(game.get("favorites")) / visits if visits else 0.0
    session = as_float(game.get("avg_session_min"))
    conversion = (
        1.0
        + params["fav_weight"] * min(favorite_rate, params["fav_cap"])
        + params["sess_weight"] * min(max(session, 0.0), params["sess_cap"]) / params["sess_cap"]
    )

    peak = max(series) if series else 0.0
    spike = peak / (median(series) + 1.0)
    penalty = 1.0
    if spike >= params["spike_hard"]:
        penalty *= params["spike_hard_pen"]
    elif spike >= params["spike_mid"]:
        penalty *= params["spike_mid_pen"]
    if observations >= 4 and spike >= params["decline_spike"]:
        peak_at = series.index(peak)
        faded = sum(
            1 for value in series[peak_at + 1:] if value < peak * params["decline_frac"]
        )
        declined = (
            faded >= 2
            and peak_at <= observations - 3
            and series[-1] < peak * params["decline_last"]
        )
        if declined:
            penalty *= params["decline_pen"]

    slope = theil_sen(series)
    slope = min(params["slope_cap"], max(params["slope_floor"], slope))
    slope_term = 1.0 + params["slope_weight"] * slope
    quality = params["short_quality"] if observations <= 2 else 1.0
    return ratio * persistence * conversion * penalty * slope_term * quality


def is_new_volume(game: dict) -> bool:
    """A launch still inside five days whose last three days average at least 250."""
    if as_float(game.get("days_since_release")) > NEW_VOLUME_MAX_DAYS:
        return False
    raw = game.get("daily_visits")
    if not isinstance(raw, list) or not raw:
        return False
    return mean([as_float(item) for item in raw[-3:]]) >= NEW_VOLUME_MIN_MEAN3


def soft_dual_bucket(
    scored: list[tuple[float, int, str, bool]],
    cap: int,
) -> list[str]:
    """Fill cap seats in score order, skipping a mono last seat when the other bucket remains.

    scored is already sorted score desc, file order asc, and deduped by id.
    Soft dual-bucket runs only when both buckets appear in the top SOFT_TOP.
    The last seat is skipped when taking it would leave one bucket unused and
    a later candidate still belongs to that other bucket.
    """
    if cap <= 0:
        return []
    top = scored[:SOFT_TOP]
    if cap < 2 or not any(item[3] for item in top) or not any(not item[3] for item in top):
        return [item[2] for item in scored[:cap]]

    picked: list[tuple[float, int, str, bool]] = []
    index = 0
    while index < len(scored) and len(picked) < cap:
        item = scored[index]
        if len(picked) == cap - 1:
            has_new = any(chosen[3] for chosen in picked)
            has_steady = any(not chosen[3] for chosen in picked)
            mono = has_new != has_steady
            other_later = any(
                later[3] != item[3] for later in scored[index + 1:]
            )
            if mono and item[3] == has_new and other_later:
                index += 1
                continue
        picked.append(item)
        index += 1
    return [item[2] for item in picked]


def rank(snapshot: dict, params: dict) -> list[str]:
    games = snapshot["games"]
    breadth, trend = platform_signals(games, params)
    kind = week_type(breadth, trend, params)
    cap = min(params["max_picks"], params[LENGTH_BY_KIND[kind]])
    if cap <= 0:
        return []

    scored: list[tuple[float, int, str, bool]] = []
    seen_ids: set[str] = set()
    for order, game in enumerate(games):
        if not isinstance(game, dict):
            continue
        game_id = game.get("id")
        if not isinstance(game_id, str) or game_id in seen_ids:
            continue
        if as_float(game.get("visits")) >= params["eligible_below"]:
            continue
        seen_ids.add(game_id)
        scored.append((game_score(game, params), order, game_id, is_new_volume(game)))
    scored.sort(key=lambda item: (-item[0], item[1]))

    if kind == "quiet" and cap >= 2:
        return soft_dual_bucket(scored, cap)
    return [item[2] for item in scored[:cap]]


def validate(ranked: list[str], games: list, params: dict) -> list[str]:
    eligible: set[str] = set()
    for game in games:
        if not isinstance(game, dict):
            continue
        game_id = game.get("id")
        if isinstance(game_id, str) and as_float(game.get("visits")) < params["eligible_below"]:
            eligible.add(game_id)
    kept: list[str] = []
    seen: set[str] = set()
    for game_id in ranked:
        if not isinstance(game_id, str) or game_id in seen or game_id not in eligible:
            continue
        kept.append(game_id)
        seen.add(game_id)
        if len(kept) >= params["max_picks"]:
            break
    return kept


def write_answer(path: Path, ranked: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps({"ranked": ranked}, ensure_ascii=False, separators=(",", ":"))
    path.write_text(text + "\n", encoding="utf-8")


def main() -> None:
    params = load_params()
    input_dir = Path(os.environ.get("INPUT_DIR", "/input"))
    output_dir = Path(os.environ.get("OUTPUT_DIR", "/output"))
    if not input_dir.is_dir():
        raise SystemExit(f"missing input dir {input_dir}")
    cases = sorted(path for path in input_dir.iterdir() if path.is_file() and path.suffix == ".in")
    if not cases:
        raise SystemExit(f"no cases in {input_dir}")
    for source in cases:
        snapshot = read_snapshot(source)
        ranked = validate(rank(snapshot, params), snapshot["games"], params)
        write_answer(output_dir / f"{source.stem}.out", ranked)


if __name__ == "__main__":
    main()
