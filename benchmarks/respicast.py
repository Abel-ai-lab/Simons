# /// script
# requires-python = ">=3.13,<3.14"
# dependencies = ["simons-forecasting==0.1.4", "torch==2.14.1", "numpy>=2", "scipy>=1.15"]
#
# [tool.uv.sources]
# torch = { index = "cpu" }
#
# [[tool.uv.index]]
# name = "cpu"
# url = "https://download.pytorch.org/whl/cpu"
# explicit = true
# ///
"""Simons-297M's weekly forecast for the RespiCast hub (ILI and ARI incidence in Europe).

    uv run --script benchmarks/respicast.py status HUB   # the open round, and whether we are in
    uv run --script benchmarks/respicast.py make HUB     # write and check the open round's file

HUB is a checkout of european-modelling-hubs/RespiCast-SyndromicIndicators. The round, its target
dates and the data all come from that checkout. The method is the one published in the hub's
model-metadata/AbelAI-Simons297M.yml: update that text whenever this file changes a forecast.
.github/workflows/respicast.yml runs this every week and opens the pull request.
"""

import csv
import json
import math
import sys
from collections import defaultdict
from datetime import date, datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

NAME = "AbelAI-Simons297M"
WEIGHTS = ("abel-lab/Simons-297M", "335dc22e4ce26ca0a8bc567de9e93dbb1bd2ce3a")
STEPS = 12  # weeks forecast from each series' own last reported week
MIN_WEEKS = 52
DECILES = [i / 10 for i in range(1, 10)]
LEVELS = [0.01, 0.025, *[i / 20 for i in range(1, 20)], 0.975, 0.99]
COLUMNS = ["origin_date", "target", "target_end_date", "horizon", "location", "output_type",
           "output_type_id", "value"]


def read(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def latest_round(hub: Path) -> tuple[date, dict[int, date]]:
    """The hub's latest round: its origin date (the deadline day) and the date of each horizon."""
    rows = [r for r in read(hub / "supporting-files/forecasting_weeks.csv")
            if r["is_latest"] == "True"]
    origins = {r["origin_date"] for r in rows}
    if len(origins) != 1:
        raise ValueError(f"expected one latest round in forecasting_weeks.csv, got {origins}")
    weeks = {int(r["horizon"]): date.fromisoformat(r["target_end_date"]) for r in rows}
    return date.fromisoformat(origins.pop()), weeks


def output_path(hub: Path, origin: date) -> Path:
    return hub / "model-output" / NAME / f"{origin}-{NAME}.csv"


def read_series(hub: Path, target: str, last_week: date) -> dict[str, dict[date, float]]:
    """Each country's reported weeks in the newest ERVISS snapshot.

    A snapshot can hold last week's release stacked under the new one (2026-12-25 did), so a week
    may appear twice. Equal copies count once; of two different ones, the copy that is not in the
    previous snapshot is the revision and is kept. Anything else stops the run.
    """
    folder = hub / "target-data/ERVISS"
    snapshots = sorted((folder / "snapshots").glob(f"*-{target}_incidence.csv"))
    previous = {(r["location"], r["truth_date"]): float(r["value"]) for r in read(snapshots[-2])
                if r["value"]}
    copies = defaultdict(set)
    for r in read(folder / f"latest-{target}_incidence.csv"):
        if r["value"]:
            copies[r["location"], r["truth_date"]].add(float(r["value"]))
    series, revised = defaultdict(dict), 0
    for (location, week), values in copies.items():
        if len(values) > 1:
            values = values - {previous.get((location, week))}
            revised += 1
        if len(values) != 1:
            raise ValueError(f"{target} {location} {week}: cannot tell the current value: {values}")
        series[location][date.fromisoformat(week)] = values.pop()
    if revised:
        print(f"::warning::{target}: {revised} weeks had two values; kept the revised one")
    newest = max(max(weeks) for weeks in series.values())
    if newest != last_week:
        raise ValueError(f"{target} data ends {newest}, but the round expects {last_week}")
    return series


def to_levels(deciles: list[float]) -> list[float]:
    """The hub's 23 levels from 9 deciles: monotone cubic inside, exponential tails outside."""
    from scipy.interpolate import PchipInterpolator

    inside = PchipInterpolator(DECILES, deciles)
    low, high = deciles[1] - deciles[0], deciles[8] - deciles[7]
    values = []
    for p in LEVELS:
        if p < 0.099:
            v = deciles[0] - low * math.log2(0.1 / p)
        elif p > 0.901:
            v = deciles[8] + high * math.log2(0.1 / (1 - p))
        else:
            v = float(inside(p))
        values.append(round(max(v, 0.0), 4))
    return values


def make(hub: Path) -> Path:
    import numpy as np

    from simons import Simons, forecast_series

    origin, weeks = latest_round(hub)
    model = Simons.from_pretrained(WEIGHTS[0], revision=WEIGHTS[1])
    rows = []
    for target in ("ILI", "ARI"):
        inputs = {}
        for location, values in sorted(read_series(hub, target, weeks[0]).items()):
            first, last = min(values), max(values)
            if len(values) < MIN_WEEKS or (weeks[4] - last).days > 7 * STEPS:
                print(f"{target} {location}: skipped, {len(values)} weeks reported up to {last}")
                continue
            n = (last - first).days // 7 + 1
            history = [values.get(first + timedelta(weeks=i), np.nan) for i in range(n)]
            inputs[location] = (last, np.array(history, dtype=np.float32))
        forecasts = forecast_series(model, [y for _, y in inputs.values()], STEPS)
        for (location, (last, _)), forecast in zip(inputs.items(), forecasts, strict=True):
            for horizon in range(1, 5):
                step = (weeks[horizon] - last).days // 7 - 1
                values = to_levels([float(v) for v in forecast[step]])
                key = [origin, f"{target} incidence", weeks[horizon], horizon, location]
                rows.append([*key, "median", "", values[LEVELS.index(0.5)]])
                rows += [[*key, "quantile", f"{p:g}", v]
                         for p, v in zip(LEVELS, values, strict=True)]
    path = output_path(hub, origin)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(COLUMNS)
        writer.writerows(rows)
    check(hub, path)
    return path


def check(hub: Path, path: Path) -> None:
    """The hub's format rules (wiki, Submission Format), checked on the written file."""
    origin, weeks = latest_round(hub)
    rounds = json.loads((hub / "hub-config/tasks.json").read_text())["rounds"]
    tasks = [t["task_ids"] for r in rounds for t in r["model_tasks"]]
    allowed = {k: {v for t in tasks for part in t[k].values() for v in part or []}
               for k in ("origin_date", "target", "location")}
    if str(origin) not in allowed["origin_date"]:
        raise ValueError(f"round {origin} is not in the hub's tasks.json")
    groups = defaultdict(dict)
    for r in read(path):
        week = weeks[int(r["horizon"])]
        if r["origin_date"] != str(origin) or r["target_end_date"] != str(week):
            raise ValueError(f"wrong dates: {r}")
        if r["target"] not in allowed["target"] or r["location"] not in allowed["location"]:
            raise ValueError(f"unknown target or location: {r}")
        group, level = groups[r["target"], r["location"], r["horizon"]], r["output_type_id"]
        if level in group:
            raise ValueError(f"duplicate row: {r}")
        group[level] = float(r["value"])
    want = ["", *[f"{p:g}" for p in LEVELS]]
    for key, group in groups.items():
        values = [group[k] for k in want[1:]] if list(group) == want else []
        if not values or values != sorted(values) or not all(0 <= v < math.inf for v in values):
            raise ValueError(f"{key}: missing, unordered, negative or infinite quantiles")
    for target in ("ILI incidence", "ARI incidence"):
        n = len({key[1] for key in groups if key[0] == target})
        if n < 10:
            raise ValueError(f"{target}: only {n} countries")
        print(f"{target}: {n} countries")


def status(hub: Path) -> None:
    """Print round, open and submitted as KEY=VALUE lines, for $GITHUB_OUTPUT."""
    origin, _ = latest_round(hub)
    today = datetime.now(ZoneInfo("Europe/Paris")).date()
    print(f"round={origin}")
    print(f"open={str(0 <= (origin - today).days < 7).lower()}")
    print(f"submitted={str(output_path(hub, origin).exists()).lower()}")
    print(f"file={output_path(Path(), origin)}")


if __name__ == "__main__":
    commands = {"status": status, "make": lambda hub: print("wrote", make(hub))}
    if len(sys.argv) != 3 or sys.argv[1] not in commands:
        raise SystemExit(__doc__)
    commands[sys.argv[1]](Path(sys.argv[2]))
