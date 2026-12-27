"""A stacked hub snapshot must not feed old or doubled weeks to the model."""

import importlib.util
from datetime import date
from pathlib import Path

import pytest

PATH = Path(__file__).parents[1] / "benchmarks" / "respicast" / "forecast.py"
spec = importlib.util.spec_from_file_location("respicast", PATH)
respicast = importlib.util.module_from_spec(spec)
spec.loader.exec_module(respicast)


def hub(tmp_path, latest):
    folder = tmp_path / "target-data/ERVISS/snapshots"
    folder.mkdir(parents=True)
    head = "target,location,truth_date,year_week,value\n"
    old = "ILI incidence,AT,2026-12-13,2026-W50,10\n"
    (folder / "2026-12-18-ILI_incidence.csv").write_text(head + old)
    rows = "".join(f"ILI incidence,AT,{week},w,{value}\n" for week, value in latest)
    for path in (
        folder / "2026-12-25-ILI_incidence.csv",
        folder.parent / "latest-ILI_incidence.csv",
    ):
        path.write_text(head + rows)
    return tmp_path


@pytest.mark.parametrize("copies", [(10, 12), (12, 10)])
def test_keeps_the_revised_copy(tmp_path, copies):
    rows = [("2026-12-20", 7), ("2026-12-20", 7), *[("2026-12-13", v) for v in copies]]
    series = respicast.read_series(hub(tmp_path, rows), "ILI", date(2026, 12, 20))
    assert series == {"AT": {date(2026, 12, 20): 7, date(2026, 12, 13): 12}}


def test_stops_when_the_current_value_is_unclear(tmp_path):
    rows = [("2026-12-20", 7), ("2026-12-20", 8)]
    with pytest.raises(ValueError, match="cannot tell"):
        respicast.read_series(hub(tmp_path, rows), "ILI", date(2026, 12, 20))
