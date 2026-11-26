"""Graph 6 sync contract: future rows follow Graph 1, actuals freeze dates."""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import db_client  # noqa: E402
import history_store  # noqa: E402
import main  # noqa: E402

TEST_DB_NAME = "onion_forecasting_graph6_test"
AP_RETAIL = history_store.PRICE_COLUMNS["AP"]["retail"]


@pytest.fixture(autouse=True)
def clean_db(monkeypatch):
    monkeypatch.setenv("MONGO_DB_NAME", TEST_DB_NAME)
    db_client.drop_database_collections(TEST_DB_NAME)
    yield
    db_client.drop_database_collections(TEST_DB_NAME)


def frame_with_actuals(*dates_prices: tuple[str, float]) -> pd.DataFrame:
    return pd.DataFrame({
        "timestamp": pd.to_datetime([d for d, _ in dates_prices]),
        AP_RETAIL: [p * 100 for _, p in dates_prices],
    })


def graph1_run(run_id: str, values: dict[str, tuple[float, float, float]]) -> dict:
    return {
        "run_id": run_id,
        "last_observation_date": "2026-10-25",
        "forecast_values": [
            {"target_key": "retail", "forecast_date": day,
             "p10": low, "p50": mid, "p90": high}
            for day, (low, mid, high) in values.items()
        ],
    }


def backtest_row(day: str) -> dict:
    doc = db_client.get_db(TEST_DB_NAME)["backtest"].find_one({"date": day}, {"_id": 0})
    return dict(doc) if doc else {}


def test_future_rows_follow_latest_graph1_run(monkeypatch):
    monkeypatch.setattr(main, "get_data",
                        lambda: frame_with_actuals(("2026-10-25", 40.0)))
    first = graph1_run("run-1", {
        "2026-10-26": (40.0, 41.0, 42.0),
        "2026-10-27": (41.0, 42.0, 43.0),
    })
    monkeypatch.setattr(main, "get_latest_forecast", lambda graph: first)
    main._backtest_extend(main.get_data())

    row = backtest_row("2026-10-26")
    assert row["forecast"] == 41.0
    assert row["lower"] == 40.0 and row["upper"] == 42.0
    assert row["source"] == "graph1_live"
    assert row["origin"] == "2026-10-25"
    assert row["run_id"] == "run-1"
    assert row.get("actual") is None

    # A newer Graph 1 run replaces every still-open future row.
    second = graph1_run("run-2", {
        "2026-10-26": (43.0, 44.0, 45.0),
        "2026-10-27": (44.0, 45.0, 46.0),
    })
    monkeypatch.setattr(main, "get_latest_forecast", lambda graph: second)
    main._backtest_extend(main.get_data())
    row = backtest_row("2026-10-26")
    assert row["forecast"] == 44.0 and row["run_id"] == "run-2"
    assert row.get("actual") is None


def test_real_actual_freezes_forecast(monkeypatch):
    monkeypatch.setattr(main, "get_latest_forecast",
                        lambda graph: graph1_run("run-1", {"2026-10-26": (40.0, 41.0, 42.0)}))
    data = frame_with_actuals(("2026-10-25", 40.0))
    monkeypatch.setattr(main, "get_data", lambda: data)
    main._backtest_extend(data)
    assert backtest_row("2026-10-26")["forecast"] == 41.0

    # The real observation arrives for a previously future date.
    data = frame_with_actuals(("2026-10-25", 40.0), ("2026-10-26", 41.2))
    monkeypatch.setattr(main, "get_data", lambda: data)
    main._backtest_extend(data)
    frozen = backtest_row("2026-10-26")
    assert frozen["actual"] == 41.2
    assert frozen["forecast"] == 41.0

    # Later Graph 1 runs must not rewrite the frozen comparison.
    monkeypatch.setattr(main, "get_latest_forecast",
                        lambda graph: graph1_run("run-2", {"2026-10-26": (50.0, 51.0, 52.0)}))
    main._backtest_extend(data)
    still_frozen = backtest_row("2026-10-26")
    assert still_frozen["actual"] == 41.2
    assert still_frozen["forecast"] == 41.0
    assert still_frozen["run_id"] == "run-1"


def test_empty_date_record_is_not_an_actual(monkeypatch):
    history_store.upsert_empty_date_record("2026-10-26", {"AP": history_store.UPAG_STATUS_EMPTY})
    data = frame_with_actuals(("2026-10-25", 40.0), ("2026-10-26", 99.0))
    monkeypatch.setattr(main, "get_data", lambda: data)
    monkeypatch.setattr(main, "get_latest_forecast",
                        lambda graph: graph1_run("run-1", {"2026-10-26": (40.0, 41.0, 42.0)}))
    main._backtest_extend(data)
    row = backtest_row("2026-10-26")
    assert row["forecast"] == 41.0
    assert row.get("actual") is None


def test_future_rows_not_in_newest_run_are_removed(monkeypatch):
    monkeypatch.setattr(main, "get_data",
                        lambda: frame_with_actuals(("2026-10-25", 40.0)))
    monkeypatch.setattr(main, "get_latest_forecast",
                        lambda graph: graph1_run("run-1", {
                            "2026-10-26": (40.0, 41.0, 42.0),
                            "2026-10-27": (41.0, 42.0, 43.0),
                        }))
    main._backtest_extend(main.get_data())
    assert backtest_row("2026-10-27")

    monkeypatch.setattr(main, "get_latest_forecast",
                        lambda graph: graph1_run("run-2", {"2026-10-26": (43.0, 44.0, 45.0)}))
    main._backtest_extend(main.get_data())
    assert backtest_row("2026-10-26")["run_id"] == "run-2"
    assert backtest_row("2026-10-27") == {}
