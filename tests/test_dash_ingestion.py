"""Offline tests for the UPAg Dash ingestion pipeline.

Covers dash_client payload building, dash_extract parsing/mapping/units/anchors,
history_store partial upserts, the per-date/per-state ingestion ledger, empty
date records, restart recovery, and full --dry-run / --once runs with a stubbed
network layer. No requests leave this machine.

Store: MongoDB backend (test database `onion_forecasting_test`, recreated per test).
"""
from __future__ import annotations

import datetime as dt
import json
import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import db_client  # noqa: E402
import dash_client  # noqa: E402
import dash_extract  # noqa: E402
import history_store  # noqa: E402
import pull_upag_dash  # noqa: E402

FIXTURES = Path(__file__).resolve().parent / "fixtures"

TEST_DB_NAME = "onion_forecasting_test"

AP_RETAIL = history_store.PRICE_COLUMNS["AP"]["retail"]
AP_WHOLESALE = history_store.PRICE_COLUMNS["AP"]["wholesale"]
MP_RETAIL = history_store.PRICE_COLUMNS["MP"]["retail"]
MP_PRODUCTION = history_store.QUANTITY_COLUMNS["MP"]["production"]


def load_fixture(state: str) -> list[dict]:
    body = json.loads((FIXTURES / f"mip_response_{state}.json").read_text(encoding="utf-8-sig"))
    return body["response"]["mip-bycrop-store"]["data"]


def make_row(state_code: str, day: str, sub_category: str, value: float,
             main_category: str = "Prices", uom: str = "Rs/Qtl") -> dict:
    state_name, state_id = dash_client.STATE_CONFIG[state_code]
    return {
        "stateid": str(state_id), "State": state_name, "CalendarDay": day, "Crop": "Onion",
        "sourcename": "DOCA", "MetricMainCategoryName": main_category,
        "MetricSubCategoryName": sub_category, "Metric": f"{sub_category} (stub)", "Value": value,
        "UOMName": uom, "subsidary_crop": None,
    }


def seed_history(tmp_path: Path, monkeypatch, days: int = 3, end: str = "2026-10-26") -> None:
    """Small complete observation history inside the throwaway MongoDB test DB."""
    monkeypatch.setenv("MONGO_DB_NAME", TEST_DB_NAME)
    db_client.drop_database_collections(TEST_DB_NAME)
    # The tests build their own small history; never auto-import the project CSV here.
    monkeypatch.setattr(history_store, "ensure_store_ready", lambda: None)
    timestamps = pd.date_range(end=pd.Timestamp(end), periods=days, freq="D")
    frame = pd.DataFrame({"item_id": "AP_onion", "timestamp": timestamps})
    for state in history_store.STATE_CODES:
        for measure in ("retail", "wholesale", "mandi_modal"):
            base = {"retail": 4000.0, "wholesale": 3100.0, "mandi_modal": 2500.0}[measure]
            frame[history_store.PRICE_COLUMNS[state][measure]] = base
        for measure, base in (("arrival", 10000.0), ("production", 20000.0), ("consumption", 22000.0)):
            frame[history_store.QUANTITY_COLUMNS[state][measure]] = base
    history_store.upsert_frame(frame)


def observation_row(date_iso: str) -> dict:
    doc = db_client.get_db(TEST_DB_NAME).observations.find_one({"_id": date_iso}, {"_id": 0})
    return dict(doc) if doc is not None else {}


def state_doc(date_iso: str, state: str) -> dict:
    doc = db_client.get_db(TEST_DB_NAME)[history_store.UPAG_STATE_COLLECTION].find_one(
        {"_id": f"{date_iso}|{state}"}, {"_id": 0})
    return dict(doc) if doc is not None else {}


def empty_doc(date_iso: str) -> dict:
    doc = db_client.get_db(TEST_DB_NAME)[history_store.UPAG_EMPTY_COLLECTION].find_one(
        {"_id": date_iso}, {"_id": 0})
    return dict(doc) if doc is not None else {}


# ---------------------------------------------------------------------------
# dash_client / dash_extract
# ---------------------------------------------------------------------------

def test_parse_calendar_day_cases():
    assert dash_extract.parse_calendar_day("18 Jun 2023") == dt.date(2023, 6, 18)
    assert dash_extract.parse_calendar_day("27 Oct 2026") == dt.date(2026, 10, 27)
    assert dash_extract.parse_calendar_day("01 Jan 2022") == dt.date(2022, 1, 1)
    with pytest.raises(ValueError):
        dash_extract.parse_calendar_day("32 Jun 2023")
    with pytest.raises(ValueError):
        dash_extract.parse_calendar_day("bad data")


def test_build_payload_derives_state_and_dates():
    payload = dash_client.build_payload("AP", "2026-10-27", "2026-10-27")
    selected = [i for i in payload["inputs"] if i["id"] == "mip-bycrop-location-filter-aggrid"][0]["value"]
    assert selected == [{"State": "Andhra Pradesh", "StateCode": 28}]
    prices = [i for i in payload["inputs"] if i["id"] == "mip-filters-store"][0]["value"]["prices"]
    assert prices["from"] == "2026-10-27" and prices["to"] == "2026-10-27"
    assert (prices["monthfrom"], prices["yearfrom"], prices["monthto"], prices["yearto"]) == (10, 2026, 10, 2026)
    assert prices["metric"] == [10, 13, 9, 8]
    assert payload["changedPropIds"] == ["mip-filters-store.data"]
    with pytest.raises(ValueError):
        dash_client.build_payload("AP", "2026-10-28", "2026-10-27")
    with pytest.raises(ValueError):
        dash_client.build_payload("XX", "2026-10-27", "2026-10-27")


def test_extract_series_maps_all_series_and_units():
    frame, meta = dash_extract.extract_series(load_fixture("MP"), "MP")
    assert set(frame.columns) == {
        "MP_retail_rs_per_metric_quintal", "MP_wholesale_rs_per_metric_quintal",
        "MP_mandi_modal_rs_per_metric_quintal", "MP_arrival_metric_quintal",
    }
    row = frame.loc["2023-06-18"]
    assert row["MP_wholesale_rs_per_metric_quintal"] == pytest.approx(1205.45)
    assert row["MP_retail_rs_per_metric_quintal"] == pytest.approx(1611.76)
    assert row["MP_mandi_modal_rs_per_metric_quintal"] == pytest.approx(561.4)
    assert row["MP_arrival_metric_quintal"] == pytest.approx(1219.35 * 10)
    assert meta["series"]["arrival"]["rows"] == 1752
    assert meta["series"]["retail"]["rows"] == 1761
    assert list(frame.index) == sorted(frame.index)


def test_extract_series_raises_on_unknown_selector():
    rows = load_fixture("MP")[:5]
    rows.append(make_row("MP", "27 Oct 2026", "Mystery Prices", 1.0, main_category="Foo"))
    with pytest.raises(RuntimeError) as excinfo:
        dash_extract.extract_series(rows, "MP")
    assert "Foo" in str(excinfo.value)


def test_extract_series_raises_on_uom_mismatch():
    rows = load_fixture("MP")[:5]
    rows.append(make_row("MP", "27 Oct 2026", "Retail Prices", 100.0, uom="USD/kg"))
    with pytest.raises(RuntimeError) as excinfo:
        dash_extract.extract_series(rows, "MP")
    assert "USD/kg" in str(excinfo.value)


def test_assert_anchors_pass_and_fail():
    frame, _ = dash_extract.extract_series(load_fixture("AP"), "AP")
    dash_extract.assert_anchors(frame, "AP")  # must not raise
    assert_2022 = frame.loc["2022-01-01"]
    assert assert_2022["AP_retail_rs_per_metric_quintal"] == pytest.approx(4000.0)
    assert assert_2022["AP_arrival_metric_quintal"] == pytest.approx(10.0)
    corrupted = frame.copy()
    corrupted.loc["2022-01-01", "AP_retail_rs_per_metric_quintal"] = 9999.0
    with pytest.raises(RuntimeError) as excinfo:
        dash_extract.assert_anchors(corrupted, "AP")
    assert "anchor mismatch" in str(excinfo.value)
    dash_extract.assert_anchors(frame[frame.index == "2026-10-27"], "AP")


# ---------------------------------------------------------------------------
# history_store upserts: real values only
# ---------------------------------------------------------------------------

def test_upsert_appends_only_sourced_columns(tmp_path, monkeypatch):
    seed_history(tmp_path, monkeypatch)
    updates = {"2026-10-27": {AP_RETAIL: 4100.0, MP_RETAIL: 2600.0}}
    result = history_store.upsert_dash_observations(updates)
    assert (result.inserted, result.updated, result.gap_filled) == (2, 0, 0)
    row = observation_row("2026-10-27")
    assert row[AP_RETAIL] == pytest.approx(4100.0)
    assert row[MP_RETAIL] == pytest.approx(2600.0)
    assert AP_WHOLESALE not in row  # never copied forward
    assert MP_PRODUCTION not in row
    assert row["source"] == "upag_dash_6h"
    assert row["item_id"] == "AP_onion"
    assert result.latest_observation_date == "2026-10-27"


def test_upsert_is_idempotent(tmp_path, monkeypatch):
    seed_history(tmp_path, monkeypatch)
    updates = {"2026-10-27": {AP_RETAIL: 4100.0}}
    first = history_store.upsert_dash_observations(updates)
    second = history_store.upsert_dash_observations(updates)
    assert first.inserted == 1
    assert second.inserted == 0
    assert second.unchanged == 1
    assert observation_row("2026-10-27")["source"] == "upag_dash_6h"


def test_upsert_correction_applies_single_column(tmp_path, monkeypatch):
    seed_history(tmp_path, monkeypatch)
    history_store.upsert_dash_observations({"2026-10-27": {AP_RETAIL: 4100.0}})
    result = history_store.upsert_dash_observations({"2026-10-27": {AP_RETAIL: 4123.45}})
    assert result.updated == 1
    assert result.correction_count == 1
    row = observation_row("2026-10-27")
    assert row[AP_RETAIL] == pytest.approx(4123.45)
    assert AP_WHOLESALE not in row
    assert row["source"] == "upag_dash_6h_correction"
    correction = result.corrections[0]
    assert correction["old_value"] == pytest.approx(4100.0)
    assert correction["new_value"] == pytest.approx(4123.45)
    assert correction["applied"] is True


def test_upsert_correction_disabled_logs_only(tmp_path, monkeypatch):
    seed_history(tmp_path, monkeypatch)
    history_store.upsert_dash_observations({"2026-10-27": {AP_RETAIL: 4100.0}})
    result = history_store.upsert_dash_observations({"2026-10-27": {AP_RETAIL: 4123.45}},
                                                    update_existing=False)
    assert result.updated == 0
    assert result.correction_count == 1
    assert result.corrections[0]["applied"] is False
    row = observation_row("2026-10-27")
    assert row[AP_RETAIL] == pytest.approx(4100.0)
    assert row["source"] == "upag_dash_6h"


def test_gap_dates_are_ignored_without_inventing_rows(tmp_path, monkeypatch):
    seed_history(tmp_path, monkeypatch)
    result = history_store.upsert_dash_observations({}, gap_dates=["2026-10-27", "2026-10-28"])
    assert result.gap_filled == 0
    assert observation_row("2026-10-27") == {}
    assert observation_row("2026-10-28") == {}


def test_classify_dash_updates_classification(tmp_path, monkeypatch):
    seed_history(tmp_path, monkeypatch)
    updates = {
        "2026-10-25": {AP_RETAIL: 4000.0},              # existing, identical
        "2026-10-26": {AP_RETAIL: 4321.0},              # existing, differs
        "2026-10-27": {AP_RETAIL: 4100.0, MP_RETAIL: 2600.0},  # missing date
    }
    classification = history_store.classify_dash_updates(updates)
    assert classification["missing_dates"] == ["2026-10-27"]
    assert classification["unchanged"] == 1
    assert len(classification["corrections"]) == 1
    assert classification["corrections"][0]["date"] == "2026-10-26"


def test_latest_real_observation_ignores_gapfill(tmp_path, monkeypatch):
    seed_history(tmp_path, monkeypatch)
    db = db_client.get_db(TEST_DB_NAME)
    db.observations.insert_one({
        "_id": "2026-10-27", "timestamp": "2026-10-27", "item_id": "AP_onion",
        AP_RETAIL: 4000.0, "source": "upag_dash_6h_gapfill",
    })
    assert history_store.latest_observation_date() == "2026-10-27"
    assert history_store.latest_real_observation_date() == "2026-10-26"
    assert history_store.missing_real_date_range("2026-10-28") == ["2026-10-27", "2026-10-28"]


def test_upsert_rejects_bad_input(tmp_path, monkeypatch):
    seed_history(tmp_path, monkeypatch)
    with pytest.raises(ValueError):
        history_store.upsert_dash_observations({"2026/10/27": {AP_RETAIL: 1.0}})
    with pytest.raises(ValueError):
        history_store.upsert_dash_observations({"2026-10-27": {"not_a_column": 1.0}})
    with pytest.raises(ValueError):
        history_store.upsert_dash_observations({"2026-10-27": {AP_RETAIL: float("nan")}})


# ---------------------------------------------------------------------------
# Ingestion ledger helpers
# ---------------------------------------------------------------------------

def test_ingestion_state_and_empty_date_records(tmp_path, monkeypatch):
    seed_history(tmp_path, monkeypatch)
    assert history_store.should_fetch_upag_state("2026-10-27", "MP") is True
    history_store.record_upag_state("2026-10-27", "MP", history_store.UPAG_STATUS_PENDING_EMPTY,
                                    attempts_delta=1)
    assert history_store.should_fetch_upag_state("2026-10-27", "MP") is True
    assert state_doc("2026-10-27", "MP")["attempts"] == 1
    history_store.record_upag_state("2026-10-27", "MP", history_store.UPAG_STATUS_FILLED,
                                    attempts_delta=1, source="upag_dash_6h")
    assert history_store.should_fetch_upag_state("2026-10-27", "MP") is False
    assert history_store.should_fetch_upag_state("2026-10-27", "MP", force=True) is True

    history_store.upsert_empty_date_record("2026-10-28", {"MP": history_store.UPAG_STATUS_EMPTY})
    doc = empty_doc("2026-10-28")
    assert doc["states"] == {"MP": "empty"}
    assert doc["values"][AP_RETAIL] == ""
    assert doc[AP_RETAIL] == ""
    assert history_store.get_empty_date_dates() == {"2026-10-28"}
    history_store.clear_empty_date_record("2026-10-28", ["MP"])
    assert empty_doc("2026-10-28") == {}


# ---------------------------------------------------------------------------
# pull_upag_dash planning + lock
# ---------------------------------------------------------------------------

def test_plan_window_and_contiguous_windows():
    today = dt.date(2026, 10, 28)
    assert pull_upag_dash.plan_window(today, 1, None, None, False) == ("2026-10-27", "2026-10-27")
    assert pull_upag_dash.plan_window(today, 3, None, None, False) == ("2026-10-25", "2026-10-27")
    assert pull_upag_dash.plan_window(today, 1, None, None, True) == ("2022-01-01", "2026-10-27")
    assert pull_upag_dash.plan_window(today, 1, "2026-10-20", "2026-10-22", False) == ("2026-10-20", "2026-10-22")
    with pytest.raises(ValueError):
        pull_upag_dash.plan_window(today, 1, "2026-10-20", None, False)
    with pytest.raises(ValueError):
        pull_upag_dash.plan_window(today, 1, "2026-10-22", "2026-10-20", False)
    assert pull_upag_dash.contiguous_windows(
        ["2026-10-27", "2026-10-25", "2026-10-26", "2026-10-29"]) == [
            ("2026-10-25", "2026-10-27", ["2026-10-25", "2026-10-26", "2026-10-27"]),
            ("2026-10-29", "2026-10-29", ["2026-10-29"]),
        ]


def test_plan_gap_window_anchors_on_missing_range_and_lookback():
    today = dt.date(2026, 11, 25)
    assert pull_upag_dash.plan_gap_window(today, "2026-11-21", 7) == ("2026-11-18", "2026-11-24")
    assert pull_upag_dash.plan_gap_window(today, "2026-11-10", 7) == ("2026-11-11", "2026-11-24")
    assert pull_upag_dash.plan_gap_window(today, None, 3) == ("2026-11-22", "2026-11-24")
    assert pull_upag_dash.plan_gap_window(today, "bad-date", 2) == ("2026-11-23", "2026-11-24")


def test_lock_acquire_release_and_stale_takeover(tmp_path, monkeypatch):
    monkeypatch.setattr(pull_upag_dash, "LOCK_PATH", tmp_path / "pull.lock")
    assert pull_upag_dash.acquire_lock() is True
    assert pull_upag_dash.acquire_lock() is False
    pull_upag_dash.release_lock()
    assert not (tmp_path / "pull.lock").exists()
    stale = dt.datetime.now(dt.timezone.utc) - dt.timedelta(seconds=90000)
    (tmp_path / "pull.lock").write_text(json.dumps({"pid": 1, "created_utc": stale.isoformat()}), encoding="utf-8")
    assert pull_upag_dash.acquire_lock() is True
    pull_upag_dash.release_lock()


# ---------------------------------------------------------------------------
# Full runs with a stubbed network layer
# ---------------------------------------------------------------------------

def _stub_fetch(monkeypatch, row_overrides: dict[str, list[dict]] | None = None,
                fail_states: set[str] | None = None, calls: list | None = None) -> None:
    fail_states = fail_states or set()
    row_overrides = row_overrides or {}

    def fake_fetch(state, from_iso, to_iso, session=None, timeout=60, retry_delays=(0.0, 0.0, 0.0)):
        if calls is not None:
            calls.append((state, from_iso, to_iso))
        if state in fail_states:
            raise RuntimeError(f"stub failure for {state}")
        return row_overrides.get(state, [])

    monkeypatch.setattr(dash_client, "fetch_state", fake_fetch)


def _isolate_paths(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(pull_upag_dash, "LOCK_PATH", tmp_path / "pull.lock")
    monkeypatch.setattr(pull_upag_dash, "CORRECTIONS_CSV", tmp_path / "corrections_log.csv")
    monkeypatch.setattr(pull_upag_dash, "SNAPSHOT_DIR", tmp_path / "snapshots")
    monkeypatch.setattr(history_store, "ensure_store_ready", lambda: None)
    monkeypatch.setenv("UPAG_DASH_SNAPSHOTS", "0")
    monkeypatch.setenv("UPAG_DASH_ENABLED", "1")
    db = db_client.get_db(TEST_DB_NAME)
    source_rows = list(db.observations.find(
        {}, {column: 1 for column in history_store.DAILY_GRAPH_COLUMNS} | {"_id": 0},
        sort=[("timestamp", 1)]))
    daily = db.daily_price_observations
    for row in source_rows:
        plain = dict(row)
        plain["_id"] = plain["timestamp"]
        daily.replace_one({"_id": plain["_id"]}, {k: v for k, v in plain.items() if k != "_id"},
                          upsert=True)
    db.ap_monthly_observations.update_one(
        {"_id": "2026-10-01"},
        {"$set": {"month_start": "2026-10-01", "production_t_month": 52000,
                  "consumption_t_month": 69000, "arrival_t_month": 3000}},
        upsert=True,
    )
    daily_source = pd.DataFrame(source_rows, columns=history_store.DAILY_GRAPH_COLUMNS)
    daily_csv = pd.DataFrame({
        "date": [f"{stamp.month}/{stamp.day}/{stamp.year}"
                 for stamp in pd.to_datetime(daily_source["timestamp"])],
    })
    for state in history_store.STATE_CODES:
        for measure in ("retail", "wholesale", "mandi_modal"):
            canonical = history_store.PRICE_COLUMNS[state][measure]
            raw_column = (f"{state}_{measure}_rs_kg" if measure != "mandi_modal"
                          else f"{state}_mandi_modal_rs_kg")
            daily_csv[raw_column] = daily_source[canonical] / 100.0
        daily_csv[f"{state}_arrival_t_day"] = (
            daily_source[history_store.QUANTITY_COLUMNS[state]["arrival"]] / 10.0
        )
    daily_path = tmp_path / "daily_prices.csv"
    daily_csv.to_csv(daily_path, index=False)
    monkeypatch.setattr(history_store, "DAILY_PRICE_CSV_PATH", daily_path)


def test_run_once_dry_run_writes_nothing(tmp_path, monkeypatch):
    seed_history(tmp_path, monkeypatch)
    _isolate_paths(tmp_path, monkeypatch)
    monkeypatch.setattr(pull_upag_dash, "today_ist", lambda: dt.date(2026, 10, 28))
    mp_rows = [make_row("MP", "27 Oct 2026", "Retail Prices", 2605.0)]
    _stub_fetch(monkeypatch, {"MP": mp_rows})
    exit_code = pull_upag_dash.main(["--dry-run", "--states", "MP"])
    assert exit_code == 0
    db = db_client.get_db(TEST_DB_NAME)
    assert db.observations.count_documents({}) == 3
    assert db.ingestion_log.count_documents({}) == 1
    assert db[history_store.UPAG_STATE_COLLECTION].count_documents({}) == 0
    assert not (tmp_path / "corrections_log.csv").exists()
    assert not (tmp_path / "pull.lock").exists()


def test_run_once_appends_real_values_and_marks_filled(tmp_path, monkeypatch):
    seed_history(tmp_path, monkeypatch)
    _isolate_paths(tmp_path, monkeypatch)
    monkeypatch.setattr(pull_upag_dash, "today_ist", lambda: dt.date(2026, 10, 28))
    mp_rows = [make_row("MP", "27 Oct 2026", "Retail Prices", 2605.0)]
    _stub_fetch(monkeypatch, {"MP": mp_rows})
    exit_code = pull_upag_dash.main(["--once", "--states", "MP"])
    assert exit_code == 0
    frame = history_store.load_history()
    assert len(frame) == 4
    row = observation_row("2026-10-27")
    assert row[MP_RETAIL] == pytest.approx(2605.0)
    assert MP_PRODUCTION not in row  # no carry-forward
    assert row["source"] == "upag_dash_6h"
    assert state_doc("2026-10-27", "MP")["status"] == "filled"
    db = db_client.get_db(TEST_DB_NAME)
    latest = db.ingestion_log.find_one({"source": {"$exists": True}},
                                       {"_id": 0, "source": 1, "status": 1, "inserted": 1},
                                       sort=[("id", -1)])
    assert latest["source"] == "upag_dash_6h" and latest["status"] == "success"
    assert latest["inserted"] == 1
    assert not (tmp_path / "pull.lock").exists()


def test_run_once_fetches_only_missing_yesterday_when_older_dates_filled(tmp_path, monkeypatch):
    seed_history(tmp_path, monkeypatch)
    _isolate_paths(tmp_path, monkeypatch)
    monkeypatch.setattr(pull_upag_dash, "today_ist", lambda: dt.date(2026, 10, 28))
    for day in range(21, 27):
        history_store.record_upag_state(f"2026-10-{day}", "MP", "filled", source="upag_dash_6h")
    calls: list = []
    rows = [make_row("MP", "27 Oct 2026", "Retail Prices", 2605.0)]
    _stub_fetch(monkeypatch, {"MP": rows}, calls=calls)
    assert pull_upag_dash.main(["--once", "--states", "MP"]) == 0
    assert calls == [("MP", "2026-10-27", "2026-10-27")]
    assert observation_row("2026-10-27")[MP_RETAIL] == pytest.approx(2605.0)


def test_run_once_fetches_multi_day_gap_when_older_dates_filled(tmp_path, monkeypatch):
    seed_history(tmp_path, monkeypatch, days=1, end="2026-10-24")
    _isolate_paths(tmp_path, monkeypatch)
    monkeypatch.setattr(pull_upag_dash, "today_ist", lambda: dt.date(2026, 10, 28))
    for day in range(21, 25):
        history_store.record_upag_state(f"2026-10-{day}", "MP", "filled", source="upag_dash_6h")
    calls: list = []
    rows = [make_row("MP", f"{day} Oct 2026", "Retail Prices", 2600.0 + day)
            for day in (25, 26, 27)]
    _stub_fetch(monkeypatch, {"MP": rows}, calls=calls)
    assert pull_upag_dash.main(["--once", "--states", "MP"]) == 0
    assert calls == [("MP", "2026-10-25", "2026-10-27")]
    for day in (25, 26, 27):
        assert observation_row(f"2026-10-{day}")[MP_RETAIL] == pytest.approx(2600.0 + day)


def test_empty_yesterday_stays_pending_until_grace_elapses(tmp_path, monkeypatch):
    seed_history(tmp_path, monkeypatch)
    _isolate_paths(tmp_path, monkeypatch)
    monkeypatch.setattr(pull_upag_dash, "today_ist", lambda: dt.date(2026, 10, 28))
    for day in range(21, 27):
        history_store.record_upag_state(f"2026-10-{day}", "MP", "filled", source="upag_dash_6h")
    calls: list = []
    _stub_fetch(monkeypatch, calls=calls)
    assert pull_upag_dash.main(["--once", "--end-of-day", "--states", "MP"]) == 0
    assert state_doc("2026-10-27", "MP")["status"] == "pending_empty"
    assert empty_doc("2026-10-27") == {}

    monkeypatch.setattr(pull_upag_dash, "today_ist", lambda: dt.date(2026, 10, 29))
    _stub_fetch(monkeypatch, calls=calls)
    assert pull_upag_dash.main(["--once", "--states", "MP"]) == 0
    assert state_doc("2026-10-27", "MP")["status"] == "empty"
    assert empty_doc("2026-10-27")["states"] == {"MP": "empty"}


def test_run_once_skips_filled_state_on_later_same_day_run(tmp_path, monkeypatch):
    seed_history(tmp_path, monkeypatch)
    _isolate_paths(tmp_path, monkeypatch)
    monkeypatch.setenv("UPAG_DASH_LOOKBACK_DAYS", "1")
    monkeypatch.setattr(pull_upag_dash, "today_ist", lambda: dt.date(2026, 10, 28))
    mp_rows = [make_row("MP", "27 Oct 2026", "Retail Prices", 2605.0)]
    calls: list = []
    _stub_fetch(monkeypatch, {"MP": mp_rows}, calls=calls)
    pull_upag_dash.main(["--once", "--states", "MP"])
    assert len(calls) == 1
    exit_code = pull_upag_dash.main(["--once", "--states", "MP"])
    assert exit_code == 0
    assert len(calls) == 1  # no API call for an already-filled state/date
    assert len(history_store.load_history()) == 4
    assert observation_row("2026-10-27")[MP_RETAIL] == pytest.approx(2605.0)


def test_run_once_force_refetches_filled_state(tmp_path, monkeypatch):
    seed_history(tmp_path, monkeypatch)
    _isolate_paths(tmp_path, monkeypatch)
    monkeypatch.setenv("UPAG_DASH_LOOKBACK_DAYS", "1")
    monkeypatch.setattr(pull_upag_dash, "today_ist", lambda: dt.date(2026, 10, 28))
    calls: list = []
    _stub_fetch(monkeypatch, {"MP": [make_row("MP", "27 Oct 2026", "Retail Prices", 2605.0)]},
                calls=calls)
    pull_upag_dash.main(["--once", "--states", "MP"])
    _stub_fetch(monkeypatch, {"MP": [make_row("MP", "27 Oct 2026", "Retail Prices", 2630.0)]},
                calls=calls)
    exit_code = pull_upag_dash.main(["--once", "--force", "--states", "MP"])
    assert exit_code == 0
    assert len(calls) == 2
    assert observation_row("2026-10-27")[MP_RETAIL] == pytest.approx(2630.0)
    assert observation_row("2026-10-27")["source"] == "upag_dash_6h_correction"


def test_run_once_writes_graph_tables_without_filling_unsourced_cells(tmp_path, monkeypatch):
    seed_history(tmp_path, monkeypatch)
    _isolate_paths(tmp_path, monkeypatch)
    monkeypatch.setattr(pull_upag_dash, "today_ist", lambda: dt.date(2026, 10, 28))
    ap_rows = [
        make_row("AP", "27 Oct 2026", "Retail Prices", 4100.0),
        make_row("AP", "27 Oct 2026", "Mandi Arrivals", 2.0,
                 main_category="Arrivals", uom="Tonnes"),
    ]
    _stub_fetch(monkeypatch, {"AP": ap_rows})
    assert pull_upag_dash.main(["--once", "--states", "AP"]) == 0

    db = db_client.get_db(TEST_DB_NAME)
    daily = db.daily_price_observations.find_one({"_id": "2026-10-27"}, {"_id": 0})
    monthly = db.ap_monthly_observations.find_one({"_id": "2026-10-01"}, {"_id": 0})
    assert daily[AP_RETAIL] == pytest.approx(4100.0)
    assert daily["AP_arrival_metric_quintal"] == pytest.approx(20.0)
    assert "MP_retail_rs_per_metric_quintal" not in daily
    daily_csv = pd.read_csv(history_store.DAILY_PRICE_CSV_PATH)
    latest_csv = daily_csv.iloc[-1]
    assert pd.to_datetime(latest_csv["date"]).date().isoformat() == "2026-10-27"
    assert latest_csv["AP_retail_rs_kg"] == pytest.approx(41.0)
    assert latest_csv["AP_arrival_t_day"] == pytest.approx(2.0)
    assert pd.isna(latest_csv["MP_retail_rs_kg"])
    assert monthly["arrival_t_month"] == pytest.approx(3002.0)


def test_empty_response_retries_then_creates_empty_record_at_eod(tmp_path, monkeypatch):
    seed_history(tmp_path, monkeypatch)
    _isolate_paths(tmp_path, monkeypatch)
    monkeypatch.setenv("UPAG_DASH_LOOKBACK_DAYS", "1")
    monkeypatch.setenv("UPAG_DASH_EMPTY_GRACE_DAYS", "0")
    monkeypatch.setattr(pull_upag_dash, "today_ist", lambda: dt.date(2026, 10, 28))
    calls: list = []
    _stub_fetch(monkeypatch, calls=calls)
    assert pull_upag_dash.main(["--once", "--states", "MP"]) == 0
    assert state_doc("2026-10-27", "MP")["status"] == "pending_empty"
    assert empty_doc("2026-10-27") == {}
    assert observation_row("2026-10-27") == {}

    # Next scheduled run retries the still-unresolved state/date.
    assert pull_upag_dash.main(["--once", "--states", "MP"]) == 0
    assert len(calls) == 2
    assert state_doc("2026-10-27", "MP")["attempts"] == 2

    # At 18:00 the confirmed-empty date is stored with blank values only.
    assert pull_upag_dash.main(["--once", "--end-of-day", "--states", "MP"]) == 0
    doc = empty_doc("2026-10-27")
    assert state_doc("2026-10-27", "MP")["status"] == "empty"
    assert doc["states"] == {"MP": "empty"}
    assert doc["values"][MP_RETAIL] == ""
    assert doc[MP_RETAIL] == ""
    assert observation_row("2026-10-27") == {}


def test_failed_fetch_is_never_treated_as_empty(tmp_path, monkeypatch):
    seed_history(tmp_path, monkeypatch)
    _isolate_paths(tmp_path, monkeypatch)
    monkeypatch.setattr(pull_upag_dash, "today_ist", lambda: dt.date(2026, 10, 28))
    _stub_fetch(monkeypatch, fail_states={"MP"})
    assert pull_upag_dash.main(["--once", "--end-of-day", "--states", "MP"]) == 1
    assert state_doc("2026-10-27", "MP")["status"] == "failed"
    assert state_doc("2026-10-27", "MP")["last_error"]
    assert empty_doc("2026-10-27") == {}
    assert observation_row("2026-10-27") == {}

    # A later successful fetch fills the same state/date.
    _stub_fetch(monkeypatch, {"MP": [make_row("MP", "27 Oct 2026", "Retail Prices", 2605.0)]})
    assert pull_upag_dash.main(["--once", "--states", "MP"]) == 0
    assert state_doc("2026-10-27", "MP")["status"] == "filled"
    assert observation_row("2026-10-27")[MP_RETAIL] == pytest.approx(2605.0)


def test_state_failure_isolation(tmp_path, monkeypatch):
    seed_history(tmp_path, monkeypatch)
    _isolate_paths(tmp_path, monkeypatch)
    monkeypatch.setattr(pull_upag_dash, "today_ist", lambda: dt.date(2026, 10, 28))
    mp_rows = [make_row("MP", "27 Oct 2026", "Retail Prices", 2605.0)]
    _stub_fetch(monkeypatch, {"MP": mp_rows}, fail_states={"AP"})
    exit_code = pull_upag_dash.main(["--once", "--states", "AP,MP"])
    assert exit_code == 1
    assert observation_row("2026-10-27")[MP_RETAIL] == pytest.approx(2605.0)
    assert state_doc("2026-10-27", "AP")["status"] == "failed"
    db = db_client.get_db(TEST_DB_NAME)
    errors = list(db.ingestion_log.find({"status": "error"}, {"_id": 0, "source": 1}))
    assert any("AP" in e["source"] for e in errors)


def test_startup_recovery_ingests_full_missing_range_without_gapfill(tmp_path, monkeypatch):
    seed_history(tmp_path, monkeypatch, days=3, end="2026-10-24")
    _isolate_paths(tmp_path, monkeypatch)
    monkeypatch.setattr(pull_upag_dash, "today_ist", lambda: dt.date(2026, 10, 28))
    mp_rows = [make_row("MP", f"{day} Oct 2026", "Retail Prices", 2600.0 + day)
               for day in (25, 26, 27)]
    calls: list = []
    _stub_fetch(monkeypatch, {"MP": mp_rows}, calls=calls)
    args = pull_upag_dash.parse_args(["--once", "--recovery", "--states", "MP"])
    summary = pull_upag_dash.run_recovery(args)
    assert summary["status"] == "ok"
    assert summary["window"] == {"from": "2026-10-25", "to": "2026-10-27"}
    assert calls == [("MP", "2026-10-25", "2026-10-27")]
    assert history_store.latest_real_observation_date() == "2026-10-27"
    for day in (25, 26, 27):
        stamp = f"2026-10-{day}"
        assert observation_row(stamp)[MP_RETAIL] == pytest.approx(2600.0 + day)
        assert observation_row(stamp)["source"] == "upag_dash_6h"
        assert state_doc(stamp, "MP")["status"] == "filled"


def test_recovery_confirmed_empty_older_dates_are_recorded(tmp_path, monkeypatch):
    seed_history(tmp_path, monkeypatch, days=3, end="2026-10-24")
    _isolate_paths(tmp_path, monkeypatch)
    monkeypatch.setattr(pull_upag_dash, "today_ist", lambda: dt.date(2026, 10, 28))
    _stub_fetch(monkeypatch, {})  # HTTP 200, no rows for the whole missing range
    args = pull_upag_dash.parse_args(["--once", "--recovery", "--states", "MP"])
    summary = pull_upag_dash.run_recovery(args)
    assert summary["status"] == "ok"
    # Older dates are finalized immediately; yesterday still gets same-day retries.
    assert summary["empty_date_records"] == ["2026-10-25", "2026-10-26"]
    for day in (25, 26):
        stamp = f"2026-10-{day}"
        assert state_doc(stamp, "MP")["status"] == "empty"
        assert empty_doc(stamp)["states"] == {"MP": "empty"}
        assert empty_doc(stamp)[MP_RETAIL] == ""
        assert observation_row(stamp) == {}
    assert state_doc("2026-10-27", "MP")["status"] == "pending_empty"
    assert empty_doc("2026-10-27") == {}
