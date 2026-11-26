"""API contract tests using a fake predictor; no model weights/network needed.

Store: MongoDB backend (test database `onion_forecasting_test`, recreated per test).
"""
from __future__ import annotations
import asyncio
import json
import math
import os
import sys
import threading
from pathlib import Path
from datetime import date, timedelta
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
import auth
import db_client
import history_store
import main


TEST_DB_NAME = "onion_forecasting_test"

# Shared JWT login fixture. The /api/* middleware validates BOTH the token
# signature and the account status in MongoDB, so every client fixture sets
# JWT_SECRET_KEY and seeds this user into the throwaway test database.
TEST_JWT_SECRET = "test-jwt-secret-key-0123456789abcdef0123456789abcdef"
TEST_USER = "testuser"
TEST_PASSWORD = "test-password-123"


def seed_test_user(db) -> None:
    """Insert/refresh the shared test login (fast bcrypt rounds for tests)."""
    auth.ensure_user_indexes(db)
    db["users"].update_one(
        {"username": TEST_USER},
        {"$set": {
            "username": TEST_USER,
            "password_hash": auth.hash_password(TEST_PASSWORD, rounds=4),
            "role": "user",
            "account_type": "human",
            "disabled": False,
            "created_at": "2026-10-01T00:00:00+00:00",
        }},
        upsert=True,
    )


def auth_token() -> str:
    """A valid access token for TEST_USER (needs JWT_SECRET_KEY in the env)."""
    return auth.create_access_token(TEST_USER)


def auth_headers() -> dict[str, str]:
    return {"Authorization": f"Bearer {auth_token()}"}


def isolate_mongodb(monkeypatch) -> None:
    """Point the store at a throwaway test database and purge it."""
    monkeypatch.setenv("MONGO_DB_NAME", TEST_DB_NAME)
    db_client.drop_database_collections(TEST_DB_NAME)


class FixedDate(date):
    @classmethod
    def today(cls):
        return cls(2026, 10, 29)


class FakeChronosPipeline:
    calls = []
    def predict_df(self, df, future_df, id_column, timestamp_column, target,
                   prediction_length, quantile_levels, freq):
        self.calls.append({"columns": list(df.columns), "future_columns": list(future_df.columns),
                           "target": target, "freq": freq})
        recent = float(pd.to_numeric(df[target], errors="coerce").dropna().iloc[-1])
        rows = []
        for i, ts in enumerate(future_df[timestamp_column]):
            median = max(0.0, recent * (1 + (i + 1) * 0.0005))
            rows.append({id_column: future_df[id_column].iloc[i], timestamp_column: ts,
                         "target_name": target, "predictions": median,
                         "0.1": median * .95, "0.5": median, "0.9": median * 1.05})
        return pd.DataFrame(rows)


def client_with_fake(monkeypatch, tmp_path):
    isolate_mongodb(monkeypatch)
    daily_path = tmp_path / "daily_prices.csv"
    daily_rows = []
    for day_index, stamp in enumerate(("2026-10-23", "2026-10-24", "2026-10-25")):
        row = {"date": stamp}
        for state_index, state in enumerate(history_store.STATE_CODES):
            base = 2000 + state_index * 100 + day_index
            row.update({
                f"{state}_retail_rs_kg": base / 100,
                f"{state}_wholesale_rs_kg": (base - 500) / 100,
                f"{state}_mandi_modal_rs_kg": (base - 800) / 100,
                f"{state}_arrival_t_day": 10 + state_index + day_index,
            })
        daily_rows.append(row)
    pd.DataFrame(daily_rows).to_csv(daily_path, index=False)
    monthly_path = tmp_path / "monthly_ap.csv"
    pd.DataFrame([
        {"month_start": "Aug-26", "production_t_month": 52000,
         "consumption_t_month": 69000, "arrival_t_month": 4500},
        {"month_start": "Sep-26", "production_t_month": 53000,
         "consumption_t_month": 70000, "arrival_t_month": 4700},
        {"month_start": "Oct-26", "production_t_month": 54000,
         "consumption_t_month": 71000, "arrival_t_month": 4900},
    ]).to_csv(monthly_path, index=False)
    monkeypatch.setattr(history_store, "DAILY_PRICE_CSV_PATH", daily_path)
    monkeypatch.setattr(history_store, "AP_MONTHLY_CSV_PATH", monthly_path)
    monkeypatch.setattr(main, "get_pipeline", lambda: FakeChronosPipeline())
    monkeypatch.setattr(main, "date", FixedDate)
    monkeypatch.setenv("JWT_SECRET_KEY", TEST_JWT_SECRET)
    # Keep the precompute scheduler out of endpoint tests; scheduler behavior is
    # covered by the dedicated tests that call main._maybe_refresh_precomputed().
    monkeypatch.setenv("PRECOMPUTE_SCHEDULER_ENABLED", "0")
    monkeypatch.setenv("UPAG_DASH_ENABLED", "0")
    # The startup event runs a prewarm thread off-test. Keep that thread from
    # writing backtest rows after the test's path monkeypatches unwind, which
    # otherwise leaks real-CSV rows into later tests sharing the test database.
    monkeypatch.setattr(main, "PRECOMPUTE_SCHEDULER_ENABLED", False)
    monkeypatch.setattr(main, "_maybe_refresh_backtest", lambda: None)
    main._PREDICTION_CACHE.clear()
    FakeChronosPipeline.calls = []
    # Test login account for the JWT middleware (see seed_test_user above).
    seed_test_user(db_client.get_db(TEST_DB_NAME))
    # Static Avaghana snapshot (three history rows + one ignored Methodology doc;
    # three median-only forecast rows right after the last history day).
    db = db_client.get_db(TEST_DB_NAME)
    db["Avaghana_AP_Retail_Dataset"].insert_many([
        {"Date": "2026-10-23", "AP_Avaghana_Retail_State_Average": 40.0,
         "Districts_Contributing": 25, "District_Coverage_Percent": 96.2,
         "Coverage_Status": "GOOD (21-26 districts)", "source_sheet": "State Daily Output"},
        {"Date": "2026-10-24", "AP_Avaghana_Retail_State_Average": 40.5,
         "Districts_Contributing": 26, "District_Coverage_Percent": 100.0,
         "Coverage_Status": "GOOD (21-26 districts)", "source_sheet": "State Daily Output"},
        {"Date": "2026-10-25", "AP_Avaghana_Retail_State_Average": 41.0,
         "Districts_Contributing": 26, "District_Coverage_Percent": 98.1,
         "Coverage_Status": "GOOD (21-26 districts)", "source_sheet": "State Daily Output"},
        {"Date": "2026-10-25", "Krishna": 39.9, "source_sheet": "District Daily Input"},
        {"Metric": "Districts", "Value": 26, "source_sheet": "Methodology"},
    ])
    db["AVAGHANA_AP_FORECAST"].insert_many([
        {"Date": f"2026-10-{day:02d}", "Retail": 41.0 + (day - 25) * 0.2}
        for day in (26, 27, 28)
    ])
    main._avaghana_cache_clear()
    return TestClient(main.app)


def test_long_forecast_routes_run_outside_the_async_event_loop():
    assert not asyncio.iscoroutinefunction(main.ap_retail_graph)
    assert not asyncio.iscoroutinefunction(main.state_comparison_graph)


def test_graph_dataset_sync_batches_upserts(monkeypatch, tmp_path):
    class FakeCollection:
        def __init__(self):
            self.bulk_calls = []

        def bulk_write(self, operations, ordered=True):
            self.bulk_calls.append((operations, ordered))

    class FakeSyncState:
        def find_one(self, query):
            return None

        def update_one(self, query, update, upsert=False):
            self.updated = (query, update, upsert)

    class FakeDatabase:
        name = "test"

        def __init__(self):
            self.graph_dataset_sync_state = FakeSyncState()
            self.collection = FakeCollection()

        def __getitem__(self, name):
            assert name == "daily_price_observations"
            return self.collection

    db = FakeDatabase()
    monkeypatch.setattr(history_store, "get_db", lambda: db)
    monkeypatch.setattr(history_store, "ensure_indexes", lambda _db: None)
    source = tmp_path / "daily.csv"
    source.write_text("timestamp,value\n", encoding="utf-8")
    frame = pd.DataFrame({
        "timestamp": pd.to_datetime(["2026-10-24", "2026-10-25"]),
        "value": [10.0, 11.0],
    })

    history_store._sync_graph_dataset(
        "daily_prices", source, "daily_price_observations", frame, "timestamp")

    assert len(db.collection.bulk_calls) == 1
    operations, ordered = db.collection.bulk_calls[0]
    assert len(operations) == 2
    assert ordered is False
    assert db.graph_dataset_sync_state.updated[2] is True


def test_api_requires_bearer_token(monkeypatch, tmp_path):
    client = client_with_fake(monkeypatch, tmp_path)
    assert client.get("/api/ingestion/status").status_code == 401
    assert client.get("/api/ingestion/status", headers={"Authorization": "Bearer wrong"}).status_code == 401

    response = client.get(
        "/api/ingestion/status",
        headers=auth_headers(),
    )
    assert response.status_code == 200


def test_api_rejects_malformed_authorization_without_server_error(monkeypatch, tmp_path):
    client = client_with_fake(monkeypatch, tmp_path)

    response = client.get(
        "/api/ingestion/status",
        headers={"Authorization": "BearerTokenWithoutSeparator"},
    )

    assert response.status_code == 401


def test_api_fails_closed_without_jwt_secret(monkeypatch, tmp_path):
    client = client_with_fake(monkeypatch, tmp_path)
    headers = auth_headers()  # mint the token while the secret is configured
    monkeypatch.delenv("JWT_SECRET_KEY")

    response = client.get(
        "/api/ingestion/status",
        headers=headers,
    )
    assert response.status_code == 503


def test_api_cors_preflight_does_not_require_bearer_token(monkeypatch, tmp_path):
    client = client_with_fake(monkeypatch, tmp_path)
    response = client.options(
        "/api/ingestion/status",
        headers={
            "Origin": "http://localhost:3000",
            "Access-Control-Request-Method": "GET",
            "Access-Control-Request-Headers": "authorization",
        },
    )
    assert response.status_code == 200
    # The allow-origin echo depends on the deployment's CORS_ORIGINS config:
    # a wildcard entry answers "*", explicit origins are echoed back verbatim.
    configured = [x.strip() for x in os.getenv(
        "CORS_ORIGINS", "*").split(",") if x.strip()]
    expected = "*" if "*" in configured else "http://localhost:3000"
    assert response.headers["access-control-allow-origin"] == expected


# ---------------------------------------------------------------------------
# JWT logins (/api/auth/*)
# ---------------------------------------------------------------------------

def test_login_issues_tokens_that_authorize_api_calls(monkeypatch, tmp_path):
    client = client_with_fake(monkeypatch, tmp_path)
    response = client.post(
        "/api/auth/login",
        json={"username": TEST_USER, "password": TEST_PASSWORD},
    )
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["token_type"] == "bearer"
    assert body["access_token"] and body["refresh_token"]
    assert body["username"] == TEST_USER

    authorized = client.get(
        "/api/ingestion/status",
        headers={"Authorization": f"Bearer {body['access_token']}"},
    )
    assert authorized.status_code == 200


def test_login_rejects_wrong_password_and_unknown_user(monkeypatch, tmp_path):
    client = client_with_fake(monkeypatch, tmp_path)
    wrong_password = client.post(
        "/api/auth/login", json={"username": TEST_USER, "password": "nope"})
    assert wrong_password.status_code == 401
    unknown_user = client.post(
        "/api/auth/login", json={"username": "who-is-this", "password": "whatever"})
    assert unknown_user.status_code == 401


def test_login_rejects_disabled_accounts_and_revokes_live_tokens(monkeypatch, tmp_path):
    client = client_with_fake(monkeypatch, tmp_path)
    headers = auth_headers()  # a still-valid token minted while enabled
    db = db_client.get_db(TEST_DB_NAME)
    db["users"].update_one({"username": TEST_USER}, {"$set": {"disabled": True}})

    login = client.post(
        "/api/auth/login", json={"username": TEST_USER, "password": TEST_PASSWORD})
    assert login.status_code == 403
    # Disabling an account revokes even previously issued, unexpired tokens.
    revoked = client.get("/api/ingestion/status", headers=headers)
    assert revoked.status_code == 401
    assert "disabled" in revoked.json()["detail"]


def test_expired_access_token_is_rejected(monkeypatch, tmp_path):
    client = client_with_fake(monkeypatch, tmp_path)
    expired = auth.create_access_token(TEST_USER, expires_delta=timedelta(seconds=-10))
    response = client.get(
        "/api/ingestion/status", headers={"Authorization": f"Bearer {expired}"})
    assert response.status_code == 401
    assert "expired" in response.json()["detail"].lower()


def test_tampered_token_signature_is_rejected(monkeypatch, tmp_path):
    client = client_with_fake(monkeypatch, tmp_path)
    token = auth.create_access_token(TEST_USER)[:-6] + "aaaaaa"
    response = client.get(
        "/api/ingestion/status", headers={"Authorization": f"Bearer {token}"})
    assert response.status_code == 401


def test_access_token_cannot_be_used_as_refresh_token(monkeypatch, tmp_path):
    client = client_with_fake(monkeypatch, tmp_path)
    access = auth.create_access_token(TEST_USER)
    response = client.post("/api/auth/refresh", json={"refresh_token": access})
    assert response.status_code == 401


def test_refresh_issues_a_new_usable_token_pair(monkeypatch, tmp_path):
    client = client_with_fake(monkeypatch, tmp_path)
    login = client.post(
        "/api/auth/login",
        json={"username": TEST_USER, "password": TEST_PASSWORD},
    ).json()
    refreshed = client.post(
        "/api/auth/refresh", json={"refresh_token": login["refresh_token"]})
    assert refreshed.status_code == 200, refreshed.text
    pair = refreshed.json()
    assert pair["access_token"] != login["access_token"]
    authorized = client.get(
        "/api/ingestion/status",
        headers={"Authorization": f"Bearer {pair['access_token']}"},
    )
    assert authorized.status_code == 200


def test_refresh_rejects_expired_and_malformed_refresh_tokens(monkeypatch, tmp_path):
    client = client_with_fake(monkeypatch, tmp_path)
    expired = auth.create_refresh_token(TEST_USER, expires_delta=timedelta(seconds=-10))
    assert client.post(
        "/api/auth/refresh", json={"refresh_token": expired}).status_code == 401
    assert client.post(
        "/api/auth/refresh", json={"refresh_token": "not-a-jwt"}).status_code == 401


def test_auth_me_returns_claims_of_the_bearer_token(monkeypatch, tmp_path):
    client = client_with_fake(monkeypatch, tmp_path)
    me = client.get("/api/auth/me", headers=auth_headers())
    assert me.status_code == 200
    assert me.json()["username"] == TEST_USER


def test_login_and_refresh_stay_reachable_without_any_token(monkeypatch, tmp_path):
    """The two public /api/* routes must not require a prior token."""
    client = client_with_fake(monkeypatch, tmp_path)
    # 401/403/422 would mean the middleware gated them; a JSON body means they ran.
    assert client.post("/api/auth/login", json={}).status_code == 422
    assert client.post("/api/auth/refresh", json={}).status_code == 422


def test_sync_csv_keeps_its_own_ingestion_key_exemption(monkeypatch, tmp_path):
    """sync-csv stays outside the JWT middleware (X-Ingestion-Key, unchanged)."""
    client = client_with_fake(monkeypatch, tmp_path)
    monkeypatch.setenv("INGESTION_API_KEY", "test-ingestion-key")
    no_jwt = client.post("/api/ingestion/sync-csv?filename=whatever.csv")
    assert no_jwt.status_code == 401
    # The rejection comes from the endpoint's own key check, not the middleware.
    assert "X-Ingestion-Key" in no_jwt.json()["detail"]


def test_graph1_retail_uses_only_requested_context_and_converts_forecast(monkeypatch, tmp_path):
    client = client_with_fake(monkeypatch, tmp_path)
    response = client.get(
        "/api/graphs/ap-retail?price_types=retail&start_date=2026-10-27&end_date=2026-11-02",
        headers=auth_headers(),
    )
    assert response.status_code == 200, response.text
    body = response.json()
    assert len(body["forecast"]) == 5
    assert body["forecast"][0]["date"] == "2026-10-29"
    assert body["forecast"][-1]["date"] == "2026-11-02"
    assert body["unit"] == "INR/kg"
    assert body["threshold_rs_kg"] == 44.0
    assert body["price_types"] == ["retail"]
    assert body["model_history_rows"] == 3
    assert body["requested_end_date"] == "2026-11-02"
    assert body["visible_end_date"] == "2026-11-02"
    assert body["actual_end_date"] == "2026-10-29"
    assert body["forecast_end_date"] == "2026-11-02"
    # Retail target context uses only AP retail, wholesale, mandi modal and
    # arrivals, plus the 8 deterministic yearly Fourier harmonics added inside
    # _run_target (seasonality is computed, never read from the store).
    retail_calls = [c for c in FakeChronosPipeline.calls if c["target"] == "AP_retail_rs_per_metric_quintal"]
    assert len(retail_calls) == 1
    assert set(retail_calls[0]["columns"]) == {
        "item_id", "timestamp", "AP_retail_rs_per_metric_quintal",
        "AP_wholesale_rs_per_metric_quintal", "AP_mandi_modal_rs_per_metric_quintal",
        "AP_arrival_metric_quintal",
        *main.SEASONALITY_COLS,
    }
    # Forecast median is converted from ₹/metric quintal to ₹/kg.
    assert body["forecast"][0]["predicted_price_rs_kg"] < 100
    # Any AP request persists the ONE canonical grid: every AP price type for
    # the full road (shared by Graph 1 and Graph 2's AP portion).
    assert body["saved_to_sqlite"]["saved_values"] == 3 * main.PRECOMPUTE_HORIZON_DAYS
    override = client.get(
        "/api/graphs/ap-retail?price_types=retail&start_date=2026-10-27&end_date=2026-11-02&threshold_rs_kg=50",
        headers=auth_headers(),
    )
    assert override.status_code == 200, override.text
    assert override.json()["threshold_rs_kg"] == 50.0
    latest = client.get(
        "/api/forecasts/latest?graph_code=graph1_ap_prices",
        headers=auth_headers(),
    ).json()["forecast"]
    assert latest is not None and latest["forecast_values"][0]["unit"] == "INR/kg"


def test_graph1_confidence_score_is_present_bounded_and_monotone(monkeypatch, tmp_path):
    client = client_with_fake(monkeypatch, tmp_path)
    response = client.get(
        "/api/graphs/ap-retail?price_types=retail,wholesale&start_date=2026-10-27&end_date=2026-11-29",
        headers=auth_headers(),
    )

    assert response.status_code == 200, response.text
    rows = response.json()["forecast"]
    assert len(rows) == 64
    for price_type in ("retail", "wholesale"):
        scores = [row["confidence_score"] for row in rows if row["price_type"] == price_type]
        assert len(scores) == 32
        assert all(0.0 <= score <= 100.0 for score in scores)
        # Cumulative minimum: the score never increases with the forecast horizon.
        assert all(earlier >= later for earlier, later in zip(scores, scores[1:]))


def test_new_graph_datasets_are_loaded_into_mongodb(monkeypatch, tmp_path):
    client_with_fake(monkeypatch, tmp_path)

    daily = history_store.load_daily_price_history()
    monthly = history_store.load_ap_monthly_history()

    assert len(daily) == 3
    assert daily["timestamp"].max().date().isoformat() == "2026-10-25"
    assert daily.iloc[0]["AP_retail_rs_per_metric_quintal"] == 2000
    assert daily.iloc[0]["AP_arrival_metric_quintal"] == 100
    assert len(monthly) == 3
    assert monthly.iloc[-1]["month_start"].date().isoformat() == "2026-10-01"
    assert monthly.iloc[-1]["production_t_month"] == 54000

    db = db_client.get_db(TEST_DB_NAME)
    daily_count = db["daily_price_observations"].count_documents({})
    monthly_count = db["ap_monthly_observations"].count_documents({})
    assert daily_count == 3
    assert monthly_count == 3


def test_monthly_history_normalizes_price_aliases_from_mongodb(monkeypatch, tmp_path):
    client_with_fake(monkeypatch, tmp_path)
    history_store.load_ap_monthly_history()

    db = db_client.get_db(TEST_DB_NAME)
    db["ap_monthly_observations"].update_many(
        {},
        {"$set": {
            "AP_avg_retail_price_rs_kg": 2.5,
            "AP_avg_wholesale_price_rs_kg": 2.0,
            "AP_avg_mandi_modal_rs_kg": 1.8,
        }},
    )

    monthly = history_store.load_ap_monthly_history()

    assert monthly["retail_price_rs_kg"].tolist() == [2.5, 2.5, 2.5]
    assert monthly["wholesale_price_rs_kg"].tolist() == [2.0, 2.0, 2.0]
    assert monthly["mandi_price_rs_kg"].tolist() == [1.8, 1.8, 1.8]


def test_monthly_retail_history_reads_only_monthly_retail_collection(monkeypatch, tmp_path):
    documents = [{
        "month_start": f"2026-{month:02d}-01",
        "production_t_month": 52000 + month,
        "consumption_t_month": 69000 + month,
        "arrival_t_month": 4500 + month,
        "AP_avg_retail_price_rs_kg": 2.5 + month / 100,
        "AP_avg_wholesale_price_rs_kg": 2.0 + month / 100,
        "AP_avg_mandi_modal_rs_kg": 1.8 + month / 100,
    } for month in (8, 9, 10)]

    class MonthlyRetailCollection:
        def find(self, query, projection):
            assert query == {}
            assert projection == {"_id": 0}
            return documents

    class MongoDatabase:
        def __getitem__(self, collection_name):
            assert collection_name == "Monthly retail"
            return MonthlyRetailCollection()

    monkeypatch.setattr(history_store, "get_db", lambda: MongoDatabase())
    monkeypatch.setattr(history_store, "AP_MONTHLY_CSV_PATH", tmp_path / "does_not_exist.csv")

    monthly = history_store.load_monthly_retail_history()

    assert len(monthly) == 3
    assert monthly.iloc[-1]["retail_price_rs_kg"] == 2.6
    assert monthly.iloc[-1]["wholesale_price_rs_kg"] == 2.1
    assert round(monthly.iloc[-1]["mandi_price_rs_kg"], 1) == 1.9


def test_graph4_accepts_price_aliases_and_defaults_end_date(monkeypatch):
    monthly = history_store.normalize_ap_monthly_frame(pd.DataFrame([
        {"month_start": "Aug-26", "production_t_month": 52000,
         "consumption_t_month": 69000, "arrival_t_month": 4500,
         "AP_avg_retail_price_rs_kg": 2.5,
         "AP_avg_wholesale_price_rs_kg": 2.0,
         "AP_avg_mandi_modal_rs_kg": 1.8},
        {"month_start": "Sep-26", "production_t_month": 53000,
         "consumption_t_month": 70000, "arrival_t_month": 4700,
         "AP_avg_retail_price_rs_kg": 2.6,
         "AP_avg_wholesale_price_rs_kg": 2.1,
         "AP_avg_mandi_modal_rs_kg": 1.9},
        {"month_start": "Oct-26", "production_t_month": 54000,
         "consumption_t_month": 71000, "arrival_t_month": 4900,
         "AP_avg_retail_price_rs_kg": 2.7,
         "AP_avg_wholesale_price_rs_kg": 2.2,
         "AP_avg_mandi_modal_rs_kg": 2.0},
    ]))
    monkeypatch.setattr(main, "get_monthly_retail_data", lambda: monthly.copy())
    monkeypatch.setattr(main, "get_pipeline", lambda: FakeChronosPipeline())
    monkeypatch.setattr(main, "date", FixedDate)
    monkeypatch.setattr(main, "PRECOMPUTE_SCHEDULER_ENABLED", False)
    monkeypatch.setattr(
        main,
        "save_forecast_run",
        lambda *args: {
            "run_id": "test-run",
            "generated_at": "2026-10-29T00:00:00Z",
            "saved_values": len(args[4]),
            "graph_code": args[0],
        },
    )
    monkeypatch.setenv("JWT_SECRET_KEY", TEST_JWT_SECRET)
    # The handler is fully patched, but the JWT middleware still checks account
    # status in MongoDB — point it at the throwaway test database and seed the
    # shared login there.
    monkeypatch.setenv("MONGO_DB_NAME", TEST_DB_NAME)
    seed_test_user(db_client.get_db(TEST_DB_NAME))
    main._PREDICTION_CACHE.clear()
    FakeChronosPipeline.calls = []
    client = TestClient(main.app)

    response = client.get(
        "/api/graphs/monthly-retail?states=AP&start_date=2025-11-04"
        "&features=wholesale,mandi,consumption",
        headers=auth_headers(),
    )

    assert response.status_code == 200, response.text
    body = response.json()
    assert body["requested_end_date"] == "2027-03-30"
    assert body["price_forecast"]
    assert body["context_logic"]["wholesale"] == "wholesale_price_rs_kg"
    assert body["selected_features"] == ["wholesale", "mandi", "consumption"]
    retail_call = next(call for call in FakeChronosPipeline.calls
                       if call["target"] == "retail_price_rs_kg")
    assert "consumption_t_month" in retail_call["columns"]
    assert "consumption_t_month" in retail_call["future_columns"]


def test_dash_ingestion_updates_survive_graph_dataset_reload(monkeypatch, tmp_path):
    client_with_fake(monkeypatch, tmp_path)
    history_store.load_daily_price_history()
    history_store.load_ap_monthly_history()

    result = history_store.upsert_dash_graph_observations({
        "2026-10-26": {
            history_store.PRICE_COLUMNS["AP"]["retail"]: 4100.0,
            history_store.QUANTITY_COLUMNS["AP"]["arrival"]: 130.0,
        },
    })

    daily = history_store.load_daily_price_history()
    monthly = history_store.load_ap_monthly_history()
    latest_daily = daily.loc[daily["timestamp"] == pd.Timestamp("2026-10-26")].iloc[0]
    october = monthly.loc[monthly["month_start"] == pd.Timestamp("2026-10-01")].iloc[0]
    assert result["rows_inserted"] == 1
    assert latest_daily["AP_retail_rs_per_metric_quintal"] == 4100.0
    assert latest_daily["AP_arrival_metric_quintal"] == 130.0
    assert october["production_t_month"] == 54000
    assert october["arrival_t_month"] == 46.0


def test_graph1_two_month_forecast_is_within_limit_with_current_history(monkeypatch, tmp_path):
    client = client_with_fake(monkeypatch, tmp_path)
    response = client.get(
        "/api/graphs/ap-retail?price_types=wholesale&start_date=2026-10-29&end_date=2026-12-29",
        headers=auth_headers(),
    )

    assert response.status_code == 200, response.text
    body = response.json()
    assert body["last_observation_date"] == "2026-10-25"
    assert body["horizon_days"] == 65
    assert len(body["forecast"]) == 62
    assert body["forecast"][0]["date"] == "2026-10-29"
    assert body["forecast"][-1]["date"] == "2026-12-29"
    assert not any("180-day limit" in warning for warning in body["warnings"])


def test_graph1_reported_url_dates_use_current_daily_dataset(monkeypatch, tmp_path):
    client = client_with_fake(monkeypatch, tmp_path)
    response = client.get(
        "/api/graphs/ap-retail?start_date=2026-09-29&end_date=2026-11-29&price_types=retail,wholesale,mandi_modal",
        headers=auth_headers(),
    )

    assert response.status_code == 200, response.text
    body = response.json()
    assert body["last_observation_date"] == "2026-10-25"
    assert body["horizon_days"] == 35
    assert body["forecast_start_date"] == "2026-10-29"
    assert body["forecast_end_date"] == "2026-11-29"
    assert body["historical"]
    assert len(body["forecast"]) == 32 * 3
    # The canonical full-road run (all 3 AP types × 180 days) backs the slice.
    assert body["saved_to_sqlite"]["saved_values"] == 3 * main.PRECOMPUTE_HORIZON_DAYS


def test_graph1_over_limit_request_returns_maximum_forecast(monkeypatch, tmp_path):
    client = client_with_fake(monkeypatch, tmp_path)
    history = main.get_data().copy()
    history["timestamp"] = pd.to_datetime(history["timestamp"]) - pd.Timedelta(days=150)
    monkeypatch.setattr(main, "get_data", lambda: history)

    response = client.get(
        "/api/graphs/ap-retail?price_types=wholesale&start_date=2026-10-29&end_date=2026-12-29",
        headers=auth_headers(),
    )

    assert response.status_code == 200, response.text
    body = response.json()
    assert body["horizon_days"] == 180
    assert body["forecast_truncated"] is True
    assert body["forecast_limit_date"] == "2026-11-24"
    assert body["forecast_end_date"] == "2026-11-24"
    assert body["forecast"][-1]["date"] == "2026-11-24"
    assert body["requested_end_date"] == "2026-12-29"
    assert any("maximum supported date" in warning for warning in body["warnings"])


def test_graph1_all_three_price_series(monkeypatch, tmp_path):
    client = client_with_fake(monkeypatch, tmp_path)
    response = client.get(
        "/api/graphs/ap-retail?price_types=retail,wholesale,mandi_modal&start_date=2026-10-27&end_date=2027-01-24",
        headers=auth_headers(),
    )
    assert response.status_code == 200, response.text
    body = response.json()
    assert len(body["forecast"]) == 264
    assert set(body["price_types"]) == {"retail", "wholesale", "mandi_modal"}
    # Slice from the one canonical full-road AP grid, not a bespoke run.
    assert body["saved_to_sqlite"]["saved_values"] == 3 * main.PRECOMPUTE_HORIZON_DAYS
    expected_contexts = {
        "AP_wholesale_rs_per_metric_quintal": {
            "item_id", "timestamp", "AP_wholesale_rs_per_metric_quintal",
            "AP_mandi_modal_rs_per_metric_quintal", "AP_arrival_metric_quintal",
        },
        "AP_mandi_modal_rs_per_metric_quintal": {
            "item_id", "timestamp", "AP_mandi_modal_rs_per_metric_quintal",
            "AP_arrival_metric_quintal",
        },
    }
    for target, expected in expected_contexts.items():
        target_call = next(
            call for call in FakeChronosPipeline.calls
            if call["target"] == target and "AP_arrival_metric_quintal" in call["columns"]
        )
        assert set(target_call["columns"]) == expected


def test_graph2_only_selected_states_and_series(monkeypatch, tmp_path):
    client = client_with_fake(monkeypatch, tmp_path)
    response = client.get(
        "/api/graphs/state-comparison?states=KA,MP&price_types=retail,wholesale,mandi_modal&start_date=2026-10-27&end_date=2026-11-09",
        headers=auth_headers(),
    )
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["selected_states"] == ["KA", "MP"]
    assert body["threshold_rs_kg"] == 44.0
    assert {r["state"] for r in body["forecast"]} == {"KA", "MP"}
    assert {r["price_type"] for r in body["forecast"]} == {"retail", "wholesale", "mandi_modal"}
    assert len(body["forecast"]) == 12 * 2 * 3
    assert body["saved_to_sqlite"]["saved_values"] == 72
    assert body["requested_end_date"] == "2026-11-09"
    assert body["visible_end_date"] == "2026-11-09"
    assert body["actual_end_date"] == "2026-10-29"
    assert body["forecast_end_date"] == "2026-11-09"
    ka_retail = next(
        call for call in FakeChronosPipeline.calls
        if call["target"] == "KA_retail_rs_per_metric_quintal"
    )
    assert set(ka_retail["columns"]) == {
        "item_id", "timestamp", "KA_retail_rs_per_metric_quintal",
        "KA_wholesale_rs_per_metric_quintal", "KA_mandi_modal_rs_per_metric_quintal",
        "KA_arrival_metric_quintal",
        *main.SEASONALITY_COLS,
    }
    assert not any(column.startswith(("AP_", "MP_", "MH_")) for column in ka_retail["columns"])
    override = client.get(
        "/api/graphs/state-comparison?states=KA&price_types=retail&start_date=2026-10-27&end_date=2026-11-09&threshold_rs_kg=50",
        headers=auth_headers(),
    )
    assert override.status_code == 200, override.text
    assert override.json()["threshold_rs_kg"] == 50.0


def test_graph2_filters_forecast_to_requested_start_date(monkeypatch, tmp_path):
    client = client_with_fake(monkeypatch, tmp_path)
    response = client.get(
        "/api/graphs/state-comparison?states=KA&price_types=wholesale&start_date=2026-10-29&end_date=2026-11-09",
        headers=auth_headers(),
    )

    assert response.status_code == 200, response.text
    body = response.json()
    assert body["forecast"][0]["date"] == "2026-10-29"
    assert body["forecast"][-1]["date"] == "2026-11-09"
    assert len(body["forecast"]) == 12
    assert body["visible_start_date"] == "2026-10-29"
    assert body["visible_end_date"] == "2026-11-09"
    assert body["actual_end_date"] == "2026-10-29"
    assert body["saved_to_sqlite"]["saved_values"] == 12


def test_graph3_supply_consumption_and_shortfall(monkeypatch, tmp_path):
    client = client_with_fake(monkeypatch, tmp_path)
    response = client.get(
        "/api/graphs/supply-balance?states=AP&start_date=2026-10-27&end_date=2026-11-02",
        headers=auth_headers(),
    )
    assert response.status_code == 200, response.text
    body = response.json()
    assert len(body["quantity_forecast"]) == 3
    assert {r["metric"] for r in body["quantity_forecast"]} == {
        "consumption", "arrival", "production"
    }
    assert len(body["balance_forecast"]) == 1
    assert body["balance_formula"] == "consumption - (arrival + production)"
    assert body["quantity_unit"] == "tonnes/month"
    assert body["saved_to_sqlite"]["saved_values"] == 4
    assert {call["target"] for call in FakeChronosPipeline.calls} == {
        "production_t_month", "consumption_t_month", "arrival_t_month"
    }
    assert all(call["freq"] == "MS" for call in FakeChronosPipeline.calls)
    assert all(
        set(call["columns"]) == {"item_id", "timestamp", call["target"]}
        for call in FakeChronosPipeline.calls
    )
    assert body["balance_forecast"][0]["shortfall_p50_tonnes_month"] == round(
        next(row["predicted_quantity_tonnes_month"] for row in body["quantity_forecast"] if row["metric"] == "consumption")
        - next(row["predicted_quantity_tonnes_month"] for row in body["quantity_forecast"] if row["metric"] == "arrival")
        - next(row["predicted_quantity_tonnes_month"] for row in body["quantity_forecast"] if row["metric"] == "production"),
        4,
    )


def test_graph3_is_ap_only_and_returns_maximum_monthly_forecast(monkeypatch, tmp_path):
    client = client_with_fake(monkeypatch, tmp_path)
    headers = auth_headers()
    unsupported = client.get(
        "/api/graphs/supply-balance?states=KA&start_date=2026-10-01&end_date=2026-11-02",
        headers=headers,
    )
    assert unsupported.status_code == 422

    too_far = client.get(
        "/api/graphs/supply-balance?states=AP&start_date=2026-10-01&end_date=2027-04-15",
        headers=headers,
    )
    assert too_far.status_code == 200, too_far.text
    body = too_far.json()
    assert body["horizon_days"] == 180
    assert body["forecast_truncated"] is True
    assert body["requested_end_date"] == "2027-04-15"
    assert body["forecast_limit_date"] == "2027-03-30"
    assert body["forecast_end_date"] == "2027-03-01"
    assert len(body["balance_forecast"]) == 5
    assert any("maximum supported date" in warning for warning in body["warnings"])


def test_graph2_year_request_returns_maximum_forecast_for_each_state(monkeypatch, tmp_path):
    client = client_with_fake(monkeypatch, tmp_path)
    response = client.get(
        "/api/graphs/state-comparison?states=AP,KA,MH,MP&price_types=retail&start_date=2026-04-30&end_date=2027-04-30",
        headers=auth_headers(),
    )

    assert response.status_code == 200, response.text
    body = response.json()
    assert body["last_observation_date"] == "2026-10-25"
    assert body["horizon_days"] == 180
    assert body["forecast_truncated"] is True
    assert body["forecast_limit_date"] == "2027-04-23"
    assert body["forecast_end_date"] == "2027-04-23"
    assert len(body["forecast"]) == 177 * 4
    assert {row["state"] for row in body["forecast"]} == {"AP", "KA", "MH", "MP"}
    assert body["requested_end_date"] == "2027-04-30"
    assert any("maximum supported date" in warning for warning in body["warnings"])


def test_graph1_and_graph2_split_actuals_and_forecasts_at_today(monkeypatch, tmp_path):
    client = client_with_fake(monkeypatch, tmp_path)
    headers = auth_headers()
    requests = [
        (
            "/api/graphs/ap-retail?price_types=retail&start_date=2026-10-01&end_date=2026-11-02",
            "forecast",
        ),
        (
            "/api/graphs/state-comparison?states=AP&price_types=retail&start_date=2026-10-01&end_date=2026-11-09",
            "forecast",
        ),
    ]

    for path, forecast_field in requests[:2]:
        response = client.get(path, headers=headers)
        assert response.status_code == 200, response.text
        body = response.json()
        expected_end_date = "2026-11-02" if "ap-retail" in path else "2026-11-09"
        assert body["requested_end_date"] == expected_end_date
        assert body["visible_end_date"] == expected_end_date
        assert body["actual_end_date"] == "2026-10-29"
        assert min(row["date"] for row in body[forecast_field]) == "2026-10-29"
        assert max(row["date"] for row in body[forecast_field]) == expected_end_date

def test_graph_returns_historical_only_when_no_future_days_remain(monkeypatch, tmp_path):
    client = client_with_fake(monkeypatch, tmp_path)
    response = client.get(
        "/api/graphs/ap-retail?price_types=wholesale&start_date=2026-10-01&end_date=2026-10-25",
        headers=auth_headers(),
    )

    assert response.status_code == 200, response.text
    body = response.json()
    assert body["horizon_days"] == 0
    assert body["forecast"] == []
    assert body["historical"]
    assert body["saved_to_sqlite"] is None
    assert FakeChronosPipeline.calls == []


def test_forecast_saved_runs_endpoint(monkeypatch, tmp_path):
    client = client_with_fake(monkeypatch, tmp_path)
    response = client.get(
        "/api/graphs/ap-retail?price_types=wholesale&start_date=2026-10-27&end_date=2026-11-02",
        headers=auth_headers(),
    )
    assert response.status_code == 200
    runs = client.get(
        "/api/forecasts/runs",
        headers=auth_headers(),
    ).json()["runs"]
    assert len(runs) >= 1
    assert runs[0]["graph_code"] == "graph1_ap_prices"


def test_saving_forecasts_keeps_three_latest_runs_per_graph(monkeypatch, tmp_path):
    client_with_fake(monkeypatch, tmp_path)
    db = db_client.get_db(TEST_DB_NAME)
    saved_run_ids = {"graph_a": [], "graph_b": []}
    for graph_code in saved_run_ids:
        for day in range(4):
            saved = history_store.save_forecast_run(
                graph_code, 1, "2026-10-25", f"context-{day}",
                [{"state_code": "AP", "target_key": "retail",
                  "forecast_date": f"2026-10-{26 + day:02d}",
                  "p10": 1.0, "p50": 2.0, "p90": 3.0, "unit": "INR/kg"}],
                "test-model",
            )
            saved_run_ids[graph_code].append(saved["run_id"])

    for graph_code, run_ids in saved_run_ids.items():
        retained = list(db["forecast_runs"].find({"graph_code": graph_code}))
        retained_ids = {run["run_id"] for run in retained}
        assert retained_ids == set(run_ids[-3:])
        assert db["forecast_values"].count_documents({"run_id": {"$in": run_ids}}) == 3


def test_invalid_horizon_rejected(monkeypatch, tmp_path):
    client = client_with_fake(monkeypatch, tmp_path)
    response = client.get(
        "/api/graphs/ap-retail?horizon_days=10",
        headers=auth_headers(),
    )
    assert response.status_code == 422


def test_graph1_serves_precomputed_run_from_mongodb(monkeypatch, tmp_path):
    client = client_with_fake(monkeypatch, tmp_path)
    headers = auth_headers()
    # First request: DB has no run yet → on-demand fallback computes and persists.
    first = client.get(
        "/api/graphs/ap-retail?price_types=retail&start_date=2026-10-29&end_date=2026-11-02",
        headers=headers,
    )
    assert first.status_code == 200, first.text
    assert first.json()["saved_to_sqlite"]["run_id"] == 1
    calls_after_first = list(FakeChronosPipeline.calls)
    # Second identical request: the fresh stored run covers it, so it must be
    # served from MongoDB with zero additional model calls and identical rows.
    second = client.get(
        "/api/graphs/ap-retail?price_types=retail&start_date=2026-10-29&end_date=2026-11-02",
        headers=headers,
    )
    assert second.status_code == 200, second.text
    body = second.json()
    assert FakeChronosPipeline.calls == calls_after_first
    assert body["forecast"] == first.json()["forecast"]
    assert body["saved_to_sqlite"]["run_id"] == 1
    served_meta = body["saved_to_sqlite"]
    assert served_meta["graph_code"] == "graph1_ap_prices"
    assert served_meta["saved_values"] == 3 * main.PRECOMPUTE_HORIZON_DAYS


def test_graph1_serves_wider_windows_from_the_canonical_grid(monkeypatch, tmp_path):
    """The canonical road spans the full horizon, so a wider window never forks
    a second, potentially divergent AP run — it is sliced from the same run."""
    client = client_with_fake(monkeypatch, tmp_path)
    headers = auth_headers()
    narrow = client.get(
        "/api/graphs/ap-retail?price_types=retail&start_date=2026-10-29&end_date=2026-11-02",
        headers=headers,
    )
    assert narrow.status_code == 200
    assert narrow.json()["saved_to_sqlite"]["run_id"] == 1
    calls_before = list(FakeChronosPipeline.calls)
    # The stored canonical run already covers the wider window: it is served
    # with zero additional model calls and no new run is created.
    wider = client.get(
        "/api/graphs/ap-retail?price_types=retail&start_date=2026-10-29&end_date=2026-11-09",
        headers=headers,
    )
    assert wider.status_code == 200, wider.text
    assert FakeChronosPipeline.calls == calls_before
    body = wider.json()
    assert body["saved_to_sqlite"]["run_id"] == 1
    assert len(body["forecast"]) == 12


def test_graph1_serves_stale_run_until_scheduler_refreshes_it(monkeypatch, tmp_path):
    client = client_with_fake(monkeypatch, tmp_path)
    headers = auth_headers()
    first = client.get(
        "/api/graphs/ap-retail?price_types=retail&start_date=2026-10-29&end_date=2026-11-02",
        headers=headers,
    )
    first_meta = first.json()["saved_to_sqlite"]
    assert first_meta["run_id"] == 1
    db = db_client.get_db(TEST_DB_NAME)
    db["forecast_runs"].update_many(
        {}, {"$set": {"generated_at": "2026-10-20T00:00:00+00:00"}})
    main._PREDICTION_CACHE.clear()
    calls_before = list(FakeChronosPipeline.calls)
    second = client.get(
        "/api/graphs/ap-retail?price_types=retail&start_date=2026-10-29&end_date=2026-11-02",
        headers=headers,
    )
    assert second.status_code == 200, second.text
    # Request traffic must NOT rebuild the grid daily; only the 5-day scheduler does.
    assert FakeChronosPipeline.calls == calls_before
    second_meta = second.json()["saved_to_sqlite"]
    assert second_meta["run_id"] == first_meta["run_id"]
    assert second.json()["forecast"] == first.json()["forecast"]

    # The scheduler, unlike request traffic, does replace the stale run.
    refreshed = main._maybe_refresh_precomputed()
    assert "graph1_ap_prices" in refreshed


def test_graph2_serves_precomputed_subset_from_mongodb(monkeypatch, tmp_path):
    client = client_with_fake(monkeypatch, tmp_path)
    headers = auth_headers()
    first = client.get(
        "/api/graphs/state-comparison?states=AP,KA&price_types=retail,wholesale&start_date=2026-10-29&end_date=2026-11-09",
        headers=headers,
    )
    assert first.status_code == 200, first.text
    run_one = first.json()["saved_to_sqlite"]
    calls_after_first = list(FakeChronosPipeline.calls)
    # A narrower request (subset of stored series and dates) is sliced from the
    # stored run without touching the model.
    second = client.get(
        "/api/graphs/state-comparison?states=AP,KA&price_types=wholesale&start_date=2026-10-30&end_date=2026-11-08",
        headers=headers,
    )
    assert second.status_code == 200, second.text
    body = second.json()
    assert FakeChronosPipeline.calls == calls_after_first
    assert {row["state"] for row in body["forecast"]} == {"AP", "KA"}
    assert {row["price_type"] for row in body["forecast"]} == {"wholesale"}
    assert len(body["forecast"]) == 2 * 10
    assert body["saved_to_sqlite"] == run_one


def test_graph1_and_graph2_share_one_canonical_ap_forecast(monkeypatch, tmp_path):
    """Regression: Graph 1 and Graph 2 return the exact same AP retail history
    and P10/P50/P90 quantiles for the same dates, always from the same run."""
    client = client_with_fake(monkeypatch, tmp_path)
    headers = auth_headers()
    graph1 = client.get(
        "/api/graphs/ap-retail?price_types=retail&start_date=2026-10-23&end_date=2026-11-09",
        headers=headers,
    )
    assert graph1.status_code == 200, graph1.text
    calls_after_graph1 = list(FakeChronosPipeline.calls)
    graph2 = client.get(
        "/api/graphs/state-comparison?states=AP&price_types=retail&start_date=2026-10-23&end_date=2026-11-09",
        headers=headers,
    )
    assert graph2.status_code == 200, graph2.text
    # Graph 2's AP read must reuse the canonical grid — zero extra inference.
    assert FakeChronosPipeline.calls == calls_after_graph1
    body1, body2 = graph1.json(), graph2.json()

    def retail_quantiles(body):
        return {row["date"]: (row["p10_rs_kg"], row["p50_rs_kg"], row["p90_rs_kg"])
                for row in body["forecast"] if row.get("price_type") == "retail"}

    quantiles1 = retail_quantiles(body1)
    assert quantiles1 and quantiles1 == retail_quantiles(body2)

    def history_prices(body):
        return {row["date"]: row["actual_price_rs_kg"] for row in body["historical"]}

    assert history_prices(body1) == history_prices(body2) != {}

    # Both endpoints served the SAME canonical run; Graph 2 forked no rival run.
    canonical = history_store.get_latest_forecast("graph1_ap_prices")
    assert len(canonical["forecast_values"]) == 3 * main.PRECOMPUTE_HORIZON_DAYS
    assert body1["saved_to_sqlite"]["run_id"] == canonical["run_id"]
    assert body2["saved_to_sqlite"]["run_id"] == canonical["run_id"]
    db = db_client.get_db(TEST_DB_NAME)
    assert {r["graph_code"] for r in db["forecast_runs"].find({})} == {"graph1_ap_prices"}


def test_graph2_ap_portion_reads_canonical_grid_and_forks_nothing(monkeypatch, tmp_path):
    client = client_with_fake(monkeypatch, tmp_path)
    headers = auth_headers()
    response = client.get(
        "/api/graphs/state-comparison?states=AP,KA&price_types=retail"
        "&start_date=2026-10-29&end_date=2026-11-09",
        headers=headers,
    )
    assert response.status_code == 200, response.text
    body = response.json()
    ap_rows = [r for r in body["forecast"] if r["state"] == "AP"]
    ka_rows = [r for r in body["forecast"] if r["state"] == "KA"]
    assert len(ap_rows) == len(ka_rows) == 12
    # Mixed request: the primary meta is the canonical AP run; both runs are
    # listed additively.
    assert body["saved_to_sqlite"]["graph_code"] == "graph1_ap_prices"
    assert [meta["graph_code"] for meta in body["saved_to_sqlite_runs"]] == [
        "graph1_ap_prices", "graph2_state_comparison"]
    db = db_client.get_db(TEST_DB_NAME)
    graph2_values = list(db["forecast_values"].find(
        {"run_id": body["saved_to_sqlite_runs"][1]["run_id"]}))
    assert graph2_values and all(v["state_code"] != "AP" for v in graph2_values)
    # Graph 1 later serves the exact same AP quantiles with zero model calls
    # because the canonical grid already existed.
    calls_before = list(FakeChronosPipeline.calls)
    graph1 = client.get(
        "/api/graphs/ap-retail?price_types=retail&start_date=2026-10-29&end_date=2026-11-09",
        headers=headers,
    )
    assert graph1.status_code == 200, graph1.text
    assert FakeChronosPipeline.calls == calls_before
    q_graph2 = {r["date"]: r["p50_rs_kg"] for r in ap_rows}
    q_graph1 = {r["date"]: r["p50_rs_kg"] for r in graph1.json()["forecast"]}
    assert q_graph1 == q_graph2
    assert graph1.json()["saved_to_sqlite"]["run_id"] == body["saved_to_sqlite"]["run_id"]


# ---------------------------------------------------------------------------
# Diesel price scenario (request-time arithmetic only — never model, never saved)
# ---------------------------------------------------------------------------


def test_graph1_diesel_scenario_defaults_to_identity(monkeypatch, tmp_path):
    client = client_with_fake(monkeypatch, tmp_path)
    response = client.get(
        "/api/graphs/ap-retail?price_types=retail,wholesale&start_date=2026-10-27&end_date=2026-11-09",
        headers=auth_headers(),
    )
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["diesel_price_change"] == 0.0
    assert body["retail_shift"] == 0.0
    assert body["diesel_scenario"]["unit"] == "percent"
    assert body["diesel_scenario"]["saved_to_database"] is False
    retail = [r for r in body["forecast"] if r["price_type"] == "retail"]
    assert retail
    # Zero shift must leave adjusted values identical to the baseline.
    assert all(r["adjusted_price_rs_kg"] == r["predicted_price_rs_kg"] for r in retail)
    assert all(r["adjusted_p10_rs_kg"] == r["p10_rs_kg"] for r in retail)
    assert all(r["adjusted_p90_rs_kg"] == r["p90_rs_kg"] for r in retail)
    # Scenario fields never leak onto non-retail rows.
    assert all("adjusted_price_rs_kg" not in r
               for r in body["forecast"] if r["price_type"] != "retail")


def test_graph1_diesel_scenario_shifts_every_forecast_day(monkeypatch, tmp_path):
    client = client_with_fake(monkeypatch, tmp_path)
    response = client.get(
        "/api/graphs/ap-retail?price_types=retail&start_date=2026-10-27&end_date=2026-12-31"
        "&diesel_price_change=25&diesel_price_change_unit=rs_per_ton",
        headers=auth_headers(),
    )
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["diesel_price_change"] == pytest.approx(25.0)
    assert body["retail_shift"] == pytest.approx(0.05)  # 0.002 * 25
    retail = [r for r in body["forecast"] if r["price_type"] == "retail"]
    assert len(retail) > 60  # the shift applies across the whole requested road
    for row in retail:
        assert row["adjusted_price_rs_kg"] == pytest.approx(
            round(row["predicted_price_rs_kg"] + 0.05, 2))
        assert row["adjusted_p10_rs_kg"] == pytest.approx(round(row["p10_rs_kg"] + 0.05, 2))
        assert row["adjusted_p90_rs_kg"] == pytest.approx(round(row["p90_rs_kg"] + 0.05, 2))
    # Negative changes shift prices down by the same rule.
    down = client.get(
        "/api/graphs/ap-retail?price_types=retail&start_date=2026-10-27&end_date=2026-11-09"
        "&diesel_price_change=-10&diesel_price_change_unit=rs_per_ton",
        headers=auth_headers(),
    )
    assert down.status_code == 200, down.text
    assert down.json()["retail_shift"] == pytest.approx(-0.02)
    first = down.json()["forecast"][0]
    assert first["adjusted_price_rs_kg"] < first["predicted_price_rs_kg"]


def test_graph1_diesel_scenario_percent_uses_ba_275_70_baseline(monkeypatch, tmp_path):
    client = client_with_fake(monkeypatch, tmp_path)
    response = client.get(
        "/api/graphs/ap-retail?price_types=retail&start_date=2026-10-27&end_date=2026-11-09"
        "&diesel_price_change=10",  # default unit is percent
        headers=auth_headers(),
    )
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["diesel_scenario"]["unit"] == "percent"
    assert body["diesel_scenario"]["entered_value"] == pytest.approx(10.0)
    assert body["diesel_scenario"]["baseline_diesel_rs_per_ton"] == pytest.approx(275.70)
    assert body["diesel_price_change"] == pytest.approx(27.57)  # 275.70 * 10%
    assert body["retail_shift"] == pytest.approx(0.0551)        # round(0.002 * 27.57, 4)
    row = body["forecast"][0]
    assert row["adjusted_price_rs_kg"] == pytest.approx(
        round(row["predicted_price_rs_kg"] + 0.0551, 2))


def test_graph2_diesel_scenario_adjusts_only_ap_retail(monkeypatch, tmp_path):
    client = client_with_fake(monkeypatch, tmp_path)
    response = client.get(
        "/api/graphs/state-comparison?states=AP,KA&price_types=retail,wholesale"
        "&start_date=2026-10-27&end_date=2026-11-09"
        "&diesel_price_change=5&diesel_price_change_unit=percent",
        headers=auth_headers(),
    )
    assert response.status_code == 200, response.text
    body = response.json()
    shift = body["retail_shift"]
    # 5% of the BA's ₹275.70/ton blended cost × 2 pass-through ÷ 1000 = 0.0276,
    # matching the BA workbook ('Gemini vs Claude' row 10: Rs 0.02757).
    assert shift == pytest.approx(round(0.002 * round(275.70 * 5 / 100, 3), 4))
    assert shift == pytest.approx(0.0276)
    for row in body["forecast"]:
        if row["state"] == "AP" and row["price_type"] == "retail":
            assert row["adjusted_price_rs_kg"] == pytest.approx(
                round(row["predicted_price_rs_kg"] + shift, 2))
        else:
            assert "adjusted_price_rs_kg" not in row


def test_diesel_scenario_is_not_persisted_and_hits_no_model(monkeypatch, tmp_path):
    client = client_with_fake(monkeypatch, tmp_path)
    headers = auth_headers()
    url = "/api/graphs/ap-retail?price_types=retail&start_date=2026-10-27&end_date=2026-11-09"
    baseline = client.get(url, headers=headers)
    assert baseline.status_code == 200, baseline.text
    db = db_client.get_db(TEST_DB_NAME)
    values_before = db["forecast_values"].count_documents({})
    runs_before = db["forecast_runs"].count_documents({})
    calls_before = list(FakeChronosPipeline.calls)
    scenario = client.get(url + "&diesel_price_change=20", headers=headers)
    assert scenario.status_code == 200, scenario.text
    # Scenario requests add zero model calls, zero runs and zero stored values.
    assert FakeChronosPipeline.calls == calls_before
    assert db["forecast_values"].count_documents({}) == values_before
    assert db["forecast_runs"].count_documents({}) == runs_before
    assert scenario.json()["saved_to_sqlite"] == baseline.json()["saved_to_sqlite"]
    # Baseline fields are identical across both responses; only adjusted differ.
    base_rows = baseline.json()["forecast"]
    scen_rows = scenario.json()["forecast"]
    assert [(r["date"], r["predicted_price_rs_kg"], r["p10_rs_kg"], r["p90_rs_kg"])
            for r in base_rows] == [
        (r["date"], r["predicted_price_rs_kg"], r["p10_rs_kg"], r["p90_rs_kg"])
        for r in scen_rows]
    assert any(r["adjusted_price_rs_kg"] != r["predicted_price_rs_kg"] for r in scen_rows)
    # MongoDB keeps baseline-only values — no scenario fields are stored.
    stored = history_store.get_latest_forecast("graph1_ap_prices")
    assert all("adjusted" not in key
               for value in stored["forecast_values"] for key in value)


def test_diesel_scenario_rejects_unknown_unit(monkeypatch, tmp_path):
    client = client_with_fake(monkeypatch, tmp_path)
    response = client.get(
        "/api/graphs/ap-retail?price_types=retail&start_date=2026-10-27&end_date=2026-11-09"
        "&diesel_price_change=5&diesel_price_change_unit=liters",
        headers=auth_headers(),
    )
    assert response.status_code == 422
    assert "diesel_price_change_unit" in response.json()["detail"]


def test_graph1_avaghana_ignores_diesel_scenario_with_warning(monkeypatch, tmp_path):
    client = client_with_fake(monkeypatch, tmp_path)
    response = client.get(
        "/api/graphs/ap-retail?price_types=retail&start_date=2026-10-24&end_date=2026-10-28"
        "&source=avaghana&diesel_price_change=10",
        headers=auth_headers(),
    )
    assert response.status_code == 200, response.text
    body = response.json()
    assert any("UPAG" in warning for warning in body["warnings"])
    assert all("adjusted_price_rs_kg" not in row for row in body["forecast"])


# ---------------------------------------------------------------------------
# Crop harvest-period scenario (request-time arithmetic only — never model,
# never saved; BA "Onion Price Factor Impact" 2026-11-20, section 2.1 / F2)
# ---------------------------------------------------------------------------

# The BA's published season levels (1.00 = average month), pinned here
# independently of src/api/main.py so a typo in the implementation fails.
TEST_SEASON = {1: 1.1978, 2: 1.0870, 3: 0.9151, 4: 0.7852, 5: 0.7456, 6: 0.8062,
               7: 0.8850, 8: 0.9176, 9: 1.0774, 10: 1.2094, 11: 1.3758, 12: 1.2215}


def ba_test_week_start(day: date) -> date:
    """BA weeks run Thursday..Wednesday (her example: 15-21 / 22-28 Oct 2026)."""
    return day - timedelta(days=(day.weekday() - 3) % 7)


def expected_harvest_ratio(day: date, shift_weeks: int, anchor_week: date) -> float:
    """Independent F2 expectation: shifted-month level ÷ normal-month level,
    normalised by the anchor week (the first forecast week), so day 1 of the
    forecast always equals the baseline."""
    week = ba_test_week_start(day)
    level = (TEST_SEASON[(week - timedelta(days=7 * shift_weeks)).month]
             / TEST_SEASON[week.month])
    anchor_level = (TEST_SEASON[(anchor_week - timedelta(days=7 * shift_weeks)).month]
                    / TEST_SEASON[anchor_week.month])
    return level / anchor_level


def test_graph1_harvest_scenario_defaults_to_identity(monkeypatch, tmp_path):
    client = client_with_fake(monkeypatch, tmp_path)
    response = client.get(
        "/api/graphs/ap-retail?price_types=retail,wholesale&start_date=2026-10-27&end_date=2026-11-09",
        headers=auth_headers(),
    )
    assert response.status_code == 200, response.text
    body = response.json()
    scenario = body["harvest_scenario"]
    assert scenario["unit"] == "weeks"
    assert scenario["entered_value"] == 0.0
    assert scenario["applied_weeks"] == 0
    assert scenario["applies_to"] == {"state": "AP", "price_type": "retail"}
    assert scenario["saved_to_database"] is False
    retail = [r for r in body["forecast"] if r["price_type"] == "retail"]
    assert retail
    # Zero shift must leave adjusted values identical to the baseline.
    assert all(r["adjusted_price_rs_kg"] == r["predicted_price_rs_kg"] for r in retail)
    assert all(r["adjusted_p10_rs_kg"] == r["p10_rs_kg"] for r in retail)
    assert all(r["adjusted_p90_rs_kg"] == r["p90_rs_kg"] for r in retail)
    # Scenario fields never leak onto non-retail rows.
    assert all("adjusted_price_rs_kg" not in r
               for r in body["forecast"] if r["price_type"] != "retail")


def test_graph1_harvest_scenario_explicit_zero_weeks_is_identity(monkeypatch, tmp_path):
    client = client_with_fake(monkeypatch, tmp_path)
    response = client.get(
        "/api/graphs/ap-retail?price_types=retail&start_date=2026-10-27&end_date=2026-11-09"
        "&harvest_shift_weeks=0",
        headers=auth_headers(),
    )
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["harvest_scenario"]["applied_weeks"] == 0
    retail = [r for r in body["forecast"] if r["price_type"] == "retail"]
    assert retail
    assert all(r["adjusted_price_rs_kg"] == r["predicted_price_rs_kg"] for r in retail)


def test_graph1_harvest_scenario_scales_month_rollover_weeks(monkeypatch, tmp_path):
    client = client_with_fake(monkeypatch, tmp_path)
    response = client.get(
        "/api/graphs/ap-retail?price_types=retail&start_date=2026-10-27&end_date=2026-12-31"
        "&harvest_shift_weeks=2",
        headers=auth_headers(),
    )
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["harvest_scenario"]["entered_value"] == pytest.approx(2.0)
    assert body["harvest_scenario"]["applied_weeks"] == 2
    retail = [r for r in body["forecast"] if r["price_type"] == "retail"]
    assert len(retail) > 60  # spans Oct -> Dec, so month rollovers exist
    anchor_week = ba_test_week_start(
        min(date.fromisoformat(r["date"]) for r in retail))
    scaled = 0
    for row in retail:
        day = date.fromisoformat(row["date"])
        ratio = expected_harvest_ratio(day, 2, anchor_week)
        assert row["adjusted_price_rs_kg"] == pytest.approx(
            round(row["predicted_price_rs_kg"] * ratio, 2), abs=0.011)
        assert row["adjusted_p10_rs_kg"] == pytest.approx(
            round(row["p10_rs_kg"] * ratio, 2), abs=0.011)
        assert row["adjusted_p90_rs_kg"] == pytest.approx(
            round(row["p90_rs_kg"] * ratio, 2), abs=0.011)
        if ba_test_week_start(day) == anchor_week:
            # Anchor week: day 1 equals the baseline exactly.
            assert row["adjusted_price_rs_kg"] == row["predicted_price_rs_kg"]
        elif abs(ratio - 1.0) > 1e-9:
            scaled += 1
            assert row["adjusted_price_rs_kg"] != row["predicted_price_rs_kg"]
    assert scaled > 20  # November and December rollover weeks actually moved


def test_graph1_harvest_scenario_rejects_out_of_range(monkeypatch, tmp_path):
    client = client_with_fake(monkeypatch, tmp_path)
    for bad in ("99", "-99"):
        response = client.get(
            "/api/graphs/ap-retail?price_types=retail&start_date=2026-10-27&end_date=2026-11-09"
            f"&harvest_shift_weeks={bad}",
            headers=auth_headers(),
        )
        assert response.status_code == 422, response.text
        assert "harvest_shift_weeks" in str(response.json()["detail"])


def test_graph1_harvest_scenario_leaves_non_retail_rows_untouched(monkeypatch, tmp_path):
    client = client_with_fake(monkeypatch, tmp_path)
    response = client.get(
        "/api/graphs/ap-retail?price_types=retail,wholesale&start_date=2026-10-27&end_date=2026-12-31"
        "&harvest_shift_weeks=2",
        headers=auth_headers(),
    )
    assert response.status_code == 200, response.text
    body = response.json()
    wholesale = [r for r in body["forecast"] if r["price_type"] == "wholesale"]
    retail = [r for r in body["forecast"] if r["price_type"] == "retail"]
    assert wholesale and retail
    # Wholesale (any non-retail row) never carries scenario fields.
    assert all("adjusted_price_rs_kg" not in r for r in wholesale)
    # AP retail rows do.
    assert all("adjusted_price_rs_kg" in r for r in retail)


def test_harvest_and_diesel_scenarios_combine_additively(monkeypatch, tmp_path):
    client = client_with_fake(monkeypatch, tmp_path)
    response = client.get(
        "/api/graphs/ap-retail?price_types=retail&start_date=2026-10-27&end_date=2026-12-31"
        "&diesel_price_change=10&harvest_shift_weeks=2",
        headers=auth_headers(),
    )
    assert response.status_code == 200, response.text
    body = response.json()
    shift = body["retail_shift"]
    assert shift == pytest.approx(0.0551)  # 10% of the BA's 275.70 INR/ton baseline
    retail = [r for r in body["forecast"] if r["price_type"] == "retail"]
    anchor_week = ba_test_week_start(
        min(date.fromisoformat(r["date"]) for r in retail))
    for row in retail:
        ratio = expected_harvest_ratio(date.fromisoformat(row["date"]), 2, anchor_week)
        # BA F7: factor impacts sum in INR — baseline x season level + diesel shift.
        expected = round(row["predicted_price_rs_kg"] * ratio + shift, 2)
        assert row["adjusted_price_rs_kg"] == pytest.approx(expected, abs=0.011)


def test_harvest_scenario_is_not_persisted_and_hits_no_model(monkeypatch, tmp_path):
    client = client_with_fake(monkeypatch, tmp_path)
    headers = auth_headers()
    url = "/api/graphs/ap-retail?price_types=retail&start_date=2026-10-27&end_date=2026-12-31"
    baseline = client.get(url, headers=headers)
    assert baseline.status_code == 200, baseline.text
    db = db_client.get_db(TEST_DB_NAME)
    values_before = db["forecast_values"].count_documents({})
    runs_before = db["forecast_runs"].count_documents({})
    calls_before = list(FakeChronosPipeline.calls)
    scenario = client.get(url + "&harvest_shift_weeks=2", headers=headers)
    assert scenario.status_code == 200, scenario.text
    # Scenario requests add zero model calls, zero runs and zero stored values.
    assert FakeChronosPipeline.calls == calls_before
    assert db["forecast_values"].count_documents({}) == values_before
    assert db["forecast_runs"].count_documents({}) == runs_before
    assert scenario.json()["saved_to_sqlite"] == baseline.json()["saved_to_sqlite"]
    # Baseline fields are identical across both responses; only adjusted differ.
    base_rows = baseline.json()["forecast"]
    scen_rows = scenario.json()["forecast"]
    assert [(r["date"], r["predicted_price_rs_kg"], r["p10_rs_kg"], r["p90_rs_kg"])
            for r in base_rows] == [
        (r["date"], r["predicted_price_rs_kg"], r["p10_rs_kg"], r["p90_rs_kg"])
        for r in scen_rows]
    assert any(r["adjusted_price_rs_kg"] != r["predicted_price_rs_kg"] for r in scen_rows)
    # MongoDB keeps baseline-only values — no scenario fields are stored.
    stored = history_store.get_latest_forecast("graph1_ap_prices")
    assert all("adjusted" not in key
               for value in stored["forecast_values"] for key in value)


def test_graph1_avaghana_ignores_harvest_scenario_with_warning(monkeypatch, tmp_path):
    client = client_with_fake(monkeypatch, tmp_path)
    response = client.get(
        "/api/graphs/ap-retail?price_types=retail&start_date=2026-10-24&end_date=2026-10-28"
        "&source=avaghana&harvest_shift_weeks=2",
        headers=auth_headers(),
    )
    assert response.status_code == 200, response.text
    body = response.json()
    assert any("UPAG" in warning for warning in body["warnings"])
    assert all("adjusted_price_rs_kg" not in row for row in body["forecast"])


# ---------------------------------------------------------------------------
# Rainfall scenario (request-time arithmetic only — never model, never stored;
# BA PPT "Rainfall Impact on AP Onion Price.pptx", provisional p=0.26)
# ---------------------------------------------------------------------------

TEST_RAIN_COEFFICIENT = 0.0104


def expected_rain_multiplier(excess: float) -> float:
    """Independent BA PPT expectation: EXP(0.0104 x Excess change), rounded like the API."""
    return round(math.exp(round(TEST_RAIN_COEFFICIENT * excess, 6)), 6)


def test_graph1_rainfall_scenario_defaults_to_identity(monkeypatch, tmp_path):
    client = client_with_fake(monkeypatch, tmp_path)
    response = client.get(
        "/api/graphs/ap-retail?price_types=retail,wholesale&start_date=2026-10-27&end_date=2026-11-09",
        headers=auth_headers(),
    )
    assert response.status_code == 200, response.text
    body = response.json()
    scenario = body["rainfall_scenario"]
    assert scenario["unit"] == "excess_change"
    assert scenario["entered_value"] == 0.0
    assert scenario["price_multiplier"] == 1.0
    assert scenario["provisional"] is True
    assert scenario["p_value"] == pytest.approx(0.26)
    assert scenario["applies_to"] == {"state": "AP", "price_type": "retail"}
    assert scenario["saved_to_database"] is False
    retail = [r for r in body["forecast"] if r["price_type"] == "retail"]
    assert retail
    # Zero excess must leave adjusted values exactly equal to the baseline.
    assert all(r["adjusted_price_rs_kg"] == r["predicted_price_rs_kg"] for r in retail)
    assert all(r["adjusted_p10_rs_kg"] == r["p10_rs_kg"] for r in retail)
    assert all(r["adjusted_p90_rs_kg"] == r["p90_rs_kg"] for r in retail)
    assert all("adjusted_price_rs_kg" not in r
               for r in body["forecast"] if r["price_type"] != "retail")


def test_graph1_rainfall_scenario_scales_ap_retail_by_exp_factor(monkeypatch, tmp_path):
    client = client_with_fake(monkeypatch, tmp_path)
    for excess in (1.02, -0.5):
        response = client.get(
            "/api/graphs/ap-retail?price_types=retail&start_date=2026-10-27&end_date=2026-11-30"
            f"&rainfall_excess={excess}",
            headers=auth_headers(),
        )
        assert response.status_code == 200, response.text
        body = response.json()
        multiplier = expected_rain_multiplier(excess)
        assert body["rainfall_scenario"]["entered_value"] == pytest.approx(excess)
        assert body["rainfall_scenario"]["price_multiplier"] == pytest.approx(multiplier)
        retail = [r for r in body["forecast"] if r["price_type"] == "retail"]
        assert retail
        assert all(r["adjusted_price_rs_kg"] == pytest.approx(
            round(r["predicted_price_rs_kg"] * multiplier, 2), abs=0.011) for r in retail)
        assert all(r["adjusted_p10_rs_kg"] == pytest.approx(
            round(r["p10_rs_kg"] * multiplier, 2), abs=0.011) for r in retail)
        assert all(r["adjusted_p90_rs_kg"] == pytest.approx(
            round(r["p90_rs_kg"] * multiplier, 2), abs=0.011) for r in retail)
        if excess > 0:
            assert all(r["adjusted_price_rs_kg"] >= r["predicted_price_rs_kg"] for r in retail)
        else:
            assert all(r["adjusted_price_rs_kg"] <= r["predicted_price_rs_kg"] for r in retail)


def test_graph1_rainfall_scenario_rejects_out_of_range(monkeypatch, tmp_path):
    client = client_with_fake(monkeypatch, tmp_path)
    for bad in ("11", "-11"):
        response = client.get(
            "/api/graphs/ap-retail?price_types=retail&start_date=2026-10-27&end_date=2026-11-09"
            f"&rainfall_excess={bad}",
            headers=auth_headers(),
        )
        assert response.status_code == 422, response.text
        assert "rainfall_excess" in str(response.json()["detail"])


def test_graph1_rainfall_scenario_leaves_non_retail_rows_untouched(monkeypatch, tmp_path):
    client = client_with_fake(monkeypatch, tmp_path)
    response = client.get(
        "/api/graphs/ap-retail?price_types=retail,wholesale&start_date=2026-10-27&end_date=2026-12-31"
        "&rainfall_excess=1.02",
        headers=auth_headers(),
    )
    assert response.status_code == 200, response.text
    body = response.json()
    wholesale = [r for r in body["forecast"] if r["price_type"] == "wholesale"]
    retail = [r for r in body["forecast"] if r["price_type"] == "retail"]
    assert wholesale and retail
    assert all("adjusted_price_rs_kg" not in r for r in wholesale)
    assert all("adjusted_price_rs_kg" in r for r in retail)


def test_rainfall_harvest_and_diesel_scenarios_combine_in_ba_order(monkeypatch, tmp_path):
    client = client_with_fake(monkeypatch, tmp_path)
    response = client.get(
        "/api/graphs/ap-retail?price_types=retail&start_date=2026-10-27&end_date=2026-12-31"
        "&diesel_price_change=10&harvest_shift_weeks=2&rainfall_excess=1.02",
        headers=auth_headers(),
    )
    assert response.status_code == 200, response.text
    body = response.json()
    shift = body["retail_shift"]
    multiplier = expected_rain_multiplier(1.02)
    retail = [r for r in body["forecast"] if r["price_type"] == "retail"]
    assert retail
    anchor_week = ba_test_week_start(min(date.fromisoformat(r["date"]) for r in retail))
    for row in retail:
        ratio = expected_harvest_ratio(date.fromisoformat(row["date"]), 2, anchor_week)
        # BA factors multiply the baseline; diesel stays additive. Small
        # tolerance covers per-step rounding in the sequential request path.
        expected = round(row["predicted_price_rs_kg"] * ratio * multiplier + shift, 2)
        assert row["adjusted_price_rs_kg"] == pytest.approx(expected, abs=0.02)


def test_rainfall_scenario_is_not_persisted_and_hits_no_model(monkeypatch, tmp_path):
    client = client_with_fake(monkeypatch, tmp_path)
    headers = auth_headers()
    url = "/api/graphs/ap-retail?price_types=retail&start_date=2026-10-27&end_date=2026-12-31"
    baseline = client.get(url, headers=headers)
    assert baseline.status_code == 200, baseline.text
    db = db_client.get_db(TEST_DB_NAME)
    values_before = db["forecast_values"].count_documents({})
    runs_before = db["forecast_runs"].count_documents({})
    calls_before = list(FakeChronosPipeline.calls)
    scenario = client.get(url + "&rainfall_excess=1.02", headers=headers)
    assert scenario.status_code == 200, scenario.text
    # Scenario requests add zero model calls, zero runs and zero stored values.
    assert FakeChronosPipeline.calls == calls_before
    assert db["forecast_values"].count_documents({}) == values_before
    assert db["forecast_runs"].count_documents({}) == runs_before
    assert scenario.json()["saved_to_sqlite"] == baseline.json()["saved_to_sqlite"]
    base_rows = baseline.json()["forecast"]
    scen_rows = scenario.json()["forecast"]
    assert [(r["date"], r["predicted_price_rs_kg"], r["p10_rs_kg"], r["p90_rs_kg"])
            for r in base_rows] == [
        (r["date"], r["predicted_price_rs_kg"], r["p10_rs_kg"], r["p90_rs_kg"])
        for r in scen_rows]
    assert any(r["adjusted_price_rs_kg"] != r["predicted_price_rs_kg"] for r in scen_rows)
    stored = history_store.get_latest_forecast("graph1_ap_prices")
    assert all("adjusted" not in key
               for value in stored["forecast_values"] for key in value)


def test_graph1_avaghana_ignores_rainfall_scenario_with_warning(monkeypatch, tmp_path):
    client = client_with_fake(monkeypatch, tmp_path)
    response = client.get(
        "/api/graphs/ap-retail?price_types=retail&start_date=2026-10-24&end_date=2026-10-28"
        "&source=avaghana&rainfall_excess=1.02",
        headers=auth_headers(),
    )
    assert response.status_code == 200, response.text
    body = response.json()
    assert any("UPAG" in warning for warning in body["warnings"])
    assert all("adjusted_price_rs_kg" not in row for row in body["forecast"])


def test_precompute_scheduler_refreshes_full_grid_then_reuses_fresh_runs(monkeypatch, tmp_path):
    client = client_with_fake(monkeypatch, tmp_path)
    headers = auth_headers()
    # A seconds-old on-demand run keeps graph1 "fresh"; graph2 has no run at all,
    # so scheduler pass 1 immediately precomputes graph2's full grid.
    response = client.get(
        "/api/graphs/ap-retail?price_types=retail&start_date=2026-10-29&end_date=2026-11-02",
        headers=headers,
    )
    assert response.status_code == 200
    assert FakeChronosPipeline.calls, "fallback inference should have run"
    first_pass = main._maybe_refresh_precomputed()
    assert set(first_pass) == {"graph2_state_comparison"}
    db = db_client.get_db(TEST_DB_NAME)
    values_before = db["forecast_values"].count_documents({})
    # Age every run header; pass 2 must rebuild BOTH full grids.
    db["forecast_runs"].update_many(
        {}, {"$set": {"generated_at": "2026-10-20T00:00:00+00:00"}})
    second_pass = main._maybe_refresh_precomputed()
    assert set(second_pass) == {"graph1_ap_prices", "graph2_state_comparison"}
    meta_graph1 = history_store.get_latest_run_meta("graph1_ap_prices")
    meta_graph2 = history_store.get_latest_run_meta("graph2_state_comparison")
    assert meta_graph1["horizon_days"] == main.PRECOMPUTE_HORIZON_DAYS == 180
    assert meta_graph2["horizon_days"] == 180
    assert meta_graph2["last_observation_date"] == "2026-10-25"
    graph1_run_id = meta_graph1["run_id"]
    graph2_run_id = meta_graph2["run_id"]
    assert graph1_run_id != graph2_run_id
    values_delta = db["forecast_values"].count_documents({}) - values_before
    # Graph 1 = 3 AP series × 180; Graph 2 = 9 non-AP series × 180 (AP rows
    # live only in the canonical graph1 grid).
    assert values_delta == (3 + 9) * 180
    # Fresh full-grid runs mean the next scheduler pass must be a no-op.
    assert main._maybe_refresh_precomputed() == {}
    # Any graph request is now served straight from the full-grid run.
    served = client.get(
        "/api/graphs/state-comparison?states=MH&price_types=mandi_modal&start_date=2026-10-29&end_date=2026-11-02",
        headers=headers,
    )
    assert served.status_code == 200, served.text
    assert len(served.json()["forecast"]) == 5
    assert served.json()["saved_to_sqlite"]["run_id"] == graph2_run_id


# ---------------------------------------------------------------------------
# Per-series confidence spread multiplier k (split-conformal calibrated)
# ---------------------------------------------------------------------------

CALIBRATED_KS = {"retail": 1.266404, "wholesale": 1.084111, "mandi_modal": 1.260045}


def test_confidence_k_env_has_calibrated_values():
    """config/.env supplies the backtest-calibrated per-series k values."""
    assert main.CONFIDENCE_SPREAD_K_BY_PRICE_TYPE == pytest.approx(CALIBRATED_KS)
    assert main.CONFIDENCE_K_CALIBRATED is True


def test_confidence_k_per_series_env_overrides_and_single_key_fallback(monkeypatch):
    monkeypatch.setenv("ONION_CONFIDENCE_SPREAD_K", "1.5")
    for env_key in main._CONFIDENCE_K_ENV_KEYS.values():
        monkeypatch.delenv(env_key, raising=False)

    # Without per-series keys, every series falls back to the single value.
    assert main._load_confidence_spread_ks() == pytest.approx(
        {"retail": 1.5, "wholesale": 1.5, "mandi_modal": 1.5})

    # Per-series keys override the single value; unset series still fall back.
    monkeypatch.setenv("ONION_CONFIDENCE_SPREAD_K_WHOLESALE", "1.084111")
    monkeypatch.setenv("ONION_CONFIDENCE_SPREAD_K_MANDI_MODAL", "1.260045")
    resolved = main._load_confidence_spread_ks()
    assert resolved == pytest.approx(
        {"retail": 1.5, "wholesale": 1.084111, "mandi_modal": 1.260045})

    # Historic default applies when neither key layer is configured.
    monkeypatch.delenv("ONION_CONFIDENCE_SPREAD_K", raising=False)
    monkeypatch.delenv("ONION_CONFIDENCE_SPREAD_K_WHOLESALE", raising=False)
    monkeypatch.delenv("ONION_CONFIDENCE_SPREAD_K_MANDI_MODAL", raising=False)
    assert main._load_confidence_spread_ks() == pytest.approx(
        {"retail": 1.2, "wholesale": 1.2, "mandi_modal": 1.2})


def test_confidence_k_invalid_value_raises_with_key_name(monkeypatch):
    monkeypatch.setenv("ONION_CONFIDENCE_SPREAD_K_WHOLESALE", "not-a-number")
    with pytest.raises(ValueError, match="ONION_CONFIDENCE_SPREAD_K_WHOLESALE"):
        main._load_confidence_spread_ks()


def test_confidence_score_applies_spread_multiplier():
    score_lo = main._confidence_score(95.0, 100.0, 105.0, spread_k=1.0)
    score_hi = main._confidence_score(90.0, 100.0, 110.0, spread_k=2.0)
    # A larger k stretches the spread into wider sigmas -> less band mass.
    assert 0.0 < score_hi < score_lo < 100.0


def test_graph1_each_series_uses_its_own_spread_multiplier(monkeypatch, tmp_path):
    client = client_with_fake(monkeypatch, tmp_path)
    # Same relative spread for all rows in the fake pipeline; differentiating k
    # per series must then differentiate the confidence scores by k alone.
    monkeypatch.setattr(main, "CONFIDENCE_SPREAD_K_BY_PRICE_TYPE",
                        {"retail": 1.0, "wholesale": 2.0, "mandi_modal": 1.5})
    response = client.get(
        "/api/graphs/ap-retail?price_types=retail,wholesale&start_date=2026-10-27&end_date=2026-11-29",
        headers=auth_headers(),
    )
    assert response.status_code == 200, response.text
    rows = response.json()["forecast"]
    retail = [r["confidence_score"] for r in rows if r["price_type"] == "retail"]
    wholesale = [r["confidence_score"] for r in rows if r["price_type"] == "wholesale"]
    assert len(retail) == len(wholesale) == 32
    # k=1.0 stretches nothing; k=2.0 doubles the spread and lowers the band mass.
    assert all(rs > ws for rs, ws in zip(retail, wholesale))


def test_metadata_reports_per_series_k(monkeypatch, tmp_path):
    client_with_fake(monkeypatch, tmp_path)
    metadata = main._metadata()["confidence_score"]
    assert metadata["spread_multiplier_k_by_series"] == pytest.approx(CALIBRATED_KS)
    assert metadata["calibrated"] is True
    assert "retail" in metadata["description"] and "mandi_modal" in metadata["description"]


# ---------------------------------------------------------------------------
# Graph 1 — Avaghana static second data source
# ---------------------------------------------------------------------------

def test_graph1_default_source_is_upag_and_unchanged(monkeypatch, tmp_path):
    client = client_with_fake(monkeypatch, tmp_path)
    FakeChronosPipeline.calls = []
    response = client.get(
        "/api/graphs/ap-retail?price_types=retail&start_date=2026-10-27&end_date=2026-10-29",
        headers=auth_headers(),
    )
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["graph"] == "ap_price_forecast"
    assert "avaghana" not in body and "upag" not in body
    assert FakeChronosPipeline.calls  # default path still runs the live pipeline
    assert all("data_source" not in row for row in body["forecast"])


def test_graph1_avaghana_serves_static_rows_without_model(monkeypatch, tmp_path):
    client = client_with_fake(monkeypatch, tmp_path)
    FakeChronosPipeline.calls = []
    response = client.get(
        "/api/graphs/ap-retail?price_types=retail&start_date=2026-10-24&end_date=2026-10-28"
        "&source=avaghana",
        headers=auth_headers(),
    )
    assert response.status_code == 200, response.text
    body = response.json()
    # Zero model work: the forecast is served from the pre-generated collection.
    assert FakeChronosPipeline.calls == []
    assert body["data_source"] == "avaghana"
    assert body["price_types"] == ["retail"]
    assert [(h["date"], h["actual_price_rs_kg"]) for h in body["historical"]] == [
        ("2026-10-24", 40.5), ("2026-10-25", 41.0)]
    assert [f["date"] for f in body["forecast"]] == ["2026-10-26", "2026-10-27", "2026-10-28"]
    first = body["forecast"][0]
    assert first["latest_actual_date"] == "2026-10-25"
    assert first["latest_actual_price_rs_kg"] == 41.0
    assert first["p50_rs_kg"] == pytest.approx(41.2)
    assert first["p10_rs_kg"] is None and first["p90_rs_kg"] is None
    assert all(row["confidence_score"] is None for row in body["forecast"])
    assert body["metadata"]["confidence_score"]["available"] is False
    assert body["source_dataset"]["forecast_rows"] == 3
    assert body["source_dataset"]["forecast_quantiles"] == "median only"


def test_graph1_avaghana_ignores_non_retail_with_warning(monkeypatch, tmp_path):
    client = client_with_fake(monkeypatch, tmp_path)
    response = client.get(
        "/api/graphs/ap-retail?price_types=retail,wholesale&start_date=2026-10-24"
        "&end_date=2026-10-26&source=avaghana",
        headers=auth_headers(),
    )
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["price_types"] == ["retail"]
    assert any("wholesale" in warning for warning in body["warnings"])
    assert {row["price_type"] for row in body["forecast"]} == {"retail"}


def test_graph1_both_source_returns_independent_blocks(monkeypatch, tmp_path):
    client = client_with_fake(monkeypatch, tmp_path)
    response = client.get(
        "/api/graphs/ap-retail?price_types=retail&start_date=2026-10-27&end_date=2026-10-29"
        "&source=both",
        headers=auth_headers(),
    )
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["source"] == "both"
    assert body["upag"]["graph"] == "ap_price_forecast"
    assert body["avaghana"]["data_source"] == "avaghana"
    assert FakeChronosPipeline.calls  # UPAG block still uses the live pipeline
    assert isinstance(body["upag"]["forecast"], list)
    assert len(body["avaghana"]["forecast"]) == 2  # 2026-10-27 and 2026-10-28


def test_graph1_avaghana_empty_collection_fails_closed(monkeypatch, tmp_path):
    client = client_with_fake(monkeypatch, tmp_path)
    db = db_client.get_db(TEST_DB_NAME)
    db["AVAGHANA_AP_FORECAST"].delete_many({})
    main._avaghana_cache_clear()
    response = client.get(
        "/api/graphs/ap-retail?price_types=retail&start_date=2026-10-24&end_date=2026-10-26"
        "&source=avaghana",
        headers=auth_headers(),
    )
    assert response.status_code == 503
    assert "never regenerates" in response.json()["detail"]


def test_graph1_invalid_source_rejected(monkeypatch, tmp_path):
    client = client_with_fake(monkeypatch, tmp_path)
    response = client.get(
        "/api/graphs/ap-retail?price_types=retail&start_date=2026-10-27&end_date=2026-10-29"
        "&source=bogus",
        headers=auth_headers(),
    )
    assert response.status_code == 422
    assert "source must be one of" in response.json()["detail"]


def test_data_status_reports_avaghana_block(monkeypatch, tmp_path):
    client = client_with_fake(monkeypatch, tmp_path)
    body = client.get("/api/data/status", headers=auth_headers()).json()
    avaghana = body["avaghana"]
    assert avaghana["available"] is True and avaghana["static"] is True
    assert avaghana["forecast_rows"] == 3
    assert avaghana["forecast_start_date"] == "2026-10-26"
    assert avaghana["forecast_end_date"] == "2026-10-28"


def test_graph5_accepts_all_supported_districts(monkeypatch, tmp_path):
    client = client_with_fake(monkeypatch, tmp_path)
    districts = [
        "Ananthapuramu", "Chittoor", "East Godavari", "Guntur", "Kakinada",
        "Konaseema", "Krishna", "Kurnool", "Ntr", "Palnadu",
        "Parvathipuram Manyam", "Prakasam", "Srikakulam", "Tirupati",
        "Visakapatnam", "Vizianagaram", "YSR",
    ]
    db = db_client.get_db(TEST_DB_NAME)
    db["district_wise_data"].insert_one({
        "Date": "2026-10-28",
        **{district: 40.0 for district in districts},
    })
    db["forecast_district_wise_data"].insert_one({
        "Date": "2026-10-29",
        **{district: 41.0 for district in districts},
    })

    response = client.get(
        "/api/graphs/district-retail",
        params={"districts": ",".join(districts),
                "start_date": "2026-10-28", "end_date": "2026-10-29"},
        headers=auth_headers(),
    )

    assert response.status_code == 200, response.text
    body = response.json()
    assert body["selected_districts"] == districts
    assert len(body["historical"]) == len(districts)
    assert len(body["forecast"]) == len(districts)


def test_graph5_requires_at_least_one_district(monkeypatch, tmp_path):
    client = client_with_fake(monkeypatch, tmp_path)

    response = client.get(
        "/api/graphs/district-retail?districts=,,",
        headers=auth_headers(),
    )

    assert response.status_code == 422
    assert response.json()["detail"] == "Select at least one district."


def test_api_startup_does_not_wait_for_model_preload(monkeypatch):
    preload_started = threading.Event()
    finish_preload = threading.Event()

    def slow_preload():
        preload_started.set()
        assert finish_preload.wait(timeout=5)
        return type("Pipeline", (), {"device": "cpu"})()

    monkeypatch.setattr(main, "get_pipeline", slow_preload)
    monkeypatch.setattr(main, "PRECOMPUTE_SCHEDULER_ENABLED", False)
    monkeypatch.setattr(main, "_initialization_thread", None)

    asyncio.run(main._prewarm_model_on_startup())
    try:
        assert preload_started.wait(timeout=1)
        assert main._initialization_thread is not None
        assert main._initialization_thread.is_alive()
    finally:
        finish_preload.set()
        if main._initialization_thread is not None:
            main._initialization_thread.join(timeout=2)


# --- Fourier seasonality for all daily series (Graphs 1/2) -------------------


def test_add_seasonality_values_are_deterministic_and_bounded():
    stamps = ["2024-01-01", "2024-06-30", "2024-12-31",
              "2026-01-01", "2026-10-25", "2027-04-24"]
    frame = pd.DataFrame({"timestamp": pd.to_datetime(stamps)})
    out = main.add_seasonality(frame.copy())
    # Exactly the 8 yearly harmonic columns, interleaved per-harmonic
    # (y_sin1, y_cos1, y_sin2, ...); no day-of-week terms.
    expected_order = [col for k in range(1, main.SEASONALITY_HARMONICS + 1)
                      for col in (f"y_sin{k}", f"y_cos{k}")]
    assert list(out.columns) == ["timestamp", *expected_order]
    assert sorted(main.SEASONALITY_COLS) == sorted(expected_order)
    assert len(main.SEASONALITY_COLS) == 8
    assert not any(col.startswith("dow_") for col in main.SEASONALITY_COLS)
    assert all(np.isfinite(out[col]).all() for col in main.SEASONALITY_COLS)
    assert all(out[col].between(-1.0, 1.0).all() for col in main.SEASONALITY_COLS)
    # Jan 1 is day-of-year 1: exact formula check for the k=1 harmonics.
    assert out.loc[0, "y_sin1"] == pytest.approx(np.sin(2 * np.pi * 1 / 365.25))
    assert out.loc[0, "y_cos1"] == pytest.approx(np.cos(2 * np.pi * 1 / 365.25))
    # Determinism: the same day-of-year in different years yields identical
    # values (pure function of the timestamp — nothing stored, nothing forecast).
    assert out.loc[0, "y_sin2"] == pytest.approx(out.loc[3, "y_sin2"])
    assert out.loc[0, "y_cos3"] == pytest.approx(out.loc[3, "y_cos3"])


@pytest.mark.parametrize("price_type, target_name", [
    ("retail", "AP_retail_rs_per_metric_quintal"),
    ("wholesale", "AP_wholesale_rs_per_metric_quintal"),
    ("mandi_modal", "AP_mandi_modal_rs_per_metric_quintal"),
    ("arrival", "AP_arrival_metric_quintal"),
])
def test_daily_forecast_context_and_future_include_seasonality(
        monkeypatch, tmp_path, price_type, target_name):
    """Every daily target — including arrival — sees harmonics on both sides."""
    client = client_with_fake(monkeypatch, tmp_path)
    response = client.get(
        f"/api/graphs/ap-retail?price_types={price_type}"
        "&start_date=2026-10-27&end_date=2026-11-02",
        headers=auth_headers(),
    )
    assert response.status_code == 200, response.text
    # The same target may be run twice when it is also a covariate pre-forecast
    # (wholesale, mandi_modal, arrival). Both runs must carry the harmonics.
    matching = [c for c in FakeChronosPipeline.calls if c["target"] == target_name]
    assert matching
    for call in matching:
        for column in main.SEASONALITY_COLS:
            assert column in call["columns"]
            assert column in call["future_columns"]
        assert not any(col.startswith("dow_") for col in call["columns"])
        assert not any(col.startswith("dow_") for col in call["future_columns"])
    # Persisted metadata truthfully records the full effective context + marker,
    # including for grids containing non-retail targets. Arrival-only requests
    # stay live and never persist a grid, so they have no run to inspect.
    run = history_store.get_latest_forecast("graph1_ap_prices")
    if price_type == "arrival":
        assert run is None
    else:
        assert run is not None
        assert set(run["metadata"]["context_columns"]) >= set(main.SEASONALITY_COLS)
        assert run["metadata"]["model_context_version"] == main.MODEL_CONTEXT_VERSION


def test_every_daily_model_call_carries_seasonality(monkeypatch, tmp_path):
    """Univariate covariate pre-forecasts get harmonics too, not just targets."""
    client = client_with_fake(monkeypatch, tmp_path)
    response = client.get(
        "/api/graphs/ap-retail?price_types=retail&start_date=2026-10-27&end_date=2026-11-02",
        headers=auth_headers(),
    )
    assert response.status_code == 200, response.text
    # One retail request rebuilds the full grid: 3 univariate pre-forecasts
    # (wholesale, mandi_modal, arrival) + 3 target runs = 6 Chronos calls.
    assert len(FakeChronosPipeline.calls) == 6
    for call in FakeChronosPipeline.calls:
        assert set(main.SEASONALITY_COLS) <= set(call["columns"])
        assert set(main.SEASONALITY_COLS) <= set(call["future_columns"])
        # Harmonics are deterministic calendar values, stored nowhere.
        assert call["freq"] == "D"


def test_seasonality_adds_no_extra_model_calls(monkeypatch, tmp_path):
    client = client_with_fake(monkeypatch, tmp_path)
    response = client.get(
        "/api/graphs/ap-retail?price_types=retail&start_date=2026-10-27&end_date=2026-11-02",
        headers=auth_headers(),
    )
    assert response.status_code == 200, response.text
    # One AP request rebuilds the full canonical grid (retail/wholesale/
    # mandi_modal): 3 univariate covariate pre-forecasts + 3 target runs. The
    # shared covariate pre-forecasts are deduplicated by _PREDICTION_CACHE, and
    # seasonality is computed from dates — never inferred — so the call count
    # is exactly what it was before seasonality existed.
    assert len(FakeChronosPipeline.calls) == 6


def test_runs_from_older_model_context_are_rebuilt_not_served(monkeypatch, tmp_path):
    client = client_with_fake(monkeypatch, tmp_path)
    first = client.get(
        "/api/graphs/ap-retail?price_types=retail&start_date=2026-10-27&end_date=2026-11-02",
        headers=auth_headers(),
    )
    assert first.status_code == 200, first.text
    original = history_store.get_latest_forecast("graph1_ap_prices")
    assert original["metadata"]["model_context_version"] == main.MODEL_CONTEXT_VERSION

    # Simulate a run persisted by the previous code version: strip the marker.
    legacy_metadata = {k: v for k, v in original["metadata"].items()
                       if k != "model_context_version"}
    db = db_client.get_db(TEST_DB_NAME)
    db["forecast_runs"].update_one(
        {"run_id": original["run_id"]},
        {"$set": {"metadata_json": json.dumps(legacy_metadata)}},
    )
    main._PREDICTION_CACHE.clear()

    second = client.get(
        "/api/graphs/ap-retail?price_types=retail&start_date=2026-10-27&end_date=2026-11-02",
        headers=auth_headers(),
    )
    assert second.status_code == 200, second.text
    # The marker-less run was never served: a fresh run was persisted instead.
    rebuilt = history_store.get_latest_forecast("graph1_ap_prices")
    assert rebuilt["run_id"] > original["run_id"]
    assert rebuilt["metadata"]["model_context_version"] == main.MODEL_CONTEXT_VERSION
    # Same data, same fake pipeline → the rebuilt grid serves identical values.
    assert second.json()["forecast"] == first.json()["forecast"]


# ---------------------------------------------------------------------------
# Graph 6: optional historical arrivals alongside the backtest rows
# ---------------------------------------------------------------------------

def test_backtest_arrivals_param_returns_history_rows(monkeypatch, tmp_path):
    client = client_with_fake(monkeypatch, tmp_path)
    response = client.get(
        "/api/graphs/backtest?start_date=2026-10-23&end_date=2026-10-25&arrivals=true",
        headers=auth_headers(),
    )
    assert response.status_code == 200, response.text
    body = response.json()

    assert body["graph"] == "backtest"
    arrivals = body["arrivals"]
    assert [row["date"] for row in arrivals] == ["2026-10-23", "2026-10-24", "2026-10-25"]
    assert body["arrival_rows"] == 3
    for row in arrivals:
        assert row["state"] == "AP"
        assert row["state_name"] == "Andhra Pradesh"
        assert row["series"] == "arrival"
        assert row["unit"] == "metric quintals/day"
        assert row["actual_arrival_metric_quintal"] >= 0
    # Fixture arrival is 10 t/day on the first row -> 100 metric quintals/day.
    assert arrivals[0]["actual_arrival_metric_quintal"] == 100


def test_backtest_omits_arrivals_unless_requested(monkeypatch, tmp_path):
    client = client_with_fake(monkeypatch, tmp_path)
    body = client.get(
        "/api/graphs/backtest?start_date=2026-10-23&end_date=2026-10-25",
        headers=auth_headers(),
    ).json()

    assert "arrivals" not in body
    assert "arrival_rows" not in body
    # Metrics and the backtest row contract are unchanged by the option.
    assert {"rows", "metrics", "total_rows", "rows_with_actual"} <= set(body)


def test_backtest_arrivals_do_not_change_rows_or_metrics(monkeypatch, tmp_path):
    client = client_with_fake(monkeypatch, tmp_path)
    headers = auth_headers()
    # Build live backtest rows from the saved Graph 1 retail run.
    client.get(
        "/api/graphs/ap-retail?price_types=retail&start_date=2026-10-29&end_date=2026-11-02",
        headers=headers,
    )
    params = "?start_date=2026-10-23&end_date=2026-11-02"
    plain = client.get(f"/api/graphs/backtest{params}", headers=headers).json()
    with_arrivals = client.get(
        f"/api/graphs/backtest{params}&arrivals=true", headers=headers).json()

    assert with_arrivals["rows"] == plain["rows"]
    assert with_arrivals["metrics"] == plain["metrics"]
    assert with_arrivals["total_rows"] == plain["total_rows"]
    assert with_arrivals["arrival_rows"] == len(with_arrivals["arrivals"])


def test_backtest_arrivals_empty_when_no_window_is_known(monkeypatch, tmp_path):
    client = client_with_fake(monkeypatch, tmp_path)
    headers = auth_headers()
    body = client.get("/api/graphs/backtest?arrivals=true", headers=headers).json()

    # No stored backtest rows yet and no explicit dates -> empty list, not an error.
    assert body["arrivals"] == []
    assert body["arrival_rows"] == 0

    # A single explicit date far beyond any stored row also stays safe
    # (no span to close), regardless of background test-data activity.
    one_sided = client.get(
        "/api/graphs/backtest?start_date=2030-01-01&arrivals=true", headers=headers).json()
    assert one_sided["arrivals"] == []
    assert one_sided["arrival_rows"] == 0


def test_backtest_rows_are_forecast_only(monkeypatch, tmp_path):
    client = client_with_fake(monkeypatch, tmp_path)
    headers = auth_headers()
    # Build live backtest rows from the saved Graph 1 retail run.
    client.get(
        "/api/graphs/ap-retail?price_types=retail"
        "&start_date=2026-10-29&end_date=2026-11-02", headers=headers)
    # No date filter: return whatever forecast rows the API has stored. The
    # exact forecast window depends on the newest Graph 1 run in the store.
    body = client.get("/api/graphs/backtest", headers=headers).json()

    assert body["rows"]
    for row in body["rows"]:
        # Actuals are returned once via actual_retail, never inside backtest rows.
        assert "actual" not in row
        assert {"date", "forecast", "lower", "upper", "source", "origin"} <= set(row)
        assert row["forecast"] is not None
    # Metrics and the history arrays are unaffected by the row contract.
    assert body["metrics"]["overall"]
    assert body["actual_retail"]
    assert body["actual_arrivals"]


# ---------------------------------------------------------------------------
# Graph 6: full AP actual history (retail + arrivals), always returned
# ---------------------------------------------------------------------------

def test_backtest_history_is_always_returned_for_ap(monkeypatch, tmp_path):
    client = client_with_fake(monkeypatch, tmp_path)
    body = client.get("/api/graphs/backtest", headers=auth_headers()).json()

    dates = ["2026-10-23", "2026-10-24", "2026-10-25"]
    assert body["actual_retail_rows"] == 3
    assert body["actual_arrival_rows"] == 3
    assert [row["date"] for row in body["actual_retail"]] == dates
    assert [row["date"] for row in body["actual_arrivals"]] == dates
    assert {row["state"] for row in body["actual_retail"]} == {"AP"}
    assert {row["state"] for row in body["actual_arrivals"]} == {"AP"}

    retail = body["actual_retail"][0]
    assert retail["state"] == "AP"
    assert retail["price_type"] == "retail"
    assert retail["price_type_label"] == "Retail price"
    assert isinstance(retail["actual_price_rs_kg"], (int, float))
    assert retail["actual_price_rs_kg"] >= 0

    arrival = body["actual_arrivals"][0]
    assert arrival["state"] == "AP"
    assert arrival["state_name"] == "Andhra Pradesh"
    assert arrival["series"] == "arrival"
    assert arrival["actual_arrival_metric_quintal"] == pytest.approx(100.0)
    assert arrival["unit"] == "metric quintals/day"


def test_backtest_history_respects_date_range(monkeypatch, tmp_path):
    client = client_with_fake(monkeypatch, tmp_path)
    body = client.get(
        "/api/graphs/backtest?start_date=2026-10-24&end_date=2026-10-25",
        headers=auth_headers()).json()

    assert [row["date"] for row in body["actual_retail"]] == [
        "2026-10-24", "2026-10-25"]
    assert [row["date"] for row in body["actual_arrivals"]] == [
        "2026-10-24", "2026-10-25"]
    assert body["actual_retail_rows"] == 2
    assert body["actual_arrival_rows"] == 2


def test_backtest_history_clips_range_to_available_data(monkeypatch, tmp_path):
    client = client_with_fake(monkeypatch, tmp_path)
    headers = auth_headers()
    all_dates = ["2026-10-23", "2026-10-24", "2026-10-25"]

    # Both bounds wider than the store: clip to what actually exists.
    wide = client.get(
        "/api/graphs/backtest?start_date=2020-01-01&end_date=2030-01-01",
        headers=headers).json()
    assert [row["date"] for row in wide["actual_retail"]] == all_dates
    assert [row["date"] for row in wide["actual_arrivals"]] == all_dates

    # One-sided ranges extend to the nearest available edge.
    end_only = client.get(
        "/api/graphs/backtest?end_date=2026-10-24", headers=headers).json()
    assert [row["date"] for row in end_only["actual_retail"]] == [
        "2026-10-23", "2026-10-24"]
    start_only = client.get(
        "/api/graphs/backtest?start_date=2026-10-24", headers=headers).json()
    assert [row["date"] for row in start_only["actual_retail"]] == [
        "2026-10-24", "2026-10-25"]


def test_backtest_empty_when_range_has_no_data(monkeypatch, tmp_path):
    client = client_with_fake(monkeypatch, tmp_path)
    body = client.get(
        "/api/graphs/backtest?start_date=2030-01-01&end_date=2030-01-05",
        headers=auth_headers()).json()

    assert body["actual_retail"] == []
    assert body["actual_arrivals"] == []
    assert body["actual_retail_rows"] == 0
    assert body["actual_arrival_rows"] == 0
    assert body["rows"] == []
    assert body["metrics"]["last_actual_date"] is None
    assert body["parts"]["history"]["retail"]["rows"] == 0
    assert body["parts"]["backtest"]["start"] is None
    assert body["parts"]["backtest"]["forecast"]["rows"] == 0
    assert body["parts"]["live"]["forecast"]["rows"] == 0
    assert body["parts"]["latest"] is None


def test_backtest_parts_split_history_backtest_and_live(monkeypatch, tmp_path):
    client = client_with_fake(monkeypatch, tmp_path)
    # One imported historical backtest row anchors the middle part. The actual
    # on 2026-10-25 sits inside the backtest window even though no forecast row
    # was stored for that date (the newest Graph 1 origin is later).
    db_client.get_db(TEST_DB_NAME)["backtest"].insert_one({
        "date": "2026-10-24", "actual": 40.5, "forecast": 41.0,
        "lower": 39.0, "upper": 43.0, "source": "csv_backtest", "origin": None,
    })
    body = client.get(
        "/api/graphs/backtest?start_date=2026-10-23&end_date=2026-10-25",
        headers=auth_headers()).json()
    parts = body["parts"]

    assert parts["history"]["retail"] == {
        "start": "2026-10-23", "end": "2026-10-23", "rows": 1}
    assert parts["history"]["arrivals"]["rows"] == 1
    assert parts["backtest"]["start"] == "2026-10-24"
    assert parts["backtest"]["end"] == "2026-10-24"
    assert parts["backtest"]["retail"] == {
        "start": "2026-10-24", "end": "2026-10-24", "rows": 1}
    assert parts["backtest"]["forecast"]["rows"] == 1
    assert parts["live"]["retail"] == {
        "start": "2026-10-25", "end": "2026-10-25", "rows": 1}
    assert parts["live"]["forecast"]["rows"] == 0
    # Newest point is an observed actual with no stored forecast.
    assert parts["latest"]["date"] == "2026-10-25"
    assert parts["latest"]["source"] == "observed"
    assert parts["latest"]["is_forecast_only"] is False
    # Every record carries its part label.
    assert [r["part"] for r in body["actual_retail"]] == [
        "history", "backtest", "live"]
    assert [r["part"] for r in body["rows"]] == ["backtest"]
    # The parts only describe records already returned by the endpoint.
    assert sum(parts[p]["retail"]["rows"]
               for p in ("history", "backtest", "live")) == \
        body["actual_retail_rows"]


def test_backtest_parts_actual_only_range_has_empty_forecast_parts(monkeypatch, tmp_path):
    client = client_with_fake(monkeypatch, tmp_path)
    # A past range with actuals but before any stored forecast, mirroring the
    # user's 2022-2023 example: only the history part is populated.
    body = client.get(
        "/api/graphs/backtest?start_date=2026-10-23&end_date=2026-10-23",
        headers=auth_headers()).json()
    parts = body["parts"]

    assert body["rows"] == []
    assert parts["history"]["retail"]["rows"] == 1
    assert parts["backtest"]["start"] is None
    assert parts["backtest"]["forecast"]["rows"] == 0
    assert parts["live"]["forecast"]["rows"] == 0
    latest = parts["latest"]
    assert latest["date"] == "2026-10-23"
    assert latest["actual_price_rs_kg"] == pytest.approx(
        body["actual_retail"][0]["actual_price_rs_kg"])
    assert latest["forecast"] is None and latest["lower"] is None
    assert latest["source"] == "observed"
    assert latest["is_forecast_only"] is False


def test_backtest_history_keys_present_by_default(monkeypatch, tmp_path):
    client = client_with_fake(monkeypatch, tmp_path)
    headers = auth_headers()
    body = client.get("/api/graphs/backtest", headers=headers).json()
    for key in ("actual_retail", "actual_arrivals",
                "actual_retail_rows", "actual_arrival_rows"):
        assert key in body
    assert body["actual_retail_rows"] == len(body["actual_retail"])
    assert body["actual_arrival_rows"] == len(body["actual_arrivals"])
    assert {row["state"] for row in body["actual_retail"]} == {"AP"}
    assert {row["state"] for row in body["actual_arrivals"]} == {"AP"}

    # The retired ?history=true flag is accepted (ignored) for old callers and
    # returns exactly the same full-history arrays.
    legacy = client.get("/api/graphs/backtest?history=true", headers=headers).json()
    for key in ("actual_retail", "actual_arrivals",
                "actual_retail_rows", "actual_arrival_rows"):
        assert legacy[key] == body[key]

    # Legacy windowed option stays independent.
    assert "arrivals" not in body


def test_backtest_history_does_not_change_rows_or_metrics(monkeypatch, tmp_path):
    client = client_with_fake(monkeypatch, tmp_path)
    headers = auth_headers()
    # Build live backtest rows from the saved Graph 1 retail run.
    client.get(
        "/api/graphs/ap-retail?price_types=retail"
        "&start_date=2026-10-29&end_date=2026-11-02", headers=headers)
    params = "?start_date=2026-10-23&end_date=2026-11-02"
    plain = client.get(f"/api/graphs/backtest{params}", headers=headers).json()
    legacy = client.get(f"/api/graphs/backtest{params}&history=true",
                        headers=headers).json()

    for key in ("rows", "metrics", "total_rows", "rows_with_actual",
                "actual_retail", "actual_arrivals",
                "actual_retail_rows", "actual_arrival_rows"):
        assert legacy[key] == plain[key]
    assert plain["actual_retail_rows"] == len(plain["actual_retail"])
    assert plain["actual_arrival_rows"] == len(plain["actual_arrivals"])
