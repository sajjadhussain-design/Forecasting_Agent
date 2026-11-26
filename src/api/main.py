"""Graph-specific Chronos-2 forecasting API for the onion forecasting MVP.

Daily observation prices are stored in MongoDB as INR per metric quintal. Chronos-2
sees those source units; only predicted price quantiles are converted to INR/kg before
being returned and persisted in forecast_values. Graph 3 monthly observations and
forecasts remain in tonnes per month.
"""
from __future__ import annotations

import asyncio
import concurrent.futures
import hashlib
import json
import logging
import math
import os
import threading
import time
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from dotenv import load_dotenv
from fastapi import FastAPI, Header, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent / "src" / "data_layer"))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent / "src" / "api"))
from history_store import (
    CSV_PATH, PRICE_COLUMNS, QUANTITY_COLUMNS,
    STATE_CODES, STATE_NAMES, get_latest_forecast, get_latest_run_meta,
    ingestion_status, list_forecast_runs,
    load_ap_monthly_history, load_daily_price_history, load_monthly_retail_history,
    save_forecast_run, sync_model_ready_csv,
)
import history_store  # for store_label() (MongoDB store identity in /health)
from db_client import get_db  # direct read-only access for district collections

ROOT = Path(__file__).resolve().parent.parent.parent
load_dotenv(ROOT / "config" / ".env")
logging.basicConfig(level=os.getenv("LOG_LEVEL", "INFO"))
logger = logging.getLogger("onion-forecast-api")
MODEL_ID = os.getenv("CHRONOS_MODEL_ID", "amazon/chronos-2")
MAX_FORECAST_HORIZON_DAYS = 180
QUANTILES = [0.1, 0.5, 0.9]
# Derived per-day forecast confidence (tolerance-band probability). The spread
# multiplier k scales the Chronos-2 P10/P90 spread. k is backtest-calibrated per
# price series via split-conformal calibration (0.80 two-sided distance-to-median
# coverage, pooled across 90/180/365-day rolling-origin backtest horizons;
# evidence CSVs in data/calibration/): retail 1.266404, wholesale 1.084111,
# mandi_modal 1.260045. Per-series env keys
# (ONION_CONFIDENCE_SPREAD_K_RETAIL/_WHOLESALE/_MANDI_MODAL) override the single
# ONION_CONFIDENCE_SPREAD_K; unset per-series keys fall back to that single value.
CONFIDENCE_SPREAD_K = float(os.getenv("ONION_CONFIDENCE_SPREAD_K", "1.2"))
CONFIDENCE_TOLERANCE_PCT = float(os.getenv("ONION_CONFIDENCE_TOLERANCE_PCT", "0.05"))
CONFIDENCE_K_CALIBRATED = os.getenv("ONION_CONFIDENCE_K_CALIBRATED", "").strip() == "1"

_CONFIDENCE_K_ENV_KEYS = {
    "retail": "ONION_CONFIDENCE_SPREAD_K_RETAIL",
    "wholesale": "ONION_CONFIDENCE_SPREAD_K_WHOLESALE",
    "mandi_modal": "ONION_CONFIDENCE_SPREAD_K_MANDI_MODAL",
}


def _load_confidence_spread_ks() -> dict[str, float]:
    """Resolve the per-series spread multiplier k from the environment.

    Each series reads ONION_CONFIDENCE_SPREAD_K_<SERIES> when set and otherwise
    falls back to the single ONION_CONFIDENCE_SPREAD_K (and to the historic
    default 1.2 when neither is configured). Raises ValueError with the exact
    offending key when a configured value is not numeric.
    """
    resolved: dict[str, float] = {}
    for price_type, env_key in _CONFIDENCE_K_ENV_KEYS.items():
        raw = os.getenv(env_key, "").strip()
        source = env_key
        if not raw:
            raw = os.getenv("ONION_CONFIDENCE_SPREAD_K", "1.2")
            source = "ONION_CONFIDENCE_SPREAD_K"
        try:
            resolved[price_type] = float(raw)
        except ValueError as exc:
            raise ValueError(f"{source} must be a number, got {raw!r}") from exc
    return resolved


CONFIDENCE_SPREAD_K_BY_PRICE_TYPE = _load_confidence_spread_ks()
Z90 = 1.2815515655446004  # standard normal z-score of the 0.9 quantile
ALLOWED_HORIZONS = (7, 14, 30, 60, 90, 180)
PRICE_TYPES = {"RETAIL": "retail",
               "WHOLESALE": "wholesale", "MANDI_MODAL": "mandi_modal",
               "ARRIVAL": "arrival"}
PRICE_LABELS = {"retail": "Retail price",
                "wholesale": "Wholesale price", "mandi_modal": "Mandi modal price",
                "arrival": "Daily mandi arrivals"}
# NOTE: "arrival" is a QUANTITY series (metric quintals/day), not a ₹/kg price.
# It is forecast univariately (model context = timestamp + arrival + the same
# yearly harmonics), has no confidence score (calibration covers the three price
# series only), and is
# supported by Graph 1 (/api/graphs/ap-retail) only: Graph 2 rejects it and the
# INR/kg precompute grid excludes it.

MONTHLY_RETAIL_FEATURES = {
    "wholesale": "wholesale_price_rs_kg",
    "arrival": "arrival_t_month",
    "mandi": "mandi_price_rs_kg",
    "retail": "retail_price_rs_kg",
    "production": "production_t_month",
    "consumption": "consumption_t_month",
}

# DB-first serving: Graph 1/2 responses are sliced from the latest precomputed
# MongoDB run (a full-grid forecast of one horizon) instead of running Chronos-2
# on every click. A background scheduler regenerates the grid every
# PRECOMPUTE_REFRESH_DAYS days; the model runs on the request path only when no
# fresh run covers the requested selection (fallback = on-demand inference).
PRECOMPUTE_SCHEDULER_ENABLED = os.getenv("PRECOMPUTE_SCHEDULER_ENABLED", "1") != "0"
PRECOMPUTE_HORIZON_DAYS = min(
    max(1, int(os.getenv("PRECOMPUTE_HORIZON_DAYS", "180"))), MAX_FORECAST_HORIZON_DAYS)
PRECOMPUTE_REFRESH_DAYS = max(1, int(os.getenv("PRECOMPUTE_REFRESH_DAYS", "5")))
PRECOMPUTE_CHECK_INTERVAL_MIN = max(1, int(os.getenv("PRECOMPUTE_CHECK_INTERVAL_MIN", "15")))

app = FastAPI(
    title="Onion Forecasting MVP API",
    version="3.0.0",
    description=(
        "Graph-specific Chronos-2 forecasts. Historical price observations are stored in ₹/metric quintal; "
        "forecasted prices are converted to ₹/kg and persisted to MongoDB."
    ),
)

# Chatbot (Architecture A): read-only Groq tool-calling assistant over /api/chat.
from chatbot.chat_router import router as chat_router  # noqa: E402

# JWT logins (auth.py + auth_router.py): POST /api/auth/login and /api/auth/refresh
# are the only public /api/* routes; everything else requires a Bearer JWT.
import auth  # noqa: E402
from auth_router import router as auth_router  # noqa: E402

# Register CORS AFTER the authentication middleware.
# Default: allow every origin ("*"). Override with CORS_ORIGINS in config/.env
# (comma-separated, e.g. "http://localhost:3000,http://192.168.1.245:8080")
# to restrict where a browser may call this API from.
allowed_origins = [
    x.strip()
    for x in os.getenv("CORS_ORIGINS", "*").split(",")
    if x.strip()
]

app.add_middleware(
    CORSMiddleware,
    allow_origins=allowed_origins,
    allow_credentials=False,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["*"],
)

app.include_router(chat_router)
app.include_router(auth_router)


# ---------------------------------------------------------------------------
# In-process UPAg Dash ingestion schedule (APScheduler).
#
# Replaces the former OS schedulers (the Windows Task Scheduler task
# "OnionUPAgDash6h" and the Linux cron entry): the schedule now lives inside
# the running API process. It fires the EXISTING job (pull_upag_dash.run_once,
# invoked exactly like the CLI with --once) at 00:00 / 06:00 / 12:00 / 18:00
# Asia/Kolkata. No ingestion logic is duplicated here.
#
# Gate: UPAG_DASH_ENABLED=1 (default). Any other value only skips the automated
# schedule; manual CLI runs are unaffected. On Vercel/serverless the scheduler
# never starts (BackgroundScheduler threads cannot survive invocations there).
# Keep ONE API process/replica with the schedule enabled - every extra process
# would duplicate the runs (the job's lock file only serializes overlaps).
# ---------------------------------------------------------------------------
from apscheduler.schedulers.background import BackgroundScheduler
from apscheduler.triggers.cron import CronTrigger

import pull_upag_dash  # noqa: E402  (data_layer; provides the scheduled job)

INGESTION_JOB_ID = "upag-dash-ingestion"
INGESTION_HOURS = "0,6,12,18"
INGESTION_TIMEZONE = "Asia/Kolkata"
_INGESTION_SCHEDULER: BackgroundScheduler | None = None


def _ingestion_enabled() -> bool:
    return os.getenv("UPAG_DASH_ENABLED", "1").strip().lower() == "1"


def _running_on_vercel() -> bool:
    # The Vercel Python runtime sets VERCEL/VERCEL_ENV automatically.
    return bool(os.getenv("VERCEL") or os.getenv("VERCEL_ENV"))


def _build_ingestion_trigger() -> CronTrigger:
    return CronTrigger(hour=INGESTION_HOURS, minute=0, timezone=INGESTION_TIMEZONE)


def _run_scheduled_ingestion() -> dict[str, Any]:
    """The scheduled action: the existing CLI job, one run, unchanged."""
    cli_args = ["--once"]
    if datetime.now(pull_upag_dash.IST_TZ).hour >= 18:
        cli_args.append("--end-of-day")
    args = pull_upag_dash.parse_args(cli_args)
    try:
        summary = pull_upag_dash.run_once(args)
        logger.info("Scheduled UPAg Dash ingestion finished: %s", summary)
        return summary
    except Exception:
        logger.exception("Scheduled UPAg Dash ingestion failed")
        return {"status": "error"}


def _start_ingestion_scheduler() -> BackgroundScheduler | None:
    global _INGESTION_SCHEDULER
    if _running_on_vercel():
        logger.info("UPAg Dash ingestion schedule NOT started (Vercel/serverless deployment).")
        return None
    if not _ingestion_enabled():
        logger.info("UPAg Dash ingestion schedule disabled (UPAG_DASH_ENABLED is not 1).")
        return None
    if _INGESTION_SCHEDULER is not None and _INGESTION_SCHEDULER.running:
        logger.info("UPAg Dash ingestion schedule already running (single instance kept).")
        return _INGESTION_SCHEDULER
    scheduler = BackgroundScheduler(timezone=INGESTION_TIMEZONE, daemon=True)
    scheduler.add_job(
        _run_scheduled_ingestion,
        trigger=_build_ingestion_trigger(),
        id=INGESTION_JOB_ID,
        name="UPAg Dash ingestion (00:00/06:00/12:00/18:00 Asia/Kolkata)",
        replace_existing=True,
        max_instances=1,        # one run at a time
        coalesce=True,          # missed runs collapse into a single run
        misfire_grace_time=3600,
    )
    scheduler.start()
    _INGESTION_SCHEDULER = scheduler
    logger.info(
        "UPAg Dash ingestion schedule started in-process: hour=%s minute=0 %s "
        "(Asia/Kolkata), max_instances=1, coalesce=True, misfire_grace_time=3600s.",
        INGESTION_HOURS, "daily")
    return scheduler


def _stop_ingestion_scheduler() -> None:
    global _INGESTION_SCHEDULER
    scheduler = _INGESTION_SCHEDULER
    _INGESTION_SCHEDULER = None
    if scheduler is not None and scheduler.running:
        scheduler.shutdown(wait=False)  # the process is exiting; don't block on a running tick
        logger.info("UPAg Dash ingestion schedule stopped.")


def _run_ingestion_recovery_on_startup() -> None:
    """On restart, fill the full range between the DB and yesterday."""
    if _running_on_vercel() or not _ingestion_enabled():
        return
    try:
        args = pull_upag_dash.parse_args(["--once", "--recovery"])
        summary = pull_upag_dash.run_recovery(args)
        logger.info("Startup UPAg Dash recovery finished: %s", summary)
    except Exception:
        logger.exception("Startup UPAg Dash recovery failed")


@app.on_event("startup")
async def _start_ingestion_schedule_on_startup() -> None:
    _run_ingestion_recovery_on_startup()
    _start_ingestion_scheduler()


@app.on_event("shutdown")
async def _stop_ingestion_schedule_on_shutdown() -> None:
    _stop_ingestion_scheduler()


# Keep model initialization single-flight while startup warm-up and an early
# forecast request may run concurrently.
_PIPELINE: Any | None = None
_PIPELINE_LOCK = threading.Lock()


def _initialize_model_and_scheduler() -> None:
    start = time.time()
    logger.info("Pre-warming Chronos-2 pipeline at server startup...")
    try:
        pipeline = get_pipeline()
        logger.info(
            "Chronos-2 pipeline pre-warmed in %.1fs on %s (model=%s)",
            time.time() - start,
            pipeline.device if hasattr(pipeline, "device") else "unknown",
            MODEL_ID,
        )
    except Exception:
        logger.exception("Failed to pre-warm Chronos-2 pipeline; forecasts will be slower until first successful call.")
    # Start the precomputed-forecast scheduler: regenerate the full-grid runs in
    # MongoDB when the latest one is >= PRECOMPUTE_REFRESH_DAYS old (strict
    # 5-day wall-clock cadence; data ingestion does not trigger reforecast).
    global _refresh_thread
    if PRECOMPUTE_SCHEDULER_ENABLED:
        if _refresh_thread is not None and _refresh_thread.is_alive():
            logger.info("Precomputed-forecast scheduler already running.")
        else:
            _refresh_thread = threading.Thread(
                target=_precompute_scheduler_loop, name="precompute-refresh", daemon=True)
            _refresh_thread.start()
    else:
        logger.info("Precomputed-forecast scheduler disabled (PRECOMPUTE_SCHEDULER_ENABLED=0).")

    # Backtest collection: seed/extend from Graph 1 retail + daily actuals (no model).
    try:
        _maybe_refresh_backtest()
    except Exception:
        logger.exception("Initial backtest refresh failed")


_initialization_thread: threading.Thread | None = None


@app.on_event("startup")
async def _prewarm_model_on_startup():
    global _initialization_thread
    if _initialization_thread is not None and _initialization_thread.is_alive():
        return
    _initialization_thread = threading.Thread(
        target=_initialize_model_and_scheduler,
        name="model-prewarm",
        daemon=True,
    )
    _initialization_thread.start()


# Only these two /api/* paths accept unauthenticated requests; they issue the
# tokens every other /api/* route requires. /api/ingestion/sync-csv keeps its
# own X-Ingestion-Key check (separate trust domain, unchanged).
PUBLIC_API_PATHS = {"/api/auth/login", "/api/auth/refresh"}


@app.middleware("http")
async def authenticate_api_requests(request: Request, call_next):
    if (
        request.method != "OPTIONS"
        and request.url.path.startswith("/api/")
        and request.url.path != "/api/ingestion/sync-csv"
        and request.url.path not in PUBLIC_API_PATHS
    ):
        # Step 1 — pure JWT verification (signature, expiry, type); no I/O.
        username, rejection = auth.check_token(request)
        if rejection is not None:
            status, content, headers = rejection
            return JSONResponse(status_code=status, content=content, headers=headers)

        # Step 2 — account status from MongoDB (deleted/disabled users are
        # revoked instantly). The lookup is blocking, so it runs in the default
        # executor to keep the event loop responsive.
        account_rejection = await asyncio.get_running_loop().run_in_executor(
            None, auth.check_user_active, username)
        if account_rejection is not None:
            status, content, headers = account_rejection
            return JSONResponse(status_code=status, content=content, headers=headers)

    return await call_next(request)


def get_data() -> pd.DataFrame:
    try:
        return load_daily_price_history()
    except Exception as exc:
        logger.exception("Could not load daily price history")
        raise HTTPException(
            status_code=500, detail=f"Could not load daily price history: {exc}") from exc


def get_monthly_data() -> pd.DataFrame:
    try:
        return load_ap_monthly_history()
    except Exception as exc:
        logger.exception("Could not load monthly AP quantity history")
        raise HTTPException(
            status_code=500, detail=f"Could not load monthly AP quantity history: {exc}") from exc


def get_monthly_retail_data() -> pd.DataFrame:
    try:
        return load_monthly_retail_history()
    except Exception as exc:
        logger.exception("Could not load monthly retail history from MongoDB")
        raise HTTPException(
            status_code=500,
            detail=f"Could not load monthly retail history from MongoDB: {exc}",
        ) from exc


def get_pipeline() -> Any:
    global _PIPELINE
    if _PIPELINE is not None:
        return _PIPELINE
    with _PIPELINE_LOCK:
        if _PIPELINE is None:
            try:
                import torch
                from chronos import Chronos2Pipeline
            except ImportError as exc:
                raise RuntimeError(
                    "Chronos-2 dependencies are missing. Activate the project's virtual environment and run: "
                    "pip install -r requirements.txt"
                ) from exc
            device = "cuda" if torch.cuda.is_available() else "cpu"
            logger.info(
                "Loading %s on %s; first load may download model weights", MODEL_ID, device)
            _PIPELINE = Chronos2Pipeline.from_pretrained(MODEL_ID, device_map=device)
    return _PIPELINE


def _validate_horizon(horizon_days: int) -> int:
    if not 1 <= horizon_days <= MAX_FORECAST_HORIZON_DAYS:
        raise HTTPException(
            status_code=422,
            detail=f"Forecast horizon must be between 1 and {MAX_FORECAST_HORIZON_DAYS} days.")
    return horizon_days


def _date_range_horizon(data: pd.DataFrame, start_date: date, end_date: date) -> int:
    if start_date > end_date:
        raise HTTPException(
            status_code=422, detail="start_date must be on or before end_date.")

    last_observation = pd.Timestamp(data["timestamp"].max()).date()
    requested_horizon = max(0, (end_date - last_observation).days)
    return min(requested_horizon, MAX_FORECAST_HORIZON_DAYS)


def _forecast_limit_end_date(data: pd.DataFrame, requested_end_date: date) -> date:
    last_observation = pd.Timestamp(data["timestamp"].max()).date()
    latest_supported_date = last_observation + pd.Timedelta(days=MAX_FORECAST_HORIZON_DAYS)
    return min(requested_end_date, latest_supported_date)


def _forecast_limit_warning(requested_end_date: date, limit_end_date: date) -> str | None:
    if requested_end_date <= limit_end_date:
        return None
    return (
        f"Requested end_date {requested_end_date.isoformat()} is beyond the "
        f"{MAX_FORECAST_HORIZON_DAYS}-day forecast limit. Forecasts are returned "
        f"through {limit_end_date.isoformat()} (the maximum supported date)."
    )


def _actual_end_date(requested_end_date: date) -> date:
    return min(requested_end_date, date.today())


def _run_async(blocking_func, *args, **kwargs):
    """Offload blocking inference to the default ThreadPoolExecutor (latency fix #4)."""
    loop = asyncio.get_running_loop()
    with concurrent.futures.ThreadPoolExecutor() as pool:
        return loop.run_in_executor(pool, blocking_func, *args, **kwargs)


def _forecast_display_start_date(
    data: pd.DataFrame, start_date: date, end_date: date
) -> date | None:
    last_observation = pd.Timestamp(data["timestamp"].max()).date()
    forecast_start = max(start_date, date.today(), last_observation + pd.Timedelta(days=1))
    return forecast_start if forecast_start <= end_date else None


def _parse_list(raw: str, allowed: set[str], label: str) -> list[str]:
    values = [part.strip().upper() for part in raw.split(",") if part.strip()]
    if not values:
        raise HTTPException(
            status_code=422, detail=f"Select at least one {label}.")
    unknown = sorted(set(values) - allowed)
    if unknown:
        raise HTTPException(
            status_code=422, detail=f"Unsupported {label}: {unknown}. Allowed values: {sorted(allowed)}")
    return list(dict.fromkeys(values))


def _future_dates(data: pd.DataFrame, horizon: int, freq: str = "D") -> pd.DataFrame:
    last_date = pd.Timestamp(data["timestamp"].max()).normalize()
    next_date = last_date + (pd.offsets.MonthBegin(1) if freq == "MS" else pd.Timedelta(days=1))
    dates = pd.date_range(next_date, periods=horizon, freq=freq)
    return pd.DataFrame({"item_id": [str(data["item_id"].iloc[0])] * horizon, "timestamp": dates})


# Deterministic Fourier seasonality for ALL daily state series (Graphs 1/2:
# retail, wholesale, mandi_modal and arrival): K yearly harmonics of
# day-of-year. Pure functions of the timestamp —
# computed on the context slice and on the future frame at inference time,
# never persisted (recomputing costs <1 ms vs a network round trip to read a
# table). The 365.25 divisor is the average year length: it keeps the annual
# phase aligned with the seasons across leap years. Day-of-week terms were
# evaluated and dropped from the spec (no reliable weekly cycle).
SEASONALITY_HARMONICS = 4
SEASONALITY_COLS = [f"y_sin{k}" for k in range(1, SEASONALITY_HARMONICS + 1)] + \
                   [f"y_cos{k}" for k in range(1, SEASONALITY_HARMONICS + 1)]


def add_seasonality(d: pd.DataFrame, K: int = SEASONALITY_HARMONICS) -> pd.DataFrame:
    """Add yearly Fourier (sin/cos) harmonic columns derived from `timestamp`.

    Mutates and returns the frame; `timestamp` must be datetime64. Applied
    identically to history rows and to future rows, so the model sees the same
    covariates on both sides of the observation/forecast boundary and every
    future date gets an exact value (nothing to forecast).
    """
    t = d["timestamp"]
    doy = t.dt.day_of_year
    for k in range(1, K + 1):
        d[f"y_sin{k}"] = np.sin(2 * np.pi * k * doy / 365.25)
        d[f"y_cos{k}"] = np.cos(2 * np.pi * k * doy / 365.25)
    return d


# Bump whenever the model input context semantics change. Stored precomputed
# runs whose metadata carries a different (or missing) version are never
# served — the request falls back to on-demand inference, which rebuilds and
# re-persists with the current context. This makes context transitions
# automatic: no manual run deletion, no mixing of old- and new-model rows.
MODEL_CONTEXT_VERSION = "all-daily-seasonality-k4-2026-11-23"


def _frame_hash(frame: pd.DataFrame) -> str:
    return hashlib.sha256(pd.util.hash_pandas_object(frame, index=True).values.tobytes()).hexdigest()[:24]


# Prediction cache with both size limit and time-based TTL (prevents stale results
# from persisting indefinitely and keeps memory bounded under concurrent load).
_PREDICTION_CACHE: dict[str, tuple[pd.DataFrame, float]] = {}
_PREDICTION_CACHE_TTL_SEC = 3600  # 1 hour TTL; refresh after ingestion changes
_PREDICTION_CACHE_MAX_SIZE = 256


def _run_target(data: pd.DataFrame, target: str, horizon: int,
                context_covariates: list[str] | None = None,
                future_covariates: pd.DataFrame | None = None,
                freq: str = "D",
                known_seasonality: bool = False) -> pd.DataFrame:
    """Run exactly one target with only its specified historical context columns.

    Chronos-2's known future covariates are supplied via future_covariates. Unknown
    future price and arrival covariates are forecast independently before use.
    With known_seasonality=True the yearly Fourier harmonic columns
    (SEASONALITY_COLS) are computed from the timestamps on BOTH the context
    slice and the future frame: they are deterministic calendar functions, so
    history rows and future dates get exact values with zero extra model runs,
    and the same formula governs both sides of the boundary.
    """
    _validate_horizon(horizon)
    context_covariates = list(context_covariates or [])
    if target not in data.columns:
        raise HTTPException(
            status_code=500, detail=f"Missing target column {target} in the history store.")
    for col in context_covariates:
        if col not in data.columns:
            raise HTTPException(
                status_code=500, detail=f"Missing context column {col} in the history store.")
    selected_cols = list(dict.fromkeys(
        ["item_id", "timestamp", *context_covariates, target]))
    context = data[selected_cols].copy()
    context["timestamp"] = pd.to_datetime(context["timestamp"])
    # Live ingestion may leave blank cells for dates UPAG did not publish.
    # They are NOT dropped: Chronos-2 masks NaN natively (context_mask =
    # ~isnan(context) in chronos2/model.py), so blank rows stay in the frame and
    # are treated as unobserved — no interpolation, no fabricated values. Keeping
    # the rows also keeps the context's last timestamp equal to the store's last
    # row, so the future dates built by _future_dates() match what Chronos
    # computes from the context (dropping rows made the two disagree by one day
    # and raised "future_df timestamps do not match").
    model_cols = [col for col in dict.fromkeys([target, *context_covariates]) if col in context.columns]
    if context.empty or not context[model_cols].notna().any().any():
        raise HTTPException(status_code=503, detail="No observed values available for forecasting context.")
    if known_seasonality:
        # Seasonality is derived, not stored: computed here rather than read
        # from the history store (hence absent from the validation loop above).
        add_seasonality(context)
    future = _future_dates(data, horizon, freq=freq)
    if future_covariates is not None and context_covariates:
        future_covariates = future_covariates.copy()
        future_covariates["timestamp"] = pd.to_datetime(
            future_covariates["timestamp"])
        future = future.merge(future_covariates[[
                              "timestamp", *context_covariates]], on="timestamp", how="left", validate="one_to_one")
        if future[context_covariates].isna().any().any():
            raise HTTPException(
                status_code=500, detail=f"Future covariate forecast missing values for target {target}.")
    if known_seasonality:
        # Exact values for the future dates (day-of-year is a calendar
        # property, not a forecast); added after the covariate merge so the
        # merge above keeps selecting only store-backed columns.
        add_seasonality(future)
    key = "|".join([_frame_hash(context), _frame_hash(
        future), target, str(horizon), freq, MODEL_ID])
    # Check cache with TTL: stale entries beyond TTL are ignored (not deleted here
    # to avoid mutation during concurrent reads; eviction is lazy on write).
    if key in _PREDICTION_CACHE:
        cached_df, cached_at = _PREDICTION_CACHE[key]
        if (time.time() - cached_at) < _PREDICTION_CACHE_TTL_SEC:
            return cached_df.copy(deep=True)
    try:
        pipeline = get_pipeline()
        result = pipeline.predict_df(
            df=context,
            future_df=future,
            id_column="item_id",
            timestamp_column="timestamp",
            target=target,
            prediction_length=horizon,
            quantile_levels=QUANTILES,
            freq=freq,
        )
    except RuntimeError as exc:
        logger.exception("Chronos-2 unavailable")
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Chronos-2 forecast failed for target %s", target)
        raise HTTPException(
            status_code=500, detail=f"Chronos-2 forecast failed for {target}: {type(exc).__name__}: {exc}") from exc
    required = {"timestamp", "target_name", "0.1", "0.5", "0.9"}
    missing = required - set(result.columns)
    if missing:
        raise HTTPException(
            status_code=500, detail=f"Chronos-2 output missing columns: {sorted(missing)}")
    result["timestamp"] = pd.to_datetime(result["timestamp"])
    # Eviction: if over max size, drop oldest (by insertion time). With concurrent
    # access we rely on Python's dict ordering being insertion-ordered (CPython 3.7+).
    while len(_PREDICTION_CACHE) >= _PREDICTION_CACHE_MAX_SIZE:
        oldest_key = next(iter(_PREDICTION_CACHE))
        _PREDICTION_CACHE.pop(oldest_key)
    _PREDICTION_CACHE[key] = (result.copy(deep=True), time.time())
    return result


def _univariate_future(data: pd.DataFrame, col: str, horizon: int,
                       freq: str = "D") -> pd.DataFrame:
    # Daily pre-forecasts of future covariates get the same calendar harmonics
    # as their target runs — on both the context and the future frame.
    result = _run_target(data, col, horizon, freq=freq,
                         known_seasonality=(freq == "D"))
    result = result.sort_values("timestamp")
    return pd.DataFrame({
        "timestamp": result["timestamp"].values,
        col: result["0.5"].astype(float).values,
    })


def _price_target_forecast(data: pd.DataFrame, state: str, price_type: str, horizon: int) -> pd.DataFrame:
    if price_type == "arrival":
        # Quantity series: univariate run — the model context is timestamp plus
        # arrival history, with the same deterministic yearly harmonics.
        return _run_target(data, QUANTITY_COLUMNS[state]["arrival"], horizon,
                           known_seasonality=True)
    target = PRICE_COLUMNS[state][price_type]
    covariates = _price_context_columns(state, price_type)[1:]
    future_covariates = None
    if covariates:
        forecasts = [_univariate_future(data, col, horizon) for col in covariates]
        future_covariates = forecasts[0]
        for values in forecasts[1:]:
            future_covariates = future_covariates.merge(
                values, on="timestamp", validate="one_to_one")
    return _run_target(data, target, horizon, context_covariates=covariates,
                       future_covariates=future_covariates,
                       known_seasonality=True)


def _price_context_columns(state: str, price_type: str) -> list[str]:
    if price_type == "arrival":
        # Arrival forecast is univariate: the model context is timestamp plus
        # the arrival column's own history — no covariate pre-forecasts.
        return [QUANTITY_COLUMNS[state]["arrival"]]
    inputs = {
        "retail": ("wholesale", "mandi_modal", "arrival"),
        "wholesale": ("mandi_modal", "arrival"),
        "mandi_modal": ("arrival",),
    }
    target = PRICE_COLUMNS[state][price_type]
    covariates = [
        PRICE_COLUMNS[state][measure] if measure != "arrival"
        else QUANTITY_COLUMNS[state]["arrival"]
        for measure in inputs[price_type]
    ]
    return [target, *covariates]


def _quantile_values(row: pd.Series) -> tuple[float, float, float]:
    p10, p50, p90 = (max(0.0, float(row[k])) for k in ("0.1", "0.5", "0.9"))
    return min(p10, p50), p50, max(p50, p90)


def _normal_cdf(value: float) -> float:
    """Standard normal CDF Phi(x). Identical to scipy.special.ndtr without SciPy."""
    return 0.5 * (1.0 + math.erf(value / math.sqrt(2.0)))


def _confidence_score(q10: float, median: float, q90: float, spread_k: float) -> float:
    """Derived per-day confidence: probability (0-100, one decimal) that the actual
    value stays within +/-CONFIDENCE_TOLERANCE_PCT of the forecast median.

    1) The Chronos-2 spread around the median is stretched by the backtest
       calibration multiplier ``spread_k`` (one per price series; see
       CONFIDENCE_SPREAD_K_BY_PRICE_TYPE).
    2) Each side's calibrated distance (median->P10, median->P90) is treated as a
       one-sided 0.90-quantile distance and converted to a sigma via Z90.
    3) The probability mass inside the [median*(1-tol), median*(1+tol)] band of
       that asymmetric normal is the per-day confidence.
    """
    calibrated_q10 = median + spread_k * (q10 - median)
    calibrated_q90 = median + spread_k * (q90 - median)
    calibrated_q10 = min(calibrated_q10, median)
    calibrated_q90 = max(calibrated_q90, median)
    s_lo = max((median - calibrated_q10) / Z90, 1e-9)
    s_hi = max((calibrated_q90 - median) / Z90, 1e-9)
    band_half = CONFIDENCE_TOLERANCE_PCT * abs(median)
    p_up = max(0.0, min(0.5, _normal_cdf(band_half / s_hi) - 0.5))
    p_down = max(0.0, min(0.5, 0.5 - _normal_cdf(-band_half / s_lo)))
    score = (p_up + p_down) * 100.0
    return round(max(0.0, min(100.0, score)), 1)


def _price_forecast_records(data: pd.DataFrame, state: str, price_type: str, result: pd.DataFrame) -> list[dict]:
    rows = [{"date": pd.Timestamp(row["timestamp"]).date().isoformat(),
             "0.1": row["0.1"], "0.5": row["0.5"], "0.9": row["0.9"]}
            for _, row in result.sort_values("timestamp").iterrows()]
    return _price_records_from_quantile_rows(data, state, price_type, rows)


def _num_or_blank(value: Any, digits: int = 4) -> float | str:
    """Round a numeric value for JSON, or return '' when it is missing.

    JSON has no representation for NaN/Inf: one such value in a payload makes
    the whole response fail to serialise (HTTP 500). Missing values coming from
    UPAg blanks are therefore sent to the frontend as an empty string, so the
    date stays in the list and the chart draws a gap instead of a fake point.
    """
    try:
        number = float(value)
    except (TypeError, ValueError):
        return ""
    if not math.isfinite(number):
        return ""
    return round(number, digits)


def _price_records_from_quantile_rows(
        data: pd.DataFrame, state: str, price_type: str, rows: list[dict]) -> list[dict]:
    """Build price forecast records from quantile rows in INR/metric quintal units.

    Each row is {"date": "YYYY-MM-DD", "0.1": q10, "0.5": q50, "0.9": q90}.
    Shared by the on-demand inference path (Chronos-2 output rows) and the DB-first
    serve path (quantiles previously persisted to MongoDB as INR/kg, restored to
    metric-quintal model units before calling this builder).
    """
    col = PRICE_COLUMNS[state][price_type]
    spread_k = CONFIDENCE_SPREAD_K_BY_PRICE_TYPE[price_type]
    # "Latest actual" must be the newest day that actually carries a value: the
    # newest store row can be a UPAG blank (NaN). Falling back to the last real
    # reading is not interpolation — it is simply the most recent observation,
    # labelled with the day it came from. With no observation at all the fields
    # go out as '' (JSON cannot express NaN).
    observed = data[pd.to_numeric(data[col], errors="coerce").notna()]
    if observed.empty:
        latest_actual_price_rs_kg = math.nan
        newest = data.loc[pd.to_datetime(data["timestamp"]).idxmax()]
        latest_actual_date = pd.Timestamp(newest["timestamp"]).date().isoformat()
    else:
        latest_row = observed.loc[pd.to_datetime(observed["timestamp"]).idxmax()]
        latest_actual_price_rs_kg = float(latest_row[col]) / 100.0
        latest_actual_date = pd.Timestamp(latest_row["timestamp"]).date().isoformat()
    has_latest = math.isfinite(latest_actual_price_rs_kg)

    records: list[dict] = []
    running_min_confidence = float("inf")
    for row in rows:
        q10, q50, q90 = _quantile_values(row)
        # Source and model units are INR/metric quintal. Convert ONLY forecast
        # outputs to INR/kg, quantized to the persisted 4-decimal precision so the
        # DB-first serve path (values restored from MongoDB at storage precision)
        # and the on-demand inference path produce identical derived fields.
        p10, p50, p90 = (round(value / 100.0, 4) for value in (q10, q50, q90))
        width = p90 - p10
        change_rs_kg = p50 - latest_actual_price_rs_kg
        # Per-day confidence from the series' calibrated spread, computed on the
        # same quantized values both paths contribute. The score is a cumulative
        # minimum across forecast dates (it may only stay level or decrease with
        # horizon), matching the pred["confidence_score"].cummin() post-process.
        running_min_confidence = min(
            running_min_confidence,
            _confidence_score(p10 * 100.0, p50 * 100.0, p90 * 100.0, spread_k))

        records.append({
            "date": row["date"],
            "state": state,
            "state_name": STATE_NAMES[state],
            "price_type": price_type,
            "price_type_label": PRICE_LABELS[price_type],
            "latest_actual_date": latest_actual_date,
            "latest_actual_price_rs_kg": (
                round(latest_actual_price_rs_kg, 4) if has_latest else ""),
            "predicted_price_rs_kg": round(p50, 4),
            "change_rs_kg": _num_or_blank(change_rs_kg),
            "change_percent": (
                _num_or_blank(change_rs_kg / latest_actual_price_rs_kg * 100, 2)
                if has_latest and latest_actual_price_rs_kg != 0 else
                (None if has_latest else "")
            ),
            "change_direction": (
                "" if not has_latest else
                "increase" if change_rs_kg > 0 else
                "decrease" if change_rs_kg < 0 else
                "no_change"
            ),
            "p10_rs_kg": round(p10, 4),
            "p50_rs_kg": round(p50, 4),
            "p90_rs_kg": round(p90, 4),
            "prediction_interval_width_rs_kg": round(width, 4),
            "interval_width_pct_of_median": round(width / max(abs(p50), 1e-9) * 100, 2),
            "confidence_score": round(running_min_confidence, 1),
        })
    return records


def _arrival_forecast_records(data: pd.DataFrame, state: str, result: pd.DataFrame) -> list[dict]:
    """Build daily arrival (quantity) forecast rows from Chronos-2 quantile output.

    Arrivals are metric quintals, not ₹/kg: no unit conversion happens (the model
    already sees metric-quintal values), there is no confidence score (confidence
    k is calibrated for the three price series only), and the unit rides on every
    row. Rows are live-only — they are not persisted to the INR/kg forecast grid.
    """
    col = QUANTITY_COLUMNS[state]["arrival"]
    # Newest day can be a UPAG blank: fall back to the last day that really has
    # an arrival count (labelled with its own date) instead of propagating NaN.
    observed = data[pd.to_numeric(data[col], errors="coerce").notna()]
    if observed.empty:
        latest_actual_arrival = math.nan
        newest = data.loc[pd.to_datetime(data["timestamp"]).idxmax()]
        latest_actual_date = pd.Timestamp(newest["timestamp"]).date().isoformat()
    else:
        latest_row = observed.loc[pd.to_datetime(observed["timestamp"]).idxmax()]
        latest_actual_arrival = float(latest_row[col])
        latest_actual_date = pd.Timestamp(latest_row["timestamp"]).date().isoformat()
    has_latest = math.isfinite(latest_actual_arrival)

    records: list[dict] = []
    for _, row in result.sort_values("timestamp").iterrows():
        q10, q50, q90 = _quantile_values(row)
        p10, p50, p90 = round(q10, 4), round(q50, 4), round(q90, 4)
        change = p50 - latest_actual_arrival
        records.append({
            "date": pd.Timestamp(row["timestamp"]).date().isoformat(),
            "state": state,
            "state_name": STATE_NAMES[state],
            "series": "arrival",
            "latest_actual_date": latest_actual_date,
            "latest_actual_arrival_metric_quintal": (
                round(latest_actual_arrival, 4) if has_latest else ""),
            "predicted_arrival_metric_quintal": p50,
            "change_metric_quintal": _num_or_blank(change),
            "change_percent": (
                _num_or_blank(change / latest_actual_arrival * 100, 2)
                if has_latest and latest_actual_arrival else
                (None if has_latest else "")
            ),
            "change_direction": (
                "" if not has_latest else
                "increase" if change > 0 else
                "decrease" if change < 0 else
                "no_change"
            ),
            "p10_arrival_metric_quintal": p10,
            "p50_arrival_metric_quintal": p50,
            "p90_arrival_metric_quintal": p90,
            "prediction_interval_width_metric_quintal": round(q90 - q10, 4),
            "interval_width_pct_of_median": round((q90 - q10) / max(abs(q50), 1e-9) * 100, 2),
            "unit": "metric quintals/day",
        })
    return records


def _overall_confidence_scores(forecast: list[dict]) -> dict[str, float | None]:
    """Aggregate per-day confidence scores from a forecast array."""
    scores = [float(r["confidence_score"]) for r in forecast if r.get("confidence_score") is not None]
    if not scores:
        return {"overall_confidence_score": None, "minimum_confidence_score": None,
                "final_confidence_score": None, "forecast_points_for_overall": 0}
    return {
        "overall_confidence_score": round(sum(scores) / len(scores), 1),
        "minimum_confidence_score": round(min(scores), 1),
        "final_confidence_score": round(scores[-1], 1),
        "forecast_points_for_overall": len(scores),
    }


def _history_price_records(
    data: pd.DataFrame, state: str, price_type: str, start_date: date, end_date: date
) -> list[dict]:
    col = PRICE_COLUMNS[state][price_type]
    timestamps = pd.to_datetime(data["timestamp"]).dt.date
    in_range = (timestamps >= start_date) & (timestamps <= end_date)
    selected = data.loc[in_range, ["timestamp", col]]

    return [
        {
            "date": row.timestamp.date().isoformat(),
            "state": state,
            "price_type": price_type,
            "price_type_label": PRICE_LABELS[price_type],
            "actual_price_rs_kg": _num_or_blank(float(getattr(row, col)) / 100.0),
        }
        for row in selected.itertuples(index=False)
    ]


def _history_arrival_records(
    data: pd.DataFrame, state: str, start_date: date, end_date: date
) -> list[dict]:
    """Actual daily mandi arrivals (quantity rows), mirroring _history_price_records."""
    col = QUANTITY_COLUMNS[state]["arrival"]
    timestamps = pd.to_datetime(data["timestamp"]).dt.date
    in_range = (timestamps >= start_date) & (timestamps <= end_date)
    selected = data.loc[in_range, ["timestamp", col]]

    return [
        {
            "date": row.timestamp.date().isoformat(),
            "state": state,
            "state_name": STATE_NAMES[state],
            "series": "arrival",
            "actual_arrival_metric_quintal": _num_or_blank(getattr(row, col)),
            "unit": "metric quintals/day",
        }
        for row in selected.itertuples(index=False)
    ]


def _filter_date_records(records: list[dict], start_date: date, end_date: date) -> list[dict]:
    return [
        record for record in records
        if start_date <= date.fromisoformat(record["date"]) <= end_date
    ]


# ---------------------------------------------------------------------------
# Diesel price scenario (request-time arithmetic only — never model, never stored)
# ---------------------------------------------------------------------------
# Formula adopted at the 2026-11-11 team meeting: the BA's cost-based model
# (Diesel_Cost_per_Tonne_AP_final_v2.xlsx, sheets 'Summary' B35 and
# 'Gemini vs Claude' D34). Baseline = her Oct-2026 blended diesel cost of
# hauling one tonne of onions to Kurnool (AP production + Maharashtra
# imports, base case). Retail impact = added diesel cost per tonne ÷ 1000 × 2
# (upper end of her documented 1-2× cost pass-through) → 0.002 ₹/kg per
# ₹/ton. The previous empirical values (472.32 / 0.0154) remain in git
# history; her workbook is the audit layer.
DIESEL_RETAIL_SHIFT_PER_RS_TON = 0.002       # ₹/kg per ₹1/ton (2× pass-through ÷ 1000)
DEFAULT_BASELINE_DIESEL_RS_PER_TON = 275.70  # ₹/ton, BA blended base case (Oct 2026)
DIESEL_BASELINE_DATE = "2026-10-25"
DIESEL_LITERS_PER_TON = 2.63                 # 275.70 ÷ 104.96 ₹/L ≈ her 2.6 L/ton note
DIESEL_SCENARIO_UNITS = ("rs_per_ton", "percent")


def _resolve_diesel_scenario(diesel_price_change: float | None, unit: str) -> dict:
    """Resolve the UI diesel input into a constant daily retail ₹/kg shift.

    Pure arithmetic: no model call and no persistence — the scenario is
    recomputed from the stored baseline forecast on every request.
    "percent" resolves against the BA's ₹275.70/ton blended diesel-cost
    baseline (2026-10-25); "rs_per_ton" is taken as-is. Omitted/None means 0
    (baseline).
    """
    unit_key = (unit or "percent").strip().lower()
    if unit_key not in DIESEL_SCENARIO_UNITS:
        raise HTTPException(
            status_code=422,
            detail="diesel_price_change_unit must be one of: rs_per_ton, percent")
    entered = 0.0 if diesel_price_change is None else float(diesel_price_change)
    if unit_key == "percent":
        resolved_change = round(DEFAULT_BASELINE_DIESEL_RS_PER_TON * entered / 100.0, 3)
    else:
        resolved_change = round(entered, 3)
    retail_shift = round(DIESEL_RETAIL_SHIFT_PER_RS_TON * resolved_change, 4)
    return {
        "entered_value": entered,
        "unit": unit_key,
        "resolved_change_rs_per_ton": resolved_change,
        "baseline_diesel_rs_per_ton": DEFAULT_BASELINE_DIESEL_RS_PER_TON,
        "baseline_date": DIESEL_BASELINE_DATE,
        "liters_per_ton": DIESEL_LITERS_PER_TON,
        "retail_shift": retail_shift,
        "applies_to": {"state": "AP", "price_type": "retail"},
        "saved_to_database": False,
    }


def _apply_diesel_scenario(forecast: list[dict], scenario: dict) -> None:
    """Attach adjusted (baseline + constant shift) fields to AP retail rows.

    Runs only after the baseline rows have been served/persisted, so the model
    pipeline and MongoDB never see scenario values. Mutates rows in place.
    With a zero shift the adjusted fields copy the baseline values exactly.
    """
    shift = scenario["retail_shift"]
    for row in forecast:
        if row.get("state") != "AP" or row.get("price_type") != "retail":
            continue
        for base_key, adjusted_key in (
                ("predicted_price_rs_kg", "adjusted_price_rs_kg"),
                ("p10_rs_kg", "adjusted_p10_rs_kg"),
                ("p90_rs_kg", "adjusted_p90_rs_kg")):
            value = row.get(base_key)
            if value is None:
                row[adjusted_key] = None
            elif shift == 0:
                row[adjusted_key] = value  # zero-shift rule: adjusted == baseline exactly
            else:
                row[adjusted_key] = round(float(value) + shift, 2)


# ---------------------------------------------------------------------------
# Crop harvest-period scenario (request-time arithmetic only — never model,
# never stored; same guarantees as the diesel scenario above)
# ---------------------------------------------------------------------------
# BA requirements doc "Onion Price Factor Impact" (2026-11-20), section 2.1
# (F2): Change = ln(Season this week's month ÷ Season last week's month),
# where the month is the month of the week's first day. The season levels
# (1.00 = average month) are her regression on weekly AP retail prices
# 2020-2026. The frontend input is a shift in WEEKS: both calendar lookups
# move by N weeks, so N = 0 reproduces her literal F2 exactly (level 1.0),
# N > 0 means the harvest — and the whole season curve — runs N weeks later,
# N < 0 earlier. Week starts on Thursday to match her worked example
# (15-21 / 22-28 October 2026).
SEASON_TABLE = {1: 1.1978, 2: 1.0870, 3: 0.9151, 4: 0.7852, 5: 0.7456, 6: 0.8062,
                7: 0.8850, 8: 0.9176, 9: 1.0774, 10: 1.2094, 11: 1.3758, 12: 1.2215}
HARVEST_MAX_SHIFT_WEEKS = 52
BA_WEEK_START_WEEKDAY = 3  # Thursday (Monday=0); her week 43 = 22-28 Oct 2026


def _ba_week_start(day: date) -> date:
    """First day (Thursday) of the BA's week containing `day`."""
    return day - timedelta(days=(day.weekday() - BA_WEEK_START_WEEKDAY) % 7)


def _harvest_week_level(week_start: date, shift_weeks: int) -> float:
    """Season level for a BA week after moving the calendar by `shift_weeks`.

    level = Season[month(week_start − shift weeks)] ÷ Season[month(week_start)].
    Equal months (including every week under a zero shift) return exactly 1.0,
    which is both the zero-shift rule and — at N = 0 — the BA's literal F2
    (her Change is 0 unless the week's month rolls over).
    """
    normal_month = week_start.month
    shifted_month = (week_start - timedelta(days=7 * shift_weeks)).month
    if shifted_month == normal_month:
        return 1.0
    return SEASON_TABLE[shifted_month] / SEASON_TABLE[normal_month]


def _resolve_harvest_scenario(harvest_shift_weeks: float | None) -> dict:
    """Validate the UI harvest input into whole weeks.

    Metadata only: no model call and no persistence — like the diesel
    scenario, the season levels are recomputed from the stored baseline
    forecast on every request. Omitted/None means 0 (baseline).
    """
    entered = 0.0 if harvest_shift_weeks is None else float(harvest_shift_weeks)
    if not math.isfinite(entered) or abs(entered) > HARVEST_MAX_SHIFT_WEEKS:
        raise HTTPException(
            status_code=422,
            detail=f"harvest_shift_weeks must be between -{HARVEST_MAX_SHIFT_WEEKS} "
                    f"and {HARVEST_MAX_SHIFT_WEEKS}")
    return {
        "entered_value": entered,
        "unit": "weeks",
        "applied_weeks": int(round(entered)),
        "formula": "BA F2 season table on Thursday-start weeks "
                   "(level = shifted month ÷ normal month)",
        "applies_to": {"state": "AP", "price_type": "retail"},
        "saved_to_database": False,
    }


def _apply_harvest_scenario(forecast: list[dict], scenario: dict) -> None:
    """Scale the adjusted AP retail rows by their week's season level.

    Runs after _apply_diesel_scenario, so the payload follows the BA's F7
    rule — factor impacts sum in ₹: adjusted = baseline × season level +
    diesel shift. The first forecast week is the anchor (its level divides
    out), so day 1 equals the baseline and the divergence grows week by week.
    Mutates rows in place; a 0-week shift changes nothing.
    """
    shift_weeks = scenario["applied_weeks"]
    if shift_weeks == 0:
        return
    retail_rows = [row for row in forecast
                   if row.get("state") == "AP" and row.get("price_type") == "retail"]
    if not retail_rows:
        return
    anchor_week = _ba_week_start(date.fromisoformat(
        min(row["date"] for row in retail_rows)))
    anchor_level = _harvest_week_level(anchor_week, shift_weeks)
    for row in retail_rows:
        week_level = _harvest_week_level(
            _ba_week_start(date.fromisoformat(row["date"])), shift_weeks)
        multiplier = week_level / anchor_level
        if multiplier == 1.0:
            continue  # anchor week (and any week at the same level): unchanged
        for base_key, adjusted_key in (
                ("predicted_price_rs_kg", "adjusted_price_rs_kg"),
                ("p10_rs_kg", "adjusted_p10_rs_kg"),
                ("p90_rs_kg", "adjusted_p90_rs_kg")):
            baseline = row.get(base_key)
            adjusted = row.get(adjusted_key)
            if baseline is None or adjusted is None:
                continue
            # Keep the diesel part additive (F7) and scale only the baseline.
            diesel_part = float(adjusted) - float(baseline)
            row[adjusted_key] = round(float(baseline) * multiplier + diesel_part, 2)


# ---------------------------------------------------------------------------
# Rainfall scenario (request-time arithmetic only — never model, never stored)
# ---------------------------------------------------------------------------
# BA PPT "Rainfall Impact on AP Onion Price.pptx": a regression on 234 weekly
# AP points (2022 - Oct 2026) gives an Excess coefficient of 0.0104 (p=0.26,
# provisional). Excess is BA's MAX(0, rain / normal - 1). The UI input is the
# CHANGE in Excess from the normal baseline: 0 reproduces the baseline,
# positive models extra harvest rain, negative models rain easing. No future
# rain is fetched or stored — like diesel, the user input IS the assumption.
RAINFALL_EXCESS_COEFFICIENT = 0.0104
RAINFALL_P_VALUE = 0.26
RAINFALL_MAX_EXCESS_CHANGE = 10.0


def _resolve_rainfall_scenario(rainfall_excess: float | None) -> dict:
    """Validate the UI rainfall input into a price multiplier.

    Pure metadata: no model call and no persistence. The scenario is recomputed
    from the stored baseline forecast on every request. Omitted/None means 0
    (baseline).
    """
    entered = 0.0 if rainfall_excess is None else float(rainfall_excess)
    if not math.isfinite(entered) or abs(entered) > RAINFALL_MAX_EXCESS_CHANGE:
        raise HTTPException(
            status_code=422,
            detail=f"rainfall_excess must be between -{RAINFALL_MAX_EXCESS_CHANGE:g} "
                    f"and {RAINFALL_MAX_EXCESS_CHANGE:g}")
    change = round(RAINFALL_EXCESS_COEFFICIENT * entered, 6)
    multiplier = round(math.exp(change), 6)
    return {
        "entered_value": entered,
        "unit": "excess_change",
        "change": change,
        "price_multiplier": multiplier,
        "coefficient": RAINFALL_EXCESS_COEFFICIENT,
        "p_value": RAINFALL_P_VALUE,
        "provisional": True,
        "formula": "BA rainfall regression: change = 0.0104 x Excess change; "
                   "price multiplier = EXP(change)",
        "applies_to": {"state": "AP", "price_type": "retail"},
        "saved_to_database": False,
    }


def _apply_rainfall_scenario(forecast: list[dict], scenario: dict,
                             diesel_shift: float = 0.0) -> None:
    """Multiply the factored AP retail baseline by the rainfall multiplier.

    Runs after _apply_harvest_scenario, so the ordered result is
    `baseline x season level x rainfall multiplier + diesel shift` (BA F7:
    factor impacts multiply the baseline, diesel stays additive). The diesel
    shift is passed in so it can be separated from the already-factored value.
    Mutates rows in place; a multiplier of 1.0 changes nothing.
    """
    multiplier = scenario["price_multiplier"]
    if multiplier == 1.0:
        return
    for row in forecast:
        if row.get("state") != "AP" or row.get("price_type") != "retail":
            continue
        for adjusted_key in ("adjusted_price_rs_kg", "adjusted_p10_rs_kg",
                             "adjusted_p90_rs_kg"):
            adjusted = row.get(adjusted_key)
            if adjusted is None:
                continue
            factored = float(adjusted) - diesel_shift
            row[adjusted_key] = round(factored * multiplier + diesel_shift, 2)


def _context_signature(data: pd.DataFrame, cols: list[str]) -> str:
    return _frame_hash(data[["timestamp", *cols]].copy())


def _persist_prices(graph_code: str, data: pd.DataFrame, horizon: int, records: list[dict], context_cols: list[str]) -> dict:
    db_records = [{"state_code": r["state"], "target_key": r["price_type"], "forecast_date": r["date"],
                   "p10": r["p10_rs_kg"], "p50": r["p50_rs_kg"], "p90": r["p90_rs_kg"], "unit": "INR/kg"}
                  for r in records]
    # Metadata lists the FULL effective context: every daily run now carries
    # the deterministic harmonics alongside its store-backed columns. The
    # context signature stays on store-backed columns only — harmonics are
    # deterministic per date and carry no change-detection signal for the
    # observations. The version marker is stamped on EVERY run so runs from the
    # retail-only generation are invalidated and rebuilt once.
    metadata_context = list(dict.fromkeys([*context_cols, *SEASONALITY_COLS]))
    return save_forecast_run(graph_code, horizon, pd.Timestamp(data["timestamp"].max()).date().isoformat(),
                             _context_signature(
                                 data, context_cols), db_records, MODEL_ID,
                             {"stored_forecast_price_unit": "INR/kg", "observation_price_unit": "INR/metric quintal",
                              "context_columns": metadata_context, "quantiles": QUANTILES,
                              "model_context_version": MODEL_CONTEXT_VERSION})


# ---------------------------------------------------------------------------
# Precomputed forecast service (DB-first serving + 5-day background refresh)
# ---------------------------------------------------------------------------

# "graph1_ap_prices" is THE canonical AP price grid: Graph 1 and the AP portion
# of Graph 2 both read it (via _serve_canonical_ap_forecast), and every
# on-demand AP rebuild happens inside that single choke point, so the two
# endpoints can never persist competing AP forecasts. Graph 2's own grid
# therefore covers the non-AP states only. Older runs that still contain AP
# rows stay in MongoDB as history but are never served for AP again.
_PRECOMPUTE_GRAPH_SERIES = {
    "graph1_ap_prices": ("AP",),
    "graph2_state_comparison": tuple(s for s in STATE_CODES if s != "AP"),
}
_refresh_lock = threading.Lock()
_refresh_thread: threading.Thread | None = None


def _precompute_series(graph_code: str) -> list[tuple[str, str]]:
    """(state, price_type) pairs covered by one graph code's precomputed grid.

    Grid quantiles are stored as INR/kg and restored x100 on serve, so only the
    ₹/kg price series belong here; the quantity series "arrival" stays live-only
    until a quantity-aware grid exists.
    """
    return [(state, price_type)
            for state in _PRECOMPUTE_GRAPH_SERIES.get(graph_code, ())
            for price_type in ("retail", "wholesale", "mandi_modal")]


def _latest_run_is_fresh(graph_code: str) -> bool:
    try:
        meta = get_latest_run_meta(graph_code)
    except Exception:
        logger.exception("Could not read latest forecast run metadata for %s", graph_code)
        return False
    if meta is None:
        return False
    generated = pd.Timestamp(meta.get("generated_at"))
    if pd.isna(generated):
        return False
    if generated.tzinfo is None:
        generated = generated.tz_localize("UTC")
    return pd.Timestamp.now(tz="UTC") - generated <= pd.Timedelta(days=PRECOMPUTE_REFRESH_DAYS)


def _refresh_precomputed_run(graph_code: str, data: pd.DataFrame) -> dict:
    """Forecast every series of one graph for the full horizon and persist the run.

    Identical contexts across series (e.g. AP correlated targets within the
    canonical graph1 grid) are deduplicated automatically by _PREDICTION_CACHE,
    so each context/horizon combination is inferred once per refresh pass.
    """
    series = _precompute_series(graph_code)
    rows: list[dict] = []
    context_cols: list[str] = []
    for state, price_type in series:
        context_cols.extend(_price_context_columns(state, price_type))
        result = _price_target_forecast(data, state, price_type, PRECOMPUTE_HORIZON_DAYS)
        for _, row in result.sort_values("timestamp").iterrows():
            q10, q50, q90 = _quantile_values(row)
            rows.append({"state_code": state, "target_key": price_type,
                         "forecast_date": pd.Timestamp(row["timestamp"]).date().isoformat(),
                         "p10": round(q10 / 100.0, 4), "p50": round(q50 / 100.0, 4),
                         "p90": round(q90 / 100.0, 4), "unit": "INR/kg"})
    deduped_cols = list(dict.fromkeys(context_cols))
    last_observation = pd.Timestamp(data["timestamp"].max()).date().isoformat()
    # Metadata lists the FULL effective context (harmonics on every daily
    # series); the signature stays on store-backed columns.
    metadata_context = list(dict.fromkeys(deduped_cols + SEASONALITY_COLS))
    saved = save_forecast_run(
        graph_code, PRECOMPUTE_HORIZON_DAYS, last_observation,
        _context_signature(data, deduped_cols), rows, MODEL_ID,
        {"stored_forecast_price_unit": "INR/kg", "observation_price_unit": "INR/metric quintal",
         "context_columns": metadata_context, "quantiles": QUANTILES,
         "model_context_version": MODEL_CONTEXT_VERSION,
         "refresh_source": "precompute_scheduler", "series_count": len(series)})
    logger.info("Precomputed %s run %s saved (%d values)",
                graph_code, saved["run_id"], saved["saved_values"])
    return saved


def _maybe_refresh_precomputed() -> dict[str, dict]:
    """Refresh stale/missing precomputed runs; no-op while another refresh runs.

    Called by the background scheduler loop (every PRECOMPUTE_CHECK_INTERVAL_MIN
    minutes) and directly at startup. Runs are reused while younger than
    PRECOMPUTE_REFRESH_DAYS regardless of request traffic.
    """
    refreshed: dict[str, dict] = {}
    if not _refresh_lock.acquire(blocking=False):
        return refreshed
    try:
        stale = [code for code in _PRECOMPUTE_GRAPH_SERIES if not _latest_run_is_fresh(code)]
        if not stale:
            return refreshed
        data = get_data()
        for graph_code in stale:
            refreshed[graph_code] = _refresh_precomputed_run(graph_code, data)
        return refreshed
    finally:
        _refresh_lock.release()


def _precompute_scheduler_loop() -> None:
    logger.info(
        "Precomputed-forecast scheduler loop started (first check in %d min, then every %d min; refresh every %d day(s))",
        PRECOMPUTE_CHECK_INTERVAL_MIN, PRECOMPUTE_CHECK_INTERVAL_MIN,
        PRECOMPUTE_REFRESH_DAYS)
    while True:
        # Give the first interactive forecast request a chance to build the
        # canonical grid before the background refresh takes the shared lock.
        time.sleep(PRECOMPUTE_CHECK_INTERVAL_MIN * 60)
        try:
            refreshed = _maybe_refresh_precomputed()
            for graph_code, run in refreshed.items():
                logger.info("Background refresh completed for %s: run_id=%s",
                            graph_code, run.get("run_id"))
            try:
                _maybe_refresh_backtest()
            except Exception:
                logger.exception("Backtest refresh failed")
        except Exception:
            logger.exception("Precomputed forecast refresh failed")


def _serve_precomputed_forecast(
        graph_code: str, data: pd.DataFrame, series: list[tuple[str, str]],
        display_start: date, display_end: date) -> tuple[list[dict], dict] | None:
    """Serve forecast rows by slicing the latest MongoDB run.

    Returns (records, served_run_meta) when the newest run is valid and fully
    covers every requested series/date. Staleness alone is not a miss: a stale
    run is served until the 5-day scheduler replaces it, preventing request
    traffic from rebuilding the grid daily. None means no usable run (missing,
    wrong model context, corrupt, or missing coverage) so the caller may fall
    back to on-demand Chronos-2 inference. Stored values are already INR/kg;
    the shared record builder restores metric-quintal model units (x100).
    """
    try:
        run = get_latest_forecast(graph_code)
    except Exception:
        logger.exception("Could not load precomputed run for %s", graph_code)
        return None
    if not run:
        return None
    # Runs persisted under an older model context (e.g. before retail gained
    # Fourier seasonality) are never served: the caller falls back to on-demand
    # inference, which rebuilds and re-persists with the current context. This
    # makes context transitions automatic — no manual deletion, no mixing of
    # old- and new-model rows for the same dates.
    if (run.get("metadata") or {}).get("model_context_version") != MODEL_CONTEXT_VERSION:
        logger.info("Stored %s run predates the current model context (%s); rebuilding on demand",
                    graph_code, MODEL_CONTEXT_VERSION)
        return None
    generated = pd.Timestamp(run.get("generated_at"))
    if pd.isna(generated):
        return None
    if generated.tzinfo is None:
        generated = generated.tz_localize("UTC")
    age = pd.Timestamp.now(tz="UTC") - generated
    # A run older than PRECOMPUTE_REFRESH_DAYS is served until the background
    # scheduler replaces it. Treating staleness as a coverage miss lets request
    # traffic rebuild the grid daily, which breaks the strict 5-day cadence.
    if age > pd.Timedelta(days=PRECOMPUTE_REFRESH_DAYS):
        logger.info("Serving %s run %s (age %s) until the 5-day scheduler refresh replaces it",
                    graph_code, run.get("run_id"), age)
    values = run.get("forecast_values") or []
    index: dict[tuple[str, str, str], tuple[float, float, float]] = {}
    for value in values:
        try:
            index[(value["state_code"], value["target_key"], value["forecast_date"])] = (
                float(value["p10"]), float(value["p50"]), float(value["p90"]))
        except (KeyError, TypeError, ValueError):
            return None
    needed_dates = [stamp.date().isoformat()
                    for stamp in pd.date_range(display_start, display_end, freq="D")]
    records: list[dict] = []
    for state, price_type in series:
        quantile_rows: list[dict] = []
        for iso_date in needed_dates:
            stored = index.get((state, price_type, iso_date))
            if stored is None:  # coverage miss → let the caller reforecast
                return None
            quantile_rows.append({"date": iso_date,
                                  "0.1": stored[0] * 100.0,
                                  "0.5": stored[1] * 100.0,
                                  "0.9": stored[2] * 100.0})
        records.extend(_price_records_from_quantile_rows(data, state, price_type, quantile_rows))
    saved_meta = {"run_id": run["run_id"], "generated_at": run["generated_at"],
                  "saved_values": len(values), "graph_code": graph_code}
    return records, saved_meta


def _serve_canonical_ap_forecast(
        data: pd.DataFrame, series: list[tuple[str, str]],
        display_start: date, display_end: date) -> tuple[list[dict], dict]:
    """Single choke point for AP price forecasts (Graph 1 and Graph 2's AP rows).

    Slices the canonical graph1_ap_prices grid when it is fresh and covers the
    request; otherwise rebuilds the FULL AP grid once (every AP price type for
    the whole PRECOMPUTE_HORIZON_DAYS road) and serves from the new run. The
    refresh lock serializes on-demand rebuilds with the background scheduler
    and with competing requests, so two endpoints can never create rival AP
    forecasts for the same dates. The serve path restores metric-quintal model
    units identically for both graphs, so one date always maps to one
    P10/P50/P90 triple no matter which endpoint asked.
    """
    served = _serve_precomputed_forecast(
        "graph1_ap_prices", data, series, display_start, display_end)
    if served is not None:
        return served
    logger.info("Canonical AP grid missing or stale — rebuilding the full %d-day road",
                PRECOMPUTE_HORIZON_DAYS)
    with _refresh_lock:
        # Another request (or the scheduler) may have rebuilt the grid while we
        # waited for the lock — retry the serve before paying for inference.
        served = _serve_precomputed_forecast(
            "graph1_ap_prices", data, series, display_start, display_end)
        if served is None:
            saved = _refresh_precomputed_run("graph1_ap_prices", data)
            logger.info("Canonical AP grid rebuilt: run_id=%s (%d values)",
                        saved["run_id"], saved["saved_values"])
    served = _serve_precomputed_forecast(
        "graph1_ap_prices", data, series, display_start, display_end)
    if served is None:  # defensive: cannot happen for a just-rebuilt full road
        raise HTTPException(
            status_code=503,
            detail="The canonical AP forecast grid did not cover the requested window after a rebuild; try again shortly.")
    return served


def _status(data: pd.DataFrame, frequency: str = "daily") -> dict:
    last_date = pd.Timestamp(data["timestamp"].max()).date()
    stale = (date.today() - last_date).days
    warnings = []
    stale_limit = 45 if frequency == "monthly" else 1
    if stale > stale_limit:
        warnings.append(
            f"Latest observation is {last_date.isoformat()} ({stale} day(s) behind the server date).")
    if stale < 0:
        warnings.append(
            "Latest observation date is in the future relative to the server date; verify timestamps.")
    forecast_start = (
        pd.Timestamp(last_date).to_period("M").to_timestamp() + pd.offsets.MonthBegin(1)
        if frequency == "monthly" else last_date + pd.Timedelta(days=1)
    )
    return {"last_observation_date": last_date.isoformat(), "data_staleness_days": stale,
            "forecast_start_date": forecast_start.isoformat(), "warnings": warnings}


def _metadata() -> dict:
    ks = CONFIDENCE_SPREAD_K_BY_PRICE_TYPE
    return {"model": MODEL_ID, "frequency": "daily", "observation_price_unit": "INR/metric quintal",
            "forecast_price_unit": "INR/kg", "quantity_unit": "metric quintals/day",
            "quantiles": {"lower": 0.1, "median": 0.5, "upper": 0.9},
            "prediction_interval": {"nominal_coverage": 0.8, "description": "P10–P90 is a nominal central 80% prediction interval, not a guarantee."},
            "confidence_score": {"available": True,
                                 "method": "tolerance_band_probability",
                                 "applies_to": "Graph 1/2 daily price forecast rows",
                                 "description": ("Derived per-day probability (%) that the actual price stays within "
                                                 f"±{CONFIDENCE_TOLERANCE_PCT * 100:.0f}% of the forecast median, assuming an "
                                                 "asymmetric normal built from the Chronos-2 P10/P90 spread scaled by "
                                                 "the per-series spread multiplier k "
                                                 f"(retail={ks['retail']}, wholesale={ks['wholesale']}, "
                                                 f"mandi_modal={ks['mandi_modal']}). Monotone (non-increasing) "
                                                 "across forecast dates per series."),
                                 "spread_multiplier_k_by_series": {**ks},
                                 "spread_multiplier_k": CONFIDENCE_SPREAD_K,
                                 "tolerance_band_pct": CONFIDENCE_TOLERANCE_PCT * 100,
                                 "calibrated": CONFIDENCE_K_CALIBRATED,
                                 "note": ("Per-series k values are split-conformal calibrated from rolling-origin "
                                          "backtests (0.80 two-sided distance-to-median coverage; evidence CSVs in "
                                          "data/calibration/). Env keys ONION_CONFIDENCE_SPREAD_K_<SERIES> override "
                                          "the single ONION_CONFIDENCE_SPREAD_K per series; set "
                                          "ONION_CONFIDENCE_K_CALIBRATED=1 once backtest-calibrated values are "
                                          "configured.")}}


@app.get("/")
def root() -> dict:
    return {"service": "Onion Forecasting MVP API v3", "docs": "/docs",
            "graphs": {"graph_1_ap_prices": "/api/graphs/ap-retail",
                       "graph_2_state_comparison": "/api/graphs/state-comparison",
                       "graph_3_supply_balance": "/api/graphs/supply-balance",
                       "graph_4_monthly_retail": "/api/graphs/monthly-retail",
                       "graph_5_district_retail": "/api/graphs/district-retail"},
            "ops": {"health": "/health", "ingestion_status": "/api/ingestion/status", "saved_forecasts": "/api/forecasts/latest"}}


@app.get("/health")
def health() -> dict:
    data = get_data()
    try:
        store = history_store.store_label()
    except Exception:
        store = "mongodb://(MONGO_URI not configured)"
    return {"status": "ok", "model_loaded": _PIPELINE is not None, "model_id": MODEL_ID,
            "history_db": store, "store_engine": "mongodb", "ingestion": ingestion_status(), **_status(data)}


@app.get("/api/data/status")
def data_status() -> dict:
    data = get_data()
    return {"ingestion": ingestion_status(), "avaghana": _avaghana_status_block(), **_status(data)}


@app.get("/api/ingestion/status")
def ingestion_status_endpoint() -> dict:
    return ingestion_status()


@app.post("/api/ingestion/sync-csv")
def sync_csv_endpoint(filename: str = Query(..., description="CSV filename already in project data/ folder"),
                      x_ingestion_key: str | None = Header(default=None)) -> dict:
    configured_key = os.getenv("INGESTION_API_KEY", "").strip()
    if not configured_key or configured_key == "change-this-local-secret":
        raise HTTPException(
            status_code=503, detail="Set a unique INGESTION_API_KEY in .env before enabling ingestion.")
    if not x_ingestion_key or x_ingestion_key != configured_key:
        raise HTTPException(
            status_code=401, detail="Invalid or missing X-Ingestion-Key header.")
    safe_name = Path(filename).name
    if safe_name != filename or not safe_name.lower().endswith(".csv"):
        raise HTTPException(
            status_code=400, detail="filename must be a CSV filename without directory paths.")
    candidate = (ROOT / "data" / safe_name).resolve()
    if candidate.parent != (ROOT / "data").resolve() or not candidate.exists():
        raise HTTPException(
            status_code=404, detail="CSV file not found inside project data/ folder.")
    try:
        result = sync_model_ready_csv(
            candidate, source=f"csv_import:{safe_name}")
    except Exception as exc:
        logger.exception("CSV history sync failed")
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    _PREDICTION_CACHE.clear()
    return {"status": "success", **result.as_dict(), "history": ingestion_status()}


# ---------------------------------------------------------------------------
# Graph 1 — second data source (Avaghana static snapshot)
# ---------------------------------------------------------------------------

# Static Avaghana snapshot imported into MongoDB. The history comes from the
# "State Daily Output" sheet (docs carrying the state-average price field; the
# same collection also stores district-sheet, coverage-audit and Methodology
# docs, ignored here). The forecast is the teammate's pre-generated six-month
# Chronos-2 run. The backend NEVER regenerates this forecast — refreshing the
# data means re-importing newer files with scripts/import_avaghana.py.
AVAGHANA_HISTORY_COLLECTION = "Avaghana_AP_Retail_Dataset"
AVAGHANA_FORECAST_COLLECTION = "AVAGHANA_AP_FORECAST"
AVAGHANA_STATE_PRICE_FIELD = "AP_Avaghana_Retail_State_Average"
AVAGHANA_SOURCES = ("upag", "avaghana", "both")
_AVAGHANA_OVERLAY_COLOR = "#8e44ad"

_AVAGHANA_CACHE: dict[str, list[dict] | None] = {"history": None, "forecast": None}


def _avaghana_cache_clear() -> None:
    """Drop the per-process static-data cache (used by tests and imports)."""
    _AVAGHANA_CACHE.clear()


def _load_avaghana_history(db) -> list[dict]:
    """Cleared daily state-average retail rows, cached once per process (static)."""
    if isinstance(_AVAGHANA_CACHE.get("history"), list):
        return _AVAGHANA_CACHE["history"]
    rows: list[dict] = []
    for doc in db[AVAGHANA_HISTORY_COLLECTION].find(
            {AVAGHANA_STATE_PRICE_FIELD: {"$exists": True, "$ne": None}}, {"_id": 0}):
        try:
            day = date.fromisoformat(str(doc["Date"])[:10])
            value = float(doc[AVAGHANA_STATE_PRICE_FIELD])
        except (KeyError, TypeError, ValueError):
            continue  # malformed rows are skipped; the raw docs stay untouched
        rows.append({"date": day, "price": value,
                     "districts_contributing": doc.get("Districts_Contributing"),
                     "district_coverage_percent": doc.get("District_Coverage_Percent"),
                     "coverage_status": doc.get("Coverage_Status")})
    rows.sort(key=lambda row: row["date"])
    _AVAGHANA_CACHE["history"] = rows
    return rows


def _load_avaghana_forecast(db) -> list[dict]:
    """Pre-generated forecast rows; P10/P90 columns are optional per shipment."""
    if isinstance(_AVAGHANA_CACHE.get("forecast"), list):
        return _AVAGHANA_CACHE["forecast"]
    rows: list[dict] = []
    for doc in db[AVAGHANA_FORECAST_COLLECTION].find({}, {"_id": 0}):
        try:
            day = date.fromisoformat(str(doc["Date"])[:10])
            value = float(doc["Retail"])
        except (KeyError, TypeError, ValueError):
            continue
        rows.append({"date": day, "price": value,
                     "p10": doc.get("P10"), "p90": doc.get("P90")})
    rows.sort(key=lambda row: row["date"])
    _AVAGHANA_CACHE["forecast"] = rows
    return rows


def _require_avaghana_rows() -> tuple[list[dict], list[dict]]:
    """Load both Avaghana collections, raising 503 when either is empty.

    The Avaghana forecast is never regenerated by this backend; when the
    collections are missing or empty the only fix is importing the dataset.
    """
    db = get_db()
    history = _load_avaghana_history(db)
    forecast = _load_avaghana_forecast(db)
    if not history or not forecast:
        raise HTTPException(
            status_code=503,
            detail=("Avaghana collections are empty or missing. Import the static dataset "
                    f"into {AVAGHANA_HISTORY_COLLECTION} and {AVAGHANA_FORECAST_COLLECTION} "
                    "(scripts/import_avaghana.py); this backend never regenerates the "
                    "Avaghana forecast itself."))
    return history, forecast


def _avaghana_history_records(history: list[dict], start_date: date, end_date: date) -> list[dict]:
    return [
        {
            "date": row["date"].isoformat(),
            "state": "AP",
            "state_name": STATE_NAMES["AP"],
            "price_type": "retail",
            "price_type_label": PRICE_LABELS["retail"],
            "data_source": "avaghana",
            "actual_price_rs_kg": _num_or_blank(row["price"]),
            "districts_contributing": row["districts_contributing"],
            "district_coverage_percent": row["district_coverage_percent"],
            "coverage_status": row["coverage_status"],
        }
        for row in history if start_date <= row["date"] <= end_date
    ]


def _avaghana_forecast_records(
        history: list[dict], forecast: list[dict], start_date: date, end_date: date) -> list[dict]:
    """Pre-generated Avaghana forecast rows in the Graph 1 row shape.

    The stored forecast currently carries the median only (P10/P90 columns are
    optional and frequently absent), so interval borders and the tolerance-band
    confidence stay None until a quantile forecast shipment provides them.
    """
    # The newest stored row can be a blank (None/NaN): the baseline must be the
    # most recent day that really has a price, labelled with its own date.
    latest_price = None
    latest_price_date = None
    for row in reversed(history):
        price = row.get("price")
        try:
            price = float(price)
        except (TypeError, ValueError):
            continue
        if math.isfinite(price):
            latest_price = price
            latest_price_date = row.get("date")
            break
    records: list[dict] = []
    for row in forecast:
        if not (start_date <= row["date"] <= end_date):
            continue
        try:
            value = float(row["price"])
        except (TypeError, ValueError):
            continue
        # A NaN stored forecast is a failed shipment, not a price: skip it
        # rather than let one bad row fail the whole JSON response.
        if not math.isfinite(value):
            continue
        p10 = row["p10"] if isinstance(row["p10"], (int, float)) else None
        p90 = row["p90"] if isinstance(row["p90"], (int, float)) else None
        if latest_price:
            change = value - latest_price
            change_percent = change / latest_price * 100.0
        else:
            change, change_percent = None, None
        records.append({
            "date": row["date"].isoformat(),
            "state": "AP",
            "state_name": STATE_NAMES["AP"],
            "price_type": "retail",
            "price_type_label": PRICE_LABELS["retail"],
            "data_source": "avaghana",
            "latest_actual_date": latest_price_date.isoformat() if latest_price_date else None,
            "latest_actual_price_rs_kg": (
                round(latest_price, 4) if latest_price is not None else None),
            "predicted_price_rs_kg": round(value, 4),
            "change_rs_kg": round(change, 4) if change is not None else None,
            "change_percent": round(change_percent, 2) if change_percent is not None else None,
            "change_direction": (
                "increase" if change is not None and change > 0 else
                "decrease" if change is not None and change < 0 else
                "no_change" if change is not None else None
            ),
            "p10_rs_kg": round(p10, 4) if p10 is not None else None,
            "p50_rs_kg": round(value, 4),
            "p90_rs_kg": round(p90, 4) if p90 is not None else None,
            "prediction_interval_width_rs_kg": (
                round(p90 - p10, 4) if p10 is not None and p90 is not None else None),
            "interval_width_pct_of_median": (
                round((p90 - p10) / max(abs(value), 1e-9) * 100, 2)
                if p10 is not None and p90 is not None else None),
            "confidence_score": None,
        })
    return records


def _avaghana_graph1_payload(start_date: date, end_date: date, threshold_rs_kg: float,
                             extra_warnings: list[str] | None = None) -> dict:
    """Graph 1 payload served entirely from the static Avaghana snapshot."""
    history, forecast = _require_avaghana_rows()
    warnings = list(extra_warnings or [])
    last_obs = history[-1]["date"]
    forecast_start = forecast[0]["date"]
    forecast_end = forecast[-1]["date"]
    warnings.append(
        "Avaghana is a static snapshot: history through "
        f"{last_obs.isoformat()}, pre-generated forecast through {forecast_end.isoformat()}. "
        "It is not updated by the 6-hourly ingestion job.")
    actual_end = min(end_date, last_obs)
    hist_records = _avaghana_history_records(history, start_date, actual_end)
    fc_records = _avaghana_forecast_records(history, forecast, start_date, end_date)
    return {
        "graph": "ap_price_forecast",
        "title": "Andhra Pradesh Onion Price Forecast — Avaghana (static snapshot)",
        "state": "AP", "state_name": STATE_NAMES["AP"],
        "price_types": ["retail"], "unit": "INR/kg",
        "data_source": "avaghana",
        "threshold_rs_kg": threshold_rs_kg,
        "horizon_days": max(0, (end_date - last_obs).days),
        "visible_start_date": start_date.isoformat(),
        "visible_end_date": end_date.isoformat(),
        "requested_end_date": end_date.isoformat(),
        "forecast_limit_date": forecast_end.isoformat(),
        "forecast_truncated": end_date > forecast_end,
        "actual_end_date": actual_end.isoformat(),
        "last_observation_date": last_obs.isoformat(),
        "data_staleness_days": (date.today() - last_obs).days,
        "source_dataset": {
            "type": "static_snapshot",
            "history_collection": AVAGHANA_HISTORY_COLLECTION,
            "forecast_collection": AVAGHANA_FORECAST_COLLECTION,
            "history_rows": len(history),
            "history_start_date": history[0]["date"].isoformat(),
            "last_observation_date": last_obs.isoformat(),
            "forecast_rows": len(forecast),
            "forecast_start_date": forecast_start.isoformat(),
            "forecast_end_date": forecast_end.isoformat(),
            "forecast_quantiles": ("median only" if forecast[0]["p10"] is None
                                   else "P10/P50/P90"),
            "updates": ("Manual re-import of newer dataset + forecast "
                        "(scripts/import_avaghana.py); not part of the 6-hourly ingestion."),
        },
        "historical": hist_records,
        "forecast": fc_records,
        "forecast_overall_confidence": _overall_confidence_scores(fc_records),
        "metadata": {
            **_metadata(),
            "confidence_score": {
                "available": False,
                "reason": ("confidence_score is None on Avaghana rows: the stored forecast is "
                           "median-only and no split-conformal calibration evidence exists for "
                           "the Avaghana district-derived state-average series yet."),
                "data_source": "avaghana",
            },
        },
        "saved_to_sqlite": None,
        "forecast_start_date": (
            max(start_date, forecast_start).isoformat() if fc_records else None),
        "forecast_end_date": max((r["date"] for r in fc_records), default=None),
        "warnings": warnings,
    }


def _avaghana_status_block() -> dict:
    """Read-only Avaghana dataset status for /api/data/status."""
    try:
        db = get_db()
        history = _load_avaghana_history(db)
        forecast = _load_avaghana_forecast(db)
        if not history:
            return {"available": False,
                    "reason": f"no state-average rows found in {AVAGHANA_HISTORY_COLLECTION}"}
        block: dict = {
            "available": True, "static": True,
            "history_collection": AVAGHANA_HISTORY_COLLECTION,
            "history_rows": len(history),
            "history_start_date": history[0]["date"].isoformat(),
            "last_observation_date": history[-1]["date"].isoformat(),
            "forecast_collection": AVAGHANA_FORECAST_COLLECTION,
            "forecast_rows": len(forecast),
            "updates": ("static snapshot; re-import newer data manually "
                        "(scripts/import_avaghana.py)"),
        }
        if forecast:
            block["forecast_start_date"] = forecast[0]["date"].isoformat()
            block["forecast_end_date"] = forecast[-1]["date"].isoformat()
            block["forecast_quantiles"] = ("median only" if forecast[0]["p10"] is None
                                           else "P10/P50/P90")
        return block
    except Exception:
        logger.exception("Avaghana status check failed")
        return {"available": False, "reason": "Avaghana status check failed (see server logs)"}


def _historic_shortfall_records(
        start_date: date, end_date: date) -> tuple[list[dict], dict]:
    """Historic monthly shortfall rows computed from ACTUAL AP monthly data.

    Graph 1 returns OBSERVED shortfall history, not forecasted values: shortfall
    = consumption - (arrival + production) per observed month, from the same AP
    monthly actuals dataset that feeds Graph 3's model. No quantiles and no
    forecast months; rows are clipped to the requested display window.
    """
    monthly = load_ap_monthly_history()
    stamps = pd.to_datetime(monthly["month_start"]).dt.date
    mask = (stamps >= start_date) & (stamps <= end_date)
    records: list[dict] = []
    for row in monthly.loc[mask].sort_values("month_start").itertuples(index=False):
        consumption = float(row.consumption_t_month)
        arrival = float(row.arrival_t_month)
        production = float(row.production_t_month)
        shortfall = consumption - (arrival + production)
        records.append({
            "date": pd.Timestamp(row.month_start).date().isoformat(),
            "state": "AP",
            "state_name": STATE_NAMES["AP"],
            "series": "shortfall",
            "actual_shortfall_tonnes_month": round(shortfall, 4),
            "classification": ("potential_shortfall" if shortfall > 0 else
                               "potential_surplus" if shortfall < 0 else
                               "near_balance"),
            "unit": "tonnes/month",
        })
    source = {
        "type": "observed_history",
        "dataset": "ap_monthly_observations",
        "method": "consumption - (arrival + production)",
        "unit": "tonnes/month",
    }
    return records, source


def _upag_graph1_payload(price_types: str, start_date: date, end_date: date,
                         threshold_rs_kg: float,
                         diesel_scenario: dict | None = None,
                         harvest_scenario: dict | None = None,
                         rainfall_scenario: dict | None = None) -> dict:
    data = get_data()
    diesel_scenario = diesel_scenario or _resolve_diesel_scenario(None, "percent")
    harvest_scenario = harvest_scenario or _resolve_harvest_scenario(None)
    rainfall_scenario = rainfall_scenario or _resolve_rainfall_scenario(None)
    requested = _parse_list(price_types, set(PRICE_TYPES), "price types")
    selected = [PRICE_TYPES[x] for x in requested]
    price_selected = [t for t in selected if t != "arrival"]
    wants_arrival = "arrival" in selected
    actual_end_date = _actual_end_date(end_date)
    forecast_limit_end = _forecast_limit_end_date(data, end_date)
    forecast_display_start = _forecast_display_start_date(data, start_date, forecast_limit_end)
    horizon_days = _date_range_horizon(data, start_date, end_date)
    historical: list[dict] = []
    for price_type in selected:
        if price_type == "arrival":
            # Quantity rows: arrivals load their own history, not ₹/kg prices.
            historical.extend(_history_arrival_records(
                data, "AP", start_date, actual_end_date))
        else:
            historical.extend(_history_price_records(
                data, "AP", price_type, start_date, actual_end_date))

    def _arrival_records_window() -> list[dict]:
        """Live univariate arrival forecast (timestamp + arrival + harmonics) sliced to the display window."""
        if not (horizon_days and forecast_display_start):
            return []
        result = _price_target_forecast(data, "AP", "arrival", horizon_days)
        return _filter_date_records(
            _arrival_forecast_records(data, "AP", result),
            forecast_display_start,
            forecast_limit_end,
        )

    forecast: list[dict] = []
    saved = None
    if horizon_days and forecast_display_start and price_selected:
        # AP prices always flow through the ONE canonical grid that Graph 2's
        # AP portion reads too; on-demand rebuilds happen inside that shared
        # choke point, so the two endpoints can never create competing AP
        # forecasts. The grid persists full roads for every AP price type;
        # arrival rows (quantities) stay live-only below.
        price_records, saved = _serve_canonical_ap_forecast(
            data, [("AP", price_type) for price_type in price_selected],
            forecast_display_start, forecast_limit_end)
        forecast.extend(price_records)
    if wants_arrival and horizon_days and forecast_display_start:
        # Arrival is not grid-covered (quantity unit) — always forecast live.
        forecast.extend(_arrival_records_window())
    # Diesel, harvest and rainfall scenarios are pure post-processing on the
    # baseline rows above: no model call and nothing saved. All three apply
    # only to AP retail forecast days. The order preserves BA F7: diesel is
    # additive, while the season and rainfall factors multiply the baseline.
    _apply_diesel_scenario(forecast, diesel_scenario)
    _apply_harvest_scenario(forecast, harvest_scenario)
    _apply_rainfall_scenario(forecast, rainfall_scenario,
                             diesel_scenario["retail_shift"])
    status = _status(data)
    forecast_warning = _forecast_limit_warning(end_date, forecast_limit_end)
    if forecast_warning:
        status["warnings"].append(forecast_warning)
    if diesel_scenario["entered_value"] and "retail" not in price_selected:
        status["warnings"].append(
            "Diesel price scenario applies to AP retail rows only; the selected price types contain no retail series.")
    if harvest_scenario["applied_weeks"] and "retail" not in price_selected:
        status["warnings"].append(
            "Crop harvest-period scenario applies to AP retail rows only; the selected price types contain no retail series.")
    if rainfall_scenario["entered_value"] and "retail" not in price_selected:
        status["warnings"].append(
            "Rainfall scenario applies to AP retail rows only; the selected price types contain no retail series.")
    # Monthly shortfall rows are computed from OBSERVED AP monthly history —
    # actuals only; this endpoint returns no forecasted shortfall values.
    balance_history, balance_history_source = _historic_shortfall_records(
        start_date, end_date)
    return {"graph": "ap_price_forecast", "title": "Andhra Pradesh Onion Price Forecast", "state": "AP",
            "state_name": STATE_NAMES["AP"], "price_types": selected, "unit": "INR/kg",
            "threshold_rs_kg": threshold_rs_kg, "horizon_days": horizon_days,
            "model_history_rows": int(len(data)), "visible_start_date": start_date.isoformat(),
            "visible_end_date": end_date.isoformat(),
            "requested_end_date": end_date.isoformat(),
            "forecast_limit_date": forecast_limit_end.isoformat(),
            "forecast_truncated": forecast_limit_end < end_date,
            "actual_end_date": actual_end_date.isoformat(),
            "context_logic": {
                price_type: (["timestamp", *_price_context_columns("AP", price_type), *SEASONALITY_COLS]
                             if price_type == "retail"
                             else ["timestamp", *_price_context_columns("AP", price_type)])
                for price_type in ("retail", "wholesale", "mandi_modal", "arrival")
            },
            "historical": historical, "forecast": forecast,
            "balance_history": balance_history,
            "balance_history_source": balance_history_source,
            "forecast_overall_confidence": _overall_confidence_scores(forecast),
            "diesel_price_change": diesel_scenario["resolved_change_rs_per_ton"],
            "retail_shift": diesel_scenario["retail_shift"],
            "diesel_scenario": diesel_scenario,
            "harvest_scenario": harvest_scenario,
            "rainfall_scenario": rainfall_scenario,
            "metadata": _metadata(), "saved_to_sqlite": saved,
            **status,
            "forecast_start_date": forecast_display_start.isoformat() if forecast_display_start else None,
            "forecast_end_date": max((r["date"] for r in forecast), default=None)}


@app.get("/api/graphs/ap-retail")
def ap_retail_graph(
        price_types: str = Query(
            "retail", description="Comma-separated retail, wholesale, mandi_modal"),
        start_date: date = Query(...,
                                 description="First date to display, YYYY-MM-DD"),
        end_date: date = Query(
            ..., description="Last date to display and forecast through, YYYY-MM-DD; actuals display through today, and the forecast displays from today (or the next day if today's actual exists) through end_date"),
        threshold_rs_kg: float = Query(
            44.0,
            ge=0,
            description="Horizontal price threshold in INR/kg",
        ),
        source: str = Query(
            "upag",
            description="Data source: upag (live ingestion + Chronos-2 pipeline), "
                        "avaghana (static dataset + pre-generated six-month forecast), "
                        "or both (UPAG and Avaghana in one comparison payload)"),
        diesel_price_change: float | None = Query(
            0.0,
            description="Diesel price scenario change for AP retail rows; interpreted per "
                        "diesel_price_change_unit. Omitted or null = 0 (baseline)."),
        diesel_price_change_unit: str = Query(
            "percent",
            description="Unit for diesel_price_change: percent of the BA's ₹275.70/ton blended "
                        "diesel-cost baseline (2026-10-25) or rs_per_ton."),
        harvest_shift_weeks: float | None = Query(
            0.0,
            ge=-HARVEST_MAX_SHIFT_WEEKS,
            le=HARVEST_MAX_SHIFT_WEEKS,
            description="Crop harvest-period scenario for AP retail rows, in weeks: the BA's "
                        "F2 season table is looked up N weeks later (positive) or earlier "
                        "(negative). 0 = baseline. Request-time only; never stored."),
        rainfall_excess: float | None = Query(
            0.0,
            ge=-RAINFALL_MAX_EXCESS_CHANGE,
            le=RAINFALL_MAX_EXCESS_CHANGE,
            description="Rainfall scenario for AP retail rows: change in BA Excess "
                        "(0 = normal rain, positive = extra harvest rain, negative = rain "
                        "easing). Multiplier = EXP(0.0104 x change); provisional BA "
                        "regression (p=0.26). 0 = baseline. Request-time only; never stored."),
) -> dict:
    source = source.strip().lower()
    if source not in AVAGHANA_SOURCES:
        raise HTTPException(status_code=422,
                            detail="source must be one of: upag, avaghana, both")
    diesel_scenario = _resolve_diesel_scenario(diesel_price_change, diesel_price_change_unit)
    harvest_scenario = _resolve_harvest_scenario(harvest_shift_weeks)
    rainfall_scenario = _resolve_rainfall_scenario(rainfall_excess)
    if source == "upag":
        return _upag_graph1_payload(price_types, start_date, end_date, threshold_rs_kg,
                                    diesel_scenario, harvest_scenario, rainfall_scenario)
    requested = _parse_list(price_types, set(PRICE_TYPES), "price types")
    ignored = [PRICE_TYPES[pt] for pt in requested if PRICE_TYPES[pt] != "retail"]
    av_warnings: list[str] = []
    if ignored:
        av_warnings.append(
            "Avaghana provides state-level retail prices only; the requested price type(s) "
            f"{', '.join(ignored)} were not returned for the Avaghana source.")
    if source == "avaghana":
        if diesel_scenario["entered_value"]:
            av_warnings.append(
                "Diesel price scenarios apply to the live UPAG forecast only; the Avaghana "
                "static snapshot is unchanged.")
        if harvest_scenario["applied_weeks"]:
            av_warnings.append(
                "Crop harvest-period scenarios apply to the live UPAG forecast only; the "
                "Avaghana static snapshot is unchanged.")
        if rainfall_scenario["entered_value"]:
            av_warnings.append(
                "Rainfall scenarios apply to the live UPAG forecast only; the Avaghana "
                "static snapshot is unchanged.")
        return _avaghana_graph1_payload(start_date, end_date, threshold_rs_kg, av_warnings)
    return {
        "graph": "ap_price_forecast",
        "title": "Andhra Pradesh Onion Price Forecast — UPAG vs Avaghana",
        "source": "both", "state": "AP", "state_name": STATE_NAMES["AP"],
        "unit": "INR/kg",
        "upag": _upag_graph1_payload(price_types, start_date, end_date, threshold_rs_kg,
                                     diesel_scenario, harvest_scenario, rainfall_scenario),
        "avaghana": _avaghana_graph1_payload(start_date, end_date, threshold_rs_kg, av_warnings),
    }


@app.get("/api/graphs/state-comparison")
def state_comparison_graph(
    states: str = Query("AP,KA,MH,MP"),
    price_types: str = Query("retail,wholesale,mandi_modal"),
    start_date: date = Query(...,
                             description="First date to display, YYYY-MM-DD"),
    end_date: date = Query(...,
                           description="Last date to display and forecast through, YYYY-MM-DD; actuals display through today, and the forecast displays from today (or the next day if today's actual exists) through end_date"),
    threshold_rs_kg: float = Query(
        44.0,
        ge=0,
        description="Horizontal price threshold in INR/kg",
    ),
    diesel_price_change: float | None = Query(
        0.0,
        description="Diesel price scenario change for AP retail rows; interpreted per "
                    "diesel_price_change_unit. Omitted or null = 0 (baseline)."),
    diesel_price_change_unit: str = Query(
        "percent",
        description="Unit for diesel_price_change: percent of the BA's ₹275.70/ton blended "
                    "diesel-cost baseline (2026-10-25) or rs_per_ton."),
) -> dict:
    data = get_data()
    selected_states = _parse_list(states, set(STATE_CODES), "states")
    requested = _parse_list(price_types, set(PRICE_TYPES), "price types")
    selected_types = [PRICE_TYPES[x] for x in requested]
    if "arrival" in selected_types:
        # Arrival is a quantity series supported by Graph 1 (AP endpoint) only.
        raise HTTPException(
            status_code=422,
            detail="Arrival forecasts are available on /api/graphs/ap-retail only.")
    diesel_scenario = _resolve_diesel_scenario(diesel_price_change, diesel_price_change_unit)
    actual_end_date = _actual_end_date(end_date)
    forecast_limit_end = _forecast_limit_end_date(data, end_date)
    forecast_display_start = _forecast_display_start_date(data, start_date, forecast_limit_end)
    horizon_days = _date_range_horizon(data, start_date, end_date)

    forecast: list[dict] = []
    historical: list[dict] = []
    context_cols: list[str] = []
    pairs = [(s, p) for s in selected_states for p in selected_types]
    # AP prices read the ONE canonical grid (graph1_ap_prices) shared with
    # Graph 1; Graph 2 never forecasts or persists AP rows itself, so the two
    # endpoints cannot produce competing AP quantiles. Non-AP states keep
    # their own grid and fallback exactly as before.
    ap_pairs = [(s, p) for (s, p) in pairs if s == "AP"]
    other_pairs = [(s, p) for (s, p) in pairs if s != "AP"]
    canonical_meta: dict | None = None
    grid_meta: dict | None = None
    for state, price_type in pairs:
        historical.extend(_history_price_records(
            data, state, price_type, start_date, actual_end_date))
    if horizon_days and forecast_display_start:
        if ap_pairs:
            ap_records, canonical_meta = _serve_canonical_ap_forecast(
                data, ap_pairs, forecast_display_start, forecast_limit_end)
            forecast.extend(ap_records)
        if other_pairs:
            grid_served = _serve_precomputed_forecast(
                "graph2_state_comparison", data, other_pairs,
                forecast_display_start, forecast_limit_end)
            if grid_served is not None:
                # DB-first path: slice the latest precomputed MongoDB run.
                grid_meta = grid_served[1]
                forecast.extend(grid_served[0])
            else:
                # Latency fix #3 (continued): parallel multi-state/multi-price
                # inference for the non-AP states; AP already came from the
                # canonical grid above.
                def _forecast_pair(args):
                    state, price_type = args
                    cols = _price_context_columns(state, price_type)
                    result = _price_target_forecast(data, state, price_type, horizon_days)
                    records = _filter_date_records(
                        _price_forecast_records(data, state, price_type, result),
                        forecast_display_start, forecast_limit_end)
                    return cols, records

                with concurrent.futures.ThreadPoolExecutor(max_workers=min(8, len(other_pairs) or 1)) as executor:
                    results = list(executor.map(_forecast_pair, other_pairs))
                other_records: list[dict] = []
                for cols, records in results:
                    context_cols.extend(cols)
                    other_records.extend(records)
                # Persist only the non-AP rows: AP rows live exclusively in the
                # canonical graph1 grid, which stays the single AP source of truth.
                grid_meta = _persist_prices(
                    "graph2_state_comparison",
                    data,
                    horizon_days,
                    other_records,
                    list(dict.fromkeys(context_cols)),
                )
                forecast.extend(other_records)
    saved_runs = [m for m in (canonical_meta, grid_meta) if m is not None]
    # "saved_to_sqlite" keeps its single-run shape (primary run meta); a mixed
    # AP + non-AP request touches two runs, so both are exposed additively.
    saved = saved_runs[0] if saved_runs else None
    # Diesel scenario is pure post-processing on the baseline rows above: no
    # model call and nothing saved. Adjusts AP retail rows only.
    _apply_diesel_scenario(forecast, diesel_scenario)
    status = _status(data)
    forecast_warning = _forecast_limit_warning(end_date, forecast_limit_end)
    if forecast_warning:
        status["warnings"].append(forecast_warning)
    if diesel_scenario["entered_value"] and not any(
            state == "AP" and price_type == "retail"
            for state, price_type in pairs):
        status["warnings"].append(
            "Diesel price scenario applies to AP retail rows only; the selection contains "
            "no AP retail series.")
    response = {
        "graph": "state_price_comparison",
        "title": "Selected States — Onion Price Forecasts",
        "selected_states": selected_states,
        "selected_state_names": [STATE_NAMES[x] for x in selected_states],
        "selected_price_types": selected_types,
        "horizon_days": horizon_days,
        "unit": "INR/kg",
        "threshold_rs_kg": threshold_rs_kg,
        "visible_start_date": start_date.isoformat(),
        "visible_end_date": end_date.isoformat(),
        "requested_end_date": end_date.isoformat(),
        "forecast_limit_date": forecast_limit_end.isoformat(),
        "forecast_truncated": forecast_limit_end < end_date,
        "actual_end_date": actual_end_date.isoformat(),
        "historical": historical,
        "forecast": forecast,
        "forecast_overall_confidence": _overall_confidence_scores(forecast),
        "metadata": _metadata(),
        "saved_to_sqlite": saved,
        "diesel_price_change": diesel_scenario["resolved_change_rs_per_ton"],
        "retail_shift": diesel_scenario["retail_shift"],
        "diesel_scenario": diesel_scenario,
        **status,
        "forecast_start_date": forecast_display_start.isoformat() if forecast_display_start else None,
        "forecast_end_date": max((r["date"] for r in forecast), default=None),
    }
    if len(saved_runs) > 1:
        # Mixed AP + non-AP request: both saved runs are listed so consumers
        # can see exactly which grid each portion came from.
        response["saved_to_sqlite_runs"] = saved_runs
    return response


@app.get("/api/graphs/supply-balance")
def supply_balance_graph(
    states: str = Query("AP"),
    start_date: date = Query(...,
                             description="First date to display, YYYY-MM-DD"),
    end_date: date = Query(...,
                           description="Last date to display and forecast through, YYYY-MM-DD; requests beyond 180 days return the maximum supported forecast"),
) -> dict:
    """Graph 3: forecast AP monthly quantities and derive shortfall from their forecasts."""
    data = get_monthly_data().rename(columns={"month_start": "timestamp"})
    data["item_id"] = "AP_onion"
    selected_states = _parse_list(states, set(STATE_CODES), "states")
    if selected_states != ["AP"]:
        raise HTTPException(
            status_code=422,
            detail="The monthly supply-demand dataset currently contains Andhra Pradesh (AP) only.",
        )
    forecast_limit_end = _forecast_limit_end_date(data, end_date)
    horizon_days = _date_range_horizon(data, start_date, end_date)
    latest_month = pd.Timestamp(data["timestamp"].max()).to_period("M")
    limit_month = pd.Period(forecast_limit_end, freq="M")
    horizon_months = max(0, limit_month.ordinal - latest_month.ordinal)
    forecast_rows: list[dict] = []
    historical: list[dict] = []
    indexed: dict[str, dict[str, dict]] = {}
    db_values: list[dict] = []
    timestamps = pd.to_datetime(data["timestamp"]).dt.date
    history_mask = (timestamps >= start_date) & (timestamps <= end_date)
    target_columns = {
        "production": "production_t_month",
        "consumption": "consumption_t_month",
        "arrival": "arrival_t_month",
    }
    if horizon_months and start_date <= forecast_limit_end:
        for metric, column in target_columns.items():
            result = _run_target(data, column, horizon_months, freq="MS")
            for _, row in result.sort_values("timestamp").iterrows():
                month = pd.Timestamp(row["timestamp"]).date().isoformat()
                if not start_date.isoformat() <= month <= forecast_limit_end.isoformat():
                    continue
                q10, q50, q90 = _quantile_values(row)
                item = {
                    "date": month,
                    "state": "AP",
                    "state_name": STATE_NAMES["AP"],
                    "metric": metric,
                    "predicted_quantity_tonnes_month": round(q50, 4),
                    "p10_tonnes_month": round(q10, 4),
                    "p50_tonnes_month": round(q50, 4),
                    "p90_tonnes_month": round(q90, 4),
                    "predicted_quantity_mq_day": round(q50, 4),
                    "p10_mq_day": round(q10, 4),
                    "p50_mq_day": round(q50, 4),
                    "p90_mq_day": round(q90, 4),
                    "unit": "tonnes/month",
                }
                forecast_rows.append(item)
                indexed.setdefault(month, {})[metric] = item

    for metric, column in target_columns.items():
        for row in data.loc[history_mask, ["timestamp", column]].itertuples(index=False):
            quantity = _num_or_blank(getattr(row, column))
            historical.append({
                "date": row.timestamp.date().isoformat(),
                "state": "AP",
                "state_name": STATE_NAMES["AP"],
                "metric": metric,
                "actual_quantity_tonnes_month": quantity,
                "actual_quantity_mq_day": quantity,
                "unit": "tonnes/month",
            })

    balance = []
    for month, vals in sorted(indexed.items()):
        if not {"production", "consumption", "arrival"}.issubset(vals):
            continue
        production, consumption, arrival = (
            vals["production"], vals["consumption"], vals["arrival"])
        p10 = (consumption["p10_tonnes_month"] - arrival["p90_tonnes_month"]
               - production["p90_tonnes_month"])
        p50 = (consumption["predicted_quantity_tonnes_month"]
               - arrival["predicted_quantity_tonnes_month"]
               - production["predicted_quantity_tonnes_month"])
        p90 = (consumption["p90_tonnes_month"] - arrival["p10_tonnes_month"]
               - production["p10_tonnes_month"])
        balance.append({
            "date": month,
            "state": "AP",
            "state_name": STATE_NAMES["AP"],
            "shortfall_p10_tonnes_month": round(p10, 4),
            "shortfall_p50_tonnes_month": round(p50, 4),
            "shortfall_p90_tonnes_month": round(p90, 4),
            "shortfall_p10_metric_quintal_day": round(p10, 4),
            "shortfall_p50_metric_quintal_day": round(p50, 4),
            "shortfall_p90_metric_quintal_day": round(p90, 4),
            "classification": "potential_shortfall" if p50 > 0 else (
                "potential_surplus" if p50 < 0 else "near_balance"),
        })

    for row in forecast_rows:
        db_values.append({
            "state_code": row["state"], "target_key": row["metric"],
            "forecast_date": row["date"], "p10": row["p10_tonnes_month"],
            "p50": row["predicted_quantity_tonnes_month"],
            "p90": row["p90_tonnes_month"], "unit": "tonnes/month",
        })
    for row in balance:
        db_values.append({
            "state_code": row["state"], "target_key": "shortfall",
            "forecast_date": row["date"], "p10": row["shortfall_p10_tonnes_month"],
            "p50": row["shortfall_p50_tonnes_month"],
            "p90": row["shortfall_p90_tonnes_month"], "unit": "tonnes/month",
        })
    context_cols = list(target_columns.values())
    saved = (
        save_forecast_run(
            "graph3_supply_balance", horizon_days,
            pd.Timestamp(data["timestamp"].max()).date().isoformat(),
            _context_signature(data, context_cols), db_values, MODEL_ID,
            {
                "context_logic": {
                    metric: ["month_start", column]
                    for metric, column in target_columns.items()
                },
                "balance_formula": "consumption - (arrival + production)",
                "unit": "tonnes/month",
                "forecast_frequency": "monthly",
            },
        )
        if balance else None
    )
    warnings = [
        "Shortfall = Consumption - (Arrival + Production). Positive values indicate potential shortfall; negative values indicate potential surplus.",
        "Shortfall P10/P90 combine component quantiles conservatively and are not a calibrated joint prediction interval.",
    ]
    forecast_warning = _forecast_limit_warning(end_date, forecast_limit_end)
    if forecast_warning:
        warnings.append(forecast_warning)
    status = _status(data, frequency="monthly")
    first_forecast_date = min((row["date"] for row in forecast_rows), default=None)
    status["forecast_start_date"] = first_forecast_date
    status["warnings"] = warnings + status["warnings"]
    metadata = {
        **_metadata(),
        "frequency": "monthly",
        "quantity_unit": "tonnes/month",
        "confidence_score": {
            "available": False,
            "reason": ("The tolerance-band confidence is implemented for Graph 1/2 daily price rows; "
                       "Graph 3 combines component forecasts, so a per-day score is not applied yet."),
        },
    }
    return {"graph": "supply_demand_shortfall", "title": "Andhra Pradesh Monthly Supply-Demand Balance Forecast",
            "selected_states": selected_states, "selected_state_names": [STATE_NAMES[x] for x in selected_states],
            "horizon_days": horizon_days, "quantity_unit": "tonnes/month", "historical": historical,
            "quantity_forecast": forecast_rows, "balance_forecast": balance,
            "balance_formula": "consumption - (arrival + production)", "warnings": warnings, "metadata": metadata,
            "requested_end_date": end_date.isoformat(),
            "forecast_limit_date": forecast_limit_end.isoformat(),
            "forecast_truncated": forecast_limit_end < end_date,
            "forecast_overall_confidence": {"available": False,
                                            "note": "Overall confidence applies to Graph 1/2 daily price forecasts only; Graph 3 uses separate monthly component forecasts without per-day confidence."},
            "saved_to_sqlite": saved, **status,
            "forecast_end_date": max((r["date"] for r in forecast_rows), default=None)}


@app.get("/api/graphs/monthly-retail")
def monthly_retail_graph(
    states: str = Query("AP"),
    start_date: date = Query(...,
                             description="First date to display, YYYY-MM-DD"),
    end_date: date | None = Query(
        None,
        description=("Last date to display and forecast through, YYYY-MM-DD. "
                     "Defaults to the maximum supported date after the latest monthly observation."),
    ),
    features: str = Query(
        "wholesale,mandi",
        description=("Comma-separated retail context features: wholesale, arrival, mandi, "
                     "retail, production, consumption"),
    ),
) -> dict:
    data = get_monthly_retail_data().rename(columns={"month_start": "timestamp"})
    if end_date is None:
        latest_observation = pd.Timestamp(data["timestamp"].max()).date()
        end_date = latest_observation + timedelta(days=MAX_FORECAST_HORIZON_DAYS)
    data["item_id"] = "AP_onion"
    selected_states = _parse_list(states, set(STATE_CODES), "states")
    if selected_states != ["AP"]:
        raise HTTPException(
            status_code=422,
            detail="The monthly retail dataset currently contains Andhra Pradesh (AP) only.",
        )

    requested_features = [part.strip().lower() for part in features.split(",") if part.strip()]
    if not requested_features:
        requested_features = list(MONTHLY_RETAIL_FEATURES)
    unknown = sorted(set(requested_features) - set(MONTHLY_RETAIL_FEATURES))
    if unknown:
        raise HTTPException(
            status_code=422,
            detail=f"Unsupported features: {unknown}. Allowed: {sorted(MONTHLY_RETAIL_FEATURES)}",
        )
    required_features = list(dict.fromkeys(["retail", *requested_features]))
    missing = [feature for feature in required_features
               if MONTHLY_RETAIL_FEATURES[feature] not in data.columns]
    if missing:
        raise HTTPException(
            status_code=422,
            detail=f"Monthly dataset is missing columns for features: {missing}",
        )
    selected_features = list(dict.fromkeys(requested_features))
    covariate_features = [feature for feature in selected_features if feature != "retail"]
    covariate_cols = [MONTHLY_RETAIL_FEATURES[feature] for feature in covariate_features]

    forecast_limit_end = _forecast_limit_end_date(data, end_date)
    horizon_days = _date_range_horizon(data, start_date, end_date)
    latest_month = pd.Timestamp(data["timestamp"].max()).to_period("M")
    limit_month = pd.Period(forecast_limit_end, freq="M")
    horizon_months = max(0, limit_month.ordinal - latest_month.ordinal)

    forecast_rows: list[dict] = []
    historical: list[dict] = []
    indexed: dict[str, dict[str, dict]] = {}
    metric_forecasts: dict[str, list[tuple[str, float, float, float]]] = {}
    db_values: list[dict] = []
    timestamps = pd.to_datetime(data["timestamp"]).dt.date
    history_mask = (timestamps >= start_date) & (timestamps <= end_date)
    target_columns = {
        "production": "production_t_month",
        "consumption": "consumption_t_month",
        "arrival": "arrival_t_month",
    }

    if horizon_months and start_date <= forecast_limit_end:
        for metric, column in target_columns.items():
            result = _run_target(data, column, horizon_months, freq="MS")
            series: list[tuple[str, float, float, float]] = []
            for _, row in result.sort_values("timestamp").iterrows():
                month = pd.Timestamp(row["timestamp"]).date().isoformat()
                if not (start_date.isoformat() <= month <= forecast_limit_end.isoformat()):
                    continue
                q10, q50, q90 = _quantile_values(row)
                item = {
                    "date": month,
                    "state": "AP",
                    "state_name": STATE_NAMES["AP"],
                    "metric": metric,
                    "predicted_quantity_tonnes_month": round(q50, 4),
                    "p10_tonnes_month": round(q10, 4),
                    "p50_tonnes_month": round(q50, 4),
                    "p90_tonnes_month": round(q90, 4),
                    "predicted_quantity_mq_day": round(q50, 4),
                    "p10_mq_day": round(q10, 4),
                    "p50_mq_day": round(q50, 4),
                    "p90_mq_day": round(q90, 4),
                    "unit": "tonnes/month",
                }
                forecast_rows.append(item)
                indexed.setdefault(month, {})[metric] = item
                series.append((month, q10, q50, q90))
            metric_forecasts[metric] = series

        future_covariate_frames: list[pd.DataFrame] = []
        if "arrival" in covariate_features:
            arrival_series = metric_forecasts.get("arrival", [])
            if arrival_series:
                future_covariate_frames.append(pd.DataFrame({
                    "timestamp": [pd.Timestamp(item[0]) for item in arrival_series],
                    "arrival_t_month": [item[2] for item in arrival_series],
                }))
        if "production" in covariate_features:
            production_series = metric_forecasts.get("production", [])
            if production_series:
                future_covariate_frames.append(pd.DataFrame({
                    "timestamp": [pd.Timestamp(item[0]) for item in production_series],
                    "production_t_month": [item[2] for item in production_series],
                }))
        if "consumption" in covariate_features:
            consumption_series = metric_forecasts.get("consumption", [])
            if consumption_series:
                future_covariate_frames.append(pd.DataFrame({
                    "timestamp": [pd.Timestamp(item[0]) for item in consumption_series],
                    "consumption_t_month": [item[2] for item in consumption_series],
                }))
        if "wholesale" in covariate_features:
            result = _run_target(data, "wholesale_price_rs_kg", horizon_months, freq="MS")
            future_covariate_frames.append(pd.DataFrame({
                "timestamp": pd.to_datetime(result["timestamp"]),
                "wholesale_price_rs_kg": result["0.5"].astype(float).values,
            }))
        if "mandi" in covariate_features:
            result = _run_target(data, "mandi_price_rs_kg", horizon_months, freq="MS")
            future_covariate_frames.append(pd.DataFrame({
                "timestamp": pd.to_datetime(result["timestamp"]),
                "mandi_price_rs_kg": result["0.5"].astype(float).values,
            }))

        future_covariates = None
        if future_covariate_frames:
            future_covariates = future_covariate_frames[0]
            for frame in future_covariate_frames[1:]:
                future_covariates = future_covariates.merge(
                    frame, on="timestamp", how="left", validate="one_to_one")

        price_forecast_rows: list[dict] = []
        retail_col = "retail_price_rs_kg"
        result = _run_target(
            data, retail_col, horizon_months,
            context_covariates=covariate_cols,
            future_covariates=future_covariates,
            freq="MS",
        )
        for _, row in result.sort_values("timestamp").iterrows():
            month = pd.Timestamp(row["timestamp"]).date().isoformat()
            if not (start_date.isoformat() <= month <= forecast_limit_end.isoformat()):
                continue
            q10, q50, q90 = _quantile_values(row)
            price_forecast_rows.append({
                "date": month,
                "state": "AP",
                "state_name": STATE_NAMES["AP"],
                "metric": "retail",
                "predicted_price_rs_kg": round(q50, 4),
                "p10_rs_kg": round(q10, 4),
                "p50_rs_kg": round(q50, 4),
                "p90_rs_kg": round(q90, 4),
                "unit": "INR/kg",
            })
    else:
        price_forecast_rows = []

    for metric, column in target_columns.items():
        for row in data.loc[history_mask, ["timestamp", column]].itertuples(index=False):
            quantity = _num_or_blank(getattr(row, column))
            stamp = row.timestamp.date().isoformat() if hasattr(row.timestamp, "date") else str(row.timestamp)[:10]
            historical.append({
                "date": stamp,
                "state": "AP",
                "state_name": STATE_NAMES["AP"],
                "metric": metric,
                "actual_quantity_tonnes_month": quantity,
                "actual_quantity_mq_day": quantity,
                "unit": "tonnes/month",
            })

    if "retail_price_rs_kg" in data.columns:
        for row in data.loc[history_mask, ["timestamp", "retail_price_rs_kg"]].itertuples(index=False):
            stamp = row.timestamp.date().isoformat() if hasattr(row.timestamp, "date") else str(row.timestamp)[:10]
            historical.append({
                "date": stamp,
                "state": "AP",
                "state_name": STATE_NAMES["AP"],
                "metric": "retail",
                "actual_price_rs_kg": _num_or_blank(row.retail_price_rs_kg),
                "unit": "INR/kg",
            })

    balance: list[dict] = []
    for month, vals in sorted(indexed.items()):
        if not {"production", "consumption", "arrival"}.issubset(vals):
            continue
        production, consumption, arrival = (
            vals["production"], vals["consumption"], vals["arrival"])
        p10 = (consumption["p10_tonnes_month"] - arrival["p90_tonnes_month"]
               - production["p90_tonnes_month"])
        p50 = (consumption["predicted_quantity_tonnes_month"]
               - arrival["predicted_quantity_tonnes_month"]
               - production["predicted_quantity_tonnes_month"])
        p90 = (consumption["p90_tonnes_month"] - arrival["p10_tonnes_month"]
               - production["p10_tonnes_month"])
        balance.append({
            "date": month,
            "state": "AP",
            "state_name": STATE_NAMES["AP"],
            "shortfall_p10_tonnes_month": round(p10, 4),
            "shortfall_p50_tonnes_month": round(p50, 4),
            "shortfall_p90_tonnes_month": round(p90, 4),
            "shortfall_p10_metric_quintal_day": round(p10, 4),
            "shortfall_p50_metric_quintal_day": round(p50, 4),
            "shortfall_p90_metric_quintal_day": round(p90, 4),
            "classification": "potential_shortfall" if p50 > 0 else (
                "potential_surplus" if p50 < 0 else "near_balance"),
        })

    for row in forecast_rows:
        db_values.append({
            "state_code": row["state"], "target_key": row["metric"],
            "forecast_date": row["date"], "p10": row["p10_tonnes_month"],
            "p50": row["predicted_quantity_tonnes_month"],
            "p90": row["p90_tonnes_month"], "unit": "tonnes/month",
        })
    for row in price_forecast_rows:
        db_values.append({
            "state_code": row["state"], "target_key": "retail",
            "forecast_date": row["date"], "p10": row["p10_rs_kg"],
            "p50": row["predicted_price_rs_kg"], "p90": row["p90_rs_kg"],
            "unit": "INR/kg",
        })
    for row in balance:
        db_values.append({
            "state_code": row["state"], "target_key": "shortfall",
            "forecast_date": row["date"], "p10": row["shortfall_p10_tonnes_month"],
            "p50": row["shortfall_p50_tonnes_month"],
            "p90": row["shortfall_p90_tonnes_month"], "unit": "tonnes/month",
        })

    context_cols = list(dict.fromkeys([*target_columns.values(), *covariate_cols]))
    saved = (
        save_forecast_run(
            "graph4_monthly_retail",
            horizon_days,
            pd.Timestamp(data["timestamp"].max()).date().isoformat(),
            _context_signature(data, context_cols),
            db_values,
            MODEL_ID,
            {
                "context_logic": {
                    feature: MONTHLY_RETAIL_FEATURES[feature]
                    for feature in selected_features
                },
                "selected_features": selected_features,
                "balance_formula": "consumption - (arrival + production)",
                "unit": "tonnes/month and INR/kg",
                "forecast_frequency": "monthly",
            },
        )
        if (forecast_rows or price_forecast_rows or balance) else None
    )

    warnings = [
        "Shortfall = Consumption - (Arrival + Production). Positive values indicate potential shortfall; negative values indicate potential surplus.",
    ]
    forecast_warning = _forecast_limit_warning(end_date, forecast_limit_end)
    if forecast_warning:
        warnings.append(forecast_warning)
    status = _status(data, frequency="monthly")
    first_forecast_date = min(
        (row["date"] for row in (forecast_rows + price_forecast_rows)), default=None)
    status["forecast_start_date"] = first_forecast_date
    status["warnings"] = warnings + status["warnings"]
    metadata = {
        **_metadata(),
        "frequency": "monthly",
        "quantity_unit": "tonnes/month",
        "confidence_score": {
            "available": False,
            "reason": ("Monthly retail forecast uses selected context features; "
                       "per-day confidence is not applied."),
        },
    }
    return {
        "graph": "monthly_retail_forecast",
        "title": "Andhra Pradesh Monthly Supply and Retail Price Forecast",
        "selected_states": selected_states,
        "selected_state_names": [STATE_NAMES[x] for x in selected_states],
        "horizon_days": horizon_days,
        "quantity_unit": "tonnes/month",
        "price_unit": "INR/kg",
        "historical": historical,
        "quantity_forecast": forecast_rows,
        "balance_forecast": balance,
        "price_forecast": price_forecast_rows,
        "retail_forecast": price_forecast_rows,
        "balance_formula": "consumption - (arrival + production)",
        "selected_features": selected_features,
        "context_features": selected_features,
        "context_logic": {
            feature: MONTHLY_RETAIL_FEATURES[feature]
            for feature in selected_features
        },
        "warnings": warnings,
        "metadata": metadata,
        "requested_end_date": end_date.isoformat(),
        "forecast_limit_date": forecast_limit_end.isoformat(),
        "forecast_truncated": forecast_limit_end < end_date,
        "forecast_overall_confidence": {
            "available": False,
            "note": "Overall confidence applies to Graph 1/2 daily price forecasts only.",
        },
        "saved_to_sqlite": saved,
        **status,
        "forecast_end_date": max(
            (row["date"] for row in (forecast_rows + price_forecast_rows)), default=None),
    }


@app.get("/api/graphs/district-retail")
def district_retail_graph(
    districts: str = Query(
        ...,
        description="Comma-separated district names from the supported forecast dataset",
    ),
    start_date: date | None = Query(
        None,
        description="First date to display, YYYY-MM-DD; defaults to the earliest historical observation",
    ),
    end_date: date | None = Query(
        None,
        description="Last date to display and forecast through, YYYY-MM-DD; defaults to the last available forecast date",
    ),
    horizon_days: int | None = Query(
        None,
        ge=1,
        le=180,
        description=("Forecast horizon in days counted from the last historical "
                     "observation (7 = 7-day forecast, 14 = 14-day, 30 = 1 month, "
                     "60 = 2 months, 180 = 6 months). Mutually exclusive with "
                     "end_date; it replaces the requested end date."),
    ),
    threshold_rs_kg: float = Query(
        44.0,
        ge=0,
        description="Horizontal price threshold in INR/kg, echoed in the response "
                    "for the district chart threshold line.",
    ),
) -> dict:
    end_date_explicit = end_date is not None
    requested = [part.strip() for part in districts.split(",") if part.strip()]
    if not requested:
        raise HTTPException(
            status_code=422,
            detail="Select at least one district.",
        )

    db = get_db()
    forecast_docs = list(
        db["forecast_district_wise_data"].find({}, {"_id": 0}).sort("Date", 1))
    if not forecast_docs:
        raise HTTPException(status_code=500,
                            detail="forecast_district_wise_data is empty.")
    supported = sorted(
        key for key in forecast_docs[0]
        if key not in ("Date", "Y"))

    districts_lower = {name.lower(): name for name in supported}
    resolved: list[str] = []
    unknown: list[str] = []
    for name in requested:
        matched = districts_lower.get(name.lower())
        if matched is None:
            unknown.append(name)
        elif matched not in resolved:
            resolved.append(matched)
    if unknown:
        raise HTTPException(
            status_code=422,
            detail=f"Unsupported districts: {unknown}. Allowed: {supported}",
        )

    def _doc_date(value: object) -> date:
        return date.fromisoformat(str(value)[:10])

    if horizon_days is not None and end_date_explicit:
        raise HTTPException(
            status_code=422,
            detail="Provide either horizon_days or end_date, not both.",
        )

    last_history = list(
        db["district_wise_data"].find({}, {"Date": 1, "_id": 0}).sort("Date", -1).limit(1))
    last_date = _doc_date(last_history[0]["Date"]) if last_history else None

    if start_date is None:
        history_sample = list(
            db["district_wise_data"].find({}, {"Date": 1, "_id": 0}).sort("Date", 1).limit(1))
        start_date = _doc_date(history_sample[0]["Date"]) if history_sample else _doc_date(forecast_docs[0]["Date"])
    if horizon_days is not None:
        if last_date is None:
            raise HTTPException(
                status_code=422,
                detail="horizon_days requires historical observations to anchor the horizon.",
            )
        end_date = last_date + timedelta(days=horizon_days)
    elif end_date is None:
        end_date = _doc_date(forecast_docs[-1]["Date"])
    if start_date > end_date:
        raise HTTPException(status_code=422, detail="start_date must be on or before end_date.")

    # Price on the most recent historical date per district; the base of the
    # horizon change summary (last historic date -> last forecasted price).
    latest_actual: dict[str, dict] = {}
    pending = list(resolved)
    recent_docs = list(
        db["district_wise_data"].find({}, {"_id": 0}).sort("Date", -1).limit(10))
    for doc in recent_docs:
        if not pending:
            break
        try:
            stamp = _doc_date(doc["Date"])
        except Exception:
            continue
        for district in list(pending):
            value = doc.get(district)
            if value is None:
                continue
            try:
                price = float(value)
            except (TypeError, ValueError):
                continue
            # A stored NaN is a missing reading, not a price: skip it so the
            # "latest actual" base is always a real number.
            if not math.isfinite(price):
                continue
            latest_actual[district] = {
                "date": stamp.isoformat(), "price": round(price, 4)}
            pending.remove(district)

    historical: list[dict] = []
    forecast: list[dict] = []
    for doc in db["district_wise_data"].find({}, {"_id": 0}).sort("Date", 1):
        try:
            stamp = _doc_date(doc["Date"])
        except Exception:
            continue
        if not (start_date <= stamp <= end_date):
            continue
        for district in resolved:
            value = doc.get(district)
            if value is None:
                continue
            historical.append({
                "date": stamp.isoformat(),
                "district": district,
                "actual_price_rs_kg": _num_or_blank(value),
                "unit": "INR/kg",
            })

    for doc in forecast_docs:
        stamp = _doc_date(doc["Date"])
        if not (start_date <= stamp <= end_date):
            continue
        for district in resolved:
            value = doc.get(district)
            if value is None:
                continue
            try:
                price = float(value)
            except (TypeError, ValueError):
                continue
            # A NaN prediction is a failed run, not a number: skip the row
            # rather than persisting NaN into the forecast grid.
            if not math.isfinite(price):
                continue
            price = round(price, 4)
            forecast.append({
                "date": stamp.isoformat(),
                "district": district,
                "predicted_price_rs_kg": price,
                "p10_rs_kg": price,
                "p50_rs_kg": price,
                "p90_rs_kg": price,
                "unit": "INR/kg",
            })

    # Horizon change summary: last historic price -> last forecasted price in
    # the selected window, per district (e.g. 7-day / 14-day / 1m / 2m / 6m).
    change_summary: list[dict] = []
    for district in resolved:
        base = latest_actual.get(district)
        rows = [row for row in forecast if row["district"] == district]
        if not base or not rows:
            continue
        final_row = rows[-1]
        latest_price = base["price"]
        final_price = final_row["predicted_price_rs_kg"]
        change = final_price - latest_price
        percent = (change / latest_price * 100.0) if latest_price else None
        change_summary.append({
            "district": district,
            "latest_actual_date": base["date"],
            "latest_actual_price_rs_kg": latest_price,
            "final_forecast_date": final_row["date"],
            "final_forecast_price_rs_kg": final_price,
            "change_rs_kg": round(change, 2),
            "change_percent": round(percent, 2) if percent is not None else None,
            "change_direction": ("increase" if change > 0
                                 else "decrease" if change < 0 else "unchanged"),
            "unit": "INR/kg",
        })

    db_values = [{
        "state_code": row["district"], "target_key": "retail",
        "forecast_date": row["date"],
        "p10": row["p10_rs_kg"],
        "p50": row["p50_rs_kg"],
        "p90": row["p90_rs_kg"],
        "unit": "INR/kg",
    } for row in forecast]
    saved = (
        save_forecast_run(
            "graph5_district_retail",
            0,
            last_date.isoformat() if last_date else None,
            "district_selection",
            db_values,
            MODEL_ID,
            {"source": "forecast_district_wise_data", "frequency": "daily",
             "unit": "INR/kg"},
        )
        if db_values else None
    )

    status = {
        "last_observation_date": last_date.isoformat() if last_date else None,
        "data_staleness_days": ((date.today() - last_date).days if last_date else None),
    }
    warnings: list[str] = []
    if last_date and end_date and last_date < end_date:
        warnings.append(
            f"Historical observations end at {last_date.isoformat()}; the range "
            f"through {end_date.isoformat()} is completed with precomputed "
            "district forecasts.")
    return {
        "graph": "district_retail_forecast",
        "title": "District Retail Onion Price Forecast",
        "selected_districts": resolved,
        "supported_districts": supported,
        "historical": historical,
        "forecast": forecast,
        "change_summary": change_summary,
        "horizon_days": horizon_days,
        "threshold_rs_kg": threshold_rs_kg,
        "unit": "INR/kg",
        "metadata": _metadata(),
        **status,
        "visible_start_date": start_date.isoformat(),
        "visible_end_date": end_date.isoformat(),
        "forecast_start_date": min((r["date"] for r in forecast), default=None),
        "forecast_end_date": max((r["date"] for r in forecast), default=None),
        "data_sources": {"historical": "district_wise_data",
                         "forecast": "forecast_district_wise_data"},
        "saved_to_sqlite": saved,
        "warnings": warnings,
    }


@app.get("/api/forecasts/latest")
def latest_saved_forecast(graph_code: str | None = None) -> dict:
    result = get_latest_forecast(graph_code)
    if result is None:
        return {"forecast": None, "message": "No forecasts have been saved yet. Run a graph forecast first."}
    return {"forecast": result}


@app.get("/api/forecasts/runs")
def list_saved_forecast_runs(limit: int = Query(20, ge=1, le=100)) -> dict:
    """Summarize persisted forecast runs without expanding their value rows."""
    return {"runs": list_forecast_runs(limit)}


# ---------------------------------------------------------------------------
# BackTest (Graph 6): AP retail forecast vs actual
# ---------------------------------------------------------------------------
BACKTEST_COLLECTION = "backtest"
BACKTEST_WINDOWS = (7, 30, 90, 180)


def _backtest_col():
    return get_db()[BACKTEST_COLLECTION]


def _ensure_backtest_indexes() -> None:
    try:
        _backtest_col().create_index("date", unique=True)
    except Exception:
        pass


def _backtest_history_cutoff() -> str | None:
    """Latest date covered by the imported historical backtest (csv_backtest)."""
    row = _backtest_col().find_one(
        {"source": "csv_backtest"}, {"date": 1, "_id": 0}, sort=[("date", -1)]
    )
    return str(row["date"]) if row else None


def _match_saved_forecast_for_date(
        date_iso: str, observed_at: str | None, runs: list[dict[str, Any]]
) -> tuple[float, float, float, str, str, str, str] | None:
    """Pick the newest saved run eligible to compare against an observed actual.

    Eligibility:
      - run generated before the actual was observed
      - run's last observation date is before the actual date
      - run contains an AP retail forecast value for that date
    """
    for run in runs:
        generated_at = str(run.get("generated_at") or "")
        if not generated_at or generated_at >= (observed_at or ""):
            continue
        last_observation_date = str(run.get("last_observation_date") or "")
        if last_observation_date and last_observation_date >= date_iso:
            continue
        run_id = str(run.get("run_id") or "")
        forecast_by_date: dict[str, tuple[float, float, float]] = {}
        for value in (run.get("forecast_values") or []):
            if value.get("target_key") != "retail":
                continue
            forecast_date = str(value.get("forecast_date") or "")
            try:
                p10, p50, p90 = (
                    float(value["p10"]), float(value["p50"]), float(value["p90"]))
            except (KeyError, TypeError, ValueError):
                continue
            if forecast_date:
                forecast_by_date[forecast_date] = (p10, p50, p90)
        if date_iso in forecast_by_date:
            p10, p50, p90 = forecast_by_date[date_iso]
            return (
                round(p50, 4), round(p10, 4), round(p90, 4),
                last_observation_date, str(run.get("run_id") or ""), generated_at,
            )
    return None


def _backtest_extend(data: pd.DataFrame) -> None:
    """Sync Graph 6 backtest rows from saved forecasts and real actuals.

    Only real AP retail observations are compared. Each observed date is matched
    against a saved forecast run that existed before the actual was observed.
    If no eligible saved forecast exists, no comparison row is created.
    Future-only rows (graph1_live without an actual) are removed.
    """
    _ensure_backtest_indexes()
    col = _backtest_col()
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")

    cutoff_iso = _backtest_history_cutoff()
    actuals: list[dict[str, Any]] = history_store.real_ap_retail_observations_after(
        cutoff_iso
    )
    actual_by_date: dict[str, dict[str, Any]] = {str(o["date"]): o for o in actuals}

    runs = history_store.saved_forecast_runs("graph1_ap_prices")

    matched_dates: set[str] = set()
    for date_iso in sorted(actual_by_date):
        if cutoff_iso is not None and date_iso <= cutoff_iso:
            continue
        obs = actual_by_date[date_iso]
        observed_at = str(obs.get("observed_at") or "")
        match = _match_saved_forecast_for_date(date_iso, observed_at, runs)
        if match is None:
            continue
        forecast, lower, upper, origin, run_id, forecast_generated_at = match
        col.update_one(
            {"date": date_iso},
            {
                "$set": {
                    "actual": obs["actual"],
                    "updated_at": now,
                },
                "$setOnInsert": {
                    "date": date_iso,
                    "forecast": forecast,
                    "lower": lower,
                    "upper": upper,
                    "source": "graph1_live",
                    "origin": origin,
                    "run_id": run_id,
                    "forecast_generated_at": forecast_generated_at,
                    "observed_at": observed_at,
                    "version": 1,
                },
            },
            upsert=True,
        )
        matched_dates.add(date_iso)

    # Backfill actuals on matched rows whose observation arrived after creation.
    for date_iso in matched_dates:
        obs = actual_by_date.get(date_iso)
        if obs is None:
            continue
        col.update_one(
            {"date": date_iso},
            {"$set": {"actual": obs["actual"], "updated_at": now}},
        )

    # Remove future-only / unmatched live rows. Rows carrying a real actual are
    # kept as frozen comparisons.
    col.delete_many({
        "source": "graph1_live",
        "$or": [{"actual": None}, {"actual": {"$exists": False}}],
    })


def _maybe_refresh_backtest() -> None:
    try:
        _backtest_extend(get_data())
    except Exception:
        logger.exception("Backtest refresh failed")


def _backtest_read(start_date: date | None = None, end_date: date | None = None,
                   sources: list[str] | None = None) -> list[dict]:
    """Read-only backtest rows sorted by date, with optional date/source filters.

    Deliberately separate from the write path: seeding and the daily
    extend/backfill live in the Graph 6 endpoint and the scheduler loop
    (_maybe_refresh_backtest). The chatbot accuracy tool depends on this
    helper staying free of writes.
    """
    _ensure_backtest_indexes()
    q: dict[str, Any] = {}
    if start_date is not None:
        q["date"] = {"$gte": start_date.isoformat()}
    if end_date is not None:
        q.setdefault("date", {})["$lte"] = end_date.isoformat()
    if sources:
        q["source"] = {"$in": list(sources)}
    return list(_backtest_col().find(q, {"_id": 0}).sort("date", 1))


def _backtest_metrics(rows: list[dict]) -> dict:
    def _usable(record: dict) -> bool:
        """A NaN actual/forecast is a missing value, not a zero-sized error.

        JSON cannot express NaN, so unusable rows are excluded from the
        aggregates instead of poisoning them (and the whole response) with NaN.
        """
        try:
            return (record.get("actual") is not None
                    and math.isfinite(float(record.get("actual")))
                    and math.isfinite(float(record.get("forecast"))))
        except (TypeError, ValueError):
            return False

    with_actual = [r for r in rows if _usable(r)]
    last_actual_date = max((r["date"] for r in with_actual), default=None)

    def _window(window_days: int, subset: list[dict]) -> dict:
        if last_actual_date is None or not subset:
            return {"n": 0, "mae": None, "rmse": None, "mape": None,
                    "bias": None, "coverage_pct": None}
        cutoff = (date.fromisoformat(last_actual_date) - timedelta(days=window_days - 1)).isoformat()
        ws = [r for r in subset if r["date"] >= cutoff]
        if not ws:
            return {"n": 0, "mae": None, "rmse": None, "mape": None,
                    "bias": None, "coverage_pct": None}
        errors = [float(r["forecast"]) - float(r["actual"]) for r in ws]
        mae = sum(abs(e) for e in errors) / len(errors)
        rmse = (sum(e * e for e in errors) / len(errors)) ** 0.5
        mape = sum(abs(e) / float(r["actual"]) for e, r in zip(errors, ws)) / len(errors) * 100.0
        bias = sum(errors) / len(errors)
        hits = sum(1 for r in ws if r["lower"] is not None and r["upper"] is not None
                   and float(r["lower"]) <= float(r["actual"]) <= float(r["upper"]))
        coverage = hits / len(ws) * 100.0
        return {
            "n": len(ws),
            "mae": round(mae, 4),
            "rmse": round(rmse, 4),
            "mape": round(mape, 4),
            "bias": round(bias, 4),
            "coverage_pct": round(coverage, 2),
        }

    by_source: dict[str, dict] = {}
    for src in ("csv_backtest", "graph1_live"):
        src_rows = [r for r in with_actual if r.get("source") == src]
        by_source[src] = {
            str(w): _window(w, src_rows) for w in BACKTEST_WINDOWS
        }

    overall = {str(w): _window(w, with_actual) for w in BACKTEST_WINDOWS}
    return {
        "windows": [w for w in BACKTEST_WINDOWS],
        "last_actual_date": last_actual_date,
        "overall": overall,
        "by_source": by_source,
    }


def _backtest_parts(
    rows: list[dict],
    actual_retail: list[dict],
    actual_arrivals: list[dict],
    backtest_end: str | None = None,
) -> dict:
    """Split the in-range payload into the three parts the Graph 6 UI draws.

    1. ``history``: observed actuals that sit before the historical backtest;
    2. ``backtest``: observed actuals + forecast rows inside the historical
       backtest window (rows imported from the backtest CSV, source
       ``csv_backtest``);
    3. ``live``: forecasts appended after the historical backtest by the daily
       Graph 1 run (source ``graph1_live``), plus the newest in-range point.

    Every section only contains records already clipped to the requested
    ``start_date``/``end_date``. Empty sections keep ``null`` bounds and zero
    counts, so a range with only actuals (e.g. 2022-2023) reports an empty
    backtest/live section instead of leaking data from outside the range.
    """
    def _sorted(records: list[dict]) -> list[dict]:
        return sorted(records, key=lambda r: r["date"])

    actual_retail = _sorted(actual_retail)
    actual_arrivals = _sorted(actual_arrivals)
    rows = _sorted(rows)

    # The split comes from the Mongo records themselves, not from the source
    # label: the backtest part is the period that has both a forecast and an
    # observed actual (so the two can be compared), the live part is the
    # forward-looking tail that has no actual yet.
    forecast_dates = [r["date"] for r in rows]
    actual_dates = [r["date"] for r in actual_retail]
    bt_start = min(forecast_dates, default=None)
    # A date joins the backtest window only once a forecast row has a real
    # actual. Bare observed dates after the last frozen forecast stay in `live`.
    bt_end = backtest_end or max(actual_dates, default=None)
    backtest_rows = [r for r in rows
                     if bt_end is not None and r["date"] <= bt_end]
    live_rows = [r for r in rows
                 if bt_end is not None and r["date"] > bt_end]

    def _split(records: list[dict]) -> tuple[list[dict], list[dict], list[dict]]:
        if bt_start is None:
            return list(records), [], []
        return (
            [r for r in records if r["date"] < bt_start],
            [r for r in records if bt_start <= r["date"]
             and (bt_end is None or r["date"] <= bt_end)],
            [r for r in records if bt_end is not None and r["date"] > bt_end],
        )

    history_retail, window_retail, tail_retail = _split(actual_retail)
    history_arrivals, window_arrivals, tail_arrivals = _split(actual_arrivals)

    def _part(records: list[dict]) -> dict:
        if not records:
            return {"start": None, "end": None, "rows": 0}
        return {"start": records[0]["date"], "end": records[-1]["date"],
                "rows": len(records)}

    actual_by_date = {r["date"]: r for r in actual_retail}
    forecast_by_date = {r["date"]: r for r in rows}
    dates = sorted(set(actual_by_date) | set(forecast_by_date))
    latest = None
    if dates:
        # "Latest" is today's/ the most recent value, not the far end of the
        # forecast horizon: cap at today when the selected range runs past it.
        # A range that is entirely in the future has no such point, so fall
        # back to its newest forecast.
        today = date.today().isoformat()
        last = [d for d in dates if d <= today][-1] if any(
            d <= today for d in dates) else dates[-1]
        actual = actual_by_date.get(last) or {}
        forecast = forecast_by_date.get(last) or {}
        latest = {
            "date": last,
            "actual_price_rs_kg": actual.get("actual_price_rs_kg"),
            "forecast": forecast.get("forecast"),
            "lower": forecast.get("lower"),
            "upper": forecast.get("upper"),
            "source": forecast.get("source") or ("observed" if actual else None),
            "is_forecast_only": bool(forecast) and not bool(actual),
        }

    return {
        "history": {
            "retail": _part(history_retail),
            "arrivals": _part(history_arrivals),
        },
        "backtest": {
            "start": bt_start,
            "end": bt_end,
            "retail": _part(window_retail),
            "arrivals": _part(window_arrivals),
            "forecast": _part(backtest_rows),
        },
        "live": {
            "retail": _part(tail_retail),
            "arrivals": _part(tail_arrivals),
            "forecast": _part(live_rows),
        },
        "latest": latest,
    }


def _backtest_arrival_window(
        start_date: date | None, end_date: date | None, rows: list[dict],
) -> tuple[date, date] | None:
    """Date span for the optional arrivals list.

    Explicit query dates win; a missing bound falls back to the span of the
    backtest rows actually returned. Returns None when no span is known.
    """
    row_dates = [r["date"] for r in rows if r.get("date")]
    start = start_date or (date.fromisoformat(min(row_dates)) if row_dates else None)
    end = end_date or (date.fromisoformat(max(row_dates)) if row_dates else None)
    if start is None or end is None or start > end:
        return None
    return start, end


@app.get("/api/graphs/backtest")
def backtest_graph(
        start_date: date = Query(None, description="First date to display (YYYY-MM-DD)"),
        end_date: date = Query(None, description="Last date to display (YYYY-MM-DD)"),
        arrivals: bool = Query(
            False,
            description="Include historical AP daily mandi arrivals for the same date range."),
) -> dict:
    _ensure_backtest_indexes()
    rows = _backtest_read(start_date, end_date)
    # Filter out forecast-only rows so the endpoint never returns future forecasts.
    rows = [r for r in rows if r.get("actual") is not None]
    # Forecast-only rows: observed actuals are returned once via actual_retail /
    # actual_arrivals below, so they are deliberately omitted here. Metrics are
    # still computed above from the stored rows (which keep their actuals).
    out_rows = [
        {
            "date": r["date"],
            "forecast": r.get("forecast"),
            "lower": r.get("lower"),
            "upper": r.get("upper"),
            "source": r.get("source"),
            "origin": r.get("origin"),
            "run_id": r.get("run_id"),
            "forecast_generated_at": r.get("forecast_generated_at"),
            "observed_at": r.get("observed_at"),
        }
        for r in rows
    ]
    metrics = _backtest_metrics(rows)
    response = {
        "graph": "backtest",
        "title": "AP Retail Forecast vs Actual (BackTest)",
        "state": "AP",
        "state_name": "Andhra Pradesh",
        "series": "retail",
        "unit": "INR/kg",
        "rows": out_rows,
        "metrics": metrics,
        "total_rows": len(rows),
        "rows_with_actual": sum(1 for r in rows if r.get("actual") is not None),
    }
    # One read of the daily store powers both context series below. A failure
    # here must not take down the accuracy payload, so it degrades to empty
    # history lists instead of raising.
    try:
        data = get_data()
    except Exception:
        logger.exception("Backtest history load failed")
        data = None

    if arrivals:
        # Read-only context series: historical AP arrivals for the same window.
        # Metrics and the stored backtest rows are untouched by this option.
        window = _backtest_arrival_window(start_date, end_date, rows)
        arrival_rows = (
            _history_arrival_records(data, "AP", *window)
            if window and data is not None else []
        )
        response["arrivals"] = arrival_rows
        response["arrival_rows"] = len(arrival_rows)

    # Observed AP retail + arrivals history, always returned. AP only: these
    # helpers read just the AP_retail / AP arrival columns. The requested range
    # is inclusive and clipped to the span actually available in the store, so
    # an end date beyond the data returns everything up to the latest
    # observation and a range with no overlap returns empty lists. With no
    # dates the full history is returned. Read-only, no model calls; the
    # helpers are the same ones Graph 1 uses.
    if data is None or data.empty:
        all_retail, all_arrivals = [], []
    else:
        observed_dates = pd.to_datetime(data["timestamp"]).dt.date
        first_day, last_day = observed_dates.min(), observed_dates.max()
        hist_start = max(start_date, first_day) if start_date else first_day
        hist_end = min(end_date, last_day) if end_date else last_day
        if hist_start > hist_end:
            all_retail, all_arrivals = [], []
        else:
            all_retail = _history_price_records(data, "AP", "retail", hist_start, hist_end)
            all_arrivals = _history_arrival_records(data, "AP", hist_start, hist_end)
    # Explicit three-part view of exactly the records above: history (actuals
    # before the backtest), backtest (actuals + forecasts in the backtest
    # window) and live (records after it, plus the newest in-range point).
    # Additive only: rows/actuals/metrics keep their existing shapes.
    backtest_dates = [str(r["date"]) for r in rows
                      if r.get("source") == "csv_backtest" or r.get("actual") is not None]
    bt_start = min(backtest_dates, default=None)
    bt_end = max(backtest_dates, default=None)

    def _record_part(day: str) -> str:
        if bt_start is None or day < bt_start:
            return "history"
        if bt_end is None or day <= bt_end:
            return "backtest"
        return "live"

    for record in all_retail:
        record["part"] = _record_part(record["date"])
    for record in all_arrivals:
        record["part"] = _record_part(record["date"])
    for record in out_rows:
        # Matched rows have an actual observation; label them as backtest.
        record["part"] = "backtest" if record.get("source") == "csv_backtest" or record.get("actual") is not None else "live"

    response["actual_retail"] = all_retail
    response["actual_arrivals"] = all_arrivals
    response["actual_retail_rows"] = len(all_retail)
    response["actual_arrival_rows"] = len(all_arrivals)
    response["parts"] = _backtest_parts(out_rows, all_retail, all_arrivals, backtest_end=bt_end)
    return response
