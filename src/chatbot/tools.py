"""Read-only tool layer for the chatbot (Architecture A).

Each tool wraps EXISTING project code — the Graph 1/2/3 handlers in main.py
(plain functions), history loaders and status helpers. No new numerical logic:
the chatbot calls the same functions the dashboard and production frontend use.

Executed in-process (no HTTP loopback) so `_PREDICTION_CACHE`, dataset mtime
sync short-circuits and validation all apply unchanged.

`execute_tool` returns a ToolOutcome with TWO views of the SAME result:
- payload   : the full API-contract object (attached to the chat response so
              the UI can draw the real chart behind a toggle)
- compact   : a token-guarded summary (grouped stats + sample rows + warnings)
              that is shown to the Groq model so it narrates without 25KB dumps.
"""
from __future__ import annotations

import asyncio
import inspect
import json
import math
from dataclasses import dataclass, field
from datetime import date, timedelta
from typing import Any

import history_store
from history_store import STATE_CODES, STATE_NAMES

CHART_GRAPH_CODES = {
    "ap_price_forecast",
    "state_price_comparison",
    "supply_demand_shortfall",
    "forecast_vs_history",
    # Graph 6 accuracy payload (same contract as GET /api/graphs/backtest,
    # fetched read-only by explain_backtest_and_forecast).
    "backtest",
}
SAVED_GRAPH_CODES = {
    "ap_price_forecast",
    "state_price_comparison",
    "supply_demand_shortfall",
}
_SAVED_GRAPH_CODES = tuple(sorted(SAVED_GRAPH_CODES))

# Backwards-compatible name used by ToolOutcome.is_graph.
GRAPH_CODES = CHART_GRAPH_CODES

_SAMPLE_HEAD = 5
_SAMPLE_TAIL = 3
_MAX_SAMPLE_ROWS = 8

# State comparison is bounded BEFORE the handler runs. The handler returns one
# historical row per day for the whole requested range (its 180-day cap applies
# to the FORECAST, not to history), so an unbounded window such as "the last
# five years" would pull thousands of rows into the chart payload.
STATE_COMPARISON_MAX_WINDOW_DAYS = 180
STATE_COMPARISON_DEFAULT_HISTORY_DAYS = 30
STATE_COMPARISON_DEFAULT_FORECAST_DAYS = 30


# ---------------------------------------------------------------------------
# OpenAI/Groq tool schemas (the LLM's "phone list")
# ---------------------------------------------------------------------------

TOOL_SCHEMAS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "forecast_ap_prices",
            "description": (
                "Graph 1: forecast Andhra Pradesh (AP) daily onion retail, wholesale and/or "
                "mandi modal prices from today through end_date. Returns the predicted price, lower bound, "
                "upper bound and confidence score per date in ₹/kg, plus change vs latest actual. "
                "Use it for single-state AP price questions."),
            "parameters": {
                "type": "object",
                "properties": {
                    "price_types": {
                        "type": "array",
                        "items": {"type": "string", "enum": ["retail", "wholesale", "mandi_modal"]},
                        "description": "Which AP price series to forecast. Default: retail.",
                        "minItems": 1,
                    },
                    "start_date": {"type": "string", "description": "Display range start, YYYY-MM-DD."},
                    "end_date": {"type": "string", "description": "Forecast through date (max 180 days past last observation), YYYY-MM-DD."},
                    "threshold_rs_kg": {"type": "number", "description": "Optional price threshold line in ₹/kg (default 44)."},
                },
                "required": ["start_date", "end_date"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "forecast_state_comparison",
            "description": (
                "Graph 2: compare onion prices ACROSS STATES (any subset of AP, KA, MH, MP) "
                "over ONE bounded window. Each state is forecast independently; the result gives "
                "the predicted price, lower bound, upper bound and confidence score per date in "
                "₹/kg. Use it for questions like 'compare AP and MH'. It does NOT compare years "
                "of history: the window may cover at most "
                f"{STATE_COMPARISON_MAX_WINDOW_DAYS} days, and when the dates are omitted it "
                f"compares only the last {STATE_COMPARISON_DEFAULT_HISTORY_DAYS} days through "
                f"the next {STATE_COMPARISON_DEFAULT_FORECAST_DAYS} days. Use "
                "compare_forecast_to_history for year-over-year comparisons."),
            "parameters": {
                "type": "object",
                "properties": {
                    "states": {
                        "type": "array",
                        "items": {"type": "string", "enum": list(STATE_CODES)},
                        "description": (
                            "Which states to compare. Always pass exactly the states the user "
                            "named (e.g. AP and MH)."),
                        "minItems": 1,
                    },
                    "price_types": {
                        "type": "array",
                        "items": {"type": "string", "enum": ["retail", "wholesale", "mandi_modal"]},
                        "description": (
                            "Which price series to compare. Default: retail only. Add wholesale "
                            "or mandi modal only when the user asks for them."),
                        "minItems": 1,
                    },
                    "start_date": {
                        "type": "string",
                        "description": (
                            "First date to display, YYYY-MM-DD. Optional: defaults to 30 days "
                            "before today. The whole window may cover at most "
                            f"{STATE_COMPARISON_MAX_WINDOW_DAYS} days."),
                    },
                    "end_date": {
                        "type": "string",
                        "description": (
                            "Last date to display and forecast through, YYYY-MM-DD. Optional: "
                            "defaults to 30 days after today. The whole window may cover at most "
                            f"{STATE_COMPARISON_MAX_WINDOW_DAYS} days."),
                    },
                    "threshold_rs_kg": {"type": "number", "description": "Optional threshold line in ₹/kg (default 44)."},
                },
                "required": ["states"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "forecast_supply_balance",
            "description": (
                "Graph 3: AP-ONLY monthly production, consumption and arrivals forecast in tonnes/month plus the "
                "derived shortfall = consumption - (arrival + production). For non-AP states this dataset does not "
                "exist (the handler rejects them). Use for supply/demand shortfall questions."),
            "parameters": {
                "type": "object",
                "properties": {
                    "start_date": {"type": "string", "description": "Display range start, YYYY-MM-DD."},
                    "end_date": {"type": "string", "description": "Forecast through date, YYYY-MM-DD."},
                },
                "required": ["start_date", "end_date"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "factors",
            "description": (
                "Explain in simple, concise, non-technical language which historical data the forecast "
                "uses as context and what those signals can suggest. Use for questions about what influences "
                "prices, why a forecast moves, or which factors are included. This tool does not identify "
                "the cause of a particular price change. Clearly separate model inputs from external factors "
                "that are not included as separate inputs."),
            "parameters": {
                "type": "object",
                "properties": {
                    "target": {
                        "type": "string",
                        "enum": ["all", "retail", "wholesale", "mandi_modal", "supply_balance"],
                        "description": "Which forecast to explain. Default: all.",
                    },
                    "state": {
                        "type": "string",
                        "enum": list(STATE_CODES),
                        "description": "State for price forecasts. Default: AP. Supply balance is AP only.",
                    },
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_price_history",
            "description": (
                "Actual (non-forecast) stored history. Daily: per-state retail/wholesale/mandi prices in ₹/kg. "
                "Monthly: AP production, consumption and arrivals in tonnes/month. Use for 'what was price X on date Y' questions."),
            "parameters": {
                "type": "object",
                "properties": {
                    "frequency": {"type": "string", "enum": ["daily", "monthly"], "description": "daily (default) or monthly (AP quantities)."},
                    "state": {"type": "string", "enum": list(STATE_CODES), "description": "Daily frequency only. Default AP."},
                    "price_type": {"type": "string", "enum": ["retail", "wholesale", "mandi_modal"], "description": "Daily frequency only. Default retail."},
                    "start_date": {"type": "string", "description": "History window start, YYYY-MM-DD."},
                    "end_date": {"type": "string", "description": "History window end, YYYY-MM-DD."},
                },
                "required": ["start_date", "end_date"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "data_freshness",
            "description": (
                "Check the latest observation date, data age, forecast start date, and warnings. "
                "Use whenever 'is the data up to date?' matters."),
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_saved_forecast",
            "description": (
                "Fetch the latest forecast run persisted in the MongoDB store (by Graph 1/2/3 calls) with its saved "
                "predicted values, lower bounds and upper bounds. "
                "Use for 'repeat the last saved forecast' style questions."),
            "parameters": {
                "type": "object",
                "properties": {
                    "graph_code": {
                        "type": "string",
                        "enum": _SAVED_GRAPH_CODES,
                        "description": "Omit for the latest run of any graph.",
                    },
                    "limit": {"type": "integer", "description": "How many saved values to list (default 20, max 40)."},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "compare_forecast_to_history",
            "description": (
                "Compare a forecast window with actual prices on the same calendar dates in prior years. "
                "Use for questions like 'forecast the next 2 months and compare with the last 3 years'. "
                "The forecast horizon is capped at 180 days. When an exact calendar date is unavailable, "
                "the nearest observation within match_window_days is used."),
            "parameters": {
                "type": "object",
                "properties": {
                    "state": {
                        "type": "string",
                        "enum": list(STATE_CODES),
                        "description": "State code. Default: AP.",
                    },
                    "price_type": {
                        "type": "string",
                        "enum": ["retail", "wholesale", "mandi_modal"],
                        "description": "Price series to compare. Default: retail.",
                    },
                    "forecast_start": {
                        "type": "string",
                        "description": "First forecast date, YYYY-MM-DD.",
                    },
                    "forecast_end": {
                        "type": "string",
                        "description": "Last forecast date, YYYY-MM-DD (max 180 days past the latest observation).",
                    },
                    "lookback_years": {
                        "type": "integer",
                        "description": "Number of prior years to compare (1-5, default 3).",
                    },
                    "match_window_days": {
                        "type": "integer",
                        "description": "Nearest-date tolerance in days (0-7, default 3).",
                    },
                },
                "required": ["forecast_start", "forecast_end"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "explain_backtest_and_forecast",
            "description": (
                "AP retail accuracy data plus a model explanation: how well past retail "
                "forecasts matched actual observations (MAE, RMSE, MAPE, bias, bound "
                "coverage and sample counts over 7/30/90/180-day windows, overall and per "
                "data source), and how the forecasts are produced, what the bounds mean "
                "and which factors are not included. Use for questions about forecast "
                "accuracy, past performance, backtesting, calibration or the forecast "
                "method. AP retail only."),
            "parameters": {
                "type": "object",
                "properties": {
                    "mode": {
                        "type": "string",
                        "enum": ["backtest", "model", "both"],
                        "description": "backtest = accuracy numbers, model = explanation, both (default).",
                    },
                    "backtest_source": {
                        "type": "string",
                        "enum": ["all", "csv_backtest", "graph1_live"],
                        "description": "Which accuracy data source. csv_backtest = imported historical "
                                       "backtest, graph1_live = live forecasts with actuals filled in as "
                                       "observations arrive. Default: all.",
                    },
                    "start_date": {"type": "string", "description": "Accuracy window start, YYYY-MM-DD."},
                    "end_date": {"type": "string", "description": "Accuracy window end, YYYY-MM-DD."},
                },
            },
        },
    },
]

_TOOL_NAMES = {schema["function"]["name"] for schema in TOOL_SCHEMAS}


# ---------------------------------------------------------------------------
# Outcome container
# ---------------------------------------------------------------------------

@dataclass
class ToolOutcome:
    name: str
    arguments: dict[str, Any]
    payload: dict[str, Any] | None = None
    compact: dict[str, Any] | None = None
    error: str | None = None
    tools_exceptions: list[str] = field(default_factory=list)

    @property
    def is_graph(self) -> bool:
        return bool(self.payload and self.payload.get("graph") in GRAPH_CODES)

    @property
    def chart_kind(self) -> str | None:
        return self.payload.get("graph") if self.is_graph else None


def _bad_args(name: str, message: str) -> ToolOutcome:
    return ToolOutcome(name=name, arguments={}, error=message)


def _parse_date(raw: Any, label: str) -> date:
    try:
        return date.fromisoformat(str(raw).strip())
    except (ValueError, TypeError) as exc:
        raise ValueError(f"{label} must be YYYY-MM-DD: {raw!r}") from exc


def _join(values: Any, allowed: set[str] | tuple[str, ...], label: str, default: str,
          transform=None) -> str:
    if values is None:
        return default
    if transform is None:
        transform = lambda s: s.strip().lower()  # noqa: E731  (price types are lowercase)
    if isinstance(values, str):
        values = [v for v in values.split(",") if v.strip()]
    elif not isinstance(values, (list, tuple, set)):
        values = [values]
    cleaned = []
    for value in values:
        check = transform(str(value))
        if check not in allowed:
            raise ValueError(f"Unsupported {label}: {value!r}. Allowed: {sorted(allowed)}")
        cleaned.append(check)
    if not cleaned:
        raise ValueError(f"Select at least one {label}.")
    return ",".join(dict.fromkeys(cleaned))


def _single_choice(raw: Any, allowed: set[str] | tuple[str, ...], label: str, default: str,
                   transform=None) -> str:
    """Resolve one enum value; reject comma lists that `_join` would accept."""
    value = _join(raw, allowed, label, default, transform=transform)
    if "," in value:
        raise ValueError(
            f"{label} must be a single value. Allowed: {sorted(allowed)}")
    return value


def _optional_number(args: dict[str, Any], key: str) -> float | None:
    raw = args.get(key)
    if raw is None or raw == "":
        return None
    try:
        value = float(raw)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{key} must be a number: {raw!r}") from exc
    if not math.isfinite(value) or value < 0:
        raise ValueError(f"{key} must be a non-negative number: {raw!r}")
    return value


# ---------------------------------------------------------------------------
# Compaction helpers (token guard): summarize rows per series/group
# ---------------------------------------------------------------------------

def _rows_in_range(rows: list[dict[str, Any]], start: date, end: date) -> list[dict[str, Any]]:
    selected = [
        row for row in rows
        if start.isoformat() <= str(row.get("date", ""))[:10] <= end.isoformat()
    ]
    return selected or []


def _group_key(row: dict[str, Any]) -> tuple[str, ...]:
    parts = (row.get("state"), row.get("price_type") or row.get("metric"))
    return tuple(str(part) for part in parts if part is not None)


def _value_key(rows: list[dict[str, Any]], candidates: tuple[str, ...]) -> str | None:
    for candidate in candidates:
        if rows and candidate in rows[0]:
            return candidate
    return None


def _sample_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """First N + last M rows (sorted by date), deduplicated."""
    ordered = sorted(rows, key=lambda r: str(r.get("date", "")))
    head = ordered[:_SAMPLE_HEAD]
    tail = ordered[-_SAMPLE_TAIL:] if len(ordered) > _SAMPLE_HEAD else []
    seen, sample = set(), []
    for row in [*head, *tail]:
        key = row.get("date")
        if key not in seen:
            seen.add(key)
            sample.append(row)
    return sample


_CHAT_FORECAST_FIELD_NAMES = {
    "p10": "lower_bound",
    "p50": "predicted_value",
    "p90": "upper_bound",
    "p10_rs_kg": "lower_bound_rs_kg",
    "p50_rs_kg": "predicted_price_rs_kg",
    "p90_rs_kg": "upper_bound_rs_kg",
    "p10_tonnes_month": "lower_bound_tonnes_month",
    "p50_tonnes_month": "predicted_quantity_tonnes_month",
    "p90_tonnes_month": "upper_bound_tonnes_month",
    "p10_mq_day": "lower_bound_mq_day",
    "p50_mq_day": "predicted_quantity_mq_day",
    "p90_mq_day": "upper_bound_mq_day",
    "shortfall_p10_tonnes_month": "lower_bound_shortfall_tonnes_month",
    "shortfall_p50_tonnes_month": "predicted_shortfall_tonnes_month",
    "shortfall_p90_tonnes_month": "upper_bound_shortfall_tonnes_month",
    "shortfall_p10_metric_quintal_day": "lower_bound_shortfall_metric_quintal_day",
    "shortfall_p50_metric_quintal_day": "predicted_shortfall_metric_quintal_day",
    "shortfall_p90_metric_quintal_day": "upper_bound_shortfall_metric_quintal_day",
    # Diesel-scenario fields (request-time arithmetic on AP retail rows, never
    # persisted). Mapped so compacts stay plain-language and never leak the
    # internal p10/p90 key names (an unmapped "adjusted_p10_rs_kg" contains the
    # literal "p10_rs_kg", which compacts must not expose).
    "adjusted_price_rs_kg": "adjusted_predicted_price_rs_kg",
    "adjusted_p10_rs_kg": "adjusted_lower_bound_rs_kg",
    "adjusted_p90_rs_kg": "adjusted_upper_bound_rs_kg",
    # Graph 6 accuracy rows (date, actual, forecast, lower, upper, source,
    # origin) — same mapping rationale: plain-language compacts.
    "actual": "actual_price_rs_kg",
    "forecast": "predicted_price_rs_kg",
    "lower": "lower_bound_rs_kg",
    "upper": "upper_bound_rs_kg",
}


def _chat_forecast_row(row: dict[str, Any]) -> dict[str, Any]:
    """Present internal forecast fields to the assistant in plain language."""
    return {_CHAT_FORECAST_FIELD_NAMES.get(key, key): value for key, value in row.items()}


def _finite_number(value: Any, digits: int = 4) -> float | None:
    """Coerce a record value to a rounded float; '' / blank / NaN -> None.

    History records now send missing UPAg values as '' (JSON has no NaN), so
    chatbot arithmetic must treat '' exactly like a missing observation.
    """
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(number):
        return None
    return round(number, digits)


def _summarize_series(rows: list[dict[str, Any]], value_candidates: tuple[str, ...]) -> list[dict[str, Any]]:
    groups: dict[tuple[str, ...], list[dict[str, Any]]] = {}
    for row in rows:
        groups.setdefault(_group_key(row), []).append(row)

    summaries = []
    for key, group_rows in sorted(groups.items()):
        ordered = sorted(group_rows, key=lambda r: str(r.get("date", "")))
        value_key = _value_key(ordered, value_candidates)
        # '' / NaN are missing observations, never values to average over.
        values = [
            value for value in (
                _finite_number(row.get(value_key)) for row in ordered if value_key)
            if value is not None
        ]
        state, series = (key + ("<none>",))[:2]
        summary: dict[str, Any] = {
            "state": state,
            "series": series,
            "rows": len(ordered),
            "first_date": ordered[0].get("date") if ordered else None,
            "last_date": ordered[-1].get("date") if ordered else None,
        }
        if value_key and values:
            summary["unit_value_key"] = _CHAT_FORECAST_FIELD_NAMES.get(value_key, value_key)
            summary["first"] = round(values[0], 4)
            summary["last"] = round(values[-1], 4)
            summary["min"] = round(min(values), 4)
            summary["max"] = round(max(values), 4)
            summary["avg"] = round(sum(values) / len(values), 4)
            summary["trend"] = round(values[-1] - values[0], 4)
        for extra in ("confidence_score", "predicted_price_rs_kg", "p50_rs_kg",
                      "p10_rs_kg", "p90_rs_kg"):
            if extra in (ordered[0] if ordered else {}):
                display_key = _CHAT_FORECAST_FIELD_NAMES.get(extra, extra)
                summary.setdefault("first_row", {})[display_key] = ordered[0][extra]
        sample = _sample_rows(ordered)
        if sample:
            summary["sample_rows"] = [_chat_forecast_row(row) for row in sample]
        summaries.append(summary)
    return summaries


_HISTORY_VALUE_KEYS = ("actual_price_rs_kg", "actual_quantity_tonnes_month")
_FORECAST_VALUE_KEYS = ("p50_rs_kg", "predicted_quantity_tonnes_month")
_GRAPH_META_KEYS = (
    "graph", "title", "unit", "threshold_rs_kg", "horizon_days",
    "last_observation_date", "data_staleness_days", "actual_end_date",
    "requested_end_date", "forecast_limit_date", "forecast_truncated",
    "forecast_start_date", "forecast_end_date", "balance_formula",
    "quantity_unit", "selected_states", "selected_state_names",
    "selected_price_types", "price_types",
)


def compact_graph_payload(payload: dict[str, Any]) -> dict[str, Any]:
    compact = {key: payload.get(key) for key in _GRAPH_META_KEYS if payload.get(key) is not None}
    compact["history_summary"] = _summarize_series(payload.get("historical") or [], _HISTORY_VALUE_KEYS)
    compact["forecast_summary"] = _summarize_series(payload.get("forecast") or [], _FORECAST_VALUE_KEYS)
    quantity_forecast = payload.get("quantity_forecast") or []
    if quantity_forecast:
        compact["quantity_forecast_summary"] = _summarize_series(
            quantity_forecast, _FORECAST_VALUE_KEYS)
    balance = payload.get("balance_forecast") or []
    if balance:
        compact["balance_forecast"] = [_chat_forecast_row(row) for row in balance]
    compact["data_verify_note"] = (
        "Quote only numbers present above. Forecast rows use predicted values, lower bounds, "
        "upper bounds and confidence scores when available."
    )
    return compact


def compact_payload(payload: dict[str, Any], graph_like: bool) -> dict[str, Any]:
    if graph_like:
        return compact_graph_payload(payload)
    return payload


# ---------------------------------------------------------------------------
# Tool implementations (thin wrappers over EXISTING project code)
# ---------------------------------------------------------------------------

def _callable_kwargs(FN, kwargs: dict[str, Any]) -> dict[str, Any]:
    """Resolve FastAPI Query-defaults to their plain values.

    Graph handlers are plain functions but their defaults are `fastapi.params.Query`
    instances (for the HTTP layer). Called in-process, an unpassed optional argument
    would otherwise leak the Query OBJECT into the payload and crash handlers that
    do `.split()` on it. This mirrors what FastAPI does at request time.
    """
    import inspect

    try:
        from fastapi import params as fastapi_params
        query_types = (fastapi_params.Query,)
    except Exception:  # pragma: no cover - FastAPI always present here
        query_types = ()

    resolved: dict[str, Any] = {}
    for name, param in inspect.signature(FN).parameters.items():
        if name in kwargs:
            resolved[name] = kwargs[name]
            continue
        default = param.default
        if query_types and isinstance(default, query_types):
            resolved[name] = getattr(default, "default", None)
    return resolved


def _run(FN, name: str, /, **kwargs) -> ToolOutcome:
    """Call an existing graph handler, converting FastAPI errors to chat-safe errors."""
    try:
        payload = FN(**_callable_kwargs(FN, kwargs))
        if inspect.isawaitable(payload):
            payload = asyncio.run(payload)
    except Exception as exc:  # includes fastapi.HTTPException(422/500)
        detail = getattr(exc, "detail", None) or f"{type(exc).__name__}: {exc}"
        return ToolOutcome(name=name, arguments=kwargs, error=str(detail))
    return ToolOutcome(
        name=name,
        arguments=kwargs,
        payload=payload,
        compact=compact_graph_payload(payload),
    )


def tool_forecast_ap_prices(args: dict[str, Any]) -> ToolOutcome:
    from main import ap_retail_graph

    try:
        kwargs = dict(
            price_types=_join(args.get("price_types"), {"retail", "wholesale", "mandi_modal"},
                              "price types", "retail"),
            start_date=_parse_date(args.get("start_date"), "start_date"),
            end_date=_parse_date(args.get("end_date"), "end_date"),
        )
        threshold = _optional_number(args, "threshold_rs_kg")
        if threshold is not None:
            kwargs["threshold_rs_kg"] = threshold
    except ValueError as exc:
        return _bad_args("forecast_ap_prices", str(exc))
    return _run(ap_retail_graph, "forecast_ap_prices", **kwargs)


def _state_comparison_window(args: dict[str, Any]) -> tuple[date, date, bool]:
    """Resolve the comparison window, defaulting to a short recent period.

    Returns (start_date, end_date, defaulted). With no dates the window is the
    last 30 days through the next 30 days. With only one date, the missing
    bound is filled so the window stays 30 days wide and correctly ordered.
    Either way the handler never receives an unbounded range.
    """
    raw_start = args.get("start_date")
    raw_end = args.get("end_date")
    if not raw_start and not raw_end:
        today = date.today()
        return (today - timedelta(days=STATE_COMPARISON_DEFAULT_HISTORY_DAYS),
                today + timedelta(days=STATE_COMPARISON_DEFAULT_FORECAST_DAYS),
                True)

    start_date = _parse_date(raw_start, "start_date") if raw_start else None
    end_date = _parse_date(raw_end, "end_date") if raw_end else None
    if start_date is None:
        start_date = end_date - timedelta(days=STATE_COMPARISON_DEFAULT_HISTORY_DAYS)
    elif end_date is None:
        end_date = start_date + timedelta(days=STATE_COMPARISON_DEFAULT_FORECAST_DAYS)
    if start_date > end_date:
        raise ValueError("start_date must be on or before end_date.")
    return start_date, end_date, False


def _state_comparison_clarification(args: dict[str, Any], start_date: date,
                                     end_date: date) -> ToolOutcome:
    """A normal result asking for a shorter window.

    The handler is never called for an oversized window: the user gets a
    question to answer instead of an error screen.
    """
    message = (
        f"I can compare up to {STATE_COMPARISON_MAX_WINDOW_DAYS} days at a time. "
        "What shorter period would you like?"
    )
    return ToolOutcome(
        name="forecast_state_comparison",
        arguments=args,
        compact={
            "clarification": message,
            "max_window_days": STATE_COMPARISON_MAX_WINDOW_DAYS,
            "requested_window_days": (end_date - start_date).days,
            "requested_start_date": start_date.isoformat(),
            "requested_end_date": end_date.isoformat(),
            "next_step": (
                "Ask the user for a start_date and end_date within the "
                f"{STATE_COMPARISON_MAX_WINDOW_DAYS}-day limit."),
        },
    )


def tool_forecast_state_comparison(args: dict[str, Any]) -> ToolOutcome:
    from main import state_comparison_graph

    try:
        states = _join(args.get("states"), set(STATE_CODES), "states", "AP,KA,MH,MP",
                       transform=lambda s: s.strip().upper())
        price_types = _join(args.get("price_types"), {"retail", "wholesale", "mandi_modal"},
                            "price types", "retail")
        start_date, end_date, defaulted = _state_comparison_window(args)
    except ValueError as exc:
        return _bad_args("forecast_state_comparison", str(exc))

    # Guard BEFORE the handler runs: it would return one historical row per day
    # for the whole range, and its 180-day cap applies to the forecast only.
    if (end_date - start_date).days > STATE_COMPARISON_MAX_WINDOW_DAYS:
        return _state_comparison_clarification(args, start_date, end_date)

    kwargs: dict[str, Any] = dict(
        states=states,
        price_types=price_types,
        start_date=start_date,
        end_date=end_date,
    )
    threshold = _optional_number(args, "threshold_rs_kg")
    if threshold is not None:
        kwargs["threshold_rs_kg"] = threshold

    outcome = _run(state_comparison_graph, "forecast_state_comparison", **kwargs)
    if outcome.compact is not None:
        outcome.compact["comparison_window"] = {
            "start_date": start_date.isoformat(),
            "end_date": end_date.isoformat(),
            "days": (end_date - start_date).days,
            "defaulted": defaulted,
        }
    return outcome


def tool_forecast_supply_balance(args: dict[str, Any]) -> ToolOutcome:
    from main import supply_balance_graph

    try:
        kwargs = dict(
            start_date=_parse_date(args.get("start_date"), "start_date"),
            end_date=_parse_date(args.get("end_date"), "end_date"),
        )
    except ValueError as exc:
        return _bad_args("forecast_supply_balance", str(exc))
    return _run(supply_balance_graph, "forecast_supply_balance", **kwargs)


def tool_get_price_history(args: dict[str, Any]) -> ToolOutcome:
    import main as api
    from main import _history_price_records

    try:
        start = _parse_date(args.get("start_date"), "start_date")
        end = _parse_date(args.get("end_date"), "end_date")
        if start > end:
            raise ValueError("start_date must be on or before end_date.")
        frequency = str(args.get("frequency") or "daily").lower()
        if frequency not in {"daily", "monthly"}:
            raise ValueError(f"frequency must be daily or monthly: {frequency!r}")
    except ValueError as exc:
        return _bad_args("get_price_history", str(exc))

    if frequency == "daily":
        try:
            state = _join(args.get("state"), set(STATE_CODES), "state", "AP",
                          transform=lambda s: s.strip().upper())
            price_type = _join(args.get("price_type"), {"retail", "wholesale", "mandi_modal"},
                               "price type", "retail")
        except ValueError as exc:
            return _bad_args("get_price_history", str(exc))
        try:
            data = api.get_data()
            rows = _history_price_records(data, state.strip().upper(), price_type, start, end)
        except Exception as exc:
            return ToolOutcome(name="get_price_history", arguments=args,
                               error=f"{type(exc).__name__}: {exc}")
        payload = {"frequency": "daily", "state": state.strip().upper(), "price_type": price_type,
                   "start_date": start.isoformat(), "end_date": end.isoformat(), "rows": rows}
        compact = _compact_history_rows(rows, start, end,
                                        ("state", "price_type"), value_keys=_HISTORY_VALUE_KEYS)
    else:
        try:
            monthly = history_store.load_ap_monthly_history()
        except Exception as exc:
            return ToolOutcome(name="get_price_history", arguments=args,
                               error=f"{type(exc).__name__}: {exc}")
        rows = []
        mask = (monthly["month_start"].dt.date >= start) & (monthly["month_start"].dt.date <= end)
        for _, month_row in monthly.loc[mask].sort_values("month_start").iterrows():
            stamp = pd_month_iso(month_row["month_start"])
            for metric, column in (("production", "production_t_month"),
                                   ("consumption", "consumption_t_month"),
                                   ("arrival", "arrival_t_month")):
                rows.append({"date": stamp, "state": "AP", "metric": metric,
                             "actual_quantity_tonnes_month": _finite_number(month_row[column]),
                             "unit": "tonnes/month"})
        payload = {"frequency": "monthly", "state": "AP",
                   "start_date": start.isoformat(), "end_date": end.isoformat(), "rows": rows}
        compact = _compact_history_rows(rows, start, end,
                                        ("state", "metric"), value_keys=_HISTORY_VALUE_KEYS)
    return ToolOutcome(name="get_price_history", arguments=args, payload=payload, compact=compact)


def tool_factors(args: dict[str, Any]) -> ToolOutcome:
    """Describe the real forecast inputs without claiming causal attribution."""
    target = str(args.get("target") or "all").strip().lower()
    targets = {"retail", "wholesale", "mandi_modal", "supply_balance"}
    if target != "all" and target not in targets:
        return _bad_args("factors", f"Unsupported target: {target!r}. Allowed: {sorted(targets | {'all'})}")

    state = str(args.get("state") or "AP").strip().upper()
    if state not in STATE_CODES:
        return _bad_args("factors", f"Unsupported state: {state!r}. Allowed: {list(STATE_CODES)}")
    if target == "supply_balance" and state != "AP":
        return _bad_args("factors", "The monthly supply-balance forecast is available for AP only.")

    from main import _price_context_columns

    price_names = {
        "retail": "retail prices",
        "wholesale": "wholesale prices",
        "mandi_modal": "mandi modal prices",
    }
    relationship_notes = {
        "wholesale": (
            "Wholesale prices can signal broader market movement that may also reach retail; "
            "the model does not measure a guaranteed pass-through."
        ),
        "mandi_modal": (
            "Mandi modal prices show market trading levels and can provide context for retail movement; "
            "the model does not measure a guaranteed effect."
        ),
        "arrival": (
            "Lower arrivals can coincide with upward price pressure, while higher arrivals can ease it; "
            "this is context, not proof of cause."
        ),
    }
    selected_targets = (
        list(price_names) if target == "all"
        else [] if target == "supply_balance"
        else [target]
    )
    factors_by_target: list[dict[str, Any]] = []

    for price_type in selected_targets:
        price_column = history_store.PRICE_COLUMNS[state][price_type]
        arrival_column = history_store.QUANTITY_COLUMNS[state]["arrival"]
        factors = []
        for column in _price_context_columns(state, price_type):
            if column == price_column:
                factors.append({
                    "factor": f"Past {state} {price_names[price_type]}",
                    "role": "The price being forecast",
                    "what_it_can_suggest": "Recent values help the model follow the pattern in this same price series.",
                })
                continue
            if column == arrival_column:
                factor_key = "arrival"
                factor_name = f"Past {state} mandi arrivals"
            else:
                factor_key = next(
                    measure for measure in price_names
                    if history_store.PRICE_COLUMNS[state][measure] == column
                )
                factor_name = f"Past {state} {price_names[factor_key]}"
            factors.append({
                "factor": factor_name,
                "role": "Market context",
                "what_it_can_suggest": relationship_notes[factor_key],
            })
        # Every daily price forecast adds the derived yearly seasonality
        # features (main._run_target: known_seasonality for all daily series).
        # They are calendar-derived, not store columns, so they never appear
        # in _price_context_columns above.
        factors.append({
            "factor": "Yearly seasonal pattern",
            "role": "Calendar feature (known future)",
            "what_it_can_suggest": (
                "This forecast includes a yearly seasonal pattern derived "
                "directly from the calendar date, so future dates get exact "
                "seasonal values with nothing left to forecast."
            ),
        })
        factors_by_target.append({
            "forecast": f"{state} {price_names[price_type]}",
            "model_context": factors,
            "future_context": (
                "The yearly seasonal values for future dates come straight from the calendar, so they "
                "are exact. For future dates, the model also uses separate forecasts of the listed "
                "market-context series; these are estimates, not known future observations."
            ),
        })

    if target in {"all", "supply_balance"}:
        factors_by_target.append({
            "forecast": "AP monthly supply balance",
            "model_context": [
                {
                    "factor": f"Past AP monthly {metric}",
                    "role": f"Used to forecast {metric} on its own",
                    "what_it_can_suggest": description,
                }
                for metric, description in (
                    ("production", "Earlier production values help the model continue that series' pattern."),
                    ("consumption", "Earlier consumption values help the model continue that series' pattern."),
                    ("arrivals", "Earlier arrival values help the model continue that series' pattern."),
                )
            ],
            "future_context": (
                "Production, consumption, and arrivals are forecast separately; the shortfall or surplus "
                "is then calculated from those three forecasts."
            ),
        })

    payload = {
        "target": target,
        "state": state,
        "forecasts": factors_by_target,
        "not_included_as_separate_inputs": [
            "Weather and storms",
            "Transport or fuel costs",
            "Policy changes or sudden disruptions",
        ],
        "limits": (
            "These inputs provide historical context; they do not prove what caused a particular price "
            "change or measure each factor's effect. External factors are not added as separate model inputs, "
            "though past effects may already appear in the recorded prices or arrivals."
        ),
    }
    return ToolOutcome(name="factors", arguments=args, payload=payload, compact=payload)


def pd_month_iso(timestamp) -> str:
    return f"{timestamp.year:04d}-{timestamp.month:02d}-01"


def _compact_history_rows(rows: list[dict[str, Any]], start: date, end: date,
                          group_keys: tuple[str, ...], value_keys: tuple[str, ...]) -> dict[str, Any]:
    summaries = _summarize_series(rows, value_keys)
    for summary in summaries:
        state_code = summary.get("state")
        if state_code in STATE_NAMES:
            summary["state_name"] = STATE_NAMES[state_code]
    in_range = [r for r in rows if start.isoformat() <= str(r.get("date", ""))[:10] <= end.isoformat()]
    return {"frequency_window": [start.isoformat(), end.isoformat()],
            "rows_total": len(rows), "rows_in_window": len(in_range),
            "history_summary": summaries,
            "data_verify_note": ("Quote only numbers present above; sample_rows show the raw rows for exact values."),
            }


def tool_data_freshness(args: dict[str, Any]) -> ToolOutcome:
    import main as api

    try:
        data = api.get_data()
        status = api._status(data)
    except Exception as exc:
        return ToolOutcome(name="data_freshness", arguments=args, error=f"{type(exc).__name__}: {exc}")

    return ToolOutcome(
        name="data_freshness",
        arguments=args,
        payload=status,
        compact=status,
    )


def _shift_year(value: date, years: int) -> date:
    """Shift a date by whole years, clamping 29 February to 28 February."""
    try:
        return value.replace(year=value.year + years)
    except ValueError:
        return date(value.year + years, 2, 28)


def _bounded_int(args: dict[str, Any], key: str, default: int, low: int, high: int) -> int:
    raw = args.get(key)
    if raw is None or raw == "":
        return default
    try:
        value = int(raw)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{key} must be an integer: {raw!r}") from exc
    if not low <= value <= high:
        raise ValueError(f"{key} must be between {low} and {high}: {value}")
    return value


def _nearest_history(
    history_by_date: dict[date, dict[str, Any]],
    target: date,
    window_days: int,
) -> tuple[date | None, dict[str, Any] | None]:
    """Find the closest observation to `target`, preferring the exact date."""
    for offset in range(0, window_days + 1):
        offsets = (0,) if offset == 0 else (offset, -offset)
        for delta in offsets:
            candidate = target + timedelta(days=delta)
            if candidate in history_by_date:
                return candidate, history_by_date[candidate]
    return None, None


def _sample_comparison_rows(rows: list[dict[str, Any]], limit: int = 24) -> list[dict[str, Any]]:
    if len(rows) <= limit:
        return rows
    half = limit // 2
    return [*rows[:half], *rows[-half:]]


def _comparison_summaries(
    rows_by_year: dict[int, list[dict[str, Any]]],
    forecast_row_count: int,
) -> list[dict[str, Any]]:
    summaries = []
    for year in sorted(rows_by_year):
        entries = rows_by_year[year]
        actuals = [e["actual_price_rs_kg"] for e in entries if e["actual_price_rs_kg"] is not None]
        predicted = [e["predicted_price_rs_kg"] for e in entries]
        deltas = [e["delta_rs_kg"] for e in entries if e["delta_rs_kg"] is not None]
        percents = [e["delta_pct"] for e in entries if e["delta_pct"] is not None]
        summaries.append({
            "year": year,
            "matched_days": len(entries),
            "missing_days": max(0, forecast_row_count - len(entries)),
            "avg_actual_price_rs_kg": round(sum(actuals) / len(actuals), 4) if actuals else None,
            "avg_predicted_price_rs_kg": round(sum(predicted) / len(predicted), 4) if predicted else None,
            "avg_delta_rs_kg": round(sum(deltas) / len(deltas), 4) if deltas else None,
            "avg_delta_pct": round(sum(percents) / len(percents), 2) if percents else None,
        })
    return summaries


def tool_compare_forecast_to_history(args: dict[str, Any]) -> ToolOutcome:
    """Compare a forecast window with the same calendar dates in prior years."""
    import main as api

    try:
        state = _single_choice(args.get("state"), set(STATE_CODES), "state", "AP",
                               transform=lambda s: s.strip().upper())
        price_type = _single_choice(args.get("price_type"),
                                    {"retail", "wholesale", "mandi_modal"},
                                    "price type", "retail")
        start = _parse_date(args.get("forecast_start"), "forecast_start")
        end = _parse_date(args.get("forecast_end"), "forecast_end")
        if start > end:
            raise ValueError("forecast_start must be on or before forecast_end.")
        lookback_years = _bounded_int(args, "lookback_years", 3, 1, 5)
        match_window_days = _bounded_int(args, "match_window_days", 3, 0, 7)
    except ValueError as exc:
        return _bad_args("compare_forecast_to_history", str(exc))

    try:
        if state == "AP":
            from main import ap_retail_graph

            forecast_outcome = _run(
                ap_retail_graph,
                "compare_forecast_to_history",
                price_types=price_type,
                start_date=start,
                end_date=end,
            )
        else:
            from main import state_comparison_graph

            forecast_outcome = _run(
                state_comparison_graph,
                "compare_forecast_to_history",
                states=state,
                price_types=price_type,
                start_date=start,
                end_date=end,
            )
    except Exception as exc:
        return ToolOutcome(name="compare_forecast_to_history", arguments=args,
                           error=f"{type(exc).__name__}: {exc}")

    if forecast_outcome.error:
        return ToolOutcome(name="compare_forecast_to_history", arguments=args,
                           error=forecast_outcome.error)

    forecast_payload = forecast_outcome.payload or {}
    forecast_rows = [
        row for row in forecast_payload.get("forecast") or []
        if row.get("state") == state
        and row.get("price_type") == price_type
        and start.isoformat() <= str(row.get("date", ""))[:10] <= end.isoformat()
    ]

    try:
        data = api.get_data()
    except Exception as exc:
        return ToolOutcome(name="compare_forecast_to_history", arguments=args,
                           error=f"{type(exc).__name__}: {exc}")

    historical_rows: list[dict[str, Any]] = []
    for offset in range(1, lookback_years + 1):
        target_start = _shift_year(start, -offset)
        target_end = _shift_year(end, -offset)
        fetch_start = min(target_start, target_end) - timedelta(days=match_window_days)
        fetch_end = max(target_start, target_end) + timedelta(days=match_window_days)
        historical_rows.extend(api._history_price_records(
            data, state, price_type, fetch_start, fetch_end))

    history_by_date: dict[date, dict[str, Any]] = {}
    for row in historical_rows:
        try:
            row_date = date.fromisoformat(str(row.get("date", ""))[:10])
        except ValueError:
            continue
        history_by_date.setdefault(row_date, row)

    comparison_rows: list[dict[str, Any]] = []
    rows_by_year: dict[int, list[dict[str, Any]]] = {
        start.year - offset: [] for offset in range(1, lookback_years + 1)
    }
    for forecast_row in sorted(forecast_rows, key=lambda row: str(row.get("date", ""))):
        try:
            forecast_date = date.fromisoformat(str(forecast_row.get("date", ""))[:10])
            predicted = round(float(forecast_row["p50_rs_kg"]), 4)
        except (KeyError, TypeError, ValueError):
            continue

        for offset in range(1, lookback_years + 1):
            # Group by lookback year, not the matched date's calendar year, so a
            # forecast window crossing New Year stays one comparison series.
            year = start.year - offset
            matched_date, matched = _nearest_history(
                history_by_date, _shift_year(forecast_date, -offset), match_window_days)
            actual = _finite_number(matched["actual_price_rs_kg"]) if matched else None
            delta = round(predicted - actual, 4) if actual is not None else None
            entry = {
                "forecast_date": forecast_date.isoformat(),
                "predicted_price_rs_kg": predicted,
                "compare_year": year,
                "matched_date": matched_date.isoformat() if matched_date else None,
                "actual_price_rs_kg": actual,
                "delta_rs_kg": delta,
                "delta_pct": round(delta / actual * 100, 2) if delta is not None and actual else None,
            }
            comparison_rows.append(entry)
            if actual is not None:
                rows_by_year[year].append(entry)

    summaries = _comparison_summaries(rows_by_year, len(forecast_rows))
    warnings: list[str] = []
    if forecast_payload.get("forecast_truncated"):
        limit = forecast_payload.get("forecast_limit_date") or "the available horizon"
        warnings.append(
            f"The forecast window was shortened to {limit} because the model "
            "cannot forecast past that date.")
    if not forecast_rows:
        warnings.append("No forecast rows were returned for the requested window.")
    if not comparison_rows or all(item["matched_days"] == 0 for item in summaries):
        warnings.append(
            "No historical observations matched the requested calendar dates in the prior years.")

    compact = {
        "state": state,
        "state_name": STATE_NAMES[state],
        "price_type": price_type,
        "unit": "INR/kg",
        "forecast_window": [start.isoformat(), end.isoformat()],
        "lookback_years": lookback_years,
        "match_window_days": match_window_days,
        "forecast_rows": len(forecast_rows),
        "historical_rows": len(historical_rows),
        "year_summary": summaries,
        "comparison_rows": _sample_comparison_rows(comparison_rows),
        "caveats": [
            "Historical prices are nominal ₹/kg and are not adjusted for inflation.",
            "When an exact calendar date is unavailable, the nearest observation within "
            "the match window is used.",
            "Forecast values are model estimates, not guarantees.",
        ],
        "data_verify_note": "Quote only numbers present above.",
        "warnings": warnings,
    }
    payload = {
        "graph": "forecast_vs_history",
        "title": f"{STATE_NAMES[state]} {price_type} forecast vs prior years",
        "state": state,
        "state_name": STATE_NAMES[state],
        "price_type": price_type,
        "unit": "INR/kg",
        "forecast_window": [start.isoformat(), end.isoformat()],
        "lookback_years": lookback_years,
        "match_window_days": match_window_days,
        "forecast": forecast_rows,
        "historical": historical_rows,
        "comparison_rows": comparison_rows,
        "year_summary": summaries,
        "warnings": warnings,
    }
    return ToolOutcome(
        name="compare_forecast_to_history",
        arguments=args,
        payload=payload,
        compact=compact,
    )


def tool_get_saved_forecast(args: dict[str, Any]) -> ToolOutcome:
    raw_code = args.get("graph_code")
    graph_code = str(raw_code) if raw_code else None
    if graph_code and graph_code not in SAVED_GRAPH_CODES:
        return _bad_args("get_saved_forecast",
                         f"Unknown graph_code {graph_code!r}. Allowed: {sorted(SAVED_GRAPH_CODES)}")
    try:
        limit_raw = int(args.get("limit") or 20)
    except (TypeError, ValueError):
        limit_raw = 20
    limit = max(1, min(limit_raw, 40))
    try:
        run = history_store.get_latest_forecast(graph_code)
    except Exception as exc:
        return ToolOutcome(name="get_saved_forecast", arguments=args,
                           error=f"{type(exc).__name__}: {exc}")
    if run is None:
        payload = {"saved": False, "message": "No forecasts have been saved yet."}
        return ToolOutcome(name="get_saved_forecast", arguments=args, payload=payload, compact=dict(payload))
    values = run.get("forecast_values") or []
    run_view = {k: run.get(k) for k in ("run_id", "graph_code", "generated_at", "model_id",
                                        "horizon_days", "last_observation_date")}
    compact = {**run_view, "saved_values_count": len(values),
               "values_sample": [_chat_forecast_row(row) for row in values[:limit]]}
    return ToolOutcome(name="get_saved_forecast", arguments=args,
                       payload={**run_view, "forecast_values": values}, compact=compact)


# ---------------------------------------------------------------------------
# Accuracy data + model explanation (Graph 6 collection, read-only)
# ---------------------------------------------------------------------------

_BACKTEST_SOURCES = ("csv_backtest", "graph1_live")

# Code-grounded explanation of how the forecasts are produced and what they do
# not include (see _price_target_forecast/_run_target in main.py, the quantile
# calibration note in docs/API.md, and the Graph 6 data provenance). Deterministic
# on purpose: the LLM narrates this text, it never rephrases the facts.
_MODEL_EXPLANATION: dict[str, Any] = {
    "forecast_values": (
        "The model produces three values per date: a central predicted value plus "
        "a lower bound and an upper bound. The central value is the best single "
        "estimate. The lower-to-upper range is the model's prediction interval, "
        "not a guarantee: its width is calibrated against past accuracy so that "
        "about 80% of comparable past actual values fell inside it."
    ),
    "retail_inputs": [
        "Past AP retail prices (the series being forecast)",
        "Past wholesale prices",
        "Past mandi modal prices",
        "Past mandi arrivals",
        "A yearly seasonal pattern derived from the calendar date (deterministic, "
        "so future dates get exact seasonal values)",
    ],
    "future_inputs_note": (
        "For future dates the model also uses estimated future values of the "
        "wholesale, mandi and arrival context series. Those context series are "
        "forecast separately first, so they are estimates with their own "
        "uncertainty, not known future observations."
    ),
    "not_included_as_separate_inputs": [
        "Weather and storms",
        "Transport or fuel costs",
        "Policy changes or sudden disruptions",
    ],
    "limits": (
        "Forecasts are estimates with stated uncertainty. They do not explain what "
        "caused a particular price move and do not promise exact prices. Prices can "
        "also move because of factors outside the model inputs, though past effects "
        "of such factors may already be reflected in the recorded history."
    ),
    "accuracy_data": (
        "The stored accuracy data combines an imported historical backtest "
        "(source: csv_backtest) with live daily forecasts whose actuals are filled "
        "in as observations arrive (source: graph1_live). Every metric states which "
        "source it covers and how many actual observations (n) it is based on."
    ),
}


def _backtest_metrics_summary(metrics: dict[str, Any]) -> list[dict[str, Any]]:
    """One compact entry per window: overall stats, plus per-source stats only
    when they add information (some but not all sources have data — when every
    source has data the overall row already covers the pool)."""
    by_source = metrics.get("by_source") or {}
    summaries = []
    for window in metrics.get("windows") or []:
        key = str(window)
        entry: dict[str, Any] = {"window_days": int(window), **(metrics["overall"][key])}
        per_source = {src: stats[key] for src, stats in by_source.items() if stats[key].get("n")}
        if 0 < len(per_source) < len(by_source):
            entry["by_source"] = per_source
        summaries.append(entry)
    return summaries


def tool_explain_backtest_and_forecast(args: dict[str, Any]) -> ToolOutcome:
    """Accuracy metrics from the stored Graph 6 collection plus a model explanation.

    Read-only by design: the collection's seeding and daily extend/backfill live in
    the Graph 6 endpoint and the scheduler loop (main._backtest_extend), never here.
    The payload mirrors the GET /api/graphs/backtest contract so the chat renderer
    can draw it like any other graph.
    """
    mode = str(args.get("mode") or "both").strip().lower()
    if mode not in {"backtest", "model", "both"}:
        return _bad_args("explain_backtest_and_forecast",
                         f"Unsupported mode: {mode!r}. Allowed: ['backtest', 'both', 'model']")
    try:
        source = _single_choice(args.get("backtest_source"),
                                {"all", *_BACKTEST_SOURCES}, "backtest_source", "all")
        start = _parse_date(args["start_date"], "start_date") if args.get("start_date") else None
        end = _parse_date(args["end_date"], "end_date") if args.get("end_date") else None
    except ValueError as exc:
        return _bad_args("explain_backtest_and_forecast", str(exc))
    if start and end and start > end:
        return _bad_args("explain_backtest_and_forecast",
                         "start_date must be on or before end_date.")

    explanation = {"topic": "model", "series": "AP retail forecast", **_MODEL_EXPLANATION}
    if mode == "model":
        return ToolOutcome(name="explain_backtest_and_forecast", arguments=args,
                           payload=dict(explanation), compact=dict(explanation))

    try:
        import main as api
        sources = None if source == "all" else [source]
        rows = api._backtest_read(start, end, sources)
        metrics = api._backtest_metrics(rows)
    except Exception as exc:
        return ToolOutcome(name="explain_backtest_and_forecast", arguments=args,
                           error=f"{type(exc).__name__}: {exc}")

    requested = {
        "mode": mode,
        "backtest_source": source,
        "start_date": start.isoformat() if start else None,
        "end_date": end.isoformat() if end else None,
    }
    with_actual = [row for row in rows if row.get("actual") is not None]
    payload = {
        "graph": "backtest",
        "title": "AP Retail Forecast vs Actual (BackTest)",
        "state": "AP",
        "state_name": "Andhra Pradesh",
        "series": "retail",
        "unit": "INR/kg",
        "requested": requested,
        "rows": rows,
        "metrics": metrics,
        "total_rows": len(rows),
        "rows_with_actual": len(with_actual),
    }
    compact = {
        "topic": "accuracy",
        "series": "AP retail",
        "unit": "INR/kg",
        "requested": requested,
        "last_actual_date": metrics.get("last_actual_date"),
        "total_rows": len(rows),
        "rows_with_actual": len(with_actual),
        "window_note": (
            "Each accuracy window (7/30/90/180 days) ends at the last date with an "
            "actual observation inside the requested range."
        ),
        "metrics_summary": _backtest_metrics_summary(metrics),
        "sample_rows": [_chat_forecast_row(row) for row in _sample_rows(with_actual or rows)],
        "data_verify_note": "Quote only numbers present above.",
    }
    if not rows:
        compact["message"] = (
            "No stored accuracy data matched the requested filters."
            if (start or end or source != "all")
            else "No stored accuracy data is available yet."
        )
    if mode == "both":
        payload["explanation"] = _MODEL_EXPLANATION
        compact["explanation"] = _MODEL_EXPLANATION
    return ToolOutcome(name="explain_backtest_and_forecast", arguments=args,
                       payload=payload, compact=compact)


# NOTE (intent clarity): the arguments-dict key order matches the schema so the
# compact JSON shown to the LLM mirrors the tool descriptions.

EXECUTORS = {
    "forecast_ap_prices": tool_forecast_ap_prices,
    "forecast_state_comparison": tool_forecast_state_comparison,
    "forecast_supply_balance": tool_forecast_supply_balance,
    "factors": tool_factors,
    "get_price_history": tool_get_price_history,
    "data_freshness": tool_data_freshness,
    "get_saved_forecast": tool_get_saved_forecast,
    "compare_forecast_to_history": tool_compare_forecast_to_history,
    "explain_backtest_and_forecast": tool_explain_backtest_and_forecast,
}


def execute_tool(name: str, arguments: dict[str, Any]) -> ToolOutcome:
    """Dispatch a (validated) tool call. Unknown tools become errors narrated by the LLM."""
    if name not in _TOOL_NAMES:
        return ToolOutcome(name=name, arguments={},
                           error=f"Unknown tool {name!r}. Allowed: {sorted(_TOOL_NAMES)}")
    call_args = arguments if isinstance(arguments, dict) else {}
    return EXECUTORS[name](call_args)


def tool_message_content(outcome: ToolOutcome) -> str:
    if outcome.error:
        return json.dumps({"error": outcome.error}, ensure_ascii=False)
    return json.dumps(outcome.compact or {}, ensure_ascii=False, default=str)
