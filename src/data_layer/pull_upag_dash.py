"""Scheduled ingestion job: pull UPAg Dash data for 4 states into MongoDB.

Run modes:
  python pull_upag_dash.py --once --json      default action (intended for the API scheduler)
  python pull_upag_dash.py --dry-run          fetch + compare, zero DB writes
  python pull_upag_dash.py --days 3           catch-up back 3 days from yesterday
  python pull_upag_dash.py --from ... --to ... explicit window
  python pull_upag_dash.py --states AP,MP     limit states
  python pull_upag_dash.py --recovery         catch up the full missing range on restart
  python pull_upag_dash.py --force            re-fetch already-filled dates (manual correction)

Behavior:
  * Each run first checks which (date, state) pairs are not ``filled`` and
    requests those dates through yesterday (IST). Filled dates inside the
    lookback window cost no API calls; older gaps are included automatically.
  * Real UPAG rows are written; the state/date is marked ``filled`` and later
    runs skip it.
  * HTTP 200 with zero rows is ``pending_empty`` and is retried at the next
    6-hourly run. Only dates older than UPAG_DASH_EMPTY_GRACE_DAYS become an
    empty date record with blank values -- never previous-date numbers.
  * HTTP failures/outages are ``failed`` and never become empty records.
  * No interpolation and no carry-forward rows are created.

Exit codes: 0 success / skipped-with-lock-busy; 1 one or more states failed.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import logging
import os
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "ui"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from typing import Any

import pandas as pd
from dotenv import load_dotenv

import dash_client
import dash_extract
import history_store

ROOT = Path(__file__).resolve().parent.parent.parent
load_dotenv(ROOT / "config" / ".env")
logging.basicConfig(level=os.getenv("LOG_LEVEL", "INFO"))
logger = logging.getLogger("onion-dash-ingestion")

# India's business timezone; a fixed offset avoids needing an IANA tz database on Windows.
IST_TZ = dt.timezone(dt.timedelta(hours=5, minutes=30), name="IST")
DATASET_FIRST_DATE = dt.date(2022, 1, 1)
DEFAULT_LOOKBACK_DAYS = 7
DEFAULT_EMPTY_GRACE_DAYS = 1
DEFAULT_LOCK_MAX_AGE_SEC = 7200
SNAPSHOT_DIR = ROOT / "data" / "snapshots"
SNAPSHOT_PREFIX = "upag_dash_"
LOCK_PATH = ROOT / "data" / "pull_upag_dash.lock"
CORRECTIONS_CSV = ROOT / "data" / "corrections_log.csv"
CORRECTIONS_COLUMNS = ["ingested_utc", "state", "date", "column", "old_value", "new_value", "applied"]
SOURCE_DEFAULT = "upag_dash_6h"
SOURCE_CORRECTION = "upag_dash_6h_correction"
SOURCE_EMPTY = history_store.UPAG_SOURCE_EMPTY

STATUS_PENDING_EMPTY = history_store.UPAG_STATUS_PENDING_EMPTY
STATUS_FAILED = history_store.UPAG_STATUS_FAILED
STATUS_FILLED = history_store.UPAG_STATUS_FILLED
STATUS_EMPTY = history_store.UPAG_STATUS_EMPTY


def today_ist() -> dt.date:
    return dt.datetime.now(IST_TZ).date()


def daterange(from_date: dt.date, to_date: dt.date):
    day = from_date
    while day <= to_date:
        yield day
        day += dt.timedelta(days=1)


def plan_window(today: dt.date, days_back: int, explicit_from: str | None, explicit_to: str | None,
                full_history: bool) -> tuple[str, str]:
    """One scheduled run's requested window as (from_iso, to_iso). Pure for tests."""
    if explicit_from or explicit_to:
        if not (explicit_from and explicit_to):
            raise ValueError("--from and --to must be provided together.")
        try:
            from_date = dt.date.fromisoformat(explicit_from)
            to_date = dt.date.fromisoformat(explicit_to)
        except ValueError as exc:
            raise ValueError(f"Dates must be ISO YYYY-MM-DD strings: {exc}") from exc
        if from_date > to_date:
            raise ValueError("--from must not be after --to.")
        return from_date.isoformat(), to_date.isoformat()
    yesterday = today - dt.timedelta(days=1)
    if full_history:
        return DATASET_FIRST_DATE.isoformat(), yesterday.isoformat()
    days_back = max(1, int(days_back))
    return (today - dt.timedelta(days=days_back)).isoformat(), yesterday.isoformat()


def plan_gap_window(today: dt.date, last_real_iso: str | None,
                    lookback_days: int = DEFAULT_LOOKBACK_DAYS) -> tuple[str, str]:
    """Default run window: first unfilled date (or lookback) through yesterday.

    The per-date/per-state ledger decides which dates inside this window are
    actually fetched, so filled dates inside the lookback cost no API calls.
    """
    to_date = today - dt.timedelta(days=1)
    lookback = max(1, int(lookback_days))
    start = to_date - dt.timedelta(days=lookback - 1)
    if last_real_iso:
        try:
            last_real = dt.date.fromisoformat(str(last_real_iso)[:10])
        except ValueError:
            last_real = None
        if last_real is not None:
            start = min(start, last_real + dt.timedelta(days=1))
    start = max(DATASET_FIRST_DATE, min(start, to_date))
    if start > to_date:
        return to_date.isoformat(), to_date.isoformat()
    return start.isoformat(), to_date.isoformat()


def contiguous_windows(dates: list[str]) -> list[tuple[str, str, list[str]]]:
    """Group sorted ISO dates into contiguous one-API-call windows."""
    ordered = sorted(set(dates))
    if not ordered:
        return []
    windows: list[tuple[str, str, list[str]]] = []
    group = [dt.date.fromisoformat(ordered[0])]
    for raw in ordered[1:]:
        current = dt.date.fromisoformat(raw)
        if current == group[-1] + dt.timedelta(days=1):
            group.append(current)
        else:
            windows.append((group[0].isoformat(), group[-1].isoformat(),
                            [day.isoformat() for day in group]))
            group = [current]
    windows.append((group[0].isoformat(), group[-1].isoformat(),
                    [day.isoformat() for day in group]))
    return windows


def frame_to_updates(frame: pd.DataFrame) -> dict[str, dict[str, float]]:
    """DataFrame (ISO date index, canonical columns) -> date -> {column: value}."""
    updates: dict[str, dict[str, float]] = {}
    for date_iso, row in frame.iterrows():
        values = {column: float(value) for column, value in row.items() if not pd.isna(value)}
        if values:
            updates[str(date_iso)] = values
    return updates


@dataclass
class StateOutcome:
    state: str
    status: str = "ok"  # ok | empty | error | skipped
    rows_seen: int = 0
    inserted: int = 0
    updated: int = 0
    unchanged: int = 0
    dates_with_data: list[str] = field(default_factory=list)
    dates_empty: list[str] = field(default_factory=list)
    dates_failed: list[str] = field(default_factory=list)
    dates_skipped: list[str] = field(default_factory=list)
    empty_records_created: int = 0
    latest_source_date: str | None = None
    error: str | None = None

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def _env_flag(name: str, default: str = "1") -> bool:
    return str(os.getenv(name, default)).strip() == "1"


def _env_int(name: str, default: int) -> int:
    try:
        return int(str(os.getenv(name, str(default))).strip())
    except ValueError:
        logger.warning("%s is not an integer; using default %d", name, default)
        return default


def read_lock() -> dict[str, Any] | None:
    try:
        return json.loads(LOCK_PATH.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def acquire_lock(max_age_seconds: int = DEFAULT_LOCK_MAX_AGE_SEC) -> bool:
    """PID + timestamp lock; a stale lock older than max_age is taken over."""
    LOCK_PATH.parent.mkdir(parents=True, exist_ok=True)
    now_utc = dt.datetime.now(dt.timezone.utc)
    held = read_lock()
    if held and held.get("created_utc"):
        try:
            created = dt.datetime.fromisoformat(str(held["created_utc"]))
            age = (now_utc - created).total_seconds()
        except ValueError:
            age = max_age_seconds + 1
        if age <= max_age_seconds:
            logger.info("Previous ingestion run (PID %s) still active; skipping.", held.get("pid"))
            return False
        logger.warning("Stale ingestion lock (%d s old) - taking over.", int(age))
    LOCK_PATH.write_text(json.dumps({"pid": os.getpid(), "created_utc": now_utc.isoformat(timespec="seconds")}),
                         encoding="utf-8")
    return True


def release_lock() -> None:
    held = read_lock()
    if held and held.get("pid") == os.getpid():
        try:
            LOCK_PATH.unlink()
        except OSError:
            pass


def _snapshot_path(state: str) -> Path:
    stamp = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return SNAPSHOT_DIR / f"{SNAPSHOT_PREFIX}{state}_{stamp}.json"


def write_snapshot(state: str, from_iso: str, to_iso: str, rows: list[dict[str, Any]]) -> Path | None:
    if not _env_flag("UPAG_DASH_SNAPSHOTS", "1") or not rows:
        return None
    try:
        SNAPSHOT_DIR.mkdir(parents=True, exist_ok=True)
        path = _snapshot_path(state)
        path.write_text(json.dumps({"state": state, "state_name": dash_client.STATE_CONFIG[state][0],
                                    "window": {"from": from_iso, "to": to_iso}, "fetched_at_utc":
                                    dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
                                    "rows": rows}, ensure_ascii=False), encoding="utf-8")
        prune_snapshots(_env_int("UPAG_DASH_SNAPSHOT_KEEP", 30))
        return path
    except OSError as exc:
        logger.warning("Snapshot write failed (%s); continuing without it.", exc)
        return None


def prune_snapshots(keep: int) -> None:
    try:
        files = sorted(SNAPSHOT_DIR.glob(f"{SNAPSHOT_PREFIX}*.json"), key=lambda p: p.stat().st_mtime, reverse=True)
        for path in files[max(keep, 0):]:
            path.unlink(missing_ok=True)
    except OSError as exc:
        logger.warning("Snapshot pruning failed: %s", exc)


def append_corrections_csv(state: str, corrections: list[dict[str, Any]]) -> int:
    if not corrections:
        return 0
    written = 0
    header_needed = not CORRECTIONS_CSV.exists()
    try:
        with CORRECTIONS_CSV.open("a", newline="", encoding="utf-8") as handle:
            if header_needed:
                handle.write(",".join(CORRECTIONS_COLUMNS) + "\n")
            for entry in corrections:
                handle.write(",".join(str(entry[key]) for key in
                                      ("ingested_utc", "state", "date", "column", "old_value", "new_value", "applied"))
                              + "\n")
                written += 1
    except OSError as exc:
        logger.warning("Corrections log write failed (%s); continuing without it.", exc)
    return written


def pull_state(state: str, from_iso: str, to_iso: str, session, dry_run: bool,
               update_existing: bool, requested_dates: list[str] | None = None
               ) -> tuple[StateOutcome, dict[str, dict[str, float]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Fetch, parse, anchor-check and classify one state/window. Never writes to the DB."""
    outcome = StateOutcome(state=state)
    rows = dash_client.fetch_state(state, from_iso, to_iso, session=session)
    frame, meta = dash_extract.extract_series(rows, state)
    dash_extract.assert_anchors(frame, state)
    requested = set(requested_dates or [])
    updates = frame_to_updates(frame)
    if requested:
        updates = {date_iso: columns for date_iso, columns in updates.items() if date_iso in requested}
    outcome.rows_seen = int(meta["rows_seen"])
    outcome.dates_with_data = ([date for date in meta["dates_with_data"] if date in requested]
                               if requested else list(meta["dates_with_data"]))
    outcome.latest_source_date = outcome.dates_with_data[-1] if outcome.dates_with_data else None
    classification = history_store.classify_dash_updates(updates)
    outcome.unchanged = int(classification["unchanged"])
    missing = set(classification["missing_dates"])
    outcome.inserted = sum(len(v) for d, v in updates.items() if d in missing)
    corrections = list(classification["corrections"])
    applied = not dry_run and update_existing
    outcome.updated = len(corrections) if applied else 0
    if corrections and not applied:
        outcome.unchanged += len(corrections)
    return outcome, updates, corrections, rows


def _is_eod_run(args: argparse.Namespace) -> bool:
    # Only the scheduler's explicit 18:00 flag finalizes empty dates. The API
    # scheduler decides the hour and passes --end-of-day; manual/recovery runs
    # must not create empty records just because they happen to run late.
    return bool(args.end_of_day)


def _merge_outcome(target: StateOutcome, source: StateOutcome) -> None:
    target.rows_seen += source.rows_seen
    target.inserted += source.inserted
    target.updated += source.updated
    target.unchanged += source.unchanged
    target.dates_with_data.extend(source.dates_with_data)
    if source.latest_source_date and (target.latest_source_date is None
                                      or source.latest_source_date > target.latest_source_date):
        target.latest_source_date = source.latest_source_date


def run_once(args: argparse.Namespace) -> dict[str, Any]:
    started = dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")
    started_at = time.monotonic()
    update_existing = _env_flag("UPAG_DASH_UPDATE_EXISTING", "1")
    today = today_ist()
    explicit_window = bool(args.from_date or args.to_date or args.full_history
                           or args.days is not None)
    if explicit_window:
        days_back = args.days if args.days is not None else _env_int("UPAG_DASH_DAYS", 1)
        from_iso, to_iso = plan_window(today, days_back, args.from_date, args.to_date, args.full_history)
        window_mode = "explicit"
    else:
        lookback = _env_int("UPAG_DASH_LOOKBACK_DAYS", DEFAULT_LOOKBACK_DAYS)
        from_iso, to_iso = plan_gap_window(
            today, history_store.latest_real_observation_date(), lookback)
        window_mode = "missing_first"
    if not args.dry_run and not _env_flag("UPAG_DASH_ENABLED", "1"):
        return {"status": "skipped", "reason": "UPAG_DASH_ENABLED is not 1; set the flag in .env to enable runs."}
    if not acquire_lock(_env_int("UPAG_DASH_LOCK_MAX_AGE_SEC", DEFAULT_LOCK_MAX_AGE_SEC)):
        return {"status": "skipped", "reason": "previous run still active (lock held)."}

    target_dates = [day.isoformat() for day in
                    daterange(dt.date.fromisoformat(from_iso), dt.date.fromisoformat(to_iso))]
    yesterday = (today - dt.timedelta(days=1)).isoformat()
    grace_days = max(0, _env_int("UPAG_DASH_EMPTY_GRACE_DAYS", DEFAULT_EMPTY_GRACE_DAYS))
    empty_cutoff = (dt.date.fromisoformat(yesterday) - dt.timedelta(days=grace_days)).isoformat()
    is_eod = _is_eod_run(args)
    force = bool(args.force)
    is_recovery = bool(args.recovery)

    outcomes: list[StateOutcome] = []
    state_updates: dict[str, dict[str, dict[str, float]]] = {}
    all_corrections: list[tuple[str, dict[str, Any]]] = []
    snapshots: list[str] = []
    final_status: dict[tuple[str, str], str] = {}
    error_message: dict[tuple[str, str], str] = {}
    db_last_before = history_store.latest_observation_date()
    attempted_dates: set[str] = set()
    skipped_dates: set[str] = set()
    empty_records_created: set[str] = set()
    session = dash_client.new_session()
    try:
        history_store.ensure_store_ready()
        if not args.dry_run:
            history_store.ensure_graph_datasets_ready()

        for state in args.states:
            outcome = StateOutcome(state=state)
            state_updates[state] = {}
            requested = [date for date in target_dates
                         if history_store.should_fetch_upag_state(date, state, force=force)]
            skipped = [date for date in target_dates if date not in requested]
            outcome.dates_skipped = skipped
            skipped_dates.update(skipped)
            if not requested:
                outcome.status = "skipped"
                outcomes.append(outcome)
                continue

            for window_from, window_to, window_dates in contiguous_windows(requested):
                attempted_dates.update(window_dates)
                try:
                    pulled, updates, corrections, raw_rows = pull_state(
                        state, window_from, window_to, session, args.dry_run, update_existing, window_dates)
                    _merge_outcome(outcome, pulled)
                    state_updates[state].update(updates)
                    for entry in corrections:
                        entry["ingested_utc"] = dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")
                        all_corrections.append((state, entry))
                    if not args.dry_run:
                        path = write_snapshot(state, window_from, window_to, raw_rows)
                        if path is not None:
                            snapshots.append(str(path))
                    for date_iso in window_dates:
                        if date_iso in updates:
                            final_status[(date_iso, state)] = STATUS_FILLED
                        else:
                            same_day_eod = grace_days == 0 and is_eod and date_iso == yesterday
                            finalize_empty = date_iso <= empty_cutoff or same_day_eod
                            status = STATUS_EMPTY if finalize_empty else STATUS_PENDING_EMPTY
                            final_status[(date_iso, state)] = status
                            if status == STATUS_EMPTY:
                                outcome.dates_empty.append(date_iso)
                except Exception as exc:
                    logger.exception("State %s pull failed for %s..%s", state, window_from, window_to)
                    outcome.status = "error"
                    outcome.error = f"{type(exc).__name__}: {exc}"
                    outcome.dates_failed.extend(window_dates)
                    for date_iso in window_dates:
                        final_status[(date_iso, state)] = STATUS_FAILED
                        error_message[(date_iso, state)] = str(exc)[:1000]
                    if not args.dry_run:
                        history_store.record_sync(f"{SOURCE_DEFAULT}:{state}", "error", message=str(exc))

            if (outcome.status == "ok" and outcome.dates_empty
                    and not outcome.dates_with_data and not outcome.dates_failed):
                outcome.status = "empty"
            outcomes.append(outcome)

        ingestion = {"inserted": 0, "updated": 0, "unchanged": 0, "gap_filled": 0,
                     "empty_records_created": 0,
                     "daily_csv_rows_appended": 0, "daily_csv_values_updated": 0}
        upsert_result = None
        graph_result = None
        if not args.dry_run:
            combined: dict[str, dict[str, float]] = {}
            for updates in state_updates.values():
                for date_iso, columns in updates.items():
                    combined.setdefault(date_iso, {}).update(columns)
            if combined:
                upsert_result = history_store.upsert_dash_observations(
                    combined, source=SOURCE_DEFAULT, update_existing=update_existing)
                ingestion["inserted"] += upsert_result.inserted
                ingestion["updated"] += upsert_result.updated
                ingestion["unchanged"] += upsert_result.unchanged
                graph_result = history_store.upsert_dash_graph_observations(
                    combined, update_existing=update_existing)
                csv_result = history_store.sync_daily_price_csv_from_graph(set(combined))
                ingestion["daily_csv_rows_appended"] = csv_result["rows_appended"]
                ingestion["daily_csv_values_updated"] = csv_result["values_updated"]
                missing_months = graph_result["monthly_arrival_months_missing"]
                if missing_months:
                    logger.warning("AP monthly arrival totals not updated; monthly source rows missing: %s",
                                   ", ".join(missing_months))

            # Persist the per-date/per-state outcome only after the real writes succeed.
            filled_by_date: dict[str, list[str]] = {}
            for (date_iso, state), status in final_status.items():
                filled_at = dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds") \
                    if status == STATUS_FILLED else ""
                history_store.record_upag_state(
                    date_iso, state, status,
                    attempts_delta=1,
                    source=SOURCE_DEFAULT if status == STATUS_FILLED else "",
                    filled_at=filled_at,
                    last_error=error_message.get((date_iso, state), ""),
                )
                if status == STATUS_FILLED:
                    filled_by_date.setdefault(date_iso, []).append(state)
            for date_iso, states in filled_by_date.items():
                history_store.clear_empty_date_record(date_iso, states)

            statuses_by_date: dict[str, dict[str, str]] = {}
            for (date_iso, state), status in final_status.items():
                statuses_by_date.setdefault(date_iso, {})[state] = status
            for date_iso, states in statuses_by_date.items():
                if any(status == STATUS_EMPTY for status in states.values()):
                    history_store.upsert_empty_date_record(date_iso, states)
                    empty_records_created.add(date_iso)

            ingestion["empty_records_created"] = len(empty_records_created)
            corrections_written = 0
            for state, entry in all_corrections:
                line = {"ingested_utc": entry["ingested_utc"], "state": state, "date": entry["date"],
                        "column": entry["column"], "old_value": entry["old_value"],
                        "new_value": entry["new_value"], "applied": entry.get("applied", False)}
                corrections_written += append_corrections_csv(state, [line])
            ingestion["corrections_logged"] = corrections_written

            ok_states = [o for o in outcomes if o.status in {"ok", "empty", "skipped"}]
            history_store.record_sync(
                SOURCE_DEFAULT, "success" if ok_states else "error",
                rows_seen=sum(o.rows_seen for o in outcomes),
                inserted=ingestion["inserted"], updated=ingestion["updated"],
                unchanged=ingestion["unchanged"],
                latest_observation=history_store.latest_observation_date(),
                message=(f"{len(ok_states)}/{len(args.states)} states ok; "
                         f"empty_records={ingestion['empty_records_created']}; "
                         f"window={from_iso}..{to_iso}"),
            )
        else:
            for _state, entry in all_corrections:
                entry["applied"] = False

        error_states = [o for o in outcomes if o.status == "error"]
        summary: dict[str, Any] = {
            "status": "ok" if not error_states else ("error" if len(error_states) == len(outcomes) else "partial"),
            "dry_run": bool(args.dry_run),
            "recovery": is_recovery,
            "end_of_day": is_eod,
            "started_utc": started,
            "window_mode": window_mode,
            "window": {"from": from_iso, "to": to_iso},
            "db_last_observation_before_run": db_last_before,
            "latest_observation_date": history_store.latest_observation_date(),
            "states": [o.as_dict() for o in outcomes],
            "gap_filled_dates": [],
            "empty_date_records": sorted(empty_records_created),
            "attempted_dates": sorted(attempted_dates),
            "skipped_dates": sorted(skipped_dates),
            "ingestion": ingestion,
            "corrections_discovered": len(all_corrections),
            "snapshots": snapshots,
            "elapsed_seconds": round(time.monotonic() - started_at, 1),
        }
        return summary
    finally:
        release_lock()
        session.close()


def run_recovery(args: argparse.Namespace) -> dict[str, Any]:
    """Catch up the full missing range between the last real date and yesterday."""
    to_iso = plan_window(today_ist(), args.days or _env_int("UPAG_DASH_DAYS", 1),
                         args.from_date, args.to_date, args.full_history)[1]
    missing = history_store.missing_real_date_range(to_iso)
    if not missing:
        return {"status": "skipped", "reason": "No missing real dates to recover.", "recovery": True}
    recovery_args = argparse.Namespace(**vars(args))
    recovery_args.from_date = missing[0]
    recovery_args.to_date = to_iso
    recovery_args.recovery = True
    recovery_args.full_history = False
    recovery_args.days = None
    logger.info("Startup recovery ingesting missing range %s..%s (%d date(s))",
                missing[0], to_iso, len(missing))
    return run_once(recovery_args)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--once", action="store_true", help="Perform one run and exit (default behaviour).")
    parser.add_argument("--dry-run", action="store_true", help="Fetch + compare only; no DB writes or audit rows.")
    parser.add_argument("--states", default="AP,MH,KA,MP", help="Comma-separated state codes (default: all four).")
    parser.add_argument("--days", type=int, default=None, help="Catch-up: window = today-N .. yesterday (N>=1).")
    parser.add_argument("--from", dest="from_date", default=None, help="Explicit window start (ISO, with --to).")
    parser.add_argument("--to", dest="to_date", default=None, help="Explicit window end (ISO, with --from).")
    parser.add_argument("--full-history", action="store_true", dest="full_history",
                        help="Reconcile 2022-01-01..yesterday against the DB (expected mostly unchanged).")
    parser.add_argument("--force", action="store_true",
                        help="Re-fetch dates already marked filled (manual correction).")
    parser.add_argument("--recovery", action="store_true",
                        help="Catch up the full missing range on startup.")
    parser.add_argument("--end-of-day", action="store_true", dest="end_of_day",
                        help="Finalize confirmed-empty dates as empty date records.")
    parser.add_argument("--json", action="store_true", help="Print the run summary as JSON (default behaviour).")
    args = parser.parse_args(argv)
    requested = [s.strip().upper() for s in args.states.split(",") if s.strip()]
    unknown = sorted(set(requested) - set(dash_client.STATE_CONFIG))
    if unknown:
        parser.error(f"Unknown state codes: {unknown}. Allowed: {sorted(dash_client.STATE_CONFIG)}")
    args.states = list(dict.fromkeys(requested))
    if args.days is not None and args.days < 1:
        parser.error("--days must be >= 1.")
    return args


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    summary = run_recovery(args) if args.recovery else run_once(args)
    print(json.dumps(summary, indent=2, ensure_ascii=False, default=str))
    has_error = any(state.get("status") == "error" for state in summary.get("states", []))
    if summary.get("status") == "skipped" or summary.get("reason"):
        return 0
    return 1 if has_error else 0


if __name__ == "__main__":
    raise SystemExit(main())
