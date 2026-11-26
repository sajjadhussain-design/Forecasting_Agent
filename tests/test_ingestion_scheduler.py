"""Offline tests for the in-process UPAg Dash ingestion schedule (APScheduler).

Covers the schedule times/timezone, the disabled mode (UPAG_DASH_ENABLED),
serverless suppression, the FastAPI startup/shutdown wiring, single-instance
behavior, and that the scheduled job invokes the EXISTING pull_upag_dash job
with CLI-equivalent arguments.

Ingestion is fully mocked: no UPAg API call is made and nothing is written to
MongoDB (or any store) by these tests.
"""
from __future__ import annotations

import argparse
import asyncio
import datetime as dt
import logging
import re
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import main  # noqa: E402
import pull_upag_dash  # noqa: E402

IST = dt.timezone(dt.timedelta(hours=5, minutes=30))


class FakeScheduler:
    """Records the scheduler calls instead of running real timer threads."""

    instances: list["FakeScheduler"] = []

    def __init__(self, *args, **kwargs):
        self.init_args = args
        self.init_kwargs = kwargs
        self.jobs: list[dict] = []
        self.started = False
        self.shutdown_calls: list[bool] = []
        FakeScheduler.instances.append(self)

    @property
    def running(self) -> bool:
        return self.started

    def add_job(self, func, trigger=None, **kwargs):
        self.jobs.append({"func": func, "trigger": trigger, **kwargs})

    def start(self):
        self.started = True

    def shutdown(self, wait=True):
        self.started = False
        self.shutdown_calls.append(wait)


@pytest.fixture(autouse=True)
def isolated(monkeypatch):
    """Fresh scheduler state + controlled environment for every test."""
    FakeScheduler.instances = []
    monkeypatch.setattr(main, "BackgroundScheduler", FakeScheduler)
    monkeypatch.setattr(main, "_INGESTION_SCHEDULER", None)
    monkeypatch.delenv("VERCEL", raising=False)
    monkeypatch.delenv("VERCEL_ENV", raising=False)
    # Startup recovery talks to MongoDB/UPAG; these tests are about scheduling.
    monkeypatch.setattr(pull_upag_dash, "run_recovery", lambda args: {"status": "skipped"})
    yield
    main._stop_ingestion_scheduler()  # never leak a fake "running" scheduler


@pytest.fixture
def fake_run_once(monkeypatch) -> list:
    """Stub pull_upag_dash.run_once; record every invocation."""
    calls: list = []

    def fake(args):
        calls.append(args)
        return {"status": "ok", "states": []}

    monkeypatch.setattr(pull_upag_dash, "run_once", fake)
    return calls


# ---------------------------------------------------------------------------
# Schedule definition: 00:00 / 06:00 / 12:00 / 18:00 Asia/Kolkata
# ---------------------------------------------------------------------------

def test_trigger_hour_and_minute_values():
    fields = {f.name: str(f) for f in main._build_ingestion_trigger().fields}
    hour_digits = sorted(int(x) for x in re.findall(r"\d+", fields["hour"]))
    minute_digits = sorted(int(x) for x in re.findall(r"\d+", fields["minute"]))
    assert hour_digits == [0, 6, 12, 18]
    assert minute_digits == [0]


def test_trigger_timezone_is_asia_kolkata():
    assert "Asia/Kolkata" in str(main._build_ingestion_trigger().timezone)


@pytest.mark.parametrize("now,expected", [
    # After 06:00 the next boundary is 12:00 the same day.
    (dt.datetime(2026, 1, 1, 7, 5, tzinfo=IST), dt.datetime(2026, 1, 1, 12, 0, tzinfo=IST)),
    # After 18:00 the next boundary is midnight, next day.
    (dt.datetime(2026, 1, 1, 18, 1, tzinfo=IST), dt.datetime(2026, 1, 2, 0, 0, tzinfo=IST)),
    # Late evening rolls into the next day's midnight boundary.
    (dt.datetime(2026, 1, 1, 23, 30, tzinfo=IST), dt.datetime(2026, 1, 2, 0, 0, tzinfo=IST)),
    # Just before midnight the next boundary is still midnight (00:00).
    (dt.datetime(2026, 1, 1, 5, 59, 59, tzinfo=IST), dt.datetime(2026, 1, 1, 6, 0, tzinfo=IST)),
])
def test_next_fire_times_land_on_boundaries(now, expected):
    trigger = main._build_ingestion_trigger()
    nxt = trigger.get_next_fire_time(None, now)
    assert nxt is not None
    assert nxt.astimezone(IST) == expected


# ---------------------------------------------------------------------------
# Enabled / disabled / serverless
# ---------------------------------------------------------------------------

def test_enabled_by_default_starts(monkeypatch):
    monkeypatch.setenv("UPAG_DASH_ENABLED", "1")
    assert main._start_ingestion_scheduler() is not None
    (sched,) = FakeScheduler.instances
    assert sched.started


@pytest.mark.parametrize("value", ["0", "", "true", "yes"])
def test_disabled_when_flag_is_not_1(monkeypatch, value):
    monkeypatch.setenv("UPAG_DASH_ENABLED", value)
    assert main._start_ingestion_scheduler() is None
    assert FakeScheduler.instances == []


def test_never_schedules_on_vercel(monkeypatch):
    monkeypatch.setenv("UPAG_DASH_ENABLED", "1")
    monkeypatch.setenv("VERCEL", "1")
    assert main._start_ingestion_scheduler() is None
    assert FakeScheduler.instances == []


def test_never_schedules_on_vercel_env(monkeypatch):
    monkeypatch.setenv("UPAG_DASH_ENABLED", "1")
    monkeypatch.setenv("VERCEL_ENV", "production")
    assert main._start_ingestion_scheduler() is None
    assert FakeScheduler.instances == []


# ---------------------------------------------------------------------------
# Job configuration + single instance
# ---------------------------------------------------------------------------

def test_job_configured_with_single_instance_and_coalesce(monkeypatch):
    monkeypatch.setenv("UPAG_DASH_ENABLED", "1")
    main._start_ingestion_scheduler()
    (sched,) = FakeScheduler.instances
    assert sched.init_kwargs.get("timezone") == main.INGESTION_TIMEZONE
    (job,) = sched.jobs
    assert job["id"] == main.INGESTION_JOB_ID
    assert job["func"] is main._run_scheduled_ingestion
    assert job["max_instances"] == 1
    assert job["coalesce"] is True
    assert job["misfire_grace_time"] == 3600
    assert job["replace_existing"] is True


def test_start_is_idempotent_single_instance(monkeypatch):
    monkeypatch.setenv("UPAG_DASH_ENABLED", "1")
    first = main._start_ingestion_scheduler()
    second = main._start_ingestion_scheduler()
    assert len(FakeScheduler.instances) == 1
    assert first is second
    (sched,) = FakeScheduler.instances
    assert sched.started
    assert len(sched.jobs) == 1  # never two schedules in one process


# ---------------------------------------------------------------------------
# FastAPI lifecycle wiring
# ---------------------------------------------------------------------------

def test_startup_and_shutdown_handlers_registered():
    startup_names = [getattr(h, "__name__", "") for h in main.app.router.on_startup]
    shutdown_names = [getattr(h, "__name__", "") for h in main.app.router.on_shutdown]
    assert "_start_ingestion_schedule_on_startup" in startup_names
    assert "_stop_ingestion_schedule_on_shutdown" in shutdown_names


def test_startup_handler_starts_and_shutdown_handler_stops(monkeypatch):
    monkeypatch.setenv("UPAG_DASH_ENABLED", "1")
    asyncio.run(main._start_ingestion_schedule_on_startup())
    (sched,) = FakeScheduler.instances
    assert sched.started
    asyncio.run(main._stop_ingestion_schedule_on_shutdown())
    assert sched.shutdown_calls == [False]
    # After shutdown a fresh start creates a new instance (no stale state).
    third = main._start_ingestion_scheduler()
    assert third is not None
    assert len(FakeScheduler.instances) == 2


def test_startup_handler_runs_recovery_before_scheduler(monkeypatch):
    monkeypatch.setenv("UPAG_DASH_ENABLED", "1")
    order: list[str] = []
    monkeypatch.setattr(main, "_run_ingestion_recovery_on_startup", lambda: order.append("recovery"))
    monkeypatch.setattr(main, "_start_ingestion_scheduler", lambda: order.append("scheduler"))
    asyncio.run(main._start_ingestion_schedule_on_startup())
    assert order == ["recovery", "scheduler"]


def test_startup_recovery_invokes_missing_range_run(monkeypatch):
    monkeypatch.setenv("UPAG_DASH_ENABLED", "1")
    captured: list = []
    monkeypatch.setattr(pull_upag_dash, "parse_args", lambda argv: ("args", argv))
    monkeypatch.setattr(pull_upag_dash, "run_recovery",
                        lambda args: captured.append(args) or {"status": "ok"})
    main._run_ingestion_recovery_on_startup()
    assert captured == [("args", ["--once", "--recovery"])]


def test_startup_recovery_is_skipped_when_ingestion_disabled(monkeypatch):
    monkeypatch.setenv("UPAG_DASH_ENABLED", "0")

    def boom(_args):
        raise AssertionError("recovery must not run when ingestion is disabled")

    monkeypatch.setattr(pull_upag_dash, "run_recovery", boom)
    main._run_ingestion_recovery_on_startup()


def test_stop_without_start_is_a_no_op():
    main._stop_ingestion_scheduler()  # must not raise
    assert FakeScheduler.instances == []


# ---------------------------------------------------------------------------
# The scheduled job invokes the EXISTING ingestion job (mocked)
# ---------------------------------------------------------------------------

def test_scheduled_job_invokes_run_once_with_cli_equivalent_args(fake_run_once, caplog):
    with caplog.at_level(logging.INFO):
        summary = main._run_scheduled_ingestion()

    assert summary == {"status": "ok", "states": []}
    (args,) = fake_run_once
    assert isinstance(args, argparse.Namespace)
    assert args.dry_run is False            # real run, exactly like the old cron wrapper
    assert args.states == ["AP", "MH", "KA", "MP"]
    assert args.days is None
    assert args.from_date is None
    assert args.to_date is None
    assert args.full_history is False
    assert any("Scheduled UPAg Dash ingestion finished" in r.getMessage() for r in caplog.records)


def test_scheduled_job_marks_18_00_run_as_end_of_day(fake_run_once, monkeypatch):
    class FixedDatetime:
        @classmethod
        def now(cls, tz=None):
            return dt.datetime(2026, 1, 1, 18, 0, tzinfo=tz)

    monkeypatch.setattr(main, "datetime", FixedDatetime)
    main._run_scheduled_ingestion()
    (args,) = fake_run_once
    assert args.end_of_day is True


def test_scheduled_job_survives_failure(monkeypatch, caplog):
    def boom(args):
        raise RuntimeError("network down")

    monkeypatch.setattr(pull_upag_dash, "run_once", boom)
    with caplog.at_level(logging.ERROR):
        summary = main._run_scheduled_ingestion()

    assert summary == {"status": "error"}
    assert any(r.levelname == "ERROR" for r in caplog.records)
