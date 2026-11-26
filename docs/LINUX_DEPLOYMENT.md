# Linux deployment — API + in-process 6-hourly UPAg Dash ingestion

The ingestion schedule no longer uses cron on Linux (nor Windows Task Scheduler
on Windows): it runs **inside the API process** as an APScheduler job
(`src/api/main.py`) that fires the existing `pull_upag_dash.run_once()` at
00:00 / 06:00 / 12:00 / 18:00 **Asia/Kolkata** while the server runs. The job
itself (`src/data_layer/pull_upag_dash.py`) is unchanged, as are its MongoDB
writes, snapshots, corrections audit, and lock file.

- Requires `UPAG_DASH_ENABLED=1` in this server's `config/.env`. With any other
  value the API starts but the automated schedule does not (the startup log
  states which happened); manual CLI runs are unaffected.
- The schedule never starts on Vercel/serverless deployments (`VERCEL` env).
- Run exactly **one** API process/replica with the schedule enabled — every
  extra process duplicates the runs (the lock file only serializes overlaps,
  it does not deduplicate).

## 1. One-time migration: remove the legacy cron entry

Servers that previously used the removed `scripts/install_cron_6h.sh` still
have a marker-delimited block in the crontab. Remove it **before** relying on
the in-process schedule, or both schedulers fire at the same boundaries and
double the source load and audit rows:

```bash
crontab -l   # confirm the block is there
crontab -e   # delete the lines between
             # "# ONION-UPAG-DASH-6H BEGIN" and "# ONION-UPAG-DASH-6H END"
```

One-liner alternative (keeps every other crontab line):

```bash
crontab -l | sed '/# ONION-UPAG-DASH-6H BEGIN/,/# ONION-UPAG-DASH-6H END/d' | crontab -
```

Nothing is deleted automatically — do this manually, once per server. Windows
machines with the legacy task: `schtasks /delete /tn "OnionUPAgDash6h" /f`.

## 2. Install the project and dependencies

```bash
cd /opt                                        # example location; any folder works
git clone <repo-url> onion-forecasting-agent   # or copy the project folder
cd onion-forecasting-agent

python3.11 -m venv .venv
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install --no-cache-dir -r requirements.txt
```

Optional on a CPU-only server: pre-install the CPU build of torch first (it is
the largest wheel) to save time and disk; the rest of `requirements.txt` then
installs around it:

```bash
.venv/bin/python -m pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu
.venv/bin/python -m pip install --no-cache-dir -r requirements.txt
```

No cron service or extra system packages are needed anymore — `requirements.txt`
includes APScheduler, and the schedule lives in the API process.

## 3. Configure this server's config/.env

`config/.env` is **per machine** — create it on the Linux server; do not copy
the Windows one blindly:

```bash
cp config/.env.example config/.env
chmod 600 config/.env     # the file holds credentials
```

Fill in (see the comments in `config/.env.example`):

| Key | Notes for the Linux server |
|---|---|
| `MONGO_URI` | A test database first; the **same production DB** only at cutover time |
| `JWT_SECRET_KEY`, `INGESTION_API_KEY` | Server-specific secrets |
| `UPAG_USERNAME` / `UPAG_PASSWORD` / `UPAG_CLIENT_ID` / `UPAG_CLIENT_SECRET` | UPAg Open API credentials |
| `UPAG_DASH_ENABLED` | `1` enables the in-process 6-hourly schedule; any other value disables automation (manual CLI runs still work) |
| `UPAG_DASH_DAYS`, `UPAG_DASH_SNAPSHOT*`, `UPAG_DASH_UPDATE_EXISTING`, `UPAG_DASH_LOCK_MAX_AGE_SEC` | Same meaning as before |

## 4. Test manually BEFORE relying on the schedule

```bash
# 1. Dry run from the console (fetch + compare, zero DB writes):
.venv/bin/python src/data_layer/pull_upag_dash.py --dry-run --json

# 2. One real run (writes to whichever DB MONGO_URI points at; idempotent, audited):
.venv/bin/python src/data_layer/pull_upag_dash.py --once --json

# 3. Verify the audit row in MongoDB:
.venv/bin/python -c 'import sys; sys.path.insert(0,"src/data_layer"); import history_store; [print(dict(d)) for d in history_store.get_db().ingestion_log.find({}, {"_id":0,"checked_at":1,"source":1,"status":1,"inserted":1,"unchanged":1}, sort=[("id",-1)], limit=3)]'
```

## 5. Run the API (the schedule comes with it)

```bash
# Option A: the launcher (includes a port-in-use guard)
.venv/bin/python src/api/backend.py --host 0.0.0.0 --port 8000

# Option B: uvicorn directly
.venv/bin/python -m uvicorn main:app --app-dir src/api --host 0.0.0.0 --port 8000
```

The startup log reports the schedule state:

- `UPAg Dash ingestion schedule started in-process: hour=0,6,12,18 minute=0 … (Asia/Kolkata)` — good.
- `UPAg Dash ingestion schedule disabled (UPAG_DASH_ENABLED is not 1).` — automation off.

Keep the API process alive (a systemd unit, `screen`/`tmux`, or the Docker
image): the schedule exists only while that process runs. Missed boundaries
while the process was down are skipped (runs coalesce only while it is alive);
use a manual catch-up (`--days N`) if the server was off for a while.

Graph endpoints degrade with a clear error if the Chronos-2 model is not
installed; everything else works.

## 6. Status, logs and verification

| Purpose | Command |
|---|---|
| Schedule state | API startup log; `GET /api/ingestion/status` (JWT) |
| Audit entries (one row per run) | last `ingestion_log` rows in MongoDB (snippet below) |
| Run now / look without touching anything | `.venv/bin/python src/data_layer/pull_upag_dash.py --once --json` / `--dry-run --json` |
| Raw snapshots (newest 30 kept) | `ls -lt data/snapshots | head` |
| Corrections audit | `tail data/corrections_log.csv` |
| Overlap guard state | `cat data/pull_upag_dash.lock` |

```bash
# Latest 3 dataset rows + their source label
.venv/bin/python -c 'import sys; sys.path.insert(0,"src/data_layer"); import history_store; [print(dict(d)) for d in history_store.get_db().observations.find({}, {"_id":0,"timestamp":1,"AP_retail_rs_per_metric_quintal":1,"source":1}, sort=[("timestamp",-1)], limit=3)]'
```

Log rotation: `pull_upag_dash.py` appends its own audit to MongoDB and writes
snapshots under `data/snapshots/`; snapshots are auto-capped by
`UPAG_DASH_SNAPSHOT_KEEP`.

## 7. Troubleshooting

| Symptom | Cause / fix |
|---|---|
| Startup log says the schedule is disabled | `UPAG_DASH_ENABLED` is not `1` in this server's `config/.env`; set it and restart the API |
| Runs at unexpected times | The schedule is pinned to **Asia/Kolkata** — compare against IST, not the server's local time |
| No runs after a server outage | Expected: the schedule lives inside the API process; missed boundaries are skipped. Catch up with `--days N` |
| Duplicate runs at boundaries | More than one API process/replica, or a legacy cron entry/Windows task still enabled — keep exactly one scheduler (section 1) |
| `skipped: previous run still active (lock held)` | Another run holds `data/pull_upag_dash.lock`; safe to delete the file if a run crashed (stale locks are taken over after `UPAG_DASH_LOCK_MAX_AGE_SEC`, default 7200 s) |
| `UPAG_DASH_ENABLED is not 1` in run output | This server's `config/.env` disables the job; set `UPAG_DASH_ENABLED=1` |
| State pull failures | UPAg credentials/network; re-run `--dry-run --json` and read the per-state error in the output |
