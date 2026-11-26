"""Manage JWT login accounts in the MongoDB `users` collection.

Usage (from the project root, .venv activated):

  .venv\\Scripts\\python.exe scripts\\create_user.py add alice             # prompts for a password
  .venv\\Scripts\\python.exe scripts\\create_user.py add svc-cron --service # non-interactive service account
  .venv\\Scripts\\python.exe scripts\\create_user.py set-password alice
  .venv\\Scripts\\python.exe scripts\\create_user.py list
  .venv\\Scripts\\python.exe scripts\\create_user.py disable alice          # instantly revokes all tokens
  .venv\\Scripts\\python.exe scripts\\create_user.py enable alice
  .venv\\Scripts\\python.exe scripts\\create_user.py remove alice

The first `add` creates the unique username index. Disabling an account takes
effect on the very next API request (the /api/* middleware checks account
status per request). Service accounts are ordinary logins for cron/scripts —
they log in per run via scripts/api_login.py.
"""
from __future__ import annotations

import argparse
import getpass
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

PROJECT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT / "src" / "data_layer"))
sys.path.insert(0, str(PROJECT / "src" / "api"))

from dotenv import load_dotenv  # noqa: E402

load_dotenv(PROJECT / "config" / ".env")

import auth  # noqa: E402


def _prompt_password(confirm: bool = True) -> str:
    password = getpass.getpass("Password: ")
    if len(password) < 8:
        print("ERROR: password must be at least 8 characters.", file=sys.stderr)
        raise SystemExit(1)
    if confirm:
        repeat = getpass.getpass("Password (again): ")
        if password != repeat:
            print("ERROR: passwords do not match.", file=sys.stderr)
            raise SystemExit(1)
    return password


def cmd_add(username: str, service: bool, password: str | None) -> int:
    if password is None:
        password = _prompt_password()
    db = auth.get_db()
    auth.ensure_user_indexes(db)
    account = {
        "username": username,
        "password_hash": auth.hash_password(password),
        "role": "user",
        "account_type": "service" if service else "human",
        "disabled": False,
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
    try:
        db["users"].insert_one(account)
    except Exception as exc:
        if "duplicate" in str(exc).lower() or "E11000" in str(exc):
            print(f"ERROR: user '{username}' already exists "
                  f"(use set-password to change its password).", file=sys.stderr)
            return 1
        raise
    print(json.dumps({
        "status": "created", "username": username,
        "account_type": account["account_type"],
        "store": f"{db.name}.users",
        "note": "log in via POST /api/auth/login" if not service
                else "log in per run via scripts/api_login.py",
    }, indent=2))
    return 0


def cmd_set_password(username: str) -> int:
    password = _prompt_password()
    result = auth.users_collection().update_one(
        {"username": username},
        {"$set": {"password_hash": auth.hash_password(password),
                  "updated_at": datetime.now(timezone.utc).isoformat()}},
    )
    if not result.matched_count:
        print(f"ERROR: user '{username}' not found.", file=sys.stderr)
        return 1
    print(f"Password updated for '{username}'. Existing tokens stay valid until "
          f"expiry; use 'disable' + 'enable' to revoke them immediately.")
    return 0


def cmd_list() -> int:
    accounts = []
    for doc in auth.users_collection().find({}, {"_id": 0, "password_hash": 0}):
        accounts.append(doc)
    print(json.dumps({"users": accounts}, indent=2, default=str))
    return 0


def _set_disabled(username: str, disabled: bool) -> int:
    result = auth.users_collection().update_one(
        {"username": username}, {"$set": {"disabled": disabled}})
    if not result.matched_count:
        print(f"ERROR: user '{username}' not found.", file=sys.stderr)
        return 1
    print(f"{username}: {'disabled (all tokens revoked)' if disabled else 'enabled'}.")
    return 0


def cmd_remove(username: str) -> int:
    result = auth.users_collection().delete_one({"username": username})
    if not result.deleted_count:
        print(f"ERROR: user '{username}' not found.", file=sys.stderr)
        return 1
    print(f"{username}: removed (any live tokens are rejected immediately).")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    add = sub.add_parser("add", help="create a user (prompts for a password)")
    add.add_argument("username")
    add.add_argument("--service", action="store_true",
                     help="mark as a machine/service account (cron, scripts)")
    add.add_argument("--password",
                     help="supply the password non-interactively (automation only)")
    password = sub.add_parser("set-password", help="replace a user's password")
    password.add_argument("username")
    sub.add_parser("list", help="list accounts (no secrets)")
    disable = sub.add_parser("disable", help="disable an account (revoke tokens)")
    disable.add_argument("username")
    enable = sub.add_parser("enable", help="re-enable an account")
    enable.add_argument("username")
    remove = sub.add_parser("remove", help="delete an account")
    remove.add_argument("username")
    args = parser.parse_args()

    if args.command == "add":
        return cmd_add(args.username, args.service, args.password)
    if args.command == "set-password":
        return cmd_set_password(args.username)
    if args.command == "list":
        return cmd_list()
    if args.command == "disable":
        return _set_disabled(args.username, True)
    if args.command == "enable":
        return _set_disabled(args.username, False)
    if args.command == "remove":
        return cmd_remove(args.username)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
