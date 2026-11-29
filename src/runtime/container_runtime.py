"""Paper-only Docker entry point and local, broker-free monitoring health check."""

from __future__ import annotations

import argparse
import json
import os
import sqlite3
import tempfile
from contextlib import closing
from datetime import UTC, datetime
from pathlib import Path

CONTAINER_CONFIG = Path("/app/results/gauss/paper-deployment.toml")
CONTAINER_DATABASE = Path("/app/results/gauss/paper-codex.sqlite3")
CONTAINER_CODEX_HOME = Path("/home/trader/.codex")
OWNER_RECEIPT = Path("/tmp/gauss-container-runtime.json")
HEARTBEAT_MAX_AGE_SECONDS = 120


def validate_deployment(config):
    """Keep this deployment on its existing paper account and shared ledger."""
    if (
        not config.enabled
        or config.environment != "paper"
        or str(config.execution_mode) != "paper"
        or config.live_trading_enabled
    ):
        raise ValueError("CONTAINER_REQUIRES_ENABLED_PAPER_EXECUTION")
    if not config.account_id or not config.account_id.strip():
        raise ValueError("CONTAINER_REQUIRES_PINNED_ACCOUNT")
    if Path(config.database_path).resolve() != CONTAINER_DATABASE.resolve():
        raise ValueError("CONTAINER_REQUIRES_SHARED_PAPER_LEDGER")
    if not CONTAINER_DATABASE.is_file():
        raise ValueError("CONTAINER_PAPER_LEDGER_MISSING")
    if config.research_backend == "codex_cli":
        codex_home = os.environ.get("CODEX_HOME", "")
        if (
            not codex_home
            or Path(codex_home).resolve() != CONTAINER_CODEX_HOME.resolve()
            or not (CONTAINER_CODEX_HOME / "auth.json").is_file()
        ):
            raise ValueError("CONTAINER_CODEX_LOGIN_REQUIRED")
    return config


def _write_receipt(value):
    # Atomic replacement avoids a health check observing a partial JSON document.
    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=OWNER_RECEIPT.parent, delete=False
    ) as stream:
        temporary = Path(stream.name)
        try:
            json.dump(value, stream)
            stream.flush()
            os.fsync(stream.fileno())
            os.replace(temporary, OWNER_RECEIPT)
        finally:
            temporary.unlink(missing_ok=True)


def run(*, config=None, service_factory=None, runner=None):
    if config is None:
        from src.settings import get_gauss_config

        config = get_gauss_config(os.environ.get("GAUSS_CONFIG") or CONTAINER_CONFIG)
    validate_deployment(config)
    if service_factory is None:
        from .service import build_service

        service_factory = build_service
    if runner is None:
        from .runner import run_service

        runner = run_service
    service = service_factory(config)
    receipt = {
        "pid": os.getpid(),
        "owner": service.owner,
        "scope": service.scope,
        "database_path": str(CONTAINER_DATABASE.resolve()),
        "started_at": datetime.now(UTC).isoformat(),
    }
    _write_receipt(receipt)
    try:
        # Docker Stop means end supervision. Existing paper positions are reported
        # and retained; normal reconciliation/cancellation rules still apply.
        return runner(service, acknowledge_unmanaged_exposure=True, output="json")
    finally:
        OWNER_RECEIPT.unlink(missing_ok=True)


def _timestamp(value):
    parsed = datetime.fromisoformat(value)
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise ValueError("timestamp must identify a timezone")
    return parsed.astimezone(UTC)


def health(*, now=None):
    """Read local process/lease/heartbeat evidence without loading any adapter."""
    now = now or datetime.now(UTC)
    try:
        if OWNER_RECEIPT.is_symlink():
            return {"healthy": False, "reason": "OWNER_RECEIPT_INVALID"}
        receipt = json.loads(OWNER_RECEIPT.read_text(encoding="utf-8"))
        if (
            type(receipt["pid"]) is not int
            or receipt["pid"] <= 0
            or not receipt["owner"]
            or not receipt["scope"].startswith("paper:")
            or Path(receipt["database_path"]).resolve() != CONTAINER_DATABASE.resolve()
        ):
            return {"healthy": False, "reason": "OWNER_RECEIPT_INVALID"}
        os.kill(receipt["pid"], 0)
        database_uri = CONTAINER_DATABASE.resolve().as_uri() + "?mode=ro"
        with closing(sqlite3.connect(database_uri, uri=True, timeout=2)) as database:
            database.execute("PRAGMA query_only=ON")
            lease = database.execute(
                "SELECT owner, expires_at FROM leases WHERE scope=?", (receipt["scope"],)
            ).fetchone()
            row = database.execute(
                "SELECT body FROM projections WHERE kind='runtime' AND id=? AND scope=?",
                (receipt["scope"], receipt["scope"]),
            ).fetchone()
        if not lease or lease[0] != receipt["owner"] or _timestamp(lease[1]) <= now:
            return {"healthy": False, "reason": "CONTAINER_DOES_NOT_OWN_ACCOUNT"}
        if not row:
            return {"healthy": False, "reason": "HEARTBEAT_MISSING"}
        runtime = json.loads(row[0])
        updated = _timestamp(runtime["updated_at"])
        age = (now - updated).total_seconds()
        if (
            updated < _timestamp(receipt["started_at"])
            or not -5 <= age <= HEARTBEAT_MAX_AGE_SECONDS
        ):
            return {"healthy": False, "reason": "HEARTBEAT_STALE"}
        if runtime.get("scope") != receipt["scope"] or runtime.get("supervision") != "RUNNING":
            return {"healthy": False, "reason": "SUPERVISION_NOT_RUNNING"}
        return {"healthy": True, "reason": "MONITORING", "heartbeat_age_seconds": round(age, 1)}
    except (OSError, ValueError, TypeError, KeyError, AttributeError, sqlite3.Error):
        return {"healthy": False, "reason": "MONITORING_UNAVAILABLE"}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("run", "health"))
    args = parser.parse_args(argv)
    if args.action == "health":
        result = health()
        print(json.dumps(result))
        return 0 if result["healthy"] else 1
    return run()


if __name__ == "__main__":
    raise SystemExit(main())
