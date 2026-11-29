"""Offline deployment guards and health checks for the paper container."""

import builtins
import json
import os
import sqlite3
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

import pytest

from src.runtime import container_runtime
from src.runtime.models import RuntimeConfig


@pytest.fixture
def deployment(tmp_path, monkeypatch):
    database = tmp_path / "paper-codex.sqlite3"
    receipt = tmp_path / "container-owner.json"
    codex_home = tmp_path / "codex"
    codex_home.mkdir()
    # Authentication contents are opaque to the container wrapper.
    (codex_home / "auth.json").write_text("opaque fixture, never parsed")
    monkeypatch.setattr(container_runtime, "CONTAINER_DATABASE", database)
    monkeypatch.setattr(container_runtime, "CONTAINER_CODEX_HOME", codex_home)
    monkeypatch.setattr(container_runtime, "OWNER_RECEIPT", receipt)
    monkeypatch.setenv("CODEX_HOME", str(codex_home))
    with sqlite3.connect(database) as connection:
        connection.executescript(
            "CREATE TABLE leases(scope TEXT PRIMARY KEY, owner TEXT, expires_at TEXT);"
            "CREATE TABLE projections(kind TEXT, id TEXT, scope TEXT, body TEXT);"
        )
    config = RuntimeConfig(
        account_id="fixture-account",
        environment="paper",
        execution_mode="paper",
        database_path=str(database),
        research_backend="codex_cli",
    )
    return config, database, receipt, codex_home


@pytest.mark.parametrize(
    "changes,reason",
    [
        ({"enabled": False}, "CONTAINER_REQUIRES_ENABLED_PAPER_EXECUTION"),
        ({"environment": "live"}, "CONTAINER_REQUIRES_ENABLED_PAPER_EXECUTION"),
        ({"execution_mode": "live"}, "CONTAINER_REQUIRES_ENABLED_PAPER_EXECUTION"),
        ({"execution_mode": "shadow"}, "CONTAINER_REQUIRES_ENABLED_PAPER_EXECUTION"),
        ({"live_trading_enabled": True}, "CONTAINER_REQUIRES_ENABLED_PAPER_EXECUTION"),
        ({"account_id": " "}, "CONTAINER_REQUIRES_PINNED_ACCOUNT"),
        ({"database_path": "/tmp/fresh-ledger.sqlite3"}, "CONTAINER_REQUIRES_SHARED_PAPER_LEDGER"),
    ],
)
def test_unsafe_container_settings_fail_before_building_service(deployment, changes, reason):
    config = deployment[0].model_copy(update=changes)

    def forbidden_build(_config):
        pytest.fail("deployment guard must run before broker/service construction")

    with pytest.raises(ValueError, match=reason):
        container_runtime.run(config=config, service_factory=forbidden_build)


def test_container_requires_existing_ledger_and_dedicated_login(deployment, monkeypatch):
    config, database, _, codex_home = deployment
    assert container_runtime.validate_deployment(config) is config
    monkeypatch.setenv("CODEX_HOME", str(codex_home.parent))
    with pytest.raises(ValueError, match="CONTAINER_CODEX_LOGIN_REQUIRED"):
        container_runtime.validate_deployment(config)
    monkeypatch.setenv("CODEX_HOME", str(codex_home))
    (codex_home / "auth.json").unlink()
    with pytest.raises(ValueError, match="CONTAINER_CODEX_LOGIN_REQUIRED"):
        container_runtime.validate_deployment(config)
    database.unlink()
    with pytest.raises(ValueError, match="CONTAINER_PAPER_LEDGER_MISSING"):
        container_runtime.validate_deployment(config)


def test_container_runner_explicitly_ends_supervision_on_stop(deployment):
    config, _, receipt, _ = deployment
    service = SimpleNamespace(owner="container-owner", scope="paper:fixture-account")

    def runner(actual_service, **kwargs):
        assert actual_service is service
        assert kwargs == {"acknowledge_unmanaged_exposure": True, "output": "json"}
        value = json.loads(receipt.read_text())
        assert value["owner"] == service.owner and value["pid"] == os.getpid()
        assert receipt.stat().st_mode & 0o777 == 0o600
        # A candidate owner receipt does not make the container healthy on its own.
        assert not container_runtime.health()["healthy"]
        return 0

    assert container_runtime.run(
        config=config, service_factory=lambda _: service, runner=runner
    ) == 0
    assert not receipt.exists()


def _health_state(deployment, *, now, owner="container-owner", age=5, supervision="RUNNING"):
    _, database, receipt, _ = deployment
    scope = "paper:fixture-account"
    receipt.write_text(
        json.dumps(
            {
                "pid": os.getpid(),
                "owner": "container-owner",
                "scope": scope,
                "database_path": str(database),
                "started_at": (now - timedelta(seconds=60)).isoformat(),
            }
        )
    )
    state = {
        "scope": scope,
        "updated_at": (now - timedelta(seconds=age)).isoformat(),
        "supervision": supervision,
        "entries_paused": True,
        "automation_control": {"monitor_only": True},
    }
    with sqlite3.connect(database) as connection:
        connection.execute(
            "INSERT INTO leases VALUES (?, ?, ?)",
            (scope, owner, (now + timedelta(seconds=120)).isoformat()),
        )
        connection.execute(
            "INSERT INTO projections VALUES ('runtime', ?, ?, ?)",
            (scope, scope, json.dumps(state)),
        )


def test_health_accepts_active_monitoring_despite_entry_pause_without_adapters(
    deployment, monkeypatch
):
    now = datetime.now(UTC)
    _health_state(deployment, now=now)
    original_import = builtins.__import__

    def guarded_import(name, *args, **kwargs):
        assert not any(word in name for word in ("broker", "alpaca", "codex", "settings"))
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", guarded_import)
    assert container_runtime.health(now=now) == {
        "healthy": True,
        "reason": "MONITORING",
        "heartbeat_age_seconds": 5,
    }


@pytest.mark.parametrize(
    "changes,reason",
    [
        ({"owner": "host-service-owner"}, "CONTAINER_DOES_NOT_OWN_ACCOUNT"),
        ({"age": 125}, "HEARTBEAT_STALE"),
        ({"age": 70}, "HEARTBEAT_STALE"),  # Fresh host heartbeat predates this launch.
        ({"age": -10}, "HEARTBEAT_STALE"),
        ({"supervision": "ENDED"}, "SUPERVISION_NOT_RUNNING"),
    ],
)
def test_health_rejects_other_owner_and_stale_or_ended_supervision(deployment, changes, reason):
    now = datetime.now(UTC)
    _health_state(deployment, now=now, **changes)
    assert container_runtime.health(now=now) == {"healthy": False, "reason": reason}


def test_health_rejects_expired_lease_and_missing_database(deployment):
    now = datetime.now(UTC)
    _health_state(deployment, now=now)
    _, database, _, _ = deployment
    with sqlite3.connect(database) as connection:
        connection.execute("UPDATE leases SET expires_at=?", (now.isoformat(),))
    assert container_runtime.health(now=now)["reason"] == "CONTAINER_DOES_NOT_OWN_ACCOUNT"
    database.unlink()
    assert not container_runtime.health(now=now)["healthy"]
    assert not database.exists()  # Read-only health never creates a replacement ledger.


def test_health_rejects_dead_process(deployment, monkeypatch):
    now = datetime.now(UTC)
    _health_state(deployment, now=now)

    def missing_process(*_args):
        raise ProcessLookupError

    monkeypatch.setattr(container_runtime.os, "kill", missing_process)
    assert not container_runtime.health(now=now)["healthy"]
