"""Docker controls preserve account ownership and audited entry controls."""

import sqlite3
import subprocess
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from src.runtime import docker_control


@pytest.fixture
def control(tmp_path, monkeypatch):
    compose = tmp_path / "examples/docker/compose.yaml"
    compose.parent.mkdir(parents=True)
    compose.write_text("services: {}\n")
    config = tmp_path / "results/gauss/paper-deployment.toml"
    config.parent.mkdir(parents=True)
    config.write_text('[gauss.storage]\ndatabase_path = "results/gauss/paper-codex.sqlite3"\n')
    monkeypatch.setattr(docker_control.shutil, "which", lambda _: None)
    return docker_control.DockerControl(tmp_path)


def fake_docker(monkeypatch, *, running=False, host_state=None, receipt=None):
    calls = []

    def run(command, **kwargs):
        calls.append(command)
        assert kwargs.get("shell") is not True
        if command[0] == "systemctl":
            return subprocess.CompletedProcess(command, 0, host_state or "inactive", "")
        if "ps" in command and "--services" in command:
            stdout = "trader\n" if running else ""
        elif "pause-entries" in command or "resume-entries" in command:
            stdout = receipt or '{"id":"command-id", "state":"QUEUED"}'
        else:
            stdout = ""
        return subprocess.CompletedProcess(command, 0, stdout, "")

    monkeypatch.setattr(docker_control.subprocess, "run", run)
    return calls


def args(*values):
    return docker_control.parser().parse_args(values)


def test_help_runs_without_site_packages_or_trading_dependencies():
    result = subprocess.run(
        [sys.executable, "-S", "-m", "src.runtime.docker_control", "--help"],
        cwd=Path(__file__).resolve().parents[1],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert "pause" in result.stdout and "resume" in result.stdout


def test_start_preserves_pauses_and_targets_one_project(control, monkeypatch, capsys):
    calls = fake_docker(monkeypatch)
    assert control.execute(args("start")) == 0
    assert calls[-1][-2:] == ["up", "-d"]
    assert calls[-1][:4] == ["docker", "compose", "--project-name", "gaussworldtrader"]
    assert "--project-directory" in calls[-1]
    assert all("resume-entries" not in command for command in calls)
    assert "Existing entry pauses remain" in capsys.readouterr().out


@pytest.mark.parametrize("state", ["active", "activating", "reloading", "deactivating"])
def test_start_refuses_concurrent_host_service(control, monkeypatch, state):
    monkeypatch.setattr(docker_control.shutil, "which", lambda _: "/usr/bin/systemctl")
    calls = fake_docker(monkeypatch, host_state=state)
    with pytest.raises(docker_control.ControlError, match="host gauss-paper.service"):
        control.execute(args("start"))
    assert len(calls) == 1


def add_lease(control, expires):
    database = control.root / "results/gauss/paper-codex.sqlite3"
    connection = sqlite3.connect(database)
    connection.execute("CREATE TABLE leases(scope TEXT, owner TEXT, expires_at TEXT)")
    connection.execute("INSERT INTO leases VALUES (?, ?, ?)", ("paper:test", "owner", expires))
    connection.commit()
    connection.close()
    return database


def test_start_refuses_unexpired_lease_without_mutating_it(control, monkeypatch):
    calls = fake_docker(monkeypatch)
    expiry = (datetime.now(UTC) + timedelta(minutes=2)).isoformat()
    database = add_lease(control, expiry)
    before = database.read_bytes()
    with pytest.raises(docker_control.ControlError, match="still holds.*lease"):
        control.execute(args("start"))
    assert database.read_bytes() == before
    assert all("up" not in command for command in calls)


def test_start_accepts_expired_lease_without_deleting_it(control, monkeypatch):
    calls = fake_docker(monkeypatch)
    database = add_lease(control, (datetime.now(UTC) - timedelta(seconds=1)).isoformat())
    before = database.read_bytes()
    assert control.execute(args("start")) == 0
    assert database.read_bytes() == before
    assert calls[-1][-2:] == ["up", "-d"]


def test_start_of_existing_container_does_not_reject_its_own_lease(control, monkeypatch):
    calls = fake_docker(monkeypatch, running=True)
    add_lease(control, (datetime.now(UTC) + timedelta(minutes=2)).isoformat())
    assert control.execute(args("start")) == 0
    assert calls[-1][-2:] == ["up", "-d"]


def test_start_cannot_ignore_unavailable_host_service_manager(control, monkeypatch):
    monkeypatch.setattr(docker_control.shutil, "which", lambda _: "/usr/bin/systemctl")
    calls = []

    def unavailable(command, **_):
        calls.append(command)
        return subprocess.CompletedProcess(command, 1, "", "Failed to connect to bus")

    monkeypatch.setattr(docker_control.subprocess, "run", unavailable)
    with pytest.raises(docker_control.ControlError, match="Cannot verify the host trading service"):
        control.execute(args("start"))
    assert len(calls) == 1 and calls[0][0] == "systemctl"


@pytest.mark.parametrize("running", [False, True])
def test_start_refuses_config_database_that_differs_from_compose(control, monkeypatch, running):
    control.config_file.write_text('[gauss.storage]\ndatabase_path="results/other.sqlite3"\n')
    calls = fake_docker(monkeypatch, running=running)
    with pytest.raises(docker_control.ControlError, match="match the shared Docker database"):
        control.execute(args("start"))
    assert all("up" not in command for command in calls)


@pytest.mark.parametrize("action", ["pause", "resume"])
def test_entry_controls_use_authenticated_cli_not_container_pause(
    control, monkeypatch, capsys, action
):
    calls = fake_docker(monkeypatch, running=True)
    reason = "operator's review; $(do not execute)"
    assert control.execute(args(action, "--reason", reason)) == 0
    command = calls[-1]
    assert command[command.index("exec") :] == [
        "exec",
        "-T",
        "trader",
        "python",
        "main_cli.py",
        "session",
        f"{action}-entries",
        "--operator",
        "docker-control",
        "--reason",
        reason,
        "--config",
        docker_control.CONTAINER_CONFIG,
    ]
    assert f"{action.capitalize()} requested" in capsys.readouterr().out


def test_command_receipt_must_be_valid_before_reporting_success(control, monkeypatch):
    fake_docker(monkeypatch, running=True, receipt='{"id":"x", "state":"REJECTED"}')
    with pytest.raises(docker_control.ControlError, match="No queued command receipt"):
        control.execute(args("resume"))


def test_stop_stops_services_without_flattening(control, monkeypatch, capsys):
    calls = fake_docker(monkeypatch, running=True)
    assert control.execute(args("stop")) == 0
    assert calls[-1][-1] == "stop"
    assert all("request-flatten" not in call for call in calls)
    assert "Holdings were not sold" in capsys.readouterr().out


@pytest.mark.parametrize("action", ["pause", "resume", "usage"])
def test_control_of_stopped_service_has_actionable_error(control, monkeypatch, action):
    calls = fake_docker(monkeypatch)
    with pytest.raises(docker_control.ControlError, match="Run start first"):
        control.execute(args(action))
    assert all("exec" not in command for command in calls)


def test_usage_watch_and_logs_do_not_send_control_commands(control, monkeypatch):
    calls = fake_docker(monkeypatch, running=True)
    assert control.execute(args("usage", "--watch")) == 0
    assert "--watch" in calls[-1]
    assert control.execute(args("logs", "--no-follow", "--tail", "10")) == 0
    assert calls[-1][-4:] == ["logs", "--tail", "10", "trader"]
    assert not any("pause-entries" in command or "resume-entries" in command for command in calls)


def test_runtime_package_exports_remain_compatible():
    from src.runtime import RuntimeConfig, SessionClient
    from src.runtime.models import RuntimeConfig as Model
    from src.runtime.service import SessionClient as Client

    assert RuntimeConfig is Model
    assert SessionClient is Client


def test_login_uses_separate_auth_container_and_no_host_credentials(control, monkeypatch):
    calls = fake_docker(monkeypatch)
    assert control.execute(args("login")) == 0
    command = calls[-1]
    assert command[command.index("run") :] == [
        "run",
        "--rm",
        "codex-auth",
        "codex",
        "login",
        "--device-auth",
        "-c",
        'cli_auth_credentials_store="file"',
    ]
    assert all(".codex/auth.json" not in argument for argument in command)


def test_login_refuses_to_replace_running_trader_credentials(control, monkeypatch):
    calls = fake_docker(monkeypatch, running=True)
    with pytest.raises(docker_control.ControlError, match="Stop the trading container"):
        control.execute(args("login"))
    assert all("run" not in command for command in calls)


def test_build_does_not_restart_services(control, monkeypatch):
    calls = fake_docker(monkeypatch)
    assert control.execute(args("build")) == 0
    assert len(calls) == 1
    assert calls[0][-1] == "build"
