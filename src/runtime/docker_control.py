"""Small host-side controls for the Docker paper trading deployment.

Run with ``python -m src.runtime.docker_control --help``. This module uses only
the standard library so the host does not need the trading dependencies.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sqlite3
import subprocess
import sys
import tomllib
from datetime import UTC, datetime
from pathlib import Path

PROJECT = "gaussworldtrader"
CONTAINER_CONFIG = "/app/results/gauss/paper-deployment.toml"
HOST_UNIT = "gauss-paper.service"


class ControlError(RuntimeError):
    """An actionable deployment or ownership problem."""


class DockerControl:
    def __init__(self, root: Path | None = None):
        self.root = (root or Path(__file__).resolve().parents[2]).resolve()
        self.compose_file = self.root / "examples/docker/compose.yaml"
        self.config_file = self.root / "results/gauss/paper-deployment.toml"

    def compose(self, *arguments: str, capture=False, timeout=None):
        if not self.compose_file.is_file():
            raise ControlError(f"Docker deployment file is missing: {self.compose_file}")
        command = [
            "docker",
            "compose",
            "--project-name",
            PROJECT,
            "--project-directory",
            str(self.root),
            "--file",
            str(self.compose_file),
            *arguments,
        ]
        try:
            result = subprocess.run(
                command,
                cwd=self.root,
                text=True,
                capture_output=capture,
                timeout=timeout,
                check=False,
            )
        except FileNotFoundError:
            raise ControlError(
                "Docker is not available. Open Docker Desktop and enable its CLI."
            ) from None
        except subprocess.TimeoutExpired:
            raise ControlError("Docker did not respond in time. Check Docker Desktop.") from None
        if capture and result.returncode:
            raise ControlError(result.stderr.strip() or "Docker Compose command failed.")
        return result

    def trader_running(self):
        result = self.compose("ps", "--status", "running", "--services", capture=True, timeout=30)
        return "trader" in result.stdout.splitlines()

    def check_host_service(self):
        """Refuse the known host deployment even if it uses a different database."""
        if not shutil.which("systemctl"):
            return
        try:
            result = subprocess.run(
                ["systemctl", "--user", "show", HOST_UNIT, "--property=ActiveState", "--value"],
                cwd=self.root,
                text=True,
                capture_output=True,
                timeout=5,
                check=False,
            )
        except subprocess.TimeoutExpired:
            raise ControlError(
                "Cannot verify the host trading service: systemctl timed out."
            ) from None
        if result.returncode:
            raise ControlError(
                "Cannot verify the host trading service. Run "
                f"'systemctl --user status {HOST_UNIT}' from your normal desktop terminal "
                "and restore access to the user service manager before starting Docker."
            )
        if result.stdout.strip() in {
            "active",
            "activating",
            "reloading",
            "deactivating",
        }:
            raise ControlError(
                f"The host {HOST_UNIT} is still running or stopping. Finish its shutdown "
                "before starting Docker; only one account supervisor may run."
            )

    def check_lease(self, *, trader_running=False):
        """Read the same persistent database used by the container; never clear a lease."""
        if not self.config_file.is_file():
            raise ControlError(
                "The paper deployment configuration is missing: "
                "results/gauss/paper-deployment.toml. Complete Docker setup first."
            )
        try:
            with self.config_file.open("rb") as source:
                config = tomllib.load(source).get("gauss", {})
            storage = config.get("storage", {})
            database = storage.get("database_path")
            if database is None:
                database = storage.get("database_url", "").removeprefix("sqlite:///")
            if not database:
                raise ControlError("Paper deployment must specify its shared database path.")
            path = Path(database)
            if path.is_relative_to("/app"):
                path = path.relative_to("/app")
            path = path if path.is_absolute() else self.root / path
            expected = self.root / "results/gauss/paper-codex.sqlite3"
            if path.resolve() != expected.resolve():
                raise ControlError(
                    "The deployment configuration must use results/gauss/paper-codex.sqlite3 "
                    "to match the shared Docker database."
                )
            if trader_running or not path.exists():
                return
            connection = sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True, timeout=5)
            try:
                table = connection.execute(
                    "SELECT 1 FROM sqlite_master WHERE type='table' AND name='leases'"
                ).fetchone()
                if not table:
                    raise ControlError("The existing session database has no ownership ledger.")
                leases = connection.execute("SELECT expires_at FROM leases").fetchall()
            finally:
                connection.close()
            now = datetime.now(UTC)
            for (expires_at,) in leases:
                expiry = datetime.fromisoformat(expires_at)
                if expiry.tzinfo is None:
                    raise ControlError("The shared database contains an invalid ownership lease.")
                if expiry > now:
                    raise ControlError(
                        "A trading process still holds the shared database lease until "
                        f"{expiry.isoformat()}. Stop that process and retry after its lease expires."
                    )
        except (OSError, ValueError, TypeError, sqlite3.Error) as exc:
            raise ControlError(f"Cannot verify shared database ownership: {exc}") from None

    def session(self, *arguments: str, capture=False):
        return self.compose(
            "exec",
            "-T",
            "trader",
            "python",
            "main_cli.py",
            "session",
            *arguments,
            "--config",
            CONTAINER_CONFIG,
            capture=capture,
        )

    def execute(self, args):
        if args.action == "build":
            return self.compose("build").returncode
        if args.action == "login":
            if self.trader_running():
                raise ControlError("Stop the trading container before changing its Codex login.")
            return self.compose(
                "run",
                "--rm",
                "codex-auth",
                "codex",
                "login",
                "--device-auth",
                "-c",
                'cli_auth_credentials_store="file"',
            ).returncode
        if args.action == "start":
            self.check_host_service()
            self.check_lease(trader_running=self.trader_running())
            result = self.compose("up", "-d")
            if result.returncode == 0:
                print("Containers started. Existing entry pauses remain; use status, then resume.")
            return result.returncode
        if args.action == "stop":
            result = self.compose("stop")
            if result.returncode == 0:
                print("Containers stopped. Holdings were not sold; trading supervision has ended.")
            return result.returncode
        if args.action == "status":
            result = self.compose("ps", "--all")
            if result.returncode:
                return result.returncode
            if self.trader_running():
                return self.session("status").returncode
            print("The trading container is stopped. Use start to open the services.")
            return 0
        if args.action == "logs":
            options = ["logs", "--tail", str(args.tail)]
            if not args.no_follow:
                options.append("--follow")
            return self.compose(*options, "trader").returncode
        if not self.trader_running():
            raise ControlError("The trading container is stopped. Run start first.")
        if args.action == "usage":
            options = ["usage"]
            if args.watch:
                options.append("--watch")
            return self.session(*options).returncode
        action = {"pause": "pause-entries", "resume": "resume-entries"}[args.action]
        result = self.session(
            action,
            "--operator",
            args.operator,
            "--reason",
            args.reason,
            capture=True,
        )
        # The authenticated command is queued; do not report it as applied before reconciliation.
        try:
            receipt = json.loads(result.stdout)
        except (ValueError, TypeError):
            raise ControlError(
                "Command returned no valid receipt. Check status before retrying."
            ) from None
        if (
            not isinstance(receipt, dict)
            or not receipt.get("id")
            or receipt.get("state") != "QUEUED"
        ):
            raise ControlError(
                "No queued command receipt was returned. Check status before retrying."
            )
        print(f"{args.action.capitalize()} requested (command {receipt['id']}).")
        print("Use status to confirm the applied state.")
        return 0


def parser():
    result = argparse.ArgumentParser(
        description="Start, stop and control the Docker paper trading session."
    )
    commands = result.add_subparsers(dest="action", required=True)
    commands.add_parser("build", help="Build the deployment image without restarting services.")
    commands.add_parser(
        "login", help="Sign in to Codex for Docker; requires the trader to be stopped."
    )
    commands.add_parser("start", help="Start containers; preserved entry pauses require resume.")
    commands.add_parser("stop", help="Stop containers and supervision; keep existing holdings.")
    commands.add_parser("status", help="Show container and trading session status.")
    for action, description in (
        ("pause", "Pause new entries while monitoring and position exits continue."),
        ("resume", "Request new entries, subject to account, quota and strategy checks."),
    ):
        command = commands.add_parser(action, help=description, description=description)
        command.add_argument("--reason", default=f"Docker operator requested {action}")
        command.add_argument("--operator", default="docker-control")
    logs = commands.add_parser("logs", help="Follow trading logs; Ctrl+C only closes the viewer.")
    logs.add_argument("--no-follow", action="store_true", help="Print recent logs and exit.")
    logs.add_argument(
        "--tail", type=int, default=50, help="Number of recent log lines (default: 50)."
    )
    usage = commands.add_parser("usage", help="Show recorded bot tokens and Codex allowance.")
    usage.add_argument("--watch", action="store_true", help="Refresh until Ctrl+C.")
    return result


def main(argv=None):
    arguments = parser().parse_args(argv)
    try:
        return DockerControl().execute(arguments)
    except ControlError as exc:
        print(f"Cannot {arguments.action}: {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        if arguments.action in {"usage", "logs"}:
            print("Viewer closed; the trading service is unchanged.")
        else:
            print("Command interrupted. Use status to check its outcome.")
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
