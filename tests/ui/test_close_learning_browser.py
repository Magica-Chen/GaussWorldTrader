"""Read-only Streamlit learning-panel fixture and optional real-browser check."""

from __future__ import annotations

import json
import os
import socket
import subprocess
import sys
import time
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest


def learning_report():
    perspectives = [
        {
            "role": role,
            "observations": [
                {
                    "assessment": assessment,
                    "finding": finding,
                    "source_ids": ["fixture-fill-1", "fixture-plan-1"],
                }
            ],
            "proposal": proposal,
            "critique": critique,
        }
        for role, assessment, finding, proposal, critique in (
            (
                "performance",
                "OUTCOME_ONLY",
                "Two closed positions produced a gross loss of $5.20. This does not establish poor decisions.",
                "Accumulate outcomes across comparable sessions.",
                "Costs remain unknown and two positions are a small sample.",
            ),
            (
                "execution",
                "GOOD_PROCESS",
                "The recorded entry followed its approved price bound and position limit.",
                "Compare signal time with execution time on future trades.",
                "A timely fill does not validate the signal itself.",
            ),
            (
                "strategy_researcher",
                "INSUFFICIENT_EVIDENCE",
                "The observations suggest an entry-lag hypothesis worth a bounded comparison.",
                "Compare momentum lookbacks 8/26 with the existing 12/26.",
                "Shortening the lookback may increase false entries.",
            ),
            (
                "critic",
                "INSUFFICIENT_EVIDENCE",
                "A single losing day does not demonstrate that shorter lookbacks are better.",
                "Retain current trading settings while collecting prospective comparisons.",
                "Reject the change if improvement disappears after costs or across market conditions.",
            ),
        )
    ]
    panel = {
        "schema_version": 1,
        "outcome": "EXPERIMENT",
        "perspectives": perspectives,
        "parameter_experiments": [
            {
                "strategy_id": "momentum",
                "parameter_changes": [{"parameter": "short_period", "value": 8}],
                "hypothesis": "A shorter momentum lookback may reduce entry lag.",
                "expected_tradeoff": "Earlier signals may produce more false entries.",
                "rationale_source_ids": ["fixture-plan-1"],
            }
        ],
        "limitations": ["Synthetic UI preview. No live account or model was contacted."],
    }
    return {
        "close_learning_cycles": [
            {
                "id": "cycle-trades",
                "session_id": "2026-09-25",
                "state": "COMPLETED",
                "journal_id": "journal-trades",
                "execution_eligible": False,
                "ai_review": {
                    "annotation": {
                        "summary": "Keep active settings while testing one specific momentum hypothesis.",
                        "close_review": panel,
                    }
                },
            },
            {
                "id": "cycle-empty",
                "session_id": "2026-09-24",
                "state": "JOURNAL_ONLY",
                "journal_id": "journal-empty",
                "execution_eligible": False,
            },
        ],
        "session_reviews": [
            {
                "id": "journal-trades",
                "review_type": "CLOSED_SESSION_REVIEW",
                "counts": {"plans": 3, "fills": 4, "risk_rejections": 1},
                "performance": {"gross_realized_pnl": "-5.20", "net_realized_pnl": None},
                "records": [{"id": "fixture-fill-1"}, {"id": "fixture-plan-1"}],
            },
            {
                "id": "journal-empty",
                "review_type": "CLOSED_SESSION_REVIEW",
                "counts": {"plans": 0, "fills": 0, "risk_rejections": 0},
                "performance": {"gross_realized_pnl": None},
            },
        ],
        "strategy_parameter_experiments": [
            {
                "id": "fixture-momentum-comparison",
                "strategy_id": "momentum",
                "status": "PROSPECTIVE_RESEARCH",
                "created_at": "2026-09-24T20:45:00+00:00",
                "baseline_parameters": {"short_period": 12, "long_period": 26},
                "candidate_parameters": {"short_period": 8, "long_period": 26},
                "criteria": {"minimum_sessions": 20},
                "execution_eligible": False,
            }
        ],
        "strategy_parameter_evaluations": [
            {
                "id": "fixture-momentum-evaluation",
                "experiment_id": "fixture-momentum-comparison",
                "created_at": "2026-09-25T20:45:00+00:00",
                "status": "INSUFFICIENT_EVIDENCE",
                "scored_sessions": 1,
                "mean_daily_paired_improvement_bps": 0.8,
                "evidence_coverage_fraction": 0.5,
                "recommendation": "Retain the approved baseline while gathering more observations.",
                "execution_eligible": False,
            }
        ],
    }


def application_source():
    return (
        "import json\n"
        "import streamlit as st\n"
        "from src.ui.four_agent_dashboard import render_gauss_session\n"
        "st.set_page_config(page_title='CloseGauss learning preview', layout='wide')\n"
        f"REPORT = json.loads({json.dumps(learning_report())!r})\n"
        "class Client:\n"
        "    def status(self): return {'execution_mode':'shadow','data_profile':'FREE_DELAYED',"
        "'account_id':'synthetic-learning-preview','environment':'paper','entries_paused':True}\n"
        "    def health(self): return {}\n"
        "    def report(self): return REPORT\n"
        "    def account(self): return {'account_id':'synthetic-learning-preview','equity':None}\n"
        "    def plans(self): return []\n"
        "    def command(self, *args, **kwargs): raise AssertionError('Read-only UI fixture')\n"
        "render_gauss_session(Client())\n"
    )


def test_close_learning_streamlit_renders_panel_and_switches_to_no_trade_session():
    app = AppTest.from_string(application_source()).run()
    assert not app.exception
    assert "CloseGauss learning" in [tab.label for tab in app.tabs]
    headings = [heading.value for heading in app.subheader]
    for heading in (
        "Performance analyst",
        "Execution analyst",
        "Strategy researcher",
        "Independent critic",
    ):
        assert heading in headings
    metrics = {metric.label: metric.value for metric in app.metric}
    assert metrics["Realized gross P&L"] == "-5.20"
    assert metrics["Confirmed fills"] == "4"
    assert any("fixture-fill-1" in caption.value for caption in app.caption)
    assert any(caption.value == "Scored sessions: 1 / 20 minimum" for caption in app.caption)
    assert any(caption.value == "Evidence coverage: 50%" for caption in app.caption)
    assert any("Mean paired improvement: 0.80 basis points" in item.value for item in app.markdown)
    assert app.table[-1].value.to_dict("records") == [
        {"Parameter": "short_period", "Approved baseline": 12, "Proposed value": 8}
    ]
    assert any(item.label == "Proposed experiment: momentum" for item in app.expander)
    next(select for select in app.selectbox if select.label == "Learning session").select(1)
    app.run()
    assert not app.exception
    metrics = {metric.label: metric.value for metric in app.metric}
    assert metrics["Realized gross P&L"] == "Unknown"
    assert metrics["Confirmed fills"] == "0"
    assert any("JOURNAL_ONLY" in item.value for item in app.info)


def test_close_learning_real_browser_and_screenshot(tmp_path):
    dependencies = Path("/tmp/gauss-browser-deps")
    browsers = sorted(
        (Path.home() / ".cache/ms-playwright").glob(
            "chromium_headless_shell-*/chrome-linux/headless_shell"
        )
    )
    if not dependencies.is_dir() or not browsers:
        pytest.skip("Browser fixture requires isolated Playwright and cached Chromium")
    application = tmp_path / "learning_app.py"
    application.write_text(application_source())
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        port = listener.getsockname()[1]
    environment = dict(os.environ)
    environment["PYTHONPATH"] = str(Path.cwd())
    log_path = tmp_path / "streamlit.log"
    with log_path.open("w") as log:
        server = subprocess.Popen(
            [
                sys.executable,
                "-m",
                "streamlit",
                "run",
                str(application),
                "--global.developmentMode=false",
                "--server.headless=true",
                f"--server.port={port}",
                "--server.address=127.0.0.1",
                "--browser.gatherUsageStats=false",
            ],
            env=environment,
            stdout=log,
            stderr=subprocess.STDOUT,
        )
        try:
            for _ in range(100):
                if server.poll() is not None:
                    pytest.fail(log_path.read_text())
                try:
                    with socket.create_connection(("127.0.0.1", port), timeout=0.1):
                        break
                except OSError:
                    time.sleep(0.1)
            else:
                pytest.fail("Streamlit fixture did not start")
            script = r'''
import sys
from playwright.sync_api import sync_playwright, expect
port, executable, screenshot = sys.argv[1:]
with sync_playwright() as tool:
    browser = tool.chromium.launch(executable_path=executable, headless=True)
    page = browser.new_page(viewport={"width": 1440, "height": 1000}, device_scale_factor=1)
    page.goto("http://127.0.0.1:" + port, wait_until="networkidle")
    tab = page.get_by_role("tab", name="CloseGauss learning", exact=True)
    tab.click()
    expect(tab).to_have_attribute("aria-selected", "true")
    panel = page.locator('[role="tabpanel"]:visible')
    for name in ("Performance analyst", "Execution analyst", "Strategy researcher", "Independent critic"):
        expect(panel.get_by_role("heading", name=name, exact=True)).to_be_visible()
    expect(panel).to_contain_text("-5.20")
    expect(panel).to_contain_text("fixture-fill-1")
    expect(panel).to_contain_text("A single losing day does not demonstrate")
    page.get_by_text("Proposed experiment: momentum", exact=True).click()
    expect(panel).to_contain_text("A shorter momentum lookback may reduce entry lag.")
    expect(panel).to_contain_text('short_period')
    expect(panel).to_contain_text("Approved baseline")
    expect(panel).to_contain_text("Scored sessions: 1 / 20 minimum")
    expect(panel).to_contain_text("Mean paired improvement: 0.80 basis points per scored session")
    expect(panel).to_contain_text("Evidence coverage: 50%")
    expect(panel).to_contain_text("Retain the approved baseline while gathering more observations.")
    # Streamlit scrolls an inner container; fit the full panel before capturing it.
    page.set_viewport_size({"width": 1440, "height": 3600})
    panel.get_by_role("heading", name="CloseGauss learning review", exact=True).scroll_into_view_if_needed()
    panel.screenshot(path=screenshot)
    expect(page.locator('[data-testid="stException"]')).to_have_count(0)
    browser.close()
'''
            environment["PYTHONPATH"] = str(dependencies) + os.pathsep + str(Path.cwd())
            completed = subprocess.run(
                [
                    sys.executable,
                    "-c",
                    script,
                    str(port),
                    str(browsers[-1]),
                    "/tmp/closegauss-learning.png",
                ],
                env=environment,
                capture_output=True,
                text=True,
                timeout=60,
            )
            assert completed.returncode == 0, completed.stdout + completed.stderr
            assert Path("/tmp/closegauss-learning.png").stat().st_size > 1000
        finally:
            server.terminate()
            try:
                server.wait(timeout=10)
            except subprocess.TimeoutExpired:
                server.kill()
                server.wait(timeout=5)
