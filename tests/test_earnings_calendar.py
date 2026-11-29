from datetime import date, datetime, timezone
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from streamlit.testing.v1 import AppTest
from typer.testing import CliRunner

from main_cli import app
from src.data import earnings_calendar as calendar
from src.data.finnhub_provider import FinnhubProviderError


@pytest.fixture
def provider(monkeypatch):
    client = Mock()
    client.get_earnings_calendar.return_value = {
        "earningsCalendar": [
            {"symbol": "ABC", "date": "2026-11-02", "hour": "amc", "epsEstimate": 0},
            {"symbol": "XYZ", "date": "2026-11-02", "hour": "bmo"},
            {"symbol": "DEF", "date": "2026-11-03", "hour": ""},
        ]
    }
    monkeypatch.setattr(calendar, "FinnhubProvider", lambda api_key: client)
    monkeypatch.setattr(
        calendar, "get_config", lambda: SimpleNamespace(finnhub=SimpleNamespace(api_key="fixture"))
    )
    monkeypatch.setattr(calendar, "now_et", lambda: datetime(2026, 11, 2, tzinfo=timezone.utc))
    return client


def test_calendar_dates_sessions_and_missing_values(provider):
    start, end = calendar.earnings_dates()
    assert (start, end) == (date(2026, 11, 2), date(2026, 11, 8))
    rows = calendar.earnings_calendar(start, end)
    assert [r["Symbol"] for r in rows] == ["XYZ", "ABC", "DEF"]
    assert rows[1]["EPS estimate"] == 0 and rows[1]["EPS actual"] is None
    assert rows[-1]["Report time"] == "Unspecified"
    provider.client.close.assert_called_once()


def test_cli_filters_and_reports_empty_or_invalid_results(provider):
    runner = CliRunner()
    args = ["earnings-calendar", "--from", "2026-11-02", "--to", "2026-11-02"]
    result = runner.invoke(app, [*args, "--symbol", "abc"])
    assert result.exit_code == 0 and "ABC" in result.stdout and "XYZ" not in result.stdout
    provider.get_earnings_calendar.assert_called_once_with(
        symbol="ABC", from_date="2026-11-02", to_date="2026-11-02"
    )
    assert "No earnings reports" in runner.invoke(app, [*args, "--symbol", "EMPTY"]).stdout
    assert runner.invoke(app, ["earnings-calendar", "--to", "2026-10-01"]).exit_code == 1
    provider.get_earnings_calendar.return_value = {}
    result = runner.invoke(app, args)
    assert result.exit_code == 1 and "invalid earnings calendar" in result.output


def test_earnings_dashboard_can_open_without_trading_modules(provider, monkeypatch):
    from src.ui.dashboard import Dashboard
    from src.ui.market_views import _cached_earnings_calendar

    monkeypatch.setattr(Dashboard, "initialize_modules", lambda self: pytest.fail("broker setup"))
    _cached_earnings_calendar.clear()
    view = AppTest.from_file("src/ui/dashboard.py")
    view.session_state["main_navigation"] = "📅 Earnings Calendar"
    view.run(timeout=25)
    assert not view.exception
    assert list(view.dataframe[0].value["Symbol"]) == ["XYZ", "ABC", "DEF"]
    view.text_input[0].input("abc").run()
    assert list(view.dataframe[0].value["Symbol"]) == ["ABC"]
    provider.get_earnings_calendar.side_effect = FinnhubProviderError("provider unavailable")
    view.text_input[0].input("DEF").run()
    assert not view.exception and "request failed" in view.error[0].value


def test_missing_credentials_and_truncated_calendar_are_distinct_from_no_reports(
    provider, monkeypatch
):
    dates = calendar.earnings_dates()
    provider.get_earnings_calendar.return_value = {"earningsCalendar": [{}] * 1500}
    with pytest.raises(FinnhubProviderError, match="result limit"):
        calendar.earnings_calendar(*dates)
    monkeypatch.setattr(
        calendar, "get_config", lambda: SimpleNamespace(finnhub=SimpleNamespace(api_key=""))
    )
    with pytest.raises(FinnhubProviderError, match="FINNHUB_API_KEY"):
        calendar.earnings_calendar(*dates)
