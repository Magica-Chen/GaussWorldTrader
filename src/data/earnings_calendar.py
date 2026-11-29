"""Read-only US earnings calendar shared by the CLI and dashboard."""

from datetime import date, timedelta

from finnhub.exceptions import FinnhubAPIException, FinnhubRequestException
from requests.exceptions import RequestException

from src.data.finnhub_provider import FinnhubProvider, FinnhubProviderError
from src.settings import get_config
from src.utils.timezone_utils import now_et


REPORT_TIMES = {
    "bmo": "Before market open",
    "dmh": "During market hours",
    "amc": "After market close",
}


def earnings_dates(start: date | None = None, end: date | None = None) -> tuple[date, date]:
    start = start or now_et().date()
    end = end or start + timedelta(days=6)
    if end < start:
        raise ValueError("The end date must be on or after the start date.")
    return start, end


def earnings_calendar(start: date, end: date, symbol: str = "") -> list[dict]:
    """Return dated reports in market-session order, retaining missing estimates."""
    earnings_dates(start, end)
    symbol = symbol.strip().upper()
    key = get_config().finnhub.api_key
    if not key:
        raise FinnhubProviderError("Set FINNHUB_API_KEY to load the earnings calendar.")
    provider = FinnhubProvider(api_key=key)
    try:
        data = provider.get_earnings_calendar(
            symbol=symbol or None, from_date=str(start), to_date=str(end)
        )
    except (
        FinnhubAPIException,
        FinnhubRequestException,
        RequestException,
        FinnhubProviderError,
    ) as exc:
        status = getattr(exc, "status_code", None)
        detail = f" (HTTP {status})" if status else ""
        raise FinnhubProviderError(f"Finnhub earnings calendar request failed{detail}.") from None
    finally:
        provider.client.close()
    reports = data.get("earningsCalendar") if isinstance(data, dict) else None
    if not isinstance(reports, list):
        raise FinnhubProviderError("Finnhub returned an invalid earnings calendar.")
    if len(reports) >= 1500:
        raise FinnhubProviderError(
            "Finnhub's result limit was reached. Narrow the date range or select a symbol."
        )
    rows = []
    for report in reports:
        try:
            day = date.fromisoformat(report["date"])
            ticker = report["symbol"].strip().upper()
            if not ticker:
                raise ValueError
        except (AttributeError, KeyError, TypeError, ValueError):
            raise FinnhubProviderError(
                "Finnhub returned an invalid earnings report date or symbol."
            ) from None
        if start <= day <= end and (not symbol or symbol == ticker):
            rows.append(
                {
                    "Date": day.isoformat(),
                    "Symbol": ticker,
                    "Report time": REPORT_TIMES.get(report.get("hour"), "Unspecified"),
                    "EPS estimate": report.get("epsEstimate"),
                    "EPS actual": report.get("epsActual"),
                    "Revenue estimate": report.get("revenueEstimate"),
                    "Revenue actual": report.get("revenueActual"),
                }
            )
    time_order = {label: index for index, label in enumerate(REPORT_TIMES.values())}
    return sorted(
        rows, key=lambda row: (row["Date"], time_order.get(row["Report time"], 3), row["Symbol"])
    )
