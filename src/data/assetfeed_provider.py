"""
Daily mention counts from AssetFeed
(https://assetfeed.com/market-data/api?utm_source=github&utm_medium=pr&utm_campaign=integrations&utm_content=GaussWorldTrader)
"""

import logging
import os
from datetime import UTC, date, datetime
from typing import Any

import requests

# Window lengths the chart endpoint accepts.
DAY_CHOICES = (3, 7, 14, 30, 90, 180, 365)


class AssetFeedProviderError(RuntimeError):
    """Raised when AssetFeed cannot return mention counts."""


class AssetFeedProvider:
    """How many posts mentioned a stock ticker on each recent UTC day."""

    URL = "https://api.assetfeed.com/api/v2/get_chart_data"

    def __init__(self, api_key: str | None = None):
        self.api_key = api_key or os.getenv("ASSETFEED_API_KEY")
        if not self.api_key:
            raise ValueError("AssetFeed API key not provided")
        self.days = self._days_setting()
        self._cache: dict[str, tuple[date, list[dict[str, Any]]]] = {}

    @staticmethod
    def _days_setting() -> int:
        """``ASSETFEED_DAYS``, or 7 when it is unset or not an accepted length."""
        raw = os.getenv("ASSETFEED_DAYS", "").strip()
        if not raw:
            return 7
        if raw.isdigit() and int(raw) in DAY_CHOICES:
            return int(raw)
        logging.getLogger(__name__).warning(
            "ASSETFEED_DAYS=%s is not one of %s, using 7",
            raw, ", ".join(map(str, DAY_CHOICES)),
        )
        return 7

    def _refusal(self, status: int, code: str) -> str:
        if status == 401:
            return "the key was not accepted, check ASSETFEED_API_KEY (HTTP 401)"
        if status == 403 and code == "tier_restricted":
            return (f"this key does not include {self.days} days of history, "
                    "set ASSETFEED_DAYS to 7 (HTTP 403)")
        if status == 429:
            return "this key has no requests left for now, try again later (HTTP 429)"
        return f"HTTP {status} ({code})"

    def get_daily_mentions(self, symbol: str) -> list[dict[str, Any]]:
        """Return ``{"date", "value"}`` points, 7 days by default.

        This provider keeps an answer until the UTC day changes.

        The latest days may be missing, and days without a value are left out.
        """
        today = datetime.now(UTC).date()
        cached = self._cache.get(symbol)
        if cached and cached[0] == today:
            return cached[1]

        try:
            response = requests.get(
                self.URL,
                params={"class": "stock", "identifier": symbol, "kind": "mentions", "days": self.days},
                headers={"Authorization": f"Bearer {self.api_key}"},
                timeout=10,
            )
            payload = response.json()
            if response.status_code != 200 or not payload.get("success"):
                code = (payload.get("error") or {}).get("code", "unknown")
                raise AssetFeedProviderError(self._refusal(response.status_code, code))
            points = [
                {"date": date.fromisoformat(item["date"]).isoformat(), "value": int(item["value"])}
                for item in payload["data"]["series"]
                if item["value"] is not None
            ]
        except (requests.RequestException, AttributeError, KeyError, TypeError, ValueError) as exc:
            raise AssetFeedProviderError(f"request failed: {type(exc).__name__}") from exc

        self._cache[symbol] = (today, points)
        return points
