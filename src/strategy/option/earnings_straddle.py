"""Pre-earnings long straddle/strangle: buy cheap implied moves, sell before the report."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, timedelta
from typing import Any

import pandas as pd
from alpaca.data.requests import StockSnapshotRequest
from alpaca.trading.requests import GetCalendarRequest

from src.data.alpaca_provider import AlpacaDataProvider
from src.data.finnhub_provider import FinnhubProvider
from src.strategy.base import StrategyBase, StrategyMeta
from src.utils.timezone_utils import now_et

MARKET_OPEN = (9, 30)
FILING_FORMS = ("8-K", "6-K")


@dataclass(frozen=True)
class EarningsEvent:
    symbol: str
    report_date: date
    hour: str  # "bmo" or "amc"
    exit_date: date  # last session that closes before the report
    reaction_date: date  # first session that trades on the report


def reaction_session(sessions: list[date], report_date: date, hour: str) -> int | None:
    """Index of the first session trading on a report (bmo: same day, amc: next session)."""
    for index, session in enumerate(sessions):
        if session > report_date or (session == report_date and hour == "bmo"):
            return index
    return None


def past_earnings_moves(
    bars: pd.DataFrame,
    accepted: list[datetime],
    report_date: date,
    quarters: int = 4,
    window_days: int = 25,
) -> list[float]:
    """Absolute close-to-close moves on past earnings reaction sessions.

    Each prior quarter is anchored 91 days apart from the upcoming report. Within the window
    the reaction session of an 8-K/6-K filing with the largest volume surge is the report.
    """
    sessions = [stamp.date() for stamp in bars.index]
    move = bars["close"].pct_change().abs().tolist()
    surge = (bars["volume"] / bars["volume"].rolling(20, min_periods=10).median().shift(1)).tolist()
    candidates = set()
    for stamp in accepted:
        hour = "bmo" if (stamp.hour, stamp.minute) < MARKET_OPEN else "amc"
        index = reaction_session(sessions, stamp.date(), hour)
        if index is not None and surge[index] == surge[index]:
            candidates.add(index)
    moves = []
    for quarter in range(1, quarters + 1):
        center = report_date - timedelta(days=91 * quarter)
        window = [i for i in candidates if abs((sessions[i] - center).days) <= window_days]
        if window:
            moves.append(float(move[max(window, key=lambda i: surge[i])]))
    return moves


def build_structure(chain: pd.DataFrame, spot: float, budget: float) -> dict[str, Any] | None:
    """ATM straddle on one expiry; one-strike-OTM strangle when the straddle is over budget."""
    quoted = chain[(chain["bid_price"] > 0) & (chain["ask_price"] > 0)]
    calls = quoted[quoted["option_type"] == "C"].set_index("strike_price")
    puts = quoted[quoted["option_type"] == "P"].set_index("strike_price")
    strikes = sorted(set(calls.index) & set(puts.index))
    if not strikes:
        return None
    atm = min(strikes, key=lambda strike: abs(strike - spot))
    straddle_mid = sum(
        (leg["bid_price"] + leg["ask_price"]) / 2 for leg in (calls.loc[atm], puts.loc[atm])
    )
    kind, call_strike, put_strike = "straddle", atm, atm
    if straddle_mid * 100 > budget:
        above = [strike for strike in strikes if strike > atm]
        below = [strike for strike in strikes if strike < atm]
        if not above or not below:
            return None
        kind, call_strike, put_strike = "strangle", above[0], below[-1]
    call, put = calls.loc[call_strike], puts.loc[put_strike]
    bid = float(call["bid_price"] + put["bid_price"])
    ask = float(call["ask_price"] + put["ask_price"])
    mid = (bid + ask) / 2
    return {
        "kind": kind,
        "call": call["symbol"],
        "put": put["symbol"],
        "mid": round(mid, 2),
        "ask": ask,
        "spread_pct": (ask - bid) / mid,
        "implied_move": float(straddle_mid) / spot,
    }


class EarningsStraddleStrategy(StrategyBase):
    """Daily plan for long volatility into earnings, closed before the announcement."""

    meta = StrategyMeta(
        name="earnings_straddle",
        label="Earnings Straddle",
        category="option",
        description="Buy cheap straddles/strangles 1-3 sessions before earnings, exit pre-report.",
        asset_type="option",
        visible_in_dashboard=False,
        default_params={
            "entry_sessions_min": 1,
            "entry_sessions_max": 3,
            "min_days_after_report": 2,
            "max_days_after_report": 35,
            "max_implied_to_hist": 1.0,
            "min_history": 3,
            "max_spread_pct": 0.10,
            "max_cost_pct": 0.20,
            "max_positions": 3,
            "min_price": 5.0,
            "take_profit_pct": 0.25,
        },
    )

    summary = (
        "Long ATM straddle (strangle when the straddle is over budget) bought 1-3 sessions "
        "before a confirmed earnings report, only when the implied move is at or below the "
        "average of past earnings moves, and always sold before the report to avoid IV crush."
    )

    def __init__(self, params: dict[str, Any] | None = None) -> None:
        super().__init__(params)
        self.provider = AlpacaDataProvider()
        self.finnhub = FinnhubProvider()

    def daily_plan(
        self, equity: float, option_positions: list[dict[str, Any]], today: date | None = None
    ) -> dict[str, list[dict[str, Any]]]:
        """Return exits for held options and ranked entries for today's close."""
        today = today or now_et().date()
        sessions = self._sessions(today)
        events = self._events(today, sessions)
        held = sorted({position["underlying"] for position in option_positions})
        exits = [self._exit(symbol, option_positions, events.get(symbol), today) for symbol in held]
        slots = int(self.params["max_positions"]) - len(held)
        entries, skipped = [], []
        if slots > 0:
            budget = equity * float(self.params["max_cost_pct"])
            entries, skipped = self._entries(events, sessions, today, set(held), budget)
        return {"exits": exits, "entries": entries[:max(slots, 0)], "skipped": skipped}

    def _sessions(self, today: date) -> list[date]:
        span = timedelta(days=15)
        request = GetCalendarRequest(start=today - span, end=today + span)
        return [day.date for day in self.provider.trading_client.get_calendar(request)]

    def _events(self, today: date, sessions: list[date]) -> dict[str, EarningsEvent]:
        """Nearest confirmed (bmo/amc) earnings event per symbol around today."""
        payload = self.finnhub.get_earnings_calendar(
            from_date=str(today - timedelta(days=10)), to_date=str(today + timedelta(days=10))
        )
        events: dict[str, EarningsEvent] = {}
        for row in sorted(payload["earningsCalendar"], key=lambda item: item["date"], reverse=True):
            report, hour = date.fromisoformat(row["date"]), row["hour"]
            reaction = reaction_session(sessions, report, hour) if hour in ("bmo", "amc") else None
            if not reaction:
                continue
            event = EarningsEvent(
                row["symbol"], report, hour, sessions[reaction - 1], sessions[reaction]
            )
            if event.reaction_date >= today or row["symbol"] not in events:
                events[row["symbol"]] = event
        return events

    def _exit(
        self,
        symbol: str,
        positions: list[dict[str, Any]],
        event: EarningsEvent | None,
        today: date,
    ) -> dict[str, Any]:
        legs = [position for position in positions if position["underlying"] == symbol]
        cost = sum(leg["cost_basis"] for leg in legs)
        value = sum(leg["market_value"] for leg in legs)
        pnl_pct = value / cost - 1
        expiry = min(leg["expiration"] for leg in legs)
        if event is None:
            action, reason = "REVIEW", "no confirmed earnings date nearby; not a strategy trade"
        elif today >= event.reaction_date:
            action = "SELL NOW"
            reason = f"report is out ({event.report_date} {event.hour}); only decay left"
        elif expiry < event.reaction_date:
            action, reason = "SELL NOW", f"expires {expiry}, before the {event.report_date} report"
        elif today == event.exit_date:
            action, reason = "SELL TODAY", "last close before the report; avoid IV crush"
        elif pnl_pct >= float(self.params["take_profit_pct"]):
            action, reason = "SELL TODAY", "take-profit reached"
        else:
            action, reason = "HOLD", f"sell before the close on {event.exit_date}"
        return {
            "symbol": symbol,
            "action": action,
            "reason": reason,
            "legs": [leg["symbol"] for leg in legs],
            "cost": cost,
            "value": value,
            "pnl_pct": pnl_pct,
        }

    def _entries(
        self,
        events: dict[str, EarningsEvent],
        sessions: list[date],
        today: date,
        held: set[str],
        budget: float,
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        if today not in sessions:
            return [], []
        position = sessions.index(today)
        low = int(self.params["entry_sessions_min"])
        high = int(self.params["entry_sessions_max"])
        window = sessions[position + low:position + high + 1]
        due = [e for e in events.values() if e.exit_date in window and e.symbol not in held]
        if not due:
            return [], []
        snapshots = self.provider.stock_historical_client.get_stock_snapshot(
            StockSnapshotRequest(
                symbol_or_symbols=[event.symbol for event in due],
                feed="sip" if self.provider.is_pro_tier else "delayed_sip",
            )
        )
        entries, skipped = [], []
        for event in due:
            snapshot = snapshots.get(event.symbol)
            if snapshot is None or snapshot.latest_trade is None:
                continue
            spot = float(snapshot.latest_trade.price)
            if spot < float(self.params["min_price"]):
                continue
            entry, reason = self._evaluate(event, spot, budget, today)
            if entry:
                entries.append(entry)
            else:
                skipped.append({"symbol": event.symbol, "reason": reason})
        entries.sort(key=lambda entry: entry["implied_to_hist"])
        return entries, skipped

    def _evaluate(
        self, event: EarningsEvent, spot: float, budget: float, today: date
    ) -> tuple[dict[str, Any] | None, str]:
        chain = self.provider.get_options_chain(
            event.symbol,
            expiration_date_gte=event.reaction_date
            + timedelta(days=int(self.params["min_days_after_report"])),
            expiration_date_lte=event.reaction_date
            + timedelta(days=int(self.params["max_days_after_report"])),
        )
        if chain.empty:
            return None, "no expiry shortly after the report"
        expiry = chain["expiration_date"].min()
        structure = build_structure(chain[chain["expiration_date"] == expiry], spot, budget)
        if structure is None:
            return None, "no two-sided quotes around the money"
        if structure["mid"] * 100 > budget:
            return None, f"costs ${structure['mid'] * 100:.0f}, over the ${budget:.0f} budget"
        if structure["spread_pct"] > float(self.params["max_spread_pct"]):
            return None, f"bid/ask spread {structure['spread_pct']:.0%} of mid is too wide"
        history = self._history(event, today)
        if len(history) < int(self.params["min_history"]):
            return None, f"only {len(history)} past earnings moves found"
        average = sum(history) / len(history)
        ratio = structure["implied_move"] / average
        if ratio > float(self.params["max_implied_to_hist"]):
            return None, f"implied {structure['implied_move']:.1%} vs past {average:.1%}: not cheap"
        return {
            **structure,
            "symbol": event.symbol,
            "report": f"{event.report_date} {event.hour}",
            "exit_date": event.exit_date,
            "expiry": expiry,
            "spot": spot,
            "hist_move": average,
            "implied_to_hist": ratio,
            "contracts": int(budget // (structure["mid"] * 100)),
        }, ""

    def _history(self, event: EarningsEvent, today: date) -> list[float]:
        start = today - timedelta(days=460)
        since = datetime.combine(start, datetime.min.time())
        bars = self.provider.get_bars(event.symbol, "1Day", since)
        filings = self.finnhub.get_filings(event.symbol, str(start), str(today))
        accepted = [
            datetime.fromisoformat(filing["acceptedDate"])
            for filing in filings
            if filing["form"] in FILING_FORMS
        ]
        return past_earnings_moves(bars, accepted, event.report_date)
