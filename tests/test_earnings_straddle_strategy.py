from __future__ import annotations

from datetime import date, datetime, timedelta

import pandas as pd

from src.strategy.option.earnings_straddle import (
    EarningsEvent,
    EarningsStraddleStrategy,
    build_structure,
    past_earnings_moves,
    reaction_session,
)

SESSIONS = [date(2026, 11, 16), date(2026, 11, 17), date(2026, 11, 18)]


def _strategy() -> EarningsStraddleStrategy:
    strategy = EarningsStraddleStrategy.__new__(EarningsStraddleStrategy)
    strategy.params = dict(EarningsStraddleStrategy.meta.default_params)
    return strategy


def _chain(quotes: dict[float, tuple[float, float]]) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "symbol": f"T{kind}{strike}", "option_type": kind, "strike_price": strike,
            "bid_price": bid, "ask_price": ask,
        }
        for strike, (bid, ask) in quotes.items()
        for kind in "CP"
    )


def _legs(cost: float, value: float, expiration: date) -> list[dict]:
    return [{
        "symbol": "T1", "underlying": "T", "cost_basis": cost, "market_value": value,
        "expiration": expiration,
    }]


def test_reaction_session_depends_on_report_hour():
    assert reaction_session(SESSIONS, date(2026, 11, 17), "bmo") == 1
    assert reaction_session(SESSIONS, date(2026, 11, 17), "amc") == 2
    assert reaction_session(SESSIONS, date(2026, 11, 18), "amc") is None


def test_past_earnings_moves_picks_volume_surge_filing_per_quarter():
    days = pd.bdate_range("2025-06-02", "2026-11-13")
    bars = pd.DataFrame({"close": 100.0, "volume": 1000.0}, index=days)
    report = date(2026, 11, 17)
    accepted = []
    for quarter, move in ((1, 0.10), (2, -0.06)):
        target = days[days.searchsorted(pd.Timestamp(report - timedelta(days=91 * quarter)))]
        bars.loc[target:, "close"] *= 1 + move
        bars.loc[target, "volume"] = 9000.0
        accepted.append(datetime.combine(target.date(), datetime.min.time()).replace(hour=7))
        accepted.append(accepted[-1] + timedelta(days=9))  # unrelated quiet filing
    moves = past_earnings_moves(bars, accepted, report)
    assert [round(move, 2) for move in moves] == [0.10, 0.06]


def test_build_structure_prefers_straddle_then_strangle_when_over_budget():
    chain = _chain({9.0: (0.30, 0.34), 10.0: (0.95, 1.05), 11.0: (0.28, 0.32)})
    straddle = build_structure(chain, 10.1, budget=250)
    assert (straddle["kind"], straddle["mid"]) == ("straddle", 2.0)
    assert straddle["implied_move"] == 2.0 / 10.1
    strangle = build_structure(chain, 10.1, budget=150)
    assert (strangle["kind"], strangle["call"], strangle["put"]) == ("strangle", "TC11.0", "TP9.0")
    assert strangle["implied_move"] == straddle["implied_move"]


def test_exit_rules_sell_before_report_and_never_hold_after():
    strategy = _strategy()
    event = EarningsEvent("T", SESSIONS[1], "amc", SESSIONS[1], SESSIONS[2])
    friday = date(2026, 11, 20)

    def action(today: date, value: float = 100.0, expiration: date = friday) -> str:
        return strategy._exit("T", _legs(100.0, value, expiration), event, today)["action"]

    assert action(SESSIONS[0]) == "HOLD"
    assert action(SESSIONS[0], value=130.0) == "SELL TODAY"
    assert action(SESSIONS[1]) == "SELL TODAY"
    assert action(SESSIONS[2]) == "SELL NOW"
    assert action(SESSIONS[0], expiration=SESSIONS[1]) == "SELL NOW"
    assert strategy._exit("T", _legs(100.0, 90.0, friday), None, SESSIONS[0])["action"] == "REVIEW"
