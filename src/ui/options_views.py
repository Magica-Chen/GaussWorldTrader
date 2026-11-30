"""Interactive option-chain analysis and an explicitly confirmed Alpaca order ticket."""
from dataclasses import dataclass
from datetime import timedelta
from decimal import Decimal, ROUND_HALF_UP
from math import gcd, inf, isfinite
from time import monotonic
from uuid import uuid4

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from alpaca.trading.requests import OptionLegRequest

from src.analysis.option_strategies import (
    CATALOGUE, Leg, evaluate, model_chain, position_greeks, select_legs,
)
from src.data.alpaca_provider import AlpacaDataProvider
from src.settings import is_paper_trading
from src.trade.engine.option_engine import TradingOptionEngine
from src.utils.timezone_utils import get_market_status, now_et

OPRA_INTERVAL = 5
INDICATIVE_INTERVAL = 60
OPRA_MAX_AGE = 15  # seconds since the oldest selected quote
DELAY_WARNING = (
    "Non-OPRA option quotes are not real-time (indicative data is delayed about 15 minutes). "
    "Subscribe to OPRA real-time data for live quotes."
)


def sync_default(market_status):
    return market_status == "open"


def environment():
    return "PAPER" if is_paper_trading() else "LIVE"


def money(value):
    return "Unlimited" if value == inf else f"${value:,.2f}"


def load_snapshot(provider, symbol, today):
    quote = provider.get_stock_latest_quote(symbol)
    if not 0 < quote["bid_price"] <= quote["ask_price"]:
        raise ValueError("Underlying needs a positive, uncrossed two-sided quote.")
    spot = (quote["ask_price"] + quote["bid_price"]) / 2
    chain = provider.get_options_chain(
        symbol, expiration_gte=today + timedelta(days=1), expiration_lte=today + timedelta(days=90),
        strike_gte=.75 * spot, strike_lte=1.25 * spot, root_symbol=symbol,
    )
    if chain.empty:
        raise ValueError(f"No option snapshots for {symbol} within 1–90 days and ±25% of spot.")
    if chain.duplicated(["expiration_date", "option_type", "strike_price"]).any():
        raise ValueError(f"Ambiguous option chain for root {symbol}: duplicate expiry/type/strike.")
    chain["mid"] = (chain.bid_price + chain.ask_price) / 2
    chain["quote_timestamp"] = pd.to_datetime(chain.quote_timestamp, utc=True)
    return quote, spot, chain


@st.cache_data(ttl=3600, show_spinner=False)
def realised_vol(_provider, symbol, profile, today):
    data = _provider.get_stock_bars(symbol, start=now_et() - timedelta(days=120))
    if data.empty:
        raise ValueError(f"No daily bars for {symbol}.")
    closes = data.loc[data.index.date < today, "close"].sort_index()
    window = closes.tail(61)
    if len(window) < 61 or not (np.isfinite(window) & (window > 0)).all():
        raise ValueError(f"{symbol} needs 61 completed daily bars with positive finite closes "
                         "for 20- and 60-day realised volatility.")
    changes = np.log(window).diff()
    return {d: changes.tail(d).std() * np.sqrt(252) for d in (20, 60)}


@st.cache_data(ttl=86400, show_spinner=False)
def penny_program(_provider, symbol):
    return _provider.option_penny_program(symbol)


def limit_tick(underlying, premium, penny):
    if underlying in {"SPY", "QQQ", "IWM"}:
        return .01
    if penny:
        return .01 if abs(premium) < 3 else .05
    return .05 if abs(premium) < 3 else .10


def checked_limit(limit, tick, legs, mid, natural):
    if not isfinite(limit):
        raise ValueError("The net limit must be finite.")
    rounded = round(limit, 2)
    if abs(rounded - limit) > 1e-9 or Decimal(str(rounded)) % Decimal(str(tick)):
        raise ValueError("The net limit must be a multiple of the permitted tick.")
    if all(leg.qty > 0 for leg in legs) and rounded <= 0:
        raise ValueError("An all-buy order requires a positive debit.")
    if all(leg.qty < 0 for leg in legs) and rounded >= 0:
        raise ValueError("An all-sell order requires a negative credit.")
    if len({leg.qty > 0 for leg in legs}) == 2:
        if (mid > 1e-9 and rounded < 0) or (natural < -1e-9 and rounded > 0):
            raise ValueError("The limit switches the quoted package between credit and debit.")
        if rounded > natural + 1e-9:
            raise ValueError("The limit is worse than the natural package price.")
    return rounded


def surface(chain, spot, rv):
    records = []
    for expiry, rows in chain.groupby("expiration_date", sort=True):
        calls, puts = (rows[rows.option_type == r].set_index("strike_price") for r in "CP")
        strikes = calls.index.intersection(puts.index)
        record = {"Expiry": expiry}
        if len(strikes):
            strike = min(strikes, key=lambda k: abs(k - spot))
            c, p = calls.loc[strike], puts.loc[strike]
            iv = (c.implied_volatility + p.implied_volatility) / 2
            record.update({"ATM strike": strike, "ATM IV (%)": iv * 100,
                           "Straddle move ($)": c.mid + p.mid})
            for days, vol in rv.items():
                record[f"IV/RV {days}d"] = iv / vol if vol > 0 else np.nan
        wings = []
        for side in (puts, calls):
            data = side.dropna(subset=["delta", "implied_volatility"])
            by_delta = data.assign(abs_delta=data.delta.abs()).groupby("abs_delta")
            iv = by_delta.implied_volatility.mean().sort_index()
            wings.append(np.interp(.25, iv.index, iv, left=np.nan, right=np.nan)
                         if len(iv) else np.nan)
        record["25Δ put − call (pts)"] = 100 * (wings[0] - wings[1])
        records.append(record)
    return pd.DataFrame(records)


def show_chain(chain, spot, key):
    dates = sorted(chain.expiration_date.unique())
    index = min(range(len(dates)), key=lambda i: abs((dates[i] - now_et().date()).days - 30))
    expiry = st.selectbox("Chain expiry", dates, index=index, key=f"{key}-chain")
    rows = chain[chain.expiration_date == expiry]
    fields = ["bid_price", "ask_price", "delta", "implied_volatility"]
    calls, puts = (rows[rows.option_type == side].set_index("strike_price")[fields]
                   for side in "CP")
    table = calls.add_prefix("Call ").join(puts.add_prefix("Put "), how="outer")
    table.index.name = "Strike"
    near = table.index.to_series().sub(spot).abs().nsmallest(21).index
    st.dataframe(table.loc[near].sort_index().reset_index()[
        [*calls.add_prefix("Call ").columns, "Strike", *puts.add_prefix("Put ").columns]
    ], hide_index=True)


def leg_choice(column, label, choices, initial, key):
    # Seed the widget with the target once. A quote tick can change the suggested
    # delta strike or the list of quotes without invalidating the trader's selection.
    current = st.session_state.get(key)
    st.session_state[key] = current if current in choices else initial
    return column.selectbox(label, choices, index=None, key=key)


def leg_inputs(chain, strategy, defaults, key, spot):
    legs, selected = [], []
    for i, target in enumerate(CATALOGUE[strategy].legs):
        prefix = f"{key}-{strategy}-{i}-{'auto' if defaults else 'manual'}"
        rows = chain[chain.option_type == target.right]
        if rows.empty:
            raise ValueError(f"No {target.right} contracts available.")
        default = rows.loc[rows.symbol == defaults[i]].iloc[0] if defaults else None
        dates = sorted(rows.expiration_date.unique())
        side = "Buy" if target.quantity > 0 else "Sell"
        st.markdown(f"**{side} {'call' if target.right == 'C' else 'put'}**")
        col1, col2, col3 = st.columns(3)
        initial_date = default.expiration_date if defaults else dates[0]
        expiry = leg_choice(col1, "Expiry", dates, initial_date, prefix + "-expiry")
        eligible = rows[rows.expiration_date == expiry].set_index("strike_price", drop=False)
        strikes = sorted(eligible.index)
        reference = default.strike_price if defaults else spot
        closest = min(strikes, key=lambda k: abs(k - reference))
        strike = leg_choice(col2, "Strike", strikes, closest, f"{prefix}-{expiry}-strike")
        qty = col3.number_input("Contracts", min_value=1, value=abs(target.quantity),
                                key=prefix + "-qty")
        selected.append(eligible.loc[strike])
        legs.append(Leg.from_row(selected[-1], qty if target.quantity > 0 else -qty))
    return legs, pd.DataFrame(selected)


def show_liquidity(rows, legs, feed, now):
    report = []
    for (_, row), leg in zip(rows.iterrows(), legs):
        age = (now - row.quote_timestamp).total_seconds()
        spread = (leg.ask - leg.bid) / leg.mid if leg.mid > 0 else np.nan
        issues = []
        if feed != "opra":
            issues.append("delayed feed")
        if not isfinite(age) or age < 0 or age > OPRA_MAX_AGE:
            issues.append("missing, future or stale timestamp")
        if leg.bid == 0:
            issues.append("zero bid")
        if not isfinite(spread) or spread > .10:
            issues.append("wide or missing spread")
        size = row.ask_size if leg.qty > 0 else row.bid_size
        if pd.isna(size) or size < abs(leg.qty):
            issues.append("insufficient displayed size")
        if issues:
            st.warning(f"{leg.symbol} · {', '.join(issues)}")
        report.append({"Contract": leg.symbol, "Qty": leg.qty, "Bid": leg.bid, "Ask": leg.ask,
                       "Spread (%)": 100 * spread, "Age (s)": age, "Bid size": row.bid_size,
                       "Ask size": row.ask_size, "As of (UTC)": row.quote_timestamp})
    st.dataframe(pd.DataFrame(report), hide_index=True)


@dataclass(frozen=True)
class Ticket:
    key: str
    symbol: str
    environment: str
    feed: str | None
    legs: tuple
    limit: float  # signed dollars per reduced broker package
    packages: int
    shares: int
    loss: float
    as_of: str


def verify_shares(engine, ticket):
    if ticket.shares:
        positions = engine.api.get_all_positions()
        held = next((p for p in positions if p.symbol == ticket.symbol), None)
        if (held is None or held.side != "long" or held.qty_available is None
                or float(held.qty_available) < ticket.shares):
            raise ValueError(f"This ticket requires {ticket.shares} available long "
                             f"{ticket.symbol} shares.")


def quote_age(ticket):
    return (pd.Timestamp.now(tz="UTC") - pd.Timestamp(ticket.as_of)).total_seconds()


def stale_preview(ticket):
    return ticket.feed == "opra" and not 0 <= quote_age(ticket) <= OPRA_MAX_AGE


def submit_ticket(engine, ticket):
    if engine.paper_trading != (ticket.environment == "PAPER"):
        raise ValueError("Account environment changed. Prepare a new preview.")
    verify_shares(engine, ticket)
    if stale_preview(ticket):
        raise ValueError("OPRA quotes expired. Refresh the chain and prepare a new preview.")
    if len(ticket.legs) == 1:
        leg, = ticket.legs
        return engine.place_limit_order(leg.symbol, ticket.packages, abs(ticket.limit),
                                        side="buy" if leg.qty > 0 else "sell", full_response=True,
                                        client_order_id=ticket.key)
    ratio = gcd(*(abs(leg.qty) for leg in ticket.legs))
    requests = [OptionLegRequest(symbol=leg.symbol, ratio_qty=abs(leg.qty) // ratio,
                                 side="buy" if leg.qty > 0 else "sell",
                                 position_intent="buy_to_open" if leg.qty > 0 else "sell_to_open")
                for leg in ticket.legs]
    return engine.submit_mleg_limit_order(requests, qty=ticket.packages, limit_price=ticket.limit,
                                          full_response=True, client_order_id=ticket.key)


def confirm_ticket(ticket):
    st.subheader(f"{ticket.environment} order preview")
    if ticket.feed != "opra":
        st.warning(DELAY_WARNING)
    st.caption(f"{str(ticket.feed).upper()} · oldest leg {ticket.as_of} · "
               f"age {quote_age(ticket):.0f}s")
    st.table([{"Contract": leg.symbol, "Ratio": abs(leg.qty) // ticket.packages,
               "Total qty": abs(leg.qty),
               "Side": "Buy" if leg.qty > 0 else "Sell"} for leg in ticket.legs])
    side = "credit" if ticket.limit < 0 else "debit" if ticket.limit > 0 else "even"
    st.write(f"{ticket.packages} package(s) at {abs(ticket.limit):.2f} {side} · "
             f"Maximum loss at limit {money(ticket.loss)}")
    if ticket.shares:
        st.write(f"Includes exposure from {ticket.shares} existing shares. Only options route.")
    if st.button("Back to chain"):
        del st.session_state.desk_ticket
        st.rerun()
    authorized = st.checkbox(f"Confirm this {ticket.environment} limit order", key=ticket.key)
    if ticket.feed != "opra":
        delayed = st.checkbox("I acknowledge the delayed quotes", key=ticket.key + "-delay")
        authorized = authorized and delayed
    expired = stale_preview(ticket)
    if expired:
        st.warning(f"OPRA quotes must be within {OPRA_MAX_AGE}s. Refresh and preview again.")

    def submit_preview():
        state = st.session_state
        if state.get("desk_ticket") != ticket or not state.get(ticket.key):
            return
        if ticket.feed != "opra" and not state.get(ticket.key + "-delay"):
            return
        del state.desk_ticket
        try:
            st.session_state.desk_receipt = ("Broker response", submit_ticket(
                TradingOptionEngine(), ticket
            ))
        except Exception as exc:
            st.session_state.desk_receipt = ("Broker / order error", str(exc))

    st.button("Submit order", disabled=not authorized or expired, on_click=submit_preview)
    if ticket.feed == "opra" and not expired:
        @st.fragment(run_every=OPRA_INTERVAL)
        def expire_preview():
            if stale_preview(ticket):
                st.rerun()

        expire_preview()


def show_analysis(result, greeks, calendar):
    cols = st.columns(4)
    for col, name, value in zip(cols, ("Natural", "Mid", "Maximum profit", "Maximum loss"),
                                (result.natural, result.mid, result.max_profit, result.max_loss)):
        if name in {"Natural", "Mid"}:
            col.metric(name, f"{abs(value):.2f} {'Cr' if value < 0 else 'Dr'}")
        else:
            col.metric(name, money(value))
    roots = ", ".join(f"{k:.2f}" for k in result.roots)
    st.write(f"Breakevens ($) · {roots or 'none'}")
    for lower, upper in result.flat_zeros:
        st.write(f"Zero P/L throughout {lower:.2f} to {upper:.2f}")
    st.write(f"Expected P/L {money(result.expected)} · Probability of profit "
             f"{result.probability:.1%} · Capital estimate {money(result.capital)}")
    if calendar:
        st.caption("Calendar extrema and breakevens assume fixed residual IV at front expiry.")
    st.caption("Capital uses funded stock or put collateral, maximum loss for spreads, and "
               "estimated margin for uncovered shorts. Paired short calls and puts share margin. "
               "Mixed-ticket estimates price purchases at the ask. Broker requirements can vary.")
    st.dataframe(pd.DataFrame([greeks]).rename(columns={
        "delta": "Delta (shares)", "gamma": "Gamma (shares/$)",
        "theta": "Theta ($/day)", "vega": "Vega ($/vol point)",
    }), hide_index=True)
    fig = px.line(result.curve, x="Spot", y="P/L ($)", color_discrete_sequence=["#237f80"])
    fig.add_hline(y=0, line_color="#183448")
    fig.update_layout(title="Front expiry · back leg marked at fixed IV" if calendar
                      else "Expiry P/L at the natural price", font_color="#183448")
    st.plotly_chart(fig, width="stretch")


def price_package(provider, chain, symbol, strategy, spot, today, feed):
    template = CATALOGUE[strategy]
    auto = st.checkbox("Use delta and DTE targets", value=True)
    defaults = select_legs(chain, strategy, spot, today) if auto else None
    legs, rows = leg_inputs(chain, strategy, defaults, symbol, spot)
    show_liquidity(rows, legs, feed, pd.Timestamp.now(tz="UTC"))
    calendar = "calendar" in strategy
    if calendar and legs[1].expiry <= legs[0].expiry:
        raise ValueError("Choose a back expiry later than the short leg.")
    if not calendar and len({leg.expiry for leg in legs}) > 1:
        raise ValueError("Use a shared expiry for this structure or choose a calendar.")
    stock = template.stock * max(abs(leg.qty) for leg in legs)
    key = f"{symbol}-{strategy}"
    mu = st.number_input("Annual log-return drift (%)", value=0., key=key + "-mu") / 100
    vol = st.number_input("Forecast volatility override (%)", min_value=.01, value=None,
                          key=key + "-sigma")
    sigma = None if vol is None else vol / 100
    st.caption("Forecast uses quantity-weighted leg IV by default. Zero carry, fees and dividends. "
               "Stock exposure starts at the current midpoint.")
    result = evaluate(legs, spot, today, stock, mu, sigma)
    greeks = position_greeks(rows, [leg.qty for leg in legs], stock)
    show_analysis(result, greeks, calendar)
    ratio = gcd(*(abs(leg.qty) for leg in legs))
    single = len(legs) == 1
    penny = penny_program(provider, legs[0].symbol) if single else None
    tick = limit_tick(symbol, result.mid / ratio, penny) if single else .01
    rounded = (Decimal(str(result.mid / ratio)) / Decimal(str(tick))).quantize(
        Decimal("1"), rounding=ROUND_HALF_UP
    ) * Decimal(str(tick))
    signature = ",".join(f"{leg.symbol}:{leg.qty}" for leg in legs)
    limit_key = f"{key}-{signature}-lim"
    state = st.session_state
    # Streamlit deletes widgets omitted on a failed quote refresh. Keep the active
    # package's draft until a different package is priced or the trader clears it.
    draft = state.get("desk_limit_draft")
    if limit_key not in state and draft and draft[0] == limit_key:
        state[limit_key] = draft[1]
    override = st.number_input("Net limit override (+ debit / − credit)", value=None, step=.01,
                               placeholder="Default: rounded net mid", key=limit_key)
    state.desk_limit_draft = (limit_key, override)
    limit = float(rounded) if override is None else override
    st.caption(f"Limit per broker package {limit:+.2f} · {ratio} package(s)")
    if st.button("Preview order", key="desk-preview"):
        allowed = limit_tick(symbol, limit, penny) if single else tick
        limit = checked_limit(limit, allowed, legs, result.mid / ratio, result.natural / ratio)
        priced = evaluate(legs, spot, today, stock, mu, sigma, limit=limit * ratio)
        if priced.max_profit <= 0:
            raise ValueError(f"Best-case P/L at this limit is {money(priced.max_profit)}.")
        if feed == "opra" and (rows.quote_timestamp.isna().any()
                               or rows.quote_timestamp.max() > pd.Timestamp.now(tz="UTC")):
            raise ValueError("OPRA preview requires valid quote timestamps on all selected legs.")
        ticket = Ticket(str(uuid4()), symbol, environment(), feed, tuple(legs), limit, ratio,
                        stock * 100, priced.max_loss, str(rows.quote_timestamp.min()))
        if stock:
            verify_shares(TradingOptionEngine(), ticket)
        st.session_state.desk_ticket = ticket
        st.rerun()


def schedule_quote_sync(state, interval):
    # A full app run installs the widget-free fragment. Only its subsequent
    # timer callbacks can request a new snapshot.
    installing = True

    @st.fragment(run_every=interval)
    def sync_timer():
        if not installing and monotonic() - state.desk_fetched_at >= interval:
            state.desk_tick = True
            st.rerun()

    sync_timer()
    installing = False


class OptionsViewsMixin:
    def render_options_desk(self):
        st.header("Options Desk")
        state = st.session_state
        if "desk_ticket" in state:
            confirm_ticket(state.desk_ticket)
            return
        if "desk_sync" not in state:
            state.desk_sync = sync_default(get_market_status())
        # Persist the preference separately from widget cleanup when navigating away.
        st.toggle("Live sync", value=state.desk_sync, key="desk_toggle",
                  on_change=_store_sync)
        symbol = st.text_input("Underlying", "SPY").strip().upper()
        strategy = st.selectbox("Strategy", list(CATALOGUE))
        st.info(CATALOGUE[strategy].hint)
        try:
            if "desk_provider" not in state:
                state.desk_provider = AlpacaDataProvider()
            provider = state.desk_provider
            feed = provider.options_feed
            if feed != "opra":
                st.warning(DELAY_WARNING)
            interval = OPRA_INTERVAL if feed == "opra" else INDICATIVE_INTERVAL

            if state.desk_sync:
                schedule_quote_sync(state, interval)

            @st.fragment
            def pricing():
                try:
                    self._render_pricing(provider, symbol, strategy, feed)
                except Exception as exc:
                    st.error(str(exc))

            pricing()
        except Exception as exc:
            st.error(str(exc))

    def _render_pricing(self, provider, symbol, strategy, feed):
        state = st.session_state
        if "desk_ticket" in state:
            return
        preview = state.get("desk-preview")
        if preview:
            state.pop("desk_receipt", None)
        elif "desk_receipt" in state:
            label, value = state.desk_receipt
            st.subheader(label)
            if label == "Broker response":
                st.json(value)
            else:
                st.code(value, language=None)
        today = now_et().date()
        refresh = st.button("Refresh now")
        tick = state.pop("desk_tick", False)
        key = (symbol, today, feed)
        changed = state.get("desk_source") != key
        if preview and changed:
            raise ValueError("The quote source or trading date changed. Refresh and preview again.")
        if not preview and (refresh or changed or (state.desk_sync and tick)):
            state.desk_fetched_at = monotonic()
            state.desk_snapshot = load_snapshot(provider, symbol, today)
            state.desk_source = key
        quote, spot, chain = state.desk_snapshot
        stamp = chain.quote_timestamp.max()
        age = (pd.Timestamp.now(tz="UTC") - stamp).total_seconds()
        gap = (pd.Timestamp(quote["timestamp"]) - stamp).total_seconds()
        st.caption(f"{str(feed).upper()} · newest quote {stamp} · age {age:.0f}s · "
                   f"spot minus newest option timestamp {gap:+.0f}s · "
                   f"{symbol} {spot:.2f} ({quote['feed_type']} as of {quote['timestamp']})")
        source = st.selectbox("IV and Greeks source", ["Feed snapshot", "Model from quote mids"])
        if source == "Model from quote mids":
            if feed != "opra":
                st.warning("Model IV and Greeks combine the current stock quote with delayed "
                           "option mids. A move between timestamps can distort both.")
            chain = model_chain(chain, spot, today)
            st.caption("European model with zero interest and dividends. "
                       "Blank IVs have no midpoint solution within model bounds.")
        show_chain(chain, spot, symbol)
        rv = realised_vol(provider, symbol, feed, today)
        st.write(f"Annualised realised volatility · 20 days {rv[20]:.1%} · 60 days {rv[60]:.1%}")
        st.dataframe(surface(chain, spot, rv), hide_index=True)
        price_package(provider, chain, symbol, strategy, spot, today, feed)


def _store_sync():
    st.session_state.desk_sync = st.session_state.desk_toggle
