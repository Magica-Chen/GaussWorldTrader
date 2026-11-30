"""Desk analytics and order flow against the book's two-expiry, zero-carry chain."""
from dataclasses import replace
from datetime import date, timedelta
from math import inf
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest
from scipy.stats import lognorm

from src.analysis.option_greeks import bs_greeks
from src.analysis.option_strategies import CATALOGUE, Leg, evaluate, select_legs
from src.data.alpaca_provider import AlpacaDataProvider
from src.ui.options_views import Ticket, submit_ticket, sync_default

TODAY = date(2026, 11, 27)


def illustrative_chain(today=TODAY):
    strikes = range(80, 121, 5)
    mids = {30: (20.27, 15.66, 11.43, 7.75, 4.80, 2.66, 1.28, .52, .18),
            60: (20.74, 16.40, 12.45, 9.00, 6.14, 3.91, 2.30, 1.22, .58)}
    records = []
    for dte, prices in mids.items():
        for k, c in zip(strikes, prices):
            iv = .42 - (k - 100) * .003 if dte == 30 else .38 - (k - 100) * .0025
            half = .06 if k % 10 == 0 else .05
            for right, mid in (("C", c), ("P", c + k - 100)):
                kind = "call" if right == "C" else "put"
                greeks = bs_greeks(100, k, dte / 365, 0, iv, kind)
                greeks["theta"] /= 365
                greeks["vega"] /= 100
                records.append(dict(symbol=f"{dte}{right}{k}", option_type=right, strike_price=k,
                                    expiration_date=today + timedelta(days=dte),
                                    bid_price=round(mid - half, 2), ask_price=round(mid + half, 2),
                                    implied_volatility=iv, bid_size=10, ask_size=10, mid=mid,
                                    quote_timestamp=pd.Timestamp.now(tz="UTC"), **greeks))
    return pd.DataFrame(records)


# Leg order follows the editable templates. Dollar extrema and spot breakevens include spread.
CASES = {
    "Long call": ([105], 271, inf, 271, [107.71]),
    "Long put": ([95], 280, 9220, 280, [92.20]),
    "Bull call spread": ([100, 110], 364, 636, 364, [103.64]),
    "Bear put spread": ([100, 90], 349, 651, 349, [96.51]),
    "Bull put spread": ([100, 90], -325, 325, 675, [96.75]),
    "Bear call spread": ([100, 110], -340, 340, 660, [103.40]),
    "Long straddle": ([100, 100], 972, inf, 972, [90.28, 109.72]),
    "Short straddle": ([100, 100], -948, 948, inf, [90.52, 109.48]),
    "Long strangle": ([90, 110], 283, inf, 283, [87.17, 112.83]),
    "Short strangle": ([90, 110], -259, 259, inf, [87.41, 112.59]),
    "Iron condor": ([90, 80, 110, 120], -202, 202, 798, [87.98, 112.02]),
    "Iron butterfly": ([100, 100, 110, 90], -665, 665, 335, [93.35, 106.65]),
    "Long call butterfly": ([100, 90, 110], 335, 665, 335, [93.35, 106.65]),
    "Long put butterfly": ([100, 90, 110], 335, 665, 335, [93.35, 106.65]),
    "Call calendar": ([100, 100], 146, 288.403317, 146, [92.5132714, 108.6443130]),
    "Put calendar": ([100, 100], 146, 288.403317, 146, [92.5132714, 108.6443130]),
    "Collar": ([90, 110], 27, 973, 1027, [100.27]),
    "Risk reversal": ([90, 110], -3, inf, 8997, [89.97]),
    "Call backspread": ([100, 110], -206, inf, 794, [102.06, 117.94]),
    "Covered call": ([110], -122, 1122, 9878, [98.78]),
    "Cash-secured put": ([100], -474, 474, 9526, [95.26]),
    "Protective put": ([90], 149, inf, 1149, [101.49]),
}


@pytest.mark.parametrize("name", CATALOGUE)
def test_book_payoffs(name):
    chain = illustrative_chain().set_index("symbol", drop=False)
    strikes, cost, profit, loss, roots = CASES[name]
    template = CATALOGUE[name]
    legs = [Leg.from_row(chain.loc[f"{60 if t.back else 30}{t.right}{k}"], t.quantity)
            for t, k in zip(template.legs, strikes)]
    result = evaluate(legs, 100, TODAY, template.stock, sigma=.42)
    assert result.natural * 100 == pytest.approx(cost)
    assert result.mid < result.natural
    assert result.max_profit == pytest.approx(profit)
    assert result.max_loss == pytest.approx(loss)
    assert result.roots == pytest.approx(roots)
    assert result.capital >= 0 and np.isfinite(result.capital)
    # Independent equal-probability integration checks both forecast metrics.
    draws = lognorm.ppf((np.arange(20000) + .5) / 20000, .42 * np.sqrt(30 / 365), scale=100)
    cash = template.stock * (draws - 100) - cost / 100
    for leg in legs:
        tau = (leg.expiry - TODAY).days - 30
        if tau:
            from scipy.special import ndtr

            vol = leg.iv * np.sqrt(tau / 365)
            d = np.log(draws / leg.strike) / vol + vol / 2
            value = draws * ndtr(d) - leg.strike * ndtr(d - vol)
            if leg.right == "P":
                value += leg.strike - draws
        else:
            sign = 1 if leg.right == "C" else -1
            value = np.maximum(0, sign * (draws - leg.strike))
        cash += leg.qty * value
    assert result.expected == pytest.approx(cash.mean() * 100, abs=.08)
    assert result.probability == pytest.approx(np.mean(cash > 0), abs=.0001)
    assert np.interp(100, result.curve.Spot, result.curve["P/L ($)"]) == pytest.approx(
        100 * (sum(leg.qty * leg.value(100, (leg.expiry - TODAY).days / 365 - 30 / 365)
                   for leg in legs) - cost / 100)
    )


@pytest.mark.parametrize("strategy", CATALOGUE)
def test_selection(strategy):
    chain = illustrative_chain()
    symbols = select_legs(chain, strategy, 100, TODAY)
    assert len(set(symbols)) == len(CATALOGUE[strategy].legs)
    if strategy == "Bull call spread":
        assert symbols == ["30C100", "30C110"]
    if "calendar" in strategy:
        assert symbols[0][2:] == symbols[1][2:]
        assert symbols[-1].startswith("60")
    if "butterfly" in strategy:
        strikes = chain.set_index("symbol").loc[symbols, "strike_price"]
        assert (strikes.iloc[-1] + strikes.iloc[-2]) / 2 == strikes.iloc[0]


def test_condor_chooses_best_common_wing_width():
    chain = pd.DataFrame([
        ("P", 691, -.22), ("P", 673, -.18), ("P", 661, -.11), ("P", 642, -.08),
        ("C", 758, .22), ("C", 776, .08), ("C", 788, .06), ("C", 807, .01),
    ], columns=["option_type", "strike_price", "delta"])
    chain["symbol"] = chain.option_type + chain.strike_price.astype(str)
    chain = chain.assign(expiration_date=TODAY + timedelta(days=30), implied_volatility=.2,
                         bid_price=1., ask_price=1.05)
    # Independent delta targets give widths 49 and 18. The best joint fit is 30.
    assert select_legs(chain, "Iron condor", 725, TODAY) == ["P691", "P661", "C758", "C788"]

    sparse = chain[chain.symbol.isin(["P691", "P642", "C758", "C776"])]
    with pytest.raises(ValueError, match="equal-width"):
        select_legs(sparse, "Iron condor", 725, TODAY)


def test_sync_default():
    assert sync_default("open")
    assert not any(sync_default(status) for status in ["closed", "pre-market", "post-market"])


@pytest.mark.parametrize(("profile", "feed"), [("FREE_DELAYED", "indicative"),
                                              ("SUBSCRIBED_REALTIME", "opra")])
def test_chain_request(profile, feed):
    provider = AlpacaDataProvider.__new__(AlpacaDataProvider)
    provider.settings = SimpleNamespace(session_runtime=SimpleNamespace(data_profile=profile))
    client = provider.option_historical_client = Mock()
    snapshot = SimpleNamespace(latest_quote=None, latest_trade=None, greeks=None)
    client.get_option_chain.return_value = dict.fromkeys(
        ["XYZ261218C00100000", "XYZW261218C00100000"], snapshot
    )
    frame = provider.get_options_chain("XYZ", expiration_gte=TODAY, expiration_lte=TODAY,
                                       strike_gte=90, strike_lte=110, option_type="call",
                                       root_symbol="XYZ")
    request, = client.get_option_chain.call_args.args
    assert request.feed == frame.attrs["feed"] == feed
    assert request.root_symbol == "XYZ"
    assert list(frame.symbol) == ["XYZ261218C00100000"]
    assert (request.type, request.strike_price_gte, request.strike_price_lte) == ("call", 90, 110)
    assert request.expiration_date_gte == request.expiration_date_lte == TODAY
    assert frame[["bid_price", "ask_size", "quote_timestamp", "delta"]].isna().all().all()


def test_submit_routes_only_previewed_contracts_and_rechecks_stock():
    row = illustrative_chain().query("symbol == '30C110'").iloc[0]
    short = Leg.from_row(row, -2)
    ticket = Ticket("preview", "XYZ", "PAPER", "opra", (short,), -1.28, 2, 200, 9878,
                    str(pd.Timestamp.now(tz="UTC")))
    engine = Mock(paper_trading=True)
    engine.api.get_all_positions.return_value = [SimpleNamespace(
        symbol="XYZ", side="long", qty_available="199"
    )]
    with pytest.raises(ValueError, match="200 available"):
        submit_ticket(engine, ticket)
    engine.place_limit_order.assert_not_called()
    engine.api.get_all_positions.return_value[0].qty_available = "200"
    submit_ticket(engine, ticket)
    engine.place_limit_order.assert_called_once_with(short.symbol, 2, 1.28, side="sell",
                                                    full_response=True, client_order_id=ticket.key)
    other = replace(short, symbol="30C120", strike=120, qty=4)
    submit_ticket(engine, replace(ticket, legs=(short, other), shares=0, limit=-.92))
    args, kwargs = engine.submit_mleg_limit_order.call_args
    assert kwargs == {"qty": 2, "limit_price": -.92, "full_response": True,
                      "client_order_id": ticket.key}
    assert [(r.ratio_qty, r.position_intent) for r in args[0]] == [
        (1, "sell_to_open"), (2, "buy_to_open")
    ]
    with pytest.raises(ValueError, match="environment changed"):
        submit_ticket(engine, replace(ticket, environment="LIVE"))


@pytest.fixture
def desk_app(monkeypatch):
    from streamlit.testing.v1 import AppTest
    from src.ui import options_views as ui

    today = ui.now_et().date()
    provider = Mock()
    provider.get_stock_latest_quote.return_value = {
        "bid_price": 99.99, "ask_price": 100.01, "feed_type": "iex",
        "timestamp": pd.Timestamp.now(tz="UTC"),
    }
    provider.option_penny_program.return_value = True
    provider.get_options_chain.return_value = illustrative_chain(today)
    dates = pd.bdate_range(end=today - timedelta(days=1), periods=75)
    provider.get_stock_bars.return_value = pd.DataFrame(
        {"close": 100 + np.sin(np.arange(len(dates)))}, index=dates
    )
    engine = Mock(paper_trading=True)
    engine.place_limit_order.return_value = {"id": "offline-fixture"}
    monkeypatch.setattr(ui, "TradingOptionEngine", lambda: engine)
    monkeypatch.setattr(ui, "AlpacaDataProvider", lambda: provider)
    monkeypatch.setattr(ui, "environment", lambda: "PAPER")
    def start(feed, market, chain=None):
        provider.options_feed = feed
        if chain is not None:
            provider.get_options_chain.return_value = chain
        monkeypatch.setattr(ui, "get_market_status", lambda: market)
        app = AppTest.from_string(
            "from src.ui.options_views import OptionsViewsMixin\n"
            "OptionsViewsMixin().render_options_desk()"
        ).run(timeout=20)
        assert not app.exception and not app.error
        return app, provider, engine
    return start


@pytest.mark.parametrize("feed", ["indicative", None])
def test_desk_confirmation_freezes_quotes_and_requires_acknowledgment(desk_app, feed):
    from src.ui import options_views as ui

    app, provider, engine = desk_app(feed, "closed")

    def button(label):
        return next(b for b in app.button if b.label == label)

    assert not app.exception and not app.error
    assert ui.DELAY_WARNING in [w.value for w in app.warning]
    assert not app.toggle[0].value
    button("Refresh now").click().run()
    requests = provider.get_options_chain.call_count
    button("Preview order").click().run()
    assert button("Submit order").disabled
    app.checkbox[0].check().run()
    assert button("Submit order").disabled
    app.checkbox[1].check().run()
    assert not button("Submit order").disabled
    assert provider.get_options_chain.call_count == requests
    button("Submit order").click().run()
    assert not app.error and not app.exception
    assert app.session_state["desk_receipt"] == ("Broker response", {"id": "offline-fixture"})
    assert engine.place_limit_order.call_count == 1
    app.run()
    assert engine.place_limit_order.call_count == 1


def test_model_iv_greeks_and_zero_cost_band():
    from src.analysis.option_strategies import model_chain, position_greeks
    from src.ui.options_views import limit_tick, surface

    chain = illustrative_chain()
    marked = model_chain(chain, 100, TODAY)
    atm = marked[marked.symbol == "30C100"].iloc[0]
    assert atm.implied_volatility == pytest.approx(.42, abs=.001)
    rows = marked[marked.symbol.isin(["30C100", "30C110"])]
    greek = position_greeks(rows, [1, -1], 0)
    assert greek == pytest.approx(dict(delta=31.1, gamma=.71, theta=-2.58, vega=3.09), abs=.1)
    feed_rows = chain[chain.symbol.isin(["30C100", "30C110"])]
    assert position_greeks(feed_rows, [1, -1], 0) == pytest.approx(greek, abs=.1)
    assert surface(marked, 100, {20: .35, 60: .30}).iloc[0]["IV/RV 20d"] == pytest.approx(1.2,
                                                                                           abs=.01)
    assert limit_tick("XYZ", 4, True) == .05
    assert limit_tick("XYZ", 4, False) == .10
    assert limit_tick("SPY", 4, True) == .01
    put = Leg.from_row(chain[chain.symbol == "30P90"].iloc[0], -1)
    call = Leg.from_row(chain[chain.symbol == "30C110"].iloc[0], 1)
    even = evaluate([put, call], 100, TODAY, limit=0)
    assert even.flat_zeros == ((90, 110),)
    assert even.probability < .5


def test_right_tail_root_exactly_at_bracket_endpoint():
    call = Leg("call", "C", 100, TODAY + timedelta(days=30), 1, 4.74, 4.86, .42)
    result = evaluate([call], 100, TODAY, limit=100)
    assert result.roots == (200,)
    assert result.probability == pytest.approx(lognorm.sf(200, .42 * np.sqrt(30/365), scale=100))


def test_diagonal_zero_asymptote_has_profitable_right_tail():
    chain = illustrative_chain().set_index("symbol", drop=False)
    legs = [Leg.from_row(chain.loc["30C105"], -1), Leg.from_row(chain.loc["60C100"], 1)]
    result = evaluate(legs, 100, TODAY, sigma=.42, limit=5)
    root, = result.roots
    assert root < 105
    assert result.probability == pytest.approx(lognorm.sf(root, .42 * np.sqrt(30/365), scale=100))


@pytest.mark.parametrize(("right", "bought", "sold", "debit", "flat"), [
    ("C", 100.10, 102.30, 2.20, (102.30, inf)),
    ("P", 100.30, 100.00, .30, (0., 100.00)),
])
def test_decimal_strike_spread_at_width_has_no_profit(right, bought, sold, debit, flat):
    long = Leg("long", right, bought, TODAY + timedelta(days=30), 1, 2., 3., .15)
    short = replace(long, symbol="short", strike=sold, qty=-1)
    result = evaluate([long, short], 100, TODAY, limit=debit)
    assert result.probability == 0
    assert result.max_profit == 0
    assert result.flat_zeros == (flat,)


def test_decimal_strike_diagonal_has_one_root_and_a_profitable_tail():
    short = Leg("short", "C", 102.30, TODAY + timedelta(days=30), -1, 1., 2., .15)
    long = replace(short, symbol="long", strike=100.20, expiry=TODAY + timedelta(days=60), qty=1)
    result = evaluate([short, long], 100, TODAY, limit=2.10)
    root, = result.roots
    assert root == pytest.approx(100.9044, abs=.0001)
    assert result.probability == pytest.approx(lognorm.sf(root, .15 * np.sqrt(30/365), scale=100))


def test_negative_best_case_and_uncovered_margin_at_limit():
    chain = illustrative_chain().set_index("symbol", drop=False)
    c100 = Leg.from_row(chain.loc["30C100"], 1)
    c110 = Leg.from_row(chain.loc["30C110"], -1)
    result = evaluate([c100, c110], 100, TODAY, limit=11)
    assert result.max_profit == -100 and result.probability == 0

    p100 = Leg.from_row(chain.loc["30P100"], -1)
    short = replace(c100, qty=-1)
    assert evaluate([short, p100], 100, TODAY).capital == pytest.approx(2948)
    assert evaluate([short, p100], 100, TODAY, limit=-9.6).capital == pytest.approx(2960)
    assert evaluate([replace(short, qty=-2), p100], 100, TODAY).capital == pytest.approx(5422)
    # The larger standalone requirement includes premium, even when that
    # contract's percentage-of-underlying add-on is slightly smaller.
    put = replace(p100, strike=99, bid=6.5, ask=6.6)
    assert evaluate([short, put], 100, TODAY).capital == pytest.approx(3024)
    p90 = Leg.from_row(chain.loc["30P90"], -1)
    reversal = evaluate([replace(c110, qty=1), p90], 100, TODAY)
    assert reversal.capital == pytest.approx(100 * (10 + 1.34 + 1.37))
    assert reversal.max_loss == pytest.approx(8997)


@pytest.mark.parametrize("strategy", ["Short straddle", "Iron butterfly", "Call calendar",
                                      "Put calendar"])
def test_front_target_and_five_week_calendar_cycle(strategy):
    chain = illustrative_chain()
    front = chain[chain.expiration_date == TODAY + timedelta(days=30)].copy()
    back = chain[chain.expiration_date == TODAY + timedelta(days=60)].copy()
    front["expiration_date"] = TODAY + timedelta(days=28)
    back["expiration_date"] = TODAY + timedelta(days=63)
    monthly = pd.concat([front, back])
    picked = select_legs(monthly, strategy, 100, TODAY)
    assert picked[0].startswith("30")  # contract in the front monthly slice
    if "calendar" in strategy:
        assert picked[1].startswith("60")
    weekly = front.assign(expiration_date=TODAY + timedelta(days=19), symbol="W" + front.symbol)
    assert select_legs(pd.concat([monthly, weekly]), strategy, 100, TODAY)[0].startswith("W")


def test_fractional_butterfly_wings_and_longer_templates():
    chain = illustrative_chain().query("strike_price in [95, 100, 105]").copy()
    chain["strike_price"] = chain.strike_price.map({95: 1., 100: 1.15, 105: 1.30})
    assert select_legs(chain, "Iron butterfly", 1.15, TODAY) == [
        "30C100", "30P100", "30C105", "30P95"
    ]
    for name in ["Collar", "Risk reversal", "Call backspread", "Protective put"]:
        assert CATALOGUE[name].days == (30, 60)


def test_duplicate_chain_rows_rejected_before_any_desk_indexing():
    from src.ui.options_views import load_snapshot

    provider = Mock()
    provider.get_stock_latest_quote.return_value = dict(bid_price=99, ask_price=101)
    chain = illustrative_chain()
    provider.get_options_chain.return_value = pd.concat([chain, chain.iloc[:1]])
    with pytest.raises(ValueError, match="duplicate expiry/type/strike"):
        load_snapshot(provider, "XYZ", TODAY)
    assert provider.get_options_chain.call_args.kwargs["root_symbol"] == "XYZ"


@pytest.mark.parametrize("periods", [1, 61])
def test_rv_requires_completed_history(periods):
    from src.ui.options_views import realised_vol

    provider = Mock()
    provider.get_stock_bars.return_value = pd.DataFrame(
        {"close": np.arange(periods) + 1}, index=pd.bdate_range(end=TODAY, periods=periods)
    )
    with pytest.raises(ValueError, match="61 completed daily bars"):
        realised_vol.__wrapped__(provider, "IPO", "opra", TODAY)


@pytest.mark.parametrize(("price", "tick", "normalized"), [
    (2.66 + .01 * 3, .01, 2.69), (1.10 + .05, .05, 1.15), (2.689, .01, None),
    (1.16, .05, None), (float("nan"), .01, None), (inf, .01, None),
])
def test_limit_tick_validation(price, tick, normalized):
    from src.ui.options_views import checked_limit

    leg = SimpleNamespace(qty=1)
    if normalized is None:
        with pytest.raises(ValueError):
            checked_limit(price, tick, [leg], 2., 3.)
    else:
        assert checked_limit(price, tick, [leg], 2., 3.) == normalized


@pytest.mark.parametrize(("qty", "limit", "mid", "natural", "message"), [
    ([1, 1], -9.60, 9.60, 9.72, "all-buy"),
    ([-1, -1], 0, -9.60, -9.48, "all-sell"),
    ([-1, 1], 1.20, -1.43, -1.31, "switches"),
    ([-1, 1], -.01, .01, .03, "switches"),
    ([-1, 1], -1.20, -1.43, -1.31, "worse than"),
    ([-1, 1], .04, -.09, .03, "worse than"),
])
def test_order_sign_and_natural_price_guards(qty, limit, mid, natural, message):
    from src.ui.options_views import checked_limit

    with pytest.raises(ValueError, match=message):
        checked_limit(limit, .01, [SimpleNamespace(qty=n) for n in qty], mid, natural)


def test_mixed_limit_with_mid_at_zero_to_quote_precision():
    from src.ui.options_views import checked_limit

    legs = [SimpleNamespace(qty=-1), SimpleNamespace(qty=1)]
    mid = (.1 + .2) - .3
    assert checked_limit(-.01, .01, legs, mid, .03) == -.01


def _widget(widgets, label):
    return next(w for w in widgets if w.label.startswith(label))


@pytest.mark.parametrize("override", [None, .03])
def test_mixed_quote_crossing_zero_can_preview_mid_and_natural(desk_app, override):
    app, provider, _ = desk_app("indicative", "closed")
    chain = provider.get_options_chain.return_value
    chain.loc[chain.symbol == "30C110", ["bid_price", "ask_price"]] += .06
    _widget(app.button, "Refresh now").click().run()
    _widget(app.selectbox, "Strategy").set_value("Risk reversal").run()
    assert _widget(app.metric, "Mid").value == "0.09 Cr"
    assert _widget(app.metric, "Natural").value == "0.03 Dr"
    if override is not None:
        _widget(app.number_input, "Net limit override").set_value(override).run()
    _widget(app.button, "Preview order").click().run()
    assert not app.exception and not app.error
    assert app.session_state["desk_ticket"].limit == (-.09 if override is None else override)


def test_width_debit_cannot_preview_even_with_decimal_strikes(desk_app):
    from src.utils.timezone_utils import now_et

    chain = illustrative_chain(now_et().date())
    chain["strike_price"] = chain.strike_price.replace({100: 100.10, 110: 102.30})
    app, _, _ = desk_app("indicative", "closed", chain)
    _widget(app.selectbox, "Strategy").set_value("Bull call spread").run()
    _widget(app.number_input, "Net limit override").set_value(2.20).run()
    _widget(app.button, "Preview order").click().run()
    assert [e.value for e in app.error] == ["Best-case P/L at this limit is $0.00."]
    assert "desk_ticket" not in app.session_state


@pytest.mark.parametrize(("label", "value"), [
    ("Broker response", {"id": "previous-order"}), ("Broker / order error", "previous failure"),
])
def test_failed_preview_clears_receipt_in_pricing_fragment(desk_app, monkeypatch, label, value):
    from streamlit.runtime.scriptrunner import get_script_run_ctx
    from src.ui import options_views as ui

    app, _, _ = desk_app("indicative", "closed")
    fragments = {}
    subheader, button = ui.st.subheader, ui.st.button

    # AppTest reruns the full script. Record ownership to verify a fragment-only
    # rerun replaces both the prior receipt and the preview controls.
    def record(widget):
        def render(text, *args, **kwargs):
            fragments[text] = get_script_run_ctx().current_fragment_id
            return widget(text, *args, **kwargs)
        return render

    monkeypatch.setattr(ui.st, "subheader", record(subheader))
    monkeypatch.setattr(ui.st, "button", record(button))
    app.session_state["desk_receipt"] = (label, value)
    _widget(app.number_input, "Net limit override").set_value(-1.).run()
    assert label in [h.value for h in app.subheader]
    assert fragments[label] and fragments[label] == fragments["Preview order"]
    _widget(app.button, "Preview order").click().run()
    assert any("all-buy" in e.value for e in app.error)
    assert "desk_receipt" not in app.session_state
    assert label not in [h.value for h in app.subheader]


@pytest.mark.parametrize("override", [False, True])
def test_live_sync_preserves_displayed_price_on_preview(desk_app, override):
    app, provider, _ = desk_app("opra", "open")
    assert app.toggle[0].value
    chain = provider.get_options_chain.return_value
    original = _widget(app.metric, "Mid").value
    assert original == "2.66 Dr"
    provider.get_options_chain.return_value = chain.assign(
        ask_price=chain.ask_price + 1, bid_price=chain.bid_price + 1
    )
    app.session_state["desk_fetched_at"] = 0.  # past due, but this is a widget event
    _widget(app.number_input, "Annual log-return drift").set_value(7.).run()
    assert provider.get_options_chain.call_count == 1
    if override:
        _widget(app.number_input, "Net limit override").set_value(2.64).run()
        app.session_state["desk_tick"] = True  # timer has requested its next snapshot
        app.run()
        assert provider.get_options_chain.call_count == 2
        assert _widget(app.metric, "Mid").value == "3.66 Dr"
        assert _widget(app.number_input, "Net limit override").value == 2.64
    before_preview = provider.get_options_chain.call_count
    app.session_state["desk_receipt"] = ("Broker response", {"id": "previous-order"})
    app.session_state["desk_tick"] = True  # pending timer and preview share a rerun
    _widget(app.button, "Preview order").click().run()
    assert not app.error and not app.exception
    assert provider.get_options_chain.call_count == before_preview
    assert app.session_state["desk_ticket"].limit == (2.64 if override else 2.66)
    assert "desk_receipt" not in app.session_state


def test_limit_clears_on_leg_edit_and_source_changes_refetch(desk_app):
    app, provider, _ = desk_app("opra", "open")
    _widget(app.number_input, "Net limit override").set_value(2.64).run()
    _widget(app.selectbox, "Strike").set_value(110).run()
    assert _widget(app.number_input, "Net limit override").value is None
    assert provider.get_options_chain.call_count == 1
    _widget(app.button, "Refresh now").click().run()
    assert provider.get_options_chain.call_count == 2
    _widget(app.text_input, "Underlying").set_value("XYZ").run()
    assert provider.get_options_chain.call_count == 3
    assert provider.get_options_chain.call_args.kwargs["root_symbol"] == "XYZ"


def test_old_opra_preview_blocks_ui_and_submission(desk_app):
    from src.ui.options_views import OPRA_MAX_AGE

    app, provider, engine = desk_app("opra", "open")
    provider.get_options_chain.return_value["quote_timestamp"] = (
        pd.Timestamp.now(tz="UTC") - pd.Timedelta(seconds=OPRA_MAX_AGE + 5)
    )
    _widget(app.button, "Refresh now").click().run()
    _widget(app.button, "Preview order").click().run()
    ticket = app.session_state["desk_ticket"]
    assert _widget(app.button, "Submit order").disabled
    assert any("Refresh and preview again" in w.value for w in app.warning)
    with pytest.raises(ValueError, match="expired"):
        submit_ticket(engine, ticket)
    engine.place_limit_order.assert_not_called()


def test_delayed_model_displays_clock_difference(desk_app):
    app, provider, _ = desk_app("delayed", "closed")
    quotes = provider.get_options_chain.return_value
    provider.get_stock_latest_quote.return_value["timestamp"] = (
        quotes.quote_timestamp.max() + pd.Timedelta(minutes=15)
    )
    _widget(app.button, "Refresh now").click().run()
    _widget(app.selectbox, "IV and Greeks source").set_value("Model from quote mids").run()
    assert any("spot minus newest option timestamp +900s" in c.value for c in app.caption)
    assert any("between timestamps" in w.value for w in app.warning)


def test_even_preview_shows_ratios_and_total_quantity(desk_app):
    app, _, engine = desk_app("opra", "open")
    _widget(app.selectbox, "Strategy").set_value("Bull call spread").run()
    for qty in [n for n in app.number_input if n.label == "Contracts"]:
        qty.set_value(2)
    app.run()
    _widget(app.number_input, "Net limit override").set_value(0.).run()
    _widget(app.button, "Preview order").click().run()
    assert not app.exception and not [e.value for e in app.error]
    table = app.table[0].value
    assert list(table["Ratio"]) == [1, 1]
    assert list(table["Total qty"]) == [2, 2]
    assert any("2 package(s) at 0.00 even" in m.value for m in app.markdown)
    _widget(app.checkbox, "Confirm this").check().run()
    assert not _widget(app.button, "Submit order").disabled
    assert not app.exception and not app.error
    engine.submit_mleg_limit_order.assert_not_called()


def test_broker_requests_include_frozen_client_order_id():
    from src.trade.engine.option_engine import TradingOptionEngine

    engine = TradingOptionEngine.__new__(TradingOptionEngine)
    engine.paper_trading = True
    engine.validate_order = Mock()
    engine._submit_order = Mock()
    engine._build_order_dict = Mock(return_value={})
    engine._notify_order = Mock()
    engine.logger = Mock()
    leg = Leg("XYZ261218C00100000", "C", 100, TODAY + timedelta(days=30), 1, 4.74, 4.86, .42)
    ticket = Ticket("fixed-order-id", "XYZ", "PAPER", "opra", (leg,), 4.8, 1, 0, 480,
                    str(pd.Timestamp.now(tz="UTC")))
    submit_ticket(engine, ticket)
    assert engine._submit_order.call_args.args[0].client_order_id == ticket.key
    short = replace(leg, symbol="XYZ261218C00110000", strike=110, qty=-1)
    engine._submit_order.return_value.legs = []
    submit_ticket(engine, replace(ticket, legs=(leg, short), limit=3.52))
    assert engine._submit_order.call_args.args[0].client_order_id == ticket.key


def test_sync_timer_only_requests_a_due_tick(monkeypatch):
    from src.ui import options_views as ui

    state = SimpleNamespace(desk_fetched_at=80., desk_tick=False)
    callbacks = []
    def register_timer(*, run_every):
        assert run_every == 5
        def register(callback):
            callbacks.append(callback)
            return callback
        return register

    clock = Mock(return_value=100.)
    rerun = Mock()
    monkeypatch.setattr(ui.st, "fragment", register_timer)
    monkeypatch.setattr(ui.st, "rerun", rerun)
    monkeypatch.setattr(ui, "monotonic", clock)
    ui.schedule_quote_sync(state, 5)
    rerun.assert_not_called()  # widget/full rerun even though the previous snapshot is old
    state.desk_fetched_at = 100.
    clock.return_value = 104.
    callbacks[0]()
    rerun.assert_not_called()
    clock.return_value = 105.
    callbacks[0]()
    rerun.assert_called_once()
    assert state.desk_tick


def test_limit_survives_a_failed_quote_tick(desk_app):
    app, provider, _ = desk_app("opra", "open")
    _widget(app.number_input, "Net limit override").set_value(2.64).run()
    provider.get_options_chain.side_effect = ValueError("Snapshot unavailable")
    app.session_state["desk_tick"] = True
    app.run()
    assert any("Snapshot unavailable" in e.value for e in app.error)
    provider.get_options_chain.side_effect = None
    app.session_state["desk_tick"] = True
    app.run()
    assert not app.exception and not app.error
    assert _widget(app.number_input, "Net limit override").value == 2.64
