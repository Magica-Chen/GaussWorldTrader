"""Option packages priced per share, with risk and forecast P/L per 100-share lot."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from itertools import pairwise
from math import exp, inf, isfinite, log, sqrt

import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.special import ndtr, ndtri

from src.analysis.option_greeks import bs_greeks, bs_price, implied_volatility


@dataclass(frozen=True)
class Target:
    right: str
    quantity: int
    delta: float  # absolute delta
    back: bool = False


def call(quantity, delta, back=False):
    return Target("C", quantity, delta, back)


def put(quantity, delta, back=False):
    return Target("P", quantity, delta, back)


@dataclass(frozen=True)
class Template:
    legs: tuple[Target, ...]
    hint: str
    stock: int = 0
    days: tuple[int, int] = (20, 45)


UP = "Seek an upside forecast that covers the ask and any premium lost to decay."
DOWN = "Compare forecast downside with the put ask and the price of downside skew."
RANGE = "Short premium favours a tight range when implied volatility is rich relative to RV."
MOVE = "Look for a move larger than the executable premium before time value decays."
PIN = "The forecast should concentrate near the body strike after allowing for wing costs."
TERM = "Look for front IV rich to back IV and a front-expiry price near the short strike."

CATALOGUE = {
    "Long call": Template((call(1, .40),), UP, days=(30, 60)),
    "Long put": Template((put(1, .40),), DOWN, days=(30, 60)),
    "Bull call spread": Template((call(1, .50), call(-1, .22)), UP),
    "Bear put spread": Template((put(1, .50), put(-1, .22)), DOWN),
    "Bull put spread": Template((put(-1, .30), put(1, .12)), RANGE),
    "Bear call spread": Template((call(-1, .30), call(1, .12)), RANGE),
    "Long straddle": Template((call(1, .50), put(1, .50)), MOVE),
    "Short straddle": Template((call(-1, .50), put(-1, .50)), RANGE, days=(7, 30)),
    "Long strangle": Template((put(1, .22), call(1, .22)), MOVE, days=(30, 60)),
    "Short strangle": Template((put(-1, .22), call(-1, .22)), RANGE),
    "Iron condor": Template((put(-1, .22), put(1, .08), call(-1, .22), call(1, .08)), RANGE),
    "Iron butterfly": Template((call(-1, .50), put(-1, .50), call(1, .22), put(1, .22)), PIN,
                               days=(7, 30)),
    "Long call butterfly": Template((call(-2, .50), call(1, .78), call(1, .22)), PIN),
    "Long put butterfly": Template((put(-2, .50), put(1, .22), put(1, .78)), PIN),
    "Call calendar": Template((call(-1, .50), call(1, .50, True)), TERM, days=(7, 30)),
    "Put calendar": Template((put(-1, .50), put(1, .50, True)), TERM, days=(7, 30)),
    "Collar": Template((put(1, .22), call(-1, .22)),
                       "Compare the floor premium with the cap credit across the skew.",
                       stock=1, days=(30, 60)),
    "Risk reversal": Template((put(-1, .22), call(1, .22)),
                              "Rich put skew funds upside at the cost of downside exposure.",
                              days=(30, 60)),
    "Call backspread": Template((call(-1, .50), call(2, .22)),
                                "Look for a large upside tail and relatively cheap upper calls.",
                                days=(30, 60)),
    "Covered call": Template((call(-1, .25),),
                             "Sell rich upside only at a price acceptable for delivery.", stock=1),
    "Cash-secured put": Template((put(-1, .30),),
                                 "Rich put IV can reward a funded commitment to own shares."),
    "Protective put": Template((put(1, .22),),
                               "Compare the floor with the carry cost of downside skew.",
                               stock=1, days=(30, 60)),
}


def model_chain(chain, spot, today):
    """Compute European midpoint IV and sensitivities at zero carry on a copy."""
    fields = ["implied_volatility", "delta", "gamma", "theta", "vega"]
    values = np.full((len(chain), len(fields)), np.nan)
    for i, row in enumerate(chain.itertuples()):
        if not 0 <= row.bid_price <= row.ask_price or not isfinite(row.mid):
            continue
        years = (row.expiration_date - today).days / 365
        right = "call" if row.option_type == "C" else "put"
        iv = implied_volatility(row.mid, spot, row.strike_price, years, 0., right)
        if iv is not None:
            g = bs_greeks(spot, row.strike_price, years, 0., iv, right)
            values[i] = iv, g["delta"], g["gamma"], g["theta"] / 365, g["vega"] / 100
    marked = chain.copy()
    marked[fields] = values
    return marked


def position_greeks(rows, quantities, stock):
    """Aggregate per-share sensitivities, retaining missing measurements."""
    columns = ["delta", "gamma", "theta", "vega"]
    net = rows[columns].mul(np.asarray(quantities) * 100, axis=0).sum(skipna=False)
    net["delta"] += 100 * stock
    return net.to_dict()


def select_legs(chain, strategy, spot, today):
    """Choose listed contracts by expiry window, then delta and structural constraints."""
    template = CATALOGUE[strategy]
    dates = sorted(set(chain.expiration_date))
    lo, hi = template.days
    fronts = [d for d in dates if lo <= (d - today).days <= hi]
    if not fronts:
        raise ValueError(f"No listed front expiry in the {lo}–{hi} DTE window.")
    front = min(fronts, key=lambda d: abs((d - today).days - (lo + hi) / 2))
    rows = []
    for target in template.legs:
        expiry = front
        if target.back:
            backs = [d for d in dates if 21 <= (d - front).days <= 45]
            if not backs:
                raise ValueError("Calendar needs a back expiry 21–45 days after the front.")
            expiry = min(backs, key=lambda d: abs((d - front).days - 30))
        eligible = chain[(chain.expiration_date == expiry) & (chain.option_type == target.right)]
        eligible = eligible.dropna(subset=["delta", "implied_volatility", "bid_price", "ask_price"])
        eligible = eligible[(eligible.ask_price > 0) & (eligible.bid_price >= 0)
                            & (eligible.ask_price >= eligible.bid_price)]
        rows.append(eligible.set_index("strike_price", drop=False, verify_integrity=True))

    def nearest(i, candidates):
        if not len(candidates):
            raise ValueError(f"No matching {template.legs[i].right} strike for {strategy}.")
        target = template.legs[i]
        return min(candidates, key=lambda k: (
            abs(abs(rows[i].at[k, "delta"]) - target.delta), abs(k - spot), k,
        ))

    if "calendar" in strategy or "straddle" in strategy or strategy == "Iron butterfly":
        common = rows[0].index.intersection(rows[1].index)
        if common.empty:
            raise ValueError("No shared body strike.")
        body = min(common, key=lambda k: abs(k - spot))
        strikes = [body, body]
    else:
        strikes = [nearest(0, rows[0].index)]

    if strategy == "Iron condor":
        short_put = strikes[0]
        short_call = nearest(2, rows[2].index[rows[2].index > short_put])
        # OCC strike prices have three decimal places.
        puts = {round(short_put - k, 3): k for k in rows[1].index if k < short_put}
        calls = {round(k - short_call, 3): k for k in rows[3].index if k > short_call}
        widths = puts.keys() & calls.keys()
        if not widths:
            raise ValueError("No equal-width wings available for the selected iron condor shorts.")

        def wing_score(width):
            put_error = abs(abs(rows[1].at[puts[width], "delta"]) - template.legs[1].delta)
            call_error = abs(abs(rows[3].at[calls[width], "delta"]) - template.legs[3].delta)
            return put_error + call_error, width

        width = min(widths, key=wing_score)
        strikes = [short_put, puts[width], short_call, calls[width]]
    elif "butterfly" in strategy:
        left, right = (3, 2) if strategy == "Iron butterfly" else (1, 2)
        body = strikes[0]
        wings = [k for k in rows[right].index
                 if k > body and round(2 * body - k, 3) in rows[left].index]
        upper = nearest(right, wings)
        pair = [round(2 * body - upper, 3), upper]
        strikes.extend(reversed(pair) if left > right else pair)
    else:
        for i in range(len(strikes), len(rows)):
            target = template.legs[i]
            candidates = rows[i].index
            previous = template.legs[i - 1]
            if previous.right == target.right:
                higher = (target.delta < previous.delta) == (target.right == "C")
                candidates = candidates[candidates > strikes[-1]] if higher else (
                    candidates[candidates < strikes[-1]]
                )
            elif target.right == "C":
                candidates = candidates[candidates > strikes[0]]
            strikes.append(nearest(i, candidates))
    return [r.at[k, "symbol"] for r, k in zip(rows, strikes)]


@dataclass(frozen=True)
class Leg:
    symbol: str
    right: str
    strike: float
    expiry: date
    qty: int
    bid: float
    ask: float
    iv: float

    @classmethod
    def from_row(cls, row, qty):
        return cls(row.symbol, row.option_type, row.strike_price, row.expiration_date,
                   qty, float(row.bid_price), float(row.ask_price), float(row.implied_volatility))

    @property
    def natural(self):
        return self.ask if self.qty > 0 else self.bid

    @property
    def mid(self):
        return (self.ask + self.bid) / 2

    def value(self, spot, remaining):
        if remaining > 0 and spot > 0:
            kind = "call" if self.right == "C" else "put"
            return bs_price(spot, self.strike, remaining, 0, self.iv, kind)
        return max(0, spot - self.strike if self.right == "C" else self.strike - spot)


@dataclass
class Valuation:
    natural: float
    mid: float
    max_profit: float
    max_loss: float
    roots: tuple
    flat_zeros: tuple
    expected: float
    probability: float
    capital: float
    curve: pd.DataFrame


def _capital_estimate(legs, stock, spot, entry, floor):
    if stock and floor != -inf:
        return max(0., -floor, 100 * (stock * spot + entry))
    if not stock and len(legs) == 1 and legs[0].right == "P" and legs[0].qty < 0:
        return 100 * legs[0].strike * abs(legs[0].qty)
    net_puts = sum(leg.qty for leg in legs if leg.right == "P")
    if floor != -inf and net_puts >= 0:
        return max(0., -floor)

    # Estimate gross uncovered margin. With only a net fill price, hold bought legs
    # at their asks and attribute the rest of the net price to short proceeds.
    bought = sum(leg.qty * leg.ask for leg in legs if leg.qty > 0)
    proceeds = bought - entry
    add_ons = []
    for leg in legs:
        if leg.qty < 0:
            otm = max(0, leg.strike - spot if leg.right == "C" else spot - leg.strike)
            minimum = .1 * (spot if leg.right == "C" else leg.strike)
            add_ons.append((leg, max(.2 * spot - otm, minimum)))
    requirement = sum(abs(leg.qty) * amount for leg, amount in add_ons)
    if len(add_ons) == 2:
        (a, _), (b, _) = add_ons
        if a.right != b.right and a.expiry == b.expiry:
            # Compare the stand-alone requirements, including each short premium.
            # Matched pairs retain that side's add-on plus both short proceeds.
            lower = min(add_ons, key=lambda side: (side[0].bid + side[1], side[1]))
            requirement -= min(abs(a.qty), abs(b.qty)) * lower[1]
    margin = requirement + max(0., proceeds) + bought
    return 100 * max(margin, stock * spot + entry) if stock else 100 * margin


def _payoff_or_zero(value):
    """Remove floating-point dust from package P/L in dollars."""
    return 0. if abs(value) <= 1e-8 else value


def evaluate(legs, spot, today, stock=0, mu=0., sigma=None, limit=None):
    """Value at earliest expiry, holding back IV fixed. Mu is annual log-return drift."""
    if not legs or not isfinite(spot) or spot <= 0 or not isfinite(mu):
        raise ValueError("Positive spot, finite drift and option legs are required.")
    if len({leg.symbol for leg in legs}) != len(legs):
        raise ValueError("Each option leg needs a distinct contract.")
    for leg in legs:
        if (leg.expiry <= today or leg.right not in {"C", "P"} or not isfinite(leg.strike)
                or leg.strike <= 0
                or not leg.qty or int(leg.qty) != leg.qty or not isfinite(leg.iv)
                or leg.iv <= 0 or not 0 <= leg.bid <= leg.ask or not isfinite(leg.ask)
                or leg.ask <= 0):
            raise ValueError(f"Invalid expiry, quantity, volatility or quote for {leg.symbol}.")
    horizon = min(leg.expiry for leg in legs)
    remaining = [(leg.expiry - horizon).days / 365 for leg in legs]
    back = [leg for leg, t in zip(legs, remaining) if t]
    if back and (len(legs) != 2 or len(back) != 1
                 or back[0].qty <= 0 or stock or legs[0].right != legs[1].right):
        raise ValueError("Mixed expiries require a calendar with a long back leg.")
    if sigma is None:
        sigma = np.average([leg.iv for leg in legs], weights=[abs(leg.qty) for leg in legs])
    if not isfinite(sigma) or sigma <= 0:
        raise ValueError("Forecast volatility must be positive.")
    t = (horizon - today).days / 365
    natural = sum(leg.qty * leg.natural for leg in legs)
    mid = sum(leg.qty * leg.mid for leg in legs)
    entry = natural if limit is None else limit
    if not isfinite(entry):
        raise ValueError("The net entry price must be finite.")

    def payoff(s):
        options = sum(leg.qty * leg.value(s, r) for leg, r in zip(legs, remaining))
        return _payoff_or_zero(100 * (stock * (s - spot) + options - entry))

    knots = sorted({0., *(leg.strike for leg in legs)})
    slope = stock + sum(leg.qty for leg in legs if leg.right == "C")
    call_strikes = sum(leg.qty * leg.strike for leg in legs if leg.right == "C")
    intercept = -stock * spot - entry - call_strikes
    # A ratio calendar can have a stationary point on either side of the short strike.
    if back:
        long = back[0]
        short = next(leg for leg in legs if leg.expiry == horizon)
        v = long.iv * sqrt(max(remaining))
        for active in (False, True):
            target = -short.qty * int(active) / long.qty
            if 0 < target < 1:
                d1 = ndtri(target if long.right == "C" else 1 - target)
                critical = long.strike * exp(d1 * v - v * v / 2)
                if active == ((critical > short.strike) == (long.right == "C")):
                    knots.append(critical)
        knots = sorted(set(knots))
    tail = inf if slope > 0 else -inf if slope < 0 else _payoff_or_zero(100 * intercept)
    values = [payoff(k) for k in knots]
    ceiling, floor = max(*values, tail), min(*values, tail)
    roots = [k for k, y in zip(knots, values) if y == 0]
    high = knots[-1]
    if min(values[-1], tail) < 0 < max(values[-1], tail):
        high *= 2
        while payoff(high) * values[-1] > 0:
            high *= 2
        if payoff(high) == 0:
            roots.append(high)
    for a, b in pairwise([*knots, high]):
        if payoff(a) * payoff(b) < 0:
            roots.append(brentq(payoff, a, b))
    roots = tuple(sorted(set(round(root, 8) for root in roots)))
    cuts = sorted({*knots, *roots, inf})
    flat_zeros = ()
    if not back:
        flat_zeros = tuple(
            (a, b) for a, b in pairwise([*knots, inf])
            if payoff(a) == 0 and (tail if b == inf else payoff(b)) == 0
        )
    vol = sigma * sqrt(t)

    def cdf(s):
        return ndtr((log(s / spot) - mu * t) / vol) if s else 0.

    pop = sum(cdf(b) - cdf(a) for a, b in pairwise(cuts[:-1])
              if payoff((a + b) / 2) > 0)
    # Beyond the last root the sign is that of the asymptote. A surviving long
    # option has strictly positive time value above intrinsic at finite spot.
    if tail > 0 or (tail == 0 and back):
        pop += ndtr(-(log(cuts[-2] / spot) - mu * t) / vol)
    # Integrate both forecast spot variance and residual option variance in closed form.
    forward = spot * exp(mu * t + vol**2 / 2)
    ev = stock * (forward - spot) - entry
    for leg, r in zip(legs, remaining):
        total_vol = sqrt(vol**2 + leg.iv**2 * r)
        kind = "call" if leg.right == "C" else "put"
        ev += leg.qty * bs_price(forward, leg.strike, 1, 0, total_vol, kind)
    capital = _capital_estimate(legs, stock, spot, entry, floor)
    grid = np.unique(np.r_[np.linspace(.65 * spot, spot * 1.35, 161),
                           [k for k in knots if k], roots])
    curve = pd.DataFrame({"Spot": grid, "P/L ($)": [payoff(x) for x in grid]})
    return Valuation(natural, mid, ceiling, max(0., -floor), roots, flat_zeros,
                     100 * ev, pop, capital, curve)
