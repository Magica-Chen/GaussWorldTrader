"""Rebuild the book data: python theory/data/real_examples.py ARCHIVE_ROOT (from repo root).

Use --refresh-bars to replace the 61 completed SPY SIP daily closes via the repo provider.
The default run uses those versioned closes and the required read-only parquet archive.
"""

import argparse
import json
import math
import re
import sys
from collections import Counter
from dataclasses import dataclass
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy.integrate import quad
from scipy.optimize import brentq, linprog
from scipy.special import ndtr, ndtri

DATA = Path(__file__).resolve().parent
THEORY = DATA.parent
sys.path.insert(0, str(THEORY.parent))
from src.analysis.option_greeks import bs_price  # noqa: E402

TIME = pd.Timestamp("2026-11-25T20:30:00Z")
SPY_DATES = (date(2026, 12, 31), date(2027, 1, 29))
GREEKS = ("delta", "gamma", "theta", "vega", "rho")
# Scenario log-mean and log-SD, as multiples of ATM IV * sqrt(horizon / 365).
FORECAST = {
    "Long call": (0.65, 1.00),
    "Long put": (-0.65, 1.00),
    "Stock plus long call": (0.55, 1.05),
    "Protective call": (-0.40, 1.10),
    "Long straddle": (0, 1.35),
    "Short straddle": (0, 0.72),
    "Long strangle": (0, 1.35),
    "Short strangle": (0, 0.72),
    "Covered call": (0.15, 0.75),
    "Cash-secured put": (0.20, 0.75),
    "Wheel (assigned branch)": (0.15, 0.80),
    "Collar": (0.20, 0.90),
    "Call ratio backspread": (0.60, 1.25),
    "Bullish risk reversal": (0.55, 0.90),
    "Event long straddle": (0, 1.50),
    "Event short straddle": (0, 0.70),
    "Event short strangle": (0, 0.70),
    "Protective put": (0.25, 1.05),
    "Short stock plus long put": (-0.55, 1.10),
    "OTM put spread hedge": (-0.65, 1.15),
    "Call calendar": (0, 0.65),
    "Call diagonal": (0.35, 0.80),
    "GP-selected bull call spread": (0.55, 0.75),
    "Edge-filtered long call": (0.60, 0.90),
    "Bull call spread": (0.55, 0.85),
    "Bull put spread": (0.40, 0.75),
    "Bear call spread": (-0.35, 0.75),
    "Bear put spread": (-0.65, 0.85),
    "Iron condor": (0, 0.65),
    "Iron butterfly": (0, 0.65),
    "Put broken-wing butterfly": (0.10, 0.75),
}


def days(expiry):
    return (expiry - TIME.date()).days


class Chain:
    def __init__(self, root, symbol):
        self.symbol = symbol
        path = root / TIME.date().isoformat() / f"{symbol}.parquet"
        frame = pq.read_table(path, filters=[("sample_time_utc", "=", TIME)]).to_pandas()
        dates = sorted(frame.expiration.unique())
        if not dates or set(frame.underlying) != {symbol}:
            raise ValueError(f"Missing or mislabeled {symbol} snapshot at {TIME}")
        self.dates = (
            SPY_DATES
            if symbol == "SPY"
            else tuple(min(dates, key=lambda e: (abs(days(e) - target), e)) for target in (30, 60))
        )
        frame = frame[frame.expiration.isin(self.dates)].copy()
        for col in ("underlying_sip_mid", "strike", "bid", "ask", "implied_volatility", *GREEKS):
            frame[col] = pd.to_numeric(frame[col], errors="raise").astype(float)
            if not np.isfinite(frame[col]).all():
                raise ValueError(f"Non-finite {col} in {symbol} selected expiries")
        if frame.isna().any().any() or frame.contract_symbol.duplicated().any():
            raise ValueError(f"Incomplete or duplicate contracts in {symbol}")
        (self.spot,) = frame.underlying_sip_mid.unique()
        (self.stock_timestamp,) = frame.underlying_quote_timestamp.unique()
        frame["mid"] = (frame.bid + frame.ask) / 2
        frame["age_seconds"] = (TIME - frame.quote_timestamp).dt.total_seconds()
        if ((frame.bid < 0) | (frame.ask < frame.bid) | (frame.age_seconds < 0)).any():
            raise ValueError(f"Invalid quote in {symbol}")
        self.frame = frame.sort_values(["expiration", "strike", "right"])
        self.rows = {(r.expiration, r.right, r.strike): r for r in self.frame.itertuples()}
        if len(self.rows) != len(frame):
            raise ValueError(f"Duplicate expiry, right and strike in {symbol}")
        self.used = set()
        self.strikes = {}
        self.display = {}
        for e in self.dates:
            calls, puts = (
                {k for exp, side, k in self.rows if exp == e and side == right}
                for right in ("call", "put")
            )
            if not calls or calls != puts:
                raise ValueError(f"Incomplete strike pairs in {symbol} {e}")
            self.strikes[e] = sorted(calls)
            self.display[e] = sorted(
                k for k in calls if symbol == "SOFI" or k % 10 == 0 or k in (645, 785, self.atm(e))
            )

    def atm(self, exp):
        return min(self.strikes[exp], key=lambda k: (abs(k - self.spot), k))

    def quote(self, right, k, exp=None):
        r = self.rows[(self.dates[0] if exp is None else exp, right, k)]
        self.used.add(r.contract_symbol)
        return r

    def near(self, target, exp=None):
        return min(self.strikes[exp or self.dates[0]], key=lambda k: (abs(k - target), k))

    def delta(self, right, target, exp=None, bounds=(0, math.inf)):
        e = exp or self.dates[0]
        pool = [
            self.rows[e, right, k]
            for k in self.strikes[e]
            if bounds[0] <= k / self.spot <= bounds[1]
        ]
        return min(pool, key=lambda r: (abs(abs(r.delta) - target), r.strike)).strike

    def atm_iv(self, exp):
        return np.mean(
            [self.quote(side, self.atm(exp), exp).implied_volatility for side in ("call", "put")]
        )


@dataclass
class Trade:
    chapter: str
    name: str
    chain: Chain
    legs: list
    stock: int = 0  # 100-share lots; +/-1
    note: str = ""
    assigned_put: object = None


def credit_vertical(chain, right, target_ratio, short_range, wing_range):
    """Rank admissible strikes by distance to the chapter's debit/credit fraction."""
    e = chain.dates[0]
    best = []
    for k in chain.strikes[e]:
        if not short_range[0] <= k / chain.spot <= short_range[1]:
            continue
        a = chain.rows[e, right, k]
        if not 0.20 <= abs(a.delta) <= 0.50:
            continue
        for j in chain.strikes[e]:
            if not wing_range[0] <= j / k <= wing_range[1]:
                continue
            b = chain.rows[e, right, j]
            price = a.bid - b.ask
            best.append((abs(price / abs(k - j) - target_ratio), k, j))
    _, k, j = min(best)
    return k, j


def condor_strikes(c):
    """Equal-width wings; require 15–25 delta shorts first, then prefer the 5–10% wing rule."""
    e = c.dates[0]
    ks = set(c.strikes[e])
    p = [k for k in ks if 0.15 <= -c.rows[e, "put", k].delta <= 0.25]
    calls = [k for k in ks if 0.15 <= c.rows[e, "call", k].delta <= 0.25]
    candidates = []
    for lo in p:
        for hi in calls:
            for wing in (k for k in ks if k < lo):
                w = lo - wing
                if hi + w not in ks:
                    continue
                credit = (
                    c.rows[e, "put", lo].bid
                    + c.rows[e, "call", hi].bid
                    - c.rows[e, "put", wing].ask
                    - c.rows[e, "call", hi + w].ask
                )
                if credit <= 0:
                    continue
                gap = max(0, 0.05 - w / hi, w / lo - 0.10)
                width_gap = max(0, 0.2 - credit / w, credit / w - 0.35)
                delta_gap = abs(c.rows[e, "put", lo].delta + 0.20)
                delta_gap += abs(c.rows[e, "call", hi].delta - 0.20)
                candidates.append((gap, width_gap, delta_gap, wing, lo, hi, hi + w))
    return min(candidates)[-4:]


def catalogue(spy, sofi):
    trades = []
    c = spy
    chapter = "direction"

    def add(name, legs, stock=0, note="", assigned_put=None):
        trades.append(Trade(chapter, name, c, legs, stock, note, assigned_put))

    def call(k, n=1, exp=None):
        return (n, c.quote("call", k, exp))

    def put(k, n=1, exp=None):
        return (n, c.quote("put", k, exp))

    atm = c.atm(c.dates[0])
    lc = c.delta("call", 0.5, bounds=(1, 1.05))
    lp = c.delta("put", 0.5, bounds=(0.90, 1))
    add("Long call", [call(lc)])
    add("Long put", [put(lp)])
    c = sofi
    kc = c.delta("call", 0.30, bounds=(1.05, 1.15))
    kp = c.delta("put", 0.25, bounds=(0.90, 0.95))
    call_note = "Highest listed call; delta 0.375 exceeds the preferred 0.35 ceiling."
    sofi_back = c.dates[1]
    add(
        "Stock plus long call",
        [call(kc, 1, sofi_back)],
        1,
        "51 DTE. Highest listed strike (14) is below 1.10 times spot; 0.4266 delta exceeds "
        "the 0.40 ceiling and the ask exceeds 2% of spot.",
    )
    add("Protective call", [call(kc)], -1, call_note)
    c = spy
    chapter = "volatility"
    pk = c.delta("put", 0.225)
    ck = c.delta("call", 0.225)

    def straddle(sign):
        return [call(atm, sign), put(atm, sign)]

    def strangle(sign, target):
        return [put(c.delta("put", target), sign), call(c.delta("call", target), sign)]

    add("Long straddle", straddle(1))
    add("Short straddle", straddle(-1), note="36 DTE exceeds the preferred 7–30 DTE.")
    add("Long strangle", strangle(1, 0.225))
    add("Short strangle", strangle(-1, 0.20))
    c = sofi
    chapter = "decay"
    add("Covered call", [call(kc, -1)], 1, call_note)
    add("Cash-secured put", [put(kp, -1)], note="Bid exceeds the preferred 3% spot credit.")
    add(
        "Wheel (assigned branch)",
        [call(kc, -1)],
        1,
        "Conditional proxy only. Sell the observed 29-day put; assume assignment at its strike, "
        "then a recovery to the sampled spot and an identical fresh 29-day call market. "
        "The printed call "
        "symbol identifies the historical proxy, not a future order. No second fill, future "
        "quote, assignment or unconditional cycle EV is observed.",
        c.quote("put", kp),
    )
    chapter = "skew"
    add("Collar", [put(kp, 1, sofi_back), call(kc, -1, sofi_back)], 1)
    c = spy
    k2 = c.near(1.05 * c.spot)
    add("Call ratio backspread", [call(atm, -1), call(k2, 2)])
    add("Bullish risk reversal", [put(pk, -1), call(ck)])
    chapter = "events"
    event = (
        "36-day expiry proxy. SPY is an ETF; no single-name earnings announcement or "
        "verified event premium. This is an expiry scenario, not a verified event entry."
    )
    add("Event long straddle", straddle(1), note=event)
    add("Event short straddle", straddle(-1), note=event)
    add("Event short strangle", strangle(-1, 0.20), note=event)
    chapter = "convexity"
    c = sofi
    for name, stock in [("Protective put", 1), ("Short stock plus long put", -1)]:
        add(
            name,
            [put(kp, 1, sofi_back)],
            stock,
            (
                "51 DTE; the protective put ask exceeds the preferred 4% spot insurance budget."
                if stock > 0
                else "51 DTE; a short stock locate and borrow fee are unobserved."
            ),
        )
    c = spy
    hedge = [put(c.delta("put", 0.30)), put(c.delta("put", 0.125), -1)]
    add(
        "OTM put spread hedge",
        hedge,
        note="Deltas meet the target bands; the best "
        "near-target hedge is cheaper than the usual 20–30% width budget.",
    )
    chapter = "relative"
    back = c.dates[1]
    add(
        "Call calendar",
        [call(atm, -1), call(atm, 1, back)],
        note="Mandated front/back tenors are 36/65 versus preferred 7–30/30–60 days.",
    )
    diag = c.delta("call", 0.325)
    # ATM is expressly permitted and keeps the natural debit inside strike width.
    add(
        "Call diagonal",
        [call(diag, -1), call(atm, 1, back)],
        note="36-day front versus preferred 20–35; 65-day back. Check debit against width.",
    )
    chapter = "regime"
    mu, sd = FORECAST["GP-selected bull call spread"]
    unit = c.atm_iv(c.dates[0]) * math.sqrt(days(c.dates[0]) / 365)
    target = c.near(c.spot * math.exp(unit * (mu + ndtri(0.90) * sd)))
    add(
        "GP-selected bull call spread",
        [call(atm), call(target, -1)],
        note="Scenario quantiles, not a fitted GP forecast; short nearest the 90th percentile.",
    )
    chapter = "microstructure"
    add("Edge-filtered long call", [call(lc)], note="OI and volume absent from snapshot.")
    return trades + mixed_spreads(c)


def mixed_spreads(c):
    trades = []
    atm = c.atm(c.dates[0])

    def add(name, legs, note=""):
        trades.append(Trade("mixed", name, c, legs, note=note))

    def call(k, n=1):
        return n, c.quote("call", k)

    def put(k, n=1):
        return n, c.quote("put", k)

    far = c.near(1.10 * c.spot)
    # Nearest listed low-delta ATM-band call giving the highest feasible debit/width.
    buy = min(
        (k for k in c.strikes[c.dates[0]] if 0.45 <= c.rows[c.dates[0], "call", k].delta <= 0.60),
        key=lambda k: abs(
            (c.rows[c.dates[0], "call", k].ask - c.rows[c.dates[0], "call", far].bid) / (far - k)
            - 0.50
        ),
    )
    add(
        "Bull call spread",
        [call(buy), call(far, -1)],
        note="Maximum listed strike is just below 110% spot; debit/width misses 40–60%.",
    )
    bp = credit_vertical(c, "put", 0.325, (0.90, 1), (0.90, 0.95))
    bc = credit_vertical(c, "call", 0.325, (1, 1.10), (1.05, 1.10))
    add("Bull put spread", [put(bp[0], -1), put(bp[1])])
    add("Bear call spread", [call(bc[0], -1), call(bc[1])])
    wing = c.near(0.90 * c.spot)
    body = min(
        (k for k in c.strikes[c.dates[0]] if 0.95 <= k / c.spot <= 1),
        key=lambda k: abs(
            (c.rows[c.dates[0], "put", k].ask - c.rows[c.dates[0], "put", wing].bid) / (k - wing)
            - 0.45
        ),
    )
    add(
        "Bear put spread",
        [put(body), put(wing, -1)],
        note="Minimum listed strike is just above 90% spot; debit/width misses 35–55%.",
    )
    a, b, d, e = condor_strikes(c)
    add(
        "Iron condor",
        [put(a), put(b, -1), call(d, -1), call(e)],
        note="Equal wings. The upper wing is under 5% from the short call. No archived equal "
        "width meets both 5–10% distances with both shorts at 15–25 delta.",
    )
    width = min(
        (
            w
            for w in range(1, 75)
            if 0.05 <= w / c.spot <= 0.10
            and atm - w in c.strikes[c.dates[0]]
            and atm + w in c.strikes[c.dates[0]]
        ),
        key=lambda w: abs(
            (
                c.rows[c.dates[0], "put", atm].bid
                + c.rows[c.dates[0], "call", atm].bid
                - c.rows[c.dates[0], "put", atm - w].ask
                - c.rows[c.dates[0], "call", atm + w].ask
            )
            / w
            - 0.60
        ),
    )
    add(
        "Iron butterfly",
        [put(atm - width), put(atm, -1), call(atm, -1), call(atm + width)],
        note="36 DTE versus preferred 7–30 DTE.",
    )
    add(
        "Put broken-wing butterfly",
        [put(atm + 10), put(atm, -2), put(atm - 25)],
        note="ATM body; $10 upper and $25 lower wing, require positive natural credit.",
    )
    return trades


def vanilla(forward, strike, total_sd, right):
    """Undiscounted lognormal payoff with the specified arithmetic mean and log-SD."""
    forward = np.asarray(forward)
    if not total_sd:
        return np.maximum(forward - strike if right == "call" else strike - forward, 0)
    sign = 1 if right == "call" else -1
    with np.errstate(divide="ignore"):
        d1 = np.log(forward / strike) / total_sd + total_sd / 2
    return sign * (forward * ndtr(sign * d1) - strike * ndtr(sign * (d1 - total_sd)))


def cashflow(legs, mid):
    return -sum(n * (r.mid if mid else r.ask if n > 0 else r.bid) for n, r in legs)


def leg_record(n, r):
    return {
        "contract": r.contract_symbol,
        "right": r.right,
        "strike": r.strike,
        "expiry": str(r.expiration),
        "side": "buy" if n > 0 else "sell",
        "qty": abs(n),
        "bid": r.bid,
        "ask": r.ask,
        "mid": r.mid,
        "delta": r.delta,
        "iv": r.implied_volatility,
        "quote_age_s": r.age_seconds,
        "bid_size": r.bid_size,
        "ask_size": r.ask_size,
        "spread_pct": 100 * (r.ask - r.bid) / r.mid,
    }


class Position:
    def __init__(self, trade):
        self.trade = trade
        self.c = trade.chain
        self.front, back = self.c.dates
        self.front = min(r.expiration for _, r in trade.legs)
        self.stock_basis = trade.assigned_put.strike if trade.assigned_put else self.c.spot
        self.entry = list(trade.legs)
        if trade.assigned_put:
            self.entry.append((-1, trade.assigned_put))
        self.b = cashflow(self.entry, False)
        scale = self.c.atm_iv(self.front) * math.sqrt(days(self.front) / 365)
        self.mu, self.sd = (scale * x for x in FORECAST[trade.name])
        self.residual = 0
        self.mark = None
        self.ks = sorted({r.strike for _, r in trade.legs})
        if any(r.expiration != self.front for _, r in trade.legs):
            (back_leg,) = [r for _, r in trade.legs if r.expiration == back]
            iv1 = self.c.quote("call", back_leg.strike, self.front).implied_volatility
            iv2 = back_leg.implied_volatility
            dt = days(back) - days(self.front)
            self.mark = math.sqrt((days(back) * iv2**2 - days(self.front) * iv1**2) / dt)
            self.residual = self.mark * math.sqrt(dt / 365)

    def payoff(self, spot, sd=0):
        # For EV, spot is the arithmetic mean. Independent residual BSM variance adds
        # under convolution; the residual risk-neutral return has arithmetic mean one.
        result = self.b + self.trade.stock * (np.asarray(spot) - self.stock_basis)
        for n, r in self.trade.legs:
            width = sd if r.expiration == self.front else math.hypot(sd, self.residual)
            result = result + n * vanilla(spot, r.strike, width, r.right)
        return 100 * result

    def mean(self):
        return self.c.spot * math.exp(self.mu + self.sd**2 / 2)

    def integrate(self, func):
        points = [(math.log(k / self.c.spot) - self.mu) / self.sd for k in self.ks]

        # Normal tails outside 12 SD are negligible for the book's lognormal parameters.
        def integrand(z):
            s = self.c.spot * math.exp(self.mu + self.sd * z)
            return func(float(self.payoff(s))) * math.exp(-z * z / 2) / math.sqrt(2 * math.pi)

        return quad(
            integrand, -12, 12, points=[z for z in points if -12 < z < 12], epsabs=1e-8, limit=160
        )[0]

    def metrics(self):
        slope = self.trade.stock + sum(n for n, r in self.trade.legs if r.right == "call")
        nodes = [0, *self.ks, max(self.ks) * 4]
        vals = [self.payoff(k) for k in nodes]
        high = math.inf if slope > 0 else max(vals)
        low = -math.inf if slope < 0 else min(vals)
        roots = []
        if slope and vals[-1] * slope < 0:
            nodes.append(nodes[-1] + abs(vals[-1] / (100 * slope)) + self.c.spot)
        for a, b in zip(nodes, nodes[1:], strict=False):
            ya, yb = self.payoff(a), self.payoff(b)
            if ya * yb < 0:
                roots.append(brentq(self.payoff, a, b))
            if abs(yb) < 1e-9 and b in self.ks:
                roots.append(b)
        if not all(abs(self.payoff(x)) < 1e-6 for x in roots):
            raise ValueError(f"Breakeven mismatch: {self.trade.name}")
        grid = np.unique(np.r_[np.linspace(0, nodes[-1], 32001), self.ks])
        p = self.payoff(grid)
        if math.isfinite(high) and abs(high - max(p)) > 0.001:
            raise ValueError(f"Maximum mismatch: {self.trade.name}")
        if math.isfinite(low) and abs(low - min(p)) > 0.001:
            raise ValueError(f"Minimum mismatch: {self.trade.name}")
        if not np.isclose((p[-1] - p[-2]) / (grid[-1] - grid[-2]), 100 * slope, atol=1e-6):
            raise ValueError(f"Tail mismatch: {self.trade.name}")
        if sum(np.diff(np.signbit(p)).astype(int)) != len(roots):
            raise ValueError(f"Grid root count mismatch: {self.trade.name}")
        return high, low, sorted(roots)

    def report(self, line):
        t = self.trade
        maximum, minimum, roots = self.metrics()
        ev = float(self.payoff(self.mean(), self.sd))
        if abs(ev - self.integrate(lambda pl: pl)) > 0.0001:
            raise ValueError(f"EV disagrees with quadrature: {t.name}")
        if any((r.ask_size if n > 0 else r.bid_size) < abs(n) for n, r in self.entry):
            raise ValueError(f"Insufficient displayed size for {t.name}")
        g = {key: 100 * sum(n * getattr(r, key) for n, r in t.legs) for key in GREEKS}
        g["delta"] += 100 * t.stock
        xmin = math.floor(0.85 * self.c.spot)
        xmax = math.ceil(1.15 * self.c.spot)
        xs = {xmin, xmax, *self.ks, *(x for x in roots if xmin < x < xmax)}
        if self.mark:
            xs.update(np.linspace(xmin, xmax, 65))
        coords = "".join(f"({x:.6f},{self.payoff(x):.2f})" for x in sorted(xs))
        step = 25 if self.c.symbol == "SPY" else 1
        ticks = ",".join(str(k) for k in range(xmin, xmax + 1) if not k % step)
        bmid = cashflow(self.entry, True)
        exp = [leg_record(n, r) for n, r in t.legs]
        for leg, (n, r) in zip(exp, t.legs, strict=True):
            width = self.sd if r.expiration == self.front else math.hypot(self.sd, self.residual)
            leg["expected_horizon_value_per_share"] = float(
                vanilla(self.mean(), r.strike, width, r.right)
            )
            leg["expected_leg_pl_usd"] = (
                100 * n * (leg["expected_horizon_value_per_share"] - (r.ask if n > 0 else r.bid))
            )
        result = {
            "name": t.name,
            "source": f"chapters/{t.chapter}.tex:{line}",
            "underlying": self.c.symbol,
            "spot": self.c.spot,
            "dte": days(self.front),
            "legs": exp,
            "stock_shares": t.stock * 100,
            "stock_basis": self.stock_basis,
            "natural_option_cash_usd": 100 * self.b,
            "mid_option_cash_usd": 100 * bmid,
            "total_entry_cash_usd": 100 * (self.b - t.stock * self.stock_basis),
            "total_mid_cash_usd": 100 * (bmid - t.stock * self.stock_basis),
            "spread_drag_usd": 100 * (bmid - self.b),
            "max_profit_usd": maximum,
            "max_loss_usd": -minimum,
            "breakevens": roots,
            "net_greeks": g,
            "mu": self.mu,
            "s": self.sd,
            "physical_mean_spot": self.mean(),
            "expected_pl_usd": ev,
            "residual_iv": self.mark,
            "note": t.note,
            "chart_options": f"xmin={xmin},xmax={xmax},xtick={{{ticks}}}",
            "coordinates": coords,
        }
        if len(self.ks) >= 2 and not self.mark:
            width = (self.ks[1] - self.ks[0]) if len(self.ks) > 2 else (self.ks[-1] - self.ks[0])
            result["strike_gaps"] = list(np.diff(self.ks))
            result["absolute_premium_over_first_width"] = abs(self.b) / width
        if self.mark:
            result["upside_limit_usd"] = float(self.payoff(10 * self.c.spot))
        if t.assigned_put:
            result["phase1_put"] = leg_record(-1, t.assigned_put)
            result["phase1_greeks"] = {k: -100 * getattr(t.assigned_put, k) for k in GREEKS}
            result["phase1_unassigned_profit_usd"] = 100 * t.assigned_put.bid
        return result


def rr_side(c, e, side):
    rows = [c.rows[e, side, k] for k in c.strikes[e]]
    pairs = [
        (a, b)
        for a, b in zip(rows, rows[1:], strict=False)
        if (abs(a.delta) - 0.25) * (abs(b.delta) - 0.25) <= 0
    ]
    if not pairs:
        return {
            "available": False,
            "absolute_delta_range": [
                min(abs(r.delta) for r in rows),
                max(abs(r.delta) for r in rows),
            ],
        }
    if len(pairs) != 1:
        raise ValueError(f"Ambiguous 25-delta bracket: {c.symbol} {e} {side}")
    a, b = pairs[0]
    w = (0.25 - abs(a.delta)) / (abs(b.delta) - abs(a.delta))
    for r in (a, b):
        c.quote(side, r.strike, e)
    return {
        "available": True,
        "brackets": [[r.strike, r.delta, r.implied_volatility] for r in (a, b)],
        "second_weight": w,
        "strike": (1 - w) * a.strike + w * b.strike,
        "iv": (1 - w) * a.implied_volatility + w * b.implied_volatility,
    }


def implied(c, r, price):
    return brentq(
        lambda v: bs_price(c.spot, r.strike, days(r.expiration) / 365, 0, v, r.right) - price,
        0.00001,
        8,
    )


def iv_band(c, r):
    return [implied(c, r, r.bid), implied(c, r, r.ask)]


def surface_rows(c):
    """OTM bid/ask IV (positive time value) and separate vendor call/put desk Greeks."""
    e = c.dates[0]
    rows = []
    for k in c.display[e]:
        call, put = (c.quote(side, k, e) for side in ("call", "put"))
        otm = call if k >= c.spot else put
        rows.append(
            {
                "strike": k,
                "otm_side": otm.right,
                "bid_ask_iv": iv_band(c, otm),
                "archived_otm_iv": otm.implied_volatility,
                "call_greeks": {key: 100 * getattr(call, key) for key in GREEKS},
                "put_greeks": {key: 100 * getattr(put, key) for key in GREEKS},
            }
        )
    return rows


def slice_report(c, e):
    k = c.atm(e)
    a, b = c.quote("call", k, e), c.quote("put", k, e)
    iv = c.atm_iv(e)
    rc, rp = (rr_side(c, e, side) for side in ("call", "put"))
    rr = 100 * (rc["iv"] - rp["iv"]) if rc["available"] and rp["available"] else None
    gamma = 100 * (a.gamma + b.gamma)
    theta = 100 * (a.theta + b.theta)
    return {
        "atm_straddle_gamma": gamma,
        "atm_straddle_theta_per_day": theta,
        "delta_hedged_one_day_breakeven_move": math.sqrt(-2 * theta / gamma),
        "bf25_pts": (100 * ((rc["iv"] + rp["iv"]) / 2 - iv) if rr is not None else None),
        "expiry": str(e),
        "dte": days(e),
        "atm_strike": k,
        "atm_call_iv": a.implied_volatility,
        "atm_put_iv": b.implied_volatility,
        "atm_iv": iv,
        "total_variance": iv**2 * days(e) / 365,
        "straddle_bid": a.bid + b.bid,
        "straddle_mid": a.mid + b.mid,
        "straddle_ask": a.ask + b.ask,
        "straddle_mid_pct": 100 * (a.mid + b.mid) / c.spot,
        "sigma_move": c.spot * iv * math.sqrt(days(e) / 365),
        "rr25_call": rc,
        "rr25_put": rp,
        "rr25_call_minus_put_pts": rr,
        "atm_call_iv_band": iv_band(c, a),
        "atm_put_iv_band": iv_band(c, b),
    }


def parity(c, e):
    # Check all printed/used strikes plus the exact ATM; retain the actual intervals.
    ks = sorted(
        {
            r.strike
            for r in c.frame.itertuples()
            if r.expiration == e and (r.contract_symbol in c.used or r.strike in c.display[e])
        }
    )
    intervals = []
    for k in ks:
        a, b = c.quote("call", k, e), c.quote("put", k, e)
        intervals.append([k, k + a.bid - b.ask, k + a.ask - b.bid])
    at = next(row for row in intervals if row[0] == c.atm(e))
    forward = (at[1] + at[2]) / 2

    def outside(f):
        return [k for k, low, high in intervals if not low - 1e-8 <= f <= high + 1e-8]

    # Fit prepaid forward A and discount D jointly, using C-P = A-D*K.
    # A third variable is the minimum common quote tolerance required (zero = feasible).
    matrix = []
    bounds = []
    for k, lo, hi in intervals:
        matrix.extend([[1, -k, -1], [-1, k, -1]])
        bounds.extend([hi - k, k - lo])
    fit = linprog([0, 0, 1], A_ub=matrix, b_ub=bounds, bounds=[(0, None), (0, 1), (0, None)])
    if not fit.success:
        raise ValueError(f"Parity fit failed for {c.symbol} {e}: {fit.message}")
    prepaid, discount, slack = fit.x
    return {
        "strikes": len(ks),
        "fitted_prepaid_forward": prepaid,
        "fitted_discount_factor": discount,
        "minimum_uniform_spread_slack_usd": slack,
        "spot": c.spot,
        "zero_carry_outside": outside(c.spot),
        "atm_synthetic_forward": forward,
        "atm_forward_outside": outside(forward),
        "synthetic_forward_intervals": intervals,
    }


def daily_vol(refresh):
    path = DATA / "spy_daily_closes.csv"
    if refresh:
        from src.data.alpaca_provider import AlpacaDataProvider

        df = AlpacaDataProvider().get_stock_bars(
            "SPY", start=pd.Timestamp("2026-08-01", tz="UTC"), end=TIME.normalize()
        )
        df[["close"]].sort_index().tail(61).to_csv(path)
    df = pd.read_csv(path, parse_dates=["timestamp"])
    if (
        len(df) != 61
        or not df.timestamp.is_monotonic_increasing
        or df.timestamp.duplicated().any()
        or df.timestamp.iloc[-1].date() != date(2026, 11, 24)
        or not np.isfinite(df.close).all()
        or min(df.close) <= 0
    ):
        raise ValueError("Need 61 distinct completed positive SIP daily closes ending Nov 24")
    returns = np.diff(np.log(df.close))
    return {
        "source": "AlpacaDataProvider.get_stock_bars, SIP, raw daily closes, SPY",
        "first": str(df.timestamp.iloc[0].date()),
        "last": str(df.timestamp.iloc[-1].date()),
        "rv20": math.sqrt(252 * np.mean(returns[-20:] ** 2)),
        "rv60": math.sqrt(252 * np.mean(returns**2)),
    }


def quote_example(r):
    return {
        "contract": r.contract_symbol,
        "bid": r.bid,
        "ask": r.ask,
        "mid": r.mid,
        "bid_size": r.bid_size,
        "ask_size": r.ask_size,
        "relative_spread_pct": 100 * (r.ask - r.bid) / r.mid,
        "microprice": (r.bid * r.ask_size + r.ask * r.bid_size) / (r.bid_size + r.ask_size),
    }


def desk_examples(positions):
    gp = positions["GP-selected bull call spread"]
    spread = positions["Bull put spread"]
    risk = -gp.metrics()[1]

    def growth_slope(f):
        return gp.integrate(lambda pl: (pl / risk) / (1 + f * pl / risk))

    kelly = 0 if growth_slope(0) <= 0 else brentq(growth_slope, 0, 1 - 1e-06)
    account = 50000
    kelly_report = {
        "strategy": gp.trade.name,
        "unit_loss": risk,
        "equity": account,
        "exact": kelly,
        "quarter": kelly / 4,
        "cap": 0.02,
        "lots": math.floor(account * min(0.02, kelly / 4) / risk),
        "mean_return": gp.payoff(gp.mean(), gp.sd) / risk,
        "second_moment": gp.integrate(lambda pl: (pl / risk) ** 2),
    }
    shocks = []
    fitted = {}
    for _, r in spread.trade.legs:
        fitted[r.contract_symbol] = implied(spread.c, r, r.mid)

    def mark(ds, dv):
        return sum(
            100
            * n
            * bs_price(
                spread.c.spot * (1 + ds),
                r.strike,
                days(r.expiration) / 365,
                0,
                fitted[r.contract_symbol] + dv,
                r.right,
            )
            for n, r in spread.trade.legs
        )

    base = mark(0, 0)
    natural = spread.b
    mid = cashflow(spread.trade.legs, True)
    unit_loss = -spread.metrics()[1]
    for ds in (-0.20, -0.15, -0.10, 0, 0.10, 0.20):
        shocks.append(
            {
                "spot_change": ds,
                "pnl_usd_by_iv_shock": [
                    mark(ds, dv) - base + 100 * (natural - mid) for dv in (-0.05, 0, 0.15)
                ],
            }
        )
    # Spot/IV revaluation anchored to the observed mid so model basis isn't mistaken for P/L.
    ev = float(spread.payoff(spread.mean(), spread.sd)) / 100
    floor = max(natural, natural - ev + 0.25)
    start = math.ceil(mid * 100 - 1e-8)
    stop = math.ceil(floor * 100 - 1e-8)
    limits = list(dict.fromkeys(max(stop, start - offset) / 100 for offset in (0, 1, 2, 3)))
    if floor > mid:
        limits = []
    walk = {
        "strategy": spread.trade.name,
        "credit_mid": mid,
        "credit_natural": natural,
        "min_edge_per_share": 0.25,
        "reservation_credit": natural - ev + 0.25,
        "walk_floor": floor,
        "hypothetical_limits": limits,
        "wait_seconds": 30,
        "fill": "No fill inferred from quotes.",
        "equity": account,
        "max_loss_cap": 0.03,
        "unit_loss": unit_loss,
        "max_lots_before_other_limits": math.floor(0.03 * account / unit_loss),
    }
    tails = []
    st = positions["Short strangle"]
    p, k = [r.strike for _, r in st.trade.legs]
    for factor in (0.75, 1, 1.5):
        sd = factor * st.c.atm_iv(st.front) * math.sqrt(days(st.front) / 365)

        def mass(loss, sd=sd):
            lo = max(0, p - st.b - loss / 100)
            hi = k + st.b + loss / 100
            left = ndtr(math.log(lo / st.c.spot) / sd) if lo else 0
            right = ndtr(-math.log(hi / st.c.spot) / sd)
            return left + right

        var = brentq(lambda loss: mass(loss) - 0.05, 0, 1000 * st.c.spot)
        # Expected excess loss above VaR is the sum of two further OTM option expectations.
        lo = max(0, p - st.b - var / 100)
        hi = k + st.b + var / 100
        mean = st.c.spot * math.exp(sd**2 / 2)
        excess = vanilla(mean, hi, sd, "call") + (vanilla(mean, lo, sd, "put") if lo else 0)
        cvar = var + 100 * excess / 0.05
        tails.append(
            {
                "mu": 0,
                "s": sd,
                "VaR95_loss": var,
                "CVaR95_loss": cvar,
                "max_lots_at_2500": math.floor(2500 / cvar),
            }
        )
    edge = positions["Edge-filtered long call"]
    _, leg = edge.trade.legs[0]
    fair = float(vanilla(edge.mean(), leg.strike, edge.sd, "call"))
    return {
        "kelly": kelly_report,
        "stress_trade": spread.trade.name,
        "iv_shock_points": [-5, 0, 15],
        "stress_grid": shocks,
        "stress_base_mid_ivs": fitted,
        "execution_walk": walk,
        "short_strangle_tails": tails,
        "gp_up_probability": ndtr(gp.mu / gp.sd),
        "gp_q10_q50_q90": [gp.c.spot * math.exp(gp.mu + gp.sd * ndtri(q)) for q in (0.1, 0.5, 0.9)],
        "microstructure_call": {
            "forecast_intrinsic": fair,
            "reservation": fair - 0.25,
            "half_spread_over_mid_edge": (leg.ask - leg.mid) / (fair - leg.mid),
        },
    }


def tables(c):
    parts = []
    for e in c.dates:
        rows = []
        ages = []
        for k in c.display[e]:
            cells = [f"{k:g}"]
            for side in ("call", "put"):
                r = c.quote(side, k, e)
                ages.append(r.age_seconds)
                cells += [
                    f"{r.bid:.2f}",
                    f"{r.ask:.2f}",
                    f"{r.mid:.3f}",
                    f"{100*r.implied_volatility:.2f}",
                    f"{r.delta:.4f}",
                ]
            rows.append(" & ".join(cells) + r" \\")
        caption = (
            f"{c.symbol} {e} ({days(e)} DTE). Alpaca OPRA feed, archived 1-minute samples; "
            rf"25 Nov 2026, 15:30 ET. SIP midpoint \${c.spot:.3f}. Option quote age "
            f"(min/median/max): {min(ages):.2f}/{np.median(ages):.2f}/{max(ages):.2f} s. "
            r"Prices in dollars per share; IV in percent."
        )
        parts += [
            r"\begin{table}[htbp]\centering",
            r"\scriptsize\setlength{\tabcolsep}{2pt}",
            r"\resizebox{\linewidth}{!}{\begin{tabular}{@{}r*{10}{r}@{}}\toprule",
            r"& \multicolumn{5}{c}{Calls} & \multicolumn{5}{c}{Puts} \\",
            r"\cmidrule(lr){2-6}\cmidrule(l){7-11}",
            r"$K$ & Bid & Ask & Mid & IV & $\Delta$ & Bid & Ask & Mid & IV & $\Delta$ \\",
            r"\midrule",
            *rows,
            r"\bottomrule\end{tabular}}",
            r"\caption{" + caption + "}",
            r"\label{tab:real-" + c.symbol.lower() + "-" + str(e) + "}",
            r"\end{table}",
            "",
        ]
    return "\n".join(parts)


METHODS = """Sample 2026-11-25 20:30:00 UTC (15:30 ET). Alpaca OPRA options and SIP stock
midpoints. Sample age is measured from each exchange quote timestamp to the sample label.
Every price and vendor Greek in the CSV is from that minute. Stock trades use the SIP
mid as a proxy because the archive records no stock bid/ask or depth. Natural option cash
uses ask for buys and bid for sales, subject to the displayed size; it is not a fill.
Dollar amounts are per package of 100-share contracts, before fees, carry, borrow and
dividends. Max loss is an unsigned loss. Cash received is positive. Greeks are signed
delta shares, gamma shares/$, theta $/calendar day, vega $/IV point and rho $/rate point.
SOFI's 25-delta wings are outside the archived slice: do not extrapolate.

Physical log returns are N(mu,s²) over the stated calendar-day horizon. Each scenario uses
the factors in FORECAST times the horizon ATM volatility, the mean of the nearest-strike
archived call and put IVs times sqrt(DTE/365). These are assumptions, not estimated signals.
For time spreads, the residual call is marked at zero carry using the same-strike forward
call IV, conditional on that IV holding at the front expiry. Single-expiry charts use exact
intrinsic payoffs. A wheel cycle requires a future quote: its second phase is explicitly
conditional, and entry Greeks for each phase are separate. The archive does not establish
future fills, OI, volume, fees, dividends, borrow availability, GP signals or IV percentile.
Preferred strike, tenor and premium screens are discussed per entry; the two specified SPY
expiries are retained even for short-tenor examples.

Parity uses K + call bid − put ask through K + call ask − put bid. Check both spot (zero
carry) and the ATM synthetic forward midpoint (a unit-discount diagnostic). American
exercise, dividends, financing and asynchronous quotes can move these intervals. An
out-of-band result is reported as observed, not repaired or treated as executable arbitrage.
IV bands invert the **bid and ask independently** at zero carry, so their levels can
differ from the vendor IV. Straddle mid is an approximate absolute move about the listed
ATM strike. RR25 interpolates IV linearly between adjacent strikes in absolute delta
separately on each side; sign is call minus put. No extrapolation.

Realized volatility uses sqrt(252 × mean(squared log close returns)) through the previous
completed session. The stress grid is per one SPY bull put spread at entry, constant tenor,
each leg's zero-carry mid-implied IV shifted in parallel. It adds the zero-carry BSM mark change
to the observed entry P/L at midpoint. The walk is a hypothetical penny-limit sequence.
The sizing examples may yield zero affordable contracts. Do not round up."""


def clean(obj):
    if isinstance(obj, dict):
        return {k: clean(v) for k, v in obj.items()}
    if isinstance(obj, tuple | list):
        return [clean(v) for v in obj]
    if isinstance(obj, float | np.floating):
        if math.isinf(obj):
            return "unbounded"
        if not math.isfinite(obj):
            raise ValueError("Non-finite ledger value")
        return round(float(obj), 10)
    return obj


def formatted(obj):
    return json.dumps(clean(obj), ensure_ascii=False, allow_nan=False)


def desk_text(book):
    desk = book["desk"]
    k = desk["kelly"]
    w = desk["execution_walk"]
    m = desk["microstructure_call"]
    rv = book["rv"]
    out = [
        "## Risk and execution",
        "",
        f"SPY realized volatility through {rv['last']}: **{rv['rv20']:.2%}** (20 sessions) and "
        f"**{rv['rv60']:.2%}** (60). Source: {rv['source']}.",
        "",
        f"The GP scenario assigns {desk['gp_up_probability']:.2%} probability to a rally; "
        "10th / 50th / 90th percentile spots are "
        + " / ".join(f"{x:.2f}" for x in desk["gp_q10_q50_q90"])
        + ".",
        f"The edge-filtered call's forecast expiry value is {m['forecast_intrinsic']:.3f}; "
        f"maximum debit after a $0.25/share reserve is {m['reservation']:.3f}.",
        "",
        f"**Kelly.** One {k['strategy']} risks ${k['unit_loss']:,.2f}. "
        f"Exact Kelly is {k['exact']:.2%}, quarter Kelly {k['quarter']:.2%}. A {k['cap']:.0%} "
        f"loss cap on ${k['equity']:,.0f} admits **{k['lots']}** spreads.",
        "",
        "**Instantaneous stress P/L (USD), one bull put spread**",
        "",
        "| Spot move | −5 IV points | Flat IV | +15 IV points |",
        "|---:|---:|---:|---:|",
    ]
    for row in desk["stress_grid"]:
        out.append(
            f"| {row['spot_change']:+.0%} | "
            + " | ".join(f"{v:,.2f}" for v in row["pnl_usd_by_iv_shock"])
            + " |"
        )
    out += [
        "",
        "**Short strangle expiry tail losses (USD), μ = 0**",
        "",
        "| Horizon log SD | 95% VaR | 95% expected shortfall | Lots on $2,500 |",
        "|---:|---:|---:|---:|",
    ]
    for row in desk["short_strangle_tails"]:
        out.append(
            f"| {row['s']:.4f} | {row['VaR95_loss']:,.2f} | {row['CVaR95_loss']:,.2f} "
            f"| {row['max_lots_at_2500']} |"
        )
    out += [
        "",
        f"**Execution walk.** Bull put credit: midpoint {w['credit_mid']:.3f}, "
        f"natural {w['credit_natural']:.2f}, walk floor {w['walk_floor']:.2f}. "
        f"Illustrative limits at {w['wait_seconds']}-second intervals: "
        + " → ".join(f"{v:.2f}" for v in w["hypothetical_limits"])
        + f". The 3% loss cap on $50,000 allows {w['max_lots_before_other_limits']} spreads; "
        "this walk is for pricing illustration only. No trade or fill was observed.",
        "",
    ]
    return out


def markdown(book):
    lines = ["# Archived option examples", "", METHODS, "", "## Surface and market checks", ""]
    for sym, info in book["markets"].items():
        lines.extend(
            [
                f"### {sym}",
                "",
                f"SIP mid {info['spot']:.3f} at {info['stock_quote_time']}. "
                f"ATM forward IV {info['forward_iv']:.3%}.",
                "",
            ]
        )
        lines.append(
            "Under the constant-background event model, the inferred jump variance is "
            f"{info['constant_diffusion_implied_jump_variance']:.6f}; this does not "
            "identify an event.\n"
        )
        for s, par in zip(info["expiries"], info["parity"], strict=True):
            rr = s["rr25_call_minus_put_pts"]
            rr_text = "unavailable (no bracket)" if rr is None else f"{rr:.3f}"
            lines += [
                f"**{s['expiry']} · {s['dte']} DTE · ATM {s['atm_strike']:g}**",
                "",
                f"- Archived ATM call / put IV {s['atm_call_iv']:.2%} / "
                f"{s['atm_put_iv']:.2%}; mean {s['atm_iv']:.2%}. Total variance "
                f"{s['total_variance']:.6f}; one-sigma dollar move {s['sigma_move']:.3f}.",
                f"- ATM straddle bid / mid / ask {s['straddle_bid']:.3f} / "
                f"{s['straddle_mid']:.3f} / {s['straddle_ask']:.3f}; mid "
                f"{s['straddle_mid_pct']:.3f}% of spot.",
                f"- ATM bid/ask IV bands (decimals): call {formatted(s['atm_call_iv_band'])}; "
                f"put {formatted(s['atm_put_iv_band'])}.",
                f"- ATM straddle gamma {s['atm_straddle_gamma']:.3f} shares/$ and daily theta "
                f"{s['atm_straddle_theta_per_day']:.2f} imply a delta-hedged one-day "
                f"breakeven move of {s['delta_hedged_one_day_breakeven_move']:.3f} dollars.",
                f"- RR25 (vol points): {rr_text}. Brackets below "
                "(strike, signed delta, IV); weight applies to second bracket.",
                f"  - Call {formatted(s['rr25_call'])}",
                f"  - Put {formatted(s['rr25_put'])}",
                f"- Of {par['strikes']} checked strike pairs, "
                f"{len(par['zero_carry_outside'])} exclude zero-carry spot and "
                f"{len(par['atm_forward_outside'])} exclude the ATM synthetic forward "
                f"{par['atm_synthetic_forward']:.3f}. Fitting both prepaid forward and discount "
                f"factor across strikes needs a minimum extra spread tolerance of "
                f"${par['minimum_uniform_spread_slack_usd']:.4f}/share. Intervals in ledger.json.",
                "",
            ]
        lines += [
            "**Front OTM wing IV bands and contract Greeks**",
            "",
            "| Strike | Side | Bid IV | Vendor IV | Ask IV | Call Δ / Γ / Θ / ν | "
            "Put Δ / Γ / Θ / ν |",
            "|---:|---|---:|---:|---:|---:|---:|",
        ]
        for r in info["front_surface"]:
            bands = r["bid_ask_iv"]
            cells = [
                " / ".join(f"{r[key][g]:.2f}" for g in GREEKS[:4])
                for key in ("call_greeks", "put_greeks")
            ]
            lines.append(
                f"| {r['strike']:g} | {r['otm_side']} | {bands[0]:.2%} | "
                f"{r['archived_otm_iv']:.2%} | {bands[1]:.2%} | " + " | ".join(cells) + " |"
            )
        lines.append("")
        for q in info["quote_examples"]:
            lines.append(
                f"- {q['contract']}: {q['bid']:.2f} × {q['ask']:.2f}, size "
                f"{q['bid_size']} × {q['ask_size']}, mid {q['mid']:.3f}, "
                f"spread {q['relative_spread_pct']:.2f}%, microprice {q['microprice']:.4f}."
            )
        lines.append("")
    lines += desk_text(book) + ["## Strategy ledger", ""]
    for row in book["strategies"]:

        def usd(value):
            return f"{value:,.2f}" if isinstance(value, int | float) else value

        lines += [
            f"### {row['name']}",
            "",
            "Source: " + row["source"] + ". "
            f"{row['underlying']} {row['dte']} days. " + row["note"],
            "",
        ]
        if "phase1_put" in row:
            r = row["phase1_put"]
            lines += [
                f"- Phase 1 sell 1 {r['contract']} at {r['bid']}; unassigned P/L "
                f"{row['phase1_unassigned_profit_usd']:.2f}. Phase 1 Greeks "
                f"{formatted(row['phase1_greeks'])}. Below: conditional assigned branch."
            ]
        if row["stock_shares"]:
            lines.append(f"- Stock {row['stock_shares']:+} shares at {row['stock_basis']:g}.")
        for r in row["legs"]:
            lines.append(
                f"- {r['side']} {r['qty']} {r['contract']} at "
                f"{r['ask'] if r['side']=='buy' else r['bid']:.2f} "
                f"(mid {r['mid']:.3f}, Δ {r['delta']:.4f})."
            )
        lines += [
            "",
            f"Option cash, natural / mid: {usd(row['natural_option_cash_usd'])} / "
            f"{usd(row['mid_option_cash_usd'])}. Including shares: "
            f"{usd(row['total_entry_cash_usd'])} / {usd(row['total_mid_cash_usd'])}. "
            f"Spread drag {usd(row['spread_drag_usd'])}. Max profit / loss: "
            f"{usd(row['max_profit_usd'])} / {usd(row['max_loss_usd'])}. "
            f"Breakevens: {', '.join(f'{v:.4f}' for v in row['breakevens'])}.",
            "",
            "Net Greeks: " + formatted(row["net_greeks"]) + ". "
            f"Physical μ {row['mu']:.6f}, s {row['s']:.6f}, "
            f"mean spot {row['physical_mean_spot']:.4f}, E[P/L] "
            f"{usd(row['expected_pl_usd'])}.",
        ]
        if "strike_gaps" in row:
            lines.append(
                "Adjacent strike widths: "
                + ", ".join(f"{w:g}" for w in row["strike_gaps"])
                + f". Absolute net premium / lowest width: "
                f"{row['absolute_premium_over_first_width']:.2%}."
            )
        if row["residual_iv"]:
            lines.append(
                f"Residual IV {row['residual_iv']:.4%}, high-spot asymptote "
                f"{row['upside_limit_usd']:.2f}."
            )
        lines += [
            "",
            "```tex",
            r"\paychart["
            + row["chart_options"]
            + "]"
            + "{"
            + row["underlying"]
            + " horizon spot (USD)}{%",
            "  " + row["coordinates"] + "}",
            "```",
            "",
        ]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive_root", type=Path)
    parser.add_argument("--refresh-bars", action="store_true")
    args = parser.parse_args()
    spy, sofi = (Chain(args.archive_root, s) for s in ("SPY", "SOFI"))
    trades = catalogue(spy, sofi)
    if {t.name for t in trades} != set(FORECAST) or len(trades) != len(FORECAST):
        raise ValueError("Catalogue and forecast keys disagree")
    sources = {
        p.stem: [
            i
            for i, s in enumerate(p.read_text().splitlines(), 1)
            if re.match(r"^\\paychart(?:\[|\{)", s)
        ]
        for p in (THEORY / "chapters").glob("*.tex")
    }
    if Counter(t.chapter for t in trades) != {k: len(v) for k, v in sources.items() if v}:
        raise ValueError("Chapter chart inventory has changed")
    positions = {t.name: Position(t) for t in trades}
    records = [positions[t.name].report(sources[t.chapter].pop(0)) for t in trades]
    markets = {}
    outputs = {}
    for c in (spy, sofi):
        a, b = c.dates
        slices = [slice_report(c, e) for e in c.dates]
        forward_iv = math.sqrt(
            (days(b) * c.atm_iv(b) ** 2 - days(a) * c.atm_iv(a) ** 2) / (days(b) - days(a))
        )
        examples = [quote_example(c.quote("call", k, a)) for k in (c.atm(a), c.strikes[a][-1])]
        checks = [parity(c, e) for e in c.dates]
        jump_variance = days(a) / 365 * (slices[0]["atm_iv"] ** 2 - forward_iv**2)
        markets[c.symbol] = {
            "constant_diffusion_implied_jump_variance": jump_variance,
            "spot": c.spot,
            "stock_quote_time": str(c.stock_timestamp),
            "expiries": slices,
            "front_surface": surface_rows(c),
            "forward_iv": forward_iv,
            "quote_examples": examples,
            "parity": checks,
        }
        outputs[THEORY / "generated" / f"chain_{c.symbol.lower()}.tex"] = tables(c)
        selected = c.frame[c.frame.contract_symbol.isin(c.used)]
        outputs[DATA / f"snapshot_{c.symbol.lower()}.csv"] = selected.to_csv(index=False)
    book = clean(
        {
            "methods": METHODS,
            "markets": markets,
            "rv": daily_vol(args.refresh_bars),
            "desk": desk_examples(positions),
            "strategies": records,
        }
    )
    outputs[DATA / "ledger.md"] = markdown(book)
    outputs[DATA / "ledger.json"] = (
        json.dumps(book, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    )
    for path, value in outputs.items():
        path.write_text(value, encoding="utf-8")
    print(f"Verified and wrote {len(records)} strategies and {len(markets)} markets.")


if __name__ == "__main__":
    main()
