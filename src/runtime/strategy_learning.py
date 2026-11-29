"""Prospective, bounded signal research for CloseGauss; never execution authorization.

Nightly forecasts are frozen before the next exchange session. The following close
compares baseline and candidate long-or-cash signals using the same fixed horizon,
actual selected-feed quotes, and costs. These are quote-mark diagnostics, not broker
fills or a simulation of stops, targets, portfolio allocation, or intraday AI reviews.
"""

from __future__ import annotations

import hashlib
import inspect
import json
import math
from collections import Counter, defaultdict
from datetime import datetime, timedelta
from pathlib import Path
from statistics import mean, stdev

from .evidence import EvidenceService, completed_bars
from .models import MarketEvent, StrategyApproval, TradingSession
from .store import digest, utc_json_time

EXPERIMENTS = "strategy_parameter_experiments"
FORECASTS = "strategy_parameter_forecasts"
OBSERVATIONS = "strategy_parameter_observations"
EVALUATIONS = "strategy_parameter_evaluations"
REJECTIONS = "strategy_parameter_rejections"
BOUNDS = {
    "momentum": {"short_period": (2, 60), "long_period": (5, 120), "threshold": (0, 0.05)},
    "trend_following": {"fast": (2, 60), "slow": (5, 120)},
    "mean_reversion": {
        "bb_period": (5, 60),
        "bb_std_dev": (1, 3),
        "rsi_period": (5, 40),
        "oversold_rsi": (10, 40),
        "overbought_rsi": (60, 90),
    },
}
INTEGER_PARAMETERS = {"short_period", "long_period", "fast", "slow", "bb_period", "rsi_period"}
MAX_ACTIVE = 6
MAX_PER_SESSION = 2
MAX_SYMBOLS = 12
# Fixed before observing any validation session; no proposal can relax these gates.
CRITERIA = {
    "minimum_sessions": 20,
    "minimum_candidate_trades": 30,
    "minimum_baseline_trades": 30,
    "minimum_disagreements": 10,
    "minimum_symbols": 2,
    "minimum_market_directions": 2,
    "minimum_evidence_coverage_fraction": 0.9,
    "minimum_paired_improvement_bps": 2.0,
    "maximum_sessions": 60,
    "decision_minutes_after_open": 60,
    "horizon_minutes": 60,
    "additional_round_trip_cost_bps": 4.0,
}
LIMITATIONS = (
    "Prospective one-unit quote-mark signal diagnostic; no broker fills are manufactured.",
    "Fixed horizon omits stop/target execution, portfolio sizing, news vetoes and AI decisions.",
    "Venue quotes do not establish available size, queue position or executable liquidity.",
    "Eligibility for further validation does not approve a strategy or authorize orders.",
)


def _time(value):
    return datetime.fromisoformat(value.replace("Z", "+00:00"))


def _strategy(name, parameters):
    from src.strategy.registry import get_strategy_registry

    return get_strategy_registry().create(name, parameters)


def _implementation(name):
    strategy = _strategy(name, {})
    root = Path(__file__).resolve().parents[1]
    paths = [Path(inspect.getfile(type(strategy)))] + [
        root / part
        for part in (
            "strategy/base.py",
            "strategy/utils.py",
            "strategy/registry.py",
            "analysis/technical_analysis.py",
            "runtime/evidence.py",
            "runtime/strategy_learning.py",
        )
    ]
    return digest(
        {
            str(path.relative_to(root)): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in paths
        }
    )


def _feed_contract(config):
    return {
        "data_profile": str(config.data_profile),
        "signal_timeframe": config.signal_timeframe,
        "stock_feed_policy": config.stock_feed_policy,
        "stock_confirmation_feed": config.stock_confirmation_feed,
        "stock_execution_feed": config.stock_execution_feed,
        "entitlement_boundary_buffer": config.entitlement_boundary_buffer,
        "maximum_additional_lag_seconds": config.maximum_additional_lag_seconds,
        "stock_quote_max_age_seconds": config.stock_quote_max_age_seconds,
        "max_quote_spread_pct": str(config.policy.max_quote_spread_pct),
        "data_policy_version": config.data_policy_version,
    }


def _rows(store, kind, scope, experiment_id, limit=10000, now=None):
    with store.lock:
        rows = store.db.execute(
            "SELECT body FROM records WHERE kind=? AND scope=? "
            "AND json_extract(body, '$.experiment_id')=? ORDER BY sequence DESC LIMIT ?",
            (kind, scope, experiment_id, max(limit, 1000) if now else limit),
        ).fetchall()
    values = [json.loads(row["body"]) for row in rows]
    return [row for row in values if now is None or _time(row["created_at"]) <= now][:limit]


def _source_known(row, now):
    body = json.loads(row["body"])
    fields = (
        ("received_at", "available_at")
        if row["kind"] in {"fills", "market_events", "news_versions"}
        else ("created_at", "received_at", "available_at", "as_of")
    )
    clocks = [body[name] for name in fields if body.get(name)]
    return bool(clocks) and all(_time(value) <= now for value in clocks)


def _proposal_parameters(approval, proposal):
    changes = proposal.get("parameter_changes", {})
    if isinstance(changes, list):
        if any(
            not isinstance(item, dict) or "parameter" not in item or "value" not in item
            for item in changes
        ):
            raise ValueError("STRUCTURED_PARAMETER_CHANGE_REQUIRED")
        if len({item["parameter"] for item in changes}) != len(changes):
            raise ValueError("DUPLICATE_PARAMETER_CHANGE")
        changes = {item["parameter"]: item["value"] for item in changes}
    if not isinstance(changes, dict) or not 1 <= len(changes) <= 2:
        raise ValueError("ONE_OR_TWO_SIGNAL_PARAMETERS_REQUIRED")
    changes = dict(changes)
    bounds = BOUNDS[approval.strategy_id]
    baseline = _strategy(approval.strategy_id, json.loads(approval.parameter_json)).params
    for key, value in changes.items():
        if key not in bounds:
            raise ValueError("SIGNAL_PARAMETERS_ONLY")
        if isinstance(value, bool) or not isinstance(value, int | float):
            raise ValueError("NUMERIC_PARAMETER_REQUIRED")
        low, high = bounds[key]
        if not math.isfinite(value) or not low <= value <= high:
            raise ValueError("PARAMETER_OUT_OF_BOUNDS")
        if key in INTEGER_PARAMETERS and int(value) != value:
            raise ValueError("INTEGER_LOOKBACK_REQUIRED")
        # Keep a single experiment local to the approved strategy, including zero thresholds.
        original = float(baseline[key])
        if original and not 0.5 <= value / original <= 2:
            raise ValueError("PARAMETER_CHANGE_TOO_LARGE")
        if key in INTEGER_PARAMETERS:
            changes[key] = int(value)
    candidate = {**baseline, **changes}
    pairs = {
        "momentum": ("short_period", "long_period"),
        "trend_following": ("fast", "slow"),
        "mean_reversion": ("oversold_rsi", "overbought_rsi"),
    }
    first, last = pairs[approval.strategy_id]
    if candidate[first] >= candidate[last]:
        raise ValueError("PARAMETER_ORDER_INVALID")
    if baseline == candidate:
        raise ValueError("NO_PARAMETER_CHANGE")
    return baseline, candidate


def learning_parameter_constraints(approvals):
    """Expose signal-only bounds to the discussion panel; risk knobs are absent."""
    result = []
    grouped = defaultdict(dict)
    for value in approvals:
        approval = StrategyApproval.model_validate(value)
        grouped[approval.strategy_id][approval.id] = approval
    for versions in grouped.values():
        if len(versions) != 1:
            continue
        approval = next(iter(versions.values()))
        if approval.asset_type != "stock" or approval.strategy_id not in BOUNDS:
            continue
        params = _strategy(approval.strategy_id, json.loads(approval.parameter_json)).params
        for name, (minimum, maximum) in BOUNDS[approval.strategy_id].items():
            current = params[name]
            if current:
                minimum, maximum = max(minimum, current * 0.5), min(maximum, current * 2)
            result.append(
                {
                    "strategy_id": approval.strategy_id,
                    "parameter": name,
                    "current_value": current,
                    "minimum": minimum,
                    "maximum": maximum,
                    "integer": name in INTEGER_PARAMETERS,
                }
            )
    return result


def register_parameter_experiments(store, scope, session, now, approvals, proposals, config):
    """Register small hypotheses against current approvals, retaining rejected attempts."""
    if not getattr(config, "close_learning_enabled", True):
        return []
    if now.utcoffset() is None:
        raise ValueError("registration requires a timezone-aware clock")
    if now < session.close:
        raise ValueError("registration requires a completed exchange session")
    existing = [
        row for row in store.list(EXPERIMENTS, scope, 1000) if _time(row["created_at"]) <= now
    ]
    active = sum(not _terminal(store, scope, row["id"], now) for row in existing)
    admitted = sum(row["registration_session_id"] == session.id for row in existing)
    accepted = []
    by_strategy = {}
    approval_ids = defaultdict(set)
    for item in approvals:
        approval = StrategyApproval.model_validate(item)
        if (
            approval.asset_type == "stock"
            and approval.strategy_id in BOUNDS
            and approval.account_id == config.account_id
            and approval.environment == config.environment
            and approval.expiry > now
            and config.data_profile in approval.profiles
            and config.execution_mode in approval.execution_modes
            and (not config.strategy_allowlist or approval.strategy_id in config.strategy_allowlist)
        ):
            by_strategy[approval.strategy_id] = approval
            approval_ids[approval.strategy_id].add(approval.id)
    for proposal in list(proposals)[:12]:
        if hasattr(proposal, "model_dump"):
            proposal = proposal.model_dump(mode="json")
        key = digest([scope, session.id, proposal])
        if store.get(REJECTIONS, key):
            continue
        try:
            if not isinstance(proposal, dict):
                raise ValueError("STRUCTURED_PROPOSAL_REQUIRED")
            if len(approval_ids.get(proposal.get("strategy_id"), ())) > 1:
                raise ValueError("AMBIGUOUS_STRATEGY_APPROVAL")
            approval = by_strategy.get(proposal.get("strategy_id"))
            if approval is None:
                raise ValueError("CURRENT_STOCK_APPROVAL_REQUIRED")
            if not str(proposal.get("hypothesis", "")).strip():
                raise ValueError("TESTABLE_HYPOTHESIS_REQUIRED")
            source_ids = proposal.get("rationale_source_ids", proposal.get("source_ids", ()))
            if (
                not isinstance(source_ids, tuple | list)
                or not 1 <= len(source_ids) <= 64
                or any(not isinstance(key, str) or not key for key in source_ids)
            ):
                raise ValueError("RATIONALE_EVIDENCE_REQUIRED")
            for source_id in source_ids:
                with store.lock:
                    sources = store.db.execute(
                        "SELECT kind, body FROM records WHERE scope=? AND id=?", (scope, source_id)
                    ).fetchall()
                if not any(_source_known(row, now) for row in sources):
                    raise ValueError("UNKNOWN_OR_FUTURE_RATIONALE_SOURCE")
            baseline, candidate = _proposal_parameters(approval, proposal)
            symbols = tuple(
                symbol
                for symbol in config.symbols
                if not approval.symbols or symbol in approval.symbols
            )[:MAX_SYMBOLS]
            if not symbols:
                raise ValueError("APPROVED_SYMBOLS_REQUIRED")
            source_hash = _implementation(approval.strategy_id)
            contract = _feed_contract(config)
            experiment_id = digest([scope, approval.id, baseline, candidate, source_hash, contract])
            previous = store.get(EXPERIMENTS, experiment_id)
            if previous and _time(previous["created_at"]) > now:
                raise ValueError("FUTURE_REGISTRATION_COLLISION")
            if previous:
                accepted.append(experiment_id)
                continue
            if admitted >= min(
                MAX_PER_SESSION, getattr(config, "learning_max_new_experiments", 2)
            ) or active >= min(MAX_ACTIVE, getattr(config, "learning_max_active_experiments", 6)):
                raise ValueError("EXPERIMENT_BUDGET_EXHAUSTED")
            if config.stock_feed_policy == "auto" and config.stock_confirmation_feed is None:
                raise ValueError("FEED_ENTITLEMENT_UNRESOLVED")
            record = {
                "id": experiment_id,
                "created_at": now.isoformat(),
                "session_id": session.id,
                "registration_session_id": session.id,
                "strategy_id": approval.strategy_id,
                "strategy_version": approval.strategy_version,
                "approval_id": approval.id,
                "approval_expires_at": approval.expiry.isoformat(),
                "minimum_history": approval.minimum_history,
                "hypothesis": str(proposal["hypothesis"])[:2000],
                "source_ids": list(source_ids),
                "baseline_parameters": baseline,
                "candidate_parameters": candidate,
                "implementation_hash": source_hash,
                "feed_contract": contract,
                "symbols": list(symbols),
                "criteria": {
                    **CRITERIA,
                    "minimum_sessions": max(20, getattr(config, "learning_min_sessions", 20)),
                    "maximum_sessions": max(60, 3 * getattr(config, "learning_min_sessions", 20)),
                    "additional_round_trip_cost_bps": float(
                        getattr(config, "learning_cost_bps", 5)
                    ),
                },
                "entry_bound_pct": str(approval.entry_bound_pct),
                "execution_eligible": False,
                "status": "PROSPECTIVE_RESEARCH",
                "evidence_kind": "prospective_quote_mark_diagnostic",
                "limitations": list(LIMITATIONS),
            }
            store.put(EXPERIMENTS, record, scope)
            accepted.append(experiment_id)
            active += 1
            admitted += 1
        except (ValueError, TypeError, KeyError) as exc:
            store.put(
                REJECTIONS,
                {
                    "id": key,
                    "created_at": now.isoformat(),
                    "session_id": session.id,
                    "proposal": proposal,
                    "reason": str(exc)[:200],
                    "execution_eligible": False,
                },
                scope,
            )
    return accepted


def _terminal(store, scope, experiment_id, now):
    rows = _rows(store, EVALUATIONS, scope, experiment_id, 1, now=now)
    return bool(
        rows
        and rows[0]["status"]
        in {
            "VALIDATION_CANDIDATE",
            "RETAIN_BASELINE",
            "CONTRACT_CHANGED",
            "EXPIRED",
        }
    )


def _forecast(store, scope, experiment, session, now, config, market_by_symbol, sessions):
    future = sorted((s for s in sessions if s.open > now), key=lambda s: s.open)
    if not future:
        return "NEXT_SESSION_UNAVAILABLE"
    target = future[0]
    import pandas as pd

    for symbol in experiment["symbols"]:
        forecast_id = digest([experiment["id"], target.id, symbol])
        if store.get(FORECASTS, forecast_id):
            continue
        events = [
            event
            for event in market_by_symbol.get(symbol, ())
            if event.feed == "sip"
            and event.quality_class == "genuine"
            and event.effective_event_time <= session.close
            and any(
                s.open < event.effective_event_time <= s.close
                and (event.interval_start is None or event.interval_start >= s.open)
                for s in sessions
            )
        ]
        bars = completed_bars(events, config.signal_timeframe, sessions)[-256:]
        record = {
            "id": forecast_id,
            "experiment_id": experiment["id"],
            "created_at": now.isoformat(),
            "session_id": session.id,
            "source_session_id": session.id,
            "approval_expired": now >= _time(experiment["approval_expires_at"]),
            "target_session_id": target.id,
            "symbol": symbol,
            "source_ids": [event.id for event in events[-2048:]],
            "bar_manifest_hash": digest([event.model_dump(mode="json") for event in bars]),
            "status": "INSUFFICIENT_HISTORY",
            "baseline": None,
            "candidate": None,
        }
        if (
            bars
            and bars[-1].effective_event_time == session.close
            and all(
                value is not None
                for value in (
                    bars[-1].price,
                    bars[-1].open_price,
                    bars[-1].high_price,
                    bars[-1].low_price,
                )
            )
        ):
            frame = pd.DataFrame(
                [
                    {
                        "timestamp": b.effective_event_time,
                        "open": float(b.open_price),
                        "high": float(b.high_price),
                        "low": float(b.low_price),
                        "close": float(b.price),
                        "volume": float(b.volume),
                    }
                    for b in bars
                    if None not in (b.price, b.open_price, b.high_price, b.low_price)
                ]
            )
            if len(frame) >= experiment["minimum_history"]:
                frame = frame.set_index("timestamp")
                outcomes = {}
                for arm in ("baseline", "candidate"):
                    strategy = _strategy(experiment["strategy_id"], experiment[f"{arm}_parameters"])
                    price = float(frame.iloc[-1]["close"])
                    signal = strategy.get_signal(symbol, session.close, price, {}, frame)
                    plan = (
                        strategy.get_action_plan(signal, price, session.close) if signal else None
                    )
                    outcomes[arm] = (
                        None
                        if signal is None
                        else {
                            "signal": signal.signal,
                            "reason": signal.reason,
                            "reference_price": price,
                            "stop_price": plan.stop_loss if plan else None,
                            "target_price": plan.take_profit if plan else None,
                        }
                    )
                if all(outcomes.values()):
                    record.update(outcomes, status="FROZEN")
        store.put(FORECASTS, record, scope)
    return None


def _bar_source_ids(evidence, bar, decision):
    """Resolve derived-bar citations to the immutable source minutes known at decision time."""
    if evidence.store.get("market_events", bar.id):
        return [bar.id]
    if bar.interval_start is None:
        return []
    with evidence.store.lock:
        rows = evidence.store.db.execute(
            "SELECT body FROM records WHERE kind='market_events' AND scope=? "
            "AND json_extract(body, '$.symbol')=? AND json_extract(body, '$.feed')=? "
            "AND json_extract(body, '$.event_type')='bar' "
            "AND json_extract(body, '$.timeframe')='1Min' "
            f"AND {utc_json_time('effective_event_time')}>? "
            f"AND {utc_json_time('effective_event_time')}<=? ORDER BY sequence DESC LIMIT 10000",
            (
                evidence.scope,
                bar.symbol,
                bar.feed,
                bar.interval_start.replace(tzinfo=None).isoformat(timespec="microseconds"),
                bar.effective_event_time.replace(tzinfo=None).isoformat(timespec="microseconds"),
            ),
        ).fetchall()
    eligible = [MarketEvent.model_validate_json(row["body"]) for row in rows]
    latest = {}
    for event in sorted(eligible, key=lambda item: (item.available_at, item.source_version)):
        if (
            event.complete
            and event.quality_class == "genuine"
            and event.available_at <= decision
            and event.received_at <= decision
        ):
            latest[event.effective_event_time] = event
    ids = [latest[stamp].id for stamp in sorted(latest)]
    return ids if digest(ids) == bar.id else []


def _observe(experiment, forecast, session, now, config, evidence):
    criteria = experiment["criteria"]
    decision = session.open + timedelta(minutes=criteria["decision_minutes_after_open"])
    finish = decision + timedelta(minutes=criteria["horizon_minutes"])
    result = {
        "id": digest([forecast["id"], session.id]),
        "experiment_id": experiment["id"],
        "forecast_id": forecast["id"],
        "session_id": session.id,
        "session_date": session.session_date,
        "symbol": forecast["symbol"],
        "created_at": now.isoformat(),
        "decision_at": decision.isoformat(),
        "mark_at": finish.isoformat(),
        "status": "INSUFFICIENT_DATA",
        "reason": "FORECAST_UNAVAILABLE",
        "evidence_kind": "prospective_quote_mark_diagnostic",
        "execution_eligible": False,
        "baseline_return_bps": None,
        "candidate_return_bps": None,
        "paired_improvement_bps": None,
        "source_ids": [],
    }
    if forecast["status"] != "FROZEN":
        return result
    if _time(forecast["created_at"]) >= session.open:
        return {**result, "reason": "FORECAST_NOT_PROSPECTIVE"}
    if finish >= session.close or finish > now:
        return {**result, "reason": "HORIZON_UNAVAILABLE"}
    bars = evidence.confirmation_market(decision, forecast["symbol"], sessions=(session,))
    bars = [
        bar
        for bar in bars
        if bar.feed == (config.stock_confirmation_feed or "sip")
        and bar.quality_class == "genuine"
        and session.open < bar.effective_event_time <= decision
    ]
    bars = completed_bars(bars, config.signal_timeframe, (session,))
    if not bars or bars[-1].price is None:
        return {**result, "reason": "MATCHING_CONFIRMATION_UNAVAILABLE"}
    bar_source_ids = _bar_source_ids(evidence, bars[-1], decision)
    if not bar_source_ids:
        return {**result, "reason": "CONFIRMATION_LINEAGE_UNAVAILABLE"}
    entry = evidence.current_quote(
        forecast["symbol"],
        decision,
        config.stock_execution_feed,
        config.stock_quote_max_age_seconds,
    )
    exit_quote = evidence.current_quote(
        forecast["symbol"], finish, config.stock_execution_feed, config.stock_quote_max_age_seconds
    )
    if entry is None or exit_quote is None:
        return {**result, "reason": "MATCHING_CURRENT_QUOTES_UNAVAILABLE"}
    if (entry.ask - entry.bid) / entry.ask > config.policy.max_quote_spread_pct:
        return {**result, "reason": "SPREAD_TOO_WIDE"}
    quote_return = float(exit_quote.bid / entry.ask - 1) * 10000
    net_return = quote_return - criteria["additional_round_trip_cost_bps"]
    result.update(
        status="SCORED",
        reason=None,
        source_ids=[*bar_source_ids, entry.id, exit_quote.id],
        confirmation_bar_id=bars[-1].id,
        entry_ask=str(entry.ask),
        exit_bid=str(exit_quote.bid),
        confirmation_feed=bars[-1].feed,
        execution_feed=entry.feed,
        market_direction="up" if exit_quote.bid > entry.ask else "down",
    )
    for arm in ("baseline", "candidate"):
        signal = forecast[arm]
        trade = (
            signal["signal"] == "BUY"
            and float(bars[-1].price) > signal["reference_price"]
            and float(entry.ask)
            <= signal["reference_price"] * (1 + float(experiment["entry_bound_pct"]))
        )
        result[f"{arm}_action"] = "LONG" if trade else "CASH"
        result[f"{arm}_return_bps"] = net_return if trade else 0.0
    result["paired_improvement_bps"] = (
        result["candidate_return_bps"] - result["baseline_return_bps"]
    )
    return result


def _summary(experiment, observations):
    scored = [row for row in observations if row["status"] == "SCORED"]
    grouped = defaultdict(list)
    for row in scored:
        grouped[row["session_date"]].append(row["paired_improvement_bps"])
    # Average symbols within each session before inference: correlated symbols are
    # not treated as independent daily samples. This remains a research gate.
    daily = [mean(grouped[key]) for key in sorted(grouped)]
    improvement = mean(daily) if daily else None
    error = stdev(daily) / math.sqrt(len(daily)) if len(daily) > 1 else None
    criteria = experiment["criteria"]
    baseline_trades = sum(row["baseline_action"] == "LONG" for row in scored)
    candidate_trades = sum(row["candidate_action"] == "LONG" for row in scored)
    disagreements = sum(row["baseline_action"] != row["candidate_action"] for row in scored)
    symbols = len({row["symbol"] for row in scored})
    directions = len({row["market_direction"] for row in scored})
    coverage = len(scored) / len(observations) if observations else None
    enough = (
        len(daily) >= criteria["minimum_sessions"]
        and baseline_trades >= criteria["minimum_baseline_trades"]
        and candidate_trades >= criteria["minimum_candidate_trades"]
        and disagreements >= criteria["minimum_disagreements"]
        and symbols >= criteria["minimum_symbols"]
        and directions >= criteria["minimum_market_directions"]
        and coverage >= criteria["minimum_evidence_coverage_fraction"]
    )
    split = max(1, len(daily) // 2)
    stable = bool(len(daily) > 1 and mean(daily[:split]) > 0 and mean(daily[split:]) > 0)
    # Conservative exploratory 3-SE gate accounts partly for the bounded search;
    # it is explicitly not a confidence guarantee or an execution promotion.
    promising = (
        enough and stable and improvement - 3 * error > criteria["minimum_paired_improvement_bps"]
    )
    attempted = len({row["session_id"] for row in observations})
    status = (
        "VALIDATION_CANDIDATE"
        if promising
        else (
            "RETAIN_BASELINE"
            if attempted >= criteria["maximum_sessions"]
            else "INSUFFICIENT_EVIDENCE"
        )
    )
    return {
        "status": status,
        "scored_sessions": len(daily),
        "attempted_sessions": attempted,
        "paired_observations": len(scored),
        "baseline_trades": baseline_trades,
        "total_observations": len(observations),
        "evidence_coverage_fraction": coverage,
        "candidate_trades": candidate_trades,
        "disagreements": disagreements,
        "symbols": symbols,
        "market_directions": directions,
        "mean_daily_paired_improvement_bps": improvement,
        "daily_standard_error_bps": error,
        "stable_across_time_halves": stable,
        "missing_data_reasons": dict(
            Counter(row["reason"] for row in observations if row["status"] != "SCORED")
        ),
    }


def evaluate_parameter_experiments(store, scope, session, now, config):
    """Score only pre-registered future forecasts, then freeze the next session's pair."""
    if now.utcoffset() is None:
        raise ValueError("evaluation requires a timezone-aware clock")
    if not getattr(config, "close_learning_enabled", True) or now < session.close:
        return []
    evidence = EvidenceService(store, config, scope)
    sessions = [TradingSession.model_validate(row) for row in store.list("sessions", scope)]
    if not any(s.id == session.id for s in sessions):
        sessions.append(session)
    results = []
    market_by_symbol = None
    # Old/terminal experiments cannot crowd active ones out of the bounded work set.
    active = [
        row
        for row in store.list(EXPERIMENTS, scope, 1000)
        if _time(row["created_at"]) <= now and not _terminal(store, scope, row["id"], now)
    ][: min(MAX_ACTIVE, getattr(config, "learning_max_active_experiments", 6))]
    for experiment in active:
        evaluation_id = digest([experiment["id"], session.id])
        previous = store.get(EVALUATIONS, evaluation_id)
        if previous:
            if _time(previous["created_at"]) <= now:
                results.append(previous)
            continue
        summary = {"status": "INSUFFICIENT_EVIDENCE"}
        if experiment["feed_contract"] != _feed_contract(config) or experiment[
            "implementation_hash"
        ] != _implementation(experiment["strategy_id"]):
            summary = {"status": "CONTRACT_CHANGED"}
        else:
            for forecast in _rows(store, FORECASTS, scope, experiment["id"], 1000, now=now):
                if forecast["target_session_id"] != session.id:
                    continue
                observation_id = digest([forecast["id"], session.id])
                if not store.get(OBSERVATIONS, observation_id):
                    store.put(
                        OBSERVATIONS,
                        _observe(experiment, forecast, session, now, config, evidence),
                        scope,
                    )
            observations = _rows(store, OBSERVATIONS, scope, experiment["id"], now=now)
            summary = _summary(experiment, observations)
            if summary["status"] == "INSUFFICIENT_EVIDENCE":
                if market_by_symbol is None:
                    market_by_symbol = defaultdict(list)
                    for event in evidence.market(now, event_type="bar"):
                        market_by_symbol[event.symbol].append(event)
                summary["forecast_issue"] = _forecast(
                    store, scope, experiment, session, now, config, market_by_symbol, sessions
                )
        result = {
            "id": evaluation_id,
            "experiment_id": experiment["id"],
            "session_id": session.id,
            "created_at": now.isoformat(),
            **summary,
            "approval_expired": now >= _time(experiment["approval_expires_at"]),
            "adoption_requires_current_approval": True,
            "execution_eligible": False,
            "approval_changed": False,
            "recommendation": (
                "Consider a separate prospective full-execution validation; retain approved parameters."
                if summary["status"] == "VALIDATION_CANDIDATE"
                else "Retain approved parameters."
            ),
            "evidence_kind": "prospective_quote_mark_diagnostic",
            "limitations": list(LIMITATIONS),
        }
        store.put(EVALUATIONS, result, scope)
        results.append(result)
    return results
