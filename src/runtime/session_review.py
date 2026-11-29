"""End-of-session journal reconstructed from the account's recorded decisions and fills.

This reader never changes trading authority. Profit attribution uses confirmed fill
increments and immutable order intents; current holdings and order states cannot
stand in for fills or reconstruct a historical execution price.
"""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from datetime import UTC, datetime
from decimal import Decimal, InvalidOperation

from .store import digest

REVIEW_TYPE = "CLOSED_SESSION_REVIEW"
MAX_RECORDS = 5000
MAX_DETAILS = 24
MAX_EVIDENCE = 100
MAX_REVIEW_BYTES = 64_000
TIMESTAMPS = (
    "created_at",
    "received_at",
    "available_at",
    "broker_filled_at",
    "signal_as_of",
    "effective_event_time",
    "observed_at",
    "as_of",
)


def latest_session_journal(store, scope, session_id=None):
    query = (
        "SELECT body FROM records WHERE kind='session_reviews' AND scope=? "
        "AND json_extract(body, '$.review_type')=?"
    )
    args = [scope, REVIEW_TYPE]
    if session_id is not None:
        query += " AND json_extract(body, '$.session_id')=?"
        args.append(session_id)
    with store.lock:
        row = store.db.execute(query + " ORDER BY sequence DESC LIMIT 1", args).fetchone()
    return json.loads(row["body"]) if row else None


def _time(value):
    try:
        stamp = value if isinstance(value, datetime) else datetime.fromisoformat(str(value))
        return stamp.astimezone(UTC) if stamp.utcoffset() is not None else None
    except (TypeError, ValueError, OverflowError):
        return None


def _number(value):
    try:
        result = Decimal(str(value))
        return result if result.is_finite() else None
    except (InvalidOperation, TypeError, ValueError):
        return None


def _known_at(row, now):
    # received_at is the ledger's fill observation clock; fills do not contain
    # created_at. All present availability clocks must be resolved and in the past.
    clocks = [
        row[key]
        for key in ("created_at", "received_at", "available_at", "as_of")
        if row.get(key) is not None
    ]
    return bool(clocks) and all(
        _time(value) is not None and _time(value) <= now for value in clocks
    )


def _stamp(row):
    return _time(row.get("broker_filled_at") or row.get("received_at") or row.get("created_at"))


def _counts():
    return {
        "plans": 0,
        "candidates": 0,
        "signals": None,
        "rejections": 0,
        "no_trade_decisions": 0,
        "order_intents": 0,
        "orders": 0,
        "fills": 0,
        "closed_groups": 0,
        "open_groups": 0,
        "unknown_groups": 0,
        "risk_rejections": 0,
    }


def _fill_group(rows, intents, session):
    """FIFO attribution for a single instrument, preserving partial exit realization."""
    lots, reasons, symbols, cumulative = [], set(), set(), {}
    realized = Decimal(0)
    matched = Decimal(0)
    current_closes = 0
    for fill in sorted(
        rows,
        key=lambda row: (
            _stamp(row),
            _time(row.get("received_at")) or _stamp(row),
            _number(row.get("cumulative_quantity")) or 0,
            row["id"],
        ),
    ):
        intent = intents.get(fill.get("intent_id"), {})
        legs = intent.get("legs", [])
        quantity, price = _number(fill.get("quantity")), _number(fill.get("price"))
        executed = _time(fill.get("broker_filled_at"))
        if executed is None:
            reasons.add("FILL_EXECUTION_TIME_UNAVAILABLE")
        if len(legs) != 1:
            reasons.add("SINGLE_INSTRUMENT_FILL_ATTRIBUTION_REQUIRED")
            continue
        leg = legs[0]
        instrument = leg.get("instrument", {})
        multiplier = _number(instrument.get("multiplier"))
        if (
            quantity is None
            or quantity <= 0
            or price is None
            or price <= 0
            or multiplier is None
            or multiplier <= 0
        ):
            reasons.add("FILL_PRICE_QUANTITY_OR_MULTIPLIER_UNAVAILABLE")
            continue
        symbol = instrument.get("symbol")
        if not symbol:
            reasons.add("FILL_INSTRUMENT_UNAVAILABLE")
            continue
        symbols.add((symbol, multiplier))
        if len(symbols) != 1:
            reasons.add("MIXED_INSTRUMENT_GROUP")
            continue
        key = fill.get("local_order_id") or fill.get("order_id")
        previous = cumulative.get(key, Decimal(0))
        observed_total = _number(fill.get("cumulative_quantity"))
        if observed_total is not None and observed_total != previous + quantity:
            reasons.add("INCOMPLETE_FILL_INCREMENT_HISTORY")
        cumulative[key] = previous + quantity
        purpose, side = intent.get("purpose"), leg.get("side")
        if purpose == "open" and side in {"buy", "sell"}:
            lots.append([quantity, price, side])
        elif purpose == "close" and side in {"buy", "sell"}:
            in_session = executed is not None and session.open <= executed <= session.close
            current_closes += bool(in_session)
            remaining = quantity
            while remaining > 0 and lots:
                lot = lots[0]
                if lot[2] == side:
                    reasons.add("CLOSE_DIRECTION_MISMATCH")
                    break
                taken = min(remaining, lot[0])
                if in_session:
                    realized += (
                        taken * (price - lot[1]) * multiplier * (1 if lot[2] == "buy" else -1)
                    )
                    matched += taken
                lot[0] -= taken
                remaining -= taken
                if lot[0] == 0:
                    lots.pop(0)
            if remaining > 0:
                reasons.add("CLOSE_WITHOUT_COMPLETE_ENTRY_FILLS")
        else:
            reasons.add("FILL_INTENT_DIRECTION_UNAVAILABLE")
    return {
        "state": "UNKNOWN" if reasons else ("OPEN" if lots else "CLOSED"),
        "gross_realized_pnl": str(realized) if not reasons and current_closes else None,
        "matched_exit_quantity": str(matched) if not reasons else None,
        "open_quantity": str(sum((lot[0] for lot in lots), Decimal(0))) if not reasons else None,
        "uncertainties": sorted(reasons),
    }


def build_session_review(store, scope, session, now, *, lookback_sessions=20):
    """Return immutable-evidence observations; the caller persists the returned record.

    ``session`` is the completed trading session (not tomorrow's plan target).
    ``now`` bounds information availability; execution outcomes stop at session close.
    Counts cover recorded facts, never an inferred population of all signals/trades.
    """
    now = _time(now)
    if now is None or now < session.close:
        raise ValueError("session review requires an aware time at or after session close")
    limit = max(0, min(int(lookback_sessions), 20))
    uncertainties = {"SIGNAL_EVALUATIONS_NOT_FULLY_RECORDED", "NET_COSTS_NOT_RECORDED"}
    truncated = set()
    sources = {}

    def rows(kind):
        values = store.list(kind, scope, MAX_RECORDS + 1)
        if len(values) > MAX_RECORDS:
            truncated.add(kind)
        if any(
            not any(
                _time(row.get(key))
                for key in ("created_at", "received_at", "available_at", "as_of")
            )
            for row in values[:MAX_RECORDS]
        ):
            uncertainties.add("RECORD_AVAILABILITY_UNRESOLVED")
        return [row for row in values[:MAX_RECORDS] if _known_at(row, now)]

    def cite(kind, row):
        if row and row.get("id"):
            fields = {
                "plans": (
                    "strategy_id",
                    "strategy_version",
                    "approval_id",
                    "candidate_id",
                    "snapshot_id",
                    "target_session_id",
                    "data_profile",
                    "entry_rules",
                    "invalidation_rules",
                    "max_buy_price",
                    "risk_policy_id",
                ),
                "strategy_approvals": (
                    "strategy_id",
                    "strategy_version",
                    "parameter_json",
                    "required_feed",
                    "evidence_level",
                ),
                "candidates": ("symbol", "snapshot_id", "rationale"),
                "snapshots": ("target_session_id", "signal_timeframe", "data_context"),
                "order_intents": (
                    "plan_id",
                    "group_id",
                    "purpose",
                    "legs",
                    "order_type",
                    "limit_price",
                    "reference_price",
                    "reason",
                ),
                "fills": (
                    "order_id",
                    "local_order_id",
                    "intent_id",
                    "plan_id",
                    "group_id",
                    "quantity",
                    "cumulative_quantity",
                    "price",
                ),
                "session_reviews": ("session_id", "outcome", "rejections"),
                "incidents": ("reason", "intent_id", "order_id"),
            }.get(
                kind, ("plan_id", "intent_id", "approved", "outcome", "state", "reason", "reasons")
            )
            sources[(kind, row["id"])] = {
                "id": row["id"],
                "kind": kind,
                **{key: row[key] for key in TIMESTAMPS if row.get(key) is not None},
                **{
                    key: (
                        row[key][:1000]
                        if isinstance(row[key], str) and key != "parameter_json"
                        else row[key][:MAX_DETAILS] if isinstance(row[key], list) else row[key]
                    )
                    for key in fields
                    if row.get(key) is not None
                },
            }

    plans_all = {row["id"]: row for row in rows("plans")}
    plans = {
        key: row for key, row in plans_all.items() if row.get("target_session_id") == session.id
    }
    snapshots = {row["id"]: row for row in rows("snapshots")}
    candidates = [
        row
        for row in rows("candidates")
        if snapshots.get(row.get("snapshot_id"), {}).get("target_session_id") == session.id
        or row["id"] in {plan.get("candidate_id") for plan in plans.values()}
    ]
    intents_all = {row["id"]: row for row in rows("order_intents")}
    intents = {
        key: row
        for key, row in intents_all.items()
        if row.get("plan_id") in plans or (session.open <= (_stamp(row) or now) <= session.close)
    }
    counts = _counts()
    strategies = {}

    def strategy(name):
        name = name or "unattributed"
        return strategies.setdefault(
            name,
            {
                "strategy_id": name,
                "counts": _counts(),
                "parameters": [],
                "groups": [],
                "gross_realized_pnl": None,
            },
        )

    def add(field, name=None, amount=1):
        counts[field] += amount
        strategy(name)["counts"][field] += amount

    def intent_strategy(intent):
        plan = plans_all.get(intent.get("plan_id"), {})
        if not plan and intent.get("group_id"):
            entry = next(
                (
                    value
                    for value in intents_all.values()
                    if value.get("purpose") == "open"
                    and (value.get("group_id") or "group-" + value["id"]) == intent["group_id"]
                ),
                {},
            )
            plan = plans_all.get(entry.get("plan_id"), {})
        return plan.get("strategy_id")

    approvals = {row["id"]: row for row in rows("strategy_approvals")}

    def parameters(name, approval, context):
        if approval:
            cite("strategy_approvals", approval)
            setting = {
                "approval_id": approval["id"],
                "strategy_version": approval.get("strategy_version"),
                "parameter_json": approval.get("parameter_json"),
                "signal_as_of": context.get("signal_as_of"),
                "timeframes": sorted(
                    {
                        rule["timeframe"]
                        for rule in context.get("entry_rules", [])
                        if rule.get("timeframe")
                    }
                ),
                "data_profile": context.get("data_profile"),
            }
            if setting not in strategy(name)["parameters"]:
                strategy(name)["parameters"].append(setting)
        else:
            uncertainties.add("PLAN_APPROVAL_PARAMETERS_UNAVAILABLE")

    for plan in plans.values():
        name = plan.get("strategy_id")
        add("plans", name)
        cite("plans", plan)
        parameters(name, approvals.get(plan.get("approval_id")), plan)
    for snapshot in snapshots.values():
        if snapshot.get("target_session_id") != session.id:
            continue
        for key in snapshot.get("strategy_approval_ids", []):
            approval = approvals.get(key)
            if approval:
                context = snapshot.get("data_context", {})
                parameters(
                    approval.get("strategy_id"),
                    approval,
                    {**context, "entry_rules": [{"timeframe": snapshot.get("signal_timeframe")}]},
                )
                cite("snapshots", snapshot)
    for row in candidates:
        add("candidates", row.get("alternative", {}).get("strategy_id"))
        cite("candidates", row)
        snapshot = snapshots.get(row.get("snapshot_id"))
        cite("snapshots", snapshot)
    for row in intents.values():
        add("order_intents", intent_strategy(row))
        cite("order_intents", row)

    # Mutable order projections are used for order *existence* only. The latest
    # state/price/filled quantity may have changed after the requested boundary.
    for row in store.projected("orders", scope):
        if _known_at(row, now) and (
            row.get("session_id") == session.id or row.get("intent_id") in intents
        ):
            add("orders", intent_strategy(intents_all.get(row.get("intent_id"), {})))

    reviews = rows("session_reviews")
    current_reviews = [
        row
        for row in reviews
        if row.get("session_id") == session.id and row.get("review_type") != REVIEW_TYPE
    ]
    reasons = Counter()
    for row in current_reviews:
        if row.get("review_type") == "ROLLING_OBSERVATION":
            continue
        cite("session_reviews", row)
        if row.get("outcome") == "NO_TRADE":
            add("no_trade_decisions")
        for rejection in row.get("rejections", []):
            add("rejections", rejection.get("strategy"))
            reasons[str(rejection.get("reason", "UNSPECIFIED"))[:160]] += 1
    for kind in ("validations", "decisions", "research_reports", "plan_events"):
        for row in rows(kind):
            if row.get("plan_id") not in plans and row.get("session_id") != session.id:
                continue
            cite(kind, row)
            name = plans.get(row.get("plan_id"), {}).get("strategy_id")
            outcome = row.get("outcome", row.get("state"))
            if outcome == "NO_TRADE":
                add("no_trade_decisions", name)
            if outcome in {"REJECTED", "INVALIDATED", "DEFERRED", "ENTRY_EXPIRED"}:
                reasons[str(outcome)] += 1
            for reason in row.get("reasons", []) or [row.get("reason")]:
                if reason:
                    reasons[str(reason)[:160]] += 1
    for row in rows("risk_decisions"):
        if row.get("intent_id") in intents and row.get("approved") is False:
            add("risk_rejections", intent_strategy(intents[row["intent_id"]]))
            cite("risk_decisions", row)
            reasons.update(str(value)[:160] for value in row.get("reasons", []))

    group_fills = defaultdict(list)
    active_groups = set()
    for row in rows("fills"):
        when = _stamp(row)
        unassigned_time = not _time(row.get("broker_filled_at")) and row.get("intent_id") in intents
        if when is None or (when > session.close and not unassigned_time):
            continue
        intent = intents_all.get(row.get("intent_id"), {})
        group_id = row.get("group_id") or intent.get("group_id")
        if not group_id and intent.get("purpose") == "open":
            group_id = "group-" + intent["id"]
        group_id = group_id or "unattributed:" + row["id"]
        group_fills[group_id].append(row)
        if session.open <= when <= session.close:
            add("fills", intent_strategy(intent))
            active_groups.add(group_id)
        elif unassigned_time:
            active_groups.add(group_id)
            uncertainties.add("FILL_SESSION_TIME_UNRESOLVED")
    # Include managed entries attempted today even when no fill fact was recorded.
    for row in intents.values():
        if row.get("purpose") == "open":
            active_groups.add(row.get("group_id") or "group-" + row["id"])

    groups = []
    for group_id in sorted(active_groups | set(group_fills)):
        fills = group_fills.get(group_id, [])
        result = _fill_group(fills, intents_all, session) if fills else None
        if group_id not in active_groups and result["state"] != "OPEN":
            continue
        entry = next(
            (
                row
                for row in intents_all.values()
                if row.get("purpose") == "open"
                and (row.get("group_id") or "group-" + row["id"]) == group_id
            ),
            {},
        )
        name = intent_strategy(entry) or next(
            (intent_strategy(intents_all.get(row.get("intent_id"), {})) for row in fills), None
        )
        entry_plan = plans_all.get(entry.get("plan_id"))
        if entry_plan:
            cite("plans", entry_plan)
            parameters(name, approvals.get(entry_plan.get("approval_id")), entry_plan)
        for fill in fills:
            cite("fills", fill)
            cite("order_intents", intents_all.get(fill.get("intent_id")))
        if fills:
            add(
                {"CLOSED": "closed_groups", "OPEN": "open_groups", "UNKNOWN": "unknown_groups"}[
                    result["state"]
                ],
                name,
            )
        else:
            result = {
                "state": "NO_CONFIRMED_FILLS",
                "gross_realized_pnl": None,
                "uncertainties": ["ORDER_INTENT_IS_NOT_A_FILL"],
            }
        result.update(
            group_id=group_id, strategy_id=name, evidence_ids=[row["id"] for row in fills]
        )
        groups.append(result)
        strategy(name)["groups"].append(result)
    for value in strategies.values():
        known = [
            Decimal(group["gross_realized_pnl"])
            for group in value["groups"]
            if group["gross_realized_pnl"] is not None
        ]
        value["gross_realized_pnl"] = (
            str(sum(known, Decimal(0)))
            if known
            and not value["counts"]["unknown_groups"]
            and not truncated
            and "RECORD_AVAILABILITY_UNRESOLVED" not in uncertainties
            else None
        )
        value["groups"] = value["groups"][:MAX_DETAILS]
        value["parameters"] = value["parameters"][:MAX_DETAILS]
    known = [
        Decimal(row["gross_realized_pnl"])
        for row in groups
        if row["gross_realized_pnl"] is not None
    ]
    if counts["unknown_groups"]:
        uncertainties.add("FILL_ATTRIBUTION_INCOMPLETE")
    if truncated:
        uncertainties.add("LEDGER_SCAN_TRUNCATED")
    complete = (
        not counts["unknown_groups"]
        and not truncated
        and "RECORD_AVAILABILITY_UNRESOLVED" not in uncertainties
    )
    gross = str(sum(known, Decimal(0))) if known and complete else None

    incidents = []
    for row in rows("incidents"):
        if session.open <= (_stamp(row) or now) <= session.close or row.get("intent_id") in intents:
            incidents.append(
                {
                    key: row[key]
                    for key in ("id", "reason", "created_at", "intent_id", "order_id")
                    if key in row
                }
            )
            cite("incidents", row)
    prior = {}
    for row in reviews:
        date = row.get("session_date")
        if (
            row.get("review_type") == REVIEW_TYPE
            and row.get("session_id") != session.id
            and date
            and date < session.session_date
        ):
            previous = prior.get(row["session_id"])
            if not previous or str(row.get("as_of")) > str(previous.get("as_of")):
                prior[row["session_id"]] = row
    prior_sessions = []
    for row in sorted(prior.values(), key=lambda item: item["session_date"], reverse=True)[:limit]:
        prior_sessions.append(
            {
                **{
                    key: row.get(key)
                    for key in (
                        "id",
                        "session_id",
                        "session_date",
                        "as_of",
                        "counts",
                        "performance",
                        "decision_reason_counts",
                    )
                },
                "strategies": [
                    {
                        key: value.get(key)
                        for key in (
                            "strategy_id",
                            "counts",
                            "gross_realized_pnl",
                        )
                    }
                    for value in row.get("strategies", [])[:12]
                ],
            }
        )
        cite("session_reviews", row)
    observation_list = [
        {
            "code": "OUTCOME_IS_NOT_DECISION_QUALITY",
            "detail": "Evaluate rule adherence and available evidence separately from profit or loss.",
        },
        {
            "code": "NO_COUNTERFACTUAL_PROFIT",
            "detail": "Rejected and untraded opportunities have no observed execution outcome.",
        },
    ]
    if not counts["fills"]:
        observation_list.append(
            {
                "code": "NO_CONFIRMED_SESSION_FILLS",
                "detail": "Review recorded screening, deferrals and execution readiness.",
            }
        )
    for observation in observation_list:
        observation["source_ids"] = []
    for reason, count in reasons.most_common(8):
        evidence_ids = [
            row["id"]
            for row in sources.values()
            if reason in row.get("reasons", [])
            or row.get("reason") == reason
            or row.get("outcome", row.get("state")) == reason
            or any(value.get("reason") == reason for value in row.get("rejections", []))
        ]
        observation_list.append(
            {
                "code": "RECORDED_DECISION_REASON",
                "reason": reason,
                "count": count,
                "source_ids": evidence_ids[:8],
            }
        )
    priority = {
        "fills": 0,
        "order_intents": 1,
        "strategy_approvals": 2,
        "risk_decisions": 3,
        "incidents": 4,
        "plans": 5,
    }
    evidence = sorted(sources.values(), key=lambda row: (priority.get(row["kind"], 6), row["id"]))
    if len(evidence) > MAX_EVIDENCE:
        truncated.add("evidence_details")
    result = {
        "schema_version": 1,
        "id": digest([scope, REVIEW_TYPE, session.id, now.isoformat(), 1]),
        "review_type": REVIEW_TYPE,
        "session_id": session.id,
        "session_date": session.session_date,
        "session_open": session.open.isoformat(),
        "session_close": session.close.isoformat(),
        "created_at": now.isoformat(),
        "as_of": now.isoformat(),
        "counts": counts,
        "strategies": sorted(strategies.values(), key=lambda row: row["strategy_id"])[:MAX_DETAILS],
        "performance": {
            "gross_realized_pnl": gross,
            "known_gross_realized_subtotal": str(sum(known, Decimal(0))) if known else None,
            "net_realized_pnl": None,
            "currency": "USD",
            "method": "FIFO matched confirmed fill increments, session exits only; costs unknown",
            "is_complete": complete,
        },
        "process_observations": observation_list,
        "decision_reason_counts": dict(reasons.most_common(MAX_DETAILS)),
        "incidents": incidents[:MAX_DETAILS],
        "incident_count": len(incidents),
        "prior_sessions": prior_sessions,
        "records": evidence[:MAX_EVIDENCE],
        "evidence": [
            {key: value for key, value in row.items() if key in {"id", "kind", *TIMESTAMPS}}
            for row in evidence[:MAX_EVIDENCE]
        ],
        "evidence_ids": [row["id"] for row in evidence[:MAX_EVIDENCE]],
        "completeness": {
            "record_scan_limit": MAX_RECORDS,
            "truncated": sorted(truncated),
            "signals": "not separately recorded; candidates are not a signal census",
            "candidates": "union of this session's screening and candidates behind this session's plans",
            "fills": "confirmed ledger facts only; manual/unmanaged trades may be absent",
        },
        "uncertainties": sorted(uncertainties),
        "execution_eligible": False,
    }
    # Preserve aggregates when unusually long operator metadata would exceed the
    # AI context budget; never silently replace full parameters with altered ones.
    while len(json.dumps(result, default=str).encode()) > MAX_REVIEW_BYTES:
        for key in ("prior_sessions", "records", "evidence", "strategies", "incidents"):
            if result[key]:
                result[key].pop()
                if "payload_details" not in result["completeness"]["truncated"]:
                    result["completeness"]["truncated"].append("payload_details")
                break
        else:
            raise ValueError("session review aggregate payload exceeds size bound")
    result["evidence_ids"] = [row["id"] for row in result["records"]]
    allowed = set(result["evidence_ids"])
    result["evidence"] = [row for row in result["evidence"] if row["id"] in allowed]
    for observation in observation_list:
        observation["source_ids"] = [key for key in observation["source_ids"] if key in allowed]
    return result
