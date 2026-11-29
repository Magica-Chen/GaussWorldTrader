"""CloseGauss learns from confirmed, time-bounded evidence without changing trading."""

import json
from datetime import UTC, datetime, timedelta

import pytest

from src.runtime.models import TradingSession
from src.runtime.session_review import REVIEW_TYPE, build_session_review
from src.runtime.store import Store

SCOPE = "paper:review-test"
OPEN = datetime(2026, 9, 25, 13, 30, tzinfo=UTC)
CLOSE = OPEN.replace(hour=20, minute=0)
NOW = CLOSE + timedelta(minutes=45)


@pytest.fixture
def ledger(tmp_path):
    store = Store(tmp_path / "review.sqlite3")
    session = TradingSession(
        id="2026-09-25", session_date="2026-09-25", calendar_version="test", open=OPEN, close=CLOSE
    )
    yield store, session
    store.close()


def put(store, kind, key, **fields):
    row = {"id": key, "created_at": OPEN.isoformat(), **fields}
    store.put(kind, row, SCOPE)
    return row


def seed_plan(store, session):
    put(
        store,
        "strategy_approvals",
        "approval",
        strategy_id="momentum",
        strategy_version="v1",
        parameter_json='{"short_window":12,"long_window":26,"threshold":0.005}',
        required_feed="iex",
        evidence_level="paper_trial",
    )
    put(store, "snapshots", "snapshot", target_session_id=session.id, signal_timeframe="5Min")
    put(
        store,
        "candidates",
        "candidate",
        snapshot_id="snapshot",
        symbol="TEST",
        alternative={"strategy_id": "momentum"},
    )
    put(
        store,
        "plans",
        "plan",
        target_session_id=session.id,
        strategy_id="momentum",
        strategy_version="v1",
        approval_id="approval",
        snapshot_id="snapshot",
        candidate_id="candidate",
        data_profile="FREE_DELAYED",
        signal_as_of=OPEN.isoformat(),
        entry_rules=[{"timeframe": "5Min"}],
    )


def intent(store, key, purpose, *, multiplier="1", **changes):
    return put(
        store,
        "order_intents",
        key,
        purpose=purpose,
        plan_id="plan" if purpose == "open" else None,
        group_id="group",
        legs=[
            {
                "side": "buy" if purpose == "open" else "sell",
                "instrument": {"symbol": "TEST", "asset_type": "stock", "multiplier": multiplier},
            }
        ],
        **changes,
    )


def fill(store, key, intent_id, quantity, price, *, hour=15, **changes):
    stamp = OPEN.replace(hour=hour).isoformat()
    return put(
        store,
        "fills",
        key,
        intent_id=intent_id,
        group_id="group",
        local_order_id=intent_id,
        quantity=quantity,
        price=price,
        broker_filled_at=stamp,
        received_at=stamp,
        **changes,
    )


def report(ledger, **kwargs):
    return build_session_review(ledger[0], SCOPE, ledger[1], NOW, **kwargs)


def test_empty_session_is_stable_read_only_and_does_not_invent_performance(ledger):
    store, _ = ledger
    first, second = report(ledger), report(ledger)
    assert first == second
    assert first["review_type"] == REVIEW_TYPE
    assert first["counts"]["fills"] == 0
    assert first["counts"]["signals"] is None
    assert first["performance"]["gross_realized_pnl"] is None
    assert first["execution_eligible"] is False
    assert store.list("session_reviews", SCOPE) == []
    assert any(row["code"] == "NO_CONFIRMED_SESSION_FILLS" for row in first["process_observations"])


@pytest.mark.parametrize("multiplier,expected", [("1", "14"), ("100", "1400")])
def test_confirmed_partial_fill_increments_reconstruct_gross_not_net(ledger, multiplier, expected):
    store, session = ledger
    seed_plan(store, session)
    intent(store, "entry", "open", multiplier=multiplier)
    intent(store, "exit", "close", multiplier=multiplier)
    fill(store, "entry-1", "entry", "4", "100", cumulative_quantity="4")
    fill(store, "entry-2", "entry", "6", "101", hour=16, cumulative_quantity="10")
    fill(store, "exit-1", "exit", "10", "102", hour=19, cumulative_quantity="10")
    value = report(ledger)
    assert value["performance"]["gross_realized_pnl"] == expected
    assert value["performance"]["net_realized_pnl"] is None
    assert value["counts"]["closed_groups"] == 1
    assert value["counts"]["fills"] == 3
    strategy = value["strategies"][0]
    assert strategy["strategy_id"] == "momentum"
    assert strategy["parameters"][0]["parameter_json"] == (
        '{"short_window":12,"long_window":26,"threshold":0.005}'
    )
    assert strategy["parameters"][0]["timeframes"] == ["5Min"]
    assert strategy["gross_realized_pnl"] == expected
    assert {"entry-1", "entry-2", "exit-1", "approval"}.issubset(value["evidence_ids"])
    fact = next(row for row in value["records"] if row["id"] == "entry-1")
    assert fact["quantity"] == "4" and fact["price"] == "100"
    assert fact["broker_filled_at"] == OPEN.replace(hour=15).isoformat()


def test_partial_exit_realization_leaves_remaining_position_open(ledger):
    store, session = ledger
    seed_plan(store, session)
    intent(store, "entry", "open")
    intent(store, "exit", "close")
    fill(store, "entry-fill", "entry", "10", "100")
    fill(store, "exit-fill", "exit", "4", "98", hour=19)
    value = report(ledger)
    assert value["counts"]["open_groups"] == 1
    assert value["counts"]["closed_groups"] == 0
    assert value["performance"]["gross_realized_pnl"] == "-8"
    assert value["strategies"][0]["groups"][0]["open_quantity"] == "6"


@pytest.mark.parametrize(
    "missing", ["price", "broker_filled_at", "entry_history", "increment_history"]
)
def test_incomplete_facts_keep_realized_result_unknown(ledger, missing):
    store, session = ledger
    seed_plan(store, session)
    intent(store, "entry", "open")
    intent(store, "exit", "close")
    if missing != "entry_history":
        fill(
            store,
            "entry-fill",
            "entry",
            "10",
            None if missing == "price" else "100",
            **({"cumulative_quantity": "12"} if missing == "increment_history" else {}),
        )
    if missing == "broker_filled_at":
        stamp = OPEN.replace(hour=19).isoformat()
        put(
            store,
            "fills",
            "exit-fill",
            intent_id="exit",
            group_id="group",
            local_order_id="exit",
            quantity="10",
            price="102",
            received_at=stamp,
        )
    else:
        fill(store, "exit-fill", "exit", "10", "102", hour=19)
    value = report(ledger)
    assert value["performance"]["gross_realized_pnl"] is None
    assert value["counts"]["unknown_groups"] == 1
    assert "FILL_ATTRIBUTION_INCOMPLETE" in value["uncertainties"]


def test_closed_projection_and_shadow_order_do_not_prove_fills(ledger):
    store, session = ledger
    seed_plan(store, session)
    intent(store, "entry", "open")
    store.project("position_groups", "group", {"id": "group", "state": "CLOSED"}, SCOPE)
    store.project(
        "orders",
        "entry",
        {
            "id": "entry",
            "intent_id": "entry",
            "session_id": session.id,
            "state": "SHADOW",
            "filled_quantity": "10",
            "created_at": OPEN.isoformat(),
        },
        SCOPE,
    )
    value = report(ledger)
    assert value["counts"]["orders"] == 1
    assert value["counts"]["fills"] == 0 and value["counts"]["closed_groups"] == 0
    assert value["performance"]["gross_realized_pnl"] is None


def test_no_trade_and_risk_reasons_are_citable_without_profit_judgment(ledger):
    store, session = ledger
    seed_plan(store, session)
    intent(store, "entry", "open")
    put(
        store,
        "session_reviews",
        "screen",
        session_id=session.id,
        outcome="NO_TRADE",
        rejections=[{"strategy": "momentum", "reason": "SCREEN_NO_DIRECTIONAL_SIGNAL"}],
    )
    put(
        store,
        "risk_decisions",
        "risk",
        intent_id="entry",
        approved=False,
        reasons=["SPREAD_TOO_WIDE"],
    )
    put(store, "incidents", "incident", reason="SUBMISSION_UNKNOWN", intent_id="entry")
    value = report(ledger)
    assert value["counts"]["risk_rejections"] == 1
    assert value["counts"]["no_trade_decisions"] == 1
    assert value["counts"]["rejections"] == 1
    assert value["incident_count"] == 1
    observation = next(
        row for row in value["process_observations"] if row.get("reason") == "SPREAD_TOO_WIDE"
    )
    assert observation["source_ids"] == ["risk"]


def test_future_evidence_other_accounts_and_later_sessions_are_excluded(ledger):
    store, session = ledger
    seed_plan(store, session)
    intent(store, "entry", "open")
    intent(store, "exit", "close")
    fill(store, "entry-fill", "entry", "10", "100")
    stamp = (NOW + timedelta(days=1)).isoformat()
    put(
        store,
        "fills",
        "future-fill",
        intent_id="exit",
        group_id="group",
        local_order_id="exit",
        quantity="10",
        price="200",
        broker_filled_at=stamp,
        received_at=stamp,
    )
    store.put(
        "incidents",
        {"id": "another-account", "created_at": OPEN.isoformat(), "reason": "OTHER_ACCOUNT"},
        "paper:other",
    )
    put(
        store,
        "session_reviews",
        "prior",
        review_type=REVIEW_TYPE,
        session_id="2026-09-24",
        session_date="2026-09-24",
        as_of=(OPEN - timedelta(days=1)).isoformat(),
    )
    put(
        store,
        "session_reviews",
        "future-review",
        review_type=REVIEW_TYPE,
        session_id="2026-09-28",
        session_date="2026-09-28",
        as_of=stamp,
    )
    value = report(ledger)
    assert value["counts"]["fills"] == 1 and value["counts"]["open_groups"] == 1
    assert "future-fill" not in value["evidence_ids"]
    assert value["incident_count"] == 0
    assert [row["id"] for row in value["prior_sessions"]] == ["prior"]


def test_review_requires_completed_session_and_bounds_payload(ledger):
    store, session = ledger
    with pytest.raises(ValueError, match="at or after session close"):
        build_session_review(store, SCOPE, session, OPEN)
    for index in range(150):
        put(store, "incidents", f"incident-{index}", reason="INCIDENT")
    value = report(ledger)
    assert value["incident_count"] == 150
    assert len(value["records"]) <= 100
    assert len(value["incidents"]) <= 24
    assert len(json.dumps(value).encode()) <= 64_000


def test_unchanged_carryover_position_remains_open_without_daily_realized_profit(ledger):
    store, session = ledger
    seed_plan(store, session)
    before = (OPEN - timedelta(days=1)).isoformat()
    intent(store, "entry", "open", created_at=before)
    put(
        store,
        "fills",
        "entry-fill",
        intent_id="entry",
        group_id="group",
        quantity="10",
        price="100",
        broker_filled_at=before,
        received_at=before,
        created_at=before,
    )
    value = report(ledger)
    assert value["counts"]["fills"] == 0
    assert value["counts"]["open_groups"] == 1
    assert value["performance"]["gross_realized_pnl"] is None


def test_late_receipt_without_execution_timestamp_cannot_complete_pnl(ledger):
    store, session = ledger
    seed_plan(store, session)
    intent(store, "entry", "open")
    intent(store, "exit", "close")
    fill(store, "entry-fill", "entry", "10", "100")
    put(
        store,
        "fills",
        "exit-fill",
        intent_id="exit",
        group_id="group",
        quantity="10",
        price="102",
        received_at=NOW.isoformat(),
    )
    value = report(ledger)
    assert value["counts"]["unknown_groups"] == 1
    assert value["performance"]["gross_realized_pnl"] is None
    assert "FILL_SESSION_TIME_UNRESOLVED" in value["uncertainties"]


def test_parameters_available_after_no_signal_screen(ledger):
    store, session = ledger
    put(
        store,
        "strategy_approvals",
        "approval",
        strategy_id="momentum",
        strategy_version="v1",
        parameter_json='{"momentum_short":12,"momentum_long":26}',
    )
    put(
        store,
        "snapshots",
        "snapshot",
        target_session_id=session.id,
        signal_timeframe="5Min",
        strategy_approval_ids=["approval"],
        data_context={"data_profile": "FREE_DELAYED"},
    )
    value = report(ledger)
    assert value["counts"]["plans"] == value["counts"]["candidates"] == 0
    assert value["strategies"][0]["parameters"][0]["approval_id"] == "approval"


def test_completed_journal_is_written_once_and_can_be_read_by_session(tmp_path):
    from src.runtime.calendar import SessionCalendar
    from src.runtime.models import RuntimeConfig
    from src.runtime.service import SessionClient, SessionService

    session = TradingSession(
        id="US_EQUITIES:2026-09-25", session_date="2026-09-25",
        calendar_version="test", open=OPEN, close=CLOSE,
    )
    config = RuntimeConfig(database_path=str(tmp_path / "journals.sqlite3"), account_id="review-test")
    reader = SessionClient(config.database_path, config.account_id, config.environment)
    for _ in range(2):
        service = SessionService(config, calendar=SessionCalendar([session]))
        try:
            service._record_closed_session(CLOSE - timedelta(seconds=1))
            service._record_closed_session(NOW)
            service._record_closed_session(NOW + timedelta(minutes=1))
            journal = reader.journal(session.id)
            assert journal["session_id"] == session.id
            assert journal["performance"]["gross_realized_pnl"] is None
            assert reader.report(session.id)["journal"] == reader.journal() == journal
            assert reader.journal("other-session") is None
            assert len(service.store.list("session_reviews", service.scope)) == 1
        finally:
            service._research_pool.shutdown()
            service._collection_pool.shutdown()
            service.store.close()
