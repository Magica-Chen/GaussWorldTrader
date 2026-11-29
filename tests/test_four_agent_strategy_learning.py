"""Offline prospective parameter comparisons cannot become trading authority."""

from datetime import UTC, datetime, timedelta
from decimal import Decimal

import pytest

from src.runtime.evidence import EvidenceService
from src.runtime.models import MarketEvent, RuntimeConfig, StrategyApproval, TradingSession
from src.runtime.store import Store
from src.runtime.strategy_learning import (
    EVALUATIONS,
    EXPERIMENTS,
    FORECASTS,
    OBSERVATIONS,
    REJECTIONS,
    _observe,
    _summary,
    evaluate_parameter_experiments,
    learning_parameter_constraints,
    register_parameter_experiments,
)


@pytest.fixture
def setup(tmp_path):
    config = RuntimeConfig(
        account_id="learning-test",
        symbols=("AAA", "BBB"),
        strategy_allowlist=("trend_following",),
        stock_feed_policy="auto",
        stock_confirmation_feed="iex",
        stock_execution_feed="iex",
    )
    scope = "learning-test:paper"
    store = Store(tmp_path / "learning.sqlite3")
    sessions = []
    for day in range(3):
        opening = datetime(2026, 9, 21 + day, 13, 30, tzinfo=UTC)
        session = TradingSession(
            id=f"session-{day}",
            session_date=f"2026-09-{21 + day}",
            calendar_version="fixture",
            open=opening,
            close=opening + timedelta(minutes=390),
        )
        store.put("sessions", session, scope)
        sessions.append(session)
    approval = StrategyApproval(
        id="approval",
        strategy_id="trend_following",
        strategy_version="v1",
        account_id=config.account_id,
        environment="paper",
        approved_by="fixture",
        profiles=(config.data_profile,),
        maximum_signal_latency_seconds=1200,
        validation_reference="fixture",
        minimum_history=6,
        parameter_json='{"fast": 2, "slow": 5}',
        symbols=config.symbols,
        expiry=sessions[-1].close + timedelta(days=90),
    )
    store.put("strategy_approvals", approval, scope)
    store.put(
        "close_session_reviews",
        {
            "id": "observed-session-review",
            "created_at": sessions[0].close.isoformat(),
        },
        scope,
    )
    evidence = EvidenceService(store, config, scope)
    for symbol in config.symbols:
        for index in range(78):
            stamp = sessions[0].open + timedelta(minutes=(index + 1) * 5)
            price = Decimal("100") + Decimal(index + 1) / 100
            evidence.ingest_market(
                MarketEvent(
                    symbol=symbol,
                    source="fixture",
                    source_version="v1",
                    event_type="bar",
                    timeframe="5Min",
                    effective_event_time=stamp,
                    interval_start=stamp - timedelta(minutes=5),
                    received_at=stamp + timedelta(seconds=905),
                    available_at=stamp + timedelta(seconds=905),
                    feed="sip",
                    quality_class="genuine",
                    price=price,
                    open_price=price,
                    high_price=price,
                    low_price=price,
                    volume="1000",
                )
            )
    yield store, scope, sessions, config, approval, evidence
    store.close()


def proposal(**changes):
    result = {
        "strategy_id": "trend_following",
        "hypothesis": "Longer fast window reduces churn.",
        "parameter_changes": [{"parameter": "fast", "value": 4}],
        "rationale_source_ids": ["observed-session-review"],
    }
    result.update(changes)
    return result


def register(setup, proposals=None):
    store, scope, sessions, config, approval, _ = setup
    now = sessions[0].close + timedelta(minutes=45)
    ids = register_parameter_experiments(
        store, scope, sessions[0], now, [approval], proposals or [proposal()], config
    )
    return ids, now


def record_intraday(setup, *, feed="iex", late=False):
    _, _, sessions, _, _, evidence = setup
    decision = sessions[1].open + timedelta(minutes=60)
    for symbol in ("AAA", "BBB"):
        evidence.ingest_market(
            MarketEvent(
                symbol=symbol,
                source="fixture",
                source_version="confirmation",
                event_type="bar",
                timeframe="5Min",
                effective_event_time=decision,
                interval_start=decision - timedelta(minutes=5),
                received_at=decision + timedelta(seconds=10 if late else 0),
                available_at=decision,
                feed=feed,
                quality_class="genuine",
                price="100.79",
                open_price="100.78",
                high_price="100.79",
                low_price="100.78",
            )
        )
        for stamp, bid, ask in (
            (decision, "100.79", "100.80"),
            (decision + timedelta(minutes=60), "101.8", "101.81"),
        ):
            evidence.ingest_market(
                MarketEvent(
                    symbol=symbol,
                    source="fixture",
                    source_version="quotes",
                    event_type="quote",
                    effective_event_time=stamp,
                    received_at=stamp,
                    available_at=stamp,
                    feed=feed,
                    quality_class="genuine",
                    bid=bid,
                    ask=ask,
                )
            )


def test_registration_pins_current_defaults_sources_and_never_mutates_approval(setup):
    store, scope, _, _, approval, _ = setup
    ids, _ = register(setup)
    assert len(ids) == 1
    row = store.get(EXPERIMENTS, ids[0])
    assert row["baseline_parameters"]["fast"] == 2
    assert row["candidate_parameters"]["fast"] == 4
    assert row["baseline_parameters"]["risk_pct"] == row["candidate_parameters"]["risk_pct"]
    assert row["source_ids"] == ["observed-session-review"]
    assert row["implementation_hash"]
    assert row["execution_eligible"] is False
    assert store.list("strategy_approvals", scope) == [approval.model_dump(mode="json")]
    assert register(setup)[0] == ids
    assert len(store.list(EXPERIMENTS, scope)) == 1


@pytest.mark.parametrize(
    "changes,reason",
    [
        ({"risk_pct": 0.1}, "SIGNAL_PARAMETERS_ONLY"),
        ({"stop_loss_pct": 0.01}, "SIGNAL_PARAMETERS_ONLY"),
        ({"fast": 1}, "PARAMETER_OUT_OF_BOUNDS"),
        ({"fast": 4.5}, "INTEGER_LOOKBACK_REQUIRED"),
        ({"fast": 6}, "PARAMETER_CHANGE_TOO_LARGE"),
        ({"fast": 4, "slow": 4}, "PARAMETER_OUT_OF_BOUNDS"),
        ({"fast": float("nan")}, "PARAMETER_OUT_OF_BOUNDS"),
        ({"fast": True}, "NUMERIC_PARAMETER_REQUIRED"),
        ({"fast": 2}, "NO_PARAMETER_CHANGE"),
    ],
)
def test_rejects_risk_parameters_bad_bounds_and_empty_changes(setup, changes, reason):
    store, scope, *_ = setup
    assert register(setup, [proposal(parameter_changes=changes)])[0] == []
    assert store.list(REJECTIONS, scope)[0]["reason"] == reason
    assert not store.list(EXPERIMENTS, scope)


def test_prospective_paired_quotes_costs_idempotency_and_no_broker_fills(setup):
    store, scope, sessions, config, _, _ = setup
    ids, now = register(setup)
    first = evaluate_parameter_experiments(store, scope, sessions[0], now, config)
    forecasts = store.list(FORECASTS, scope)
    assert len(forecasts) == 2
    assert all(row["status"] == "FROZEN" for row in forecasts)
    assert all(row["target_session_id"] == sessions[1].id for row in forecasts)
    assert not store.list(OBSERVATIONS, scope)
    assert first[0]["evidence_coverage_fraction"] is None
    record_intraday(setup)
    later = sessions[1].close + timedelta(minutes=45)
    results = evaluate_parameter_experiments(store, scope, sessions[1], later, config)
    observations = store.list(OBSERVATIONS, scope)
    assert len(observations) == 2
    assert all(row["status"] == "SCORED" for row in observations)
    expected = (101.8 / 100.8 - 1) * 10000 - 5
    for row in observations:
        assert row["baseline_return_bps"] == pytest.approx(expected)
        assert row["candidate_return_bps"] == pytest.approx(expected)
        assert row["paired_improvement_bps"] == 0
        assert row["execution_feed"] == "iex"
    assert results[0]["evidence_coverage_fraction"] == 1
    assert results[0]["status"] == "INSUFFICIENT_EVIDENCE"
    assert evaluate_parameter_experiments(store, scope, sessions[1], later, config) == results
    assert len(store.list(OBSERVATIONS, scope)) == 2
    assert not store.list("fills", scope)
    assert not store.list("order_intents", scope)
    assert store.get(EXPERIMENTS, ids[0])["execution_eligible"] is False


@pytest.mark.parametrize("feed,late", [("sip", False), ("iex", True)])
def test_missing_matching_venue_or_backfilled_confirmation_is_not_validation(setup, feed, late):
    store, scope, sessions, config, _, _ = setup
    _, now = register(setup)
    evaluate_parameter_experiments(store, scope, sessions[0], now, config)
    record_intraday(setup, feed=feed, late=late)
    results = evaluate_parameter_experiments(
        store, scope, sessions[1], sessions[1].close + timedelta(minutes=45), config
    )
    assert results[0]["paired_observations"] == 0
    assert results[0]["evidence_coverage_fraction"] == 0
    assert results[0]["missing_data_reasons"] == {"MATCHING_CONFIRMATION_UNAVAILABLE": 2}


def test_no_quotes_keeps_insufficient_data_and_never_uses_bar_price_for_execution(setup):
    store, scope, sessions, config, _, evidence = setup
    _, now = register(setup)
    evaluate_parameter_experiments(store, scope, sessions[0], now, config)
    decision = sessions[1].open + timedelta(minutes=60)
    for symbol in config.symbols:
        evidence.ingest_market(
            MarketEvent(
                symbol=symbol,
                source="fixture",
                source_version="bar",
                event_type="bar",
                timeframe="5Min",
                effective_event_time=decision,
                received_at=decision,
                available_at=decision,
                interval_start=decision - timedelta(minutes=5),
                feed="iex",
                quality_class="genuine",
                price="100.79",
                open_price="100.79",
                high_price="100.79",
                low_price="100.79",
            )
        )
    results = evaluate_parameter_experiments(
        store, scope, sessions[1], sessions[1].close + timedelta(minutes=45), config
    )
    assert results[0]["missing_data_reasons"] == {"MATCHING_CURRENT_QUOTES_UNAVAILABLE": 2}
    assert all(row["candidate_return_bps"] is None for row in store.list(OBSERVATIONS, scope))


def test_feed_drift_stops_experiment_and_disabled_learning_is_inert(setup):
    store, scope, sessions, config, _, _ = setup
    _, now = register(setup)
    changed = config.model_copy(update={"stock_confirmation_feed": "sip"})
    results = evaluate_parameter_experiments(store, scope, sessions[0], now, changed)
    assert results[0]["status"] == "CONTRACT_CHANGED"
    assert not store.list(FORECASTS, scope)
    disabled = config.model_copy(update={"close_learning_enabled": False})
    assert evaluate_parameter_experiments(store, scope, sessions[0], now, disabled) == []


def test_panel_constraints_exclude_risk_and_apply_relative_bounds(setup):
    *_, approval, _ = setup
    constraints = learning_parameter_constraints([approval])
    assert {row["parameter"] for row in constraints} == {"fast", "slow"}
    fast = next(row for row in constraints if row["parameter"] == "fast")
    assert fast == {
        "strategy_id": "trend_following",
        "parameter": "fast",
        "current_value": 2,
        "minimum": 2,
        "maximum": 4,
        "integer": True,
    }


def test_multiple_approved_versions_require_explicit_resolution(setup):
    store, scope, sessions, config, approval, _ = setup
    another = approval.model_copy(update={"id": "another-version", "strategy_version": "v2"})
    assert learning_parameter_constraints([approval, another]) == []
    ids = register_parameter_experiments(
        store,
        scope,
        sessions[0],
        sessions[0].close + timedelta(minutes=45),
        [approval, another],
        [proposal()],
        config,
    )
    assert ids == []
    assert store.list(REJECTIONS, scope)[0]["reason"] == "AMBIGUOUS_STRATEGY_APPROVAL"


def test_panel_float_integer_parameter_and_twice_per_close_evaluation(setup):
    store, scope, sessions, config, approval, _ = setup
    now = sessions[0].close + timedelta(minutes=45)
    assert evaluate_parameter_experiments(store, scope, sessions[0], now, config) == []
    ids, _ = register(setup, [proposal(parameter_changes=[{"parameter": "fast", "value": 4.0}])])
    experiment = store.get(EXPERIMENTS, ids[0])
    assert type(experiment["candidate_parameters"]["fast"]) is int
    result = evaluate_parameter_experiments(store, scope, sessions[0], now, config)
    assert len(result) == 1
    assert all(row["status"] == "FROZEN" for row in store.list(FORECASTS, scope))
    assert evaluate_parameter_experiments(store, scope, sessions[0], now, config) == result


def test_approval_expiry_does_not_end_nonexecuting_research(setup):
    store, scope, sessions, config, approval, evidence = setup
    approval = approval.model_copy(update={"expiry": sessions[1].open})
    adjusted = (store, scope, sessions, config, approval, evidence)
    _, now = register(adjusted)
    evaluate_parameter_experiments(store, scope, sessions[0], now, config)
    record_intraday(setup)
    result = evaluate_parameter_experiments(
        store, scope, sessions[1], sessions[1].close + timedelta(minutes=45), config
    )[0]
    assert result["status"] == "INSUFFICIENT_EVIDENCE"
    assert result["approval_expired"] is True
    assert result["adoption_requires_current_approval"] is True
    assert result["paired_observations"] == 2


def test_registration_rejects_intraday_or_naive_clock(setup):
    store, scope, sessions, config, approval, _ = setup
    with pytest.raises(ValueError, match="completed exchange session"):
        register_parameter_experiments(
            store, scope, sessions[0], sessions[0].open, [approval], [proposal()], config
        )
    with pytest.raises(ValueError, match="timezone-aware"):
        register_parameter_experiments(
            store,
            scope,
            sessions[0],
            sessions[0].close.replace(tzinfo=None),
            [approval],
            [proposal()],
            config,
        )


def test_unknown_or_future_rationale_sources_are_rejected(setup):
    store, scope, sessions, *_ = setup
    store.put(
        "close_session_reviews",
        {
            "id": "future-review",
            "created_at": sessions[1].close.isoformat(),
        },
        scope,
    )
    for source in ("missing-review", "future-review"):
        assert register(setup, [proposal(rationale_source_ids=[source])])[0] == []
    assert all(
        row["reason"] == "UNKNOWN_OR_FUTURE_RATIONALE_SOURCE"
        for row in store.list(REJECTIONS, scope)
    )


def test_replay_fill_citation_uses_receipt_clock_not_database_insertion_clock(setup):
    store, scope, sessions, *_ = setup
    store.put("fills", {"id": "fill-replay", "received_at": sessions[0].close.isoformat()}, scope)
    assert len(register(setup, [proposal(rationale_source_ids=["fill-replay"])])[0]) == 1


def test_future_registrations_and_evaluations_are_not_visible_in_replay(setup):
    store, scope, sessions, config, approval, _ = setup
    ids, now = register(setup)
    # A future terminal evaluation must not suppress today's prospective forecast.
    store.put(
        EVALUATIONS,
        {
            "id": "future-evaluation",
            "experiment_id": ids[0],
            "created_at": sessions[2].close.isoformat(),
            "status": "VALIDATION_CANDIDATE",
        },
        scope,
    )
    current = evaluate_parameter_experiments(store, scope, sessions[0], now, config)
    assert len(current) == 1
    assert current[0]["status"] == "INSUFFICIENT_EVIDENCE"
    assert current[0]["paired_observations"] == 0
    assert len(store.list(FORECASTS, scope)) == 2
    assert (
        evaluate_parameter_experiments(
            store, scope, sessions[0], sessions[0].close + timedelta(minutes=5), config
        )
        == []
    )


def test_diverse_prospective_evidence_can_only_recommend_separate_validation(setup):
    store, _, _, _, _, _ = setup
    ids, _ = register(setup)
    experiment = store.get(EXPERIMENTS, ids[0])
    observations = []
    for day in range(30):
        for symbol in ("AAA", "BBB"):
            candidate_only = day % 2 == 0
            observations.append(
                {
                    "session_id": str(day),
                    "session_date": f"2026-{day:02}",
                    "symbol": symbol,
                    "status": "SCORED",
                    "reason": None,
                    "paired_improvement_bps": 10.0,
                    "baseline_action": "CASH" if candidate_only else "LONG",
                    "candidate_action": "LONG" if candidate_only else "CASH",
                    "market_direction": "up" if candidate_only else "down",
                }
            )
    summary = _summary(experiment, observations)
    assert summary["status"] == "VALIDATION_CANDIDATE"
    assert summary["scored_sessions"] == 30
    assert summary["daily_standard_error_bps"] == 0
    assert _summary(experiment, observations[:2])["status"] == "INSUFFICIENT_EVIDENCE"
    missing = [
        {
            "session_id": f"missing-{day}",
            "status": "INSUFFICIENT_DATA",
            "reason": "MATCHING_CURRENT_QUOTES_UNAVAILABLE",
        }
        for day in range(20)
    ]
    assert _summary(experiment, observations + missing)["status"] == "INSUFFICIENT_EVIDENCE"
    assert not store.list("order_intents")
    assert not store.list(EVALUATIONS)


def test_cash_arm_is_scored_as_zero_using_same_observed_opportunity(setup):
    store, scope, sessions, config, _, evidence = setup
    ids, now = register(setup)
    evaluate_parameter_experiments(store, scope, sessions[0], now, config)
    record_intraday(setup)
    experiment = store.get(EXPERIMENTS, ids[0])
    forecast = store.list(FORECASTS, scope)[0]
    forecast["candidate"]["signal"] = "HOLD"
    observation = _observe(
        experiment,
        forecast,
        sessions[1],
        sessions[1].close + timedelta(minutes=45),
        config,
        evidence,
    )
    assert observation["candidate_action"] == "CASH"
    assert observation["candidate_return_bps"] == 0
    assert observation["baseline_return_bps"] > 0
    assert observation["paired_improvement_bps"] == -observation["baseline_return_bps"]
    forecast["baseline"]["signal"] = "HOLD"
    both_cash = _observe(
        experiment,
        forecast,
        sessions[1],
        sessions[1].close + timedelta(minutes=45),
        config,
        evidence,
    )
    assert both_cash["status"] == "SCORED"
    assert both_cash["paired_improvement_bps"] == 0


def test_aggregated_confirmation_cites_real_constituent_market_records(setup):
    store, scope, sessions, config, _, evidence = setup
    ids, now = register(setup)
    evaluate_parameter_experiments(store, scope, sessions[0], now, config)
    decision = sessions[1].open + timedelta(minutes=60)
    source_ids = []
    for offset in range(5):
        stamp = decision - timedelta(minutes=4 - offset)
        source_ids.append(
            evidence.ingest_market(
                MarketEvent(
                    symbol="AAA",
                    source="fixture",
                    source_version="minute",
                    event_type="bar",
                    timeframe="1Min",
                    effective_event_time=stamp,
                    received_at=stamp,
                    available_at=stamp,
                    interval_start=stamp - timedelta(minutes=1),
                    feed="iex",
                    quality_class="genuine",
                    price="100.79",
                    open_price="100.79",
                    high_price="100.79",
                    low_price="100.79",
                )
            )
        )
    for stamp in (decision, decision + timedelta(minutes=60)):
        evidence.ingest_market(
            MarketEvent(
                symbol="AAA",
                source="fixture",
                source_version="quote",
                event_type="quote",
                effective_event_time=stamp,
                received_at=stamp,
                available_at=stamp,
                feed="iex",
                quality_class="genuine",
                bid="100.79",
                ask="100.80",
            )
        )
    forecast = next(row for row in store.list(FORECASTS, scope) if row["symbol"] == "AAA")
    result = _observe(
        store.get(EXPERIMENTS, ids[0]),
        forecast,
        sessions[1],
        sessions[1].close + timedelta(minutes=45),
        config,
        evidence,
    )
    assert result["status"] == "SCORED"
    assert set(source_ids).issubset(result["source_ids"])
    assert all(store.get("market_events", key) for key in result["source_ids"])
    assert not store.get("market_events", result["confirmation_bar_id"])
