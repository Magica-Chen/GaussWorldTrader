"""CloseGauss learning integration remains independent of execution eligibility."""

from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

import pytest

from src.runtime.close_learning import review_closed_session
from src.runtime.evidence import EvidenceService
from src.runtime.models import AccountProfile, RuntimeConfig, StrategyApproval, TradingSession
from src.runtime.research import CLOSE_PANEL_ROLES, ResearchAnnotation, ResearchOutcome
from src.runtime.roles import CloseGauss
from src.runtime.service import SessionClient
from src.runtime.store import Store
from src.runtime.suitability import AccountSuitabilityService


@pytest.fixture
def service(tmp_path):
    now = datetime(2026, 9, 8, 20, 45, tzinfo=UTC)
    config = RuntimeConfig(account_id="learning-fixture", database_path=str(tmp_path / "test.db"))
    scope = "paper:" + config.account_id
    account = AccountProfile(
        account_id=config.account_id,
        environment="paper",
        equity="10000",
        cash="10000",
        buying_power="10000",
        currency="USD",
        mandate_id=config.policy.id,
        observed_at=now,
        created_at=now,
    )
    session = TradingSession(
        id="learning-session",
        session_date="2026-09-08",
        calendar_version="fixture",
        open=now.replace(hour=13, minute=30),
        close=now.replace(hour=20, minute=0),
        created_at=now,
    )
    store = Store(config.database_path)
    store.put("sessions", session, scope)
    store.project(
        "runtime",
        scope,
        {"account_id": config.account_id, "environment": "paper", "scope": scope},
        scope,
    )
    value = SimpleNamespace(
        config=config,
        account_profile=account,
        scope=scope,
        store=store,
        approvals=lambda at: [],
        evidence=EvidenceService(store, config, scope),
        suitability=AccountSuitabilityService(config.policy),
    )
    yield value, session, now
    store.close()


def panel_outcome(**changes):
    annotation = ResearchAnnotation(
        outcome="INSUFFICIENT_EVIDENCE",
        summary="No confirmed executions to attribute.",
        source_ids=(),
        uncertainties=("Insufficient observations",),
        experiment_hypothesis=None,
        close_review={
            "outcome": "INSUFFICIENT_EVIDENCE",
            "perspectives": [
                {
                    "role": role,
                    "observations": [
                        {
                            "assessment": "INSUFFICIENT_EVIDENCE",
                            "finding": "No confirmed fills",
                            "source_ids": [],
                        }
                    ],
                }
                for role in CLOSE_PANEL_ROLES
            ],
            "parameter_experiments": [],
            "limitations": ["No confirmed fills"],
        },
    )
    return ResearchOutcome(
        job_id="test-research",
        state="COMPLETED",
        input_hash="fixture",
        annotation=annotation,
        **changes,
    )


def test_no_candidates_still_records_journal_and_original_no_trade_result(service):
    value, session, now = service
    result = CloseGauss().run(value, session, now)
    cycles = value.store.list("close_learning_cycles", value.scope)
    assert len(cycles) == 1 and cycles[0]["state"] == "JOURNAL_ONLY"
    journal = value.store.get("session_reviews", cycles[0]["journal_id"])
    assert journal["counts"]["fills"] == 0
    assert journal["performance"]["gross_realized_pnl"] is None
    assert cycles[0]["id"] in result
    assert value.store.list("research_reports", value.scope)[0]["outcome"] == "NO_TRADE"
    assert value.store.list("plans", value.scope) == []
    assert review_closed_session(value, session, now + timedelta(minutes=1)) == [cycles[0]["id"]]
    assert len(value.store.list("session_reviews", value.scope)) == 1


def test_panel_called_once_with_frozen_journal_and_prior_learning(service, monkeypatch):
    value, session, now = service
    value.config = value.config.model_copy(update={"research_backend": "codex_cli"})
    calls = []
    value.store.put(
        "strategy_parameter_evaluations",
        {
            "id": "previous-result",
            "experiment_id": "previous-experiment",
            "session_id": "previous",
            "created_at": (now - timedelta(days=1)).isoformat(),
            "status": "INSUFFICIENT_EVIDENCE",
            "scored_sessions": 2,
        },
        value.scope,
    )
    value.store.put(
        "strategy_parameter_evaluations",
        {
            "id": "future-result",
            "experiment_id": "future-experiment",
            "session_id": "future",
            "created_at": (now + timedelta(days=1)).isoformat(),
            "status": "VALIDATION_CANDIDATE",
        },
        value.scope,
    )

    def run(self, snapshot, account, role, session_id, **kwargs):
        calls.append(kwargs)
        assert role == "CloseGauss" and session_id == session.id
        assert snapshot.data_context.signal_as_of <= session.close
        context = kwargs["decision_context"]
        assert context["mode"] == "close_session_review"
        assert context["session_review"]["counts"]["fills"] == 0
        ids = {row["id"] for row in context["session_review"]["records"]}
        assert "previous-result" in ids and "future-result" not in ids
        return panel_outcome()

    monkeypatch.setattr("src.runtime.research.ResearchJobRunner.run", run)
    ids = review_closed_session(value, session, now)
    assert review_closed_session(value, session, now) == ids
    cycle = value.store.get("close_learning_cycles", ids[0])
    assert cycle["state"] == "COMPLETED"
    assert len(calls) == 1
    assert not cycle["execution_eligible"]
    assert value.store.list("strategy_approvals", value.scope) == []
    client = SessionClient(
        value.config.database_path, account_id=value.config.account_id, environment="paper"
    )
    assert client.report(session.id)["close_learning_cycles"][0]["id"] == ids[0]
    assert client.report("other-session")["close_learning_cycles"] == []


def test_panel_failure_preserves_journal_and_no_trade_planning(service, monkeypatch):
    value, session, now = service
    value.config = value.config.model_copy(update={"research_backend": "codex_cli"})

    def broken(*args, **kwargs):
        raise TimeoutError("Synthetic offline timeout")

    monkeypatch.setattr("src.runtime.research.ResearchJobRunner.run", broken)
    CloseGauss().run(value, session, now)
    cycle = value.store.list("close_learning_cycles", value.scope)[0]
    assert cycle["state"] == "FAILED" and cycle["failure"] == "TimeoutError"
    assert value.store.get("session_reviews", cycle["journal_id"])
    assert value.store.list("research_reports", value.scope)[0]["outcome"] == "NO_TRADE"


def test_validated_proposal_registers_without_changing_approved_parameters(service, monkeypatch):
    value, session, now = service
    value.config = value.config.model_copy(
        update={"research_backend": "codex_cli", "symbols": ("SPY",)}
    )
    approval = StrategyApproval(
        strategy_id="momentum",
        strategy_version="baseline-v1",
        account_id=value.config.account_id,
        environment="paper",
        approved_by="fixture",
        profiles=(value.config.data_profile,),
        maximum_signal_latency_seconds=1200,
        validation_reference="fixture",
        created_at=now,
        parameter_json='{"short_period":12,"long_period":26}',
        expiry=now + timedelta(days=1),
    )
    value.store.put("strategy_approvals", approval, value.scope)
    value.approvals = lambda at: [approval]
    value.store.put(
        "session_reviews",
        {
            "id": "screening-review",
            "session_id": session.id,
            "created_at": now.isoformat(),
            "outcome": "NO_TRADE",
            "rejections": [{"symbol": "SPY", "reason": "NO_SIGNAL"}],
        },
        value.scope,
    )

    def propose(*args, **kwargs):
        context = kwargs["decision_context"]["session_review"]
        assert "screening-review" in {row["id"] for row in context["records"]}
        annotation = panel_outcome().annotation.model_dump(mode="json")
        annotation["outcome"] = "EXPERIMENT"
        annotation["close_review"]["outcome"] = "EXPERIMENT"
        annotation["close_review"]["parameter_experiments"] = [
            {
                "strategy_id": "momentum",
                "parameter_changes": [{"parameter": "short_period", "value": 8.0}],
                "hypothesis": "A shorter lookback may identify turns earlier.",
                "expected_tradeoff": "More false starts and turnover.",
                "rationale_source_ids": ["screening-review"],
            }
        ]
        return panel_outcome().model_copy(
            update={"annotation": ResearchAnnotation.model_validate(annotation)}
        )

    monkeypatch.setattr("src.runtime.research.ResearchJobRunner.run", propose)
    ids = review_closed_session(value, session, now)
    cycle = value.store.get("close_learning_cycles", ids[0])
    assert cycle["state"] == "COMPLETED"
    assert len(cycle["experiment_ids"]) == 1
    experiment = value.store.get("strategy_parameter_experiments", cycle["experiment_ids"][0])
    assert experiment["candidate_parameters"]["short_period"] == 8
    assert experiment["baseline_parameters"]["short_period"] == 12
    assert cycle["evaluation_ids"]
    assert value.store.list("strategy_approvals", value.scope) == [approval.model_dump(mode="json")]
    client = SessionClient(
        value.config.database_path, account_id=value.config.account_id, environment="paper"
    )
    assert client.report(session.id)["strategy_parameter_experiments"][0]["id"] == experiment["id"]


def test_learning_disabled_or_session_not_closed_has_no_side_effects(service):
    value, session, now = service
    assert review_closed_session(value, session, session.open) == []
    value.config = value.config.model_copy(update={"close_learning_enabled": False})
    assert review_closed_session(value, session, now) == []
    assert value.store.list("session_reviews", value.scope) == []
    assert value.store.db.execute("SELECT count(*) FROM jobs").fetchone()[0] == 0
