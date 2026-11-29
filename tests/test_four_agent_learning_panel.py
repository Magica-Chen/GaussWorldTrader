"""Offline contracts for the bounded CloseGauss research discussion."""

import copy
import json
import socket
from datetime import UTC, datetime

import pytest
from pydantic import ValidationError

from src.llm.codex_cli import CodexResult
from src.runtime.evidence import EvidenceService
from src.runtime.models import AccountProfile, RuntimeConfig
from src.runtime.research import (
    CLOSE_PANEL_ROLES,
    ResearchAnnotation,
    ResearchJobRunner,
    _paid_annotation,
)
from src.runtime.store import Store

NOW = datetime(2026, 9, 8, 20, 45, tzinfo=UTC)


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("Learning-panel tests must not contact external services")

    monkeypatch.setattr(socket.socket, "connect", forbidden)


@pytest.fixture
def runtime(tmp_path):
    store = Store(tmp_path / "learning.sqlite3")
    config = RuntimeConfig(account_id="learning-fixture")
    account = AccountProfile(
        account_id=config.account_id,
        environment="paper",
        equity="10000",
        cash="10000",
        buying_power="10000",
        currency="USD",
        mandate_id=config.policy.id,
        observed_at=NOW,
    )
    scope = "paper:" + config.account_id
    snapshot = EvidenceService(store, config, scope).freeze("fixture-session", account, NOW)
    yield store, config, scope, account, snapshot
    store.close()


def review_context():
    return {
        "mode": "close_session_review",
        "unrelated": {"id": "unrelated-id", "source_ids": ["also-unrelated"]},
        "session_review": {
            "schema_version": 1,
            "records": [{"id": "trade-1", "decision_quality": "unmeasured", "pnl": "-2"}],
            "parameter_constraints": [
                {
                    "strategy_id": "momentum",
                    "parameter": parameter,
                    "current_value": current,
                    "minimum": minimum,
                    "maximum": maximum,
                    "integer": integer,
                }
                for parameter, current, minimum, maximum, integer in (
                    ("short_period", 12, 4, 30, True),
                    ("long_period", 26, 10, 80, True),
                    ("threshold", 0.005, 0.001, 0.02, False),
                )
            ],
        },
    }


def annotation(*, experiment=False):
    experiments = (
        [
            {
                "strategy_id": "momentum",
                "parameter_changes": [{"parameter": "short_period", "value": 8}],
                "hypothesis": "Test whether a shorter lookback changes entry lag.",
                "expected_tradeoff": "Earlier signals may increase false entries.",
                "rationale_source_ids": ["trade-1"],
            }
        ]
        if experiment
        else []
    )
    return {
        "outcome": "EXPERIMENT" if experiment else "INSUFFICIENT_EVIDENCE",
        "summary": "A losing trade does not establish a strategy defect.",
        "source_ids": ["trade-1"],
        "uncertainties": ["One recorded session cannot establish better parameters."],
        "experiment_hypothesis": experiments[0]["hypothesis"] if experiments else None,
        "close_review": {
            "schema_version": 1,
            "outcome": "EXPERIMENT" if experiment else "RETAIN",
            "perspectives": [
                {
                    "role": role,
                    "observations": [
                        {
                            "assessment": "OUTCOME_ONLY",
                            "finding": "The recorded trade lost money; decision quality is unmeasured.",
                            "source_ids": ["trade-1"],
                        }
                    ],
                }
                for role in CLOSE_PANEL_ROLES
            ],
            "parameter_experiments": experiments,
            "limitations": ["No future evaluation sessions were supplied."],
        },
    }


def run(runtime, output, *, context=None, config=None):
    store, default_config, scope, account, snapshot = runtime
    calls = []

    def executor(payload, *args):
        calls.append(copy.deepcopy(payload))
        return {"annotation": output, "input_tokens": 10, "output_tokens": 10}

    result = ResearchJobRunner(
        store, config or default_config, scope, clock=lambda: NOW, executor=executor
    ).run(
        snapshot,
        account,
        "CloseGauss",
        "fixture-session",
        decision_context=context if context is not None else review_context(),
    )
    return result, calls


def test_learning_panel_accepts_session_record_evidence_and_caches(runtime):
    initial, calls = run(runtime, annotation())
    cached, repeated = run(runtime, annotation())
    assert initial.state == "COMPLETED", initial.reasons
    assert initial.annotation.close_review.outcome == "RETAIN"
    assert initial.execution_eligible is False
    assert cached.cached and not repeated
    assert calls[0]["source_ids"] == ["trade-1"]
    assert runtime[0].list("strategy_approvals") == []
    assert runtime[0].list("order_intents") == []


@pytest.mark.parametrize("location", ["summary", "observation", "experiment"])
@pytest.mark.parametrize("source", ["unrelated-id", "also-unrelated", "fabricated"])
def test_learning_panel_rejects_unknown_sources_everywhere(runtime, location, source):
    value = annotation(experiment=True)
    if location == "summary":
        value["source_ids"] = [source]
    elif location == "observation":
        value["close_review"]["perspectives"][0]["observations"][0]["source_ids"] = [source]
    else:
        value["close_review"]["parameter_experiments"][0]["rationale_source_ids"] = [source]
    result, _ = run(runtime, value)
    assert result.state == "FAILED"
    assert result.reasons == ("OUT_OF_SNAPSHOT_SOURCE",)
    assert runtime[0].list("strategy_experiments") == []


def test_learning_panel_persists_bounded_experiment_without_authorization(runtime):
    result, _ = run(runtime, annotation(experiment=True))
    assert result.state == "COMPLETED", result.reasons
    proposal = runtime[0].list("strategy_experiments")[0]
    assert proposal["status"] == "RESEARCH_ONLY"
    assert proposal["execution_eligible"] is False
    assert proposal["close_review"]["parameter_experiments"][0]["parameter_changes"] == [
        {"parameter": "short_period", "value": 8.0}
    ]
    assert runtime[0].list("strategy_approvals") == []
    assert runtime[0].list("order_intents") == []


@pytest.mark.parametrize(
    ("parameter", "new_value", "reason"),
    [
        ("risk_pct", 0.1, "CLOSE_REVIEW_PARAMETER_NOT_ALLOWED"),
        ("stop_loss_pct", 0.1, "CLOSE_REVIEW_PARAMETER_NOT_ALLOWED"),
        ("short_period", 1000, "CLOSE_REVIEW_PARAMETER_OUT_OF_BOUNDS"),
        ("short_period", 8.5, "CLOSE_REVIEW_PARAMETER_OUT_OF_BOUNDS"),
        ("short_period", 12, "CLOSE_REVIEW_PARAMETER_OUT_OF_BOUNDS"),
        ("short_period", 28, "CLOSE_REVIEW_PARAMETER_ORDER_INVALID"),
    ],
)
def test_learning_panel_rejects_unbounded_or_risk_changes(runtime, parameter, new_value, reason):
    value = annotation(experiment=True)
    value["close_review"]["parameter_experiments"][0]["parameter_changes"] = [
        {"parameter": parameter, "value": new_value}
    ]
    context = review_context()
    # Even mistakenly supplying a risk constraint cannot extend the signal-only contract.
    context["session_review"]["parameter_constraints"].append(
        {
            "strategy_id": "momentum",
            "parameter": "risk_pct",
            "minimum": 0.01,
            "maximum": 0.5,
            "current_value": 0.05,
            "integer": False,
        }
    )
    result, _ = run(runtime, value, context=context)
    assert result.state == "FAILED" and result.reasons == (reason,)


@pytest.mark.parametrize("value", [True, "8", float("inf"), float("nan")])
def test_learning_panel_rejects_non_numeric_or_nonfinite_parameter_values(value):
    data = annotation(experiment=True)
    data["close_review"]["parameter_experiments"][0]["parameter_changes"][0]["value"] = value
    with pytest.raises(ValidationError):
        ResearchAnnotation.model_validate(data)


def test_learning_panel_requires_explicit_evidence_for_process_claims(runtime):
    value = annotation()
    observation = value["close_review"]["perspectives"][0]["observations"][0]
    observation.update(assessment="GOOD_PROCESS", source_ids=[])
    result, _ = run(runtime, value)
    assert result.reasons == ("CLOSE_REVIEW_OBSERVATION_SOURCE_REQUIRED",)


def test_learning_panel_cannot_support_order_execution(runtime):
    value = annotation()
    value["outcome"] = "SUPPORT"
    result, _ = run(runtime, value)
    assert result.reasons == ("CLOSE_REVIEW_ANNOTATION_OUTCOME_MISMATCH",)


def test_learning_panel_is_required_only_in_review_mode(runtime):
    value = annotation()
    value.pop("close_review")
    value["source_ids"] = []
    failed, _ = run(runtime, value)
    assert failed.reasons == ("CLOSE_REVIEW_REQUIRED",)
    ordinary, _ = run(runtime, value, context={})
    assert ordinary.state == "COMPLETED"
    assert ordinary.annotation.close_review is None


def test_learning_panel_rejects_output_in_ordinary_decision_context(runtime):
    value = annotation()
    value["source_ids"] = []
    result, _ = run(runtime, value, context={})
    assert result.reasons == ("CLOSE_REVIEW_CONTEXT_REQUIRED",)


def test_deterministic_worker_records_insufficient_evidence(runtime):
    store, config, scope, account, snapshot = runtime
    result = ResearchJobRunner(store, config, scope, clock=lambda: NOW).run(
        snapshot,
        account,
        "CloseGauss",
        "fixture-session",
        decision_context=review_context(),
        timeout_seconds=10,
    )
    assert result.state == "COMPLETED", result.reasons
    assert result.annotation.close_review.outcome == "INSUFFICIENT_EVIDENCE"
    assert result.annotation.close_review.parameter_experiments == ()
    assert len(result.annotation.close_review.perspectives) == 4


def test_codex_panel_uses_existing_call_budget_and_review_evidence(runtime, monkeypatch):
    prompts = []

    def codex(prompt, **kwargs):
        prompts.append(prompt)
        result = ResearchAnnotation.model_validate(annotation(experiment=True))
        return CodexResult(result.model_dump_json(), result, 100, 20)

    monkeypatch.setattr("src.llm.codex_cli.run_codex", codex)
    config = runtime[1].model_copy(update={"research_backend": "codex_cli"})
    result, calls = run(runtime, annotation(), config=config)
    assert result.state == "COMPLETED", result.reasons
    assert len(prompts) == 1 and calls == []
    assert "Separate decision/process quality from profit or loss" in prompts[0]
    payload = json.loads(prompts[0].split("\n", 1)[1])
    assert payload["source_ids"] == ["trade-1"]
    assert runtime[0].projected("codex_usage")[0]["state"] == "COMPLETED"
    assert runtime[0].projected("research_spend") == []


def test_openai_panel_has_strict_schema_and_same_learning_instructions(monkeypatch):
    requests = []

    class Response:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def read(self, length):
            return json.dumps(
                {
                    "status": "completed",
                    "output": [
                        {
                            "type": "message",
                            "content": [
                                {
                                    "type": "output_text",
                                    "text": json.dumps(annotation()),
                                }
                            ],
                        }
                    ],
                    "usage": {"input_tokens": 100, "output_tokens": 20},
                }
            ).encode()

    def urlopen(request, **kwargs):
        requests.append(json.loads(request.data))
        return Response()

    monkeypatch.setenv("OPENAI_API_KEY", "offline-fixture-key")
    monkeypatch.setattr("urllib.request.urlopen", urlopen)
    result = _paid_annotation(
        {
            "model": "offline-model",
            "max_output_tokens": 2048,
            "timeout_seconds": 10,
            "decision_context": review_context(),
        }
    )
    assert result["annotation"]["close_review"]["outcome"] == "RETAIN"
    request = requests[0]
    assert "four distinct perspectives" in request["instructions"]
    assert request["tools"] == []
    schema = request["text"]["format"]["schema"]
    for object_schema in [schema, *schema["$defs"].values()]:
        assert object_schema["additionalProperties"] is False
        assert set(object_schema["required"]) == set(object_schema["properties"])
        assert all("default" not in prop for prop in object_schema["properties"].values())
